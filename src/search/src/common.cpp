// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// common.cpp: implements the services declared in common.h: tunable settings, CPU and wall clocks with per-stage
// accounting, the thread pool, memory limits, built-in model files, alignment and chain helpers.
// The clocks serve only the stage report and the waiting of threads; no output line depends on them.
// The pool runs one job at a time: the caller is thread 0; the workers sleep between jobs, and a job wakes as many as
// it has chunks for.

#include "stages.h"
#include <atomic>
#include <climits>
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#else
#include <condition_variable>
#include <mutex>
#endif

Ctx G;

// One setting: name and value.
struct Par {
  std::string k;
  double v;
};

static std::vector<Par>* g_par;  // all settings; a later entry overrides an earlier one

// Parses "name=value" or "name value" entries separated by commas, semicolons, blanks or newlines and appends them to
// out. A name without a number is skipped.
static void par_parse(const char* s, std::vector<Par>& out) {
  while (*s) {
    while (*s == ',' || *s == ' ' || *s == '\n' || *s == '\t' || *s == ';') s++;
    const char* k = s;
    while (*s && *s != '=' && *s != ' ' && *s != '\t' && *s != ',' && *s != '\n') s++;
    if (s == k) {
      if (*s) s++;
      continue;
    }
    std::string key(k, s - k);
    while (*s == '=' || *s == ' ' || *s == '\t') s++;
    char* e;
    const double v = strtod(s, &e);
    if (e != s) out.push_back({key, v}), s = e;
  }
}

// Returns the setting `name`, or def if it is not in the table. The last matching entry wins.
double P(const char* name, double def) {
  if (!g_par) return def;
  for (size_t i = g_par->size(); i-- > 0;)
    if ((*g_par)[i].k == name) return (*g_par)[i].v;
  return def;
}

// Adds defaults ("name=value,..."). With over they override the defaults added before, otherwise those win. Call from
// one thread only.
void P_defaults(const char* text, bool over) {
  if (!g_par) g_par = new std::vector<Par>;
  std::vector<Par> v;
  par_parse(text, v);
  g_par->insert(over ? g_par->end() : g_par->begin(), v.begin(), v.end());
}

enum { MAXT = 256 };  // largest number of threads

// Reads clock c in nanoseconds.
static int64_t clk(clockid_t c) {
  timespec t;
  clock_gettime(c, &t);
  return t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int64_t g_wall0 = clk(CLOCK_MONOTONIC);  // monotonic clock at program start, ns

// Accounting of one stage: CPU and wall seconds, and the number of items processed.
struct Stage {
  const char* name;
  double cpu, wall;
  int64_t items;
};

static std::vector<Stage> g_st;
static const char* g_name;  // name of the running stage
static double g_c0 = 0, g_w0 = 0;  // CPU time of the process and the wall clock at the start of the running stage

double wall_now() { return (clk(CLOCK_MONOTONIC) - g_wall0) * 1e-9; }

// False where nobody reads the times of the stages.
static bool timed() { return IN->timed; }

// Adds the CPU and wall time since the last call to the running stage ("start" if none was opened) and restarts the
// stage clocks.
static void stage_close() {
  if (!timed()) return;
  const double c = clk(CLOCK_PROCESS_CPUTIME_ID) * 1e-9, w = wall_now();
  if (g_st.empty()) g_st.push_back({"start", 0, 0, 0});
  Stage& s = g_st.back();
  s.cpu += c - g_c0;
  s.wall += w - g_w0;
  g_c0 = c;
  g_w0 = w;
}

void stage(const char* name) {
  stage_close();
  g_name = name;
  if (timed()) g_st.push_back({name, 0, 0, 0});
  work_began(name);
}

const char* stage_name() { return g_name; }

void stage_items(int64_t k) {
  if (!g_st.empty()) g_st.back().items += k;
}

void stage_report() {
  if (!timed()) return;
  stage_close();
  double c = 0;
  char t[200];
  for (auto& s : g_st)
    time_note(t, snprintf(t, sizeof t, "#stage %s %.4f %.4f %lld\n", s.name, s.cpu, s.wall, (long long)s.items)), c += s.cpu;
  time_note(t, snprintf(t, sizeof t, "#mem %zu MB\n#total %.4f\n", mem_used() >> 20, c));
}

// Sleeping on a word: park() returns once *w differs from `seen` or a wake-up names one of its bits (or by chance);
// unpark() wakes the sleepers that have one of `bits`.
#ifdef __linux__
static void park(std::atomic<uint32_t>* w, uint32_t seen, uint32_t bits) {
  syscall(SYS_futex, w, FUTEX_WAIT_BITSET_PRIVATE, seen, nullptr, nullptr, bits);
}

static void unpark(std::atomic<uint32_t>* w, uint32_t bits) {
  syscall(SYS_futex, w, FUTEX_WAKE_BITSET_PRIVATE, INT_MAX, nullptr, nullptr, bits);
}
#else
static std::mutex* g_mu = new std::mutex;
static std::condition_variable* g_cv = new std::condition_variable;

static void park(std::atomic<uint32_t>* w, uint32_t seen, uint32_t) {
  std::unique_lock<std::mutex> l(*g_mu);
  if (*w == seen) g_cv->wait(l);
}

static void unpark(std::atomic<uint32_t>*, uint32_t) {
  { std::lock_guard<std::mutex> l(*g_mu); }
  g_cv->notify_all();
}
#endif

// Looks at *w for up to `ns` nanoseconds; true once it differs from `seen`.
static bool changed(std::atomic<uint32_t>* w, uint32_t seen, int64_t ns) {
  for (const int64_t until = clk(CLOCK_MONOTONIC) + ns;;) {
    for (int k = 0; k < 8; k++, spin_hint())
      if (w->load(std::memory_order_acquire) != seen) return true;
    if (clk(CLOCK_MONOTONIC) > until) return false;
  }
}

// How long a thread looks for the next job, and the caller for the end of the job, before it sleeps (ns). Sleeping and
// waking cost about as much as the first; the caller's waking would delay the run.
enum { LOOK_JOB = 4000, LOOK_END = 150000 };

// The current job of the pool: function, number of items, least and most items of a chunk, threads that take part, and
// the first item not yet handed out.
static const RangeFn* g_fn;
static int64_t g_n, g_least, g_most;
static int g_nt;
static bool g_whole;  // no chunk may be dropped
alignas(64) static std::atomic<int64_t> g_next;
// g_job: number of the job, which wakes the workers. g_in: two for each worker inside the job; bit 0 is set once it is
// closed to further workers, and WAITS if the caller sleeps until the last has left. g_asleep: workers that sleep.
alignas(64) static std::atomic<uint32_t> g_job, g_asleep;
alignas(64) static std::atomic<uint32_t> g_in{1};
enum : uint32_t { WAITS = 1u << 31 };
static int g_started = 1;  // threads asked for so far, the main thread included
int64_t lost_at[MAXFAULTS], lost_to[MAXFAULTS];
std::atomic<int> lost_n;
extern std::atomic<size_t> g_mem;  // defined in mem.cpp
static double mem_plan();

// What each_thread() has asked of the workers, and how much of it this thread has done.
enum { MAXEACH = 64 };
static void (*g_each[MAXEACH])();
static int g_eachn;
static thread_local int t_each;

// One thread's share of the current job: takes chunks in rising order until none is left. A chunk is a third of an
// even share of what is left, within the bounds of the job.
static void run_job(int tid) {
  GuardJump gj;
  volatile int64_t at = 0, to = 0;
  // A fault inside a chunk jumps back here: the chunk is recorded as lost and the loop goes on with the next one.
  if (sigsetjmp(gj.jb, 0)) {
    const int k = lost_n++;
    lost_at[k] = at, lost_to[k] = to;
  }
  t_guard_jump = g_whole ? nullptr : &gj;
  for (int64_t lo, hi; (lo = g_next.load(std::memory_order_relaxed)) < g_n;) {
    if (g_nt == 1) g_next.store(hi = lo + g_most, std::memory_order_relaxed);
    else if (g_least == g_most) lo = g_next.fetch_add(g_most, std::memory_order_relaxed), hi = lo + g_most;
    else if (hi = lo + std::min(((g_n - lo) / (3 * g_nt * g_least) + 1) * g_least, g_most);
             !g_next.compare_exchange_weak(lo, hi, std::memory_order_relaxed))
      continue;
    if (lo < g_n) (*g_fn)(at = lo, to = std::min(g_n, hi), tid);
  }
  t_guard_jump = nullptr;
}

// The bit by which thread tid of `all` is woken: 32 groups in the order of the numbers.
static uint32_t bit_of(int tid, int all) { return 1u << (all > 32 ? tid * 32 / all : tid); }

static void* worker(void* number);

// Starts thread tid; a thread that cannot be started leaves its share to the others.
static void start(int tid, int all) {
  if (tid >= all) return;
  pthread_t t;
  pthread_attr_t how;
  pthread_attr_init(&how);
  pthread_attr_setstacksize(&how, 8 << 20);
  pthread_attr_setdetachstate(&how, PTHREAD_CREATE_DETACHED);
  pthread_create(&t, &how, worker, (void*)(intptr_t)(all << 16 | tid));
  pthread_attr_destroy(&how);
}

// Body of a pool thread: starts two more, then enters each job that is open and wants it. Never returns.
static void* worker(void* number) {
  const int tid = (intptr_t)number & 0xffff, all = (intptr_t)number >> 16;
  start(2 * tid, all);
  start(2 * tid + 1, all);
  guard_thread();
  for (uint32_t seen = g_job.load() - 1;;) {
    if (const uint32_t job = g_job.load(std::memory_order_acquire); job != seen) {
      seen = job;
      // Inside, the job stands still; it may be a later one than `job`.
      uint32_t in = g_in.load(std::memory_order_relaxed);
      while (!(in & 1) && !g_in.compare_exchange_weak(in, in + 2, std::memory_order_acquire)) {}
      if (in & 1) continue;
      if (tid < g_nt) {
        for (; t_each < g_eachn; t_each++) g_each[t_each]();
        run_job(tid);
      }
      if (g_in.fetch_sub(2, std::memory_order_release) == (WAITS | 3)) unpark(&g_in, ~0u);
    } else if (!changed(&g_job, seen, LOOK_JOB)) {
      g_asleep++;
      park(&g_job, seen, bit_of(tid, all));
      g_asleep--;
    }
  }
}

// Starts the workers, if they do not run yet; they start each other.
void pool_start() {
  if (const int all = std::min(G.nthreads, (int)MAXT); g_started == 1 && all > 1) start(1, g_started = all);
}

// A forked process has no workers.
static const int g_forks = pthread_atfork(nullptr, nullptr, [] {
  g_started = 1;
  g_asleep = 0;
  g_in = 1;
  g_eachn = t_each = 0;
#ifndef __linux__
  g_mu = new std::mutex;
  g_cv = new std::condition_variable;
#endif
});

void each_thread(void (*fn)()) {
  fn();
  if (g_started > 1 && g_eachn < MAXEACH) g_each[g_eachn++] = fn;
}

// Calls fn(lo, hi, tid) over [0, n) on the pool, with the caller as thread 0.
void parallel(int64_t n, int64_t least, int64_t most, const RangeFn& fn) {
  if (n <= 0) return;
  g_fn = &fn;
  g_n = n;
  g_least = least = std::max<int64_t>(least, 1);
  g_most = std::max(most, least);
  g_next.store(0, std::memory_order_relaxed);
  lost_n.store(0, std::memory_order_relaxed);
  g_nt = std::min<int64_t>(std::min(G.nthreads, (int)MAXT), (n + least - 1) / least);
  if (g_nt == 1) run_job(0);
  else {
    pool_start();
    // Above the planned limit freed memory is released first.
    if (mem_used() > mem_plan()) mem_shed();
    mem_busy(true);
    g_in.store(0, std::memory_order_release);
    g_job++;
    if (g_asleep) unpark(&g_job, 2 * bit_of(std::min(g_nt, g_started) - 1, g_started) - 1);
    run_job(0);
    // Workers that come from now on stay outside; those inside are waited for.
    for (uint32_t in = g_in.fetch_or(1, std::memory_order_acquire) | 1; in != 1;
         in = g_in.load(std::memory_order_acquire) & ~WAITS)
      if (!changed(&g_in, in, LOOK_END) && g_in.compare_exchange_strong(in, in | WAITS))
        while ((in = g_in.load(std::memory_order_acquire)) != (WAITS | 1)) park(&g_in, in, ~0u);
    mem_busy(false);
  }
}

void parallel_all(int64_t n, int64_t least, int64_t most, const RangeFn& fn) {
  g_whole = true;
  parallel(n, least, most, fn);
  g_whole = false;
}

// Stable counting sort of v by chain(pair), so that pairs sharing a chain are adjacent and find it in the cache; then
// fn runs over v as in parallel(). v stays reordered.
void parallel_pairs(Cand** v, int64_t n, int64_t least, int64_t most, int (*chain)(const Cand&), const RangeFn& fn) {
  static Buf b;
  std::vector<int64_t> at(G.n + 1);
  // One scratch buffer holds a copy of v (q) and, behind it, the n sort keys (k).
  Cand** q = b.get<Cand*>(n + n / 2 + 1);
  int* k = (int*)(q + n);
  // Copies the pointers, counts the candidates of each key and prefetches the candidate 128 places ahead.
  for (int64_t i = 0; i < n; i++) line_ahead(v[std::min(i + 128, n - 1)]), at[(k[i] = chain(*(q[i] = v[i]))) + 1]++;
  for (int i = 1; i < G.n; i++) at[i] += at[i - 1];
  for (int64_t i = 0; i < n; i++) v[at[k[i]]++] = q[i];
  parallel(n, least, most, fn);
}

// Sets G.nthreads: SS_WORKERS. The number of threads changes no output line.
void pick_threads() {
  const char* w = getenv("SS_WORKERS");
  G.nthreads = std::min<int>(atoi(w), MAXT);
  if (G.n_folder >= 32) pool_start();  // the workers are ready when the first job comes
}

// Bytes counted by the allocator (g_mem in mem.cpp).
size_t mem_used() { return g_mem.load(std::memory_order_relaxed); }

// Bytes that the run may hold: the RAM of the machine (1e15, no bound, if that is unknown),
// divided among the G.side database parts that run side by side.
double mem_real() {
  static const double m = [] {
#ifdef __linux__
    struct sysinfo si;
    const double all = sysinfo(&si) ? 1e15 : (double)si.totalram * si.mem_unit;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const double all = pages > 0 ? (double)pages * sysconf(_SC_PAGESIZE) : 1e15;
#endif
    return all;
  }();
  return m / G.side;
}

// Bytes that steps may plan with: the share mem.share of mem_real(), which leaves room for the kernel and the heap.
// Computed once, at the first call.
static double mem_plan() {
  static const double x = P("mem.share", 0.8) * mem_real();
  return x;
}

// One file of weights/ built into the binary: its name and its bytes [p, e).
struct Embedded {
  const char* name;
  const uint8_t* p;
  const uint8_t* e;
};

extern "C" const Embedded ss_embedded[];  // generated at build time; a null name ends the table

// Returns the built-in model file of this name, or {nullptr, 0} if there is none.
Blob model_file(const char* name) {
  for (const Embedded* e = ss_embedded; e->name; e++)
    if (!strcmp(e->name, name)) return {e->p, (size_t)(e->e - e->p)};
  return {nullptr, 0};
}

// Fails the run if a model file is missing or does not have the expected form (ok is false).
void model_fits(bool ok, const char* name) {
  if (!ok) run_fail("model", "$ is missing or does not fit this build", name);
}

// Entries of a per-residue array: L plus PADL spare ones, rounded up to whole vectors of 16 floats.
static inline int padded(int L) { return (L + PADL + 15) & ~15; }

// Fills the padding behind c.L of the arrays selected by `what` (atom bits, K_AA, K_PLDDT): coordinates with FARPAD,
// aa with AA_X, plddt with 0. Overlapping unaligned stores cover [L, padded(L)).
void chain_pad(Chain& c, unsigned what) {
  const int L = c.L, e = padded(L);
  const __m512 far = _mm512_set1_ps(FARPAD);
  auto pad = [&](float* x) {
    for (int k = 0; k < PADL; k += 16) _mm512_storeu_ps(x + L + k, far);
    _mm512_storeu_ps(x + e - 16, far);
  };
  auto bytes = [&](uint8_t* x, char v) {
    _mm512_storeu_si512(x + L, _mm512_set1_epi8(v));
    _mm512_storeu_si512(x + e - PADL, _mm512_set1_epi8(v));
  };
  for (int a = 0; a < NATOM; a++)
    if (what >> a & 1 && c.x[a]) pad(c.x[a]), pad(c.y[a]), pad(c.z[a]);
  if (what & K_AA) bytes(c.aa, AA_X);
  if (what & K_PLDDT) bytes(c.plddt, 0);
}

// Sets c.L and lays out the per-residue arrays of c in a buffer of the thread, which also serves its next chain: x, y, z
// of each atom, then aa and plddt. Sets full = &c and orig = null (nothing cut).
void chain_alloc(Chain& c, int L) {
  static thread_local Buf b;
  int Lp = padded(L);
  if (!(Lp & 255)) Lp += 16;  // planes a multiple of 1 KB apart would share cache sets
  char* m = b.get<char>((size_t)Lp * (3 * NATOM * 4) + 2 * (size_t)(Lp + 64));
  c.L = L;
  for (int a = 0; a < NATOM; a++) {
    c.x[a] = (float*)m;
    c.y[a] = c.x[a] + Lp;
    c.z[a] = c.y[a] + Lp;
    m += (size_t)Lp * 12;
  }
  c.aa = (uint8_t*)m;
  c.plddt = c.aa + ((Lp + 63) & ~63);
  c.full = &c;
  c.orig = nullptr;
}

// Moves the letters, with their padding, from scratch to lasting memory.
void chain_keep(Chain& c) {
  const size_t Lp = padded(c.L);
  c.aa = (uint8_t*)memcpy(tl_alloc((Lp + 63) & ~(size_t)63, 64), c.aa, Lp);
}

// Fills G.bylen (chain indices by rising length, ties by index) and G.rank (rank[bylen[r]] = r) by a counting sort on
// G.ch[].L; G.rank holds the lengths in the meantime.
void sort_by_length() {
  G.bylen.resize(G.n);
  G.rank.resize(G.n);
  int most = 0;
  for (int i = 0; i < G.n; i++) most = std::max(most, G.rank[i] = G.ch[i].L);
  std::vector<int> at(most + 2);
  for (int L : G.rank) at[L + 1]++;
  for (int L = 0; L < most; L++) at[L + 1] += at[L];
  for (int i = 0; i < G.n; i++) G.bylen[G.rank[i] = at[G.rank[i]]++] = i;
}

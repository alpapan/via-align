// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// mem.cpp: where all memory comes from; the engine's malloc, free and their relatives (memory.h) are defined here too.
// The first touch of a fresh page is expensive, and so is a call that changes the mappings while threads run. So
// address space is reserved once and cut up without the system (space()). Memory that is used whole comes present
// (dense()): as huge pages, shared by all threads, while these are timed as cheaper, else as small pages fetched in one
// call. Arrays that grow in place (Grow) get address space of their own.
// Nothing goes back to the system except in mem_shed(): what is freed serves again (free lists by size, best fit,
// merged neighbours: Wilson, Johnstone, Neely and Boles, IWMM 1995, LNCS 986:1). A thread keeps what it frees and
// takes from the others when it has nothing that fits. Reused memory is not zero unless the call promises it.

#include "common.h"
#include <cerrno>
#include <utility>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

static const size_t HUGE_B = 2u << 20;  // bytes of a huge page
#ifdef __x86_64__
static const size_t PAGE_B = 4096;  // bytes of a small page
#else
// 4, 16 or 64 kB, as the system has it: memory is moved or given back in whole pages.
#define PAGE_B ((size_t)getpagesize())
#endif
#ifdef __linux__
#ifndef MREMAP_DONTUNMAP
#define MREMAP_DONTUNMAP 4  // older headers lack the name; an older system refuses the call, and no pages are moved
#endif
static const int POPULATE_WRITE = 23;  // madvise code that fetches pages (Linux 5.14 on)
#endif
static const size_t STEP_B = 256u << 10;  // the most that is fetched ahead of a request, in small pages
static const size_t FIRST_B = 32u << 10;  // the least; steps grow with what was fetched before
static const size_t EDGE_B = 64u << 10;  // readable bytes past the `end` of a Grow
static const size_t BIG_B = 32u << 10;  // a freed block of this size or more can serve any request
static const size_t DENSE_B = 2 * HUGE_B;  // larger blocks get address space of their own
// Address space reserved at a time; an eighth of it for huge pages, so that both kinds of memory lie near each other.
static const size_t ZONE_B = (size_t)1 << 36;
static const size_t SPAN_B = (size_t)1 << 28;  // address space of a large Pool, at least

// Arrays larger than this are not fetched ahead: their pages come with the first touch of the threads that fill them.
static const size_t MOST_B = (size_t)1 << 30;

// NSPARE: freed large blocks kept per thread; NLIST: lists of them (further threads share the last); NCLASS: size
// classes of malloc, up to BIG_B; HEAD: bytes of header before a malloc block.
enum { NSPARE = 252, NLIST = 300, NCLASS = 40, HEAD = 16 };

std::atomic<size_t> g_mem{0};  // bytes fetched from the system so far, all threads
size_t g_watch = SIZE_MAX;  // once g_mem has passed this, guard_memory() is called

// Counts n more bytes as fetched and tells the guard if the count had passed g_watch.
static void fetched(size_t n) {
  if (g_mem.fetch_add(n, std::memory_order_relaxed) > g_watch) guard_memory();
}

// A lock that is held for a few instructions only.
struct Latch {
  std::atomic<bool> on;

  bool tried() { return !on.load(std::memory_order_relaxed) && !on.exchange(true, std::memory_order_acquire); }

  void lock() {
    for (int k = 0; !tried(); k++)
      if (k < 64) spin_hint();
      else sched_yield();
  }

  void unlock() { on.store(false, std::memory_order_release); }
};

// A freed block: n bytes at p.
struct Spare {
  char* p;
  size_t n;
};

// The freed large blocks (spare blocks) of a thread, in no order. most: the largest, all: their sum; other threads read
// these two without the lock.
struct alignas(64) Spares {
  Latch latch;
  int ns;
  std::atomic<size_t> most, all;
  Spare sp[NSPARE];

  void count() {
    size_t m = 0, a = 0;
    for (int i = 0; i < ns; i++) m = std::max(m, sp[i].n), a += sp[i].n;
    most.store(m, std::memory_order_relaxed);
    all.store(a, std::memory_order_relaxed);
  }

  // Adds a block without merging. Blocks under BIG_B are lost; if the list is full, the smallest block is.
  void keep(char* p, size_t n) {
    if (n < BIG_B) return;
    int at = ns;
    if (at < NSPARE) ns++;
    else {
      at = 0;
      for (int i = 1; i < NSPARE; i++)
        if (sp[i].n < sp[at].n) at = i;
      if (sp[at].n > n) return;
    }
    sp[at] = {p, n};
  }

  // Best fit: index of the smallest block of at least n bytes, or -1.
  int best(size_t n) const {
    int at = -1;
    for (int i = 0; i < ns; i++)
      if (sp[i].n >= n && (at < 0 || sp[i].n < sp[at].n)) at = i;
    return at;
  }
};

static Spares g_list[NLIST];
static std::atomic<int> g_lists;  // lists handed out; may pass NLIST

// The allocator state of a thread. Small blocks are cut from [cur, lim); got: bytes taken for them so far.
struct Arena {
  char *cur, *lim;
  size_t got;
  Spares* own;
  void* head[NCLASS];  // malloc: list of freed blocks for each size class
};

static thread_local Arena A;

static inline Spares& mine() {
  if (__builtin_expect(!A.own, 0)) A.own = &g_list[std::min<int>(g_lists++, NLIST - 1)];
  return *A.own;
}

// Rounds up to a multiple of a (a power of two).
static inline char* up(char* p, size_t a) { return (char*)(((uintptr_t)p + a - 1) & ~(uintptr_t)(a - 1)); }

static inline size_t up(size_t n, size_t a) { return n + a - 1 & ~(a - 1); }

// Returns a block to the spare list of the calling thread, merged with the spare blocks adjacent to it. Spare blocks
// begin and end at multiples of 64.
static void give(char* from, size_t n) {
  char* p = up(from, 64);
  if (from + n < p + 64) return;
  n = from + n - p & -64;
  Spares& L = mine();
  if (n < BIG_B && !L.ns) return;
  L.latch.lock();
  for (int i = 0; i < L.ns;) {
    Spare& s = L.sp[i];
    if (s.p + s.n == p || p + n == s.p) {
      p = std::min(p, s.p);
      n += s.n;
      s = L.sp[--L.ns];
    } else i++;
  }
  L.keep(p, n);
  L.count();
  L.latch.unlock();
}

// n is rounded up to 64, as blocks are handed out
void mem_give(void* p, size_t n) { give((char*)p, (n + 63) & ~(size_t)63); }

// Takes the front of the best-fitting spare block of at least `need` bytes: `want` bytes if it has them, and all of it
// if less than BIG_B would be left (all). The thread's own list comes first. Returns {null, 0} if none fits.
static Spare spare(size_t need, size_t want, bool all) {
  Spares& me = mine();
  for (int k = -1, n = std::min<int>(g_lists, NLIST); k < n; k++) {
    Spares& L = k < 0 ? me : g_list[k];
    if (L.most.load(std::memory_order_relaxed) < need || k >= 0 && &L == &me) continue;
    if (k < 0) L.latch.lock();
    else if (!L.latch.tried()) continue;
    Spare got{};
    if (const int i = L.best(need); i >= 0) {
      Spare& s = L.sp[i];
      got = {s.p, std::min(s.n, want)};
      if (s.n < want + BIG_B) got.n = all ? s.n : got.n, s = L.sp[--L.ns];
      else s.p += want, s.n -= want;
      L.count();
    }
    L.latch.unlock();
    if (got.p) return got;
  }
  return {};
}

// Bytes in the spare blocks of all threads.
size_t mem_spare() {
  size_t n = 0;
  for (int k = std::min<int>(g_lists, NLIST); k--;) n += g_list[k].all.load(std::memory_order_relaxed);
  return n;
}

// g_huge: huge pages everywhere (mem_huge). g_try: huge pages while they are timed as cheaper (mem_try). g_busy: threads
// are at work, so no pages are moved (mem_busy).
static bool g_huge, g_try, g_busy;

static Latch g_latch;  // guards the zones and the prices

// Reserved address space: [top, end) is not handed out yet.
struct Zone {
  char *top, *end;

  // Reserves at least n bytes, with margins that may be read; false if the system has none.
  bool open(size_t n, bool huge) {
    n += 2 * HUGE_B;
    for (size_t sz = std::max(n, huge ? ZONE_B / 8 : ZONE_B);; sz = std::max(n, sz / 4)) {
      char* m = (char*)mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (m != MAP_FAILED) {
#ifdef __linux__
        if (madvise(m, sz, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE) && huge) return munmap(m, sz), false;
#endif
        top = up(m + EDGE_B, huge ? HUGE_B : EDGE_B);
        end = m + sz - EDGE_B;
        return true;
      }
      if (sz == n) return false;
    }
  }
};

static Zone g_small, g_large;  // small pages; huge pages
static char* g_ready;  // the pages of g_large are present up to here
static bool g_fetching;  // a thread is fetching the huge page at g_ready

// Address space for n bytes whose pages come when they are touched, zero. It starts at a page, `lead` bytes before a
// multiple of `align`.
static char* space(size_t n, size_t align = 0, size_t lead = 0) {
  n = up(n, PAGE_B);
  g_latch.lock();
  if ((size_t)(g_small.end - g_small.top) < n + align && !g_small.open(n + align, false))
    g_latch.unlock(), run_fail("memory", "out of memory");
  char* p = align ? up(g_small.top + lead, align) - lead : g_small.top;
  g_small.top = p + n;
  g_latch.unlock();
  return p;
}

void* mem_space(size_t bytes) { return space(bytes); }

// What fetching pages costs, by the wall clock: huge pages are used while they cost less than small ones (a virtual
// machine may have handed free huge pages back to its host, which makes them dear). After a dear huge page chances to
// try one are skipped, more each time.
static struct Price {
  double small = 0, huge = 0;  // seconds per byte: running mean (small), last one (huge)
  int skip = 1, back = 0;  // skip: calls of now() until the next trial; back: its growth

  bool cheap() const { return huge > 0 && huge < 1.25 * small; }  // small pages cost again when the run ends

  // True if the next huge page should be fetched. The price of small pages must be known first.
  bool now() { return small > 0 && (cheap() || --skip < 1); }

  // Records that huge (big) or small pages were fetched at t seconds per byte.
  void took(bool big, double t) {
    if (!big) return void(small += (t - small) * (small > 0 ? .25 : 1));  // running mean, a new value weighs 1/4
    huge = t;
    if (cheap()) skip = 1, back /= 8;
    else back = 8 * back + 32, skip = back;
  }
} PR;

// Makes the n bytes at p present and records the price.
static void fetch(char* p, size_t n, bool big) {
  static bool touch;  // the system does not fetch pages on advice
  const double t = wall_now();
#ifdef __linux__
  if (const int was = errno; !touch && madvise(p, n, POPULATE_WRITE)) {
    if (errno == ENOMEM) run_fail("memory", "out of memory");
    touch = true;
    errno = was;
  }
#else
  touch = true;
#endif
  if (touch)
    for (size_t o = 0; o < n; o += PAGE_B) ((volatile char*)p)[o] = 0;
  const double each = (wall_now() - t) / n;
  g_latch.lock();
  PR.took(big, each);
  g_latch.unlock();
  fetched(n);
}

// Fresh memory that is present and zero: `want` bytes, or fewer but at least `need` if that many lie ready in a huge
// page. One thread at a time fetches the next huge page; meanwhile the others take small ones.
static Spare dense(size_t need, size_t want) {
  need = up(need, PAGE_B);
  want = up(want, PAGE_B);
  for (bool more = g_try | g_huge; more;) {
    g_latch.lock();
    const size_t left = g_ready - g_large.top;
    if (left < want && !g_fetching && (g_huge || PR.now())) {
      if (g_large.end - g_ready < (ptrdiff_t)(DENSE_B + HUGE_B)) {
        if (!g_large.open(DENSE_B + HUGE_B, true)) {
          g_try = g_huge = false;
          g_latch.unlock();
          break;
        }
        g_ready = g_large.top;
      }
      char* at = g_ready;
      g_fetching = true;
      g_latch.unlock();
      fetch(at, HUGE_B, true);
      g_latch.lock();
      g_ready = at + HUGE_B;
      g_fetching = false;
      g_latch.unlock();
      continue;
    }
    const Spare got{g_large.top, std::min(left, want)};
    if ((more = left >= need)) g_large.top += got.n;
    g_latch.unlock();
    if (more) return got;
  }
  char* p = space(want);
  fetch(p, want, false);
  return {p, want};
}

// Turns on the timed choice of huge pages for a run that will hold about `bytes`; a small run does without.
void mem_try(size_t bytes) { g_try = bytes >= 4 * HUGE_B; }

bool mem_vast() { return g_huge; }

// From now on large arrays take huge pages.
void mem_huge() { g_huge = true; }

void mem_busy(bool busy) { g_busy = busy; }

// Gives the Grow room for `most` bytes and returns its start. With wish = 0 a spare block serves if one fits (its used
// pages reach to `have`). Else address space for max(most, wish) bytes; a large one begins `lead` bytes before a
// huge-page boundary. EDGE_B bytes past its `end` may be read.
void* Grow::make(size_t most, size_t wish, size_t lead) {
  if (const Spare s = wish ? Spare{} : spare(up(most, 64), up(most, 64), false); s.p) {
    have = end = s.p + s.n;
    return from = ready = s.p;
  }
  most = up(std::max(most, wish), PAGE_B);
  const bool large = most >= lead + HUGE_B / 2;
  if (large) most = up(most - lead + EDGE_B, HUGE_B) + lead - EDGE_B;  // the readable bytes end with a huge page
  from = have = ready = space(most + EDGE_B, large ? HUGE_B : 0, lead);
  end = ready + most;
  return ready;
}

static bool stuck;  // the system moves no pages: moved() has given up

// Remaps pages of a spare block to address `to`, at most `most` bytes and not past the next huge-page boundary; returns
// the bytes moved, 0 if none. The old addresses stay readable (MREMAP_DONTUNMAP). Where `to` allows it, a whole aligned
// stretch of HUGE_B is taken first. Each move makes further mappings, so their number is bounded.
static size_t moved(char* to, size_t most) {
#ifdef __linux__
  static int moves;
  if (stuck || g_busy || moves > 16000) return 0;
  size_t n = std::min<size_t>(up(to + 1, HUGE_B) - to, most);
  if (n < EDGE_B) return 0;
  Spare s{};
  char* p = nullptr;
  Spares& me = mine();
  for (int k = -1, e = std::min<int>(g_lists, NLIST); k < e && !s.p; k++) {
    Spares& L = k < 0 ? me : g_list[k];
    if (L.most.load(std::memory_order_relaxed) < EDGE_B + PAGE_B || !L.latch.tried()) continue;
    int at = -1;
    for (int i = 0; i < L.ns && n == HUGE_B && at < 0; i++)
      if ((p = up(L.sp[i].p, HUGE_B)) + n <= L.sp[i].p + L.sp[i].n) at = i;
    // else the smallest block that holds all, or the largest
    if (at < 0 && (at = L.best(std::min(n + PAGE_B, L.most.load(std::memory_order_relaxed)))) >= 0)
      p = up(L.sp[at].p, PAGE_B);
    if (at >= 0) s = L.sp[at], L.sp[at] = L.sp[--L.ns], L.count();
    L.latch.unlock();
  }
  if (!s.p || s.n < EDGE_B + PAGE_B) return s.p ? give(s.p, s.n), 0 : 0;
  n = std::min({n, (size_t)(s.p + s.n - p) & ~(PAGE_B - 1), (size_t)(up(p + 1, HUGE_B) - p)});
  // The call fails if the range spans several mappings, and `to` may then be unmapped: map it again and try half.
  const int was = errno;
  while (moves++, mremap(p, n, n, MREMAP_MAYMOVE | MREMAP_FIXED | MREMAP_DONTUNMAP, to) == MAP_FAILED) {
    if (mmap(to, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) ==
        MAP_FAILED)
      run_fail("memory", "out of memory");
    madvise(to, n, MADV_NOHUGEPAGE);
    errno = was;
    if ((stuck = !(n = n / 2 & ~(PAGE_B - 1)))) return give(s.p, s.n), 0;
  }
  // The two ends of the spare block that were not moved stay spare.
  me.latch.lock();
  me.keep(s.p, p - s.p);
  me.keep(p + n, s.p + s.n - p - n);
  me.count();
  me.latch.unlock();
  return n;
#else
  return 0;
#endif
}

// Makes the stretch present up to `upto` (at most `end`), zeroed unless `any` is set. Sources in this order: used pages
// that lie there already or are moved there from spare blocks, fresh pages from the system. A step may pass `end` only
// by what may be read past it.
void Grow::more(const void* upto) {
  while (ready < std::min((char*)upto, end)) {
    // How far to go: a step beyond the request, which grows with the array.
    char* const stop = up(end, PAGE_B) + EDGE_B;
    char* far = std::min(up((char*)upto + std::clamp<size_t>((ready - from) / 2, FIRST_B, STEP_B), PAGE_B), stop);
    // No used pages lie ahead: move some here from spare blocks, further for an array that has grown long where much is
    // spare.
    if (ready >= have) {
      char* to = std::max({far, ready + EDGE_B, ready + std::min<size_t>((ready - from) / 4, mem_spare() / 4)});
      have = ready + moved(ready, std::min(up(to, PAGE_B), stop) - ready);
    }
    // Used pages become ready: all of them if they need not be zero, else cleared as far as the request needs.
    if (char* to = any ? have : std::min(have, up((char*)upto, EDGE_B)); to > ready) {
      if (!any) memset(ready, 0, to - ready);
      ready = to;
      continue;
    }
    // Fresh pages, never past the next huge-page boundary: a huge page if one can start here, else small ones.
    bool big = !((uintptr_t)ready & (HUGE_B - 1)) && stop - ready >= (ptrdiff_t)HUGE_B && (g_try | g_huge);
    if (big && !g_huge) g_latch.lock(), big = PR.now(), g_latch.unlock();
#ifdef __linux__
    big = big && !madvise(ready, HUGE_B, MADV_HUGEPAGE);
#endif
    const size_t n = big ? HUGE_B : std::min(far, up(ready + 1, HUGE_B)) - ready;
    fetch(ready, n, big);
    have = ready += n;
  }
}

// Returns `bytes` fresh bytes, aligned to `align`, with `lead` bytes before them; zero unless `any`. The last `lazy`
// bytes may be left to the first touch.
static char* fresh(size_t lead, size_t bytes, size_t align, size_t lazy, bool any = false) {
  const size_t all = lead + bytes + (align > PAGE_B ? align : up(lead, align) - lead);
  if (lazy >= bytes) {
    char* p = space(all);
#ifdef __linux__
    // very large arrays are used whole
    if (lazy > (g_huge ? DENSE_B : MOST_B)) madvise(p, up(all, PAGE_B), MADV_HUGEPAGE);
#endif
    fetched(all);
    return up(p + lead, align);
  }
  // Pages are moved in where enough lie spare in smaller blocks.
  const bool move = all >= STEP_B && !g_busy && !stuck && mem_spare() >= (all - lazy) / 2;
  if (all <= DENSE_B && !move && (!lazy || PR.cheap() && all <= HUGE_B / 2)) return up(dense(all, all).p + lead, align);
  Grow g;
  g.any = any;
  char* p = (char*)(lazy ? g.make(all, 1) : g.make(all, 1, 0));
  g.upto(p + all - lazy);
  if (!any) g.upto(std::min(p + all, g.have));  // used pages under the lazy part must still be zeroed
  char *e = up(p + all, PAGE_B), *top = std::max(g.ready, g.have);
  if (top > e) give(e, top - e);
  else fetched(e - top);  // counts as fetched; the pages come when they are touched
  return up(p + lead, align);
}

// A stretch to cut blocks from, of at least `need` bytes: a spare block, else fresh memory. Its size grows with what
// the owner has got before.
static Spare slab(size_t need, size_t got) {
  const size_t want = std::max(need = up(need, 64), std::clamp(got / 2 & -PAGE_B, FIRST_B, STEP_B));
  if (const Spare s = spare(need, want, true); s.p) return s;
  if (want <= DENSE_B) return dense(need, want);
  return {fresh(0, want, 64, 0, true), want};
}

// Slow path of take(): [cur, lim) is too short. What is left of it is given back and a new stretch is taken.
static char* more(size_t lead, size_t bytes, size_t align, size_t slack) {
  give(A.cur, A.lim - A.cur);
  const Spare s = slab(lead + bytes + align + slack, A.got);
  A.got += s.n;
  char* p = up(s.p + lead, align);
  A.cur = p + bytes;
  A.lim = s.p + s.n;
  return p;
}

// Bump allocation from [cur, lim): `bytes` bytes aligned to `align`, `lead` free bytes before them, `slack` readable
// bytes after. Not zeroed.
static inline char* take(size_t lead, size_t bytes, size_t align, size_t slack) {
  char* p = up(A.cur + lead, align);
  if (__builtin_expect(p + bytes + slack > A.lim, 0)) p = more(lead, bytes, align, slack);
  else A.cur = p + bytes;
  return p;
}

// A large block, 64-byte aligned, with `lead` bytes before it (both sizes multiples of 64): from the front of the best-fitting spare block, else
// fresh. whole: all of it will be used, so its pages are fetched at once. Otherwise the second half of a fresh block of
// middle size may be left to the first touch. Above MOST the whole block is.
static char* large(size_t lead, size_t bytes, bool zero, bool whole) {
  const size_t MOST = whole ? MOST_B : 8 * HUGE_B;  // larger scratch is often used in part only
  const Spare s = spare(lead + bytes, lead + bytes, false);
  char* p = s.p ? s.p + lead
                : fresh(lead, bytes, 64, bytes > MOST ? bytes : whole || bytes < STEP_B / 2 ? 0 : bytes / 2, !zero);
  if (zero && s.p) memset(p, 0, bytes);
  return p;
}

// A forked process starts with empty lists: a page shared with the parent would be copied at the first write.
static void forked() {
  for (int k = std::min<int>(g_lists, NLIST); k--;) g_list[k].ns = 0, g_list[k].count(), g_list[k].latch.unlock();
  g_lists = 0;
  A = Arena();
  g_large.top = g_ready += g_fetching ? HUGE_B : 0;
  g_fetching = g_busy = false;
  g_latch.unlock();
}

static const int g_forks = pthread_atfork([] { g_latch.lock(); }, [] { g_latch.unlock(); }, forked);

// Returns the whole pages of all spare blocks to the system; the spare lists are emptied.
void mem_shed() {
  for (int k = std::min<int>(g_lists, NLIST); k--;) {
    Spares& L = g_list[k];
    if (!L.latch.tried()) continue;
    for (int i = 0; i < L.ns; i++)
      if (char *a = up(L.sp[i].p, PAGE_B), *e = (char*)((uintptr_t)(L.sp[i].p + L.sp[i].n) & ~(PAGE_B - 1)); e > a)
        madvise(a, e - a, MADV_DONTNEED), g_mem -= std::min<size_t>(e - a, g_mem);
    L.ns = 0;
    L.count();
    L.latch.unlock();
  }
}

static thread_local Pool* t_zone;  // if set, tl_alloc takes from this pool

void tl_zone(Pool* z) { t_zone = z; }

// Per-thread bump allocation, not zeroed. From a pool the blocks are 64-byte aligned and `align` is not read.
void* tl_alloc(size_t bytes, size_t align, size_t slack) {
  return t_zone ? t_zone->get(bytes, slack) : take(0, bytes, align, slack);
}

// An array that will be used whole: 64-byte aligned, size rounded up to 64, all pages fetched at once.
void* full_alloc(size_t bytes, bool zero) {
  bytes = (bytes + 63) & ~(size_t)63;
  if (bytes >= BIG_B) return large(0, bytes, zero, true);
  char* p = take(0, bytes, 64, 0);
  return zero ? memset(p, 0, bytes) : p;
}

// Room for an array of at most `most` bytes, not zeroed (see Lazy). Up to 8 huge pages it comes whole; a larger one, or
// one whose bound is loose, gets address space of its own whose pages come with upto().
void* Grow::lazy(size_t most, bool loose) {
  most = (most + 255) & ~(size_t)63;  // spare bytes for vector access past the end
  any = true;
  if (most > 8 * HUGE_B) return make(most, 1);
  if (loose && most > BIG_B) return make(most, most > STEP_B);
  from = ready = (char*)full_alloc(most, false);
  have = end = ready + most;
  return std::exchange(ready, end);
}

// The pages from `from` up to the last one used become spare, and the Grow is reset.
void Grow::done(void* from) {
  if (char* to = std::max(ready, have); to > (char*)from) give((char*)from, to - (char*)from);
  *this = Grow();
}

// Opens new address space for at least `most` bytes; its pages come with upto() and need not be zero.
void Pool::span(size_t most) {
  base = cur = (char*)make(most, 1);
  any = true;
}

// A block of `bytes` bytes, 64-byte aligned, with `slack` readable bytes after it. If the current stretch has no room,
// it is noted in `was` and a new one is taken, with room for as much slack again; a pool that has grown large goes on
// in address space of its own.
void* Pool::get(size_t bytes, size_t slack) {
  if (bytes + slack > (size_t)(end - cur)) {
    if (base) {
      Was* w = (Was*)take(0, sizeof(Was), 8, 0);
      *w = {base, std::max(ready, have), was};
      was = w;
      got += w->to - w->from;
    }
    if (const size_t need = bytes + 2 * slack + 256; need + got > DENSE_B) span(std::max(need, SPAN_B));
    else {
      const Spare s = slab(need, got);
      from = base = cur = s.p;
      end = have = ready = s.p + s.n;
    }
  }
  char* p = cur;
  cur += (bytes + 63) & ~(size_t)63;
  upto(cur + slack);
  return p;
}

// Keeps the first `bytes` bytes, rounded up to a page; the fetched pages behind them become spare and the stretch grows
// no more.
void Pool::cut(size_t bytes) {
  if (char *to = up(base + bytes, PAGE_B), *z = std::max(ready, have); to < z) give(to, z - to), end = have = ready = to;
}

// All stretches of the pool become spare; the pool is empty again.
void Pool::drop() {
  for (Was* w = was; w; w = w->next) give(w->from, w->to - w->from);
  if (base) give(base, std::max(ready, have) - base);
  *this = Pool();
}

// The pool is empty again; several stretches are exchanged for one that holds as much.
void Pool::again() {
  if (const size_t all = got + (cur - base); was) drop(), get(0, all);
  cur = base;
}

// Zeroed array. Under STEP_B, or where a spare block fits, as full_alloc (zeroing a spare block is cheaper than first
// touches); else fresh memory whose pages all come when they are first touched.
void* big_alloc(size_t bytes) {
  bytes = (bytes + 63) & ~(size_t)63;
  if (bytes < STEP_B) return full_alloc(bytes);
  if (const Spare s = spare(bytes, bytes, false); s.p) return memset(s.p, 0, bytes);
  return fresh(0, bytes, 64, bytes);
}

// For room(): an array of more than FEW and at most OWN bytes grows in place, in address space of its own.
static const size_t FEW = 4 * 4096, OWN = 8 * HUGE_B;

// Scratch that grows: makes room for `bytes` bytes, returns the new address and sets cap. Small arrays are malloc
// blocks (even cap); middle ones grow in place (odd cap = capacity + 1), so that no page is fetched twice; very large
// ones are blocks again. Contents are not kept when the array moves. The pages come when they are touched.
void* room(void* p, size_t& cap, size_t bytes) {
  static thread_local size_t n;
  const size_t want = bytes + 256;  // 256: room for vector access past the end
  const bool own = want > FEW && want <= OWN;
  if (!(cap & 1)) {
    free(p);
    // The starts take different cache lines of a page in turn.
    if (own) p = space(OWN + PAGE_B) + n++ * 13 % 64 * 64, cap = 1;
  } else if (!own) give((char*)p, cap - 1);  // outgrown: its pages become spare
  if (!own) return aligned_alloc(64, cap = (want <= FEW ? std::min(2 * want, FEW) : want + want / 4) & ~(size_t)1);
  char *a = (char*)((uintptr_t)p + cap - 1 & -PAGE_B), *e = up((char*)p + want, PAGE_B);
  fetched(e - a);
  cap = std::min<size_t>(e - (char*)p, OWN) + 1;
  return p;
}

// The malloc family. The HEAD bytes before a block hold its size. Size classes: steps of 16 bytes up to 128, then four
// steps per doubling, with a per-thread list of freed blocks for each. From 256 bytes on a block is 64-byte aligned.
static inline size_t& size_of(void* p) { return *(size_t*)((char*)p - HEAD); }

// The second word of the header holds OURS.
static const size_t OURS = (size_t)0xa11c << 48;
static inline size_t& mark_of(void* p) { return (&size_of(p))[1]; }

// False for a block of the C library: glibc keeps a size below 2^48 in this place.
static inline bool ours(void* p) {
#ifdef __APPLE__
  return !malloc_size(p);
#elif !defined(__GLIBC__)
#error "ours() reads the word before a block, which is safe with the malloc of glibc alone"
#else
  return mark_of(p) == OURS;
#endif
}

// Rounds n up to the size of its class and returns the index of the class.
static inline int class_of(size_t& n) {
  if (n <= 128) {
    n = (n + 15 + !n) & ~(size_t)15;
    return n / 16 - 1;
  }
  const int e = 61 - __builtin_clzll(n - 1);
  n = (((n - 1) >> e) + 1) << e;
  return 4 * e + (n >> e) - 17;
}

// Body of malloc. Requests above 7/8 of BIG_B become large blocks of at least BIG_B bytes with 64 bytes
// before them; others come from the free list of their class, else from take().
static void* block(size_t n) {
  char* p;
  if (n > BIG_B - BIG_B / 8) {
    if (n > PTRDIFF_MAX / 2) return errno = ENOMEM, nullptr;
    p = large(64, n = (std::max(n, BIG_B) + 63) & ~(size_t)63, false, false);
  } else {
    void*& h = A.head[class_of(n)];
    if (h) {
      p = (char*)h;
      h = *(void**)p;
    } else p = take(HEAD, n, n < 256 ? 16 : 64, 0);
  }
  size_of(p) = n;
  mark_of(p) = OURS;
  return p;
}

// Scratch whose start lies `line` cache lines into a page. It is meant to stay: the address returned cannot be passed
// to free(). loose: fresh memory whose pages come when they are touched.
void* placed(size_t line, size_t bytes, bool loose) {
  char* p = loose ? fresh(0, bytes + PAGE_B, 64, bytes + PAGE_B) : (char*)block(bytes + PAGE_B);
  return p + ((64 * line - (uintptr_t)p) & (PAGE_B - 1));
}

extern "C" {
void* malloc(size_t n) { return block(n); }

// The block goes to the lists of the calling thread: large ones to the spare blocks, others to their class.
void free(void* p) {
  if (!p) return;
  if (!ours(p)) return (free)(p);
  size_t n = size_of(p);
  if (n >= BIG_B) return give((char*)p - 64, n + 64);  // with the 64 bytes before it, as in block()
  void*& h = A.head[class_of(n)];
  *(void**)p = h;
  h = p;
}

// Never shrinks a block; a larger one is a new block with the old contents copied.
void* realloc(void* p, size_t n) {
  if (p && !ours(p)) return (realloc)(p, n);
  if (p && n <= size_of(p)) return p;
  void* q = block(n);
  if (p && q) {
    memcpy(q, p, size_of(p));
    free(p);
  }
  return q;
}

// Alignments up to 64 are met by block(), which aligns blocks of 256 bytes or more to 64. Beyond that, fresh memory
// with the header of a large block.
void* memalign(size_t a, size_t n) {
  if (a <= 64) return block(a > 16 ? std::max<size_t>(n, 256) : n);
  n = (std::max(n, BIG_B) + 63) & ~(size_t)63;
  char* p = fresh(64, n, a, 0);
  size_of(p) = n;
  mark_of(p) = OURS;
  return p;
}

void* aligned_alloc(size_t a, size_t n) { return memalign(a, n); }

}

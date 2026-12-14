// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// status.cpp: the report that a run gives of itself, and the reading of the environment settings.
// Every limit that cut work or output lines and every failure gets one line in the status file; the "run"
// line tells the share of the planned work that was done, and the last line ("end") and the exit status tell whether
// the run ended well.
// Notes are kept in a fixed table of atomics. The functions that the guard calls from signal handlers take no lock and
// no heap memory.

#include "stages.h"
#include <csignal>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
enum { NOTES = 128, LINE = 400, WHO = 100 };  // table size: kinds of notes; bytes of a line; bytes of a name in it

// One kind of note, identified by the address of its format text `what` (null: slot free). The texts must outlive the
// run. n[0], n[1]: sums of the two counts over all calls; stage: the stage of the first call; kind: the line's first
// word and a tab.
struct Note {
  std::atomic<const char*> what;
  const char *name, *stage, *who;
  std::atomic<int64_t> n[2];
  const char* kind;
} notes[NOTES];

std::atomic<int> status{0}, ending{0};  // exit status so far (0: ok); 1 once run_end() has started
int fd = -1;  // the open status file, -1 if none

// Writes n bytes to the status file, if it is open, and outside a run of the engine to stderr.
void out(const char* p, size_t n) {
  for (int f : {IN ? -1 : 2, fd})
    if (f >= 0 && write(f, p, n) < 0) {}
}

// Copies at most `most` characters of s (may be null) to p, without a terminator; returns the new end.
char* text(char* p, const char* s, int most) {
  while (s && *s && most--) *p++ = *s++;
  return p;
}

// Formats note x as "kind<TAB>name<TAB>stage: text" with a newline, in at most LINE bytes; returns the new end. In the
// text the first % prints n[0], the second n[1] (negative sums as 0), and $ prints `who`.
char* line(char* p, const Note& x) {
  char* const end = p + LINE - WHO - 24;
  int k = 0;
  p = text(p, x.kind, 8);
  p = text(p, x.name, WHO / 2);
  *p++ = '\t';
  if (x.stage) p = text(p, x.stage, WHO / 2), *p++ = ':', *p++ = ' ';
  for (const char* s = x.what.load(); *s && p < end; s++) {
    if (*s == '$') p = text(p, x.who, WHO);
    else if (*s == '%' && k < 2) {
      char t[24];
      int m = 0;
      uint64_t v = std::max<int64_t>(x.n[k++].load(), 0);
      do t[m++] = '0' + v % 10;
      while (v /= 10);
      while (m) *p++ = t[--m];
    } else *p++ = *s;
  }
  *p++ = '\n';
  return p;
}

// Adds a and b to the note whose text is `what` (compared by address), claiming a free slot without a lock if it is
// new. When the table is full, the last slot takes all further kinds.
void note(const char* name, const char* what, int64_t a, int64_t b, const char* who, const char* kind) {
  if (t_held) return void(*t_held += *kind != 'p');
  for (Note& x : notes) {
    const char* w = x.what.load();
    bool mine = false;
    if (!w && (mine = x.what.compare_exchange_strong(w, what)))
      x.stage = stage_name(), x.who = who, x.kind = kind, x.name = name;
    if (!mine && w != what && &x != notes + NOTES - 1) continue;
    x.n[0] += a;
    x.n[1] += b;
    return;
  }
}

// The chains that mask() has cut, indexed as G.ch at that time: id and the count given to mask_note (0: not cut).
struct Cut {
  const char* id;
  int n;
}* cuts;

int64_t ncut;  // entries of cuts

// What the limits have left out, chain by chain: at most KINDS kinds, each with one count per chain at Chain::parent.
// CHAINS counts are reserved as address space only; pages come when they are touched.
enum { KINDS = 24, CHAINS = 1 << 24 };

struct Kind {
  const char* what;
  uint32_t* n;
} kinds[KINDS];

std::map<std::pair<std::string, std::string>, int64_t> named;  // the same counts keyed by (id text, kind)
std::mutex left_lock;  // guards kinds and named

// Writes v in decimal at p; returns the new end.
char* number(char* p, uint64_t v) {
  char t[24];
  int m = 0;
  do t[m++] = '0' + v % 10;
  while (v /= 10);
  while (m) *p++ = t[--m];
  return p;
}

// Formats "left<TAB>id<TAB>what<TAB>n" with a newline at p; returns the new end.
char* left_line(char* p, const char* id, const char* what, uint64_t n) {
  p = text(text(p, "left\t", 8), id, LINE - 2 * WHO);
  *p++ = '\t';
  p = text(p, what, WHO);
  *p++ = '\t';
  p = number(p, n);
  *p++ = '\n';
  return p;
}

// Weight of each stage in the planned work, in the order of a run; used only for the share on the "run" line.
const struct {
  const char* name;
  float w;
} PLAN[] = {{"front", .30f}, {"pre", .03f},   {"select", .02f}, {"aln", .13f},   {"rows", .03f},  {"fit", .01f},
            {"pol", .10f},   {"walk", .05f},  {"evid", .01f},   {"fin", .12f},   {"final", .06f}, {"close", .03f},
            {"link", .01f},  {"redo", .04f},  {"mend", .015f},  {"more", .005f}, {"mile", .01f},  {"hone", .01f},
            {"own", .07f},   {"hear", .02f},  {"write", .005f}, {"tail", .015f}};

enum { STAGES = sizeof PLAN / sizeof *PLAN };

float left_of[STAGES];  // share (0 to 1) of each stage that was left undone
int reached = -1;  // index of the last stage that has begun

// Index of stage name s in PLAN, or -1; some steps are counted with another stage.
int place(const char* s) {
  if (!s) return -1;
  for (auto [a, b] : {std::pair{"walk+", "walk"},
                      {"thin", "more"},
                      {"widen", "more"},
                      {"cut", "write"},
                      {"place", "tail"},
                      {"units", "front"}})
    if (!strcmp(s, a)) s = b;
  for (int k = 0; k < STAGES; k++)
    if (!strcmp(s, PLAN[k].name)) return k;
  return -1;
}

// Marks a further share of what remains of stage k as undone; repeated calls compound and never pass 1.
void leave(int k, double share) { left_of[k] += (1 - left_of[k]) * std::clamp(share, 0., 1.); }

// Weighted share of the planned work that was done. ended: the run has gone through all its stages; otherwise only the
// stages before the last one begun count.
double share_done(bool ended) {
  double all = 0, done = 0;
  for (int k = 0; k < STAGES; k++)
    all += PLAN[k].w, done += PLAN[k].w * (ended || k < reached ? 1 - std::min(left_of[k], 1.f) : 0);
  return done / all;
}
}

// Supplied by the build: a line on the instruction set that the build took, and the score cutoffs as
// text.
extern "C" const char ss_made[], ss_cutoff[];

// The version word: lists, databases and cutoffs belong together if their words are equal. It must be counted up
// whenever the scale of the score, the own score or the form of a line changes.
extern "C" const char* search_version_word() {
  static char w[LINE];
  char* p = text(w, "score4.own5.line5.cut", WHO);
  *text(p, ss_cutoff, WHO) = 0;
  return w;
}

// Reads environment setting `name`: the index of its value among `words`, or `unset` if it is absent or empty. Any
// other value ends the run at its start (EXIT_START).
static int word(const char* name, std::initializer_list<const char*> words, int unset) {
  const char* e = getenv(name);
  int k = 0;
  if (!e || !*e) return unset;
  for (const char* w : words)
    if (!strcmp(e, w)) return k;
    else k++;
  run_fail("setting", "$ has a value that is none of its words", name, EXIT_START);
}

Settings SET;

// Fills SET from the SS_* environment variables; a malformed value ends the run with EXIT_START.
void settings_read() {
  SET.cap = word("SS_CAP", {"off", "on"}, 1);
  SET.mask = word("SS_MASK", {"off", "on"}, MASK_ON);
  char* to;
  if (const char* e = getenv("SS_KNOWN"); e && *e) SET.known = e;
  if (const char* e = getenv("SS_FROM_SCORE"); e && *e && (SET.from = strtod(e, &to), *to || !std::isfinite(SET.from)))
    run_fail("setting", "$ is no score", "SS_FROM_SCORE", EXIT_START);
}

// Taken over from the status files of child processes (the parts of a database). carried: their
// lines, 0 = notes, 1 = "masked", 2 = "left".
static std::string carried[3];
static double forms;  // share of work done, summed over the children
static bool form_cut, form_machine, joined;  // a child was cut; cut by the machine; `forms` replaces share_done()

// Reads the status file of a child and deletes it: its lines are kept for ours with `form` put before their text, its
// share of work counts 1/of, "masked" lines are kept only if `masks`, the version line is dropped.
void status_carry(const char* path, const char* form, int of, bool masks) {
  joined = true;
  FILE* f = fopen(path, "r");
  char* t = nullptr;
  size_t cap = 0;
  bool told = false;
  for (ssize_t n; f && (n = getline(&t, &cap, f)) > 0;) {
    char* q = strchr(t, '\t');
    char* r = q ? strchr(q + 1, '\t') : nullptr;
    if (!strncmp(t, "run\t", 4) && r)
      // The second field is whole, cut-by-chains or cut-by-machine: its first and last letters tell them apart.
      told = true, forms += atof(r + 1) / of, form_cut |= q[1] == 'c', form_machine |= r[-1] == 'e' && q[1] == 'c';
    else if (!strncmp(t, "masked\t", 7)) carried[1] += masks ? t : "";
    else if (r && strncmp(t, "version\t", 8))
      carried[strncmp(t, "left\t", 5) ? 0 : 2].append(t, r + 1 - t).append(form).append(r + 1);
  }
  if (f) fclose(f);
  form_machine |= !told;  // no "run" line: it was killed before it could report
  unlink(path);
}

// The per-chain counts of kind `what` (compared as text), indexed by Chain::parent; created at first use. When all
// kinds are taken, the last one serves the rest.
uint32_t* left_of(const char* what) {
  std::lock_guard<std::mutex> hold(left_lock);
  for (Kind& k : kinds) {
    if (!k.what) {
      void* m = mmap(nullptr, 4 * CHAINS, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
      if (m == MAP_FAILED) run_fail("memory", "out of memory");
      k.n = (uint32_t*)m;
      k.what = what;
    }
    if (!strcmp(k.what, what) || &k == kinds + KINDS - 1) return k.n;
  }
  return nullptr;
}

// The first n chains have new numbers: the count of chain c moves to to[c], in every kind.
void left_moved(const int32_t* to, int n) {
  for (Kind* k = kinds; k < kinds + KINDS && k->what; k++) {
    const std::vector<uint32_t> was(k->n, k->n + n);
    for (int c = 0; c < n; c++) k->n[to[c]] = was[c];
  }
}

// Adds n to the count of kind `what` for the chain named by the text of its id.
void left_note(const char* what, std::string_view id, int64_t n) {
  std::lock_guard<std::mutex> hold(left_lock);
  named[{std::string(id), what}] += n;
}

// Writes a "left" line to the status file at once instead of at the end of the run.
void left_now(const char* what, std::string_view id, int64_t n) {
  char t[LINE];
  if (fd >= 0 && write(fd, t, left_line(t, std::string(id).c_str(), what, n) - t) < 0) {}
}

// Makes room for the mask records of n chains.
void mask_room(int64_t n) {
  if (IN->brief) return;
  cuts = (Cut*)big_alloc(sizeof(Cut) * (n + 1));
  ncut = n;
}

// Records the count `cut` for chain c, which must lie in G.ch, for its "masked" line; others are ignored.
void mask_note(const Chain& c, int cut) {
  if (const int64_t k = &c - G.ch; k >= 0 && k < ncut) cuts[k] = {c.id, cut};
}

// Notes that this stage has begun.
void work_began(const char* stage) { reached = std::max(reached, place(stage)); }

// The named stage (null: the running one) leaves this share, 0 to 1, of its planned work undone. A name that starts
// with '*' means the running stage and all entries of PLAN behind it.
void work_left(double share, const char* stage) {
  const bool rest = stage && *stage == '*';
  if (int k = place(stage && !rest ? stage : stage_name()); k >= 0) do
      leave(k, share);
    while (rest && ++k < STAGES);
}

// Takes the descriptor that was handed over for the report, or opens <out>.status, truncating what an earlier run left;
// writes the build line and the version line.
void status_open() {
  char path[4200];
  *text(text(path, G.out, 4096), ".status", 8) = 0;
  fd = !G.form ? IN->status : open(path, O_WRONLY | O_CREAT | O_TRUNC | O_APPEND, 0644);
  // A child process for one part starts with empty tables: what the parent has noted is the parent's to report.
  if (G.form) {
    for (Note& x : notes) x.what = x.name = nullptr, x.n[0] = x.n[1] = 0;
    return carried[0].clear(), carried[1].clear(), carried[2].clear(), named.clear(),
           void(forms = form_cut = form_machine = joined = false);
  }
  out(ss_made, strlen(ss_made));
  char* p = text(text(path, "version\t", LINE), search_version_word(), LINE);
  p = text(p, "\tof the scale of the score, the own score, the form of a line and the cutoff\n", LINE);
  out(path, p - path);
}

void limit_note(const char* name, const char* what, int64_t a, int64_t b, const char* who) {
  note(name, what, a, b, who, "limit\t");
}

void path_note(const char* name, const char* what, int64_t a, int64_t b) { note(name, what, a, b, nullptr, "path\t"); }

void info_note(const char* name, const char* what, int64_t a, int64_t b, const char* who) {
  note(name, what, a, b, who, "note\t");
}

// Lines on the time that the run took, into the report that is handed back.
void time_note(const char* p, size_t n) {
  if (write(fd, p, n) < 0) {}
}

// Notes a failure: the run goes on and will end with EXIT_FAILED.
void fail_note(const char* name, const char* what, int64_t a, int64_t b, const char* who) {
  int none = 0;
  status.compare_exchange_strong(none, EXIT_FAILED);
  note(name, what, a, b, who, "failed\t");
}

// Every run ends here: writes the "run" line, all notes, the carried, "masked" and "left" lines and the "end" line,
// then exits. how: exit status (0: that of earlier failures); ended: the run has passed its last stage.
void run_end(int how, bool ended) {
  static thread_local bool mine;
  for (int s : {SIGTERM, SIGINT, SIGHUP}) signal(s, SIG_IGN);
  // Second entry: another thread is writing the end and gets 10 seconds for it, or a fault happened in here.
  if (ending.exchange(1)) {
    if (!mine) sleep(10);
    _exit(EXIT_FAILED);
  }
  mine = true;
  static char all[(NOTES + KINDS + 2) * LINE];
  char* p = all;
  forms_gone();
  bool cut = false;
  for (const Note& x : notes) cut |= x.name && !strcmp(x.name, "cutoff");
  // A run with a memory note whose output file is empty has failed, unless a "cutoff" note was made.
  for (const Note& x : notes)
    if (struct stat f; !how && !cut && x.name && !strcmp(x.name, "memory") && !stat(G.out, &f) && !f.st_size)
      note("empty", "the memory left no line", 0, 0, nullptr, "failed\t"), how = EXIT_FAILED;
  if (!how) how = status.load();
  bool less = how;  // something failed, or a limit cut work or lines
  // machine: memory, disk, a fault or a signal had a say, so the cut may fall otherwise in another run; else it
  // follows the chains and the settings alone.
  bool machine = form_machine;
  // Is there a note with one of these names whose kind starts with this letter ('l' limit, 'f' failed).
  auto said = [](std::initializer_list<const char*> names, char kind) {
    bool y = false;
    for (const Note& x : notes)
      for (const char* s : names) y |= x.name && x.kind[0] == kind && !strcmp(x.name, s);
    return y;
  };
  less |=
      form_cut | said({"memory", "lines", "bytes", "tail", "rows", "work", "files", "names", "blocks", "chains"}, 'l');
  machine |= said({"memory"}, 'l') | said({"memory", "signal", "fault", "chain", "write", "disk", "device"}, 'f');
  // Share of work in thousandths, rounded down; a run that was cut never shows 1.000.
  const int done = std::clamp(int(1000 * (joined ? forms : share_done(ended)) + 1e-6), 0,
                              less ? 999 : 1000);
  p = text(p, !less ? "run\twhole\t" : machine ? "run\tcut-by-machine\t" : "run\tcut-by-chains\t", LINE);
  *p++ = '0' + done / 1000;
  *p++ = '.';
  for (int d = 100; d; d /= 10) *p++ = '0' + done / d % 10;
  p = text(p, "\tof the planned work was done", LINE);
  p = text(p,
           !less     ? "\n"
           : machine ? "; memory, disk or a fault of this run had a say in the cut\n"
                     : "; the cut follows the chains and the settings alone: every run cuts the same\n",
           LINE);
  for (const Note& x : notes)
    if (x.name) p = line(p, x);
  out(all, p - all);
  p = all;
  // From here to the "end" line the output goes to the status file alone, not to stderr.
  auto file = [&](const char* x, size_t n) {
    if (fd >= 0 && write(fd, x, n) < 0) {}
  };
  // Flushes the buffer when it is nearly full, or at the last item.
  auto full = [&](bool last) {
    if (p > all && (last || p > all + NOTES * LINE)) file(all, p - all), p = all;
  };
  for (int k : {0, 1}) file(carried[k].data(), carried[k].size());
  for (int64_t k = 0; k < ncut; k++, full(k == ncut))
    if (cuts[k].n)
      p = text(text(p, "masked\t", LINE), cuts[k].id, LINE - 24), *p++ = '\t', p = number(p, cuts[k].n), *p++ = '\n';
  file(carried[2].data(), carried[2].size());
  if (ended) {
    for (auto& [k, n] : named) p = left_line(p, k.first.c_str(), k.second.c_str(), n), full(false);
    full(true);
  }
  // Counts by chain number: each is set to 0 once printed, so a chain searched in pieces is reported once.
  for (int u = 0, n = ended && kinds->what ? std::max(G.n, G.nall) : 0; u < n; u++, full(u == n))
    for (Kind* k = kinds; k < kinds + KINDS && k->what; k++)
      if (uint32_t& x = k->n[G.ch[u].parent]) p = left_line(p, G.ch[u].id, k->what, x), x = 0;
  p = text(p, how ? "end\tfailed\n" : "end\tok\n", LINE);
  out(all, p - all);
  _exit(how);
}

// Notes a failure and ends the run at once with exit status `how`.
void run_fail(const char* name, const char* what, const char* who, int how) {
  if (t_held) siglongjmp(t_guard_jump->jb, 1);
  note(name, what, 0, 0, who, "failed\t");
  run_end(how, false);
}

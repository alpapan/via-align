// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// sieve.cpp: applies SS_FROM_SCORE (least score) to lines that are already written as text.
// Every decision is made on the text of a line, as a reader of the file would parse it; a line is either written or
// left out, never changed.
// The file also holds the fork handling for the parts of a database and the removal of their temporary files.
// db_fuse.h and db_parts.h are included at the end and share these helpers.

#include "stages.h"
#include <fcntl.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <string_view>
#include <unordered_map>

namespace {
// Parses the decimal text [p, e): optional sign, digits, optional point. With at most 15 characters after the sign, the
// integer and the power of ten are both exact in a double, so the quotient is the number that the text names. Longer or
// other text goes to strtod, which needs a non-numeric character behind the number.
double number(const char* p, const char* e) {
  const char* s = p + (*p == '-' || *p == '+');
  double m = 0, by = 1;
  bool point = false;
  if (e - s > 15) return strtod(p, nullptr);
  for (; s < e; s++)
    if (*s == '.') point = true;
    else if ((uint8_t)(*s - '0') < 10) m = 10 * m + (*s - '0'), by *= point ? 10 : 1;
    else return strtod(p, nullptr);
  return *p == '-' ? -m / by : m / by;
}

// The fields of one output line that the filters read. p is the start of the line, e its end (the newline). A line
// without two tabs gets -infinity for both scores, and its ids stay empty.
struct Line {
  std::string_view a, b;  // ids of the two chains (views into the text); set only with ids
  double score, own;  // printed score; the pair's own score

  Line(const char* p, const char* e, bool ids) {
    const char *t = (const char*)memrchr(p, '\t', e - p), *u = t ? (const char*)memrchr(p, '\t', t - p) : nullptr;
    if (!u) {
      score = own = -HUGE_VAL;
      return;
    }
    // A colon in the field before the last marks it as the blocks: the line has four fields and one score for both.
    if (memchr(u, ':', t - u)) score = own = number(t + 1, e);
    // Otherwise the last two fields are score and own score; a leading "stub:" (5 characters) of the latter is skipped.
    else score = number(u + 1, t), own = number(t + 1 + (t[1] == 's') * 5, e);
    if (ids)
      t = (const char*)memchr(p, '\t', e - p), u = (const char*)memchr(t + 1, '\t', e - t), a = {p, size_t(t - p)},
      b = {t + 1, size_t(u - t - 1)};
  }
};

// Numbers chain ids 0, 1, 2, ... in the order of first appearance. The id texts are copied to tl_alloc memory.
struct Ids {
  std::unordered_map<std::string_view, uint32_t> at;

  // The number of id s; a new id gets the next number.
  uint32_t of(std::string_view s) {
    if (const auto x = at.find(s); x != at.end()) return x->second;
    return at
        .emplace(std::string_view((char*)memcpy(tl_new<char>(s.size() + 1, 1), s.data(), s.size()), s.size()),
                 at.size())
        .first->second;
  }
};

enum { LOT = 1 << 20 };  // bytes of a file that are read at a time

// open() with flags `how`; the run fails if the file cannot be opened.
int opened(const char* path, int how) {
  const int f = open(path, how, 0644);
  if (f < 0) run_fail("read", "cannot open $", path);
  return f;
}

// Calls fn(begin, end) for every line of file `from`, end at its newline. With `put`, the lines for which fn is true
// are written to file `to` at offset *put, which is advanced; `to` may be `from`, since *put never passes the place
// that is read. A line longer than LOT bytes, or a last line without a newline, fails the run.
template <class Fn> void lines(int from, Fn fn, int to = -1, size_t* put = nullptr) {
  static char* buf = (char*)malloc(LOT + 1);  // one shared buffer: not for several threads or nested calls
  size_t at = 0;
  for (ssize_t n; (n = pread(from, buf, LOT, at));) {
    if (n < 0) run_fail("device", "cannot read $", G.out);
    char *p = buf, *q = buf;
    buf[n] = 0;
    for (char* e; (e = (char*)memchr(p, '\n', buf + n - p)); p = e + 1)
      if (fn(p, e) && put) memmove(q, p, e + 1 - p), q += e + 1 - p;
    if (p == buf) run_fail("read", "a line of $ has no end", G.out);
    if (put) {
      if (pwrite(to, buf, q - buf, *put) != q - buf) run_fail("write", "cannot write $", G.out);
      *put += q - buf;
    }
    at += p - buf;
  }
}

enum { SIDE = 64 };  // most parts queried side by side

// path: the temporary files that this process must remove (three for each part, three for all). lends: this process
// lends lines of the table of its database (db_parts.h).
std::string path[3 * SIDE + 3];
bool lends;
pid_t part_at[SIDE];  // running children

// First action of a forked child: it is killed when its parent dies, writes a list `to` and a status file of its own,
// and owns none of the parent's temporary files or children.
void as_child(pid_t parent, const std::string& to) {
  if (prctl(PR_SET_PDEATHSIG, SIGKILL); getppid() != parent) _exit(EXIT_FAILED);
  static std::string out;
  out = std::string(to);
  G.form = true;
  G.out = out.c_str();
  for (auto& x : path) x.clear();
  for (auto& x : part_at) x = 0;
  status_open();
}

// Waits for child p and returns its exit status: 0 on success, EXIT_FAILED if the fork or the wait failed or a signal
// ended it.
int ended(pid_t p) {
  int st = 0;
  if (p < 0 || waitpid(p, &st, 0) != p) st = -1;
  return !st ? 0 : st > 0 && WIFEXITED(st) ? WEXITSTATUS(st) : EXIT_FAILED;
}

void table_lend();
}

// SS_FROM_SCORE on whole lines in memory [p, end): the lines at or above the cutoff are moved to the front. Returns the
// new end.
char* sieve_lines(char* p, char* end) {
  char* q = p;
  for (char* e; p < end; p = e + 1)
    if (e = (char*)memchr(p, '\n', end - p); Line(p, e, false).score >= SET.from)
      memmove(q, p, e + 1 - p), q += e + 1 - p;
  return q;
}

// After the list G.out is written: a part of a database lends the lines of its table.
void sieve_file() {
  table_lend();
}

const char* part_file;  // a half-written list to be removed on failure, or null

// Removes all that a broken run would leave behind: the half-joined list, the running children and the temporary files.
// Also called from a signal handler.
void forms_gone() {
  if (part_file) unlink(part_file);
  // A child may have children and files of its own: after SIGTERM it is polled every 10 ms and gets 2 s to remove them
  // before SIGKILL.
  auto stop = [](pid_t p) {
    const timespec nap{0, 10000000};
    int n = 200;
    if (p > 1)
      for (kill(p, SIGTERM); !waitpid(p, nullptr, WNOHANG); nanosleep(&nap, nullptr))
        if (!n--) kill(p, SIGKILL);
  };
  for (pid_t p : part_at) stop(p);
  for (auto& x : path)
    if (!x.empty()) unlink(x.c_str());
}

// Copies the list `from` to G.out, one line a pair: the one with the higher own score, then the higher score, then the
// earlier one. Memory: 24 bytes a line.
static void best_lines(const char* from) {
  stage("join");

  struct Rec {
    uint64_t pair;  // lesser chain number << 32 | greater one
    int32_t own, score;  // scores in steps of 1e-5
    uint32_t at;  // index of the line
  };

  std::vector<Rec> v;
  Ids id;
  // A score as an integer with five decimals, clamped so that it fits 32 bits.
  auto steps = [](double x) { return (int32_t)std::lrint(std::clamp(x, -2e4, 2e4) * 1e5); };
  const int f = opened(from, O_RDONLY);
  // The file is unlinked at once and stays readable through its descriptor.
  unlink(from);
  lines(f, [&](char* p, char* e) {
    const Line l(p, e, true);
    const uint64_t a = id.of(l.a), b = id.of(l.b);
    v.push_back({std::min(a, b) << 32 | std::max(a, b), steps(l.own), steps(l.score), (uint32_t)v.size()});
    return false;
  });
  std::vector<bool> keep(v.size());
  std::sort(v.begin(), v.end(), [](const Rec& x, const Rec& y) {
    return std::tie(x.pair, y.own, y.score, x.at) < std::tie(y.pair, x.own, x.score, y.at);
  });
  for (size_t i = 0; i < v.size(); i++) keep[v[i].at] = !i || v[i].pair != v[i - 1].pair;
  const int to = opened(G.out, O_WRONLY);
  size_t put = 0, k = 0;
  lines(f, [&](char*, char*) { return keep[k++]; }, to, &put);
  close(f);
  if (close(to)) run_fail("write", "cannot write $", G.out);
}

#include "db_fuse.h"
#include "db_parts.h"

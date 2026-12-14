// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// told.cpp: reads the earlier output lines of SS_KNOWN. Lines between two chains of this run go to G.told.
// What is kept depends on the set of input lines, not on their order.

#include "stages.h"
#include "join.h"
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace {
typedef std::string_view Word;
typedef Ctx::Told Told;

// Calls each(begin, end) for every non-empty line of the file, without its line end (trailing CRs are dropped too).
// Reads piece by piece, so lines of any length and pipes work. Fails the run if the file cannot be opened or read.
template <class F> void lines(const char* path, F each) {
  const int fd = open(path, O_RDONLY);
  std::vector<char> b(1 << 21);  // read buffer; doubles when a line is longer
  size_t has = 0;  // bytes of an unfinished line at the start of b
  if (fd < 0) run_fail("read", "cannot open $", path, EXIT_START);
  for (ssize_t r = 1; r;) {
    if (has + 1 >= b.size()) b.resize(2 * b.size());
    if ((r = read(fd, &b[has], b.size() - has - 1)) < 0) {
      if (errno == EINTR) continue;
      run_fail("device", "cannot read $", path);
    }
    char *p = b.data(), *z = p + has + r;
    if (!r) *z++ = '\n';  // end of file: close a last line that has no newline
    for (char* e; (e = (char*)memchr(p, '\n', z - p)); p = e + 1) {
      char* q = e;
      while (q > p && q[-1] == '\r') q--;
      if (q > p) each(p, q);
    }
    memmove(b.data(), p, has = z - p);
  }
  close(fd);
}

// 64-bit hash of an id, eight bytes at a time, the same as in join.cpp. The result is always odd. Ids are told apart by
// this hash alone.
uint64_t sum(Word s) {
  uint64_t k = s.size();
  for (size_t i = 0; i < s.size(); i += 8) {
    uint64_t w = 0;
    memcpy(&w, s.data() + i, std::min<size_t>(s.size() - i, 8));
    k = (k ^ w) * agg::Tree::MUL;
    k ^= k >> 29;
  }
  return k * agg::Tree::MUL | 1;
}

// Open-addressing hash table from id hashes to consecutive numbers from 0 on, in the order of add().
struct Names {
  // slots: number of the id, -1 = empty; size a power of two
  std::vector<int32_t> t = std::vector<int32_t>(1 << 12, -1);
  std::vector<uint64_t> key;  // hash of each id, by number

  // The slot of hash k: it holds the number of k, or -1 if k is not in the table. Indexed from bit 20 of the hash up.
  int32_t& slot(uint64_t k) {
    size_t i = k >> 20 & t.size() - 1;
    while (t[i] >= 0 && key[t[i]] != k) i = i + 1 & t.size() - 1;
    return t[i];
  }

  // Gives hash k, which must not be in the table yet, the next number and returns it. The table doubles so that it
  // stays at most a quarter full; the run fails at 2^30 ids.
  int32_t add(uint64_t k) {
    slot(k) = key.size();
    key.push_back(k);
    if (4 * key.size() > t.size()) {
      t.assign(2 * t.size(), -1);
      for (size_t i = 0; i < key.size(); i++) slot(key[i]) = i;
    }
    if (key.size() >> 30) run_fail("room", "more chains than the numbers hold");
    return key.size() - 1;
  }
};

inline bool digit(char c) { return uint8_t(c - '0') < 10; }

// Parses all of [p, e) as a finite number into x; false if it is none. Plain decimals of up to 15 characters that end
// in a digit are read directly, everything else by strtod, which needs a byte at e that cannot continue a number.
bool number(const char* p, const char* e, double& x) {
  const char* s = p + (p < e && *p == '-');
  double m = 0, by = 1;
  bool point = false;
  for (; s < e && e - p <= 15; s++)
    if (digit(*s)) m = 10 * m + (*s - '0'), by *= point ? 10 : 1;
    else if (*s == '.' && !point) point = true;
    else break;
  if (s == e && p < e && digit(e[-1])) return x = *p == '-' ? -m / by : m / by, true;
  char* to;
  x = strtod(p, &to);
  return to == e && p < e && std::isfinite(x);
}

// The first two tab-separated fields of an output line: the ids of its chains.
struct Ids {
  Word a, b;
  const char* rest;  // start of the third field, the blocks

  // False unless the line has two non-empty ids, each followed by a tab.
  bool read(const char* p, const char* e) {
    const char *t = (const char*)memchr(p, '\t', e - p), *u = t ? (const char*)memchr(t + 1, '\t', e - t - 1) : nullptr;
    return u && t > p && u > t + 1 && (a = {p, size_t(t - p)}, b = {t + 1, size_t(u - t - 1)}, rest = u + 1, true);
  }
};

// Reads the scores of a line, starting at its blocks field. The own score is the fifth field if there is one. With four
// fields a line of at most two blocks and 16 pairs counts as a short line; else the own score comes from the last three
// digits of the score, or without them it is the own score for which score_alone() gives the printed score.
struct Scores {
  const Joining J = link_par();  // steps and limits of the own score within the digits
  std::vector<float> alone;  // score_alone() at the middle of each step, made on demand
  const char* end;  // end of the blocks field
  float own;  // own score of the pair; not set for a short line
  bool copy, stub;  // copy: the digits mark near copies; stub: a short line

  // [p, e): the line from its blocks on. False if the fields are malformed: no score, or more than five fields.
  bool read(const char* p, const char* e) {
    if (!(end = (const char*)memchr(p, '\t', e - p))) return false;
    const char *s = end + 1, *z = (const char*)memchr(s, '\t', e - s) ?: e;
    double score, x;
    if (!number(s, z, score) || z < e && memchr(z + 1, '\t', e - z - 1)) return false;
    // has: the score has five decimals, of which the last three give the step of the own score. Below zero the steps
    // are counted down from J.pairs - 1.
    const bool has = z - s > 6 && z[-6] == '.' && digit(z[-1]) && digit(z[-2]) && digit(z[-3]);
    int step = has ? z[-3] * 100 + z[-2] * 10 + z[-1] - '0' * 111 : -1;
    if (has && *s == '-') step = J.pairs - 1 - step;
    if ((stub = e - z > 5 && !memcmp(z + 1, "stub:", 5))) return true;
    if (z < e && number(z + 1, e, x)) own = x;
    else {
      int blocks = 0, pairs = 0;
      // Count the blocks and their pairs by the colons of the blocks field.
      for (const char* c = p; (c = (const char*)memchr(c, ':', end - c)); c++)
        blocks++, pairs += std::min(atol(c + 1), 99l);
      if ((stub = blocks <= 2 && pairs <= 16 || !step)) return true;
      for (int k = alone.size(); k < J.pairs * !has; k++) alone.push_back(score_alone(J.lowest + (k + .5) / J.pair));
      own = J.lowest +
            ((has ? step : std::lower_bound(alone.begin(), alone.end() - 1, score) - alone.begin()) + .5) / J.pair;
    }
    // From an own score of J.near on, an odd step marks near copies.
    copy = has && own >= J.near && step & 1;
    return true;
  }
};

// Parses the comma-separated blocks "a-b:n" (1-based) in [p, e) and appends them 0-based to B, with a and b exchanged
// if swap. la, lb: lengths of the two chains. Returns the number of blocks; 0 if the text is malformed; -1 if the
// blocks do not rise in both chains, run past a chain, or number more than 0xfff. On 0 and -1 B is left as it was.
int blocks(const char* p, const char* e, uint32_t la, uint32_t lb, bool swap, std::vector<Blk>& B) {
  const size_t was = B.size();
  uint32_t to[2] = {};  // end of the previous block in each chain
  bool fits = true;
  while (p < e) {
    uint32_t v[3];
    for (int k = 0; k < 3; p++, k++) {
      const char* s = p;
      // Values are clamped at 2^17, so that a number too large for 16 bits fails the length test below and cannot
      // overflow.
      for (v[k] = 0; digit(*p); p++) v[k] = std::min(10 * v[k] + (*p - '0'), 1u << 17);
      if (p == s || *p != "-:,"[k] && (k < 2 || p != e)) return B.resize(was), 0;
    }
    const uint32_t x = v[0] - 1, y = v[1] - 1, n = v[2];
    fits &= v[0] > to[0] && v[1] > to[1] && n && x + n <= la && y + n <= lb;
    to[0] = x + n;
    to[1] = y + n;
    B.push_back({uint16_t(swap ? y : x), uint16_t(swap ? x : y), uint16_t(n)});
  }
  if (fits && B.size() - was <= 0xfff) return B.size() - was;
  return B.resize(was), -1;
}

// Sorts K by pair (a, b) and keeps one line per pair: the one with the highest own score. Ties are broken by the bytes
// of the blocks (in B) and the copy flag, so the choice does not depend on the input order.
void best_of_pair(std::vector<Told>& K, const std::vector<Blk>& B) {
  auto text = [&](const Told& k) { return Word((const char*)&B[k.at], sizeof(Blk) * k.nb); };
  std::sort(K.begin(), K.end(), [&](auto& p, auto& q) {
    return p.a != q.a   ? p.a < q.a
           : p.b != q.b ? p.b < q.b
                        : std::tuple(-p.own, text(p), p.copy) < std::tuple(-q.own, text(q), q.copy);
  });
  K.erase(std::unique(K.begin(), K.end(), [](auto& p, auto& q) { return p.a == q.a && p.b == q.b; }), K.end());
}
}

// SS_KNOWN: fills G.told and G.told_blk, with a < b in every record and blocks numbered as in the files, and reports
// what was taken over or dropped and why.
void told_read() {
  if (!SET.known) return;
  Names id;
  const int n = G.n;
  for (int i = 0; i < n; i++) id.add(sum({G.ch[i].id, (size_t)G.ch[i].idlen}));
  Scores s;
  auto& K = G.told;
  std::vector<Blk> B;  // blocks of the lines in K
  int64_t all = 0, stubs = 0, far = 0;  // counts of lines read and dropped, for the notes
  // Classify every line: malformed, dropped for one of the counted reasons, or taken over (K).
  lines(SET.known, [&](const char* p, const char* e) {
    Ids l;
    all++;
    if (!l.read(p, e)) return fail_note("lines", "% lines of SS_KNOWN are no lines of a list");
    const uint64_t ka = sum(l.a), kb = sum(l.b);
    uint32_t a = id.slot(ka), b = id.slot(kb);  // ~0u: a chain outside the folder
    const bool here = std::max(a, b) < (uint32_t)n;  // both chains are in the folder
    if (!here) return (void)far++;
    if (!s.read(l.rest, e)) return fail_note("lines", "% lines of SS_KNOWN are no lines of a list");
    if (s.stub || ka == kb || s.own < s.J.lowest) return (void)stubs++;
    const bool swap = a > b;
    auto len = [&](uint32_t c) { return G.ch[c].full->L; };
    const int nb = blocks(l.rest, s.end, len(a), len(b), swap, B);
    if (nb <= 0)
      return fail_note(
          "lines", nb ? "% lines of SS_KNOWN do not fit their chains" : "% lines of SS_KNOWN are no lines of a list");
    if (swap) std::swap(a, b);
    K.push_back({(int32_t)a, (int32_t)b, s.own, (uint16_t)nb, s.copy, B.size() - nb});
  });
  best_of_pair(K, B);
  B.resize(B.size() + 32);  // padding: vector loads read past the last block
  G.told_blk.swap(B);
  info_note(
      "known",
      "% of % lines of SS_KNOWN were taken over: whole lines of pairs that this run may print, the best of a pair; they are tested again",
      K.size(), all);
  if (far) info_note("known", "% lines of SS_KNOWN were dropped: one of their chains is not in this run", far);
  if (stubs)
    info_note("known", "% lines of SS_KNOWN were dropped: short lines and lines of a chain with itself tell nothing",
              stubs);
}

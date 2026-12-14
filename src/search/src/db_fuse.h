// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// db_fuse.h: part of sieve.cpp; the last step of a query of a database. A pair keeps one line: the longest of those whose
// own score is close to the best one, with the score of the best one.

#pragma once

// The lines [text, end), one for each pair of chains, in their order.
std::string fuse_lines(const char* text, const char* end) {
  struct Rec {
    uint64_t pair;  // smaller id number << 32 | larger id number
    int32_t own, score;  // own score and score, in units of 1e-5 (steps)
    uint32_t at;  // index of the line
    uint16_t pairs;  // aligned pairs
    uint8_t stub;  // 1 for a short line (last field starts with 's')
  };

  enum { OUT = INT32_MIN };  // marks a line that is not printed

  std::vector<Rec> v;
  Ids id;
  // A score as fixed point in units of 1e-5, clamped to +-2e4 first.
  auto steps = [](double x) { return (int32_t)std::lrint(std::clamp(x, -2e4, 2e4) * 1e5); };
  // Calls fn(start of the line, start of its score, the tab behind the score, the newline).
  auto each = [&](auto fn) {
    for (const char *p = text, *e; p < end; p = e + 1) {
      e = (const char*)memchr(p, '\n', end - p);
      const char* z = (const char*)memrchr(p, '\t', e - p);
      fn(p, (const char*)memrchr(p, '\t', z - p) + 1, z, e);
    }
  };
  each([&](const char* p, const char* s, const char* z, const char* e) {
    const Line l(p, e, true);
    const uint64_t a = id.of(l.a), b = id.of(l.b);
    uint16_t pairs = 0;
    // The length of the line: the sum of the numbers after each ':' between the second id and the score.
    for (const char* c = l.b.end(); (c = (const char*)memchr(c + 1, ':', s - c - 1));) pairs += atoi(c + 1);
    v.push_back({std::min(a, b) << 32 | std::max(a, b), steps(l.own), steps(l.score), (uint32_t)v.size(), pairs,
                 z[1] == 's'});
  });
  std::vector<int32_t> now(v.size(), OUT);  // by line: the score to print
  // Group by pair; within a pair full lines before short ones, then by falling own score and falling score.
  std::sort(v.begin(), v.end(), [](const Rec& x, const Rec& y) {
    return std::tie(x.pair, x.stub, y.own, y.score, x.at) < std::tie(y.pair, y.stub, x.own, x.score, y.at);
  });
  // db.long: the longest line is chosen among those whose own score is within this much of the best.
  const int near = steps(P("db.long", 3));
  for (size_t i = 0, j; i < v.size(); i = j) {
    size_t best = i;
    for (j = i; j < v.size() && v[j].pair == v[i].pair; j++)
      if (!v[j].stub && v[j].own >= v[i].own - near && v[j].pairs > v[best].pairs) best = j;
    now[v[best].at] = v[i].score;
  }
  // The score field has a sign or tens digit, a units digit, two decimals and, except on short lines, three digits that
  // encode the own score; these are kept, and turned to 999 - d if the sign of the score changes, as negative scores
  // count them down.
  std::string out;
  out.reserve(end - text + 64);
  size_t i = 0;
  each([&](const char* p, const char* s, const char* z, const char* e) {
    const int x = now[i++];
    if (x == OUT) return;
    const bool three = z - s > 6 && z[-6] == '.';
    const int w = std::abs(std::clamp(x, -999000, 9990000)) / 1000, had = three ? atoi(z - 3) : 0,
              d = (*s == '-') != (x < 0) ? 999 - had : had;
    const char t[] = {char(x < 0 ? '-' : '0' + w / 1000), char('0' + w / 100 % 10), '.', char('0' + w / 10 % 10),
                      char('0' + w % 10), char('0' + d / 100), char('0' + d / 10 % 10), char('0' + d % 10)};
    out.append(p, s).append(t, three ? 8 : 5).append(z, e + 1);
  });
  return out;
}

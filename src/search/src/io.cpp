// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// io.cpp: fills G.ch with the chains of a run, which the front end hands over (handed.h).

#include "stages.h"
#include "parse.h"

const Handed* IN;

typedef std::string_view SV;

// A chain before it is read: its id and its place in IN.
struct Name {
  SV id;
  size_t at;

  bool operator<(const Name& o) const { return id < o.id; }
};

// The chains of side 0 or 1, sorted by id. The ids are copies, with a zero byte behind them.
static std::vector<Name> names_of(int side) {
  std::vector<Name> v;
  auto add = [&](SV s, size_t at) {
    char* id = (char*)memcpy(tl_new<char>(s.size() + 8, 1), s.data(), s.size());
    id[s.size()] = 0;
    v.push_back({{id, s.size()}, at});
  };
  const size_t n0 = IN->two ? IN->n0 : IN->n;
  for (size_t k = side ? n0 : 0; k < (side ? IN->n : n0); k++) add(IN->id[k], k);
  std::sort(v.begin(), v.end());
  return v;
}

std::vector<std::string> chain_ids() {
  std::vector<std::string> v;
  for (const Name& x : names_of(0)) v.emplace_back(x.id);
  return v;
}

void load() {
  std::vector<Name> names = names_of(0);
  G.n0 = names.size();
  if (G.dir2) {
    // An id that lies on both sides is taken from the first.
    int64_t twice = 0;
    for (const Name& x : names_of(1))
      if (std::binary_search(names.begin(), names.begin() + G.n0, x)) twice++;
      else names.push_back(x);
    if (twice) limit_note("ids", "% ids lie in both folders: they are taken from the first", twice);
  }
  const int n = G.n = G.n_folder = names.size();
  if (n >= P("mem.huge", 40000)) mem_huge();  // mem.huge: chains from which huge pages are used
  G.listed();
  G.ch = (Chain*)full_alloc(sizeof(Chain) * (n + 1));
  for (int i = 0; i < n; i++) {
    G.ch[i].id = names[i].id.data();
    G.ch[i].idlen = names[i].id.size();
    G.ch[i].query = IN->query && IN->query[names[i].at];
  }
  G.only = IN->query;
  // A thread takes up to 32 chains at a time, and fewer where that would leave threads idle.
  parallel(n, std::clamp(n / (8 * G.nthreads), 1, 32), [&](int64_t lo, int64_t hi, int) {
    for (int64_t i = lo; i < hi; i++) {
      Chain& c = G.ch[i];
      if (front_take(c, IN->stored(IN->self, IN->item[names[i].at]))) continue;
      parse(c, IN->chain(IN->self, IN->item[names[i].at]));
      if (!c.L)
        limit_note("files", "% chains could not be read or hold no residue; the first: $", 1, 0, c.id),
            left_note("file", c.id);
      front(c);
    }
  });
  if (lost_n) run_fail("chain", "chains were lost by a fault");
  for (int i = 0; i < n; i++) {
    Chain& c = G.ch[i];
    line_ahead(&G.ch[std::min(i + 32, n - 1)].full);
    if (const Chain* f = G.ch[std::min(i + 16, n - 1)].full) line_ahead(&f->L);
    G.residues += c.full->L;
    G.maxL = std::max(G.maxL, c.full->L);
  }
  G.max_lines = (int64_t)n * (n - 1) / 2 / 10;  // a tenth of the pairs
  // Two folders: the pairs across count only, the tenth rounded up.
  if (G.dir2) G.max_lines = ((int64_t)G.n0 * (n - G.n0) + 9) / 10;
  // out.least: small folders may write this many lines, or all their pairs if these are fewer.
  G.max_lines = std::max(G.max_lines, std::min<int64_t>(G.dir2 ? (int64_t)G.n0 * (n - G.n0) : (int64_t)n * (n - 1) / 2,
                                                        P("out.least", 1000)));
  sort_by_length();
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_told.h: part of lean.cpp; turns the lines of earlier runs given by SS_KNOWN (read by told.cpp) into rows.
// Lines between two chains of this run (G.told) replace the candidates of their pairs: they enter as direct rows
// whose polish counts as done, and are then fitted, tested and scored like every other row.

#pragma once
#include "lean_db.h"

// With SS_KNOWN, moves the candidates that are still to be aligned to the front of v, in their old order, and returns
// their number. A candidate is dropped if its pair has a line in G.told.
static size_t untold(std::vector<Cand*>& v) {
  return !SET.known ? v.size()
                    : std::stable_partition(v.begin(), v.end(), [](const Cand* c) {
                        const Chain &x = G.ch[c->a], &y = G.ch[c->b];
                        const auto [a, b] = std::minmax(x.parent, y.parent);
                        return !std::binary_search(G.told.begin(), G.told.end(), Ctx::Told{a, b}, [](auto& p, auto& q) {
                                 return std::pair(p.a, p.b) < std::pair(q.a, q.b);
                               });
                      }) - v.begin();
}

static int64_t TOLD;  // index in LN of the first row made from G.told

// Appends one row for each line of G.told, from TOLD on and in the order of G.told. Blocks are copied and swapped where
// needed so that l.a is the shorter chain (ties: the lower number). The line worked on and the line written share them.
static void told_rows() {
  auto& K = G.told;
  // Lines of a chain whose coordinate shift p.sh is over 13 are dropped.
  K.erase(std::remove_if(K.begin(), K.end(), [](auto& k) { return std::max(C[k.a].p.sh, C[k.b].p.sh) > 13; }), K.end());
  rows_upto(NL + K.size());
  TOLD = NL;
  for (auto& k : K) {
    Ln& l = LN[NL];
    const bool swap = std::pair(C[k.a].L, k.a) > std::pair(C[k.b].L, k.b);
    Blk* o = room(k.nb);
    took(k.nb);
    put(&l, vi(0));
    put(FN + NL++, vi(0));
    for (uint32_t j = 0; j < k.nb; j++) {
      const Blk& x = G.told_blk[k.at + j];
      o[j] = swap ? Blk{x.b, x.a, x.n} : x;
    }
    l.a = swap ? k.b : k.a;
    l.b = swap ? k.a : k.b;
    l.w = l.o = o;
    l.nw = l.no = k.nb;
    spans(l);
  }
  KEY.resize(NL);
}

// Called after the fit of the told rows: their score is the own score that came with the line, and their polish is
// marked as done (l.got).
static void told_scores() {
  auto& K = G.told;
  for (size_t k = 0; k < K.size(); k++) {
    Ln& l = LN[TOLD + k];
    l.s = K[k].own;
    l.got = 1.5f + GOT * (got_of(l) + SWEPT);
  }
}

// Makes the pages ready for sixteen more rows.
static void lent_rows() {
  rows_upto(NL + 16);
}

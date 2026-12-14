// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// preext.cpp: extends the records of the seed search (G.pl) from their seeds; the kernel is in extb.h.
// This file converts the settings, given in nats, to the integer steps of the row products and runs the kernel in
// parallel over the records.

#include "stages.h"
#include "extb.h"

// Gives the first m records of G.pl the score (score[0..m)) and the ends of an extension of their seeds.
void extend_records(size_t m, uint32_t* score) {
  PreList& R = G.pl;
  int* len = tl_new<int>(G.n);  // length of each unit, indexed by rank
  for (int r = 0; r < G.n; r++) len[r] = R.of[r].len;
  // Converts nats to integer steps of the row products (R.nat nats a step).
  auto steps = [&](double x) { return (int)std::lrint(x / R.nat); };
  const int flat = 65536;  // 16 x 64 x 64, subtracted from the match offset
  // Settings, in nats unless noted: ext.off is added to a match, ext.drop is the drop-off, ext.jump the cost of another
  // diagonal, ext.join that of two seeds; ext.apart: residues between two seeds; ext.rounds: blocks a side; ext.from:
  // nats needed to go on, ext.step: more with each block. Last field: steps of the products per step of R.s.
  const extb::Par p{extb::R * (steps(P("ext.off", -0.16)) - flat),
                    steps(P("ext.drop", 0.64)),
                    steps(P("ext.jump", 1.44)),
                    steps(P("ext.join", 1.6)),
                    (int)P("ext.apart", 16),
                    (int)P("ext.rounds", 6),
                    steps(P("ext.from", 7)),
                    steps(P("ext.step", 3)),
                    R.unit / R.nat};

  enum { SHARE = 4096 };  // records in one parallel chunk

  parallel((m + SHARE - 1) / SHARE, 1, [&](int64_t lo, int64_t hi, int) {
    const size_t o = lo * SHARE;
    extb::extend(p, R.row, len, std::min<size_t>(m, hi * SHARE) - o, R.a + o, R.b + o, R.s + o, R.first + o, R.last + o,
                 score + o);
  });
}

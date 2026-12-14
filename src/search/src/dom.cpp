// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// dom.cpp: turns the output of the domain parser (dom2.h) into the per-chain records, and cuts long chains into pieces
// (cut.h). It fills the likely inserts (Chain::ins) and the likely domains (Chain::unit).
// Results are allocated with tl_alloc and never freed.

#include "stages.h"
#include "dom2.h"
#include "cut.h"

// Fills c.ins from the R.K inserts of the parser: each range shrunk by a margin at both ends, its probability (logistic
// of the parser's score) and the price the alignment pays to step over it.
static void inserts(const d2::Prep& R, Chain& c) {
  static const int pad = (int)P("in.pad", 4);  // residues taken off each end of an insert
  static const float slope = P("in.slope", 2);  // price = -slope * ln(probability)
  c.ins = tl_new<Skip>(R.K);
  for (int k = 0; k < R.K; k++) {
    const float p = 1 / (1 + dm::expf(-R.ins[k].score));
    c.ins[c.nins++] =
        Skip{(uint16_t)(R.pos0[R.ins[k].c] + pad), (uint16_t)(R.pos0[R.ins[k].d] - pad), p, -slope * dm::logf(p)};
  }
}

// The first sufficiently likely and long insert that lies strictly inside unit c, in positions of c: end | length <<
// 16, or 0 if there is none. Inserts are those of the whole chain G.ch[c.top].
uint32_t likely_hole(const Chain& c) {
  static const float sure = P("seed.sure", .04);  // least probability of the insert
  static const int gap = (int)P("seed.gap", 40);  // least length of the insert, residues
  const Chain& t = G.ch[c.top];
  const int o = c.npc ? c.off : 0;  // start of c within the whole chain
  // Units over 4096 residues report no insert.
  if (c.L <= 4096)
    for (int k = 0; k < t.nins; k++)
      if (const Skip& q = t.ins[k]; q.p >= sure && q.d - q.c >= gap && q.c > o && q.d < o + c.L)
        return q.d - o | q.d - q.c << 16;
  return 0;
}

// Makes the Dun record of residues [s,e) of c with belief p, numbered as in the file (mapped through c.orig). small and
// large are its weights as the smaller and as the larger unit of a pair (used by gate.h).
static Dun unit(const Chain& c, int s, int e, float p) {
  // small = exp(sure * p + size * ln(length)); large = exp(other * p).
  static const float sure = P("un.sure", 1.4), size = P("un.size", 1.36), other = P("un.other", 1);
  if (c.orig) s = c.orig[s], e = c.orig[e - 1] + 1;
  return {(uint32_t)s, (uint32_t)(e - s), dm::expf(sure * p + size * dm::logf(e - s)), dm::expf(other * p)};
}

// The domain net from dom2.bin, loaded once; null if c is shorter than d2::MINSEG or longer than d2::MAXRES, or if the
// model file does not have the expected size.
static const d2::Net* net(const Chain& c) {
  static const Blob w = model_file("dom2.bin");
  static const d2::Net* N =
      w.n == sizeof(d2::Model) ? new d2::Net(*(const d2::Model*)w.p) : (model_fits(false, "dom2.bin"), nullptr);
  return c.L >= d2::MINSEG && c.L <= d2::MAXRES ? N : nullptr;
}

static thread_local d2::Scratch T;  // per-thread scratch of the parser

// Cuts a chain of at least cut.from residues into pieces (c.piece, c.npc), from its C-alpha atoms alone (cut.h). Cuts
// in or near a likely insert are dropped; c.npc stays 0 if fewer than two pieces remain.
void cut_chain(Chain& c) {
  static const float dear = P("cut.dear", 1.4);  // extra cost of a cut, added to cut.u0
  static const cut::Par p = {
      (float)P("cut.r", 16),
      {(float)P("cut.u0", -0.24) + dear, (float)P("cut.u1", 1.44), (float)P("cut.u2", 1.6), (float)P("cut.u3", -2.6)},
      (float)P("cut.w", 340),
      (int)P("cut.least", 8),
      (int)P("cut.most", 150)};
  static const int from = (int)P("cut.from", 600);  // shorter chains are not cut
  if (c.L < from) return;
  if (c.L > cut::S * cut::MOST)
    limit_note("length", "% chains are so long that their end is searched in one piece; the first: $", 1, 0, c.id);
  uint16_t at[cut::CAP];  // start positions of the pieces
  const int n = cut::run(p, c.x[A_CA], c.y[A_CA], c.z[A_CA], c.L, at);
  int m = 1;
  // The parts of a domain that hosts a likely insert stay in one piece: a cut is dropped if it lies within `by`
  // residues of an insert with probability of at least `sure` and length of at least `gap`.
  static const float sure = P("cut.sure", .1);
  static const int gap = (int)P("cut.gap", 32), by = (int)P("cut.by", 20);
  for (int k = 1; k < n; k++) {
    auto parts = [&](const Skip& q) { return q.p >= sure && q.d - q.c >= gap && at[k] > q.c - by && at[k] < q.d + by; };
    if (std::none_of(c.ins, c.ins + c.nins, parts)) at[m++] = at[k];
  }
  c.npc = 0;
  if (m < 2) return;
  c.npc = m;
  c.piece = tl_new<Dom>(m);
  at[m] = c.L;
  for (int k = 0; k < m; k++) {
    Dom& d = c.piece[k];
    d = Dom();
    d.nseg = 1;
    d.s[0] = at[k];
    d.e[0] = at[k + 1];
  }
}

// Fills the likely inserts (c.ins) and the likely domains (c.unit) of a chain. c.unit is 64-byte aligned
// and padded with empty entries (n = 0), at least one, to a multiple of four.
void domain_chain(Chain& c) {
  static const int least = (int)P("un.short", 100);  // a shorter chain is a single unit
  // sure: belief of that single unit; bar: log odds of a cut between units; thr: least probability of a unit; in: least
  // probability of an insert, hole: the same as log odds.
  static const float sure = P("un.whole", 0.85), bar = P("un.cut", 2), thr = P("un.least", .3), in = P("in.least", .04),
                     hole = dm::logf(in / (1 - in));
  const d2::Net* N = net(c);
  int n = 0;
  if (c.L > 4096)
    limit_note("residues",
               "% chains are too long for the room of some steps (inserts, guessed domains, pieces); the first: $", 1,
               0, c.id);
  if (c.L < least) (c.unit = tl_new<Dun>(4, 64))[n++] = unit(c, 0, c.L, sure);
  else if (N) {
    d2::Prep R;
    d2::prepare(c, *N, R, T, bar, hole);
    if (R.K) inserts(R, c);
    const d2::Post Q = d2::posterior(R, *N, T, thr);
    if (Q.m >= d2::CAP || R.full)
      limit_note("room", "% chains had more likely domains or inserts than are kept; the first: $", 1, 0, c.id);
    c.unit = tl_new<Dun>((Q.m + 4) & ~3, 64);  // Q.m entries plus terminator, rounded to four
    d2::likely(R, Q, T, [&](int s, int e, float p) { c.unit[n++] = unit(c, s, e, p); });
  } else {
    c.unit = tl_new<Dun>(4, 64);
    if (c.L > d2::MAXRES)
      limit_note("length", "% chains are too long for the search of domains and inserts; the first: $", 1, 0, c.id);
  }
  // Terminate the list and fill it up to a multiple of four entries.
  do c.unit[n] = {};
  while (++n & 3);
}

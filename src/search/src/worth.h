// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// worth.h: part of lean.cpp; what is known about the surroundings of a row (a candidate pair and its alignment).
// It counts how many relatives the aligned stretches of the two chains have so far, and tells whether a likely insert
// lies beside the alignment.
// Each chain is divided into parts of 128 residues; a row belongs to the part that holds the middle of its stretch.
// These values only decide how work is shared out among rows; they never change a score.

#pragma once
#include "lean_pol.h"

namespace {
// W_FIRST, W_LAST: polish of a direct row before the walk and at the end; W_COMP: polish of a composed row. NODE: log2
// of the part size (128 residues). PU: fixed-point steps of a chance (probability 1 = 256). IU: fixed-point steps per
// unit of ln of the odds of an insert.
enum { W_FIRST, W_LAST, W_COMP, NODE = 7, PU = 256, IU = 8192 };

// Fast approximate natural logarithm: the bits of a float, read as an integer, are its logarithm but for a ripple of
// 0.06 (Mitchell, IRE Trans Electron Comput EC-11:512, 1962).
inline VF lnq(VF x) { return vf(sub(as_i(x), vi(0x3f800000))) * vf(0.693147f / (1 << 23)); }

// Fast approximate exp, the inverse of lnq(); arguments below -80 are taken as -80.
inline VF exq(VF x) {
  return as_f(add(vi(0x3f800000), _mm512_cvttps_epi32(greater(x, vf(-80)) * vf((1 << 23) / 0.693147f))));
}

std::vector<uint32_t> MANY;  // by part: sum of the chances of its rows, in units of 1/PU

// Fills the per-chain table D.of: for a chain with a long enough likely insert, ins = its start | end << 16 and l =
// chain length | fixed-point ln odds << 16 (IU steps); at = index of the chain's first part in MANY, which it sizes.
void worth_init() {
  const int gap = P("w.gap", 32);  // least length of an insert that counts, in residues
  const float p0 = P("w.p0", 0.03);  // chance of an insert without any sign of one
  for (int i = 0; i < NC; i++) {
    const Chain& c = G.ch[G.ch[C[i].u0].top];
    // Runs from the last insert to the first, so among the long enough ones the first of the list is kept.
    for (int k = c.nins; k--;)
      if (const Skip& x = c.ins[k]; x.d - x.c >= gap)
        D.of[i].ins = x.c | x.d << 16, D.of[i].l = C[i].L | lrintf(IU * ln(1 + std::min(x.p, 1.f) / p0)) << 16;
  }
  D.of[0].at = 0;
  for (int i = 0; i < NC; i++) D.of[i + 1].at = D.of[i].at + (C[i].L >> NODE) + 1;
  MANY.resize(D.of[NC].at);
}

// Index in MANY of the part that holds the middle of a stretch (start in the low, end in the high 16 bits); at = index
// of the chain's first part.
inline VI node_of(VI at, VI stretch) {
  return add(at, _mm512_srli_epi32(add(vlow(stretch), vhigh(stretch)), NODE + 1));
}

// The same for 16 rows from their transposed heads h; c = 0 for chain A, 1 for chain B. The chain index is shifted by 2
// because an entry of D.of is four dwords.
inline VI node_of(const VI* h, int c) {
  return node_of(pick(&D.of->at, _mm512_slli_epi32(h[HEAD_AT(a) + c], 2)), h[HEAD_AT(a0) + c]);
}

// Chance that a row of score s is a true relative: a logistic curve of slope w.slope, in units of 1/PU.
inline VI chance(VF s) {
  static const float k = P("w.slope", .7);
  return _mm512_cvtps_epi32(vf(PU) * vsigm(vf(k) * s));
}

// Adds the chances of rows to MANY from several threads: each counts apart, and the counts are summed at the end.
struct Crowd {
  std::vector<uint32_t*> of = std::vector<uint32_t*>(G.nthreads);

  // Rows that a thread should take at a time, so that the counts apart stay small beside the rows.
  static int64_t piece() { return std::max<int64_t>(4096, MANY.size()) + 15 & ~15; }

  // Adds the chances of the first n of 16 rows (heads h) to the parts of both their chains.
  void add(int n, const VI* h, int tid) {
    static thread_local Buf b;
    alignas(64) uint32_t u[16], v[16], p[16];
    uint32_t*& to = of[tid];
    if (!to) to = tid ? (uint32_t*)memset(b.get<uint32_t>(MANY.size()), 0, 4 * MANY.size()) : MANY.data();
    put(u, node_of(h, 0));
    put(v, node_of(h, 1));
    put(p, chance(as_f(h[HEAD_AT(s)])));
    for (int k = 0; k < n; k++) to[u[k]] += p[k], to[v[k]] += p[k];
  }

  ~Crowd() {
    for (size_t t = 1; t < of.size(); t++)
      for (size_t i = 0; of[t] && i < MANY.size(); i++) MANY[i] += of[t][i];
  }
};

// Recounts MANY from all current rows, sixteen at a time.
void crowds() {
  std::fill(MANY.begin(), MANY.end(), 0);
  Crowd all;
  parallel_all(NL, Crowd::piece(), Crowd::piece(), [&](int64_t lo, int64_t hi, int tid) {
    for (; lo < hi; lo += 16) {
      VI h[16];
      heads(LN + lo, std::min<int64_t>(hi - lo, 16), h);
      all.add(std::min<int64_t>(hi - lo, 16), h, tid);
    }
  });
}

// Approximate ln of the number of relatives on part u; own = what the pair itself has added (1/PU units), taken off.
inline VF family(VI u, VI own = vi(0)) {
  static const float least = P("w.c", 2);  // added to every count: the least family size
  return lnq(vf(sub(pick(MANY.data(), u), own)) * vf(1.f / PU) + vf(least));
}

// Result of look(), 16 rows a vector. family: ln of the family on the more crowded side; like: share of identical
// residues beyond w.id0, times sqrt(pairs) / 10; host: ln of the odds of an insert beside the line; len: aligned pairs.
struct Look {
  VF family, like, host, len;
};

// Computes Look for 16 rows from their transposed heads h. Call after crowds().
inline Look look(const VI* h) {
  static const float id0 = P("w.id0", .25);
  // w.flank: width of the flank on either side of an insert, in residues; w.on: residues of a flank a line must cover.
  static const int flank = P("w.flank", 200), side = P("w.on", 10);
  const Ends e(h[HEAD_AT(a)], h[HEAD_AT(b)]);
  const VI sa = h[HEAD_AT(a0)], sb = h[HEAD_AT(b0)], own = chance(as_f(h[HEAD_AT(s)]));
  const VF len = vf(vhigh(h[HEAD_AT(len)]));
  // c = the dwords of the chain's D.of entry, x = the row's stretch on it (start | end << 16). Gives the fixed-point ln
  // odds of the insert if the stretch overlaps its flanks by 2 * side residues in all and either covers less than half
  // of the insert or overlaps each flank by side residues; else 0.
  auto host = [](const VI* c, VI x) {
    const VI u = vlow(c[2]), v = vhigh(c[2]), w = vi(flank);
    auto ov = [&](VI a, VI b) { return greater(sub(lesser(vhigh(x), b), greater(vlow(x), a)), vi(0)); };
    const VI l = ov(sub(u, w), u), r = ov(v, add(v, w)), in = ov(u, v);
    return _mm512_maskz_and_epi32(
        _mm512_cmpge_epi32_mask(add(l, r), vi(2 * side)) &
            (_mm512_cmplt_epi32_mask(add(in, in), sub(v, u)) | _mm512_cmpge_epi32_mask(lesser(l, r), vi(side))),
        vhigh(c[1]), vi(4 * IU - 1));
  };
  return {greater(family(node_of(e.a[3], sa), own), family(node_of(e.b[3], sb), own)),
          greater(of_bytes(F_ID, _mm512_and_si512(vhigh(h[HEAD_AT(o) + 1]), vi(255))) - vf(id0), vf(0)) *
              _mm512_sqrt_ps(len) * vf(.1f),
          vf(greater(host(e.a, sa), host(e.b, sb))) * vf(1.f / IU), len};
}

// Bonus for rows to very long chains where work is shared out, as their parts lie far apart: ln of the longer chain's
// length over lg.from residues, held between 0 and lg.top. It never enters a score.
inline VF ramp(VI a, VI b) {
  static const float from = P("lg.from", 700), top = P("lg.top", .35);
  return lesser(greater(lnq(greater(pick(D.L, a), pick(D.L, b)) * vf(1 / from)), vf(0)), vf(top));
}

// What one unit of ramp() adds to ln of the odds of a further try.
inline float ramp_try() { return P("lg.try", 2); }

// Score for ranking where not all rows can be kept or worked on: rows of large families give way, by pu.crowd times ln
// of the family size.
inline VF marked(VF s, VF family) {
  static const float k = P("pu.crowd", 1);
  return s - vf(k) * family;
}
}

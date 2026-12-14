// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xch.h: of two lines (alignments) for one pair of chains, builds the better one stretch by stretch.
// A stretch lies between runs of four or more pairs that both lines share; it has a new side and an old side.
// The value of a line is lDDT x (pairs that fit) x (mean worth of a pair), with lDDT and the own lDDT of a pair after
// Mariani et al., Bioinformatics 29:2722, 2013.
// The columns are the pairs of the stretches, new side and old side. Each column keeps its counts against the line in
// hand; a stretch that changes sides adds the counts of its new pairs and takes off those of its old ones.
// Whether a common pair fits stays as it was on the old line. Points, root tables and tiles are those of tri.h.

#pragma once
#include "tri.h"

namespace xch {
typedef __m512i I;
typedef __m128i Q;
using cpl::Pts;

// Buffer sizes: ST entries in each per-pair array, NT tiles of 16 columns, NW 64-bit words of group bits (a group is
// four consecutive entries), NS stretches, NB blocks of a line.
enum {
  SEP = cpl::SEP,
  MINB = cpl::MINB,
  CAP = 3000,
  ST = CAP + 200,
  NT = ST / 16,
  NW = ST / 256 + 1,
  NS = 64,
  NB = CAP / 8
};

enum { LONG = 128 };  // number of pairs from which on far groups are left out

constexpr float REACH = 18.f;  // a group is near if its middle lies this close to a column (tri.h)

// Worth of a new pair: one that lies k residues beyond the old line is worth 1 - out - slope * k.
struct Par {
  float out, slope;
};

// Totals of a line. A step is one distance threshold of lDDT that a couple keeps (four at most). c1, n1: steps and
// couples counted in A; c2, n2: in B; every couple is counted twice. fit: pairs that fit. n1 = 0: not known.
struct alignas(16) Tot {
  int32_t c1, c2, n2, n1, fit;
};

// A stretch. o0: first pair of its old side; its columns are c0 .. cn (new side) and co .. c1 (old side); lo, hi: the
// residues of A between the two common runs.
struct Str {
  uint16_t o0, c0, cn, co, c1, lo, hi;
};

// Byte shuffle indices for entries a | b << 16. ca, cb: spread the low byte of a, of b over the four bytes of each
// 32-bit lane; ab: gathers the low bytes of a of 16 entries, then those of b, and both once more.
struct alignas(64) Tabs {
  uint8_t ca[64], cb[64], ab[64];

  Tabs() {
    for (int i = 0; i < 64; i++) ca[i] = i & 12, cb[i] = (i & 12) + 2, ab[i] = 4 * (i & 15) + (i >> 3 & 2);
  }
};

static const Tabs TB;

// All buffers of one call. The per-pair arrays hold the pairs of the old line first, then the columns of the stretches.
struct alignas(64) Work {
  int32_t q[5][ST];  // xy, zw of A; xy, zw of B; a | b << 16

  // Counts of the 16 columns of a tile; [0]: steps in A | in B << 16, [1]: couples in B | in A << 16.
  struct {
    I was[2], cur[2], alt[2], all[2];
  } c[NT];

  uint64_t near[NW][NT + 8];  // near[u][t]: bit g = group 64 u + g lies near tile t
  uint8_t sa[ST], sb[ST], last[ST / 4 + 64];  // a, b modulo 256; offset in a group of its last pair
  int8_t sg[ST + 64];  // side of a column: 1 new, -1 old
  uint64_t o[2][NB + 2], pc[2 * NB + 2];  // blocks packed into 64-bit words, filled by run()
  Str s[NS + 1];
  float worth[NS + 1];
  int S, n, sha, shb;  // S: stretches; n: pairs of the result; sha, shb: shifts for cpl::Col
  uint64_t taken;  // bit s: the result takes the new side of stretch s
  float L;  // lDDT of the line returned
#ifdef S128_SSE2
  Q row[ST / 4][19];  // see xch_sse2.h
#endif
};

static inline I ld(const void* p) { return _mm512_load_si512(p); }

static inline I ldu(const void* p) { return _mm512_loadu_si512(p); }

static inline I d32(int x) { return _mm512_set1_epi32(x); }

static inline I w16(int x) { return _mm512_set1_epi16(x); }

// The four bytes at p (any alignment) in every 32-bit lane.
static inline I at32(const void* p) {
  int x;
  memcpy(&x, p, 4);
  return d32(x);
}

#define XCH_FI inline __attribute__((always_inline))
#if SS_NARROW
#include "xch2.h"  // Tile on 256-bit vectors; must give the same results
#else
// A tile of 16 columns and its counts against rows (other pairs), taken four at a time: each 32-bit lane is a column,
// its four bytes the four rows. a, b: residue numbers + SEP - 1 modulo 256, in every byte of the lane. c[0..3]: steps
// in A, steps in B, couples in B, couples in A.
struct Tile {
  cpl::Col A, B;
  I a, b, c[4], r0, r1, k0, k1, pick, one, wide;

  XCH_FI Tile() {
    r0 = ld(tri::TB.root);
    r1 = ld(tri::TB.root + 64);
    k0 = ld(tri::TB.kept);
    k1 = ld(tri::TB.kept + 64);
    pick = ld(tri::TB.pick);
    one = _mm512_set1_epi8(1);
    wide = _mm512_set1_epi8(2 * SEP - 1);
  }

  // Loads the columns 16 t .. 16 t + 15 and clears the counts.
  XCH_FI void load(const Work& w, int t) {
    A.load(w.q[0] + 16 * t, w.q[1] + 16 * t, w.sha);
    B.load(w.q[2] + 16 * t, w.q[3] + 16 * t, w.shb);
    const I x = _mm512_add_epi16(ld(w.q[4] + 16 * t), w16(SEP - 1));
    a = _mm512_shuffle_epi8(x, ld(TB.ca));
    b = _mm512_shuffle_epi8(x, ld(TB.cb));
    for (int i = 0; i < 4; i++) c[i] = _mm512_setzero_si512();
  }

  // Adds the couples of the columns with the pairs r .. r + 3. A couple counts only if its residues lie at least SEP
  // apart (modulo 256) in A and in B. SIGN: each row is weighed by sg (1 new, -1 old), c[0] and c[1] are sums of 32
  // bits and c[2], c[3] signed bytes; else all four are unsigned bytes, and c[0], c[1] saturate.
  template <bool SIGN> XCH_FI void rows(const Work& w, size_t r) {
    const int32_t* p = w.q[0] + r;
    const I ra = _mm512_permutex2var_epi8(r0, A.steps<1>(p, p + ST, pick), r1),
            rb = _mm512_permutex2var_epi8(r0, B.steps<1>(p + 2 * ST, p + 3 * ST, pick), r1),
            o = _mm512_permutex2var_epi8(k0, _mm512_sub_epi8(ra, rb), k1);
    const __mmask64 k = _mm512_mask_cmpge_epu8_mask(_mm512_cmpge_epu8_mask(_mm512_sub_epi8(a, at32(w.sa + r)), wide),
                                                    _mm512_sub_epi8(b, at32(w.sb + r)), wide),
                    ka = _mm512_mask_cmplt_epi8_mask(k, ra, one), kb = _mm512_mask_cmplt_epi8_mask(k, rb, one);
    if (SIGN) {
      const I s = at32(w.sg + r), u = _mm512_maskz_mov_epi8(ka, s), v = _mm512_maskz_mov_epi8(kb, s);
      dpbusd(c[0], o, u);
      dpbusd(c[1], o, v);
      c[2] = _mm512_add_epi8(c[2], v);
      c[3] = _mm512_add_epi8(c[3], u);
    } else {
      c[0] = _mm512_mask_adds_epu8(c[0], ka, c[0], o);
      c[1] = _mm512_mask_adds_epu8(c[1], kb, c[1], o);
      c[2] = _mm512_mask_add_epi8(c[2], kb, c[2], one);
      c[3] = _mm512_mask_add_epi8(c[3], ka, c[3], one);
    }
  }

  // For each column, the four bytes of c[i] added up, plus those of c[i + 1] << 16.
  template <bool SIGN> XCH_FI I sum(int i) {
    I s = _mm512_setzero_si512();
    if (SIGN) dpbusd(s, one, c[i + 1]);
    else dpbusd(s, c[i + 1], one);
    s = _mm512_slli_epi32(s, 16);
    if (SIGN) dpbusd(s, one, c[i]);
    else dpbusd(s, c[i], one);
    return s;
  }

  // The same word for the 32-bit sums c[0], c[1] of rows<true>.
  XCH_FI I signs() { return _mm512_add_epi32(c[0], _mm512_slli_epi32(c[1], 16)); }
};
#endif
// Those of the columns in mask k that fit; x, y: their counts as in Work::c. Own lDDT >= 0.4 is tested in integers as 5
// (sA cB + sB cA) >= 16 cA cB (s steps, c couples, at least 1). The shift by 12 leaves 16 cA in the low half, a signed
// 16-bit factor: this needs cA under 2048 and cB under 4096.
static inline unsigned fits(unsigned k, I x, I y) {
  y = _mm512_max_epu16(y, _mm512_set1_epi16(1));
  x = _mm512_madd_epi16(x, y);
  return k & mask_bits(_mm512_cmpge_epi32_mask(_mm512_add_epi32(x, _mm512_slli_epi32(x, 2)),
                                               _mm512_madd_epi16(y, _mm512_srli_epi32(y, 12))));
}

// Sums the counts of 16 columns (x, y as in Work::c) into the order of Tot: c1, c2, n2, n1.
static inline Q sums(I x, I y) {
  const I u = _mm512_unpacklo_epi32(x, y), v = _mm512_unpackhi_epi32(x, y);
  I s = _mm512_madd_epi16(_mm512_unpacklo_epi16(u, v), w16(1));
  dpwssd(s, _mm512_unpackhi_epi16(u, v), w16(1));
  const __m256i h = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
  return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}

// lDDT of totals in the order of Tot: (c1 / n1 + c2 / n2) / 8, for four thresholds and two directions.
static inline float lddt(Q t) {
  const __m128 z = _mm_cvtepi32_ps(t), l = _mm_div_ps(z, _mm_max_ps(_mm_permute_ps(z, 0xbb), _mm_set1_ps(1)));
  return .125f * _mm_cvtss_f32(_mm_add_ss(l, _mm_movehdup_ps(l)));
}

// Fills Work::near for the G groups and the tiles t0 .. T - 1. A group is near a tile if, in A or in B, the middle of
// its first and last pair lies within REACH of the first or the last column of one of the four groups of the tile.
static inline void near(Work& w, int G, int t0, int T) {
  const I at = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28), low = d32(0xffff),
          reach = d32(-0.5f * REACH * REACH * cpl::UNIT2);
  for (int j = 0; j < G; j += 16) {
    // Sixteen groups at a time. i0, i1: lanes 0 to 7 pick the first pair of eight groups, lanes 8 to 15 their last
    // pair.
    const I e = _mm512_cvtepu8_epi32(_mm_load_si128((const Q*)(w.last + j))),
            i0 = _mm512_mask_add_epi32(at, 0xff00, at, _mm512_shuffle_i64x2(e, e, 0x44)),
            i1 = _mm512_mask_add_epi32(at, 0xff00, at, e);
    I xy[2], zc[2], n[2];
    auto mid = [&](const int32_t* p) {
      const I u = _mm512_permutex2var_epi32(ld(p), i0, ld(p + 16)),
              v = _mm512_permutex2var_epi32(ld(p + 32), i1, ld(p + 48));
      return _mm512_srai_epi16(_mm512_adds_epi16(_mm512_shuffle_i64x2(u, v, 0x44), _mm512_shuffle_i64x2(u, v, 0xee)),
                               1);
    };
    // For A and B: the middles, and minus half their squared norms, in the form that cpl::dist1 takes.
    for (int h = 0; h < 2; h++) {
      xy[h] = mid(w.q[2 * h] + 4 * j);
      const I z = _mm512_and_si512(mid(w.q[2 * h + 1] + 4 * j), low);
      I s = _mm512_madd_epi16(xy[h], xy[h]);
      dpwssd(s, z, z);
      n[h] = _mm512_srai_epi32(_mm512_sub_epi32(_mm512_setzero_si512(), s), 1);
      zc[h] = _mm512_or_si512(z, d32(1 << (16 + (h ? w.shb : w.sha))));
    }
    const __mmask16 in = _bzhi_u32(~0u, std::min(G - j, 16));
    uint16_t* o = (uint16_t*)w.near[j >> 6] + (j >> 4 & 3);
    for (int t = t0; t < T; t++) {
      const int32_t* x = w.q[0] + 16 * t;
      // cpl::dist1 grows as points come closer, so the maxima keep the nearer chain and the nearest of the eight
      // columns.
      auto d = [&](int i) {
        return _mm512_max_epi32(cpl::dist1(n[0], xy[0], zc[0], x + i, x + ST + i),
                                cpl::dist1(n[1], xy[1], zc[1], x + 2 * ST + i, x + 3 * ST + i));
      };
      auto e = [&](int i) {
        return _mm512_max_epi32(_mm512_max_epi32(d(i), d(i + 3)), _mm512_max_epi32(d(i + 4), d(i + 7)));
      };
      _store_mask16((__mmask16*)o + 4 * t, _mm512_mask_cmpgt_epi32_mask(in, _mm512_max_epi32(e(0), e(8)), reach));
    }
  }
}

// Word u (64 bits) of a bit set in which the bits a .. b - 1 are set.
static inline uint64_t bits(unsigned a, unsigned b, unsigned u) {
  return _bzhi_u64(~0ull, std::min(b - std::min(b, 64 * u), 64u)) ^
         _bzhi_u64(~0ull, std::min(a - std::min(a, 64 * u), 64u));
}

// Decides for the S stretches which side the line takes. BIG: any number of columns, and only the groups marked in
// Work::near are compared; else 64 columns at most. tot: the totals of the line; law(worth of all pairs) gives a factor
// of the value.
template <bool BIG, class Law> static inline void choose(Work& w, int S, int M, int n, Tot& tot, Law law) {
  enum { NV = BIG ? NT / 4 + 1 : 1 };

  // tc: tiles of the old line; T: all tiles; G: groups of four pairs of the old line; V: 64-bit words that hold one bit
  // for each column from tile tc on.
  const int tc = (n + 15) >> 4, T = (M + 15) >> 4, G = (n + 3) >> 2, V = BIG ? (T - tc + 3) >> 2 : 1;
  const I zero = _mm512_setzero_si512();
  Tile z;
  // Bit sets over the columns from tile tc on. on: in the line in hand; neu: new side; fit: in the line and fits;
  // tried, fitn: on and fit of the line under trial.
  uint64_t on[NV] = {}, neu[NV] = {}, fit[NV] = {}, tried[NV], fitn[NV];
  // The 16 bits of tile t (counted from tc) in a bit set.
  auto part = [&](const uint64_t* b, int t) { return (unsigned)(uint16_t)(b[BIG ? t >> 2 : 0] >> 16 * (t & 3)); };
  // Word v of the bit set that holds the columns a .. b - 1.
  auto span = [&](unsigned a, unsigned b, int v) {
    return BIG ? bits(a - 16 * tc, b - 16 * tc, v) : _bzhi_u64(~0ull, b - 16 * tc) ^ _bzhi_u64(~0ull, a - 16 * tc);
  };
  // The sign byte w.sg of a column is -1 on an old side (in the line at the start), +1 on a new side, 0 if unused.
  for (int t = 0; t < 4 * V; t += 4) {
    const I s = ldu(w.sg + 16 * (tc + t));
    on[t >> 2] = _cvtmask64_u64(_mm512_movepi8_mask(s));
    neu[t >> 2] = _cvtmask64_u64(_mm512_cmpgt_epi8_mask(s, zero));
  }
  // Packed counts (x, y) of the 16 columns of tile t against the pairs of the old line; BIG reads near groups only.
  auto base = [&](int t, I& x, I& y) __attribute__((always_inline)) {
    if (BIG) {
      x = y = zero;
      for (int u = 0; 64 * u < G; u++) {
        z.load(w, t);
        for (uint64_t k = w.near[u][t] & bits(0, G, u); k; k &= k - 1) z.rows<false>(w, 256 * u + 4 * _tzcnt_u64(k));
        x = _mm512_add_epi32(x, z.sum<false>(0));
        y = _mm512_add_epi32(y, z.sum<false>(2));
      }
    } else {
      z.load(w, t);
      for (size_t r = 0; r < (size_t)n; r += 4) z.rows<false>(w, r);
      x = z.sum<false>(0);
      y = z.sum<false>(2);
    }
  };
  // Totals and fitting pairs of the old line: taken from tot if known there (n1 != 0), else summed over its tiles.
  const bool known = tot.n1;
  Q sum = known ? _mm_load_si128((const Q*)&tot) : _mm_setzero_si128();
  int F = known ? tot.fit : 0;
  for (int t = known ? tc : 0; t < T; t++) {
    I x, y;
    base(t, x, y);
    if (t < tc) {
      const unsigned k = _bzhi_u32(0xffff, std::min(n - 16 * t, 16));
      F += __builtin_popcount(fits(k, x, y));
      sum = _mm_add_epi32(sum, sums(_mm512_maskz_mov_epi32(k, x), _mm512_maskz_mov_epi32(k, y)));
      continue;
    }
    // A tile of stretch columns starts with its counts against the old line. was: these; cur: against the line in hand;
    // all: against the line with every stretch on its new side.
    const int u = t - tc;
    w.c[u].was[0] = w.c[u].cur[0] = w.c[u].all[0] = x;
    w.c[u].was[1] = w.c[u].cur[1] = w.c[u].all[1] = y;
    fit[BIG ? u >> 2 : 0] |= (uint64_t)fits(part(on, u), x, y) << 16 * (u & 3);
  }
  // F0: fitting pairs outside the stretches, which stay as on the old line. na, Ea: pairs and summed worth if every
  // stretch changes sides. L, F, E: lDDT, fitting pairs and summed worth of the line in hand; val: its value.
  int F0 = F, na = n;
  for (int v = 0; v < V; v++) F0 -= __builtin_popcountll(fit[v]);
  const Q sum0 = sum;
  float L = lddt(sum), E = n, Ea = n, val = L * F * law(E);
  uint64_t taken = 0;  // bit s: stretch s is on its new side
  // Each stretch in turn is tried on its new side and stays there if the value of the line rises.
  for (int s = 0; s < S; s++) {
    const Str c = w.s[s];
    uint32_t todo[NT / 32 + 1] = {};  // BIG: tiles (from tc) that this stretch can change
    I tx = zero, ty = zero;  // change of the totals, packed as the counts
    int f = F0;
    uint64_t o[NV], e[NV];  // columns that leave (old side), that enter (new side)
    for (int v = 0; v < V; v++)
      o[v] = span(c.co, c.c1, v), e[v] = span(c.c0, c.cn, v), tried[v] = on[v] ^ o[v] ^ e[v],
      fitn[v] = BIG ? fit[v] : 0;
    // Tile t: signed counts against the columns of the stretch (new side added, old side taken off) give alt = cur +
    // change. As couples are symmetric, the totals change by cur + alt summed over entering columns less that over
    // leaving ones.
    auto tile = [&](int t) __attribute__((always_inline)) {
      z.load(w, tc + t);
      if (BIG)
        for (unsigned u = c.c0 >> 8; 256 * u < c.c1; u++)
          for (uint64_t j = w.near[u][tc + t] & bits(c.c0 >> 2, (c.c1 + 3) >> 2, u); j; j &= j - 1)
            z.rows<true>(w, 256 * u + 4 * _tzcnt_u64(j));
      else {
        size_t r = c.c0;
        do z.rows<true>(w, r);
        while ((r += 4) < c.c1);
      }
      I x = z.signs(), y = z.sum<true>(2);
      w.c[t].all[0] = _mm512_add_epi32(w.c[t].all[0], x);
      w.c[t].all[1] = _mm512_add_epi32(w.c[t].all[1], y);
      const I cx = w.c[t].cur[0], cy = w.c[t].cur[1];
      w.c[t].alt[0] = x = _mm512_add_epi32(x, cx);
      w.c[t].alt[1] = y = _mm512_add_epi32(y, cy);
      const __mmask32 ke = _pdep_u32(part(e, t), 0x55555555) * 3, ko = _pdep_u32(part(o, t), 0x55555555) * 3;
      const I u = _mm512_add_epi32(x, cx), v = _mm512_add_epi32(y, cy);
      tx = _mm512_mask_subs_epi16(tx, ko, tx, u);
      tx = _mm512_mask_adds_epi16(tx, ke, tx, u);
      ty = _mm512_mask_subs_epi16(ty, ko, ty, v);
      ty = _mm512_mask_adds_epi16(ty, ke, ty, v);
      uint64_t& g = fitn[BIG ? t >> 2 : 0];
      g = (BIG ? g & ~(0xffffull << 16 * (t & 3)) : g) | (uint64_t)fits(part(tried, t), x, y) << 16 * (t & 3);
    };
    // BIG: only the tiles with a near group among the columns of the stretch, and the tiles of the stretch itself.
    if (BIG) {
      for (unsigned u = c.c0 >> 8; 256 * u < c.c1; u++) {
        const I m = _mm512_set1_epi64(bits(c.c0 >> 2, (c.c1 + 3) >> 2, u));
        for (int t = 0; t < T - tc; t += 8)
          todo[t >> 5] |= mask_bits(_mm512_mask_test_epi64_mask(_bzhi_u32(255, T - tc - t), ldu(w.near[u] + tc + t), m))
                          << (t & 31);
      }
      for (int t = (c.c0 >> 4) - tc; 16 * (t + tc) < c.c1; t++) todo[t >> 5] |= 1u << (t & 31);
      for (int v = 0; 32 * v < T - tc; v++)
        for (uint32_t k = todo[v]; k; k &= k - 1) tile(32 * v + _tzcnt_u32(k));
    } else
      for (int t = 0; t < T - tc; t++) tile(t);
    for (int v = 0; v < V; v++) f += __builtin_popcountll(fitn[v]);
    const int dn = (c.cn - c.c0) - (c.c1 - c.co);  // change in the number of pairs
    const Q now = _mm_add_epi32(sum, sums(tx, ty));
    // de: change of the summed worth. Value u of the trial: lDDT x pairs that fit x mean worth of a pair x law.
    const float de = dn - w.worth[s], l = lddt(now), u = l * f * (E + de) / std::max(n + dn, 1) * law(E + de);
    na += dn;
    Ea += de;
    // The trial is taken over without a branch: yes is all ones if it is the better line.
    const int64_t yes = -(u > val);
    const __mmask16 k = yes;
    val = std::max(val, u);
    L = _mm_cvtss_f32(_mm_mask_mov_ps(_mm_set_ss(L), k, _mm_set_ss(l)));
    E += _mm_cvtss_f32(_mm_maskz_mov_ps(k, _mm_set_ss(de)));
    F += (f - F) & yes;
    n += dn & yes;
    sum = _mm_mask_mov_epi32(sum, k, now);
    taken |= (1ull << s) & yes;
    for (int v = 0; v < V; v++) on[v] ^= (on[v] ^ tried[v]) & yes, fit[v] ^= (fit[v] ^ fitn[v]) & yes;
    if (!BIG)
      for (int t = 0; t < T - tc; t++)
        _mm512_mask_store_epi32(&w.c[t].cur[0], k, w.c[t].alt[0]),
            _mm512_mask_store_epi32(&w.c[t].cur[1], k, w.c[t].alt[1]);
    else if (yes)
      for (int v = 0; 32 * v < T - tc; v++)
        for (uint32_t k = todo[v]; k; k &= k - 1) {
          const int t = 32 * v + _tzcnt_u32(k);
          w.c[t].cur[0] = w.c[t].alt[0];
          w.c[t].cur[1] = w.c[t].alt[1];
        }
  }
  // If a stretch before the last one stayed old, the line with all stretches new has not been tried yet: its totals are
  // those of the old line plus sign x (all + was) over the columns.
  if (~taken & _bzhi_u64(~0ull, S - 1)) {
    int f = F0;
    Q now = sum0;
    for (int t = 0; t < T - tc; t++) {
      const I x = w.c[t].all[0], y = w.c[t].all[1],
              s = _mm512_cvtepi8_epi16(
                  _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const Q*)(w.sg + 16 * (tc + t)))),
                                      _mm256_setr_epi8(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10,
                                                       10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15)));
      f += __builtin_popcount(fits(part(neu, t), x, y));
      now = _mm_add_epi32(now, sums(_mm512_mullo_epi16(s, _mm512_add_epi32(x, w.c[t].was[0])),
                                    _mm512_mullo_epi16(s, _mm512_add_epi32(y, w.c[t].was[1]))));
    }
    const float l = lddt(now);
    if (l * f * Ea / std::max(na, 1) * law(Ea) > val) L = l, F = f, n = na, sum = now, taken = _bzhi_u64(~0ull, S);
  }
  // Result: lDDT, number of pairs and taken stretches of the chosen line in w, its totals in tot.
  w.L = L;
  w.n = n;
  w.taken = taken;
  _mm_store_si128((Q*)&tot, sum);
  tot.fit = F;
}

// Merges two lines of one pair of chains, was (old) and now (new), stretch by stretch. Returns the number of blocks
// written to out; 0: take the new line as it is; -1: keep the old one. tot holds the totals of the old line on entry
// (n1 = 0: not known) and those of the chosen line afterwards. law(summed worth of all pairs) is a factor of the value.
// Only blocks of MINB pairs or more are read. A, B: the points of the two chains.
template <class Law> static inline int run(Work& w, const Par& P, const Pts& A, const Pts& B, const Blk* was, int nw,
                                           const Blk* now, int nn, Blk* out, Tot& tot, Law law) {
  w.S = 0;
  if (std::max(nw, nn) > NB) return NO_ROOM("xch.h") - 1;
  // io: the lane number in both 16-bit halves of each lane.
  const I io =
              _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), d32(0x10001)),
          zero = _mm512_setzero_si512(), far = d32(INT32_MIN);
#if SS_NARROW
  // Copies m pairs from residue a of A and b of B to the columns from x on (as the form below).
  auto copy = [&](size_t a, size_t b, size_t m, size_t x) __attribute__((always_inline)) {
    const int32_t* const s[4] = {A.xy + a, A.zw + a, B.xy + b, B.zw + b};
    const Y ab = _mm256_add_epi16(_mm512_castsi512_si256(io), cnt::d32(a | b << 16));
    lay(w, x, m, [&](int k, size_t t) { return k < 4 ? cnt::ldu(s[k] + t) : _mm256_add_epi16(ab, cnt::w16(t)); });
  };
#else
  // Copies m pairs from residue a of A and b of B to the columns from x on: w.q[0..3] = points of A and of B (xy, zw),
  // w.q[4] = residue of A | residue of B << 16.
  auto copy = [&](size_t a, size_t b, size_t m, size_t x) __attribute__((always_inline)) {
    I ab = _mm512_add_epi16(io, d32(a | b << 16));
    for (size_t t = 0;; ab = _mm512_add_epi16(ab, d32(0x100010))) {
      const __mmask16 k = _bzhi_u32(~0u, std::min<size_t>(m - t, 16));
      _mm512_mask_storeu_epi32(w.q[0] + x + t, k, ldu(A.xy + a + t));
      _mm512_mask_storeu_epi32(w.q[1] + x + t, k, ldu(A.zw + a + t));
      _mm512_mask_storeu_epi32(w.q[2] + x + t, k, ldu(B.xy + b + t));
      _mm512_mask_storeu_epi32(w.q[3] + x + t, k, ldu(B.zw + b + t));
      _mm512_mask_storeu_epi32(w.q[4] + x + t, k, ab);
      if ((t += 16) >= m) break;
    }
  };
#endif
  // Fills the points of 16 columns from x on with the padding value (xy = 0, zw = INT32_MIN).
  auto pad = [&](size_t x) {
    for (int k = 0; k < 4; k++) _mm512_storeu_si512(w.q[k] + x, k & 1 ? far : zero);
  };
  uint64_t *O = w.o[0], *N = w.o[1], *x = O, *y = N;  // block words of the old and of the new line
  unsigned n = 0;  // pairs of the old line = its columns 0 .. n - 1
  // A block as a word: first residue in A | end in A << 16 | diagonal (b - a, 16 bits) << 32; old line: first column <<
  // 48.
  auto word = [](const Blk& b) { return b.a | (uint64_t)(b.a + b.n) << 16 | (uint64_t)(uint16_t)(b.b - b.a) << 32; };
  for (int i = 0; i < nw; i++) {
    const Blk b = was[i];
    if (b.n < MINB) continue;
    if (n + b.n > CAP / 2) return NO_ROOM("xch.h") - 1;
    *x++ = word(b) | (uint64_t)n << 48;
    copy(b.a, b.b, b.n, n);
    n += b.n;
  }
  for (int i = 0; i < nn; i++) *y = word(now[i]), y += now[i].n >= MINB;
  if (y == N) return -1;
  if (x == O) return tot.n1 = 0;  // no old block: the new line, totals not known
  pad(n);
  const uint64_t *const xe = x, *const ye = y;
  *x = *y = ~0ull >> 32;  // sentinel: a block at residue 0xffff ends both lists
  uint64_t* pc = w.pc;  // pieces of the new line that become columns, see put
  // c0: first column of the stretches. cull: on lines of over LONG pairs old sides start on a group of four columns,
  // and groups that lie far from a tile are left out.
  const unsigned c0 = (n + 15) & ~15, cull = n > LONG ? 3 : 0;
  // S: stretches so far. Of the open stretch: xo first old pair, n0 first column, from first residue of A. xn: next
  // free column; cn: residue of A up to which the new line has been laid.
  unsigned S = 0, xo = 0, xn = c0, n0 = xn, from = 0, cn = (uint16_t)*N;
  // Queues residues cn .. e - 1 of the new line on diagonal d as columns from xn on: residue of A | residue of B << 16
  // | length << 32 | first column << 48.
  auto put = [&](unsigned d, unsigned e) {
    *pc = cn | (uint64_t)(uint16_t)(cn + d) << 16 | (uint64_t)(e - cn) << 32 | (uint64_t)xn << 48;
    pc += e > cn;
    xn += e - cn;
  };
  // Writes the record of the open stretch, its old side being the old pairs xo .. o1 - 1; returns its end column.
  auto close = [&](unsigned o1, unsigned hi) {
    const unsigned co = (xn + cull) & ~cull, c1 = co + o1 - xo;
    w.s[S] = Str{(uint16_t)xo, (uint16_t)n0, (uint16_t)xn, (uint16_t)co, (uint16_t)c1, (uint16_t)from, (uint16_t)hi};
    return c1;
  };
  // Both lists are walked along A without branches (same, ends: all ones or 0). Where two blocks share a diagonal over
  // MINB residues or more, this common run closes the open stretch, if it holds any column, and the next one starts
  // behind the run, on a multiple of four columns. From NS - 1 stretches on, all that follows goes into the last one.
  for (x = O, y = N; x != xe || y != ye;) {
    const uint64_t u = *x, v = *y;
    const unsigned xa = (uint16_t)u, eo = (uint16_t)(u >> 16), en = (uint16_t)(v >> 16), d = (uint16_t)(v >> 32),
                   // at + residue of A = column of the old pair
                   lo = std::max<unsigned>(xa, (uint16_t)v), hi = std::min(eo, en), at = (u >> 48) - xa,
                   same = -(((uint16_t)(u >> 32) == d) & (hi >= lo + MINB) & (S < NS - 1)), ends = -(en <= eo);
    put(d, cn + ((lo - cn) & same));
    const unsigned c1 = close(at + lo, lo);
    S += same & (c1 > n0);
    xn += (((c1 + 3) & ~3) - xn) & same;
    n0 += (xn - n0) & same;
    xo += (at + hi - xo) & same;
    from += (hi - from) & same;
    cn += (hi - cn) & same;
    put(d, cn + ((en - cn) & ends));
    x += eo <= en;
    y -= (int)ends;
    cn += ((uint16_t)*y - cn) & ends;
  }
  const unsigned M = close(n, 0xffff);  // the last stretch runs to the end; M: all columns
  S += M > n0;
  if (!S) return -1;  // the two lines do not differ
  if (M > CAP) return NO_ROOM("xch.h") - 1;
  const bool big = cull || M - c0 > 64;
  const int G = (M + 3) >> 2;
  // With cull there may be unused columns between the sides of a stretch: all are padded first.
  if (cull)
    for (unsigned t = c0; t < M; t += 16) pad(t);
  for (const uint64_t* c = w.pc; c < pc; c++) copy((uint16_t)*c, (uint16_t)(*c >> 16), (uint16_t)(*c >> 32), *c >> 48);
  // Sign bytes of the columns (+1 new side, -1 old side, 0 behind each side); the old side is a copy of the old pairs.
  for (unsigned s = 0; s < S; s++) {
    const Str& c = w.s[s];
    w.worth[s] = 0;
    for (unsigned t = c.c0; t < c.cn; t += 64) _mm512_storeu_si512(w.sg + t, _mm512_set1_epi8(1));
    _mm512_storeu_si512(w.sg + c.cn, zero);
#if SS_NARROW
    for (unsigned t = 0, m = c.c1 - c.co; t < m; t += 16) _mm_storeu_si128((Q*)(w.sg + c.co + t), _mm_set1_epi8(-1));
    lay(w, c.co, c.c1 - c.co, [&](int k, size_t t) { return cnt::ldu(w.q[k] + c.o0 + t); });
#else
    for (unsigned t = 0, m = c.c1 - c.co; t < m; t += 16) {
      const __mmask16 k = _bzhi_u32(~0u, std::min(m - t, 16u));
      _mm_storeu_si128((Q*)(w.sg + c.co + t), _mm_set1_epi8(-1));
      for (int i = 0; i < 5; i++) _mm512_mask_storeu_epi32(w.q[i] + c.co + t, k, ldu(w.q[i] + c.o0 + t));
    }
#endif
    _mm512_storeu_si512(w.sg + c.c1, zero);
  }
  // First residues (a0, b0) and ends (a1, b1) of the old line in A and B.
  const int a0 = (uint16_t)*O, b0 = (uint16_t)(a0 + (*O >> 32)), a1 = (uint16_t)(xe[-1] >> 16),
            b1 = (uint16_t)(a1 + (xe[-1] >> 32));
  // Worth lost by a piece of m pairs whose outermost pair lies f residues beyond the old line: the sum of P.out +
  // P.slope k over k = f, f - 1, ... for min(f, m) pairs.
  auto lost = [&](int f, int m) {
    const int u = std::min(f, m);
    return u * (P.out + P.slope * (f - .5f * (u - 1)));
  };
  // Pieces before the start of the old line are charged to the first stretch, those past its end to the last.
  for (const uint64_t* c = w.pc; c < pc; c++) {
    const int f = std::max<int>(a0 - (uint16_t)*c, b0 - (uint16_t)(*c >> 16));
    if (f <= 0) break;
    w.worth[0] += lost(f, (uint16_t)(*c >> 32));
  }
  for (const uint64_t* c = pc; c-- > w.pc;) {
    const int m = (uint16_t)(*c >> 32), f = std::max<int>((uint16_t)*c + m - a1, (uint16_t)(*c >> 16) + m - b1);
    if (f <= 0) break;
    w.worth[S - 1] += lost(f, m);
  }
  // w.sa, w.sb: the low byte of the residue number in A and in B, one byte a column.
  for (unsigned t = 0; t < M; t += 16) {
    const I p = _mm512_permutexvar_epi8(ld(TB.ab), ld(w.q[4] + t));
    _mm_store_si128((Q*)(w.sa + t), _mm512_castsi512_si128(p));
    _mm_store_si128((Q*)(w.sb + t), _mm512_extracti32x4_epi32(p, 1));
  }
  w.sha = A.sh;
  w.shb = B.sh;
  w.S = S;
  // w.last: the last used column (0 to 3) within each group of four; near() then finds the groups near each tile.
  // Without cull the BIG form takes every group as near.
  if (cull) {
    for (int g = 0; g < G; g += 64) _mm512_store_si512(w.last + g, _mm512_set1_epi8(3));
    w.last[(n - 1) >> 2] = (n - 1) & 3;
    for (unsigned s = 0; s < S; s++) {
      const Str& c = w.s[s];
      w.last[(c.c1 - 1) >> 2] &= c.c1 - 1;
      if (c.cn > c.c0) w.last[(c.cn - 1) >> 2] &= c.cn - 1;
    }
    near(w, G, tot.n1 ? c0 >> 4 : 0, (M + 15) >> 4);
  } else if (big)
    for (int u = 0; 64 * u < G; u++) memset(w.near[u], -1, (M + 15) >> 4 << 3);
#ifdef S128_SSE2
  spread(w, 0, G);
#endif
  if (big) choose<true>(w, S, M, n, tot, law);
  else choose<false>(w, S, M, n, tot, law);
  if (w.taken == _bzhi_u64(~0ull, S)) return 0;
  if (!w.taken) return -1;
  // A mixed line: the old blocks outside the taken stretches, the new ones inside.
  Blk* o = out;
  unsigned ea = 0xffff, ed = 0;  // end in A and diagonal of the last block written
  // Appends the part of a line between residues lo and hi of A, from block word z on; a part that continues the last
  // block written on its diagonal is joined to it.
  auto part = [&](const uint64_t*& z, unsigned lo, unsigned hi) {
    for (;; z++) {
      const unsigned a = std::max<unsigned>((uint16_t)*z, lo), e = std::min<unsigned>((uint16_t)(*z >> 16), hi),
                     d = (uint16_t)(*z >> 32);
      if (e > a) {
        if (a == ea && d == ed) o[-1].n += e - a;
        else *o++ = Blk{(uint16_t)a, (uint16_t)(a + d), (uint16_t)(e - a)};
        ea = e;
        ed = d;
      }
      if ((uint16_t)(*z >> 16) >= hi) break;
    }
  };
  const uint64_t *u = O, *v = N;
  from = 0;
  for (uint64_t k = w.taken; k; k &= k - 1) {
    const Str& c = w.s[_tzcnt_u64(k)];
    part(u, from, c.lo);
    part(v, c.lo, c.hi);
    from = c.hi;
  }
  part(u, from, 0xffff);
  return o - out;
}

#undef XCH_FI
}  // namespace xch

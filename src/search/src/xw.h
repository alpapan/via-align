// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xw.h: one wide refinement step for a line that has already been trimmed. It works like a step of xs.h (Frank & Wolfe,
// Naval Res. Logist. Q. 3:95, 1956), but in a band of 32 diagonals, with the couples of the two chains counted
// separately (lDDT after Mariani et al., Bioinformatics 29:2722, 2013) and with the slopes of the value taken from the
// line itself. The caller decides whether to keep the result (xch.h).
// The band is worked in tiles: a group of four rows (residues of A) by 32 diagonals, held in two vectors of 16
// diagonals; byte x of a vector is diagonal x >> 2, row x & 3. Work, U, ST, SEV and the helpers take, planes, Lay,
// lists and sums come from xs.h. Under SS_NARROW the kernels come from xw2.h instead.

#pragma once
#include "xs.h"

namespace xw {
using namespace xs;
using xs::Work;

// Settings of the step and the lookup tables that init() derives from them.
struct Par {
  // ext: residues taken beyond both ends of the line; gap: residues kept on each side of a long gap (16 more in B);
  // lim: largest difference of diagonals across a gap at which the band runs midway between them; big: number of pairs
  // per factor of thinning of the anchors (see K in run).
  int ext, gap, lim, big;
  // thr, soft: midpoint and width of the logistic curve from own lDDT to fit; mu: weight of the lDDT term; lam:
  // constant gain of a pair; most: limit on the gain for one more pair; open: cost of a gap; stay: bonus for a cell of
  // the present line; out, slope: offset and slope per residue of the penalty beyond the ends of the line.
  float thr, soft, mu, lam, most, open, stay, out, slope;
  // Byte tables indexed by seven bits. ta, tb: binned squared distance to distance code in A and in B; tk: difference
  // of codes to 32 + lDDT thresholds kept; lc, ln, ex: logarithms of counts and the way back, for a quotient; tf: own
  // lDDT x 128 to fit in steps of 1/U. sk, lane: column offset and diagonal of each byte of a tile.
  alignas(64) uint8_t ta[128], tb[128], tk[128], lc[128], ln[128], ex[128], tf[128], sk[64], lane[64];
  int16_t io[128];  // 0..127 in the order that a 16-to-8-bit pack puts right
  uint8_t hole[2 * ST];  // 255 where two places are under cpl::SEP apart, centre ST
#if SS_NARROW
  // For the form in xw2.h: the tables in pieces of sixteen entries, filled by init2().
  alignas(32) uint8_t ca[6][32], cb[8][32], cl[8][32], cc[8][32], cx[7][32], cf[8][32], wf[2][32], wk[32];
  int from;
  void init2();
#endif
  // Distance codes are a sixth of an Angstrom. N: codes of near distances; RING: codes of the ring beyond them that A
  // keeps; H: the last lDDT threshold (4 A) in codes; C: offset of the codes of A, so that code A - code B stays
  // positive; KL: steps per unit of natural logarithm in lc, ln, ex; OFF: the zero of that scale.
  enum { N = 64, RING = 9, H = 24, C = N + H + 1, KL = 36, OFF = 55 };

  // Fills the tables; thr and soft must be set before.
  void init() {
    const float step = 512 / cpl::UNIT2;
    for (int t = 0; t < 128; t++) {
      // t is a bin of squared distance as rows_of() makes it; d is the distance in codes, with cpl::RAD at code N.
      const float d = 6 * (sqrtf((t + .375f) * step) - cpl::RAD) + N;
      const bool near = t < cpl::NEAR;
      auto code = [&](float o) {
        const int c = floorf(d + o);
        return near ? std::min(std::max(c, 0), N - 1) : std::max<int>(c, N);
      };
      ta[t] = code(0) < N + RING ? C + code(0) : 0;  // 0: beyond the ring, no couple
      // half a code off: thresholds fall between two differences
      tb[t] = t < 127 ? std::min<int>(code(.5f), N + H) : N + H;
    }
    // Number of the four lDDT thresholds (0.5, 1, 2, 4 A) that a difference of d codes stays under.
    auto kept = [](int d) {
      int s = 0;
      for (double t : {.5, 1., 2., 4.}) s += fabs(d + .5) < 6 * t;
      return s;
    };
    for (int x = 0; x < 128; x++) {
      // tk: low five bits count thresholds kept, 32 counts the couple; index 0 means no couple. ex gives 32 x
      // thresholds / couples, which is own lDDT x 128, at most 127.
      tk[x] = x ? 32 + (x >= C - H && x < C + H ? kept(x - C) : 0) : 0;
      lc[x] = lrintf(OFF + KL * dm::logf(x ? 2 * x + .5f : .25f));
      ln[x] = lrintf(KL * dm::logf(std::max(x, 1)));
      ex[x] = std::min(127l, lrintf(32 * dm::expf((x - OFF) / (float)KL))) * (x > 5);
      tf[x] = lrintf(U / (1 + dm::expf((thr - (x + .25f) / 128) / soft)));
      io[x] = (x & 64) | (x & 7) | (x & 24) << 1 | (x & 32) >> 2;
    }
    for (int x = 0; x < 64; x++) lane[x] = x >> 2, sk[x] = (x >> 2) + (x & 3);
    for (int x = 0; x < 2 * ST; x++) hole[x] = abs(x - ST) < cpl::SEP ? 255 : 0;
#if SS_NARROW
    init2();
#endif
  }
};
#if SS_NARROW
#include "xw2.h"
#else
// Writes, for the n anchors (positions w.pi in A or w.pj in B), rows of distance codes to the N x 64 points from chunk
// c on. Points too near in the chain get the code for no couple (0 in A, 255 in B). A row holds the chunks of B, then
// those of A. For A, w.ga also gets a bit for each group of four points that has any couple.
template <int N, bool ISA> static inline void rows_of(Work& w, const Par& P, int c, int n) {
  const uint8_t *tab = ISA ? P.ta : P.tb, *hole = P.hole + ST + 64 * c;
  const V t0 = ld(tab), t1 = ld(tab + 64);
  V p[N][6];
  const uint16_t* at = ISA ? w.pi : w.pj;
  const int16_t *xy = (const int16_t*)(ISA ? w.xa : w.xb)[0], *zw = (const int16_t*)(ISA ? w.xa : w.xb)[1];
  for (int u = 0; u < N; u++)
    for (int d = 0; d < 6; d++) p[u][d] = (ISA ? w.pa : w.pb)[c + u][d];
  const int stride = w.stride, gs = w.gs;
  uint8_t* o = w.rows + stride + 64 * (c + (ISA ? w.nb : 0));
  for (int k = 0; k < n; k++, o += stride) {
    const size_t i = at[k];
    const V x = w16(xy[2 * i]), y = w16(xy[2 * i + 1]), z = w16(zw[2 * i]);
#pragma GCC unroll 3
    for (int u = 0; u < N; u++) {
      V d[2];
#pragma GCC unroll 2
      for (int h = 0; h < 2; h++) {
        // Squared distance in 16-bit fixed point, saturated, then packed to seven bits as the index of the table.
        const V a = _mm512_sub_epi16(p[u][h], x), b = _mm512_sub_epi16(p[u][2 + h], y),
                e = _mm512_sub_epi16(p[u][4 + h], z);
        d[h] =
            _mm512_srli_epi16(_mm512_adds_epu16(_mm512_add_epi16(_mm512_mulhrs_epi16(a, a), _mm512_mulhrs_epi16(b, b)),
                                                _mm512_mulhrs_epi16(e, e)),
                              2);
      }
      const V f = _mm512_permutex2var_epi8(t0, _mm512_packs_epi16(d[0], d[1]), t1), h = ldu(hole - i + 64 * u),
              r = ISA ? _mm512_andnot_si512(h, f) : _mm512_or_si512(h, f);
      st(o + 64 * u, r);
      if (ISA) _store_mask16((__mmask16*)&w.ga[(c + u) * gs + k], _mm512_test_epi32_mask(r, r));
    }
  }
}

// Runs rows_of() over all nch chunks of a chain, two or three chunks at a time.
template <bool ISA> static inline void part(Work& w, const Par& P, int nch, int n) {
  int c = 0;
  for (; nch - c > 3 || nch - c == 2; c += 2) rows_of<2, ISA>(w, P, c, n);
  if (nch - c == 3) rows_of<3, ISA>(w, P, c, n);
  else if (nch - c == 1) rows_of<1, ISA>(w, P, c, n);
}

// Lookup in a table of 128 bytes; only the low seven bits of each index byte are read.
static inline V look(const void* t, V i) { return _mm512_permutex2var_epi8(ld(t), i, ld((const V*)t + 1)); }

static inline V add(V a, V b) { return _mm512_adds_epu8(a, b); }

static inline V sub(V a, V b) { return _mm512_subs_epu8(a, b); }

// Counts the couples of every cell of the band against the anchors. keep gets six vectors a group, three for each half
// of the tile: fit, mean thresholds kept / 2, mean couples (means over the two chains). s gets the negated sums over
// the cells of the present line: thresholds and couples near in A, the same near in B, fit.
static inline void count(Work& w, const Par& P, V* keep, V* s) {
  const V zero = _mm512_setzero_si512(), k0 = ld(P.tk), k1 = ld(P.tk + 64), na = b8(Par::C + Par::N), nb = b8(Par::N),
          low = b8(31), top = _mm512_set1_epi64(0x20408000ull << 32);
  const char *const o = (const char*)&w, *l = (const char*)w.list;
  V s0 = zero, s1 = zero, s2 = zero, s3 = zero, s4 = zero;
  for (int g = 0; g < w.ng; g++, keep += 6) {
    const uint8_t *pa = w.rows + 64 * w.nb + 4 * g, *pb = w.rows + w.c1[g];
    V sk[2], c1[2] = {zero, zero}, c2[2] = {zero, zero}, n1[2] = {zero, zero};
    sk[0] = _mm512_add_epi32(ld(P.sk), d32(w.so[g]));
    sk[1] = _mm512_add_epi8(sk[0], b8(16));
    // Seven anchors at a time: a byte then holds at most 28 thresholds in its low five bits and 7 couples in the upper
    // three. t counts the couples that are near in A, v those that are near in B.
    for (const char* e = o + w.end[g]; l != e; l += 2 * SEV) {
      V t[2] = {zero, zero}, v[2] = {zero, zero};
#pragma GCC unroll 7
      for (int u = 0; u < SEV; u++) {
        const size_t i = ((const uint16_t*)l)[u];
        // list entries are row offsets in units of 8 bytes
        const V a = d32(*(const int*)(pa + 8 * i)), r = ldu(pb + 8 * i);
        const __mmask64 ka = _mm512_cmplt_epu8_mask(a, na);
        for (int h = 0; h < 2; h++) {
          const V b = _mm512_permutexvar_epi8(sk[h], r), x = _mm512_permutex2var_epi8(k0, sub(a, b), k1);
          t[h] = _mm512_mask_add_epi8(t[h], ka, t[h], x);
          v[h] = _mm512_mask_add_epi8(v[h], _mm512_cmplt_epu8_mask(b, nb), v[h], x);
        }
      }
      for (int h = 0; h < 2; h++)
        c1[h] = add(c1[h], _mm512_and_si512(t[h], low)), c2[h] = add(c2[h], _mm512_and_si512(v[h], low)),
        // the affine step moves the upper three bits down
        n1[h] = _mm512_add_epi8(n1[h], _mm512_gf2p8affine_epi64_epi8(t[h], top, 0));
    }
    // Couples near in B, by column: the column totals less a window of the prefix sums round this group (offsets w.qo).
    const V b = _mm512_add_epi8(_mm512_sub_epi8(ldu(w.tot + 64 + w.c1[g]), ldu(pb + w.qo[g + 5])), ldu(pb + w.qo[g])),
            e = d32(*(const int*)(w.e + 4 * g));
    for (int h = 0; h < 2; h++) {
      const V n2 = _mm512_permutexvar_epi8(sk[h], b);
      // Own lDDT x 128 as exp(log thresholds - log couples). Shifting bytes as 16-bit words is safe here, since look()
      // ignores the top bit of an index.
      auto own = [&](V c, V n) { return look(P.ex, sub(look(P.lc, _mm512_srli_epi16(c, 1)), look(P.ln, n))); };
      const V f = look(P.tf, _mm512_srli_epi16(_mm512_add_epi8(own(c1[h], n1[h]), own(c2[h], n2)), 1)),
              // -1 on cells of the present line: dpbusd subtracts
              on = _mm512_movm_epi8(_mm512_cmpeq_epi8_mask(e, _mm512_add_epi8(ld(P.lane), b8(16 * h))));
      keep[3 * h] = f;
      keep[3 * h + 1] = _mm512_srli_epi16(_mm512_avg_epu8(c1[h], c2[h]), 1);
      keep[3 * h + 2] = _mm512_avg_epu8(n1[h], n2);
      dpbusd(s0, c1[h], on);
      dpbusd(s1, n1[h], on);
      dpbusd(s2, c2[h], on);
      dpbusd(s3, n2, on);
      dpbusd(s4, f, on);
    }
  }
  s[0] = s0;
  s[1] = s1;
  s[2] = s2;
  s[3] = s3;
  s[4] = s4;
}

// Gains of the cells and the dynamic programme over the band, as in xs.h. w.kc: 0 1 table for the worth of thresholds
// kept, 2 3 for that of couples, 4 constant gain of a pair (biased by 128), 5 bonus for the present line. PB: bits of a
// cell index; sh: right shift of gains; opens: gap cost in packed form. Returns the packed value of the best path end.
// A value packs score << (PB + 1), a flag at bit PB that marks arrival over a gap, and in the low PB bits a cell index
// (row * 32 + diagonal, rows from 1). w.Y keeps a value for every cell for the traceback.
static inline int path(Work& w, const Par& P, const V* keep, int PB, int sh, int opens) {
  const V zero = _mm512_setzero_si512(), *kc = w.kc, hi = d32(-(2 << PB)), NO = d32(-(1 << 30)), open = d32(opens),
          io = iota32(), l15 = d32(15), l31 = d32(31), one = d32(1),
          g0 = _mm512_setr_epi32(0, 1, 2, 3, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11), g1 = _mm512_min_epi32(io, d32(7)),
          g2 = _mm512_min_epi32(_mm512_add_epi32(io, one), l15);
  const __m128i dn = _mm_cvtsi32_si128(sh), up = _mm_cvtsi32_si128(PB + 1);
  V A[3][2] = {{NO, NO}, {NO, NO}, {NO, NO}}, G[2] = {zero, zero}, X[2] = {NO, NO},
    id[2] = {_mm512_add_epi32(io, d32(32)), _mm512_add_epi32(io, d32(48))}, *Y = w.Y + 2;
  for (int g = 0; g < w.ng; g++, keep += 6) {
    V c[4][2], O[4][2], x[2];
    // Gain of each cell in saturating bytes, less the larger of its row and column penalties; then, for each diagonal,
    // running sums over rows 0..r of the tile, scaled into the score field.
    {
      const V s0 = _mm512_add_epi32(ld(P.sk), d32(w.so[g])), cp = ldu(w.colp + 64 + w.c1[g]),
              rp = d32(*(const int*)(w.rowp + 4 * g)), e = d32(*(const int*)(w.e + 4 * g));
      for (int h = 0; h < 2; h++) {
        const V u = look(kc, keep[3 * h + 1]), v = look(kc + 2, keep[3 * h + 2]);
        V s = sub(add(add(keep[3 * h], kc[4]), sub(u, v)), sub(v, u));
        s = _mm512_mask_adds_epu8(s, _mm512_cmpeq_epi8_mask(e, _mm512_add_epi8(ld(P.lane), b8(16 * h))), s, kc[5]);
        s = _mm512_xor_si512(sub(s, _mm512_max_epu8(rp, _mm512_permutexvar_epi8(_mm512_add_epi8(s0, b8(16 * h)), cp))),
                             b8(128));
        for (int r = 0; r < 4; r++) {
          V t = zero;
          dpbusd(t, d32(0x1010101u >> 8 * (3 - r)), s);
          c[r][h] = _mm512_sll_epi32(_mm512_sra_epi32(t, dn), up);
        }
      }
    }
    // The band of this group lies w.sh[g] diagonals from that of the last one: the state vectors are shifted to match,
    // and lanes that come from outside the band get NO.
    {
      V a[3][2], y[2], f[2], n[2];
      for (int h = 0; h < 2; h++) {
        const V at = _mm512_add_epi32(_mm512_add_epi32(io, d32(16 * h)), d32(w.sh[g]));
        const __mmask16 in = _mm512_cmple_epu32_mask(at, l31), k1 = _mm512_cmpge_epi32_mask(at, zero),
                        k2 = _mm512_cmpge_epi32_mask(at, d32(-1));
        auto move = [&](const V* v, V i, __mmask16 k) {
          return _mm512_mask2_permutex2var_epi32(v[0], _mm512_mask_mov_epi32(NO, k, i), k, v[1]);
        };
        for (int r = 0; r < 3; r++) a[r][h] = move(A[r], at, in);
        y[h] = move(X, at, in);
        f[h] = move(G, _mm512_min_epi32(at, l31), k1);
        n[h] = move(G, _mm512_min_epi32(_mm512_add_epi32(at, one), l31), k2);
      }
      for (int h = 0; h < 2; h++) {
        for (int r = 0; r < 3; r++) O[r][h] = a[r][h];
        X[h] = y[h];
        O[3][h] = _mm512_add_epi32(f[h], open);
        G[h] = n[h];
      }
    }
    // Row by row: a diagonal goes on or is entered over a gap; the best path ends are spread to higher diagonals.
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++, Y += 2) {
      for (int h = 0; h < 2; h++) {
        Y[h] = _mm512_max_epi32(X[h], O[r][h]);
        X[h] = _mm512_max_epi32(X[h], _mm512_ternarylogic_epi32(O[r][h], hi, id[h], 0xea));
        V t = _mm512_ternarylogic_epi32(_mm512_add_epi32(X[h], c[r][h]), hi, id[h], 0xea);
        id[h] = _mm512_add_epi32(id[h], d32(32));
        // Inclusive prefix maximum over the sixteen lanes.
        t = _mm512_max_epi32(t, _mm512_shuffle_epi32(t, (_MM_PERM_ENUM)0x90));
        t = _mm512_max_epi32(t, _mm512_shuffle_epi32(t, (_MM_PERM_ENUM)0x40));
        t = _mm512_max_epi32(t, _mm512_permutexvar_epi32(g0, t));
        x[h] = _mm512_max_epi32(t, _mm512_permutexvar_epi32(g1, t));
      }
      G[0] = _mm512_max_epi32(G[0], x[0]);
      G[1] = _mm512_max_epi32(_mm512_max_epi32(G[1], x[1]), _mm512_permutexvar_epi32(l15, x[0]));
      if (r < 3) {
        for (int h = 0; h < 2; h++)
          A[r][h] = _mm512_add_epi32(G[h], _mm512_sub_epi32(_mm512_add_epi32(c[3][h], open), c[r][h]));
        G[0] = _mm512_alignr_epi32(G[1], G[0], 1);
        G[1] = _mm512_permutexvar_epi32(g2, G[1]);
      }
    }
    for (int h = 0; h < 2; h++) X[h] = _mm512_add_epi32(X[h], c[3][h]);
  }
  return _mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(l15, G[1])));
}

// The step. A, B: points of the chains, of LA and LB residues; blk, nblk: the line; law(pairs): the factor of the value
// that depends on the number of pairs. Writes the new blocks, in chain numbering, to out and returns their number; 0
// means that the line stays (also where it is too long or too broken for the buffers, which NO_ROOM notes).
template <class Law> static inline int run(Work& w, const Par& P, const Pts& A, int LA, const Pts& B, int LB,
                                           const Blk* blk, int nblk, Blk* out, Law law) {
  int ra = 0, rb = 0, m = 0, nc = nblk, PB, sh = 0;
  Blk* cur = w.cur[0];
  uint8_t* const colp = w.colp + 64;
  const V zero = _mm512_setzero_si512(), none = d32(-1);
  // Bound on the rows; PB = bits for a cell index (32 cells a row); sh is raised until a sum of gains over all rows
  // fits the bits left for the score.
  {
    int span = 2 * P.ext + 8 + blk[0].n;
    for (int u = 1; u < nblk; u++) span += blk[u].n + std::min(blk[u].a - blk[u - 1].a - blk[u - 1].n, 2 * P.gap + 1);
    if (span > MAXR / 2 || nblk > NG) return NO_ROOM("xw.h");
    PB = 37 - _lzcnt_u32(span);
    while (4 * U * span >> sh >> (30 - PB)) sh++;
  }
  int cut[2][64], nu[2] = {0, 0};  // local places of the separators where a gap was shortened
  // Copies the stretches round the line into local numbering (ra, rb residues so far; w.ta, w.tb lead back to the
  // chains). The middle of a long gap is left out, and one separator place stands for it. cur = the line in local
  // numbering.
  {
    int lo = std::max(0, blk[0].a - P.ext), lob = std::max(0, blk[0].b - P.ext);
    const int ga = P.gap, gb = P.gap + 16;
    for (int u = 0; u < nblk; u++) {
      const Blk b = blk[u];
      const int ae = b.a + b.n, be = b.b + b.n;
      const bool last = u + 1 == nblk;
      if (rb + be - lob + 2 * gb + P.ext + 24 > MAXR) return NO_ROOM("xw.h");
      cur[u] = Blk{(uint16_t)(ra + b.a - lo), (uint16_t)(rb + b.b - lob), b.n};
      m += b.n;
      if (last || blk[u + 1].a - ae > 2 * ga + 1) {
        const int hi = last ? std::min(LA, ae + P.ext) : ae + ga;
        take(A, lo, hi, ra, w.xa, w.ta);
        ra += hi - lo;
        if (!last) cut[0][nu[0]++ & 63] = ra++, lo = blk[u + 1].a - ga;
      }
      if (last || blk[u + 1].b - be > 2 * gb + 1) {
        const int hi = last ? std::min(LB, be + P.ext) : be + gb;
        take(B, lob, hi, rb, w.xb, w.tb);
        rb += hi - lob;
        if (!last) cut[1][nu[1]++ & 63] = rb++, lob = blk[u + 1].b - gb;
      }
    }
  }
  if (m < 8) return 0;
  if ((nu[0] | nu[1]) > 63) return NO_ROOM("xw.h");
  // ng groups of four rows; na, nb chunks of 64 points; stride: bytes of a row of codes; s8: the same in units of 8
  // bytes.
  const int ng = w.ng = (ra + 3) >> 2, na = w.na = (ra + 63) >> 6, nb = w.nb = (rb + 63) >> 6,
            stride = w.stride = 64 * (na + nb), s8 = stride >> 3, qs = 64 * nb, R32 = (ra + 31) & ~31,
            gs = w.gs = R32 + 32;
  const int room = std::min<int>(ROOM / stride, 65535 / s8) - 1;  // most rows of codes: buffer size, 16-bit offsets
  V* keep;
  // Scratch arrays are carved from the top of w.low downwards.
  {
    V* p = w.low + LOW / 64 - (std::min(ng, room) + 2) * nb - 1;
    auto cut = [&](int n) { return p -= n; };
    w.pa = (V(*)[6])cut(6 * na);
    w.pb = (V(*)[6])cut(6 * nb);
    w.ga = (uint16_t*)cut(na * gs / 32 + 1);
    keep = cut(6 * ng);
    w.lroom = std::min<int>(LROOM, ng * (m + 8) + 2 * gs);
    w.list = (uint16_t*)cut(w.lroom / 32 + 1);
  }
  int K = 1;
  // Anchors are the aligned pairs at every K-th local position of A; K doubles until they fit P.big and the buffer.
  while (m > K * P.big || m > K * (room - 16)) K *= 2;
  if (K > 16) return NO_ROOM("xw.h");
  const __mmask32 par = K == 1 ? ~0u : K == 2 ? 0x55555555u : K == 4 ? 0x11111111u : K == 8 ? 0x01010101u : 0x00010001u;
  // Coordinates are doubled for the fixed-point squares of rows_of().
  for (int k = 0; k < 2; k++) {
    for (int i = 0; i < ra; i += 16) st(w.xa[k] + i, _mm512_slli_epi16(ld(w.xa[k] + i), 1));
    for (int i = 0; i < rb; i += 16) st(w.xb[k] + i, _mm512_slli_epi16(ld(w.xb[k] + i), 1));
  }
  planes(w.xa, ra, na, w.pa);
  planes(w.xb, rb, nb, w.pb);
  // Row 0 of the codes means no couple: 255 for B, 0 for A.
  for (int c = 0; c < na + nb; c++) st(w.rows + 64 * c, c < nb ? none : zero);
  for (int i = 0; i < R32; i += 32) st(w.map + i, none);  // map: local place in B of each place in A, -1 none
  {
    Lay y{w, ng, -1, zero};
    for (int u = nc - 1; u >= 0; u--) y.block(cur[u].a, cur[u].b, cur[u].n);
    y.end();
  }
  // The band: the first column of every group, so that the 32 diagonals lie round the line. In a gap it follows the
  // blocks to the left and right (w.L, w.R: diagonal in the upper 16 bits), or runs midway where their diagonals differ
  // by at most P.lim. It never falls from one group to the next.
  {
    V mid = _mm512_add_epi32(_mm512_slli_epi32(iota32(), 3), d32(3)), last = d32(-32), before = zero;
    const V lo16 = d32(0xffff);
    for (int g = 0; g < ng; g += 16, mid = _mm512_add_epi32(mid, d32(128))) {
      const V l = ld(w.L + g), r = ld(w.R + g);
      const V dl = _mm512_srai_epi32(l, 16), dr = _mm512_srai_epi32(r, 16),
              t = _mm512_add_epi32(_mm512_and_si512(l, lo16), _mm512_and_si512(r, lo16)),
              sum = _mm512_add_epi32(dl, dr);
      const V p = _mm512_add_epi32(mid, _mm512_add_epi32(dl, dl)), q = _mm512_add_epi32(mid, _mm512_add_epi32(dr, dr));
      V y = _mm512_min_epi32(p, _mm512_max_epi32(_mm512_add_epi32(t, sum), q));
      y = _mm512_mask_mov_epi32(y, _mm512_cmpgt_epi32_mask(dr, dl),
                                _mm512_mask_mov_epi32(q, _mm512_cmplt_epi32_mask(mid, t), p));
      y = _mm512_mask_add_epi32(y, _mm512_cmple_epi32_mask(_mm512_abs_epi32(_mm512_sub_epi32(dl, dr)), d32(P.lim)), mid,
                                sum);
      y = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(_mm512_sub_epi32(y, d32(34)), 1), last), d32(rb));
      // Running maximum over the lanes, carried on from the last sixteen groups.
      y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 15));
      y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 14));
      y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 12));
      y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 8));
      if (!g) before = _mm512_sub_epi32(_mm512_permutexvar_epi32(zero, y), d32(4));
      // Where the 35 columns of a tile lie within one 64-byte line, they are loaded from its start (c1) and picked at
      // offset so.
      const V in = _mm512_and_si512(y, d32(63)), so = _mm512_maskz_mov_epi32(_mm512_cmple_epi32_mask(in, d32(29)), in);
      st(w.c1 + g, _mm512_sub_epi32(y, so));
      st(w.so + g, _mm512_mullo_epi32(so, d32(0x1010101)));
      st(w.c0 + g, y);
      // sh: shift of the band in diagonals against the last group
      st(w.sh + g, _mm512_sub_epi32(_mm512_sub_epi32(y, _mm512_alignr_epi32(y, before, 15)), d32(4)));
      before = y;
      last = _mm512_permutexvar_epi32(d32(15), y);
    }
  }
  // The anchors: n of them, at w.pi in A and w.pj in B, with row offsets in w.act; n4 groups of four rows hold any
  // (w.g4, bit masks for the while in w.qo). Also w.col, the first column of each row, and w.e, the diagonal of the
  // present line within the band at each row (255: unaligned or outside).
  int n = 0, n4 = 0;
  {
    const V by4 = _mm512_slli_epi16(_mm512_srli_epi16(iota16(), 2), 1), r4 = _mm512_and_si512(iota16(), w16(3)),
            ios = _mm512_mullo_epi16(iota16(), w16(s8));
    V at = iota16();
    for (int i = 0; i < R32; i += 32, at = _mm512_add_epi16(at, w16(32))) {
      const V b = ld(w.map + i), mine = _mm512_add_epi16(ios, w16((1 + n) * s8));
      const __mmask32 on = _mm512_mask_cmpneq_epi16_mask(par, b, none);
      const V o = _mm512_maskz_expand_epi16(on, mine);
      stu(w.pi + n, _mm512_maskz_compress_epi16(on, at));
      stu(w.pj + n, _mm512_maskz_compress_epi16(on, b));
      stu(w.act + n, mine);
      {
        const __mmask8 k = _mm512_test_epi64_mask(o, o);
        stu(w.g4 + n4, _mm512_maskz_compress_epi64(k, o));
        n4 += __builtin_popcount(k);
        ((uint8_t*)w.qo)[i >> 5] = k;
      }
      n += __builtin_popcount(w.was[i >> 5] = _cvtmask32_u32(on));
      const V col = _mm512_add_epi16(
          _mm512_permutexvar_epi16(by4, _mm512_castsi256_si512(_mm256_load_si256((const __m256i*)(w.c0 + (i >> 2))))),
          r4);
      st(w.col + i, col);
      _mm256_store_si256((__m256i*)(w.e + i),
                         _mm512_cvtusepi16_epi8(_mm512_or_si512(_mm512_sub_epi16(b, col), _mm512_srai_epi16(b, 15))));
    }
  }
  if (n >= room) return NO_ROOM("xw.h");
  // Rows of distance codes, the lists of anchors for each group, and the sums over anchors by column (xs.h).
  part<true>(w, P, na, n);
  part<false>(w, P, nb, n);
  for (int c = 0; c < na; c++) _mm512_mask_storeu_epi16(w.ga + c * gs + n, _bzhi_u32(~0u, 32 - (n & 31)), zero);
  int est;
  if (lists(w, n, est) < 0) return NO_ROOM("xw.h");
  if (K > 1) sums<2>(w, n4);
  else sums<4>(w, n4);
  // w.qo[g + 3] = offset from w.rows of the row of prefix sums that holds the sum up to group g; these rows lie below
  // w.xa, qs bytes each, one for each group that has anchors.
  {
    const V tri = _mm512_sub_epi32(_mm512_sllv_epi32(d32(2), iota32()), d32(1)), q0 = d32((uint8_t*)w.xa - qs - w.rows),
            qv = d32(-qs);
    int n = 0;
    uint16_t x[NG / 16 + 4];  // copy of the bit masks of groups with anchors
    ((uint8_t*)w.qo)[R32 >> 5] = 0;
    ((uint8_t*)w.qo)[(R32 >> 5) + 1] = 0;
    ((uint8_t*)w.qo)[(R32 >> 5) + 2] = 0;
    memcpy(x, w.qo, sizeof x);
    st(w.qo, q0);
    for (int g = 0; g < ng + 3; g += 16) {
      const int b = x[g >> 4];
      stu(w.qo + g + 3,
          _mm512_add_epi32(q0, _mm512_mullo_epi32(
                                   _mm512_add_epi32(_mm512_popcnt_epi32(_mm512_and_si512(d32(b), tri)), d32(n)), qv)));
      n += __builtin_popcount(b);
    }
  }
  V s[5];
  count(w, P, keep, s);
  // Slopes of the value at the present line. L: its mean lDDT over both chains (at least 0.05); F: its sum of fit;
  // more: relative gain of law for one more pair, times F, at most P.most. The lDDT term of a cell with C thresholds
  // kept is mu F / (L n) x (C - 4 L (n1 + n2) / 2), where n counts all couples of the line, each twice.
  {
    float t[5];
    for (int k = 0; k < 5; k++) t[k] = std::max(1, -_mm512_reduce_add_epi32(s[k]));
    const float L = std::max(.05f, .125f * (t[0] / t[1] + t[2] / t[3])), F = t[4] / U,
                more = std::min(P.most, F * (law(m + 1.f) / law(m) - 1)), g = P.mu * U * 1024 * F / (t[1] + t[3]);
    const V wc = w16(std::min(32767.f, g / L)), wn = w16(std::min(32767.f, 4 * g));
    for (int h = 0; h < 2; h++) {
      const V u = ld(P.io + 64 * h), v = ld(P.io + 64 * h + 32);
      auto f = [&](V x, int by, int less, V y) {
        return _mm512_mulhrs_epi16(_mm512_sub_epi16(_mm512_slli_epi16(x, by), w16(less)), y);
      };
      w.kc[h] = _mm512_packus_epi16(f(u, 6, -8, wc), f(v, 6, -8, wc));
      w.kc[2 + h] = _mm512_packus_epi16(f(u, 5, 8, wn), f(v, 5, 8, wn));
    }
    w.kc[4] = b8(128 + lrintf(U * (P.lam + more)));
    w.kc[5] = b8(lrintf(U * P.stay));
    // Penalties by row and column (w.rowp, colp): a pair beyond the ends of the line loses P.out + P.slope a residue,
    // in units of pe, the worth of a pair. Separators and places beyond the data get 255.
    const float pe = U * (F / m + more);
    const V i8 = _mm512_packus_epi16(ld(P.io), ld(P.io + 32)), o = w16(lrintf(pe * P.out)),
            k = w16(std::min(32767.f, pe * P.slope * 32768));
    auto f = [&](V x) { return _mm512_add_epi16(o, _mm512_mulhrs_epi16(x, k)); };
    const V ramp = _mm512_maskz_mov_epi8(~1ull, _mm512_packus_epi16(f(ld(P.io)), f(ld(P.io + 32)))),
            up = _mm512_permutexvar_epi8(_mm512_min_epu8(_mm512_add_epi8(i8, b8(1)), b8(63)), ramp);
    // p: table of nch chunks; f, e: first place and end of the line; r: end of the data; cut, nu: the separators.
    auto lay = [&](uint8_t* p, int nch, int f, int e, int r, const int* cut, int nu) {
      for (int c = 0; c < nch; c++) st(p + 64 * c, zero);
      _mm512_mask_storeu_epi8(p, _bzhi_u64(~0ull, f), _mm512_permutexvar_epi8(sub(b8(f), i8), ramp));
      stu(p + e, up);
      stu(p + r, none);
      for (int k = 0; k < nu; k++) p[cut[k]] = 255;
    };
    lay(w.rowp, na, cur[0].a, cur[nc - 1].a + cur[nc - 1].n, ra, cut[0], nu[0]);
    lay(colp, nb, cur[0].b, cur[nc - 1].b + cur[nc - 1].n, rb, cut[1], nu[1]);
    st(w.colp, none);
  }
  const int low = (1 << PB) - 1;
  int p = path(w, P, keep, PB, sh, (1 << PB) - ((int)lrintf(P.open * U) >> sh << PB << 1)) & low, mm = 0;
  Blk *const top = w.cur[1] + NG + 8, *nw = top;
  // Traceback: every turn yields one gapless run that ends at row r on diagonal x of the band. Runs are clipped to the
  // data, and those under four pairs are dropped. Blocks are stored from the top of w.cur[1] downwards.
  while (p) {
    const int r = p >> 5, x = p & 31, j = w.col[r - 1] + x, y0 = ((const int*)w.Y)[p], f = y0 >> PB & 1 ? p : y0 & low,
              k = r - (f >> 5) + 4;
    p = ((const int*)w.Y)[f] & low;
    if (p >> 5 >= r) p = 0;  // guard: the traceback only moves to earlier rows
    int a = r - k, b = j + 1 - k, n = k - std::max({0, r - ra, j + 1 - rb});
    const int c = std::max(0, -b);
    a += c;
    b += c;
    n -= c;
    // A run that crosses a separator is not contiguous in the chains: its longer contiguous end is kept.
    if (n >= 4 && (w.ta[a + n - 1] - w.ta[a] | w.tb[b + n - 1] - w.tb[b]) >= n) {
      int t = 1;
      while (w.ta[a + t] - w.ta[a] == t && w.tb[b + t] - w.tb[b] == t) t++;
      int z = n - 2;
      while (w.ta[a + n - 1] - w.ta[a + z] == n - 1 - z && w.tb[b + n - 1] - w.tb[b + z] == n - 1 - z) z--;
      if (t >= n - 1 - z) n = t;
      else a += z + 1, b += z + 1, n -= z + 1;
    }
    if (n >= 4) *--nw = Blk{(uint16_t)a, (uint16_t)b, (uint16_t)n}, mm += n;
  }
  if (mm < 8) return 0;
  int no = 0;
  // Back to chain numbering; blocks that continue each other are joined.
  for (; nw < top; nw++) {
    const int a = w.ta[nw->a], c = w.tb[nw->b];
    if (no && out[no - 1].a + out[no - 1].n == a && out[no - 1].b + out[no - 1].n == c) out[no - 1].n += nw->n;
    else out[no++] = Blk{(uint16_t)a, (uint16_t)c, nw->n};
  }
  return no;
}
#endif
}

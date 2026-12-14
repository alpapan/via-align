// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gx.h: one exact refinement step on a line. Every cell on and beside the blocks of a line (laid out by tri.h) gets the
// gain that it would add to (pairs that fit) x lDDT (Mariani et al., Bioinformatics 29:2722, 2013), and a dynamic
// program (DP) takes the best path of blocks of four pairs or more: the linear step of Frank & Wolfe (Naval Res.
// Logist. Q. 3:95, 1956).
// The DP goes column by column through one block after the other. Lanes: the cell left of the diagonal, on it, right of
// it.
// A DP number is value << SH | place, so that a maximum carries its traceback. H[x]: the best line that a block which
// begins in column x + 1 can follow; E[x]: the best that ends in x. Four lines run side by side, a quarter of a vector
// each.

#pragma once
#include "tri.h"

namespace gx {
typedef __m512i I;
typedef __m128i Q;
typedef __m512 F;

enum {
  SH = 14,  // bits of a place in a DP number
  LOW = (1 << SH) - 1,  // mask of the place
  SC = 48,  // fixed-point scale: gains count in steps of 1 / SC
  BAR = -256 * SC,  // gain of a barred cell
  NR = tri::CAP + 5 * tri::NK + 64 & ~63,  // room for the DP records of any line
  FEW = 256,  // records of a short line (Work::few)
  RING = 32,  // records that a block looks back (R + 10; R <= 20)
  GAP = 10  // zero rows between K and E in Notes
};

using tri::ON;
using tri::OUT;
using tri::NOP;
using tri::NOM;

// Parameters of a step. The gain of a cell, in steps of 1 / SC, is: lam, less lout for cells flagged OUT, plus stay for
// cells flagged ON (the line as it came); a ramp of the cell's own lDDT from 0 to 1, of width tg round thr; and mu
// times the linearised change of the lDDT of the line (scaled by min(fa + fb lDDT, 1), weights limited to cap).
struct Par {
  float lam, mu, thr, tg, stay, lout, fa, fb, cap;
  int R, E, T = tri::LEAST;  // handed to tri::Lay::plan
  alignas(64) float tab[3][16];  // constant part of a gain by lane (left, on, right), flags
  float up, at, bar;  // from prep(): slope, offset of the ramp; its value at 0.4

  // Derives up, at, bar and tab. Own lDDT = .125 (c1 / n1 + c2 / n2): four distance thresholds, two directions; .4 is
  // the own lDDT from which a pair fits.
  void prep() {
    up = SC * (.125f / tg);
    at = SC * (.5f - thr / tg);
    bar = SC * (.5f + (.4f - thr) / tg);
    for (int f = 0; f < 16; f++) {
      // -1: the place field of a gain carries one step when added
      const float v = SC * (lam - (f & OUT ? lout : 0)) - 1;
      tab[1][f] = f & NOP && f & NOM ? BAR : v + (f & ON ? SC * stay : 0);
      tab[0][f] = f & NOM ? BAR : v;
      tab[2][f] = f & NOP ? BAR : v;
    }
  }
};

// Kind of the first four records of a block; of other fours, 2 + the columns left (6 at most). With i the index of a
// record in its four: kind > i, K is taken from H; kind > i + 2, K is read and, unless the kind is HEAD, a piece may
// end.
enum { HEAD = 0x87 };

// Constant tables. turn: order of the 16-bit words of 16 blocks, the last block first; both: interleaves the low words
// of two vectors; pick: lanes from which K is taken, by the shift between two blocks; upto: masks of the low k + 1
// bits; place: the start of the running sum by four records and lane. kind, over and hi serve gx_walk.h.
static const struct alignas(64) Tabs {
  uint16_t turn[64], both[32];
  uint32_t pick[16], upto[16];
  uint8_t kind[64], over[2][64];
  int32_t hi[16], place[NR / 4 + 1][4];

  Tabs() {
    const int p[5][3] = {{18, 18, 18}, {17, 18, 18}, {16, 17, 18}, {1, 16, 17}, {1, 2, 16}};
    for (int i = 0; i < 64; i++) {
      const int k = i & 15;
      turn[i] = 2 * (15 - i / 3 & 15) + (i % 3 < 2 ? i % 3 : 32);
      both[i & 31] = (i & 30) + (i & 1) * 32;
      kind[i] = ~i & 3 ? k | 3 : 128;
      over[1][i] = 2 + (over[0][i] = i >> 4);
      pick[k] = (p[k % 5][0] | p[k % 5][1] << 8 | p[k % 5][2] << 16) << 8;
      upto[k] = (2 << k) - 1;
    }
    for (int i = 0; i <= NR / 4; i++)
      // record r, lane k has place LOW - 4 r - k
      for (int k = 0; k < 4; k++) place[i][k] = LOW - 16 * i - k | 1u << 31;
    *hi = ~LOW;
  }
} TB;

// One line to be refined: the points and lengths of its two chains, its blocks, the parameters.
struct Job {
  cpl::Pts A, B;
  int LA, LB;
  const Blk* blk;
  int nb;
  const Par& P;
};

// One line from its gains to its result. Read by edge.h once land() has run: sum = n1 n2 c1 c2; cell = where in g its
// blocks end and begin, the last block first; M columns, m pairs before the step, got blocks, parts pieces (was[1]:
// place in own | pairs << 16); own = by diagonal the own lDDT of a cell on the ramp of Par (SC / 2 at thr); fit =
// (pairs that fit) x lDDT of the line as it came.
struct alignas(64) Line {
  // sh: log2 of the bytes of a plane of own; records: DP records; g: the gains, four words (left, on, right, unused) a
  // column.
  alignas(16) int32_t sum[4], M, m, got, parts, sh, records, by, (*g)[4], *cell[2];
  uint32_t *was[4], *note;  // note: six rows by block, `by` words apart (notes())
  int8_t* own[3];
  Blk* end;  // the new blocks end here
  float fit;
#ifdef S128_SSE2
  bool small;  // the gains allow the walk of gx_sse2.h
#endif

  // Carves the arrays of the line out of the buffer at p and returns the first free byte. The lines lie close together,
  // so that they touch few pages.
  char* take(char* p, const tri::Work& t) {
    const size_t n = 4 * (t.M / 4 + 48 & ~15);
    M = t.M;
    m = t.m;
    sh = 32 - _lzcnt_u32(M + 32);
    g = (int32_t(*)[4])(p + 64);
    p += 16 * (M + 39 & ~3);
    for (auto& x : own) x = (int8_t*)p, p += 1 << sh;
    for (int k = 1; k < 4; k++) was[k] = (uint32_t*)p, p += n;
    for (auto& x : cell) x = (int32_t*)p, p += n;
    note = (uint32_t*)p;
    by = t.nk + 47 & ~15;
    return p + 24 * by;
  }
};

// SS_NARROW: gx2.h takes the place of the code up to the matching #endif.
#if SS_NARROW
#include "gx2.h"
#else
// State of the DP for four lines side by side, a quarter of a vector each, with room for N records. By four records and
// line: four (the lanes from which K is taken, the kind), in (byte offset at which K is read), of (offset of their
// gains from the Work | their residues << 32). was, by_piece: the pieces of the traceback.
template <int N> struct alignas(64) Notes {
  uint64_t of[4][N / 4 + 40];
  int32_t in[4][N / 4 + 32];
  uint32_t four[N / 4 + 32][4];
  int32_t none[4][16], K[2 * RING][16];  // none: zeros, read at in = -256; K: the last records, twice
  uint16_t e[GAP][32], E[N][32];  // E: by record, the places of X and H in 16 bits each
  uint32_t was[4][N / 4 + 32];
  uint64_t by_piece[4][N / 4 + 32];

  // Zeroes none, e and the first four records of E, which the DP never writes.
  Notes() {
    memset(none, 0, sizeof none);
    memset(e, 0, sizeof e + 4 * sizeof *E);
  }
};

// All scratch of run(): one per thread.
struct alignas(64) Work {
  tri::Work two[2];  // layouts of tri.h: one in use, the next being laid out
  int32_t out[2][tri::NU + 1][8][16];  // counts of tri.h, shared by both of `two`
  Line line[4];
  int now = 0;  // the one of `two` in use
  alignas(64) uint32_t nil[6 * 16] = {};  // the notes of an empty slot
  Notes<FEW> few;  // DP state for up to FEW records
  // buffer for Line::take, four lines
  alignas(64) char room[4 * (16 * tri::ST + 5 * tri::CAP + 3 * 2048 + 24 * tri::NK + 4096)];
  Notes<NR> many;  // DP state for longer lines

  tri::Work& t() { return two[now]; }
};

// Fills w.g, a record a column, from the counts of the U vectors of 15 columns in t; also w.sum and w.fit, and with
// MINE w.own. One step of `by`, the layout of the next line, is taken beside each vector.
template <bool MINE> static inline void gains(Line& w, const tri::Work& t, const Par& P, int U, tri::Lay& by) {
  tri::Lay also = by;
  int32_t(*const g)[4] = w.g;
  int8_t* const own[3] = {w.own[0], w.own[1], w.own[2]};
  I s[4] = {};
  const F one = _mm512_set1_ps(1), zero = _mm512_setzero_ps();
  // Sums of n1 n2 c1 c2 over the cells of the line as it came (flag ON), then reduced across lanes. Every couple counts
  // twice.
  for (int u = 0; u < U; u++) {
    const __mmask16 o = _mm_mask_test_epi8_mask(0x7fff, _mm_loadu_si128((const Q*)(t.f + 15 * u)), _mm_set1_epi8(ON));
    for (int k = 0; k < 4; k++) s[k] = _mm512_mask_add_epi32(s[k], o, s[k], _mm512_load_si512(t.out[u][k]));
  }
  I a = _mm512_add_epi32(_mm512_unpacklo_epi32(s[0], s[1]), _mm512_unpackhi_epi32(s[0], s[1])),
    b = _mm512_add_epi32(_mm512_unpacklo_epi32(s[2], s[3]), _mm512_unpackhi_epi32(s[2], s[3]));
  a = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
  a = _mm512_add_epi32(a, _mm512_shuffle_i32x4(a, a, 0x4e));
  a = _mm512_add_epi32(a, _mm512_shuffle_i32x4(a, a, 0xb1));
  _mm_store_si128((Q*)w.sum, _mm512_castsi512_si128(a));
  // L: lDDT of the line (.125: four thresholds, two directions), .05 at least. k1, k2: what a kept distance adds to a
  // gain; j1, j2: what a counted distance takes from it. Gains count in steps of 1 / SC.
  const F z = _mm512_cvtepi32_ps(a), in = ss_rcp(_mm512_max_ps(z, one)),
          l12 = _mm512_mul_ps(_mm512_permute_ps(z, 0xee), in),
          L = _mm512_max_ps(_mm512_mul_ps(_mm512_add_ps(_mm512_permute_ps(l12, 0), _mm512_permute_ps(l12, 0x55)),
                                          _mm512_set1_ps(.125f)),
                            _mm512_set1_ps(.05f)),
          il = ss_rcp(L), top = _mm512_set1_ps(SC),
          fit = _mm512_min_ps(_mm512_fmadd_ps(L, _mm512_set1_ps(P.fb), _mm512_set1_ps(P.fa)), one),
          k12 = _mm512_min_ps(
              _mm512_mul_ps(_mm512_mul_ps(fit, _mm512_set1_ps(.25f * SC * P.mu * t.m)), _mm512_mul_ps(in, il)),
              _mm512_set1_ps(P.cap * SC)),
          j12 = _mm512_mul_ps(k12, l12), k1 = _mm512_permute_ps(k12, 0), k2 = _mm512_permute_ps(k12, 0x55),
          j1 = _mm512_permute_ps(j12, 0), j2 = _mm512_permute_ps(j12, 0x55), up = _mm512_set1_ps(P.up),
          at = _mm512_set1_ps(P.at), bar = _mm512_set1_ps(P.bar);
  const I back = _mm512_setr_epi32(14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30),
          less = _mm512_set1_epi32(-(4 << (32 - SH))),
          i0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
          i1 = _mm512_setr_epi32(0, 1, 16, 0, 2, 3, 17, 0, 4, 5, 18, 0, 6, 7, 19, 0);
  I before = _mm512_set1_epi32(BAR * (1 << SH) - 4);
  int fits = 0;
  const auto* const out = t.out;
  F tab[3];
  for (int d = 0; d < 3; d++) tab[d] = _mm512_load_ps(P.tab[d]);
  for (int u = 0; u < U; u++) {
    also.step();
    auto ld = [&](int k) { return _mm512_cvtepi32_ps(_mm512_load_si512(out[u][k])); };
    auto nx = [](F x) {
      return _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(x), _mm512_castps_si512(x), 1));
    };
    auto inv = [&](F n) { return _mm512_div_ps(up, _mm512_max_ps(n, one)); };
    const F n1 = ld(tri::N1), n2 = ld(tri::N2), r1 = inv(n1), r2 = inv(n2);
    const I f = _mm512_cvtepu8_epi32(_mm_loadu_si128((const Q*)(t.f + 15 * u)));
    // The gains of the cells of lane d. x: the own lDDT on the ramp; h: x held within 0 .. SC; by: the constant part by
    // flags.
    auto cell = [&](int d, int k, F na, F ra, F nb, F rb) {
      const F c1 = ld(k), c2 = ld(k + 1), x = _mm512_fmadd_ps(c1, ra, _mm512_fmadd_ps(c2, rb, at)),
              h = _mm512_min_ps(_mm512_max_ps(x, zero), top), by = _mm512_permutexvar_ps(f, tab[d]);
      if (d == 1)
        fits += __builtin_popcount(0x7fff & mask_bits(_mm512_mask_cmp_ps_mask(
                                                _mm512_test_epi32_mask(f, _mm512_set1_epi32(ON)), x, bar, _CMP_GE_OQ)));
      if (MINE) _mm_storeu_si128((Q*)(own[d] + 15 * u + !d), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(x)));
      // A gain is held to -BAR / 8 over its constant part, so that no three cells outweigh a barred one. The shift
      // leaves -4 in the place field: a step along a diagonal moves the place by one record.
      const F y = _mm512_add_ps(
          _mm512_fmadd_ps(c1, k1, _mm512_fmadd_ps(c2, k2, _mm512_fnmadd_ps(na, j1, _mm512_fnmadd_ps(nb, j2, by)))), h);
      return _mm512_shldi_epi32(_mm512_cvtps_epi32(_mm512_min_ps(y, _mm512_add_ps(by, _mm512_set1_ps(-BAR / 8)))), less,
                                SH);
    };
    // The left cells belong one column further on: v shifts them by a lane and takes in the last one of the vector
    // before.
    const I m = cell(0, tri::M1, nx(n1), nx(r1), n2, r2), c = cell(1, tri::C1, n1, r1, n2, r2),
            p = cell(2, tri::P1, n1, r1, nx(n2), nx(r2)), v = _mm512_permutex2var_epi32(before, back, m);
    before = m;
    // Interleaves the three lanes into records (left, on, right, unused); the fourth word is not read.
    for (int h = 0; h < 2; h++) {
      const I x = _mm512_permutex2var_epi32(v, _mm512_add_epi32(i0, _mm512_set1_epi32(8 * h)), c);
      for (int q = 0; q < 2; q++)
        _mm512_storeu_si512(
            g[15 * u + 8 * h + 4 * q],
            _mm512_permutex2var_epi32(x, _mm512_add_epi32(i1, _mm512_set4_epi32(0, 8 * h + 4 * q, 8 * q, 8 * q)), p));
    }
  }
  w.fit = fits * _mm512_cvtss_f32(L);
  by.k = also.k;
  by.t = also.t;
}

// Lists the DP records of line s by block, in l.note. A block takes a multiple of four records: its columns, a few
// round them and idle ones. Rows, at entry k + 1 for block k: 0 lanes for K, 1 where it reads the K of the block
// before, 2 first record | columns + 2 << 16, 3 offset of its gains, 4 its residues, 5 first record / 4. K[x]: H[x] as
// the next block sees it.
static inline void notes(const Work& w, Line& l, const tri::Work& t, int s) {
  auto d32 = [](int x) { return _mm512_set1_epi32(x); };
  auto ldu = [](const void* p) { return _mm512_loadu_si512(p); };
  auto stu = [](void* p, I x) { _mm512_storeu_si512(p, x); };
  const I low = d32(0xffff), zz = _mm512_setzero_si512(), two = d32(2), g = d32((char*)l.g - (char*)&w - 16),
          pick = _mm512_add_epi32(_mm512_load_si512(TB.pick), d32(0x04040400 * s));
  I was = d32(4);
  const size_t nk = t.nk, by = l.by;
  uint32_t* o = l.note;
  for (int i = 0; i < 6; i++) o[i * by] = 0;
  o[by + 1] = 3 << 16 | 256;
  // Sixteen blocks at a time. in: where the next block begins to read; how: how far this one lies to the right of it.
  for (size_t k = 0; k < nk; k += 16) {
    const __mmask16 on = _bzhi_u32(0xffff, std::min<size_t>(nk - k, 16));
    const I u = ldu(t.ij[k]), v = ldu(t.ij[k + 1]), xc = ldu(t.xc[k]), c = _mm512_srli_epi32(xc, 16),
            d = _mm512_sub_epi32(_mm512_and_si512(v, low), _mm512_and_si512(u, low)),
            up = _mm512_sub_epi32(d, _mm512_sub_epi32(_mm512_srli_epi32(v, 16), _mm512_srli_epi32(u, 16))),
            at = _mm512_sub_epi32(d, _mm512_max_epi32(_mm512_sub_epi32(up, two), zz)),
            in = _mm512_min_epi32(at, _mm512_sub_epi32(c, d32(1))),
            how = _mm512_max_epi32(
                _mm512_add_epi32(_mm512_add_epi32(_mm512_min_epi32(up, two), two), _mm512_sub_epi32(in, at)), zz),
            n = _mm512_maskz_and_epi32(on, _mm512_add_epi32(c, d32(5)), d32(~3));
    // Prefix sum of the record counts n; `was` carries the total on to the next sixteen blocks.
    I x = _mm512_add_epi32(n, _mm512_alignr_epi32(n, zz, 15));
    x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, zz, 14));
    x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, zz, 12));
    x = _mm512_add_epi32(_mm512_add_epi32(x, was), _mm512_alignr_epi32(x, zz, 8));
    was = _mm512_permutexvar_epi32(d32(15), x);
    const I r = _mm512_sub_epi32(x, n), z = _mm512_sub_epi32(r, _mm512_and_si512(xc, low));
    uint32_t* p = o + k + 1;
    stu(p, _mm512_permutexvar_epi32(how, pick));
    stu(p + by + 1,
        _mm512_ternarylogic_epi32(low, _mm512_slli_epi32(_mm512_sub_epi32(n, in), 6),
                                  _mm512_slli_epi32(_mm512_sub_epi32(_mm512_add_epi32(c, d32(1)), in), 16), 0xca));
    stu(p + 2 * by, _mm512_add_epi32(_mm512_ternarylogic_epi32(low, r, xc, 0xca), d32(2 << 16)));
    stu(p + 3 * by, _mm512_sub_epi32(g, _mm512_slli_epi32(z, 4)));
    stu(p + 4 * by, _mm512_sub_epi32(ldu(t.base + k), _mm512_or_si512(z, _mm512_slli_epi32(z, 16))));
    stu(p + 5 * by, _mm512_mask_srli_epi32(low, on, r, 2));
  }
  stu(o + 5 * by + nk + 1, low);
  l.records = _mm_cvtsi128_si32(_mm512_castsi512_si128(was));
}

// Turns the l.parts pieces of a traceback (was: place of the end | place of the start << 16; of: as Notes::of) into
// blocks that end at l.end, and fills got, cell and was[1..3] of the line.
static inline void land(const Work& z, Line& l, const uint32_t* was, const uint64_t* of) {
  const Line w = l;
  auto d32 = [](int x) { return _mm512_set1_epi32(x); };
  auto both = [](I x) { return _mm512_or_si512(x, _mm512_slli_epi32(x, 16)); };
  const size_t n = w.parts;
  I last = d32(-1), lastc = last;
  size_t s = 0, e = 0;
  unsigned lead = 0;
  const I even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
          g = d32((char*)w.g - (char*)&z - 16);
  // The starts and the ends of blocks: pieces that continue each other are merged into one.
  for (size_t i = 0; i <= n; i += 16) {
    const I p = _mm512_sub_epi16(_mm512_and_si512(_mm512_loadu_si512(was + i), d32(LOW * 0x10001)), d32(0x10001)),
            a = _mm512_and_si512(p, d32(0xffff)), from = _mm512_srli_epi32(p, 16), u = _mm512_loadu_si512(of + i),
            v = _mm512_loadu_si512(of + i + 8);
    const __mmask16 in = _bzhi_u32(0xffff, std::min<size_t>(n - i, 16));
    const I ab = _mm512_add_epi32(_mm512_add_epi32(_mm512_permutex2var_epi32(u, _mm512_add_epi32(even, d32(1)), v),
                                                   both(_mm512_srli_epi32(from, 2))),
                                  _mm512_slli_epi32(_mm512_sub_epi32(_mm512_and_si512(p, d32(3)), d32(1)), 16)),
            len = _mm512_srli_epi32(_mm512_sub_epi32(a, from), 2), to = _mm512_add_epi32(ab, both(len)),
            before = _mm512_alignr_epi32(ab, last, 15);
    const unsigned k = mask_bits(in), off = ~mask_bits(_mm512_mask_cmpeq_epi32_mask(in, to, before)),
                   ks = (2 * k | lead) & off & 0xffff, ke = k & off;
    _mm512_storeu_si512(w.was[2] + s, _mm512_maskz_compress_epi32(ks, before));
    _mm512_storeu_si512(w.was[3] + e, _mm512_maskz_compress_epi32(ke, to));
    const I z4 = _mm512_srli_epi32(_mm512_sub_epi32(g, _mm512_permutex2var_epi32(u, even, v)), 2),
            c = _mm512_sub_epi32(from, z4);
    _mm512_storeu_si512(w.cell[0] + 1 + e,
                        _mm512_maskz_compress_epi32(ke, _mm512_sub_epi32(_mm512_sub_epi32(a, z4), d32(4))));
    _mm512_storeu_si512(w.cell[1] + 2 + s, _mm512_maskz_compress_epi32(ks, _mm512_alignr_epi32(c, lastc, 15)));
    _mm512_storeu_si512(
        w.was[1] + i, _mm512_ternarylogic_epi32(_mm512_srli_epi32(c, 2),
                                                _mm512_sll_epi32(_mm512_and_si512(c, d32(3)), _mm_cvtsi32_si128(w.sh)),
                                                _mm512_slli_epi32(len, 16), 0xfe));
    s += __builtin_popcount(ks);
    e += __builtin_popcount(ke);
    last = ab;
    lastc = c;
    lead = k >> 15;
  }
  // The traceback gives the last block first: sixteen blocks (a, b, n) at a time are reversed and stored below w.end.
  for (size_t i = 0; i < e; i += 16) {
    const I a = _mm512_loadu_si512(w.was[2] + i), c = _mm512_sub_epi16(_mm512_loadu_si512(w.was[3] + i), a);
    const uint64_t k = ~0ull << 48 - 3 * std::min<size_t>(e - i, 16);
    uint16_t* o = (uint16_t*)(w.end - i - 16);
    _mm512_mask_storeu_epi16(o, k, _mm512_permutex2var_epi16(a, _mm512_load_si512(TB.turn), c));
    _mm256_mask_storeu_epi16(o + 32, k >> 32,
                             _mm512_castsi512_si256(_mm512_permutex2var_epi16(a, _mm512_load_si512(TB.turn + 32), c)));
  }
  w.cell[1][1] = w.cell[1][1 + e];
  *w.cell[0] = *w.cell[1] = 0;
  l.got = e;
}

// The tracebacks of four lines; a call takes one piece of each. at: the place reached, m: pieces so far. Places count
// from 1 here: 0, the end, leads to itself.
template <int N> struct Back {
  Notes<N>* w;
  size_t at[4], m[4];

  __attribute__((always_inline)) void operator()() {
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
      // pdep spreads a place into a byte offset in E: lane x 4 + record x 64. h = 0: the place of X, 1: that of H.
      auto E = [&](size_t p, int h) {
        return *(const uint16_t*)((const char*)(*w->E + 8 * s - 2 + h) + _pdep_u64(p, 0x3ffcc));
      };
      const size_t from = E(at[s], 0);
      w->was[s][m[s]] = at[s] | from << 16;
      w->by_piece[s][m[s]] = w->of[s][at[s] + 15 >> 4];
      m[s] += at[s] != 0;
      at[s] = -E(from, 1) & LOW;
    }
  }

  // Runs the tracebacks to their ends and lands the first n lines.
  void end(Work& z, int n) {
    Back b = *this;
    while (b.at[0] | b.at[1] | b.at[2] | b.at[3]) b();
    for (int s = 0; s < n; s++) z.line[s].parts = b.m[s], land(z, z.line[s], w->was[s], w->by_piece[s]);
  }
};

// The best paths of the n lines in z.line over N records (the most of any of them), and the start of their tracebacks.
// MANY: on z.many, and the lines are landed here; else on z.few, and the traceback is left in `later` for the caller.
template <bool MANY> static __attribute__((noinline)) void walk(Work& z, int n, size_t N, Back<FEW>& later) {
  auto& w = [&]() -> auto& {
    if constexpr (MANY) return z.many;
    else return z.few;
  }();
  auto d32 = [](int x) { return _mm512_set1_epi32(x); };
  auto ld = [](const void* p) { return _mm512_load_si512(p); };
  auto ldu = [](const void* p) { return _mm512_loadu_si512(p); };
  auto st = [](void* p, I x) { _mm512_store_si512(p, x); };
  auto stu = [](void* p, I x) { _mm512_storeu_si512(p, x); };
  const I zz = _mm512_setzero_si512(), i0 = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
          i1 = _mm512_add_epi32(i0, d32(8)), j0 = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11),
          j1 = _mm512_add_epi64(j0, _mm512_set1_epi64(4));
  const uint32_t* o[4];
  size_t by[4];
  I R = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60);
  for (int s = 0; s < 4; s++) o[s] = s < n ? z.line[s].note : z.nil, by[s] = s < n ? z.line[s].by : 16;
  // The notes by block are spread out by four records (four, in, of), sixteen fours at a time for each line.
  for (size_t q = 0; 4 * q < N + 12; q += 16, R = _mm512_add_epi32(R, d32(64))) {
    I h[4];
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
      const uint32_t* p = o[s];
      // m: bits of those of the sixteen fours in which a block begins; k: the block to which each four belongs.
      __m256i m = _mm256_sllv_epi32(
          _mm256_set1_epi32(1),
          _mm256_sub_epi32(_mm256_loadu_si256((const __m256i*)(p + 5 * by[s] + 1)), _mm256_set1_epi32(q)));
      m = _mm256_or_si256(m, _mm256_shuffle_epi32(m, 0x4e));
      m = _mm256_or_si256(m, _mm256_shuffle_epi32(m, 0xb1));
      const Q b = _mm_or_si128(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
      const I k = _mm512_popcnt_epi32(_mm512_and_si512(_mm512_broadcastd_epi32(b), ld(TB.upto)));
      auto get = [&](int i) { return _mm512_permutexvar_epi32(k, ldu(p + i * by[s])); };
      const I u = get(2), v = get(1), x = get(3), y = get(4),
              at = _mm512_sub_epi32(R, _mm512_and_si512(u, d32(0xffff))),
              left = _mm512_max_epi32(_mm512_sub_epi32(_mm512_srli_epi32(u, 16), at), zz);
      h[s] = _mm512_shldi_epi32(_mm512_mask_min_epi32(d32(HEAD), _mm512_test_epi32_mask(at, at), left, d32(6)), get(0),
                                24);
      st(w.in[s] + q, _mm512_mask_and_epi32(d32(-256), _mm512_cmple_epi32_mask(at, _mm512_srli_epi32(v, 16)),
                                            _mm512_sub_epi32(_mm512_slli_epi32(R, 6), v), d32(64 * RING - 1)));
      stu(w.of[s] + 1 + q, _mm512_permutex2var_epi32(x, i0, y));
      stu(w.of[s] + 9 + q, _mm512_permutex2var_epi32(x, i1, y));
      o[s] += __builtin_popcount((uint16_t)_mm_cvtsi128_si32(b));
    }
    const I a = _mm512_permutex2var_epi32(h[0], i0, h[1]), b = _mm512_permutex2var_epi32(h[0], i1, h[1]),
            c = _mm512_permutex2var_epi32(h[2], i0, h[3]), d = _mm512_permutex2var_epi32(h[2], i1, h[3]);
    st(w.four[q], _mm512_permutex2var_epi64(a, j0, c));
    st(w.four[q + 4], _mm512_permutex2var_epi64(a, j1, c));
    st(w.four[q + 8], _mm512_permutex2var_epi64(b, j0, d));
    st(w.four[q + 12], _mm512_permutex2var_epi64(b, j1, d));
  }
// The DP loop in assembly (gx_walk.h); its C++ form stands under #else.
#if SS_NATIVE
#define AT(x) "i"(offsetof(Tabs, x) - offsetof(Tabs, place))
#define IN(x) "i"(MANY ? offsetof(Work, many.x) : offsetof(Work, few.x))
  __asm__ volatile(
#include "gx_walk.h"
      ::"D"(&z), "S"(TB.place), [n] "r"(N), [E] IN(E), [K] IN(K), [four] IN(four), [in] IN(in), [ins] "i"(sizeof *w.in),
      [of] IN(of), [ofs] "i"(sizeof *w.of), [hi] AT(hi), [kind] AT(kind), [over] AT(over), [both] AT(both)
      : "rax", "rbx", "rcx", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "k1", "k2", "k3", "k4", "k5", "k6",
        "k7", "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
        "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22",
        "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30");
#undef AT
#undef IN
#else
  auto mx = [](I a, I b) { return _mm512_max_epi32(a, b); };
  auto q = [](const void* p) { return _mm_load_si128((const Q*)p); };
  const I hi = d32(~LOW), both = ld(TB.both);
  I H = zz, K = zz, X = zz, C = zz, T[4] = {zz, zz, zz, zz};
  for (int s = 0; s < 4; s++) st(w.K[s], zz);
  // C: running sum of gains along each diagonal, with the place. T: a piece may begin behind one of the last four
  // columns; X: the best beginning; e: the best line that ends here.
  for (size_t r = 4; r < N; r++) {
    const int i = r & 3;
    I g = zz, from = zz;
    for (int s = 0; s < 4; s++)
      g = _mm512_mask_broadcast_i32x4(g, 15 << 4 * s,
                                      _mm_loadu_si128((const Q*)((char*)&z + 16 * r + (int32_t)w.of[s][1 + (r >> 2)]))),
      from = _mm512_mask_load_epi32(from, 15 << 4 * s, (char*)w.K[i] + w.in[s][r >> 2]);
    const I how = _mm512_cvtepu8_epi32(q(w.four[r >> 2])), kind = _mm512_shuffle_epi32(how, (_MM_PERM_ENUM)0xff);
    const __mmask16 read = _mm512_mask_cmpgt_epi32_mask(0x7777, kind, d32(i + 2)),
                    shut = _mm512_mask_cmplt_epi32_mask(read, kind, d32(HEAD)),
                    on = i ? 0xffff : _mm512_cmplt_epi32_mask(kind, d32(HEAD));
    C = _mm512_mask_add_epi32(_mm512_broadcast_i32x4(q(TB.place[r >> 2])), on, C, g);
    X = _mm512_maskz_max_epu32(shut, T[i], X);
    const I e = _mm512_maskz_ternarylogic_epi32(shut, _mm512_add_epi32(X, C), hi, C, 0xe2),
            a = _mm512_castps_si512(_mm512_maskz_shuffle_ps(on, _mm512_castsi512_ps(H), _mm512_castsi512_ps(e), 0xc9)),
            u = mx(_mm512_mask_max_epi32(e, read, e, from), _mm512_shuffle_epi32(e, (_MM_PERM_ENUM)0xd0));
    H = mx(_mm512_mask_max_epi32(u, on, u, H), a);
    T[i] = _mm512_sub_epi32(_mm512_and_si512(H, hi), C);
    // K is stored twice, RING records apart, so that a read at an offset within the ring needs no wrap.
    st(w.K[r % RING],
       K = _mm512_mask_permutex2var_epi32(K, _mm512_mask_cmpgt_epi32_mask(0x7777, kind, d32(i)), how, H));
    st(w.K[r % RING + RING], K);
    st(w.E[r], _mm512_permutex2var_epi16(X, both, H));
  }
#endif
  Back<MANY ? NR : FEW> back{&w};
  for (int s = 0; s < 4; s++) back.at[s] = -w.E[N - 1][8 * s + 1] & LOW;
  if constexpr (MANY) back.end(z, n);
  else later = back;
}

// Refines the lines job(0) .. job(n - 1). Each gets room for min(LA, M) / 4 + 1 blocks from out, which is moved past
// them; own(i): fill Line::own too. then(k, due): job(due[s]) has landed in w.line[s], s < k; a line for which nothing
// was done is not named. A line is laid out (into the other of w.two) beside the gains of the one before it, and the
// tracebacks of short lines are taken while the tiles of the next line are counted.
template <class Of, class Own, class Then>
static inline void run(Work& w, int n, Of job, Blk*& out, Own own, Then then) {
  tri::Lay x;
  Back<FEW> back;

  struct {
    void operator()() {}
  } none;

  int due[4], LA = 0, s = 0, N = 0, wait = 0;  // s: slots filled; wait: lines walked, > 0 if not yet landed
  char* p = w.room;
  const Par* next = nullptr;
  for (auto& t : w.two) t.out = w.out[0], t.more = w.out[1];
  auto plan = [&](int i) {
    const Job j = job(i);
    LA = j.LA;
    next = &j.P;
    return x.plan(w.two[!w.now], j.A, j.LA, j.B, j.LB, j.blk, j.nb, j.P.R, j.P.E, j.P.T);
  };
  bool laid = n && plan(0);
  if (laid) x.close();
  for (int i = 0;;) {
    w.now ^= 1;
    const int U = !laid      ? 0
                  : wait > 0 ? tri::count(w.t(), back)
                             : tri::count(w.t(), none),
              room = (std::min(LA, w.t().M) >> 2) + 1, me = i++;
    if (wait > 0) back.end(w, wait);
    if (wait) then(abs(wait), due), wait = 0;
    if (me == n) break;
    const Par& P = *next;
    x.n = x.k = 0;
    laid = i < n && plan(i);
    if (Line& l = w.line[s]; U)
      p = l.take(p, w.t()), own(me) ? gains<true>(l, w.t(), P, U, x) : gains<false>(l, w.t(), P, U, x),
      l.end = out += room, notes(w, l, w.t(), s), N = std::max(N, l.records), due[s++] = me;
    if (laid) x.close();
    if (s == 4 || s && i == n)
      wait = N > FEW ? walk<true>(w, s, N, back), -s : (walk<false>(w, s, N, back), s), s = N = 0, p = w.room;
  }
}
#endif
// Orders up to 64 rows by the length of their lines, the longest first, so that those which are walked together end
// together. Class of a row: 63 - (pairs + 10 a block) / 8. The order affects speed only.
struct Sizes {
  uint64_t by[64] = {}, used = 0;  // by: bits of the rows of a class; used: bits of the classes
#if SS_NARROW
  void add(int k, const Blk* b, int nb) {
    int s = 10 * nb;
    for (int u = 0; u < nb; u++) s += b[u].n;
    const int c = std::max(63 - (s >> 3), 0);
    by[c] |= 1ull << k;
    used |= 1ull << c;
  }
#else
  // Enters row k. The mask picks the field n of ten blocks a load.
  void add(int k, const Blk* b, int nb) {
    I s = _mm512_setzero_si512();
    for (int u = 0; u < nb; u += 10)
      s = _mm512_add_epi16(s, _mm512_maskz_loadu_epi16(0x24924924 & _bzhi_u32(~0u, 3 * std::min(nb - u, 10)), b + u));
    const int c =
        std::max(63 - (_mm512_reduce_add_epi32(_mm512_madd_epi16(s, _mm512_set1_epi16(1))) + 10 * nb >> 3), 0);
    by[c] |= 1ull << k;
    used |= 1ull << c;
  }
#endif
  // Writes to `at` the rows whose bit is set in `on`, the longest first, and returns their number.
  int list(uint64_t on, uint8_t* at) const {
    int n = 0;
    for (uint64_t c = used; c; c &= c - 1)
      for (uint64_t u = by[_tzcnt_u64(c)] & on; u; u &= u - 1) at[n++] = _tzcnt_u64(u);
    return n;
  }
};
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// edge.h: last refinement of a line that gx.h has laid. Block ends move by up to four pairs, inward or outward (outward
// may consume the end of the neighbouring block), while that raises (pairs that fit) x lDDT (Mariani et al.,
// Bioinformatics 29:2722, 2013).
// The gains recorded by the preceding step choose the moves that are examined; their cells are counted against the new
// line in finer steps (fine.h), and the best move goes first. Pairs whose own lDDT is near the threshold are "live":
// they are counted anew, and a move shifts their margin from it (margins in bytes as in xe.h).
// A joint lies behind a block (the last joint holds the two ends of the line). It has four runs of four cells, each
// counted away from the gap: into the block before, on from its end, back from the start of the next, into the next. A
// cell stands for the move that reaches it.

#pragma once
#include "fine.h"
#include "gx.h"
#include "fit16.h"

namespace edge {
typedef __m512i I;
typedef __m512 F;

// SEP, MINB: as in cpl.h. NB: most blocks of a line; CAP: room for its pairs. LAST: gap recorded for the last joint. S,
// TOP: fixed-point steps of a gain and its largest value. INS: mask of the word lanes of cells that lie inside a block
// (the runs numbered 0 and 3 of each joint).
enum { SEP = cpl::SEP, MINB = cpl::MINB, NB = 32, CAP = 512, LAST = 99, S = 64, TOP = 1023, INS = (int)0xf00ff00f };

// LIVE: most live pairs. ST: room of the per-cell arrays. SCALE: factor, times 2^15, from the coordinate units of
// fit16.h to 16 times the units of cpl.h. WIDE: the farthest, in those units, that 16-bit words hold.
enum { LIVE = 16, ST = 64, SH = 8, SCALE = 27632, WIDE = 75 * 216 };

// BY: gain units between the levels at which cells are counted. TWO, LEAST: the levels whose counts decide on further
// tiles of 16 cells, and on leaving the line alone. NEAR: byte units between the levels of nearness to the threshold.
// FEW: number of vectors up to which all joints are read. ROUNDS: most moves.
enum { BY = 2, TWO = 2, LEAST = 4, NEAR = 12, FEW = 5, ROUNDS = 4 };

// Settings of the step. Among them: most = largest z.M accepted, trim = most pairs an end moves inward, top = limit on
// the gain of one cell, keep = added to the gain of every move, two and three = counts of wanted cells beyond which a
// second and a third tile of 16 are used.
struct Par {
  float out, gain, thr, tg, mu, l1, fa, fb, lam;
  int most, trim, keep, top, two, three, flip;
  float fine;
};

// One chain of the pair.
struct Side {
  const fit16::Res* r;  // residues as 16-bit coordinates (fit16.h), 8 bytes each
  int L, sh;  // L: length; sh: the chain's shift as in cpl.h
};

// Constant lane tables. A vector of 32 words holds two joints of 16 cells: word w is cell w & 3 of run (w >> 2) & 3 of
// joint w >> 4.
struct alignas(64) Tabs {
  int16_t io[32], rec[32], far[32], other[32], head[32], tail[32], off[32], even[32], pair[32], steps[32];
  uint8_t gap[64], lim[64], up[64], over[64], under[64];
  int32_t turn[16], xy[16];

  Tabs() {
    for (int i = 0; i < 64; i++) {
      const int w = i >> 1, d = w & 3;
      io[w] = w;
      // dword of cell w among 8 residues round each block end
      turn[w & 15] = (w & 8) * 2 + 2 * (w & 4 ? 4 + d : 3 - d);
      xy[w & 15] = 2 * (w & 15);
      pair[w] = 2 * (w >> 3);
      steps[w] = w & 7;
      rec[w] = 8 * (w & 4 ? 4 + d : 3 - d) + 1;  // word of the cell's gain among 8 records of 8 words
      far[w] = d;  // place of the cell in its run, 0 nearest the gap
      other[w] = w ^ 8;  // same place in the partner run (0 with 2, 1 with 3)
      head[w] = other[w] & ~3;  // first cell of the partner run
      tail[w] = other[w] | 3;  // last cell of the partner run
      off[w] = w & 4 ? d : -1 - d;  // residue of the cell, relative to the block end or start
      even[w] = 2 * w;
      gap[i] = 2 * (w >> 4) + (i & 1);  // byte shuffle: a joint's gap word to its 16 lanes
      lim[i] = i & 1 ? 128 : 4 * (w >> 4) + (w >> 2 & 3);  // byte shuffle: the limit byte of a run to its 4 lanes
      up[i] = i;
      over[i] = (1 << std::min(((i & 15) + BY - 1) / BY, 7)) - 1;  // bit j set if gain i > j * BY
      under[i] = 7 & -(1 << std::min(i / NEAR, 3));  // bit j (0..2) set if distance i < (j + 1) * NEAR
    }
  }
};

static const Tabs T;
static const fine::Tabs FT;

// With SS_NARROW the form in edge2.h replaces the rest of this file.
#if SS_NARROW
#include "edge2.h"
#else
// Scratch of run(). p: the pairs of the line, planes (x, y) and (z, norm term) of A, then of B; c: the chosen cells
// alike. a, b, q: two words a joint, for the end of the block before and the start of the next: residue in A, residue
// in B, place in the line with the gaps (limited to SEP + 4) counted. gap: the limited gap of a joint. lim: a byte for
// each run, the farthest move (bit 6: a block of MINB pairs). own, need: gain of the move to a cell, best gain of a
// move over it. sel, id: the chosen cells as bits and as numbers. near: a pair's distance from the threshold; v: its
// place, modulo 256.
struct alignas(64) Work {
  int32_t p[4][CAP + 32], c[4][ST], d[LIVE / 4][32], at[16];
  float y[4][ST];
  I need[NB / 2], own[NB / 2], ix[2][LIVE / 4][2];
  int16_t by[4][32];
  uint16_t a[2 * NB + 32], b[2 * NB + 32], q[2 * NB + 32], gap[NB + 32], sel[32], id[96], who[32];
  uint32_t lim[NB + 16], four[NB / 2];
  alignas(64) uint8_t v[CAP + 64], near[CAP + 64];
};

// X in all 32-bit lanes, by a single broadcast load.
template <int X> static inline I c32() {
#if SS_NATIVE
  static const int x = X;
  I r;
  __asm__("vpbroadcastd %1, %0" : "=v"(r) : "m"(x));
  return r;
#else
  return _mm512_set1_epi32(X);
#endif
}

template <int X> static inline I c16() { return c32<int((X & 0xffff) * 0x10001u)>(); }  // X in all 16-bit lanes

template <int X> static inline I cb8() { return c32<int((X & 0xff) * 0x1010101u)>(); }  // X in all bytes
// Masked permutes of y by the indices i that write the lanes k of x in place. The assembly form does what the intrinsic
// does, without a copy of the register.
#if SS_NATIVE
#define EDGE_PICK(name, ins, M, intr)                                      \
  static inline void name(I& x, M k, I i, I y) {                           \
    __asm__(ins " %3, %2, %0%{%1%}" : "+v"(x) : "Yk"(k), "v"(i), "vm"(y)); \
  }
#else
#define EDGE_PICK(name, ins, M, intr) \
  static inline void name(I& x, M k, I i, I y) { x = intr(x, k, i, y); }
#endif
EDGE_PICK(pick8, "vpermb", __mmask64, _mm512_mask_permutexvar_epi8)
EDGE_PICK(pick32, "vpermd", __mmask16, _mm512_mask_permutexvar_epi32)

// Refines the line blk (z.got blocks) that has just been evaluated in z. The new line goes to out, which needs room for
// 16 blocks beyond the line; 0 is returned if the line stays as it is.
static inline int run(Work& w, const Par& P, gx::Line& z, const Side A, const Side B, const Blk* blk, Blk* out) {
  auto tb = [](const void* p) { return _mm512_load_si512(p); };
  auto ldu = [](const void* p) { return _mm512_loadu_si512(p); };
  auto stu = [](void* p, I x) { _mm512_storeu_si512(p, x); };
  auto w16 = [](int x) { return _mm512_set1_epi16(x); };
  auto d32 = [](int x) { return _mm512_set1_epi32(x); };
  auto all = [](float x) { return _mm512_set1_ps(x); };
  auto b8 = [](int x) { return _mm512_set1_epi8(x); };
  const I zero = _mm512_setzero_si512(), low = c32<0xffff>(), far = tb(T.far), io = tb(T.io);
  int nb = z.got;
  if (!nb) return 0;
  if (nb > NB || z.M > P.most) return NO_ROOM("edge.h");
  int m = 0;
  // Collects the per-pair bytes of z.own[0] in w.near, part by part (z.was[1]: offset in the low word, count in the
  // high).
  for (int i = z.parts; i--;) {
    const uint32_t x = z.was[1][i];
    const int8_t* s = z.own[0] + (x & 0xffff);
    stu(w.near + m, ldu(s));
    if (__builtin_expect(x >> 16 > 64, 0))
      for (size_t t = 64; t < x >> 16; t += 64) stu(w.near + m + t, ldu(s + t));
    m += x >> 16;
  }
  // From the blocks, a vector at a time: the ends, gaps, places and limits of every joint.
  {
    I was = zero;
    uint32_t first;
    memcpy(&first, blk, 4);
#pragma GCC unroll 1
    for (int k = 0; k < nb; k += 15) {  // steps of 15: the 16th block only lends its start
      const int left = std::min(nb - k, 16);
      const uint64_t in = _bzhi_u64(~0ull, 3 * left);
      // lane of the last joint, if it is in this vector
      const __mmask16 last = 0x8000 >> (16 - left + (nb - k > 15) * 16);
      const I u = _mm512_maskz_loadu_epi16(in, blk + k),
              v = _mm512_maskz_loadu_epi16(in >> 32, (const uint16_t*)(blk + k) + 32),
              n = _mm512_permutex2var_epi16(u, tb(tri::TB.nn), v), s = _mm512_permutex2var_epi16(u, tb(tri::TB.ab), v);
      auto least = [](I x) { return _mm512_min_epu16(x, _mm512_rol_epi32(x, 16)); };
      auto next = [](I x) { return _mm512_alignr_epi32(x, x, 1); };
      // e: block ends (A in the low word, B in the high); t: start of the next block, for the last joint the chain
      // lengths; gap: the smaller of the two gaps, limited to SEP + 4; o: as t, but the last joint gets the start of
      // the first block.
      const I e = _mm512_add_epi16(s, n), t = _mm512_mask_set1_epi32(next(s), last, A.L | B.L << 16),
              g = _mm512_sub_epi16(t, e), gap = _mm512_min_epu16(least(g), c16<SEP + 4>()),
              o = _mm512_mask_set1_epi32(t, last, first);
      // re, rs: pairs that the block before and the block behind the joint can lose and still keep MINB.
      const I re = _mm512_sub_epi16(n, c16<MINB>()),
              rs = _mm512_mask_set1_epi32(next(re), last, (blk->n - MINB) * 0x10001);
      // the two gaps differ: an end may eat into the neighbour
      const __mmask16 eat = _mm512_mask_cmpneq_epi32_mask(~last, g, _mm512_rol_epi32(g, 16));
      // a block of exactly MINB pairs is eaten whole
      const __mmask16 fe = _mm512_testn_epi32_mask(re, re), fs = _mm512_testn_epi32_mask(rs, rs);
      // ge, gs: room to grow on from the end and back from the start; before the first block, the smaller of its two
      // starts.
      const I ge = _mm512_mask_add_epi32(gap, eat, gap, _mm512_mask_mov_epi32(rs, fs, c16<MINB>())),
              gs = _mm512_mask_mov_epi32(
                  _mm512_mask_add_epi32(gap, eat, gap, _mm512_mask_mov_epi32(re, fe, c16<MINB>())), last,
                  least(d32(first)));
      // Running sum of block lengths and limited gaps across the lanes; was carries it into the next vector.
      I x = _mm512_add_epi16(n, gap);
      x = _mm512_add_epi16(x, _mm512_alignr_epi32(x, zero, 15));
      x = _mm512_add_epi16(x, _mm512_alignr_epi32(x, zero, 14));
      x = _mm512_add_epi16(x, _mm512_alignr_epi32(x, zero, 12));
      x = _mm512_add_epi16(_mm512_add_epi16(x, was), _mm512_alignr_epi32(x, zero, 8));
      was = _mm512_permutexvar_epi32(c32<14>(), x);
      auto two = [&](I a, I c) { return _mm512_or_si512(a, _mm512_slli_epi16(c, 8)); };
      auto in4 = [&](I a) { return _mm512_min_epu16(a, w16(P.trim)); };
      auto on4 = [&](I a) { return _mm512_min_epu16(a, c16<4>()); };
      stu(w.a + 2 * k, _mm512_ternarylogic_epi32(low, e, _mm512_slli_epi32(o, 16), 0xca));
      stu(w.b + 2 * k, _mm512_ternarylogic_epi32(low, _mm512_srli_epi32(e, 16), o, 0xca));
      stu(w.q + 2 * k,
          _mm512_ternarylogic_epi32(low, _mm512_sub_epi16(x, gap), _mm512_maskz_mov_epi32(~last, x), 0xca));
      // Limit bytes of the four runs; bit 6 marks the two runs that shrink or eat a block of exactly MINB pairs.
      const I lim = _mm512_maskz_ternarylogic_epi32(_bzhi_u32(0xffff, left), low, two(in4(re), on4(ge)),
                                                    two(on4(gs), in4(rs)), 0xca),
              f = _mm512_mask_or_epi32(lim, fe, lim, c32<0x00400040>());
      stu(w.lim + k, _mm512_mask_or_epi32(f, fs, f, c32<0x40004000>()));
      _mm256_storeu_si256((__m256i*)(w.gap + k), _mm512_cvtepi32_epi16(_mm512_mask_set1_epi32(gap, last, LAST)));
    }
    w.lim[nb] = 0;
  }
  // Guard records before and behind the gains in z.g.
  const __m128i bar = _mm_set1_epi32(gx::BAR * (1 << gx::SH));
  _mm_store_si128((__m128i*)z.g[-1], bar);
  _mm_store_si128((__m128i*)z.g[z.M], bar);
  // The gain that the preceding step recorded for every move (own), and the best gain of any move that passes over a
  // cell (need).
  const int U = (nb + 1) >> 1;  // vectors of two joints
  const int32_t* g = z.g[0];
  I over = zero, under = zero;
  // Per 64-bit lane: transposes the 8 x 8 bits and adds to each byte of c how many bytes of bits have that bit set.
  auto count = [&](I& c, I bits) {
    c = _mm512_adds_epu8(
        c, _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8(_mm512_set1_epi64(0x8040201008040201), bits, 0)));
  };
  for (int u = 0; u < U; u++) {
    I x = tb(T.rec);
    // The gain words of the eight cells round each of the four block ends of the two joints.
    for (int i = 0; i < 4; i++) {
      const int32_t* p = g + z.cell[i & 1][nb - 2 * u - (i >> 1)] - (i & 1 ? 16 : 12);
      x = _mm512_mask2_permutex2var_epi16(ldu(p), x, 0xffu << 8 * i, ldu(p + 16));
    }
    // Cells inside a block count negatively, as the pair is lost; each gain is limited to P.top. The sum along a run is
    // then the gain of the move that reaches the cell.
    x = _mm512_min_epi16(_mm512_mask_sub_epi16(x, INS, zero, x), w16(P.top));
    x = _mm512_adds_epi16(x, _mm512_slli_epi64(x, 16));
    x = _mm512_adds_epi16(x, _mm512_slli_epi64(x, 32));
    int32_t a;
    int64_t b;
    memcpy(&a, w.gap + 2 * u, 4);
    memcpy(&b, w.lim + 2 * u, 8);
    const I gap = _mm512_shuffle_epi8(d32(a), tb(T.gap)), lim = _mm512_shuffle_epi8(_mm512_set1_epi64(b), tb(T.lim));
    const __mmask32 four = _mm512_test_epi16_mask(lim, c16<64>());
    _store_mask32((__mmask32*)w.four + u, four);
    const I to = _mm512_mask_add_epi16(gap, ~four, gap, far);
    // An outward move that passes the gap also gets the gain of the inward move that it forces on the neighbour (of its
    // last cell where a block of MINB pairs is eaten whole).
    x = _mm512_mask_adds_epi16(
        x, _mm512_mask_cmpge_epi16_mask(~INS, far, gap), x,
        _mm512_permutexvar_epi16(_mm512_mask_mov_epi16(_mm512_sub_epi16(tb(T.other), gap), four, tb(T.tail)), x));
    // Moves beyond the limit of their run get 0; the others P.keep more, and 0 at least.
    w.own[u] = x = _mm512_maskz_max_epi16(_mm512_cmplt_epi16_mask(far, _mm512_and_si512(lim, c16<7>())),
                                          _mm512_adds_epi16(x, w16(P.keep)), zero);
    // Maximum from each cell to the far end of its run; a cell inside a block is also passed by outward moves from
    // across the gap.
    x = _mm512_max_epi16(x, _mm512_srli_epi64(x, 16));
    x = _mm512_max_epi16(x, _mm512_srli_epi64(x, 32));
    w.need[u] = x = _mm512_mask_max_epi16(x, _mm512_mask_cmple_epi16_mask(INS, to, c16<3>()), x,
                                          _mm512_permutexvar_epi16(_mm512_add_epi16(tb(T.head), to), x));
    count(over, _mm512_shuffle_epi8(tb(T.over), _mm512_min_epu16(x, c16<15>())));
  }
  // Live pairs are those nearest to the threshold: each byte becomes its distance from gx::SC / 2 (255 behind the last
  // pair), and the pairs are counted by level of nearness.
  for (int i = 0; i < m; i += 64) {
    const I e = _mm512_mask_abs_epi8(b8(-1), _bzhi_u64(~0ull, std::min(m - i, 64)),
                                     _mm512_subs_epi8(tb(w.near + i), cb8<gx::SC / 2>()));
    _mm512_store_si512(w.near + i, e);
    count(under, _mm512_permutexvar_epi8(_mm512_min_epu8(e, cb8<63>()), tb(T.under)));
  }
  // Sums of the counts over the vector: cells = a byte for each level of gain, by = a byte for each level of nearness.
  over = _mm512_adds_epu8(_mm512_shuffle_i64x2(over, under, 0x44), _mm512_shuffle_i64x2(over, under, 0xee));
  over = _mm512_adds_epu8(over, _mm512_shuffle_i64x2(over, over, 0xb1));
  over = _mm512_adds_epu8(over, _mm512_shuffle_epi32(over, (_MM_PERM_ENUM)0x4e));
  const uint64_t cells = _mm_cvtsi128_si64(_mm512_castsi512_si128(over));
  const uint32_t by = _mm_cvtsi128_si32(_mm512_extracti32x4_epi32(over, 2));
  if (!(cells >> 8 * LEAST & 255)) return 0;  // no cell above level LEAST: the line stays
  // level: the widest nearness that holds at most LIVE pairs (else the narrowest); nl live pairs, in ng groups of four;
  // room: slots for cells, one to three tiles of 16 less the live pairs, 32 at most; t: the lowest level of gain that
  // no more than room cells exceed.
  const int level = ((by >> 8 & 255) <= LIVE) + ((by >> 16 & 255) <= LIVE),
            nl = std::min<int>(by >> 8 * level & 255, LIVE), ng = nl + 3 >> 2, want = (cells >> 8 * TWO & 255) + nl,
            room = std::min(32, 16 + 16 * (want > P.two) + 16 * (want > P.three) - nl),
            t = __builtin_popcount(
                mask_bits(_mm_mask_cmpgt_epu8_mask(127, _mm512_castsi512_si128(over), _mm_set1_epi8(room))));
  int n = 0;
  I id = io;
  const I bound = w16(t * BY);
  // Chooses the cells whose need is over the bound: their numbers go to w.id (bit 14: block of MINB pairs, bit 15: the
  // cell's own move is over the bound too), their bits to w.sel, their coordinates in both chains to w.c.
  for (int u = 0; u < U; u++, id = _mm512_add_epi16(id, c16<32>())) {
    const __mmask32 k = _mm512_cmpgt_epi16_mask(w.need[u], bound);
    const uint32_t b = _cvtmask32_u32(k);
    const I x = _mm512_mask_add_epi16(id, _load_mask32((__mmask32*)w.four + u), id, c16<0x4000>());
    stu(w.id + n, _mm512_maskz_compress_epi16(
                      k, _mm512_mask_add_epi16(x, _mm512_cmpgt_epi16_mask(w.own[u], bound), x, c16<-32768>())));
    memcpy(w.sel + 2 * u, &b, 4);
    auto get = [&](int h, const fit16::Res* p, const uint16_t* e, int at, __mmask16 on) {
      const I x = ldu(p + e[0] - 4), y = ldu(p + e[1] - 4), i = tb(T.turn);
      stu(w.c[h] + at, _mm512_maskz_compress_epi32(on, _mm512_permutex2var_epi32(x, i, y)));
      stu(w.c[h + 1] + at,
          _mm512_maskz_compress_epi32(on, _mm512_permutex2var_epi32(x, _mm512_add_epi32(i, c32<1>()), y)));
    };
    auto joint = [&](int j, int at, __mmask16 on) {
      get(0, A.r, w.a + 2 * j, at, on);
      get(2, B.r, w.b + 2 * j, at, on);
    };
    // With more than FEW vectors, those without a chosen cell are not read.
    if (__builtin_expect(U <= FEW || b, 1))
      joint(2 * u, n, k), joint(2 * u + 1, n + __builtin_popcount(b & 0xffff), _kshiftri_mask32(k, 16));
    if ((n += __builtin_popcount(b)) > 32) return 0;  // more than 32 cells: the line stays
  }
  if (!n) return 0;
  // Origin of the coordinates below: the first pair of the middle block, in each chain.
  const fit16::Res* mid[2] = {A.r + blk[nb >> 1].a, B.r + blk[nb >> 1].b};
  const int sh[2] = {std::min(A.sh + 10, 14), std::min(B.sh + 10, 14)};
  // All pairs of the line side by side in w.p, relative to that origin and scaled by SCALE / 2^15; w.v gets their
  // places in the line.
  for (int k = 0, r = 0; k < nb; k++) {
    const size_t n = blk[k].n;
    const fit16::Res* s[2] = {A.r + blk[k].a, B.r + blk[k].b};
    __m128i at = _mm_add_epi8(_mm_set1_epi8(w.q[2 * k] - n), _mm_load_si128((const __m128i*)T.up));
    size_t t = 0;
    do {
      for (int h = 0; h < 2; h++) {
        int64_t o;
        memcpy(&o, mid[h], 8);
        auto l = [&](int i) {
          return _mm512_mulhrs_epi16(_mm512_sub_epi16(ldu(s[h] + t + i), _mm512_set1_epi64(o)),
                                     _mm512_set1_epi64(SCALE * 0x100010001));
        };
        const I u = l(0), v = l(8), xy = _mm512_permutex2var_epi32(u, tb(T.xy), v),
                zz = _mm512_permutex2var_epi32(u, _mm512_add_epi32(tb(T.xy), c32<1>()), v);
        // e = squared norm of the point; the upper 16 bits of (2^sh - e) << (15 - sh) are stored beside z.
        I e = _mm512_madd_epi16(xy, xy);
        dpwssd(e, zz, zz);
        stu(w.p[2 * h] + r + t, xy);
        stu(w.p[2 * h + 1] + r + t,
            _mm512_ternarylogic_epi32(
                low, zz, _mm512_sll_epi32(_mm512_sub_epi32(d32(1 << sh[h]), e), _mm_cvtsi32_si128(15 - sh[h])), 0xca));
      }
      _mm_storeu_si128((__m128i*)(w.v + r + t), at);
      at = _mm_add_epi8(at, _mm_set1_epi8(16));
    } while (__builtin_expect((t += 16) < n, 0));
    r += n;
  }
  // Where the shift sh of either side exceeds 3, check that every coordinate word of the pairs stays within WIDE, the
  // farthest that 16-bit words hold (planes 1 and 3: low words only). Otherwise the line stays as it came.
  if (std::max(A.sh, B.sh) > 3) {
    I x = zero;
    for (int i = 0; i < m; i += 16)
      for (int h = 0; h < 4; h++)
        x = _mm512_max_epu16(
            x, _mm512_maskz_abs_epi16(h & 1 ? 0x55555555 : -1,
                                      _mm512_maskz_load_epi32(_bzhi_u32(0xffff, std::min(m - i, 16)), w.p[h] + i)));
    if (_cvtmask32_u32(_mm512_cmpgt_epu16_mask(x, c16<WIDE>()))) return NO_ROOM("edge.h");
  }
  I lv = zero, in = zero, of = zero;
  int i = 0, j = 0;
  // Collect up to LIVE live pairs, those whose byte in w.near is under the limit of this level: lv = their entries of
  // w.v, in = index within the group of 64 pairs, of = number of that group. They form the columns behind the cells.
  do {
    const __mmask64 k = _mm512_cmplt_epu8_mask(tb(w.near + i), b8(NEAR * (level + 1))), to = ~0ull << j;
    const I by = _mm512_sub_epi8(tb(T.up), b8(j));
    pick8(lv, to, by, _mm512_maskz_compress_epi8(k, tb(w.v + i)));
    pick8(in, to, by, _mm512_maskz_compress_epi8(k, tb(T.up)));
    pick8(of, to, zero, d32(i >> 6));
    j = std::min<int>(j + __builtin_popcountll(_cvtmask64_u64(k)), LIVE);
  } while ((i += 64) < m);
  // Copy the four coordinate planes of the live pairs from w.p to w.c, behind the n cells. left counts the vectors of
  // 16 down to the one that holds the pair; the low four bits of at pick the lane there.
  {
    const I at = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(in));
    I a = zero, b = zero, c = zero, d = zero,
      left = _mm512_add_epi32(_mm512_srli_epi32(at, 4),
                              _mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm512_castsi512_si128(of)), 2));
    const int32_t *p = w.p[0], *end = p + m;
    do {
      const __mmask16 k = _mm512_testn_epi32_mask(left, left);
      left = _mm512_sub_epi32(left, c32<1>());
      pick32(a, k, at, tb(p));
      pick32(b, k, at, tb(p + CAP + 32));
      pick32(c, k, at, tb(p + 2 * (CAP + 32)));
      pick32(d, k, at, tb(p + 3 * (CAP + 32)));
    } while ((p += 16) < end);
    stu(w.c[0] + n, a);
    stu(w.c[1] + n, b);
    stu(w.c[2] + n, c);
    stu(w.c[3] + n, d);
  }
  _mm512_store_si512(w.at, lv);
  // Filler behind both arrays, so that groups of four entries can be read past the end.
  for (int h = 0; h < 4; h++) _mm_storeu_si128((__m128i*)(w.c[h] + n + nl), _mm_set1_epi32((unsigned)h << 31));
  for (int h = 0; h < 4; h++) _mm_storeu_si128((__m128i*)(w.p[h] + m), _mm_set1_epi32((unsigned)h << 31));
  // Decode the cell ids, one 16-bit lane a cell: d = bits 0-1, depth in its run; l = bits 0-3, place in its joint; k =
  // joint; end = block end (two a joint); step = offset of the cell from that end; o = the same place on the other side
  // of the joint.
  id = tb(w.id);
  const I k = _mm512_srli_epi16(id, 4), end = _mm512_srli_epi16(id, 3), gap = _mm512_permutexvar_epi16(k, tb(w.gap)),
          sel = _mm512_permutexvar_epi16(k, tb(w.sel)), d = _mm512_and_si512(id, c16<3>()),
          l = _mm512_and_si512(id, c16<15>()), step = _mm512_permutexvar_epi16(id, tb(T.off)),
          o = _mm512_xor_si512(l, c16<8>());
  // Position of every cell: the entry of its block end in the table p (64 words) plus its offset.
  auto place = [&](const uint16_t* p) {
    return _mm512_add_epi16(_mm512_permutex2var_epi16(tb(p), end, tb(p + 32)), step);
  };
  // Position bytes of all columns: the n cells from w.q, then the live pairs.
  const I from = _mm512_mask_permutexvar_epi8(_mm512_castsi256_si512(_mm512_cvtepi16_epi8(place(w.q))), ~0ull << n,
                                              _mm512_sub_epi8(tb(T.up), b8(n)), lv);
  const __mmask32 four = _mm512_test_epi16_mask(id, c16<0x4000>());
  // Number of chosen cells of the joint (bits of sel) at places under x.
  auto below = [&](I x) { return _mm512_popcnt_epi16(_mm512_sllv_epi16(sel, _mm512_sub_epi16(c16<16>(), x))); };
  // Index of the cell in the neighbouring block up to which a growing move eats once it has used up the gap.
  const I other =
      _mm512_add_epi16(_mm512_sub_epi16(io, below(l)),
                       below(_mm512_mask_mov_epi16(_mm512_sub_epi16(o, gap), four, _mm512_or_si512(o, c16<3>()))));
  // on: the two middle runs, whose cells add a pair; last: the joint that holds the two ends of the line.
  const __mmask32 on = _mm512_test_epi16_mask(_mm512_add_epi16(id, c16<4>()), c16<8>()),
                  last = _mm512_cmpeq_epi16_mask(gap, c16<LAST>());
  // plus: cells that add a pair; off: those beyond an end of the line
  const uint32_t plus = _cvtmask32_u32(on), off = _cvtmask32_u32(_kand_mask32(on, last));
  // eats: a growing move that goes past the gap into the neighbour; side: the cell belongs to the start of the next
  // block; grows: runs whose cells lie forward of their block end (positive offset).
  const __mmask32 eats = _mm512_mask_cmpge_epi16_mask(on, d, gap), side = _mm512_test_epi16_mask(id, c16<8>()),
                  grows = _mm512_test_epi16_mask(id, c16<4>());
  // e = signed shift of the moved block end, f = pairs eaten from the neighbour (four if bit 14 of the id is set).
  // w.by[0] = change of the end of the block before, w.by[1] = shift of the start of the block behind.
  const I one16 = c16<1>(), e = _mm512_mask_add_epi16(step, grows, step, one16),
          f = _mm512_maskz_mov_epi16(
              eats, _mm512_mask_mov_epi16(_mm512_sub_epi16(_mm512_add_epi16(d, one16), gap), four, c16<4>()));
  _mm512_store_si512(w.by[0], _mm512_mask_sub_epi16(e, side, zero, f));
  _mm512_store_si512(w.by[1], _mm512_mask_mov_epi16(f, side, e));
  // w.by[2], w.by[3]: byte offsets in out of the block before and behind the joint (last joint: the first block).
  {
    const I at = _mm512_mullo_epi16(_mm512_and_si512(k, c16<31>()), c16<sizeof(Blk)>());
    _mm512_store_si512(w.by[2], at);
    _mm512_store_si512(w.by[3], _mm512_maskz_add_epi16(~last, at, c16<sizeof(Blk)>()));
  }
  // Key that closes cells once a move is chosen: all cells of a joint share it; the two ends of the line are apart.
  const I who = _mm512_and_si512(end, _mm512_mask_set1_epi16(c16<62>(), last, 63));
  _mm512_store_si512(w.who, who);
  // z.sum = n1 n2 c1 c2 of the line before. L: its lDDT estimated from c1 / n1 and c2 / n2, scaled by P.l1, at least
  // 0.05. j1, j2, k1, k2 weigh the counts and sums of a cell in its gain, in steps of 1 / S; less: the charge on growth
  // beyond the ends of the line.
  const F u1 = all(1), s = _mm512_cvtepi32_ps(_mm512_broadcast_i32x4(_mm_load_si128((const __m128i*)z.sum))),
          r = ss_rcp(_mm512_max_ps(s, u1)), h = _mm512_mul_ps(_mm512_permute_ps(s, 0xee), r),
          L = _mm512_max_ps(
              _mm512_mul_ps(_mm512_add_ps(_mm512_permute_ps(h, 0), _mm512_permute_ps(h, 0x55)), all(.125f * P.l1)),
              all(.05f)),
          fit = _mm512_min_ps(_mm512_fmadd_ps(L, all(P.fb), all(P.fa)), u1),
          j12 = _mm512_mul_ps(_mm512_mul_ps(fit, all(S * P.mu * z.m)), r),
          k12 = _mm512_mul_ps(j12, _mm512_mul_ps(ss_rcp(L), all(.25f))), k1 = _mm512_permute_ps(k12, 0),
          k2 = _mm512_permute_ps(k12, 0x55), j1 = _mm512_permute_ps(j12, 0), j2 = _mm512_permute_ps(j12, 0x55),
          less = _mm512_mul_ps(fit, all(S * P.out));
  const fine::Tile Z(FT);
  const I near = tb(tri::TB.near), reach = cb8<-cpl::NEAR>(), one = cb8<1>();
  I v[3] = {};
  uint64_t trim[2];
  // Byte masks, four bytes a 32-bit lane, of the cells that remove a pair.
  for (int u = 0; u < 2; u++) trim[u] = _pdep_u64(~plus >> 16 * u, 0x1111111111111111) * 15;
  // Sixteen columns at a time (cells, then live pairs) are counted against the m pairs of the line. A 32-bit lane is a
  // column, its four bytes are four pairs.
  for (int u = 0; 16 * u < n + nl; u++) {
    // The columns of chain h for cpl.h: x, y; z beside a constant set by sh; minus half the squared length. Cells are
    // first centred on mid[h] and scaled by SCALE / 2^15; live pairs are in these units already.
    auto col = [&](int h) {
      const __mmask32 raw = _bzhi_u64(~0ull, 2 * std::max(n - 16 * u, 0));
      int32_t o[2];
      memcpy(o, mid[h], 8);
      auto l = [&](int i) {
        const I x = tb(w.c[2 * h + i] + 16 * u);
        return _mm512_mask_mulhrs_epi16(x, raw, _mm512_sub_epi16(x, d32(o[i])), c16<SCALE>());
      };
      const I xy = l(0), zz = _mm512_and_si512(l(1), low);
      I e = _mm512_madd_epi16(xy, xy);
      dpwssd(e, zz, zz);
      return cpl::Col{xy, _mm512_or_si512(zz, d32(1 << (16 + sh[h]))), _mm512_srai_epi32(_mm512_sub_epi32(zero, e), 1)};
    };
    const cpl::Col X = col(0), Y = col(1);
    // SEP - 1 less the position of the column, in all four bytes of its lane.
    const I f =
        _mm512_sub_epi8(cb8<SEP - 1>(), _mm512_permutexvar_epi8(_mm512_add_epi8(tb(tri::TB.wide), b8(16 * u)), from));
    I c[4] = {}, self = zero;
    // Four pairs at p (planes st entries apart, position bytes at) against the columns. Returns the steps of agreement
    // of each couple. s = SEP - 1 + position of the pair - position of the column; ka, kb: couples far enough apart
    // along the line and within reach in the first and in the second chain.
    auto four = [&](const int32_t* p, int st, int at, I& s, __mmask64& ka, __mmask64& kb)
        __attribute__((always_inline)) {
      I ha, hb;
      const I o = Z.steps<SH>(X, Y, p, st, ha, hb);
      s = _mm512_add_epi8(f, d32(at));
      const __mmask64 apart = _mm512_cmpge_epu8_mask(s, near);
      ka = _mm512_mask_cmpge_epi8_mask(apart, ha, reach);
      kb = _mm512_mask_cmpge_epi8_mask(apart, hb, reach);
      return o;
    };
    // c[0], c[1]: couples within reach in either chain; c[2], c[3]: their steps, in saturating sums.
    for (int i = 0; i < m; i += 4) {
      I s;
      __mmask64 ka, kb;
      int at;
      memcpy(&at, w.v + i, 4);
      const I o = four(w.p[0] + i, CAP + 32, at, s, ka, kb);
      c[0] = _mm512_mask_add_epi8(c[0], ka, c[0], one);
      c[1] = _mm512_mask_add_epi8(c[1], kb, c[1], one);
      c[2] = _mm512_mask_adds_epu8(c[2], ka, c[2], o);
      c[3] = _mm512_mask_adds_epu8(c[3], kb, c[3], o);
    }
    // Cells against four live pairs a group: w.ix holds, for either chain, indices into the table of 64 bytes made
    // below (16 bytes a live pair, 8 a chain, by steps). 7: no couple; 6: a removed cell that is the live pair itself.
    for (int g = 0; g < ng && 16 * u < n; g++) {
      I s;
      __mmask64 ka, kb;
      const I o = four(w.c[0] + n + 4 * g, ST, w.at[g], s, ka, kb);
      const __mmask64 k =
          _mm512_mask_cmpeq_epi8_mask(trim[u] & 0x1111111111111111ull * _bzhi_u32(15, nl - 4 * g), s, cb8<SEP - 1>());
      w.ix[u][g][0] = _mm512_mask_mov_epi8(_mm512_mask_add_epi8(cb8<7>(), ka, o, c32<0x30201000>()), k, cb8<6>());
      w.ix[u][g][1] = _mm512_mask_add_epi8(cb8<7>(), kb, o, c32<0x38281808>());
      self = _mm512_mask_mov_epi8(self, k, one);
    }
    // The four bytes of each lane are summed; w.y keeps the counts and sums of every column as floats.
    F y[4];
    for (int i = 0; i < 4; i++) {
      I x = zero;
      dpbusd(x, c[i], one);
      _mm512_store_ps(w.y[i] + 16 * u, y[i] = _mm512_cvtepi32_ps(x));
    }
    // Gain of one cell in steps of 1 / S. own = 8 x own lDDT; ramp = soft count of a pair that fits, linear over a
    // width P.tg about P.thr (none for a cell that is a live pair, which is counted exactly below). The sign turns for
    // cells that remove a pair; the size is limited to TOP / 8.
    const F b0 = all(S * P.lam), b1 = _mm512_mask_sub_ps(b0, off >> (16 * u & 16), b0, less),
            own = _mm512_fmadd_ps(y[2], ss_rcp(_mm512_max_ps(y[0], u1)),
                                  _mm512_mul_ps(y[3], ss_rcp(_mm512_max_ps(y[1], u1)))),
            ramp = _mm512_maskz_min_ps(
                _mm512_testn_epi32_mask(self, self),
                _mm512_max_ps(_mm512_fmadd_ps(own, all(S * .125f / P.tg), all(S * (.5f - P.thr / P.tg))),
                              _mm512_setzero_ps()),
                all(S)),
            x = _mm512_add_ps(
                _mm512_fmadd_ps(y[2], k1,
                                _mm512_fmadd_ps(y[3], k2, _mm512_fnmadd_ps(y[0], j1, _mm512_fnmadd_ps(y[1], j2, b1)))),
                ramp);
    v[u] = _mm512_cvtps_epi32(
        _mm512_range_ps(_mm512_mask_sub_ps(x, ~plus >> (16 * u & 16), _mm512_setzero_ps(), x), all(TOP / 8), 2));
  }
  // Cells at depth 1 or more, and 2 or more, in their run: masks for the running sums along a run.
  const __mmask32 d1 = _mm512_cmpge_epi16_mask(d, c16<1>()), d2 = _mm512_cmpge_epi16_mask(d, c16<2>());
  // How far each live pair is from the threshold (margin), as a signed byte in w.at, and what every move adds to that,
  // in w.d[group of four live pairs][cell].
  {
    auto get = [&](int h) { return _mm512_loadu_ps(w.y[h] + n); };
    auto inv = [&](int h) { return ss_rcp(_mm512_max_ps(get(h), u1)); };
    const F r1 = inv(0), r2 = inv(1), o1 = _mm512_mul_ps(get(2), r1), o2 = _mm512_mul_ps(get(3), r2),
            // 8 x 0.4, the threshold of a fit, less the error of a reciprocal
            over = _mm512_add_ps(_mm512_add_ps(o1, o2), all(-3.1997f)),
            // scale from own lDDT x 8 to the bytes of a margin
            per = _mm512_div_ps(all(2 * P.fine), _mm512_add_ps(r1, r2));
    // Margins rounded down, 126 at most; unused lanes hold -128.
    _mm_store_si128((__m128i*)w.at,
                    _mm512_cvtsepi32_epi8(_mm512_mask_min_epi32(
                        c32<-128>(), _bzhi_u32(0xffff, nl),
                        _mm512_cvt_roundps_epi32(_mm512_mul_ps(per, over), _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC),
                        c32<126>())));
    // For each live pair and one chain, two words in units of 1 / 64: low, what one step of a couple adds to the
    // margin; high, what is taken off for a further couple.
    auto two = [&](F r, F o) {
      const F a = _mm512_mul_ps(_mm512_mul_ps(r, all(64)), per);
      return _mm512_ternarylogic_epi32(
          low, _mm512_cvtps_epi32(a),
          _mm512_slli_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(a, _mm512_fnmadd_ps(over, all(.5f), o))), 16), 0xca);
    };
    const I t1 = two(r1, o1), t2 = two(r2, o2),
            oth[2] = {_mm512_cvtepu16_epi32(_mm512_castsi512_si256(other)),
                      _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(other, 1))};
    for (int g = 0; g < LIVE / 4; g++) _mm512_store_si512(w.d[g], zero), _mm512_store_si512(w.d[g] + 16, zero);
#pragma GCC unroll 1
    for (int g = 0; g < ng; g++) {
      const I i = _mm512_add_epi16(tb(T.pair), w16(8 * g));
      // Table entries of four live pairs for one chain: the change of the margin by a couple of 0 to 4 steps; the
      // entries 5 to 7 are zero.
      auto half = [&](I t) {
        return _mm512_maskz_mulhrs_epi16(
            0x1f1f1f1f,
            _mm512_sub_epi16(_mm512_mullo_epi16(_mm512_permutexvar_epi16(i, t), tb(T.steps)),
                             _mm512_permutexvar_epi16(_mm512_add_epi16(i, one16), t)),
            c16<512>());
      };
      // Byte 6 of the table is 127: removing the live pair itself takes its margin below zero.
      const I tab = _mm512_mask_mov_epi8(_mm512_packs_epi16(half(t1), half(t2)), 64, cb8<127>());
      I x[2];
      for (int u = 0; u < 2; u++) {
        x[u] =
            _mm512_adds_epi8(_mm512_permutexvar_epi8(w.ix[u][g][0], tab), _mm512_permutexvar_epi8(w.ix[u][g][1], tab));
        x[u] = _mm512_mask_subs_epi8(x[u], trim[u], zero, x[u]);
      }
      // A move takes all cells of its run up to its own: running sums over up to four cells, in two shifted adds.
      x[1] = _mm512_adds_epi8(x[1], _mm512_maskz_alignr_epi32(_kshiftri_mask32(d1, 16), x[1], x[0], 15));
      x[0] = _mm512_adds_epi8(x[0], _mm512_maskz_alignr_epi32(d1, x[0], x[0], 15));
      x[1] = _mm512_adds_epi8(x[1], _mm512_maskz_alignr_epi32(_kshiftri_mask32(d2, 16), x[1], x[0], 14));
      x[0] = _mm512_adds_epi8(x[0], _mm512_maskz_alignr_epi32(d2, x[0], x[0], 14));
      // A move that eats into the neighbour also takes the sum of the cell that it reaches there.
      for (int u = 0; u < 2; u++)
        _mm512_store_si512(w.d[g] + 16 * u,
                           _mm512_adds_epi8(x[u], _mm512_maskz_permutex2var_epi32(u ? _kshiftri_mask32(eats, 16) : eats,
                                                                                  x[0], oth[u], x[1])));
    }
  }
  // The gains in 16-bit lanes, summed along runs and over eaten cells in the same way; then turned into keys of which
  // the least is the best, with five low bits left free for the number of the cell.
  I y = _mm512_permutex2var_epi16(v[0], tb(T.even), v[1]);
  y = _mm512_add_epi16(y, _mm512_maskz_permutexvar_epi16(d1, _mm512_sub_epi16(io, c16<1>()), y));
  y = _mm512_add_epi16(y, _mm512_maskz_permutexvar_epi16(d2, _mm512_sub_epi16(io, c16<2>()), y));
  y = _mm512_add_epi16(y, _mm512_maskz_permutexvar_epi16(eats, other, y));
  y = _mm512_slli_epi16(_mm512_sub_epi16(w16(-1), y), 5);
  __mmask32 open = _mm512_movepi16_mask(id);  // cells that may still be chosen (sign bit of the id)
  for (int i = 0; i < 3 * nb; i += 32)
    stu((uint16_t*)out + i,
        _mm512_maskz_loadu_epi16(_bzhi_u32(~0u, std::min(3 * nb - i, 32)), (const uint16_t*)blk + i));
  const unsigned stop = (TOP - lrintf(S * P.gain)) << 5;  // keys from here on gain no more than P.gain
  int touch = 0;  // set if blocks came to touch or a block became empty
  // Margins of the live pairs as the line now stands, four bytes a group, in all lanes; now: the weight (P.flip) of the
  // live pairs that fit now.
  I g0 = d32(w.at[0]), g1 = d32(w.at[1]), g2 = d32(w.at[2]), g3 = d32(w.at[3]);
  I now = w16(16 * P.flip * __builtin_popcount(~_mm_movemask_epi8(_mm_load_si128((const __m128i*)w.at)) & 0xffff));
  // Up to ROUNDS moves, the best first.
  for (int round = 0; round < ROUNDS; round++) {
    // For 16 cells: the weight of the live pairs whose margin would be zero or more after the move.
    auto fits = [&](int u) {
      auto of = [&](I a, int g) { return _mm512_shuffle_epi8(cb8<16>(), _mm512_adds_epi8(a, tb(w.d[g] + 16 * u))); };
      I f = zero;
      dpbusd(f, b8(P.flip),
             _mm512_add_epi8(_mm512_add_epi8(of(g0, 0), of(g1, 1)), _mm512_add_epi8(of(g2, 2), of(g3, 3))));
      return f;
    };
    // key = the key of the gain less the change in live pairs that fit, biased for an unsigned minimum, with the number
    // of the cell in the five low bits; closed cells get the largest value.
    const I f = _mm512_permutex2var_epi16(fits(0), tb(T.even), fits(1)),
            key = _mm512_ternarylogic_epi32(_mm512_mask_subs_epi16(c16<0x7fff>(), open, y, _mm512_sub_epi16(f, now)),
                                            c16<-32>(), _mm512_or_si512(io, c16<-32768>()), 0x6a);
    const __m256i a = _mm256_min_epu16(_mm512_castsi512_si256(key), _mm512_extracti64x4_epi64(key, 1));
    const unsigned top = (uint16_t)_mm_cvtsi128_si32(
        _mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1))));
    if (top >= stop) break;
    const size_t c = top & 31;
    const int de = w.by[0][c], ds = w.by[1][c];
    Blk &p = *(Blk*)((char*)out + w.by[2][c]), &q = *(Blk*)((char*)out + w.by[3][c]);
    // The joint of the chosen cell is closed whether or not the move is made.
    open = _mm512_mask_cmpneq_epi16_mask(open, who, w16(w.who[c]));
    // The move is made (go = -1, else 0) only if each of the two blocks ends up empty or with MINB pairs or more.
    auto fine = [](int n) { return !n | (n >= MINB); };
    const int go = -(fine(p.n + de) & fine(q.n - ds));
    const __mmask64 k = _cvtu64_mask64((int64_t)go);
    uint32_t x, t;
    auto add = [&](I& a, int g) { a = _mm512_mask_adds_epi8(a, k, a, d32(w.d[g][c])); };
    add(g0, 0);
    add(g1, 1);
    add(g2, 2);
    add(g3, 3);
    now = _mm512_mask_permutexvar_epi16(now, k, w16(c), f);
    p.n += de & go;
    q.n -= ds & go;
    // The fields a and b of q move together, as one 32-bit word.
    memcpy(&t, &q, 4);
    t += (ds & go) * 0x10001;
    memcpy(&q, &t, 4);
    memcpy(&x, &p, 4);
    touch |= (x + p.n * 0x10001 == t) | !p.n | !q.n;
  }
  // Blocks that now touch on one diagonal are merged, empty ones dropped.
  if (__builtin_expect(touch, 0)) {
    int c = 0;
    for (int i = 1; i < nb; i++) {
      Blk& e = out[c];
      if (e.a + e.n == out[i].a && e.b + e.n == out[i].b) e.n += out[i].n;
      else out[c += out[i].n && e.n] = out[i].n ? out[i] : e;
    }
    nb = c + 1;
  }
  return nb;
}
#endif
}  // namespace edge

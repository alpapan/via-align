// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tri.h: for the cells on and beside the blocks of a line, counts how well their distances to all aligned pairs of the
// line agree.
// The counts are those of the lDDT and of a pair's own lDDT (Mariani et al., Bioinformatics 29:2722, 2013). Packed
// points and the codes of roots are those of cnt.h.
// Every block is laid out with a margin on both sides as columns x, which stand for residues ia[x] of A and ib[x] of B.
// A tile is 4 pairs x 16 columns; pair r and column c share byte 4 c + r of a vector.
// A column serves three cells: (ia[x], ib[x]), (ia[x], ib[x + 1]) and (ia[x + 1], ib[x]). As the last two read column x
// + 1, tiles begin 15 columns apart.

#pragma once
#include "cnt.h"

namespace tri {
typedef __m512i I;
using cpl::Pts;

// CAP: most columns of a layout; ST: length of the arrays by column or pair, with padding; NU: bound on the tiles of
// columns; NK: room for blocks.
enum { SEP = cpl::SEP, MINB = cpl::MINB, CAP = 1500, ST = 1600, NU = CAP / 15 + 3, NK = 352 };

// A margin between two blocks spans the shorter gap plus the shift of the diagonal, the shift counted up to STEP.
// LEAST: the least width of a margin where gap and shift give less.
enum { STEP = 4, LEAST = 2 };

// Greatest distance from a column to the middle of a group of four pairs at which lists() lists the group (squared and
// scaled by cpl::UNIT2 there).
constexpr float REACH = 18.f;

// Slack of the separation test in lists(): four columns and a group of which only the outermost members are far enough
// apart along the line are not compared.
enum { PAST = 2 };

// Flag bits of a column. ON: it is a pair of the line; OUT: it lies outside the span of the line; NOP: it has no cell
// (ia, ib + 1); NOM: it has no cell (ia + 1, ib).
enum { ON = 1, OUT = 2, NOP = 4, NOM = 8 };

// The eight counters of a column. N1, N2: couples that are near in A, in B. C, P, M: distance thresholds passed among
// these by the cells (ia, ib), (ia, ib + 1), (ia + 1, ib). P2 and M1 take nearness from column x + 1.
enum { N1, N2, C1, C2, P1, P2, M1, M2 };

// Constant tables for the byte and word shuffles of this file. The assembly in tiles() addresses root, kept, pick,
// wide, near and one by fixed offsets, so their order and sizes must stay.
struct alignas(64) Tabs {
  uint8_t root[128], kept[128], pick[64], wide[64], near[64], one[64], four[64], head[64], down[256 + 64], end[16][48],
      from[ST];
  uint16_t at[ST / 4 + 48], ab[32], nn[32];

  Tabs() {
    // root: top bit set = near; kept: thresholds passed only
    for (int i = 0; i < 128; i++) root[i] = cnt::TB.root[i] ^ 128, kept[i] = cnt::TB.kept[i] & 7;
    // pick: the table of cnt.h in the byte order 4 c + r; wide: the column of a byte; near: the limit of the separation
    // test; four, head: byte indices used in lists().
    for (int i = 0; i < 64; i++)
      pick[i] = cnt::TB.pick[16 * (i & 3) + (i >> 2)], wide[i] = i >> 2, near[i] = 2 * SEP - 1, one[i] = 1,
      four[i] = i >> 4 << 2, head[i] = 4 * (i & 15);
    for (int i = 0; i < 256 + 64; i++) down[i] = SEP - 1 - i;  // Work::u of successive columns, modulo 256
    // end[r]: flags of the last columns of a block with right margin r, read so that entry 31 is the extra last column.
    for (int r = 0; r < 16; r++)
      for (int i = 0; i < 48; i++) end[r][i] = i < 31 - r ? ON : i == 31 ? NOP | NOM : 0;
    for (int i = 0; i < ST; i++) from[i] = -(i >= 16);  // mask that clears the flags of the left margin
    for (int i = 0; i < ST / 4 + 48; i++) at[i] = 4 * i;  // index of the first pair of group i
    // word indices: (a, b) and (n, n) of 16 Blk
    for (int i = 0; i < 32; i++) ab[i] = 3 * (i >> 1) + (i & 1), nn[i] = 3 * (i >> 1) + 2;
  }
};

static const Tabs TB;

// The layout of one line and its results. Lay fills the layout, lists() fills list and todo, tiles() and count() fill
// out.
struct alignas(64) Work {
  int32_t pad[16], p[4][ST], q[4][ST];  // packed xy, zw of A, then of B: p by pair, q by column
  I bw;  // u of the current tile, spread over its 64 bytes
  // Places along the line, modulo 256; a gap counts as in the chain where it is shorter. u: SEP - 1 less the place of a
  // column; v: the place of a pair; f: the flags ON, OUT, NOP, NOM of a column.
  uint8_t u[ST], f[ST], v[ST];
  uint16_t list[NU * 48 + 64];  // first pairs of the listed groups, tile after tile
  int32_t todo[2 * NU + 8], unit[4];  // todo: (groups, tile), 0 ends; unit: set in close()
  // By block. ij: residues of its first column; xc: columns before it, columns in it; mu: pairs before it less the left
  // margin, place of its first column; fe: where it starts to read TB.from and TB.end; base: ij less the columns before
  // it, in two halves of 16 bits.
  uint16_t ij[NK][2], xc[NK][2];
  int16_t mu[NK][2], fe[NK][2];
  uint32_t base[NK];
  Blk big[NK];  // the blocks of MINB or more, if shorter ones were dropped
  int m, M, nk, sha, shb;  // pairs, columns, blocks; Pts::sh of A, of B
#if SS_NARROW
  uint16_t (*out)[8][16];
  struct Room* room;
#else
  // out: the counters as [tile of columns][N1 .. M2][column of the tile], NU + 1 tiles; more: the same room for the
  // later rounds of count().
  int32_t (*out)[8][16], (*more)[8][16];
#endif
};
#if SS_NARROW
// A build with SS_NARROW takes its own form of the rest of this file from tri2.h.
#include "tri2.h"
#else
// Lays out the blocks of MINB pairs or more with their margins and one column more per block. Use: plan() once, step()
// at any time (it can be interleaved with other work), close() to finish.
struct Lay {
  Work* to;
  Pts A, B;
  const Blk* blk;
  size_t k = 0, t = 0, n = 0;  // block and column in it of the next step; blocks
  int LB;

  static __m128i ld(const void* p) { return _mm_loadu_si128((const __m128i*)p); }

  static void st(void* p, __m128i x) { _mm_storeu_si128((__m128i*)p, x); }

  // Computes the per-block numbers of Work. LA, LB: chain lengths; R: widest margin between blocks; E: widest margin at
  // the two ends of the line; T: least margin where the gap allows it. Returns false if the line has too many blocks or
  // columns (noted) or fewer than 2 * MINB pairs.
  bool plan(Work& w, const Pts A_, int LA, const Pts B_, int LB, const Blk* blk, int nb, int R, int E, int T) {
    to = &w;
    A = A_;
    B = B_;
    this->LB = LB;
    k = t = n = 0;
    auto tb = [](const void* p) { return _mm512_load_si512(p); };
    auto w16 = [](int x) { return _mm512_set1_epi16(x); };
    const I zero = _mm512_setzero_si512(), high = _mm512_set1_epi32(0xffff0000);
  again:
    if (nb > NK - 32) return NO_ROOM("tri.h");
    I was = zero, s1 = zero, s2 = zero;
    uint32_t mx = 0;
    // Fifteen blocks a round, one per 32-bit lane (A in the low half, B in the high half). The sixteenth is loaded
    // because its left margin is the right margin of the fifteenth. Behind the last block a virtual one at (LA, LB)
    // bounds the last margin.
    for (int k = 0; k < nb; k += 15) {
      const int left = std::min(nb - k, 16);
      const uint64_t in = _bzhi_u64(~0ull, 3 * left);
      const I u = _mm512_maskz_loadu_epi16(in, blk + k),
              v = _mm512_maskz_loadu_epi16(in >> 32, (const uint16_t*)(blk + k) + (in >> 32 ? 32 : 0)),
              n = _mm512_permutex2var_epi16(u, tb(TB.nn), v);
      const I ab = _mm512_mask_set1_epi32(_mm512_permutex2var_epi16(u, tb(TB.ab), v), 1 << left, LA | LB << 16),
              e = _mm512_add_epi16(ab, n);
      // A block outside MINB .. MINB + CAP, or too many columns so far: start again on a copy without the blocks under
      // MINB; give up if there were none.
      if (__builtin_expect(
              _mm512_mask_cmpgt_epu16_mask(_bzhi_u64(~0ull, 2 * left), _mm512_sub_epi16(n, w16(MINB)), w16(CAP)) != 0 ||
                  mx >> 16 > CAP,
              0)) {
        int c = 0;
        for (int i = 0; i < nb; i++) w.big[c] = blk[i], c += blk[i].n >= MINB;
        if (c == nb) return NO_ROOM("tri.h");
        blk = w.big;
        nb = c;
        goto again;
      }
      // gap: residues between a block and the one before it, in A and in B; least: the shorter of the two, in both
      // halves.
      const I gap = _mm512_sub_epi16(ab, _mm512_alignr_epi32(e, was, 15)), other = _mm512_rol_epi32(gap, 16),
              least = _mm512_min_epu16(gap, other);
      // most bounds a margin by R and so that the cells beside it end within the next block.
      const I most = _mm512_min_epu16(_mm512_add_epi16(least, _mm512_sub_epi16(n, w16(1))), w16(R)),
              edge = _mm512_min_epu16(
                  _mm512_max_epu16(
                      _mm512_add_epi16(least,
                                       _mm512_min_epu16(_mm512_abs_epi16(_mm512_sub_epi16(gap, other)), w16(STEP))),
                      w16(T)),
                  most);
      // l, r: left and right margin of a block (both sides of a gap get the same); c: its columns, n + l + r + 1; nc:
      // pairs in the low half, columns in the high half.
      const I l = _mm512_mask_min_epu32(edge, !k | 1 << left, least, w16(E)), r = _mm512_alignr_epi32(l, l, 1),
              c = _mm512_add_epi16(_mm512_add_epi16(n, l), _mm512_add_epi16(r, w16(1)));
      const I nc = _mm512_maskz_ternarylogic_epi32(_bzhi_u32(0x7fff, left), high, c, n, 0xca);
      // Prefix sums over the lanes, carried between rounds in s1 and s2. x: the gaps as they count in places (R + SEP
      // at most each); y: pairs and columns.
      I x = _mm512_maskz_min_epu16(0x3fffffff, least, w16(R + SEP)), y = nc;
      was = _mm512_alignr_epi32(e, e, 15);
      x = _mm512_add_epi16(x, _mm512_alignr_epi32(x, zero, 15));
      y = _mm512_add_epi16(y, _mm512_alignr_epi32(y, zero, 15));
      x = _mm512_add_epi16(x, _mm512_alignr_epi32(x, zero, 14));
      y = _mm512_add_epi16(y, _mm512_alignr_epi32(y, zero, 14));
      x = _mm512_add_epi16(x, _mm512_alignr_epi32(x, zero, 12));
      y = _mm512_add_epi16(y, _mm512_alignr_epi32(y, zero, 12));
      x = _mm512_add_epi16(_mm512_add_epi16(x, s1), _mm512_alignr_epi32(x, zero, 8));
      y = _mm512_add_epi16(_mm512_add_epi16(y, s2), _mm512_alignr_epi32(y, zero, 8));
      s1 = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), x);
      s2 = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), y);
      mx = _mm_cvtsi128_si32(_mm512_castsi512_si128(s2));
      y = _mm512_sub_epi16(y, nc);
      const I ij = _mm512_sub_epi16(ab, l), ml = _mm512_sub_epi16(y, l);
      _mm512_storeu_si512(w.ij[k], ij);
      _mm512_storeu_si512(w.xc[k], _mm512_shrdi_epi32(y, c, 16));
      _mm512_storeu_si512(w.mu[k],
                          _mm512_ternarylogic_epi32(high, _mm512_slli_epi32(_mm512_add_epi16(ml, x), 16), ml, 0xca));
      _mm512_storeu_si512(w.fe[k],
                          _mm512_ternarylogic_epi32(high, _mm512_add_epi16(_mm512_mullo_epi16(r, w16(48)), w16(32)),
                                                    _mm512_sub_epi16(w16(16), l), 0xca));
      _mm512_storeu_si512(w.base + k, _mm512_sub_epi32(ij, _mm512_shrdi_epi32(y, _mm512_srli_epi32(y, 16), 16)));
    }
    const int m = mx & 0xffff, M = mx >> 16;
    if (M > CAP) return NO_ROOM("tri.h");
    if (m < 2 * MINB) return false;
    w.m = m;
    w.M = M;
    w.nk = n = nb;
    this->blk = blk;
    return true;
  }

  // Copies the next 16 columns of the current block, if any are left: coordinates to q, those of pairs of the line also
  // to p, then flags and places.
  __attribute__((always_inline)) void step() {
    if (k >= n) return;
    Work& w = *to;
    const size_t i = w.ij[k][0] + t, j = w.ij[k][1] + t, x = w.xc[k][0] + t, c = w.xc[k][1] - t;
    const long at = w.mu[k][0] + t;
    const __m128i f = _mm_and_si128(ld(TB.from + w.fe[k][0] + t), ld(TB.end[0] + w.fe[k][1] - std::min<size_t>(c, 32))),
                  u = ld(TB.down + (uint8_t)(w.mu[k][1] + t));
    const __mmask16 on = _mm_test_epi8_mask(f, _mm_set1_epi8(ON));
    auto copy = [&](int h, const int32_t* s) {
      const I y = _mm512_loadu_si512(s);
      _mm512_storeu_si512(w.q[h] + x, y);
      _mm512_mask_storeu_epi32(w.p[h] + at, on, y);
    };
    copy(0, A.xy + i);
    copy(1, A.zw + i);
    copy(2, B.xy + j);
    copy(3, B.zw + j);
    st(w.f + x, f);
    st(w.u + x, u);
    _mm_mask_storeu_epi8(w.v + at, on, _mm_sub_epi8(_mm_set1_epi8(SEP - 1), u));
    const size_t more = -(size_t)(c > 16);
    t = (t + 16) & more;
    k += 1 + more;
  }

  // Does the steps that are left, pads the arrays, marks the columns outside the span of the line and sets the
  // fixed-point constants of the two chains.
  void close() {
    while (k < n) step();
    Work& w = *to;
    const int m = w.m, M = w.M, nb = n;
    // Spare pairs and columns behind the last ones lie far from all.
    for (int k = 0; k < 4; k++) {
      const I far = _mm512_set1_epi32((unsigned)k << 31);
      _mm512_storeu_si512(w.p[k] + m, far);
      _mm512_storeu_si512(w.q[k] + M, far);
    }
    _mm256_storeu_si256((__m256i*)(w.f + M), _mm256_set1_epi8(NOP | NOM));
    const Blk& z = blk[nb - 1];
    const int r = w.ij[nb - 1][1] + w.xc[nb - 1][1] - 1 - z.b - z.n;  // right margin of the last block
    const __m128i off = _mm_set1_epi8(OUT);
    const uint8_t end = w.mu[nb - 1][1] + w.xc[nb - 1][1];
    st(w.u + M, ld(TB.down + end));
    st(w.v + m, _mm_set1_epi8(end - 2 - r));
    _mm_mask_storeu_epi8(w.f, _bzhi_u32(~0u, -w.mu[0][0]), off);
    _mm_mask_storeu_epi8(w.f + M - 1 - r, _bzhi_u32(~0u, r), off);
    // The last column before the extra one has no cell (ia, ib + 1) if it holds the last residue of B.
    w.f[M - 2] = (r ? OUT : ON) | (z.b + z.n + r == LB) * NOP;
    w.sha = A.sh;
    w.shb = B.sh;
    w.unit[0] = 1 << (16 + A.sh);
    w.unit[1] = 1 << (16 + B.sh);
    w.unit[2] = cpl::below(A.sh);
    w.unit[3] = cpl::below(B.sh);
  }
};

// Lists, for each of the U tiles of columns, the groups of four pairs from group g on (NB x 16 of them) that come
// within REACH of one of four columns of the tile in A or in B. A group stands for the middle between its first and its
// last pair. Groups too close to the columns along the line are left out. Fills w.list and w.todo; by() is other work
// of the caller, called once a tile.
template <int NB, class Also> static inline void lists(Work& w, int g, int U, Also& by) {
  Also also = by;
  const I at = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 3, 7, 11, 15, 19, 23, 27, 31),
          low = _mm512_set1_epi32(0xffff), zero = _mm512_setzero_si512(),
          reach = _mm512_set1_epi32(REACH * REACH * cpl::UNIT2 - 2);
  I xy[NB][2], zc[NB][2], n[NB][2], row[NB], room[NB];
  const int G = (w.m + 3) >> 2;
  // Per group: middle point in A and B, the constant term of the distance test (lanes behind the last group never
  // pass), and its range of places.
  for (int b = 0; b < NB; b++) {
    const int j = 4 * g + 64 * b;
    const __mmask16 in = b < NB - 1 ? 0xffff : _bzhi_u32(0xffff, std::min(G - g - 16 * b, 16));
    const I i0 = _mm512_min_epi32(at, _mm512_set1_epi32(w.m - 1 - j)),
            i1 = _mm512_min_epi32(at, _mm512_set1_epi32(w.m - 33 - j));
    auto mid = [&](const int32_t* p) {
      const I u = _mm512_permutex2var_epi32(_mm512_load_si512(p), i0, _mm512_load_si512(p + 16)),
              v = _mm512_permutex2var_epi32(_mm512_load_si512(p + 32), i1, _mm512_load_si512(p + 48));
      return _mm512_srai_epi16(
          _mm512_adds_epi16(_mm512_maskz_shuffle_i32x4(in, u, v, 0x44), _mm512_maskz_shuffle_i32x4(in, u, v, 0xee)), 1);
    };
    for (int h = 0; h < 2; h++) {
      xy[b][h] = mid(w.p[2 * h] + j);
      const I z = _mm512_and_si512(mid(w.p[2 * h + 1] + j), low);
      I s = _mm512_madd_epi16(xy[b][h], xy[b][h]);
      dpwssd(s, z, z);
      n[b][h] = _mm512_srai_epi32(_mm512_mask_sub_epi32(_mm512_set1_epi32(-2), in, reach, s), 1);
      zc[b][h] = _mm512_maskz_or_epi32(in, z, _mm512_set1_epi32(w.unit[h]));
    }
    const I v = _mm512_load_si512(w.v + j), head = _mm512_load_si512(TB.head);
    row[b] = _mm512_permutexvar_epi8(head, v);
    room[b] = _mm512_subs_epu8(
        _mm512_set1_epi8(2 * (SEP + PAST) - 1),
        _mm512_sub_epi8(_mm512_permutexvar_epi8(_mm512_add_epi8(head, _mm512_set1_epi8(3)), v), row[b]));
    row[b] = _mm512_add_epi8(row[b], _mm512_set1_epi8(PAST));
  }
  uint16_t* l = w.list + 2;
  int32_t* d = w.todo;
  const I four = _mm512_load_si512(TB.four), spare = _mm512_set1_epi16(4 * G), first = _mm512_loadu_si512(TB.at + g);
  const size_t all = !g;
  for (size_t u = 0; u < (size_t)U; u++) {
    const int32_t* x = w.q[0] + 15 * u + 1;
    __mmask16 k[3];
    also();
    // lo, wd: least u and its spread over each four columns of the tile; ok: bit 16 i + lane says that columns 4 i .. 4
    // i + 3 and the group are apart along the line.
    const I a = _mm512_permutexvar_epi8(four, _mm512_loadu_si512(w.u + 15 * u)),
            e = _mm512_sub_epi8(_mm512_permutexvar_epi8(four, _mm512_loadu_si512(w.u + 15 * u + 3)), a),
            lo = _mm512_add_epi8(a, _mm512_min_epi8(e, zero)), wd = _mm512_abs_epi8(e);
    for (int b = 0; b < NB; b++) {
      const __mmask64 ok = _mm512_cmpge_epu8_mask(_mm512_adds_epu8(_mm512_add_epi8(row[b], lo), wd), room[b]);
      auto A = [&](int i) { return cpl::dist1(n[b][0], xy[b][0], zc[b][0], x + i, x + ST + i); };
      auto B = [&](int i) { return cpl::dist1(n[b][1], xy[b][1], zc[b][1], x + 2 * ST + i, x + 3 * ST + i); };
      I t = A(0);
      t = _mm512_maskz_ternarylogic_epi32(ok, t, t, B(0), 0x77);  // top bit of t: near in A or in B
      t = _mm512_mask_ternarylogic_epi32(t, _kshiftri_mask64(ok, 16), A(4), B(4), 0xf7);
      t = _mm512_mask_ternarylogic_epi32(t, _kshiftri_mask64(ok, 32), A(8), B(8), 0xf7);
      k[b] = _mm512_movepi32_mask(_mm512_mask_ternarylogic_epi32(t, _kshiftri_mask64(ok, 48), A(12), B(12), 0xf7));
    }
    const __mmask32 k2 = NB > 1 ? _mm512_kunpackw(k[1], k[0]) : k[0];
    size_t c = __builtin_popcount(_cvtmask32_u32(k2));
    _mm512_storeu_si512(l, _mm512_mask_compress_epi16(spare, k2, first));
    if (NB > 2) {
      _mm256_storeu_si256((__m256i*)(l + c),
                          _mm256_mask_compress_epi16(_mm512_castsi512_si256(spare), k[2],
                                                     _mm256_load_si256((const __m256i*)(TB.at + g + 32))));
      c += __builtin_popcount(mask_bits(k[2]));
    }
    // A tile with any group gets three at least, filled up with the spare group behind the last pair. The first round
    // (g = 0) lists every tile, so that all of out is written.
    const size_t on = -(size_t)(c + all > 0);
    c = std::max<size_t>(c, 3) & on;
    const size_t y = c | u << 32;
    memcpy(d, &y, 8);
    d -= 2 * on;  // on is 0 or all ones: d moves on by 2 if the tile is listed
    l += c;
  }
  _mm_storeu_si128((__m128i*)l, _mm512_castsi512_si128(spare));
  _mm_storeu_si128((__m128i*)d, _mm_setzero_si128());
  by = also;
}
#if SS_WIDE
// A build with SS_WIDE has its own form of tiles() there.
#include "tri4.h"
#endif
// Does the tiles listed in w.todo and w.list: writes the eight counters of the 16 columns of each listed tile to
// out[tile]. The instruction order of the assembly affects speed only.
static __attribute__((noinline)) void tiles(Work& w, int32_t (*out)[8][16]) {
#if SS_WIDE
  z4::tiles(w, out);
#elif SS_NATIVE
  __asm__ volatile(
      ".macro OP o a b d\n\\o %%zmm\\a, %%zmm\\b, %%zmm\\d\n.endm\n.macro UP o a d k\n\\o %%zmm\\a, %%zmm\\d, %%zmm\\d%{%%k\\k%}\n.endm\n"
      ".macro ONE o d k\n\\o 448(%[tb]), %%zmm\\d, %%zmm\\d%{%%k\\k%}\n.endm\n.macro CP a d\nvmovdqa64 %%zmm\\a, %%zmm\\d\n.endm\n"
      ".macro NIL d\nvpxord %%xmm\\d, %%xmm\\d, %%xmm\\d\n.endm\n.macro DP k o x d\nvpdpwssd \\o(%%r\\k,%%rax,4)%{1to16%}, %%zmm\\x, %%zmm\\d\n.endm\n"
      ".macro ROLL a d\nvalignd $1, %%zmm\\a, %%zmm\\a, %%zmm\\d\n.endm\n.macro ROOT d\nvpermi2b 64(%[tb]), %%zmm25, %%zmm\\d\n.endm\n"
      ".macro KEPT d\nvpermi2b %%zmm28, %%zmm27, %%zmm\\d\n.endm\n"
      ".macro ROW d\nvpbroadcastd %c[v](%[w],%%rbx), %%zmm\\d\nvpaddb %c[bw](%[w]), %%zmm\\d, %%zmm\\d\n.endm\n"
      ".macro FAR a k\nvpcmpub $5, 384(%[tb]), %%zmm\\a, %%k\\k\n.endm\n.macro NEAR a k f\nvpcmpb $1, %%zmm27, %%zmm\\a, %%k\\k%{%%k\\f%}\n.endm\n"
      ".macro NEXT a k\nkshiftrq $4, %%k\\a, %%k\\k\n.endm\n"
      ".macro COL k n x z\nvmovdqu64 %c[q]+2*\\k*%c[st](%[w],%%r13,4), %%zmm\\x\nvmovdqu64 %c[q]+(2*\\k+1)*%c[st](%[w],%%r13,4), %%zmm\\z\nvpbroadcastd %c[unit]+8+4*\\k(%[w]), %%zmm\\n\n"
      "vpdpwssd %c[unit]+4*\\k(%[w])%{1to16%}, %%zmm\\z, %%zmm\\n\nvpbroadcastw %c[unit]+4*\\k+2(%[w]), %%zmm\\z%{%%k7%}\n.endm\n"
      ".macro SETB f g\nvmovdqa64 320(%[tb]), %%zmm\\f\nvpermb %c[u](%[w],%%r13), %%zmm\\f, %%zmm\\f\nvmovdqa64 %%zmm\\f, %c[bw](%[w])\n.endm\n"
      ".macro OUT a k f\nNIL \\f\nvpdpbusd %%zmm26, %%zmm\\a, %%zmm\\f\nvmovdqa64 %%zmm\\f, 64*\\k(%%rdx)\nNIL \\a\n.endm\n"
      // A group passes four stages A to D, one step apart; the first and the last steps leave out the stages that are
      // empty.
      ".irp s,A,B,C,D\n.macro \\s x:vararg\n.if .L\\s\n\\x\n.endif\n.endm\n.endr\n"
      ".macro STEP a=1 b=1 c=1 d=1\n.set .LA, \\a\n.set .LB, \\b\n.set .LC, \\c\n.set .LD, \\d\n"
      "A CP 18 0\nD ROLL 5 26\nA CP 18 29\nA DP 10 12 19 0\nD CP 1 30\nA NIL 31\nC CP 2 1\nD NEAR 5 2 1\nB OP vpackssdw 4 3 2\nD NEAR 30 3 1\nB OP vpermt2b 9 24 2\nC FAR 8 1\nA DP 10 8 19 31\nA DP 10 0 19 29\n"
      "A OP vpaddd 18 31 31\nA NIL 3\nA CP 21 9\nA CP 18 8\nA DP 10 4 19 8\nA DP 14 0 22 3\nD ROLL 30 4\nA DP 11 12 20 0\nA DP 11 4 20 8\nA DP 11 8 20 31\nD OP vpsubb 30 26 26\nA OP vpackssdw 0 31 0\n"
      "A DP 11 0 20 29\nD ONE vpaddb 11 3\nD OP vpsubb 30 5 30\nD KEPT 30\nA DP 14 8 22 9\nD KEPT 26\nD OP vpsubb 4 5 31\nA CP 21 4\nA OP vpaddd 21 3 3\nA DP 15 0 23 3\nC CP 6 5\nB CP 7 6\n"
      "A OP vpackssdw 8 29 7\nD KEPT 31\nA DP 14 4 22 4\nD UP vpaddb 30 12 2\nB ROW 8\nA CP 21 29\nD NEXT 2 4\nD NEXT 3 5\nA DP 14 12 22 29\nA OP vpermt2b 0 24 7\nD UP vpaddb 31 14 2\nA DP 15 8 23 9\n"
      "D UP vpaddb 30 13 3\nA DP 15 4 23 4\nD UP vpaddusb 26 17 3\nB ROOT 2\nD UP vpaddb 31 15 5\nD UP vpaddb 26 16 4\nA DP 15 12 23 29\nB ROOT 6\nD ONE vpaddb 10 2\nA OP vpackssdw 29 9 9\n"
      "A mov %%eax, %%ebx\nA movzwl 2(%%r9), %%eax\nA add $2, %%r9\n.endm\n"
      ".macro COLS\nmov 4(%%r8), %%r12d\nimul $15, %%r12d, %%r13d\nCOL 0 18 19 20\nCOL 1 21 22 23\n.endm\n"
      ".macro OUTS\nvmovdqa64 448(%[tb]), %%zmm26\nOUT 10 0 0\nOUT 11 1 0\nOUT 12 2 0\nOUT 13 3 0\nOUT 14 4 0\nOUT 15 5 0\nOUT 16 6 0\nOUT 17 7 0\n.endm\n"
      "lea %c[p](%[w]), %%r10\nlea %c[st](%%r10), %%r11\nlea %c[st](%%r11), %%r14\nlea %c[st](%%r14), %%r15\nxor %%ebx, %%ebx\n"
      "vmovdqa64 0(%[tb]), %%zmm25\nvmovdqa64 128(%[tb]), %%zmm27\nvmovdqa64 192(%[tb]), %%zmm28\nvmovdqa64 256(%[tb]), %%zmm24\nmov $0xaaaaaaaa, %%eax\nkmovd %%eax, %%k7\n"
      "lea %c[list]+4(%[w]), %%r9\nmovzwl (%%r9), %%eax\nlea %c[todo](%[w]), %%r8\ncmpl $0, (%%r8)\njz 5f\n"
      "COLS\nSTEP 1 0 0 0\nSETB 0 4\nSTEP 1 1 0 0\nSTEP 1 1 1 0\n.irp r,10,11,12,13,14,15,16,17\nNIL \\r\n.endr\njmp 4f\n.p2align 5\n1:\nCOLS\nSTEP\nSETB 0 4\nSTEP\nSTEP\nOUTS\n"
      "4:\nshl $9, %%r12d\nlea (%[out],%%r12), %%rdx\nmov (%%r8), %%r12d\nadd $8, %%r8\nsub $3, %%r12d\njg 2f\njmp 3f\n.p2align 5\n2:\nSTEP\ndec %%r12d\njnz 2b\n"
      "3:\ncmpl $0, (%%r8)\njnz 1b\nSTEP 0 1 1 1\nSTEP 0 0 1 1\nSTEP 0 0 0 1\nOUTS\n5:\n.irp s,A,B,C,D,COLS,OUTS\n.purgem \\s\n.endr\n.purgem OP\n.purgem UP\n.purgem ONE\n.purgem CP\n.purgem NIL\n.purgem DP\n.purgem ROLL\n.purgem ROOT\n.purgem KEPT\n.purgem ROW\n.purgem FAR\n.purgem NEAR\n"
      ".purgem NEXT\n.purgem COL\n.purgem SETB\n.purgem OUT\n.purgem STEP\n" ::[w] "D"(&w),
      [tb] "S"(&TB), [out] "c"(out), [st] "i"(4 * ST), [unit] "i"(offsetof(Work, unit)),
      [list] "i"(offsetof(Work, list)), [todo] "i"(offsetof(Work, todo)), [p] "i"(offsetof(Work, p)),
      [q] "i"(offsetof(Work, q)), [bw] "i"(offsetof(Work, bw)), [u] "i"(offsetof(Work, u)), [v] "i"(offsetof(Work, v))
      : "memory", "cc", "rax", "rbx", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "k1", "k2", "k3",
        "k4", "k5", "k6", "k7", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10",
        "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22",
        "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31");
#endif
}

// Fills w.out for the layout in w and returns the number of tiles of columns. The pairs are taken in rounds of at most
// 48 groups; later rounds go to w.more and are added. The margins R and E given to Lay::plan should be 9 at most; up to
// 12 the result is safe, but a few pairs too many are left out. also(): other work, called once a tile.
template <class Also> static inline int count(Work& w, Also& also) {
  const int G = (w.m + 3) >> 2, U = (w.M + 13) / 15;
  for (int g = 0, n; g < G; g += 16 * n) {
    if ((n = G - g > 64 ? 3 : G - g > 48 ? 2 : G - g + 15 >> 4) == 3) lists<3>(w, g, U, also);
    else if (n == 2) lists<2>(w, g, U, also);
    else lists<1>(w, g, U, also);
    tiles(w, g ? w.more : w.out);
    if (g)
      for (const int32_t* d = w.todo; d[0]; d += 2)
        for (int i = 0; i < 8; i++) *(I*)w.out[d[1]][i] = _mm512_add_epi32(*(I*)w.out[d[1]][i], *(I*)w.more[d[1]][i]);
  }
  return U;
}
#endif
}  // namespace tri

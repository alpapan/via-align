// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// edge2.h: part of edge.h, the function run() written for vectors of 256 bits. It gives the same numbers as the wide
// form. run() moves the ends of the blocks of a line. A cell is a residue pair that such a move adds to or takes from a
// block.
// A joint is the end of a block together with the start of the next; the last joint holds the two ends of the line.
// A joint is a vector of 16 words in four groups of four: cells that the end loses, cells that it wins, cells that the
// next start wins, cells that it loses. Lane & 3 is the number of cells that a move takes before this one.
// In the tiles of couples a vector holds 16 columns x 2 rows, byte 2 * column + row; the step values are those of
// fine.h.

using cnt::Y;
using cnt::ld;
using cnt::ldu;
using cnt::st;
using cnt::stu;
using cnt::twice;
using cnt::b8;
using cnt::w16;
using cnt::d32;
using cnt::mix;
using cnt::pick;
typedef __m256 F8;
typedef __m128i Q;

// First and last entry of fine::Tabs::by that the six 16-byte tables of Tabs2 hold. The table is constant below FROM
// and above UPTO; the constructor of Tabs2 checks this.
enum { FROM = 22, UPTO = FROM + 95 };

// Constant vectors of run(): lookup tables, lane masks and byte-shuffle indices. The constructor aborts if FT.by is not
// constant outside FROM .. UPTO, or if FT.kept is not mirrored about its middle and zero except in its first and last
// 16 entries.
static const struct alignas(32) Tabs2 {
  // by: FT.by[FROM .. UPTO] as six tables for byte shuffles; kept: the first 16 entries of FT.kept; all: byte
  // constants. The assembly loop reads by, kept and all at fixed offsets from by, so their order must stay. The others
  // are byte masks and shuffle indices.
  uint8_t by[6][32], kept[32], all[8][32], odd[32], both[32], half[32], row[32], lim[32], lo[32], up[32];
  // Words by lane of a joint: sign is -1 in the lanes of INS, far = lane & 3, grow and most bound how far a move
  // reaches. same, tail, head: byte-shuffle indices that fetch whole words; io: 0, 1, 2 and so on.
  int16_t sign[16], far[16], grow[16], most[16], same[16], tail[16], head[16], io[32], steps[16];
  int32_t lane[2][8];  // column that each 32-bit lane of Work::col holds

  Tabs2() {
    for (int i = 0; i < 128; i++)
      if (FT.by[i] != FT.by[std::clamp<int>(i, FROM, UPTO)] ||
          FT.kept[i] != ((i & 63 ^ (i < 64 ? 0 : 63)) < 16 ? FT.kept[i & 63 ^ (i < 64 ? 0 : 63)] : 0))
        abort();
    for (int i = 0; i < 32; i++) {
      const int l = i & 15, in = INS >> l & 1;
      for (int k = 0; k < 6; k++) by[k][i] = FT.by[FROM + 16 * k + l];
      const int x[8] = {2 * (~i & 1), 127, UPTO, FROM, 1, 0xde, 128 - (2 * SEP - 1), -cpl::NEAR - 1};
      for (int k = 0; k < 8; k++) all[k][i] = x[k];
      kept[i] = FT.kept[l];
      odd[i] = -(i & 1);
      both[i] = i >> 1;
      half[i] = i & 16;
      row[i] = 8 * (i & 1);
      lim[i] = i & 1 ? 128 : i >> 3;
      lo[i] = (i >> 4 << 2) + (i & 1);
      up[i] = io[i] = i;
      sign[l] = in ? -1 : 1;
      far[l] = l & 3;
      grow[l] = in ? 0 : (l & 3) + 1;
      most[l] = in ? 4 : 0;
      same[l] = (l & 7) * 0x202 + 0x100;
      tail[l] = (l & 7 | 3) * 0x202 + 0x100;
      head[l] = (l & 4) * 0x202 + 0x100;
      steps[l] = l & 7;
      lane[l >> 3][l & 7] = (l & 3) + 2 * (l & 4) + (l >> 3 << 2);
    }
  }
} T2;

// Scratch of run(). Rows are the aligned pairs of the line; columns are the chosen cells, followed by the live pairs
// (aligned pairs close to the fit threshold, which a move may carry across it).
struct alignas(64) Work {
  // p: the rows in 16-bit fixed point, four planes: x,y of A; z,w of A; x,y of B; z,w of B. c: the columns in the same
  // planes (cells as raw fit16::Res, live pairs as in p).
  int32_t p[4][CAP + 32], c[4][ST];
  float y[4][ST];  // per column: couples in A, in B; sums of steps in A, in B
  // own: per cell of a joint, the gain of the move that ends at it; need: the best gain of any move that passes over
  // it. col: the columns as far() reads them (col[12] serves the assembly). ix, d, g, t, f: state of the live pairs,
  // see run().
  Y need[NB + 1], own[NB + 1], col[13], ix[LIVE / 2][2][2], d[LIVE / 2][2], g[LIVE / 2], t[2][2], f[2];
  // lim: the limits of the four groups of a joint, a byte each; near3: bit masks of pairs near the threshold, at three
  // widths; sel, mine: bit masks of the chosen cells by need and by own, two joints a word.
  uint32_t lim[NB + 1], near3[3][CAP / 32], sel[NB / 2], mine[NB / 2];
  // a, b, q: for the end of block k (2k) and the start of the next (2k + 1), the residue in A, in B and the place along
  // the line. gap: room between the two, or LAST at the ends of the line.
  uint16_t a[2 * NB], b[2 * NB], q[2 * NB], gap[NB];
  // Per cell: kind (bits explained in run()), who: the joint that it belongs to, other: shuffle index of the cell that
  // its move eats, or -1.
  alignas(32) int16_t kind[32], who[32], other[32];
  int8_t by[2][32];  // per cell: change of the block's end, of the next start
  // v: place along the line of each row, as a byte; near: copy of z.own[0]; from: place of each column; at: margin of
  // each live pair over the fit threshold.
  alignas(32) uint8_t v[CAP + 64], near[CAP + 64], from[ST], at[16];
#ifdef S128_SSE2
  Q row[CAP / 4][17], cell[32][6], shift[33];  // see edge_sse2.h
#endif
};
#ifdef S128_SSE2
#include "edge_sse2.h"
#endif

// Distance terms of two rows against 16 columns: a0, a1 for the rows in chain A, b0, b1 in chain B, a word a column.
struct Far {
  Y a0, a1, b0, b1;
};

// c: six vectors a chain (x,y; z,w; minus half the squared norm, each in two halves); p: the row, its four planes st
// entries apart. Each word of the result is a constant less half the squared distance of row and column, shifted right
// by SH.
static inline __attribute__((always_inline)) Far far(const Y* c, const int32_t* p, size_t st) {
  auto d = [&](const Y* c, const int32_t* q) __attribute__((always_inline)) {
    const Y xy = d32(*q), zw = d32(q[st]);
    auto h = [&](int k) __attribute__((always_inline)) {
      return _mm256_srai_epi32(
          _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(xy, c[k]), c[4 + k]), _mm256_madd_epi16(zw, c[2 + k])),
          SH);
    };
    return _mm256_packs_epi32(h(0), h(1));
  };
  return {d(c, p), d(c, p + 1), d(c + 6, p + 2 * st), d(c + 6, p + 2 * st + 1)};
}

// Step values of two rows against 16 columns, as in fine::Tile, byte 2 * column + row. s: its top bit is set where row
// and column are at least SEP apart along the line. ka, kb: byte masks of the couples that are so far apart and near
// each other in A, in B.
static inline __attribute__((always_inline)) Y steps(const Y* c, const int32_t* p, size_t st, Y s, Y& ka, Y& kb) {
  const auto [a0, a1, b0, b1] = far(c, p, st);
  // ha, hb: high bytes of the distance terms. i: their mean, clamped to FROM .. UPTO, less FROM; its bits 4 to 6 choose
  // among the six tables. r is the factor by which the difference of the terms is scaled into q.
  const Y odd = ld(T2.odd), ha = pick(_mm256_srli_epi16(a0, 8), a1, odd), hb = pick(_mm256_srli_epi16(b0, 8), b1, odd),
          i = _mm256_subs_epu8(_mm256_min_epu8(_mm256_and_si256(_mm256_avg_epu8(ha, hb), b8(127)), b8(UPTO)), b8(FROM)),
          by = _mm256_slli_epi16(i, 3), bar = pick(b8(127), b8(-cpl::NEAR - 1), s);
  auto two = [&](int k) __attribute__((always_inline)) {
    return pick(_mm256_shuffle_epi8(ld(T2.by[k]), i), _mm256_shuffle_epi8(ld(T2.by[k + 1]), i), by);
  };
  const Y r = pick(pick(two(0), two(2), _mm256_slli_epi16(i, 2)), two(4), _mm256_add_epi8(i, i)),
          q = pick(_mm256_mulhi_epi16(_mm256_sub_epi16(a0, b0), _mm256_andnot_si256(odd, r)),
                   _mm256_slli_epi16(_mm256_mulhi_epi16(_mm256_sub_epi16(a1, b1), _mm256_srli_epi16(r, 8)), 8), odd);
  ka = _mm256_cmpgt_epi8(ha, bar);
  kb = _mm256_cmpgt_epi8(hb, bar);
  // The average with 0xde turns |2q + 1| into a shuffle index 0 .. 15; larger values set the top bit, for which the
  // shuffle gives 0.
  return _mm256_shuffle_epi8(ld(T2.kept),
                             _mm256_avg_epu8(_mm256_abs_epi8(_mm256_or_si256(_mm256_add_epi8(q, q), b8(1))), b8(0xde)));
}

// Moves the ends of the blocks blk of a line where that raises its value. z: the line as the step before left it (gains
// of cells, per-pair values, sums); A, B: the two chains in 16-bit coordinates; w: scratch; P: parameters. Writes the
// new blocks to out and returns their number; returns 0, with out not valid, if no move is worth a try or the line is
// too long or too broken.
static inline int run(Work& w, const Par& P, gx::Line& z, const Side A, const Side B, const Blk* blk, Blk* out) {
  auto all = [](float x) { return _mm256_set1_ps(x); };
  auto ps = [](Y x) { return _mm256_castsi256_ps(x); };
  auto bits = [](Y x) { return (uint32_t)_mm256_movemask_epi8(x); };
  // halves: two unaligned 128-bit loads as one vector; turn: swaps the halves; bytes: packs two vectors of words to
  // bytes in order; word: broadcasts the two bytes at p.
  auto halves = [](const void* a, const void* b) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const Q*)a)), _mm_loadu_si128((const Q*)b),
                                   1);
  };
  auto turn = [](Y x) { return _mm256_permute2x128_si256(x, x, 1); };
  auto bytes = [](Y a, Y b) { return _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xd8); };
  auto word = [](const void* p) {
    uint16_t x;
    memcpy(&x, p, 2);
    return w16(x);
  };
  const Y zero = _mm256_setzero_si256(), low = d32(0xffff);
  int nb = z.got;
  if (!nb) return 0;
  if (nb > NB || z.M > P.most) return NO_ROOM("edge.h");
  // Gathers the per-pair bytes z.own[0] of the parts of the line, last part first, into w.near. m counts the pairs.
  int m = 0;
  for (int i = z.parts; i--;) {
    const uint32_t x = z.was[1][i];
    const int8_t* s = z.own[0] + (x & 0xffff);
    size_t t = 0;
    do stu(w.near + m + t, ldu(s + t));
    while ((t += 32) < x >> 16);
    m += x >> 16;
  }
  // The records before the first and behind the last cell of z.g get a fixed value, as the joints read past both ends.
  const Q bar = _mm_set1_epi32(gx::BAR * (1 << gx::SH));
  _mm_store_si128((Q*)z.g[-1], bar);
  _mm_store_si128((Q*)z.g[z.M], bar);
  // For every joint: the gain that the step before estimated for each move, and the best gain of any move that passes
  // over a cell.
  const int32_t* g = z.g[0];
  Y best = zero;
  for (int k = 0, at = 0; k < nb; k++) {
    const bool last = k + 1 == nb;
    const Blk &e = blk[k], &o = blk[last ? 0 : k + 1];
    // ga, gb: free residues behind the block in A and B; apart: the room between the blocks, capped. re, rs: pairs that
    // the block and the next can lose. Where ga != gb an end may grow past the gap and eat pairs of its neighbour (ge,
    // gs).
    const unsigned ea = e.a + e.n, eb = e.b + e.n, ga = uint16_t((last ? A.L : o.a) - ea),
                   gb = uint16_t((last ? B.L : o.b) - eb), apart = std::min({ga, gb, SEP + 4u}), re = e.n - MINB,
                   rs = o.n - MINB, eat = -(!last & (ga != gb)), ge = apart + (eat & (rs ? rs : MINB)),
                   gs = last ? std::min(o.a, o.b) : apart + (eat & (re ? re : MINB)), gp = last ? LAST : apart;
    w.a[2 * k] = ea;
    w.a[2 * k + 1] = o.a;
    w.b[2 * k] = eb;
    w.b[2 * k + 1] = o.b;
    w.q[2 * k] = at += e.n;
    at += apart;
    w.q[2 * k + 1] = last ? 0 : at;
    w.gap[k] = gp;
    // Limits of the four groups, a byte each. Bit 6 marks the groups that concern a block of just MINB pairs, which can
    // only go as a whole.
    const uint32_t li = w.lim[k] = std::min<unsigned>(re, P.trim) | std::min(ge, 4u) << 8 | std::min(gs, 4u) << 16 |
                                   std::min<unsigned>(rs, P.trim) << 24 | !re * 0x00400040 | !rs * 0x40004000;
    // The first number of eight records round each end, its high 16 bits, laid in the lane order of a joint.
    const int32_t *p = g + z.cell[0][nb - k] - 12, *s = g + z.cell[1][nb - k] - 16;
    auto rec = [&](int i, int j) {
      return _mm256_unpacklo_epi32(halves(p + 4 * i, s + 4 * i), halves(p + 4 * j, s + 4 * j));
    };
    Y x = _mm256_packs_epi32(_mm256_srai_epi32(_mm256_unpacklo_epi64(rec(3, 2), rec(1, 0)), 16),
                             _mm256_srai_epi32(_mm256_unpacklo_epi64(rec(4, 5), rec(6, 7)), 16));
    // Signed and capped gain of each cell, then running sums within each group of four: the gain of the move up to that
    // cell.
    x = _mm256_min_epi16(_mm256_sign_epi16(x, ld(T2.sign)), w16(P.top));
    x = _mm256_adds_epi16(x, _mm256_slli_epi64(x, 16));
    x = _mm256_adds_epi16(x, _mm256_slli_epi64(x, 32));
    const Y gap = w16(gp), lim = _mm256_shuffle_epi8(d32(li), ld(T2.lim)), four = _mm256_cmpgt_epi16(lim, w16(63)),
            far = ld(T2.far), to = _mm256_add_epi16(gap, _mm256_andnot_si256(four, far)), by = w16(0x202);
    // A move that grows past the gap adds the gain of the cells that it eats, taken from the other half of the joint.
    x = _mm256_adds_epi16(
        x,
        _mm256_and_si256(_mm256_shuffle_epi8(turn(x), pick(_mm256_sub_epi16(ld(T2.same), _mm256_mullo_epi16(gap, by)),
                                                           ld(T2.tail), four)),
                         _mm256_cmpgt_epi16(ld(T2.grow), gap)));
    // Moves beyond their limit count 0; P.keep is added to the others.
    w.own[k] = x = _mm256_and_si256(_mm256_cmpgt_epi16(_mm256_and_si256(lim, w16(7)), far),
                                    _mm256_max_epi16(_mm256_adds_epi16(x, w16(P.keep)), zero));
    // Maximum over the deeper moves of the group, and over the moves of the other end that eat this cell.
    x = _mm256_max_epi16(x, _mm256_srli_epi64(x, 16));
    x = _mm256_max_epi16(x, _mm256_srli_epi64(x, 32));
    w.need[k] = x = _mm256_max_epi16(
        x, _mm256_and_si256(_mm256_shuffle_epi8(turn(x), _mm256_add_epi16(ld(T2.head), _mm256_mullo_epi16(to, by))),
                            _mm256_cmpgt_epi16(ld(T2.most), to)));
    best = _mm256_max_epi16(best, x);
  }
  if (!bits(_mm256_cmpgt_epi16(best, w16(BY * LEAST)))) return 0;
  // Two joints are packed into one vector of bytes; cells[i] counts the cells whose need is over BY * i.
  const int U = (nb + 1) >> 1;
  int cells[7] = {}, near[3] = {};
  w.need[nb] = w.own[nb] = zero;
  for (int u = 0; u < U; u++) {
    const Y x = w.need[u] = bytes(w.need[2 * u], w.need[2 * u + 1]);
    w.own[u] = bytes(w.own[2 * u], w.own[2 * u + 1]);
    for (int i = 0; i < 7; i++) cells[i] += __builtin_popcount(bits(_mm256_cmpgt_epi8(x, b8(BY * i))));
  }
  // Live pairs are those whose value lies nearest to the threshold gx::SC / 2; they are counted at three widths.
  for (int i = 0; i < m; i += 32) {
    const Y e = _mm256_min_epu8(_mm256_abs_epi8(_mm256_subs_epi8(ld(w.near + i), b8(gx::SC / 2))), b8(127));
    const uint32_t in = _bzhi_u32(~0u, std::min(m - i, 32));
    for (int k = 0; k < 3; k++)
      near[k] += __builtin_popcount(w.near3[k][i >> 5] = in & bits(_mm256_cmpgt_epi8(b8(NEAR * (k + 1)), e)));
  }
  // level: the widest of the three that holds at most LIVE pairs; nl live pairs in ng groups of two. room: the cells
  // that fit beside them in 16, 32 or 48 columns (P.two, P.three: wanted columns from which the second and third vector
  // is taken), 32 at most.
  const int level = (near[1] <= LIVE) + (near[2] <= LIVE), nl = std::min<int>(near[level], LIVE), ng = nl + 1 >> 1,
            want = std::min(cells[TWO], 255) + nl,
            room = std::min(32, 16 + 16 * (want > P.two) + 16 * (want > P.three) - nl);
  // t: the lowest level at which the cells fit the room; n: the cells chosen.
  int t = 0, n = 0;
  for (int x : cells) t += x > room;
#pragma GCC unroll 1
  for (int u = 0; u < U; u++)
    n += __builtin_popcount(w.sel[u] = bits(_mm256_cmpgt_epi8(ld(w.need + u), b8(t * BY)))),
        w.mine[u] = bits(_mm256_cmpgt_epi8(ld(w.own + u), b8(t * BY)));
  if (!n || n > 32) return 0;
  for (int i = 0; i < 32; i += 16) st(w.kind + i, zero), st(w.other + i, w16(-1));
  bool eats = false;
  // One column for each chosen cell. kind: bits 0-1 the cells before it in its move, 4 the block grows, 8 at an end of
  // the line; the sign bit: the move that ends here is open to choice.
  for (int j = 0, i = 0; j < nb; j++) {
    const uint32_t sel = (uint16_t)(w.sel[j >> 1] >> 16 * (j & 1)), mine = w.mine[j >> 1] >> 16 * (j & 1),
                   lim = w.lim[j];
    const int gap = w.gap[j], first = i, last = gap == LAST;
    for (uint32_t k = sel; k; k &= k - 1, i++) {
      // l: lane in the joint; e: the end or the start; step: offset of the cell from there; eat: the move passes the
      // gap; f: pairs that it takes from the neighbour.
      const int l = _tzcnt_u32(k), d = l & 3, e = 2 * j + (l >> 3), step = T.off[l], on = l + 4 >> 3 & 1,
                eat = -(on & (d >= gap)), four = lim >> (2 * (l & 12) + 6) & 1, x = step + (l >> 2 & 1),
                f = eat & (four ? 4 : d + 1 - gap);
      int32_t a[2], b[2];
      memcpy(a, A.r + w.a[e] + step, 8);
      memcpy(b, B.r + w.b[e] + step, 8);
      w.c[0][i] = a[0];
      w.c[1][i] = a[1];
      w.c[2][i] = b[0];
      w.c[3][i] = b[1];
      w.from[i] = w.q[e] + step;
      w.by[0][i] = l & 8 ? -f : x;
      w.by[1][i] = l & 8 ? x : f;
      w.who[i] = last ? e : 2 * j;  // the two ends of the line move independently
      w.kind[i] = d | 4 * on | 8 * (on & last) | (mine >> l & 1) << 15;
      w.other[i] =
          (first + __builtin_popcount(_bzhi_u32(sel, four ? l ^ 8 | 3 : (l ^ 8) - gap))) * 0x202 + 0x100 | ~eat;
      eats |= eat;
    }
  }
  // Coordinates are taken about the start of the middle block, so that they stay small.
  const fit16::Res* mid[2] = {A.r + blk[nb >> 1].a, B.r + blk[nb >> 1].b};
  const int sh[2] = {std::min(A.sh + 10, 14), std::min(B.sh + 10, 14)};
  {
    int64_t o[2];
    memcpy(o, mid[0], 8);
    memcpy(o + 1, mid[1], 8);
    const Y scale = _mm256_set1_epi64x(SCALE * 0x100010001);
    // The aligned pairs side by side in w.p, scaled by SCALE. The w term of a row carries its squared norm, so that
    // far() gets squared distances from dot products.
    for (int k = 0, r = 0; k < nb; r += blk[k++].n) {
      const size_t n = blk[k].n;
      const fit16::Res* s[2] = {A.r + blk[k].a, B.r + blk[k].b};
      for (size_t t = 0; t < n; t += 8)
        for (int h = 0; h < 2; h++) {
          auto l = [&](int i) {
            return _mm256_mulhrs_epi16(
                _mm256_sub_epi16(halves(s[h] + t + i, s[h] + t + i + 4), _mm256_set1_epi64x(o[h])), scale);
          };
          const Y u = l(0), v = l(2), xy = mix<0x88>(u, v), zz = mix<0xdd>(u, v),
                  e = _mm256_add_epi32(_mm256_madd_epi16(xy, xy), _mm256_madd_epi16(zz, zz));
          stu(w.p[2 * h] + r + t, xy);
          stu(w.p[2 * h + 1] + r + t,
              _mm256_blend_epi16(
                  zz, _mm256_sll_epi32(_mm256_sub_epi32(d32(1 << sh[h]), e), _mm_cvtsi32_si128(15 - sh[h])), 0xaa));
        }
      // Place of every pair along the line, counting the capped gaps.
      for (size_t t = 0; t < n; t += 32) stu(w.v + r + t, _mm256_add_epi8(b8(w.q[2 * k] - n + t), ld(T2.up)));
    }
  }
  // Padding rows behind the last pair: their w term makes them far from every column.
  for (int h = 0; h < 4; h++) stu(w.p[h] + m, d32((unsigned)h << 31));
#ifdef S128_SSE2
  q::spread(w, m);
#endif
  {
    int j = n;  // the live pairs stand behind the cells
    for (int i = 0; i < m; i += 32)
      for (uint32_t k = w.near3[level][i >> 5]; k && j < n + nl; k &= k - 1, j++) {
        const int x = i + _tzcnt_u32(k);
        w.from[j] = w.v[x];
        for (int h = 0; h < 4; h++) w.c[h][j] = w.p[h][x];
      }
    for (int h = 0; h < 4; h++) w.c[h][j] = (unsigned)h << 31;
  }
  // With coarse coordinates the line may be too wide for the 16-bit products; then it is left as it came.
  if (std::max(A.sh, B.sh) > 3) {
    Y x = zero;
    for (int i = 0; i < m; i += 8)
      for (int h = 0; h < 4; h++) {
        const Y y = _mm256_abs_epi16(ld(w.p[h] + i));
        x = _mm256_max_epu16(x, h & 1 ? _mm256_and_si256(y, low) : y);
      }
    if (~bits(_mm256_cmpeq_epi16(_mm256_subs_epu16(x, w16(WIDE)), zero))) return NO_ROOM("edge.h");
  }
  // From z.sum of the line before (couples in A, in B, sums of steps in A, in B): its lDDT L, and the weights with
  // which the counts (j1, j2) and the sums of steps (k1, k2) of a cell change the value of the line.
  auto four = [](float x) { return _mm_set1_ps(x); };
  const __m128 s = _mm_cvtepi32_ps(_mm_load_si128((const Q*)z.sum)), r = _mm_div_ps(four(1), _mm_max_ps(s, four(1))),
               h = _mm_mul_ps(_mm_permute_ps(s, 0xee), r),
               L = _mm_max_ps(_mm_mul_ps(_mm_add_ps(_mm_permute_ps(h, 0), _mm_permute_ps(h, 0x55)), four(.125f * P.l1)),
                              four(.05f)),
               fit = _mm_min_ps(_mm_fmadd_ps(L, four(P.fb), four(P.fa)), four(1)),
               j12 = _mm_mul_ps(_mm_mul_ps(fit, four(S * P.mu * z.m)), r),
               k12 = _mm_mul_ps(j12, _mm_mul_ps(_mm_div_ps(four(1), L), four(.25f)));
  const F8 u1 = all(1), k1 = _mm256_broadcastss_ps(k12), k2 = _mm256_broadcastss_ps(_mm_permute_ps(k12, 0x55)),
           j1 = _mm256_broadcastss_ps(j12), j2 = _mm256_broadcastss_ps(_mm_permute_ps(j12, 0x55)),
           less = _mm256_broadcastss_ps(_mm_mul_ps(fit, four(S * P.out)));
  auto inv = [&](F8 x) { return _mm256_div_ps(u1, _mm256_max_ps(x, u1)); };
  Y y[2] = {zero, zero};
  const Y kind[2] = {ld(w.kind), ld(w.kind + 16)};
  auto has = [&](int u, int b) { return _mm256_cmpgt_epi16(_mm256_and_si256(kind[u], w16(b)), zero); };
  // For each vector of 16 columns: all rows against them, the sums, and for cells the value of the single cell.
  for (int u = 0; 16 * u < n + nl; u++) {
    for (int h = 0; h < 2; h++)
      for (int k = 0; k < 2; k++) {
        // raw: lanes that hold cells, whose coordinates are still to be centred and scaled; live pairs come ready from
        // w.p.
        const Y raw = _mm256_cmpgt_epi32(d32(n - 16 * u), ld(T2.lane[k]));
        int32_t o[2];
        memcpy(o, mid[h], 8);
        auto l = [&](int i) {
          const int32_t* p = w.c[2 * h + i] + 16 * u + 4 * k;
          const Y x = halves(p, p + 8);
          return pick(x, _mm256_mulhrs_epi16(_mm256_sub_epi16(x, d32(o[i])), w16(SCALE)), raw);
        };
        const Y xy = l(0), zz = _mm256_and_si256(l(1), low);
        Y* c = w.col + 6 * h + k;
        c[0] = xy;
        c[2] = _mm256_or_si256(zz, d32(1 << (16 + sh[h])));
        c[4] = _mm256_srai_epi32(
            _mm256_sub_epi32(zero, _mm256_add_epi32(_mm256_madd_epi16(xy, xy), _mm256_madd_epi16(zz, zz))), 1);
      }
    // f plus the place of a row, plus apart with saturation, has its top bit set where row and column are at least SEP
    // apart.
    const Y f = _mm256_sub_epi8(b8(SEP - 1), _mm256_shuffle_epi8(twice(w.from + 16 * u), ld(T2.both))),
            apart = b8(128 - (2 * SEP - 1));
    Y sum[4] = {}, self = zero;
#ifdef S128_SSE2
    q::tile(w, u, m, n, nl, sum, self);
    self = _mm256_andnot_si256(has(u & 1, 4), self);
#else
    // Rows go two at a time; each of the two passes takes every other pair of rows and sums in bytes, which are then
    // widened to words.
    for (int h = 0; h < 4; h += 2) {
      Y c[4] = {};
// Assembly form of the C++ loop under #else, with the distance terms of the next two rows computed alongside. The
// instruction order affects speed only; it gives the same numbers.
#if SS_AVX2
      const Far x = far(w.col, w.p[0] + h, CAP + 32);
      size_t i = h;
      w.col[12] = f;
      register Y y7 __asm__("ymm7") = ld(T2.odd), y8 __asm__("ymm8") = zero, y9 __asm__("ymm9") = zero,
                    y10 __asm__("ymm10") = zero, y11 __asm__("ymm11") = zero, y12 __asm__("ymm12") = x.a0,
                    y13 __asm__("ymm13") = x.a1, y14 __asm__("ymm14") = x.b0, y15 __asm__("ymm15") = x.b1;
      __asm__(
          ".p2align 6\n 1:\n"
          "vpsrlw $8,%%ymm14,%%ymm0\n vpbroadcastw (%[v],%[i]),%%ymm1\n vpsubw %%ymm15,%%ymm13,%%ymm2\n vpsrlw $8,%%ymm12,%%ymm3\n vpblendvb %%ymm7,%%ymm13,%%ymm3,%%ymm4\n vpblendvb %%ymm7,%%ymm15,%%ymm0,%%ymm5\n "
          "vpsubw %%ymm14,%%ymm12,%%ymm6\n vpavgb %%ymm5,%%ymm4,%%ymm3\n vpand 256(%[k]),%%ymm3,%%ymm0\n vpaddb 384(%[c]),%%ymm1,%%ymm3\n vmovdqa 0(%[k]),%%ymm1\n vmovdqa 256(%[k]),%%ymm12\n vpaddusb 416(%[k]),%%ymm3,%%ymm3\n "
          "vmovdqa 32(%[k]),%%ymm13\n vpblendvb %%ymm3,448(%[k]),%%ymm12,%%ymm3\n vpminub 288(%[k]),%%ymm0,%%ymm0\n vpcmpgtb %%ymm3,%%ymm5,%%ymm5\n vpsubusb 320(%[k]),%%ymm0,%%ymm0\n vmovdqa 64(%[k]),%%ymm12\n vmovdqa 96(%[k]),%%ymm15\n "
          "vpshufb %%ymm0,%%ymm1,%%ymm1\n vpshufb %%ymm0,%%ymm13,%%ymm13\n vpsllw $3,%%ymm0,%%ymm14\n vpcmpgtb %%ymm3,%%ymm4,%%ymm3\n vpshufb %%ymm0,%%ymm12,%%ymm4\n vpshufb %%ymm0,%%ymm15,%%ymm12\n vmovdqa 128(%[k]),%%ymm15\n "
          "vpblendvb %%ymm14,%%ymm12,%%ymm4,%%ymm4\n vpblendvb %%ymm14,%%ymm13,%%ymm1,%%ymm1\n vmovdqa 160(%[k]),%%ymm12\n vpsllw $2,%%ymm0,%%ymm13\n vpshufb %%ymm0,%%ymm12,%%ymm12\n vpblendvb %%ymm13,%%ymm4,%%ymm1,%%ymm4\n "
          "vpbroadcastd 16+%c[ST]*1(%[p],%[i],4),%%ymm1\n vpshufb %%ymm0,%%ymm15,%%ymm13\n vpaddb %%ymm0,%%ymm0,%%ymm0\n vpbroadcastd 16+%c[ST]*0(%[p],%[i],4),%%ymm15\n vpblendvb %%ymm14,%%ymm12,%%ymm13,%%ymm12\n "
          "vpblendvb %%ymm0,%%ymm12,%%ymm4,%%ymm0\n vpmaddwd 32(%[c]),%%ymm15,%%ymm4\n vpmaddubsw 224(%[k]),%%ymm0,%%ymm12\n vpmulhw %%ymm12,%%ymm6,%%ymm6\n vpbroadcastd 20+%c[ST]*0(%[p],%[i],4),%%ymm12\n vpsrlw $8,%%ymm0,%%ymm0\n "
          "vpmulhw %%ymm0,%%ymm2,%%ymm0\n vpsllw $9,%%ymm0,%%ymm2\n vpblendvb %%ymm7,%%ymm2,%%ymm6,%%ymm0\n vpmaddwd 64(%[c]),%%ymm1,%%ymm2\n vpmaddwd 0(%[c]),%%ymm15,%%ymm6\n vpaddd 128(%[c]),%%ymm6,%%ymm6\n "
          "vpbroadcastd 16+%c[ST]*3(%[p],%[i],4),%%ymm13\n vpor 352(%[k]),%%ymm0,%%ymm0\n vmovdqa 192(%[k]),%%ymm15\n vpmaddwd 32(%[c]),%%ymm12,%%ymm14\n vpmaddwd 0(%[c]),%%ymm12,%%ymm12\n vpaddd 160(%[c]),%%ymm4,%%ymm4\n "
          "vpmaddwd 96(%[c]),%%ymm1,%%ymm1\n vpaddd %%ymm1,%%ymm4,%%ymm4\n vpabsb %%ymm0,%%ymm1\n vpavgb 384(%[k]),%%ymm1,%%ymm0\n vpaddd %%ymm2,%%ymm6,%%ymm1\n vpshufb %%ymm0,%%ymm15,%%ymm2\n vpsubb %%ymm3,%%ymm8,%%ymm8\n "
          "vpbroadcastd 20+%c[ST]*1(%[p],%[i],4),%%ymm6\n vpmaddwd 96(%[c]),%%ymm6,%%ymm0\n vpsrad $8,%%ymm1,%%ymm1\n vpsrad $8,%%ymm4,%%ymm4\n vpaddd 128(%[c]),%%ymm12,%%ymm15\n vpmaddwd 64(%[c]),%%ymm6,%%ymm6\n "
          "vpand %%ymm3,%%ymm2,%%ymm3\n vpackssdw %%ymm4,%%ymm1,%%ymm12\n vpaddusb %%ymm3,%%ymm10,%%ymm10\n vpbroadcastd 20+%c[ST]*2(%[p],%[i],4),%%ymm4\n vpbroadcastd 16+%c[ST]*2(%[p],%[i],4),%%ymm1\n vpmaddwd 192(%[c]),%%ymm1,%%ymm3\n "
          "vpaddd 160(%[c]),%%ymm14,%%ymm14\n vpmaddwd 224(%[c]),%%ymm1,%%ymm1\n vpsubb %%ymm5,%%ymm9,%%ymm9\n vpaddd 320(%[c]),%%ymm3,%%ymm3\n vpand %%ymm5,%%ymm2,%%ymm2\n vpaddd %%ymm6,%%ymm15,%%ymm5\n vpaddusb %%ymm2,%%ymm11,%%ymm11\n "
          "vpaddd %%ymm0,%%ymm14,%%ymm6\n vpsrad $8,%%ymm6,%%ymm2\n vpmaddwd 192(%[c]),%%ymm4,%%ymm0\n vpmaddwd 288(%[c]),%%ymm13,%%ymm6\n vpmaddwd 224(%[c]),%%ymm4,%%ymm4\n vpmaddwd 256(%[c]),%%ymm13,%%ymm13\n "
          "vpaddd 352(%[c]),%%ymm1,%%ymm1\n vpaddd %%ymm6,%%ymm1,%%ymm6\n vpbroadcastd 20+%c[ST]*3(%[p],%[i],4),%%ymm1\n vpsrad $8,%%ymm5,%%ymm5\n vpaddd %%ymm13,%%ymm3,%%ymm3\n vpmaddwd 256(%[c]),%%ymm1,%%ymm13\n "
          "vpaddd 320(%[c]),%%ymm0,%%ymm0\n vpaddd %%ymm13,%%ymm0,%%ymm0\n vpsrad $8,%%ymm3,%%ymm3\n vpsrad $8,%%ymm6,%%ymm6\n vpmaddwd 288(%[c]),%%ymm1,%%ymm1\n vpackssdw %%ymm2,%%ymm5,%%ymm13\n vpaddd 352(%[c]),%%ymm4,%%ymm5\n "
          "vpaddd %%ymm1,%%ymm5,%%ymm2\n vpsrad $8,%%ymm0,%%ymm4\n vpsrad $8,%%ymm2,%%ymm1\n vpackssdw %%ymm1,%%ymm4,%%ymm15\n vpackssdw %%ymm6,%%ymm3,%%ymm14\n "
          "add $4,%[i]\n cmp %[m],%[i]\n jb 1b"
          : "+x"(y8), "+x"(y9), "+x"(y10), "+x"(y11), "+x"(y12), "+x"(y13), "+x"(y14), "+x"(y15), [i] "+&r"(i)
          : "x"(y7), [c] "r"(w.col), [p] "r"(w.p[0]), [v] "r"(w.v), [k] "r"(T2.by), [m] "r"((size_t)m),
            [ST] "i"(sizeof *w.p)
          : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6");
      c[0] = y8;
      c[1] = y9;
      c[2] = y10;
      c[3] = y11;
#else
      for (int i = h; i < m; i += 4) {
        Y ka, kb;
        const Y o =
            steps(w.col, w.p[0] + i, CAP + 32, _mm256_adds_epu8(_mm256_add_epi8(f, word(w.v + i)), apart), ka, kb);
        c[0] = _mm256_sub_epi8(c[0], ka);
        c[1] = _mm256_sub_epi8(c[1], kb);
        c[2] = _mm256_adds_epu8(c[2], _mm256_and_si256(o, ka));
        c[3] = _mm256_adds_epu8(c[3], _mm256_and_si256(o, kb));
      }
#endif
      for (int i = 0; i < 4; i++) sum[i] = _mm256_add_epi16(sum[i], _mm256_maddubs_epi16(c[i], b8(1)));
    }
    if (16 * u < n) {
      const Y trim = _mm256_xor_si256(has(u, 4), d32(-1));
      // Cells against two live pairs at a time: indices into the tables of these pairs, built further down. Top bit
      // set: no couple; 6: the cell is the live pair itself, which a trimming move removes.
      for (int g = 0; g < ng; g++) {
        Y ka, kb;
        const Y s = _mm256_add_epi8(f, word(w.from + n + 2 * g)),
                o = _mm256_add_epi8(steps(w.col, w.c[0] + n + 2 * g, ST, _mm256_adds_epu8(s, apart), ka, kb),
                                    ld(T2.row)),
                k = _mm256_and_si256(_mm256_and_si256(trim, w16(2 * g + 1 < nl ? -1 : 255)),
                                     _mm256_cmpeq_epi8(s, b8(SEP - 1)));
        w.ix[g][u][0] = pick(pick(b8(-1), o, ka), b8(6), k);
        w.ix[g][u][1] = pick(b8(-1), o, kb);
        self = _mm256_or_si256(self, k);
      }
    }
#endif
    // The value of each cell from its counts and sums, in units of 1 / S.
    Y v[2];
    for (int k = 0; k < 2; k++) {
      auto wide = [&](Y x) {
        return _mm256_cvtepu16_epi32(k ? _mm256_extracti128_si256(x, 1) : _mm256_castsi256_si128(x));
      };
      F8 y[4];
      for (int i = 0; i < 4; i++) _mm256_store_ps(w.y[i] + 16 * u + 8 * k, y[i] = _mm256_cvtepi32_ps(wide(sum[i])));
      const Y of = wide(kind[u & 1]);
      // b1: the fixed term, lower at the ends of the line. own: 8 x the own lDDT of the cell. ramp: rises from 0 to S
      // over a width P.tg about P.thr; 0 for a live pair, which is counted by its flips.
      const F8 b0 = all(S * P.lam), b1 = _mm256_blendv_ps(b0, _mm256_sub_ps(b0, less), ps(_mm256_slli_epi32(of, 28))),
               own = _mm256_fmadd_ps(y[2], inv(y[0]), _mm256_mul_ps(y[3], inv(y[1]))),
               ramp = _mm256_and_ps(ps(_mm256_cmpeq_epi32(wide(self), zero)),
                                    _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(own, all(S * .125f / P.tg),
                                                                                all(S * (.5f - P.thr / P.tg))),
                                                                _mm256_setzero_ps()),
                                                  all(S))),
               x = _mm256_add_ps(
                   _mm256_fmadd_ps(
                       y[2], k1, _mm256_fmadd_ps(y[3], k2, _mm256_fnmadd_ps(y[0], j1, _mm256_fnmadd_ps(y[1], j2, b1)))),
                   ramp);
      // The sign is turned for cells that are taken away; the value is limited to TOP / 8 either way.
      v[k] = _mm256_cvtps_epi32(_mm256_min_ps(
          _mm256_max_ps(_mm256_xor_ps(x, ps(_mm256_andnot_si256(_mm256_slli_epi32(of, 29), d32(INT32_MIN)))),
                        all(-(TOP / 8))),
          all(TOP / 8)));
    }
    if (u < 2) y[u] = _mm256_permute4x64_epi64(_mm256_packs_epi32(v[0], v[1]), 0xd8);
  }
  // along() adds to every cell the cells before it in its move (running sums in two steps, by bits 0-1 of kind) and the
  // cell that the move eats. from: shuffle indices for the four 128-bit sources; an index outside a source gets its top
  // bit set.
  Y d1[2], d2[2], from[2][4];
  for (int u = 0; u < 2; u++) {
    d1[u] = has(u, 3);
    d2[u] = has(u, 2);
    for (int k = 0; k < 4; k++)
      from[u][k] =
          _mm256_adds_epu8(_mm256_xor_si256(_mm256_xor_si256(ld(w.other + 16 * u), ld(T2.half)), b8(16 * k)), b8(0x70));
  }
  auto along = [&](Y * x, auto add) __attribute__((always_inline)) {
    Y a = _mm256_permute2x128_si256(x[0], x[0], 0x08), b = _mm256_permute2x128_si256(x[0], x[1], 0x21);
    x[1] = add(x[1], _mm256_and_si256(d1[1], _mm256_alignr_epi8(x[1], b, 14)));
    x[0] = add(x[0], _mm256_and_si256(d1[0], _mm256_alignr_epi8(x[0], a, 14)));
    a = _mm256_permute2x128_si256(x[0], x[0], 0x08), b = _mm256_permute2x128_si256(x[0], x[1], 0x21);
    x[1] = add(x[1], _mm256_and_si256(d2[1], _mm256_alignr_epi8(x[1], b, 12)));
    x[0] = add(x[0], _mm256_and_si256(d2[0], _mm256_alignr_epi8(x[0], a, 12)));
#ifdef S128_SSE2
    return q::eat(w, n, x);
#endif
    if (eats) {
      const Y s[4] = {x[0], turn(x[0]), x[1], turn(x[1])};
      for (int u = 0; u < 2; u++)
        x[u] = add(x[u],
                   _mm256_or_si256(
                       _mm256_or_si256(_mm256_shuffle_epi8(s[0], from[u][0]), _mm256_shuffle_epi8(s[1], from[u][1])),
                       _mm256_or_si256(_mm256_shuffle_epi8(s[2], from[u][2]), _mm256_shuffle_epi8(s[3], from[u][3]))));
    }
  };
  // The margin of each live pair over the fit threshold, and what every move adds to it.
  {
    Y at[2];
    for (int k = 0; k < 2; k++) {
      auto get = [&](int h) { return _mm256_loadu_ps(w.y[h] + n + 8 * k); };
      const F8 r1 = inv(get(0)), r2 = inv(get(1)), o1 = _mm256_mul_ps(get(2), r1), o2 = _mm256_mul_ps(get(3), r2),
               // 0.4 x 8, the fit threshold, less a small margin
               over = _mm256_add_ps(_mm256_add_ps(o1, o2), all(-3.1997f)),
               per = _mm256_div_ps(all(2 * P.fine), _mm256_add_ps(r1, r2));
      // at: the margin in steps of a size set by P.fine, 126 at most; 0 or more means that the pair fits.
      at[k] = _mm256_min_epi32(_mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(per, over))), d32(126));
      // two: per live pair and chain, the change of the margin for one step of a new couple (low word) and the offset
      // of a couple (high word), times 64.
      auto two = [&](F8 r, F8 o) {
        const F8 a = _mm256_mul_ps(_mm256_mul_ps(r, all(64)), per);
        return _mm256_blend_epi16(
            _mm256_cvtps_epi32(a),
            _mm256_slli_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(a, _mm256_fnmadd_ps(over, all(.5f), o))), 16), 0xaa);
      };
      w.t[0][k] = two(r1, o1);
      w.t[1][k] = two(r2, o2);
    }
    // Lanes beyond the nl live pairs get -128, so that they never fit.
    const Y x = pick(w16(-128), _mm256_permute4x64_epi64(_mm256_packs_epi32(at[0], at[1]), 0xd8),
                     _mm256_cmpgt_epi16(w16(nl), ld(T2.io)));
    _mm_store_si128((Q*)w.at, _mm_packs_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
#ifdef S128_SSE2
    q::shifts(w, n, nl);
#else
    for (int g = 0; g < ng; g++) {
      // Tables of eight bytes for each of the two live pairs and each chain: the change of the margin by a couple of 0
      // .. 7 steps. Entry 6 of ta is 127, for the pair itself.
      auto half = [&](int h) {
        int64_t t;
        memcpy(&t, (int64_t*)w.t[h] + g, 8);
        const Y x = _mm256_set1_epi64x(t);
        return _mm256_mulhrs_epi16(_mm256_sub_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(x, ld(T2.lo)), ld(T2.steps)),
                                                    _mm256_shuffle_epi8(x, _mm256_add_epi8(ld(T2.lo), b8(2)))),
                                   w16(512));
      };
      const Y tab = _mm256_packs_epi16(half(0), half(1)),
              ta = pick(_mm256_permute4x64_epi64(tab, 0x88), b8(127), _mm256_set1_epi64x(255ll << 48)),
              tb = _mm256_permute4x64_epi64(tab, 0xdd);
      Y x[2] = {zero, zero};
      for (int u = 0; 16 * u < n; u++) {
        x[u] = _mm256_adds_epi8(_mm256_shuffle_epi8(ta, w.ix[g][u][0]), _mm256_shuffle_epi8(tb, w.ix[g][u][1]));
        x[u] = pick(_mm256_subs_epi8(zero, x[u]), x[u], has(u, 4));  // a trimming move takes the couples away
      }
      along(x, [](Y a, Y b) { return _mm256_adds_epi8(a, b); });
      w.d[g][0] = x[0];
      w.d[g][1] = x[1];
      w.g[g] = word(w.at + 2 * g);
    }
#endif
  }
  // Values of whole moves; then keys, smaller is better, with five low bits left free for the number of the cell.
  along(y, [](Y a, Y b) { return _mm256_add_epi16(a, b); });
  Y open[2];
  for (int u = 0; u < 2; u++)
    y[u] = _mm256_slli_epi16(_mm256_sub_epi16(w16(-1), y[u]), 5), open[u] = _mm256_cmpgt_epi16(zero, kind[u]);
  for (int i = 0; i < 3 * nb; i += 16) stu((uint16_t*)out + i, ldu((const uint16_t*)blk + i));
  const unsigned stop = (TOP - lrintf(S * P.gain)) << 5;  // key from which a move gains under P.gain
  int touch = 0;
  // now: the live pairs that fit at present, weighted by P.flip.
  Y now = w16(16 * P.flip * __builtin_popcount(~_mm_movemask_epi8(_mm_load_si128((const Q*)w.at)) & 0xffff));
  // Greedy rounds: count for every move the live pairs that would fit after it, take the best open move, and close its
  // joint. A move that would leave a block with 1 .. MINB - 1 pairs is not made (go = 0).
  for (int round = 0; round < ROUNDS; round++) {
#ifdef S128_SSE2
    Y fits[2], key[2];
    q::fitting(w, n, s2::ld(w.at), fits);
#else
    Y c0 = zero, c1 = zero, key[2];
#pragma GCC unroll 1
    for (int g = 0; g < ng; g++)
      c0 = _mm256_sub_epi8(c0, _mm256_cmpgt_epi8(_mm256_adds_epi8(ld(w.g + g), ld(w.d[g])), b8(-1))),
      c1 = _mm256_sub_epi8(c1, _mm256_cmpgt_epi8(_mm256_adds_epi8(ld(w.g + g), ld(w.d[g] + 1)), b8(-1)));
    const Y fits[2] = {_mm256_maddubs_epi16(c0, b8(1)), _mm256_maddubs_epi16(c1, b8(1))};
#endif
    for (int u = 0; u < 2; u++) {
      const Y f = w.f[u] = _mm256_mullo_epi16(fits[u], w16(16 * (uint8_t)P.flip));
      key[u] = _mm256_xor_si256(
          _mm256_and_si256(pick(w16(0x7fff), _mm256_subs_epi16(y[u], _mm256_sub_epi16(f, now)), open[u]), w16(-32)),
          _mm256_or_si256(ld(T2.io + 16 * u), w16(-32768)));
    }
    const Y a = _mm256_min_epu16(key[0], key[1]);
    const unsigned top = (uint16_t)_mm_cvtsi128_si32(
        _mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1))));
    if (top >= stop) break;
    const size_t c = top & 31;
    const int de = w.by[0][c], ds = w.by[1][c], j = w.who[c] >> 1;
    Blk &p = out[j], &q = out[j + 1 < nb ? j + 1 : 0];
    for (int u = 0; u < 2; u++)
      open[u] = _mm256_andnot_si256(_mm256_cmpeq_epi16(ld(w.who + 16 * u), w16(w.who[c])), open[u]);
    auto fine = [](int n) { return !n | (n >= MINB); };
    const int go = -(fine(p.n + de) & fine(q.n - ds));
    uint32_t x, t;
#ifdef S128_SSE2
    s2::st(w.at, _mm_adds_epi8(s2::ld(w.at), w.shift[go ? 1 + c : 0]));
#else
#pragma GCC unroll 1
    for (int g = 0; g < ng; g++)
      st(w.g + g, _mm256_adds_epi8(ld(w.g + g), _mm256_and_si256(word((uint16_t*)w.d[g] + c), d32(go))));
#endif
    now = pick(now, word((uint16_t*)w.f + c), d32(go));
    p.n += de & go;
    q.n -= ds & go;
    // a and b of the next block move together, as two 16-bit fields of one word.
    memcpy(&t, &q, 4);
    t += (ds & go) * 0x10001;
    memcpy(&q, &t, 4);
    memcpy(&x, &p, 4);
    touch |= (x + p.n * 0x10001 == t) | !p.n | !q.n;  // blocks that now meet, or are empty
  }
  // Blocks that meet on one diagonal are merged, empty ones dropped.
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

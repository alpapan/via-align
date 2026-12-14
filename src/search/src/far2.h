// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// far2.h: the polish step of far.h (a wide jump of the alignment under a rigid superposition) on 256-bit vectors.
// It must give the same blocks as far.h, and its numbers are those of far.h. A cell scores four pairs in a row on a
// diagonal.
// The residues of B are columns, one 16-bit word each, in four planes SB bytes apart: bytes x, y; z and the next z;
// half the squared lengths of four columns less what the offset of 128 in the row bytes adds; a word that bars a cell.
// All planes are stored twice, COPY bytes apart and so 32 bytes apart within a cache line, to keep loads from crossing
// a line.
// Sums are words modulo 2^16. They hold where the bytes of B stay within SMALL and a row within FARR; otherwise slow()
// does the line.
// All cells are scored first (cells), then the dynamic programme runs (walk); its vector j, lane i holds band position
// d = N i + j.

// SMALL: largest byte coordinate of B; FARR: limit on a row (see head); PRE: barred columns before the first one; SB:
// bytes of a column plane; COPY: bytes from the planes to their second copy; LP: int32 stride of Mem::by; BIAS: added
// to scores so that they fit unsigned bytes; OPEN: word of the fourth plane for a cell that is not barred.
enum { SMALL = 64, FARR = 19600, PRE = 128, SB = 8768, COPY = 4 * SB + 32, LP = 1056, BIAS = 128, OPEN = 65535 - 63 };

// Sets `lanes` (the settings fit this vector form) and builds the byte tables tc[h] of cell scores, h = 1 with halved
// scores. Entry c holds (tab[63 - c] >> 3 >> h) + BIAS; `lanes` is cleared if an entry does not fit a byte.
inline void Par::prep2() {
  lanes = reach > 1 && reachb > 15 && iopen >= 0 && iopen < 100;
  for (int h = 0; h < 2; h++) {
    uint8_t t[64];
    for (int c = 1; c < 64; c++) {
      const int x = (tab[63 - c] >> 3 >> h) + BIAS;
      t[c] = x;
      lanes &= x == t[c];
    }
    // Entry 0 is stored 255 * (2 >> h) higher, modulo 256; cells() takes 255 * (16 >> h) off the eightfold score there.
    t[0] = (tab[63] >> 3 >> h) + BIAS + 255 * (2 >> h);
#ifdef S128_SSE2
    for (int c = 0; c < 64; c++) tw[h][c] = 8 * t[c] - (c ? 0 : 255 * (16 >> h));
    gain = std::max(*std::max_element(tab, tab + 64) >> 3, 0) + iopen;
    lanes &= std::max({core2, sure2, abs(rad2)}) < 16000;  // for off() and near()
#else
    v3::chain(tc[h], t, 4);
#endif
  }
}

namespace y {
V3_NAMES

// Scratch of the step. by: points of B as bytes x y z 0, point j at (j & 3) * LP + (j >> 2). tm, tn: middle of every
// stretch of 16 columns and its term (fill). z0, sq, sm: per column z, squared length, 128 * (x + y + z). w: seven
// broadcast values for each row point; rv, bk, cd: per row its byte offset in w, its shift in columns, and the column
// that gets the bonus (cells). at: word in a row of W for each band column, [0] for N = 16, [1] for N = 8.
struct alignas(64) Mem {
#ifdef S128_SSE2
  // Two sets of columns (far_sse2.h). rec: by four columns, the negated words x y of these and of the next three
  // columns, z of two and two, minus half the squares; sum: x, y and z of four columns in a row, added modulo 256.
  // row: words x y of four residues; z, 63 less half the squares, the sums + REACH. now: the rows of a walk.
  s2::Q rec[2][SB / 8][8], row[MAXP][2], now[WALK][4], anchor[16];
  uint8_t sum[2][3][SB / 2];
  int32_t xy[16 * NT + 48];
  uint32_t list[32 * WALK + 4];
#else
  char col[2][2 * COPY];  // two sets of column planes, each with its second copy
#endif
  Y H[16 * WALK], W[8 * WALK + 1], D[16];  // H: rows kept by walk(); W: scores from cells(); D: start row of walk()
  int32_t by[4 * LP], w[7][MAXP], p0[MAXP], p3[MAXP], tm[NT + 9], tn[NT + 9], rv[MAXR], cd[MAXR], bk[MAXR], pt[16],
      c[WALK + 17], z[WALK + 17], s[WALK + 17], e[WALK + 17];
  int16_t z0[16 * NT + 48], sq[16 * NT + 48], sm[16 * NT + 48], jr[MAXP + 32], jc[MAXP + 32], at[2][130], lo[MAXP],
      hi[MAXP], x[MAXP];
  uint8_t gl[128], on[WALK + 80];
  Blk o[MAXR];
};

// Adds neighbouring 16-bit words into 32-bit lanes.
V3_IN Y wide(Y x) { return dot(x, w16(1)); }

// Unsigned bytes of u times signed bytes of s; neighbouring products are added into 16-bit words.
V3_IN Y mul(Y u, Y s) { return _mm256_maddubs_epi16(u, s); }

// Sum of the squares of each pair of signed bytes, as 16-bit words.
V3_IN Y square(Y x) {
  x = _mm256_abs_epi8(x);
  return mul(x, x);
}

// Permutes the 32-bit lanes of x by the indices i.
V3_IN Y by(Y x, Y i) { return _mm256_permutevar8x32_epi32(x, i); }

// The same four 32-bit values in both 128-bit halves.
V3_IN Y four(int a, int b, int c, int d) { return _mm256_setr_epi32(a, b, c, d, a, b, c, d); }

// Eight bytes, zero-extended to 32-bit lanes.
V3_IN Y bytes8(const void* p) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)p)); }

#ifdef S128_SSE2
#include "far_sse2.h"

V3_IN Y norm(Y x) { return s128_mki(q::norm(x.lo), q::norm(x.hi)); }
#else
// Sum of the squares of the four signed bytes of each 32-bit lane.
V3_IN Y norm(Y x) { return wide(square(x)); }
#endif

// Stores x in both copies of the column planes.
V3_IN void twice(char* p, Y x) {
  st(p, x);
  st(p + COPY, x);
}

// Allocates the scratch and sets what never changes: the PRE columns before the first are barred in both sets of
// planes, the tables `at` (a column outside the band maps to word 128, outside the row), and a very low z[0].
static __attribute__((noinline, cold)) Mem* room() {
  Mem* m = (Mem*)placed(47, sizeof(Mem), true);
#ifdef S128_SSE2
  for (int s = 0; s < 2; s++) q::bar(*m, s, 0, PRE);
  for (int c = 0; c < 128; c++)
    m->at[0][c] = (c & 30) * 4 + (c >> 5) * 2 + (c & 1), m->at[1][c] = (c & 14) * 4 + (c >> 4) * 2 + (c & 1);
#else
  for (char* c : m->col)
    for (int i = 0; i < 2 * PRE; i += 32) twice(c + 3 * SB + i, d32(-1));
  for (int c = 0; c < 128; c++)
    m->at[0][c] = (c & 14) * 8 + (c >> 4) * 2 + (c & 1), m->at[1][c] = (c & 6) * 8 + (c >> 4) * 2 + (c & 8) + (c & 1);
#endif
  m->at[0][128] = m->at[1][64] = 128;
  m->z[0] = -(1 << 28);
  return m;
}

// Lays all of B into the planes of col[0], into k.by (by fours) and finds the middles of its stretches of 16 columns
// (k.tm, k.tn). Returns false if a byte coordinate of B exceeds SMALL, in which case the word sums would not hold.
static __attribute__((noinline)) bool fill(Mem& k, const Par& P, const Pts& B) {
  const int nT = (B.L + 15) >> 4;
#ifndef S128_SSE2
  char* c = k.col[0] + 2 * PRE;
#endif
  const Y f = w16(STEP), fz = d32(+STEP), top = b8(-128);
  Y far = zero();
  for (int t = 0; t < nT; t += 2) {
    Y d[4];
    for (int h = 0; h < 2; h++) {
      const int i = 16 * (t + h);
      // 16 points: words times f / 2^15, rounded, saturated to signed bytes, kept in order.
      auto get = [&](const int32_t* p, Y f) {
        return _mm256_permute4x64_epi64(
            _mm256_packs_epi16(_mm256_mulhrs_epi16(lu(p), f), _mm256_mulhrs_epi16(lu(p + 8), f)), 0xd8);
      };
      const Y x = get(B.xy + i, f), z = get(B.zw + i, fz), a = _mm256_abs_epi8(x), b = _mm256_abs_epi8(z);
#ifdef S128_SSE2
      const Y n = _mm256_sub_epi8(zero(), x);
      st(k.xy + i, _mm256_cvtepi8_epi16(n.lo));
      st(k.xy + i + 8, _mm256_cvtepi8_epi16(n.hi));
      st(k.z0 + i, _mm256_srai_epi16(_mm256_slli_epi16(_mm256_sub_epi8(zero(), z), 8), 8));
#else
      twice(c + 2 * i, x);
      st(k.z0 + i, z);
      st(k.sq + i, _mm256_add_epi16(mul(a, a), mul(b, b)));
      st(k.sm + i, _mm256_add_epi16(mul(top, x), mul(top, z)));
#endif
      far = _mm256_max_epu8(far, _mm256_max_epu8(a, b));
      d[2 * h] = _mm256_unpacklo_epi16(x, z);
      d[2 * h + 1] = _mm256_unpackhi_epi16(x, z);
    }
    // Transposes 32 columns of bytes x y z 0 into the four planes of k.by, one for each residue number modulo 4.
    const Y a = _mm256_unpacklo_epi32(d[0], d[1]), b = _mm256_unpackhi_epi32(d[0], d[1]),
            e = _mm256_unpacklo_epi32(d[2], d[3]), g = _mm256_unpackhi_epi32(d[2], d[3]);
    d[0] = _mm256_unpacklo_epi64(a, e);
    d[1] = _mm256_unpackhi_epi64(a, e);
    d[2] = _mm256_unpacklo_epi64(b, g);
    d[3] = _mm256_unpackhi_epi64(b, g);
    for (int q = 0; q < 4; q++)
      st(k.by + q * LP + 4 * t, _mm256_permute4x64_epi64(d[q], 0xd8)), d[q] = _mm256_sub_epi8(top, d[q]);
    // Middle of a stretch of 16 columns: the rounded byte average of 128 - coordinate over its columns 4 to 11.
    const Y m = _mm256_avg_epu8(_mm256_avg_epu8(d[0], d[1]), _mm256_avg_epu8(d[2], d[3])),
            n = _mm256_permute2x128_si256(m, m, 1);  // lanes hold the fours 0 1 4 5 | 2 3 6 7
    _mm_storel_epi64((__m128i*)(k.tm + t),
                     _mm_shuffle_epi32(_mm256_castsi256_si128(_mm256_avg_epu8(m, _mm256_slli_epi64(n, 32))), 0xdd));
  }
  // A last stretch that is not full takes the column half way between its start and the end of B.
  if (const int r = (16 * nT - 16 + B.L) >> 1; B.L & 15)
    k.tm[nT - 1] = _mm256_cvtsi256_si32(_mm256_sub_epi8(d32(0x818181), bd(k.by + (r & 3) * LP + (r >> 2))));
  // Clamps the bytes of the middles; tn = half of (squared length of the middle + P.less2).
  for (int t = 0; t < nT; t += 8) {
    const Y m = _mm256_max_epu8(_mm256_subs_epu8(ld(k.tm + t), d32(0x80010101)), d32(0x10101));
    st(k.tm + t, m);
    st(k.tn + t, _mm256_srai_epi32(add(norm(other(m, d32(0x808080))), d32(P.less2)), 1));
  }
#ifdef S128_SSE2
  q::columns(k, 16 * nT, B.L);
  q::bar(k, 0, PRE + 16 * nT, 80);
#else
  Y at = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  const Y last = w16(B.L - 4);
  // Planes two to four. The last three columns, at which no window of four pairs starts, are barred.
  for (int i = 0; i < 16 * nT; i += 16, at = _mm256_add_epi16(at, w16(16))) {
    auto sum = [&](const int16_t* p) {
      return _mm256_add_epi16(_mm256_add_epi16(ld(p), lu(p + 1)), _mm256_add_epi16(lu(p + 2), lu(p + 3)));
    };
    twice(c + SB + 2 * i, either(ld(k.z0 + i), _mm256_slli_epi16(lu(k.z0 + i + 1), 8)));
    twice(c + 2 * SB + 2 * i, _mm256_sub_epi16(_mm256_avg_epu16(sum(k.sq + i), zero()), sum(k.sm + i)));
    twice(c + 3 * SB + 2 * i, either(w16(OPEN), _mm256_cmpgt_epi16(at, last)));
  }
  // Five more vectors of columns behind the end of B are barred.
  for (int i = 0; i < 5; i++) twice(c + 3 * SB + 32 * (nT + i), d32(-1));
#endif
  far = _mm256_subs_epu8(far, b8(SMALL));
  return _mm256_testz_si256(far, far);
}

#ifdef S128_SSE2
V3_IN Y near(Y u, Y n, const Mem& k) { return s128_mki(q::near(u.lo, n.lo, k.anchor), q::near(u.hi, n.hi, k.anchor)); }

// A difference of -128 counts more than in the other forms; it is beyond the bounds either way.
V3_IN Y off(Y p, Y y) { return norm(_mm256_adds_epi8(p, y)); }
#else
// Lane mask: the largest of dot(u, p[k]) + p[8 + k] over k = 0 .. 7 exceeds n. u: unsigned bytes, p[k]: signed bytes.
V3_IN Y near(Y u, Y n, const Mem& m) {
  const int32_t* p = m.pt;
  auto of = [&](int k) __attribute__((always_inline)) { return add(wide(mul(u, bd(p + k))), bd(p + 8 + k)); };
  return over(most(most(most(of(0), of(1)), most(of(2), of(3))), most(most(of(4), of(5)), most(of(6), of(7)))), n);
}

// Squared length of p + y in each 32-bit lane; signed bytes, added with saturation, each difference capped at 127.
V3_IN Y off(Y p, Y y) {
  const Y d = _mm256_min_epu8(_mm256_abs_epi8(_mm256_adds_epi8(p, y)), b8(127));
  return wide(mul(d, d));
}

// Scores the cells of rows r0 .. r1-1 in a band of 8 N columns that starts at column `base`, into k.W, N / 2 vectors a
// row. Each score is a 16-bit word, (score + BIAS) * 8; a 32-bit lane holds vector 2m of walk() in its low word and 2m
// + 1 in its high word. col: the column planes; h = 1: halved scores; a0: byte offset taken off k.rv; next: Ahead
// state, stepped once a row and handed back.
template <int N> static __attribute__((noinline)) void cells(Mem& k, const Par& P, int r0, int r1, const char* col,
                                                             int h, int a0, int base, Ahead& next) {
  const char *w = (const char*)k.w - a0, *bn = (const char*)(P.bon[h] - 1);
  const uint8_t(*tc)[32] = P.tc[h];
  const int16_t* at = k.at[N == 8];
  Ahead ah = next;
  Y* o = k.W;
  const int low = ((-P.iopen >> h) + BIAS) * 8;  // floor of the cell that gets the bonus, in units of W
  const Y scale = w16(8 - 256 * (16 >> h));  // bytes 8, -(16 >> h): times 8, less the offset of table entry 0
  col += 2 * base;
  for (int r = r0; r < r1; r++, o += N / 2) {
    ah.step();
    const char *a = w + (uint16_t)k.rv[r], *p = col - 2 * k.bk[r];
    // Bit 5 of the address picks, for even and odd vectors, the copy of the planes to read, to keep the 32-byte loads
    // from crossing a cache line.
    const long flip = -((uintptr_t)p >> 5 & 1) & COPY;
    const char* const of[2] = {p + flip, p + COPY - flip};
    const Y a0 = bd(a), a1 = bd(a + 4 * MAXP), a2 = bd(a + 8 * MAXP), a3 = bd(a + 12 * MAXP), z0 = bd(a + 16 * MAXP),
            z2 = bd(a + 20 * MAXP), q = bd(a + 24 * MAXP);
    // 16 cells of vector m: 63 less the index in the score table, 0 for cells beyond the table and for barred cells.
    // The row term q less the column term and the dot products of four pairs, modulo 2^16, then less OPEN with
    // saturation.
    auto left = [&](int m) __attribute__((always_inline)) {
      const char* c = of[m & 1] + 32 * m;
      auto less = [](Y x, Y u, const char* s) __attribute__((always_inline)) {
        return _mm256_sub_epi16(x, mul(u, lu(s)));
      };
      const Y x = less(less(less(_mm256_sub_epi16(q, lu(c + 2 * SB)), a0, c), a1, c + 2), a2, c + 4),
              y = _mm256_add_epi16(_mm256_add_epi16(mul(a3, lu(c + 6)), mul(z0, lu(c + SB))), mul(z2, lu(c + SB + 4)));
      return _mm256_subs_epu16(_mm256_sub_epi16(x, y), lu(c + 3 * SB));
    };
    // Packs 64 cells to bytes and transposes them towards the lane order of walk().
    auto turn = [&](int m, Y& x, Y& y) __attribute__((always_inline)) {
      const Y a = _mm256_packus_epi16(left(m), left(m + 1)), b = _mm256_packus_epi16(left(m + 2), left(m + 3)),
              l = _mm256_unpacklo_epi16(a, b), u = _mm256_unpackhi_epi16(a, b);
      x = _mm256_unpacklo_epi16(l, u);
      y = _mm256_unpackhi_epi16(l, u);
    };
    // Looks the 32 bytes of c up in the 64-entry table and widens the scores to words, times 8.
    auto put = [&](Y * o, Y c) __attribute__((always_inline)) {
      const Y t = chained<4>(tc, c), g = _mm256_cmpeq_epi8(c, zero());
      st(o, mul(_mm256_unpacklo_epi8(t, g), scale));
      st(o + 1, mul(_mm256_unpackhi_epi8(t, g), scale));
    };
    Y x, y;
    turn(0, x, y);
    if (N == 8) put(o, x), put(o + 2, y);
    else {
      Y u, v;
      turn(4, u, v);
      put(o, _mm256_permute2x128_si256(x, u, 0x20));
      put(o + 2, _mm256_permute2x128_si256(y, v, 0x20));
      put(o + 4, _mm256_permute2x128_si256(x, u, 0x31));
      put(o + 6, _mm256_permute2x128_si256(y, v, 0x31));
    }
    // The cell at column k.cd[r] is raised to at least `low` and gets the bonus P.bon for the change of shift to the
    // next row.
    int16_t* g = (int16_t*)o + at[std::min<uint32_t>(k.cd[r] - base, 8 * N)];
    *g = std::max<int>(*g, low) + *(const int16_t*)(bn + (k.bk[r] - k.bk[r + 1]));
  }
  next.a = ah.a;
  next.b = ah.b;
}

// Dynamic programme over the n rows scored by cells(). A 32-bit value holds the score from bit SH up; below it the
// trace: the number of the cell that the running block came from, shifted left by lb, plus the rows since then. k.H
// keeps, row by row, what each cell hands on along its diagonal. The best earlier cell before a column is max(L, F).
// For N = 8 the lanes lie in the order 0 2 4 6 1 3 5 7. Returns the maximum over all cells, with its trace bits.
template <int N> static __attribute__((noinline)) uint32_t walk(Mem& k, const Par& P, int n, int h, int lb) {
  enum { Q = N / 4 };

  // op: gain of going on along a diagonal, + 1 row in the trace
  const int op = (P.iopen >> h << SH) + 1, bias = BIAS << SH;
  const __m128i sh = _mm_cvtsi32_si128(lb);
  const Y top = d32(-(1 << SH)), high = d32(-65536), on = d32(op - bias),
          up = N == 8 ? _mm256_setr_epi32(4, 5, 6, 7, 1, 2, 3, 7) : _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7),
          step = d32(16 << lb);
  Y L[N], F[Q], id[2], *H = k.H;
  const Y *W = k.W, *D = k.D;
  // id: number of the current cell shifted by lb, plus 1, less the bias of its score; one for each half of the vectors.
  id[0] = add(_mm256_sll_epi32(add(N == 8 ? _mm256_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14)
                                          : _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14),
                                   d32(128)),
                               sh),
              d32(1 - bias));
  id[1] = add(id[0], d32(1 << lb));
#pragma GCC unroll 16
  for (int j = 0; j < N; j++) L[j] = F[j / 4] = k.D[j] = d32(op);
  for (int r = 0;;) {
    // At most (1 << lb) - 2 rows at a time, so that the count of rows fits its lb bits.
    for (const int end = std::min(n, r + (1 << lb) - 2); r < end; r++, D = H, H += N, W += N / 2) {
      Y x, run, t[4], G, g[Q];
#pragma GCC unroll 16
      for (int j = 0; j < N; j++) {
        if (!(j & 1)) x = ld(W + j / 2);
        Y b = most(F[j / 4], D[j]);
        if (j & 3) b = most(b, L[j]);
        const Y v = add(b, j & 1 ? both(x, high) : _mm256_slli_epi32(x, 16)), m = add(both(v, top), id[j / (N / 2)]);
        id[j / (N / 2)] = add(id[j / (N / 2)], step);
        H[j] = add(v, on);
        run = j & 3 ? most(run, m) : m;
        if (j % 4 == 3) {
          G = j > 3 ? most(G, run) : run;
          if (j < N - 1) g[j / 4] = most(G, F[j / 4 + 1]);
        } else if (j < 3) t[j + 1] = by(most(run, L[j + 1]), up);
        else L[j - 3] = most(run, L[j + 1]);
      }
      // pre: the maximum over all lower lanes, which hold the earlier parts of the band.
      const Y all = most(g[Q - 2], run);
      Y pre;
      if (N == 8) {
        const Y s = _mm256_permute2x128_si256(all, all, 1), m = most(all, s), a = _mm256_slli_si256(m, 4);
        pre = most(most(most(a, _mm256_slli_si256(m, 8)), _mm256_slli_si256(m, 12)), _mm256_blend_epi32(a, s, 0xf0));
      } else {
        const Y a = most(all, _mm256_slli_si256(all, 4)), b = most(a, _mm256_slli_si256(a, 8)),
                c = _mm256_shuffle_epi32(b, 0xff);
        pre = most(_mm256_slli_si256(b, 4), _mm256_permute2x128_si256(c, c, 8));
      }
      F[Q - 1] = most(most(all, by(F[0], up)), pre);
#pragma GCC unroll 4
      for (int q = 0; q < Q - 1; q++) F[q] = most(g[q], pre);
#pragma GCC unroll 4
      for (int j = 1; j < 4; j++) L[N - 4 + j] = t[j];
    }
    if (r == n) break;
    // The count of rows is nearly full: each diagonal goes on as a new block that starts from its own last cell.
    for (int j = 0; j < N; j++)
      k.D[j] = add(both(sub(D[j], d32(op)), top),
                   add(id[j / (N / 2)], d32(bias + op - 1 - ((N / 2 - j % (N / 2)) << (lb + 4)))));
    D = k.D;
  }
  return _mm256_extract_epi32(F[Q - 1], 7);
}
#endif
}  // namespace y

// The 256-bit form of the wide realignment under a rigid superposition. Given the blocks blk[0..nb) of A on B and the
// superposition *pose, it aligns anew in a band of diagonals round these blocks, on coordinates rounded to bytes.
// Writes the new blocks to out and returns their number (0: none); inf gets the count of core pairs and the score.
// Inputs outside the ranges that the 16-bit sums can hold are handed to slow(), the general form.
static inline int run(Work& wk, const Par& P, const Pts& A, const Pts& B, const Blk* blk, int nb, Blk* out, Info* inf,
                      const Kept* pose, Ahead& ah) {
  using namespace y;
  using y::ld;
  using y::st;
  using y::d32;
  using y::add;
  using y::sub;
  using y::four;
  using y::near;
  const Blk &bf = blk[0], &bl = blk[nb - 1], &bm = blk[nb >> 1];
  // A row is a group of four residues of A (K rows); the columns of B come in stretches of 16 (nT stretches). k0..k1,
  // t0..t1: rows and stretches within P.reach, P.reachb residues of the given blocks. (mi, mj): the middle pair of the
  // middle block, the origin of the byte coordinates.
  const int K = A.L >> 2, nT = (B.L + 15) >> 4, k0 = std::max(0, bf.a - P.reach) >> 4 << 2,
            k1 = std::min(K, (bl.a + bl.n + P.reach) >> 2), t0 = std::max(0, bf.b - P.reachb) >> 4,
            t1 = std::min(nT, ((bl.b + bl.n + P.reachb) >> 4) + 1), mi = bm.a + (bm.n >> 1), mj = bm.b + (bm.n >> 1);
  if (__builtin_expect(B.big | !P.lanes | (t1 - t0 > 128) | (std::max(A.L, B.L) > 16 * NT) | (nb > MAXP), 0))
    return slow(wk, P, A, B, blk, nb, out, inf, pose, ah);
  if (!wk.m2) wk.m2 = y::room();
  y::Mem& k = *wk.m2;
  *inf = {};
  // The columns of B stay in the workspace and are made again only when B changes (key: B.xy and B.L).
  if (wk.key2 != B.xy || wk.keyL2 != B.L) wk.small = y::fill(k, P, B), wk.key2 = B.xy, wk.keyL2 = B.L;
  if (__builtin_expect(!wk.small, 0)) return slow(wk, P, A, B, blk, nb, out, inf, pose, ah);
  Y rx[3], rz[3], to[3];
  const Y io = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  // The superposition in fixed point: rx and rz multiply the words (x, y) and (z, w) of a residue, to[] is the shift.
  // The pose stores two vectors of the rotation; the third is their cross product (c). The shift carries 128 and a
  // rounding half, so that the high word of a sum is a coordinate centred on 128.
  {
    const Y u = bq(pose->t + 1),
            c = dot(look(u, four(0x09080706, 0x05040908, 0x07060504, -1)),
                    _mm256_sign_epi16(look(u, four(0x0d0c0f0e, 0x0f0e0b0a, 0x0b0a0d0c, -1)), d32(1 - 65536))),
            n = _mm256_mulhrs_epi16(u, w16(-2 * STEP)), m = _mm256_mulhrs_epi16(c, w16(-4 * STEP)),
            x = either(look(n, four(0x07060504, 0x0d0c0b0a, -1, -1)), look(m, four(-1, -1, 0x07060302, -1))),
            z = either(look(n, four(0x80800908, 0x80800f0e, -1, -1)), look(m, four(-1, -1, 0x80800b0a, -1))),
            s = add(
                add(d32((128 << 16) + (1 << 15)),
                    dot(either(look(bq(pose), four(0x01008080, 0x03028080, 0x05048080, -1)),
                               look(_mm256_blend_epi32(bd(B.xy + mj), bd(B.zw + mj), 0x44),
                                    four(0x80800100, 0x80800302, 0x80800908, -1))),
                        d32((-2 * STEP & 0xffff) - (154 << 16)))),
                add(dot(_mm256_sub_epi16(zero(), bd(A.xy + mi)), x), dot(_mm256_sub_epi16(zero(), bd(A.zw + mi)), z)));
    auto three = [](Y a, Y* o) {
      o[0] = _mm256_shuffle_epi32(a, 0);
      o[1] = _mm256_shuffle_epi32(a, 0x55);
      o[2] = _mm256_shuffle_epi32(a, 0xaa);
    };
    three(x, rx);
    three(z, rz);
    three(s, to);
  }
  // Superposes eight residues of A. Returns x in the low and y in the high word of each lane; z gets the third
  // coordinate in its high word.
  auto turn = [&](Y xy, Y zw, Y & z) __attribute__((always_inline)) {
    auto of = [&](int p) __attribute__((always_inline)) { return add(add(to[p], dot(xy, rx[p])), dot(zw, rz[p])); };
    z = of(2);
    return _mm256_blend_epi16(_mm256_srli_epi32(of(0), 16), of(1), 0xaa);
  };
  // Index of column j in k.by, which holds B in four runs by j mod 4, LP entries apart.
  auto place = [](int j) { return (j & 3) * LP + (j >> 2); };
  int nc;
  // Sixteen aligned pairs are sampled evenly over the blocks. Those whose squared distance under the superposition is
  // below P.core2 form the core (bit mask core, count nc); without any there is no result.
  {
    Y p[2];
    unsigned core = 0;
    for (int h = 0, s = nb; h < 2; h++) {
      Y xy, zw;
      auto one = [&](auto l) __attribute__((always_inline)) {
        const Blk& b = blk[s >> 5];
        const int o = (s & 31) * b.n >> 5, i = b.a + o;
        s += 2 * nb;
        xy = l ? _mm256_blend_epi32(xy, bd(A.xy + i), 1 << l) : bd(A.xy + i);
        zw = l ? _mm256_blend_epi32(zw, bd(A.zw + i), 1 << l) : bd(A.zw + i);
        const Y y = bd(k.by + place(b.b + o));
        p[h] = l ? _mm256_blend_epi32(p[h], y, 1 << l) : y;
      };
      v3::each<8>(one);
      Y z;
      const Y x = turn(xy, zw, z),
              y = look(_mm256_packus_epi16(x, z), four(0x80090100, 0x800b0302, 0x800d0504, 0x800f0706));
      core |= signs(over(d32(P.core2), off(p[h], other(y, d32(0x808080))))) << 8 * h;
    }
    if (!(inf->core = nc = __builtin_popcount(core))) return 0;
    // Eight core points of B, picked evenly among the nc, become the anchors of near(): k.pt[0..8) holds their negated
    // bytes, k.pt[8..16) the constant term of the distance test with P.rad2.
    uint64_t lo, hi;
    memcpy(&lo, v3::PLACES.at[core & 255], 8);
    memcpy(&hi, v3::PLACES.at[core >> 8], 8);
    const unsigned __int128 all = lo | (unsigned __int128)(hi + 0x0808080808080808)
                                           << 8 * __builtin_popcount(core & 255);
    const Y i = look(_mm256_set_epi64x(all >> 64, all, all >> 64, all),
                     _mm256_srli_epi32(_mm256_mullo_epi16(add(add(io, io), d32(1)), d32(nc)), 4)),
            top = b8(-128),
            q = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(by(p[0], i)), _mm256_castsi256_ps(by(p[1], i)),
                                                     _mm256_castsi256_ps(_mm256_slli_epi32(i, 28))));
#ifdef S128_SSE2
    q::anchors(k.anchor, q.lo, P.rad2);
    q::anchors(k.anchor + 8, q.hi, P.rad2);
#else
    st(k.pt, _mm256_sub_epi8(zero(), q));
    st(k.pt + 8, _mm256_srai_epi32(add(add(wide(mul(top, q)), wide(mul(_mm256_sub_epi8(top, q), q))), d32(P.rad2)), 1));
#endif
  }
  // M: 128 bits, one for each stretch of B from t0 on, set if the stretch is taken. First those under the given blocks;
  // k.lo, k.hi: the rows of block u, counted from k0 (no row twice); k.x: its first stretch.
  uint64_t M[2] = {};
  for (int u = 0, was = 0; u < nb; u++) {
    const int a = blk[u].a, d = blk[u].b - a, h = std::min({(a + blk[u].n + 2) >> 2, K, (B.L - d) >> 2}),
              lo = std::max({(a + 1) >> 2, (3 - d) >> 2, was}), hi = std::max(h, lo), x = ((4 * lo + d) >> 4) - t0,
              y = h > lo ? std::min((4 * hi + d + 15 - 16 * t0) >> 4, t1 - t0) : x;
    M[0] |= _bzhi_u64(-1, y) - _bzhi_u64(-1, x);
    M[1] |= _bzhi_u64(-1, std::max(y - 64, 0)) - _bzhi_u64(-1, std::max(x - 64, 0));
    k.lo[u] = lo - k0;
    k.hi[u] = hi - k0;
    k.x[u] = x;
    was = u % 16 == 15 ? hi : h;
  }
  // Then the stretches whose middle lies near an anchor.
  for (int t = 0; t < t1 - t0; t += 8)
    M[t >> 6] |= (uint64_t)_bzhi_u32(signs(near(lu(k.tm + t0 + t), lu(k.tn + t0 + t), k)), t1 - t0 - t) << (t & 63);
  if (!(M[0] | M[1])) return 0;
  const int first = M[0] ? _tzcnt_u64(M[0]) : 64 + _tzcnt_u64(M[1]),
            end = M[1] ? 128 - _lzcnt_u64(M[1]) : 64 - _lzcnt_u64(M[0]);
  // With at most P.holes stretches missing between the first and the last one, all between are taken (whole = -1: the
  // taken columns are contiguous in B).
  const long whole = -long(end - first - __builtin_popcountll(M[0]) - __builtin_popcountll(M[1]) <= P.holes);
  if (M[1]) M[1] |= _bzhi_u64(M[0] ? -1 : -M[1] | M[1], end - 64) & whole;
  M[0] |= _bzhi_u64(-M[0] | M[0], end) & whole;
  const int n0 = __builtin_popcountll(M[0]), nt = n0 + __builtin_popcountll(M[1]);
  if (__builtin_expect(nt > 64 && !whole, 0)) return slow(wk, P, A, B, blk, nb, out, inf, pose, ah);
  // For each row of a given block: its diagonal b - a in B (jr; -32768 for rows outside all blocks), the same diagonal
  // counted among the taken columns (jc), and the columns aligned to its first and last residue (p0, p3).
  const Y none = w16(-32768);
  int16_t* const jr = k.jr + 16;
  for (int t = 0; t < k1 - k0; t += 16) st(jr + t, none);
  for (int u = 0; u < nb; u++) {
    const int d = blk[u].b - blk[u].a, x = k.x[u], to = k.hi[u];
    const int32_t *p0 = k.by + place(d) + k0, *p3 = k.by + place(d + 3) + k0;
    const Y v = w16(d), c = w16(d - 16 * (t0 + x - __builtin_popcountll(_bzhi_u64(M[0], x)) -
                                          __builtin_popcountll(_bzhi_u64(M[1], std::max(x - 64, 0)))));
    for (int t = k.lo[u]; t < to; t += 8)
      su(jr + t, v), su(k.jc + t, c), su(k.p0 + t, lu(p0 + t)), su(k.p3 + t, lu(p3 + t));
    su(jr + to, none);
  }
  // na: rows taken; nr: rows kept for the dynamic programme; rf, rl: first and last kept row of a given block; n: given
  // rows in the low word, minus the kept given rows in the high word.
  int nr = 0, na = 0, n = 0, rf = MAXR, rl = 0;
  unsigned was = 0;
  Y far = zero();  // largest sum of squares of a taken row
  {
    const Y mix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), lo2 = four(0x01000100, 0x05040504, 0x09080908, 0x0d0c0d0c),
            hi2 = add(lo2, b8(2)),
            up = _mm256_setr_epi32(0x01008080, 0x03028080, 0x05048080, 0x07068080, 0x09088080, 0x0b0a8080, 0x0d0c8080,
                                   0x0f0e8080),
            mid = b8(-128), one = b8(1);
    Y t4 = _mm256_slli_epi32(add(io, d32(k0)), 2);
    // Eight rows (32 residues of A) a turn: superpose, round to bytes, lay out for cells(), choose the rows.
    for (int t = 0; t < k1 - k0; t += 8, t4 = add(t4, d32(32))) {
      if (__builtin_expect(na + 32 > MAXR, 0) && !(t & 8)) return NO_ROOM("far.h");
      const int32_t *xy = A.xy + 4 * (k0 + t), *zw = A.zw + 4 * (k0 + t);
      Y x[4], z[4];
#pragma GCC unroll 4
      for (int q = 0; q < 4; q++) x[q] = turn(lu(xy + 8 * q), lu(zw + 8 * q), z[q]), z[q] = _mm256_srai_epi32(z[q], 16);
      const __m256 a = _mm256_castsi256_ps(_mm256_packus_epi16(x[0], x[1])),
                   b = _mm256_castsi256_ps(_mm256_packus_epi16(x[2], x[3]));
      auto set = [&](Y x) __attribute__((always_inline)) { return by(_mm256_max_epu8(x, one), mix); };
      const Y E = set(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88))),
              F = set(_mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xdd))),
              Z = set(_mm256_packus_epi16(_mm256_packs_epi32(z[0], z[1]), _mm256_packs_epi32(z[2], z[3]))),
              e = other(E, mid), f = other(F, mid), g = other(Z, mid),
              s = add(add(norm(e), norm(f)), norm(g));
      // k.w[0..3]: x y of the four residues of a row, the word repeated in its lane; k.w[4], k.w[5]: their z, two
      // residues a word; k.w[6]: the complement of half the sum of the squares of the four (taken about 128).
#ifdef S128_SSE2
      q::rows(k.row[t], e.lo, f.lo, g.lo, s.lo);
      q::rows(k.row[t + 4], e.hi, f.hi, g.hi, s.hi);
#else
      st(k.w[0] + t, look(E, lo2));
      st(k.w[1] + t, look(E, hi2));
      st(k.w[2] + t, look(F, lo2));
      st(k.w[3] + t, look(F, hi2));
      st(k.w[4] + t, look(Z, lo2));
      st(k.w[5] + t, look(Z, hi2));
      st(k.w[6] + t, look(other(_mm256_srli_epi32(s, 1), d32(-1)), lo2));
#endif
      auto third = [](Y z, int b) __attribute__((always_inline)) {
        return look(
            z, four(0x80008080 + (b << 16), 0x80048080 + (b << 16), 0x80088080 + (b << 16), 0x800c8080 + (b << 16)));
      };
      // rv: first residue of the row in the low word, its given partner in B in the high word (negative: not given).
      // any: the row is given or its second residue lies near an anchor. fit: it goes on along the diagonal of the row
      // before and its end residues lie close to their partners (P.sure2).
      const Y v1 = either(_mm256_srli_epi32(E, 16), third(Z, 1)), j = look(bq(jr + t), up),
              rv = add(add(j, t4), _mm256_slli_epi32(t4, 16)), given = over(rv, d32(-1)),
              fit = both(both(_mm256_cmpeq_epi32(j, look(bq(jr + t - 1), up)),
                              over(d32(16 * t1 - 3), _mm256_srli_epi32(rv, 16))),
                         over(d32(P.sure2), add(off(ld(k.p0 + t), _mm256_blend_epi16(e, third(g, 0), 0xaa)),
                                                off(ld(k.p3 + t), either(_mm256_srli_epi32(f, 16), third(g, 3)))))),
              any = both(either(near(v1, _mm256_srli_epi32(norm(other(v1, d32(0x808080))), 1), k), given),
                         over(d32(0xfffe), s));
      // A row that fits and follows a taken row is not kept: it is added back to that row when blocks are made.
      const unsigned in = _bzhi_u32(signs(any), std::min(k1 - k0 - t, 8)), keep = in & ~(signs(fit) & (2 * in | was)),
                     has = signs(given), g2 = _pext_u32(has, keep);
      const Y i = bytes8(v3::PLACES.at[keep]),
              bk = sub(d32(-4 * na), _mm256_slli_epi32(bytes8(v3::PLACES.at[_pext_u32(keep, in)]), 2)), r = by(rv, i);
      far = most(far, both(s, any));
      // By kept row: bk = -4 times its number among the taken rows; cd = its given diagonal among the taken columns and
      // taken rows, 30000 if it has none.
      su(k.bk + nr, bk);
      su(k.rv + nr, r);
      su(k.cd + nr, pick(add(by(add(t4, _mm256_cvtepi16_epi32(_mm_load_si128((const __m128i*)(k.jc + t)))), i), bk),
                         d32(30000), _mm256_srai_epi32(r, 31)));
      const int no = (int)(g2 - 1) >> 31 & 2 * MAXR;
      rf = std::min<int>(rf, nr + _tzcnt_u32(g2) + no);
      rl = std::max<int>(rl, nr + 31 - _lzcnt_u32(g2) - no);
      nr += __builtin_popcount(keep);
      na += __builtin_popcount(in);
      was = in >> 7;
      n += __builtin_popcount(has) - (__builtin_popcount(g2) << 16);
    }
  }
  // A row beyond FARR could overflow the 16-bit sums.
  if (__builtin_expect(signs(over(far, d32(+FARR))), 0)) return slow(wk, P, A, B, blk, nb, out, inf, pose, ah);
  const int gone = na - nr;
  int lost = (n >> 16) + (n & 0xffff) - gone;  // given rows that were not taken
  su(k.cd + nr, d32(30000));
  k.bk[nr] = -4 * na;
  k.bk[nr + 1] = -4 * na - 4;
  if ((n & 0xffff) < 3 || rf == MAXR) return inf->core = 0;
  // dl, dh: the least and the greatest given diagonal (hi collects the least of the negated values).
  Y lo = d32(30000), hi = lo;
  for (int r = rf; r <= rl; r += 8) {
    const Y c = lu(k.cd + r);
    lo = least(lo, c);
    hi = least(hi, _mm256_sign_epi32(c, either(sub(c, d32(30000)), d32(1))));
  }
  hi = least(_mm256_permute2x128_si256(lo, hi, 0x21), _mm256_blend_epi32(hi, lo, 0x0f));
  hi = least(hi, _mm256_shuffle_epi32(hi, 0x4e));
  hi = least(hi, _mm256_shuffle_epi32(hi, 0xb1));
  // df, dz: diagonals of the first and last given row. el, eh: the range of diagonals that would also reach what lies
  // before the first and behind the last given row.
  const int dl = _mm256_cvtsi256_si32(hi), dh = -_mm256_extract_epi32(hi, 4), df = k.cd[rf], dz = k.cd[rl],
            uf = rf ? df + 4 * rf - 4 : -1, uz = rl < nr - 1 ? 16 * nt - 8 - dz - 4 * (rl + gone) : -1,
            el = std::min({dl, uf < 0 ? dl : df - uf, uz < 0 ? dl : dz - 4 * (nr - 1 - rl)}),
            eh = std::max({dh, uf < 0 ? dh : df + 4 * rf, uz < 0 ? dh : dz + uz});
  // thin: a band of 64 diagonals is enough, else it has 128. base: the lowest diagonal of the band.
  const bool thin = dh - dl <= 56 && eh - el <= P.need;
  const int half = thin ? 32 : 64,
            base =
                thin ? (std::max(dh - 28, std::min((el + eh) >> 1, dl + 28)) & ~3) - 32 : ((dl + dh + 4) >> 3) * 4 - 64,
            // o0..o1: the taken rows whose band meets columns. h = 1: many rows, the scores are halved.
            o0 = std::max(0, 1 - (half >> 1) - base / 4), o1 = std::min(na, 4 * nt - base / 4), h = o1 - o0 > 125;
  if (o1 - o0 > WALK) return NO_ROOM("far.h");
  // q0..q1: the same range among the kept rows, nw of them. lb: low bits of a cell word that hold a run length.
  int q0 = std::min(o0, rf), q1 = std::max(o1 - gone, rl + 1);
  while (k.bk[q0] > -4 * o0) q0++;
  while (q1 > q0 && k.bk[q1 - 1] <= -4 * o1) q1--;
  const int nw = q1 - q0, lb = 6 - (nw > 125) - (!thin && nw > 62);
  // The given diagonals do not all fit the wide band either: handled as lost rows.
  lost += dh - dl > 120;
#ifdef S128_SSE2
  const bool taken = !thin || !whole;
  const int from = PRE + (taken ? 0 : 16 * (t0 + first));
  if (taken) {
    int i = 0;
    for (int w = 0; w < 2; w++)
      for (uint64_t m = M[w], last = m & ~(m >> 1 | (w ? 0 : M[1] << 63)); m; m &= m - 1, i++) {
        const int t = _tzcnt_u64(m), s = t0 + 64 * w + t;
        k.gl[i] = s - i;
        q::take(k, i, s, last >> t & 1);
      }
    q::bar(k, 1, PRE + 16 * i, 2 * half);
  }
  uint32_t g = thin ? q::best<8>(k, P, q0, q1, taken, from, h, 4 * k0, base, ah, lb)
                    : q::best<16>(k, P, q0, q1, taken, from, h, 4 * k0, base, ah, lb);
#else
  const char* col = k.col[0] + 2 * PRE + 32 * (t0 + first);
  // Unless the band is thin and the columns are contiguous, the taken stretches are copied side by side into col[1].
  // k.gl[i]: stretches of B left out before the i-th taken one. The last three columns before a gap are barred, and so
  // are the columns behind the last stretch.
  if (!thin || !whole) {
    char* y = k.col[1] + 2 * PRE;
    const Y bar = _mm256_setr_epi16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1);
    uint8_t* g = k.gl;
    for (int w = 0; w < 2; w++)
      for (uint64_t m = M[w], last = m & ~(m >> 1 | (w ? 0 : M[1] << 63)); m; m &= m - 1, y += 32, g++) {
        const int t = _tzcnt_u64(m), s = t0 + 64 * w + t;
        const char* c = k.col[0] + 2 * PRE + 32 * s;
        *g = s - (g - k.gl);
        for (int p = 0; p < 3; p++) twice(y + p * SB, ld(c + p * SB));
        twice(y + 3 * SB, either(ld(c + 3 * SB), both(bar, d32(-(last >> t & 1)))));
      }
    for (int i = 0; i < half; i += 8) twice(y + 3 * SB + 4 * i, d32(-1));
    col = k.col[1] + 2 * PRE;
  }
  // All cells are scored, then walk() runs the dynamic programme over the band. Its word g holds the score from bit SH
  // on and, in the SH - lb bits from bit lb on, the best last cell (0: none).
  uint32_t g;
  if (thin) cells<8>(k, P, q0, q1, col, h, 4 * k0, base, ah), g = y::walk<8>(k, P, nw, h, lb);
  else cells<16>(k, P, q0, q1, col, h, 4 * k0, base, ah), g = y::walk<16>(k, P, nw, h, lb);
#endif
  inf->score = (g >> SH << h) / (float)SCALE;
  // Traceback. on[r] = diagonal of kept row r within the band, 255 where the path leaves the row out.
  const uint32_t all = (1 << (SH - lb)) - 1;
  uint8_t* const on = k.on + 64;
  if (!(g = g >> lb & all)) return 0;
  for (int t = 0; t < nw; t += 32) su(v8::loop(on + t), d32(-1));
  do {
    // l, v: lane and vector of the cell; e: its word in k.H, with run length + 1 in the low lb bits and above them the
    // cell before the run.
    const uint32_t l = g & 15, v = (g >> 4) - 8,
#ifdef S128_SSE2
                   e = ((const uint32_t*)k.H)[thin ? (v & ~3) * 16 + (v & 3) * 4 + (l & 3) * 16 + (l >> 2)
                                                   : (v & ~7) * 16 + (v & 7) * 4 + (l & 3) * 32 + (l >> 2)],
#else
                   e = ((const uint32_t*)k.H)[thin ? (v & ~3) * 16 + (v & 3) * 8 + (l & 1) * 32 + (l & 2) * 2 + (l >> 2)
                                                   : (v & ~7) * 16 + (v & 7) * 8 + (l & 1) * 64 + (l >> 1)],
#endif
                   len = _bzhi_u32(e, lb) - 1;
    uint8_t* o = on + (v >> (3 - thin)) + 1;
    const Y d = b8((half >> 3) * l + (v & 7 >> thin));
    // 64 bytes up to the last row of the run get the diagonal, then those before the run are reset; a run is shorter
    // than 64 rows, and on has 64 spare bytes in front.
    su(o - 64, d);
    su(o - 32, d);
    su(o - len - 64, d32(-1));
    su(o - len - 32, d32(-1));
    g = e >> lb & all;
  } while (g);
  // Rows to blocks. k.c: where each row on the path begins (a in the low word, b in the high one); k.z: the last group
  // of four of the row before it; k.s, k.e: where blocks begin and end.
  Blk* o_ = lost ? k.o : out;
  int nv = 0, no = 0;
  {
#ifndef S128_SSE2
    Y T[4];
    // k.gl as four byte tables of 16, each XORed with the one before, so that chained byte lookups give entry i.
    for (int q = 0; q < 4; q++) T[q] = q ? other(bq(k.gl + 16 * q), bq(k.gl + 16 * q - 16)) : bq(k.gl);
#endif
    for (int t = 0; t < nw; t += 8) {
      // u: column of the row among the taken ones; x: four times the number of fitting rows dropped behind this row.
      const Y o = bytes8(on + t), d = add(o, d32(base)), bk = lu(k.bk + q0 + t), u = sub(d, bk),
              x = sub(sub(bk, d32(4)), lu(k.bk + q0 + t + 1));
      Y more = d32(t0 + first);  // stretches of B to add back to the column
      if (!whole) {
#ifdef S128_SSE2
        more = s128_mki(q::left_out(k, u.lo), q::left_out(k, u.hi));
#else
        Y i = either(_mm256_srli_epi32(u, 4), d32(0x80808000));
        more = look(T[0], i);
        for (int q = 1; q < 4; q++) more = other(more, look(T[q], i = _mm256_sub_epi8(i, d32(16))));
#endif
      }
      const Y ab =
          _mm256_blend_epi16(lu(k.rv + q0 + t), _mm256_slli_epi32(add(u, _mm256_slli_epi32(more, 4)), 16), 0xaa);
      const unsigned m = signs(over(d32(255), o));
      const Y i = bytes8(v3::PLACES.at[m]);
      su(k.c + nv, by(ab, i));
      // A row that stays on its given diagonal also stands for the dropped rows behind it.
      su(k.z + 1 + nv,
         by(add(ab, both(_mm256_cmpeq_epi32(d, lu(k.cd + q0 + t)), either(x, _mm256_slli_epi32(x, 16)))), i));
      nv += __builtin_popcount(m);
    }
    k.c[nv++] = 0x7fff7fff;  // sentinel that closes the last block
    // A block ends wherever the step from one row to the next is not (4, 4). Where the two rows overlap in B (cut
    // columns), the overlap is shared between the end of the one block and the start of the next.
    for (int t = 0; t < nv; t += 8) {
      const Y c = ld(k.c + t), p = ld(k.z + t), s = sub(c, p),
              cut = _mm256_srli_epi32(_mm256_subs_epu16(d32(0x40000), s), 16), half = _mm256_srli_epi32(cut, 1),
              e = sub(cut, half);
      const unsigned m = _bzhi_u32(~signs(_mm256_cmpeq_epi32(s, d32(0x40004))), std::min(nv - t, 8));
      const Y i = bytes8(v3::PLACES.at[m]);
      su(k.s + no, by(add(c, either(e, _mm256_slli_epi32(e, 16))), i));
      su(k.e + no, by(sub(add(p, d32(4)), half), i));
      no += __builtin_popcount(m);
    }
    no--;
    for (int u = 0; u < no; u++) {
      // a, b and n in one store of eight bytes: it writes two bytes past its Blk.
      const uint64_t x = (uint32_t)k.s[u] | (uint64_t)(uint16_t)(k.e[u + 1] - k.s[u]) << 32;
      memcpy(o_ + u, &x, 8);
    }
  }
  // With lost rows the blocks were built in scratch (k.o), and again() makes the result from them and the given ones.
  return lost ? again(P, A, B, blk, nb, o_, no, out) : no;
}

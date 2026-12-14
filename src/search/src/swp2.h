// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// swp2.h: the steps of swp.h (the sweep that refines an alignment against nearby anchors) on 256-bit vectors. The
// results are byte for byte those of swp.h, and all numeric constants come from there.
// A tile is W rows by W diagonals. Anchors are handled two at a time, so each row or column takes a 16-bit word, one
// byte per anchor. Distance codes count from the farthest: the code a of a row counts down, the code b of a column
// counts up from HALF (HALF - LIFT means too far away).
// The index into the table of agreements is the least of a + b, 2 HALF - a - b and 15. Rows and columns store their
// parts of both sums separately (struct Two), so that an anchor too near along the chain (masks cut from z.near) gives
// an index over HALF or, if near on both sides, below zero.
// Even and odd diagonals are kept apart: in separate vectors of a tile, and half a table apart by id (spot()). The low
// 16-bit word of a cell holds the way back (traceback).

// LIFT: a column that is too far away has code HALF - LIFT. TWOS: most pairs of anchors whose sums stay within a 16-bit
// word. VAST: scale of the points up to which the codes of columns stay within three 16-entry tables.
enum { LIFT = 16, TWOS = 44, VAST = 10 };

// Builds the constants and lookup tables of the 256-bit kernels (z, bump, on) from ra, fa, rb and kept, and sets
// `lanes` to whether these tables meet the assumptions of the vector code.
inline void Par::prep2() {
  auto A = [&](int u) { return ra[std::max(u, 1)] - (HALF + 2 * CODES); };
  auto F = [&](int u) { return (int)fa[std::max(u, 1)]; };
  auto B = [&](int v) { return HALF - LIFT + (v ? LIFT + 2 * CODES - 1 - rb[v] : 0); };
  lanes = fa[0] == ONE && sep < 16;
  for (int i = 0; i < 64; i++) {
    const int j = i & 15, h = i & 31;
    lanes &= !A(j);
    // Tables of up to 64 entries are cut into 16-entry byte-shuffle tables, each stored XORed with the one before it.
    // The XOR of the lookups at i, i - 16, i - 32 and so on gives entry i, as a shuffle returns 0 for a negative index.
    // z.a starts at entry 16: lanes requires A(j) = 0 for j < 16.
    for (int k = 0; k < 4; k++) {
      z.w[k][h] = F(16 * k + j) ^ (k ? F(16 * k - 16 + j) : 0);
      if (k < 3)
        z.a[k][h] = A(16 * k + 16 + j) ^ A(16 * k + j), z.b[k][h] = B(16 * k + j) ^ (k ? B(16 * k - 16 + j) : 0);
    }
    z.one[h] = ONE;
    z.mid[h] = 2 * HALF;
    z.over[h] = 0xc0;  // the bits of a table index that is over 63
    z.ones[h] = 1;
    z.high[j] = 0xff00;
    z.most[j] = 63;
    z.by[j] = 0x7f00;  // most, by, from: make the offsets into z.near, see codes()
    z.from[j] = 126 * 128;
    z.low[j] = -(~j & 1);  // all ones in the even 16-bit words
    z.cur[j] = 2 * W + 1;
    z.top[i] = 127;
    z.less[0][i] = -16;
    z.less[1][i] = -32;
    z.nil[i] = 0;
    // z.near[k]: byte masks for anchor k of a pair, read at offset (i & 1) * 256 + 126 - 2 i for relative position i. A
    // byte is set where the row or column is too near the anchor along the chain (a window set by sep).
    for (int r = 0; r < 64; r++)
      for (int k = 0; k < 2; k++)
        z.near[k][(i & 1) * 256 + 126 - 2 * i + r] = -((r & 1) == k && i - 1u - (r >> 2) * 2 <= 2u * sep);
  }
  for (int l = 0; l < NL; l++) {
    const uint8_t* t = kept[l];
    // bump[l]: the 16-entry table of agreements of level l, taken from kept[l].
    for (int j = 0; j < 16; j++) bump[l][j] = t[j <= HALF ? 2 * HALF + 1 - j : 2 * CODES + j];
#ifdef S128_MAC
    for (int8_t x : bump[l]) lanes &= x >= 0;
#endif
    // The vector code folds the table: it requires kept[l] to be symmetric about entry HALF + 1, and the entries tested
    // here to be equal.
    for (int j = 0; j < CODES; j++)
      lanes &= (j < 3 || t[HALF + 2 * CODES + 1 + j] == t[HALF + CODES + 1]) &&
               (j > HALF || t[HALF + 1 + j] == t[HALF + 1 - j]);
  }
#ifdef S128_SSE2
  typedef Quick T;
  auto col = [&](int v) { return v ? T::BASE + HALF + CODES - 1 - B(v) : T::NONE; };
  for (int i = 0; i < 64; i++) quick.row[128 + i] = (T::BASE + CODES - 1 + A(i)) | F(i) << 8;
  quick.row[255] = ONE / 16 << 8;
  for (int i = 0; i < 64 * 64 + 256; i++) quick.col[i] = col(i & 63) | col(i - 128 >> 6 & 63) << 8;
  for (int l = 0; l < NL; l++) {
    const int8_t* b = bump[l];
    const int x[6] = {b[15], b[14] - b[15], b[13] - b[14], b[12] - b[13], -b[12]};
    for (int j = 0; j < 6; j++) memset(quick.by[l][j], j < 5 ? 16 * x[j] : b[15], 16);
    for (int j = 0; j < 16; j++) lanes &= j <= HALF ? b[j] == T::BEST - T::loss(HALF - j) : b[j] >= 0 && b[j] < 16;
  }
  for (int u = HALF + 1; u <= T::NONE; u++) lanes &= T::loss(u) >= T::BEST && T::loss(u) < 256;
#endif
  // on[c]: added to the cells of a row whose current path lies on diagonal c of the tile (c = W: on none): W in the low
  // word everywhere, the high word of wstay on diagonal c. Even diagonals come first, then the odd ones.
  for (int c = 0; c <= W; c++)
    for (int d = 0; d < W; d++) on[c][(d & 1) * 8 + d / 2] = W + (c == d ? wstay & -65536 : 0);
}

namespace y {
V3_NAMES

// Codes of one pair of anchors, two bytes per row or column (one per anchor). For the 16 rows: a, c and the weight w;
// for the 32 columns: b and d. The two sums that gains() compares are a + b and c - d.
struct alignas(64) Two {
  int8_t a[32], w[32], c[32], pad[32], b[64], d[64];
};

// Scratch of one tile of W rows by W diagonals.
struct alignas(64) Tmp {
  Y D[W][2], h3[2];  // D: cells of the tile by row, even then odd diagonals
  alignas(64) int32_t rs[6][W];  // factor and term: 0-3 columns in four word orders, 4-5 rows
  uint16_t cur[W];  // by row: place of the current path, scaled to index Par::on
  Two q[TWOS];  // codes, by pair of anchors
#ifdef S128_SSE2
  int32_t late[8 * W];  // the delayed rows of quick()
#endif
};

// Resets every entry of k.was to a large negative value.
static inline void bars(Line& k) {
  for (int32_t& x : k.was) x = -(1 << 30);
}

// Rotates a 16-bit id right by one bit: even ids fall in the lower half of a table, odd ids in the upper half.
static SWP_IN unsigned spot(unsigned id) { return (uint16_t)(id >> 1 | id << 15); }

#ifndef S128_SSE2
// Picks the anchors that the current tile uses, eight at a time: an anchor passes if the largest of its four products
// with the tile's reference entries (S0 to S3) exceeds its bound k.an and its word in k.at is not negative. The words
// of those that pass are packed into k.now, followed by P.pad.
static SWP_IN void cull(Line& k, const Par& P) {
  const int32_t* t = k.t;
  const long e0 = SWP_T(S0), e1 = SWP_T(S1), e2 = SWP_T(S2), e3 = SWP_T(S3);
  long K = 0;
  const Y x0 = d32(k.ax[e0]), z0 = d32(k.az[e0]), x1 = d32(k.ax[e1]), z1 = d32(k.az[e1]), x2 = d32(k.ax[e2]),
          z2 = d32(k.az[e2]), x3 = d32(k.ax[e3]), z3 = d32(k.az[e3]);
  for (long s = 0, n = k.ns; s < n; s += 8) {
    const Y x = v3::held(ld(k.ax + s)), z = v3::held(ld(k.ac + s)), at = v3::held(ld(k.at + W + s)),
            d = most(most(add(dot(x, x0), dot(z, z0)), add(dot(x, x1), dot(z, z1))),
                     most(add(dot(x, x2), dot(z, z2)), add(dot(x, x3), dot(z, z3))));
    const unsigned m = signs(but(over(d, ld(k.an + s)), at));
    su(k.now + K, packed(at, m));
    K += __builtin_popcount(m);
  }
  su(k.now + K, d32(P.pad));
  k.nq = (K + 1) >> 1;  // pairs of anchors, rounded up
}
#endif

// Turns the sums of anchor weights (16-bit words; n0: the W rows, n1 and n2: the 2 W columns) into a factor ka / (n +
// kb) and an additive term for each row and column, stored in w.rs in the word orders that gains() multiplies with.
// Rows and columns that are out of range get the term P.bar. Also sets w.cur.
static SWP_IN void shares(const Line& k, Tmp& w, const Par& P, Y n0, Y n1, Y n2) {
  const int32_t* t = k.t;
  const __m256 ka = _mm256_set1_ps(P.ka), kb = _mm256_set1_ps(P.kb);
  // ka / (n + kb), rounded, for 16 unsigned words.
  auto per = [&](Y n) __attribute__((always_inline)) {
    auto f = [&](Y x) __attribute__((always_inline)) {
      return _mm256_cvtps_epi32(_mm256_div_ps(ka, _mm256_add_ps(_mm256_cvtepi32_ps(x), kb)));
    };
    return _mm256_packs_epi32(f(_mm256_unpacklo_epi16(n, zero())), f(_mm256_unpackhi_epi16(n, zero())));
  };
  const Y io = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), g = d32(P.g), bar = d32(P.bar),
          wout = d32(P.wout);
  // x >= n, unsigned
  auto upto = [](Y x, Y n) __attribute__((always_inline)) { return _mm256_cmpeq_epi16(_mm256_max_epu16(x, n), x); };
  // Subtracts wout where position i is at or beyond k.span[h].
  auto out = [&](Y x, Y i, int h) __attribute__((always_inline)) {
    return _mm256_sub_epi16(x, both(upto(i, d32(k.span[h])), wout));
  };
  const Y r1 = _mm256_add_epi16(per(n0), d32(k.gq)),
          s1 = pick(
              out(_mm256_add_epi16(_mm256_mulhrs_epi16(n0, g), d32(P.base)), _mm256_add_epi16(io, d32(SWP_T(X2))), 0),
              bar, _mm256_cmpgt_epi16(d32(SWP_T(BAR2)), io));
  // Rows: (factor, term) in rs[4], (term, factor) in rs[5]; the unpacks leave them in the order of row_at().
  st(w.rs[4], _mm256_unpacklo_epi16(r1, s1));
  st(w.rs[4] + 8, _mm256_unpackhi_epi16(r1, s1));
  st(w.rs[5], _mm256_unpacklo_epi16(s1, r1));
  st(w.rs[5] + 8, _mm256_unpackhi_epi16(s1, r1));
  for (int h = 0; h < 2; h++) {
    const Y n = h ? n2 : n1, c = _mm256_add_epi16(io, w16(W * h)),
            off = upto(_mm256_add_epi16(c, d32(SWP_T(C2))), d32(k.LB)), r = but(per(n), off),
            s = pick(out(_mm256_mulhrs_epi16(n, g), _mm256_add_epi16(c, d32(SWP_T(C3))), 1), bar, off);
    // Columns, even and odd apart: (factor, term) in rs[0] and rs[1], (term, factor) in rs[2] and rs[3].
    st(w.rs[0] + 8 * h, _mm256_blend_epi16(r, _mm256_slli_epi32(s, 16), 0xaa));
    st(w.rs[1] + 8 * h, _mm256_blend_epi16(_mm256_srli_epi32(r, 16), s, 0xaa));
    st(w.rs[2] + 8 * h, _mm256_blend_epi16(s, _mm256_slli_epi32(r, 16), 0xaa));
    st(w.rs[3] + 8 * h, _mm256_blend_epi16(_mm256_srli_epi32(s, 16), r, 0xaa));
  }
  st(w.cur, _mm256_slli_epi16(
                _mm256_min_epu16(_mm256_sub_epi16(lu(k.dia + 32 + SWP_T(ROW)), d32(SWP_T(CUR))), ld(P.z.cur)), 5));
}

// Index in rs[4] and rs[5] of row r.
static SWP_IN int row_at(int r) { return (r & 3) + (r & 4) * 2 + (r & 8) / 2; }

// The six vectors for the distance terms of 16 points to an anchor: two of coordinate words and a constant, for points
// 0-3 and 8-11 in p[0..2], for points 4-7 and 12-15 in p[3..5], so that a pack of the sums gives the points in order.
struct Six {
  Y p[6];

  SWP_IN void put(int i, Y a, Y b) {
    p[i] = _mm256_permute2x128_si256(a, b, 0x20);
    p[i + 3] = _mm256_permute2x128_si256(a, b, 0x31);
  }

  // The W rows of the tile, from k.xy and k.zw at X; a row whose bit in LIVE is clear loads as zero. The high word of
  // zw, shifted by k.by, becomes the constant, and k.one takes its place.
  SWP_IN Six(const Line& k, const Par& P) {
    const int32_t* t = k.t;
    const long x = SWP_T(X);
    const Y live = d32(SWP_T(LIVE)), low = ld(P.z.low), one = d32(k.one),
            m0 = _mm256_sllv_epi32(live, _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24)),
            m1 = _mm256_sllv_epi32(live, _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16));
    put(0, _mm256_maskload_epi32(k.xy + x, m0), _mm256_maskload_epi32(k.xy + x + 8, m1));
    put(1, _mm256_maskload_epi32(k.zw + x, m0), _mm256_maskload_epi32(k.zw + x + 8, m1));
    for (int h : {1, 4}) p[h + 1] = _mm256_sra_epi32(but(p[h], low), k.by), p[h] = _mm256_blend_epi16(p[h], one, 0xaa);
  }

  // Sixteen columns from j on.
  SWP_IN Six(const Cols& c, long j) {
    put(0, lu(c.bx + j), lu(c.bx + j + 8));
    put(1, lu(c.bc + j), lu(c.bc + j + 8));
    put(2, lu(c.bn + j), lu(c.bn + j + 8));
  }
};
#ifdef S128_MAC
// NEON: the points of a Six with their 16-bit words de-interleaved, so that widening multiply-accumulates by the lanes
// of an anchor replace the dot products.
struct Apart {
  int16x8_t w[2][4];
  __m128i n[2][2];

  SWP_IN Apart(const Y* p) {
    for (int h = 0; h < 2; h++) {
      auto of = [&](int i) { return h ? p[i].hi : p[i].lo; };
      for (int i = 0; i < 2; i++)
        w[h][2 * i] = vuzp1q_s16(NE_s16(of(i)), NE_s16(of(i + 3))),
                 w[h][2 * i + 1] = vuzp2q_s16(NE_s16(of(i)), NE_s16(of(i + 3))), n[h][i] = of(2 + 3 * i);
    }
  }

  // The distance terms, saturated to unsigned words, for eight points (half h); a: the four words of the anchor.
  SWP_IN uint8x16_t far(int h, int16x4_t a) const {
    const int16x8_t* x = w[h];
    return NE_u8(vqmovun_high_s32(
        vqmovun_s32(vmlal_lane_s16(
            vmlal_lane_s16(
                vmlal_lane_s16(vmlal_lane_s16(NE_s32(n[h][0]), vget_low_s16(x[0]), a, 0), vget_low_s16(x[1]), a, 1),
                vget_low_s16(x[2]), a, 2),
            vget_low_s16(x[3]), a, 3)),
        vmlal_high_lane_s16(
            vmlal_high_lane_s16(vmlal_high_lane_s16(vmlal_high_lane_s16(NE_s32(n[h][1]), x[0], a, 0), x[1], a, 1), x[2],
                                a, 2),
            x[3], a, 3)));
  }

  // High bytes of the words for the anchors at u and v, interleaved; z: bytes from the first to the second pair of an
  // anchor's words.
  SWP_IN Y two(const void* u, const void* v, long z) const {
    auto at = [&](const void* p) {
      return (int16x4_t)(int32x2_t{s128_get<int>(p), s128_get<int>((const char*)p + z)});
    };
    const int16x4_t a = at(u), b = at(v);
    return s128_mki(NE_I(vtrn2q_u8(far(0, a), far(0, b))), NE_I(vtrn2q_u8(far(1, a), far(1, b))));
  }
};

// NEON: a chained table of prep2() with the XORs undone, as one 64-entry lookup. The 16-entry tables c[0], c[1] and so
// on fill slots `from` to `to` - 1 of the four; the other slots are zero.
struct Flat {
  uint8x16x4_t t;

  SWP_IN Flat(const int8_t (*c)[32], int from, int to) {
    for (int k = 0; k < 4; k++)
      t.val[k] = k < from || k >= to ? uint8x16_t{} : NE_u8(ld(c[k - from]).lo) ^ (k ? t.val[k - 1] : uint8x16_t{});
  }

  SWP_IN Y operator()(Y i) const {
    return s128_mki(NE_I(vqtbl4q_u8(t, NE_u8(i.lo))), NE_I(vqtbl4q_u8(t, NE_u8(i.hi))));
  }
};

// b where the mask m is set, else a.
static SWP_IN Y where(Y a, Y b, Y m) { return either(but(a, m), both(b, m)); }
#endif
// Scalar fallback for a tile that the vector code cannot hold (more than TWOS pairs of anchors, k.vast, or a table
// index over 63): computes w.rs, w.cur and w.D cell by cell from the tables of Par. Sets k.nq = -1, so that gains()
// leaves w.D as it is.
__attribute__((noinline, cold)) static void plain(Line& k, Tmp& w, const Par& P) {
  const int32_t* t = k.t;
  const Cols& c = *k.c;
  const int n = (k.nq + 1) & ~1;
  alignas(32) uint16_t s[3][W];
  uint8_t N[3 * W][4] = {};  // sums of weights, in four saturating parts
  // by anchor: row code, row weight, codes of 2 W columns; never freed
  static thread_local uint8_t(*const q)[4][W] = new uint8_t[SLOTS][4][W]();
  const Six six[3] = {Six(k, P), Six(c, SWP_T(COL)), Six(c, SWP_T(COL) + W)};
  for (int u = 0; u < 2 * n; u++) {
    const uint32_t e = u < 2 * k.nq ? k.now[u] : P.pad;
    for (int i = 0; i < 3 * W; i++) {
      const int g = i >> 4, j = i & 15, h = j >> 2 & 1;
      const int32_t *p = (const int32_t*)(six[g].p + 3 * h) + (j & 3) + (j >> 3) * 4,
                    x = g ? c.cx[e >> 16] : k.ax[(e & 0xffff) / 4], z = g ? c.cz[e >> 16] : k.az[(e & 0xffff) / 4];
      auto two = [](int32_t a, int32_t b) {
        return uint32_t((int16_t)a * (int16_t)b) + uint32_t((a >> 16) * (b >> 16));
      };
      const int v = std::clamp<int32_t>(p[16] + two(p[0], x) + two(p[8], z), 0, 65535) >> 8,
                ok = P.away[g >> 1][j >> 1] >>
                         (u < 2 * k.nq ? std::min<uint16_t>((e >> 16 * !!g) - (SWP_T(ORG) >> 16 * !!g), 63) : 63) &
                     1;
      int more;
      if (g) q[u][g + 1][j] = ok ? P.rb[v & 63] : 0, more = ok && v;
      else {
        const int u1 = ok ? std::max(v, 1) & 63 : 0;
        q[u][0][j] = P.ra[u1];
        q[u][1][j] = P.fa[u1];
        more = ok ? P.fa[u1] : 0;
      }
      N[i][u & 3] = std::min(N[i][u & 3] + more, 255);
    }
  }
  for (int i = 0; i < 3 * W; i++) s[i >> 4][i & 15] = (N[i][0] + N[i][1] + N[i][2] + N[i][3]) * (i < W ? 1 : ONE);
  shares(k, w, P, ld(s[0]), ld(s[1]), ld(s[2]));
  for (int r = 0; r < W; r++)
    for (int d = 0; d < W; d++) {
      uint32_t x = P.part;
      const int j = r + d;
      const uint32_t a = w.rs[4][row_at(r)], b = w.rs[j & 1][j >> 1];
      for (int u = 0; u < 2 * n; u++) x += k.kept[std::max(q[u][0][r] - q[u][2][j], 0) & 127] * (int8_t)q[u][1][r];
      ((int32_t*)w.D[r])[(d & 1) * 8 + d / 2] =
          ((uint32_t((int16_t)x * (int16_t)(a + b)) + uint32_t((int16_t)(x >> 16) * (int16_t)((a >> 16) + (b >> 16)))) &
           -65536) +
          P.on[w.cur[r] >> 6][(d & 1) * 8 + d / 2];
    }
  k.nq = -1;
}

// AVX2 assembly for loops below; the order of the instructions affects speed only. SWP_Y binds a variable to a
// register, SWP_LOOP and SWP_END are the shared head and tail of a loop over pairs of anchors, SWP_USED the clobbered
// registers.
#if SS_AVX2
#define SWP_Y(n) register Y y##n __asm__("ymm" #n)
#define SWP_LOOP(o) "movzwl " o "(%[e]),%k[i]\n movzwl " o "+4(%[e]),%k[j]\n .p2align 5\n 1:\n"
#define SWP_END                                                            \
  "add $8,%[e]\n add $256,%[q]\n cmp %[e],%[end]\n jne 1b" : [e] "+&r"(e), \
                                                             [q] "+&r"(q), \
                                                             [i] "=&r"(i), \
                                                             [j] "=&r"(j), \
                                                             [u] "=&r"(u), \
                                                             [v] "=&r"(v)
#define SWP_USED "cc", "memory", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
#endif
#ifdef S128_SSE2
#include "swp_sse2.h"
#else
// Fills w.q with the codes of every pair of anchors in k.now for the W rows and 2 W columns of the tile, sums the
// weights by row and by column, and hands the sums to shares(). An entry of k.now holds the byte offset of the anchor
// in k.ax in its low word and its index in Cols::cx in its high word. Falls back to plain() where the vector form does
// not hold.
static SWP_IN void codes(Line& k, Tmp& w, const Par& P) {
  const int32_t* t = k.t;
  const Cols& cs = *k.c;
  const long n = k.nq;
  const auto& z = P.z;
  if (__builtin_expect(n > TWOS || k.vast, 0)) return plain(k, w, P);
  // k.m: for each word of k.now, the offset into z.near of its mask. With x = min(word - ORG, 63), the product and the
  // shift give (x & 1) * 256 + 126 - 2 x.
  {
    const Y org = d32(SWP_T(ORG)), top = ld(P.z.most), by = ld(P.z.by), from = ld(P.z.from);
    auto eight = [&](long u) __attribute__((always_inline)) {
      st(k.m + u, _mm256_srli_epi16(
                      _mm256_add_epi16(
                          _mm256_mullo_epi16(_mm256_min_epu16(_mm256_sub_epi16(ld(k.now + u), org), top), by), from),
                      7));
    };
    eight(0);
    eight(8);
    for (long u = 16; u < 2 * n; u += 8) eight(u);
  }
  const Y high = ld(z.high);
  const uint16_t* const end = (const uint16_t*)k.now + 4 * n;
  Y n0 = zero(), big = n0, s[2] = {n0, n0};
  // Mask of the rows or columns (half h) that are too near either anchor of the pair at e; k.m lies 2 * SLOTS words
  // behind k.now.
  auto near = [&](const uint16_t* e, int h) __attribute__((always_inline)) {
    e += 2 * SLOTS;
    return either(lu(z.near[0] + 32 * h + e[0]), lu(z.near[1] + 32 * h + e[2]));
  };
  static_assert(offsetof(Line, m) - offsetof(Line, now) == 4 * SLOTS && offsetof(decltype(P.z), b) == 1568,
                "as near() and the texts have them");
  if (n) {
    const Six r(k, P);
    const Y *p = r.p, less = ld(z.less[0]);
    const uint16_t* e = (const uint16_t*)k.now;
    Two* q = w.q;
// Two loops in assembly; the offsets into z are fixed in the text.
#if SS_AVX2
    long i, j, u, v;
    const Six c[2] = {Six(cs, SWP_T(COL)), Six(cs, SWP_T(COL) + W)};
    {
      SWP_Y(0) = p[0];
      SWP_Y(1) = p[1];
      SWP_Y(2) = p[2];
      SWP_Y(3) = p[3];
      SWP_Y(4) = p[4];
      SWP_Y(5) = p[5];
      SWP_Y(6) = high;
      SWP_Y(7) = n0;
      SWP_Y(8) = big;
      SWP_Y(9) = less;
      __asm__ volatile(SWP_LOOP("0")
      "vpbroadcastd (%[x],%[j],1),%%ymm10\n movzwl %c[M]+0(%[e]),%k[u]\n vpbroadcastd (%[x],%[i],1),%%ymm11\n vpmaddwd %%ymm0,%%ymm11,%%ymm12\n vpbroadcastd %c[Z](%[x],%[i],1),%%ymm13\n vpmaddwd %%ymm1,%%ymm13,%%ymm14\n "
      "vpmaddwd %%ymm4,%%ymm13,%%ymm15\n vpaddd %%ymm2,%%ymm12,%%ymm13\n vpmaddwd %%ymm3,%%ymm11,%%ymm12\n movzwl %c[M]+4(%[e]),%k[v]\n vpbroadcastd %c[Z](%[x],%[j],1),%%ymm11\n vpaddd %%ymm5,%%ymm12,%%ymm12\n "
      "vpaddd %%ymm15,%%ymm12,%%ymm15\n vpmaddwd %%ymm4,%%ymm11,%%ymm12\n vpaddd %%ymm14,%%ymm13,%%ymm14\n vpackusdw %%ymm15,%%ymm14,%%ymm13\n vpsrlw $8,%%ymm13,%%ymm14\n vpmaddwd %%ymm3,%%ymm10,%%ymm15\n "
      "vpmaddwd %%ymm0,%%ymm10,%%ymm13\n vpaddd %%ymm2,%%ymm13,%%ymm10\n vpaddd %%ymm5,%%ymm15,%%ymm13\n vmovdqu 0(%[t],%[u]),%%ymm15\n vpaddd %%ymm12,%%ymm13,%%ymm12\n vpmaddwd %%ymm1,%%ymm11,%%ymm13\n vpaddd %%ymm13,%%ymm10,%%ymm11\n "
      "vpackusdw %%ymm12,%%ymm11,%%ymm13\n vpor 512(%[t],%[v]),%%ymm15,%%ymm10\n movzwl 12(%[e]),%k[j]\n vmovdqa 1152(%[t]),%%ymm12\n vpblendvb %%ymm6,%%ymm13,%%ymm14,%%ymm11\n vpor %%ymm10,%%ymm11,%%ymm15\n vmovdqa 1056(%[t]),%%ymm14\n "
      "vmovdqa 1024(%[t]),%%ymm13\n vpor %%ymm11,%%ymm8,%%ymm8\n vpaddb %%ymm9,%%ymm15,%%ymm11\n vpshufb %%ymm11,%%ymm14,%%ymm14\n vpshufb %%ymm15,%%ymm13,%%ymm15\n vmovdqa 1184(%[t]),%%ymm13\n vpxor %%ymm14,%%ymm15,%%ymm14\n "
      "vpshufb %%ymm11,%%ymm12,%%ymm15\n vmovdqa 1088(%[t]),%%ymm12\n vpaddb %%ymm9,%%ymm11,%%ymm11\n vpshufb %%ymm11,%%ymm13,%%ymm13\n vpshufb %%ymm11,%%ymm12,%%ymm12\n vpaddb %%ymm9,%%ymm11,%%ymm11\n vpxor %%ymm13,%%ymm15,%%ymm13\n "
      "vpxor %%ymm12,%%ymm14,%%ymm15\n vmovdqa 1216(%[t]),%%ymm14\n vmovdqa 1120(%[t]),%%ymm12\n vpshufb %%ymm11,%%ymm14,%%ymm14\n vpshufb %%ymm11,%%ymm12,%%ymm11\n vpxor %%ymm14,%%ymm13,%%ymm12\n movzwl 8(%[e]),%k[i]\n "
      "vpxor %%ymm11,%%ymm15,%%ymm14\n vpaddusb %%ymm14,%%ymm7,%%ymm7\n vmovdqa 1536(%[t]),%%ymm13\n vpblendvb %%ymm10,1248(%[t]),%%ymm14,%%ymm15\n vmovdqa %%ymm15,32(%[q])\n vpsubb %%ymm10,%%ymm12,%%ymm11\n vmovdqa %%ymm11,(%[q])\n "
      "vpsubb %%ymm12,%%ymm13,%%ymm14\n vpblendvb %%ymm10,1280(%[t]),%%ymm14,%%ymm15\n vmovdqa %%ymm15,64(%[q])\n "
      SWP_END, "+x"(y7), "+x"(y8) : "x"(y0), "x"(y1), "x"(y2), "x"(y3), "x"(y4), "x"(y5), "x"(y6), "x"(y9), [end] "r"(end), [x] "r"(k.ax), [t] "r"(&z), "m"(c), [Z] "i"(sizeof k.ax), [M] "i"(sizeof k.now) : SWP_USED);
      n0 = y7;
      big = y8;
    }
    // an index over 63 is outside the tables
    if (__builtin_expect(!_mm256_testz_si256(big, ld(z.over)), 0)) return plain(k, w, P);
    e = (const uint16_t*)k.now;
    q = w.q;
    {
      SWP_Y(0) = high;
      SWP_Y(1) = s[0];
      SWP_Y(2) = s[1];
      SWP_Y(3) = ld(z.b[0]);
      SWP_Y(4) = ld(z.b[1]);
      SWP_Y(5) = ld(z.b[2]);
      SWP_Y(6) = c->p[0];
      SWP_Y(7) = c->p[1];
      SWP_Y(8) = c->p[3];
      __asm__ volatile(SWP_LOOP("2")
      "vpbroadcastd (%[x],%[i],4),%%ymm9\n vpmaddwd 288(%[p]),%%ymm9,%%ymm10\n vpbroadcastd %c[Z](%[x],%[i],4),%%ymm11\n vpmaddwd %%ymm6,%%ymm9,%%ymm12\n vpmaddwd %%ymm8,%%ymm9,%%ymm13\n vpmaddwd %%ymm7,%%ymm11,%%ymm14\n "
      "vpmaddwd 128(%[p]),%%ymm11,%%ymm15\n movzwl %c[M]+2(%[e]),%k[u]\n vpaddd 64(%[p]),%%ymm12,%%ymm12\n movzwl 10(%[e]),%k[i]\n vpaddd 160(%[p]),%%ymm13,%%ymm13\n vpaddd %%ymm15,%%ymm13,%%ymm15\n "
      "vpbroadcastd %c[Z](%[x],%[j],4),%%ymm13\n vpaddd %%ymm14,%%ymm12,%%ymm14\n vpbroadcastd (%[x],%[j],4),%%ymm12\n movzwl %c[M]+6(%[e]),%k[v]\n vpmaddwd 192(%[p]),%%ymm9,%%ymm9\n vpackusdw %%ymm15,%%ymm14,%%ymm15\n "
      "vpmaddwd 224(%[p]),%%ymm11,%%ymm14\n vpaddd 256(%[p]),%%ymm9,%%ymm9\n vpaddd 352(%[p]),%%ymm10,%%ymm10\n vpaddd %%ymm14,%%ymm9,%%ymm9\n vpmaddwd %%ymm6,%%ymm12,%%ymm14\n movzwl 14(%[e]),%k[j]\n "
      "vpmaddwd 320(%[p]),%%ymm11,%%ymm11\n vpaddd %%ymm11,%%ymm10,%%ymm11\n vpmaddwd %%ymm8,%%ymm12,%%ymm10\n vpackusdw %%ymm11,%%ymm9,%%ymm9\n vpaddd 160(%[p]),%%ymm10,%%ymm11\n vpmaddwd %%ymm7,%%ymm13,%%ymm10\n "
      "vpaddd 64(%[p]),%%ymm14,%%ymm14\n vpaddd %%ymm10,%%ymm14,%%ymm10\n vpmaddwd 128(%[p]),%%ymm13,%%ymm14\n vpaddd %%ymm14,%%ymm11,%%ymm11\n vpmaddwd 288(%[p]),%%ymm12,%%ymm14\n vpmaddwd 192(%[p]),%%ymm12,%%ymm12\n "
      "vpsrlw $8,%%ymm9,%%ymm9\n vpackusdw %%ymm11,%%ymm10,%%ymm11\n vpaddd 352(%[p]),%%ymm14,%%ymm10\n vpmaddwd 320(%[p]),%%ymm13,%%ymm14\n vpsrlw $8,%%ymm15,%%ymm15\n vpaddd 256(%[p]),%%ymm12,%%ymm12\n "
      "vpblendvb %%ymm0,%%ymm11,%%ymm15,%%ymm11\n vmovdqu 0(%[t],%[u]),%%ymm15\n vpmaddwd 224(%[p]),%%ymm13,%%ymm13\n vpaddd %%ymm14,%%ymm10,%%ymm14\n vpaddd %%ymm13,%%ymm12,%%ymm10\n vpaddb 1408(%[t]),%%ymm11,%%ymm12\n "
      "vpaddb 1344(%[t]),%%ymm11,%%ymm13\n vpackusdw %%ymm14,%%ymm10,%%ymm10\n vpblendvb %%ymm0,%%ymm10,%%ymm9,%%ymm14\n vpshufb %%ymm11,%%ymm3,%%ymm9\n vmovdqu 32(%[t],%[u]),%%ymm10\n vpor 544(%[t],%[v]),%%ymm10,%%ymm11\n "
      "vpshufb %%ymm13,%%ymm4,%%ymm10\n vpaddb 1408(%[t]),%%ymm14,%%ymm13\n vpxor %%ymm10,%%ymm9,%%ymm9\n vpaddb 1344(%[t]),%%ymm14,%%ymm10\n vpshufb %%ymm12,%%ymm5,%%ymm12\n vpxor %%ymm12,%%ymm9,%%ymm9\n "
      "vpor 512(%[t],%[v]),%%ymm15,%%ymm12\n vpblendvb %%ymm12,1280(%[t]),%%ymm9,%%ymm15\n vpshufb %%ymm10,%%ymm4,%%ymm10\n vpshufb %%ymm13,%%ymm5,%%ymm13\n vpor %%ymm12,%%ymm9,%%ymm12\n vmovdqa %%ymm12,192(%[q])\n "
      "vmovdqa %%ymm15,128(%[q])\n vpshufb %%ymm14,%%ymm3,%%ymm9\n vpxor %%ymm10,%%ymm9,%%ymm15\n vpcmpgtb %%ymm0,%%ymm12,%%ymm14\n vpxor %%ymm13,%%ymm15,%%ymm10\n vpor %%ymm11,%%ymm10,%%ymm9\n vmovdqa %%ymm9,224(%[q])\n "
      "vpblendvb %%ymm11,1280(%[t]),%%ymm10,%%ymm12\n vpcmpgtb %%ymm0,%%ymm9,%%ymm15\n vmovdqa %%ymm12,160(%[q])\n vpsubb %%ymm14,%%ymm1,%%ymm1\n vpsubb %%ymm15,%%ymm2,%%ymm2\n "
      SWP_END, "+x"(y1), "+x"(y2) : "x"(y0), "x"(y3), "x"(y4), "x"(y5), "x"(y6), "x"(y7), "x"(y8), [end] "r"(end), [x] "r"(cs.cx), [t] "r"(&z), [p] "r"(c), [Z] "i"(sizeof cs.cx), [M] "i"(sizeof k.now) : "ymm9", SWP_USED);
      s[0] = y1;
      s[1] = y2;
    }
#elif defined S128_MAC
    // NEON forms of the same two loops.
    const Apart pts(p);
    const Flat F(z.w, 0, 4), A(z.a, 1, 4);
    for (; e != end; e += 4, q++) {
      const Y u = pts.two((const char*)k.ax + e[0], (const char*)k.ax + e[2], sizeof k.ax), no = near(e, 0),
              i = either(u, no), f = F(i), a = A(i);
      big = either(big, u);
      n0 = _mm256_adds_epu8(n0, f);
      st(q->a, _mm256_sub_epi8(a, no));
      st(q->w, where(f, b8(ONE), no));
      st(q->c, where(_mm256_sub_epi8(b8(2 * HALF), a), b8(127), no));
    }
    if (__builtin_expect(!_mm256_testz_si256(big, ld(z.over)), 0)) return plain(k, w, P);
    for (int h = 0; h < 2; h++) {
      const Six v(cs, SWP_T(COL) + W * h);
      e = (const uint16_t*)k.now;
      q = (Two*)(w.q->b + 32 * h);
      const Apart pts(v.p);
      const Flat B(z.b, 0, 3);
      for (; e != end; e += 4, q++) {
        const Y no = near(e + 1, h), b = B(pts.two(cs.cx + e[1], cs.cx + e[3], sizeof cs.cx)), d = either(b, no);
        s[h] = _mm256_sub_epi8(s[h], _mm256_cmpgt_epi8(d, high));
        st(q->a, where(b, b8(127), no));
        st(q->c, d);
      }
    }
#endif
  }
  // Bytes to words: the two anchors of a pair are added. If a byte of n0 may have saturated, the weights are summed
  // again from w.q in two accumulators, leaving out the entries marked as too near (c = 127).
  const Y ones = ld(z.ones), full = _mm256_cmpeq_epi8(n0, b8(-1));
  n0 = _mm256_maddubs_epi16(n0, ones);
  if (__builtin_expect(!_mm256_testz_si256(full, full), 0)) {
    Y f[2] = {zero(), zero()};
    for (long i = 0; i < n; i++)
      f[i & 1] = _mm256_adds_epu8(f[i & 1], but(ld(w.q[i].w), _mm256_cmpeq_epi8(ld(w.q[i].c), ld(z.top))));
    n0 = _mm256_add_epi16(_mm256_maddubs_epi16(f[0], ones), _mm256_maddubs_epi16(f[1], ones));
  }
  // counts of columns are scaled by ONE
  shares(k, w, P, n0, _mm256_maddubs_epi16(s[0], ld(z.one)), _mm256_maddubs_epi16(s[1], ld(z.one)));
}

// Computes the cells w.D from the codes in w.q, eight rows at a time. Vector c<e> holds these rows on diagonal e (low
// half) and e + 8 (high half), one 16-bit sum each: over all anchors, the agreement bump[min(a + b, c - d, 15)] (0 for
// a negative index) times the weight. The sums are then transposed to rows and combined with the factors and terms of
// shares().
static SWP_IN void gains(Line& k, Tmp& w, const Par& P) {
  const long n = k.nq;
  if (n < 0) return;  // plain() has filled w.D
  const Y bump = bq(P.bump[k.lev]), top = b8(15);
  const char* q0 = (const char*)w.q->b;
  const uint16_t* cur = w.cur;
  const int32_t* rs = w.rs[0];
  Y* D = w.D[0];
  for (; D != w.D[W]; D += W, q0 += 16, cur += 8, rs += 4) {
    Y c0 = zero(), c1 = c0, c2 = c0, c3 = c0, c4 = c0, c5 = c0, c6 = c0, c7 = c0;
    const char *q = q0, *end = q + n * sizeof(Two);
// In assembly, with all eight sums in registers.
#if SS_AVX2
    if (n) {
      Y a, f, c, x, y, z;
#define SWP_H(d, t)                                                                                         \
  "vpaddb 2*" #d "(%[q]),%[a],%[" t "]\n vpsubb 64+2*" #d "(%[q]),%[c],%[z]\n vpminsb %[top],%[" t "],%[" t \
  "]\n vpminsb %[z],%[" t "],%[" t "]\n vpshufb %[" t "],%[bump],%[" t "]\n"
#define SWP_E(d, t) "vpmaddubsw %[f],%[" t "],%[" t "]\n vpaddw %[" t "],%[c" #d "],%[c" #d "]\n"
      asm(".p2align 5\n 1: vbroadcasti128 -128(%[q]),%[a]\n vbroadcasti128 -64(%[q]),%[c]\n vbroadcasti128 -96(%[q]),%[f]\n" SWP_H(
              0, "x") SWP_H(1, "y") SWP_E(0, "x") SWP_H(2, "x") SWP_E(1, "y") SWP_H(3, "y") SWP_E(2, "x") SWP_H(4, "x")
              SWP_E(3, "y") SWP_H(5, "y") SWP_E(4, "x") SWP_H(6, "x") SWP_E(5, "y") SWP_H(7, "y") SWP_E(6, "x")
                  SWP_E(7, "y") "add $256,%[q]\n cmp %[q],%[end]\n jne 1b"
          : [c0] "+x"(c0), [c1] "+x"(c1), [c2] "+x"(c2), [c3] "+x"(c3), [c4] "+x"(c4), [c5] "+x"(c5), [c6] "+x"(c6),
            [c7] "+x"(c7), [q] "+r"(q), [a] "=&x"(a), [f] "=&x"(f), [c] "=&x"(c), [x] "=&x"(x), [y] "=&x"(y),
            [z] "=&x"(z)
          : [end] "r"(end), [top] "x"(top), [bump] "x"(bump), "m"(w.q)
          : "cc");
#undef SWP_H
#undef SWP_E
    }
#elif defined S128_MAC  // NEON: a 128-bit half at a time, widening byte products
    auto half = [&](int h, __m128i* o) __attribute__((always_inline)) {
      int16x8_t s[8][2] = {};
      for (const char* x = q; x != end; x += sizeof(Two)) {
        const int8x16_t a = NE_s8(bq(x - 128).lo), f = NE_s8(bq(x - 96).lo), c = NE_s8(bq(x - 64).lo);
        v3::each<8>([&](auto e) __attribute__((always_inline)) {
          const int8x16_t t = vqtbl1q_s8(
              NE_s8(bump.lo), NE_u8(vminq_s8(vminq_s8(vaddq_s8(a, NE_s8(bq(x + 2 * e + h).lo)), NE_s8(top.lo)),
                                             vsubq_s8(c, NE_s8(bq(x + 64 + 2 * e + h).lo)))));
          s[e][0] = vmlal_s8(s[e][0], vget_low_s8(t), vget_low_s8(f));
          s[e][1] = vmlal_high_s8(s[e][1], t, f);
        });
      }
      for (int e = 0; e < 8; e++) o[e] = NE_I(vpaddq_s16(s[e][0], s[e][1]));
    };
    {
      __m128i lo[8], hi[8];
      half(0, lo);
      half(16, hi);
      Y* const c[8] = {&c0, &c1, &c2, &c3, &c4, &c5, &c6, &c7};
      for (int e = 0; e < 8; e++) *c[e] = s128_mki(lo[e], hi[e]);
    }
#endif
    const Y part = w16(P.part >> 16), hi = d32(-65536);
    // Row r of the eight: x holds its 16 sums, diagonals 2 m and 2 m + 1 in element m. A cell is the upper 16 bits of
    // sum * (row factor + column factor) + part * (row term + column term), plus the entry of Par::on. Even diagonals
    // go to D[2 r], odd ones to D[2 r + 1].
    auto row = [&](int r, Y x) __attribute__((always_inline)) {
      const char* on = (const char*)P.on - 32 + cur[r];
      const int j = row_at(r);
      D[2 * r] = add(both(dot(_mm256_blend_epi16(x, part, 0xaa),
                              _mm256_add_epi16(d32(rs[4 * W + j]), lu(rs + (r & 1) * W + r / 2))),
                          hi),
                     ld(on));
      D[2 * r + 1] = add(both(dot(_mm256_blend_epi16(x, part, 0x55),
                                  _mm256_add_epi16(d32(rs[5 * W + j]), lu(rs + (3 - (r & 1)) * W + (r + 1) / 2))),
                              hi),
                         ld(on + 32));
    };
    // Transposes four rows out of sums that are interleaved by diagonal.
    auto four = [&](int r, Y p, Y q, Y u, Y v) __attribute__((always_inline)) {
      const Y a = _mm256_unpacklo_epi32(p, q), b = _mm256_unpackhi_epi32(p, q), c = _mm256_unpacklo_epi32(u, v),
              d = _mm256_unpackhi_epi32(u, v);
      row(r, _mm256_unpacklo_epi64(a, c));
      row(r + 1, _mm256_unpackhi_epi64(a, c));
      row(r + 2, _mm256_unpacklo_epi64(b, d));
      row(r + 3, _mm256_unpackhi_epi64(b, d));
    };
    four(0, _mm256_unpacklo_epi16(c0, c1), _mm256_unpacklo_epi16(c2, c3), _mm256_unpacklo_epi16(c4, c5),
         _mm256_unpacklo_epi16(c6, c7));
    four(4, _mm256_unpackhi_epi16(c0, c1), _mm256_unpackhi_epi16(c2, c3), _mm256_unpackhi_epi16(c4, c5),
         _mm256_unpackhi_epi16(c6, c7));
    asm("" : "+r"(D));
  }
}
#endif

// Dynamic programming over the tile k.t (not the walk through third chains): W diagonals, the even ones in the vectors
// named 0 and the odd ones in those named 1, over the steps (rows) STEP to END, four rows a turn. A 32-bit lane holds a
// score in its high word and a cell number (16 x step + diagonal) or a way back in its low word, so a maximum carries
// its cell along. Fills k.B, k.row and k.col, keeps the state for the next tile, and returns the best score so far
// (high word) with its cell (low word).
static SWP_IN unsigned walk(Line& k, Tmp& w, const Par& P) {
  const int32_t* t = k.t;
  // sg: shift of this tile's columns against the tile before. s: the shift at which its open blocks are taken over (16,
  // which moves them out of the band, if the rows do not follow on). g: the place in k.left of the band's first row.
  const long step = SWP_T(STEP), rows = SWP_T(END) - step, sg = SWP_T(SHIFT),
             s = SWP_T(KEEP) ? std::clamp(sg, -16l, 16l) : 16, g = std::min(sg, 16l) + W;
  // ev, od: the numbers of the even and odd diagonals by lane; hi: mask of the score word; no, by: the shift as a limit
  // on lanes and as a correction to ways back.
  const Y ev = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), od = _mm256_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15),
          hi = d32(-65536), open = d32(P.wopen), no = d32(~sg), by = d32(sg & 0xffff);
  int32_t *const was = k.was + 8, *le = k.left[0] + W, *lo = k.left[1] + W;
  const int32_t *he = was + (s & 1) * W + (s >> 1), *ho = was + (~s & 1) * W + (s + 1 >> 1);
  // Eight of the best scores that the tile before left in k.left, from place i on, every second one (even and odd
  // places lie 3 W apart).
  auto got = [&](long i) __attribute__((always_inline)) { return lu(le + (i & 1) * 3 * W + k.lp + (i >> 1)); };
  // State by diagonal. C: running sum of the gains, with the cell number. N: the best value from which a block may be
  // open here (best score before it, less C there and the cost of opening). Z: the way back that belongs to N. G: the
  // best score of a path that ends at or before this row and column.
  Y N0 = lu(he), N1 = lu(ho), Z0 = _mm256_add_epi16(lu(he + 2 * W), by), Z1 = _mm256_add_epi16(lu(ho + 2 * W), by),
    C0 = add(ev, d32(SWP_T(CELL))), C1 = add(od, d32(SWP_T(CELL))), G0 = both(got(g), over(add(ev, d32(16)), no)),
    G1 = both(got(g + 1), over(add(od, d32(16)), no));
  {
    // The scores before the band start this tile's own record in k.left; lanes that lie before the kept ones are zero.
    const Y L0 = both(got(sg), over(ev, no)), L1 = both(got(sg + 1), over(od, no));
    st(le, L0);
    st(lo, L1);
  }
  w.h3[0] = sub(G0, add(C0, open));
  w.h3[1] = sub(G1, add(C1, open));
  // Row and column words of the next W steps, by which back() and finish() turn a cell number into residues.
  for (int h = 0; h < W; h += 8)
    su(k.row + step + h, add(ld(P.io + h), d32(SWP_T(ROW)))),
        su(k.col + step + h, _mm256_add_epi16(ld(P.cell + h), d32(SWP_T(DIA))));
  uint32_t* b = k.B + 8 * step;
  const int32_t* first = P.first + step;
  const Y* D = w.D[0];
  le += 8;
  k.lp = rows >> 1;
// The loop of the #else branch, four rows a turn, with its state in fixed registers. The instruction order affects
// speed only; the results are those of the C++ form.
#if SS_AVX2
  if (rows) {
    SWP_Y(0) = C0;
    SWP_Y(1) = C1;
    SWP_Y(2) = N0;
    SWP_Y(3) = N1;
    SWP_Y(4) = Z0;
    SWP_Y(5) = Z1;
    SWP_Y(6) = G0;
    SWP_Y(7) = G1;
    SWP_Y(9) = open;
    __asm__ volatile(
        "vpcmpeqd %%ymm8,%%ymm8,%%ymm8\n vpslld $16,%%ymm8,%%ymm8\n .p2align 5\n 1:\n"
        "vpaddd 0(%[D],%[b],2),%%ymm0,%%ymm0\n vmovdqu 256(%[ho]),%%ymm10\n vpbroadcastd 0(%[first],%[le],2),%%ymm11\n vmovdqu 256(%[he]),%%ymm12\n vpblendw $170,%%ymm11,%%ymm12,%%ymm13\n vpcmpgtd %%ymm2,%%ymm12,%%ymm14\n "
        "vmovdqu 384(%[he]),%%ymm15\n vpblendvb %%ymm14,%%ymm13,%%ymm4,%%ymm4\n vpmaxsd %%ymm12,%%ymm2,%%ymm2\n vpand %%ymm8,%%ymm2,%%ymm14\n vpcmpgtd %%ymm3,%%ymm10,%%ymm13\n vpmaxsd %%ymm10,%%ymm3,%%ymm3\n "
        "vpaddd %%ymm0,%%ymm14,%%ymm12\n vpand %%ymm8,%%ymm3,%%ymm14\n vpaddd 32(%[D],%[b],2),%%ymm1,%%ymm1\n vmovdqa %%ymm4,0(%[b])\n vpaddd %%ymm1,%%ymm14,%%ymm14\n vpblendw $170,%%ymm11,%%ymm10,%%ymm11\n "
        "vpmaxsd %%ymm14,%%ymm12,%%ymm10\n vpblendvb %%ymm13,%%ymm11,%%ymm5,%%ymm5\n vpshufd $144,%%ymm10,%%ymm14\n vmovdqa %%ymm5,131072(%[b])\n vpmaxsd %%ymm14,%%ymm10,%%ymm13\n vmovd %%xmm6,0(%[le])\n vpshufd $64,%%ymm13,%%ymm11\n "
        "vpmaxsd %%ymm11,%%ymm13,%%ymm10\n vperm2i128 $8,%%ymm10,%%ymm10,%%ymm14\n vpshufd $255,%%ymm14,%%ymm13\n vpmaxsd %%ymm13,%%ymm10,%%ymm11\n vmovdqu 384(%[ho]),%%ymm10\n vperm2i128 $129,%%ymm6,%%ymm6,%%ymm13\n "
        "vpalignr $4,%%ymm6,%%ymm13,%%ymm13\n vpblendd $128,%%ymm7,%%ymm13,%%ymm13\n vpmaxsd %%ymm12,%%ymm7,%%ymm12\n vpalignr $12,%%ymm14,%%ymm11,%%ymm14\n vpmaxsd %%ymm14,%%ymm12,%%ymm6\n vpaddd %%ymm9,%%ymm1,%%ymm14\n "
        "vpmaxsd %%ymm11,%%ymm13,%%ymm7\n vpbroadcastd 4(%[first],%[le],2),%%ymm12\n vpblendw $170,%%ymm12,%%ymm15,%%ymm13\n vpcmpgtd %%ymm2,%%ymm15,%%ymm11\n vpblendvb %%ymm11,%%ymm13,%%ymm4,%%ymm4\n vpmaxsd %%ymm15,%%ymm2,%%ymm2\n "
        "vpaddd %%ymm9,%%ymm0,%%ymm11\n vmovdqa %%ymm4,32(%[b])\n vpand %%ymm8,%%ymm2,%%ymm13\n vpaddd 96(%[D],%[b],2),%%ymm1,%%ymm1\n vpcmpgtd %%ymm3,%%ymm10,%%ymm15\n vpsubd %%ymm14,%%ymm7,%%ymm14\n vpmaxsd %%ymm10,%%ymm3,%%ymm3\n "
        "vpaddd 64(%[D],%[b],2),%%ymm0,%%ymm0\n vpblendw $170,%%ymm12,%%ymm10,%%ymm10\n vpand %%ymm8,%%ymm3,%%ymm12\n vpaddd %%ymm1,%%ymm12,%%ymm12\n vpaddd %%ymm0,%%ymm13,%%ymm13\n vpmaxsd %%ymm12,%%ymm13,%%ymm12\n "
        "vpblendvb %%ymm15,%%ymm10,%%ymm5,%%ymm5\n vpsubd %%ymm11,%%ymm6,%%ymm10\n vmovdqa %%ymm14,320(%[was])\n vmovdqu 512(%[he]),%%ymm15\n vpmaxsd %%ymm13,%%ymm7,%%ymm11\n vpaddd %%ymm9,%%ymm0,%%ymm14\n vpshufd $144,%%ymm12,%%ymm13\n "
        "vpaddd 128(%[D],%[b],2),%%ymm0,%%ymm0\n vpmaxsd %%ymm13,%%ymm12,%%ymm13\n vmovd %%xmm6,192(%[le])\n vmovdqa %%ymm10,256(%[was])\n vpshufd $64,%%ymm13,%%ymm12\n vpmaxsd %%ymm12,%%ymm13,%%ymm10\n "
        "vperm2i128 $8,%%ymm10,%%ymm10,%%ymm13\n vpshufd $255,%%ymm13,%%ymm12\n vpmaxsd %%ymm12,%%ymm10,%%ymm10\n vperm2i128 $129,%%ymm6,%%ymm6,%%ymm12\n vpalignr $4,%%ymm6,%%ymm12,%%ymm12\n vpalignr $12,%%ymm13,%%ymm10,%%ymm13\n "
        "vpmaxsd %%ymm13,%%ymm11,%%ymm6\n vpsubd %%ymm14,%%ymm6,%%ymm13\n vmovdqa %%ymm5,131104(%[b])\n vpbroadcastd 8(%[first],%[le],2),%%ymm11\n vpblendd $128,%%ymm7,%%ymm12,%%ymm14\n vpmaxsd %%ymm10,%%ymm14,%%ymm7\n "
        "vpcmpgtd %%ymm2,%%ymm15,%%ymm12\n vpmaxsd %%ymm15,%%ymm2,%%ymm2\n vpand %%ymm8,%%ymm2,%%ymm14\n vpblendw $170,%%ymm11,%%ymm15,%%ymm10\n vpaddd %%ymm9,%%ymm1,%%ymm15\n vpblendvb %%ymm12,%%ymm10,%%ymm4,%%ymm4\n "
        "vmovdqu 512(%[ho]),%%ymm12\n vpcmpgtd %%ymm3,%%ymm12,%%ymm10\n vpmaxsd %%ymm12,%%ymm3,%%ymm3\n vpaddd 160(%[D],%[b],2),%%ymm1,%%ymm1\n vmovdqa %%ymm13,384(%[was])\n vpand %%ymm8,%%ymm3,%%ymm13\n vpaddd %%ymm0,%%ymm14,%%ymm14\n "
        "vpaddd %%ymm1,%%ymm13,%%ymm13\n vpblendw $170,%%ymm11,%%ymm12,%%ymm12\n vpmaxsd %%ymm13,%%ymm14,%%ymm11\n vpblendvb %%ymm10,%%ymm12,%%ymm5,%%ymm5\n vpshufd $144,%%ymm11,%%ymm13\n vpmaxsd %%ymm13,%%ymm11,%%ymm10\n "
        "vpshufd $64,%%ymm10,%%ymm12\n vpmaxsd %%ymm12,%%ymm10,%%ymm11\n vperm2i128 $8,%%ymm11,%%ymm11,%%ymm13\n vmovdqa %%ymm5,131136(%[b])\n vpshufd $255,%%ymm13,%%ymm10\n vpaddd %%ymm9,%%ymm0,%%ymm12\n vpmaxsd %%ymm10,%%ymm11,%%ymm10\n "
        "vpalignr $12,%%ymm13,%%ymm10,%%ymm11\n vpmaxsd %%ymm14,%%ymm7,%%ymm13\n vperm2i128 $129,%%ymm6,%%ymm6,%%ymm14\n vpalignr $4,%%ymm6,%%ymm14,%%ymm14\n vmovd %%xmm6,4(%[le])\n vpblendd $128,%%ymm7,%%ymm14,%%ymm14\n "
        "vpmaxsd %%ymm11,%%ymm13,%%ymm6\n vmovdqu (%[h3]),%%ymm11\n vpaddd 192(%[D],%[b],2),%%ymm0,%%ymm0\n vpaddd %%ymm9,%%ymm1,%%ymm13\n vpsubd %%ymm15,%%ymm7,%%ymm15\n vpmaxsd %%ymm10,%%ymm14,%%ymm7\n vpcmpgtd %%ymm2,%%ymm11,%%ymm10\n "
        "vpsubd %%ymm12,%%ymm6,%%ymm14\n vpsubd %%ymm13,%%ymm7,%%ymm12\n vpbroadcastd 12(%[first],%[le],2),%%ymm13\n vmovdqa %%ymm12,576(%[was])\n vmovdqa %%ymm14,512(%[was])\n vpaddd 224(%[D],%[b],2),%%ymm1,%%ymm1\n "
        "vpblendw $170,%%ymm13,%%ymm11,%%ymm12\n vmovdqu 32(%[h3]),%%ymm14\n vmovdqa %%ymm4,64(%[b])\n vpblendvb %%ymm10,%%ymm12,%%ymm4,%%ymm4\n vpcmpgtd %%ymm3,%%ymm14,%%ymm10\n vpmaxsd %%ymm11,%%ymm2,%%ymm2\n "
        "vpmaxsd %%ymm14,%%ymm3,%%ymm3\n vpand %%ymm8,%%ymm3,%%ymm12\n vperm2i128 $129,%%ymm6,%%ymm6,%%ymm11\n vmovd %%xmm6,196(%[le])\n vpblendw $170,%%ymm13,%%ymm14,%%ymm14\n vpaddd %%ymm1,%%ymm12,%%ymm13\n vpand %%ymm8,%%ymm2,%%ymm12\n "
        "vpblendvb %%ymm10,%%ymm14,%%ymm5,%%ymm5\n vpaddd %%ymm0,%%ymm12,%%ymm14\n vpaddd %%ymm9,%%ymm1,%%ymm10\n vpmaxsd %%ymm13,%%ymm14,%%ymm12\n vpalignr $4,%%ymm6,%%ymm11,%%ymm13\n vpshufd $144,%%ymm12,%%ymm11\n "
        "vpmaxsd %%ymm11,%%ymm12,%%ymm11\n vpshufd $64,%%ymm11,%%ymm12\n vpblendd $128,%%ymm7,%%ymm13,%%ymm13\n vmovdqa %%ymm5,131168(%[b])\n vpmaxsd %%ymm12,%%ymm11,%%ymm11\n vmovdqa %%ymm15,448(%[was])\n "
        "vperm2i128 $8,%%ymm11,%%ymm11,%%ymm12\n vpmaxsd %%ymm14,%%ymm7,%%ymm15\n vpshufd $255,%%ymm12,%%ymm14\n vpmaxsd %%ymm14,%%ymm11,%%ymm11\n vpmaxsd %%ymm11,%%ymm13,%%ymm7\n vpsubd %%ymm10,%%ymm7,%%ymm14\n "
        "vpaddd %%ymm9,%%ymm0,%%ymm13\n vpalignr $12,%%ymm12,%%ymm11,%%ymm10\n vpmaxsd %%ymm10,%%ymm15,%%ymm6\n vmovdqa %%ymm4,96(%[b])\n vmovdqa %%ymm14,32(%[h3])\n vpsubd %%ymm13,%%ymm6,%%ymm12\n vmovdqa %%ymm12,(%[h3])\n "
        "sub $-128,%[b]\n add $8,%[le]\n mov %[was],%[he]\n lea 64(%[was]),%[ho]\n cmp %[b],%[end]\n jne 1b"
        : [b] "+&r"(b), [le] "+&r"(le), [he] "+&r"(he), [ho] "+&r"(ho), "+x"(y0), "+x"(y1), "+x"(y2), "+x"(y3),
          "+x"(y4), "+x"(y5), "+x"(y6), "+x"(y7)
        : "x"(y9), [D] "r"((long)D - 2 * (long)b), [first] "r"((long)first - 2 * (long)le), [was] "r"(was),
          [h3] "r"(w.h3), [end] "r"(b + 8 * rows)
        : "ymm8", SWP_USED);
    C0 = y0;
    C1 = y1;
    N0 = y2;
    N1 = y3;
    Z0 = y4;
    Z1 = y5;
    G0 = y6;
    G1 = y7;
  }
#else
  // One row, number j of its turn. pe, po: the values G - C - open that were stored four rows earlier, so that a block
  // has at least four rows; qe, qo: where those of this row go.
  auto row = [&](int j, const void* pe, const void* po, void* qe, void* qo) __attribute__((always_inline)) {
    const Y h0 = lu(pe), h1 = lu(po), f = d32(first[j]);
    C0 = add(C0, D[2 * j]);
    C1 = add(C1, D[2 * j + 1]);
    // Where a later opening beats N, the way back becomes its low word (the cell before, relative) under the step word
    // of first[j].
    Z0 = pick(Z0, _mm256_blend_epi16(h0, f, 0xaa), over(h0, N0));
    Z1 = pick(Z1, _mm256_blend_epi16(h1, f, 0xaa), over(h1, N1));
    N0 = most(N0, h0);
    N1 = most(N1, h1);
    // k.B holds the ways back of odd diagonals half a table (32768 entries) behind those of even ones, see spot().
    st(b + 8 * j, Z0);
    st(b + 8 * j + 32768, Z1);
    // m0 and its odd twin: the score of a block that ends in this cell. m then becomes the running maximum over the
    // lanes, that is over this and all lower diagonals of the row.
    const Y m0 = add(C0, both(N0, hi));
    Y m = most(m0, add(C1, both(N1, hi)));
    m = most(m, _mm256_shuffle_epi32(m, 0x90));
    m = most(m, _mm256_shuffle_epi32(m, 0x40));
    const Y y = _mm256_permute2x128_si256(m, m, 0x08);
    m = most(m, _mm256_shuffle_epi32(y, 0xff));
    // The score at the lowest diagonal goes to k.left. A row on, a diagonal lies one column further, so G of a cell
    // takes that of the next higher diagonal, its own cell and the lower diagonals of the row.
    _mm_storeu_si32(le + (j & 1) * 3 * W + j / 2, _mm256_castsi256_si128(G0));
    const Y up = _mm256_blend_epi32(_mm256_alignr_epi8(_mm256_permute2x128_si256(G0, G0, 0x81), G0, 4), G1, 0x80);
    G0 = most(most(G1, m0), _mm256_alignr_epi8(m, y, 12));
    G1 = most(up, m);
    st(qe, sub(G0, add(C0, open)));
    st(qo, sub(G1, add(C1, open)));
  };
#ifdef S128_SSE2
  if (Y all[8] = {C0, C1, N0, N1, Z0, Z1, G0, G1}; quick(w, P, all, rows, b, first, le, he, ho)) {
    C0 = all[0], C1 = all[1], N0 = all[2], N1 = all[3], Z0 = all[4], Z1 = all[5], G0 = all[6], G1 = all[7];
    for (int j = 0; j < 6; j++) st(was + (4 + j) * W, ld(w.late + j * W));
    le += rows >> 1;
  } else
#endif
  for (const Y* end = D + 2 * rows; D != end; D += 8, b += 32, first += 4, le += 2, he = was, ho = was + W) {
    row(0, he + 4 * W, ho + 4 * W, was + 4 * W, was + 5 * W);
    row(1, he + 6 * W, ho + 6 * W, was + 6 * W, was + 7 * W);
    row(2, he + 8 * W, ho + 8 * W, was + 8 * W, was + 9 * W);
    row(3, w.h3, w.h3 + 1, w.h3, w.h3 + 1);
  }
#endif
  const unsigned best = _mm256_extract_epi32(G1, 7);
  if (t == k.last) return best;
  // Keeps scores within their word: what the best has over TOP is taken from all running values, none of the kept
  // scores falling under zero.
  if (__builtin_expect(best > (unsigned)TOP << 16, 0)) {
    const Y less = d32((best & 0xffff0000) - (TOP << 16));
    C0 = sub(C0, less);
    C1 = sub(C1, less);
    G0 = most(sub(G0, less), zero());
    G1 = most(sub(G1, less), zero());
    for (int i = 0; i < 4; i++) {
      int32_t* p = k.left[i & 1] + W + (i & 2) * 4;
      st(p, most(sub(ld(p), less), zero()));
    }
  }
  // What the next tile takes over: the last row of G behind the record in k.left; in k.was N, Z and the three delayed
  // rows, made free of this tile's running sums, the ways back of the delayed rows moved by the next tile's shift.
  const Y top = _mm256_permutevar8x32_epi32(G1, d32(7)), NO = d32(P.no), by2 = d32(t[SWP_T(NEXT) + SHIFT * 16]),
          c0 = both(C0, hi), c1 = both(C1, hi), e0 = add(c0, by2), e1 = add(c1, by2);
  su(le, G0);
  su(le + 3 * W, G1);
  su(le + 8, top);
  su(le + 3 * W + 8, top);
  st(was, most(add(N0, c0), NO));
  st(was + W, most(add(N1, c1), NO));
  st(was + 2 * W, Z0);
  st(was + 3 * W, Z1);
  for (int j = 4; j < 10; j += 2)
    st(was + j * W, add(ld(was + j * W), e0)), st(was + (j + 1) * W, add(ld(was + (j + 1) * W), e1));
  return best;
}

#undef SWP_Y
#undef SWP_LOOP
#undef SWP_END
#undef SWP_USED

// The cell in which the preceding block ended, from the entry v of k.B at cell id: the low word of v counts from the
// diagonal of id at the step (times 16) in the high word.
static SWP_IN unsigned before(unsigned v, unsigned id) { return (v + id % W + (v >> 16)) & 0xffff; }

// Moves on to the next tile and renews 16 anchors (fours of rows) from place HI of k.at on, from the last three blocks
// of the best path: a four inside such a block gets the column on its diagonal, one behind the start of a block and in
// none is no anchor any more (high word all ones).
static SWP_IN void back(Line& k, const Par& P, unsigned best) {
  const int32_t* t = k.t;
  k.t += SWP_T(NEXT);
  unsigned id[3], v[3];  // end cells and k.B entries of the last three blocks of the path
  id[0] = best & 0xffff;
  v[0] = k.B[spot(id[0])];
  id[1] = before(v[0], id[0]);
  v[1] = k.B[spot(id[1])];
  id[2] = before(v[1], id[1]);
  v[2] = k.B[spot(id[2])];
  int32_t* to = k.at + SWP_T(HI);
  const Y r0 = add(ld(P.mid), d32(SWP_T(HI4))), r1 = add(r0, d32(32)), b0 = add(ld(P.io4), d32(SWP_T(AT))),
          b1 = add(b0, d32(8 * 0x40004));
  Y a0 = lu(to), a1 = lu(to + 8);
  for (int u = 2; u >= 0; u--) {
    const unsigned long e = id[u] >> 4;
    // lo: the row before the block, up: its last row; c: its column word. Earlier blocks go first, so later ones
    // overrule them.
    const Y lo = d32(k.row[e] - (int)e + (int)(v[u] >> 20) - MINB), up = d32(k.row[e]),
            c = d32((id[u] << 16) + k.col[e]), f0 = over(r0, lo), f1 = over(r1, lo);
    a0 = pick(either(a0, f0), add(b0, c), both(f0, over(up, r0)));
    a1 = pick(either(a1, f1), add(b1, c), both(f1, over(up, r1)));
  }
  su(to, _mm256_blend_epi16(b0, a0, 0xaa));
  su(to + 8, _mm256_blend_epi16(b1, a1, 0xaa));
}

// Follows the way back from cell id to cell 0 and writes the blocks from `last` downwards, joining two that touch on
// one diagonal; copies them to o and returns their number. A path of a single block under 2 MINB pairs gives 0.
__attribute__((noinline)) static int finish(Blk* last, const Line& k, unsigned id, Blk* o) {
  Blk* p = last;
  int m = 0;
  *p = Blk{0, 0, 0};
  for (unsigned v; id; id = before(v, id), m++) {
    v = k.B[spot(id)];
    const unsigned e = id >> 4, n = e - (v >> 20) + MINB;
    // a, b: the residues behind the end of the block in A and B; n: its length.
    const int r = k.row[e] + 1, a = r + k.r0, b = (int16_t)((k.col[e] >> 16) + id) - OFF + r;
    if (__builtin_expect(p->a == a && p->b == b, 0))
      *p = Blk{(uint16_t)(a - n), (uint16_t)(b - n), (uint16_t)(p->n + n)};
    else *--p = Blk{(uint16_t)(a - n), (uint16_t)(b - n), (uint16_t)n};
  }
  if (m == 1 && p->n < 2 * MINB) return 0;
  v8::spill(o, p, (last - p) * sizeof(Blk));
  return last - p;
}

// Scratch of begin(). By block: on = its word of k.dia in both halves; d = its diagonal and the negative of it, each +
// 8192; from = pairs (first row of its range, negative of the row behind the range). By stretch (rows swept without a
// break): p, q = where it may end and begin, low word the row, high word the slack. copy: blocks read near the end of a
// page.
struct alignas(64) Plan {
  int32_t on[MOST], d[MOST], p[MOST], q[MOST];
  int16_t from[2 * MOST];
  char copy[64];
};

// Fixed-point helpers for points kept as words (x, y) and (z, w) at a scale of p bits, with the numbers of swp.h; `two`
// picks the constants of the rows (centres()) instead of those of the columns.
struct Fix {
  int s;
  Y half, one;
  __m128i sh, by;

  SWP_IN Fix(int p, int bias, bool two)
      : s(std::max(p, 2)),
        half(d32(bias / 2 + (1 << (s - 2)))),
        one(d32(1 << (s + (two ? 14 : 16)))),
        sh(_mm_cvtsi32_si128(s - 1)),
        by(_mm_cvtsi32_si128(18 - (two ? s : p))) {}

  // u = (x, y), v = z in the low word: puts half the bias less the squared length, rounded and shifted, in the high
  // word beside z.
  SWP_IN Y norm(Y u, Y v) const {
    return either(v, _mm256_slli_epi32(_mm256_sra_epi32(sub(half, add(dot(u, u), dot(v, v))), sh), 16));
  }

  SWP_IN Y zc(Y v) const { return _mm256_blend_epi16(v, one, 0xaa); }  // z with the constant `one` in the high word

  // the high word of v, shifted right by `by` less 16 bits
  SWP_IN Y n(Y v) const { return _mm256_sra_epi32(both(v, d32(-65536)), by); }
};

// Fills the arrays of columns for the residues lo to hi of chain B (length L), rounded out to sixteens. k remembers
// chain and range, so only what is missing on either side is made.
static SWP_IN void columns(Cols& k, const Par& P, const Pts& B, int L, int lo, int hi) {
  lo = std::max(lo, 0) & ~15;
  hi = (std::min(hi, L) + 15) & ~15;
  if (k.key != B.xy || k.L != L) k.key = B.xy, k.L = L, k.lo = k.hi = lo;
#pragma GCC unroll 1
  for (int side = 0; side < 2; side++) {
    const long a = side ? k.hi : lo, b = side ? hi : k.lo;
    if (a >= b) continue;
    (side ? k.hi : k.lo) = side ? hi : lo;
    const Fix f(B.sh, P.reach, false);
    const int32_t *x = B.xy, *z = B.zw;
    // The saturating sum of four points in a row from p on (x: the first), over 16, rounded.
    auto four = [](const int32_t* p, Y x) __attribute__((always_inline)) {
      return _mm256_mulhrs_epi16(
          _mm256_adds_epi16(_mm256_adds_epi16(x, lu(p + 1)), _mm256_adds_epi16(lu(p + 2), lu(p + 3))), w16(0x800));
    };
    for (long j = a; j < b; j += 8) {
      const Y xy = lu(x + j), zw = lu(z + j), u = four(x + j, xy);
      // bx, bc, bn: the residue itself, (x, y), z with a constant, and its norm term; cx, cz: the centre of the four
      // residues from j on.
      st(k.bx + OFF + j, xy);
      st(k.bc + OFF + j, f.zc(zw));
      st(k.bn + OFF + j, f.n(zw));
      st(k.cx + OFF + j, u);
      st(k.cz + OFF + j, f.norm(u, both(four(z + j, zw), d32(0xffff))));
    }
    // Just outside the range of whole fours the centre of the nearest whole four stands in.
    for (int32_t* p : {k.cx + OFF, k.cz + OFF}) {
      if (!a) p[-1] = p[0];
      if (b >= L) p[L - 3] = p[L - 4];
    }
  }
}

// The same for chain A (length L): the centres of n fours of rows that do not overlap, from row r on, into k.ax, k.az,
// k.ac, k.an; also clears k.dia for these rows. Eight fours a turn.
static SWP_IN void centres(Line& k, const Par& P, const Pts& A, int L, long r, long n) {
  const long last = ((L + 31) & ~15) - 16;
  const Fix f(A.sh, BIAS, true);
  const int32_t *xy = A.xy, *zw = A.zw;
  const Y flip = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), far = d32(P.far);
  for (long s = 0; s < n; s += 8, r += 32) {
    const long r2 = std::min(r + 16, last);  // no read behind the padded end of the chain
    auto four = [&](const int32_t* p) __attribute__((always_inline)) {
      const Y a = lu(p + r), b = lu(p + r + 8), c = lu(p + r2), d = lu(p + r2 + 8),
              e = _mm256_adds_epi16(_mm256_unpacklo_epi32(a, b), _mm256_unpackhi_epi32(a, b)),
              g = _mm256_adds_epi16(_mm256_unpacklo_epi32(c, d), _mm256_unpackhi_epi32(c, d));
      return _mm256_permutevar8x32_epi32(
          _mm256_mulhrs_epi16(_mm256_adds_epi16(_mm256_unpacklo_epi64(e, g), _mm256_unpackhi_epi64(e, g)), w16(0x800)),
          flip);
    };
    const Y u = four(xy), v = f.norm(u, both(four(zw), d32(0xffff)));
    st(k.dia + 32 + 4 * s, zero());
    st(k.dia + 48 + 4 * s, zero());
    st(k.ax + s, u);
    st(k.az + s, v);
    st(k.ac + s, f.zc(v));
    st(k.an + s, sub(far, f.n(v)));
  }
}

// Prepares the sweep of one job: cuts the alignment j.blk into stretches and these into tiles of up to W rows on W
// diagonals, fills the fields of every tile (k.tile), the arrays of rows and columns, the diagonals of the present path
// (k.dia) and the first anchors (k.at). False if there are no blocks, or if the line has too many blocks or steps or
// too long a chain for the tables; the latter is noted.
__attribute__((noinline)) static bool begin(Line& k, Cols& c, Plan& w, const Par& P, const Job& j) {
  const Blk* blk = j.blk;
  const long nb = j.nb;
  if (nb - 1ul > 999 || std::max(j.LA, j.LB) > STEPS - 32) return nb && NO_ROOM("swp.h");
  const Blk f = blk[0], z = blk[nb - 1];
  // Rows x0 to end are swept: the alignment and P.eend rows beyond it on either side. r0: the first row rounded down to
  // a four; ns: the number of fours.
  const int x0 = std::max(0, f.a - P.eend), end = std::min(j.LA, z.a + z.n + P.eend), r0 = x0 & ~3,
            ns = (end - r0 + 3) >> 2;
  auto lo16 = [](Y a) __attribute__((always_inline)) { return both(a, d32(0xffff)); };
  auto hi16 = [](Y a) __attribute__((always_inline)) { return _mm256_srli_epi32(a, 16); };
  auto pair = [](Y a, Y b) __attribute__((always_inline)) {
    return _mm256_blend_epi16(a, _mm256_slli_epi32(b, 16), 0xaa);
  };
  auto from = [](Y i, Y a) __attribute__((always_inline)) { return _mm256_permutevar8x32_epi32(a, i); };
  // twice: byte shuffle that copies the low word of each lane into both words.
  const Y io = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), turn = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6),
          twice = _mm256_setr_epi32(0x01000100, 0x05040504, 0x09080908, 0x0d0c0d0c, 0x01000100, 0x05040504, 0x09080908,
                                    0x0d0c0d0c);
  long g = 0;
  w.from[15] = x0;
  w.q[0] = x0 | std::max(0, f.a - x0 - P.least) << 16;
  {
    const Y shut = d32(end | std::max(0, end - z.a - z.n - P.least) << 16),
            ix = _mm256_setr_epi32(0x03020100, 0x09080706, 0x05040504, 0x0b0a0b0a, 0x03020100, 0x09080706, 0x05040504,
                                   0x0b0a0b0a),
            ext = d32(P.ext2);
    // Eight blocks at a time, each with the block behind it. Of a gap the rows `use` are swept, half behind the block
    // and half before the next. Where the gap in A is over P.ext2 or the two gaps differ by more than P.room (far), the
    // stretch ends; g counts the stretches.
    for (long u = 0; u < nb; u += 8) {
      const char* s = (const char*)(blk + u);
      // 52 bytes are read, which may go past the last block: they must not reach into the next page, so such blocks are
      // copied first.
      if (__builtin_expect(((uintptr_t)s & 4095) > 4096 - 52, 0))
        s = (const char*)memcpy(w.copy, s, sizeof(Blk) * std::min(nb - u, 9l));
      const Y v = two(s + 12, s + 36), s0 = look(two(s, s + 24), ix), s1 = look(v, ix),
              ab = _mm256_unpacklo_epi64(s0, s1), ee = _mm256_add_epi16(ab, _mm256_unpackhi_epi64(s0, s1)),
              nx = _mm256_blend_epi32(_mm256_shuffle_epi32(ab, 0x39), v, 0x88), gap = _mm256_sub_epi16(nx, ee),
              e = lo16(ee), d = sub(hi16(ab), lo16(ab)), ga = lo16(gap), gb = hi16(gap),
              use = least(least(ga, ext), add(gb, d32(P.slack))), h = _mm256_srli_epi32(use, 1), h1 = sub(use, h),
              to = sub(lo16(nx), h1), left = d32(nb - 1 - u), last = _mm256_cmpeq_epi32(io, left),
              far = either(over(ga, ext), over(_mm256_abs_epi32(sub(gb, ga)), d32(P.room))),
              next = pick(pick(add(e, _mm256_srli_epi32(ga, 1)), to, far), d32(0x7fff), last);
      const unsigned m = signs(but(either(far, last), over(io, left)));
      st(w.from + 2 * u + 16, pair(sub(zero(), next), next));
      st(w.on + u, look(add(add(d, d), d32(P.bias1)), twice));
      st(w.d + u, _mm256_add_epi16(pair(d, sub(zero(), d)), w16(8192)));
      su(w.p + g, packed(pick(pair(add(e, h), _mm256_srli_epi32(h, 1)), shut, last), m));
      su(w.q + g + 1, packed(pair(to, _mm256_srli_epi32(h1, 1)), m));
      g += __builtin_popcount(m);
    }
  }
  k.xy = j.A.xy;
  k.zw = j.A.zw;
  k.one = 1 << (16 + std::max(j.A.sh, 2));
  k.by = _mm_cvtsi32_si128(18 - j.A.sh);
  k.c = &c;
  k.r0 = r0;
  k.ns = ns;
  k.LB = j.LB * 0x10001;
  k.span[0] = (z.a + z.n - f.a) * 0x10001;
  k.span[1] = (z.b + z.n - f.b) * 0x10001;
  columns(c, P, j.B, j.LB, f.b - P.eend - 2 * W, z.b + z.n + P.eend + 2 * W);
  centres(k, P, j.A, j.LA, r0, ns);
  {
    // k.dia: for every row on the present path the word of its diagonal, zero elsewhere. Vectors may write past a
    // block; the zeros behind it and the next block put that right. m counts the aligned pairs.
    uint16_t* dia = k.dia + 32 - r0;
    int m = 0;
    for (long u = 0; u < nb; u++) {
      long a = blk[u].a;
      const long n = blk[u].n, e = a + n;
      const Y on = d32(w.on[u]);
      m += n;
      su(dia + a, on);
      su(dia + std::max(a, e - W), on);
      if (__builtin_expect(n > 2 * W, 0))
        for (a += W; a < e - W; a += W) su(dia + a, on);
      su(dia + e, zero());
    }
    // Score and number of pairs pick the level, and with it the tables of the job.
    const long lev = level(P, j.score, m);
    k.kept = P.kept[lev];
    k.gq = P.gq[lev];
    k.lev = lev;
    k.vast = j.B.sh > VAST || !P.lanes;  // scale of B or the tables are beyond what the vector form holds
  }
  int32_t* t = k.tile[0];
  int step = 1;
  Y was = d32(0xffff), cw = was, done = zero();
  const Y first = d32(r0), one = d32(1);
  // Eight stretches at a time. A stretch is shortened within its slack, at its end and then at its start, to whole
  // tiles of W rows; where the slack does not allow it, it keeps its ends and starts up to 3 rows earlier, so that its
  // length is a multiple of four.
  for (long s = 0;; s += 8) {
    const Y p = lu(w.p + s), q = lu(w.q + s), r = both(sub(p, q), d32(W - 1)), m = least(hi16(p), r), n = sub(r, m),
            stay = over(n, hi16(q)), pd = both(both(sub(zero(), r), d32(3)), stay),
            x1 = add(lo16(q), pick(n, sub(zero(), pd), stay)), stop = sub(lo16(p), but(m, stay)),
            // pad: low word the rows added at the start, high word the rows that the stretch before has covered
            // already.
            back = from(turn, stop), pad = pair(pd, most(sub(_mm256_blend_epi32(back, done, 1), x1), zero())),
            in = over(d32(g - s), io), len = sub(stop, x1),
            v = both(add(len, _mm256_slli_epi32(_mm256_srli_epi32(add(len, d32(W - 1)), 4), 16)), in);
    // Running sums over the lanes: rows in the low word, tiles in the high word; `all` holds both totals.
    Y a = add(v, _mm256_slli_si256(v, 4));
    a = add(a, _mm256_slli_si256(a, 8));
    {
      const Y b = _mm256_shuffle_epi32(a, 0xff);
      a = add(a, _mm256_permute2x128_si256(b, b, 0x08));
    }
    const unsigned all = _mm256_extract_epi32(a, 7);
    a = sub(a, v);
    done = back;
    const Y off = pick(d32(0xffff), hi16(a), in), xo = sub(x1, _mm256_slli_epi32(off, 4)),
            so = add(sub(lo16(a), x1), d32(step)), mid = from(d32(4), off);
    if ((step += all & 0xffff) > STEPS - 16) return NO_ROOM("swp.h");
    long left = all >> 16;
    Y at = io;
    // Eight tiles at a time: three steps of bisection in `off` find the stretch i of tile number `at`; x and y are its
    // first row and the row behind its last.
    for (;;) {
      Y i = but(d32(4), over(mid, at));
      i = add(i, but(d32(2), over(from(add(i, d32(2)), off), at)));
      i = add(i, but(one, over(from(add(i, one), off), at)));
      const Y x = add(from(i, xo), _mm256_slli_epi32(at, 4)), y = least(add(x, d32(+W)), from(i, stop)),
              go = add(from(i, so), x), pb = both(from(i, pad), _mm256_cmpeq_epi32(from(i, off), at)), bar = hi16(pb),
              ends = pair(sub(y, one), other(add(x, lo16(pb)), d32(-1)));
      Y ud = zero();
      // The highest and the lowest diagonal among the blocks whose ranges of rows meet the tile.
      for (long u = 0; u < nb; u++)
        ud = _mm256_max_epu16(
            ud, both(d32(w.d[u]), _mm256_cmpeq_epi32(_mm256_cmpgt_epi16(bd(w.from + 2 * u + 15), ends), zero())));
      auto put = [&](int f, Y v) __attribute__((always_inline)) { st(&SWP_T(f), v); };
      auto two = [&](int f, Y v) __attribute__((always_inline)) { put(f, look(v, twice)); };
      // d: the lowest diagonal of the band, which is centred between these two; c: the column of the first row on it.
      const Y cell = _mm256_slli_epi32(go, 4), d = _mm256_srai_epi32(sub(sub(lo16(ud), hi16(ud)), d32(W - 1)), 1),
              c = add(x, d), row = sub(x, first), ye = sub(y, first), s3 = _mm256_srai_epi32(sub(ye, one), 2),
              s0 = least(most(_mm256_srai_epi32(add(add(row, bar), d32(2)), 2), zero()), s3), col = add(c, d32(+OFF)),
              next = add(y, d), hi = most(_mm256_srai_epi32(sub(ye, d32(P.lag - 1)), 2), zero()),
              hi4 = _mm256_slli_epi32(sub(hi, d32(+W)), 2);
      put(X, x);
      put(STEP, go);
      put(END, add(go, sub(y, x)));
      put(S0, s0);
      put(S1, least(add(s0, one), s3));
      put(S2, least(add(s0, d32(2)), s3));
      put(S3, least(add(s0, d32(3)), s3));
      put(COL, col);
      put(ROW, row);
      put(ORG, _mm256_sub_epi16(pair(row, col), d32(P.lead)));
      put(LIVE, _mm256_sllv_epi32(d32(-1), bar));  // bit mask of rows, without those already covered
      two(BAR2, bar);
      two(X2, sub(x, d32(f.a)));
      two(C2, c);
      two(C3, sub(c, d32(f.b)));
      two(CUR, add(add(d, d), d32(+BIAS)));
      // columns moved against the tile before, within 2 W
      put(SHIFT, most(least(sub(c, _mm256_blend_epi32(from(turn, next), cw, 1)), d32(2 * W)), d32(-2 * W)));
      // all ones: the rows follow on those of the tile before
      put(KEEP, _mm256_cmpeq_epi32(x, _mm256_blend_epi32(from(turn, y), was, 1)));
      put(DIA, pair(row, sub(add(d, d32(r0 + OFF)), cell)));
      put(CELL, sub(cell, d32(+W)));
      put(HI, hi);  // place in k.at from which back() renews anchors
      put(HI4, hi4);
      put(AT, add(hi4, _mm256_slli_epi32(hi4, 16)));
      put(NEXT, one);  // distance in words to the next tile
      const long now = std::min(left, 8l);
      left -= now;
      k.last = t + now - 1;
      if (!left && s + 8 >= g) goto planned;
      // W tiles share a record of FIELDS vectors of W words, a lane a tile; each turn fills half a record. The last
      // tile of a turn gets the distance to the first of the next in NEXT.
      const long hop = (uintptr_t)t & 32 ? FIELDS * W - 8 : 8;
      t[NEXT * W + now - 1] = hop + 1 - now;
      t += hop;
      was = from(d32(now - 1), y);
      cw = from(d32(now - 1), next);
      at = add(at, d32(8));
      if (!left) break;
    }
  }
planned:
  k.t = k.tile[0];
  {
    const Y top = d32((j.LA - r0) & ~3), swap = _mm256_setr_epi32(0x01000302, 0x05040706, 0x09080b0a, 0x0d0c0f0e,
                                                                  0x01000302, 0x05040706, 0x09080b0a, 0x0d0c0f0e);
    Y base = add(ld(P.io4), d32((r0 + OFF - BIAS / 2) * 65536));
    // First anchors: a four is an anchor if its two middle rows lie on the path, on one diagonal, and it lies whole
    // within chain A. Low word: its row; high word: its column; -1: no anchor.
    for (long s = 0; s < ns; s += 8, base = add(base, d32(8 * 0x40004))) {
      const Y x = _mm256_permute4x64_epi64(
                  _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(lu(k.dia + 33 + 4 * s)),
                                                        _mm256_castsi256_ps(lu(k.dia + 49 + 4 * s)), 0x88)),
                  0xd8),
              on = both(_mm256_cmpeq_epi32(either(x, one), look(x, swap)),
                        _mm256_slli_epi32(_mm256_cmpgt_epi16(top, base), 31));
      st(k.at + W + s,
         _mm256_castps_si256(_mm256_blendv_ps(
             _mm256_castsi256_ps(d32(-1)), _mm256_castsi256_ps(add(base, both(_mm256_srli_epi32(x, 1), d32(-65536)))),
             _mm256_castsi256_ps(on))));
    }
  }
  // Cell 0 is the start of every path: its entry leads back to itself, as a block without rows.
  k.B[0] = MINB * W * 65535 + 65536;
  k.lp = 0;
  k.row[0] = -1;
  k.col[0] = 0;
  return true;
}
}  // namespace y

using y::Plan;
using y::begin;
using y::Tmp;
using y::bars;
using y::cull;
using y::codes;
using y::gains;
using y::walk;
using y::back;
using y::finish;

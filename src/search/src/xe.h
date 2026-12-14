// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xe.h: moves the ends of the blocks of an alignment, always the best move of all first, while the value of the line
// rises: the number of pairs that fit times the lDDT (lDDT after Mariani et al., Bioinformatics 29:2722, 2013).
// Columns (cells) are the pairs of every block plus four more cells on its diagonal at each end; rows are the pairs of
// the line. The 16 columns at a gap are its moves: remove or add all cells between the end of the block and that
// column; a block that grows into its neighbour removes the neighbour's pairs.
// Pairs whose own lDDT is near the threshold are called live: a move shifts their distance from it.
// Coordinates are 16-bit fixed point as in fit16.h, 256 units an Angstrom.

#pragma once
#include "tri.h"
#include "fit16.h"
#include "v8.h"

namespace xe {
typedef __m512i I;
typedef __m512 F;
typedef __m128i Q;
using fit16::Res;

enum {
  SEP = cpl::SEP,  // least separation along the chain of a couple
  MINB = cpl::MINB,  // shortest block
  CAP = 960,  // most columns of a line
  ST = 1040,  // allocated length of a plane of rows or columns
  NK = 96,  // room for blocks
  LIVE = 64,  // most live pairs
  OUTS = 0x0ff0,  // lanes of a gap whose moves add cells
  FAR = 1 << 29,  // half squared norm of an absent cell: far from all
  NONE = 0x40004000,  // positions of an absent cell, in both 16-bit halves
  PAIR = 8192,  // fixed-point scale of a gain
  HALF = 32768  // half the square of 1 A (256 units an A)
};

// Planes of a cell, 32 bits each. 0, 1: x | y << 16 in A, in B; ZZ: z in A | z in B << 16; NN, NN + 1: half the squared
// norm in A, in B; AB: position in A | position in B << 16. NQ: number of planes.
enum { ZZ = 2, NN = 3, AB = 5, NQ = 6 };

// Settings of run(). reach: distance in A from the midpoint of a group of four rows within which a column is compared
// with the group (count()); rounds: most moves on a line.
struct Par {
  float out, slope, wide, fine, soft, bar, reach, mu;
  int rounds;
};

// Constant lookup and shuffle tables. The 16 lanes of a gap are, in fours (L = lane / 4): the last four pairs of the
// block before it, the four extra cells behind that block, the four extra cells before the next block, and the first
// four pairs of that block.
struct alignas(64) Tabs {
  uint8_t steps[64], run[2][64], four[64];
  int16_t who[2][32], q[32];
  int32_t one[16], xy[16], from[5][16], dn[5][16], lane[16];
  uint16_t eat[8];
  uint8_t may[16], back[16], top[32], miss[32], look[32];

  Tabs() {
    for (int i = 0; i < 64; i++) {
      const int L = i >> 4, b = i & 15;
      // steps[4 i]: how many of the four lDDT thresholds (0.5, 1, 2, 4 A) a couple with log4 index i (Cols::i) meets.
      steps[i] = std::clamp(9 - (i >> 2), 0, 4);
      four[i] = 16 * L;  // byte 0 of dword 4 L, for all of 128-bit lane L
      for (int h = 0; h < 2; h++) {
        // run[h]: byte shuffle that takes each dword from h + 1 dwords higher (even 128-bit lanes) or lower (odd ones);
        // 128 gives zero where that leaves the lane.
        const int s = b + (L & 1 ? -4 : 4) * (h + 1);
        run[h][i] = s < 0 || s > 15 ? 128 : s;
      }
    }
    // top: byte shuffle that puts the top byte of each dword into the low byte of both its words; miss: thresholds
    // missed, by log4 index.
    for (int i = 0; i < 32; i++)
      who[0][i] = 2 * (i >> 3), who[1][i] = 2 * (i >> 3) + 1, q[i] = i & 7, top[i] = i & 1 ? 128 : i & 15 | 3,
      miss[i] = 4 - steps[4 * (i & 15)], look[i] = steps[4 * (i & 15)] + (i >> 4 << 3);
    for (int i = 0; i < 16; i++) {
      // j: the number of cells that the move of lane i removes (L = 0, 3) or adds (L = 1, 2).
      const int L = i >> 2, j = L & 1 ? (i & 3) + 1 : 4 - (i & 3);
      xy[i] = 2 * i;  // the first dword of each of 16 Res
      lane[i] = i;
      one[i] = steps[4 * i] | 1 << 16;  // thresholds met | one couple << 16, by log4 index
      // may[n], n >= 4 pairs in a block: bit j - 1 is set if taking j pairs off leaves four or more, or none.
      may[i] = i == 4 ? 8 : (1 << std::clamp(i - 4, 0, 4)) - 1;
      back[i] = (i & 1) << 3 | (i & 2) << 1 | (i & 4) >> 1 | i >> 3;  // the four bits of i reversed
      // With g free cells at the gap, a move that adds j cells removes e = max(j - g, 0) pairs of the other block.
      // from: the lane whose move removes those e pairs; dn: 8 + the change of the number of pairs; eat: bit i is set
      // if move i removes any pair.
      for (int g = 0; g < 5; g++) {
        const int e = std::max(j - g, 0);
        from[g][i] = L == 1 ? 11 + e : L == 2 ? 4 - e : i;
        dn[g][i] = 8 + (L % 3 ? j - e : -j);
        eat[g] = (i ? eat[g] : 0) | (L % 3 == 0 || e) << i;
      }
    }
  }
};

static const Tabs TB;

// Scratch of one line; filled by lay() and count(), then used by run().
struct alignas(64) Work {
  // pad: lay() addresses four entries before p. p: planes of the rows, q: of the columns. x: lDDT thresholds met by the
  // couples of a column, in A | in B << 16; y: its couples in B | in A << 16 (a couple counts in a chain if its
  // distance there is under cpl::RAD). w: gains. lp, lx, ly: the live pairs.
  int32_t pad[16], p[NQ][ST], q[NQ][ST], x[ST], y[ST], w[ST], lp[NQ][LIVE + 16], lx[LIVE + 16], ly[LIVE + 16];
  I mid[ST / 64][8], d[NK][LIVE / 4], stat[NK], tab[LIVE][2];  // mid: 16 groups of four rows an entry, see count()
  uint8_t f[ST];  // column: 0xff pair of the line, 1 extra cell, 0 unused
  // list: see count(); at[k]: first column of block k
  uint16_t list[2][ST / 4 + 48], on[ST / 16 + 1], at[NK + 1], ok[NK], open[NK];
  uint8_t cls[NK], room[NK][2];
#ifdef S128_SSE2
  s2::Q col[ST][7];  // see xe_sse2.h
#endif
};

static inline I ld(const void* p) { return _mm512_load_si512(p); }

static inline I ldu(const void* p) { return _mm512_loadu_si512(p); }

static inline I d32(int x) { return _mm512_set1_epi32(x); }

static inline I b8(int x) { return _mm512_set1_epi8(x); }

static inline F all(float x) { return _mm512_set1_ps(x); }

#define XE static inline __attribute__((always_inline))

// Half the squared distance in chain h of 16 points from the point at p (planes st entries apart). n: half squared
// norms; x, z: negated x y and z of the 16 points, z with the word of the other chain cleared. The assembly form is the
// same three operations with broadcast memory operands.
XE I half(I n, I x, I z, const int32_t* p, size_t st, int h) {
#if SS_NATIVE
  I c;
  __asm__("vpaddd %4%{1to16%}, %1, %0\n\tvpdpwssd %5%{1to16%}, %2, %0\n\tvpdpwssd %6%{1to16%}, %3, %0"
          : "=&v"(c)
          : "v"(n), "v"(x), "v"(z), "m"(p[(NN + h) * st]), "m"(p[h * st]), "m"(p[ZZ * st]));
  return c;
#else
  return _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(_mm512_add_epi32(n, d32(p[(NN + h) * st])), x, d32(p[h * st])), z,
                             d32(p[ZZ * st]));
#endif
}

// 16 columns from column c on, held in registers and compared with one row at a time.
struct Cols {
  I n[2], x[2], z[2], ab, i, t;  // i: log4 index, t: separations, both set by row()
  __mmask16 ka, kb;  // lanes whose couple counts in A, in B

  inline __attribute__((always_inline)) Cols(const Work& w, size_t c) {
    const I zero = _mm512_setzero_si512(), zz = _mm512_sub_epi16(zero, ldu(w.q[ZZ] + c));
    z[0] = _mm512_and_si512(zz, d32(0xffff));
    z[1] = _mm512_xor_si512(zz, z[0]);
    ab = ldu(w.q[AB] + c);
    for (int h = 0; h < 2; h++) x[h] = _mm512_sub_epi16(zero, ldu(w.q[h] + c)), n[h] = ldu(w.q[NN + h] + c);
  }

  // Compares the columns with the row at p. i = log4 index of the squared difference of the two distances, read from
  // the exponent of a float: under 6 below 0.5 A, one more for each doubling. ka, kb: distance under cpl::RAD in A, in
  // B. NEAR: the couple must also be SEP or more positions apart in both chains (t: the separations, in words).
  template <bool NEAR> inline __attribute__((always_inline)) void row(const int32_t* p, size_t st) {
    const I a = half(n[0], x[0], z[0], p, st, 0), b = half(n[1], x[1], z[1], p, st, 1),
            rad = d32(cpl::RAD * cpl::RAD * HALF);
    const F u = _mm512_cvtepi32_ps(a), v = _mm512_cvtepi32_ps(b);
    i = _mm512_srli_epi32(_mm512_subs_epu16(_mm512_castps_si512(ss_apart(u, v)), d32(128 << 23)), 24);
    if (NEAR) {
      t = _mm512_abs_epi16(_mm512_sub_epi16(ab, d32(p[AB * st])));
      const I s = _mm512_subs_epu16(_mm512_set1_epi16(SEP), t);
      const __mmask16 k = _mm512_testn_epi32_mask(s, s);
      ka = _mm512_mask_cmplt_epi32_mask(k, a, rad);
      kb = _mm512_mask_cmplt_epi32_mask(k, b, rad);
    } else ka = _mm512_cmplt_epi32_mask(a, rad), kb = _mm512_cmplt_epi32_mask(b, rad);
  }
};
#if SS_NARROW
// The same as Cols for eight columns, on 256-bit vectors.
struct Eight {
  typedef v8::Y Y;
  Y x0, x1, z0, z1, n0, n1, ab;

  inline __attribute__((always_inline)) Eight(const Work& w, size_t c) {
    auto col = [&](int k) { return _mm256_sub_epi16(v8::nil(), v8::ld(w.q[k] + c)); };
    const Y zz = col(ZZ);
    x0 = col(0);
    x1 = col(1);
    z0 = v8::both(zz, v8::all(0xffff));
    z1 = _mm256_xor_si256(zz, z0);
    n0 = v8::ld(w.q[NN] + c);
    n1 = v8::ld(w.q[NN + 1] + c);
    ab = v8::ld(w.q[AB] + c);
  }

  // Returns the squared difference of the distances (halved, fixed point) as the bits of a float; ka, kb: lanes whose
  // distance in A, in B is under cpl::RAD.
  inline __attribute__((always_inline)) Y row(const int32_t* p, size_t st, Y& ka, Y& kb) const {
    using namespace v8;
    const Y z = bc(p + ZZ * st), rad = v8::all(cpl::RAD * cpl::RAD * HALF),
            a = add(add(add(n0, bc(p + NN * st)), _mm256_madd_epi16(x0, bc(p))), _mm256_madd_epi16(z0, z)),
            b = add(add(add(n1, bc(p + (NN + 1) * st)), _mm256_madd_epi16(x1, bc(p + st))), _mm256_madd_epi16(z1, z));
    const __m256 u = real(a), v = real(b);
    ka = over(rad, a);
    kb = over(rad, b);
    return _mm256_castps_si256(
        _mm256_fnmadd_ps(_mm256_sqrt_ps(_mm256_mul_ps(u, v)), _mm256_set1_ps(SS_TWO), _mm256_add_ps(u, v)));
  }

  // Separation along the chains between the columns and the row at p, a 16-bit word a chain.
  inline __attribute__((always_inline)) Y off(const int32_t* p, size_t st) const {
    return _mm256_abs_epi16(_mm256_sub_epi16(ab, v8::bc(p + AB * st)));
  }

  // Mask of the lanes whose separations t (from off()) are SEP or more.
  static inline __attribute__((always_inline)) Y apart(Y t) {
    return v8::same(_mm256_subs_epu16(v8::all16(SEP), t), v8::nil());
  }
};
#endif
// Lanes that fit: the own lDDT, the mean over both chains of thresholds met / (4 couples), is at least 0.4. x, y as
// Work::x, Work::y. Cross-multiplied: 5 (sA cB + sB cA) >= 16 cA cB.
static inline __mmask16 fits(I x, I y) {
  x = _mm512_madd_epi16(x, y);
  return _mm512_cmpge_epi32_mask(_mm512_add_epi32(x, _mm512_slli_epi32(x, 2)),
                                 _mm512_madd_epi16(y, _mm512_srli_epi32(y, 12)));
}

// Writes 16 absent cells at p (planes st entries apart): no coordinates, norm FAR, positions NONE.
XE void none(int32_t* p, size_t st) {
  for (int h = 0; h < NQ; h++) _mm512_storeu_si512(p + h * st, d32(h < NN ? 0 : h < AB ? FAR : NONE));
}

// Fills the columns (w.q, w.f, w.at) and rows (w.p) of the line blk[0..nb); M = columns, m = rows. False if a block is
// shorter than MINB, the columns pass CAP or a pair lies too far from the origin. The loads are not masked: A and B
// must be readable a few entries beyond either end.
static inline bool lay(Work& w, const Res* A, int LA, const Res* B, int LB, const Blk* blk, int nb, int& m, int& M) {
  int64_t c[2];
  // Origin in each chain: the first residue of the middle block.
  memcpy(c, A + blk[nb >> 1].a, 8);
  memcpy(c + 1, B + blk[nb >> 1].b, 8);
  const I mid[2] = {_mm512_set1_epi64(c[0]), _mm512_set1_epi64(c[1])}, low = d32(0xffff);
  I most = _mm512_setzero_si512();
  size_t x = 0, r = 0;
  for (int k = 0; k < nb; k++) {
    const size_t n = blk[k].n, a = blk[k].a, b = blk[k].b;
    if (n < MINB) return false;
    if (x + n + 8 > CAP) return NO_ROOM("xe.h");
    w.at[k] = x;
    for (size_t t = 0; t < n + 8; t += 16) {
      // on: lanes that are pairs of the block; in: lanes that lie inside both chains, the others become absent cells.
      const __mmask16 on = _bzhi_u32(t ? 0xffff : 0xfff0, std::min<size_t>(n + 4 - std::min(t, n + 4), 16)),
                      in = _bzhi_u32(t ? 0xffff : 0xffff << (4 - std::min<size_t>({a, b, 4})),
                                     std::clamp<int>(std::min(LA - a, LB - b) + 4 - t, 0, 16));
      I z[2];
      // Stores a plane of 16 cells among the columns, and those that are pairs among the rows.
      auto put = [&](int h, I v) {
        _mm512_storeu_si512(w.q[h] + x + t, v);
        _mm512_mask_storeu_epi32(w.p[h] + r + t - 4, on, v);
      };
      for (int h = 0; h < 2; h++) {
        const int64_t* s = (const int64_t*)((h ? B + b : A + a) + t - 4);
        const I u = _mm512_sub_epi16(ldu(s), mid[h]), v = _mm512_sub_epi16(ldu(s + 8), mid[h]),
                // A Res holds x and y in its first dword and z in the low word of its second.
                xy = _mm512_maskz_permutex2var_epi32(in, u, ld(TB.xy), v);
        z[h] = _mm512_maskz_and_epi32(in, _mm512_permutex2var_epi32(u, _mm512_add_epi32(ld(TB.xy), d32(1)), v), low);
        I e = _mm512_madd_epi16(xy, xy);
        dpwssd(e, z[h], z[h]);
        most = _mm512_mask_max_epu32(most, on, most, e);
        put(h, xy);
        put(NN + h, _mm512_mask_srli_epi32(d32(FAR), in, e, 1));
      }
      put(ZZ, _mm512_or_si512(z[0], _mm512_slli_epi32(z[1], 16)));
      put(AB, _mm512_add_epi16(_mm512_mullo_epi32(ld(TB.lane), d32(0x10001)),
                               d32(((a + t - 4) & 0xffff) | (b + t - 4) << 16)));
      _mm_storeu_si128((Q*)(w.f + x + t), _mm_or_si128(_mm_movm_epi8(on), _mm_set1_epi8(1)));
    }
    // one diagonal: the same cells twice, none is used
    if (k && a - blk[k - 1].a == b - blk[k - 1].b) memset(w.f + x - 4, 0, 8);
    x += n + 8;
    r += n;
  }
  // 16 absent cells close the columns and the rows.
  none(w.q[0] + x, ST);
  none(w.p[0] + r, ST);
  _mm_storeu_si128((Q*)(w.f + x), _mm_setzero_si128());
  w.at[nb] = M = x;
  m = r;
  // Every pair must lie within 110 A of the origin, four residues short of what 16-bit words hold.
  return !mask_bits(_mm512_cmpgt_epu32_mask(most, d32(110 * 110 * 2 * HALF))) || NO_ROOM("xe.h");
}

// Fills w.x and w.y: for each of the M columns, the couples with the m rows and the lDDT thresholds that they meet.
// Rows are taken in groups of four, and only groups that come near the columns in space are compared. Only rows that
// follow closely along the line can lie within SEP, so only these are tested for separation.
static inline void count(Work& w, const Par& P, int m, int M) {
  const int G = (m + 3) >> 2;
  const I zero = _mm512_setzero_si512(), low = d32(0xffff),
          at = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 3, 7, 11, 15, 19, 23, 27, 31);
  // For 16 groups of four rows, w.mid holds: [0, 1] the negated x y of the midpoint of the first and last row in A, in
  // B; [2, 3] its negated z; [4, 5] half its squared norm less half of reach^2; [6, 7] bytes made from the positions in
  // A of the first and last row, for the separation test below.
  for (int j = 0; j < m; j += 64) {
    const I i0 = _mm512_min_epi32(at, d32(m - 1 - j)), i1 = _mm512_min_epi32(at, d32(m - 33 - j));
    I *o = w.mid[j >> 6], u, v;
    auto ends = [&](const int32_t* p) {
      const I s = _mm512_permutex2var_epi32(ld(p), i0, ld(p + 16)),
              t = _mm512_permutex2var_epi32(ld(p + 32), i1, ld(p + 48));
      u = _mm512_shuffle_i32x4(s, t, 0x44);
      v = _mm512_shuffle_i32x4(s, t, 0xee);
    };
    auto mid = [&](const int32_t* p) {
      ends(p);
      return _mm512_sub_epi16(_mm512_sub_epi16(zero, _mm512_srai_epi16(u, 1)), _mm512_srai_epi16(v, 1));
    };
    const I zz = mid(w.p[ZZ] + j);
    o[2] = _mm512_and_si512(zz, low);
    o[3] = _mm512_xor_si512(zz, o[2]);
    for (int h = 0; h < 2; h++) {
      o[h] = mid(w.p[h] + j);
      I s = _mm512_madd_epi16(o[h], o[h]);
      dpwssd(s, o[2 + h], o[2 + h]);
      o[4 + h] = _mm512_sub_epi32(_mm512_srli_epi32(s, 1), d32(P.reach * P.reach * HALF));
    }
    ends(w.p[AB] + j);
    u = _mm512_broadcast_i32x4(_mm512_cvtepi32_epi8(u));
    o[6] = _mm512_add_epi8(b8(SEP - 1), u);
    o[7] = _mm512_subs_epu8(b8(2 * SEP - 1), _mm512_sub_epi8(_mm512_broadcast_i32x4(_mm512_cvtepi32_epi8(v)), u));
  }
  for (int x = 0, r = 0; x < M; x += 16) {
    // 16 columns at a time. For each four of them (a 128-bit lane): hi = the highest position in A (low byte) of its
    // first and last column, wd = the span between these.
    const I ab = ld(w.q[AB] + x), a = _mm512_permutexvar_epi8(ld(TB.four), ab),
            e = _mm512_sub_epi8(_mm512_permutexvar_epi8(_mm512_add_epi8(ld(TB.four), b8(12)), ab), a),
            hi = _mm512_add_epi8(a, _mm512_max_epi8(e, zero)), wd = _mm512_abs_epi8(e);
    int n[2] = {};
    // r counts the rows before these columns, then those up to their end; only the groups g0 .. g1 - 1 can hold rows
    // within SEP of the columns.
    const int g0 = std::max(r - SEP - 3, 0) >> 2;
    r += __builtin_popcount(_mm_movemask_epi8(_mm_load_si128((const Q*)(w.f + x))));
    const int g1 = ((r + SEP + 2) >> 2) + 1;
    for (int j = 0; j < G; j += 16) {
      // bits: groups outside g0 .. g1 - 1
      const unsigned far = 0xffff & (_bzhi_u32(~0u, std::max(g0 - j, 0)) | ~_bzhi_u32(~0u, std::max(g1 - j, 0)));
      const I* o = w.mid[j >> 4];
      // ok, 16 groups for each four columns: the group is far, or not all of its couples with the four lie within SEP.
      const __mmask64 ok = _kor_mask64(_mm512_cmpge_epu8_mask(_mm512_adds_epu8(_mm512_sub_epi8(o[6], hi), wd), o[7]),
                                       _cvtu64_mask64(far * 0x0001000100010001ull));
      // Negative where the midpoint of a group lies within reach of column x + i in chain h. One column of each four
      // (1, 6, 9, 14) is tried; a group is taken if any of them is near in either chain.
      auto D = [&](int h, int i) { return half(o[4 + h], o[h], o[2 + h], w.q[0] + x + i, ST, h); };
      I t = _mm512_maskz_or_epi32(ok, D(0, 1), D(1, 1));
      t = _mm512_mask_ternarylogic_epi32(t, _kshiftri_mask64(ok, 16), D(0, 6), D(1, 6), 0xfe);
      t = _mm512_mask_ternarylogic_epi32(t, _kshiftri_mask64(ok, 32), D(0, 9), D(1, 9), 0xfe);
      const unsigned k = _bzhi_u32(mask_bits(_mm512_movepi32_mask(_mm512_mask_ternarylogic_epi32(
                                       t, _kshiftri_mask64(ok, 48), D(0, 14), D(1, 14), 0xfe))),
                                   std::min(G - j, 16));
      // list[0]: the groups taken that are far along the line; list[1]: those that need the separation test.
      for (int h = 0; h < 2; h++) {
        const unsigned u = k & (h ? ~far : far);
        _mm256_storeu_si256((__m256i*)(w.list[h] + n[h]),
                            _mm256_maskz_compress_epi16(u, _mm256_load_si256((const __m256i*)(tri::TB.at + j))));
        n[h] += __builtin_popcount(u);
      }
    }
// Form on 256-bit vectors, eight columns at a time; it gives the same w.x and w.y as the form below.
#if SS_NARROW
    for (int h = x; h < x + 16; h += 8) {
      using namespace v8;
      const Eight c(w, h);
      Y miss = nil(), got = nil();  // words, in A | in B << 16: thresholds missed, couples
      auto row = [&](const int32_t* p, bool near) __attribute__((always_inline)) {
        Y ka, kb;
        const Y i =
            both(_mm256_subs_epu8(_mm256_shuffle_epi8(c.row(p, ST, ka, kb), v8::ld(TB.top)), all16(64)), all16(15));
        Y k = _mm256_blend_epi16(ka, kb, 0xaa);
        if (near) k = both(k, c.apart(c.off(p, ST)));
        miss = _mm256_add_epi16(miss, both(k, _mm256_shuffle_epi8(v8::ld(TB.miss), i)));
        got = _mm256_sub_epi16(got, k);
      };
      for (int i = 0; i < n[0]; i++) {
        const int32_t* p = w.p[0] + w.list[0][i];
        V8_ALL (k, 4) row(p + k, false);
      }
      for (int i = 0; i < n[1]; i++) {
        const int32_t* p = w.p[0] + w.list[1][i];
        V8_ALL (k, 4) row(p + k, true);
      }
      st(w.x + h, _mm256_sub_epi16(_mm256_slli_epi16(got, 2), miss));
      st(w.y + h, any(_mm256_srli_epi32(got, 16), _mm256_slli_epi32(got, 16)));
    }
    continue;
#endif
    // s1, s2: thresholds met | couples << 16 over the couples that count in A, in B.
    Cols c(w, x);
    I s1 = zero, s2 = zero;
    const I one = ld(TB.one);
    auto add = [&] {
      const I v = _mm512_permutexvar_epi32(c.i, one);
      s1 = _mm512_mask_add_epi32(s1, c.ka, s1, v);
      s2 = _mm512_mask_add_epi32(s2, c.kb, s2, v);
    };
    for (int i = 0; i < n[0]; i++) {
      const int32_t* p = w.p[0] + w.list[0][i];
      for (int k = 0; k < 4; k++) c.row<false>(p + k, ST), add();
    }
    for (int i = 0; i < n[1]; i++) {
      const int32_t* p = w.p[0] + w.list[1][i];
      for (int k = 0; k < 4; k++) c.row<true>(p + k, ST), add();
    }
    // Repacked: x = thresholds in A | in B << 16, y = couples in B | in A << 16.
    _mm512_store_si512(w.x + x, _mm512_ternarylogic_epi32(low, s1, _mm512_slli_epi32(s2, 16), 0xca));
    _mm512_store_si512(w.y + x, _mm512_ternarylogic_epi32(low, _mm512_srli_epi32(s2, 16), s1, 0xca));
  }
}

#ifdef S128_SSE2
#include "xe_sse2.h"
#endif

// Moves the ends of the blocks blk[0..nb) greedily, always the best move of all gaps first, while the estimated value
// (pairs that fit times lDDT) rises. Writes the new blocks to out (room for nb) and returns their number; 0 means that
// the line stays as it is. law(pairs) gives, for 16 pair counts at once, a factor of the value. Own lDDT is held as
// eighths: up to four kept thresholds per couple in each of two directions, so 0.4 is 3.2.
template <class Law> static inline int run(Work& w, const Par& P, const Res* A, int LA, const Res* B, int LB,
                                           const Blk* blk, int nb, Blk* out, Law law) {
  int m, M;
  if (nb > NK) return NO_ROOM("xe.h");
  if (!nb || !lay(w, A, LA, B, LB, blk, nb, m, M) || m < 2 * MINB) return 0;
#ifdef S128_SSE2
  q::count(w, P, m, M, std::max(LA, LB) < (NONE & 0xffff));
#else
  count(w, P, m, M);
#endif
  const I zero = _mm512_setzero_si512(), one = _mm512_set1_epi16(1), low = d32(0xffff);
  I sx = zero, sy = zero, tx = zero, ty = zero;
  int fit = 0, nl = 0;
  // w.x holds kept thresholds and w.y couples, in two 16-bit halves (one per direction); the low half of w.x belongs
  // with the high half of w.y. This pass counts the pairs that fit, sums both over the pairs of the line (sign bit of
  // w.f), and copies the live pairs (under P.wide thresholds per direction from 0.4) to w.lx, w.ly, w.lp.
  for (int x = 0; x < M; x += 16) {
    const I c = ld(w.x + x), n = ld(w.y + x), z = _mm512_max_epu16(n, one);
    const Q f = _mm_load_si128((const Q*)(w.f + x));
    const __mmask16 on = _mm_movepi8_mask(f);
    // u / v is eight times the own lDDT of the column.
    const F u = _mm512_cvtepi32_ps(_mm512_madd_epi16(c, z)),
            v = _mm512_cvtepi32_ps(_mm512_madd_epi16(z, _mm512_srli_epi32(z, 16)));
    __mmask16 k =
        _mm512_mask_cmp_ps_mask(on, _mm512_abs_ps(_mm512_fnmadd_ps(v, all(3.2f), u)),
                                _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(z, one)), all(P.wide)), _CMP_LT_OQ);
    k = nl > LIVE - 16 ? 0 : k;  // no new live pairs once fewer than 16 slots are free
    _store_mask16((__mmask16*)w.on + (x >> 4), k);
    fit += __builtin_popcount(mask_bits(_kand_mask16(on, fits(c, z))));
    sx = _mm512_mask_dpwssd_epi32(sx, on, c, d32(1));
    tx = _mm512_mask_dpwssd_epi32(tx, on, c, d32(1 << 16));
    sy = _mm512_mask_dpwssd_epi32(sy, on, n, d32(1));
    ty = _mm512_mask_dpwssd_epi32(ty, on, n, d32(1 << 16));
    auto put = [&](int32_t* o, I t) { _mm512_storeu_si512(o + nl, _mm512_maskz_compress_epi32(k, t)); };
    put(w.lx, c);
    put(w.ly, z);
    for (int h = 0; h < NQ; h++) put(w.lp[h], ld(w.q[h] + x));
    nl += __builtin_popcount(mask_bits(k));
  }
  // l1, l2: mean kept thresholds per couple of the whole line in the two directions. k1, k2 turn a change of these
  // means into units of gain (PAIR units = one pair that fits), weighted by P.mu.
  const float c1 = _mm512_reduce_add_epi32(sx), c2 = _mm512_reduce_add_epi32(tx),
              n2 = std::max(_mm512_reduce_add_epi32(sy), 1), n1 = std::max(_mm512_reduce_add_epi32(ty), 1),
              l1 = c1 / n1, l2 = c2 / n2, by = 2 * PAIR * P.mu * std::max(fit, 1) / std::max(l1 + l2, .4f),
              k1 = by / n1, k2 = by / n2;
  // w.w: what each cell is worth. A ramp of width P.soft round an own lDDT of 0.4, from 0 to PAIR (0 for live pairs,
  // which are followed exactly below), plus what the cell's couples add to the mean lDDT of the line.
  for (int x = 0; x < M; x += 16) {
    const I c = ld(w.x + x), n = ld(w.y + x), z = _mm512_max_epu16(n, one);
    auto lo = [&](I t) { return _mm512_cvtepi32_ps(_mm512_and_si512(t, low)); };
    auto hi = [&](I t) { return _mm512_cvtepi32_ps(_mm512_srli_epi32(t, 16)); };
    const F own = _mm512_div_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(c, z)),
                                _mm512_cvtepi32_ps(_mm512_madd_epi16(z, _mm512_srli_epi32(z, 16))));
    const F h = _mm512_maskz_min_ps(
        _knot_mask16(_load_mask16((__mmask16*)w.on + (x >> 4))),
        _mm512_max_ps(_mm512_fmadd_ps(own, all(PAIR / (8 * P.soft)), all(PAIR * (.5f - .4f / P.soft))), all(0)),
        all(PAIR));
    _mm512_store_si512(
        w.w + x,
        _mm512_cvtps_epi32(_mm512_fmadd_ps(
            lo(c), all(k1),
            _mm512_fmadd_ps(hi(c), all(k2),
                            _mm512_fnmadd_ps(hi(n), all(k1 * l1), _mm512_fnmadd_ps(lo(n), all(k2 * l2), h))))));
  }
  // The four cells before the first block and behind the last cost extra, more the further out (P.out, P.slope).
  const float per = (float)PAIR * fit / m;
  for (int j = 1; j <= 4; j++) {
    const int loss = per * (P.out + P.slope * j);
    w.w[4 - j] -= loss;
    w.w[M - 5 + j] -= loss;
  }
  // The first eight columns are repeated behind the last, so that the two outer ends of the line form one more gap of
  // 16 columns, which wraps round from the last block to the first.
  for (int h = 0; h < NQ; h++) _mm256_storeu_si256((__m256i*)(w.q[h] + M), _mm256_load_si256((const __m256i*)w.q[h]));
  _mm256_storeu_si256((__m256i*)(w.w + M), _mm256_load_si256((const __m256i*)w.w));
#ifdef S128_SSE2
  q::spread(w, M, M + 8);
#endif
  // Padding of the live rows: a point far from all columns, with a full own lDDT.
  none(w.lp[0] + nl, LIVE + 16);
  _mm512_storeu_si512(w.lx + nl, d32(0x40004));
  _mm512_storeu_si512(w.ly + nl, d32(0x10001));
  const int ng = (nl + 3) >> 2;  // groups of four live pairs
  I room[LIVE / 4];  // per live pair a signed byte: margin over 0.4; >= 0: it fits
  __mmask64 gone[LIVE / 4];  // live pairs that a move has taken out of the line
  // For each live pair: its margin from the threshold in steps scaled by P.fine (saturated to a byte), and w.tab, the
  // change of that margin by one more couple with q kept thresholds, per direction, clamped to +-15.
  for (int u = 0; u < nl; u += 16) {
    const I x = ld(w.lx + u), y = ld(w.ly + u);
    const F r2 = ss_rcp(_mm512_cvtepi32_ps(_mm512_and_si512(y, low))),
            r1 = ss_rcp(_mm512_cvtepi32_ps(_mm512_srli_epi32(y, 16))),
            o1 = _mm512_mul_ps(r1, _mm512_cvtepi32_ps(_mm512_and_si512(x, low))),
            o2 = _mm512_mul_ps(r2, _mm512_cvtepi32_ps(_mm512_srli_epi32(x, 16)));
    const F by = _mm512_div_ps(all(2 * P.fine), _mm512_add_ps(r1, r2));
    auto pair = [&](F r, F l) {
      const F a = _mm512_mul_ps(_mm512_mul_ps(r, all(64)), by);
      return _mm512_ternarylogic_epi32(low, _mm512_cvtps_epi32(a),
                                       _mm512_slli_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(a, l)), 16), 0xca);
    };
    const I t1 = pair(r1, o1), t2 = pair(r2, o2);
    I e = _mm512_cvttps_epi32(_mm512_mul_ps(_mm512_add_ps(_mm512_add_ps(o1, o2), all(-3.2f)), by));
    // The sign must agree with the exact test: at least 0 for a pair that fits, at most -1 for one that does not.
    e = _mm512_mask_max_epi32(_mm512_min_epi32(_mm512_sub_epi32(e, d32(1)), d32(-1)), fits(x, y), e, zero);
    const I rm = _mm512_castsi128_si512(_mm512_cvtsepi32_epi8(e));
    for (int h = 0; h < 4; h++) {
#ifdef S128_SSE2
      room[(u >> 2) + h] = _mm512_permutexvar_epi32(d32(h), rm);
      gone[(u >> 2) + h] = 0;
      q::tables(w, (u >> 2) + h, ((const Q*)&t1)[h], ((const Q*)&t2)[h]);
      continue;
#endif
      auto half = [&](I t) {
        const I o = _mm512_set1_epi16(8 * h);
        return _mm512_mulhrs_epi16(
            _mm512_subs_epi16(
                _mm512_mullo_epi16(_mm512_permutexvar_epi16(_mm512_add_epi16(ld(TB.who[0]), o), t), ld(TB.q)),
                _mm512_permutexvar_epi16(_mm512_add_epi16(ld(TB.who[1]), o), t)),
            _mm512_set1_epi16(512));
      };
      const I s = _mm512_max_epi8(_mm512_min_epi8(_mm512_packs_epi16(half(t1), half(t2)), b8(15)), b8(-15));
      room[(u >> 2) + h] = _mm512_permutexvar_epi32(d32(h), rm);
      gone[(u >> 2) + h] = 0;
#if SS_NARROW  // 256-bit form: tables of one byte per entry
      alignas(64) Q of[4];
      _mm512_store_si512(of, s);
      for (int k = 0; k < 4; k++) v8::st(w.tab[u + 4 * h + k], _mm256_shuffle_epi8(v8::twice(of + k), v8::ld(TB.look)));
      continue;
#endif
      // 512-bit form: tables of 32-bit entries; live pair k of its group of four uses byte k alone, so sums do not mix.
      for (int k = 0; k < 8; k++)
        w.tab[u + 4 * h + (k >> 1)][k & 1] =
            _mm512_maskz_permutexvar_epi8(0x1111111111111111 << (k >> 1), _mm512_add_epi8(ld(TB.steps), b8(8 * k)), s);
    }
  }
  memcpy(out, blk, nb * sizeof(Blk));
  // Sets w.ok[g], the mask of the 16 moves at gap g that are open, have room, and leave every block touched with at
  // least four pairs or with none.
  auto allow = [&](int g) {
    const int u = TB.may[std::min<int>(out[g].n, 8)], v = TB.may[std::min<int>(out[g + 1 == nb ? 0 : g + 1].n, 8)],
              r = w.room[g][0], s = w.room[g][1];
    w.ok[g] = (TB.back[u] | ((((1 << (r & 7)) - 1) | (r & 8 ? 0 : v << r)) & 15) << 4 |
               TB.back[(((1 << (s & 7)) - 1) | (s & 8 ? 0 : u << s)) & 15] << 8 | v << 12) &
              w.open[g];
  };
  // Per gap g (behind block g; the last one wraps to the first block) the 16 moves, four lanes each: shorten the end of
  // block g, extend it, extend the start of the next block, shorten it. w.stat holds the fixed gain of each move, w.d
  // its shift of the margin of every live pair.
  for (int g = 0; g < nb; g++) {
    const bool last = g + 1 == nb;
    const Blk &R = blk[g], &L = blk[last ? 0 : g + 1];
    const int ga = L.a - R.a - R.n, gb = L.b - R.b - R.n, gap = last ? 4 : std::min({ga, gb, 4}), x = w.at[g + 1] - 8;
    w.cls[g] = gap;  // width of the gap in the narrower chain, at most 4
    w.open[g] = 0xffff;
    // w.room[g][0], [1]: free cells for the end of block g and for the start of the next block. Bit 3: growth stops
    // there instead of taking pairs from the other block (ends of the chains, or a gap of equal width in both).
    w.room[g][0] = last ? std::min({LA - R.a - R.n, LB - R.b - R.n, 4}) | 8 : gap | (ga == gb) << 3;
    w.room[g][1] = last ? std::min<int>({L.a, L.b, 4}) | 8 : w.room[g][0];
    allow(g);
#ifdef S128_SSE2
    q::shifts<false>(w, g, x, ng);
    continue;
#endif
    const I from = ld(TB.from[gap]);
    const __mmask16 eat = _load_mask16((__mmask16*)TB.eat + gap);
    // Running sums within each group of four lanes, away from the block end: cells added less cells taken off or taken
    // from the other block. The low 7 bits of the gain are replaced by the gap number.
    I s = ldu(w.w + x);
    s = _mm512_add_epi32(s, _mm512_shuffle_epi8(s, ld(TB.run[0])));
    s = _mm512_add_epi32(s, _mm512_shuffle_epi8(s, ld(TB.run[1])));
    w.stat[g] = _mm512_ternarylogic_epi32(
        d32(127), d32(g),
        _mm512_sub_epi32(_mm512_maskz_mov_epi32(OUTS, s), _mm512_maskz_permutexvar_epi32(eat, from, s)), 0xca);
#if SS_NARROW
    for (int h = 0; h < 2; h++) {
      using namespace v8;
      const Eight c(w, x + 8 * h);
      for (int t = 0; t < ng; t++) {
        Y d = nil();
        V8_ALL (k, 4) {
          const int32_t* p = w.lp[0] + 4 * t + k;
          const Q* T = (const Q*)w.tab[4 * t + k];
          Y ka, kb;  // index bytes other than byte k have the top bit set: they give 0
          const Y e = _mm256_srli_epi32(c.row(p, LIVE + 16, ka, kb), 24 - 8 * k),
                  i = both(_mm256_max_epu8(e, v8::all(0x80808080 - (64u << 8 * k))), v8::all(~(0xf0u << 8 * k))),
                  o = c.off(p, LIVE + 16), in = c.apart(o);
          d = any(_mm256_add_epi8(d, both(in, _mm256_add_epi8(both(ka, _mm256_shuffle_epi8(twice(T), i)),
                                                              both(kb, _mm256_shuffle_epi8(twice(T + 1), i))))),
                  both(same(o, nil()), v8::all(127 << 8 * k)));
        }
        st((char*)&w.d[g][t] + 32 * h, d);
      }
    }
#else
    Cols c(w, x);
#endif
    for (int t = 0; t < ng; t++) {
#if SS_NARROW
      I d = w.d[g][t];
#else
      I d = zero;
      for (int k = 0; k < 4; k++) {
        const I* T = w.tab[4 * t + k];
        c.row<true>(w.lp[0] + 4 * t + k, LIVE + 16);
        d = _mm512_add_epi8(_mm512_add_epi8(d, _mm512_maskz_permutexvar_epi32(c.ka, c.i, T[0])),
                            _mm512_maskz_permutexvar_epi32(c.kb, c.i, T[1]));
        // 127 marks a column that is the live pair itself: a move that takes it off removes the pair.
        d = _mm512_mask_or_epi32(d, _mm512_testn_epi32_mask(c.t, c.t), d, d32(127 << 8 * k));
      }
#endif
      // The same running sums and differences as for w.stat, here in saturating bytes.
      d = _mm512_adds_epi8(d, _mm512_shuffle_epi8(d, ld(TB.run[0])));
      d = _mm512_adds_epi8(d, _mm512_shuffle_epi8(d, ld(TB.run[1])));
      w.d[g][t] = _mm512_subs_epi8(_mm512_maskz_mov_epi32(OUTS, d), _mm512_maskz_permutexvar_epi32(eat, from, d));
    }
  }
  // law for m - 16 to m + 15 pairs. cur selects a window of 16 whose lane 8 is the present number of pairs; the search
  // ends when the number has changed by more than 8.
  const F n0 = _mm512_cvtepi32_ps(_mm512_add_epi32(ld(TB.lane), d32(m - 16))), law0 = law(n0),
          law1 = law(_mm512_add_ps(n0, all(16)));
  int cur = 8, moves = 0;
  // One move per round, at most P.rounds.
  for (; moves < P.rounds && (unsigned)cur <= 16; moves++) {
    const F t = _mm512_permutex2var_ps(law0, _mm512_add_epi32(ld(TB.lane), d32(cur)), law1);
    // stay: the least gain asked for (P.bar pairs) plus PAIR for each live pair that fits now. The shuffle gives 128
    // for a byte >= 0 and 0 otherwise, and 128 * 64 = PAIR.
    I stay = d32(P.bar * PAIR), best = d32(INT32_MIN);
    for (int u = 0; u < ng; u++) dpbusd(stay, _mm512_shuffle_epi8(b8(-128), room[u]), b8(64));
    // tab: by net change of the pair count, the gain through law relative to now, less stay; low 7 bits kept clear.
    const I tab = _mm512_sub_epi32(
        _mm512_slli_epi32(
            _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_fmsub_ps(t, ss_rcp(_mm512_permutexvar_ps(d32(8), t)), all(1)),
                                             all(fit * (PAIR / 128)))),
            7),
        _mm512_andnot_si512(d32(127), stay));
#ifdef S128_SSE2
    const int top = q::best(w, nb, ng, (const Q*)&tab, room);
#else
    for (int g = 0; g < nb; g++) {
      // Gain of the 16 moves: fixed part, part of law, and the live pairs that fit after the move.
      I v = _mm512_add_epi32(w.stat[g], _mm512_permutexvar_epi32(ld(TB.dn[w.cls[g]]), tab));
      for (int u = 0; u < ng; u++)
        dpbusd(v, _mm512_shuffle_epi8(b8(-128), _mm512_adds_epi8(w.d[g][u], room[u])), b8(64));
      best = _mm512_mask_max_epi32(best, _load_mask16((__mmask16*)w.ok + g), best, v);
    }
    // Packed as gain, gap number (7 bits), lane (4 bits), so that one maximum names the best move.
    best = _mm512_or_si512(_mm512_slli_epi32(_mm512_max_epi32(best, zero), 4), ld(TB.lane));
    const int top = _mm512_reduce_max_epi32(best);
#endif
    const int lane = top & 15, g = top >> 4 & 127, side = lane >> 2;
    if (top < 2048) break;  // no move gains 128 units or more
    // The move shifts the margins of the live pairs; pairs that it removes stay at -128.
    for (int u = 0; u < ng; u++) {
      const I d = _mm512_permutexvar_epi32(d32(lane), w.d[g][u]);
      gone[u] = _kor_mask64(gone[u], _mm512_cmpge_epu8_mask(_mm512_abs_epi8(d), b8(127)));
      room[u] = _mm512_mask_mov_epi8(_mm512_adds_epi8(room[u], d), gone[u], b8(-128));
    }
    // j: cells moved; dn: net change of the number of pairs; e: pairs taken from the other block.
    const int h = g + 1 == nb ? 0 : g + 1, j = side & 1 ? (lane & 3) + 1 : 4 - (lane & 3),
              dn = TB.dn[w.cls[g]][lane] - 8, e = side % 3 ? j - dn : 0;
    Blk &R = out[g], &L = out[h];
    // r: change of the length of block g at its end; s: shift of the start of the next block.
    const int r = side == 0   ? -j
                  : side == 1 ? j
                  : side == 2 ? -e
                              : 0,
              s = side == 3   ? j
                  : side == 2 ? -j
                  : side == 1 ? e
                              : 0;
    R.n += r;
    L.a += s;
    L.b += s;
    L.n -= s;
    cur += dn;
    // The end that moved is closed to further moves, both ends if pairs were taken from the other block.
    w.open[g] &= e ? 0 : side < 2 ? 0xff00 : 0x00ff;
    if (h)
      w.room[g][0] = w.room[g][1] =
          (w.cls[g] < 4 ? w.cls[g] - std::max(dn, 0) : std::min({L.a - R.a - R.n, L.b - R.b - R.n, 4})) | 8;
    const int f = g ? g - 1 : nb - 1;
    // A block that has vanished closes the gaps on both its sides.
    if (!R.n) w.open[f] = w.open[g] = 0;
    if (!L.n) w.open[h] = w.open[g] = 0;
    allow(f);
    allow(g);
    allow(h);
  }
  if (!moves) return 0;
  // Empty blocks are dropped, and blocks that now touch on one diagonal are merged.
  int no = 0;
  for (int k = 0; k < nb; k++) {
    const Blk x = out[k];
    Blk& y = out[no - 1];
    if (no && y.a + y.n == x.a && y.b + y.n == x.b) y.n += x.n;
    else out[no] = x, no += x.n > 0;
  }
  return no;
}
}  // namespace xe

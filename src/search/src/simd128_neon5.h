// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd128_neon5.h: NEON versions of those parts of simd_compat*.h for which NEON has a shorter form than the route
// through the 256-bit calls.
// A plain function defined here is preferred over the template of the same name there.
// A 256-bit vector is two 128-bit halves (lo, hi) and a 512-bit vector is two 256-bit halves, so its quarters are
// lo.lo, lo.hi, hi.lo, hi.hi, lowest lanes first.
// All numbers in this file are lane widths, bit masks or lane numbers.

#pragma once

// Builds a 512-bit vector from its four 128-bit quarters, lowest first.
S128 __m512i ne_mk(__m128i a, __m128i b, __m128i c, __m128i d) { return ssc_mki(s128_mki(a, b), s128_mki(c, d)); }

// Apply macro f to each 128-bit part of a 256-bit (NE_2Q) or 512-bit (NE_4Q) vector and join the results. The first
// argument of f is the member path of the part (lo, hi, lo.lo and so on).
#define NE_2Q(f, ...) s128_mki(f(lo, __VA_ARGS__), f(hi, __VA_ARGS__))
#define NE_4Q(f, ...) ne_mk(f(lo.lo, __VA_ARGS__), f(lo.hi, __VA_ARGS__), f(hi.lo, __VA_ARGS__), f(hi.hi, __VA_ARGS__))

// ne_on8/16/32/64(k, q): 128-bit quarter q of the lane mask of bit mask k; a lane is all ones if its bit is set. Bytes:
// byte 2q of k is spread over the low eight lanes and byte 2q + 1 over the high eight; each lane tests one bit.
S128 auto ne_on8(uint64_t k, int q) {
  const uint8x16_t at = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
  return (__builtin_shuffle(NE_u8(vdupq_n_u64(k)), at + (uint8_t)(2 * q)) & NE_u8(vdupq_n_u64(0x8040201008040201))) !=
         0;
}

S128 auto ne_on16(uint64_t k, int q) {
  return (vdupq_n_u16(k >> 16 * (q / 2)) & uint16x8_t{1, 2, 4, 8, 16, 32, 64, 128} << 8 * (q % 2)) != 0;
}

S128 auto ne_on32(uint64_t k, int q) { return (vdupq_n_u32(k) & uint32x4_t{1, 2, 4, 8} << 4 * q) != 0; }

S128 auto ne_on64(uint64_t k, int q) { return (vdupq_n_u64(k) & uint64x2_t{1, 2} << 2 * q) != 0; }

// For lanes of B bits: ne_bl takes b where the bit of k is set and a elsewhere; ne_bz keeps a there and gives 0
// elsewhere (both on quarter q). ssc_bl and ssc_bz are the blends on 128, 256, 512 bits.
#define NE_BL(B)                                                                                                       \
  S128 __m128i ne_bl##B(uint64_t k, int q, __m128i a, __m128i b) {                                                     \
    return NE_I(vbslq_u8(NE_u8(ne_on##B(k, q)), NE_u8(b), NE_u8(a)));                                                  \
  }                                                                                                                    \
  S128 __m128i ne_bz##B(uint64_t k, int q, __m128i a) { return NE_I(ne_on##B(k, q)) & a; }                             \
  S128 __m128i ssc_bl128_##B(uint64_t k, __m128i a, __m128i b) { return ne_bl##B(k, 0, a, b); }                        \
  S128 __m128i ssc_bz128_##B(uint64_t k, __m128i a) { return ne_bz##B(k, 0, a); }                                      \
  S128 __m256i ssc_bl256_##B(uint64_t k, __m256i a, __m256i b) {                                                       \
    return s128_mki(ne_bl##B(k, 0, a.lo, b.lo), ne_bl##B(k, 1, a.hi, b.hi));                                           \
  }                                                                                                                    \
  S128 __m256i ssc_bz256_##B(uint64_t k, __m256i a) { return s128_mki(ne_bz##B(k, 0, a.lo), ne_bz##B(k, 1, a.hi)); }   \
  S128 __m512i ssc_bl512_##B(uint64_t k, __m512i a, __m512i b) {                                                       \
    return ne_mk(ne_bl##B(k, 0, a.lo.lo, b.lo.lo), ne_bl##B(k, 1, a.lo.hi, b.lo.hi), ne_bl##B(k, 2, a.hi.lo, b.hi.lo), \
                 ne_bl##B(k, 3, a.hi.hi, b.hi.hi));                                                                    \
  }                                                                                                                    \
  S128 __m512i ssc_bz512_##B(uint64_t k, __m512i a) {                                                                  \
    return ne_mk(ne_bz##B(k, 0, a.lo.lo), ne_bz##B(k, 1, a.lo.hi), ne_bz##B(k, 2, a.hi.lo), ne_bz##B(k, 3, a.hi.hi));  \
  }
NE_BL(8)
NE_BL(16)
NE_BL(32)
NE_BL(64)

// Vector to bit mask, one bit per lane of a 256-bit vector (ne_vk8/16/32/64). For 16-bit lanes the high byte of each
// lane is gathered and passed to ne_bits16.
S128 uint32_t ssc_vk16(__m256i v) { return ne_bits16(vuzp2q_u8(NE_u8(v.lo), NE_u8(v.hi))); }

S128 uint32_t ne_vk8(__m256i v) { return _mm256_movemask_epi8(v); }

#define ne_vk16 ssc_vk16

S128 uint32_t ne_vk32(__m256i v) { return _mm256_movemask_ps((__m256)v); }

S128 uint32_t ne_vk64(__m256i v) { return _mm256_movemask_pd((__m256d)v); }

// Lane mask of a comparison on part h, as type t. c is the predicate of vpcmp: 0 equal, 1 less, 2 less or equal, 3
// never; 4 to 7 are their negations. Here 1, 2, 5, 6 are done directly and all else as equal; NE_C does the rest.
#define NE_CMP(h, t, c)                      \
  NE_I(c == 1   ? NE_##t(a.h) < NE_##t(b.h)  \
       : c == 2 ? NE_##t(a.h) <= NE_##t(b.h) \
       : c == 5 ? NE_##t(a.h) >= NE_##t(b.h) \
       : c == 6 ? NE_##t(a.h) > NE_##t(b.h)  \
                : NE_##t(a.h) == NE_##t(b.h))
// Lane mask of the lanes where a & b is not zero (c is unused).
#define NE_TST(h, t, c) NE_I((NE_##t(a.h) & NE_##t(b.h)) != 0)

// Defines name##B(a, b, c): bit mask of comparison c over the B-bit lanes of two 256-bit vectors. Predicates 3 and 7
// are constant; 4 (not equal) is the inverse of equal.
#define NE_C(name, B, t)                                          \
  S128 uint64_t name##B(__m256i a, __m256i b, int c) {            \
    const uint32_t all = SSC_ALL(256, B);                         \
    c &= 7;                                                       \
    if (c % 4 == 3) return c == 7 ? all : 0;                      \
    return ne_vk##B(NE_2Q(NE_CMP, t##B, c)) ^ (c == 4 ? all : 0); \
  }
// Signed (ssc_ci) and unsigned (ssc_cu) comparisons, and ssc_ts: bit mask of the lanes where a & b is not zero (c not
// 0) or is zero (c == 0).
#define NE_CS(B)                                                                   \
  NE_C(ssc_ci, B, s)                                                               \
  NE_C(ssc_cu, B, u)                                                               \
  S128 uint64_t ssc_ts##B(__m256i a, __m256i b, int c) {                           \
    return ne_vk##B(NE_2Q(NE_TST, u##B, c)) ^ (c ? 0 : (uint32_t)SSC_ALL(256, B)); \
  }
NE_CS(8)
NE_CS(16)
NE_CS(32)
NE_CS(64)

// NE_Y1 defines the 256-bit function n that applies the unary NEON call f, on lanes of type t, to both halves.
#define NE_A1(h, f, t) NE_I(f##_##t(NE_##t(a.h)))
#define NE_Y1(n, f, t) \
  S128 __m256i n(__m256i a) { return NE_2Q(NE_A1, f, t); }
NE_Y1(_mm256_lzcnt_epi32, vclzq, u32)
NE_Y1(ssc_pc8_256, vcntq, u8)  // ssc_pc8_*: number of set bits in each byte

S128 __m512i ssc_pc8_512(__m512i a) { return NE_4Q(NE_A1, vcntq, u8); }

S128 __m256 _mm256_cvtepu32_ps(__m256i a) {
  return s128_mks((__m128)vcvtq_f32_u32(NE_u32(a.lo)), (__m128)vcvtq_f32_u32(NE_u32(a.hi)));
}

// Rotate left by r = b mod B: a left shift by r joined with a shift by r - B (b | -B), which vshl takes as a right
// shift by B - r.
#define NE_RV(h, B) \
  NE_I(vshlq_u##B(NE_u##B(a.h), NE_s##B(b.h) & (B - 1)) | vshlq_u##B(NE_u##B(a.h), NE_s##B(b.h) | -B))

S128 __m256i _mm256_rolv_epi32(__m256i a, __m256i b) { return NE_2Q(NE_RV, 32); }

// Narrowing of B-bit lanes to H = B / 2 bits: ne_nB truncates, ne_nBs saturates as signed; 256 bits become 128. ssc_n*
// narrow two 256-bit vectors into one, a in the low half.
#define NE_NW(B, H)                                                                                                \
  S128 __m128i ne_n##B(__m256i a) { return NE_I(vuzp1q_u##H(NE_u##H(a.lo), NE_u##H(a.hi))); }                      \
  S128 __m128i ne_n##B##s(__m256i a) { return NE_I(vqmovn_high_s##B(vqmovn_s##B(NE_s##B(a.lo)), NE_s##B(a.hi))); } \
  S128 __m256i ssc_n##B(__m256i a, __m256i b) { return s128_mki(ne_n##B(a), ne_n##B(b)); }                         \
  S128 __m256i ssc_n##B##s(__m256i a, __m256i b) { return s128_mki(ne_n##B##s(a), ne_n##B##s(b)); }
NE_NW(16, 8)
NE_NW(32, 16)

// One quarter of dpbusd: unsigned bytes of a times signed bytes of b, each four products added to a 32-bit lane of s.
// Where NE_ALL finds that one operand is 1 in every byte, pairwise widening sums of the other take the place of the
// products.
S128 __m128i ne_dp4(__m128i s, __m128i a, __m128i b) {
  if (NE_ALL(b, 0x0101010101010101)) return NE_I(vpadalq_u16(NE_u32(s), vpaddlq_u8(NE_u8(a))));
  if (NE_ALL(a, 0x0101010101010101)) return NE_I(vpadalq_s16(NE_s32(s), vpaddlq_s8(NE_s8(b))));
  return s128_dp4(s, a, b);
}

// One quarter of dpwssds: sums of two products of signed 16-bit lanes, added to s with saturation. The sum can reach
// 2^31, which does not fit, but its negative always fits in 32 bits; so the negative is subtracted with saturation.
S128 __m128i ne_dp2s(__m128i s, __m128i a, __m128i b) {
  return NE_I(vqsubq_s32(NE_s32(s), vnegq_s32(vpaddq_s32(NE_LO(s16, a, b), NE_HI(s16, a, b)))));
}

// NE_DP defines the accumulating dot product n on 128, 256 and 512 bits from its 128-bit form f(s, a, b).
#define NE_A3(h, f) f(s.h, a.h, b.h)
#define NE_DP(n, f)                                                                    \
  S128 __m128i _mm_##n(__m128i s, __m128i a, __m128i b) { return f(s, a, b); }         \
  S128 __m256i _mm256_##n(__m256i s, __m256i a, __m256i b) { return NE_2Q(NE_A3, f); } \
  S128 __m512i _mm512_##n(__m512i s, __m512i a, __m512i b) { return NE_4Q(NE_A3, f); }
NE_DP(dpbusd_epi32, ne_dp4)
NE_DP(dpwssd_epi32, s128_dp2)
NE_DP(dpwssds_epi32, ne_dp2s)

// A 512-bit vector as a table of 64 bytes in four registers, for vqtbl4 and vqtbx4.
S128 uint8x16x4_t ne_t4(__m512i a) {
  uint8x16x4_t t;
  t.val[0] = NE_u8(a.lo.lo);
  t.val[1] = NE_u8(a.lo.hi);
  t.val[2] = NE_u8(a.hi.lo);
  t.val[3] = NE_u8(a.hi.hi);
  return t;
}

// Byte indices x masked by most, as ne_at16 and ne_at32.
S128 uint8x16_t ne_at8(__m128i x, unsigned char most) { return NE_u8(x) & most; }

// 128-bit quarter q (0 to 7) of a followed by b.
S128 __m128i ne_part(__m512i a, __m512i b, int q) {
  const __m512i c = q & 4 ? b : a;
  const __m256i d = q & 2 ? c.hi : c.lo;
  return q & 1 ? d.hi : d.lo;
}

// Permutations by an index vector, as look-ups in one or two tables of 64 bytes. ne_pxB gives one quarter of the
// result: x = indices, a, b = the tables, s, t = the same as register tables, two = b is used as well. If the compiler
// knows x (NE_KNOWN) and it names at most two quarters, one shuffle of these does; 32-bit lanes else go lane by lane.
// Otherwise vqtbl4 gives 0 for positions from 64 on, and vqtbx4 with position ^ 64 fills these from t.
#define NE_PX(B, T)                                                                                                \
  S128 __m128i ne_px##B(__m128i x, __m512i a, __m512i b, const uint8x16x4_t& s, const uint8x16x4_t& t, bool two) { \
    constexpr T N = 128 / B;                                                                                       \
    const T most = (two ? 8 : 4) * N - 1;                                                                          \
    if (NE_KNOWN(x)) {                                                                                             \
      const auto y = NE_u##B(x) & most;                                                                            \
      unsigned m = 0;                                                                                              \
      _Pragma("GCC unroll 16") for (int j = 0; j < N; j++) m |= 1u << y[j] / N;                                    \
      const int p = __builtin_ctz(m), q = 31 - __builtin_clz(m);                                                   \
      if (m == (1u << p | 1u << q))                                                                                \
        return NE_I(__builtin_shuffle(NE_u##B(ne_part(a, b, p)), NE_u##B(ne_part(a, b, q)),                        \
                                      y / N == (T)p ? y % N : y % N + N));                                         \
      if (N == 4) {                                                                                                \
        auto r = y;                                                                                                \
        _Pragma("GCC unroll 4") for (int j = 0; j < N; j++) r[j] = NE_u##B(ne_part(a, b, y[j] / N))[y[j] % N];     \
        return NE_I(r);                                                                                            \
      }                                                                                                            \
    }                                                                                                              \
    const uint8x16_t at = ne_at##B(x, most), r = vqtbl4q_u8(s, at);                                                \
    return NE_I(two ? vqtbx4q_u8(r, t, at ^ 64) : r);                                                              \
  }                                                                                                                \
  S128 __m512i _mm512_permutexvar_epi##B(__m512i x, __m512i a) {                                                   \
    const uint8x16x4_t s = ne_t4(a);                                                                               \
    return NE_4Q(NE_P, B, a, s, false);                                                                            \
  }                                                                                                                \
  S128 __m512i _mm512_permutex2var_epi##B(__m512i a, __m512i x, __m512i b) {                                       \
    const uint8x16x4_t s = ne_t4(a), t = ne_t4(b);                                                                 \
    return NE_4Q(NE_P, B, b, t, true);                                                                             \
  }
// Adapter of ne_pxB to NE_2Q and NE_4Q; it uses x, a and s of the calling function.
#define NE_P(h, B, b, t, two) ne_px##B(x.h, a, b, s, t, two)
NE_PX(8, uint8_t)
NE_PX(16, uint16_t)
NE_PX(32, uint32_t)

// A look-up in a table of two registers.
S128 __m256i _mm256_permutexvar_epi8(__m256i x, __m256i a) {
  const uint8x16x2_t t = ne_t2(a);
  return s128_mki(NE_I(vqtbl2q_u8(t, ne_at8(x.lo, 31))), NE_I(vqtbl2q_u8(t, ne_at8(x.hi, 31))));
}

// Tables for compress. For a mask k they hold the byte positions that pack the selected lanes to the low end: d = four
// 32-bit lanes, w = eight 16-bit lanes, b = eight bytes; n[k] = number of set bits of k.
struct NeLeft {
  alignas(16) uint8_t d[16][16], w[256][16], b[256][8], n[256];

  constexpr NeLeft() : d(), w(), b(), n() {
    for (int k = 0; k < 256; k++) {
      for (int j = 0; j < 16; j++) {
        w[k][j] = b[k][j / 2] = 255;  // 255 lies past the table, so the look-up gives 0
        if (k < 16) d[k][j] = 255;
      }
      for (int j = 0; j < 8; j++)
        if (const int c = n[k]; k >> j & 1) {
          b[k][c] = j;
          w[k][2 * c] = 2 * j;
          w[k][2 * c + 1] = 2 * j + 1;
          n[k]++;
          for (int t = 0; t < 4 && k < 16; t++) d[k][4 * c + t] = 4 * j + t;
        }
    }
  }
};

inline constexpr NeLeft NE_LEFT;

// Packs part h of a (L lanes of B bits, table T) by the low L bits of k, stores all 16 bytes at o, moves o behind the
// kept lanes and shifts k on. The next store overwrites the zeros behind them.
#define NE_LAY(h, T, B, L)                                                                                         \
  (vst1q_u8(o, vqtbl1q_u8(NE_u8(a.h), vld1q_u8(NE_LEFT.T[k % (1 << L)]))), o += NE_LEFT.n[k % (1 << L)] * (B / 8), \
   k >>= L)
// The same for bytes, in two steps of eight lanes with stores of 8 bytes; | 8 points the positions at the upper half.
#define NE_LAY8(h)                                             \
  {                                                            \
    const uint8x16_t v = NE_u8(a.h);                           \
    vst1_u8(o, vqtbl1_u8(v, vld1_u8(NE_LEFT.b[k % 256])));     \
    o += NE_LEFT.n[k % 256];                                   \
    k >>= 8;                                                   \
    vst1_u8(o, vqtbl1_u8(v, vld1_u8(NE_LEFT.b[k % 256]) | 8)); \
    o += NE_LEFT.n[k % 256];                                   \
    k >>= 8;                                                   \
  }

// ne_lay32/16/8: write the lanes of a whose bit in k is set to o, without gaps, and return the end of the kept lanes.
// Each step stores 16 bytes (ne_lay8: 8), so that much must be writable behind the lanes kept before it.
S128 uint8_t* ne_lay32(uint8_t* o, uint64_t k, __m512i a) {
  NE_LAY(lo.lo, d, 32, 4);
  NE_LAY(lo.hi, d, 32, 4);
  NE_LAY(hi.lo, d, 32, 4);
  NE_LAY(hi.hi, d, 32, 4);
  return o;
}

S128 uint8_t* ne_lay16(uint8_t* o, uint64_t k, __m512i a) {
  NE_LAY(lo.lo, w, 16, 8);
  NE_LAY(lo.hi, w, 16, 8);
  NE_LAY(hi.lo, w, 16, 8);
  NE_LAY(hi.hi, w, 16, 8);
  return o;
}

S128 uint8_t* ne_lay8(uint8_t* o, uint64_t k, __m512i a) {
  NE_LAY8(lo.lo)
  NE_LAY8(lo.hi)
  NE_LAY8(hi.lo)
  NE_LAY8(hi.hi)
  return o;
}

// maskz_compress on 512 bits through a buffer that is zeroed where the stores may not reach. For 16 and 32 bits the
// first store covers the first 16 bytes; for bytes it covers only 8, so these are zeroed too.
#define NE_CP(B)                                                                                             \
  S128 __m512i _mm512_maskz_compress_epi##B(SSC_M(512, B) k, __m512i a) {                                    \
    alignas(16) uint8_t t[80];                                                                               \
    const uint8x16_t z = {};                                                                                 \
    vst1q_u8(t + 16, z);                                                                                     \
    vst1q_u8(t + 32, z);                                                                                     \
    vst1q_u8(t + 48, z);                                                                                     \
    if (B == 8) vst1q_u8(t, z);                                                                              \
    ne_lay##B(t, k, a);                                                                                      \
    return ne_mk(NE_I(vld1q_u8(t)), NE_I(vld1q_u8(t + 16)), NE_I(vld1q_u8(t + 32)), NE_I(vld1q_u8(t + 48))); \
  }
NE_CP(8)
NE_CP(16)
NE_CP(32)

S128 __m512 _mm512_maskz_compress_ps(__mmask16 k, __m512 a) {
  return (__m512)_mm512_maskz_compress_epi32(k, (__m512i)a);
}

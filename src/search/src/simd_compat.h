// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd_compat.h: lets code written with AVX-512 intrinsics build and run on CPUs that lack some or all of AVX-512.
// It must be seen before <immintrin.h> (force it in with -include). For every missing extension the include guard of
// the compiler's header is predefined, so that header is skipped, and those of its intrinsics that the kernels use
// are defined here from AVX2 or from base AVX-512 operations, following the instruction semantics of the vendors'
// manuals. Results are bit-identical to the hardware instructions, except in denormal and NaN corner cases.
// Needs -O1 or more.

#ifndef SS_SIMD_COMPAT_H
#define SS_SIMD_COMPAT_H
#pragma GCC system_header
#ifdef _IMMINTRIN_H_INCLUDED
#error "simd_compat.h must come before <immintrin.h>: use -include simd_compat.h"
#endif
#if !(defined(__AVX2__) && defined(__FMA__) && defined(__BMI2__) && defined(__F16C__)) && !defined(SS_128)
#error "simd_compat.h needs x86-64-v3 (AVX2, FMA, BMI2, F16C)"
#endif
// SSC_BASE: the base set (F, BW, DQ, VL, CD) is incomplete, so all of AVX-512 is emulated on AVX2.
#if !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512VL__) && \
      defined(__AVX512CD__))
#define SSC_BASE 1
#endif
// One SSC_<extension> flag for each extension to emulate; the defines beside it are the include guards of the
// compiler's headers for that extension, which are thereby skipped. Nothing of BF16 and IFMA is emulated.
#if defined(SSC_BASE) || !defined(__AVX512VBMI__)
#define SSC_VBMI 1
#define _AVX512VBMIINTRIN_H_INCLUDED
#define _AVX512VBMIVLINTRIN_H_INCLUDED
#endif
#if defined(SSC_BASE) || !defined(__AVX512VBMI2__)
#define SSC_VBMI2 1
#define __AVX512VBMI2INTRIN_H_INCLUDED
#define _AVX512VBMI2VLINTRIN_H_INCLUDED
#endif
#if defined(SSC_BASE) || !defined(__AVX512VNNI__)
#define SSC_VNNI 1
#define __AVX512VNNIINTRIN_H_INCLUDED
#define _AVX512VNNIVLINTRIN_H_INCLUDED
#endif
// Where the compiler has headers for AVX10.2, they need the types that those of BF16 declare, so these are read.
#if (defined(SSC_BASE) || !defined(__AVX512BF16__)) && !__has_include(<avx10_2bf16intrin.h>)
#define _AVX512BF16INTRIN_H_INCLUDED
#define _AVX512BF16VLINTRIN_H_INCLUDED
#define _AVXNECONVERTINTRIN_H_INCLUDED
#endif
#if defined(SSC_BASE) || !defined(__AVX512BITALG__)
#define SSC_BITALG 1
#define _AVX512BITALGINTRIN_H_INCLUDED
#endif
#if defined(SSC_BASE) || !defined(__AVX512VPOPCNTDQ__)
#define SSC_VPOPCNT 1
#define _AVX512VPOPCNTDQINTRIN_H_INCLUDED
#define _AVX512VPOPCNTDQVLINTRIN_H_INCLUDED
#endif
#if defined(SSC_BASE) || !defined(__AVX512IFMA__)
#define _AVX512IFMAINTRIN_H_INCLUDED
#define _AVX512IFMAVLINTRIN_H_INCLUDED
#endif
#if defined(SSC_BASE) || !defined(__GFNI__)
#define SSC_GFNI 1
#define _GFNIINTRIN_H_INCLUDED
#endif
#ifdef SS_128  // simd128.h stands in for <immintrin.h>
#elif defined(SSC_BASE)
// Only the headers for what x86-64-v3 has: SSE4.2 and all before it, then by name AVX, AVX2, F16C, FMA and the calls on
// general registers (BMI, LZCNT). The define makes them take <immintrin.h> as read.
#include <nmmintrin.h>
#define _IMMINTRIN_H_INCLUDED
#include <avxintrin.h>
#include <avx2intrin.h>
#include <f16cintrin.h>
#include <fmaintrin.h>
#include <x86gprintrin.h>
#else
#include <immintrin.h>
#endif
#include <stdint.h>

// SSI marks every emulated intrinsic (always inlined). Without the base set it makes them templates, so that plain
// functions of the same name in simd128_512.h, simd128_neon5.h or simd_compat_avx2.h win overload resolution.
#ifdef SSC_BASE
#define SSI template <class = void> static inline __attribute__((__always_inline__, __unused__))
#else
#define SSI static inline __attribute__((__always_inline__, __unused__))
#endif
#define SSN static __attribute__((__noinline__, __unused__))  // helper that is never inlined

// Look-up macros by width W (512/256/128), kind K (i integer, s float) and element bits B: SSC_T(W, K) is the vector
// type, SSC_M(W, B) the mask type, SSC_N(W, n) the intrinsic name with its prefix.
#define SSC_T(W, K) SSC_T_##W##K
#define SSC_T_512i __m512i
#define SSC_T_512s __m512
#define SSC_T_256i __m256i
#define SSC_T_256s __m256
#define SSC_T_128i __m128i
#define SSC_T_128s __m128
#define SSC_M(W, B) SSC_M_##W##_##B
#define SSC_M_512_8 __mmask64
#define SSC_M_512_16 __mmask32
#define SSC_M_512_32 __mmask16
#define SSC_M_512_64 __mmask8
#define SSC_M_256_8 __mmask32
#define SSC_M_256_16 __mmask16
#define SSC_M_256_32 __mmask8
#define SSC_M_128_8 __mmask16
#define SSC_M_128_32 __mmask8
#define SSC_N(W, n) SSC_N_##W(n)
#define SSC_N_512(n) _mm512_##n
#define SSC_N_256(n) _mm256_##n
#define SSC_N_128(n) _mm_##n
#define SSC_U(...) __VA_ARGS__  // strips the parentheses of a parameter list
// Expand the generator macro F once for each width: all three, or the two wide ones.
#define SSC_W3(F, ...) F(512, __VA_ARGS__) F(256, __VA_ARGS__) F(128, __VA_ARGS__)
#define SSC_W2(F, ...) F(512, __VA_ARGS__) F(256, __VA_ARGS__)

// mask with a set bit for each of the W/B lanes
#define SSC_ALL(W, B) ((W) / (B) == 64 ? ~0ULL : ((1ULL << (((W) / (B)) & 63)) - 1))
#define SSC_FOR(W, B) for (int j = 0; j < (W) / (B); j++)  // loop with j over the W/B lanes

// Defines the union ssc_u<W>: a vector of W bits seen as any of its types or as arrays of lanes, for scalar fallbacks.
#define SSC_UN(W)         \
  typedef union {         \
    SSC_T(W, i) i;        \
    SSC_T(W, s) s;        \
    uint8_t u8[W / 8];    \
    uint16_t u16[W / 16]; \
    int32_t i32[W / 32];  \
    uint32_t u32[W / 32]; \
    uint64_t u64[W / 64]; \
  } ssc_u##W;

// Defines the mask_ and maskz_ forms of an existing intrinsic n. PW is the width in the name, W the width of the
// result, K and B its kind and element bits, MT the mask type, PAR the parameter list, ARG the arguments passed on.
// Uses ssc_i/ssc_o (cast to and from the integer type) and ssc_bl/ssc_bz (blend with s_, or zero, by mask).
#define SSC_MK(PW, W, K, B, MT, n, PAR, ARG)                                                 \
  SSI SSC_T(W, K) SSC_N(PW, mask_##n)(SSC_T(W, K) s_, MT k_, SSC_U PAR) {                    \
    return ssc_o##W##K(ssc_bl##W##_##B(k_, ssc_i##W##K(s_), ssc_i##W##K(SSC_N(PW, n) ARG))); \
  }                                                                                          \
  SSI SSC_T(W, K) SSC_N(PW, maskz_##n)(MT k_, SSC_U PAR) {                                   \
    return ssc_o##W##K(ssc_bz##W##_##B(k_, ssc_i##W##K(SSC_N(PW, n) ARG)));                  \
  }
// Shorthands for two operands, and for two operands with an immediate, all of one width and kind.
#define SSC_MK2(W, K, B, n) SSC_MK(W, W, K, B, SSC_M(W, B), n, (SSC_T(W, K) a, SSC_T(W, K) b), (a, b))
#define SSC_MK2I(W, K, B, n) SSC_MK(W, W, K, B, SSC_M(W, B), n, (SSC_T(W, K) a, SSC_T(W, K) b, const int c), (a, b, c))

// The same for intrinsics with three operands (second and third of types TB, TC): the mask_ form keeps the first
// operand where the mask bit is clear.
#define SSC_MK3(W, K, B, n, TB, TC)                                                             \
  SSI SSC_T(W, K) SSC_N(W, mask_##n)(SSC_T(W, K) a, SSC_M(W, B) k_, TB b, TC c) {               \
    return ssc_o##W##K(ssc_bl##W##_##B(k_, ssc_i##W##K(a), ssc_i##W##K(SSC_N(W, n)(a, b, c)))); \
  }                                                                                             \
  SSI SSC_T(W, K) SSC_N(W, maskz_##n)(SSC_M(W, B) k_, SSC_T(W, K) a, TB b, TC c) {              \
    return ssc_o##W##K(ssc_bz##W##_##B(k_, ssc_i##W##K(SSC_N(W, n)(a, b, c))));                 \
  }
// Names with the width as a suffix, for intrinsics whose real names do not follow one pattern across widths.
#define ssc_and512 _mm512_and_si512
#define ssc_and256 _mm256_and_si256
#define ssc_and128 _mm_and_si128
#define ssc_or512 _mm512_or_si512
#define ssc_zero512 _mm512_setzero_si512
#define ssc_zero256 _mm256_setzero_si256
#define ssc_zero128 _mm_setzero_si128
#define ssc_s64_512 _mm512_set1_epi64
#define ssc_s64_256 _mm256_set1_epi64x
#define ssc_s32_512 _mm512_set1_epi32
#define ssc_s32_256 _mm256_set1_epi32
#define ssc_s32_128 _mm_set1_epi32
#define ssc_s16_512 _mm512_set1_epi16
#define ssc_s8_512 _mm512_set1_epi8

#ifdef SSC_BASE
#include "simd_compat_base.h"
#else
// Base AVX-512 is present: ssc_i<W><K> casts a vector to the integer type of its width, ssc_o<W><K> casts back.
#define ssc_i512i(x) (x)
#define ssc_i256i(x) (x)
#define ssc_i128i(x) (x)
#define ssc_o512i(x) (x)
#define ssc_o256i(x) (x)
#define ssc_o128i(x) (x)

// ssc_bl<W>_<B>(k, a, b): b where the mask bit is set, else a. ssc_bz<W>_<B>(k, a): a where it is set, else zero.
#define SSC_BL(W, B)                                                          \
  SSI SSC_T(W, i) ssc_bl##W##_##B(uint64_t k, SSC_T(W, i) a, SSC_T(W, i) b) { \
    return SSC_N(W, mask_blend_epi##B)((SSC_M(W, B))k, a, b);                 \
  }                                                                           \
  SSI SSC_T(W, i) ssc_bz##W##_##B(uint64_t k, SSC_T(W, i) a) { return SSC_N(W, maskz_mov_epi##B)((SSC_M(W, B))k, a); }
SSC_W2(SSC_BL, 8)
SSC_BL(512, 16)
SSC_BL(512, 32)
SSC_UN(512)
SSC_UN(256)
#endif

#ifdef SSC_VBMI
#ifdef SSC_BASE
SSI __m256i _mm256_permutexvar_epi8(__m256i x, __m256i t) { return ssc_perm32b(x, t); }
#else
// Byte permute from two 16-bit permutes: e serves the even result bytes, o the odd ones. Each fetches the word that
// holds the wanted byte (index >> 1); the lowest index bit then says whether to shift it into place.
SSI __m512i _mm512_permutexvar_epi8(__m512i x, __m512i t) {
  __m512i e = _mm512_permutexvar_epi16(_mm512_srli_epi16(x, 1), t),
          o = _mm512_permutexvar_epi16(_mm512_srli_epi16(x, 9), t);
  e = _mm512_mask_srli_epi16(e, _mm512_test_epi16_mask(x, _mm512_set1_epi16(1)), e, 8);
  o = _mm512_mask_slli_epi16(o, _mm512_testn_epi16_mask(x, _mm512_set1_epi16(256)), o, 8);
  return _mm512_mask_blend_epi8(0xAAAAAAAAAAAAAAAAULL, e, o);
}

// The same method on the two-table 16-bit permute.
SSI __m512i _mm512_permutex2var_epi8(__m512i a, __m512i x, __m512i b) {
  __m512i e = _mm512_permutex2var_epi16(a, _mm512_srli_epi16(x, 1), b),
          o = _mm512_permutex2var_epi16(a, _mm512_srli_epi16(x, 9), b);
  e = _mm512_mask_srli_epi16(e, _mm512_test_epi16_mask(x, _mm512_set1_epi16(1)), e, 8);
  o = _mm512_mask_slli_epi16(o, _mm512_testn_epi16_mask(x, _mm512_set1_epi16(256)), o, 8);
  return _mm512_mask_blend_epi8(0xAAAAAAAAAAAAAAAAULL, e, o);
}

// Shuffles within each 128-bit half of t, broadcast to both lanes; bit 4 of the index picks the half.
SSI __m256i _mm256_permutexvar_epi8(__m256i x, __m256i t) {
  __m256i n = _mm256_and_si256(x, _mm256_set1_epi8(15));
  return _mm256_mask_shuffle_epi8(_mm256_shuffle_epi8(_mm256_permute2x128_si256(t, t, 0), n),
                                  _mm256_test_epi8_mask(x, _mm256_set1_epi8(16)), _mm256_permute2x128_si256(t, t, 0x11),
                                  n);
}
#endif

// The masked forms of both byte permutes.
SSC_MK2(512, i, 8, permutexvar_epi8)
SSC_MK2(256, i, 8, permutexvar_epi8)
SSC_MK3(512, i, 8, permutex2var_epi8, __m512i, __m512i)

SSI __m512i _mm512_mask2_permutex2var_epi8(__m512i a, __m512i x, __mmask64 k, __m512i b) {
  return ssc_bl512_8(k, x, _mm512_permutex2var_epi8(a, x, b));
}
#endif

#ifdef SSC_VBMI2
// VBMI2 compress and expand for elements of B = 8 or 16 bits, width W. A scalar loop visits the set bits of the mask
// from the lowest up.
#define SSC_CX(W, B)                                                                              \
  SSI SSC_T(W, i) SSC_N(W, mask_compress_epi##B)(SSC_T(W, i) s, SSC_M(W, B) k, SSC_T(W, i) a) {   \
    ssc_u##W x, r;                                                                                \
    x.i = a;                                                                                      \
    r.i = s;                                                                                      \
    int n = 0;                                                                                    \
    for (uint64_t m = k & SSC_ALL(W, B); m; m &= m - 1) r.u##B[n++] = x.u##B[__builtin_ctzll(m)]; \
    return r.i;                                                                                   \
  }                                                                                               \
  SSI SSC_T(W, i) SSC_N(W, maskz_compress_epi##B)(SSC_M(W, B) k, SSC_T(W, i) a) {                 \
    return SSC_N(W, mask_compress_epi##B)(ssc_zero##W(), k, a);                                   \
  }                                                                                               \
  SSI SSC_T(W, i) SSC_N(W, mask_expand_epi##B)(SSC_T(W, i) s, SSC_M(W, B) k, SSC_T(W, i) a) {     \
    ssc_u##W x, r;                                                                                \
    x.i = a;                                                                                      \
    r.i = s;                                                                                      \
    int n = 0;                                                                                    \
    for (uint64_t m = k & SSC_ALL(W, B); m; m &= m - 1) r.u##B[__builtin_ctzll(m)] = x.u##B[n++]; \
    return r.i;                                                                                   \
  }                                                                                               \
  SSI SSC_T(W, i) SSC_N(W, maskz_expand_epi##B)(SSC_M(W, B) k, SSC_T(W, i) a) {                   \
    return SSC_N(W, mask_expand_epi##B)(ssc_zero##W(), k, a);                                     \
  }
SSC_CX(512, 8)
SSC_W2(SSC_CX, 16)

// VBMI2 concatenated shifts. shld: (a << c) | (b >> (B - c)); shrd: (a >> c) | (b << (B - c)); c is taken modulo B. For
// c = 0 the second shift has a count of B, which yields zero, so the result is a.
#define SSC_SH(W, B)                                                                \
  SSI SSC_T(W, i) SSC_N(W, shldi_epi##B)(SSC_T(W, i) a, SSC_T(W, i) b, int c) {     \
    c &= B - 1;                                                                     \
    return ssc_or##W(SSC_N(W, slli_epi##B)(a, c), SSC_N(W, srli_epi##B)(b, B - c)); \
  }                                                                                 \
  SSI SSC_T(W, i) SSC_N(W, shrdi_epi##B)(SSC_T(W, i) a, SSC_T(W, i) b, int c) {     \
    c &= B - 1;                                                                     \
    return ssc_or##W(SSC_N(W, srli_epi##B)(a, c), SSC_N(W, slli_epi##B)(b, B - c)); \
  }
SSC_SH(512, 16)
SSC_MK2I(512, i, 16, shldi_epi16)
SSC_SH(512, 32)
SSC_SH(512, 64)
#endif

#ifdef SSC_VNNI
// VNNI dot products, accumulated in 32-bit lanes. ssc_dp4 sums the four products of unsigned bytes of a and signed
// bytes of b per lane; even and odd bytes are widened to 16 bits first, so that nothing saturates.
#define SSC_VN(W)                                                                                             \
  SSI SSC_T(W, i) ssc_dp4_##W(SSC_T(W, i) a, SSC_T(W, i) b) {                                                 \
    return SSC_N(W, add_epi32)(SSC_N(W, madd_epi16)(ssc_and##W(a, SSC_N(W, set1_epi16)(255)),                 \
                                                    SSC_N(W, srai_epi16)(SSC_N(W, slli_epi16)(b, 8), 8)),     \
                               SSC_N(W, madd_epi16)(SSC_N(W, srli_epi16)(a, 8), SSC_N(W, srai_epi16)(b, 8))); \
  }                                                                                                           \
  SSI SSC_T(W, i) SSC_N(W, dpbusd_epi32)(SSC_T(W, i) s, SSC_T(W, i) a, SSC_T(W, i) b) {                       \
    return SSC_N(W, add_epi32)(s, ssc_dp4_##W(a, b));                                                         \
  }                                                                                                           \
  SSI SSC_T(W, i) SSC_N(W, dpwssd_epi32)(SSC_T(W, i) s, SSC_T(W, i) a, SSC_T(W, i) b) {                       \
    return SSC_N(W, add_epi32)(s, SSC_N(W, madd_epi16)(a, b));                                                \
  }
SSC_VN(512)
SSC_VN(256)
SSC_VN(128)
SSC_MK3(512, i, 32, dpwssd_epi32, __m512i, __m512i)
#endif

// BITALG and VPOPCNTDQ: bits are counted by a table look-up per nibble (Mula, Kurz, Lemire, Comput J 61:111, 2018).
#if defined(SSC_BITALG) || defined(SSC_VPOPCNT)
// ssc_pc8: number of set bits in each byte; t holds the bit counts of 0..15, repeated in every 128-bit lane.
#define SSC_PC(W)                                                                                       \
  SSI SSC_T(W, i) ssc_pc8_##W(SSC_T(W, i) a) {                                                          \
    SSC_T(W, i)                                                                                         \
    m = SSC_N(W, set1_epi8)(15),                                                                        \
    t = SSC_N(W, unpacklo_epi64)(ssc_s64_##W(0x0302020102010100LL), ssc_s64_##W(0x0403030203020201LL)); \
    return SSC_N(W, add_epi8)(SSC_N(W, shuffle_epi8)(t, ssc_and##W(a, m)),                              \
                              SSC_N(W, shuffle_epi8)(t, ssc_and##W(SSC_N(W, srli_epi16)(a, 4), m)));    \
  }
SSC_PC(512)
SSC_PC(256)
#endif
#ifdef SSC_BITALG
// BITALG: popcnt_epi16 adds the byte counts in pairs.
#define SSC_BA(W)                                                                 \
  SSI SSC_T(W, i) SSC_N(W, popcnt_epi8)(SSC_T(W, i) a) { return ssc_pc8_##W(a); } \
  SSI SSC_T(W, i) SSC_N(W, popcnt_epi16)(SSC_T(W, i) a) {                         \
    return SSC_N(W, maddubs_epi16)(ssc_pc8_##W(a), SSC_N(W, set1_epi8)(1));       \
  }
SSC_BA(512)
#ifndef SSC_BASE
// g++ 14 declares the 256-bit calls in spite of the guard above, so these get other names.
#define _mm256_popcnt_epi8 ssc_popcnt256_8
#define _mm256_popcnt_epi16 ssc_popcnt256_16
#endif
SSC_BA(256)
#endif
#ifdef SSC_VPOPCNT
// VPOPCNTDQ: the byte counts are summed per 32-bit lane by two multiply-adds with ones.
SSI __m512i _mm512_popcnt_epi32(__m512i a) {
  return _mm512_madd_epi16(_mm512_maddubs_epi16(ssc_pc8_512(a), _mm512_set1_epi8(1)), _mm512_set1_epi16(1));
}
#endif

#ifdef SSC_GFNI
// Affine map over GF(2): bit j of the result is the parity of (byte 7 - j of the matrix m) & x; then c is XORed in.
SSI uint8_t ssc_gaff(uint64_t m, unsigned x, unsigned c) {
  unsigned r = 0;
  for (int j = 0; j < 8; j++) r |= (unsigned)__builtin_parity((m >> (8 * (7 - j))) & x & 255) << j;
  return (uint8_t)(r ^ c);
}

// GFNI, byte by byte; each 64-bit lane of b is the matrix for the 8 bytes of a there.
SSI __m512i _mm512_gf2p8affine_epi64_epi8(__m512i a, __m512i b, const int c) {
  ssc_u512 x, y;
  x.i = a;
  y.i = b;
  SSC_FOR (512, 8) x.u8[j] = ssc_gaff(y.u64[j >> 3], x.u8[j], c);
  return x.i;
}
#endif

// Faster forms where base AVX-512 is present (x86-64-v4).
#ifndef SSC_BASE
#include "simd_compat_v4.h"
#endif
#endif

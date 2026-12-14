// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd.h: the vector intrinsics used by the kernels, the macros that say which instruction sets a build has, and a few
// small helpers.
// Kernels are written once in plain AVX-512 intrinsics (F/BW/DQ/VL/CD/VBMI/VBMI2/VNNI/BITALG/VPOPCNTDQ/GFNI). Where the
// target lacks some of them, src/simd_compat.h supplies the same calls with the same results, more slowly.
// Running sums and maxima over the lanes by doubling steps, in whatever file they stand: Hillis & Steele 1986, Commun
// ACM 29:1170.

#pragma once
#ifndef SS_128  // with SS_128, simd128.h stands in for immintrin.h
#include <immintrin.h>
#endif
#include "dmath.h"

// SS_NATIVE = 1: the AVX-512 intrinsics are real instructions of the target, so inline assembly on zmm registers is
// allowed.
#if defined(__AVX512VBMI__) && defined(__AVX512VBMI2__) && defined(__AVX512VNNI__) && defined(__AVX512BW__) && \
    defined(__AVX512BF16__)
#define SS_NATIVE 1
#else
#define SS_NATIVE 0
#endif
// SS_V3 = 1: the 256-bit kernels are used (AVX2, FMA, BMI2 intrinsics; on the plain and arm targets through
// src/simd128.h). SS_AVX2 = 1: these are real instructions, so inline assembly on ymm registers is allowed.
#define SS_V3 (!SS_NATIVE)
#if SS_V3 && defined(__AVX2__) && !defined(SS_TARGET_PLAIN) && !defined(SS_TARGET_ARM)
#define SS_AVX2 1
#else
#define SS_AVX2 0
#endif
// SS_WIDE = 1 (target x86-64-v4 and nothing later): the most expensive of the 256-bit kernels have a 512-bit form that
// does without the byte permutes and dot products of later processors.
#if SS_AVX2 && defined(__AVX512BW__)
#define SS_WIDE 1
#else
#define SS_WIDE 0
#endif
// SS_NARROW = 1: selects 256-bit kernels that the SS_WIDE build does not use, because the 512-bit source serves it
// better.
#define SS_NARROW (SS_V3 && !SS_WIDE)
#if !SS_NATIVE && !defined(SS_SIMD_COMPAT_H)
#error "this target needs -include simd_compat.h"
#endif
// X86(a, b): a is a step written in x86-64 assembly, b the same step in C for other targets.
#ifdef __x86_64__
#define X86(a, ...) a
#else
#define X86(a, ...) __VA_ARGS__
#endif
// SS_HOLD(x): an empty asm that makes the compiler keep a 128- or 256-bit vector as it stands, in a vector register.
#ifndef SS_128
#define SS_HOLD(x) __asm__("" : "+v"(x))
#define SS_HOLDX(x) __asm__("" : "+x"(x))  // the same, in one of the first sixteen registers
#endif
// mask_bits(k): the mask of a comparison as an unsigned number. The explicit kmov avoids a fault of gcc 13.3, which may
// keep "unsigned m = mask" in a stack slot of which it writes only the low part.
#ifdef __AVX512DQ__
static inline __attribute__((always_inline)) unsigned mask_bits(__mmask16 k) {
  unsigned r;
  __asm__("kmovw %1, %0" : "=r"(r) : "k"(k));
  return r;
}

static inline __attribute__((always_inline)) unsigned mask_bits(__mmask8 k) {
  unsigned r;
  __asm__("kmovb %1, %0" : "=r"(r) : "k"(k));
  return r;
}
#else
static inline __attribute__((always_inline)) unsigned mask_bits(unsigned k) { return k; }
#endif
#if SS_NATIVE
// SS_PACK defines a zero-masking compress or expand that works in place, and the macros below route the intrinsics to
// it. On Zen 5 such an instruction waits for the old value of its target register; in place it waits for its source
// alone.
#define SS_PACK(name, ins, T, M)                                       \
  static inline __attribute__((always_inline)) T ss_##name(M k, T a) { \
    __asm__(ins " %0, %0%{%1%}%{z%}" : "+v"(a) : "Yk"(k));             \
    return a;                                                          \
  }
SS_PACK(c8, "vpcompressb", __m512i, __mmask64)
SS_PACK(c16, "vpcompressw", __m512i, __mmask32)
SS_PACK(c32, "vpcompressd", __m512i, __mmask16)
SS_PACK(c64, "vpcompressq", __m512i, __mmask8)
SS_PACK(cps, "vcompressps", __m512, __mmask16)
SS_PACK(h16, "vpcompressw", __m256i, __mmask16)
SS_PACK(e32, "vpexpandd", __m512i, __mmask16)
SS_PACK(q8, "vpcompressb", __m128i, __mmask16)
#define _mm512_maskz_compress_epi8 ss_c8
#define _mm512_maskz_compress_epi16 ss_c16
#define _mm512_maskz_compress_epi32 ss_c32
#define _mm512_maskz_compress_epi64 ss_c64
#define _mm512_maskz_compress_ps ss_cps
#define _mm256_maskz_compress_epi16 ss_h16
#define _mm512_maskz_expand_epi32 ss_e32
#define _mm_maskz_compress_epi8 ss_q8
#endif
// SS_ACC defines name(c, a, b), a dot product accumulated into c in place: inline asm if have = 1, else the intrinsic.
// With the intrinsics gcc 13 copies and spills the accumulators of tiled loops.
#define SS_ACC(name, ins, intr, have, TC, TA)                                                 \
  static inline __attribute__((always_inline)) void name(TC& c, TA a, TA b) {                 \
    SS_ACC_##have(__asm__(ins " %2, %1, %0" : "+v"(c) : "v"(a), "vm"(b)), c = intr(c, a, b)); \
  }
#define SS_ACC_1(x, y) x
#define SS_ACC_0(x, y) y
#ifdef __AVX512VNNI__
SS_ACC(dpbusd, "vpdpbusd", _mm512_dpbusd_epi32, 1, __m512i, __m512i)  // c += unsigned bytes of a . signed bytes of b
SS_ACC(dpwssd, "vpdpwssd", _mm512_dpwssd_epi32, 1, __m512i, __m512i)  // c += signed 16-bit a . signed 16-bit b
SS_ACC(dpwssds, "vpdpwssds", _mm512_dpwssds_epi32, 1, __m512i, __m512i)  // the same, with saturation
#else
SS_ACC(dpbusd, "", _mm512_dpbusd_epi32, 0, __m512i, __m512i)
SS_ACC(dpwssd, "", _mm512_dpwssd_epi32, 0, __m512i, __m512i)
SS_ACC(dpwssds, "", _mm512_dpwssds_epi32, 0, __m512i, __m512i)
#endif
// Reciprocal and reciprocal square root by exact division and root: the estimate instructions differ between
// processors.
static inline __attribute__((always_inline)) __m512 ss_rcp(__m512 a) { return _mm512_div_ps(_mm512_set1_ps(1), a); }

static inline __attribute__((always_inline)) __m512 ss_rsq(__m512 a) { return ss_rcp(_mm512_sqrt_ps(a)); }

// Result of ss_split(x): |x| = m * 2^e with m in [1, 2), e a whole number held as a float. ss_scale(a, n) gives a * 2^n
// for a near 1 and whole n. ss_split8 and ss_scale8 are the same on eight lanes.
struct SsSplit {
  __m512 m, e;
};

// Without AVX-512 the 256-bit forms work on the bit fields of an IEEE 754 float.
#if SS_NARROW
// Slow path of ss_split8, kept out of line: exponent and mantissa by the general calls.
static __attribute__((noinline, cold, const)) __m256 ss_odd_exp(__m256 x) { return _mm256_getexp_ps(x); }

static __attribute__((noinline, cold, const)) __m256 ss_odd_mant(__m256 x) {
  return _mm256_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero);
}

static inline __attribute__((always_inline)) void ss_split8(__m256 x, __m256& m, __m256& e) {
  const __m256i u = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
  // A lane whose exponent field is 0 or 255 (zero, denormal, infinity, NaN) sends the whole vector to the slow path:
  // adding 1 << 23 leaves field 0 under 1 << 24 and turns field 255 negative in the signed comparison.
  if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(
                           _mm256_set1_epi32(1 << 24), _mm256_add_epi32(u, _mm256_set1_epi32(1 << 23))))),
                       0)) {
    m = ss_odd_mant(x);
    e = ss_odd_exp(x);
    return;
  }
  // Normal numbers: the mantissa bits under the exponent of 1.0, and the exponent field less its bias of 127.
  m = _mm256_castsi256_ps(
      _mm256_or_si256(_mm256_and_si256(u, _mm256_set1_epi32(0x7fffff)), _mm256_set1_epi32(127 << 23)));
  e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(u, 23), _mm256_set1_epi32(127)));
}

// n is clamped to -250..250. Adding 1.5 * 2^23 + 254 leaves n + 254 in the low bits; shifted up by 23 this is the sum k
// of two biased exponent fields. h holds half of it, k - h the rest; a is multiplied by both powers of two, the first
// product being exact.
static inline __attribute__((always_inline)) __m256 ss_scale8(__m256 a, __m256 n) {
  const __m256i k = _mm256_slli_epi32(_mm256_castps_si256(_mm256_add_ps(
                                          _mm256_min_ps(_mm256_max_ps(n, _mm256_set1_ps(-250)), _mm256_set1_ps(250)),
                                          _mm256_set1_ps(0x1.8p23f + 254))),
                                      23),
                h = _mm256_and_si256(_mm256_srli_epi32(k, 1), _mm256_set1_epi32(255 << 23));
  return _mm256_mul_ps(_mm256_mul_ps(a, _mm256_castsi256_ps(h)), _mm256_castsi256_ps(_mm256_sub_epi32(k, h)));
}

static inline __attribute__((always_inline)) SsSplit ss_split(__m512 x) {
  __m256 m[2], e[2];
  ss_split8(_mm512_castps512_ps256(x), m[0], e[0]);
  ss_split8(_mm512_extractf32x8_ps(x, 1), m[1], e[1]);
  return {_mm512_insertf32x8(_mm512_castps256_ps512(m[0]), m[1], 1),
          _mm512_insertf32x8(_mm512_castps256_ps512(e[0]), e[1], 1)};
}

static inline __attribute__((always_inline)) __m512 ss_scale(__m512 a, __m512 n) {
  return _mm512_insertf32x8(_mm512_castps256_ps512(ss_scale8(_mm512_castps512_ps256(a), _mm512_castps512_ps256(n))),
                            ss_scale8(_mm512_extractf32x8_ps(a, 1), _mm512_extractf32x8_ps(n, 1)), 1);
}
#else
static inline __attribute__((always_inline)) SsSplit ss_split(__m512 x) {
  return {_mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero), _mm512_getexp_ps(x)};
}

static inline __attribute__((always_inline)) __m512 ss_scale(__m512 a, __m512 n) { return _mm512_scalef_ps(a, n); }
#endif
// ss_apart(u, v) = (sqrt u - sqrt v)^2 as u + v - SS_TWO * sqrt(u v), with a single root. SS_TWO is 2 less four steps
// of a float, so that the result stays above 0 whatever the rounding.
constexpr float SS_TWO = 2 - 0x1p-21f;

static inline __attribute__((always_inline)) __m512 ss_apart(__m512 u, __m512 v) {
  return _mm512_fnmadd_ps(_mm512_sqrt_ps(_mm512_mul_ps(u, v)), _mm512_set1_ps(SS_TWO), _mm512_add_ps(u, v));
}

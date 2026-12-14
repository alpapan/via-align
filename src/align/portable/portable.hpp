// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// portable.hpp: forced into every source file of the aligner (-include), so that all machines compute the same numbers.
// -DSTAND_IN_PLAIN switches all processor-specific code off, for testing.
#pragma once
#if defined(STAND_IN_PLAIN) || !defined(__SSE4_2__)
#undef __SSE3__   // keeps <random> from including SSE headers that clash with the stand-in
#endif
// Standard headers come first: the names redefined below must not reach them.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <random>
#include "exact_math.hpp"
#if defined(__APPLE__) || defined(PORTABLE_TRY_MACOS)
#include "macos.hpp"
#endif

#if defined(__AVX2__) && defined(__FMA__) && !defined(STAND_IN_PLAIN)
#include <immintrin.h>
#else
#define PORTABLE_STAND_IN 1
#include "stand_in.hpp"
#endif
#include "strict_io.hpp"

#if __SIZEOF_POINTER__ != 8 || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__ || (__FLT_EVAL_METHOD__ != 0 && __FLT_EVAL_METHOD__ != 16)
#error "The aligner needs a 64-bit little-endian processor."
#endif
#if defined(__FAST_MATH__) || __FINITE_MATH_ONLY__ || defined(__ASSOCIATIVE_MATH__) || defined(__RECIPROCAL_MATH__) || defined(__NO_SIGNED_ZEROS__)
#error "Build without -ffast-math, -Ofast, -ffinite-math-only and -funsafe-math-optimizations: they change the results."
#endif
static_assert(char(-1) < 0, "Build with -fsigned-char.");

// With the stand-in the processor check of io_cpu.cpp always passes.
#ifdef PORTABLE_STAND_IN
#define __builtin_cpu_init() ((void)0)
#define __builtin_cpu_supports(name) 1
#endif

// The C library's exp, log and pow can differ in the last bit from one system to another, so those of exact_math.hpp are used.
namespace std {
using portable::exact_exp; using portable::exact_log; using portable::exact_log2; using portable::exact_pow;
}
#define exp(x) exact_exp(x)
#define log(x) exact_log(x)
#define log2(x) exact_log2(x)
#define pow(x, y) exact_pow(x, y)

// The processor's estimates of 1 / x and 1 / sqrt(x) differ between makers, so a true division and root are used.
#define PORTABLE_INLINE static inline __attribute__((always_inline))
PORTABLE_INLINE __m256 portable_rcp(__m256 x) { return _mm256_div_ps(_mm256_set1_ps(1.0f), x); }
PORTABLE_INLINE __m256 portable_rsqrt(__m256 x) { return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(x)); }
#define _mm256_rcp_ps(x) portable_rcp(x)
#define _mm256_rsqrt_ps(x) portable_rsqrt(x)

#if !defined(__x86_64__)
// Turning a float that an int32 can't hold into an int32 gives 0x80000000 on x86; other processors are made to do the same.
template <class To, class From> PORTABLE_INLINE To portable_convert(From v) {
    if constexpr (std::is_same<std::decay_t<decltype(v[0])>, float>::value && std::is_integral<std::decay_t<decltype(To{}[0])>>::value) {
        static_assert(sizeof(From) == 32 && sizeof(To) == 32, "only eight floats to eight int32 is provided");
        return (To)_mm256_cvttps_epi32((__m256)v);
    } else return __builtin_convertvector(v, To);
}
#define __builtin_convertvector(v, To) portable_convert<To>(v)
#endif

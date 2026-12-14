// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// stand_in.hpp: the AVX2 and FMA intrinsics that the aligner uses, for processors that lack them.
// A 256-bit operation is made of two 128-bit ones. Each gives the bits that the x86 instruction gives,
// except that a NaN made by arithmetic may be another NaN.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
// BY(neon, plain) takes the first form on ARM64 and the second elsewhere.
#if defined(__aarch64__) && !defined(STAND_IN_PLAIN)
#include <arm_neon.h>
#define STAND_IN_NEON 1
#define BY(neon, plain) (neon)
#else
#define BY(neon, plain) (plain)
#endif

#define FN static inline __attribute__((always_inline))
namespace portable {
#define LANES(name, type) typedef type name __attribute__((vector_size(16)));
LANES(i8x16, int8_t) LANES(u8x16, uint8_t) LANES(i16x8, int16_t) LANES(u16x8, uint16_t) LANES(i32x4, int32_t) LANES(u32x4, uint32_t)
LANES(i64x2, int64_t) LANES(u64x2, uint64_t) LANES(f32x4, float) LANES(f64x2, double)
#undef LANES
// A register of so many bytes with lanes of type E. Intel's types are made of these, with leave to alias any memory.
template <class E, int bytes> using reg [[gnu::vector_size(bytes)]] = E;
template <class V> FN auto first(V v) { return v[0]; }
FN int held(int x, int least, int most) { return x < least ? least : x > most ? most : x; }
FN int held16(int x) { return held(x, -32768, 32767); }
}
// PICK: the lanes of a and then b, as lanes of type T, at the given places. EACH: a vector of type T whose lane k is the expression.
#define PICK(T, a, b, ...) (decltype(+a)) __builtin_shuffle((portable::T)a, (portable::T)b, portable::T{__VA_ARGS__})
#define EACH(T, expr) [&]() __attribute__((always_inline)) { T r; for (int k = 0; k < int(16 / sizeof r[0]); ++k) r[k] = expr; return r; }()
// OP, FOP: a 128-bit intrinsic of two operands a and b, seen as lanes of type T or as floats.
#define OP(name, T, expr) FN __m128i _mm_##name(__m128i x, __m128i y) { using namespace portable; const T a = (T)x, b = (T)y; return (__m128i)(expr); }
#define FOP(name, expr) FN __m128 _mm_##name(__m128 a, __m128 b) { using namespace portable; return (__m128)(expr); }

namespace portable {
// Sixteen bytes of a followed by b, from byte n on (0 <= n <= 16).
template <int n, class V> FN V bytes_from(V a, V b) {
    return PICK(u8x16, a, b, n, n + 1, n + 2, n + 3, n + 4, n + 5, n + 6, n + 7, n + 8, n + 9, n + 10, n + 11, n + 12, n + 13, n + 14, n + 15);
}
}
#if defined(__SSE2__) && !defined(STAND_IN_PLAIN)
#include <emmintrin.h>
#else
#include "stand_in_sse2.hpp"
#endif
#if defined(__SSE4_2__) && !defined(STAND_IN_PLAIN)
#include <nmmintrin.h>
#else
#include "stand_in_sse4.hpp"
#endif
#include "stand_in_avx2.hpp"
#undef BY
#undef FN
#undef PICK
#undef EACH
#undef OP
#undef FOP

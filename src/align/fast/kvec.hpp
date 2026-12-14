// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Thin portable SIMD layer: fixed-width float and int32 vectors built on GCC vector extensions, with x86 intrinsics.
// The width W is 8 lanes (AVX2 with FMA). load and store always touch W elements, so buffers walked in steps of W need
// padding up to a multiple of W.

#pragma once
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace kern {
constexpr int W = 8;  // number of 32-bit lanes in one vector

// Register types with W lanes: float, signed and unsigned 32-bit integer. Casts between them reinterpret the bits; use
// __builtin_convertvector to convert values.
typedef float vf __attribute__((vector_size(W * 4)));
typedef int32_t vi __attribute__((vector_size(W * 4)));
typedef uint32_t vu __attribute__((vector_size(W * 4)));

// Memory access types: same layout, but valid at any 4-byte aligned address and exempt from strict aliasing.
typedef float vfu __attribute__((vector_size(W * 4), aligned(4), may_alias));
typedef int32_t viu __attribute__((vector_size(W * 4), aligned(4), may_alias));

// Forces inlining, so that the helpers cost no call even in unoptimised or very large functions.
#define KERN_INLINE static inline __attribute__((always_inline))

// Unaligned load and store of W consecutive floats at p.
KERN_INLINE vf load(const float* p) { return *(const vfu*)p; }
KERN_INLINE void store(float* p, vf v) { *(vfu*)p = v; }

// Broadcasts x to all lanes.
KERN_INLINE vf all(float x) { return (vf)_mm256_set1_ps(x); }

// Absolute value per lane, by clearing the sign bit.
KERN_INLINE vf vabs(vf v) { return (vf)((vi)v & 0x7fffffff); }

// fma gives a*b + c and fnma gives c - a*b, per lane, with a single rounding.
KERN_INLINE vf fma(vf a, vf b, vf c) { return (vf)_mm256_fmadd_ps((__m256)a, (__m256)b, (__m256)c); }
KERN_INLINE vf fnma(vf a, vf b, vf c) { return (vf)_mm256_fnmadd_ps((__m256)a, (__m256)b, (__m256)c); }

// 1/a and 1/sqrt(a). portable.hpp replaces the processor's estimates by a true division and root.
KERN_INLINE vf rcp(vf a) { return (vf)_mm256_rcp_ps((__m256)a); }
KERN_INLINE vf rsqrt(vf a) { return (vf)_mm256_rsqrt_ps((__m256)a); }

// Minimum and maximum per lane, with the semantics of the x86 instructions: b is returned if either operand is NaN.
KERN_INLINE vf vmin(vf a, vf b) { return (vf)_mm256_min_ps((__m256)a, (__m256)b); }
KERN_INLINE vf vmax(vf a, vf b) { return (vf)_mm256_max_ps((__m256)a, (__m256)b); }

// Sum of all lanes, added in a fixed order.
KERN_INLINE float hsum(vf v) {
    // Folds the upper half onto the lower half, three times: 8 to 4 to 2 to 1 lanes.
    __m128 s = _mm_add_ps(_mm256_castps256_ps128((__m256)v), _mm256_extractf128_ps((__m256)v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

// Packs the sign bit of each lane into the low W bits of the result, lane 0 in bit 0. Intended for comparison results,
// whose lanes are 0 or -1.
KERN_INLINE unsigned bits(vi m) { return (unsigned)_mm256_movemask_ps((__m256)m); }

// Correctly rounded square root per lane.
KERN_INLINE vf vsqrt(vf v) { return (vf)_mm256_sqrt_ps((__m256)v); }

// Smallest lane: hmin of floats (the halving scheme of hsum), imin of int32. imax gives the largest int32.
KERN_INLINE float hmin(vf v) {
    __m128 s = _mm_min_ps(_mm256_castps256_ps128((__m256)v), _mm256_extractf128_ps((__m256)v, 1));
    s = _mm_min_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_min_ss(s, _mm_shuffle_ps(s, s, 1)));
}
KERN_INLINE int imin(vi v) {
    int x = v[0];
    for (int l = 1; l < W; ++l) x = v[l] < x ? v[l] : x;
    return x;
}
KERN_INLINE int imax(vi v) {
    int x = v[0];
    for (int l = 1; l < W; ++l) x = v[l] > x ? v[l] : x;
    return x;
}

// True if at least one lane of m has its sign bit set.
KERN_INLINE bool any(vi m) { return bits(m) != 0; }

// Lane indices.
alignas(64) inline constexpr int32_t LANE[W] = {0, 1, 2, 3, 4, 5, 6, 7};

// Returns the vector {0, 1, ..., W-1}, for example to turn a base index into per-lane indices.
KERN_INLINE vi lanes() { return *(const viu*)LANE; }
}  // namespace kern

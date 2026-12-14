// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// apart_sse2.h: ss_apart() of simd.h for plain x86-64, where only the sign and the exponent of the result are read.
// SS_TWO is 2 - 2^-21, so the result is (sum - 2 root) + root / 2^21. Two roundings may move it by one step of its last
// digit; that changes the exponent only beside a power of two, and there the fused form is taken.

#pragma once
#include "s2_more.h"

namespace s2 {
// The bits of u + v - SS_TWO * sqrt(u v) for eight lanes. Sign and exponent are exact for sizes from 2 to 2^64, and no
// result passes into that range or out of it.
S2_IN __m256i apart(__m256 u, __m256 v) {
  static_assert(SS_TWO == 2 - 0x1p-21f, "as split below");
  const __m256 root = _mm256_sqrt_ps(_mm256_mul_ps(u, v)), sum = _mm256_add_ps(u, v);
  auto four = [](__m128 root, __m128 sum) { return (Q)(sum - (root + root) + root * _mm_set1_ps(0x1p-21f)); };
  auto edge = [](Q x) { return _mm_cmpeq_epi32(both(add(x, d32(2)), d32(0x607ffffc)), d32(0x40000000)); };
  const Q lo = four(root.lo, sum.lo), hi = four(root.hi, sum.hi);
  if (__builtin_expect(_mm_movemask_epi8(either(edge(lo), edge(hi))), 0))
    return _mm256_castps_si256(_mm256_fnmadd_ps(root, _mm256_set1_ps(SS_TWO), sum));
  return s128_mki(lo, hi);
}

// The upper word of each 32-bit lane in both its words.
S2_IN Q upper(Q x) { return _mm_shufflehi_epi16(_mm_shufflelo_epi16(x, 0xf5), 0xf5); }
}  // namespace s2

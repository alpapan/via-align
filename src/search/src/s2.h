// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// s2.h: short names for the 128-bit integer operations of the kernels written for plain SSE2 (*_sse2.h), and table
// look-ups through memory, since SSE2 has no byte shuffle.

#pragma once
#include "v3.h"

namespace s2 {
typedef __m128i X;
#define S2_IN static inline __attribute__((always_inline))

// ld, st: load and store at a 16-byte aligned address; lu, su: at any address.
S2_IN X ld(const void* p) { return _mm_load_si128((const X*)p); }

S2_IN X lu(const void* p) { return _mm_loadu_si128((const X*)p); }

S2_IN void st(void* p, X x) { _mm_store_si128((X*)p, x); }

S2_IN void su(void* p, X x) { _mm_storeu_si128((X*)p, x); }

// d32, w16, b8: x in every 32-bit, 16-bit or 8-bit lane; bd: the four bytes at p in every 32-bit lane.
S2_IN X d32(int x) { return _mm_set1_epi32(x); }

S2_IN X w16(int x) { return _mm_set1_epi16(x); }

S2_IN X b8(int x) { return _mm_set1_epi8(x); }

S2_IN X zero() { return _mm_setzero_si128(); }

S2_IN X bd(const void* p) { return d32(s128_get<int32_t>(p)); }

S2_IN X add(X a, X b) { return _mm_add_epi32(a, b); }

S2_IN X sub(X a, X b) { return _mm_sub_epi32(a, b); }

// The larger of two 32-bit lanes. NORMAL: both lie from 0 to 0x7f7fffff, where the order of the numbers is that of the
// floats with the same bits, so that one instruction does.
template <bool NORMAL> S2_IN X most(X a, X b) {
  return NORMAL ? (X)_mm_max_ps((__m128)a, (__m128)b) : _mm_max_epi32(a, b);
}

// Lanes picked from a (the low two) and b (the high two) by the fields of C.
template <int C> S2_IN X mix(X a, X b) { return (X)_mm_shuffle_ps((__m128)a, (__m128)b, C); }

// v[r]: byte r of the four at p, in every byte.
S2_IN void spread(const void* p, X* v) {
  X x = _mm_cvtsi32_si128(s128_get<int32_t>(p));
  x = _mm_unpacklo_epi8(x, x);
  x = _mm_unpacklo_epi16(x, x);
  v[0] = _mm_shuffle_epi32(x, 0);
  v[1] = _mm_shuffle_epi32(x, 0x55);
  v[2] = _mm_shuffle_epi32(x, 0xaa);
  v[3] = _mm_shuffle_epi32(x, 0xff);
}

// The number of set bits of every byte.
inline const struct alignas(64) Ones {
  uint8_t in[256];

  Ones() : in() {
    for (int m = 1; m < 256; m++) in[m] = in[m >> 1] + (m & 1);
  }
} ONES;

// Eight words from the table t; word k is read at t + SCALE x the 16-bit number at p + 2 k. These numbers should have
// been stored a while ago. Four bytes are read for the first word.
template <int SCALE, int N = 8> S2_IN X words_at(const void* t, const void* p) {
  auto at = [&](int k) S128_M { return (const char*)t + SCALE * (size_t)s128_get<uint16_t>((const char*)p + 2 * k); };
  X x = _mm_cvtsi32_si128(s128_get<int32_t>(at(0)));
  v3::each<N - 1>([&](auto k) S128_M { x = _mm_insert_epi16(x, s128_get<uint16_t>(at(k + 1)), k + 1); });
  return x;
}

// A byte table of N entries (at most 128) that is read for two bytes at once: at[i + 256 j] = t[i] + 256 t[j].
template <int N> struct Twice {
  alignas(64) uint16_t at[256 * N];

  void fill(const uint8_t* t) {
    alignas(16) uint8_t u[128] = {};
    memcpy(u, t, N);
    for (int j = 0; j < N; j++)
      for (int i = 0; i < N; i += 16)
        st(at + 256 * j + i, _mm_unpacklo_epi8(ld(u + i), b8(u[j]))),
            st(at + 256 * j + i + 8, _mm_unpackhi_epi8(ld(u + i), b8(u[j])));
  }

  // The entries for the sixteen bytes at p.
  S128_M X operator()(const void* p) const { return words_at<2>(at, p); }
};
}

// Using-declarations that bring these names into the scope of a kernel.
#define S2_NAMES  \
  using s2::X;    \
  using s2::ld;   \
  using s2::lu;   \
  using s2::st;   \
  using s2::su;   \
  using s2::d32;  \
  using s2::w16;  \
  using s2::b8;   \
  using s2::zero; \
  using s2::bd;   \
  using s2::add;  \
  using s2::sub;  \
  using s2::most; \
  using s2::mix;  \
  using s2::spread;

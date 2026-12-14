// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// v3.h: short names for the 256-bit integer vector operations used by the polish (refinement) kernels such as swp2.h
// and xs2.h.
// Y is one 256-bit register. Unless a name says otherwise, arithmetic and comparisons work on eight signed 32-bit
// lanes.
// The file also holds small tables and helpers for compacting selected lanes and for byte table lookups of more than
// sixteen entries.

#pragma once
#include "simd.h"
#include <cstdint>
#include <type_traits>

namespace v3 {
typedef __m256i Y;
#define V3_IN static inline __attribute__((always_inline))

// ld, st: load and store at a 32-byte aligned address; lu, su: the same at any address.
V3_IN Y ld(const void* p) { return _mm256_load_si256((const Y*)p); }

V3_IN Y lu(const void* p) { return _mm256_loadu_si256((const Y*)p); }

V3_IN void st(void* p, Y x) { _mm256_store_si256((Y*)p, x); }

V3_IN void su(void* p, Y x) { _mm256_storeu_si256((Y*)p, x); }

// Returns x unchanged. On AVX2 builds the empty asm forces x into a register, so that the compiler does not reload it
// from memory at every use.
V3_IN Y held(Y x) {
#if SS_AVX2
  asm("" : "+x"(x));
#endif
  return x;
}

// d32, w16, b8: the value x in every 32-bit, 16-bit or 8-bit lane.
V3_IN Y d32(int x) { return _mm256_set1_epi32(x); }

V3_IN Y w16(int x) { return _mm256_set1_epi16(x); }

V3_IN Y b8(int x) { return _mm256_set1_epi8(x); }

V3_IN Y zero() { return _mm256_setzero_si256(); }

// bd, bw: the 4 or 2 bytes at p (any alignment) in every 32-bit or 16-bit lane.
V3_IN Y bd(const void* p) {
  int32_t x;
  __builtin_memcpy(&x, p, 4);
  return _mm256_set1_epi32(x);
}

V3_IN Y bw(const void* p) {
  int16_t x;
  __builtin_memcpy(&x, p, 2);
  return _mm256_set1_epi16(x);
}

// The sixteen bytes at p (any alignment) in both 128-bit halves.
V3_IN Y bq(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)p)); }

V3_IN Y add(Y a, Y b) { return _mm256_add_epi32(a, b); }

V3_IN Y sub(Y a, Y b) { return _mm256_sub_epi32(a, b); }

// most, least: signed maximum and minimum of each 32-bit lane; over: all ones in the lanes where a > b (signed).
V3_IN Y most(Y a, Y b) { return _mm256_max_epi32(a, b); }

V3_IN Y least(Y a, Y b) { return _mm256_min_epi32(a, b); }

V3_IN Y over(Y a, Y b) { return _mm256_cmpgt_epi32(a, b); }

V3_IN Y both(Y a, Y b) { return _mm256_and_si256(a, b); }

V3_IN Y either(Y a, Y b) { return _mm256_or_si256(a, b); }

V3_IN Y other(Y a, Y b) { return _mm256_xor_si256(a, b); }  // bitwise exclusive or

V3_IN Y but(Y a, Y b) { return _mm256_andnot_si256(b, a); }  // a and not b

// byte of b where the top bit of m's byte is set, else of a
V3_IN Y pick(Y a, Y b, Y m) { return _mm256_blendv_epi8(a, b, m); }

// Byte lookup within each 128-bit half: the low four bits of a byte of i pick a byte of t; a set top bit gives 0.
V3_IN Y look(Y t, Y i) { return _mm256_shuffle_epi8(t, i); }

// Products of signed 16-bit lanes, neighbouring pairs summed into 32-bit lanes.
V3_IN Y dot(Y a, Y b) { return _mm256_madd_epi16(a, b); }

// sign bits of the eight 32-bit lanes, lane 0 in bit 0
V3_IN unsigned signs(Y m) { return _mm256_movemask_ps(_mm256_castsi256_ps(m)); }

// at[m]: the positions of the set bits of the byte m, in rising order, then zeros. Lane indices for packed().
inline const struct alignas(64) Places {
  uint8_t at[256][8];

  Places() : at() {
    for (int m = 0; m < 256; m++)
      for (int i = 0, n = 0; i < 8; i++)
        if (m >> i & 1) at[m][n++] = i;
  }
} PLACES;

// at[m]: byte shuffle indices that bring the 16-bit words at the set bits of the byte m to the front, then zeros.
inline const struct alignas(64) Words {
  uint8_t at[256][16];

  Words() : at() {
    for (int m = 0; m < 256; m++)
      for (int i = 0, n = 0; i < 8; i++)
        if (m >> i & 1) at[m][n++] = 2 * i, at[m][n++] = 2 * i + 1;
  }
} WORDS;

// Stores the 16-bit words of x selected by the eight bits of m at p, compacted in order. Sixteen bytes are always
// written; those behind the selected words are filler.
V3_IN void words(void* p, __m128i x, unsigned m) {
  _mm_storeu_si128((__m128i*)p, _mm_shuffle_epi8(x, _mm_load_si128((const __m128i*)WORDS.at[m])));
}

// The same for the sixteen words of x and sixteen bits of m; returns how many were selected. Up to sixteen bytes behind
// the words selected from the low half are written.
V3_IN int words(uint16_t* p, Y x, unsigned m) {
  const int n = __builtin_popcount(m & 255);
  words(p, _mm256_castsi256_si128(x), m & 255);
  words(p + n, _mm256_extracti128_si256(x, 1), m >> 8);
  return n + __builtin_popcount(m >> 8);
}

// One bit for each of the sixteen 16-bit lanes of m, lane 0 in bit 0: the sign of the lane.
V3_IN unsigned signs16(Y m) {
  return _mm_movemask_epi8(_mm_packs_epi16(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1)));
}

// Sixteen bytes from p in the low half and sixteen from q in the high half (any alignment).
V3_IN Y two(const void* p, const void* q) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p)),
                                 _mm_loadu_si128((const __m128i*)q), 1);
}

// Lookup in a byte table t of 16 N entries. chain() prepares the table in c, chained<N>() returns t[i] for every byte
// of i; all indices must be under 16 N. On NEON the table is copied as it is and looked up directly.
#ifdef S128_MAC
static inline void chain(uint8_t (*c)[32], const uint8_t* t, int n) { __builtin_memcpy(c, t, 16 * n); }

template <int N> V3_IN Y chained(const uint8_t (*c)[32], Y i) { return s128_table<N>(c)(i); }
#else
// Row k of c holds entries 16k to 16k + 15 of t, in both halves, xored with the sixteen entries before them (row 0:
// plain).
static inline void chain(uint8_t (*c)[32], const uint8_t* t, int n) {
  for (int k = 0; k < n; k++)
    for (int i = 0; i < 32; i++) c[k][i] = t[16 * k + (i & 15)] ^ (k ? t[16 * k - 16 + (i & 15)] : 0);
}

// Each round takes 16 off the index. Rows beyond the right one see a negative index and give 0; of the rows up to it,
// which all read the same low four bits, the xor leaves the entry of the right one.
template <int N> V3_IN Y chained(const uint8_t (*c)[32], Y i) {
  Y r = look(ld(c[0]), i);
#pragma GCC unroll 8
  for (int k = 1; k < N; k++) i = _mm256_sub_epi8(i, b8(16)), r = other(r, look(ld(c[k]), i));
  return r;
}
#endif
// The 32-bit lanes of x selected by the eight bits of m come first, in order; the other lanes repeat lane 0.
V3_IN Y packed(Y x, unsigned m) {
  return _mm256_permutevar8x32_epi32(x, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)PLACES.at[m])));
}

// Calls f with std::integral_constant<int, k> for k = 0 to N - 1: a loop unrolled at compile time.
template <int N, class F> V3_IN void each(F&& f) {
  if constexpr (N > 0) {
    each<N - 1>(f);
    f(std::integral_constant<int, N - 1>());
  }
}
}

// Using-declarations that bring these names into the scope of a kernel (held and each are not among them).
#define V3_NAMES     \
  using v3::Y;       \
  using v3::ld;      \
  using v3::lu;      \
  using v3::st;      \
  using v3::su;      \
  using v3::d32;     \
  using v3::w16;     \
  using v3::b8;      \
  using v3::zero;    \
  using v3::bd;      \
  using v3::bw;      \
  using v3::bq;      \
  using v3::add;     \
  using v3::sub;     \
  using v3::most;    \
  using v3::least;   \
  using v3::over;    \
  using v3::both;    \
  using v3::either;  \
  using v3::other;   \
  using v3::but;     \
  using v3::pick;    \
  using v3::look;    \
  using v3::dot;     \
  using v3::signs;   \
  using v3::packed;  \
  using v3::words;   \
  using v3::signs16; \
  using v3::two;     \
  using v3::chain;   \
  using v3::chained;

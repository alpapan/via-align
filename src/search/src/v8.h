// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// v8.h: small helpers for the 256-bit kernels of the seed search, the selection and many later steps.
// A vector Y holds eight 32-bit lanes. A mask is a vector whose lanes are all ones or all zeros. The same mask as an
// integer has bit j for lane j.

#pragma once
#include "simd.h"
#include <cstdint>
#include <cstring>

namespace v8 {
typedef __m256i Y;  // eight 32-bit integer lanes (all16: sixteen 16-bit lanes)
#define V8 static inline __attribute__((always_inline))

// A counting loop over i in [0, n) that the compiler is asked to unroll (up to 32 times).
#define V8_ALL(i, n) _Pragma("GCC unroll 32") for (int i = 0; i < (n); i++)

// Unaligned load (ld) and store (st) of 32 bytes.
V8 Y ld(const void* p) { return _mm256_loadu_si256((const Y*)p); }

V8 void st(void* p, Y x) { _mm256_storeu_si256((Y*)p, x); }

// Optimisation barrier on a vector: the value is computed here, so a sum keeps the order in which it is written.
// Without it gcc collects the terms first and spills them. No effect outside the AVX2 build.
V8 Y here(Y x) {
#if SS_AVX2
  asm volatile("" : "+x"(x));
#endif
  return x;
}

// Optimisation barrier on a pointer: keeps a short copy loop a loop, where gcc would otherwise call the C library.
template <class T> V8 T* loop(T* p) {
  asm("" : "+r"(p));
  return p;
}

// Copies n bytes in steps of 64: up to 63 bytes behind the n are read and written too, so both buffers need that room.
V8 void spill(void* to, const void* from, long n) {
  for (long k = 0; k < n; k += 64) {
    char* p = loop((char*)to + k);
    const Y a = ld((const char*)from + k), b = ld((const char*)from + k + 32);
    st(p, a);
    st(p + 32, b);
  }
}

V8 Y all(int x) { return _mm256_set1_epi32(x); }

V8 Y all16(int x) { return _mm256_set1_epi16((short)x); }

// The 32-bit word at p (any alignment) in all eight lanes.
V8 Y bc(const void* p) {
  int32_t x;
  memcpy(&x, p, 4);
  return _mm256_set1_epi32(x);
}

V8 Y nil() { return _mm256_setzero_si256(); }

V8 Y iota() { return _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); }

V8 Y add(Y a, Y b) { return _mm256_add_epi32(a, b); }

V8 Y sub(Y a, Y b) { return _mm256_sub_epi32(a, b); }

V8 Y most(Y a, Y b) { return _mm256_max_epi32(a, b); }

V8 Y least(Y a, Y b) { return _mm256_min_epi32(a, b); }

V8 Y both(Y a, Y b) { return _mm256_and_si256(a, b); }

V8 Y any(Y a, Y b) { return _mm256_or_si256(a, b); }

V8 Y but(Y a, Y no) { return _mm256_andnot_si256(no, a); }  // a and not no

V8 Y over(Y a, Y b) { return _mm256_cmpgt_epi32(a, b); }  // mask of the lanes with a > b, signed

V8 Y same(Y a, Y b) { return _mm256_cmpeq_epi32(a, b); }

// Per lane: yes where the mask k is set, else no. Each lane of k must be all ones or all zeros.
V8 Y pick(Y k, Y yes, Y no) { return _mm256_blendv_epi8(no, yes, k); }

// The same choice bit by bit: k may be any bit pattern.
V8 Y mix(Y k, Y yes, Y no) { return any(both(yes, k), but(no, k)); }

// Mask to integer: bit j is the top bit of lane j.
V8 unsigned bits(Y k) { return _mm256_movemask_ps(_mm256_castsi256_ps(k)); }

// Mask of the first n lanes.
V8 Y upto(int n) { return over(all(n), iota()); }

// Integer to mask: lane j is set where bit j of k (0 to 255) is set. Inverse of bits().
V8 Y lanes(unsigned k) {
  const Y b = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  return same(both(all(k), b), b);
}

// The 16 bytes at p in both halves of the vector.
V8 Y twice(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)p)); }

// 16 bytes from lo in the low half, 16 bytes from hi in the high half. Built with a blend, which can issue on any
// vector port, where an insert has only one.
V8 Y halves(const void* lo, const void* hi) {
  return _mm256_blend_epi32(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)lo)), twice(hi), 0xf0);
}

V8 __m256 real(Y x) { return _mm256_cvtepi32_ps(x); }  // lanes converted from int32 to float

// Gather: lane k is the 32-bit word at byte offset by * i[k] from p. Done with eight single loads, not the gather
// instruction.
V8 Y fetch(const void* p, const uint32_t* i, int by = 4) {
  auto at = [&](int k) {
    int32_t x;
    memcpy(&x, (const char*)p + (size_t)by * i[k], 4);
    return x;
  };
  return _mm256_setr_epi32(at(0), at(1), at(2), at(3), at(4), at(5), at(6), at(7));
}

// Permutation tables indexed by an 8-bit lane mask k, one byte per lane. Byte n of to[k] is the lane of the n-th set
// bit (packs the set lanes side by side). Byte j of fro[k] is the rank of set lane j (puts them back). Other bytes are
// 0.
struct Ways {
  uint64_t to[256], fro[256];
};

constexpr Ways ways() {
  Ways w{};
  for (int k = 0; k < 256; k++)
    for (int j = 0, n = 0; j < 8; j++)
      if (k >> j & 1) w.to[k] |= (uint64_t)j << 8 * n, w.fro[k] |= (uint64_t)n << 8 * j, n++;
  return w;
}

alignas(64) inline constexpr Ways WAYS = ways();

// Widens the eight bytes of one table entry to the eight lane indices that by() takes.
V8 Y way(const uint64_t* t) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)t)); }

// by(x, close(k)) moves the lanes of x whose bits are set in k to the front, in order.
V8 Y close(unsigned k) { return way(WAYS.to + k); }

// by(x, open(k)) moves the first lanes of x back to the lanes whose bits are set in k; other lanes get lane 0.
V8 Y open(unsigned k) { return way(WAYS.fro + k); }

V8 Y by(Y x, Y at) { return _mm256_permutevar8x32_epi32(x, at); }  // lane j of the result is lane at[j] of x

// Reduces eight vectors at once: lane k of the result is f folded over the eight lanes of a[k], for example a sum or a
// maximum. f takes two vectors and works lane by lane; the order of the terms is not kept. a[0..3] are overwritten.
template <class F> V8 Y fold(Y* a, F f) {
  V8_ALL (k, 4) a[k] = f(_mm256_unpacklo_epi32(a[2 * k], a[2 * k + 1]), _mm256_unpackhi_epi32(a[2 * k], a[2 * k + 1]));
  V8_ALL (k, 2) a[k] = f(_mm256_unpacklo_epi64(a[2 * k], a[2 * k + 1]), _mm256_unpackhi_epi64(a[2 * k], a[2 * k + 1]));
  return f(_mm256_permute2x128_si256(a[0], a[1], 0x20), _mm256_permute2x128_si256(a[0], a[1], 0x31));
}
}  // namespace v8

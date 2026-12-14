// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// s2_more.h: further short names and table look-ups for the kernels written for plain SSE2 (*_sse2.h).
// A look-up reads a table in memory entry by entry. The indices are best stored one pass ahead: a narrow load from a
// vector that was just stored has to wait for it.

#pragma once
#include "s2.h"

namespace s2 {
typedef X Q;  // for the kernels in which X names something else

S2_IN Q both(Q a, Q b) { return _mm_and_si128(a, b); }

S2_IN Q either(Q a, Q b) { return _mm_or_si128(a, b); }

S2_IN Q but(Q a, Q b) { return _mm_andnot_si128(b, a); }  // a and not b

// b where the mask m is set, else a.
S2_IN Q pick(Q a, Q b, Q m) { return either(both(m, b), but(a, m)); }

S2_IN Q add8(Q a, Q b) { return _mm_add_epi8(a, b); }

S2_IN Q sub8(Q a, Q b) { return _mm_sub_epi8(a, b); }

S2_IN Q add16(Q a, Q b) { return _mm_add_epi16(a, b); }

S2_IN Q sub16(Q a, Q b) { return _mm_sub_epi16(a, b); }

S2_IN Q over8(Q a, Q b) { return _mm_cmpgt_epi8(a, b); }  // mask of the signed bytes with a > b

S2_IN Q under8(Q a, Q b) { return _mm_subs_epu8(a, b); }  // a - b, 0 where b is the larger

S2_IN Q dot(Q a, Q b) { return _mm_madd_epi16(a, b); }

// Lane K of four 32-bit lanes in all of them.
template <int K> S2_IN Q lane(Q x) { return _mm_shuffle_epi32(x, K * 0x55); }

// |a - b| of unsigned bytes.
S2_IN Q apart(Q a, Q b) { return sub8(_mm_max_epu8(a, b), _mm_min_epu8(a, b)); }

// x, computed at this place: a sum keeps the order in which it is written, which spares registers and copies.
S2_IN Q here(Q x) {
  __asm__("" : "+x"(x));
  return x;
}

// The four (two) bytes at p in lane 0; the two bytes at p put into word J of x.
S2_IN Q first(const void* p) { return _mm_cvtsi32_si128(s128_get<int>(p)); }

template <int J> S2_IN Q put(Q x, const void* p) { return _mm_insert_epi16(x, s128_get<uint16_t>(p), J); }

// Moves the next 16 bits of i down; written as one instruction, as the compiler would shift a copy of the first value.
S2_IN uint64_t next(uint64_t& i) {
  __asm__("shr $16,%0" : "+r"(i) : : "cc");
  return i;
}

// Bits 8 to 15 of i, by the instruction that reads the second byte of a register.
S2_IN uint64_t second(uint64_t i) {
  uint64_t r;
  __asm__("movzbl %h1,%k0" : "=R"(r) : "Q"(i));
  return r;
}

// Eight 16-bit entries of the table t at the byte offsets S * x, x being the eight words of lo and hi. Two bytes behind
// the first entry of each half are read as well.
template <int S = 1> S2_IN Q words(const void* table, uint64_t lo, uint64_t hi) {
  const char* t = (const char*)table;
  auto half = [&](uint64_t i) __attribute__((always_inline)) {
    Q x = first(t + S * (uint16_t)i);
    x = put<1>(x, t + S * (uint16_t)next(i));
    x = put<2>(x, t + S * (uint16_t)next(i));
    return put<3>(x, t + S * next(i));
  };
  return _mm_unpacklo_epi64(half(lo), half(hi));
}

// The same with the offsets read from the sixteen bytes at p.
template <int S = 1> S2_IN Q words(const void* t, const void* p) {
  return words<S>(t, s128_get<uint64_t>(p), s128_get<uint64_t>((const char*)p + 8));
}

// Eight entries of the table t of 16-bit words, by the eight bytes of i. One entry behind the last is read.
S2_IN Q eight(const uint16_t* t, uint64_t i) {
  Q x = first(t + (uint8_t)i);
  x = put<1>(x, t + second(i));
  next(i);
  x = put<2>(x, t + (uint8_t)i);
  x = put<3>(x, t + second(i));
  next(i);
  x = put<4>(x, t + (uint8_t)i);
  x = put<5>(x, t + second(i));
  next(i);
  x = put<6>(x, t + (uint8_t)i);
  return put<7>(x, t + second(i));
}

// The low and the high 64 bits of x as numbers.
S2_IN uint64_t low(Q x) { return _mm_cvtsi128_si64(x); }

S2_IN uint64_t high(Q x) { return _mm_cvtsi128_si64(_mm_unpackhi_epi64(x, x)); }
}  // namespace s2

// Using-declarations that bring these names and the plain ones of s2.h into the scope of a kernel.
#define S2_MORE  \
  using s2::Q;      \
  using s2::ld;     \
  using s2::lu;     \
  using s2::st;     \
  using s2::su;     \
  using s2::zero;   \
  using s2::b8;     \
  using s2::w16;    \
  using s2::d32;    \
  using s2::both;   \
  using s2::either; \
  using s2::but;    \
  using s2::pick;   \
  using s2::add8;   \
  using s2::sub8;   \
  using s2::add16;  \
  using s2::sub16;  \
  using s2::add;    \
  using s2::sub;    \
  using s2::over8;  \
  using s2::under8; \
  using s2::dot;    \
  using s2::lane;   \
  using s2::apart;  \
  using s2::here;   \
  using s2::first;  \
  using s2::put;    \
  using s2::words;  \
  using s2::eight;  \
  using s2::low;    \
  using s2::high;

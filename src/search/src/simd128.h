// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd128.h: those x86 vector intrinsics up to AVX2, FMA, F16C and BMI2 that the kernels use, on registers of 128
// bits, for builds on SSE2 or NEON.
// It is included before everything else (-include), and simd_compat.h builds on it. Each call follows the meaning that
// the Intel 64 and IA-32 Architectures Software Developer's Manual, vol. 2, gives its instruction; results equal those
// of the real instructions bit for bit, except NaN payloads on Arm.
// Order: the types; simd128_sse2.h or simd128_neon.h; then general forms as templates, which lose overload resolution
// to a plain function of the same name.

#ifndef SS_128
#define SS_128 1
#pragma GCC system_header
#include <stdint.h>
#include <stdlib.h>

// Function prefixes: S128 always inlined, S128N never inlined, S128G a general form written as a template, so that a
// plain function of the same name is preferred to it.
#define S128 static inline __attribute__((__always_inline__, __unused__))
#define S128N static __attribute__((__noinline__, __unused__))
#define S128G template <class = void> S128
// Declares `name` as a compiler vector of n bytes with elements of type E. The sv_ types are the 128-bit vectors by
// element type that this layer computes in.
#define S128_V(E, n, name) typedef E name __attribute__((__vector_size__(n)));
S128_V(int8_t, 16, sv_i8)
S128_V(uint8_t, 16, sv_u8)
S128_V(int16_t, 16, sv_i16)
S128_V(uint16_t, 16, sv_u16)
S128_V(int32_t, 16, sv_i32)
S128_V(uint32_t, 16, sv_u32)
S128_V(long long, 16, sv_i64)
S128_V(unsigned long long, 16, sv_u64)
S128_V(float, 16, sv_f32)
S128_V(double, 16, sv_f64)

// On SSE2 the 128-bit types and macros come from the compiler's header; otherwise they are declared here under the same
// names.
#ifdef __SSE2__
#define S128_SSE2 1
#include <emmintrin.h>
#else
// The three register types are sv_ types through which any memory may be read and written.
using __m128i [[gnu::may_alias]] = sv_i64;
using __m128 [[gnu::may_alias]] = sv_f32;
using __m128d [[gnu::may_alias]] = sv_f64;
// These two are only named in casts of pointers, which the loads and stores take as void*.
struct __m128i_u;
struct __m64;
// The one prefetch hint in use, numbered as in the opcode of PREFETCHT0 (0F 18 /1). _mm_prefetch ignores it.
constexpr int _MM_HINT_T0 = 1;
#endif

// Quiet predicates of the AVX compare instructions, by their immediate encoding. Those below 8 are macros in the
// <xmmintrin.h> of g++ 16.
#ifndef _CMP_EQ_OQ
enum {
  _CMP_EQ_OQ = 0,
  _CMP_UNORD_Q = 3
};
#endif
enum {
  _CMP_LT_OQ = 17,
  _CMP_LE_OQ = 18,
  _CMP_NLT_UQ = 21,
  _CMP_GE_OQ = 29,
  _CMP_GT_OQ = 30
};

// Rounding control immediates of the ROUND instructions: mode in bits 0 to 2, bit 3 suppresses exceptions.
enum {
  _MM_FROUND_TO_NEAREST_INT,
  _MM_FROUND_TO_NEG_INF,
  _MM_FROUND_NO_EXC = 8
};

// Minimal enable_if: the member type ok exists only for true.
template <bool> struct s128_if {};

template <> struct s128_if<true> {
  typedef void ok;
};

#define S128_M __attribute__((__always_inline__))  // forces inlining of member functions

// A 256-bit register as two 128-bit halves of vector type H, lo holding the lower lanes; E is the element type seen by
// operator[]. It offers the explicit casts that the compiler's own 256-bit vectors have: between pairs, and to and from
// any 32-byte type that is not a class.
template <class H, class E> struct __attribute__((__may_alias__, __aligned__(32))) s128_pair {
  H lo, hi;
  s128_pair() = default;

  template <class h, class e> S128_M explicit s128_pair(const s128_pair<h, e>& v) : lo((H)v.lo), hi((H)v.hi) {}

  template <class T, class = typename s128_if<!__is_class(T) && sizeof(T) == 32>::ok>
  S128_M explicit s128_pair(const T& v) {
    __builtin_memcpy(&lo, &v, 16);
    __builtin_memcpy(&hi, (const char*)&v + 16, 16);
  }

  template <class T, class = typename s128_if<!__is_class(T) && sizeof(T) == 32>::ok>
  S128_M explicit operator T() const {
    T v;
    __builtin_memcpy(&v, &lo, 16);
    __builtin_memcpy((char*)&v + 16, &hi, 16);
    return v;
  }

  typedef E __attribute__((__may_alias__)) A;  // element type that may alias, for operator[]

  S128_M E& operator[](int j) { return ((A*)this)[j]; }

  S128_M E operator[](int j) const { return ((const A*)this)[j]; }
};

typedef s128_pair<sv_i64, long long> __m256i;
typedef s128_pair<sv_f32, float> __m256;
typedef s128_pair<sv_f64, double> __m256d;

// The unaligned form of a 256-bit type T: 32 bytes at any address, read and written through memcpy.
template <class T> struct __attribute__((__may_alias__, __packed__)) s128_loose {
  char b[32];

  S128_M operator T() const {
    T r;
    __builtin_memcpy(&r.lo, b, 16);
    __builtin_memcpy(&r.hi, b + 16, 16);
    return r;
  }

  S128_M s128_loose& operator=(T r) {
    __builtin_memcpy(b, &r.lo, 16);
    __builtin_memcpy(b + 16, &r.hi, 16);
    return *this;
  }
};

typedef s128_loose<__m256i> __m256i_u;

// s128_mki, s128_mks, s128_mkd: build a 256-bit value from its low half a and its high half b.
S128 __m256i s128_mki(__m128i a, __m128i b) {
  __m256i r;
  r.lo = a;
  r.hi = b;
  return r;
}

S128 __m256 s128_mks(__m128 a, __m128 b) {
  __m256 r;
  r.lo = a;
  r.hi = b;
  return r;
}

S128 __m256d s128_mkd(__m128d a, __m128d b) {
  __m256d r;
  r.lo = a;
  r.hi = b;
  return r;
}

// Defines T op T and op= half by half; the halves are computed as vectors of type U.
#define S128_OP(T, U, op)                        \
  S128 T operator op(T a, T b) {                 \
    T r;                                         \
    r.lo = (decltype(r.lo))((U)a.lo op(U) b.lo); \
    r.hi = (decltype(r.lo))((U)a.hi op(U) b.hi); \
    return r;                                    \
  }                                              \
  S128 T& operator op##=(T & a, T b) { return a = a op b; }
// S128_OP, and the forms in which one operand is a scalar of type E.
#define S128_OPS(T, U, E, op)    \
  S128_OP(T, U, op)              \
  S128 T operator op(T a, E b) { \
    a.lo = a.lo op b;            \
    a.hi = a.hi op b;            \
    return a;                    \
  }                              \
  S128 T operator op(E a, T b) { \
    b.lo = a op b.lo;            \
    b.hi = a op b.hi;            \
    return b;                    \
  }
S128_OPS(__m256, sv_f32, float, +)
S128_OPS(__m256, sv_f32, float, -)
S128_OPS(__m256, sv_f32, float, *)
S128_OPS(__m256, sv_f32, float, /)

// Integer operators work on unsigned 64-bit lanes.
S128_OP(__m256i, sv_u64, &)
S128_OP(__m256i, sv_u64, |)
S128_OP(__m256i, sv_u64, ^)

S128 __m256 operator-(__m256 a) { return s128_mks(-a.lo, -a.hi); }

S128 __m256i operator~(__m256i a) { return s128_mki(~a.lo, ~a.hi); }
#ifdef __aarch64__
// Inline assembly constraint for a vector register that is read and written.
#define S128_REG "+w"
#else
#define S128_REG "+x"
#endif
// Empty assembly statement that takes x in a vector register as input and output, so that the compiler must produce the
// value here and cannot see through it. The second overload does so for both halves of a pair.
template <class T> S128 void s128_hold(T& x) { __asm__("" : S128_REG(x)); }

template <class H, class E> S128 void s128_hold(s128_pair<H, E>& x) { __asm__("" : S128_REG(x.lo), S128_REG(x.hi)); }

#define SS_HOLD(x) s128_hold(x)
#define SS_HOLDX(x) s128_hold(x)

// Loop over lanes j = 0 .. n-1 with a request to unroll up to 32 times.
#define S128_FOR(n) _Pragma("GCC unroll 32") for (int j = 0; j < (n); j++)

// s128_get, s128_put: load and store a T at any address, free of alignment and aliasing concerns.
template <class T> S128 T s128_get(const void* p) {
  T x;
  __builtin_memcpy(&x, p, sizeof x);
  return x;
}

template <class T> S128 void s128_put(void* p, T x) { __builtin_memcpy(p, &x, sizeof x); }

// Counts of trailing and leading zero bits as TZCNT and LZCNT define them: the operand width for zero.
S128 constexpr int s128_ctz(unsigned x) { return x ? __builtin_ctz(x) : 32; }

S128 constexpr int s128_ctzll(unsigned long long x) { return x ? __builtin_ctzll(x) : 64; }

S128 constexpr int s128_clz(unsigned x) { return x ? __builtin_clz(x) : 32; }

S128 constexpr int s128_clzll(unsigned long long x) { return x ? __builtin_clzll(x) : 64; }

#ifdef S128_SSE2
#include "simd128_sse2.h"
#else
#include "simd128_neon.h"
#endif
#include "simd128_gen.h"
#endif

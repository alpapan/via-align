// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd_compat_base.h: the AVX-512 F, BW, DQ, VL and CD intrinsics that the kernels use, written with AVX2; it is
// included only by simd_compat.h.
// A 512-bit vector is a struct of two 256-bit halves, lo (the low lanes) and hi; a mask is a plain unsigned integer
// with one bit per lane, bit 0 for lane 0.
// Most 512-bit operations apply the 256-bit operation to each half; masked forms compute the whole result and then
// blend it or zero lanes by the mask.
// Letters in macro arguments and helper names: W = vector width in bits (512, 256, 128), K = kind (i integer, s
// float), B = bits per lane.

#pragma GCC system_header
// Mask types: plain integers, one bit per lane, bit 0 for lane 0. The widest has the type of constants that end in
// ULL, which uint64_t does not have on Linux.
using __mmask8 = uint8_t;
using __mmask16 = uint16_t;
using __mmask32 = uint32_t;
using __mmask64 = decltype(1ULL);

// Attributes of the 512-bit vector structs: 64-byte aligned, may alias any type.
#define SSC_ST struct __attribute__((__may_alias__, __aligned__(64)))
struct __m512;

// Lane access v[j] with element type E, as on the compiler's own vector types.
#define SSC_IX(E)                               \
  E& operator[](int j) {                        \
    typedef E __attribute__((__may_alias__)) A; \
    return ((A*)this)[j];                       \
  }                                             \
  E operator[](int j) const {                   \
    typedef E __attribute__((__may_alias__)) A; \
    return ((const A*)this)[j];                 \
  }
// The 512-bit vector types: lo holds the low 256 bits, hi the high 256 bits.
SSC_ST __m512i {
  __m256i lo, hi;
  inline explicit operator __m512() const;
  SSC_IX(long long)
  typedef int W __attribute__((__vector_size__(64)));  // GCC vector of 16 ints; explicit casts to and from it
  __m512i() = default;
  explicit __m512i(const W& v) { __builtin_memcpy(this, &v, 64); }
  explicit operator W() const {
    W v;
    __builtin_memcpy(&v, this, 64);
    return v;
  }
};
SSC_ST __m512 {
  __m256 lo, hi;
  inline explicit operator __m512i() const;
  SSC_IX(float)
};

// Defines the conversion from A to T: the bits of each half are reinterpreted as H, no value changes.
#define SSC_CD(A, T, H)                                             \
  inline __attribute__((__always_inline__)) A::operator T() const { \
    T r;                                                            \
    r.lo = (H)lo;                                                   \
    r.hi = (H)hi;                                                   \
    return r;                                                       \
  }
SSC_CD(__m512i, __m512, __m256)
SSC_CD(__m512, __m512i, __m256i)

// Operators op and op= on two vectors of type T, applied half by half.
#define SSC_OP(T, op)                 \
  SSI T operator op(T a, T b) {       \
    T r;                              \
    r.lo = a.lo op b.lo;              \
    r.hi = a.hi op b.hi;              \
    return r;                         \
  }                                   \
  SSI T& operator op##=(T & a, T b) { \
    a = a op b;                       \
    return a;                         \
  }
// SSC_OP, and the same operators between a vector and a scalar E, which acts on every lane.
#define SSC_OPS(T, E, op)       \
  SSC_OP(T, op)                 \
  SSI T operator op(T a, E b) { \
    T r;                        \
    r.lo = a.lo op b;           \
    r.hi = a.hi op b;           \
    return r;                   \
  }                             \
  SSI T operator op(E a, T b) { \
    T r;                        \
    r.lo = a op b.lo;           \
    r.hi = a op b.hi;           \
    return r;                   \
  }
SSC_OPS(__m512, float, +)
SSC_OPS(__m512, float, -)
SSC_OPS(__m512, float, *)
SSC_OPS(__m512, float, /)

SSI __m512 operator-(__m512 a) {
  a.lo = -a.lo;
  a.hi = -a.hi;
  return a;
}

// ssc_mki, ssc_mks: a 512-bit vector from its low half a and its high half b.
SSI __m512i ssc_mki(__m256i a, __m256i b) {
  __m512i r;
  r.lo = a;
  r.hi = b;
  return r;
}

SSI __m512 ssc_mks(__m256 a, __m256 b) {
  __m512 r;
  r.lo = a;
  r.hi = b;
  return r;
}

SSC_UN(512)
SSC_UN(256)
SSC_UN(128)

// ssc_i<W><K>(x) reinterprets a vector of kind K as the integer vector of width W, ssc_o<W><K>(x) the reverse. The bits
// do not change.
#define ssc_i512i(x) (x)
#define ssc_i256i(x) (x)
#define ssc_i128i(x) (x)
#define ssc_o512i(x) (x)
#define ssc_o256i(x) (x)
#define ssc_o128i(x) (x)

SSI __m512i ssc_i512s(__m512 a) { return ssc_mki((__m256i)a.lo, (__m256i)a.hi); }

SSI __m512 ssc_o512s(__m512i a) { return ssc_mks((__m256)a.lo, (__m256)a.hi); }

#define ssc_i256s(x) ((__m256i)(x))
#define ssc_i128s(x) ((__m128i)(x))
#define ssc_o128s(x) ((__m128)(x))

// ssc_up<K>: 128 to 256 bits with a zero upper half; ssc_dn<K>: the low 128 bits; ssc_hi128i: the high 128 bits.
#define ssc_upi(x) _mm256_zextsi128_si256(x)
#define ssc_ups(x) _mm256_zextps128_ps256(x)
#define ssc_dni(x) _mm256_castsi256_si128(x)
#define ssc_dns(x) _mm256_castps256_ps128(x)
#define ssc_hi128i(x) _mm256_extracti128_si256(x, 1)

// Forms for one target: for builds on 128-bit vectors (SSE2, NEON) or for native AVX2.
#ifdef S128_SSE2
#include "simd128_512.h"
#elif defined(SS_128)
#include "simd128_neon5.h"
#else
#include "simd_compat_avx2.h"
#endif

// ssc_kv<B>(k): mask to vector. Lane j of B bits becomes all ones if bit j of k is set, else zero. For bytes, the
// shuffle copies mask byte j / 8 into lane j, and the constant b tests bit j % 8 there.
SSI __m256i ssc_kv8(uint32_t k) {
  __m256i b = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
  return _mm256_cmpeq_epi8(
      _mm256_and_si256(
          _mm256_shuffle_epi8(_mm256_set1_epi32((int)k),
                              _mm256_setr_epi64x(0, 0x0101010101010101LL, 0x0202020202020202LL, 0x0303030303030303LL)),
          b),
      b);
}

SSI __m256i ssc_kv16(uint32_t k) {
  __m256i b = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
  return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16((short)k), b), b);
}

SSI __m256i ssc_kv32(uint32_t k) {
  __m256i b = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
  return _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)k), b), b);
}

// ssc_vk<B>(v): vector to mask. Bit j is the top bit of lane j of B bits.
SSI uint32_t ssc_vk8(__m256i v) { return (uint32_t)_mm256_movemask_epi8(v); }

// Keeps the odd bits of the byte mask, which are the top bits of the 16-bit lanes.
SSI uint32_t ssc_vk16(__m256i v) { return _pext_u32((uint32_t)_mm256_movemask_epi8(v), 0xAAAAAAAAu); }

SSI uint32_t ssc_vk32(__m256i v) { return (uint32_t)_mm256_movemask_ps((__m256)v); }

SSI uint32_t ssc_vk64(__m256i v) { return (uint32_t)_mm256_movemask_pd((__m256d)v); }

// For lanes of B bits: ssc_bl<W>_<B>(k, a, b) takes b where the bit of k is set, else a; ssc_bz<W>_<B>(k, a) zeroes
// the lanes whose bit is clear (the wider forms are in the files of the targets); ssc_vk512_<B>(a, b) joins the masks
// of two halves.
#define SSC_BL(B)                                                                                                \
  SSI __m256i ssc_bz256_##B(uint64_t k, __m256i a) { return _mm256_and_si256(a, ssc_kv##B((uint32_t)k)); }       \
  SSI __m128i ssc_bl128_##B(uint64_t k, __m128i a, __m128i b) {                                                  \
    return _mm_blendv_epi8(a, b, ssc_dni(ssc_kv##B((uint32_t)k)));                                               \
  }                                                                                                              \
  SSI __m128i ssc_bz128_##B(uint64_t k, __m128i a) { return _mm_and_si128(a, ssc_dni(ssc_kv##B((uint32_t)k))); } \
  SSI uint64_t ssc_vk512_##B(__m256i a, __m256i b) { return ssc_vk##B(a) | (uint64_t)ssc_vk##B(b) << (256 / B); }
SSC_BL(8)
SSC_BL(16)
SSC_BL(32)

// Masked (mask_, maskz_) forms of an intrinsic n that takes a vector and an immediate.
#define SSC_MK1I(W, K, B, n) SSC_MK(W, W, K, B, SSC_M(W, B), n, (SSC_T(W, K) a, const int c), (a, c))

SSI __m512i _mm512_setzero_si512(void) { return ssc_mki(_mm256_setzero_si256(), _mm256_setzero_si256()); }

SSI __m512 _mm512_setzero_ps(void) { return ssc_mks(_mm256_setzero_ps(), _mm256_setzero_ps()); }

// _mm512_set1_<n>: the 256-bit broadcast f in both halves.
#define SSC_S1(K, n, E, f) \
  SSI SSC_T(512, K) _mm512_set1_##n(E a) { return ssc_mk##K(f(a), f(a)); }
SSC_S1(i, epi8, char, _mm256_set1_epi8)
SSC_S1(i, epi16, short, _mm256_set1_epi16)
SSC_S1(i, epi32, int, _mm256_set1_epi32)
SSC_S1(i, epi64, long long, _mm256_set1_epi64x)
SSC_S1(s, ps, float, _mm256_set1_ps)

// mask_set1 and maskz_set1 for lanes of B bits at width W.
#define SSC_MS1(W, B, E)                                                          \
  SSI SSC_T(W, i) SSC_N(W, mask_set1_epi##B)(SSC_T(W, i) s, SSC_M(W, B) k, E a) { \
    return ssc_bl##W##_##B(k, s, ssc_s##B##_##W(a));                              \
  }                                                                               \
  SSI SSC_T(W, i) SSC_N(W, maskz_set1_epi##B)(SSC_M(W, B) k, E a) { return ssc_bz##W##_##B(k, ssc_s##B##_##W(a)); }
SSC_MS1(512, 8, char)
SSC_MS1(512, 16, short)
SSC_W2(SSC_MS1, 32, int)

// SSC_P<H>(E, x): a list of H names with prefix x, each preceded by type E; with E empty, the argument list.
#define SSC_P4(E, x) E x##0, E x##1, E x##2, E x##3
#define SSC_P8(E, x) SSC_P4(E, x##a), SSC_P4(E, x##b)
#define SSC_P16(E, x) SSC_P8(E, x##a), SSC_P8(E, x##b)

// _mm512_set_<n> (highest lane first, so the first H arguments fill hi) and _mm512_setr_<n> (lowest lane first). H =
// lanes in a half, f = suffix of the 256-bit set intrinsic.
#define SSC_SET(K, n, E, H, f)                                                        \
  SSI SSC_T(512, K) _mm512_set_##n(SSC_P##H(E, u), SSC_P##H(E, v)) {                  \
    return ssc_mk##K(_mm256_set_##f(SSC_P##H(, v)), _mm256_set_##f(SSC_P##H(, u)));   \
  }                                                                                   \
  SSI SSC_T(512, K) _mm512_setr_##n(SSC_P##H(E, u), SSC_P##H(E, v)) {                 \
    return ssc_mk##K(_mm256_setr_##f(SSC_P##H(, u)), _mm256_setr_##f(SSC_P##H(, v))); \
  }
SSC_SET(i, epi16, short, 16, epi16)
SSC_SET(i, epi32, int, 8, epi32)
SSC_SET(s, ps, float, 8, ps)

// set4, setr4: the four values repeated through the vector; lane 0 holds d in set4 and a in setr4.
SSI __m512i _mm512_set4_epi32(int a, int b, int c, int d) {
  __m256i x = _mm256_set_epi32(a, b, c, d, a, b, c, d);
  return ssc_mki(x, x);
}

SSI __m512i _mm512_setr4_epi32(int a, int b, int c, int d) {
  __m256i x = _mm256_setr_epi32(a, b, c, d, a, b, c, d);
  return ssc_mki(x, x);
}

#define _mm512_castsi512_ps ssc_o512s
#define _mm512_castps_si512 ssc_i512s

// Casts between widths. The widening casts zero the upper part, as the zext forms do.
#define SSC_CS(K, n, z)                                                                                    \
  SSI SSC_T(256, K) _mm512_cast##n##512_##n##256(SSC_T(512, K) a) { return a.lo; }                         \
  SSI SSC_T(128, K) _mm512_cast##n##512_##n##128(SSC_T(512, K) a) { return ssc_dn##K(a.lo); }              \
  SSI SSC_T(512, K) _mm512_cast##n##256_##n##512(SSC_T(256, K) a) { return ssc_mk##K(a, z()); }            \
  SSI SSC_T(512, K) _mm512_cast##n##128_##n##512(SSC_T(128, K) a) { return ssc_mk##K(ssc_up##K(a), z()); } \
  SSI SSC_T(512, K) _mm512_zext##n##128_##n##512(SSC_T(128, K) a) { return ssc_mk##K(ssc_up##K(a), z()); }
SSC_CS(i, si, _mm256_setzero_si256)
SSC_CS(s, ps, _mm256_setzero_ps)

SSI int _mm512_cvtsi512_si32(__m512i a) { return _mm256_cvtsi256_si32(a.lo); }

SSI float _mm512_cvtss_f32(__m512 a) { return _mm256_cvtss_f32(a.lo); }

// ssc_ld<W>, ssc_st<W>: unaligned load and store of an integer vector of W bits.
SSI __m512i ssc_ld512(const void* p) {
  return ssc_mki(_mm256_loadu_si256((const __m256i_u*)p), _mm256_loadu_si256((const __m256i_u*)p + 1));
}

SSI __m256i ssc_ld256(const void* p) { return _mm256_loadu_si256((const __m256i_u*)p); }

SSI __m128i ssc_ld128(const void* p) { return _mm_loadu_si128((const __m128i_u*)p); }

SSI void ssc_st512(void* p, __m512i a) {
  _mm256_storeu_si256((__m256i_u*)p, a.lo);
  _mm256_storeu_si256((__m256i_u*)p + 1, a.hi);
}

SSI void ssc_st256(void* p, __m256i a) { _mm256_storeu_si256((__m256i_u*)p, a); }

SSI void ssc_st128(void* p, __m128i a) { _mm_storeu_si128((__m128i_u*)p, a); }

// The plain load and store intrinsics with suffix n; aligned and unaligned names both map to unaligned accesses.
#define SSC_LS(W, K, n)                                                                  \
  SSI SSC_T(W, K) SSC_N(W, load##n)(const void* p) { return ssc_o##W##K(ssc_ld##W(p)); } \
  SSI void SSC_N(W, store##n)(void* p, SSC_T(W, K) a) { ssc_st##W(p, ssc_i##W##K(a)); }
SSC_LS(512, i, _si512)
SSC_LS(512, i, u_si512)
SSC_LS(512, s, _ps)
SSC_LS(512, s, u_ps)

// Masked load and store helpers for width W and lanes of B bits. A load never reads a lane whose mask bit is clear if
// that lane lies in another 4096-byte page, and a store never writes such a lane. ssc_mls: lane-by-lane load; ssc_ml:
// load with unset lanes zero, whole when the vector stays in one page; ssc_ms: store of the set lanes, in one copy
// where they form a run from lane 0.
#define SSC_ML(W, B)                                                                                     \
  SSN SSC_T(W, i) ssc_mls##W##_##B(uint64_t k, const void* p) {                                          \
    ssc_u##W r;                                                                                          \
    r.i = ssc_zero##W();                                                                                 \
    for (; k; k &= k - 1) {                                                                              \
      int j = __builtin_ctzll(k);                                                                        \
      __builtin_memcpy(&r.u##B[j], (const char*)p + j * (B / 8), B / 8);                                 \
    }                                                                                                    \
    return r.i;                                                                                          \
  }                                                                                                      \
  SSI SSC_T(W, i) ssc_ml##W##_##B(uint64_t k, const void* p) {                                           \
    k &= SSC_ALL(W, B);                                                                                  \
    if (k == SSC_ALL(W, B)) return ssc_ld##W(p);                                                         \
    if (k && ((uintptr_t)p & 4095) <= 4096 - W / 8) return ssc_bz##W##_##B(k, ssc_ld##W(p));             \
    return ssc_mls##W##_##B(k, p);                                                                       \
  }                                                                                                      \
  SSI void ssc_ms##W##_##B(void* p, uint64_t k, SSC_T(W, i) a) {                                         \
    k &= SSC_ALL(W, B);                                                                                  \
    if (k == SSC_ALL(W, B)) {                                                                            \
      ssc_st##W(p, a);                                                                                   \
      return;                                                                                            \
    }                                                                                                    \
    ssc_u##W x;                                                                                          \
    x.i = a;                                                                                             \
    if (!(k & (k + 1))) {                                                                                \
      __builtin_memcpy(p, &x, (size_t)__builtin_popcountll(k) * (B / 8));                                \
      return;                                                                                            \
    }                                                                                                    \
    for (; k; k &= k - 1) {                                                                              \
      int j = __builtin_ctzll(k);                                                                        \
      __builtin_memcpy((char*)p + j * (B / 8), &x.u##B[j], B / 8);                                       \
    }                                                                                                    \
  }
// A masked load reads the whole vector when it lies within one page.
SSC_W3(SSC_ML, 8)
SSC_W2(SSC_ML, 16)
SSC_ML(512, 32)
SSC_ML(512, 64)

// The masked load and store intrinsics (maskz_load, mask_load, mask_store) with suffix n, on the helpers above.
#define SSC_MLS(W, K, B, n)                                                                                            \
  SSI SSC_T(W, K) SSC_N(W, maskz_load##n)(SSC_M(W, B) k, const void* p) { return ssc_o##W##K(ssc_ml##W##_##B(k, p)); } \
  SSI SSC_T(W, K) SSC_N(W, mask_load##n)(SSC_T(W, K) s, SSC_M(W, B) k, const void* p) {                                \
    return ssc_o##W##K(ssc_bl##W##_##B(k, ssc_i##W##K(s), ssc_ml##W##_##B(k, p)));                                     \
  }                                                                                                                    \
  SSI void SSC_N(W, mask_store##n)(void* p, SSC_M(W, B) k, SSC_T(W, K) a) { ssc_ms##W##_##B(p, k, ssc_i##W##K(a)); }
SSC_W3(SSC_MLS, i, 8, u_epi8)
SSC_W2(SSC_MLS, i, 16, u_epi16)
SSC_MLS(512, i, 32, u_epi32)
SSC_MLS(512, i, 64, u_epi64)
SSC_MLS(512, s, 32, u_ps)
SSC_MLS(512, i, 32, _epi32)
SSC_MLS(512, s, 32, _ps)

// mask_mov, mask_blend and maskz_mov: lanes of a where the mask bit is set, else lanes of s (maskz: zero).
#define SSC_MV(W, K, B, n)                                                                \
  SSI SSC_T(W, K) SSC_N(W, mask_mov_##n)(SSC_T(W, K) s, SSC_M(W, B) k, SSC_T(W, K) a) {   \
    return ssc_o##W##K(ssc_bl##W##_##B(k, ssc_i##W##K(s), ssc_i##W##K(a)));               \
  }                                                                                       \
  SSI SSC_T(W, K) SSC_N(W, mask_blend_##n)(SSC_M(W, B) k, SSC_T(W, K) s, SSC_T(W, K) a) { \
    return ssc_o##W##K(ssc_bl##W##_##B(k, ssc_i##W##K(s), ssc_i##W##K(a)));               \
  }                                                                                       \
  SSI SSC_T(W, K) SSC_N(W, maskz_mov_##n)(SSC_M(W, B) k, SSC_T(W, K) a) {                 \
    return ssc_o##W##K(ssc_bz##W##_##B(k, ssc_i##W##K(a)));                               \
  }
SSC_W2(SSC_MV, i, 8, epi8)
SSC_MV(512, i, 16, epi16)
SSC_MV(512, i, 32, epi32)
SSC_MV(128, i, 32, epi32)
SSC_MV(512, i, 64, epi64)
SSC_MV(512, s, 32, ps)
SSC_MV(128, s, 32, ps)

// Operations that work on each 256-bit half alone. SSC_H*: the 512-bit form from the 256-bit intrinsic of the same
// name. Suffixes: 1, 2 = number of vector operands; I = immediate; X = count in a __m128i.
#define SSC_H1(K, n) \
  SSI SSC_T(512, K) _mm512_##n(SSC_T(512, K) a) { return ssc_mk##K(_mm256_##n(a.lo), _mm256_##n(a.hi)); }
#define SSC_H2(K, n)                                                  \
  SSI SSC_T(512, K) _mm512_##n(SSC_T(512, K) a, SSC_T(512, K) b) {    \
    return ssc_mk##K(_mm256_##n(a.lo, b.lo), _mm256_##n(a.hi, b.hi)); \
  }
#define SSC_H1I(K, n)                                           \
  SSI SSC_T(512, K) _mm512_##n(SSC_T(512, K) a, const int c) {  \
    return ssc_mk##K(_mm256_##n(a.lo, c), _mm256_##n(a.hi, c)); \
  }
#define SSC_H1X(K, n)                                           \
  SSI SSC_T(512, K) _mm512_##n(SSC_T(512, K) a, __m128i c) {    \
    return ssc_mk##K(_mm256_##n(a.lo, c), _mm256_##n(a.hi, c)); \
  }
#define SSC_H2I(K, n)                                                           \
  SSI SSC_T(512, K) _mm512_##n(SSC_T(512, K) a, SSC_T(512, K) b, const int c) { \
    return ssc_mk##K(_mm256_##n(a.lo, b.lo, c), _mm256_##n(a.hi, b.hi, c));     \
  }
#define SSC_A2(K, B, n) SSC_H2(K, n) SSC_MK2(512, K, B, n)  // with the masked forms
// SSC_N*: for operations that AVX2 lacks. The variadic argument is the body of the 256-bit form; the 128-bit form runs
// it on a zero-extended copy.
#define SSC_N2(K, n, ...)                                                       \
  SSI SSC_T(256, K) _mm256_##n(SSC_T(256, K) a, SSC_T(256, K) b) { __VA_ARGS__ } \
  SSI SSC_T(128, K) _mm_##n(SSC_T(128, K) a, SSC_T(128, K) b) {                 \
    return ssc_dn##K(_mm256_##n(ssc_up##K(a), ssc_up##K(b)));                   \
  }                                                                             \
  SSC_H2(K, n)
#define SSC_N1I(K, n, ...)                                                   \
  SSI SSC_T(256, K) _mm256_##n(SSC_T(256, K) a, const int c) { __VA_ARGS__ } \
  SSC_H1I(K, n)
SSC_H2(i, add_epi8)
SSC_A2(i, 16, add_epi16)
SSC_MK2(256, i, 16, add_epi16)
SSC_A2(i, 32, add_epi32)
SSC_H2(i, add_epi64)
SSC_A2(i, 8, sub_epi8)
SSC_A2(i, 16, sub_epi16)
SSC_A2(i, 32, sub_epi32)
SSC_H2(i, sub_epi64)
SSC_A2(i, 16, unpacklo_epi16)
SSC_H2(i, unpacklo_epi32)
SSC_H2(i, unpacklo_epi64)
SSC_A2(i, 16, unpackhi_epi16)
SSC_H2(i, unpackhi_epi32)
SSC_H2(i, unpackhi_epi64)
SSC_H2(i, max_epi8)
SSC_A2(i, 16, max_epi16)
SSC_A2(i, 32, max_epi32)
SSC_H2(i, max_epu8)
SSC_A2(i, 16, max_epu16)
SSC_A2(i, 32, max_epu32)
SSC_H2(i, min_epi8)
SSC_A2(i, 16, min_epi16)
SSC_A2(i, 32, min_epi32)
SSC_A2(i, 8, min_epu8)
SSC_A2(i, 16, min_epu16)
SSC_MK2(256, i, 16, min_epu16)
SSC_A2(i, 32, min_epu32)
SSC_H1(i, abs_epi8)
SSC_H1(i, abs_epi16)
SSC_H1(i, abs_epi32)
SSC_H2(i, adds_epi8)
SSC_H2(i, adds_epu8)
SSC_H2(i, subs_epi8)
SSC_H2(i, subs_epu8)
SSC_H2(i, avg_epu8)
SSC_H2(i, shuffle_epi8)
SSC_A2(i, 16, adds_epi16)
SSC_H2(i, adds_epu16)
SSC_A2(i, 16, subs_epi16)
SSC_H2(i, subs_epu16)
SSC_H2(i, mullo_epi16)
SSC_H2(i, mulhi_epi16)
SSC_H2(i, mulhi_epu16)
SSC_A2(i, 16, mulhrs_epi16)
SSC_H2(i, maddubs_epi16)
SSC_A2(i, 32, madd_epi16)
SSC_H2(i, mullo_epi32)
SSC_H2(i, mul_epu32)
SSC_H2(i, packs_epi16)
SSC_H2(i, packus_epi16)
SSC_H2(i, packs_epi32)
SSC_H2(i, packus_epi32)
SSC_H2(i, sllv_epi32)
SSC_H2(i, srav_epi32)
SSC_H2(i, sllv_epi64)

// Shifts by an immediate and by a count in a __m128i, shuffles, and float arithmetic.
SSC_H1I(i, slli_epi16)
SSC_H1I(i, slli_epi32)
SSC_MK1I(512, i, 32, slli_epi32)
SSC_H1X(i, sll_epi32)
SSC_H1I(i, srli_epi16)
SSC_H1I(i, srli_epi32)
SSC_MK1I(512, i, 32, srli_epi32)
SSC_H1X(i, srl_epi32)
SSC_MK(512, 512, i, 32, __mmask16, srl_epi32, (__m512i a, __m128i c), (a, c))
SSC_H1I(i, srai_epi16)
SSC_H1I(i, srai_epi32)
SSC_H1X(i, sra_epi32)
SSC_H1I(i, slli_epi64)
SSC_H1I(i, srli_epi64)
SSC_H2I(i, alignr_epi8)
SSC_H1I(i, shuffle_epi32)
SSC_H1I(i, shufflehi_epi16)
SSC_H2I(s, shuffle_ps)
SSC_H1I(s, permute_ps)
SSC_A2(s, 32, add_ps)
SSC_A2(s, 32, sub_ps)
SSC_A2(s, 32, mul_ps)
SSC_A2(s, 32, div_ps)
SSC_A2(s, 32, min_ps)
SSC_A2(s, 32, max_ps)
SSC_H1(s, sqrt_ps)
SSC_H2(s, andnot_ps)
SSC_H2(s, unpacklo_ps)
SSC_H2(s, unpackhi_ps)

// Bitwise operations.
SSI __m512i _mm512_and_si512(__m512i a, __m512i b) { return ssc_mki(a.lo & b.lo, a.hi & b.hi); }

SSI __m512i _mm512_or_si512(__m512i a, __m512i b) { return ssc_mki(a.lo | b.lo, a.hi | b.hi); }

SSI __m512i _mm512_xor_si512(__m512i a, __m512i b) { return ssc_mki(a.lo ^ b.lo, a.hi ^ b.hi); }

SSI __m512i _mm512_andnot_si512(__m512i a, __m512i b) {
  return ssc_mki(_mm256_andnot_si256(a.lo, b.lo), _mm256_andnot_si256(a.hi, b.hi));
}
SSC_N2(i, and_epi32, return a & b;)
SSC_MK2(512, i, 32, and_epi32)
SSC_N2(i, or_epi32, return a | b;)
SSC_MK2(512, i, 32, or_epi32)
SSC_N2(i, or_epi64, return a | b;)

// Vectors with only the sign bit of each lane set; XOR with them turns an unsigned compare into a signed one.
#define ssc_sg8 _mm256_set1_epi8(-128)
#define ssc_sg16 _mm256_set1_epi16(-32768)
#define ssc_sg32 _mm256_set1_epi32(INT32_MIN)
#define ssc_sg64 _mm256_set1_epi64x(INT64_MIN)
#define ssc_gtu64(a, b) _mm256_cmpgt_epi64((a) ^ ssc_sg64, (b) ^ ssc_sg64)  // unsigned a > b on 64-bit lanes
SSC_N2(i, max_epu64, return _mm256_blendv_epi8(b, a, ssc_gtu64(a, b));)
SSC_N2(i, min_epu64, return _mm256_blendv_epi8(a, b, ssc_gtu64(a, b));)

// Low 64 bits of the product from 32-bit halves: lo*lo + ((hi_a*lo_b + lo_a*hi_b) << 32).
SSC_N2(i, mullo_epi64,
       return _mm256_add_epi64(_mm256_mul_epu32(a, b),
                               _mm256_slli_epi64(_mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b),
                                                                  _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32))),
                                                 32));)

#define ssc_w16 _mm256_set1_epi32(0xFFFF)  // low 16 bits of every 32-bit lane

// Rotates by a vector and by an immediate, the count taken modulo the lane width.
SSC_N2(i, rolv_epi32, b &= _mm256_set1_epi32(31);
       return _mm256_sllv_epi32(a, b) | _mm256_srlv_epi32(a, _mm256_sub_epi32(_mm256_set1_epi32(32), b));)
SSC_N1I(i, rol_epi32, return _mm256_slli_epi32(a, c & 31) | _mm256_srli_epi32(a, 32 - (c & 31));)
SSC_MK1I(512, i, 32, rol_epi32)
SSC_N1I(i, rol_epi64, return _mm256_slli_epi64(a, c & 63) | _mm256_srli_epi64(a, 64 - (c & 63));)
SSC_H1(i, lzcnt_epi32)

// Bitwise function of b and c given by the 4-bit truth table f: bit (2 * b + c) of f is the result.
SSI __m256i ssc_bin(__m256i b, __m256i c, int f) {
  __m256i o = _mm256_set1_epi32(-1);
  switch (f & 15) {
    case 0: return _mm256_setzero_si256();
    case 1: return ~(b | c);
    case 2: return ~b & c;
    case 3: return ~b;
    case 4: return b & ~c;
    case 5: return ~c;
    case 6: return b ^ c;
    case 7: return ~(b & c);
    case 8: return b & c;
    case 9: return ~(b ^ c);
    case 10: return c;
    case 11: return ~b | c;
    case 12: return b;
    case 13: return b | ~c;
    case 14: return b | c;
    default: return o;
  }
}

// Ternary logic with the 8-bit truth table f: its low nibble is the function of (b, c) where a = 0, its high nibble
// where a = 1; XOR with the difference of the two tables selects by a.
SSI __m256i ssc_tern(__m256i a, __m256i b, __m256i c, int f) {
  int f0 = f & 15, f1 = (f >> 4) & 15;
  return ssc_bin(b, c, f0) ^ (a & ssc_bin(b, c, f0 ^ f1));
}

SSI __m512i _mm512_ternarylogic_epi32(__m512i a, __m512i b, __m512i c, const int f) {
  return ssc_mki(ssc_tern(a.lo, b.lo, c.lo, f), ssc_tern(a.hi, b.hi, c.hi, f));
}

SSI __m512i _mm512_mask_ternarylogic_epi32(__m512i a, __mmask16 k, __m512i b, __m512i c, const int f) {
  return ssc_bl512_32(k, a, _mm512_ternarylogic_epi32(a, b, c, f));
}

SSI __m512i _mm512_maskz_ternarylogic_epi32(__mmask16 k, __m512i a, __m512i b, __m512i c, const int f) {
  return ssc_bz512_32(k, _mm512_ternarylogic_epi32(a, b, c, f));
}

// conflict: lane j gets a bit t for every earlier lane t < j that holds the same value.
SSI __m512i _mm512_conflict_epi32(__m512i a) {
  ssc_u512 x, r;
  x.i = a;
  SSC_FOR (512, 32) {
    uint32_t m = 0;
    for (int t = 0; t < j; t++) m |= (uint32_t)(x.u32[t] == x.u32[j]) << t;
    r.u32[j] = m;
  }
  return r.i;
}

// Compares of 256-bit vectors with lanes of B bits, result as a bit mask; c is a _MM_CMPINT_ predicate. ssc_ci: signed;
// ssc_cu: unsigned (sign bits flipped first); ssc_ts: a & b compared against zero.
#define SSC_C0(B)                                                                                         \
  SSI uint64_t ssc_ci##B(__m256i a, __m256i b, int c) {                                                   \
    uint32_t m = (uint32_t)SSC_ALL(256, B), r = (c & 3) == 0   ? ssc_vk##B(_mm256_cmpeq_epi##B(a, b))     \
                                                : (c & 3) == 1 ? ssc_vk##B(_mm256_cmpgt_epi##B(b, a))     \
                                                : (c & 3) == 2 ? m ^ ssc_vk##B(_mm256_cmpgt_epi##B(a, b)) \
                                                               : 0;                                       \
    return (c & 4) ? m ^ r : r;                                                                           \
  }                                                                                                       \
  SSI uint64_t ssc_cu##B(__m256i a, __m256i b, int c) {                                                   \
    return (c & 3) == 0 ? ssc_ci##B(a, b, c) : ssc_ci##B(a ^ ssc_sg##B, b ^ ssc_sg##B, c);                \
  }                                                                                                       \
  SSI uint64_t ssc_ts##B(__m256i a, __m256i b, int c) { return ssc_ci##B(a & b, _mm256_setzero_si256(), c); }
SSC_C0(8)
SSC_C0(16)
SSC_C0(32)
SSC_C0(64)

// Float compare as a bit mask; c is an AVX _CMP_ predicate.
SSI uint64_t ssc_cs32(__m256 a, __m256 b, const int c) { return (uint64_t)_mm256_movemask_ps(_mm256_cmp_ps(a, b, c)); }

// Expression for compare helper f on operands a, b at each width: 512 joins the masks of the halves, 128 keeps only the
// bits of its own lanes.
#define SSC_CE512(f, K, B, c) (f##B(a.lo, b.lo, c) | f##B(a.hi, b.hi, c) << (256 / B))
#define SSC_CE256(f, K, B, c) f##B(a, b, c)
#define SSC_CE128(f, K, B, c) (f##B(ssc_up##K(a), ssc_up##K(b), c) & SSC_ALL(128, B))

// Compare intrinsic n##_mask with fixed predicate c, and its form under a mask (result ANDed with k).
#define SSC_C1(W, B, n, f, c)                                                                                     \
  SSI SSC_M(W, B) SSC_N(W, n##_mask)(SSC_T(W, i) a, SSC_T(W, i) b) { return (SSC_M(W, B))SSC_CE##W(f, i, B, c); } \
  SSI SSC_M(W, B) SSC_N(W, mask_##n##_mask)(SSC_M(W, B) k, SSC_T(W, i) a, SSC_T(W, i) b) {                        \
    return (SSC_M(W, B))(k & SSC_CE##W(f, i, B, c));                                                              \
  }
// The compares of one signedness e (i or u).
#define SSC_C2(W, B, e)                      \
  SSC_C1(W, B, cmpeq_ep##e##B, ssc_c##e, 0)  \
  SSC_C1(W, B, cmplt_ep##e##B, ssc_c##e, 1)  \
  SSC_C1(W, B, cmple_ep##e##B, ssc_c##e, 2)  \
  SSC_C1(W, B, cmpneq_ep##e##B, ssc_c##e, 4) \
  SSC_C1(W, B, cmpge_ep##e##B, ssc_c##e, 5)  \
  SSC_C1(W, B, cmpgt_ep##e##B, ssc_c##e, 6)
// Both, with test, testn, movm (mask to all-ones lanes) and movepi_mask (top bits of the lanes to a mask).
#define SSC_C3(W, B)                                                                                   \
  SSC_C2(W, B, i)                                                                                      \
  SSC_C2(W, B, u)                                                                                      \
  SSC_C1(W, B, test_epi##B, ssc_ts, 4)                                                                 \
  SSC_C1(W, B, testn_epi##B, ssc_ts, 0)                                                                \
  SSI SSC_T(W, i) SSC_N(W, movm_epi##B)(SSC_M(W, B) k) { return ssc_bz##W##_##B(k, ssc_s32_##W(-1)); } \
  SSI SSC_M(W, B) SSC_N(W, movepi##B##_mask)(SSC_T(W, i) a) { return (SSC_M(W, B))SSC_VK##W(B); }
#define SSC_VK512(B) ssc_vk512_##B(a.lo, a.hi)
#define SSC_VK128(B) ssc_vk##B(ssc_upi(a))
SSC_C3(512, 8)
SSC_C3(512, 16)
SSC_C3(512, 32)
SSC_C3(128, 8)
SSC_C1(256, 16, cmplt_epu16, ssc_cu, 1)
SSC_C1(512, 64, test_epi64, ssc_ts, 4)

SSI __mmask16 _mm512_cmp_ps_mask(__m512 a, __m512 b, const int c) { return (__mmask16)SSC_CE512(ssc_cs, s, 32, c); }

SSI __mmask16 _mm512_mask_cmp_ps_mask(__mmask16 k, __m512 a, __m512 b, const int c) {
  return (__mmask16)(k & SSC_CE512(ssc_cs, s, 32, c));
}

// Operations on mask registers of B bits as plain integer arithmetic. U, u = integer type and name suffix of the
// _cvtmask conversions. Shift counts of B or more give 0.
#define SSC_KO(B, U, u)                                                                     \
  SSI __mmask##B _kand_mask##B(__mmask##B a, __mmask##B b) { return a & b; }                \
  SSI __mmask##B _kandn_mask##B(__mmask##B a, __mmask##B b) { return ~a & b; }              \
  SSI __mmask##B _kor_mask##B(__mmask##B a, __mmask##B b) { return a | b; }                 \
  SSI __mmask##B _knot_mask##B(__mmask##B a) { return (__mmask##B) ~a; }                    \
  SSI __mmask##B _kshiftli_mask##B(__mmask##B a, unsigned c) {                              \
    return (c & 255) >= B ? 0 : (__mmask##B)(a << (c & 255));                               \
  }                                                                                         \
  SSI __mmask##B _kshiftri_mask##B(__mmask##B a, unsigned c) {                              \
    return (c & 255) >= B ? 0 : (__mmask##B)(a >> (c & 255));                               \
  }                                                                                         \
  SSI unsigned char _kortestz_mask##B##_u8(__mmask##B a, __mmask##B b) { return !(a | b); } \
  SSI U _cvtmask##B##_##u(__mmask##B a) { return a; }                                       \
  SSI __mmask##B _cvt##u##_mask##B(U a) { return (__mmask##B)a; }                           \
  SSI __mmask##B _load_mask##B(__mmask##B* p) { return *p; }                                \
  SSI void _store_mask##B(__mmask##B* p, __mmask##B a) { *p = a; }
SSC_KO(16, unsigned, u32)
SSC_KO(32, unsigned, u32)
SSC_KO(64, unsigned long long, u64)
#define _mm512_kand _kand_mask16
#define _mm512_kandn _kandn_mask16
#define _mm512_kor _kor_mask16

// kunpackw: the low 16 bits of b below those of a.
SSI __mmask32 _mm512_kunpackw(__mmask32 a, __mmask32 b) { return a << 16 | (b & 65535); }

// A 512-bit fused multiply-add from the 256-bit one on each half; mask3 keeps operand c in lanes whose bit is clear.
#define SSC_FM(n)                                                               \
  SSI __m512 _mm512_##n(__m512 a, __m512 b, __m512 c) {                         \
    return ssc_mks(_mm256_##n(a.lo, b.lo, c.lo), _mm256_##n(a.hi, b.hi, c.hi)); \
  }
SSC_FM(fmadd_ps)
SSC_FM(fmsub_ps)
SSC_FM(fnmadd_ps)
SSC_MK3(512, s, 32, fmsub_ps, __m512, __m512)

SSI __m512 _mm512_mask3_fmadd_ps(__m512 a, __m512 b, __m512 c, __mmask16 k) {
  return ssc_o512s(ssc_bl512_32(k, ssc_i512s(c), ssc_i512s(_mm512_fmadd_ps(a, b, c))));
}

SSI __m512 _mm512_abs_ps(__m512 a) { return _mm512_andnot_ps(_mm512_set1_ps(-0.0f), a); }

// roundscale: rounds to a multiple of 2^-M, M = bits 4..7 of c, rounding mode = low 4 bits, by scaling up, rounding and
// scaling back. With M > 0, lanes not below 1e9 in magnitude, and NaN, pass unchanged.
SSC_N1I(s, roundscale_ps, if (!(c >> 4)) return _mm256_round_ps(a, c & 15); float m = (float)(1 << ((c >> 4) & 15));
        return _mm256_blendv_ps(
            a, _mm256_mul_ps(_mm256_round_ps(_mm256_mul_ps(a, _mm256_set1_ps(m)), c & 15), _mm256_set1_ps(1.f / m)),
            _mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), a), _mm256_set1_ps(1e9f), _CMP_LT_OQ));)
// reduce: what roundscale removes, a - roundscale(a, c).
SSC_N1I(s, reduce_ps, return _mm256_sub_ps(a, _mm256_roundscale_ps(a, c));)

// a * 2^n for four floats, multiplied in double and rounded once to float; n + 1023 must be a valid double exponent.
SSI __m128 ssc_scf4(__m128 a, __m128i n) {
  return _mm256_cvtpd_ps(
      _mm256_mul_pd(_mm256_cvtps_pd(a),
                    (__m256d)_mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm_add_epi32(n, _mm_set1_epi32(1023))), 52)));
}

// scalef: a * 2^floor(b); b is first clamped to +-400.
SSC_N2(s, scalef_ps,
       __m256i n = _mm256_cvtps_epi32(_mm256_floor_ps(_mm256_min_ps(_mm256_set1_ps(400.f),
                                                                    _mm256_max_ps(_mm256_set1_ps(-400.f), b))));
       return _mm256_set_m128(ssc_scf4(_mm256_extractf128_ps(a, 1), ssc_hi128i(n)), ssc_scf4(ssc_dns(a), ssc_dni(n)));)
SSC_MK2(512, s, 32, scalef_ps)

// getexp: the unbiased exponent of |a| as a float. A denormal has its bit pattern converted to float, which normalises
// it, and 149 is subtracted; zero gives -inf, infinity and NaN give a * a.
SSI __m256 _mm256_getexp_ps(__m256 a) {
  __m256 x = _mm256_andnot_ps(_mm256_set1_ps(-0.f), a);
  __m256 dn = _mm256_cmp_ps(x, _mm256_set1_ps(1.17549435e-38f), _CMP_LT_OQ);
  __m256 y = _mm256_blendv_ps(x, _mm256_cvtepi32_ps((__m256i)x), dn);
  __m256 e = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32((__m256i)y, 23), _mm256_set1_epi32(127)));
  e = _mm256_sub_ps(e, _mm256_and_ps(dn, _mm256_set1_ps(149.f)));
  e = _mm256_blendv_ps(e, _mm256_set1_ps(-__builtin_inff()), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_EQ_OQ));
  return _mm256_blendv_ps(e, _mm256_mul_ps(a, a), _mm256_cmp_ps(x, _mm256_set1_ps(__builtin_inff()), _CMP_NLT_UQ));
}
SSC_H1(s, getexp_ps)

// getmant for floats. iv and sc are the two fields of the immediate of VGETMANTPS. iv = 0 gives every result the
// exponent of 1 and iv = 2 that of 0.5; with iv = 1 odd exponents, and with iv = 3 mantissas from 1.5 on, get the lower
// one. Bit 0 of sc clears the sign; bit 1 turns negative lanes into NaN. The kernels use one value of each field.
// Denormals are normalised as in getexp_ps. lo is one exponent step (1 << 23) in lanes whose result lies in [0.5,1),
// else 0; zero and infinity give a mantissa of 1, NaN gives a + a.
constexpr int _MM_MANT_NORM_1_2 = 0, _MM_MANT_SIGN_zero = 1;

SSI __m256 _mm256_getmant_ps(__m256 a, int iv, int sc) {
  __m256 sg = _mm256_set1_ps(-0.f), x = _mm256_andnot_ps(sg, a),
         dn = _mm256_cmp_ps(x, _mm256_set1_ps(1.17549435e-38f), _CMP_LT_OQ);
  __m256i y = (__m256i)_mm256_blendv_ps(x, _mm256_cvtepi32_ps((__m256i)x), dn), m = y & _mm256_set1_epi32(0x7FFFFF),
          one = _mm256_set1_epi32(1 << 23), lo;
  if (iv == 0) lo = _mm256_setzero_si256();
  else if (iv == 1) lo = (~y ^ (__m256i)dn) & one;
  else if (iv == 2) lo = one;
  else lo = _mm256_slli_epi32(y, 1) & one;
  lo = _mm256_andnot_si256((__m256i)_mm256_or_ps(_mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_EQ_OQ),
                                                 _mm256_cmp_ps(x, _mm256_set1_ps(__builtin_inff()), _CMP_EQ_OQ)),
                           lo);
  __m256 r = (__m256)(m | _mm256_sub_epi32(_mm256_set1_epi32(127 << 23), lo));
  if (!(sc & 1)) r = _mm256_or_ps(r, _mm256_and_ps(a, sg));
  if (sc & 2)
    r = _mm256_blendv_ps(r, (__m256)_mm256_set1_epi32((int)0xFFC00000),
                         _mm256_cmp_ps(a, _mm256_setzero_ps(), _CMP_LT_OQ));
  return _mm256_blendv_ps(r, _mm256_add_ps(a, a), _mm256_cmp_ps(a, a, _CMP_UNORD_Q));
}

SSI __m512 _mm512_getmant_ps(__m512 a, int iv, int sc) {
  return ssc_mks(_mm256_getmant_ps(a.lo, iv, sc), _mm256_getmant_ps(a.hi, iv, sc));
}

// range: c bit 0 = max instead of min, bit 1 = compare absolute values; bits 2..3 pick the sign of the result: 0 that
// of a, 1 that of the chosen value, 2 clear, 3 set. Compared as integers: ox, oy map the bit patterns to signed
// integers in the order of the floats. There is no special handling of NaN.
SSI __m256 _mm256_range_ps(__m256 a, __m256 b, const int c) {
  __m256i s = ssc_sg32, x = (__m256i)a, y = (__m256i)b, ax = x & ~s, ay = y & ~s;
  __m256i ox = x ^ (_mm256_cmpgt_epi32(_mm256_setzero_si256(), x) & ~s);
  __m256i oy = y ^ (_mm256_cmpgt_epi32(_mm256_setzero_si256(), y) & ~s);
  if (c & 2) {
    ox = ax;
    oy = ay;
  }
  __m256i g = _mm256_cmpgt_epi32(ox, oy);
  if (c & 2) g |= _mm256_cmpeq_epi32(ox, oy) & _mm256_cmpgt_epi32(x, y);
  __m256i r = (c & 1) ? _mm256_blendv_epi8(y, x, g) : _mm256_blendv_epi8(x, y, g);
  int m = (c >> 2) & 3;
  if (m == 0) r = (r & ~s) | (x & s);
  else if (m == 2) r = r & ~s;
  else if (m == 3) r = r | s;
  return (__m256)r;
}
SSC_H2I(s, range_ps)

// Conversion between lanes of equal width (KI in, KO out): the 512-bit form from the 256-bit one.
#define SSC_CVH(KO, KI, n) \
  SSI SSC_T(512, KO) _mm512_##n(SSC_T(512, KI) a) { return ssc_mk##KO(_mm256_##n(a.lo), _mm256_##n(a.hi)); }
SSC_CVH(s, i, cvtepi32_ps)
SSC_CVH(i, s, cvtps_epi32)
SSC_MK(512, 512, i, 32, __mmask16, cvtps_epi32, (__m512 a), (a))
SSC_CVH(i, s, cvttps_epi32)

// Unsigned 32-bit to float: high and low 16 bits are converted exactly and joined by one fused multiply-add.
SSI __m256 _mm256_cvtepu32_ps(__m256i a) {
  return _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(a, 16)), _mm256_set1_ps(65536.f),
                         _mm256_cvtepi32_ps(a & ssc_w16));
}
SSC_CVH(s, i, cvtepu32_ps)

// Widening by two: the 512-bit form takes a 256-bit source and converts each 128-bit half with the 256-bit form.
#define SSC_WD2(K, n) \
  SSI SSC_T(512, K) _mm512_##n(__m256i a) { return ssc_mk##K(_mm256_##n(ssc_dni(a)), _mm256_##n(ssc_hi128i(a))); }
SSC_WD2(i, cvtepi8_epi16)
SSC_WD2(i, cvtepu8_epi16)
SSC_WD2(i, cvtepu16_epi32)
SSC_WD2(s, cvtph_ps)

SSI __m512i _mm512_cvtepu8_epi32(__m128i a) {
  return ssc_mki(_mm256_cvtepu8_epi32(a), _mm256_cvtepu8_epi32(_mm_srli_si128(a, 8)));
}

// Puts the 64-bit quarters back in order after an AVX2 pack, which works within each 128-bit lane.
#define ssc_fix(x) _mm256_permute4x64_epi64(x, 0xD8)

// ssc_n<bits><kind>(a, b): narrows the lanes of a, then those of b, to half their width, in order, into one vector.
// Kind: none = truncate, s = signed saturation, us = unsigned saturation.
SSI __m256i ssc_n16(__m256i a, __m256i b) {
  __m256i m = _mm256_set1_epi16(255);
  return ssc_fix(_mm256_packus_epi16(a & m, b & m));
}

SSI __m256i ssc_n16s(__m256i a, __m256i b) { return ssc_fix(_mm256_packs_epi16(a, b)); }

SSI __m256i ssc_n32(__m256i a, __m256i b) { return ssc_fix(_mm256_packus_epi32(a & ssc_w16, b & ssc_w16)); }

SSI __m256i ssc_n32s(__m256i a, __m256i b) { return ssc_fix(_mm256_packs_epi32(a, b)); }

#define ssc_z _mm256_setzero_si256()

// Narrowing integer conversions; those by four chain the steps by two.
SSI __m256i _mm512_cvtepi32_epi16(__m512i a) { return ssc_n32(a.lo, a.hi); }

SSI __m128i _mm512_cvtepi32_epi8(__m512i a) { return ssc_dni(ssc_n16(ssc_n32(a.lo, a.hi), ssc_z)); }

SSI __m128i _mm512_cvtsepi32_epi8(__m512i a) { return ssc_dni(ssc_n16s(ssc_n32s(a.lo, a.hi), ssc_z)); }

SSI void _mm512_mask_cvtepi32_storeu_epi8(void* p, __mmask16 k, __m512i a) {
  ssc_ms128_8(p, k, _mm512_cvtepi32_epi8(a));
}

// Permutes. The order byte of PSHUFD has two bits for each result lane, lane 3 at the top. _MM_PERM_wxyz spells it in
// letters: A to D name the source lanes 0 to 3, and the first letter serves lane 3.
using _MM_PERM_ENUM = int;

constexpr int ssc_order(const char* letters) {
  int order = 0;
  while (*letters) order = 4 * order + (*letters++ - 'A');
  return order;
}

#define SSC_ORDER(w) constexpr int _MM_PERM_##w = ssc_order(#w);
SSC_ORDER(AAAA)
SSC_ORDER(BBBB)
SSC_ORDER(CCCC)
SSC_ORDER(DDDD)
SSC_ORDER(BAAA)
SSC_ORDER(BADC)
SSC_ORDER(CBAA)
SSC_ORDER(CDAB)
SSC_ORDER(DBCA)

// Byte lookup in the 32-byte table t. n = index & 15 in each byte; s4 holds index bit 4 in each byte's top bit and
// picks the upper 16 bytes of t.
SSI __m256i ssc_lut32(__m256i n, __m256i s4, __m256i t) {
  return _mm256_blendv_epi8(_mm256_shuffle_epi8(_mm256_permute2x128_si256(t, t, 0), n),
                            _mm256_shuffle_epi8(_mm256_permute2x128_si256(t, t, 0x11), n), s4);
}

// Result byte j = t[x[j] & 31]: a permute of 32 bytes across both 128-bit lanes.
SSI __m256i ssc_perm32b(__m256i x, __m256i t) {
  return ssc_lut32(x & _mm256_set1_epi8(15), _mm256_slli_epi16(x, 3), t);
}

// permutexvar and permutex2var for floats through the integer forms, and the masked integer forms; mask2 keeps the
// index vector x in lanes whose mask bit is clear.
SSI __m512 _mm512_permutexvar_ps(__m512i x, __m512 t) { return ssc_o512s(_mm512_permutexvar_epi32(x, ssc_i512s(t))); }

SSI __m512 _mm512_permutex2var_ps(__m512 a, __m512i x, __m512 b) {
  return ssc_o512s(_mm512_permutex2var_epi32(ssc_i512s(a), x, ssc_i512s(b)));
}
SSC_MK2(512, i, 16, permutexvar_epi16)
SSC_MK2(512, i, 32, permutexvar_epi32)
SSC_MK3(512, i, 16, permutex2var_epi16, __m512i, __m512i)
SSC_MK3(512, i, 32, permutex2var_epi32, __m512i, __m512i)

SSI __m512i _mm512_mask2_permutex2var_epi32(__m512i a, __m512i x, __mmask16 k, __m512i b) {
  return ssc_bl512_32(k, x, _mm512_permutex2var_epi32(a, x, b));
}

// Dwords n .. n+7 of the 16-dword sequence hi:lo (lo holds dwords 0..7), n = 0..7.
SSI __m256i ssc_al(__m256i lo, __m256i hi, int n) {
  __m256i m = _mm256_permute2x128_si256(lo, hi, 0x21);
  switch (n) {
    case 0: return lo;
    case 1: return _mm256_alignr_epi8(m, lo, 4);
    case 2: return _mm256_alignr_epi8(m, lo, 8);
    case 3: return _mm256_alignr_epi8(m, lo, 12);
    case 4: return m;
    case 5: return _mm256_alignr_epi8(hi, m, 4);
    case 6: return _mm256_alignr_epi8(hi, m, 8);
    default: return _mm256_alignr_epi8(hi, m, 12);
  }
}

SSI __m512i _mm512_alignr_epi32(__m512i a, __m512i b, const int c) {
  int n = c & 15;
  return n < 8 ? ssc_mki(ssc_al(b.lo, b.hi, n), ssc_al(b.hi, a.lo, n))
               : ssc_mki(ssc_al(b.hi, a.lo, n - 8), ssc_al(a.lo, a.hi, n - 8));
}

SSI __m512i _mm512_alignr_epi64(__m512i a, __m512i b, const int c) { return _mm512_alignr_epi32(a, b, 2 * c); }
SSC_MK2I(512, i, 32, alignr_epi32)

// 128-bit quarter n of a vector (n & 1 for 256 bits, n & 3 for 512 bits).
SSI __m128i ssc_q256(__m256i a, int n) { return (n & 1) ? ssc_hi128i(a) : ssc_dni(a); }

SSI __m128i ssc_q512(__m512i a, int n) { return ssc_q256((n & 2) ? a.hi : a.lo, n); }

// A 256-bit vector made of two 128-bit quarters of a: quarter c & 3 below, quarter (c >> 2) & 3 above. The switch gives
// permute2x128 a constant immediate in every case.
SSI __m256i ssc_pick(__m512i a, int c) {
  switch (c & 15) {
#define SSC_PK(n) \
  case n: return _mm256_permute2x128_si256(a.lo, a.hi, (n & 3) | ((n >> 2) << 4));
    SSC_PK(0)
    SSC_PK(1)
    SSC_PK(2)
    SSC_PK(3)
    SSC_PK(4)
    SSC_PK(5)
    SSC_PK(6)
    SSC_PK(7)
    SSC_PK(8)
    SSC_PK(9)
    SSC_PK(10)
    SSC_PK(11)
    SSC_PK(12)
    SSC_PK(13)
    SSC_PK(14)
    default: return _mm256_permute2x128_si256(a.lo, a.hi, 0x33);
  }
}

SSI __m128i _mm512_extracti32x4_epi32(__m512i a, const int c) { return ssc_q512(a, c); }

SSI __m512i _mm512_broadcast_i32x4(__m128i a) {
  return ssc_mki(_mm256_broadcastsi128_si256(a), _mm256_broadcastsi128_si256(a));
}
SSC_MK(512, 512, i, 32, __mmask16, broadcast_i32x4, (__m128i a), (a))

// shuffle_<n>: the lower half of the result is picked from the quarters of a, the upper half from those of b, by the
// bit fields of c.
#define SSC_Q(K, n)                                                                             \
  SSI SSC_T(512, K) _mm512_shuffle_##n(SSC_T(512, K) a, SSC_T(512, K) b, const int c) {         \
    return ssc_o512##K(ssc_mki(ssc_pick(ssc_i512##K(a), c), ssc_pick(ssc_i512##K(b), c >> 4))); \
  }
SSC_Q(i, i32x4)
SSC_Q(i, i64x2)
SSC_Q(s, f32x4)

// Extract, insert and broadcast of a 256-bit half of a 512-bit vector.
#define SSC_HF(K, n, t)                                                                                     \
  SSI SSC_T(256, K) _mm512_extract##n##_##t(SSC_T(512, K) a, const int c) { return (c & 1) ? a.hi : a.lo; } \
  SSI SSC_T(512, K) _mm512_insert##n(SSC_T(512, K) a, SSC_T(256, K) b, const int c) {                       \
    if (c & 1) a.hi = b;                                                                                    \
    else a.lo = b;                                                                                          \
    return a;                                                                                               \
  }                                                                                                         \
  SSI SSC_T(512, K) _mm512_broadcast_##n(SSC_T(256, K) a) { return ssc_mk##K(a, a); }
SSC_HF(i, i64x4, epi64)
SSC_HF(s, f32x8, ps)

SSI __m512i _mm512_broadcastw_epi16(__m128i a) {
  __m256i x = _mm256_broadcastw_epi16(a);
  return ssc_mki(x, x);
}

// Compress and expand of dwords and qwords. ssc_cpx: the positions of the set bits of k (8 bits), in rising order, as
// dword indices; the remaining indices are 0.
SSI __m256i ssc_cpx(uint32_t k) {
  ssc_u256 at;
  at.i = ssc_z;
  for (int n = 0; k; k &= k - 1) at.i32[n++] = __builtin_ctz(k);
  return at.i;
}

// ssc_cp<W>: moves the dwords of a whose bit in k is set to the front, in order. The lanes behind them hold unspecified
// data; the callers blend or mask them away.
SSI __m256i ssc_cp256(uint32_t k, __m256i a) { return _mm256_permutevar8x32_epi32(a, ssc_cpx(k & 255)); }

// Both halves are compressed alone; the upper one is then rotated up by the count n of the lower one, so that it
// follows the lower one in the low half and its overflow lies at the start of the high half.
SSI __m512i ssc_cp512(uint32_t k, __m512i a) {
  __m256i p = ssc_cp256(k, a.lo), q = ssc_cp256(k >> 8, a.hi), n = _mm256_set1_epi32(__builtin_popcount(k & 255)),
          i = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
  q = _mm256_permutevar8x32_epi32(q, _mm256_sub_epi32(i, n));
  return ssc_mki(_mm256_blendv_epi8(q, p, _mm256_cmpgt_epi32(n, i)), q);
}

// ssc_k32_<B>: a mask over lanes of B bits as a mask over dwords (each qword bit becomes two bits).
#define ssc_k32_32(k) ((uint32_t)(k))
#define ssc_k32_64(k) (_pdep_u32(k, 0x5555) * 3)

// compress and expand for width W and lanes of B bits. Compress works on dwords and keeps the first popcount(m) of
// them; expand is scalar.
#define SSC_CP(W, K, B, n)                                                                                \
  SSI SSC_T(W, K) SSC_N(W, mask_compress_##n)(SSC_T(W, K) s, SSC_M(W, B) k, SSC_T(W, K) a) {              \
    uint32_t m = ssc_k32_##B(k & SSC_ALL(W, B));                                                          \
    return ssc_o##W##K(                                                                                   \
        ssc_bl##W##_32((1u << __builtin_popcount(m)) - 1, ssc_i##W##K(s), ssc_cp##W(m, ssc_i##W##K(a)))); \
  }                                                                                                       \
  SSI SSC_T(W, K) SSC_N(W, maskz_compress_##n)(SSC_M(W, B) k, SSC_T(W, K) a) {                            \
    uint32_t m = ssc_k32_##B(k & SSC_ALL(W, B));                                                          \
    return ssc_o##W##K(ssc_bz##W##_32((1u << __builtin_popcount(m)) - 1, ssc_cp##W(m, ssc_i##W##K(a))));  \
  }                                                                                                       \
  SSI SSC_T(W, K) SSC_N(W, mask_expand_##n)(SSC_T(W, K) s, SSC_M(W, B) k, SSC_T(W, K) a) {                \
    ssc_u##W x, r;                                                                                        \
    x.K = a;                                                                                              \
    r.K = s;                                                                                              \
    int c = 0;                                                                                            \
    for (uint64_t m = k & SSC_ALL(W, B); m; m &= m - 1) r.u##B[__builtin_ctzll(m)] = x.u##B[c++];         \
    return r.K;                                                                                           \
  }                                                                                                       \
  SSI SSC_T(W, K) SSC_N(W, maskz_expand_##n)(SSC_M(W, B) k, SSC_T(W, K) a) {                              \
    return SSC_N(W, mask_expand_##n)(ssc_o##W##K(ssc_zero##W()), k, a);                                   \
  }
SSC_CP(512, i, 32, epi32)
SSC_CP(512, i, 64, epi64)
SSC_CP(512, s, 32, ps)

// Gathers and scatters of dwords, lane by lane; c = byte scale. A gather keeps s in lanes whose bit is clear.
#define SSC_GA(K, n)                                                                                           \
  SSI SSC_T(512, K) _mm512_mask_i32gather_##n(SSC_T(512, K) s, __mmask16 k, __m512i x, const void* p, int c) { \
    ssc_u512 r, v;                                                                                             \
    r.K = s;                                                                                                   \
    v.i = x;                                                                                                   \
    for (int j = 0; j < 16; j++)                                                                               \
      if ((k >> j) & 1) __builtin_memcpy(&r.u32[j], (const char*)p + (int64_t)v.i32[j] * c, 4);                \
    return r.K;                                                                                                \
  }                                                                                                            \
  SSI SSC_T(512, K) _mm512_i32gather_##n(__m512i x, const void* p, int c) {                                    \
    return _mm512_mask_i32gather_##n(ssc_o512##K(ssc_zero512()), (__mmask16)-1, x, p, c);                      \
  }                                                                                                            \
  SSI void _mm512_mask_i32scatter_##n(void* p, __mmask16 k, __m512i x, SSC_T(512, K) a, int c) {               \
    ssc_u512 r, v;                                                                                             \
    r.K = a;                                                                                                   \
    v.i = x;                                                                                                   \
    for (int j = 0; j < 16; j++)                                                                               \
      if ((k >> j) & 1) __builtin_memcpy((char*)p + (int64_t)v.i32[j] * c, &r.u32[j], 4);                      \
  }
SSC_GA(i, epi32)
SSC_GA(s, ps)

// Reductions, by the recursion that Intel's Intrinsics Guide gives for them: the upper half of the lanes that are left is
// joined to the lower half until one lane is left. This fixes the order of floating-point sums. left = bytes of v that
// still count; E = type of a lane.
#define SSC_RD(K, E, n, op)                                                                             \
  template <int left, class V> static inline __attribute__((__always_inline__)) E ssc_rd_##n(V v) {     \
    if constexpr (left == 64) return ssc_rd_##n<32>(_mm256_##op(v.hi, v.lo));                           \
    else if constexpr (left == 32)                                                                      \
      return ssc_rd_##n<16>(_mm_##op(ssc_o128##K(ssc_hi128i(ssc_i256##K(v))), ssc_dn##K(v)));           \
    else if constexpr (left > sizeof(E)) {                                                              \
      constexpr int swap = left == 16 ? _MM_PERM_BADC : _MM_PERM_CDAB;                                  \
      return ssc_rd_##n<left / 2>(_mm_##op(v, ssc_o128##K(_mm_shuffle_epi32(ssc_i128##K(v), swap))));   \
    } else {                                                                                            \
      E lane;                                                                                           \
      __builtin_memcpy(&lane, &v, sizeof lane);                                                         \
      return lane;                                                                                      \
    }                                                                                                   \
  }                                                                                                     \
  SSI E _mm512_reduce_##n(SSC_T(512, K) a) { return ssc_rd_##n<64>(a); }
// The same with a masked form, for lanes of 32 bits. id = bit pattern of the neutral element, put in lanes that the mask
// leaves out.
#define SSC_RD32(K, E, n, op, id)                                                                         \
  SSC_RD(K, E, n, op)                                                                                     \
  SSI E _mm512_mask_reduce_##n(__mmask16 k, SSC_T(512, K) a) {                                            \
    return _mm512_reduce_##n(ssc_o512##K(ssc_bl512_32(k, _mm512_set1_epi32((int)(id)), ssc_i512##K(a)))); \
  }
SSC_RD32(i, int, add_epi32, add_epi32, 0)
SSC_RD32(i, int, or_epi32, or_epi32, 0)
SSC_RD32(i, int, min_epi32, min_epi32, INT32_MAX)
SSC_RD32(i, int, max_epi32, max_epi32, INT32_MIN)
SSC_RD32(i, unsigned, min_epu32, min_epu32, -1)
SSC_RD32(s, float, add_ps, add_ps, 0)
SSC_RD32(s, float, min_ps, min_ps, 0x7F800000)
SSC_RD32(s, float, max_ps, max_ps, 0xFF800000)
SSC_RD(i, long long, add_epi64, add_epi64)
SSC_RD(i, long long, or_epi64, or_epi64)

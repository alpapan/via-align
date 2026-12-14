// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd128_gen.h: portable definitions of the x86 intrinsics offered by simd128.h, written on the compiler's generic
// 128-bit vector types.
// Each function has the name and the semantics of the intrinsic in Intel's manual (SSE to SSE4, AVX, AVX2, FMA, F16C,
// BMI); 256-bit types are structs of two 128-bit halves, lo and hi.
// Most definitions are stamped out by the S128_ macros below. Where S128_SSE2 is defined, the SSE and SSE2 section is
// left out.

#pragma GCC system_header
#define S128_I __m128i
// Defines the integer intrinsic _mm_<n> of two operands as the whole-vector expression E, in which a and b are the
// operands cast to the vector type T.
#define S128_2(n, T, E)                        \
  S128G S128_I _mm_##n(S128_I a_, S128_I b_) { \
    T a = (T)a_, b = (T)b_;                    \
    return (S128_I)(E);                        \
  }
// Defines _mm_<n>_ps and _mm_<n>_pd as the vector expression E of a and b.
#define S128_F2(n, E)                                                    \
  S128G __m128 _mm_##n##_ps(__m128 a, __m128 b) { return (__m128)(E); } \
  S128G __m128d _mm_##n##_pd(__m128d a, __m128d b) { return (__m128d)(E); }
// Scalar form _mm_<n>_ss: lane 0 from the packed form, the other lanes from a.
#define S128_S2(n)                                \
  S128G __m128 _mm_##n##_ss(__m128 a, __m128 b) { \
    a[0] = _mm_##n##_ps(a, b)[0];                 \
    return a;                                     \
  }
// S128_P<N>(E, x): a list of N names built from x, each preceded by the type E (empty E: the names alone).
// S128_R<N>(x): the same names in reverse order.
#define S128_P2(E, x) E x##0, E x##1
#define S128_P4(E, x) S128_P2(E, x##a), S128_P2(E, x##b)
#define S128_P8(E, x) S128_P4(E, x##a), S128_P4(E, x##b)
#define S128_P16(E, x) S128_P8(E, x##a), S128_P8(E, x##b)
#define S128_R2(x) x##1, x##0
#define S128_R4(x) S128_R2(x##b), S128_R2(x##a)
#define S128_R8(x) S128_R4(x##b), S128_R4(x##a)
#define S128_R16(x) S128_R8(x##b), S128_R8(x##a)

// Shuffle of the 2N lanes of a (indices 0 to N-1) and b (N to 2N-1): result lane j takes index E.
#define S128_PERM(T, N, a, b, E) \
  ({                             \
    T m_;                        \
    S128_FOR (N) m_[j] = (E);    \
    __builtin_shuffle(a, b, m_); \
  })

#ifndef S128_SSE2
// setr (arguments from lane 0 up) and set (highest lane first) for N lanes of type E.
#define S128_SET(T, V, n, E, N)                                            \
  S128G T _mm_setr_##n(S128_P##N(E, x)) { return (T)(V){S128_P##N(, x)}; } \
  S128G T _mm_set_##n(S128_P##N(E, x)) { return (T)(V){S128_R##N(x)}; }
S128_SET(S128_I, sv_i8, epi8, char, 16)
S128_SET(S128_I, sv_i16, epi16, short, 8)
S128_SET(S128_I, sv_i32, epi32, int, 4)
S128_SET(S128_I, sv_i64, epi64x, long long, 2)
S128_SET(__m128, sv_f32, ps, float, 4)

// Lanes that the braces leave out are zero.
S128G S128_I _mm_setzero_si128() { return sv_i64{}; }

S128G __m128 _mm_setzero_ps() { return sv_f32{}; }

S128G __m128 _mm_set_ss(float a) { return sv_f32{a}; }

#define S128_CAST(n, A, B) \
  S128G B _mm_cast##n(A a) { return (B)a; }
S128_CAST(si128_ps, S128_I, __m128)
S128_CAST(si128_pd, S128_I, __m128d)
S128_CAST(pd_ps, __m128d, __m128)

// Whole-register loads and stores; the aligned forms promise 16-byte alignment.
#define S128_LS(T, n)                                                                          \
  S128G T _mm_load_##n(const void* p) { return s128_get<T>(__builtin_assume_aligned(p, 16)); } \
  S128G T _mm_loadu_##n(const void* p) { return s128_get<T>(p); }                              \
  S128G void _mm_store_##n(void* p, T a) { s128_put(__builtin_assume_aligned(p, 16), a); }     \
  S128G void _mm_storeu_##n(void* p, T a) { s128_put(p, a); }
S128_LS(sv_i64, si128)
S128_LS(sv_f32, ps)

// Loads and stores of the lowest 32 or 64 bits; a load clears the rest of the register.
#define S128_LP(n, V, E)                                                            \
  S128G S128_I _mm_loadu_##n(const void* p) { return (S128_I)(V){s128_get<E>(p)}; } \
  S128G void _mm_storeu_##n(void* p, S128_I a) { s128_put<E>(p, ((V)a)[0]); }
S128_LP(si32, sv_i32, int32_t)
S128_LP(si64, sv_i64, long long)
#define _mm_loadl_epi64 _mm_loadu_si64
#define _mm_storel_epi64 _mm_storeu_si64

S128G __m128 _mm_load_ss(const void* p) { return (__m128)_mm_loadu_si32(p); }

S128G __m128 _mm_load1_ps(const void* p) { return (__m128)_mm_set1_epi32(s128_get<int>(p)); }

// Load into the high 64 bits, which keeps the low ones of a, and stores from the low or the high 64 bits.
#define S128_HL(T, n)                                                                 \
  S128G T _mm_loadh_##n(T a, const void* p) {                                         \
    sv_i64 x = (sv_i64)a;                                                             \
    x[1] = s128_get<long long>(p);                                                    \
    return (T)x;                                                                      \
  }                                                                                   \
  S128G void _mm_storel_##n(void* p, T a) { s128_put<long long>(p, ((sv_i64)a)[0]); } \
  S128G void _mm_storeh_##n(void* p, T a) { s128_put<long long>(p, ((sv_i64)a)[1]); }
S128_HL(__m128, pi)
S128_HL(__m128d, pd)

S128G void _mm_prefetch(const void* p, int) { __builtin_prefetch(p); }

// Wrapping add and subtract, on unsigned lanes so that overflow is defined.
#define S128_AS(n, op)              \
  S128_2(n##_epi8, sv_u8, a op b)   \
  S128_2(n##_epi16, sv_u16, a op b) \
  S128_2(n##_epi32, sv_u32, a op b) \
  S128_2(n##_epi64, sv_u64, a op b)
S128_AS(add, +)
S128_AS(sub, -)
S128_2(and_si128, sv_u64, a & b)
S128_2(or_si128, sv_u64, a | b)
S128_2(xor_si128, sv_u64, a ^ b)
S128_2(andnot_si128, sv_u64, ~a & b)
S128_2(cmpeq_epi8, sv_i8, a == b)
S128_2(cmpgt_epi8, sv_i8, a > b)
S128_2(cmpeq_epi16, sv_i16, a == b)
S128_2(cmpgt_epi16, sv_i16, a > b)
S128_2(cmpeq_epi32, sv_i32, a == b)
S128_2(cmpgt_epi32, sv_i32, a > b)
S128_2(mullo_epi16, sv_u16, a * b)
S128_2(mul_epu32, sv_u64, (a & 0xffffffffu) * (b & 0xffffffffu))

// Logical shifts by an immediate; a count of B or more gives zero.
#define S128_SH(B)                                                                                                     \
  S128G S128_I _mm_slli_epi##B(S128_I a, int c) { return (unsigned)c < B ? (S128_I)((sv_u##B)a << c) : S128_I{0, 0}; } \
  S128G S128_I _mm_srli_epi##B(S128_I a, int c) { return (unsigned)c < B ? (S128_I)((sv_u##B)a >> c) : S128_I{0, 0}; }
// Arithmetic right shifts; a count of B or more fills each lane with its sign.
#define S128_SA(B) \
  S128G S128_I _mm_srai_epi##B(S128_I a, int c) { return (S128_I)((sv_i##B)a >> ((unsigned)c < B ? c : B - 1)); }
S128_SH(16)
S128_SH(32)
S128_SH(64)
S128_SA(16)
S128_SA(32)

// Byte shifts of the whole register; index 16 selects a zero byte of the second operand.
S128G S128_I _mm_slli_si128(S128_I a, const int c) {
  return (S128_I)S128_PERM(sv_u8, 16, (sv_u8)a, sv_u8{}, j >= (c & 255) ? j - (c & 255) : 16);
}

S128G S128_I _mm_srli_si128(S128_I a, const int c) {
  return (S128_I)S128_PERM(sv_u8, 16, (sv_u8)a, sv_u8{}, (c & 255) < 16 ? j + (c & 255) : 16);
}

#define S128_UP(B, N)                                                              \
  S128_2(unpacklo_epi##B, sv_u##B, S128_PERM(sv_u##B, N, a, b, j / 2 + j % 2 * N)) \
  S128_2(unpackhi_epi##B, sv_u##B, S128_PERM(sv_u##B, N, a, b, N / 2 + j / 2 + j % 2 * N))
S128_UP(8, 16)
S128_UP(16, 8)
S128_UP(32, 4)
S128_UP(64, 2)

// Float forms of bitwise and unpack operations, through the integer forms m.
#define S128_AF(n, m) \
  S128G __m128 _mm_##n##_ps(__m128 a, __m128 b) { return (__m128)_mm_##m((S128_I)a, (S128_I)b); }
S128_AF(unpacklo, unpacklo_epi32)
S128_AF(unpackhi, unpackhi_epi32)
S128_AF(and, and_si128)
S128_AF(or, or_si128)
S128_AF(xor, xor_si128)
S128_AF(andnot, andnot_si128)

S128G S128_I _mm_shuffle_epi32(S128_I a, const int c) {
  return (S128_I)S128_PERM(sv_u32, 4, (sv_u32)a, (sv_u32)a, c >> 2 * j & 3);
}

S128G S128_I _mm_shufflelo_epi16(S128_I a, const int c) {
  return (S128_I)S128_PERM(sv_u16, 8, (sv_u16)a, (sv_u16)a, j < 4 ? c >> 2 * j & 3 : j);
}

S128G S128_I _mm_shufflehi_epi16(S128_I a, const int c) {
  return (S128_I)S128_PERM(sv_u16, 8, (sv_u16)a, (sv_u16)a, j < 4 ? j : 4 + (c >> 2 * (j & 3) & 3));
}

S128G __m128 _mm_shuffle_ps(__m128 a, __m128 b, const int c) {
  return (__m128)S128_PERM(sv_u32, 4, (sv_u32)a, (sv_u32)b, (c >> 2 * j & 3) + j / 2 * 4);
}

S128G __m128d _mm_shuffle_pd(__m128d a, __m128d b, const int c) {
  return (__m128d)S128_PERM(sv_u64, 2, (sv_u64)a, (sv_u64)b, (c >> j & 1) + 2 * j);
}

S128G __m128 _mm_movehl_ps(__m128 a, __m128 b) { return (__m128)_mm_unpackhi_epi64((S128_I)b, (S128_I)a); }

S128G __m128 _mm_movelh_ps(__m128 a, __m128 b) { return (__m128)_mm_unpacklo_epi64((S128_I)a, (S128_I)b); }

S128G __m128 _mm_move_ss(__m128 a, __m128 b) {
  sv_i32 x = (sv_i32)a;
  x[0] = ((sv_i32)b)[0];
  return (__m128)x;
}

S128G int _mm_movemask_ps(__m128 a) {
  const sv_u32 x = (sv_u32)a >> 31;
  return x[0] | x[1] << 1 | x[2] << 2 | x[3] << 3;
}

S128G int _mm_movemask_pd(__m128d a) {
  const sv_u64 x = (sv_u64)a >> 63;
  return x[0] | x[1] << 1;
}

S128G int _mm_extract_epi16(S128_I a, const int c) { return ((sv_u16)a)[c & 7]; }

S128G S128_I _mm_insert_epi16(S128_I a, int x, const int c) {
  sv_i16 r = (sv_i16)a;
  r[c & 7] = x;
  return (S128_I)r;
}

// Lane 0 of v, read as lanes of the vector type V.
template <class V, class T> S128 auto s128_low(T v) { return ((V)v)[0]; }

S128G int _mm_cvtsi128_si32(S128_I a) { return s128_low<sv_i32>(a); }

S128G long long _mm_cvtsi128_si64(S128_I a) { return s128_low<sv_i64>(a); }

S128G S128_I _mm_cvtsi32_si128(int a) { return (S128_I)sv_i32{a, 0, 0, 0}; }

S128G S128_I _mm_cvtsi64_si128(long long a) { return S128_I{a, 0}; }

S128G float _mm_cvtss_f32(__m128 a) { return s128_low<sv_f32>(a); }

S128_F2(add, a + b)
S128_F2(sub, a - b)
S128_F2(mul, a * b)
S128_F2(div, a / b)
S128_F2(cmpeq, a == b)
S128_F2(cmplt, a < b)
S128_F2(cmple, a <= b)
S128_F2(cmpgt, a > b)
S128_F2(cmpneq, ~(a == b))
S128_F2(cmpnlt, ~(a < b))
S128_F2(cmpnle, ~(a <= b))
S128_F2(cmpord, (a == a) & (b == b))
S128_F2(cmpunord, ~((a == a) & (b == b)))
S128_S2(add)
S128_S2(div)
S128_S2(min)
S128_S2(max)

// The mask is moved as bits, not as a float value.
S128G __m128 _mm_cmpgt_ss(__m128 a, __m128 b) { return _mm_move_ss(a, _mm_cmpgt_ps(a, b)); }

S128G __m128 _mm_cvtpd_ps(__m128d a) { return __m128{(float)a[0], (float)a[1], 0, 0}; }

// Lane 0 rounded in the current mode; a value outside the range of int gives INT32_MIN.
S128G int _mm_cvtss_si32(__m128 a) {
  const double v = __builtin_rintf(a[0]);
  return v > -2147483649. && v < 2147483648. ? (int)v : INT32_MIN;
}

S128G __m128 _mm_cvtsi32_ss(__m128 a, int b) {
  a[0] = b;
  return a;
}
#endif

// SSE3, SSSE3 and SSE4 calls, built on the SSE2 calls above or on the compiler's vectors.
S128G __m128 _mm_movehdup_ps(__m128 a) { return (__m128)_mm_shuffle_epi32((S128_I)a, 0xF5); }

S128G __m128 _mm_moveldup_ps(__m128 a) { return (__m128)_mm_shuffle_epi32((S128_I)a, 0xA0); }

// The odd 16-bit lanes of a, then those of b. The values fit 16 bits after the shift, so the pack never saturates.
S128G S128_I s128_odd16(S128_I a, S128_I b) { return _mm_packs_epi32(_mm_srai_epi32(a, 16), _mm_srai_epi32(b, 16)); }

// The even 16-bit lanes of a, then those of b: moved to the odd places first.
S128G S128_I s128_even16(S128_I a, S128_I b) { return s128_odd16(_mm_slli_epi32(a, 16), _mm_slli_epi32(b, 16)); }

// The even lanes of a, b are gathered into one vector, the odd lanes into another, and the two are added.
S128G S128_I _mm_hadd_epi32(S128_I a, S128_I b) {
  return _mm_add_epi32((S128_I)_mm_shuffle_ps((__m128)a, (__m128)b, 0x88),
                       (S128_I)_mm_shuffle_ps((__m128)a, (__m128)b, 0xDD));
}

// sign_epiB: a negated where b < 0, zero where b == 0, else a.
#define S128_SG(B) S128_2(sign_epi##B, sv_u##B, ((sv_i##B)b < 0 ? -a : a) & ~(sv_u##B)(b == 0))
S128_SG(8)
S128_SG(16)
S128_SG(32)

// Bytes c .. c + 15 of the 32 bytes b (low), a (high); beyond them zeros come in.
S128G S128_I _mm_alignr_epi8(S128_I a, S128_I b, const int c) {
  const int n = c & 255;
  return n < 16 ? (S128_I)S128_PERM(sv_u8, 16, (sv_u8)b, (sv_u8)a, j + n) : _mm_srli_si128(a, n - 16);
}

S128_2(cmpeq_epi64, sv_i64, a == b)
S128_2(cmpgt_epi64, sv_i64, a > b)
S128_2(mullo_epi32, sv_u32, a * b)

// blendv: a lane comes from b where the top bit of the mask lane is set, else from a.
S128G S128_I _mm_blendv_epi8(S128_I a, S128_I b, S128_I m) { return (S128_I)((sv_i8)m < 0 ? (sv_i8)b : (sv_i8)a); }

S128G __m128 _mm_blendv_ps(__m128 a, __m128 b, __m128 m) { return (__m128)((sv_i32)m < 0 ? (sv_i32)b : (sv_i32)a); }

// blend: lane j comes from b where bit j of c is set, else from a.
S128G S128_I _mm_blend_epi16(S128_I a, S128_I b, const int c) {
  return (S128_I)S128_PERM(sv_u16, 8, (sv_u16)a, (sv_u16)b, j + (c >> j & 1) * 8);
}

S128G S128_I _mm_blend_epi32(S128_I a, S128_I b, const int c) {
  return (S128_I)S128_PERM(sv_u32, 4, (sv_u32)a, (sv_u32)b, j + (c >> j & 1) * 4);
}

S128G __m128 _mm_blend_ps(__m128 a, __m128 b, const int c) { return (__m128)_mm_blend_epi32((S128_I)a, (S128_I)b, c); }

S128G int _mm_extract_epi32(S128_I a, const int c) { return ((sv_i32)a)[c & 3]; }

S128G S128_I _mm_insert_epi32(S128_I a, int x, const int c) {
  sv_i32 r = (sv_i32)a;
  r[c & 3] = x;
  return (S128_I)r;
}

// c: bits 7:6 pick the lane of b, bits 5:4 the lane of a that it replaces, bits 3:0 the lanes set to zero.
S128G __m128 _mm_insert_ps(__m128 a, __m128 b, const int c) {
  sv_i32 r = (sv_i32)a;
  r[c >> 4 & 3] = ((sv_i32)b)[c >> 6 & 3];
  S128_FOR (4)
    if (c >> j & 1) r[j] = 0;
  return (__m128)r;
}

// 1 if a & b is all zero.
S128G int _mm_testz_si128(S128_I a, S128_I b) {
  a &= b;
  return !(a[0] | a[1]);
}

// AVX, AVX2, FMA and F16C calls on 128 bits. cmp: the predicate is c & 15, so signalling and quiet forms are not told
// apart. testz_ps reads the sign bits of the lanes only.
// The <xmmintrin.h> of g++ 16 has a _mm_cmp_ps of its own, which takes the predicates from 8 on with AVX alone and, as a
// plain function, would be chosen over this template. So the name stands for another one from here on.
#undef _mm_cmp_ps
#define _mm_cmp_ps s128_cmp_ps
S128G __m128 _mm_cmp_ps(__m128 a, __m128 b, const int c) {
  switch (c & 15) {
    case 0: return _mm_cmpeq_ps(a, b);
    case 1: return _mm_cmplt_ps(a, b);
    case 2: return _mm_cmple_ps(a, b);
    case 3: return _mm_cmpunord_ps(a, b);
    case 4: return _mm_cmpneq_ps(a, b);
    case 5: return _mm_cmpnlt_ps(a, b);
    case 6: return _mm_cmpnle_ps(a, b);
    case 7: return _mm_cmpord_ps(a, b);
    case 8: return _mm_or_ps(_mm_cmpeq_ps(a, b), _mm_cmpunord_ps(a, b));
    case 9: return _mm_cmpnle_ps(b, a);
    case 10: return _mm_cmpnlt_ps(b, a);
    case 11: return _mm_setzero_ps();
    case 12: return _mm_and_ps(_mm_cmpneq_ps(a, b), _mm_cmpord_ps(a, b));
    case 13: return _mm_cmple_ps(b, a);
    case 14: return _mm_cmplt_ps(b, a);
    default: return (__m128)_mm_set1_epi32(-1);
  }
}

S128G int _mm_testz_ps(__m128 a, __m128 b) { return !_mm_movemask_ps(_mm_and_ps(a, b)); }

S128G __m128 _mm_permute_ps(__m128 a, const int c) { return (__m128)_mm_shuffle_epi32((S128_I)a, c & 255); }

S128G __m128d _mm_permute_pd(__m128d a, const int c) { return _mm_shuffle_pd(a, a, c & 3); }

S128G S128_I _mm_broadcastd_epi32(S128_I a) { return _mm_shuffle_epi32(a, 0); }

S128G S128_I _mm_broadcastw_epi16(S128_I a) { return _mm_shuffle_epi32(_mm_shufflelo_epi16(a, 0), 0); }

S128G S128_I _mm_broadcastq_epi64(S128_I a) { return _mm_unpacklo_epi64(a, a); }

S128G __m128 _mm_broadcastss_ps(__m128 a) { return (__m128)_mm_broadcastd_epi32((S128_I)a); }

// Masked load and store, a lane being on where the top bit of its mask lane is set. The load never touches another
// page for a lane that is off: all 16 bytes are read only if they lie in one 4096-byte page and some lane is on, else
// lane by lane. The store leaves the memory of lanes that are off alone.
S128G S128_I _mm_maskload_epi32(const void* p, S128_I m) {
  if (__builtin_expect(((uintptr_t)p & 4095) <= 4080, 1) && ((m[0] | m[1]) & 0x8000000080000000ull))
    return (S128_I)((sv_i32)s128_get<sv_i64>(p) & ((sv_i32)m < 0));
  sv_i32 r = {};
  S128_FOR (4)
    if (((sv_i32)m)[j] < 0) r[j] = s128_get<int32_t>((const char*)p + 4 * j);
  return (S128_I)r;
}

S128G void _mm_maskstore_epi32(void* p, S128_I m, S128_I a) {
  S128_FOR (4)
    if (((sv_i32)m)[j] < 0) s128_put<int32_t>((char*)p + 4 * j, ((sv_i32)a)[j]);
}

// Fused multiply-add a * b + c in lane 0, rounded once; the upper lanes of a are kept.
S128G __m128 _mm_fmadd_ss(__m128 a, __m128 b, __m128 c) {
  a[0] = __builtin_fmaf(a[0], b[0], c[0]);
  return a;
}

// Half precision (IEEE 754 binary16) to float. Normal numbers get the exponent rebiased, subnormal ones are m * 2^-24,
// and a NaN becomes quiet with its payload kept.
S128G float _cvtsh_ss(unsigned short h) {
  const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = h & 0x7c00, m = h & 0x3ff;
  const float t = m * 0x1p-24f;
  const uint32_t u = s | (e == 0x7c00 ? 0x7f800000 | m << 13 | (m ? 0x400000 : 0)
                          : e         ? ((e | m) << 13) + 0x38000000
                                      : s128_get<uint32_t>(&t));
  return s128_get<float>(&u);
}

S128G __m128 _mm_cvtph_ps(S128_I a) {
  __m128 r;
  S128_FOR (4) r[j] = _cvtsh_ss(((sv_u16)a)[j]);
  return r;
}

// Lane j of the result is dword x[j] & 7 of the two registers t.
S128G S128_I s128_perm32x8(S128_P2(S128_I, t), S128_I x) {
  const S128_I t[] = {S128_P2(, t)};
  const sv_u32 i = (sv_u32)x & 7;
  sv_u32 r;
  S128_FOR (4) r[j] = s128_get<uint32_t>((const uint32_t*)t + i[j]);
  return (S128_I)r;
}

// 256-bit calls. A 256-bit vector is a struct of two 128-bit halves, lo and hi. In the macros below K names the kind (i
// integer, s float, d double); S128_Y_K is the 256-bit type and S128_X_K the 128-bit type of that kind.
#define S128_Y_i __m256i
#define S128_Y_s __m256
#define S128_Y_d __m256d
#define S128_X_i __m128i
#define S128_X_s __m128
// S128_H1, H2, H3: define _mm256_n with one, two or three operands as _mm_n applied to each half. S128_H2N does the
// same where the 128-bit call has another name m.
#define S128_H1(K, n) \
  S128G S128_Y_##K _mm256_##n(S128_Y_##K a) { return s128_mk##K(_mm_##n(a.lo), _mm_##n(a.hi)); }
#define S128_H2N(K, n, m)                                        \
  S128G S128_Y_##K _mm256_##n(S128_Y_##K a, S128_Y_##K b) {      \
    return s128_mk##K(_mm_##m(a.lo, b.lo), _mm_##m(a.hi, b.hi)); \
  }
#define S128_H2(K, n) S128_H2N(K, n, n)
#define S128_H3(K, n)                                                        \
  S128G S128_Y_##K _mm256_##n(S128_Y_##K a, S128_Y_##K b, S128_Y_##K c) {    \
    return s128_mk##K(_mm_##n(a.lo, b.lo, c.lo), _mm_##n(a.hi, b.hi, c.hi)); \
  }
// One operand and an immediate c: the low half gets c, the high half c >> sh.
#define S128_H1I(K, n, m, sh)                                    \
  S128G S128_Y_##K _mm256_##n(S128_Y_##K a, const int c) {       \
    return s128_mk##K(_mm_##m(a.lo, c), _mm_##m(a.hi, c >> sh)); \
  }
// Two operands and an immediate: the low half gets c & mk, the high half (c >> sh) & mk.
#define S128_H2I(K, n, mk, sh)                                                         \
  S128G S128_Y_##K _mm256_##n(S128_Y_##K a, S128_Y_##K b, const int c) {               \
    return s128_mk##K(_mm_##n(a.lo, b.lo, c & mk), _mm_##n(a.hi, b.hi, c >> sh & mk)); \
  }
// Shifts whose count is a 128-bit vector: both halves use the same count.
#define S128_H1X(n) \
  S128G __m256i _mm256_##n(__m256i a, __m128i c) { return s128_mki(_mm_##n(a.lo, c), _mm_##n(a.hi, c)); }
// Apply the defining macro F to a name at element widths 8, 16, 32 (S128_I3), also 64 (S128_I4).
#define S128_I3(F, n) F(i, n##8) F(i, n##16) F(i, n##32)
#define S128_I4(F, n) \
  S128_I3(F, n)       \
  F(i, n##64)
S128_I4(S128_H2, add_epi)
S128_I4(S128_H2, sub_epi)
S128_I4(S128_H2, unpacklo_epi)
S128_I4(S128_H2, unpackhi_epi)
S128_I4(S128_H2, cmpeq_epi)
S128_I4(S128_H2, cmpgt_epi)
S128_I3(S128_H2, max_epi)
S128_I3(S128_H2, max_epu)
S128_I3(S128_H2, min_epi)
S128_I3(S128_H2, min_epu)
S128_I3(S128_H1, abs_epi)
S128_I3(S128_H2, sign_epi)

// Two-operand integer calls that exist for 8- and 16-bit elements only.
#define S128_B2(n) \
  S128_H2(i, n##8) \
  S128_H2(i, n##16)
S128_B2(adds_epi)
S128_B2(adds_epu)
S128_B2(subs_epi)
S128_B2(subs_epu)
S128_B2(avg_epu)
S128_H2(i, shuffle_epi8)
S128_H2(i, sad_epu8)
S128_H3(i, blendv_epi8)
S128_H2(i, mullo_epi16)
S128_H2(i, mulhi_epi16)
S128_H2(i, mulhi_epu16)
S128_H2(i, mulhrs_epi16)
S128_H2(i, maddubs_epi16)
S128_H2(i, madd_epi16)
S128_H2(i, mullo_epi32)
S128_H2(i, mul_epu32)
S128_H2(i, packs_epi16)
S128_H2(i, packus_epi16)
S128_H2(i, packs_epi32)
S128_H2(i, packus_epi32)
S128_H2(i, hadd_epi32)
S128_H2(i, sllv_epi32)
S128_H2(i, srlv_epi32)
S128_H2(i, srav_epi32)
S128_H2(i, sllv_epi64)
S128_H2N(i, and_si256, and_si128)
S128_H2N(i, or_si256, or_si128)
S128_H2N(i, xor_si256, xor_si128)
S128_H2N(i, andnot_si256, andnot_si128)

// Both forms of a shift of B-bit elements: count as an immediate and count in a 128-bit vector.
#define S128_HS(n, B)                      \
  S128_H1I(i, n##i_epi##B, n##i_epi##B, 0) \
  S128_H1X(n##_epi##B)
S128_H1I(i, slli_epi16, slli_epi16, 0)
S128_HS(sll, 32)
S128_H1I(i, slli_epi64, slli_epi64, 0)
S128_HS(srl, 16)
S128_HS(srl, 32)
S128_H1I(i, srli_epi64, srli_epi64, 0)
S128_H1I(i, srai_epi16, srai_epi16, 0)
S128_HS(sra, 32)
S128_H1I(i, slli_si256, slli_si128, 0)
S128_H1I(i, shuffle_epi32, shuffle_epi32, 0)
S128_H1I(i, shufflehi_epi16, shufflehi_epi16, 0)
S128_H1I(s, permute_ps, permute_ps, 0)
S128_H1I(d, permute_pd, permute_pd, 2)
S128_H1I(s, round_ps, round_ps, 0)
S128_H2I(i, alignr_epi8, 255, 0)
S128_H2I(i, blend_epi16, 255, 0)
S128_H2I(i, blend_epi32, 15, 4)
S128_H2I(s, blend_ps, 15, 4)
S128_H2I(s, shuffle_ps, 255, 0)
S128_H2I(s, cmp_ps, 31, 0)
S128_H2(s, add_ps)
S128_H2(s, sub_ps)
S128_H2(s, mul_ps)
S128_H2(d, mul_pd)
S128_H2(s, div_ps)
S128_H2(s, min_ps)
S128_H2(s, max_ps)
S128_H2(s, and_ps)
S128_H2(s, or_ps)
S128_H2(s, xor_ps)
S128_H2(s, andnot_ps)
S128_H2(s, unpacklo_ps)
S128_H2(s, unpackhi_ps)
S128_H1(s, sqrt_ps)
S128_H3(s, blendv_ps)
S128_H3(s, fmadd_ps)
S128_H1(s, movehdup_ps)
S128_H1(s, moveldup_ps)

// Mode 1 of the ROUND instructions rounds down.
S128G __m256 _mm256_floor_ps(__m256 a) { return s128_mks(_mm_round_ps(a.lo, 1), _mm_round_ps(a.hi, 1)); }

S128G __m256 _mm256_permutevar_ps(__m256 a, __m256i b) {
  return s128_mks(_mm_permutevar_ps(a.lo, b.lo), _mm_permutevar_ps(a.hi, b.hi));
}

S128G __m256 _mm256_fmsub_ps(__m256 a, __m256 b, __m256 c) { return _mm256_fmadd_ps(a, b, -c); }

S128G __m256 _mm256_fnmadd_ps(__m256 a, __m256 b, __m256 c) { return _mm256_fmadd_ps(-a, b, c); }

// _mm256_setr_, _mm256_set_ and _mm256_set1_ for element type E, N elements in each half. setr takes the lowest element
// first, set the highest first; u names the first N arguments and v the last N.
#define S128_YSET(K, n, E, N)                                                    \
  S128G S128_Y_##K _mm256_setr_##n(S128_P##N(E, u), S128_P##N(E, v)) {           \
    return s128_mk##K(_mm_set_##n(S128_R##N(u)), _mm_set_##n(S128_R##N(v)));     \
  }                                                                              \
  S128G S128_Y_##K _mm256_set_##n(S128_P##N(E, u), S128_P##N(E, v)) {            \
    return s128_mk##K(_mm_set_##n(S128_P##N(, v)), _mm_set_##n(S128_P##N(, u))); \
  }                                                                              \
  S128G S128_Y_##K _mm256_set1_##n(E a) {                                        \
    const S128_X_##K x = _mm_set1_##n(a);                                        \
    return s128_mk##K(x, x);                                                     \
  }
S128_YSET(i, epi8, char, 16)
S128_YSET(i, epi16, short, 8)
S128_YSET(i, epi32, int, 4)
S128_YSET(i, epi64x, long long, 2)
S128_YSET(s, ps, float, 4)

// Calls that exist once for each kind: zero, loads and stores, building from and splitting into halves, casts between
// 128 and 256 bits, permutes of whole halves, and the test calls. n, w, x, m are the name suffixes of the kind: cast
// name, 256-bit name, 128-bit name, half type. Aligned forms assume only 16-byte alignment, and the widening cast
// zeroes the upper half.
#define S128_YK(K, n, w, x, m)                                                                                         \
  S128G S128_Y_##K _mm256_setzero_##w() { return s128_mk##K(_mm_setzero_##x(), _mm_setzero_##x()); }                   \
  S128G S128_Y_##K _mm256_load_##w(const void* p) {                                                                    \
    p = __builtin_assume_aligned(p, 16);                                                                               \
    return s128_mk##K(s128_get<decltype(S128_Y_##K::lo)>(p), s128_get<decltype(S128_Y_##K::lo)>((const char*)p + 16)); \
  }                                                                                                                    \
  S128G S128_Y_##K _mm256_loadu_##w(const void* p) {                                                                   \
    return s128_mk##K(s128_get<decltype(S128_Y_##K::lo)>(p), s128_get<decltype(S128_Y_##K::lo)>((const char*)p + 16)); \
  }                                                                                                                    \
  S128G void _mm256_storeu_##w(void* p, S128_Y_##K a) {                                                                \
    s128_put(p, a.lo);                                                                                                 \
    s128_put((char*)p + 16, a.hi);                                                                                     \
  }                                                                                                                    \
  S128G void _mm256_store_##w(void* p, S128_Y_##K a) { _mm256_storeu_##w(__builtin_assume_aligned(p, 16), a); }        \
  S128G S128_Y_##K _mm256_set_##m(S128_X_##K h, S128_X_##K l) { return s128_mk##K(l, h); }                             \
  S128G S128_Y_##K _mm256_setr_##m(S128_X_##K l, S128_X_##K h) { return s128_mk##K(l, h); }                            \
  S128G S128_X_##K _mm256_cast##n##256_##n##128(S128_Y_##K a) { return a.lo; }                                         \
  S128G S128_Y_##K _mm256_zext##n##128_##n##256(S128_X_##K a) { return s128_mk##K(a, _mm_setzero_##x()); }             \
  S128G S128_Y_##K _mm256_cast##n##128_##n##256(S128_X_##K a) { return s128_mk##K(a, _mm_setzero_##x()); }             \
  S128G S128_X_##K _mm256_extractf128_##w(S128_Y_##K a, const int c) { return c & 1 ? a.hi : a.lo; }                   \
  S128G S128_Y_##K _mm256_insertf128_##w(S128_Y_##K a, S128_X_##K b, const int c) {                                    \
    (c & 1 ? a.hi : a.lo) = b;                                                                                         \
    return a;                                                                                                          \
  }                                                                                                                    \
  S128G S128_X_##K s128_half(S128_Y_##K a, S128_Y_##K b, int c) {                                                      \
    return c & 8 ? _mm_setzero_##x() : c & 2 ? c & 1 ? b.hi : b.lo : c & 1 ? a.hi : a.lo;                              \
  }                                                                                                                    \
  S128G S128_Y_##K _mm256_permute2f128_##w(S128_Y_##K a, S128_Y_##K b, const int c) {                                  \
    return s128_mk##K(s128_half(a, b, c), s128_half(a, b, c >> 4));                                                    \
  }                                                                                                                    \
  S128G int _mm256_testz_##w(S128_Y_##K a, S128_Y_##K b) {                                                             \
    const S128_X_##K o = _mm_or_##x(_mm_and_##x(a.lo, b.lo), _mm_and_##x(a.hi, b.hi));                                 \
    return _mm_testz_##x(o, o);                                                                                        \
  }                                                                                                                    \
  S128G int _mm256_testc_##w(S128_Y_##K a, S128_Y_##K b) {                                                             \
    const S128_X_##K o = _mm_or_##x(_mm_andnot_##x(a.lo, b.lo), _mm_andnot_##x(a.hi, b.hi));                           \
    return _mm_testz_##x(o, o);                                                                                        \
  }
S128_YK(i, si, si256, si128, m128i)
S128_YK(s, ps, ps, ps, m128)
#define _mm256_extracti128_si256 _mm256_extractf128_si256
#define _mm256_inserti128_si256 _mm256_insertf128_si256
#define _mm256_permute2x128_si256 _mm256_permute2f128_si256

// Bit casts between the 256-bit kinds.
#define S128_YC(n, A, B) \
  S128G B _mm256_cast##n(A a) { return (B)a; }
S128_YC(ps_si256, __m256, __m256i)
S128_YC(si256_ps, __m256i, __m256)
S128_YC(pd_si256, __m256d, __m256i)
S128_YC(si256_pd, __m256i, __m256d)

S128G int _mm256_movemask_epi8(__m256i a) {
  return (unsigned)_mm_movemask_epi8(a.lo) | (unsigned)_mm_movemask_epi8(a.hi) << 16;
}

S128G int _mm256_movemask_pd(__m256d a) { return _mm_movemask_pd(a.lo) | _mm_movemask_pd(a.hi) << 2; }

// Extract and insert one B-bit element of type E; N is the number of elements in a half.
#define S128_YE(B, E, N)                                            \
  S128G E _mm256_extract_epi##B(__m256i a, const int c) {           \
    return _mm_extract_epi##B(c & N ? a.hi : a.lo, c & (N - 1));    \
  }                                                                 \
  S128G __m256i _mm256_insert_epi##B(__m256i a, E x, const int c) { \
    if (c & N) a.hi = _mm_insert_epi##B(a.hi, x, c & (N - 1));      \
    else a.lo = _mm_insert_epi##B(a.lo, x, c & (N - 1));            \
    return a;                                                       \
  }
S128_YE(16, int, 8)
S128_YE(32, int, 4)

S128G int _mm256_cvtsi256_si32(__m256i a) { return _mm_cvtsi128_si32(a.lo); }

S128G float _mm256_cvtss_f32(__m256 a) { return a.lo[0]; }

// Broadcast the lowest element of a 128-bit vector to all lanes of a 256-bit vector.
#define S128_YB(K, n)                         \
  S128G S128_Y_##K _mm256_##n(S128_X_##K a) { \
    a = _mm_##n(a);                           \
    return s128_mk##K(a, a);                  \
  }
S128_YB(i, broadcastw_epi16)
S128_YB(i, broadcastq_epi64)
S128_YB(s, broadcastss_ps)

S128G __m256i _mm256_broadcastsi128_si256(__m128i a) { return s128_mki(a, a); }

S128G __m256 _mm256_broadcast_ss(const float* p) {
  const __m128 x = _mm_load1_ps(p);
  return s128_mks(x, x);
}

S128G __m256 _mm256_broadcast_ps(const void* p) {
  const __m128 x = s128_get<sv_f32>(p);
  return s128_mks(x, x);
}

// Two 64-bit lanes of a, chosen by the low four bits of c (two bits for each lane): one half of permute4x64.
S128G __m128i s128_two64(__m256i a, int c) {
  return (__m128i)_mm_shuffle_pd((__m128d)(c & 2 ? a.hi : a.lo), (__m128d)(c & 8 ? a.hi : a.lo),
                                 (c & 1) | (c >> 1 & 2));
}

S128G __m256i _mm256_permute4x64_epi64(__m256i a, const int c) {
  return s128_mki(s128_two64(a, c), s128_two64(a, c >> 4));
}

S128G __m256i _mm256_permutevar8x32_epi32(__m256i a, __m256i x) {
  return s128_mki(s128_perm32x8(a.lo, a.hi, x.lo), s128_perm32x8(a.lo, a.hi, x.hi));
}

S128G __m256 _mm256_permutevar8x32_ps(__m256 a, __m256i x) {
  return (__m256)_mm256_permutevar8x32_epi32((__m256i)a, x);
}

// Widening conversions from a 128-bit input: the low half comes from the input as it is, the high half from the input
// shifted right by sh bytes. KO and KI are the kinds of the result and of the input.
#define S128_YW(KO, KI, n, sh)                                                            \
  S128G S128_Y_##KO _mm256_##n(S128_X_##KI a) {                                           \
    return s128_mk##KO(_mm_##n(a), _mm_##n((S128_X_##KI)_mm_srli_si128((__m128i)a, sh))); \
  }
S128_YW(d, s, cvtps_pd, 8)
S128_YW(s, i, cvtph_ps, 8)

// Conversions that keep the element width, done half by half.
#define S128_YV(KO, KI, n) \
  S128G S128_Y_##KO _mm256_##n(S128_Y_##KI a) { return s128_mk##KO(_mm_##n(a.lo), _mm_##n(a.hi)); }
S128_YV(s, i, cvtepi32_ps)
S128_YV(i, s, cvtps_epi32)
S128_YV(i, s, cvttps_epi32)

// The low 64 bits of the two half results are joined.
S128G __m128 _mm256_cvtpd_ps(__m256d a) {
  return (__m128)_mm_unpacklo_epi64((__m128i)_mm_cvtpd_ps(a.lo), (__m128i)_mm_cvtpd_ps(a.hi));
}

// Masked loads and stores, half by half, the second half 16 bytes further on.
S128G __m256i _mm256_maskload_epi32(const void* p, __m256i m) {
  return s128_mki(_mm_maskload_epi32(p, m.lo), _mm_maskload_epi32((const char*)p + 16, m.hi));
}

S128G void _mm256_maskstore_epi32(void* p, __m256i m, __m256i a) {
  _mm_maskstore_epi32(p, m.lo, a.lo);
  _mm_maskstore_epi32((char*)p + 16, m.hi, a.hi);
}

// Gathers of dwords, addressed by the indices x times the scale c.
S128G __m128i _mm_i32gather_epi32(const void* p, __m128i x, const int c) {
  sv_i32 r = {};
  S128_FOR (4) r[j] = s128_get<int32_t>((const char*)p + (long long)((sv_i32)x)[j] * c);
  return (__m128i)r;
}

S128G __m256i _mm256_i32gather_epi32(const void* p, __m256i x, const int c) {
  return s128_mki(_mm_i32gather_epi32(p, x.lo, c), _mm_i32gather_epi32(p, x.hi, c));
}

// BMI1, BMI2 and LZCNT calls for width B; U is the unsigned type, ll the suffix of the builtins. pext closes the gaps
// of the mask in place, lowest first: s128_close moves all that lies above the lowest gap down by its width, in the
// value and in the mask, until the mask is one run from bit 0. For a constant mask the loop has the fixed bound B / 2,
// the most gaps a mask can have.
#define S128_BIT(B, U, ll)                                                                   \
  S128G U _tzcnt_u##B(U a) { return s128_ctz##ll(a); }                                       \
  S128G U _lzcnt_u##B(U a) { return s128_clz##ll(a); }                                       \
  S128G U _bzhi_u##B(U a, U n) {                                                             \
    n &= 255;                                                                                \
    return n < B ? a & (((U)1 << n) - 1) : a;                                                \
  }                                                                                          \
  S128G U _pdep_u##B(U a, U m) {                                                             \
    U r = 0;                                                                                 \
    for (; m; m &= m - 1, a >>= 1) r |= m & -m & -(a & 1);                                   \
    return r;                                                                                \
  }                                                                                          \
  S128G void s128_close##B(U& a, U& m) {                                                     \
    const U low = m & ~(m + 1), gap = __builtin_ctz##ll(m ^ low) - __builtin_ctz##ll(m + 1); \
    a = (a & low) | (a & ~low) >> gap;                                                       \
    m = low | (m ^ low) >> gap;                                                              \
  }                                                                                          \
  S128G U _pext_u##B(U a, U m) {                                                             \
    a &= m;                                                                                  \
    if (__builtin_constant_p(m) & __builtin_constant_p(~m)) {                                \
      S128_FOR (B / 2)                                                                       \
        if (m & (m + 1)) s128_close##B(a, m);                                                \
    } else                                                                                   \
      while (m & (m + 1)) s128_close##B(a, m);                                               \
    return a;                                                                                \
  }
S128_BIT(32, unsigned, )
S128_BIT(64, unsigned long long, ll)

// ROL: the count is taken modulo the width of U; the bits that leave at the top come in at the bottom.
template <class U> S128 U s128_rol(U a, unsigned count) {
  constexpr unsigned width = 8 * sizeof(U);
  const unsigned up = count % width;
  return up == 0 ? a : (a << up) + (a >> (width - up));
}

S128G unsigned __rold(unsigned a, int c) { return s128_rol(a, c); }

S128G unsigned long long __rolq(unsigned long long a, int c) { return s128_rol(a, c); }

// From here on the count builtins treat a zero input as the instructions of the wider builds do.
#define __builtin_ctz s128_ctz
#define __builtin_ctzl s128_ctzll
#define __builtin_ctzll s128_ctzll
#define __builtin_clz s128_clz
#define __builtin_clzl s128_clzll
#define __builtin_clzll s128_clzll

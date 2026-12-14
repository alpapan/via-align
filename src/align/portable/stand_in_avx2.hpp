// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// stand_in_avx2.hpp: the 256-bit intrinsics, from the 128-bit ones.
#pragma once

using __m256i [[gnu::may_alias]] = portable::reg<long long, 32>;
using __m256d [[gnu::may_alias]] = portable::reg<double, 32>;
using __m256 [[gnu::may_alias]] = portable::reg<float, 32>;

namespace portable {
// g++ keeps the halves in registers best when the vector is seen as two 128-bit numbers.
typedef __int128 halves __attribute__((vector_size(32)));
FN __m128i lo(__m256i v) { return (__m128i)((halves)v)[0]; }
FN __m128i hi(__m256i v) { return (__m128i)((halves)v)[1]; }
FN __m256i join(__m128i a, __m128i b) { return (__m256i)halves{(__int128)a, (__int128)b}; }
FN __m128 lo(__m256 v) { return (__m128)lo((__m256i)v); }
FN __m128 hi(__m256 v) { return (__m128)hi((__m256i)v); }
FN __m256 join(__m128 a, __m128 b) { return (__m256)join((__m128i)a, (__m128i)b); }

// a * b + c, rounded once.
#if defined(STAND_IN_NEON)
FN __m128 fma4(__m128 a, __m128 b, __m128 c) { return vfmaq_f32(c, a, b); }
FN __m128 fnma4(__m128 a, __m128 b, __m128 c) { return vfmsq_f32(c, a, b); }
#else
// The product of two floats is exact in double. An inexact sum is moved to the neighbour whose last bit is odd,
// so that rounding it to float gives the once-rounded result.
FN f64x2 fma2(f64x2 a, f64x2 b, f64x2 c) {
    const f64x2 p = a * b, s = p + c, t = s - p, lost = (p - (s - t)) + (c - t);
    const i64x2 bits = (i64x2)s, up = lost > 0, down = lost < 0, even = (bits & 1) - 1, away = (up & (s > 0)) | (down & (s < 0));
    return (f64x2)(bits + ((up | down) & even & (~away | 1)));
}
FN __m128 fma4(__m128 a, __m128 b, __m128 c) {
    const f64x2 l = fma2(f64x2{a[0], a[1]}, f64x2{b[0], b[1]}, f64x2{c[0], c[1]}), h = fma2(f64x2{a[2], a[3]}, f64x2{b[2], b[3]}, f64x2{c[2], c[3]});
    return __m128{(float)l[0], (float)l[1], (float)h[0], (float)h[1]};
}
FN __m128 fnma4(__m128 a, __m128 b, __m128 c) { return fma4(-a, b, c); }
#endif

// Lane k of the result is lane (at[k] & 7) of a followed by b.
FN __m128i pick8(__m128i a, __m128i b, __m128i at) {
#if defined(STAND_IN_NEON)
    return (__m128i)vqtbl2q_u8(uint8x16x2_t{{(u8x16)a, (u8x16)b}}, (u8x16)(((u32x4)at & 7) * 0x04040404u + 0x03020100u));
#else
    uint32_t t[8]; std::memcpy(t, &a, 16); std::memcpy(t + 4, &b, 16);
    return (__m128i)EACH(u32x4, t[((u32x4)at)[k] & 7]);
#endif
}
template <int n> FN __m128i half(__m256i a, __m256i b) { return n & 8 ? __m128i{} : (n & 3) == 0 ? lo(a) : (n & 3) == 1 ? hi(a) : (n & 3) == 2 ? lo(b) : hi(b); }
template <int n> FN __m256i permute2(__m256i a, __m256i b) { return join(half<(n & 15)>(a, b), half<(n >> 4 & 15)>(a, b)); }
template <int n> FN __m256i permute4(__m256i a) { const __m128i l = lo(a), h = hi(a); return join(PICK(u64x2, l, h, n & 3, n >> 2 & 3), PICK(u64x2, l, h, n >> 4 & 3, n >> 6 & 3)); }
template <int n> FN __m256i slli256(__m256i a) { return join(_mm_slli_si128(lo(a), n), _mm_slli_si128(hi(a), n)); }
template <int n> FN __m256i alignr256(__m256i a, __m256i b) { return join(_mm_alignr_epi8(lo(a), lo(b), n), _mm_alignr_epi8(hi(a), hi(b), n)); }
template <int n> FN __m256i blend16x16(__m256i a, __m256i b) { return join(_mm_blend_epi16(lo(a), lo(b), n), _mm_blend_epi16(hi(a), hi(b), n)); }
template <int n> FN __m256 blend32x8(__m256 a, __m256 b) { return join(_mm_blend_ps(lo(a), lo(b), n & 15), _mm_blend_ps(hi(a), hi(b), n >> 4 & 15)); }
template <int n> FN __m256 shuffle8(__m256 a, __m256 b) { return join(_mm_shuffle_ps(lo(a), lo(b), n), _mm_shuffle_ps(hi(a), hi(b), n)); }
template <int n> FN __m128 compare4(__m128 a, __m128 b) {
    static_assert(n == 0x00 || n == 0x11 || n == 0x1d || n == 0x1e, "this comparison is not provided");
    return (__m128)(n == 0x00 ? a == b : n == 0x11 ? a < b : n == 0x1d ? a >= b : a > b);
}
template <int n> FN __m256 compare8(__m256 a, __m256 b) { return join(compare4<n>(lo(a), lo(b)), compare4<n>(hi(a), hi(b))); }
template <int scale> FN __m256 gather(const float* base, __m256i at) {
    const auto four = [base](__m128i at4) __attribute__((always_inline)) { return (__m128)EACH(f32x4, *(const float*)((const char*)base + (int64_t)((i32x4)at4)[k] * scale)); };
    return join(four(lo(at)), four(hi(at)));
}
}
// The predicates in use, by their numbers in the description of CMPPS. A compiler's SSE header may have the first as a macro.
#undef _CMP_EQ_OQ
enum { _CMP_EQ_OQ = 0, _CMP_LT_OQ = 17, _CMP_GE_OQ = 29, _CMP_GT_OQ = 30 };
#define _mm256_cmp_ps(a, b, n) portable::compare8<(n)>(a, b)
#define _mm256_permute2x128_si256(a, b, n) portable::permute2<(n)>(a, b)
#define _mm256_permute2f128_ps(a, b, n) ((__m256)portable::permute2<(n)>((__m256i)(a), (__m256i)(b)))
#define _mm256_permute4x64_epi64(a, n) portable::permute4<(n)>(a)
#define _mm256_slli_si256(a, n) portable::slli256<(n)>(a)
#define _mm256_alignr_epi8(a, b, n) portable::alignr256<(n)>(a, b)
#define _mm256_blend_epi16(a, b, n) portable::blend16x16<(n)>(a, b)
#define _mm256_blend_ps(a, b, n) portable::blend32x8<(n)>(a, b)
#define _mm256_shuffle_ps(a, b, n) portable::shuffle8<(n)>(a, b)
#define _mm256_extracti128_si256(a, n) portable::half<(n)>(a, __m256i{})
#define _mm256_extractf128_ps(a, n) ((__m128)portable::half<(n)>((__m256i)(a), __m256i{}))
#define _mm256_inserti128_si256(a, b, n) portable::permute2<((n) ? 0x20 : 0x12)>(a, _mm256_castsi128_si256(b))
#define _mm256_i32gather_ps(base, at, scale) portable::gather<(scale)>(base, at)

// The same 128-bit intrinsic on both halves.
#define ONE(T, name, S) FN T _mm256_##name(S a) { using namespace portable; return join(_mm_##name(lo(a)), _mm_##name(hi(a))); }
#define TWO_AS(T, name, half_name) FN T _mm256_##name(T a, T b) { using namespace portable; return join(_mm_##half_name(lo(a), lo(b)), _mm_##half_name(hi(a), hi(b))); }
#define TWO(name) TWO_AS(__m256i, name, name)
#define TWO_PS(name) TWO_AS(__m256, name, name)
#define THREE(T, name, half_name) FN T _mm256_##name(T a, T b, T c) { using namespace portable; return join(half_name(lo(a), lo(b), lo(c)), half_name(hi(a), hi(b), hi(c))); }
#define SHIFT(name, N) FN __m256i _mm256_##name(__m256i a, N n) { using namespace portable; return join(_mm_##name(lo(a), n), _mm_##name(hi(a), n)); }
#define SET1(T, name, type) FN T _mm256_##name(type x) { return portable::join(_mm_##name(x), _mm_##name(x)); }
TWO(add_epi8) TWO(add_epi16) TWO(add_epi32) TWO(add_epi64) TWO(sub_epi8) TWO(sub_epi16) TWO(sub_epi32) TWO(adds_epi16) TWO(subs_epi16) TWO(subs_epu16) TWO(avg_epu16)
TWO(cmpeq_epi8) TWO(cmpeq_epi16) TWO(cmpeq_epi32) TWO(cmpeq_epi64) TWO(cmpgt_epi8) TWO(cmpgt_epi16) TWO(cmpgt_epi32) TWO(cmpgt_epi64)
TWO(max_epi16) TWO(max_epi32) TWO(max_epu8) TWO(max_epu16) TWO(max_epu32) TWO(min_epi16) TWO(min_epu8) TWO(min_epu16)
TWO(madd_epi16) TWO(maddubs_epi16) TWO(mul_epu32) TWO(mulhi_epu16) TWO(mulhrs_epi16) TWO(sad_epu8)
TWO(packs_epi16) TWO(packs_epi32) TWO(shuffle_epi8) TWO(unpacklo_epi32) TWO(unpackhi_epi32)
TWO_AS(__m256i, and_si256, and_si128) TWO_AS(__m256i, andnot_si256, andnot_si128) TWO_AS(__m256i, or_si256, or_si128) TWO_AS(__m256i, xor_si256, xor_si128)
TWO_PS(add_ps) TWO_PS(mul_ps) TWO_PS(div_ps) TWO_PS(min_ps) TWO_PS(max_ps) TWO_PS(and_ps) TWO_PS(or_ps) TWO_PS(xor_ps) TWO_PS(hadd_ps) TWO_PS(unpacklo_ps) TWO_PS(unpackhi_ps)
ONE(__m256i, abs_epi16, __m256i) ONE(__m256i, abs_epi32, __m256i) ONE(__m256, sqrt_ps, __m256)
ONE(__m256, cvtepi32_ps, __m256i) ONE(__m256i, cvtps_epi32, __m256) ONE(__m256i, cvttps_epi32, __m256)
THREE(__m256i, blendv_epi8, _mm_blendv_epi8) THREE(__m256, blendv_ps, _mm_blendv_ps) THREE(__m256, fmadd_ps, fma4) THREE(__m256, fnmadd_ps, fnma4)
SHIFT(slli_epi16, int) SHIFT(slli_epi32, int) SHIFT(slli_epi64, int) SHIFT(srli_epi16, int) SHIFT(srli_epi32, int) SHIFT(srli_epi64, int) SHIFT(srai_epi16, int) SHIFT(sra_epi16, __m128i)
SET1(__m256i, set1_epi8, char) SET1(__m256i, set1_epi16, short) SET1(__m256i, set1_epi32, int) SET1(__m256i, set1_epi64x, long long) SET1(__m256, set1_ps, float)
#undef ONE
#undef TWO_AS
#undef TWO
#undef TWO_PS
#undef THREE
#undef SHIFT
#undef SET1

FN __m256i _mm256_loadu_si256(const __m256i* p) { return portable::join(_mm_loadu_si128((const __m128i*)p), _mm_loadu_si128((const __m128i*)p + 1)); }
FN __m256i _mm256_load_si256(const __m256i* p) { return _mm256_loadu_si256(p); }
FN __m256 _mm256_loadu_ps(const float* p) { return portable::join(_mm_loadu_ps(p), _mm_loadu_ps(p + 4)); }
FN __m256 _mm256_load_ps(const float* p) { return _mm256_loadu_ps(p); }
FN void _mm256_storeu_si256(__m256i* p, __m256i a) { _mm_storeu_si128((__m128i*)p, portable::lo(a)); _mm_storeu_si128((__m128i*)p + 1, portable::hi(a)); }
FN void _mm256_store_si256(__m256i* p, __m256i a) { _mm256_storeu_si256(p, a); }
FN void _mm256_storeu_ps(float* p, __m256 a) { _mm_storeu_ps(p, portable::lo(a)); _mm_storeu_ps(p + 4, portable::hi(a)); }
FN void _mm256_store_ps(float* p, __m256 a) { _mm256_storeu_ps(p, a); }
FN __m256i _mm256_maskload_epi32(const int* p, __m256i m) {
    using namespace portable;
    const i32x4 l = (i32x4)lo(m), h = (i32x4)hi(m);
    return join((__m128i)EACH(i32x4, l[k] < 0 ? p[k] : 0), (__m128i)EACH(i32x4, h[k] < 0 ? p[4 + k] : 0));
}

FN __m256i _mm256_setzero_si256() { return __m256i{}; }
FN __m256d _mm256_set1_pd(double x) { return x - __m256d{}; }   // a scalar operand acts in every lane; taking +0 away changes no value
FN __m256i _mm256_set_epi64x(long long d, long long c, long long b, long long a) { return portable::join(__m128i{a, b}, __m128i{c, d}); }
FN __m256 _mm256_setr_ps(float a, float b, float c, float d, float e, float f, float g, float h) { return portable::join(__m128{a, b, c, d}, __m128{e, f, g, h}); }
FN __m256i _mm256_setr_epi32(int a, int b, int c, int d, int e, int f, int g, int h) { using namespace portable; return join((__m128i)i32x4{a, b, c, d}, (__m128i)i32x4{e, f, g, h}); }
FN __m256i _mm256_set_epi32(int h, int g, int f, int e, int d, int c, int b, int a) { return _mm256_setr_epi32(a, b, c, d, e, f, g, h); }
template <class... A> FN __m256i _mm256_setr_epi16(A... x) { const short v[16] = {short(x)...}; static_assert(sizeof...(A) == 16, ""); return _mm256_loadu_si256((const __m256i*)v); }
template <class... A> FN __m256i _mm256_setr_epi8(A... x) { const char v[32] = {char(x)...}; static_assert(sizeof...(A) == 32, ""); return _mm256_loadu_si256((const __m256i*)v); }
FN __m256 _mm256_broadcast_ss(const float* p) { return _mm256_set1_ps(*p); }
FN __m256i _mm256_broadcastsi128_si256(__m128i a) { return portable::join(a, a); }
FN __m256i _mm256_broadcastw_epi16(__m128i a) { return _mm256_set1_epi16(((portable::i16x8)a)[0]); }

FN __m128 _mm256_castps256_ps128(__m256 a) { return portable::lo(a); }
FN __m128i _mm256_castsi256_si128(__m256i a) { return portable::lo(a); }
FN __m256i _mm256_castsi128_si256(__m128i a) { return portable::join(a, __m128i{}); }
FN __m256i _mm256_castps_si256(__m256 a) { return __builtin_bit_cast(__m256i, a); }
FN __m256 _mm256_castsi256_ps(__m256i a) { return __builtin_bit_cast(__m256, a); }
FN __m256d _mm256_castsi256_pd(__m256i a) { return __builtin_bit_cast(__m256d, a); }
FN __m256i _mm256_cvtepu8_epi64(__m128i a) {
    const __m128i d = _mm_unpacklo_epi16(_mm_unpacklo_epi8(a, __m128i{}), __m128i{});
    return portable::join(_mm_unpacklo_epi32(d, __m128i{}), _mm_unpackhi_epi32(d, __m128i{}));
}
FN __m256d _mm256_cvtepi32_pd(__m128i a) { return __builtin_convertvector((portable::i32x4)a, __m256d); }
FN __m128 _mm256_cvtpd_ps(__m256d a) { return __builtin_convertvector(a, __m128); }
#define TWO_PD(name, expr) FN __m256d _mm256_##name(__m256d a, __m256d b) { return (__m256d)(expr); }
TWO_PD(div_pd, a / b) TWO_PD(or_pd, _mm256_or_si256((__m256i)a, (__m256i)b))
#undef TWO_PD
FN __m256i _mm256_permutevar8x32_epi32(__m256i a, __m256i at) { using namespace portable; return join(pick8(lo(a), hi(a), lo(at)), pick8(lo(a), hi(a), hi(at))); }
FN __m256 _mm256_permutevar8x32_ps(__m256 a, __m256i at) { return (__m256)_mm256_permutevar8x32_epi32((__m256i)a, at); }

FN int _mm256_movemask_pd(__m256d a) { using namespace portable; return _mm_movemask_ps(_mm_shuffle_ps(lo((__m256)a), hi((__m256)a), 0xdd)); }
#if defined(STAND_IN_NEON)
FN int _mm256_movemask_ps(__m256 a) {
    using namespace portable;
    const i16x8 top = vuzp2q_s16((i16x8)lo(a), (i16x8)hi(a));
    return vaddvq_u16((u16x8)(top < 0) & u16x8{1, 2, 4, 8, 16, 32, 64, 128});
}
FN int _mm256_movemask_epi8(__m256i a) {
    using namespace portable;
    const u8x16 bit = {1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    u8x16 s = vpaddq_u8((u8x16)((i8x16)lo(a) < 0) & bit, (u8x16)((i8x16)hi(a) < 0) & bit);
    s = vpaddq_u8(s, s);
    return ((i32x4)vpaddq_u8(s, s))[0];
}
#else
FN int _mm256_movemask_ps(__m256 a) { return _mm_movemask_ps(portable::lo(a)) | _mm_movemask_ps(portable::hi(a)) << 4; }
FN int _mm256_movemask_epi8(__m256i a) { return int(unsigned(_mm_movemask_epi8(portable::lo(a))) | unsigned(_mm_movemask_epi8(portable::hi(a))) << 16); }
#endif

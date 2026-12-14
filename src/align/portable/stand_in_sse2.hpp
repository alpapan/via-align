// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// stand_in_sse2.hpp: the SSE and SSE2 intrinsics that the aligner uses, for processors that are not x86.
#pragma once

using __m128 [[gnu::may_alias]] = portable::reg<float, 16>;
using __m128i [[gnu::may_alias]] = portable::reg<long long, 16>;

// fetch, put: the 16 bytes at any address, as lanes of type E. No load or store here needs an aligned address.
namespace portable {
template <class E> struct loose { using type [[gnu::may_alias, gnu::aligned(1)]] = reg<E, 16>; };
static_assert(alignof(loose<float>::type) == 1, "the compiler dropped the attributes");
template <class E> FN reg<E, 16> fetch(const void* p) { return *static_cast<const typename loose<E>::type*>(p); }
template <class E> FN void put(void* p, reg<E, 16> v) { *static_cast<typename loose<E>::type*>(p) = v; }
}
FN __m128 _mm_load_ps(const float* p) { return portable::fetch<float>(p); }
FN __m128 _mm_loadu_ps(const float* p) { return portable::fetch<float>(p); }
FN void _mm_storeu_ps(float* p, __m128 a) { portable::put<float>(p, a); }
FN __m128i _mm_load_si128(const __m128i* p) { return portable::fetch<long long>(p); }
FN __m128i _mm_loadu_si128(const __m128i* p) { return portable::fetch<long long>(p); }
FN void _mm_store_si128(__m128i* p, __m128i a) { portable::put<long long>(p, a); }
FN void _mm_storeu_si128(__m128i* p, __m128i a) { portable::put<long long>(p, a); }
FN __m128i _mm_loadl_epi64(const __m128i* p) { long long x; std::memcpy(&x, p, 8); return __m128i{x, 0}; }
FN void _mm_storel_epi64(__m128i* p, __m128i a) { const long long x = a[0]; std::memcpy(p, &x, 8); }
FN __m128i _mm_setzero_si128() { return __m128i{}; }
FN __m128i _mm_set1_epi8(char x) { return (__m128i)(portable::u8x16{} + (uint8_t)x); }
FN __m128i _mm_set1_epi16(short x) { return (__m128i)(portable::i16x8{} + x); }
FN __m128i _mm_set1_epi32(int x) { return (__m128i)(portable::i32x4{} + x); }
FN __m128i _mm_set1_epi64x(long long x) { return __m128i{x, x}; }
FN __m128 _mm_set1_ps(float x) { using namespace portable; return BY(vdupq_n_f32(x), EACH(f32x4, x)); }
FN __m128i _mm_cvtsi32_si128(int x) { return (__m128i)portable::i32x4{x, 0, 0, 0}; }
FN int _mm_cvtsi128_si32(__m128i a) { return ((portable::i32x4)a)[0]; }
FN float _mm_cvtss_f32(__m128 a) { return portable::first(a); }

OP(add_epi8, u8x16, a + b) OP(add_epi16, u16x8, a + b) OP(add_epi32, u32x4, a + b) OP(add_epi64, u64x2, a + b)
OP(sub_epi8, u8x16, a - b) OP(sub_epi16, u16x8, a - b) OP(sub_epi32, u32x4, a - b)
OP(and_si128, u64x2, a & b) OP(or_si128, u64x2, a | b) OP(xor_si128, u64x2, a ^ b) OP(andnot_si128, u64x2, ~a & b)
OP(cmpeq_epi8, i8x16, a == b) OP(cmpeq_epi16, i16x8, a == b) OP(cmpeq_epi32, i32x4, a == b)
OP(cmpgt_epi8, i8x16, a > b) OP(cmpgt_epi16, i16x8, a > b) OP(cmpgt_epi32, i32x4, a > b)
OP(max_epi16, i16x8, BY(vmaxq_s16(a, b), a > b ? a : b)) OP(min_epi16, i16x8, BY(vminq_s16(a, b), a < b ? a : b))
OP(max_epu8, u8x16, BY(vmaxq_u8(a, b), a > b ? a : b)) OP(min_epu8, u8x16, BY(vminq_u8(a, b), a < b ? a : b))
OP(adds_epi16, i16x8, BY(vqaddq_s16(a, b), EACH(i16x8, held16(a[k] + b[k]))))
OP(subs_epi16, i16x8, BY(vqsubq_s16(a, b), EACH(i16x8, held16(a[k] - b[k]))))
OP(subs_epu16, u16x8, BY(vqsubq_u16(a, b), a > b ? a - b : u16x8{}))
OP(avg_epu16, u16x8, BY(vrhaddq_u16(a, b), (a | b) - ((a ^ b) >> 1)))
OP(mulhi_epu16, u16x8, BY(vuzp2q_u16((u16x8)vmull_u16(vget_low_u16(a), vget_low_u16(b)), (u16x8)vmull_high_u16(a, b)), EACH(u16x8, uint32_t(a[k]) * b[k] >> 16)))
OP(madd_epi16, i16x8, BY(vpaddq_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), vmull_high_s16(a, b)), EACH(u32x4, uint32_t(a[2 * k] * b[2 * k]) + uint32_t(a[2 * k + 1] * b[2 * k + 1]))))
OP(mul_epu32, u64x2, BY(vmull_u32(vmovn_u64(a), vmovn_u64(b)), (a & 0xffffffffu) * (b & 0xffffffffu)))
OP(packs_epi16, i16x8, BY(vqmovn_high_s16(vqmovn_s16(a), b), EACH(i8x16, held(k < 8 ? a[k & 7] : b[k & 7], -128, 127))))
OP(packs_epi32, i32x4, BY(vqmovn_high_s32(vqmovn_s32(a), b), EACH(i16x8, held16(k < 4 ? a[k & 3] : b[k & 3]))))
OP(unpacklo_epi8, u8x16, PICK(u8x16, a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23))
OP(unpacklo_epi16, u16x8, PICK(u16x8, a, b, 0, 8, 1, 9, 2, 10, 3, 11)) OP(unpackhi_epi16, u16x8, PICK(u16x8, a, b, 4, 12, 5, 13, 6, 14, 7, 15))
OP(unpacklo_epi32, u32x4, PICK(u32x4, a, b, 0, 4, 1, 5)) OP(unpackhi_epi32, u32x4, PICK(u32x4, a, b, 2, 6, 3, 7))
// The sum of the absolute differences of each eight bytes.
#if defined(STAND_IN_NEON) && defined(__ARM_FEATURE_DOTPROD)
OP(sad_epu8, u8x16, vpaddlq_u32(vdotq_u32(u32x4{}, vabdq_u8(a, b), u8x16{} + 1)))
#elif defined(STAND_IN_NEON)
OP(sad_epu8, u8x16, vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(vabdq_u8(a, b)))))
#else
FN __m128i _mm_sad_epu8(__m128i x, __m128i y) {
    const portable::u8x16 a = (portable::u8x16)x, b = (portable::u8x16)y, d = a > b ? a - b : b - a;
    __m128i r{};
    for (int k = 0; k < 16; ++k) r[k >> 3] += d[k];
    return r;
}
#endif

// A shift by the lane's width or more leaves zeros, or copies of the sign.
#define SHIFT(name, T, op, most) FN __m128i _mm_##name(__m128i a, int n) { return (unsigned)n > most ? __m128i{} : (__m128i)((portable::T)a op n); }
SHIFT(slli_epi16, u16x8, <<, 15) SHIFT(slli_epi32, u32x4, <<, 31) SHIFT(slli_epi64, u64x2, <<, 63)
SHIFT(srli_epi16, u16x8, >>, 15) SHIFT(srli_epi32, u32x4, >>, 31) SHIFT(srli_epi64, u64x2, >>, 63)
#undef SHIFT
FN __m128i _mm_srai_epi16(__m128i a, int n) { return (__m128i)((portable::i16x8)a >> ((unsigned)n > 15 ? 15 : n)); }
FN __m128i _mm_sra_epi16(__m128i a, __m128i n) { return _mm_srai_epi16(a, (uint64_t)n[0] > 15 ? 15 : (int)n[0]); }
#define _mm_slli_si128(a, n) portable::bytes_from<16 - (n)>(__m128i{}, a)
#define _mm_srli_si128(a, n) portable::bytes_from<(n)>(a, __m128i{})

// Where a lane holds no number (NaN), min and max give the second operand.
FOP(add_ps, a + b) FOP(mul_ps, a * b) FOP(div_ps, a / b) FOP(min_ps, a < b ? a : b) FOP(max_ps, a > b ? a : b)
FOP(and_ps, (u32x4)a & (u32x4)b) FOP(or_ps, (u32x4)a | (u32x4)b) FOP(xor_ps, (u32x4)a ^ (u32x4)b) FOP(cmple_ps, a <= b)
FOP(unpacklo_ps, PICK(i32x4, a, b, 0, 4, 1, 5)) FOP(unpackhi_ps, PICK(i32x4, a, b, 2, 6, 3, 7)) FOP(movehl_ps, PICK(i32x4, a, b, 6, 7, 2, 3))
FN __m128 _mm_add_ss(__m128 a, __m128 b) { a[0] += b[0]; return a; }
FN __m128 _mm_min_ss(__m128 a, __m128 b) { a[0] = a[0] < b[0] ? a[0] : b[0]; return a; }
FN __m128 _mm_sqrt_ps(__m128 a) { using namespace portable; return (__m128)BY(vsqrtq_f32(a), EACH(f32x4, std::sqrt(a[k]))); }
#define _mm_shuffle_ps(a, b, n) portable::shuffle4<(n)>(a, b)
#define _mm_shuffle_epi32(a, n) portable::shuffle4<(n)>(a)
namespace portable {
template <int n> FN __m128 shuffle4(__m128 a, __m128 b) { return PICK(i32x4, a, b, n & 3, n >> 2 & 3, 4 + (n >> 4 & 3), 4 + (n >> 6 & 3)); }
template <int n> FN __m128i shuffle4(__m128i a) { return (__m128i)shuffle4<n>((__m128)a, (__m128)a); }
}

// A float that an int32 can't hold, or NaN, gives 0x80000000. NEON does so by itself only for large negative floats.
FN __m128 _mm_cvtepi32_ps(__m128i a) { return __builtin_convertvector((portable::i32x4)a, __m128); }
FN __m128i _mm_cvttps_epi32(__m128 a) {
    using namespace portable;
    return (__m128i)BY(a < 0x1p31f ? (i32x4)vcvtq_s32_f32(a) : i32x4{} + INT32_MIN, EACH(i32x4, std::fabs(a[k]) < 0x1p31f ? (int32_t)a[k] : INT32_MIN));
}
FN __m128i _mm_cvtps_epi32(__m128 a) {
    using namespace portable;
    return (__m128i)BY(a < 0x1p31f ? (i32x4)vcvtnq_s32_f32(a) : i32x4{} + INT32_MIN, EACH(i32x4, std::fabs(a[k]) < 0x1p31f ? (int32_t)std::nearbyint(a[k]) : INT32_MIN));
}

// One bit for each lane: its top bit.
FN int _mm_movemask_ps(__m128 a) {
    using namespace portable;
    const u32x4 m = (u32x4)((i32x4)a < 0) & u32x4{1, 2, 4, 8};
    return (int)BY(vaddvq_u32(m), m[0] | m[1] | m[2] | m[3]);
}
FN int _mm_movemask_epi8(__m128i a) {
    using namespace portable;
    const u8x16 m = (u8x16)((i8x16)a < 0) & u8x16{1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const u64x2 s = (u64x2)_mm_sad_epu8((__m128i)m, __m128i{});
    return (int)(s[0] | s[1] << 8);
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// stand_in_sse4.hpp: the SSE3, SSSE3 and SSE4 intrinsics that the aligner uses.
#pragma once

OP(max_epi32, i32x4, BY(vmaxq_s32(a, b), a > b ? a : b))
OP(max_epu32, u32x4, BY(vmaxq_u32(a, b), a > b ? a : b))
OP(max_epu16, u16x8, BY(vmaxq_u16(a, b), a > b ? a : b)) OP(min_epu16, u16x8, BY(vminq_u16(a, b), a < b ? a : b))
OP(cmpeq_epi64, i64x2, a == b) OP(cmpgt_epi64, i64x2, a > b)
FOP(hadd_ps, BY(vpaddq_f32(a, b), PICK(i32x4, a, b, 0, 2, 4, 6) + PICK(i32x4, a, b, 1, 3, 5, 7)))
OP(shuffle_epi8, u8x16, BY(vqtbl1q_u8(a, b & 0x8f), EACH(u8x16, b[k] & 0x80 ? 0 : a[b[k] & 15])))
OP(mulhrs_epi16, i16x8, BY(vrshrn_high_n_s32(vrshrn_n_s32(vmull_s16(vget_low_s16(a), vget_low_s16(b)), 15), vmull_high_s16(a, b), 15), EACH(u16x8, uint16_t((a[k] * b[k] + 0x4000) >> 15))))
// Unsigned bytes of a times signed bytes of b; neighbours are added, held to 16 bits.
OP(maddubs_epi16, u16x8, _mm_adds_epi16((__m128i)((a & 255) * (u16x8)((i16x8)(b << 8) >> 8)), (__m128i)((a >> 8) * (u16x8)((i16x8)b >> 8))))
FN __m128i _mm_abs_epi16(__m128i x) { using namespace portable; const i16x8 a = (i16x8)x; return (__m128i)BY(vabsq_s16(a), ((u16x8)a ^ (u16x8)(a >> 15)) - (u16x8)(a >> 15)); }
FN __m128i _mm_abs_epi32(__m128i x) { using namespace portable; const i32x4 a = (i32x4)x; return (__m128i)BY(vabsq_s32(a), ((u32x4)a ^ (u32x4)(a >> 31)) - (u32x4)(a >> 31)); }
FN __m128i _mm_blendv_epi8(__m128i a, __m128i b, __m128i m) { using namespace portable; return (__m128i)((i8x16)m < 0 ? (i8x16)b : (i8x16)a); }
FN __m128 _mm_blendv_ps(__m128 a, __m128 b, __m128 m) { using namespace portable; return (__m128)((i32x4)m < 0 ? (i32x4)b : (i32x4)a); }
namespace portable {
#define AT(k, lanes) (k + (n >> k & 1) * lanes)
template <int n> FN __m128i blend16(__m128i a, __m128i b) { return PICK(u16x8, a, b, AT(0, 8), AT(1, 8), AT(2, 8), AT(3, 8), AT(4, 8), AT(5, 8), AT(6, 8), AT(7, 8)); }
template <int n> FN __m128 blend32(__m128 a, __m128 b) { return PICK(i32x4, a, b, AT(0, 4), AT(1, 4), AT(2, 4), AT(3, 4)); }
#undef AT
}
#define _mm_blend_epi16(a, b, n) portable::blend16<(n)>(a, b)
#define _mm_blend_ps(a, b, n) portable::blend32<(n)>(a, b)
#define _mm_alignr_epi8(a, b, n) portable::bytes_from<(n)>(b, a)

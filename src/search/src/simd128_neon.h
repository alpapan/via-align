// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd128_neon.h: the x86 vector intrinsics (_mm_*, _mm256_*) on ARMv8.0 NEON, wherever NEON has a shorter form than
// the generic ones of simd128.h.
// A plain function defined here takes precedence over the template of the same name in simd128.h. A 256-bit value is a
// pair of 128-bit halves, lo and hi.
// The behaviour of each instruction follows the manuals of the two makers (Intel SDM vol. 2, Arm DDI 0487). Results
// equal those of x86 bit for bit, except for the sign of a NaN that an operation produces.
// The s128_* and ne_* names are helpers without an x86 counterpart, used by the NEON inner loops (S128_MAC).

#pragma once
#include <arm_neon.h>

// NE_I and NE_<type>: reinterpret a 128-bit vector as __m128i or as the NEON type named; no instruction results.
#define NE_I(...) ((__m128i)(__VA_ARGS__))
#define NE_s8(...) ((int8x16_t)(__VA_ARGS__))
#define NE_u8(...) ((uint8x16_t)(__VA_ARGS__))
#define NE_s16(...) ((int16x8_t)(__VA_ARGS__))
#define NE_u16(...) ((uint16x8_t)(__VA_ARGS__))
#define NE_s32(...) ((int32x4_t)(__VA_ARGS__))
#define NE_u32(...) ((uint32x4_t)(__VA_ARGS__))
#define NE_s64(...) ((int64x2_t)(__VA_ARGS__))
#define NE_u64(...) ((uint64x2_t)(__VA_ARGS__))
#define NE_f32(...) ((float32x4_t)(__VA_ARGS__))
#define NE_f64(...) ((float64x2_t)(__VA_ARGS__))

// NE_KNOWN: both 64-bit halves of an __m128i are compile-time constants. NE_ALL: and both equal v.
#define NE_KNOWN(x) (__builtin_constant_p((x)[0]) & __builtin_constant_p((x)[1]))
#define NE_ALL(x, v) (NE_KNOWN(x) && (x)[0] == (long long)(v) && (x)[1] == (long long)(v))

// NE_1, NE_2: define _mm_<n> of one or two __m128i as the NEON call f on lanes of type t.
#define NE_1(n, f, t) \
  S128 __m128i _mm_##n(__m128i a) { return NE_I(f##_##t(NE_##t(a))); }
#define NE_2(n, f, t) \
  S128 __m128i _mm_##n(__m128i a, __m128i b) { return NE_I(f##_##t(NE_##t(a), NE_##t(b))); }
// Defines _mm_set1_<n>: the scalar a of type E in every lane of a vector of type T.
#define NE_SET(n, T, E, t) \
  S128 T _mm_set1_##n(E a) { return (T)vdupq_n_##t(a); }
NE_SET(epi8, __m128i, char, s8)
NE_SET(epi16, __m128i, short, s16)
NE_SET(epi32, __m128i, int, s32)
NE_SET(epi64x, __m128i, long long, s64)
NE_SET(ps, __m128, float, f32)
NE_2(adds_epi8, vqaddq, s8)
NE_2(adds_epu8, vqaddq, u8)
NE_2(adds_epi16, vqaddq, s16)
NE_2(adds_epu16, vqaddq, u16)
NE_2(subs_epi8, vqsubq, s8)
NE_2(subs_epu8, vqsubq, u8)
NE_2(subs_epi16, vqsubq, s16)
NE_2(subs_epu16, vqsubq, u16)
NE_2(avg_epu8, vrhaddq, u8)
NE_2(avg_epu16, vrhaddq, u16)

// Signed and unsigned minimum and maximum, and the absolute value, for lanes of B bits.
#define NE_MM(B)                \
  NE_2(min_epi##B, vminq, s##B) \
  NE_2(min_epu##B, vminq, u##B) \
  NE_2(max_epi##B, vmaxq, s##B) \
  NE_2(max_epu##B, vmaxq, u##B) \
  NE_1(abs_epi##B, vabsq, s##B)
NE_MM(8)
NE_MM(16)
NE_MM(32)
NE_2(hadd_epi32, vpaddq, s32)

// Widening products of the lower (NE_LO) and the upper (NE_HI) halves of a and b, lanes of type t.
#define NE_LO(t, a, b) vmull_##t(vget_low_##t(NE_##t(a)), vget_low_##t(NE_##t(b)))
#define NE_HI(t, a, b) vmull_high_##t(NE_##t(a), NE_##t(b))

// The upper 16 bits of each 32-bit product: the odd words of the widened products.
S128 __m128i _mm_mulhi_epi16(__m128i a, __m128i b) {
  return NE_I(vuzp2q_s16(NE_s16(NE_LO(s16, a, b)), NE_s16(NE_HI(s16, a, b))));
}

S128 __m128i _mm_mulhi_epu16(__m128i a, __m128i b) {
  return NE_I(vuzp2q_u16(NE_u16(NE_LO(u16, a, b)), NE_u16(NE_HI(u16, a, b))));
}

// Each 32-bit product is shifted right by 15 with rounding and narrowed to its low 16 bits.
S128 __m128i _mm_mulhrs_epi16(__m128i a, __m128i b) {
  return NE_I(vrshrn_high_n_s32(vrshrn_n_s32(NE_LO(s16, a, b), 15), NE_HI(s16, a, b), 15));
}

// Sums of adjacent 16-bit products; with a constant vector of ones it is a plain pairwise widening sum.
S128 __m128i _mm_madd_epi16(__m128i a, __m128i b) {
  if (NE_ALL(b, 0x0001000100010001)) return NE_I(vpaddlq_s16(NE_s16(a)));
  if (NE_ALL(a, 0x0001000100010001)) return NE_I(vpaddlq_s16(NE_s16(b)));
  return NE_I(vpaddq_s32(NE_LO(s16, a, b), NE_HI(s16, a, b)));
}

// Products of the even-numbered (NE_EVEN) and odd-numbered (NE_ODD) bytes of each 16-bit word, those of a unsigned,
// those of b signed; each product fits 16 bits.
#define NE_EVEN(a, b) vmulq_s16(NE_s16(vtrn1q_u8(NE_u8(a), vdupq_n_u8(0))), vshrq_n_s16(vshlq_n_s16(NE_s16(b), 8), 8))
#define NE_ODD(a, b) vmulq_s16(NE_s16(vshrq_n_u16(NE_u16(a), 8)), vshrq_n_s16(NE_s16(b), 8))

// Saturating sum of the two byte products of each word; a constant vector of ones needs only a pairwise sum.
S128 __m128i _mm_maddubs_epi16(__m128i a, __m128i b) {
  if (NE_ALL(b, 0x0101010101010101)) return NE_I(vpaddlq_u8(NE_u8(a)));
  if (NE_ALL(a, 0x0101010101010101)) return NE_I(vpaddlq_s8(NE_s8(b)));
  return NE_I(vqaddq_s16(NE_EVEN(a, b), NE_ODD(a, b)));
}

// S128_MAC says that the multiply-accumulate helpers below exist. They add or subtract the sums of maddubs modulo 2^16,
// without saturation, for kernels that have proven that no 16-bit word leaves its range.
#define S128_MAC 1

// s + a*b + c*d in 16-bit lanes, or s - a*b - c*d if LESS.
template <bool LESS> S128 __m128i ne_mac(__m128i s, int16x8_t a, int16x8_t b, int16x8_t c, int16x8_t d) {
  return NE_I(LESS ? vmlsq_s16(vmlsq_s16(NE_s16(s), a, b), c, d) : vmlaq_s16(vmlaq_s16(NE_s16(s), a, b), c, d));
}

// ne_even, ne_odd: the even or odd byte of each 16-bit word, widened to the word; zero-extended for an unsigned
// argument, sign-extended for a signed one.
S128 int16x8_t ne_even(uint16x8_t a) { return NE_s16(vtrn1q_u8(NE_u8(a), vdupq_n_u8(0))); }

S128 int16x8_t ne_odd(uint16x8_t a) { return NE_s16(vshrq_n_u16(a, 8)); }

S128 int16x8_t ne_even(int16x8_t a) { return vshrq_n_s16(vshlq_n_s16(a, 8), 8); }

S128 int16x8_t ne_odd(int16x8_t a) { return vshrq_n_s16(a, 8); }

// Accumulator of products of signed bytes: the 32 bytes of v times the 16 bytes of w, which serve both halves of v.
struct s128_four {
  int16x8_t e[4];  // one 16-bit word for each byte product; sum() adds adjacent pairs

  // MORE: the products are added to e; otherwise they replace it.
  template <bool MORE = true> S128_M void add(__m256i v, __m128i w) {
    const int8x16_t a = NE_s8(v.lo), b = NE_s8(v.hi), k = NE_s8(w);
    if (MORE)
      e[0] = vmlal_s8(e[0], vget_low_s8(a), vget_low_s8(k)), e[1] = vmlal_high_s8(e[1], a, k),
      e[2] = vmlal_s8(e[2], vget_low_s8(b), vget_low_s8(k)), e[3] = vmlal_high_s8(e[3], b, k);
    else
      e[0] = vmull_s8(vget_low_s8(a), vget_low_s8(k)), e[1] = vmull_high_s8(a, k),
      e[2] = vmull_s8(vget_low_s8(b), vget_low_s8(k)), e[3] = vmull_high_s8(b, k);
  }

  S128_M __m256i sum() const { return s128_mki(NE_I(vpaddq_s16(e[0], e[1])), NE_I(vpaddq_s16(e[2], e[3]))); }
};

// Loads 16 bytes and pins them in a register (s128_hold); otherwise gcc takes the lanes through other registers.
S128 __m128i s128_held(const void* p) {
  __m128i x = s128_get<__m128i>(p);
  s128_hold(x);
  return x;
}

// Lane k of x in every lane.
S128 __m128i s128_lane32(__m128i x, int k) { return NE_I(vdupq_n_s32(NE_s32(x)[k])); }

// s plus the sums of adjacent signed 16-bit words of x, in 32-bit lanes.
S128 __m256i s128_wide(__m256i s, __m256i x) {
  return s128_mki(NE_I(vpadalq_s16(NE_s32(s.lo), NE_s16(x.lo))), NE_I(vpadalq_s16(NE_s32(s.hi), NE_s16(x.hi))));
}

// s plus (LESS: minus) in every word the two bytes of a times the bytes p[at] and p[at + 1], modulo 2^16. SIGNED: the
// bytes at p are signed and those of a unsigned; else the reverse. The aligned group of eight bytes at p that holds
// 'at' is loaded and widened once, so at & 7 must be under 7.
template <bool LESS, bool SIGNED> S128 __m256i s128_mac2(__m256i s, __m256i a, const char* p, int at) {
  const int8x8_t v = vld1_s8((const int8_t*)p + (at & ~7));
  const int16x8_t w = SIGNED ? vmovl_s8(v) : NE_s16(vmovl_u8((uint8x8_t)v)), z = {}, x = z + w[at & 7],
                  y = z + w[(at & 7) + 1];
  auto half = [&](__m128i s, __m128i a) __attribute__((always_inline)) {
    return SIGNED ? ne_mac<LESS>(s, ne_even(NE_u16(a)), x, ne_odd(NE_u16(a)), y)
                  : ne_mac<LESS>(s, ne_even(NE_s16(a)), x, ne_odd(NE_s16(a)), y);
  };
  return s128_mki(half(s.lo, a.lo), half(s.hi, a.hi));
}

// As vpdpbusd: s plus, in each 32-bit lane, the four products of unsigned bytes of a and signed bytes of b.
S128 __m128i s128_dp4(__m128i s, __m128i a, __m128i b) {
  return NE_I(vpadalq_s16(vpadalq_s16(NE_s32(s), NE_EVEN(a, b)), NE_ODD(a, b)));
}

// As vpdpwssd: s plus, in each 32-bit lane, the two products of signed 16-bit words.
S128 __m128i s128_dp2(__m128i s, __m128i a, __m128i b) {
  return NE_I(NE_s32(s) + vpaddq_s32(NE_LO(s16, a, b), NE_HI(s16, a, b)));
}

// The even 32-bit lanes of both halves are gathered first, then multiplied widening.
S128 __m256i _mm256_mul_epu32(__m256i a, __m256i b) {
  const auto x = vuzp1q_u32(NE_u32(a.lo), NE_u32(a.hi)), y = vuzp1q_u32(NE_u32(b.lo), NE_u32(b.hi));
  return s128_mki(NE_I(NE_LO(u32, x, y)), NE_I(NE_HI(u32, x, y)));
}

// Sum of absolute byte differences in each 64-bit half; against a constant zero, the sum of the bytes.
S128 __m128i _mm_sad_epu8(__m128i a, __m128i b) {
  return NE_I(vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(NE_ALL(b, 0) ? NE_u8(a) : vabdq_u8(NE_u8(a), NE_u8(b))))));
}

// Saturating narrowing of a (lower half of the result) and b (upper half).
#define NE_PK(n, f, t) \
  S128 __m128i _mm_##n(__m128i a, __m128i b) { return NE_I(f##_high_##t(f##_##t(NE_##t(a)), NE_##t(b))); }
NE_PK(packs_epi16, vqmovn, s16)
NE_PK(packs_epi32, vqmovn, s32)
NE_PK(packus_epi16, vqmovun, s16)
NE_PK(packus_epi32, vqmovun, s32)

// Lanes of type t of the lower (NE_WL) or upper (NE_WH) half of a, widened to twice their width.
#define NE_WL(t, a) NE_I(vmovl_##t(vget_low_##t(NE_##t(a))))
#define NE_WH(t, a) NE_I(vmovl_high_##t(NE_##t(a)))

// Defines _mm256_cvt from A to B bits: 'from' is the input after any earlier widening steps, 'last' the
// lane width before the final step.
#define NE_W(e, s, A, B, last, from)                       \
  S128 __m256i _mm256_cvt##e##A##_epi##B(__m128i a) {      \
    const __m128i x = from;                                \
    return s128_mki(NE_WL(s##last, x), NE_WH(s##last, x)); \
  }
NE_W(epi, s, 8, 16, 8, a)
NE_W(epi, s, 16, 32, 16, a)
NE_W(epi, s, 32, 64, 32, a)
NE_W(epi, s, 8, 32, 16, NE_WL(s8, a))
NE_W(epu, u, 8, 16, 8, a)
NE_W(epu, u, 16, 32, 16, a)
NE_W(epu, u, 8, 32, 16, NE_WL(u8, a))

// Shifts by a count in a register: NEON reads only the lowest byte of each count, as a signed number (negative shifts
// right), so counts are first limited to B, the lane width.
#define NE_CNT(B, b) NE_s##B(vminq_u##B(NE_u##B(b), vdupq_n_u##B(B)))

S128 __m128i _mm_sllv_epi32(__m128i a, __m128i b) { return NE_I(vshlq_u32(NE_u32(a), NE_CNT(32, b))); }

S128 __m128i _mm_srlv_epi32(__m128i a, __m128i b) { return NE_I(vshlq_u32(NE_u32(a), -NE_CNT(32, b))); }

S128 __m128i _mm_srav_epi32(__m128i a, __m128i b) { return NE_I(vshlq_s32(NE_s32(a), -NE_CNT(32, b))); }

// 64-bit lanes: the result is masked to zero where the count is 64 or more.
S128 __m128i _mm_sllv_epi64(__m128i a, __m128i b) {
  return NE_I(vshlq_u64(NE_u64(a), NE_s64(b)) & vcltq_u64(NE_u64(b), vdupq_n_u64(64)));
}

// Shifts of all lanes by the low 64 bits of c, limited to the lane width B; sign - shifts right.
#define NE_SH(n, B, t, sign)                                                         \
  S128 __m128i _mm_##n##_epi##B(__m128i a, __m128i c) {                              \
    const unsigned long long k = c[0];                                               \
    return NE_I(vshlq_##t##B(NE_##t##B(a), vdupq_n_s##B(sign(int)(k < B ? k : B)))); \
  }
NE_SH(sll, 32, u, +)
NE_SH(srl, 16, u, -)
NE_SH(srl, 32, u, -)
NE_SH(sra, 32, s, -)

// A NEON table look-up gives 0 for an index past the table, so keeping bit 7 and the low four bits of an index
// reproduces pshufb.
S128 __m128i _mm_shuffle_epi8(__m128i a, __m128i b) { return NE_I(vqtbl1q_u8(NE_u8(a), NE_u8(b) & 0x8f)); }

// ne_at32, ne_at16: indices of 32-bit or 16-bit lanes, masked by 'most', turned into the byte indices of those lanes.
S128 uint8x16_t ne_at32(__m128i x, unsigned most) { return NE_u8((NE_u32(x) & most) * 0x04040404u + 0x03020100u); }

S128 uint8x16_t ne_at16(__m128i x, unsigned short most) { return NE_u8((NE_u16(x) & most) * 0x0202 + 0x0100); }

// The two halves of a as a table of two registers; to be built once for both halves of a result, since gcc copies the
// registers each time it is built.
S128 uint8x16x2_t ne_t2(__m256i a) {
  uint8x16x2_t t;
  t.val[0] = NE_u8(a.lo);
  t.val[1] = NE_u8(a.hi);
  return t;
}

// A look-up table held in N registers. of(i): the bytes at indices i, 0 past the table; on(r, i): the same, but r is
// kept where the index is past the table. N = 0 is the empty table.
template <int N> struct ne_regs;

template <> struct ne_regs<0> {
  S128_M ne_regs(const uint8_t*) {}

  S128_M uint8x16_t on(uint8x16_t r, uint8x16_t) const { return r; }
};

#define NE_REGS(N)                                                                             \
  template <> struct ne_regs<N> {                                                              \
    uint8x16x##N##_t t;                                                                        \
    S128_M ne_regs(const uint8_t* p) {                                                         \
      S128_FOR (N) t.val[j] = s128_get<uint8x16_t>(p + 16 * j);                                \
    }                                                                                          \
    S128_M uint8x16_t of(uint8x16_t i) const { return vqtbl##N##q_u8(t, i); }                  \
    S128_M uint8x16_t on(uint8x16_t r, uint8x16_t i) const { return vqtbx##N##q_u8(r, t, i); } \
  };
NE_REGS(2)
NE_REGS(3)
NE_REGS(4)

// A byte table of 16 N bytes read from p, for N from 2 to 8 except 5; applied to a vector of byte indices. An index
// past the table gives 0.
template <int N> struct s128_table {
  ne_regs<(N < 4 ? N : 4)> a;
  ne_regs<(N < 4 ? 0 : N - 4)> b;

  S128_M s128_table(const void* p) : a((const uint8_t*)p), b((const uint8_t*)p + 64) {}

  // The second group of registers holds bytes 64 and up, so it is indexed by i - 64.
  S128_M __m128i operator()(__m128i i) const { return NE_I(b.on(a.of(NE_u8(i)), NE_u8(i) - 64)); }

  S128_M __m256i operator()(__m256i i) const { return s128_mki((*this)(i.lo), (*this)(i.hi)); }
};

// Constant indices go to the compiler's shuffle, others to a byte look-up in the two halves.
S128 __m256i _mm256_permutevar8x32_epi32(__m256i a, __m256i x) {
  const uint8x16x2_t t = ne_t2(a);
  auto half = [&](__m128i y) __attribute__((always_inline)) {
    return NE_KNOWN(y) ? NE_I(__builtin_shuffle(NE_u32(a.lo), NE_u32(a.hi), NE_u32(y)))
                       : NE_I(vqtbl2q_u8(t, ne_at32(y, 7)));
  };
  return s128_mki(half(x.lo), half(x.hi));
}

S128 __m256 _mm256_permutevar8x32_ps(__m256 a, __m256i x) { return (__m256)_mm256_permutevar8x32_epi32((__m256i)a, x); }

S128 __m128 _mm_permutevar_ps(__m128 a, __m128i x) {
  return NE_KNOWN(x) ? (__m128)__builtin_shuffle(NE_u32(a), NE_u32(x)) : (__m128)vqtbl1q_u8(NE_u8(a), ne_at32(x, 3));
}

// Least 16-bit word and its index: each word becomes value << 16 | index, so one 32-bit minimum finds both, with the
// lowest index on ties; the two halves are then swapped into the x86 layout.
S128 __m128i _mm_minpos_epu16(__m128i a) {
  const uint16x8_t at = {0, 1, 2, 3, 4, 5, 6, 7};
  const uint32_t m = vminvq_u32(vminq_u32(NE_u32(vzip1q_u16(at, NE_u16(a))), NE_u32(vzip2q_u16(at, NE_u16(a)))));
  return NE_I((uint32x4_t{m >> 16 | m << 16, 0, 0, 0}));
}

// Top bits of lanes as an integer, by one multiplication. Of n fields of w bits, term n - 1 - k of the factor moves the
// top bit of field k to bit 64 - n + k; no two partial products fall on the same bit, so nothing carries.
constexpr uint64_t ne_factor(int n, int w) {
  uint64_t f = 0;
  for (int k = 0; k < n; k++) f |= 1ull << (w - 1) * k;
  return f;
}

// x * f with f hidden from the compiler, so that it emits one multiplication and not a chain of shifts.
S128 uint64_t ne_times(uint64_t x, uint64_t f) {
  if (!__builtin_constant_p(x)) __asm__("" : "+r"(f));
  return x * f;
}

// x must hold only top bits of bytes; the eight bits arrive in bits 56 to 63.
S128 uint64_t ne_top8(uint64_t x) { return ne_times(x, ne_factor(8, 8)); }

// ne_bits16, ne_bits8, ne_bits4: the top bits of 16 bytes, 8 words or 4 dwords as a number, lane 0 in bit 0.
S128 uint32_t ne_bits16(uint8x16_t a) {
  const uint64x2_t x = NE_u64(a & 128);
  return ne_top8(x[0]) >> 56 | (ne_top8(x[1]) >> 48 & 0xff00);
}

S128 uint32_t ne_bits8(uint16x8_t a) {
  return ne_top8(vget_lane_u64((uint64x1_t)vshrn_n_u16(a, 8), 0) & 0x8080808080808080) >> 56;
}

S128 uint32_t ne_bits4(uint32x4_t a) {
  return ne_times(vget_lane_u64((uint64x1_t)vshrn_n_u32(a, 16), 0) & 0x8000800080008000, ne_factor(4, 16)) >> 60;
}

S128 int _mm_movemask_epi8(__m128i a) { return ne_bits16(NE_u8(a)); }

S128 int _mm256_movemask_epi8(__m256i a) { return ne_bits16(NE_u8(a.lo)) | ne_bits16(NE_u8(a.hi)) << 16; }

S128 int _mm256_movemask_ps(__m256 a) { return ne_bits8(vuzp2q_u16(NE_u16(a.lo), NE_u16(a.hi))); }

S128 int _mm256_movemask_pd(__m256d a) { return ne_bits4(vuzp2q_u32(NE_u32(a.lo), NE_u32(a.hi))); }

// Floating point for ps (f32) and pd (f64). min and max return b when the comparison is false, NaN included, as x86
// does. round: a request for the current rounding mode (c & 4) rounds to nearest, the mode that the program keeps.
#define NE_F(K, T, t)                                                                                          \
  S128 T _mm_fmadd_##K(T a, T b, T c) { return (T)vfmaq_##t(NE_##t(c), NE_##t(a), NE_##t(b)); }                \
  S128 T _mm_sqrt_##K(T a) { return (T)vsqrtq_##t(NE_##t(a)); }                                                \
  S128 T _mm_min_##K(T a, T b) { return (T)vbslq_##t(vcltq_##t(NE_##t(a), NE_##t(b)), NE_##t(a), NE_##t(b)); } \
  S128 T _mm_max_##K(T a, T b) { return (T)vbslq_##t(vcgtq_##t(NE_##t(a), NE_##t(b)), NE_##t(a), NE_##t(b)); } \
  S128 T _mm_round_##K(T a, const int c) {                                                                     \
    return (T)(c & 4 || !(c & 3) ? vrndnq_##t(NE_##t(a))                                                       \
               : (c & 3) == 1    ? vrndmq_##t(NE_##t(a))                                                       \
               : (c & 3) == 2    ? vrndpq_##t(NE_##t(a))                                                       \
                                 : vrndq_##t(NE_##t(a)));                                                      \
  }
NE_F(ps, __m128, f32)
NE_F(pd, __m128d, f64)

// Float to int32: x86 gives INT32_MIN for NaN and for values that do not fit, whereas NEON saturates and gives 0 for
// NaN. r is the NEON result for a; it is kept where a < 2^31 (too low values saturate to INT32_MIN already).
S128 __m128i ne_fit(__m128 a, int32x4_t r) {
  return NE_I(vbslq_s32(vcltq_f32(NE_f32(a), vdupq_n_f32(2147483648.f)), r, vdupq_n_s32(INT32_MIN)));
}

S128 __m128i _mm_cvtps_epi32(__m128 a) { return ne_fit(a, vcvtnq_s32_f32(NE_f32(a))); }

S128 __m128i _mm_cvttps_epi32(__m128 a) { return ne_fit(a, vcvtq_s32_f32(NE_f32(a))); }

S128 __m128 _mm_cvtepi32_ps(__m128i a) { return (__m128)vcvtq_f32_s32(NE_s32(a)); }

S128 __m128d _mm_cvtps_pd(__m128 a) { return (__m128d)vcvt_f64_f32(vget_low_f32(NE_f32(a))); }

S128 __m256d _mm256_cvtps_pd(__m128 a) { return s128_mkd(_mm_cvtps_pd(a), (__m128d)vcvt_high_f64_f32(NE_f32(a))); }

S128 __m128 _mm256_cvtpd_ps(__m256d a) { return (__m128)vcvt_high_f32_f64(vcvt_f32_f64(NE_f64(a.lo)), NE_f64(a.hi)); }

S128 __m128 _mm_cvtph_ps(__m128i a) { return (__m128)vcvt_f32_f16(vget_low_f16((float16x8_t)a)); }

S128 __m256 _mm256_cvtph_ps(__m128i a) { return s128_mks(_mm_cvtph_ps(a), (__m128)vcvt_high_f32_f16((float16x8_t)a)); }

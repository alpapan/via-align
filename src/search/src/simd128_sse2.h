// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd128_sse2.h: the intrinsics called by simd128.h that plain SSE2 lacks (SSSE3, SSE4, AVX2, FMA, popcount), built
// from SSE2 ones.
// Each function has the name of the intrinsic that it replaces, and its lanes, masks and number formats follow Intel's
// manual.
// Names with s2_ are helpers of this file; names with s128_ are called from simd128.h. A 256-bit vector is a pair of
// 128-bit halves, lo and hi.
// Many functions test for compile-time constant arguments (S2_CON) and then take a shorter form that gives the same
// result.

#pragma GCC system_header
#define S2_I __m128i
// True if both 64-bit halves of the vector x are compile-time constants.
#define S2_CON(x) (__builtin_constant_p((x)[0]) & __builtin_constant_p((x)[1]))
#define S2_Z _mm_setzero_si128()

// Bitwise select: the bits of b where m is set, those of a elsewhere.
S128 S2_I s2_sel(S2_I m, S2_I a, S2_I b) { return (b & m) | (a & ~m); }

// True if no bit of m is set.
S128 bool s2_none(S2_I m) { return !(m[0] | m[1]); }

// _mm_shuffle_ps on integer vectors: two dwords picked from a, then two from b, by the immediate c.
S128 S2_I s2_shuf(S2_I a, S2_I b, const int c) { return (S2_I)_mm_shuffle_ps((__m128)a, (__m128)b, c); }

// Read as unsigned bytes, the smaller of a and -a is |a|.
S128 S2_I _mm_abs_epi8(S2_I a) { return _mm_min_epu8(a, _mm_sub_epi8(S2_Z, a)); }

S128 S2_I _mm_abs_epi16(S2_I a) { return _mm_max_epi16(a, _mm_sub_epi16(S2_Z, a)); }

S128 S2_I _mm_abs_epi32(S2_I a) {
  const S2_I s = _mm_srai_epi32(a, 31);
  return _mm_sub_epi32(a ^ s, s);
}

// _mm_sign_epi8/16/32: a negated where b is negative, zero where b is zero, else a.
#define S2_SG(B)                                                                  \
  S128 S2_I _mm_sign_epi##B(S2_I a, S2_I b) {                                     \
    const S2_I s = _mm_cmpgt_epi##B(S2_Z, b);                                     \
    return _mm_andnot_si128(_mm_cmpeq_epi##B(b, S2_Z), _mm_sub_epi##B(a ^ s, s)); \
  }
S2_SG(8)
S2_SG(16)
S2_SG(32)

// Signed byte max and min: flipping the sign bits maps signed order onto unsigned order, which SSE2 can compare.
S128 S2_I _mm_max_epi8(S2_I a, S2_I b) {
  const S2_I s = _mm_set1_epi8(-128);
  return _mm_max_epu8(a ^ s, b ^ s) ^ s;
}

S128 S2_I _mm_min_epi8(S2_I a, S2_I b) {
  const S2_I s = _mm_set1_epi8(-128);
  return _mm_min_epu8(a ^ s, b ^ s) ^ s;
}

// Unsigned word max and min through the saturating difference max(a - b, 0).
S128 S2_I _mm_max_epu16(S2_I a, S2_I b) { return _mm_add_epi16(_mm_subs_epu16(a, b), b); }

S128 S2_I _mm_min_epu16(S2_I a, S2_I b) { return _mm_sub_epi16(a, _mm_subs_epu16(a, b)); }

S128 S2_I _mm_max_epi32(S2_I a, S2_I b) { return s2_sel(_mm_cmpgt_epi32(a, b), b, a); }

S128 S2_I _mm_min_epi32(S2_I a, S2_I b) { return s2_sel(_mm_cmpgt_epi32(a, b), a, b); }

// Lane mask of a > b for unsigned dwords.
S128 S2_I s2_gtu32(S2_I a, S2_I b) {
  const S2_I s = _mm_set1_epi32(INT32_MIN);
  return _mm_cmpgt_epi32(a ^ s, b ^ s);
}

S128 S2_I _mm_max_epu32(S2_I a, S2_I b) { return s2_sel(s2_gtu32(a, b), b, a); }

S128 S2_I _mm_min_epu32(S2_I a, S2_I b) { return s2_sel(s2_gtu32(a, b), a, b); }

// A qword is equal if both of its dwords are.
S128 S2_I _mm_cmpeq_epi64(S2_I a, S2_I b) {
  a = _mm_cmpeq_epi32(a, b);
  return a & _mm_shuffle_epi32(a, 0xB1);
}

// Signed 64-bit a > b. The highest differing bit decides: with the sign bits flipped, a is greater where it holds that
// bit. With x the differing bits, those held by a then exceed x / 2, and otherwise do not. The difference does not
// overflow 64 bits, so its sign bit is the answer; it is spread over the qword.
S128 S2_I _mm_cmpgt_epi64(S2_I a, S2_I b) {
  const S2_I x = a ^ b;
  return _mm_shuffle_epi32(
      _mm_srai_epi32(_mm_sub_epi64(_mm_srli_epi64(x, 1), x & (a ^ _mm_set1_epi64x(INT64_MIN))), 31), 0xF5);
}

// (a * b + 0x4000) >> 15: twice the high word of the product, plus the top two bits of the low word halved with
// rounding up (avg with 0).
S128 S2_I _mm_mulhrs_epi16(S2_I a, S2_I b) {
  const S2_I h = _mm_mulhi_epi16(a, b);
  return _mm_add_epi16(_mm_add_epi16(h, h), _mm_avg_epu16(_mm_srli_epi16(_mm_mullo_epi16(a, b), 14), S2_Z));
}

// Unsigned bytes of a times signed bytes of b; the products of even and odd bytes are added with signed saturation.
S128 S2_I _mm_maddubs_epi16(S2_I a, S2_I b) {
  return _mm_adds_epi16(_mm_mullo_epi16(a & _mm_set1_epi16(255), _mm_srai_epi16(_mm_slli_epi16(b, 8), 8)),
                        _mm_mullo_epi16(_mm_srli_epi16(a, 8), _mm_srai_epi16(b, 8)));
}

// Low 32 bits of the four dword products, from two _mm_mul_epu32 on the even and the odd lanes.
S128 S2_I s2_mul32(S2_I a, S2_I b) {
  return _mm_shuffle_epi32(
      s2_shuf(_mm_mul_epu32(a, b), _mm_mul_epu32(_mm_shuffle_epi32(a, 0xF5), _mm_shuffle_epi32(b, 0xF5)), 0x88), 0xD8);
}

// Constant arguments are folded; a constant factor is moved to b, and one that fits 16 bits takes the shorter form
// below.
S128 S2_I _mm_mullo_epi32(S2_I a, S2_I b) {
  if (S2_CON(a) && S2_CON(b)) return (S2_I)((sv_u32)a * (sv_u32)b);
  if (S2_CON(a)) {
    const S2_I t = a;
    a = b;
    b = t;
  }
  if (S2_CON(b) && s2_none((S2_I)((sv_u32)b >> 16)))
    // Constant factor under 2^16 in every lane: 16-bit products of both halves of a, plus the carry of the low half
    // into the high one.
    return _mm_add_epi32(_mm_mullo_epi16(a, (S2_I)((sv_u32)b * 65537u)), _mm_slli_epi32(_mm_mulhi_epu16(a, b), 16));
  return s2_mul32(a, b);
}

// Negative lanes become 0; the rest is shifted down by 32768, packed with signed saturation and shifted back by
// flipping the sign bit.
S128 S2_I _mm_packus_epi32(S2_I a, S2_I b) {
  const S2_I h = _mm_set1_epi32(32768);
  return _mm_packs_epi32(_mm_sub_epi32(_mm_andnot_si128(_mm_srai_epi32(a, 31), a), h),
                         _mm_sub_epi32(_mm_andnot_si128(_mm_srai_epi32(b, 31), b), h)) ^
         _mm_set1_epi16(-32768);
}

// Widening conversions of the low lanes: zero extension interleaves with zero, sign extension doubles the lane and
// shifts arithmetically.
S128 S2_I _mm_cvtepu8_epi16(S2_I a) { return _mm_unpacklo_epi8(a, S2_Z); }

S128 S2_I _mm_cvtepi8_epi16(S2_I a) { return _mm_srai_epi16(_mm_unpacklo_epi8(a, a), 8); }

S128 S2_I _mm_cvtepi16_epi32(S2_I a) { return _mm_srai_epi32(_mm_unpacklo_epi16(a, a), 16); }

S128 S2_I _mm_cvtepi32_epi64(S2_I a) { return _mm_unpacklo_epi32(a, _mm_srai_epi32(a, 31)); }

// 256-bit widening conversions from A to B bits: the upper half comes directly from the high lanes of a (unpackhi). hi
// is the expression for the sign-extended upper half.
#define S2_UP(A, B, hi)                                                          \
  S128 __m256i _mm256_cvtepu##A##_epi##B(S2_I a) {                               \
    return s128_mki(_mm_unpacklo_epi##A(a, S2_Z), _mm_unpackhi_epi##A(a, S2_Z)); \
  }                                                                              \
  S128 __m256i _mm256_cvtepi##A##_epi##B(S2_I a) { return s128_mki(_mm_cvtepi##A##_epi##B(a), hi); }
S2_UP(8, 16, _mm_srai_epi16(_mm_unpackhi_epi8(a, a), 8))
S2_UP(16, 32, _mm_srai_epi32(_mm_unpackhi_epi16(a, a), 16))
S2_UP(32, 64, _mm_unpackhi_epi32(a, _mm_srai_epi32(a, 31)))

S128 __m256i _mm256_cvtepu8_epi32(S2_I a) { return _mm256_cvtepu16_epi32(_mm_cvtepu8_epi16(a)); }

S128 __m256i _mm256_cvtepi8_epi32(S2_I a) {
  a = _mm_unpacklo_epi8(a, a);
  return s128_mki(_mm_srai_epi32(_mm_unpacklo_epi16(a, a), 24), _mm_srai_epi32(_mm_unpackhi_epi16(a, a), 24));
}

// Variable blends: b in the lanes where the top bit of m is set, else a.
S128 S2_I _mm_blendv_epi8(S2_I a, S2_I b, S2_I m) { return s2_sel((S2_I)((sv_i8)m < 0), a, b); }

S128 __m128 _mm_blendv_ps(__m128 a, __m128 b, __m128 m) {
  return (__m128)s2_sel((S2_I)((sv_i32)m < 0), (S2_I)a, (S2_I)b);
}

// Blend of dwords by an immediate (bit set: b). Masks that one move or shuffle can serve are taken first, the rest by a
// mask select.
S128 S2_I _mm_blend_epi32(S2_I a, S2_I b, const int c) {
  switch (c & 15) {
    case 0: return a;
    case 15: return b;
    case 1: return (S2_I)_mm_move_ss((__m128)a, (__m128)b);
    case 14: return (S2_I)_mm_move_ss((__m128)b, (__m128)a);
    case 3: return s2_shuf(b, a, 0xE4);
    case 12: return s2_shuf(a, b, 0xE4);
  }
  return s2_sel(_mm_setr_epi32(-(c & 1), -(c >> 1 & 1), -(c >> 2 & 1), -(c >> 3 & 1)), a, b);
}

S128 S2_I _mm_blend_epi16(S2_I a, S2_I b, const int c) {
  // The mask bits are equal in pairs: the blend goes by dwords.
  if (!((c ^ c >> 1) & 0x55)) return _mm_blend_epi32(a, b, (c & 1) | (c >> 1 & 2) | (c >> 2 & 4) | (c >> 3 & 8));
  return s2_sel(_mm_setr_epi16(-(c & 1), -(c >> 1 & 1), -(c >> 2 & 1), -(c >> 3 & 1), -(c >> 4 & 1), -(c >> 5 & 1),
                               -(c >> 6 & 1), -(c >> 7 & 1)),
                a, b);
}

// Bytes c .. c + 15 of the 32 bytes a:b (b is the low half). Shifts by whole dwords take shuffles, the others two byte
// shifts.
S128 S2_I _mm_alignr_epi8(S2_I a, S2_I b, const int c) {
  const int n = c & 255;
  if (n >= 16) return n < 32 ? _mm_srli_si128(a, n & 15) : S2_Z;
  if (n == 0) return b;
  if (n == 8) return s2_shuf(b, a, 0x4E);
  if (n == 4) return _mm_shuffle_epi32((S2_I)_mm_move_ss((__m128)b, (__m128)a), 0x39);
  if (n == 12) return s2_shuf(s2_shuf(b, a, 0x0F), a, 0x98);
  return _mm_srli_si128(b, n & 15) | _mm_slli_si128(a, (16 - n) & 15);
}

// The least unsigned word of a in word 0 and its first index in word 1. The minimum is spread to all lanes in signed
// order after a sign flip.
S128 S2_I _mm_minpos_epu16(S2_I a) {
  const S2_I x = a ^ _mm_set1_epi16(-32768);
  S2_I m = _mm_min_epi16(x, _mm_shuffle_epi32(x, 0x4E));
  m = _mm_min_epi16(m, _mm_shuffle_epi32(m, 0xB1));
  m = _mm_min_epi16(m, _mm_shufflehi_epi16(_mm_shufflelo_epi16(m, 0xB1), 0xB1));
  // The first set bit of the byte mask is twice the word index, so a shift by 15 puts the index at bit 16.
  return _mm_cvtsi32_si128((_mm_extract_epi16(m, 0) ^ 0x8000) | __builtin_ctz(_mm_movemask_epi8(_mm_cmpeq_epi16(m, x)))
                                                                    << 15);
}

// 1 if a & b has no bit set.
S128 int _mm_testz_si128(S2_I a, S2_I b) { return _mm_movemask_epi8(_mm_cmpeq_epi8(a & b, S2_Z)) == 0xffff; }

// Sign bits of eight floats: saturating packs keep the sign, so one byte movemask reads all eight.
S128 int _mm256_movemask_ps(__m256 a) {
  return _mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32((S2_I)a.lo, (S2_I)a.hi), S2_Z));
}

// Adding and subtracting 2^23 with the sign of a rounds to the nearest integer; m is 0 for magnitudes from that size
// on, which stay as they are. For c & 3 = 1 (down), 2 (up), 3 (toward zero) one step is taken back where needed; with
// c & 4 the result stays as rounded. The sign of a is kept.
S128 __m128 _mm_round_ps(__m128 a, const int c) {
  const __m128 sg = _mm_and_ps(a, _mm_set1_ps(-0.)),
               m = _mm_and_ps(_mm_cmplt_ps(_mm_xor_ps(a, sg), _mm_set1_ps(0x1p23f)), _mm_set1_ps(0x1p23f)),
               one = _mm_set1_ps(1);
  if (!(c & 4) && (c & 3) == 3) {
    const __m128 x = _mm_xor_ps(a, sg), r = _mm_sub_ps(_mm_add_ps(x, m), m);
    return _mm_or_ps(_mm_sub_ps(r, _mm_and_ps(_mm_cmpgt_ps(r, x), one)), sg);
  }
  __m128 r = _mm_sub_ps(_mm_add_ps(a, _mm_or_ps(m, sg)), _mm_or_ps(m, sg));
  if (!(c & 4) && (c & 3) == 1) r = _mm_sub_ps(r, _mm_and_ps(_mm_cmpgt_ps(r, a), one));
  if (!(c & 4) && (c & 3) == 2) r = _mm_add_ps(r, _mm_and_ps(_mm_cmplt_ps(r, a), one));
  return _mm_or_ps(r, sg);
}

// 2^n in each dword, 0 <= n < 32, built as the exponent of a float and converted. For n = 31 the conversion is out of
// range and yields 0x80000000, which is 2^31.
S128 S2_I s2_two(S2_I n) {
  return _mm_cvttps_epi32((__m128)_mm_add_epi32(_mm_slli_epi32(n, 23), _mm_set1_epi32(127 << 23)));
}

// Shifts of dwords with a count for each lane (sllv, srlv, srav). In general the whole vector is shifted once by each
// of the four counts and lane k is taken from the k-th result. A left shift of a constant a (all ones, or every lane
// under 4) is made from the power 2^b, which is 0 for counts of 32 or more; equal constant counts take one shift.
#define S2_SV(n)                                                                                                 \
  S128 S2_I _mm_##n##v_epi32(S2_I a, S2_I b) {                                                                   \
    if (#n[1] == 'l' && S2_CON(a) && !S2_CON(b) && (s2_none(~a) || s2_none((S2_I)((sv_u32)a >> 1 & ~1u)))) {     \
      const S2_I p = s2_two(b) & _mm_cmpeq_epi32(_mm_srli_epi32(b, 5), S2_Z);                                    \
      return s2_none(~a)                                                                                         \
                 ? _mm_sub_epi32(S2_Z, p)                                                                        \
                 : _mm_add_epi32(p & (S2_I) - ((sv_u32)a & 1), _mm_add_epi32(p, p) & (S2_I) - ((sv_u32)a >> 1)); \
    }                                                                                                            \
    if (S2_CON(b) && s2_none(b ^ _mm_shuffle_epi32(b, 0)))                                                       \
      return _mm_##n##_epi32(a, _mm_cvtsi32_si128(_mm_cvtsi128_si32(b)));                                        \
    const S2_I lo = _mm_unpacklo_epi32(b, S2_Z), hi = _mm_unpackhi_epi32(b, S2_Z);                               \
    return s2_shuf(_mm_unpacklo_epi32(_mm_##n##_epi32(a, lo), _mm_##n##_epi32(a, _mm_srli_si128(lo, 8))),        \
                   _mm_unpackhi_epi32(_mm_##n##_epi32(a, hi), _mm_##n##_epi32(a, _mm_srli_si128(b, 12))), 0xCC); \
  }
S2_SV(sll)
S2_SV(srl)
S2_SV(sra)

S128 S2_I _mm_sllv_epi64(S2_I a, S2_I b) {
  return s2_shuf(_mm_sll_epi64(a, b), _mm_sll_epi64(a, _mm_unpackhi_epi64(b, b)), 0xE4);
}

// Look-ups: the table t lies in memory and the indices are taken out of the vector one by one. Four dwords t[x & m]; m
// must fit in 16 bits.
S128 S2_I s2_four(const void* t, S2_I x, int m) {
  x &= _mm_set1_epi32(m);
  auto at = [&](int i) S128_M { return _mm_cvtsi32_si128(s128_get<int>((const int*)t + i)); };
  return _mm_unpacklo_epi64(_mm_unpacklo_epi32(at(_mm_cvtsi128_si32(x)), at(_mm_extract_epi16(x, 2))),
                            _mm_unpacklo_epi32(at(_mm_extract_epi16(x, 4)), at(_mm_extract_epi16(x, 6))));
}

// Eight 16-bit words t[x & m].
S128 S2_I s2_eight(const void* t, S2_I x, int m) {
  x &= _mm_set1_epi16(m);
  auto at = [&](int i) S128_M { return s128_get<uint16_t>((const uint16_t*)t + i); };
  S2_I a = _mm_cvtsi32_si128(at(_mm_extract_epi16(x, 0))), b = _mm_cvtsi32_si128(at(_mm_extract_epi16(x, 4)));
#define S2_W(j)                                            \
  a = _mm_insert_epi16(a, at(_mm_extract_epi16(x, j)), j); \
  b = _mm_insert_epi16(b, at(_mm_extract_epi16(x, 4 + j)), j);
  S2_W(1)
  S2_W(2)
  S2_W(3)
  return _mm_unpacklo_epi64(a, b);
}

// Sixteen bytes t[x & m], fetched two at a time and inserted as words.
S128 S2_I s2_sixteen(const void* t, S2_I x, int m) {
  union {
    S2_I v;
    uint8_t b[16];
  } i = {x & _mm_set1_epi8(m)};

  // The empty asm keeps the masked indices in memory, from where they are read byte by byte.
  __asm__("" : "+m"(i));
  auto at = [&](int j) S128_M {
    unsigned w = ((const uint8_t*)t)[i.b[2 * j]];
    // The second table byte is loaded straight into the high-byte register of w, which joins the two bytes into a word.
    __asm__("movb (%1,%2), %h0" : "+Q"(w) : "R"(t), "R"((uint64_t)i.b[2 * j + 1]), "m"(*(const uint8_t(*)[])t));
    return w;
  };
  S2_I a = _mm_cvtsi32_si128(at(0)), b = _mm_cvtsi32_si128(at(4));
#define S2_B(j)                      \
  a = _mm_insert_epi16(a, at(j), j); \
  b = _mm_insert_epi16(b, at(4 + j), j);
  S2_B(1)
  S2_B(2)
  S2_B(3)
  return _mm_unpacklo_epi64(a, b);
}

// _mm_shuffle_epi8 for a constant order b: bytes that move by the same distance move together, in one byte shift and a
// mask. off marks the bytes to be zeroed (top bit of b set); by is the distance of each byte, 128 where it is zeroed.
S128 S2_I s2_moved(S2_I a, S2_I b) {
  const sv_u8 n = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}, z = {}, off = (sv_u8)((sv_i8)b < 0),
              x = (sv_u8)b & 15, by = (x - n) & ~off | (off & 128);
  sv_u8 r = z;
  if (S2_CON(a)) return (S2_I)(__builtin_shuffle((sv_u8)a, x) & ~off);
  // The order moves whole dwords: one dword shuffle, then the bytes to be zeroed are masked out.
  if (const sv_u32 w = (sv_u32)x, q = w & 12; s2_none((S2_I)((w ^ (q * 0x01010101 + 0x03020100)) & ~(sv_u32)off)) &&
                                              s2_none((S2_I)((sv_u32)off & 255 & ~((sv_u32)off >> 24))) &&
                                              s2_none((S2_I)((sv_u32)off & 255 & ~((sv_u32)off >> 16))) &&
                                              s2_none((S2_I)((sv_u32)off & 255 & ~((sv_u32)off >> 8))))
    return (S2_I)__builtin_shuffle((sv_u32)a, q >> 2) & ~(S2_I)off;
  // One shift of a by d bytes, filled with zeros, for every distance d that occurs in b.
  _Pragma("GCC unroll 31") for (int d = -15; d < 16; d++) {
    const sv_u8 m = (sv_u8)(by == (uint8_t)d), at = n + (uint8_t)d, in = (sv_u8)(at < 16);
    if (!s2_none((S2_I)m)) r |= __builtin_shuffle((sv_u8)a, z, at & in | (16 & ~in)) & (m | ~in);
  }
  return (S2_I)r;
}

// _mm_shuffle_epi8 for a variable order: a is the table in memory; bytes whose index has the top bit set become zero.
S128N S2_I s2_looked(S2_I a, S2_I b) { return _mm_andnot_si128(_mm_cmpgt_epi8(S2_Z, b), s2_sixteen(&a, b, 15)); }

S128 S2_I _mm_shuffle_epi8(S2_I a, S2_I b) { return S2_CON(b) ? s2_moved(a, b) : s2_looked(a, b); }

S128 __m128 _mm_permutevar_ps(__m128 a, S2_I x) {
  if (S2_CON(x)) return (__m128)__builtin_shuffle((sv_u32)a, (sv_u32)x & 3);
  return (__m128)s2_four(&a, x, 3);
}

S128 S2_I s128_perm32x8(S2_I a, S2_I b, S2_I x) {
  if (S2_CON(x)) return (S2_I)__builtin_shuffle((sv_u32)a, (sv_u32)b, (sv_u32)x & 7);
  const S2_I t[] = {a, b};
  return s2_four(t, x, 7);
}

// a * b + c with one rounding: the product of two floats is exact as a double, and its sum with c, rounded to odd,
// rounds to float as the exact value does (Boldo and Melquiond, IEEE Trans Comput 57:462 (2008), theorem 3; the error
// of the sum by Knuth's two-sum, there section 3.2). s2_odd returns p + c rounded to odd.
S128 __m128d s2_odd(__m128d p, __m128d c) {
  const __m128d s = p + c, v = s - p, e = (p - (s - v)) + (c - v);
  // e is the rounding error of the sum s; off marks the lanes where it is neither zero nor NaN.
  const S2_I i = (S2_I)s, off = (S2_I)_mm_cmpneq_pd(e, _mm_setzero_pd()) & (S2_I)_mm_cmpord_pd(e, e);
  // An inexact sum is stepped toward zero where it was rounded away from it, then its last bit is set.
  return (__m128d)(_mm_add_epi64(i, _mm_shuffle_epi32(_mm_srai_epi32(i ^ (S2_I)e, 31), 0xF5) & off) |
                   _mm_srli_epi64(off, 63));
}

// The exact form of a * b + c for four floats, through s2_odd.
S128N __m128 s2_fma_long(__m128 a, __m128 b, __m128 c) {
  return _mm_movelh_ps(_mm_cvtpd_ps(s2_odd(_mm_cvtps_pd(a) * _mm_cvtps_pd(b), _mm_cvtps_pd(c))),
                       _mm_cvtpd_ps(s2_odd(_mm_cvtps_pd(_mm_movehl_ps(a, a)) * _mm_cvtps_pd(_mm_movehl_ps(b, b)),
                                           _mm_cvtps_pd(_mm_movehl_ps(c, c)))));
}

// M selects the variant: 0 is a b + c, 1 is a b - c, 2 is c - a b.
template <int M> S128 __m128d s2_sum(__m128d p, __m128d c) { return M == 1 ? p - c : M == 2 ? c - p : p + c; }

// The short form: the sum is rounded to double as usual, then to float. Only a sum that lies midway between two floats,
// or a result under the normal floats, can come out wrong this way; such lanes are set in doubt, and the caller then
// takes s2_fma_long.
template <int M> S128 __m128 s2_fma(__m128 a, __m128 b, __m128 c, S2_I& doubt) {
  const __m128d l = s2_sum<M>(_mm_cvtps_pd(a) * _mm_cvtps_pd(b), _mm_cvtps_pd(c)),
                h = s2_sum<M>(_mm_cvtps_pd(_mm_movehl_ps(a, a)) * _mm_cvtps_pd(_mm_movehl_ps(b, b)),
                              _mm_cvtps_pd(_mm_movehl_ps(c, c)));
  const __m128 r = _mm_movelh_ps(_mm_cvtpd_ps(l), _mm_cvtpd_ps(h));
  // Midway: the low 29 bits of the double are a one and 28 zeros. Small: the result is not zero (a zero sum is exact)
  // and its magnitude is at most the least normal float.
  doubt |= _mm_cmpeq_epi32(_mm_slli_epi32(s2_shuf((S2_I)l, (S2_I)h, 0x88), 3), _mm_set1_epi32(INT32_MIN)) |
           _mm_cmpgt_epi32(_mm_set1_epi32(0x01000000 + INT32_MIN),
                           _mm_add_epi32(_mm_add_epi32((S2_I)r, (S2_I)r), _mm_set1_epi32(INT32_MAX)));
  return r;
}

// The variants brought to a * b + c by negating a or c.
#define S2_LONG(M, a, b, c) s2_fma_long(M == 2 ? -a : a, b, M == 1 ? -c : c)

// Defines _mm_<n>_ps and _mm256_<n>_ps: the short form first; if any lane is in doubt, all lanes are computed again in
// the exact form.
#define S2_FM(n, M)                                                             \
  S128 __m128 _mm_##n##_ps(__m128 a, __m128 b, __m128 c) {                      \
    S2_I d = S2_Z;                                                              \
    const __m128 r = s2_fma<M>(a, b, c, d);                                     \
    return __builtin_expect(_mm_movemask_epi8(d), 0) ? S2_LONG(M, a, b, c) : r; \
  }                                                                             \
  S128 __m256 _mm256_##n##_ps(__m256 a, __m256 b, __m256 c) {                   \
    S2_I d = S2_Z;                                                              \
    __m256 r;                                                                   \
    r.lo = s2_fma<M>(a.lo, b.lo, c.lo, d);                                      \
    r.hi = s2_fma<M>(a.hi, b.hi, c.hi, d);                                      \
    if (__builtin_expect(_mm_movemask_epi8(d), 0))                              \
      r = s128_mks(S2_LONG(M, a.lo, b.lo, c.lo), S2_LONG(M, a.hi, b.hi, c.hi)); \
    return r;                                                                   \
  }
S2_FM(fmadd, 0)
S2_FM(fmsub, 1)
S2_FM(fnmadd, 2)

// Scalar fused multiply-add by the same method. <cmath> calls it from a constexpr function, and g++ 11 and 12 accept
// that only if it is constexpr too.
#if __GNUC__ < 13
S128 constexpr float s128_fmaf(float a, float b, float c) {
  if (__builtin_is_constant_evaluated()) return __builtin_fmaf(a, b, c);
#else
S128 float s128_fmaf(float a, float b, float c) {
#endif
  return _mm_cvtsd_f64(s2_odd(_mm_set_sd((double)a * b), _mm_set_sd(c)));
}

S128 __m128 _mm_fmadd_ss(__m128 a, __m128 b, __m128 c) {
  a[0] = s128_fmaf(a[0], b[0], c[0]);
  return a;
}

#define __builtin_fmaf s128_fmaf  // the compiler's builtin is redirected to it

// Number of set bits, summed in ever wider fields (sideways addition: Knuth, The Art of Computer Programming 4A,
// 7.1.3).
S128 constexpr int s128_popcountll(unsigned long long x) {
  x -= x >> 1 & 0x5555555555555555ull;
  x = (x & 0x3333333333333333ull) + (x >> 2 & 0x3333333333333333ull);
  return ((x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full) * 0x0101010101010101ull >> 56;
}

S128 constexpr int s128_popcount(unsigned x) {
  x -= x >> 1 & 0x55555555u;
  x = (x & 0x33333333u) + (x >> 2 & 0x33333333u);
  return ((x + (x >> 4)) & 0x0f0f0f0fu) * 0x01010101u >> 24;
}

// The compiler's builtins are redirected to the functions above.
#define __builtin_popcount s128_popcount
#define __builtin_popcountl s128_popcountll
#define __builtin_popcountll s128_popcountll

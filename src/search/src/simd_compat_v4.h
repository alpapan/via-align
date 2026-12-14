// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd_compat_v4.h: part of simd_compat.h. For builds that have base AVX-512 only (x86-64-v4), it provides intrinsics
// of the later extensions VBMI2, BITALG, GFNI and VNNI.
// Each section is compiled when its SSC_ macro is defined. It builds the byte or word operation from dword and word
// instructions, then redefines the intrinsic's name as a macro that calls the replacement.
// Every replacement returns, lane for lane and bit for bit, what the processor manuals define for the instruction.

// VBMI2: compress and expand of bytes and words, done by widening the elements to dwords and using the dword forms.
#ifdef SSC_VBMI2
// Word indices for _mm512_permutex2var_epi16: lanes 0..n-1 pick the even words 0, 2, .. of the first source, the next
// 16 lanes the even words 0, 2, .. of the second (index bit 5 set). Later lanes are meaningless. n <= 16.
SSI __m512i v4_two(int n) {
  return _mm512_mask_add_epi16(_mm512_set_epi16(62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28,
                                                26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0),
                               (__mmask32)(~0ull << n),
                               _mm512_set_epi16(62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36, 34, 32, 30, 28,
                                                26, 24, 22, 20, 18, 16, 14, 12, 10, 8, 6, 4, 2, 0),
                               _mm512_set1_epi16((short)(32 - 2 * n)));
}

// a and b hold 16 elements each, zero-extended to dwords; bits 0..15 of k select from a, bits 16..31 from b. Each half
// is compressed, then the low words of the kept dwords of a, followed by those of b, fill the word lanes from 0 on. The
// lanes from popcount(k) on are taken from s.
SSI __m512i v4_join(__m512i s, uint32_t k, __m512i a, __m512i b) {
  return _mm512_mask_mov_epi16(
      s, _bzhi_u32(~0u, __builtin_popcount(k)),
      _mm512_permutex2var_epi16(_mm512_maskz_compress_epi32((__mmask16)k, a), v4_two(__builtin_popcount(k & 65535)),
                                _mm512_maskz_compress_epi32((__mmask16)(k >> 16), b)));
}

// _mm512_mask_compress_epi16: the words of a selected by k are packed to the front, the rest comes from s.
SSI __m512i v4_c16(__m512i s, __mmask32 k, __m512i a) {
  return v4_join(s, k, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a)),
                 _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(a, 1)));
}

// _mm256_maskz_compress_epi16: 16 words through one dword compress; the rest is zero.
SSI __m256i v4_c16h(__mmask16 k, __m256i a) {
  return _mm512_cvtepi32_epi16(_mm512_maskz_compress_epi32(k, _mm512_cvtepu16_epi32(a)));
}

// _mm_maskz_compress_epi8: 16 bytes through one dword compress; the rest is zero.
SSI __m128i v4_c8q(__mmask16 k, __m128i a) {
  return _mm512_cvtepi32_epi8(_mm512_maskz_compress_epi32(k, _mm512_cvtepu8_epi32(a)));
}

// _mm512_maskz_compress_epi8. p and q are the compressed lower and upper 32 bytes, one byte per word lane; q is then
// appended behind the n kept bytes of p and the 64 words are narrowed to bytes.
SSI __m512i v4_c8(__mmask64 k, __m512i a) {
  const __m512i z = _mm512_setzero_si512(),
                io = _mm512_set_epi16(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12,
                                      11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
                p = v4_join(z, (uint32_t)k, _mm512_cvtepu8_epi32(_mm512_castsi512_si128(a)),
                            _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(a, 1))),
                q = v4_join(z, (uint32_t)(k >> 32), _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(a, 2)),
                            _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(a, 3)));
  const int n = __builtin_popcount((uint32_t)k);
  // t is q rotated up by n words: lanes n..31 hold the start of q, which follows p in the first 32 results; lanes
  // 0..n-1 hold the end of q, which opens the second 32.
  const __m512i i = _mm512_sub_epi16(io, _mm512_set1_epi16((short)n));
  const __m512i t = _mm512_permutexvar_epi16(i, q);
  const __mmask32 m = (__mmask32)(~0ull << n);  // lanes n..31; the 64-bit shift keeps n = 32 defined
  // All words are 0..255, so the pack does not saturate. It works per 128-bit lane; the qword permutation restores
  // order.
  return _mm512_permutexvar_epi64(_mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0),
                                  _mm512_packus_epi16(_mm512_mask_mov_epi16(p, m, t), _mm512_maskz_mov_epi16(~m, t)));
}

// _mm512_maskz_expand_epi16: each half of 16 lanes is expanded as dwords. The upper half starts reading a at the word
// after those that the lower half used, through an unaligned load from a copy in memory.
SSI __m512i v4_e16(__mmask32 k, __m512i a) {
  ssc_u512 x;
  x.i = a;
  return _mm512_permutexvar_epi64(
      _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0),
      _mm512_packus_epi32(_mm512_maskz_expand_epi32((__mmask16)k, _mm512_cvtepu16_epi32(_mm512_castsi512_si256(a))),
                          _mm512_maskz_expand_epi32((__mmask16)(k >> 16),
                                                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                                        (const __m256i*)(x.u16 + __builtin_popcount(k & 65535)))))));
}

// _mm_maskz_expand_epi8: 16 bytes through one dword expand.
SSI __m128i v4_e8q(__mmask16 k, __m128i a) {
  return _mm512_cvtepi32_epi8(_mm512_maskz_expand_epi32(k, _mm512_cvtepu8_epi32(a)));
}

// _mm512_maskz_expand_epi8: as v4_e16, in four quarters of 16 bytes; the final dword permutation undoes the per-lane
// order of the two packs.
SSI __m512i v4_e8(__mmask64 k, __m512i a) {
  ssc_u512 x;
  x.i = a;
// Quarter j expanded as dwords; its source starts behind the bytes that the mask bits below 16 * j have used.
#define V4_E(j)                                                   \
  _mm512_maskz_expand_epi32((__mmask16)(k >> 16 * j),             \
                            _mm512_cvtepu8_epi32(_mm_loadu_si128( \
                                (const __m128i*)(x.u8 + __builtin_popcountll(k & ((1ull << 16 * j) - 1))))))
  return _mm512_permutexvar_epi32(
      _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0),
      _mm512_packus_epi16(_mm512_packus_epi32(V4_E(0), V4_E(1)), _mm512_packus_epi32(V4_E(2), V4_E(3))));
}

#undef V4_E
#define _mm512_mask_compress_epi16(s, k, a) v4_c16(s, k, a)
#define _mm512_maskz_compress_epi16(k, a) v4_c16(_mm512_setzero_si512(), k, a)
#define _mm256_maskz_compress_epi16(k, a) v4_c16h(k, a)
#define _mm_maskz_compress_epi8(k, a) v4_c8q(k, a)
#define _mm512_maskz_compress_epi8(k, a) v4_c8(k, a)
#define _mm512_maskz_expand_epi16(k, a) v4_e16(k, a)
#define _mm512_maskz_expand_epi8(k, a) v4_e8(k, a)

// The merging forms: the zeroing result is blended into s, for compress in the first popcount(k) lanes, for expand in
// the lanes set in k.
SSI __m256i v4_mc16h(__m256i s, __mmask16 k, __m256i a) {
  return _mm256_mask_mov_epi16(s, (__mmask16)_bzhi_u32(~0u, __builtin_popcount(k)), v4_c16h(k, a));
}

SSI __m512i v4_me8(__m512i s, __mmask64 k, __m512i a) { return _mm512_mask_mov_epi8(s, k, v4_e8(k, a)); }

SSI __m128i v4_me8q(__m128i s, __mmask16 k, __m128i a) { return _mm_mask_mov_epi8(s, k, v4_e8q(k, a)); }

#define _mm256_mask_compress_epi16(s, k, a) v4_mc16h(s, k, a)
#define _mm512_mask_expand_epi8(s, k, a) v4_me8(s, k, a)
#define _mm_mask_expand_epi8(s, k, a) v4_me8q(s, k, a)
#endif
#ifdef SSC_BITALG
// BITALG, _mm512_bitshuffle_epi64_mask: result bit j is the bit of a's qword that the low 6 bits of byte j of b name.
// Index bits 3..5 pick the byte within the qword (plus 8 in the upper qword of a 128-bit lane, for the byte shuffle),
// index bits 0..2 pick a one-bit mask from a table; the test of the two gives the bit.
SSI __mmask64 v4_bits(__m512i a, __m512i b) {
  const __m512i m = _mm512_set1_epi8(7);
  return _mm512_test_epi8_mask(
      _mm512_shuffle_epi8(a, _mm512_ternarylogic_epi32(_mm512_srli_epi16(b, 3), m,
                                                       _mm512_set4_epi32(0x08080808, 0x08080808, 0, 0), 0xea)),
      _mm512_shuffle_epi8(_mm512_set1_epi64(0x8040201008040201), _mm512_and_si512(b, m)));
}

#define _mm512_bitshuffle_epi64_mask(a, b) v4_bits(a, b)
#endif
#ifdef SSC_GFNI
// Delta swap within each qword: exchanges the bits under mask m with those s places higher (Knuth, The Art of Computer
// Programming 4A, 7.1.3).
SSI __m512i v4_swap(__m512i x, int s, long long m) {
  const __m512i t = _mm512_ternarylogic_epi64(x, _mm512_srli_epi64(x, s), _mm512_set1_epi64(m), 0x28);
  return _mm512_ternarylogic_epi64(x, t, _mm512_slli_epi64(t, s), 0x96);
}

// Prepares the 8x8 bit matrix in each qword of b: the bytes are reversed, since the instruction uses matrix byte 7 - i
// for result bit i, and the matrix is transposed by three delta swaps. Byte v is then what input bit v contributes.
SSI __m512i v4_turn(__m512i b) {
  return v4_swap(
      v4_swap(v4_swap(_mm512_shuffle_epi8(b, _mm512_set4_epi32(0x08090a0b, 0x0c0d0e0f, 0x00010203, 0x04050607)), 7,
                      0x00aa00aa00aa00aa),
              14, 0x0000cccc0000cccc),
      28, 0x00000000f0f0f0f0);
}

// GFNI, _mm512_gf2p8affine_epi64_epi8: each byte of a times the bit matrix in the matching qword of b over GF(2), xor
// c. For each bit v, the bytes of a that have it set are xored with byte v of their qword's prepared matrix.
SSI __m512i v4_affine(__m512i a, __m512i b, int c) {
  const __m512i t = v4_turn(b);
  __m512i r = _mm512_set1_epi8((char)c);
#pragma GCC unroll 8
  for (int v = 0; v < 8; v++)
    r = _mm512_xor_si512(r, _mm512_maskz_shuffle_epi8(_mm512_test_epi8_mask(a, _mm512_set1_epi8((char)(1 << v))), t,
                                                      _mm512_set4_epi32((8 + v) * 0x01010101, (8 + v) * 0x01010101,
                                                                        v * 0x01010101, v * 0x01010101)));
  return r;
}

#define _mm512_gf2p8affine_epi64_epi8(a, b, c) v4_affine(a, b, c)
#endif
#ifdef SSC_VNNI
// VNNI, _mm512_dpwssds_epi32: s plus the sum of the two signed word products of each dword, saturated to int32. The
// madd result p equals INT32_MIN only where the true sum 2^31 wrapped, so its sign is read as positive there. Overflow:
// s and p have one sign and r the other; the lane then becomes INT32_MAX or INT32_MIN by the sign of s.
SSI __m512i v4_dps(__m512i s, __m512i a, __m512i b) {
  const __m512i p = _mm512_madd_epi16(a, b), r = _mm512_add_epi32(s, p), most = _mm512_set1_epi32(INT32_MAX),
                least = _mm512_set1_epi32(INT32_MIN);
  return _mm512_mask_xor_epi32(r,
                               _mm512_movepi32_mask(_mm512_ternarylogic_epi32(
                                   s, r, _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(p, least), p), 0x24)),
                               _mm512_srai_epi32(s, 31), most);
}

#define _mm512_dpwssds_epi32(s, a, b) v4_dps(s, a, b)
#endif

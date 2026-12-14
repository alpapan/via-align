// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd_compat_avx2.h: AVX2 versions of those AVX-512 calls of simd_compat*.h whose generic emulation on AVX2 is long.
// They are declared before the templates of the same names, so they are the ones chosen, and they give the same bytes.
// A 512-bit vector is a pair of 256-bit halves (lo, hi; ssc_mki builds one); masks are plain integers, one bit a lane.
// Where an index, a mask or a matrix is known at compile time, a shorter sequence is taken.
// The meaning of every call follows Intel's manual.

#pragma GCC system_header
#define A2 static inline __attribute__((__always_inline__, __unused__))  // every function of this file: always inlined
#define A2_M __attribute__((__always_inline__))  // the same for lambdas
// True if x is a compile-time constant. Two tests joined by & and not one alone: with one, gcc's inliner may drop the
// other branch for a constant that its later passes do not see.
#define A2_CON(x) (__builtin_constant_p(x) & __builtin_constant_p(~(x)))

// The same for both halves of a 512-bit vector.
#define A2_CON2(x) (__builtin_constant_p(x.lo) & __builtin_constant_p(x.hi))
#define A2_Z _mm256_setzero_si256()
typedef __m256i A2Y;

// Constant tables. Indexed by one byte k of a mask: on[k][j] = 255 where bit j is set, else 0; pack[k][n] = place of
// the n-th set bit (stored again at n + 8; 255: none); rank[k][j] = number of set bits below bit j (255: j is clear);
// word[k] = the same places for 16-bit words, as pairs of byte indices. The other tables are explained where the
// constructor fills them.
inline constexpr struct alignas(64) A2Tab {
  uint8_t on[256][8], pack[256][16], rank[256][8], word[256][16], join[9][16], slide[112], from[128], pivot[256],
      turned[256];
  int count[9];

  // Number of operations that a2_bin() needs for the two-operand function with truth table f.
  static constexpr int cost(int f) {
    return f == 0 || f == 15 || f == 10 || f == 12 ? 0 : f == 1 || f == 7 || f == 9 || f == 11 || f == 13 ? 2 : 1;
  }

  constexpr A2Tab()
      : on(), pack(), rank(), word(), join(), slide(), from(), pivot(), turned(), count{0, 1, 2, 3, 4, 5, 6, 7, 8} {
    for (int k = 0; k < 256; k++) {
      int n = 0;
      for (int j = 0; j < 16; j++) pack[k][j] = word[k][j] = 255;
      for (int j = 0; j < 8; j++) {
        rank[k][j] = 255;
        if (k >> j & 1)
          on[k][j] = 255, rank[k][j] = n, pack[k][n] = pack[k][n + 8] = j, word[k][2 * n] = 2 * j,
          word[k][2 * n + 1] = 2 * j + 1, n++;
      }
      // k as the truth table of a function of three bits: pivot[k] = the operand (0, 1, 2) on which it splits most
      // cheaply, turned[k] = the table with that operand moved to the top bit of the index. g, h: the functions of the
      // other two operands where the pivot is 0 and where it is 1; c: the operations that ssc_tern() then needs.
      for (int p = 0, least = 99; p < 3; p++) {
        int f = 0;
        for (int j = 0; j < 8; j++)
          f |= (k >> (p == 0   ? j
                      : p == 1 ? (j & 1) | (j & 2) << 1 | (j & 4) >> 1
                               : (j & 2) | (j & 1) << 2 | j >> 2) &
                1)
               << j;
        const int g = f & 15, h = f >> 4,
                  c = g == h                           ? cost(g)
                      : !g                             ? 1 + cost(h)
                      : !h || h == 15 || (g ^ h) == 15 ? 1 + cost(g)
                      : g == 15                        ? 2 + cost(15 - h)
                                                       : 2 + cost(g) + cost(g ^ h);
        if (c < least) least = c, pivot[k] = p, turned[k] = f;
      }
    }
    // join[n]: byte shuffle of a lane that keeps its first n bytes and puts its upper 8 bytes right behind them.
    for (int n = 0; n < 9; n++)
      for (int j = 0; j < 16; j++) join[n][j] = j < n ? j : j < n + 8 ? 8 + j - n : 255;
    // slide: 0..15 at entries 48..63, 255 elsewhere; read at an offset, a byte shuffle that lays a lane at any place.
    for (int j = 0; j < 112; j++) slide[j] = j >= 48 && j < 64 ? j - 48 : 255;
    // from: 64 zeros, then 64 bytes of 255; read at from + 64 - n, a mask of the bytes from place n on.
    for (int j = 64; j < 128; j++) from[j] = 255;
  }
} A2T;

// Unaligned loads: 32 bytes, 16 bytes, 8 bytes as an integer.
A2 A2Y a2_lu(const void* p) { return _mm256_loadu_si256((const __m256i_u*)p); }

A2 __m128i a2_lq(const void* p) { return _mm_loadu_si128((const __m128i_u*)p); }

A2 long long a2_q(const void* p) {
  long long x;
  __builtin_memcpy(&x, p, 8);
  return x;
}

// 8 bytes at p in the lower half, 8 bytes at q in the upper half.
A2 __m128i a2_qq(const void* p, const void* q) {
  return (__m128i)_mm_loadh_pi((__m128)_mm_loadl_epi64((const __m128i_u*)p), (const __m64*)q);
}

// 8 bytes at p, sign-extended to 8 dwords.
A2 A2Y a2_sx(const void* p) { return _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i_u*)p)); }

// 16 bytes at p in the lower lane, 16 bytes at q in the upper lane.
A2 A2Y a2_two(const void* p, const void* q) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(a2_lq(p)), a2_lq(q), 1);
}

// a2_dn, a2_up: the lower and the upper 128-bit lane of t.
#if __GNUC__ >= 12
A2 __m128i a2_dn(A2Y t) { return __builtin_shufflevector(t, t, 0, 1); }

A2 __m128i a2_up(A2Y t) { return __builtin_shufflevector(t, t, 2, 3); }
#else
A2 __m128i a2_dn(A2Y t) { return _mm256_castsi256_si128(t); }

A2 __m128i a2_up(A2Y t) { return _mm256_extracti128_si256(t, 1); }
#endif
// a2_l, a2_h: the lower or upper lane of t in both lanes; these become plain loads where t comes from memory.
A2 A2Y a2_l(A2Y t) { return _mm256_broadcastsi128_si256(a2_dn(t)); }

A2 A2Y a2_h(A2Y t) { return _mm256_broadcastsi128_si256(a2_up(t)); }

A2 A2Y a2_sh(A2Y t, A2Y i) { return _mm256_shuffle_epi8(t, i); }  // byte shuffle within each 128-bit lane

// b where the sign bit of the dword of m is set, else a
A2 A2Y a2_by(A2Y a, A2Y b, A2Y m) { return (A2Y)_mm256_blendv_ps((__m256)a, (__m256)b, (__m256)m); }

A2 bool a2_any(A2Y m) { return (m[0] | m[1] | m[2] | m[3]) != 0; }  // any bit set; meant for compile-time constants

// A2_I8, A2_I16, A2_I32: the lane numbers 0, 1, 2, ... as bytes, words and dwords.
#define A2_I8                                                                                                         \
  __v32qu {                                                                                                           \
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, \
        31                                                                                                            \
  }
#define A2_I16 \
  __v16hu { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 }
#define A2_I32 \
  __v8su { 0, 1, 2, 3, 4, 5, 6, 7 }

// Mask to vector: all ones in each lane of B bits whose bit of k is set, else zero. h picks the half of a 512-bit
// vector: 0 reads the low 256 / B bits of k, 1 the next 256 / B.
template <int B> A2 A2Y a2_kv(uint64_t k, int h) {
  if (B == 8) {
    const A2Y b = _mm256_set1_epi64x(0x8040201008040201);
    if (A2_CON(k))
      return (A2Y)((__builtin_shuffle((__v32qu)__v4du{k, k, k, k}, (A2_I8 >> 3) + (uint8_t)(4 * h)) & (__v32qu)b) != 0);
    return _mm256_cmpeq_epi8(a2_sh(_mm256_set1_epi64x(k), (A2Y)((A2_I8 >> 3) + (uint8_t)(4 * h))) & b, b);
  }
  if (B == 16) {
    const __v16hu b = (__v16hu{} + 1) << A2_I16;
    return (A2Y)((b & (uint16_t)(k >> 16 * h)) == b);
  }
  if (A2_CON(k))
    return B == 32 ? (A2Y)(((__v8su{} + (uint32_t)k) >> (A2_I32 + 8 * h) & 1) != 0)
                   : (A2Y)(((__v4du{} + k) >> (__v4du{0, 1, 2, 3} + 4 * h) & 1) != 0);
  if (B == 32) return a2_sx(A2T.on[k >> 8 * h & 255]);
  int x;
  __builtin_memcpy(&x, A2T.on[k & 255] + 4 * h, 4);
  return _mm256_cvtepi8_epi64(_mm_cvtsi32_si128(x));
}

// Blend under a compile-time constant m: b where m is set, else a. Taken as a blend of dwords or of words (same pattern
// in both lanes) where m allows it, else of bytes.
A2 A2Y a2_fixed(A2Y a, A2Y b, A2Y m) {
  if (!a2_any((A2Y)((__v8su)m + 1 > 1))) return (A2Y)__builtin_shuffle((__v8su)a, (__v8su)b, A2_I32 + ((__v8su)m & 8));
  if (!a2_any((A2Y)((__v16hu)m + 1 > 1)) && m[0] == m[2] && m[1] == m[3])
    return (A2Y)__builtin_shuffle((__v16hu)a, (__v16hu)b, A2_I16 + ((__v16hu)m & 16));
  return _mm256_blendv_epi8(a, b, m);
}

// Blend under half h of the mask k, lanes of B bits: b where the bit is set, else a.
template <int B> A2 A2Y a2_bl(uint64_t k, int h, A2Y a, A2Y b) {
  const A2Y m = a2_kv<B>(k, h);
  return A2_CON(k) ? a2_fixed(a, b, m) : _mm256_blendv_epi8(a, b, m);
}

// For lanes of B bits: mask to vector (ssc_kv), blends of 256 and 512 bits (ssc_bl: b where the bit is set), and
// zeroing of the lanes whose bit is clear (ssc_bz).
#define A2_K(B)                                                                   \
  A2 A2Y ssc_kv##B(uint32_t k) { return a2_kv<B>(k, 0); }                         \
  A2 A2Y ssc_bl256_##B(uint64_t k, A2Y a, A2Y b) { return a2_bl<B>(k, 0, a, b); } \
  A2 __m512i ssc_bl512_##B(uint64_t k, __m512i a, __m512i b) {                    \
    return ssc_mki(a2_bl<B>(k, 0, a.lo, b.lo), a2_bl<B>(k, 1, a.hi, b.hi));       \
  }                                                                               \
  A2 __m512i ssc_bz512_##B(uint64_t k, __m512i a) { return ssc_mki(a.lo & a2_kv<B>(k, 0), a.hi & a2_kv<B>(k, 1)); }
A2_K(8)
A2_K(16)
A2_K(32)
A2_K(64)

// Vector to mask: the sign bits of the lanes of B bits, those of the lower half a first, then those of b.
template <int B> A2 uint64_t a2_vk(A2Y a, A2Y b) {
  if (B == 32) return _mm256_movemask_ps((__m256)a) | _mm256_movemask_ps((__m256)b) << 8;
  if (B == 64) return _mm256_movemask_pd((__m256d)a) | _mm256_movemask_pd((__m256d)b) << 4;
  const uint64_t m = (uint32_t)_mm256_movemask_epi8(a) | (uint64_t)_mm256_movemask_epi8(b) << 32;
  return B == 8 ? m : _pext_u64(m, 0xAAAAAAAAAAAAAAAAull);
}

// Comparisons. c is the AVX-512 predicate: c & 3 = equal, less, not more, never; c & 4 = the opposite. a2_ci (signed)
// and a2_cu (unsigned) give the lanes of that case or of its opposite; a2_not (U = 1: unsigned) says whether the
// resulting mask must be inverted.
template <int U> A2 bool a2_not(int c) { return !(c & 4) == (U == 1 ? (c & 3) == 1 : (c & 3) == 2); }

// Unsigned order through max and min: a == max(a, b) is the opposite of less, a == min(a, b) is not more.
#define A2_C(B)                                       \
  A2 A2Y a2_ci##B(A2Y a, A2Y b, int c) {              \
    return (c & 3) == 0   ? _mm256_cmpeq_epi##B(a, b) \
           : (c & 3) == 1 ? _mm256_cmpgt_epi##B(b, a) \
           : (c & 3) == 2 ? _mm256_cmpgt_epi##B(a, b) \
                          : A2_Z;                     \
  }                                                   \
  A2 A2Y a2_cu##B(A2Y a, A2Y b, int c) { return (c & 3) == 0 || (c & 3) == 3 ? a2_ci##B(a, b, c) : A2_U(B); }
#define A2_U(B) _mm256_cmpeq_epi##B((c & 3) == 1 ? _mm256_max_epu##B(a, b) : _mm256_min_epu##B(a, b), a)
A2_C(8)
A2_C(16)
A2_C(32)

// Mask of the lanes of B bits in which a and b share a set bit.
template <int B> A2 uint64_t a2_test(__m512i a, __m512i b) {
  const uint64_t x = b.lo[0], w = B == 64 ? x : x & ((1ull << (B & 63)) - 1);
  // b is a constant with the same single bit in every lane: shift that bit into the sign and read the signs.
  if (A2_CON2(b) && w && !(w & (w - 1)) && x == w * (~0ull / (~0ull >> (64 - B))) &&
      !a2_any((b.lo ^ (long long)x) | (b.hi ^ (long long)x))) {
    const int s = B - 1 - __builtin_ctzll(w);
    auto up = [&](A2Y y) A2_M {
      return B == 64            ? _mm256_slli_epi64(y, s)
             : B == 32          ? _mm256_slli_epi32(y, s)
             : s == 1 && B == 8 ? _mm256_add_epi8(y, y)
                                : _mm256_slli_epi16(y, s);
    };
    return a2_vk<B>(up(a.lo), up(a.hi));
  }
  // Otherwise: the lanes where a & b is zero, inverted.
  auto no = [&](A2Y y) A2_M {
    return B == 8    ? _mm256_cmpeq_epi8(y, A2_Z)
           : B == 16 ? _mm256_cmpeq_epi16(y, A2_Z)
           : B == 32 ? _mm256_cmpeq_epi32(y, A2_Z)
                     : _mm256_cmpeq_epi64(y, A2_Z);
  };
  return a2_vk<B>(no(a.lo & b.lo), no(a.hi & b.hi)) ^ SSC_ALL(512, B);
}

// Mask of predicate c over the 512-bit a and b; f: i signed, u unsigned.
#define A2_CE(B, f, c) \
  (a2_vk<B>(a2_c##f##B(a.lo, b.lo, c), a2_c##f##B(a.hi, b.hi, c)) ^ (a2_not<#f[0] == 'u'>(c) ? SSC_ALL(512, B) : 0))
// Defines the intrinsic _mm512_<n>_mask with value E, and its form under a mask k.
#define A2_C1(B, n, E)                                                   \
  A2 SSC_M(512, B) _mm512_##n##_mask(__m512i a, __m512i b) { return E; } \
  A2 SSC_M(512, B) _mm512_mask_##n##_mask(SSC_M(512, B) k, __m512i a, __m512i b) { return k & (E); }
// A2_C2: all comparisons of one signedness e; A2_C3: both, with test and testn.
#define A2_C2(B, e)                         \
  A2_C1(B, cmpeq_ep##e##B, A2_CE(B, e, 0))  \
  A2_C1(B, cmplt_ep##e##B, A2_CE(B, e, 1))  \
  A2_C1(B, cmple_ep##e##B, A2_CE(B, e, 2))  \
  A2_C1(B, cmpneq_ep##e##B, A2_CE(B, e, 4)) \
  A2_C1(B, cmpge_ep##e##B, A2_CE(B, e, 5))  \
  A2_C1(B, cmpgt_ep##e##B, A2_CE(B, e, 6))
#define A2_C3(B)                          \
  A2_C2(B, i)                             \
  A2_C2(B, u)                             \
  A2_C1(B, test_epi##B, a2_test<B>(a, b)) \
  A2_C1(B, testn_epi##B, a2_test<B>(a, b) ^ SSC_ALL(512, B))
A2_C3(8)
A2_C3(16)
A2_C3(32)
A2_C1(64, test_epi64, a2_test<64>(a, b))

// Bitwise function of two operands: bit 2 * b + c of the truth table f (0..15).
A2 A2Y a2_bin(A2Y b, A2Y c, int f) {
  return f == 0    ? A2_Z
         : f == 1  ? ~(b | c)
         : f == 2  ? ~b & c
         : f == 3  ? ~b
         : f == 4  ? b & ~c
         : f == 5  ? ~c
         : f == 6  ? b ^ c
         : f == 7  ? ~(b & c)
         : f == 8  ? b & c
         : f == 9  ? ~(b ^ c)
         : f == 10 ? c
         : f == 11 ? ~(b & ~c)
         : f == 12 ? b
         : f == 13 ? ~(~b & c)
         : f == 14 ? b | c
                   : ~A2_Z;
}

// Bitwise function of three operands, as vpternlog: bit 4 * x + 2 * y + z of t. Split on the operand a that A2Tab
// chose: g is the function of the other two where a is 0, h where a is 1.
A2 A2Y ssc_tern(A2Y x, A2Y y, A2Y z, int t) {
  const int p = A2T.pivot[t & 255], g = A2T.turned[t & 255] & 15, h = A2T.turned[t & 255] >> 4;
  const A2Y a = p == 0 ? x : p == 1 ? y : z, b = p == 1 ? x : y, c = p == 2 ? x : z;
  return g == h          ? a2_bin(b, c, g)
         : !g            ? a & a2_bin(b, c, h)
         : !h            ? ~a & a2_bin(b, c, g)
         : h == 15       ? a | a2_bin(b, c, g)
         : (g ^ h) == 15 ? a ^ a2_bin(b, c, g)
         : g == 15       ? ~(a & a2_bin(b, c, 15 - h))
                         : a2_bin(b, c, g) ^ (a & a2_bin(b, c, g ^ h));
}

// Masked loads and stores: no lane whose bit is clear is stored to, or read in another page. A load may read such
// lanes within the same page.
// ssc_ml<width>_<lane bits>: masked load, zero in the lanes whose bit of k is clear.
A2 __m512i ssc_ml512_32(uint64_t k, const void* p) {
  if (A2_CON(k) && (uint16_t)k == 0xffff) return ssc_mki(a2_lu(p), a2_lu((const char*)p + 32));
  return ssc_mki(_mm256_maskload_epi32((const int*)p, a2_kv<32>(k, 0)),
                 _mm256_maskload_epi32((const int*)p + 8, a2_kv<32>(k, 1)));
}

A2 __m512i ssc_ml512_64(uint64_t k, const void* p) {
  return ssc_mki(_mm256_maskload_epi64((const long long*)p, a2_kv<64>(k, 0)),
                 _mm256_maskload_epi64((const long long*)p + 4, a2_kv<64>(k, 1)));
}

// Masked load that may run over the end of a page: copies the bytes from the first set lane to the last one.
// w: bytes a lane; k must not be 0. Clear lanes in between are not zeroed here.
static __attribute__((__noinline__, __unused__)) __m512i a2_across(uint64_t k, const char* p, int w) {
  __m512i r = ssc_mki(A2_Z, A2_Z);
  const int from = __builtin_ctzll(k) * w, to = (64 - __builtin_clzll(k)) * w;
  __builtin_memcpy((char*)&r + from, p + from, to - from);
  return r;
}

// a2_get: unaligned load of the type of the second argument, whose value is not read.
A2 __m512i a2_get(const void* p, __m512i) { return ssc_mki(a2_lu(p), a2_lu((const char*)p + 32)); }

A2 A2Y a2_get(const void* p, A2Y) { return a2_lu(p); }

A2 __m128i a2_get(const void* p, __m128i) { return a2_lq(p); }

// a2_and: a & b, where b is 512 bits wide and only its low part as wide as a is used.
A2 __m512i a2_and(__m512i a, __m512i b) { return ssc_mki(a.lo & b.lo, a.hi & b.hi); }

A2 A2Y a2_and(A2Y a, __m512i b) { return a & b.lo; }

A2 __m128i a2_and(__m128i a, __m512i b) { return a & a2_dn(b.lo); }

// Masked loads of bytes and words: the whole vector is read where it lies within one page of 4096 bytes, and then
// masked; else a2_across. An empty mask reads the table A2T in place of p.
#define A2_ML(W, B)                                                                                  \
  A2 SSC_T(W, i) ssc_ml##W##_##B(uint64_t k, const void* p) {                                        \
    k &= SSC_ALL(W, B);                                                                              \
    const void* q = k ? p : &A2T;                                                                    \
    SSC_T(W, i) r;                                                                                   \
    if (A2_CON(k) && k == SSC_ALL(W, B)) return a2_get(p, r);                                        \
    if (__builtin_expect(((uintptr_t)q & 4095) <= 4096 - W / 8, 1)) r = a2_get(q, r);                \
    else {                                                                                           \
      const __m512i x = a2_across(k, (const char*)p, B / 8);                                         \
      r = a2_get(&x, r);                                                                             \
    }                                                                                                \
    return a2_and(r, ssc_mki(a2_kv<B>(k, 0), a2_kv<B>(k, 1)));                                       \
  }
SSC_W3(A2_ML, 8)
SSC_W2(A2_ML, 16)

// p if n & bit, else no; by a conditional move, without a branch.
A2 char* a2_or(size_t n, size_t bit, char* p, char* no) {
  if (A2_CON(n)) return n & bit ? p : no;
  __asm__("test %2, %3\n\tcmovz %1, %0" : "+r"(p) : "r"(no), "ri"(bit), "r"(n) : "cc");
  return p;
}

// Stores the first n < W bytes of x to p in pieces of S, 2S, ... W / 2 bytes, one for each bit of n. The piece of s
// bytes lies behind the larger ones, at offset n & (W - 2s); a piece whose bit of n is clear goes to a local sink.
template <int S, int W> A2 void a2_first(char* p, const char* x, size_t n) {
  alignas(32) char sink[32];
  auto piece = [&](auto v) A2_M {
    const size_t s = sizeof v, o = n & (W - 2 * s);
    if (s >= S && s < W) {
      __builtin_memcpy(&v, x + o, s);
      __builtin_memcpy(a2_or(n, s, p + o, sink), &v, s);
    }
  };
  piece(A2Y{});
  piece(__m128i{});
  piece(uint64_t{});
  piece(uint32_t{});
  piece(uint16_t{});
  piece(uint8_t{});
}

// a2_put: unaligned store.
A2 void a2_put(void* p, __m128i a) { _mm_storeu_si128((__m128i_u*)p, a); }

A2 void a2_put(void* p, A2Y a) { _mm256_storeu_si256((__m256i_u*)p, a); }

A2 void a2_put(void* p, __m512i a) {
  a2_put(p, a.lo);
  a2_put((char*)p + 32, a.hi);
}

// Masked stores: a full mask is one store, a mask of low bits only goes through a2_first, any other lane by lane.
#define A2_MS(W, B)                                                                                                    \
  A2 void ssc_ms##W##_##B(void* p, uint64_t k, SSC_T(W, i) a) {                                                        \
    k &= SSC_ALL(W, B);                                                                                                \
    if (k == SSC_ALL(W, B)) return a2_put(p, a);                                                                       \
    SSC_T(W, i) x = a;                                                                                                 \
    if (!(k & (k + 1))) return a2_first<B / 8, W / 8>((char*)p, (const char*)&x, __builtin_popcountll(k) * (B / 8ul)); \
    for (; k; k &= k - 1) {                                                                                            \
      const size_t j = __builtin_ctzll(k) * (B / 8ul);                                                                 \
      __builtin_memcpy((char*)p + j, (const char*)&x + j, B / 8);                                                      \
    }                                                                                                                  \
  }
A2_MS(512, 8)
A2_MS(128, 8)
A2_MS(512, 16)
A2_MS(512, 32)

// Permutes by compile-time constant indices: the 256-bit halves t0 .. t3 of the tables that the indices reach.
struct A2Four {
  A2Y t0, t1, t2, t3;

  A2_M A2Y operator[](int n) const { return n == 0 ? t0 : n == 1 ? t1 : n == 2 ? t2 : t3; }
};

// The OR of the eight dwords.
A2 uint32_t a2_or(__v8su x) {
  const uint64_t y = ((A2Y)x)[0] | ((A2Y)x)[1] | ((A2Y)x)[2] | ((A2Y)x)[3];
  return y | y >> 32;
}

// Dword j of the result = dword l[j] of a.
A2 A2Y a2_one32(A2Y a, __v8su l) { return (A2Y)__builtin_shuffle((__v8su)a, l); }

// b in the dwords whose bit of m is set, else a.
A2 A2Y a2_over32(A2Y a, A2Y b, uint32_t m) {
  return (A2Y)__builtin_shuffle((__v8su)a, (__v8su)b, A2_I32 + ((m >> A2_I32 & 1) << 3));
}

// Dword j of the result = dword l[j] of a, or of b where q[j] is all ones. ma, mb: the sets of dwords read from a and
// from b; fa, fb: the same as places within a 128-bit lane.
A2 A2Y a2_two32(A2Y a, A2Y b, __v8su l, __v8su q) {
  const __v8su bit = (__v8su{} + 1) << l;
  const uint32_t ma = a2_or(bit & ~q), mb = a2_or(bit & q), fa = (ma | ma >> 4) & 15, fb = (mb | mb >> 4) & 15;
  if (!ma || !mb) return a2_one32(ma ? a : b, l);
  // Moves across lanes and within them: bring what is read of both into one vector, then one permute. By a blend if no
  // place is read from both; by a two-source shuffle if each gives at most two places of a lane.
  if (a2_any((A2Y)((l ^ A2_I32) & 4)) && a2_any((A2Y)((l ^ A2_I32) & 3))) {
    if (!(ma & mb)) return a2_one32(a2_over32(a, b, mb), l);
    if (__builtin_popcount(fa) <= 2 && __builtin_popcount(fb) <= 2) {
      const uint32_t a0 = __builtin_ctz(fa), a1 = 31 - __builtin_clz(fa), b0 = __builtin_ctz(fb),
                     b1 = 31 - __builtin_clz(fb);
      const __v8sf s =
          __builtin_shuffle((__v8sf)a, (__v8sf)b, __v8su{a0, a1, b0 + 8, b1 + 8, a0 + 4, a1 + 4, b0 + 12, b1 + 12});
      return a2_one32((A2Y)s, (l & 4) + (q & 2) + ((__v8su)((l & 3) != ((q & b0) | (~q & a0))) & 1));
    }
  }
  return (A2Y)__builtin_shuffle((__v8su)a, (__v8su)b, l + (q & 8));
}

// Dword j of the result = dword i[j] & 7 of half i[j] >> 3. u: the set of halves that are read, f and e its first and
// last. Two halves at most: a2_two32; no place read from two halves: blends, then one permute.
A2 A2Y a2_fix32(const A2Four& t, __v8su i) {
  const __v8su q = i >> 3, l = i & 7, bit = (__v8su{} + 1) << l;
  const uint32_t u = a2_or((__v8su{} + 1) << q), f = __builtin_ctz(u), e = 31 - __builtin_clz(u);
  if (__builtin_popcount(u) <= 2) return a2_two32(t[f], t[e], l, (__v8su)(q != f));
  const uint32_t m0 = a2_or(bit & (__v8su)(q == 0)), m1 = a2_or(bit & (__v8su)(q == 1)),
                 m2 = a2_or(bit & (__v8su)(q == 2)), m3 = a2_or(bit & (__v8su)(q == 3));
  if (m0 + m1 + m2 + m3 == (m0 | m1 | m2 | m3))
    return a2_one32(a2_over32(a2_over32(t.t0, t.t1, m1), m2 ? a2_over32(t.t2, t.t3, m3) : t.t3, m2 | m3), l);
  // Else the first two halves that are read (f, g) and the others (h, e) are permuted apart and blended. A result lane
  // that is taken from the other side gets the index of its twin in the other 128-bit lane, with the lane bit flipped.
  const uint32_t g = __builtin_ctz(u & (u - 1)), h = __builtin_ctz(u & (u - 1) & ((u & (u - 1)) - 1));
  const __v8su late = (__v8su)(q > g), near = __builtin_shuffle(i, A2_I32 ^ 4) ^ 4, nq = (__v8su)(near >> 3 > g);
  const __v8su i0 = late ? (nq ? A2_I32 + 8 * f : near) : i, i1 = late ? i : nq ? near : A2_I32 + 8 * e;
  return (A2Y)__builtin_shuffle((__v8su)a2_two32(t[f], t[g], i0 & 7, (__v8su)(i0 >> 3 != f)),
                                (__v8su)a2_two32(t[h], t[e], i1 & 7, (__v8su)(i1 >> 3 != h)), A2_I32 + (late & 8));
}

// The same for bytes and words (V: vector type, E: element): the compiler lays out the shuffles, given only the halves
// that are read. Fewer than three halves: one shuffle; else t0, t1 and t2, t3 apart, then a blend.
template <class V, class E> A2 A2Y a2_lay2(const A2Four& t, V x) {
  constexpr E N = 32 / sizeof(E);
  const V i = x & (E)(N - 1), s = x / N, o = i | ((V)((s & 1) != 0) & N);
  const bool u0 = a2_any((A2Y)(s == 0)), u1 = a2_any((A2Y)(s == 1)), u2 = a2_any((A2Y)(s == 2)),
             u3 = a2_any((A2Y)(s == 3));
  const E e = u3 ? 3 : u2 ? 2 : u1;
  if (u0 + u1 + u2 + u3 < 3)
    return (A2Y)__builtin_shuffle((V)t[u0 ? 0 : u1 ? 1 : u2 ? 2 : 3], (V)t[e], i | ((V)(s == e) & N));
  return a2_fixed((A2Y)__builtin_shuffle((V)t[!u0], (V)t[u1], u0 && u1 ? o : i),
                  (A2Y)__builtin_shuffle((V)t[3 - u2], (V)t[2 + u3], u2 && u3 ? o : i), (A2Y)(s > 1));
}

// Permute by indices x known at compile time: lanes of B bits, indices masked with M, read from the four 256-bit halves
// in t.
template <int B, int M> A2 A2Y a2_fix(const A2Four& t, A2Y x) {
  return B == 8    ? a2_lay2<__v32qu, uint8_t>(t, (__v32qu)x & (uint8_t)M)
         : B == 16 ? a2_lay2<__v16hu, uint16_t>(t, (__v16hu)x & (uint16_t)M)
                   : a2_fix32(t, (__v8su)x & M);
}

// Byte lookup by indices held in a vector: i in 0..63 selects from four tables of 16 bytes (each repeated in both
// lanes). A byte shuffle gives zero where the index byte is negative, so each term is zero below the start of its
// table, and above it cancels the term before it.
A2 A2Y a2_four(A2Y a, A2Y b, A2Y c, A2Y d, A2Y i) {
  return a2_sh(a, i) ^ a2_sh(a ^ b, (A2Y)((__v32qu)i - 16)) ^
         (a2_sh(b ^ c, (A2Y)((__v32qu)i - 32)) ^ a2_sh(c ^ d, (A2Y)((__v32qu)i - 48)));
}

// Each byte of x (low six bits) selects one of the 64 bytes of t.
A2 A2Y a2_p64(A2Y x, __m512i t) {
  return a2_four(a2_l(t.lo), a2_h(t.lo), a2_l(t.hi), a2_h(t.hi), x & _mm256_set1_epi8(63));
}

// Each dword of x (low four bits) selects one of the 16 dwords of t; bit 3, shifted into the sign, picks the half.
A2 A2Y a2_p16(A2Y x, __m512i t) {
  return a2_by(_mm256_permutevar8x32_epi32(t.lo, x), _mm256_permutevar8x32_epi32(t.hi, x), _mm256_slli_epi32(x, 28));
}

// The 16 words of a 256-bit vector as two byte tables: l holds their low bytes, h their high bytes, each table repeated
// in both lanes, so that words can be looked up with byte shuffles.
struct A2Split {
  A2Y l, h;
};

A2 A2Split a2_split(A2Y t) {
  t = a2_sh(t, (A2Y)((A2_I8 & 7) * 2 + (A2_I8 >> 3 & 1)));
  return {_mm256_permute4x64_epi64(t, 0x88), _mm256_permute4x64_epi64(t, 0xDD)};
}

// Interleaves low and high bytes back into words; undoes the lane order in which packus laid the indices.
A2 __m512i a2_words(A2Y l, A2Y h) { return ssc_mki(_mm256_unpacklo_epi8(l, h), _mm256_unpackhi_epi8(l, h)); }

// a2_var8/16/32(x, t): permutexvar by indices that are not compile-time constants, one table of 512 bits.
A2 __m512i a2_var8(__m512i x, __m512i t) { return ssc_mki(a2_p64(x.lo, t), a2_p64(x.hi, t)); }

// Words: the indices of both halves are packed to bytes, low and high bytes are looked up apart as in a2_four.
A2 __m512i a2_var16(__m512i x, __m512i t) {
  const A2Y m = _mm256_set1_epi16(31), i = _mm256_packus_epi16(x.lo & m, x.hi & m), j = (A2Y)((__v32qu)i - 16);
  const A2Split a = a2_split(t.lo), b = a2_split(t.lo ^ t.hi);
  return a2_words(a2_sh(a.l, i) ^ a2_sh(b.l, j), a2_sh(a.h, i) ^ a2_sh(b.h, j));
}

A2 __m512i a2_var32(__m512i x, __m512i t) { return ssc_mki(a2_p16(x.lo, t), a2_p16(x.hi, t)); }

// a2_var8/16/32(a, x, b): permutex2var by variable indices. Here bit 6 of an index, doubled into the sign, picks b.
A2 __m512i a2_var8(__m512i a, __m512i x, __m512i b) {
  return ssc_mki(_mm256_blendv_epi8(a2_p64(x.lo, a), a2_p64(x.lo, b), _mm256_add_epi8(x.lo, x.lo)),
                 _mm256_blendv_epi8(a2_p64(x.hi, a), a2_p64(x.hi, b), _mm256_add_epi8(x.hi, x.hi)));
}

A2 __m512i a2_var16(__m512i a, __m512i x, __m512i b) {
  const A2Y m = _mm256_set1_epi16(63), i = _mm256_packus_epi16(x.lo & m, x.hi & m), j = (A2Y)((__v32qu)i - 16),
            k = (A2Y)((__v32qu)i - 32), n = (A2Y)((__v32qu)i - 48);
  const A2Split p = a2_split(a.lo), q = a2_split(a.lo ^ a.hi), r = a2_split(a.hi ^ b.lo), s = a2_split(b.lo ^ b.hi);
  return a2_words(a2_sh(p.l, i) ^ a2_sh(q.l, j) ^ (a2_sh(r.l, k) ^ a2_sh(s.l, n)),
                  a2_sh(p.h, i) ^ a2_sh(q.h, j) ^ (a2_sh(r.h, k) ^ a2_sh(s.h, n)));
}

// Each dword of x (low five bits) selects one of the 32 dwords of a and b; bit 4 picks b.
A2 A2Y a2_p32(__m512i a, A2Y x, __m512i b) { return a2_by(a2_p16(x, a), a2_p16(x, b), _mm256_slli_epi32(x, 27)); }

A2 __m512i a2_var32(__m512i a, __m512i x, __m512i b) { return ssc_mki(a2_p32(a, x.lo, b), a2_p32(a, x.hi, b)); }

// Defines _mm512_permutexvar_epiB and _mm512_permutex2var_epiB: indices known at compile time go through a2_fix, all
// others through a2_var.
#define A2_P(B)                                                                           \
  A2 __m512i _mm512_permutexvar_epi##B(__m512i x, __m512i a) {                            \
    if (A2_CON2(x)) {                                                                     \
      const A2Four t{a.lo, a.hi, a.lo, a.hi};                                             \
      return ssc_mki(a2_fix<B, 512 / B - 1>(t, x.lo), a2_fix<B, 512 / B - 1>(t, x.hi));   \
    }                                                                                     \
    return a2_var##B(x, a);                                                               \
  }                                                                                       \
  A2 __m512i _mm512_permutex2var_epi##B(__m512i a, __m512i x, __m512i b) {                \
    if (A2_CON2(x)) {                                                                     \
      const A2Four t{a.lo, a.hi, b.lo, b.hi};                                             \
      return ssc_mki(a2_fix<B, 1024 / B - 1>(t, x.lo), a2_fix<B, 1024 / B - 1>(t, x.hi)); \
    }                                                                                     \
    return a2_var##B(a, x, b);                                                            \
  }
A2_P(8)
A2_P(16)
A2_P(32)

// A zero vector whose value is hidden from the compiler by an empty asm, so that a blend with it stays one blend.
A2 A2Y a2_none(A2Y z) {
  __asm__("" : "+x"(z));
  return z;
}

// Compress of dwords: the lanes of a whose bit in k is set are closed up, the lanes behind them come from s. A2T.pack
// lists the places of the set bits, then 255, which sign-extends to a negative index and so selects s. The places of
// the upper half are read rotated by the count of the lower half (pack holds them twice), so one permute of a.hi serves
// both the end of the lower result and the start of the upper one.
A2 __m512i a2_cp(uint32_t k, __m512i a, __m512i s) {
  const A2Y i = a2_sx(A2T.pack[k & 255]), j = a2_sx(A2T.pack[k >> 8 & 255] + __builtin_popcountll(~k & 255)),
            p = _mm256_permutevar8x32_epi32(a.lo, i), q = _mm256_permutevar8x32_epi32(a.hi, j);
  return ssc_mki(a2_by(p, a2_by(q, s.lo, j), i), a2_by(q, s.hi, i | j));
}

// Expand of dwords: the lane of each set bit of k takes the next lane of a, the other lanes come from s. A2T.rank gives
// the rank of each set bit among the set bits, 255 (negative after sign extension) for a clear bit.
A2 A2Y a2_ex(uint32_t k, A2Y a, A2Y s) {
  const A2Y i = a2_sx(A2T.rank[k & 255]);
  return a2_by(_mm256_permutevar8x32_epi32(a, i), s, i);
}

// 512 bits: the ranks of the upper half go on from the count of set bits in the lower half.
A2 __m512i a2_ex(uint32_t k, __m512i a, __m512i s) {
  const A2Y j = a2_sx(A2T.rank[k >> 8 & 255]);
  return ssc_mki(
      a2_ex(k, a.lo, s.lo),
      a2_by(a2_p16(_mm256_add_epi32(j, _mm256_set1_epi32(A2T.count[__builtin_popcountll(k & 255)])), a), s.hi, j));
}

// Defines the mask_ and maskz_ forms of w (compress or expand) for lanes of 32 or 64 bits. For 64 bits every mask bit
// is doubled and the lanes are moved as pairs of dwords.
#define A2_CX(K, B, n, w, f)                                                                       \
  A2 SSC_T(512, K) _mm512_mask_##w##_##n(SSC_T(512, K) s, SSC_M(512, B) k, SSC_T(512, K) a) {      \
    const uint32_t m = k;                                                                          \
    return ssc_o512##K(f(B == 32 ? m : _pdep_u32(m, 0x5555) * 3, ssc_i512##K(a), ssc_i512##K(s))); \
  }                                                                                                \
  A2 SSC_T(512, K) _mm512_maskz_##w##_##n(SSC_M(512, B) k, SSC_T(512, K) a) {                      \
    return _mm512_mask_##w##_##n(ssc_o512##K(ssc_mki(a2_none(A2_Z), a2_none(A2_Z))), k, a);        \
  }
A2_CX(i, 32, epi32, compress, a2_cp)
A2_CX(i, 32, epi32, expand, a2_ex)
A2_CX(i, 64, epi64, compress, a2_cp)
A2_CX(s, 32, ps, compress, a2_cp)
A2_CX(s, 32, ps, expand, a2_ex)

// Compress of words or bytes, first step: the kept elements are closed up within each 128-bit lane, zeros behind.
// Bytes: each half of a lane is closed up by A2T.pack, then A2T.join closes the two halves by the count of the lower.
template <int B> A2 A2Y a2_lanes(uint32_t k, A2Y a) {
  if (B == 16) return a2_sh(a, a2_two(A2T.word[k & 255], A2T.word[k >> 8 & 255]));
  auto q = [&](int n) A2_M { return a2_qq(A2T.pack[k >> 8 * n & 255], A2T.pack[k >> 8 * n + 8 & 255]); };
  return a2_sh(
      a2_sh(a, _mm256_set_m128i(q(2), q(0)) | _mm256_setr_epi64x(0, 0x0808080808080808, 0, 0x0808080808080808)),
      a2_two(A2T.join[__builtin_popcountll(k & 255)], A2T.join[__builtin_popcountll(k & 255 << 16)]));
}

// Points into A2T.slide at the shuffle indices that place a lane just behind the bytes kept of the first n lanes.
template <int B> A2 const uint8_t* a2_upto(uint64_t k, int n) {
  return A2T.slide + 48 - 16 * n + __builtin_popcountll(~k & ((1ull << n * 128 / B) - 1)) * (B / 8ul);
}

// Places x, one lane repeated in both, by the indices at o; h selects the 256-bit half of the result.
A2 A2Y a2_lay(A2Y x, const uint8_t* o, int h) { return a2_sh(x, a2_lu(o + 32 * h)); }

// a2_cz: compress of lanes of B = 8 or 16 bits with zeros behind: closed up in each lane (a2_lanes), then the lanes are
// laid one behind the other and joined by OR.
template <int B> A2 A2Y a2_cz(uint64_t k, A2Y a) {
  const A2Y p = a2_lanes<B>(k, a);
  return _mm256_zextsi128_si256(a2_dn(p)) | a2_lay(_mm256_permute2x128_si256(p, p, 0x11), a2_upto<B>(k, 1), 0);
}

template <int B> A2 __m512i a2_cz(uint64_t k, __m512i a) {
  const A2Y q = a2_lanes<B>(k >> 256 / B, a.hi), c = _mm256_permute2x128_si256(q, q, 0),
            d = _mm256_permute2x128_si256(q, q, 0x11);
  const uint8_t *o = a2_upto<B>(k, 2), *e = a2_upto<B>(k, 3);
  return ssc_mki(a2_cz<B>(k, a.lo) | (a2_lay(c, o, 0) | a2_lay(d, e, 0)), a2_lay(c, o, 1) | a2_lay(d, e, 1));
}

// a2_rest: r, which is zero from byte n on, filled from there with the bytes of s (mask from A2T.from).
A2 A2Y a2_rest(A2Y r, A2Y s, size_t n) { return r | (s & a2_lu(A2T.from + 64 - n)); }

A2 __m512i a2_rest(__m512i r, __m512i s, size_t n) {
  return ssc_mki(a2_rest(r.lo, s.lo, n), r.hi | (s.hi & a2_lu(A2T.from + 96 - n)));
}

// Defines maskz_compress and mask_compress for bytes and words.
#define A2_CB(W, B)                                                                                       \
  A2 SSC_T(W, i) SSC_N(W, maskz_compress_epi##B)(SSC_M(W, B) k, SSC_T(W, i) a) { return a2_cz<B>(k, a); } \
  A2 SSC_T(W, i) SSC_N(W, mask_compress_epi##B)(SSC_T(W, i) s, SSC_M(W, B) k, SSC_T(W, i) a) {            \
    return a2_rest(a2_cz<B>(k, a), s, __builtin_popcountll(k) * (B / 8));                                 \
  }
A2_CB(512, 8)
SSC_W2(A2_CB, 16)

// Expand of 16 bytes from packed bytes in memory at b, zeros where the bit of k is clear. The upper eight bytes read
// from where the lower eight left off.
A2 __m128i a2_out8(uint32_t k, const char* b) {
  return _mm_shuffle_epi8(a2_qq(b, b + __builtin_popcountll(k & 255)),
                          a2_qq(A2T.rank[k & 255], A2T.rank[k >> 8 & 255]) | _mm_set_epi64x(0x0808080808080808, 0));
}

// The same for 32 bytes.
A2 A2Y a2_out(uint32_t k, const char* b) {
  return _mm256_set_m128i(a2_out8(k >> 16, b + __builtin_popcountll(k & 65535)), a2_out8(k, b));
}

// Expand of bytes with zeros in the lanes whose bit is clear. A mask known at compile time becomes a constant index
// vector for a byte permute; otherwise a is read back from memory by a2_out.
A2 __m512i a2_ez(uint64_t k, __m512i a) {
  if (A2_CON(k)) {
    auto q = [&](int j) A2_M {
      return (long long)((a2_q(A2T.rank[k >> j & 255]) & a2_q(A2T.on[k >> j & 255])) +
                         0x0101010101010101ull * __builtin_popcountll(k & ((1ull << j) - 1)));
    };
    return ssc_bz512_8(
        k, _mm512_permutexvar_epi8(ssc_mki(A2Y{q(0), q(8), q(16), q(24)}, A2Y{q(32), q(40), q(48), q(56)}), a));
  }
  return ssc_mki(a2_out(k, (const char*)&a), a2_out(k >> 32, (const char*)&a + __builtin_popcountll((uint32_t)k)));
}

// Blend of 128 bits by a mask: b where the bit of k is set, else a.
A2 __m128i ssc_bl128_8(uint64_t k, __m128i a, __m128i b) {
  return a2_dn(a2_bl<8>(k, 0, _mm256_castsi128_si256(a), _mm256_castsi128_si256(b)));
}

A2 __m512i _mm512_maskz_expand_epi8(__mmask64 k, __m512i a) { return a2_ez(k, a); }

A2 __m512i _mm512_mask_expand_epi8(__m512i s, __mmask64 k, __m512i a) { return ssc_bl512_8(k, s, a2_ez(k, a)); }

// Leading zeros of each dword. A binary search (shifts by 16, 8, 4) moves the leading bit into the low four bits while
// n counts down from 28; the saturating differences 2 - a and 2 - (a >> 2) count the zeros among those four.
A2 A2Y _mm256_lzcnt_epi32(A2Y a) {
  A2Y n = _mm256_set1_epi32(28),
      s = _mm256_slli_epi32(_mm256_min_epu32(_mm256_srli_epi32(a, 16), _mm256_set1_epi32(1)), 4);
  auto down = [&]() A2_M {
    a = _mm256_srlv_epi32(a, s);
    n = _mm256_sub_epi32(n, s);
  };
  down();
  s = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(255)) & _mm256_set1_epi32(8);
  down();
  s = _mm256_cmpgt_epi32(a, _mm256_set1_epi32(15)) & _mm256_set1_epi32(4);
  down();
  s = _mm256_set1_epi32(2);
  return _mm256_add_epi32(_mm256_add_epi32(n, _mm256_subs_epu16(s, a)), _mm256_subs_epu16(s, _mm256_srli_epi32(a, 2)));
}

// For each dword the bit mask of the earlier lanes that hold the same value. The 16-bit average with all ones or with
// zero shifts the collected bits down by one and sets the top bit or not; at the end each lane keeps only the bits
// below its own number.
A2 __m512i _mm512_conflict_epi32(__m512i a) {
  union {
    __m512i v;
    int d[16];
  } x = {a};

  __asm__("" : "+m"(x));  // keeps x in memory; the lanes are read from there
  A2Y p = A2_Z, q = A2_Z;
#pragma GCC unroll 15
  for (int t = 0; t < 15; t++) {
    const A2Y y = _mm256_set1_epi32(x.d[t]);
    if (t < 7) p = _mm256_avg_epu16(p, _mm256_cmpeq_epi32(a.lo, y));
    q = _mm256_avg_epu16(q, _mm256_cmpeq_epi32(a.hi, y));
  }
  return ssc_mki(_mm256_srli_epi32(p, 25) & (A2Y)(((__v8su{} + 1) << A2_I32) - 1),
                 _mm256_srli_epi32(q, 17) & (A2Y)(((__v8su{} + 256) << A2_I32) - 1));
}

// s plus the two products of words in each dword, with signed saturation. madd gives INT32_MIN only where the sum of
// the products overflowed, so there it counts as positive. Where a and b are known to be equal the sum is never
// negative, and only overflow upwards is tested.
A2 A2Y a2_dps(A2Y s, A2Y a, A2Y b) {
  const A2Y p = _mm256_madd_epi16(a, b), r = _mm256_add_epi32(s, p), most = _mm256_set1_epi32(INT32_MAX), same = a ^ b;
  if (A2_CON(same) && !a2_any(same)) return a2_by(r, most, r & ~s);
  return a2_by(r, _mm256_srai_epi32(s, 31) ^ most, (s ^ r) & ~(s ^ (p & ~_mm256_cmpeq_epi32(p, ~most))));
}

A2 __m512i _mm512_dpwssds_epi32(__m512i s, __m512i a, __m512i b) {
  return ssc_mki(a2_dps(s.lo, a.lo, b.lo), a2_dps(s.hi, a.hi, b.hi));
}

// Calls f with the scale c (1, 2, 4 or 8) as an immediate. The gathers of 512 bits below are two gathers of 256.
#define A2_SC(f, ...) \
  (c == 4 ? f(__VA_ARGS__, 4) : c == 1 ? f(__VA_ARGS__, 1) : c == 2 ? f(__VA_ARGS__, 2) : f(__VA_ARGS__, 8))

A2 __m512i _mm512_i32gather_epi32(__m512i x, const void* p, int c) {
  return ssc_mki(A2_SC(_mm256_i32gather_epi32, (const int*)p, x.lo),
                 A2_SC(_mm256_i32gather_epi32, (const int*)p, x.hi));
}

A2 __m512 _mm512_i32gather_ps(__m512i x, const void* p, int c) { return ssc_o512s(_mm512_i32gather_epi32(x, p, c)); }

A2 __m512i _mm512_mask_i32gather_epi32(__m512i s, __mmask16 k, __m512i x, const void* p, int c) {
  return ssc_mki(A2_SC(_mm256_mask_i32gather_epi32, s.lo, (const int*)p, x.lo, a2_kv<32>(k, 0)),
                 A2_SC(_mm256_mask_i32gather_epi32, s.hi, (const int*)p, x.hi, a2_kv<32>(k, 1)));
}

A2 __m512 _mm512_mask_i32gather_ps(__m512 s, __mmask16 k, __m512i x, const void* p, int c) {
  return ssc_o512s(_mm512_mask_i32gather_epi32(ssc_i512s(s), k, x, p, c));
}

// Scatter, one store for each set bit of k: dword j of a goes to p + c * (index j of x).
A2 void a2_scatter(void* p, uint32_t k, __m512i x, __m512i a, int c) {
  for (; k; k &= k - 1) {
    const size_t j = __builtin_ctz(k);
    int i;
    __builtin_memcpy(&i, (const int*)&x + j, 4);
    __builtin_memcpy((char*)p + (long)i * c, (const int*)&a + j, 4);
  }
}

A2 void _mm512_mask_i32scatter_epi32(void* p, __mmask16 k, __m512i x, __m512i a, int c) { a2_scatter(p, k, x, a, c); }

A2 void _mm512_mask_i32scatter_ps(void* p, __mmask16 k, __m512i x, __m512 a, int c) {
  a2_scatter(p, k, x, ssc_i512s(a), c);
}

// Widening conversions from 256 to 512 bits, one half at a time.
#define A2_W(e, a, b)                                                                         \
  A2 __m512i _mm512_cvt##e##a##_epi##b(A2Y x) {                                               \
    return ssc_mki(_mm256_cvt##e##a##_epi##b(a2_dn(x)), _mm256_cvt##e##a##_epi##b(a2_up(x))); \
  }
A2_W(epi, 8, 16)
A2_W(epu, 8, 16)
A2_W(epu, 16, 32)

// The low bytes of 16 dwords. Each of the four lanes lays its four bytes at their place in the result and zeros
// elsewhere; the parts are joined by OR.
A2 __m128i _mm512_cvtepi32_epi8(__m512i a) {
  const __v32qu w = (A2_I8 >> 2 & 3) - (A2_I8 >> 4), c = (A2_I8 & 3) * 4;
  const A2Y x = a2_sh(a.lo, (A2Y)(c | (__v32qu)(w != 0))) | a2_sh(a.hi, (A2Y)(c | (__v32qu)(w != 2)));
  return a2_dn(x) | a2_up(x);
}

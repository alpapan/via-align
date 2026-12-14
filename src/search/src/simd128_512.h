// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// simd128_512.h: AVX-512 calls of simd_compat*.h written directly on the four 128-bit quarters of a vector (SSE2
// level), for the cases where the route over the AVX2 layer would be long. They come before the templates of the same
// names.
// A 512-bit vector is lo.lo, lo.hi, hi.lo, hi.hi from the lowest lanes up; a mask holds one bit a lane, bit 0 = lane 0.
// Functions that walk the lanes one by one are kept out of line (S128N). Lane orders, masks and number formats follow
// Intel's manual.

#pragma GCC system_header
// The four quarters of the 512-bit vector a as an argument list, lowest first.
#define S5_Q(a) a.lo.lo, a.lo.hi, a.hi.lo, a.hi.hi

// True where S2_CON holds for all four quarters of a, that is, the whole vector is a fixed value.
#define S5_CON(a) (S2_CON(a.lo.lo) && S2_CON(a.lo.hi) && S2_CON(a.hi.lo) && S2_CON(a.hi.hi))

// s5_mk: a 512-bit vector from its four quarters, lowest first.
S128 __m512i s5_mk(S2_I a, S2_I b, S2_I c, S2_I d) { return ssc_mki(s128_mki(a, b), s128_mki(c, d)); }

S128 __m512i s5_mk(const S2_I* r) { return s5_mk(r[0], r[1], r[2], r[3]); }

S128 __m512 s5_mk(__m128 a, __m128 b, __m128 c, __m128 d) { return ssc_mks(s128_mks(a, b), s128_mks(c, d)); }

// Mask to vector: quarter n (0 to 3) of mask k for lanes of B bits. A lane is all ones where its bit is set, else zero.
// The bits of the quarter are copied to every lane, then each lane tests its own bit.
template <int B> S128 S2_I s5_kv(uint64_t k, int n) {
  if (B == 8) {
    sv_u8 v = (sv_u8)sv_u64{k, 0};
    v = __builtin_shuffle(v, sv_u8{0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7});
    const sv_u32 w = (sv_u32)(n & 2 ? __builtin_shuffle((sv_u16)v, sv_u16{4, 4, 5, 5, 6, 6, 7, 7})
                                    : __builtin_shuffle((sv_u16)v, sv_u16{0, 0, 1, 1, 2, 2, 3, 3}));
    const sv_u8 b = (sv_u8)(sv_u64{1, 1} * 0x8040201008040201ull);
    return (
        S2_I)(((sv_u8)(n & 1 ? __builtin_shuffle(w, sv_u32{2, 2, 3, 3}) : __builtin_shuffle(w, sv_u32{0, 0, 1, 1})) &
               b) == b);
  }
  if (B == 16) {
    const sv_u32 w = (sv_u32)__builtin_shuffle((sv_u16)sv_u32{(uint32_t)k, 0, 0, 0}, sv_u16{0, 0, 1, 1, 2, 2, 3, 3});
    const sv_u16 b = sv_u16{1, 2, 4, 8, 16, 32, 64, 128} << 8 * (n & 1);
    return (
        S2_I)(((sv_u16)(n & 2 ? __builtin_shuffle(w, sv_u32{1, 1, 1, 1}) : __builtin_shuffle(w, sv_u32{0, 0, 0, 0})) &
               b) == b);
  }
  const sv_u32 b = B == 32 ? sv_u32{1, 2, 4, 8} << 4 * n : sv_u32{1, 1, 2, 2} << 2 * n;
  return (S2_I)(((sv_u32{} + (uint32_t)k) & b) == b);
}

// Vector to mask: one bit a lane of B bits, taken from the sign bits of two quarters (a holds the lower lanes).
// Saturating packs keep the signs while they narrow the lanes to bytes.
template <int B> S128 uint32_t s5_vk(S2_I a, S2_I b) {
  return B == 8    ? _mm_movemask_epi8(a) | (uint32_t)_mm_movemask_epi8(b) << 16
         : B == 16 ? _mm_movemask_epi8(_mm_packs_epi16(a, b))
         : B == 32 ? _mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(a, b), S2_Z))
                   : _mm_movemask_ps((__m128)s2_shuf(a, b, 0xDD));
}

// The same over four quarters.
template <int B> S128 uint64_t s5_vk(S2_I a, S2_I b, S2_I c, S2_I d) {
  return B == 32 ? _mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(a, b), _mm_packs_epi32(c, d)))
                 : s5_vk<B>(a, b) | (uint64_t)s5_vk<B>(c, d) << 256 / B;
}

// The helpers of simd_compat*.h for lanes of B bits: kv mask to vector, vk and vk512 vector to mask, bl blend (b where
// the bit of k is set, else a), bz (a where the bit is set, else zero), at 128, 256 and 512 bits.
#define S5_K(B)                                                                                       \
  S128 __m256i ssc_kv##B(uint32_t k) { return s128_mki(s5_kv<B>(k, 0), s5_kv<B>(k, 1)); }             \
  S128 uint32_t ssc_vk##B(__m256i v) { return s5_vk<B>(v.lo, v.hi); }                                 \
  S128 uint64_t ssc_vk512_##B(__m256i a, __m256i b) { return s5_vk<B>(a.lo, a.hi, b.lo, b.hi); }      \
  S128 S2_I ssc_bl128_##B(uint64_t k, S2_I a, S2_I b) { return s2_sel(s5_kv<B>(k, 0), a, b); }        \
  S128 S2_I ssc_bz128_##B(uint64_t k, S2_I a) { return a & s5_kv<B>(k, 0); }                          \
  S128 __m256i ssc_bl256_##B(uint64_t k, __m256i a, __m256i b) {                                      \
    return s128_mki(s2_sel(s5_kv<B>(k, 0), a.lo, b.lo), s2_sel(s5_kv<B>(k, 1), a.hi, b.hi));          \
  }                                                                                                   \
  S128 __m256i ssc_bz256_##B(uint64_t k, __m256i a) { return a & ssc_kv##B(k); }                      \
  S128 __m512i ssc_bl512_##B(uint64_t k, __m512i a, __m512i b) {                                      \
    return s5_mk(s2_sel(s5_kv<B>(k, 0), a.lo.lo, b.lo.lo), s2_sel(s5_kv<B>(k, 1), a.lo.hi, b.lo.hi),  \
                 s2_sel(s5_kv<B>(k, 2), a.hi.lo, b.hi.lo), s2_sel(s5_kv<B>(k, 3), a.hi.hi, b.hi.hi)); \
  }                                                                                                   \
  S128 __m512i ssc_bz512_##B(uint64_t k, __m512i a) {                                                 \
    return s5_mk(a.lo.lo & s5_kv<B>(k, 0), a.lo.hi & s5_kv<B>(k, 1), a.hi.lo & s5_kv<B>(k, 2),        \
                 a.hi.hi & s5_kv<B>(k, 3));                                                           \
  }
S5_K(8)
S5_K(16)
S5_K(32)
S5_K(64)

// Comparison code c as in the intrinsics: c & 3 = equal, less, less or equal, never; the bit of value 4 negates. s5_ci,
// s5_cu and s5_ct give the lanes of the case asked for or of its opposite; s5_not says whether the mask made from them
// must be inverted. U: unsigned.
template <int B, bool U> S128 bool s5_not(int c) { return !(c & 4) == (U && B < 32 ? (c & 3) == 1 : (c & 3) == 2); }

// One quarter compared in lanes of B bits: s5_ci signed, s5_cu unsigned (8 and 16 bits by a saturating difference that
// is zero, wider lanes by flipping the sign bit sg), s5_ct lanes where a & b is zero.
#define S5_C(B, sg)                                                                                        \
  S128 S2_I s5_ci##B(S2_I a, S2_I b, int c) {                                                              \
    return (c & 3) == 0   ? _mm_cmpeq_epi##B(a, b)                                                         \
           : (c & 3) == 1 ? _mm_cmpgt_epi##B(b, a)                                                         \
           : (c & 3) == 2 ? _mm_cmpgt_epi##B(a, b)                                                         \
                          : S2_Z;                                                                          \
  }                                                                                                        \
  S128 S2_I s5_cu##B(S2_I a, S2_I b, int c) {                                                              \
    if ((c & 3) == 0 || (c & 3) == 3) return s5_ci##B(a, b, c);                                            \
    if (B == 8) return _mm_cmpeq_epi8((c & 3) == 1 ? _mm_subs_epu8(b, a) : _mm_subs_epu8(a, b), S2_Z);     \
    if (B == 16) return _mm_cmpeq_epi16((c & 3) == 1 ? _mm_subs_epu16(b, a) : _mm_subs_epu16(a, b), S2_Z); \
    return s5_ci##B(a ^ sg, b ^ sg, c);                                                                    \
  }                                                                                                        \
  S128 S2_I s5_ct##B(S2_I a, S2_I b, int) { return _mm_cmpeq_epi##B(a & b, S2_Z); }
S5_C(8, S2_Z)
S5_C(16, S2_Z)
S5_C(32, _mm_set1_epi32(INT32_MIN))
S5_C(64, _mm_set1_epi64x(INT64_MIN))

// The mask of comparison f (i, u or t) with code c over the 512-bit a and b in scope, inverted where s5_not says so.
#define S5_CE(B, f, c)                                                                                         \
  (s5_vk<B>(s5_c##f##B(a.lo.lo, b.lo.lo, c), s5_c##f##B(a.lo.hi, b.lo.hi, c), s5_c##f##B(a.hi.lo, b.hi.lo, c), \
            s5_c##f##B(a.hi.hi, b.hi.hi, c)) ^                                                                 \
   (s5_not<B, #f[0] == 'u'>(c) ? SSC_ALL(512, B) : 0))
// Defines the intrinsic _mm512_<n>_mask and its form under a mask k.
#define S5_C1(B, n, f, c)                                                               \
  S128 SSC_M(512, B) _mm512_##n##_mask(__m512i a, __m512i b) { return S5_CE(B, f, c); } \
  S128 SSC_M(512, B) _mm512_mask_##n##_mask(SSC_M(512, B) k, __m512i a, __m512i b) { return k & S5_CE(B, f, c); }
// S5_C2: the comparisons of one signedness e; S5_C3: both, with test (a & b not zero) and testn (a & b zero).
#define S5_C2(B, e)               \
  S5_C1(B, cmpeq_ep##e##B, e, 0)  \
  S5_C1(B, cmplt_ep##e##B, e, 1)  \
  S5_C1(B, cmple_ep##e##B, e, 2)  \
  S5_C1(B, cmpneq_ep##e##B, e, 4) \
  S5_C1(B, cmpge_ep##e##B, e, 5)  \
  S5_C1(B, cmpgt_ep##e##B, e, 6)
#define S5_C3(B)              \
  S5_C2(B, i)                 \
  S5_C2(B, u)                 \
  S5_C1(B, test_epi##B, t, 4) \
  S5_C1(B, testn_epi##B, t, 0)
S5_C3(8)
S5_C3(16)
S5_C3(32)
S5_C1(64, test_epi64, t, 4)

S128 __mmask16 _mm512_cmp_ps_mask(__m512 a, __m512 b, const int c) {
  return s5_vk<32>((S2_I)_mm_cmp_ps(a.lo.lo, b.lo.lo, c), (S2_I)_mm_cmp_ps(a.lo.hi, b.lo.hi, c),
                   (S2_I)_mm_cmp_ps(a.hi.lo, b.hi.lo, c), (S2_I)_mm_cmp_ps(a.hi.hi, b.hi.hi, c));
}

S128 __mmask16 _mm512_mask_cmp_ps_mask(__mmask16 k, __m512 a, __m512 b, const int c) {
  return k & _mm512_cmp_ps_mask(a, b, c);
}

// Fused multiply-add on four quarters. M: 0 a*b + c, 1 a*b - c, 2 -(a*b) + c. d collects flags from s2_fma; if any is
// set, which is expected to be rare, all four quarters are computed again by S2_LONG.
#define S5_FM(n, M)                                                                            \
  S128 __m512 _mm512_##n##_ps(__m512 a, __m512 b, __m512 c) {                                  \
    S2_I d = S2_Z;                                                                             \
    __m512 r;                                                                                  \
    r.lo.lo = s2_fma<M>(a.lo.lo, b.lo.lo, c.lo.lo, d);                                         \
    r.lo.hi = s2_fma<M>(a.lo.hi, b.lo.hi, c.lo.hi, d);                                         \
    r.hi.lo = s2_fma<M>(a.hi.lo, b.hi.lo, c.hi.lo, d);                                         \
    r.hi.hi = s2_fma<M>(a.hi.hi, b.hi.hi, c.hi.hi, d);                                         \
    if (__builtin_expect(_mm_movemask_epi8(d), 0))                                             \
      r = s5_mk(S2_LONG(M, a.lo.lo, b.lo.lo, c.lo.lo), S2_LONG(M, a.lo.hi, b.lo.hi, c.lo.hi),  \
                S2_LONG(M, a.hi.lo, b.hi.lo, c.hi.lo), S2_LONG(M, a.hi.hi, b.hi.hi, c.hi.hi)); \
    return r;                                                                                  \
  }
S5_FM(fmadd, 0)
S5_FM(fmsub, 1)
S5_FM(fnmadd, 2)

// One quarter of a permute with variable indices: lanes of B bits read from the table t, which lies in memory, at the
// indices x. M is the last index of the table; indices are masked with it.
template <int B, int M> S128 S2_I s5_look(const S2_I* t, S2_I x) {
  return B == 8 ? s2_sixteen(t, x, M) : B == 16 ? s2_eight(t, x, M) : s2_four(t, x, M);
}

// s5_look for four quarters of indices, out of line; the results go to r[0..3].
template <int B, int M> S128N void s5_looked(S2_I* r, const S2_I* t, S2_I a, S2_I b, S2_I c, S2_I d) {
  r[0] = s5_look<B, M>(t, a);
  r[1] = s5_look<B, M>(t, b);
  r[2] = s5_look<B, M>(t, c);
  r[3] = s5_look<B, M>(t, d);
}

// The same for two quarters.
template <int B, int M> S128N void s5_looked(S2_I* r, const S2_I* t, S2_I a, S2_I b) {
  r[0] = s5_look<B, M>(t, a);
  r[1] = s5_look<B, M>(t, b);
}

// One quarter of a permute of dwords with fixed indices i (i >> 2: quarter of t, i & 3: lane), in one to three
// shuffles: one where each half of the result comes from one quarter or two quarters are interleaved, else three.
S128 S2_I s5_fix32(const S2_I* t, sv_u32 i) {
  const sv_u32 q = i >> 2, l = i & 3;
  auto two = [&](int a, int b, sv_u32 m) S128_M { return __builtin_shuffle((sv_f32)t[q[a]], (sv_f32)t[q[b]], m); };
  if (q[0] == q[1] && q[2] == q[3])
    return q[0] == q[2] ? (S2_I)__builtin_shuffle((sv_u32)t[q[0]], l) : (S2_I)two(0, 2, l + sv_u32{0, 0, 4, 4});
  if (q[0] == q[2] && q[1] == q[3] && l[0] == l[1] && !(l[0] & 1) && l[2] == l[0] + 1 && l[3] == l[2])
    return (S2_I)two(0, 1, l + sv_u32{0, 4, 0, 4});
  return (S2_I)__builtin_shuffle(two(0, 1, sv_u32{l[0], l[0], l[1] + 4, l[1] + 4}),
                                 two(2, 3, sv_u32{l[2], l[2], l[3] + 4, l[3] + 4}), sv_u32{0, 2, 4, 6});
}

// The same for words. Patterns tried in turn: pairs of words that make whole dwords, every second word, two quarters
// interleaved, a run of consecutive words, a reordering within the 64-bit halves of one quarter; else the lookup in
// memory. m: the last index of the table.
S128 S2_I s5_fix16(const S2_I* t, sv_u16 i, int m) {
  const sv_u16 n = {0, 1, 2, 3, 4, 5, 6, 7}, q = i >> 3;
  const sv_u32 w = (sv_u32)i;
  const int q0 = q[0], q1 = q[1], q7 = q[7], l0 = i[0] & 7, l1 = i[1] & 7;
  if (s2_none((S2_I)((w & 1) | (w >> 16 ^ (w & 0xffff) + 1)))) return s5_fix32(t, w >> 17);
  if (l0 < 2 && s2_none((S2_I)(i ^ n + n + i[0]))) return l0 ? s128_odd16(t[q0], t[q7]) : s128_even16(t[q0], t[q7]);
  if (!(l0 & 3) && !(l1 & 3) && s2_none((S2_I)(w ^ sv_u32{0, 1, 2, 3} * 0x10001 + w[0])))
    return l0 && l1 ? _mm_unpackhi_epi16(t[q0], t[q1])
                    : _mm_unpacklo_epi16(l0 ? _mm_srli_si128(t[q0], 8) : t[q0], l1 ? _mm_srli_si128(t[q1], 8) : t[q1]);
  if (s2_none((S2_I)(i ^ n + i[0])))
    return (S2_I)(__builtin_shuffle((sv_u16)t[q0], sv_u16{}, n + (uint16_t)l0) |
                  __builtin_shuffle(sv_u16{}, (sv_u16)t[q7], n + (uint16_t)l0));
  if (s2_none((S2_I)(i >> 2 ^ (n >> 2) + (uint16_t)(2 * q0)))) return (S2_I)__builtin_shuffle((sv_u16)t[q0], i & 7);
  return s2_eight(t, (S2_I)i, m);
}

// Fixed indices for lanes of B = 16 or 32 bits, masked with M.
template <int B, int M> S128 S2_I s5_fix(const S2_I* t, S2_I x) {
  return B == 16 ? s5_fix16(t, (sv_u16)x & (uint16_t)M, M) : s5_fix32(t, (sv_u32)x & M);
}

// Permute of the table t by the indices x: shuffles where the indices are fixed and lanes have 16 bits or more, else
// lookups in memory.
template <int B, int M> S128 __m512i s5_perm(const S2_I* t, __m512i x) {
  if (B > 8 && S5_CON(x))
    return s5_mk(s5_fix<B, M>(t, x.lo.lo), s5_fix<B, M>(t, x.lo.hi), s5_fix<B, M>(t, x.hi.lo),
                 s5_fix<B, M>(t, x.hi.hi));
  S2_I r[4];
  s5_looked<B, M>(r, t, S5_Q(x));
  return s5_mk(r);
}

template <int B, int M> S128 __m256i s5_perm(const S2_I* t, __m256i x) {
  if (B > 8 && S2_CON(x.lo) && S2_CON(x.hi)) return s128_mki(s5_fix<B, M>(t, x.lo), s5_fix<B, M>(t, x.hi));
  S2_I r[2];
  s5_looked<B, M>(r, t, x.lo, x.hi);
  return s128_mki(r[0], r[1]);
}

// The intrinsics permutexvar (one source; 256 and 512 bits) and permutex2var (two sources, a before b).
#define S5_P(B)                                                              \
  S128 __m512i _mm512_permutexvar_epi##B(__m512i x, __m512i a) {             \
    const S2_I t[] = {S5_Q(a)};                                              \
    return s5_perm<B, 512 / B - 1>(t, x);                                    \
  }                                                                          \
  S128 __m512i _mm512_permutex2var_epi##B(__m512i a, __m512i x, __m512i b) { \
    const S2_I t[] = {S5_Q(a), S5_Q(b)};                                     \
    return s5_perm<B, 1024 / B - 1>(t, x);                                   \
  }                                                                          \
  S128 __m256i _mm256_permutexvar_epi##B(__m256i x, __m256i a) {             \
    const S2_I t[] = {a.lo, a.hi};                                           \
    return s5_perm<B, 256 / B - 1>(t, x);                                    \
  }
S5_P(8)
S5_P(16)
S5_P(32)

// Quarter n & 3 of a.
S128 S2_I s5_q(__m512i a, int n) { return n & 2 ? n & 1 ? a.hi.hi : a.hi.lo : n & 1 ? a.lo.hi : a.lo.lo; }

// The quarters c & 3 (lower half of the result) and c >> 2 & 3 (upper half) of a.
S128 __m256i ssc_pick(__m512i a, int c) { return s128_mki(s5_q(a, c), s5_q(a, c >> 2)); }

// The 32 dwords of a above b, shifted down by c & 15 dwords; at(n) joins the two neighbouring quarters that hold
// quarter n of the result.
S128 __m512i _mm512_alignr_epi32(__m512i a, __m512i b, const int c) {
  auto at = [&](int n) S128_M {
    n += c >> 2 & 3;
    return _mm_alignr_epi8(s5_q(n < 3 ? b : a, n + 1), s5_q(n < 4 ? b : a, n), 4 * (c & 3));
  };
  return s5_mk(at(0), at(1), at(2), at(3));
}

// Moves lanes of type E one by one over the set bits of k. HOW: 0 compress (lane j of x to the next free place of r), 1
// expand (the next lane of x to lane j of r), 2 in place (lane j to lane j). In place, a mask that is a run of low bits
// is one copy.
template <class E, int HOW> S128N void s5_walk(void* r, uint64_t k, const void* x) {
  if (HOW == 2 && !(k & (k + 1))) {
    __builtin_memcpy(r, x, sizeof(E) * __builtin_ctzll(~k));
    return;
  }
  for (size_t n = 0; k; k &= k - 1, n++) {
    const size_t j = __builtin_ctzll(k);
    s128_put((E*)r + (HOW ? j : n), s128_get<E>((const E*)x + (HOW == 1 ? n : j)));
  }
}

// The intrinsics mask_compress, mask_expand and maskz_compress for width W, kind K, lanes of B bits.
#define S5_CX(W, K, B, n)                                                                     \
  S128 SSC_T(W, K) SSC_N(W, mask_compress_##n)(SSC_T(W, K) s, SSC_M(W, B) k, SSC_T(W, K) a) { \
    s5_walk<uint##B##_t, 0>(&s, k & SSC_ALL(W, B), &a);                                       \
    return s;                                                                                 \
  }                                                                                           \
  S128 SSC_T(W, K) SSC_N(W, mask_expand_##n)(SSC_T(W, K) s, SSC_M(W, B) k, SSC_T(W, K) a) {   \
    s5_walk<uint##B##_t, 1>(&s, k & SSC_ALL(W, B), &a);                                       \
    return s;                                                                                 \
  }                                                                                           \
  S128 SSC_T(W, K) SSC_N(W, maskz_compress_##n)(SSC_M(W, B) k, SSC_T(W, K) a) {               \
    return SSC_N(W, mask_compress_##n)(SSC_T(W, K){}, k, a);                                  \
  }
S5_CX(512, i, 8, epi8)
SSC_W2(S5_CX, i, 16, epi16)
S5_CX(512, i, 32, epi32)
S5_CX(512, i, 64, epi64)
S5_CX(512, s, 32, ps)

// Store under a mask: the lanes of B bits whose bit of k is set go to their places at p; a full mask stores the whole
// vector.
#define S5_MS(W, B)                                               \
  S128 void ssc_ms##W##_##B(void* p, uint64_t k, SSC_T(W, i) a) { \
    k &= SSC_ALL(W, B);                                           \
    if (k == SSC_ALL(W, B)) s5_put(p, a);                         \
    else {                                                        \
      SSC_T(W, i) x = a;                                          \
      s5_walk<uint##B##_t, 2>(p, k, &x);                          \
    }                                                             \
  }

// s5_put: stores a whole vector of 128, 256 or 512 bits at p.
S128 void s5_put(void* p, S2_I a) { s128_put(p, (sv_i64)a); }

S128 void s5_put(void* p, __m256i a) {
  s128_put(p, a.lo);
  s128_put((char*)p + 16, a.hi);
}

S128 void s5_put(void* p, __m512i a) {
  s5_put(p, a.lo);
  s5_put((char*)p + 32, a.hi);
}
S5_MS(512, 8)
S5_MS(128, 8)
S5_MS(512, 16)
S5_MS(512, 32)

// Gather of 16 dwords from p + index * C bytes; a to d hold the 16 signed indices of 32 bits, r gets four quarters.
template <int C> S128N void s5_gather(S2_I* r, const void* p, S2_I a, S2_I b, S2_I c, S2_I d) {
  union {
    S2_I v[4];
    int32_t i[16];
  } x = {{a, b, c, d}};

  __asm__("" : "+m"(x));  // the indices must lie in memory, to be read as scalars
  auto at = [&](int j) S128_M { return _mm_cvtsi32_si128(s128_get<int>((const char*)p + (int64_t)x.i[j] * C)); };
  S128_FOR (4)
    r[j] = _mm_unpacklo_epi64(_mm_unpacklo_epi32(at(4 * j), at(4 * j + 1)),
                              _mm_unpacklo_epi32(at(4 * j + 2), at(4 * j + 3)));
}

// Over the set bits j of k, with address p + x[j] * c bytes: IN reads a dword from there into lane j of r (gather),
// else lane j of r is written there (scatter).
template <bool IN> S128N void s5_spread(void* r, uint32_t k, const void* x, char* p, int64_t c) {
  for (; k; k &= k - 1) {
    const size_t j = __builtin_ctzll(k);
    char *u = (char*)r + 4 * j, *v = p + s128_get<int32_t>((const int32_t*)x + j) * c;
    s128_put(IN ? u : v, s128_get<int32_t>(IN ? v : u));
  }
}

S128 __m512i _mm512_i32gather_epi32(__m512i x, const void* p, int c) {
  S2_I r[4];
  // a scale other than 4, 2, 1 is taken as 8
  (c == 4 ? s5_gather<4> : c == 2 ? s5_gather<2> : c == 1 ? s5_gather<1> : s5_gather<8>)(r, p, S5_Q(x));
  return s5_mk(r);
}

S128 __m512 _mm512_i32gather_ps(__m512i x, const void* p, int c) { return ssc_o512s(_mm512_i32gather_epi32(x, p, c)); }

// Gather and scatter of dwords under a mask, for kind K; lanes whose bit is clear keep s, or are not written.
#define S5_G(K, n)                                                                                              \
  S128 SSC_T(512, K) _mm512_mask_i32gather_##n(SSC_T(512, K) s, __mmask16 k, __m512i x, const void* p, int c) { \
    s5_spread<true>(&s, k, &x, (char*)p, c);                                                                    \
    return s;                                                                                                   \
  }                                                                                                             \
  S128 void _mm512_mask_i32scatter_##n(void* p, __mmask16 k, __m512i x, SSC_T(512, K) a, int c) {               \
    s5_spread<false>(&a, k, &x, (char*)p, c);                                                                   \
  }
S5_G(i, epi32)
S5_G(s, ps)

// For _mm512_conflict_epi32: lane j of r has bit t set for every t < j with x[t] == x[j].
S128N void s5_same(S2_I* r, const int32_t* x) {
  S2_I s[4] = {}, v[4];
  S128_FOR (4) v[j] = s128_get<sv_i64>(x + 4 * j);
  for (int t = 0; t < 15; t++) {
    const S2_I y = _mm_set1_epi32(s128_get<int32_t>(x + t)), b = _mm_set1_epi32(1 << t);
    S128_FOR (4) s[j] |= _mm_cmpeq_epi32(v[j], y) & b;
  }
  S128_FOR (4) r[j] = s[j] & (S2_I)((sv_u32{1, 2, 4, 8} << 4 * j) - 1);  // keeps the bits below the lane's own number
}

S128 __m512i _mm512_conflict_epi32(__m512i a) {
  S2_I r[4];
  s5_same(r, (const int32_t*)&a);
  return s5_mk(r);
}

// Count of set bits in each byte, by sideways addition.
S128 S2_I ssc_pc8_128(S2_I a) {
  a = _mm_sub_epi8(a, _mm_srli_epi16(a, 1) & _mm_set1_epi8(0x55));
  a = _mm_add_epi8(a & _mm_set1_epi8(0x33), _mm_srli_epi16(a, 2) & _mm_set1_epi8(0x33));
  return _mm_add_epi8(a, _mm_srli_epi16(a, 4)) & _mm_set1_epi8(15);
}

// Defines the one-argument intrinsic n at 128 bits by the given body, and at 256 and 512 bits by halves.
#define S5_1(n, ...)                                                                    \
  S128 S2_I _mm_##n(S2_I a) { __VA_ARGS__ }                                             \
  S128 __m256i _mm256_##n(__m256i a) { return s128_mki(_mm_##n(a.lo), _mm_##n(a.hi)); } \
  S128 __m512i _mm512_##n(__m512i a) { return ssc_mki(_mm256_##n(a.lo), _mm256_##n(a.hi)); }
S5_1(popcnt_epi16, a = ssc_pc8_128(a); return _mm_srli_epi16(_mm_add_epi16(a, _mm_slli_epi16(a, 8)), 8);)
S5_1(popcnt_epi32, return _mm_madd_epi16(_mm_popcnt_epi16(a), _mm_set1_epi16(1));)

// One step of a count of leading zeros in dwords: where the part of a above bit w is empty, the lower part stays and w
// is added to n; else the upper part goes on.
S128 void s5_part(S2_I& a, S2_I& n, const int w) {
  const S2_I up = _mm_srli_epi32(a, w), none = _mm_cmpeq_epi32(up, S2_Z);
  a = up | (a & none);
  n = _mm_add_epi32(n, none & _mm_set1_epi32(w));
}

// Leading zeros of each dword. After the steps of 16, 8 and 4 bits a is under 16; the zeros above its four bits are
// max(2 - a, 0) + max(2 - (a >> 2), 0), by saturating differences.
S5_1(lzcnt_epi32, const S2_I two = _mm_set1_epi32(2); S2_I n = S2_Z; s5_part(a, n, 16); s5_part(a, n, 8);
     s5_part(a, n, 4);
     return _mm_add_epi32(_mm_add_epi32(n, _mm_subs_epu16(two, a)), _mm_subs_epu16(two, _mm_srli_epi32(a, 2)));)

// Rotation to the left by b & 31 in each dword: the lower and upper halves of the 64-bit product a * 2^b, joined by OR.
// For a fixed a that holds the value 1 in every dword the result is 2^b itself.
S128 S2_I _mm_rolv_epi32(S2_I a, S2_I b) {
  b = s2_two(b & _mm_set1_epi32(31));
  if (S2_CON(a) && s2_none(a ^ _mm_set1_epi32(1))) return b;
  const S2_I e = _mm_mul_epu32(a, b), o = _mm_mul_epu32(_mm_shuffle_epi32(a, 0xF5), _mm_shuffle_epi32(b, 0xF5));
  return _mm_shuffle_epi32(s2_shuf(e, o, 0x88) | s2_shuf(e, o, 0xDD), 0xD8);
}

S128 __m256i _mm256_rolv_epi32(__m256i a, __m256i b) {
  return s128_mki(_mm_rolv_epi32(a.lo, b.lo), _mm_rolv_epi32(a.hi, b.hi));
}

// Narrowing to lanes of half the width: s5_<n> of two quarters, ssc_<n> of two 256-bit vectors. The number is the width
// of the source lanes; no suffix truncates, s saturates as signed.
#define S5_N(n, ...)                                       \
  S128 S2_I s5_##n(S2_I a, S2_I b) { return __VA_ARGS__; } \
  S128 __m256i ssc_##n(__m256i a, __m256i b) { return s128_mki(s5_##n(a.lo, a.hi), s5_##n(b.lo, b.hi)); }
S5_N(n16s, _mm_packs_epi16(a, b))
S5_N(n32, s128_even16(a, b))
S5_N(n32s, _mm_packs_epi32(a, b))

// The low bytes of the 16 dwords (truncation).
S128 S2_I _mm512_cvtepi32_epi8(__m512i a) {
  const S2_I m = _mm_set1_epi32(255);
  return _mm_packus_epi16(_mm_packs_epi32(a.lo.lo & m, a.lo.hi & m), _mm_packs_epi32(a.hi.lo & m, a.hi.hi & m));
}

// s plus the sums of pairs of products of signed words, saturated as signed dwords. A sum of products of 2^31 comes out
// of _mm_madd_epi16 as INT32_MIN; the overflow test takes it as positive.
S128 S2_I _mm_dpwssds_epi32(S2_I s, S2_I a, S2_I b) {
  const S2_I p = _mm_madd_epi16(a, b), r = _mm_add_epi32(s, p), top = _mm_set1_epi32(INT32_MAX);
  return s2_sel(_mm_srai_epi32(_mm_andnot_si128(s ^ _mm_andnot_si128(_mm_cmpeq_epi32(p, ~top), p), s ^ r), 31), r,
                _mm_srai_epi32(s, 31) ^ top);
}

S128 __m256i _mm256_dpwssds_epi32(__m256i s, __m256i a, __m256i b) {
  return s128_mki(_mm_dpwssds_epi32(s.lo, a.lo, b.lo), _mm_dpwssds_epi32(s.hi, a.hi, b.hi));
}

S128 __m512i _mm512_dpwssds_epi32(__m512i s, __m512i a, __m512i b) {
  return ssc_mki(_mm256_dpwssds_epi32(s.lo, a.lo, b.lo), _mm256_dpwssds_epi32(s.hi, a.hi, b.hi));
}

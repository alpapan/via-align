// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xw_sse2.h: the kernels of xw2.h for plain SSE2, giving the same blocks; all numbers are those of xw.h.
// A vector of xw2.h is two here, diagonals 0 to 15 and 16 to 31. The value of a couple is a sum of four comparisons.
// Codes of A: those of xw2.h + 24 (near ones have the sign bit set, the ring is 0 to 8), GONE for none. Codes of B as in
// xw2.h. The difference A - B is 128 where the codes are equal.

namespace x1 {
S2_NAMES

enum {
  TOP = 97,  // squared distances in A from here on have no code; they are clamped to TOP
  GONE = 24,
  WINDOW = 32  // entries of tf from `from` on, in which it changes
};

struct Tables {
  alignas(64) uint8_t under[4][16];  // bounds of the four thresholds
  uint8_t own[128][256], pad[2];  // own[n][c / 2]: what own() of xw2.h gives
  s2::Twice<TOP + 1> ca;
  s2::Twice<128> cb;
  s2::Twice<WINDOW> f;
};

inline Tables TB;

// Fills TB from the tables of xw.h and checks that they have the form that the kernels rely on.
static inline void fill(Par& P) {
  uint8_t a[TOP + 1], b[128];
  bool good = P.ta[TOP - 1] && P.ex[111] == P.ex[127];
  for (int t = 0; t < 128; t++) {
    if (t <= TOP) a[t] = P.ta[t] ? P.ta[t] - Par::C + 192 : GONE;
    b[t] = P.tb[t] + Par::N;
    good &= t < TOP || !P.ta[t];
  }
  // A difference e of codes keeps as many thresholds as -1 - e does.
  for (int k = 0; k < 4; k++) {
    int e = 0;
    while (P.tk[Par::C + e] - 32 > k) e++;
    memset(TB.under[k], e - 128, 16);
  }
  for (int e = 0; e < 38; e++) good &= P.tk[Par::C + e] == P.tk[Par::C - 1 - e] && P.tk[Par::C + e + 1] <= P.tk[Par::C + e];
  for (int n = 0; n < 128; n++)
    for (int h = 0; h < 128; h++) TB.own[n][h] = P.ex[std::max(P.lc[h] - P.ln[n], 0) & 127];
  int lo = 0;
  while (lo < 128 - WINDOW && P.tf[lo + 1] == P.tf[0]) lo++;
  for (int x = lo + WINDOW - 1; x < 128; x++) good &= P.tf[x] == P.tf[127];
  P.from = lo;
  if (!good) abort();
  TB.ca.fill(a);
  TB.cb.fill(b);
  TB.f.fill(P.tf + lo);
}

// Rows of codes for the anchors 1 to n, as in xw2.h.
template <bool ISA, bool NARROW> static void rows_in(Work& w, const Par& P, int n, int m) {
  const long stride = w.stride, gs = w.gs;
  uint8_t *const rows = w.rows + stride + (ISA ? 64 * w.nb : 0), *const gm = (uint8_t*)w.gm + 1;
  auto place = [&](long k) S128_M { return (ISA ? w.pi : w.pj)[k + 1]; };
  auto row = [&](long k) S128_M { return rows + k * stride; };
  auto bins = [&](const X* s, const X* z, long off, auto) S128_M {
    const X t = _mm_packs_epi16(_mm_srli_epi16(_mm_adds_epu16(s[0], z[0]), 2),
                                _mm_srli_epi16(_mm_adds_epu16(s[1], z[1]), 2));
    return ISA ? _mm_min_epu8(t | lu(P.hole + ST + off), b8(TOP)) : t;
  };
  auto empty = [&](long k, long c, unsigned bits) S128_M { gm[k + c * gs] = bits; };
  // In B the codes round the anchor's own point are cleared last, with three stores of eight bytes.
  auto done = [&](long k) S128_M {
    if (ISA) return;
    const long i = place(k), lo = std::max(i - cpl::SEP + 1, 0l), hi = std::min(i + cpl::SEP, 32l * m) - 8;
    uint8_t* o = row(k);
    s128_put<uint64_t>(o + lo, 0);
    s128_put<uint64_t>(o + std::min(lo + 8, hi), 0);
    s128_put<uint64_t>(o + hi, 0);
  };
  if constexpr (ISA) xs::y::x1::coded<true, NARROW>(w, m, n, TB.ca, place, row, bins, empty, done);
  else xs::y::x1::coded<false, NARROW>(w, m, n, TB.cb, place, row, bins, empty, done);
}

template <bool ISA> static inline void rows_of(Work& w, const Par& P, int n, int m) {
  if (w.narrow[!ISA]) rows_in<ISA, true>(w, P, n, m);
  else rows_in<ISA, false>(w, P, n, m);
}

// Adds the couples of the anchors l to e - 1 (at least one) to c1, c2 and n1 for two vectors of 16 columns in a row. pa,
// pb: the codes of the four rows and of the first column in row 0. In assembly, for want of registers.
S2_IN void couples(const uint16_t* l, const uint16_t* e, const uint8_t* pa, const uint8_t* pb, X* c1, X* c2, X* n1) {
// xmm9: codes of A, xmm10: those that are near, xmm11: the same as 0 or 1; xmm12: codes of B, xmm13: the difference,
// then its distance from 127.5; xmm14: the value of the couples, negated.
#define X1_UNDER(at) "movdqa " #at "(%[T]),%%xmm15\n\tpcmpgtb %%xmm13,%%xmm15\n\tpaddb %%xmm15,%%xmm14\n\t"
#define X1_HALF(h, at)                                                                                          \
  "movdqu " #at "(%[pb],%%rax,8),%%xmm12\n\tmovdqa %%xmm9,%%xmm13\n\tpsubb %%xmm12,%%xmm13\n\t"                 \
  "movdqa %%xmm13,%%xmm15\n\tpxor %[odd],%%xmm15\n\tpminub %%xmm12,%%xmm15\n\tpminub %%xmm11,%%xmm15\n\t"       \
  "paddb %%xmm15,%[n" #h "]\n\tmovdqa %%xmm13,%%xmm15\n\tpxor %[all],%%xmm15\n\tpmaxub %%xmm15,%%xmm13\n\t"     \
  "movdqa (%[T]),%%xmm14\n\tpcmpgtb %%xmm13,%%xmm14\n\t" X1_UNDER(16) X1_UNDER(32) X1_UNDER(48)                 \
  "pxor %%xmm15,%%xmm15\n\tpcmpgtb %%xmm12,%%xmm15\n\tpandn %%xmm14,%%xmm15\n\tpsubb %%xmm15,%[b" #h "]\n\t"    \
  "pand %%xmm10,%%xmm14\n\tpsubb %%xmm14,%[a" #h "]\n\t"
  asm("1:\n\tmovzwl (%[l]),%%eax\n\tadd $2,%[l]\n\tmovd (%[pa],%%rax,8),%%xmm9\n\tpshufd $0,%%xmm9,%%xmm9\n\t"
      "pxor %%xmm10,%%xmm10\n\tpcmpgtb %%xmm9,%%xmm10\n\tpxor %%xmm11,%%xmm11\n\tpsubb %%xmm10,%%xmm11\n\t" X1_HALF(0, 0)
          X1_HALF(1, 16) "cmp %[l],%[e]\n\tjne 1b"
      : [l] "+r"(l), [a0] "+x"(c1[0]), [a1] "+x"(c1[1]), [b0] "+x"(c2[0]), [b1] "+x"(c2[1]), [n0] "+x"(n1[0]),
        [n1] "+x"(n1[1])
      // odd: the one difference that xw.h reads as no couple.
      : [e] "r"(e), [pa] "r"(pa), [pb] "r"(pb), [T] "r"(TB.under), [odd] "x"(b8(167)), [all] "x"(b8(-1))
      : "rax", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "cc", "memory");
#undef X1_UNDER
#undef X1_HALF
}

// The number of the diagonal in every byte of half h of vector k of a tile.
S2_IN X lane(int k, int h) {
  return add(_mm_setr_epi32(0, 0x04040404, 0x08080808, 0x0c0c0c0c), d32((k + 16 * h) * 0x01010101));
}

// Counts for every cell of the band, as in xw2.h. The look-ups of a tile are made in two rounds, each a tile later than
// their indices are stored.
static inline void count(Work& w, const Par& P, v3::Y* out, int, int* s) {
  const uint16_t* l = w.list;
  X sum[5] = {}, *const keep = (X*)out;
  alignas(16) uint8_t at[2][8][64], y[2][8][16];
  for (int g = 0; g < w.ng + 2; g++) {
    if (g < w.ng) {
      const uint8_t *pa = w.rows + 64 * w.nb + 4 * g, *pb = w.rows + w.c0[g], *tot = w.tot + 64 + w.c0[g],
                    *less = pb + w.qo[g + 5], *more = pb + w.qo[g];
      const uint16_t* const end = w.list + w.end[g];
      const X e = bd(w.e + 4 * g), low = b8(127);
      for (int k = 0; k < 4; k++) {
        X c1[2] = {}, c2[2] = {}, n1[2] = {};
        // At most 63 anchors are summed in a byte before they go to the saturating sums.
        if (l != end) {
          const uint16_t* to = std::min(end, l + 63);
          couples(l, to, pa, pb + k, c1, c2, n1);
          for (const uint16_t* u = to; __builtin_expect(u != end, 0); u = to) {
            X d1[2] = {}, d2[2] = {};
            couples(u, to = std::min(end, u + 63), pa, pb + k, d1, d2, n1);
            for (int h = 0; h < 2; h++) c1[h] = _mm_adds_epu8(c1[h], d1[h]), c2[h] = _mm_adds_epu8(c2[h], d2[h]);
          }
        }
#pragma GCC unroll 2
        for (int h = 0; h < 2; h++) {
          const X n2 = _mm_add_epi8(_mm_sub_epi8(lu(tot + k + 16 * h), lu(less + k + 16 * h)), lu(more + k + 16 * h)),
                  on = _mm_cmpeq_epi8(e, lane(k, h));
          auto index = [&](uint8_t* p, X c, X n) S128_M {
            c = _mm_srli_epi16(c, 1) & low;
            n &= low;
            st(p, _mm_unpacklo_epi8(c, n));
            st(p + 16, _mm_unpackhi_epi8(c, n));
          };
          index(at[g & 1][2 * k + h], c1[h], n1[h]);
          index(at[g & 1][2 * k + h] + 32, c2[h], n2);
          X* o = keep + 24 * g + 6 * k + h;
          o[0] = on;
          o[2] = _mm_srli_epi16(_mm_avg_epu8(c1[h], c2[h]), 1) & low;
          o[4] = _mm_sub_epi8(_mm_avg_epu8(n1[h], n2) & low, b8(1));
          sum[0] = add(sum[0], _mm_sad_epu8(c1[h] & on, zero()));
          sum[1] = add(sum[1], _mm_sad_epu8(n1[h] & on, zero()));
          sum[2] = add(sum[2], _mm_sad_epu8(c2[h] & on, zero()));
          sum[3] = add(sum[3], _mm_sad_epu8(n2 & on, zero()));
        }
      }
      l = end;
    }
    if (g >= 2)
      for (int v = 0; v < 8; v++) {
        X* o = keep + 24 * (g - 2) + 6 * (v >> 1) + (v & 1);
        const X f = TB.f(y[g & 1][v]);
        sum[4] = add(sum[4], _mm_sad_epu8(f & *o, zero()));
        *o = f;
      }
    if (g >= 1 && g <= w.ng)
      for (int v = 0; v < 8; v++) {
        // The sum of the two bytes cannot pass 254; the high bytes of the words are those of the neighbours.
        const uint8_t* p = at[~g & 1][v];
        auto mean = [&](int h) S128_M {
          return _mm_srli_epi16(
              _mm_add_epi8(s2::words_at<1>(TB.own, p + h), s2::words_at<1>(TB.own, p + 32 + h)) & w16(255), 1);
        };
        st(y[~g & 1][v], _mm_min_epu8(_mm_subs_epu8(_mm_packus_epi16(mean(0), mean(16)), b8(P.from)), b8(WINDOW - 1)));
      }
  }
  for (int k = 0; k < 5; k++) s[k] = _mm_cvtsi128_si32(add(sum[k], _mm_shuffle_epi32(sum[k], 0x4e)));
}

// Gains and dynamic programme as in xw2.h, with the same layout of dp and w.Y. Without SH all values are raised by 2^28,
// which keeps them among the normal floats (see s2::most and normal()): no path loses 2^26, and NO lies 2^27 lower.
template <bool SH> static int path(Work& w, const v3::Y* in, const Kit& K, int32_t* dp) {
  int32_t *const xa = dp + 8, *const gp = dp + 8 + 256 + 8;
  const X NO = d32(SH ? -(1 << 30) : 1 << 27), hi = d32(-2 << K.PB), open = d32(K.open), *keep = (const X*)in;
  X id = _mm_setr_epi32(32, 36, 40, 44), *out = (X*)(w.Y + 2), top = d32(SH ? 0 : 1 << 28);
  for (int i = 0; i < 264 + 120; i += 4) st(dp + i, NO);
  for (int k = 0; k < 4; k++)
    for (int i = 0; i < 16; i += 4) st(gp + 24 * k + i, top);
  for (int g = 0; g < w.ng; g++) {
    X c[4][8];  // by row; vector 2 k + h is half h of vector k
    {
      const uint8_t* cp = w.colp + 64 + w.c0[g];
      const X rp = bd(w.rowp + 4 * g), at = bd(w.e + 4 * g), wc = w16(K.wc), wn = w16(K.wn);
#pragma GCC unroll 8
      for (int v = 0; v < 8; v++) {
        const int k = v >> 1, h = v & 1;
        const X *q = keep + 24 * g + 6 * k + h, x = q[2], m = q[4];
        // The rounded products of xw2.h, from the high words of four and eight times the first factor.
        auto xc = [&](X v) S128_M { return _mm_avg_epu16(_mm_mulhi_epu16(v, wc), zero()); };
        auto yn = [&](X v) S128_M { return _mm_srai_epi16(_mm_add_epi16(_mm_mulhi_epi16(v, wn), w16(2)), 2); };
        const X a = _mm_packus_epi16(xc(_mm_unpacklo_epi8(b8(32), x)), xc(_mm_unpackhi_epi8(b8(32), x))),
                b = _mm_packus_epi16(yn(_mm_unpacklo_epi8(b8(192), m)), yn(_mm_unpackhi_epi8(b8(192), m)));
        X s = _mm_subs_epu8(_mm_adds_epu8(_mm_adds_epu8(q[0], b8(K.there)), _mm_subs_epu8(a, b)), _mm_subs_epu8(b, a));
        s = _mm_adds_epu8(s, _mm_cmpeq_epi8(at, lane(k, h)) & b8(K.stay));
        s = _mm_subs_epu8(s, _mm_max_epu8(rp, lu(cp + k + 16 * h))) ^ b8(128);
        // ev: rows 0 and 2 as words, both: rows 0 + 1 and 2 + 3, all doubled without SH.
        X ev = _mm_srai_epi16(_mm_slli_epi16(s, 8), 8), both = _mm_add_epi16(ev, _mm_srai_epi16(s, 8));
        if (!SH) ev = _mm_add_epi16(ev, ev), both = _mm_add_epi16(both, both);
        const X lo = d32(SH ? 1 : 1 << K.PB), up = d32(SH ? 1 << 16 : 1 << K.PB << 16);
        c[0][v] = _mm_madd_epi16(ev, lo);
        c[1][v] = _mm_madd_epi16(both, lo);
        c[2][v] = add(c[1][v], _mm_madd_epi16(ev, up));
        c[3][v] = _mm_madd_epi16(both, lo | up);
        if (SH)
          for (int r = 0; r < 4; r++)
            c[r][v] = _mm_sll_epi32(_mm_sra_epi32(c[r][v], _mm_cvtsi32_si128(K.sh)), _mm_cvtsi32_si128(K.PB + 1));
      }
    }
    const long d = std::min(w.sh[g], 32), f = std::min(d, 31l);
    const int32_t *from[4], *got[5];
    X P[8], G[8];
    for (int k = 0; k < 5; k++) got[k] = gp + (f + k & 3) * 24 + (f + k >> 2);
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++) {
      from[k] = xa + (k + d & 3) * 16 + (k + d >> 2);
      for (int h = 0; h < 2; h++) P[2 * k + h] = lu(from[k] + 4 * h), G[2 * k + h] = lu(got[k + 1] + 4 * h);
    }
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++, out += 8) {
      X t[8], m[2];
#pragma GCC unroll 2
      for (int h = 0; h < 2; h++) {
#pragma GCC unroll 4
        for (int k = 0; k < 4; k++) {
          const int v = 2 * k + h;
          const X o = r < 3 ? lu(from[k] + 64 * r + 64 + 4 * h) : add(lu(got[k] + 4 * h), open),
                  me = add(id, d32(k + 16 * h));
          out[v] = most<!SH>(P[v], o);
          P[v] = most<!SH>(P[v], o & hi | me);
          t[v] = add(P[v], c[r][v]) & hi | me;
        }
        m[h] = most<!SH>(most<!SH>(t[h], t[2 + h]), most<!SH>(t[4 + h], t[6 + h]));
        m[h] = most<!SH>(m[h], _mm_shuffle_epi32(m[h], 0x90));
        m[h] = most<!SH>(m[h], _mm_shuffle_epi32(m[h], 0x40));
      }
      id = add(id, d32(32));
      // Running maximum over the 32 diagonals: m includes the four of its own lane, below only those of lower lanes.
      const X carry = _mm_shuffle_epi32(m[0], 0xff);
      m[1] = most<!SH>(m[1], carry);
      X below[2] = {_mm_slli_si128(m[0], 4), (X)_mm_move_ss((__m128)_mm_shuffle_epi32(m[1], 0x90), (__m128)carry)};
      if (SH) below[0] |= _mm_srli_si128(NO, 12);
#pragma GCC unroll 2
      for (int h = 0; h < 2; h++) {
        G[h] = most<!SH>(most<!SH>(G[h], t[h]), below[h]);
        G[2 + h] = most<!SH>(most<!SH>(G[2 + h], t[2 + h]), G[h]);
        G[4 + h] = most<!SH>(most<!SH>(G[4 + h], t[4 + h]), G[2 + h]);
        G[6 + h] = most<!SH>(G[6 + h], m[h]);
      }
      if (r < 3) {
#pragma GCC unroll 8
        for (int v = 0; v < 8; v++)
          st(xa + 64 * r + 64 + 16 * (v >> 1) + 4 * (v & 1), add(G[v], sub(add(c[3][v], open), c[r][v])));
        const X lo = _mm_shuffle_epi32((X)_mm_move_ss((__m128)G[0], (__m128)G[1]), 0x39),
                up = mix<0x89>(G[1], mix<0xff>(G[1], G[7]));
        for (int v = 0; v < 6; v++) G[v] = G[v + 2];
        G[6] = lo;
        G[7] = up;
      }
    }
    top = _mm_shuffle_epi32(G[7], 0xff);
#pragma GCC unroll 8
    for (int v = 0; v < 8; v++) {
      const int k = v >> 1, h = 4 * (v & 1);
      st(xa + 16 * k + h, add(P[v], c[3][v]));
      st(gp + 24 * k + h, G[v]);
      st(gp + 24 * k + 8 + h, top);
    }
  }
  return _mm_cvtsi128_si32(top);
}

// True if no path over ng tiles can leave the normal floats in path<false>.
S2_IN bool normal(int PB, int ng) { return (127l * 4 * ng + 1 << PB + 1) < 0x7f800000 - (1 << 28); }
}  // namespace x1

using x1::count;
using x1::path;
using x1::rows_of;

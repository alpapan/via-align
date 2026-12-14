// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gx_sse2.h: part of gx2.h, the loops of gains() and walk() for plain x86-64; the same numbers as the other forms.
// gains: a fused multiply-add is a product and a sum in doubles, rounded to a float. That is exact while all terms are
// multiples of one power of two and stay under 2^53 times it, which exact() checks.
// walk: 32-bit numbers from 0 to 2^31 - 2^23 compare as floats do, so maxps serves as the missing integer maximum.

namespace q {
S2_MORE
typedef __m128 F4;
typedef __m128d D2;

// LIFT: added to the numbers X and T of walk(); a piece begins with three gains under 1600, so they stay positive.
// ROOM: bound on the sum over the columns of the largest gain or loss (BAR left out). LIFT, twice ROOM and three times
// BAR together stay within the range above.
enum { LIFT = 8192 << SH, ROOM = 42000 };

// True if x is zero or its magnitude lies within lo and hi.
S2_IN bool within(float x, float lo, float hi) { return x == 0 || (fabsf(x) >= lo && fabsf(x) <= hi); }

// Counts stay under 2^13 and couples under 2^11 (tri::CAP). With the bounds below the gains are multiples of 2^-34
// under 2^19 + 2^18, and the own values multiples of P.up / 2^35 or 2^-31 under 2^14 P.up.
S2_IN bool exact(const Par& P, F4 k12, F4 j12) {
  bool ok = P.up >= 1 && P.up <= 256 && within(P.at, 0x1p-8f, 8 * P.up);
  for (int i = 0; i < 2; i++) ok &= within(k12[i], 0x1p-11f, 32) & within(j12[i], 0x1p-11f, 128);
  for (int i = 0; i < 4; i++) ok &= within(P.tab[0][i], 0x1p-11f, 32) & within(P.tab[1][i], 0x1p-11f, 32);
  return ok;
}

// The loop of gains() over the U tiles; returns the pairs that fit and sets w.small.
template <bool MINE>
static inline size_t tiles(Line& w, const tri::Work& t, const Par& P, int U, F4 k12, F4 j12, const uint16_t* on) {
  // By column of a tile, A then B, laid as nr of gains(): n = minus the couples times j, r = P.up over the couples.
  alignas(16) double n[2][20], r[36];
  const D2 k1 = _mm_set1_pd(k12[0]), k2 = _mm_set1_pd(k12[1]), j1 = _mm_set1_pd(-j12[0]), j2 = _mm_set1_pd(-j12[1]),
           at = _mm_set1_pd(P.at);
  auto all = [](float x) { return _mm_set1_ps(x); };
  auto choose = [](F4 a, F4 b, Q m) { return (F4)pick((Q)a, (Q)b, m); };
  auto upper = [](F4 x) { return _mm_movehl_ps(x, x); };
  auto round = [](D2 x) { return _mm_cvtps_pd(_mm_cvtpd_ps(x)); };
  auto join = [](D2 a, D2 b) { return _mm_movelh_ps(_mm_cvtpd_ps(a), _mm_cvtpd_ps(b)); };
  F4 room = all(0);
  size_t fits = 0;
  char* g = (char*)w.g + 4;
  r[32] = 0;
  for (int u = 0; u < U; u++, g -= 16) {
    const auto& out = t.out[u];
    auto get = [&](int k, int i) __attribute__((always_inline)) {
      return _mm_unpacklo_epi16(_mm_loadl_epi64((const Q*)(out[k] + i)), zero());
    };
    for (int i = 0; i < 32; i += 4) {
      const Q c = get(tri::N1, i);
      const F4 x = _mm_div_ps(all(P.up), _mm_max_ps(_mm_cvtepi32_ps(c), all(1)));
      const D2 j = i < 16 ? j1 : j2;
      _mm_store_pd(r + i, _mm_cvtps_pd(x));
      _mm_store_pd(r + i + 2, _mm_cvtps_pd(upper(x)));
      _mm_store_pd(n[i >> 4] + (i & 15), _mm_cvtepi32_pd(c) * j);
      _mm_store_pd(n[i >> 4] + (i & 15) + 2, _mm_cvtepi32_pd(_mm_unpackhi_epi64(c, c)) * j);
    }
    n[0][16] = out[tri::N2][0] * j1[0];
    n[1][16] = r[0] * j2[0];
    unsigned fit = 0;
#pragma GCC unroll 1
    for (int i = 0; i < 16; i += 4, g += 64) {
      const Q b = first(t.f + 15 * u + i), f = _mm_unpacklo_epi16(_mm_unpacklo_epi8(b, b), _mm_unpacklo_epi8(b, b));
      auto flag = [&](int x) __attribute__((always_inline)) { return _mm_cmpeq_epi32(both(f, d32(x)), d32(x)); };
      const Q in = flag(ON), off = flag(OUT), nop = flag(NOP), nom = flag(NOM);
      auto tab = [&](int k) __attribute__((always_inline)) {
        const float* x = P.tab[k];
        return choose(choose(all(x[0]), all(x[ON]), in), choose(all(x[OUT]), all(x[ON | OUT]), in), off);
      };
      const F4 v = choose(all(P.tab[0][0]), all(P.tab[0][OUT]), off);
      Q own[3];
      F4 far[3];
      // a, b: 1 if the couples of A, of B are those of the next column.
      auto cell = [&](int d, int k, int a, int b, F4 by) __attribute__((always_inline)) {
        const Q c = get(k, i), e = get(k + 1, i);
        D2 x[2], y[2];
        for (int h = 0; h < 2; h++) {
          const int j = i + 2 * h;
          const D2 c1 = _mm_cvtepi32_pd(h ? _mm_unpackhi_epi64(c, c) : c),
                   c2 = _mm_cvtepi32_pd(h ? _mm_unpackhi_epi64(e, e) : e);
          x[h] = _mm_loadu_pd(r + j + a) * c1 + round(_mm_loadu_pd(r + 16 + j + b) * c2 + at);
          y[h] = round(_mm_loadu_pd(n[1] + j + b) + _mm_cvtps_pd(h ? upper(by) : by));
          y[h] = c1 * k1 + round(c2 * k2 + round(_mm_loadu_pd(n[0] + j + a) + y[h]));
        }
        const F4 s = join(x[0], x[1]),
                 z = _mm_min_ps(join(y[0], y[1]) + _mm_min_ps(_mm_max_ps(s, all(0)), all(SC)), by + all(-BAR / 8));
        if (d == 1) fit |= _mm_movemask_ps(_mm_cmpge_ps(s, all(P.bar))) << i;
        if (MINE) own[d] = _mm_cvtps_epi32(s);
        far[d] = (F4)both((Q)(z - by), d32(0x7fffffff));
        return either(_mm_slli_epi32(_mm_cvtps_epi32(z), SH), d32(LOW - 3));
      };
      const Q m = cell(0, tri::M1, 1, 0, choose(v, all(BAR), nom)), p = cell(2, tri::P1, 0, 1, choose(v, all(BAR), nop)),
              o = cell(1, tri::C1, 0, 0, choose(tab(1), all(BAR), both(nop, nom)));
      const F4 lo = (F4)_mm_unpacklo_epi32(o, p), hi = (F4)_mm_unpackhi_epi32(o, p);
      room += _mm_max_ps(_mm_max_ps(far[0], far[1]), far[2]);
      if (MINE) {
        const Q e = _mm_packs_epi16(_mm_packs_epi32(own[0], own[1]), _mm_packs_epi32(own[2], own[2]));
        const uint64_t two = low(e);
        const int j = 15 * u + i;
        s128_put<uint32_t>(w.own[0] + j + 1, two);
        s128_put<uint32_t>(w.own[1] + j, two >> 32);
        s128_put<uint32_t>(w.own[2] + j, high(e));
      }
      su(g, (Q)_mm_shuffle_ps(lo, (F4)m, 0x04));
      su(g + 16, (Q)_mm_shuffle_ps(lo, (F4)m, 0x5e));
      su(g + 32, (Q)_mm_shuffle_ps(hi, (F4)m, 0xa4));
      su(g + 48, (Q)_mm_shuffle_ps(hi, (F4)m, 0xfe));
    }
    fits += __builtin_popcount(fit & on[15 * u]);
  }
  room += upper(room);
  float base = 0;
  for (int i = 0; i < 4; i++) base = std::max({base, fabsf(P.tab[0][i]), fabsf(P.tab[1][i])});
  // Bit 6 of the control word makes small floats count as zero.
  w.small = room[0] + room[1] + (base + 2) * 16 * U < ROOM && !(_mm_getcsr() & 0x40);
  return fits;
}

// open[kind][j]: all ones in the three lanes in use if kind > j.
static const struct alignas(64) Opens {
  int32_t open[7][8][4];

  Opens() : open() {
    for (int k = 0; k < 7; k++)
      for (int j = 0; j < k; j++) open[k][j][0] = open[k][j][1] = open[k][j][2] = -1;
  }
} OP;

// The state of walk() for line s alone.
struct Walk {
  Work& z;
  const size_t s;
  size_t q = 1;
  Q H = zero(), K = H, X = H, C = H, T[4] = {H, H, H, H};

  // The larger in each lane; a may be negative, b is not.
  static S128_M Q most(Q a, Q b) { return (Q)_mm_max_ps((F4)a, (F4)b); }

  // One group of four records. PART: 0 the first of a piece, 1 one within, 2 the last. HOW: index into TB.pick.
  template <int PART, int HOW> S128_M void four() {
    Notes& w = z.notes;
    const char *g = (const char*)&z + 64 * q + (int32_t)w.of[s][1 + q], *k = (const char*)w.K + 16 * (s & 1) + w.in[s][q];
    const int32_t *place = PL.low + 16 * q, (*open)[4] = OP.open[PART ? w.four[s][q] >> 24 : 0];
    int32_t* to = w.K[4 * q & RING - 1] + 4 * (s & 1);
    uint16_t* E = w.E[s >> 1][4 * q + 2] + 8 * (s & 1);
    const Q hi = d32(~LOW);
    if (!PART) X = H = zero();
    v3::each<4>([&](auto i) __attribute__((always_inline)) {
      const Q at = ld(place + 4 * i);
      C = PART || i ? add(C, lu(g + 16 * i)) : sub(at, d32(LIFT));
      if (PART) {
        const Q shut = ld(open[i + 2]);
        X = both(most(T[i], X), shut);
        const Q e = both(either(both(add(X, C), hi), at), shut),
                u = most(_mm_shuffle_epi32(e, 0xd0), most(e, both(ld(k + 32 * i), shut)));
        H = most(u, most((Q)_mm_shuffle_ps((F4)H, (F4)e, 0xc9), H));
      } else H = most(most(_mm_srli_si128(H, 4), H), ld(k + 32 * i));
      if (PART < 2) T[i] = sub(both(H, hi), C);
      const Q x = HOW == 0   ? _mm_shuffle_epi32(H, 0xea)
                  : HOW == 1 ? _mm_shuffle_epi32(H, 0xe9)
                  : HOW == 2 ? H
                  : HOW == 3 ? (Q)_mm_shuffle_ps(_mm_shuffle_ps((F4)K, (F4)H, 0x05), (F4)H, 0xd8)
                             : (Q)_mm_shuffle_ps((F4)K, (F4)H, 0xc9);
      K = PART == 2 && i ? pick(K, x, ld(open[i])) : x;
      st(to + 8 * i, K);
      st(to + 8 * (i + RING), K);
      st(E + 16 * i, PART ? either(both(X, d32(0xffff)), _mm_slli_epi32(H, 16)) : _mm_slli_epi32(H, 16));
    });
    q++;
  }

  // One piece: its last group has a kind under 5, those before it 5 or more.
  template <int HOW> S128_M void piece() {
    four<0, HOW>();
    while (z.notes.four[s][q] >> 24 > 4) four<1, HOW>();
    four<2, HOW>();
  }
};

// Fills the traceback rows of line s and returns the low word of the place where its best path ends.
static __attribute__((noinline)) unsigned walk(Work& z, size_t s) {
  Walk w{z, s};
  for (int i = 0; i < 4; i++) st(z.notes.K[i] + 4 * (s & 1), w.H), st(z.notes.K[2 * RING + i] + 4 * (s & 1), w.H);
  for (const size_t n = z.line[s].records >> 2; w.q < n;) {
    const int32_t how = z.notes.four[s][w.q] & 0xffffff;
    if (how == PL.pick[2]) w.piece<2>();
    else if (how == PL.pick[4]) w.piece<4>();
    else if (how == PL.pick[0]) w.piece<0>();
    else if (how == PL.pick[3]) w.piece<3>();
    else w.piece<1>();
  }
  return _mm_cvtsi128_si32(w.H);
}
}  // namespace q

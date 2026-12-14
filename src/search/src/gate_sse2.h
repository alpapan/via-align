// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gate_sse2.h: part of gate2.h, the nets for plain x86-64. What a net gives serves to choose, so it is first computed
// without fused multiply-adds. Net::doubt bounds the difference from the exact outputs; a choice that wins by less
// than the bound allows is made again in the exact form.

namespace q {
typedef __m128 F4;

S2_IN F4 all4(float x) { return _mm_set1_ps(x); }

S2_IN F4 size(F4 x) { return _mm_andnot_ps(all4(-0.f), x); }

S2_IN F4 soft(F4 s) { return s / (all4(1) + size(s)); }

// As chance(). From 2^100 on the scale makes no difference.
S2_IN F4 chance(F4 y) {
  const F4 z = _mm_max_ps(_mm_min_ps(y * all4(-1.44269504f), all4(100)), all4(-100));
  const s2::Q n = _mm_cvtps_epi32(z);
  const F4 t = (z - _mm_cvtepi32_ps(n)) * all4(.693147181f),
           e = (((t * all4(1.f / 24) + all4(1.f / 6)) * t + all4(.5f)) * t + all4(1)) * t + all4(1);
  return all4(1) / (all4(1) + (F4)s2::add((s2::Q)e, _mm_slli_epi32(n, 23)));
}

// Sums g to g + K - 1 of the inner nodes (OUT: of the outputs) for eight rows; x, h: as in layer(), from these rows on.
template <int K, bool OUT> S2_IN void sums(const Net& N, const F4* x, const F4* h, F4* o, int g) {
  F4 t[K][2];
  for (int k = 0; k < K; k++) t[k][0] = t[k][1] = all4(N.b[OUT][g + k]);
  auto add = [&](const F4* x, int m, const float* w, int by) S128_M {
    for (const F4* end = x + 4 * m; x != end; x += 4, w += by) {
      const s2::Q u = s2::lu(w);
      const F4 a = x[0], b = x[1];
      v3::each<K>([&](auto k) S128_M {
        const F4 v = k < 4 ? (F4)s2::lane<k & 3>(u) : all4(w[k]);
        t[k][0] += v * a;
        t[k][1] += v * b;
      });
    }
  };
  add(x, N.nx, N.w[0][OUT] + g, 32);
  if (OUT) add(h, 16, N.v[0] + g, 16);
  for (int k = 0; k < 2 * K; k++) o[4 * (g + k / 2) + k % 2] = OUT ? chance(t[k / 2][k % 2]) : soft(t[k / 2][k % 2]);
}

// The net for sixteen rows: x[i] holds input i, h[i] inner node i, y[i] output i of all rows.
static inline void layer(const Net& N, const F* x, F* h, F* y) {
  for (int i = 0; i < 4; i += 2) {
    const F4* in = (const F4*)x + i;
    F4 *mid = (F4*)h + i, *out = (F4*)y + i;
    for (int g = 0; g < 16; g += 4) sums<4, false>(N, in, mid, mid, g);
    for (int g = 0; g < NO + N.n; g += 4)
      if (g + 5 == NO + N.n) sums<5, true>(N, in, mid, out, g++);
      else sums<4, true>(N, in, mid, out, g);
  }
}

// The outputs for one line whose inputs are x[by * i]; EXACT: as eval() gives them.
template <bool EXACT> static inline void line(const Net& N, const float* x, int by, F& y) {
  alignas(16) float h[16];
  F4 t[1 + EXACT][8] = {};
  auto add = [](F4& s, F4 a, const float* w) S128_M {
    s = EXACT ? _mm_fmadd_ps(a, _mm_load_ps(w), s) : s + a * _mm_load_ps(w);
  };
  for (int k = 0; k < 8; k++) t[0][k] = _mm_load_ps(N.b[0] + 4 * k);
  for (int i = 0; i < N.nx; i += 2)
    for (int j = 0; j < 2; j++) {
      const F4 a = all4(x[by * (i + j)]);
      for (int k = 0; k < 8; k++) add(t[j & EXACT][k], a, N.w[i + j][0] + 4 * k);
    }
  for (int k = 0; k < 4; k++) _mm_store_ps(h + 4 * k, soft(EXACT ? t[0][k] + t[EXACT][k] : t[0][k]));
  for (int i = 0; i < 16; i += 2)
    for (int j = 0; j < 2; j++) {
      const F4 a = all4(h[i + j]);
      for (int k = 0; k < 4; k++) add(t[j & EXACT][4 + k], a, N.v[i + j] + 4 * k);
    }
  for (int k = 0; k < 4; k++) ((F4*)&y)[k] = EXACT ? t[0][4 + k] + t[EXACT][4 + k] : chance(t[0][4 + k]);
  if (EXACT) y = gate::chance(y);
}

// The Euclidean length of m inputs, at every fourth vector from x on.
S2_IN F4 length(const F4* x, int m) {
  F4 s = {};
  for (int i = 0; i < m; i++) s += x[4 * i] * x[4 * i];
  return _mm_sqrt_ps(s);
}

// By how much the output p may be off; d: the doubt about its sum.
S2_IN F4 off(F4 p, F4 d) { return (p - p * p) * d; }

// What rounding can do to the gain of a choice, and to outputs beyond off(); pay: the sum of both pays and the toll.
S2_IN F4 rounding(const Net& N, F4 pay, F4 pairs) {
  return all4(0x1p-19f) * (pay + all4(N.dear[0]) + all4(N.dear[1]) * size(pairs));
}

// choose() for x as layer() takes it; us is off by *loose at most. Returns false if a choice is in doubt or the costs
// are wanted as they are (no loose): y then holds outputs from which choose() finds what it finds from the exact ones.
static inline bool choose(const Net& N, const F* x, F* y, const F* pay, const F& pairs, const F& toll, __m512i& at,
                          F& us, F* loose) {
  F h[16];
  q::layer(N, x, h, y);
  unsigned sure = 0;
  for (int i = 0; i < 4; i++) {
    auto of = [&](const F& v) S128_M { return ((const F4*)&v)[i]; };
    auto cost = [&](int k) S128_M { return all4(N.c1[k]) * of(pairs) + all4(N.c0[k]); };
    const F4 l = length((const F4*)x + i, N.nx), p0 = size(of(pay[0])), p1 = size(of(pay[1])),
             r = rounding(N, p0 + p1 + size(of(toll)), of(pairs));
    auto by = [&](int k) S128_M { return off(of(y[k]), all4(N.doubt[0][k]) + all4(N.doubt[1][k]) * l); };
    // c: costs; most: what a choice gains at most; least: what the best one gains at least
    F4 c[NO], most[NO], least = all4(-INFINITY), all = {}, wide = {}, dear = {};
    for (int k = 0; k < N.n; k++) {
      F4 d = by(k) * p0 + by(k + NO) * p1 + r;
      c[k] = cost(k);
      if (k >= NO - 2 * MORE && k < NO - MORE) {
        const F4 e = cost(k + MORE), f = size(e) * by(k + MORE);
        c[k] += e * of(y[k + MORE]);
        d += f;
        wide = _mm_max_ps(wide, f);
      }
      const F4 u = of(y[k]) * of(pay[0]) + (of(y[k + NO]) * of(pay[1]) - (k ? c[k] : c[k] - of(toll)));
      most[k] = u + d;
      all += most[k];
      least = _mm_max_ps(least, u - d);
    }
    // One choice alone may reach that; `all` is no number if a gain is none.
    s2::Q n = s2::d32(1), best = {};
    for (int k = 0; k < N.n; k++) {
      const F4 in = _mm_cmpge_ps(most[k], least);
      n = s2::add(n, (s2::Q)in);
      best = s2::either(best, s2::both((s2::Q)in, s2::d32(k)));
      dear = _mm_or_ps(dear, _mm_and_ps(in, c[k]));
    }
    if (loose) ((F4*)loose)[i] = wide + rounding(N, F4{}, of(pairs));
    else n = s2::either(n, s2::but(_mm_cmpgt_epi32(best, s2::d32(NO - 2 * MORE - 1)),
                                   _mm_cmpgt_epi32(best, s2::d32(NO - MORE - 1))));
    sure |= _mm_movemask_ps(_mm_and_ps((F4)_mm_cmpeq_epi32(n, s2::zero()), _mm_cmpord_ps(all, all))) << 4 * i;
    ((s2::Q*)&at)[i] = best;
    ((F4*)&us)[i] = dear;
  }
  for (unsigned u = ~sure & 0xffff; u; u &= u - 1) {
    const int i = __builtin_ctz(u);
    F z;
    line<true>(N, (const float*)x + i, 16, z);
    for (int k = 0; k < 16; k++) ((float*)(y + k))[i] = ((const float*)&z)[k];
  }
  return loose && sure == 0xffff;
}
}  // namespace q

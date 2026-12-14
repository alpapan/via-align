// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// cut.h: where a long chain is cut into pieces of one or a few domains.
// A bin of eight residues is one point (the mean of its C-alpha atoms). Two bins "touch" the more the nearer they lie.
// A cut costs much where many touches run across it, measured against the crowding (mean touches a bin) around it. A
// piece costs its length times the logarithm of its length, so that cuts that part much from much are made first.
// The cheapest set of cuts is found by dynamic programming (Bellman, Commun ACM 4:284, 1961).

#pragma once
#include "simd.h"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cut {
// S: residues a bin. FROM: bins apart from which a touch counts; NEAR: bins apart under which it is a near one. WIN:
// bins on either side of a cut over which the crowding is averaged. CAP: size of the arrays by bin; MOST: the most bins
// that are used, which leaves room for whole vectors.
enum { S = 8, FROM = 2, NEAR = 8, WIN = 4, CAP = 640, MOST = CAP - 64 };

// Parameters of the cut. r: reach of a touch, in the unit of the coordinates. u: weights of the log odds that a cut
// splits a domain, on 1, ln(1 + near touches across), ln(1 + all touches across), ln(1 + crowding). w: residues a unit
// of price in the cost of a piece. least, most: fewest and most bins of a piece.
struct Par {
  float r, u[4], w;
  int least, most;
};

typedef __m512 V;  // sixteen floats

static inline V all(float x) { return _mm512_set1_ps(x); }

// Approximate natural logarithm of positive x: the exponent gives the whole part of log2; with the mantissa written 1 +
// m, log2(1 + m) is taken as m + c m (1 - m), c = 6 (3/2 - 1/ln 2), which is exact in the mean over m in 0..1.
static inline V ln(V x) {
  const V e = _mm512_getexp_ps(x), m = _mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero) - all(1);
  return (_mm512_fmadd_ps(_mm512_fnmadd_ps(m, m, m), all(0.34383f), m) + e) * all(0.6931472f);
}

// Approximate ln(1 + e^z): max(z, 0) + ln 2 (1 - |z|/5)^4, the second term being 0 from |z| = 5 on.
static inline V soft(V z) {
  const V a = _mm512_abs_ps(z), t = _mm512_max_ps(all(1) - a * all(0.2f), all(0)), q = t * t;
  return _mm512_fmadd_ps(q * q, all(0.6931472f), _mm512_max_ps(z, all(0)));
}

enum { TOP = 15 + NEAR };  // index of distance 0 in Signs: 15 lanes + NEAR

// How a touch counts in the three sums of a bin, at index TOP - d, where d = the other bin less this bin. Under FROM
// bins apart: 0. w[0]: +1 ahead, -1 behind, near touches only; w[1]: the same for all; w[2]: 1 for all. An unaligned
// load at TOP - j + i gives the weights of bin j for the sixteen bins from i on.
static const struct Signs {
  float w[3][TOP + NEAR + 16];

  Signs() {
    for (int k = 0; k < TOP + NEAR + 16; k++) {
      const int d = TOP - k, a = std::abs(d), s = a < FROM ? 0 : d > 0 ? 1 : -1;
      w[0][k] = a < NEAR ? s : 0;
      w[1][k] = s;
      w[2][k] = s * s;
    }
  }
} T;

// Cuts a chain of L residues into pieces. x, y, z: its C-alpha atoms. out receives the first residue of each piece, in
// rising order; the number of pieces is returned. f, if given, receives the three logarithmic inputs of every cut (near
// touches, all touches, crowding), CAP floats apart. The chain must hold at least S residues and P.least bins.
static inline int run(const Par& P, const float* x, const float* y, const float* z, int L, uint16_t* out,
                      float* f = nullptr) {
  alignas(64) float p[4][CAP], a[3][CAP], cost[CAP], best[CAP], g[CAP];
  const int n = std::min<int>((L + S / 2) / S, MOST);  // number of bins, L / S rounded to nearest
  const __m512i ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
                od = _mm512_add_epi32(ev, _mm512_set1_epi32(1));
  // Sums of neighbouring lanes of u followed by v: 32 values become 16, in order.
  auto pair = [&](V u, V v) { return _mm512_permutex2var_ps(u, ev, v) + _mm512_permutex2var_ps(u, od, v); };
  const float* c[3] = {x, y, z};
  const float k = 1 / P.r;
  // p[0..2]: the mean position of each bin, relative to the middle residue and in units of the reach P.r. Three levels
  // of pair() turn 128 residues into the sums of 16 bins; loads beyond L give zeros.
  for (int d = 0; d < 3; d++) {
    const V o = all(c[d][L / 2] * k), s = all(k / S);
    for (int i = 0; i < n; i += 16) {
      auto at = [&](int t) {
        const int b = S * i + 16 * t;
        return _mm512_maskz_loadu_ps(_bzhi_u32(0xffff, std::max(L - b, 0)), c[d] + b);
      };
      _mm512_store_ps(p[d] + i, _mm512_fmsub_ps(pair(pair(pair(at(0), at(1)), pair(at(2), at(3))),
                                                     pair(pair(at(4), at(5)), pair(at(6), at(7)))),
                                                s, o));
    }
    // The last bin is made of the last S residues of the chain.
    float t = 0;
    for (int i = L - S; i < L; i++) t += c[d][i];
    p[d][n - 1] = (t / S - c[d][L / 2]) * k;
  }
  // p[3]: the squared length of each position.
  for (int i = 0; i < n; i += 16) {
    const V u = _mm512_load_ps(p[0] + i), v = _mm512_load_ps(p[1] + i), w = _mm512_load_ps(p[2] + i);
    _mm512_store_ps(p[3] + i, _mm512_fmadd_ps(u, u, _mm512_fmadd_ps(v, v, w * w)));
  }
  // Touches of every bin, sixteen bins a turn. a[0]: near ones ahead less near ones behind; a[1]: the same over all
  // touches; a[2]: the sum of all touches.
  for (int i = 0; i < n; i += 16) {
    const V two = all(2), u = two * _mm512_load_ps(p[0] + i), v = two * _mm512_load_ps(p[1] + i),
            w = two * _mm512_load_ps(p[2] + i), q = all(1) - _mm512_load_ps(p[3] + i), zero = all(0);
    // Touch of bin j with the sixteen bins: max(1 - d^2 / r^2, 0), the squared distance d^2 expanded into products.
    auto touch = [&](int j) {
      return _mm512_max_ps(
          _mm512_fmadd_ps(u, all(p[0][j]),
                          _mm512_fmadd_ps(v, all(p[1][j]), _mm512_fmadd_ps(w, all(p[2][j]), q - all(p[3][j])))),
          zero);
    };
    V back = zero, on = zero, s0 = zero, s1 = zero, s2 = zero;
    int j = 0;
    // Bins at least NEAR behind all sixteen lanes, then those that need the table, then those at least NEAR ahead of
    // all.
    for (; j <= i - NEAR; j++) back += touch(j);
    for (const int e = std::min(n, i + TOP); j < e; j++) {
      const V t = touch(j);
      const int d = TOP - j + i;
      s0 = _mm512_fmadd_ps(t, _mm512_loadu_ps(T.w[0] + d), s0);
      s1 = _mm512_fmadd_ps(t, _mm512_loadu_ps(T.w[1] + d), s1);
      s2 = _mm512_fmadd_ps(t, _mm512_loadu_ps(T.w[2] + d), s2);
    }
    for (; j < n; j++) on += touch(j);
    _mm512_store_ps(a[0] + i, s0);
    _mm512_store_ps(a[1] + i, s1 + on - back);
    _mm512_store_ps(a[2] + i, s2 + on + back);
  }
  // Running sums over the bins before e. Touches within that stretch cancel, so p[0][e] and p[1][e] are the near and
  // all touches across the cut before bin e. g[e] is the running sum of all touches.
  float s0 = 0, s1 = 0, s2 = 0;
  for (int e = 0; e <= n; e++) {
    p[0][e] = s0;
    p[1][e] = s1;
    g[e] = s2;
    s0 += a[0][e];
    s1 += a[1][e];
    s2 += a[2][e];
  }
  // p[2][e]: the crowding, the mean touches a bin over up to WIN bins on either side of the cut.
  for (int e = 0; e <= n; e++) {
    const int lo = std::max(e - WIN, 0), hi = std::min(e + WIN, n);
    p[2][e] = (g[hi] - g[lo]) / (hi - lo);
  }
  // cost[e]: the price of the cut before bin e, ln(1 + e^t) of the log odds t that it splits a domain.
  for (int e = 0; e <= n; e += 16) {
    V t = all(P.u[0]);
    for (int d = 0; d < 3; d++) {
      const V h = ln(all(1) + _mm512_max_ps(_mm512_load_ps(p[d] + e), all(0)));
      if (f) _mm512_storeu_ps(f + d * CAP + e, h);
      t = _mm512_fmadd_ps(h, all(P.u[d + 1]), t);
    }
    _mm512_store_ps(cost + e, soft(t));
  }
  cost[n] = 0;  // the end of the chain is free
  // g[m - l]: the price of a piece of l bins, (l S / P.w) ln l; none for pieces under P.least bins.
  const int m = std::min(P.most, n);
  const float none = 1e30f;  // above all prices: not allowed
  for (int i = 0; i < m + 16; i += 16) {
    const V l = all(m - i) - _mm512_setr_ps(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    _mm512_store_ps(
        g + i, _mm512_mask_mul_ps(all(none), _mm512_cmp_ps_mask(l, all(P.least), _CMP_GE_OQ), l * all(S / P.w), ln(l)));
  }
  // Prices of the chain up to bin e, without cost[e], if its last piece starts at bins i .. i + 15.
  auto sum = [&](int e, int i) { return _mm512_loadu_ps(best + i) + _mm512_loadu_ps(g + m - e + i); };
  for (int i = 0; i <= n + 16; i += 16) _mm512_store_ps(best + i, all(none));
  best[0] = 0;
  // best[e]: the lowest price of bins 0 .. e - 1 with a cut before e; a[0][e]: the same without cost[e]. Lanes past e -
  // P.least stand for pieces that are too short and find none in g.
  for (int e = P.least; e <= n; e++) {
    if (e > n - P.least) e = n;  // no end may leave a last piece under P.least bins
    V t = all(none);
    for (int i = std::max(e - m, 0); i <= e - P.least; i += 16) t = _mm512_min_ps(t, sum(e, i));
    a[0][e] = _mm512_reduce_min_ps(t);
    best[e] = a[0][e] + cost[e];
  }
  int np = 0;
  // Trace back from the end: the first start whose price equals the stored minimum begins the last piece.
  for (int e = n; e > 0; np++)
    for (int i = std::max(e - m, 0);; i += 16)
      if (const unsigned h = mask_bits(_mm512_cmp_ps_mask(sum(e, i), all(a[0][e]), _CMP_LE_OQ))) {
        out[np] = S * (e = i + __builtin_ctz(h));
        break;
      }
  std::reverse(out, out + np);
  return np;
}
}

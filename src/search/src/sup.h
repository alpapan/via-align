// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// sup.h: weighted rigid superposition of point pairs, 16 independent problems at a time, one in each lane of a vector.
// Horn (J. Opt. Soc. Am. A 4:629, 1987) shows that the best value of tr(R^T B), B = sum w (b - b0)(a - a0)^T, is the
// largest root of a quartic; Theobald (Acta Cryst. A61:478, 2005) finds it by Newton steps from an upper bound; Markley
// (J. Astronaut. Sci. 41:261, 1993) writes the rotation matrix from that root without an eigenvector.
// With signed singular values x, y, z of B: lam = x+y+z, n2 = |B|^2 = x2+y2+z2, c2 = |cof B|^2 = x2y2+x2z2+y2z2, det =
// xyz, kap = (lam^2-n2)/2 = xy+xz+yz, kap^2 = c2 + 2 lam det, zet = kap lam - det = (x+y)(x+z)(y+z), R = ((kap+n2) B +
// lam cof B - B B^T B) / zet.

#pragma once
#include "simd.h"
#include <cstdint>
#include <cstring>
#include <cmath>

namespace sup {

typedef __m512 V;  // 16 floats, one superposition problem a lane

static inline V bc(float x) { return _mm512_set1_ps(x); }

static inline V fma_(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }

static inline V fnma(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }  // c - a b

static inline V fms(V a, V b, V c) { return _mm512_fmsub_ps(a, b, c); }  // a b - c

static inline V vmax(V a, V b) { return _mm512_max_ps(a, b); }

static inline V vmin(V a, V b) { return _mm512_min_ps(a, b); }

static inline V rcp(V a) { return ss_rcp(a); }

static inline V rsq(V a) { return ss_rsq(a); }

static inline V root2(V a) { return _mm512_sqrt_ps(a); }

// Three vectors that go through every operation side by side. Used as the template argument V below, it solves 48
// problems at once, so that the latencies of a long dependent chain of operations overlap.
struct V3 {
  V x, y, z;
  V3() = default;

  V3(V a) : x(a), y(a), z(a) {}

  V3(V a, V b, V c) : x(a), y(b), z(c) {}

// SUP_1, SUP_2, SUP_3 define a function f of one, two or three V3 that applies f (SUP_2: g) to x, y and z in turn.
#define SUP_1(f) \
  friend __attribute__((always_inline)) inline V3 f(const V3& a) { return {f(a.x), f(a.y), f(a.z)}; }
#define SUP_2(f, g)                                                             \
  friend __attribute__((always_inline)) inline V3 f(const V3& a, const V3& b) { \
    return {g(a.x, b.x), g(a.y, b.y), g(a.z, b.z)};                             \
  }
#define SUP_3(f)                                                                             \
  friend __attribute__((always_inline)) inline V3 f(const V3& a, const V3& b, const V3& c) { \
    return {f(a.x, b.x, c.x), f(a.y, b.y, c.y), f(a.z, b.z, c.z)};                           \
  }
  SUP_1(rcp)
  SUP_1(root2)
  SUP_2(operator/, _mm512_div_ps)
  SUP_2(vmax, vmax)
  SUP_2(operator*, _mm512_mul_ps)
  SUP_2(operator+, _mm512_add_ps)
  SUP_2(operator-, _mm512_sub_ps)
  SUP_3(fma_)
  SUP_3(fnma)
  SUP_3(fms)
};

// Compact fixed-point form of the superposition of a line, taken about the middle pair of its middle block: t =
// translation x 256, r = two rows of the rotation x 32768.
struct Kept {
  int16_t t[3], r[6];
};

// One rigid transform a lane: b = R a + t, with R stored row by row in r.
template <class V> struct Xf {
  V r[9], t[3];
};

// Weighted sums over the point pairs of each lane: ba[3p+q] = sum w b_p a_q, a = sum w a, b = sum w b, w = sum w.
template <class V> struct Sum {
  V ba[9], a[3], b[3], w;
};

typedef Xf<V> Xf16;
typedef Sum<V> Mom;

// Number of Newton steps that root() takes.
enum { NEWTON = 4 };

// Intermediate values passed from open() to root() and shut(): B = scaled covariance matrix and C = its cofactor matrix
// (both 3 x 3, row by row), ca, cb = weighted centroids of a and b, n2 = |B|^2, det = det B, c2 = |C|^2.
template <class V> struct Part {
  V B[9], C[9], ca[3], cb[3], n2, det, c2;
};

typedef Part<V> Half;

// SUP_ALL: on plain x86-64 the loops are unrolled early, so that the parts of s2::Fused that go unused are dropped.
#ifdef S128_SSE2
#define SUP_ALL _Pragma("GCC unroll 9")
#else
#define SUP_ALL
#endif

// First of the three parts of solve(): from the sums m computes the centroids, the centred and scaled covariance matrix
// B, its cofactors and the three coefficients n2, det, c2 that root() needs.
template <class V> static inline __attribute__((always_inline)) void open(const Sum<V>& m, Part<V>& h) {
  const V tiny = bc(1e-20f);  // guards against 0/0
  V iw = rcp(vmax(m.w, tiny));
  V *ca = h.ca, *cb = h.cb, B[9];
  SUP_ALL for (int k = 0; k < 3; k++) {
    ca[k] = m.a[k] * iw;
    cb[k] = m.b[k] * iw;
  }
  // Centred covariance: B_pq = sum w b_p a_q - (sum w b_p) ca_q.
  SUP_ALL for (int p = 0; p < 3; p++)
    SUP_ALL for (int q = 0; q < 3; q++) B[3 * p + q] = fnma(m.b[p], ca[q], m.ba[3 * p + q]);
  V s0 = B[0] * B[0], s1 = B[1] * B[1], s2 = B[2] * B[2];
  SUP_ALL for (int k = 3; k < 9; k += 3) {
    s0 = fma_(B[k], B[k], s0);
    s1 = fma_(B[k + 1], B[k + 1], s1);
    s2 = fma_(B[k + 2], B[k + 2], s2);
  }
  V raw = vmax(s0 + s1 + s2, tiny);
  // Scale B to a norm near 1; any scale serves, as R does not depend on it. n2 is the squared norm after scaling.
  V sc = rsq(raw);
  SUP_ALL for (int k = 0; k < 9; k++) B[k] = B[k] * sc;
  h.n2 = raw * sc * sc;
  // Cofactors: row p is the cross product of the two other rows of B.
  V C[9];
  SUP_ALL for (int p = 0; p < 3; p++) {
    const V* u = B + 3 * ((p + 1) % 3);
    const V* v = B + 3 * ((p + 2) % 3);
    C[3 * p + 0] = fms(u[1], v[2], u[2] * v[1]);
    C[3 * p + 1] = fms(u[2], v[0], u[0] * v[2]);
    C[3 * p + 2] = fms(u[0], v[1], u[1] * v[0]);
  }
  h.det = fma_(B[0], C[0], fma_(B[1], C[1], B[2] * C[2]));
  s0 = C[0] * C[0];
  s1 = C[1] * C[1];
  s2 = C[2] * C[2];
  SUP_ALL for (int k = 3; k < 9; k += 3) {
    s0 = fma_(C[k], C[k], s0);
    s1 = fma_(C[k + 1], C[k + 1], s1);
    s2 = fma_(C[k + 2], C[k + 2], s2);
  }
  h.c2 = s0 + s1 + s2;
  SUP_ALL for (int k = 0; k < 9; k++) h.B[k] = B[k], h.C[k] = C[k];
}

// Second part: finds lam, the largest root of f = kap^2 - 2 lam det - c2, by Newton steps from above. Returns the
// coefficients of the formula for R: iz = 1/zet, k1 = (kap+n2)/zet, k2 = lam/zet.
template <class V> static inline void root(const V n2, const V det, const V c2, V& iz, V& k1, V& k2) {
  const V tiny = bc(1e-20f);
  // Start above the root: kap <= sqrt(3 c2) (Cauchy-Schwarz), so lam^2 <= n2 + 2 sqrt(3 c2).
  V u = vmax(c2 * bc(12.f), tiny);
  u = root2(u) + n2;
  V lam = root2(u) * bc(1.0003f);  // small margin keeps the start above the root despite rounding
  // floor_: lower limit of zet (collinear points)
  const V half = bc(0.5f), hn = n2 * half, d2 = det + det, floor_ = bc(1e-7f);
  V kap, zet;
  for (int it = 0; it < NEWTON; it++) {  // df/dlam = 2 zet, so the step is f / (2 zet)
    kap = fms(lam * half, lam, hn);
    zet = vmax(fms(kap, lam, det), floor_);
    V f = fms(kap, kap, fma_(lam, d2, c2));
    lam = lam - f * half / zet;
  }
  kap = fms(lam * half, lam, hn);
  zet = vmax(fms(kap, lam, det), floor_);
  iz = rcp(zet);
  k1 = (kap + n2) * iz;
  k2 = lam * iz;
}

// Third part: R = k1 B + k2 C - iz B B^T B, then t = cb - R ca.
template <class V>
static inline __attribute__((always_inline)) void shut(const Part<V>& h, V iz, V k1, V k2, Xf<V>& o) {
  const V *B = h.B, *C = h.C, *ca = h.ca, *cb = h.cb, n2 = h.n2;
  // G = B B^T (symmetric; G22 from the trace n2) and T = G B. Neither depends on lam.
  V G00 = fma_(B[0], B[0], fma_(B[1], B[1], B[2] * B[2])), G11 = fma_(B[3], B[3], fma_(B[4], B[4], B[5] * B[5]));
  V G22 = n2 - G00 - G11;
  V G01 = fma_(B[0], B[3], fma_(B[1], B[4], B[2] * B[5])), G02 = fma_(B[0], B[6], fma_(B[1], B[7], B[2] * B[8]));
  V G12 = fma_(B[3], B[6], fma_(B[4], B[7], B[5] * B[8]));
  V T[9];
  SUP_ALL for (int q = 0; q < 3; q++) {
    T[q] = fma_(G00, B[q], fma_(G01, B[3 + q], G02 * B[6 + q]));
    T[3 + q] = fma_(G01, B[q], fma_(G11, B[3 + q], G12 * B[6 + q]));
    T[6 + q] = fma_(G02, B[q], fma_(G12, B[3 + q], G22 * B[6 + q]));
  }
  SUP_ALL for (int k = 0; k < 9; k++) o.r[k] = fnma(T[k], iz, fma_(C[k], k2, B[k] * k1));
  SUP_ALL for (int p = 0; p < 3; p++)
    o.t[p] = fnma(o.r[3 * p], ca[0], fnma(o.r[3 * p + 1], ca[1], fnma(o.r[3 * p + 2], ca[2], cb[p])));
}

}

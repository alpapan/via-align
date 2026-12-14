// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// frame.h: puts each chain into a coordinate frame derived from its own C-alpha atoms, so that no later step depends on
// where the file placed it.
// The origin is the centroid of the C-alpha atoms; the axes come from sums of their positions weighted by Legendre
// polynomials of the position along the chain.
// All sums use differences to the first C-alpha in units of 1/1000 A, which are whole numbers: a translation of the
// file changes no bit of the result, and a rotation changes no more than its rounding does.

#pragma once
#include "common.h"

namespace fr {
// Vectors of eight lanes in every build, so that sums are formed in the same order everywhere.
typedef float V __attribute__((vector_size(32), may_alias));
typedef int I __attribute__((vector_size(32), may_alias));

// Adding and subtracting WHOLE (1.5 * 2^23) rounds a float to a whole number; KILO and MILLI convert between A and
// 1/1000 A.
static const float WHOLE = 12582912.f, KILO = 1000, MILLI = 0.001f;

// Rigid transform of one chain: new = r * (old - first C-alpha) + c.
struct Frame {
  float o[3], r[3][3], c[3];  // o: first C-alpha, 1/1000 A; r: axes as rows; c: offset, A
};

// Difference in A between a file coordinate x (A) and the origin o (1/1000 A), with x rounded to whole 1/1000 A first.
template <class T> static inline T from(T x, float o) { return MILLI * (x * KILO + WHOLE - WHOLE - o); }

// Applies the frame to a point or a vector of points in place. whole: x, y, z are as in the file; otherwise they are
// already differences to f.o in A.
template <bool whole, class T> static inline void turn(const Frame& f, T& x, T& y, T& z) {
  const T a = whole ? from(x, f.o[0]) : x, b = whole ? from(y, f.o[1]) : y, d = whole ? from(z, f.o[2]) : z;
  x = f.r[0][0] * a + f.r[0][1] * b + (f.r[0][2] * d + f.c[0]);
  y = f.r[1][0] * a + f.r[1][1] * b + (f.r[1][2] * d + f.c[1]);
  z = f.r[2][0] * a + f.r[2][1] * b + (f.r[2][2] * d + f.c[2]);
}

// Applies the frame to all residues of atom type a of the chain. It works on whole vectors of eight, so entries behind
// c.L are overwritten too: the arrays must be padded afterwards.
template <bool whole> static inline void turn(const Frame& f, Chain& c, int a) {
  const Frame g = f;
  for (int i = 0; i < c.L; i += 8) turn<whole>(g, *(V*)(c.x[a] + i), *(V*)(c.y[a] + i), *(V*)(c.z[a] + i));
}

// Computes the frame of chain c from its C-alpha atoms. The first axis is the strongest Legendre-weighted sum, the
// third is normal to it and to a second sum, and the centroid goes to the origin. If no sum has a length, the axes of
// the file stay.
static inline void find(Frame& f, const Chain& c) {
  enum { K = 4 };  // highest Legendre degree used

  const float* p[3] = {c.x[A_CA], c.y[A_CA], c.z[A_CA]};
  const float L = c.L, per = 1 / L;
  // Start from the identity: origin at the first C-alpha, rounded to whole 1/1000 A.
  for (int k = 0; k < 3; k++) {
    f.o[k] = c.L ? p[k][0] * KILO + WHOLE - WHOLE : 0;
    f.c[k] = 0;
    for (int j = 0; j < 3; j++) f.r[k][j] = j == k;
  }
  // s[0]: plain sum of the differences; s[j]: sum weighted by the polynomial of degree j. at: residue index of each
  // lane.
  V s[K + 1][3] = {}, at = {0, 1, 2, 3, 4, 5, 6, 7};
  for (int i = 0; i < c.L; i += 8, at += 8) {
    // t is the position along the chain mapped to -1 .. 1; w holds the Legendre polynomials of degree 1 to 4 at t.
    const V t = (2 * at + (1 - L)) * per, q = t * t,
            w[K] = {t, 1.5f * q - 0.5f, t * (2.5f * q - 1.5f), (4.375f * q - 3.75f) * q + 0.375f};
    for (int k = 0; k < 3; k++) {
      const V d = (V)((I)from(*(const V*)(p[k] + i), f.o[k]) & (at < L));  // lanes at or behind L are set to zero
      s[0][k] += d;
      for (int j = 0; j < K; j++) s[j + 1][k] += w[j] * d;
    }
  }
  // Add up the eight lanes in double precision, in a fixed order.
  double u[K + 1][3], e[3][3];
  for (int j = 0; j <= K; j++)
    for (int k = 0; k < 3; k++) {
      const V& v = s[j][k];
      u[j][k] = ((double)v[0] + v[1] + v[2] + v[3]) + ((double)v[4] + v[5] + v[6] + v[7]);
    }
  auto cross = [](const double* a, const double* b, double* o) {
    for (int k = 0; k < 3; k++) o[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
  };
  // Among of(u[j]) for j = 1 .. K, writes the longest vector to o as a unit vector; the factor 2j + 1 compares the
  // polynomials at equal norm. Returns false if none has a length.
  auto best = [&](double* o, auto of) {
    double top = 1e-9, n = 0;  // top: least weighted squared length accepted, A^2
    for (int j = 1; j <= K; j++) {
      double v[3];
      of(u[j], v);
      const double x = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
      if ((2 * j + 1) * x > top) top = (2 * j + 1) * x, n = x, std::copy(v, v + 3, o);
    }
    for (int k = 0; n > 0 && k < 3; k++) o[k] /= std::sqrt(n);
    return n > 0;
  };
  if (best(e[0], [](const double* a, double* v) { std::copy(a, a + 3, v); }) &&
      best(e[2], [&](const double* a, double* v) { cross(e[0], a, v); })) {
    cross(e[2], e[0], e[1]);
    for (int k = 0; k < 3; k++)
      for (int j = 0; j < 3; j++) f.r[k][j] = e[k][j];
  }
  // The offset moves the centroid of the C-alpha atoms (u[0] / L) to the origin.
  for (int k = 0; c.L && k < 3; k++) f.c[k] = -(f.r[k][0] * u[0][0] + f.r[k][1] * u[0][1] + f.r[k][2] * u[0][2]) / c.L;
}
}

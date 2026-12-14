// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// dmath.h: exp, log and related functions built from + - * / and sqrt alone, so that every build, library and processor
// rounds alike.
// The builds are compiled with -ffp-contract=off, so no multiply and add is fused.
// Standard series: exp r = sum r^k / k!; ln m = 2 atanh((m - 1) / (m + 1)); erf x = 2 / sqrt(pi) exp(-x^2) sum (2
// x^2)^k x / (1 3 5 .. (2k + 1)).
// All work is done in doubles; the float forms use fewer terms (errors under 1e-9) and round once, at the return.

#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace dm {
// ln 2 is split for exact range reduction: LN2H is its nearest float, LN2L is ln 2 minus LN2H.
constexpr double LN2 = 0.693147180559945309417232121458, LN2H = (float)LN2, LN2L = -1.904654299957768e-9,
                 ROOT2 = 1.41421356237309504880, INF = __builtin_inf();

// The bit pattern of a double.
inline uint64_t bits(double x) {
  uint64_t b;
  memcpy(&b, &x, 8);
  return b;
}

// The double with the given bit pattern.
inline double real(uint64_t b) {
  double x;
  memcpy(&x, &b, 8);
  return x;
}

// 2^k, made by writing the biased exponent field; valid for -1022 <= k <= 1023 (normal numbers).
inline double two(int k) { return real(uint64_t(k + 1023) << 52); }

// exp(x) with the series taken up to r^N / N!. Overflow gives INF, x under -745.2 gives 0, NaN is returned as it is.
template <int N> inline double ex(double x) {
  if (!(x < 709.7)) return x > 0 ? INF : x;
  if (x < -745.2) return 0;
  // Range reduction: x = k ln 2 + r, k the nearest integer to x / ln 2; the split ln 2 keeps r accurate.
  const int k = x * (1 / LN2) + (x < 0 ? -.5 : .5);
  const double r = x - k * LN2H - k * LN2L;
  // Horner form of sum r^i / i!; c runs from N! down to 0! and the coefficients are 1 / c.
  double c = 1, p;
  for (int i = 2; i <= N; i++) c *= i;
  p = 1 / c;
#pragma GCC unroll 16
  for (int i = N; i > 0; i--) c /= i, p = p * r + 1 / c;
  // 2^k is applied in two factors, so that each stays a normal number for every k that can occur.
  return p * two(k >> 1) * two(k - (k >> 1));
}

// Splits x = 2^e m with m in about (sqrt(1/2), sqrt 2], sets e and returns ln m, by N terms of the atanh series beyond
// the leading 2 s. With e = 0: x = 0 gives -INF, +INF gives itself, negative x or NaN gives NaN.
template <int N> inline double lg(double x, double& e) {
  if (e = 0; !(x > 0 && x < INF)) return x == 0 ? -INF : x > 0 ? x : __builtin_nan("");
  if (x < 0x1p-1022) x *= 0x1p54, e = -54;  // subnormal: scaled up into the normal range
  // low: the mantissa bits; up = 1 if they exceed those of sqrt 2: then m is halved and e is one more.
  const uint64_t b = bits(x), low = b & (1ull << 52) - 1, up = low > (bits(ROOT2) & (1ull << 52) - 1);
  e += int(b >> 52) - 1023 + int(up);
  // ln m = 2 atanh s = 2 s (1 + w / 3 + w^2 / 5 + ..) with s = (m - 1) / (m + 1), w = s^2.
  const double m = real(low | 1023 - up << 52), s = (m - 1) / (m + 1), w = s * s;
  double p = 1. / (2 * N + 1);
#pragma GCC unroll 16
  for (int i = N - 1; i > 0; i--) p = p * w + 1. / (2 * i + 1);
  return 2 * s + 2 * s * w * p;
}

// Natural logarithm with N series terms: e ln 2 + ln m, the small parts summed first.
template <int N> inline double ln(double x) {
  double e;
  const double l = lg<N>(x, e);
  return e * LN2H + (l + e * LN2L);
}

// Base-2 logarithm with N series terms.
template <int N> inline double lb(double x) {
  double e;
  const double l = lg<N>(x, e);
  return e + l * (1 / LN2);
}

inline double exp(double x) { return ex<13>(x); }

inline double log(double x) { return ln<11>(x); }

// x^y as exp(y ln x). Precondition: x >= 0.
inline double pow(double x, double y) { return y == 0 ? 1 : x == 0 ? (y > 0 ? 0 : INF) : exp(y * log(x)); }

// Error function by the series of the head, summed until a term falls under 1e-17 of the sum. From |x| = 6 on the
// result is -1 or 1; NaN gives 1.
inline double erf(double x) {
  const double a = std::fabs(x), w = 2 * a * a;
  double t = a, s = a;
  if (!(a < 6)) return x < 0 ? -1 : 1;
  for (int k = 3; t > s * 1e-17; k += 2) s += t *= w / k;
  s *= 1.12837916709551257390;  // 2 / sqrt(pi)
  s = std::min(s * exp(-a * a), 1.);
  return x < 0 ? -s : s;
}

// Float forms: computed in double, some with shorter series, and rounded to float once at the return.
inline float expf(float x) { return ex<8>(x); }

inline float logf(float x) { return ln<5>(x); }

inline float log2f(float x) { return lb<5>(x); }

inline float log1pf(float x) { return ln<5>(1. + x); }
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// exact_math.hpp: exp, log, log2 and pow from additions, multiplications and divisions alone,
// so that they give the same bits with every compiler and C library. Needs -ffp-contract=off.
// In double, exp and log are within two units in the last place. The float forms are worked out in double and rounded once.
//
// The split of ln 2 into two constants and the form of the logarithm follow fdlibm, whose notice reads:
//
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
//   Developed at SunPro, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this
//   software is freely granted, provided that this notice
//   is preserved.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace portable {
namespace detail {
constexpr double LN2_HI = 0x1.62e42feep-1, LN2_LO = 0x1.a39ef35793c76p-33;   // ln 2 in two parts; k * LN2_HI is exact for |k| < 2^21
constexpr double LOG2E = 0x1.71547652b82fep0;
constexpr double INF = std::numeric_limits<double>::infinity(), NAN_ = std::numeric_limits<double>::quiet_NaN();

inline double two_to(int k) { const uint64_t b = uint64_t(k + 1023) << 52; double d; std::memcpy(&d, &b, 8); return d; }   // -1022 <= k <= 1023
inline double scale(double v, int k) { return v * two_to(k / 2) * two_to(k - k / 2); }                                     // v * 2^k, |k| <= 2044
inline int nearest(double x) { return int(x + (x < 0 ? -0.5 : 0.5)); }

// exp(r) for |r| <= 0.35: Taylor series up to r^13.
inline double exp_small(double r) {
    double p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0; p = p * r + 1.0 / 39916800.0; p = p * r + 1.0 / 3628800.0; p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0; p = p * r + 1.0 / 5040.0; p = p * r + 1.0 / 720.0; p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0; p = p * r + 1.0 / 6.0; p = p * r + 0.5;
    return 1.0 + (r + r * r * p);
}

// x = m * 2^e with m between sqrt(1/2) and sqrt(2); returns ln m = 2 atanh((m - 1) / (m + 1)). x is positive and finite.
inline double log_of_mantissa(double x, int& e) {
    e = 0;
    if (x < 0x1p-1022) { x *= 0x1p54; e = -54; }
    uint64_t b; std::memcpy(&b, &x, 8);
    e += int(b >> 52) - 1023;
    b = (b & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
    double m; std::memcpy(&m, &b, 8);
    if (m > 0x1.6a09e667f3bcdp0) { m *= 0.5; ++e; }
    const double f = m - 1.0, s = f / (2.0 + f), z = s * s;
    double p = 2.0 / 23;
    p = p * z + 2.0 / 21; p = p * z + 2.0 / 19; p = p * z + 2.0 / 17; p = p * z + 2.0 / 15; p = p * z + 2.0 / 13;
    p = p * z + 2.0 / 11; p = p * z + 2.0 / 9; p = p * z + 2.0 / 7; p = p * z + 2.0 / 5; p = p * z + 2.0 / 3;
    return f - s * (f - z * p);   // 2 s = f - s f
}

inline double exp_d(double x) {
    if (x != x) return x;
    if (x > 709.8) return INF;
    if (x < -745.2) return 0.0;
    const int k = nearest(x * LOG2E);
    return scale(exp_small((x - k * LN2_HI) - k * LN2_LO), k);
}
inline double log_d(double x) {
    if (!(x > 0)) return x == 0 ? -INF : NAN_;
    if (x == INF) return x;
    int e; const double m = log_of_mantissa(x, e);
    return e * LN2_HI + (m + e * LN2_LO);
}
inline double log2_d(double x) {
    if (!(x > 0)) return x == 0 ? -INF : NAN_;
    if (x == INF) return x;
    int e; const double m = log_of_mantissa(x, e);
    return e + m * LOG2E;
}
// x^y for floats. A negative x gives a number only if y is whole.
inline float pow_f(float x, float y) {
    if (y == 0 || x == 1) return 1.0f;
    if (x != x || y != y) return x + y;
    const double a = std::fabs(double(x));
    bool minus = false;
    if (std::signbit(x)) {
        const bool whole = std::floor(y) == y;
        if (!whole && a != 0 && a != INF) return float(NAN_);
        minus = whole && std::fabs(y) < 0x1p24f && (int32_t(y) & 1);
    }
    const double v = a == 1 ? 1.0 : exp_d(double(y) * log_d(a));
    return float(minus ? -v : v);
}
template <class T> using Out = std::conditional_t<std::is_same<T, float>::value, float, double>;
}  // namespace detail

template <class T> inline detail::Out<T> exact_exp(T x) { return detail::Out<T>(detail::exp_d(double(x))); }
template <class T> inline detail::Out<T> exact_log(T x) { return detail::Out<T>(detail::log_d(double(x))); }
template <class T> inline detail::Out<T> exact_log2(T x) { return detail::Out<T>(detail::log2_d(double(x))); }
inline float exact_pow(float x, float y) { return detail::pow_f(x, y); }
template <class A, class B> void exact_pow(A, B) = delete;   // only float to the power of float is provided
}  // namespace portable

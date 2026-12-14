// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// SIMD evaluation of the pair term phi of the score S, at several levels of accuracy. Inputs are squared C-alpha
// distances from coordinates pre-scaled by SA (first chain) and SB (second chain). Each routine returns two factors num
// and r, with phi = THETA * num * r per lane.

#pragma once
#include "kvec.hpp"
#include <cmath>
namespace kern {
// Coordinate scale for the first chain, 1 / sqrt(1600 * ln 2) per Angstrom. With a and b scaled by it, exp(-(d/20 A)^2)
// equals 2^-t for t = (a + b)^2.
constexpr float SA = 0.030028006f;

// Coordinate scale for the second chain. Its squared distances come out four times too large, so sqrt(u * v4) is
// directly the cross term 2ab of (a + b)^2.
constexpr float SB = 2 * SA;
constexpr float THETA = 0.2f;  // the 0.2 of phi, also the score of one aligned pair

// One term per lane. u = (SA*a)^2 and v4 = (SB*b)^2 must be positive. Gives num = t - 10*|u - v4/4| and r = 2^-t / t,
// so num * r = (1 - 5*|a-b|/d) * exp(-(d/20)^2). G: 0 is fine (rsqrt, rcp and a polynomial), 1 and 2 are quick bit
// tricks.
template <int G>
KERN_INLINE void term(vf u, vf v4, vf& num, vf& r) {
    // sum = a^2 + b^2 and dif = a^2 - b^2 in scaled units; |dif| / t equals |a-b| / (a+b).
    const vf sum = fma(all(0.25f), v4, u), dif = fnma(all(0.25f), v4, u);
    if (G == 0) {
        // p * rsqrt(p) is sqrt(u * v4) = 2ab.
        const vf p = u * v4, t = fma(p, rsqrt(p), sum);
        num = fnma(all(10.0f), vabs(dif), t);
        // q approximates 2^(t/4) by a cubic; q^4 is 2^t.
        vf q = fma(t, fma(t, fma(t, all(1.41797742e-03f), all(1.32925840e-02f)), all(1.74561576e-01f)), all(1.0f));
        q = q * q;
        r = rcp(q * q * t);
    } else {
        // Averaging the bit patterns of two positive floats approximates their geometric mean, here sqrt(u * v4) = 2ab.
        // The average is taken per 16-bit half.
        vf t = sum + (vf)_mm256_avg_epu16((__m256i)u, (__m256i)v4);
        num = fnma(all(10.0f), vabs(dif), t);
        // The clamp keeps the exponent arithmetic below from going negative; t = 100 is a mean distance d of about 166
        // A. G == 1 omits it and is for callers that know t stays small.
        if (G == 2) t = vmin(t, all(100.0f));
        // Treats float bits as a scaled logarithm: bits(2^-t / t) is about (254 - t) * 2^23 - bits(t). The 0.1169
        // centres the error of this approximation.
        const vf y = fnma(t, all(8388608.0f), all(8388608.0f * (254.0f - 0.1169f)));
        r = (vf)((vu) __builtin_convertvector(y, vi) - (vu)t);
    }
}

// Most accurate single-precision form of term, with the same inputs and outputs; the root and the reciprocal each get
// one Newton step. Where one of the two distances is close to zero, num is NaN, so the caller's sum turns NaN and the
// caller can fall back to another routine.
KERN_INLINE void term_finest(vf u, vf v4, vf& num, vf& r) {
    const vf sum = fma(all(0.25f), v4, u), dif = fnma(all(0.25f), v4, u), p = u * v4;
    // One Newton step refines sqrt(p). t is clamped to 100 and split into integer part i and fraction f.
    const vf s = rsqrt(p), q = p * s, t0 = fma(q * 0.5f, fnma(q, s, all(1.0f)), q) + sum, t = vmin(t0, all(100.0f));
    const vi i = __builtin_convertvector(t, vi);
    const vf f = t - __builtin_convertvector(i, vf);
    // Degree 4 polynomial for 2^f with f in [0, 1).
    const vf e = fma(
        f, fma(f, fma(f, fma(f, all(1.35342564e-2f), all(5.20108100e-2f)), all(2.41443546e-1f)), all(6.93003547e-1f)),
        all(1.00000262e+0f));
    const vf gap = vabs(dif);
    // sum - gap is twice the smaller of the two scaled squared distances; the bound corresponds to a distance of about
    // 0.5 A.
    num = sum - gap < 5e-4f ? all(__builtin_nanf("")) : fnma(all(10.0f), gap, t);
    // Adding i to the exponent field multiplies by 2^i, giving d = t * 2^t. One Newton step refines the reciprocal.
    const vf d = (vf)((vi)(e * t) + (i << 23)), c = rcp(d);
    r = fma(c, fnma(d, c, all(1.0f)), c);
}
}  // namespace kern

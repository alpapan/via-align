// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// fine.h: for 64 couples at a time, counts how many of the four lDDT thresholds (0.5, 1, 2, 4 A) each passes, in
// integer arithmetic without square roots (lDDT: Mariani et al., Bioinformatics 29:2722, 2013).
// A couple is two aligned pairs whose distance dA in chain A is compared with the distance dB in chain B.
// With a, b the squared distances, dA - dB = (a - b) / (dA + dB) and (dA + dB)^2 = 2 (a + b) - (dA - dB)^2.
// The difference a - b is kept in 16-bit words; the reciprocal of dA + dB is looked up from the high bytes of the two
// words.
// Points are stored as in cpl.h, at 2^(SH / 2) times its units.

#pragma once
#include "tri.h"

namespace fine {
typedef __m512i I;

enum { Q = 4 };  // steps per Angstrom of the quantised difference dA - dB

// Lookup tables for Tile::steps. by: reciprocal of dA + dB; kept: thresholds passed by a quantised difference; low,
// word: byte shuffles.
struct alignas(64) Tabs {
  uint8_t by[128], kept[128], low[64], word[2][64];

  // mean: fixed value (A^2) that stands for the unknown (dA - dB)^2 in (dA + dB)^2 = 2 (a + b) - (dA - dB)^2.
  Tabs(float mean = 4) {
    // by[] is indexed by the low seven bits of the average of the two high bytes of -d^2/2; kept[] by the seven-bit
    // signed difference in steps of 1/Q A, rounded down.
    for (int i = 0; i < 128; i++) {
      // s = a + b in A^2 for this index. least = lower bound on |dA - dB|, given that one of the two distances is
      // within cpl::RAD.
      const float s = (127.75f - i) * 1024 / cpl::UNIT2,
                  least = std::max(sqrtf(std::max(s - cpl::RAD * cpl::RAD, 0.f)) - cpl::RAD, 0.f);
      // Fixed-point reciprocal of dA + dB, limited to a byte; 255 also where the difference must exceed 3.9 A.
      by[i] = least > 3.9f
                  ? 255
                  : std::min<int>(
                        lrintf(Q * 131072 / (cpl::UNIT2 * sqrtf(std::max(2 * s - std::max(mean, least * least), 1.f)))),
                        255);
      // e = |dA - dB| in A at the middle of the step; indices from 64 on are the negative differences.
      const float e = (i < 64 ? i + 0.5f : 127.5f - i) / Q;
      kept[i] = (e < 0.5f) + (e < 1.f) + (e < 2.f) + (e < 4.f);  // how many of the four lDDT thresholds e passes
    }
    // low picks the low byte of each word where tri::TB.pick picks the high one. word[h] spreads the reciprocal bytes
    // into the low bytes of the words of row pair h (index 128 at the odd bytes gives a zero high byte).
    for (int i = 0; i < 64; i++) {
      low[i] = tri::TB.pick[i] - 1;
      for (int h = 0; h < 2; h++) word[h][i] = i & 1 ? 128 : 4 * (i >> 1 & 3) + 2 * h + (i >> 3 & 1);
    }
  }
};

// The tables of Tabs, and tri::TB.pick, held in registers, with the kernel that uses them.
struct Tile {
  I by0, by1, k0, k1, high, low, w0, w1;

  Tile(const Tabs& T) {
    auto ld = [](const void* p) { return _mm512_load_si512(p); };
    by0 = ld(T.by);
    by1 = ld(T.by + 64);
    k0 = ld(T.kept);
    k1 = ld(T.kept + 64);
    high = ld(tri::TB.pick);
    low = ld(T.low);
    w0 = ld(T.word[0]);
    w1 = ld(T.word[1]);
  }

  // Compares four rows with sixteen columns. p[0..3] are the rows, as four arrays st entries apart (xy and zw of A,
  // then of B); X, Y are the columns in A and B. Byte 4 c + r of the result is the number of thresholds passed by
  // column c and row r. ha, hb receive the high bytes of -d^2/2 in A and B, in the same order (near: >= -cpl::NEAR).
  template <int SH> inline __attribute__((always_inline)) I steps(const cpl::Col& X, const cpl::Col& Y,
                                                                  const int32_t* p, int st, I& ha, I& hb) const {
    auto d = [&](const cpl::Col& c, const int32_t* q) {
      const I x = cpl::dist1(c.n, c.xy, c.zc, q, q + st);
      return SH ? _mm512_srai_epi32(x, SH) : x;
    };
    // -d^2/2 of two adjacent rows, packed with saturation into 16-bit words.
    auto two = [&](const cpl::Col& c, const int32_t* q) { return _mm512_packs_epi32(d(c, q), d(c, q + 1)); };
    const I a0 = two(X, p), a1 = two(X, p + 2), b0 = two(Y, p + 2 * st), b1 = two(Y, p + 2 * st + 2);
    ha = _mm512_permutex2var_epi8(a0, high, a1);
    hb = _mm512_permutex2var_epi8(b0, high, b1);
    // The reciprocal of dA + dB, looked up by the average of the two high bytes.
    const I r = _mm512_permutex2var_epi8(by0, _mm512_avg_epu8(ha, hb), by1);
    // (a - b) times the reciprocal: the high half of each product is dA - dB in steps of 1/Q A.
    const I q0 = _mm512_mulhi_epi16(_mm512_sub_epi16(a0, b0), _mm512_shuffle_epi8(r, w0)),
            q1 = _mm512_mulhi_epi16(_mm512_sub_epi16(a1, b1), _mm512_shuffle_epi8(r, w1));
    // The low byte of each quotient indexes kept[] (its low seven bits are used).
    return _mm512_permutex2var_epi8(k0, _mm512_permutex2var_epi8(q0, low, q1), k1);
  }
};
}

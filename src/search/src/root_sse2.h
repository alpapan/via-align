// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// root_sse2.h: part of root2.h, the roots and threshold counts for the SSE2 forms of cnt2.h and tri2.h; the numbers
// are those of root2.h. A vector of bytes holds one row against sixteen columns.

namespace q {
S2_MORE

// CLOSE: the largest index of a squared distance, read as a signed byte, whose root counts as far.
enum { CLOSE = -2 - cpl::NEAR };

// pair: the knots of two neighbouring bytes at once, at the byte offset that paired() gives. over[k]: the largest
// difference of two roots that passes threshold k.
static const struct alignas(64) Tabs {
  uint16_t pair[32 * 256];
  uint8_t over[4][16];

  Tabs() : pair() {
    for (int i = 0; i < 1024; i++) pair[(i & 31) + (i >> 5) * 256] = TB.knot[i & 31] | TB.knot[i >> 5] << 8;
    for (int k = 0; k < 4; k++) {
      int d = 0;
      while ((TB.kept[d + 1] & 7) >= 4 - k) d++;
      memset(over[k], d, 16);
    }
    // The counts must fall step by step, and CLOSE must part the roots as OUTSIDE does.
    for (int d = 0; d < 64; d++)
      if ((TB.kept[d] & 7) != (d <= *over[0]) + (d <= *over[1]) + (d <= *over[2]) + (d <= *over[3])) abort();
    if (TB.root[128 + CLOSE] < 128 || TB.root[129 + CLOSE] >= 128) abort();
  }
} T;

// Sixteen dwords from p on: the even ones to c[0..1], the odd ones to c[2..3].
S2_IN void columns(Q* c, const int32_t* p) {
  for (int h = 0; h < 2; h++) {
    const __m128 a = (__m128)lu(p + 8 * h), b = (__m128)lu(p + 8 * h + 4);
    c[h] = (Q)_mm_shuffle_ps(a, b, 0x88);
    c[2 + h] = (Q)_mm_shuffle_ps(a, b, 0xdd);
  }
}

// Four rows: r[0] xy, r[1] z with the high word of unit[0] in place of w, r[2] -|p|^2/2 + unit[2].
S2_IN void rows(Q* r, const int32_t* xy, const int32_t* zw, const int32_t* unit) {
  const Q u = d32(unit[0]), z = lu(zw);
  r[0] = lu(xy);
  r[1] = either(both(z, d32(0xffff)), u);
  r[2] = add(dot(z, u), d32(unit[2]));
}

// Roots::step<true>() for row K of r against the columns c (xy at c[0..3], zw at c[4..7]).
template <int K> S2_IN Q index(const Q* c, const Q* r) {
  const Q xy = lane<K>(r[0]), z = lane<K>(r[1]), n = lane<K>(r[2]);
  auto d = [&](int k) __attribute__((always_inline)) { return add(add(dot(c[k], xy), n), dot(c[4 + k], z)); };
  return either(_mm_srli_epi16(_mm_packs_epi32(d(0), d(1)), 8), both(_mm_packs_epi32(d(2), d(3)), w16(0xff00)));
}

// Byte offsets into T.pair for the indices i.
S2_IN Q paired(Q i) { return both(_mm_srli_epi16(i, 1), w16(0x3e3e)); }

// Roots::of() for the indices at i, whose paired() offsets lie at j.
S2_IN Q root(const Q* i, const Q* j) { return _mm_avg_epu8(_mm_avg_epu8(words(T.pair, j), *i), *i); }

// Minus the number of thresholds that the difference of the roots a and b fails (0 to 4).
S2_IN Q fails(Q a, Q b) {
  const Q d = apart(a, b);
  return add8(add8(over8(d, ld(T.over[0])), over8(d, ld(T.over[1]))),
              add8(over8(d, ld(T.over[2])), over8(d, ld(T.over[3]))));
}
}  // namespace q

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tri4.h: part of tri.h: the form of tiles() for the 512-bit build under SS_WIDE, with the roots of root4.h.
// It must give the same numbers as the other forms of tiles().

namespace z4 {
Z4_NAMES

// Added to an absolute byte difference: a difference of cnt::WIDEST or more, which passes no threshold, then has its
// top bit set, and the byte shuffle in steps() returns 0 for it.
enum { LIFT = 128 - cnt::WIDEST };

// Table for the byte shuffle in steps(): the low three bits of cnt::TB.kept[d], stored at index (d + LIFT) & 15.
// Differences from 14 up to WIDEST - 1 share the entry of d = 14. The constructor aborts unless kept[14] and
// kept[WIDEST - 1] agree in these bits and those of kept[WIDEST] are zero.
static const struct alignas(16) Kept {
  uint8_t x[16];

  Kept() {
    for (int i = 0; i < 16; i++) x[i] = cnt::TB.kept[std::min((i - LIFT) & 15, 14)] & 7;
    if ((cnt::TB.kept[14] ^ cnt::TB.kept[cnt::WIDEST - 1] | cnt::TB.kept[cnt::WIDEST]) & 7) abort();
  }
} KEPT;

// Fills out[u] for every tile u named in w.todo, a list of (number of groups, tile) that a zero count ends. The groups
// are taken in turn from w.list. For each group the distances in both chains are formed, reduced to root bytes and
// compared; eight sums per tile are kept in bytes and written as 16 int32 each (N1 .. M2).
static inline __attribute__((always_inline)) void tiles(Work& w, int32_t (*out)[8][16]) {
  const uint16_t* l = w.list + 2;
  const Roots root;
  const Z tab = quad(KEPT.x);
  const int32_t* const p = w.p[0];
  const uint8_t* const v = w.v;
  for (const int32_t* d = w.todo; d[0]; d += 2) {
    const int u = d[1];
    const Cols A(w.q[0] + 15 * u, w.q[1] + 15 * u, w.unit), B(w.q[2] + 15 * u, w.q[3] + 15 * u, w.unit + 1);
    const Z from = _mm512_shuffle_epi8(quad(w.u + 15 * u), ld(T4.wide));
    Z n1 = _mm512_setzero_si512(), n2 = n1, c1 = n1, c2 = n1, p1 = n1, p2 = n1, m1 = n1, m2 = n1;
    // KEPT entry of |a - b|, byte by byte. The signed minimum caps lifted differences at LIFT + 14 and leaves those
    // with the top bit set, which are negative, as they are.
    auto steps = [&](Z a, Z b) __attribute__((always_inline)) {
      return _mm512_shuffle_epi8(
          tab, _mm512_min_epi8(_mm512_add_epi8(_mm512_abs_epi8(_mm512_sub_epi8(a, b)), b8(+LIFT)), b8(LIFT + 14)));
    };
    // Adds one group to the sums. ka, kb: bytes that pass `far` and whose root in the first, second chain exceeds
    // T4.out. o compares the chains lane on lane, x takes the second chain one 32-bit lane further on, y the first
    // chain; a mask moved by 4 bits belongs to the operand that was moved by one lane (4 bytes).
    auto rest = [&](Z i, Z j, __mmask64 far) __attribute__((always_inline)) {
      const Z a = root.of(i), b = root.of(j), one = ld(T4.one), out = ld(T4.out);
      const __mmask64 ka = _mm512_mask_cmpgt_epi8_mask(far, a, out), kb = _mm512_mask_cmpgt_epi8_mask(far, b, out);
      const Z o = steps(a, b), x = steps(a, _mm512_alignr_epi32(b, b, 1)), y = steps(_mm512_alignr_epi32(a, a, 1), b);
      up(n1, ka, one);
      up(n2, kb, one);
      up(c1, ka, o);
      up(c2, kb, o);
      up(p1, ka, x);
      up(p2, _kshiftri_mask64(kb, 4), x);
      up(m1, _kshiftri_mask64(ka, 4), y);
      up(m2, kb, y);
    };
    size_t g = *l;
    // Mask of the bytes of group g that pass the separation test against SEP.
    auto apart = [&] __attribute__((always_inline)) {
      return _mm512_cmpgt_epu8_mask(_mm512_add_epi8(from, bd(v + g)), b8(2 * SEP - 2));
    };
    Z i = A.step(p + g, p + ST + g), j = B.step(p + 2 * ST + g, p + 3 * ST + g);
    // Software pipeline: the roots of one group are taken while the distances of the next group are formed.
    __mmask64 far = apart();
    for (const uint16_t* end = l++ + d[0]; l != end; l++) {
      g = *l;
      const Z i0 = i, j0 = j;
      const __mmask64 f0 = far;
      i = A.step(p + g, p + ST + g);
      j = B.step(p + 2 * ST + g, p + 3 * ST + g);
      far = apart();
      rest(i0, j0, f0);
    }
    rest(i, j, far);
    Z* const o = (Z*)out[u];
    o[N1] = fours(n1);
    o[N2] = fours(n2);
    o[C1] = fours(c1);
    o[C2] = fours(c2);
    o[P1] = fours(p1);
    o[P2] = fours(p2);
    o[M1] = fours(m1);
    o[M2] = fours(m2);
  }
}
}  // namespace z4

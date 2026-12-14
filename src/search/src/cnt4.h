// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// cnt4.h: 512-bit forms of tile() and rows_out() for the wide build; the file is included as a part of cnt2.h.
// Both functions must give exactly the same numbers as the forms in cnt2.h.
// The vectors, including those of w.row, are laid out as in root4.h: 64 bytes, one for each couple between the 16
// aligned pairs of a tile and the 4 pairs of a group.

namespace z4 {
// Compares the 16 aligned pairs of tile t (from pair 16 t on) with the groups of 4 pairs from group 4 t + 2 up to G.
// Only groups flagged in r.hit[t] are visited, or every group if `all` is set. Counts and sums of the couples go to
// w.nc[0] and w.nc[1] for the pairs of the tile, and to the bytes of w.row for the pairs of the groups.
static __attribute__((noinline)) void tile(Work& w, Room& r, int t, int G, bool all) {
  const int q = 16 * t;
  const Cols A(w.p[0] + q, w.p[1] + q, w.unit), B(w.p[2] + q, w.p[3] + q, w.unit + 1);
  const Roots root;
  const Z from = _mm512_add_epi8(_mm512_shuffle_epi8(quad(w.back + q), ld(T4.wide)), ld(T4.skew)), tab = quad(TB.kept);
  // k runs over words of 64 groups; `left` holds the bits of the groups of this word that are still to be visited.
  for (int k = (4 * t + 2) >> 6; 64 * k < G; k++)
    for (uint64_t left =
             _bzhi_u64(all ? ~0ull : r.hit[t][k], std::min(G - 64 * k, 64)) & ~0ull << std::max(4 * t + 2 - 64 * k, 0);
         left;) {
      // Take at most the 63 lowest set bits as one batch, so that the byte counters below cannot overflow.
      uint64_t on = left & _pdep_u64(1ull << 63, left) - 1;
      left ^= on;
      // n: couples counted, c: sums of o; 1, 2: by chain A, B
      Z n1 = _mm512_setzero_si512(), c1 = n1, n2 = n1, c2 = n1;
      const int32_t *const p = w.p[0] + 256 * k, *const at = TB.from + 64 * k - 4 * t;
      Z* const row = w.row + 128 * k;
      // Second half of a group: byte distances a and b in the two chains, their difference d, and the value o that d
      // earns (from TB.kept below WIDEST, else 32). A couple counts under ka or kb if it passes `far` and a or b
      // exceeds T4.out.
      auto rest = [&](Z i, Z j, size_t g) __attribute__((always_inline)) {
        const Z a = root.of(i), b = root.of(j), one = ld(T4.one), out = ld(T4.out),
                d = _mm512_abs_epi8(_mm512_sub_epi8(a, b));
        // couples admitted by w.back and TB.from
        const __mmask64 far = _mm512_movepi8_mask(_mm512_add_epi8(from, bd(at + g)));
        const Z o = _mm512_mask_shuffle_epi8(b8(32), _mm512_cmplt_epu8_mask(d, b8(+WIDEST)), tab,
                                             _mm512_min_epu8(d, ld(T4.b15)));
        const __mmask64 ka = _mm512_mask_cmpgt_epi8_mask(far, a, out), kb = _mm512_mask_cmpgt_epi8_mask(far, b, out);
        Z x = row[2 * g], y = row[2 * g + 1];
        up(n1, ka, one);
        up(c1, ka, o);
        up(x, ka, o);
        up(n2, kb, one);
        up(c2, kb, o);
        up(y, kb, o);
        row[2 * g] = x;
        row[2 * g + 1] = y;
      };
      // The step of the next group is issued before the rest of the current one, so that the two overlap.
      size_t g = _tzcnt_u64(on);
      Z i = A.step(p + 4 * g, p + ST + 4 * g), j = B.step(p + 2 * ST + 4 * g, p + 3 * ST + 4 * g);
      while (on &= on - 1) {
        const size_t g0 = g;
        const Z i0 = i, j0 = j;
        g = _tzcnt_u64(on);
        i = A.step(p + 4 * g, p + ST + 4 * g);
        j = B.step(p + 2 * ST + 4 * g, p + 3 * ST + 4 * g);
        rest(i0, j0, g0);
      }
      rest(i, j, g);
      // Adds a batch to w.nc[h], two 16-bit words for each pair of the tile. Every o carries 32 as the count part of a
      // row byte, so 32 n (modulo 256) is taken off c first.
      auto put = [&](int h, Z n, Z c) __attribute__((always_inline)) {
        Z* o = (Z*)(w.nc[h] + 2 * q);
        *o = _mm512_add_epi16(
            *o, words(fours(n), fours(_mm512_sub_epi8(c, _mm512_and_si512(_mm512_slli_epi16(n, 5), b8(-32))))));
      };
      put(0, n1, c1);
      put(1, n2, c2);
    }
}

// Moves what tile() has gathered in w.row for the pairs of tiles u to T - 1 into w.nc[0] and w.nc[1], and clears these
// rows. A row byte holds a count in its upper 3 bits and a sum in its lower 5.
static inline void rows_out(Work& w, int u, int T) {
  for (; u < T; u++)
    for (int h = 0; h < 2; h++) {
      Z* e = w.row + 8 * u + h;
      Z n[4], s[4];
      for (int g = 0; g < 4; g++)
        n[g] = _mm512_and_si512(_mm512_srli_epi16(e[2 * g], 5), b8(7)), s[g] = _mm512_and_si512(e[2 * g], b8(31)),
        e[2 * g] = _mm512_setzero_si512();
      // half adds neighbouring 128-bit lanes of a and b; applied twice, lane g holds the sum over the four lanes of
      // a[g].
      auto half = [](Z a, Z b, auto x, auto y) __attribute__((always_inline)) {
        return _mm512_add_epi8(_mm512_shuffle_i64x2(a, b, x()), _mm512_shuffle_i64x2(a, b, y()));
      };
      auto all = [&](Z * a) __attribute__((always_inline)) {
        typedef std::integral_constant<int, 0x88> E;
        typedef std::integral_constant<int, 0xdd> O;
        return fours(
            _mm512_shuffle_epi8(half(half(a[0], a[1], E(), O()), half(a[2], a[3], E(), O()), E(), O()), ld(T4.turn)));
      };
      Z* o = (Z*)w.nc[h] + u;
      *o = _mm512_add_epi16(*o, words(all(n), all(s)));
    }
}
}

using z4::tile;
using z4::rows_out;

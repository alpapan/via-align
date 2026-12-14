// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xch_sse2.h: part of xch2.h, Tile for plain x86-64; the same sums as the other forms.
// A block is four columns against a group of four rows, a byte a couple and a row a dword, so that the sums in bytes are
// those of the other forms. rows() notes the groups; at the first sum a first pass forms the squared distances and
// keeps the blocks that have a near couple, and a second pass takes their roots and counts the thresholds.

// Fills w.row for the groups from `from` to G - 1: each of xy, zw of A and of B of a row in all lanes, then a, b and
// the side of each row in the four bytes of its lane.
static inline void spread(Work& w, int from, int G) {
  S2_MORE
  for (int g = from; g < G; g++) {
    Q* o = w.row[g];
    for (int k = 0; k < 4; k++) {
      const Q x = ld(w.q[k] + 4 * g);
      v3::each<4>([&](auto j) S128_M { o[4 * j + k] = lane<j>(x); });
    }
    auto bytes = [&](const void* p) {
      const Q x = first((const char*)p + 4 * g), y = _mm_unpacklo_epi8(x, x);
      return _mm_unpacklo_epi16(y, y);
    };
    o[16] = bytes(w.sa);
    o[17] = bytes(w.sb);
    o[18] = bytes(w.sg);
  }
}

struct Tile {
  enum { KEPT = 31 };  // blocks kept at most: signed steps are summed in bytes, four a block at most

  // col[k]: xy, zc, n of A, of B, and the biased positions of four columns. c[k]: their sums as in xch2.h, by bytes; s:
  // the signed steps in words, rows 0 and 1, 2 and 3 side by side. got: indices in A, B, their offsets into the table
  // of knots and the sides of the kept blocks; of: the sums to which each goes.
  Q col[4][8], c[4][4], s[4][2], got[KEPT + 4][5], *of[KEPT + 4];
  const Work* w;
  uint16_t list[ST / 4];
  int n;
  I other;

  XCH_FI void load(const Work& work, int t) {
    S2_MORE
    w = &work;
    n = 0;
    for (int k = 0; k < 4; k++) {
      const int at = 16 * t + 4 * k;
      for (int h = 0; h < 2; h++) {
        const int sh = h ? w->shb : w->sha;
        const Q u = d32(1 << (16 + sh)), z = ld(w->q[2 * h + 1] + at);
        col[k][3 * h] = ld(w->q[2 * h] + at);
        col[k][3 * h + 1] = either(both(z, d32(0xffff)), u);
        col[k][3 * h + 2] = add(dot(z, u), d32(cpl::below(sh)));
      }
      col[k][6] = add8(s2::bd(w->sa + at), b8(SEP - 1 - 128));
      col[k][7] = add8(s2::bd(w->sb + at), b8(SEP - 1 - 128));
    }
  }

  template <bool SIGN> XCH_FI void rows(const Work&, size_t r) { list[n++] = r >> 2; }

  // The second pass over the m kept blocks.
  template <bool SIGN> XCH_FI void second(int m) {
    S2_MORE
    using namespace cnt::q;
    for (int i = 0; i < m; i++) {
      const Q *x = got[i], ka = over8(x[0], b8(CLOSE)), kb = over8(x[1], b8(CLOSE));
      Q o = add8(fails(root(x, x + 2), root(x + 1, x + 3)), b8(4)), *z = of[i];
      if (SIGN) {
        const Q old = over8(zero(), x[4]);
        o = sub8(_mm_xor_si128(o, old), old);
        z[0] = add8(z[0], both(o, ka));
        z[1] = add8(z[1], both(o, kb));
        z[2] = add8(z[2], both(x[4], kb));
        z[3] = add8(z[3], both(x[4], ka));
      } else {
        z[0] = _mm_adds_epu8(z[0], both(o, ka));
        z[1] = _mm_adds_epu8(z[1], both(o, kb));
        z[2] = sub8(z[2], kb);
        z[3] = sub8(z[3], ka);
      }
    }
    if (SIGN)
      for (int k = 0; k < 4; k++)
        for (int j = 0; j < 2; j++) s[k][j] = add16(s[k][j], wide<true>(c[k][j])), c[k][j] = zero();
  }

  // The bytes of rows 0 and 2, 1 and 3 added up as words.
  template <bool SIGN> static XCH_FI Q wide(Q x) {
    if (!SIGN) return s2::add16(_mm_unpacklo_epi8(x, s2::zero()), _mm_unpackhi_epi8(x, s2::zero()));
    return s2::add16(_mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8), _mm_srai_epi16(_mm_unpackhi_epi8(x, x), 8));
  }

  // Both passes. Returns steps in A | in B << 16 and leaves couples in B | in A << 16 in `other`.
  template <bool SIGN> __attribute__((noinline)) I count() {
    S2_MORE
    using namespace cnt::q;
    for (int k = 0; k < 4; k++)
      for (int j = 0; j < 4; j++) c[k][j] = s[k][j >> 1] = zero();
    int m = 0;
    for (int i = 0; i < n; i++) {
      const Q* const r = w->row[list[i]];
      const Q on = SIGN ? _mm_cmpeq_epi8(r[18], zero()) : zero();
#pragma GCC unroll 1
      for (int k = 0; k < 4; k++) {
        const Q* x = col[k];
        auto index = [&](int h) S128_M {
          auto d = [&](int j) S128_M {
            return here(add(add(dot(x[3 * h], r[4 * j + 2 * h]), dot(x[3 * h + 1], r[4 * j + 2 * h + 1])), x[3 * h + 2]));
          };
          auto two = [&](int j) S128_M { return here(_mm_srai_epi16(_mm_packs_epi32(d(j), d(j + 1)), 8)); };
          const Q lo = two(0);
          return _mm_packs_epi16(lo, two(2));
        };
        auto apart = [&](int h) S128_M { return over8(sub8(x[6 + h], r[16 + h]), b8(2 * SEP - 2 - 128)); };
        // The indices are made far (128) where the couple does not count; those of unused rows may lie under 128.
        Q in = both(apart(0), apart(1)), *g = got[m];
        if (SIGN) in = but(in, on), g[4] = r[18];
        else in = either(in, b8(-128));
        auto counted = [&](Q x) S128_M { return SIGN ? either(both(x, in), b8(-128)) : both(x, in); };
        const Q a = counted(index(0)), b = counted(index(1));
        g[0] = a;
        g[1] = b;
        g[2] = paired(a);
        g[3] = paired(b);
        of[m] = c[k];
        m += _mm_movemask_epi8(over8(_mm_max_epu8(a, b), b8(CLOSE))) != 0;
      }
      if (m > KEPT - 4) second<SIGN>(m), m = 0;
    }
    second<SIGN>(m);
    // Words of rows 0 and 2 in the low half, of rows 1 and 3 in the high half: their sum as a dword a column.
    auto sums = [](Q a, Q b) {
      auto of = [](Q x) { return dot(_mm_unpacklo_epi16(x, _mm_unpackhi_epi64(x, x)), w16(1)); };
      return add(of(a), _mm_slli_epi32(of(b), 16));
    };
    I steps;
    for (int k = 0; k < 4; k++) {
      ((Q*)&steps)[k] = SIGN ? sums(s[k][0], s[k][1]) : sums(wide<false>(c[k][0]), wide<false>(c[k][1]));
      ((Q*)&other)[k] = sums(wide<SIGN>(c[k][2]), wide<SIGN>(c[k][3]));
    }
    return steps;
  }

  // sum(0) or signs() comes first, sum(2) after it.
  template <bool SIGN> XCH_FI I sum(int i) { return i ? other : count<SIGN>(); }

  XCH_FI I signs() { return count<true>(); }
};

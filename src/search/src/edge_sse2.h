// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// edge_sse2.h: part of edge2.h, the couples of run() for plain x86-64; the same numbers as the other forms.
// A block is sixteen couples, a byte each: four columns against four rows (a row a dword, so that the sums in bytes are
// those of the other forms), or one cell against the live pairs. A first pass forms the distance terms and keeps the
// blocks that have a near couple; a second pass reads the table of reciprocals and counts the thresholds.

namespace q {
S2_MORE
using s2::ld, s2::st, s2::b8, s2::w16, s2::d32, s2::pick;

// FT.by as words.
static const struct alignas(64) Tabs {
  uint16_t by[129];

  Tabs() : by() {
    std::copy(FT.by, FT.by + 128, by);
    // kept[] must fall at the differences 2, 4, 8 and 16, see halves().
    for (int i = 0; i < 64; i++)
      if (FT.kept[i] != (i < 2) + (i < 4) + (i < 8) + (i < 16)) abort();
  }
} T;

// The distance terms of four columns or rows x (xy, zc or zw) and the point in all lanes of y, with the norm term n.
S2_IN Q term(const Q* x, const Q* y, Q n) {
  return _mm_srai_epi32(here(add(add(dot(x[0], y[0]), dot(x[1], y[1])), n)), SH);
}

// First pass: from the terms a, b in words to the differences g[0], g[1], the indices g[2] and the masks g[3], g[4] of
// the couples that lie apart and near each other in A, in B. Returns whether there is one.
S2_IN bool form(Q* g, const Q* a, const Q* b, Q apart) {
  auto top = [](const Q* x) { return _mm_packs_epi16(_mm_srai_epi16(x[0], 8), _mm_srai_epi16(x[1], 8)); };
  const Q ha = top(a), hb = top(b), ka = both(over8(ha, b8(-cpl::NEAR - 1)), apart),
          kb = both(over8(hb, b8(-cpl::NEAR - 1)), apart);
  g[0] = sub16(a[0], b[0]);
  g[1] = sub16(a[1], b[1]);
  g[2] = both(_mm_avg_epu8(ha, hb), b8(127));
  g[3] = ka;
  g[4] = kb;
  return _mm_movemask_epi8(either(ka, kb));
}

// Second pass: half the index into FT.kept, folded about the middle of the table; thresholds fail from 1, 2, 4, 8 on.
S2_IN Q halves(const Q* g) {
  auto of = [&](int k) S128_M {
    return _mm_srli_epi16(_mm_slli_epi16(_mm_mulhi_epi16(eight(T.by, ((const uint64_t*)(g + 2))[k]), g[k]), 9), 10);
  };
  const Q lo = of(0), x = _mm_packus_epi16(lo, of(1));
  return _mm_min_epu8(x, _mm_xor_si128(x, b8(63)));
}

// Fills w.row for the m rows: each plane of a row in all lanes, then its place in the four bytes of its lane.
static inline void spread(Work& w, int m) {
  for (int g = 0; 4 * g < m; g++) {
    Q* o = w.row[g];
    for (int k = 0; k < 4; k++) {
      const Q x = ld(w.p[k] + 4 * g);
      v3::each<4>([&](auto j) S128_M { o[4 * j + k] = lane<j>(x); });
    }
    const Q x = first(w.v + 4 * g), y = _mm_unpacklo_epi8(x, x);
    o[16] = _mm_unpacklo_epi16(y, y);
  }
}

// All m rows against the columns of w.col, those from 16 u on; n cells, nl live pairs. sum, self: as in run(), self
// before the mask of the cells that trim. The cells are kept in w.cell, each number in all lanes.
static __attribute__((noinline)) void tile(Work& w, int u, int m, int n, int nl, Y* sum, Y& self) {
  enum { ROOM = 40 };
  Q col[4][7], c[4][4] = {}, got[ROOM][5], *of[ROOM];
  const int fours = std::min((n + nl - 16 * u + 3) >> 2, 4);
  for (int k = 0; k < 4; k++) {
    for (int j = 0; j < 6; j++) col[k][j] = ((const Q*)(w.col + 2 * j + (k & 1)))[k >> 1];
    col[k][6] = sub8(b8(SEP - 1 - 128), s2::bd(w.from + 16 * u + 4 * k));
    if (16 * u + 4 * k < n)
      v3::each<4>([&](auto i) S128_M {
        for (int j = 0; j < 6; j++) w.cell[16 * u + 4 * k + i][j] = lane<i>(col[k][j]);
      });
  }
  int kept = 0;
  auto second = [&] S128_M {
    for (int i = 0; i < kept; i++) {
      const Q *g = got[i], h = halves(g),
              o = under8(b8(4), _mm_min_epu8(h, _mm_avg_epu8(_mm_avg_epu8(h, b8(1)), b8(2))));  // h / 4 + 2
      Q* z = of[i];
      z[0] = sub8(z[0], g[3]);
      z[1] = sub8(z[1], g[4]);
      z[2] = _mm_adds_epu8(z[2], both(o, g[3]));
      z[3] = _mm_adds_epu8(z[3], both(o, g[4]));
    }
    kept = 0;
  };
  for (int g = 0; 4 * g < m; g++) {
    const Q* const r = w.row[g];
#pragma GCC unroll 1
    for (int k = 0; k < fours; k++) {
      const Q* x = col[k];
      auto two = [&](int h, int j) S128_M {
        const Q lo = term(x + 3 * h, r + 4 * j + 2 * h, x[3 * h + 2]);
        return here(_mm_packs_epi32(lo, term(x + 3 * h, r + 4 * j + 4 + 2 * h, x[3 * h + 2])));
      };
      const Q a[2] = {two(0, 0), two(0, 2)}, b[2] = {two(1, 0), two(1, 2)};
      of[kept] = c[k];
      kept += form(got[kept], a, b, over8(add8(x[6], r[16]), b8(2 * SEP - 2 - 128)));
    }
    if (kept > ROOM - 4) second();
  }
  second();
  for (int i = 0; i < 4; i++) {
    auto four = [&](int k) {
      const Q x = add16(_mm_unpacklo_epi8(c[k][i], zero()), _mm_unpackhi_epi8(c[k][i], zero()));
      return add16(x, _mm_shuffle_epi32(x, 0x4e));
    };
    sum[i] = s128_mki(_mm_unpacklo_epi64(four(0), four(1)), _mm_unpacklo_epi64(four(2), four(3)));
  }
  Q same = zero();
  for (int j = 0; 16 * u < n && j < nl; j++)
    same = either(same, _mm_cmpeq_epi8(ld(w.from + 16 * u), b8(w.from[n + j])));
  self = s128_mki(_mm_unpacklo_epi8(same, same), _mm_unpackhi_epi8(same, same));
}

// w.shift[1 + c]: what the move that ends at cell c adds to the margins of the live pairs, a byte a pair.
static __attribute__((noinline)) void shifts(Work& w, int n, int nl) {
  // tab[h]: the change by a couple of four steps in chain h, then its change with each step less.
  Q tab[2][5], live[4][4], got[32][5];
  for (int h = 0; h < 2; h++) {
    const Q* t = (const Q*)w.t[h];
    Q by[2], less[2], was = zero();
    for (int k = 0; k < 2; k++) {
      auto low = [](Q x) { return _mm_srai_epi32(_mm_slli_epi32(x, 16), 16); };
      by[k] = _mm_packs_epi32(low(t[2 * k]), low(t[2 * k + 1]));
      less[k] = _mm_packs_epi32(_mm_srai_epi32(t[2 * k], 16), _mm_srai_epi32(t[2 * k + 1], 16));
    }
    for (int s = 0; s < 5; s++) {
      auto of = [&](int k) {
        return _mm_srai_epi16(_mm_adds_epi16(sub16(_mm_mullo_epi16(by[k], w16(4 - s)), less[k]), w16(32)), 6);
      };
      const Q v = _mm_packs_epi16(of(0), of(1));
      tab[h][s] = sub8(v, was);
      was = v;
    }
  }
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < 4; j++) live[k][j] = lu(w.c[j] + n + 4 * k);
  const Q at = lu(w.from + n), in = over8(b8(nl), _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
  for (int c = 0; c < n; c++) {
    const Q* x = w.cell[c];
    auto two = [&](int h, int k) S128_M {
      const Q lo = term(live[k] + 2 * h, x + 3 * h, x[3 * h + 2]);
      return here(_mm_packs_epi32(lo, term(live[k + 1] + 2 * h, x + 3 * h, x[3 * h + 2])));
    };
    const Q a[2] = {two(0, 0), two(0, 2)}, b[2] = {two(1, 0), two(1, 2)};
    form(got[c], a, b, both(over8(sub8(at, b8(w.from[c] - (SEP - 1 - 128))), b8(2 * SEP - 2 - 128)), in));
  }
  // x[c]: the cell alone; a trimming move takes the couples away, and the pair itself where the cell is live.
  Q x[33], *const o = w.shift + 1;
  for (int c = 0; c < n; c++) {
    const Q h = halves(got[c]), trim = d32(-!(w.kind[c] & 4));
    Q s[2] = {tab[0][0], tab[1][0]};
    for (int j = 1; j < 5; j++) {
      const Q fails = over8(h, b8((1 << j >> 1) - 1));
      for (int k = 0; k < 2; k++) s[k] = here(add8(s[k], both(fails, tab[k][j])));
    }
    const Q self = both(both(_mm_cmpeq_epi8(at, b8(w.from[c])), in), both(trim, b8(127))),
            y = _mm_adds_epi8(either(both(s[0], got[c][3]), self), both(s[1], got[c][4]));
    o[c] = pick(y, _mm_subs_epi8(zero(), y), trim);
  }
  // The sums of along(), in its order; entry -1 of o and the last of x are zero.
  o[-1] = x[32] = zero();
  for (int c = 0; c < n; c++) x[c] = _mm_adds_epi8(o[c], o[w.kind[c] & 3 ? c - 1 : -1]);
  for (int c = 0; c < n; c++) o[c] = _mm_adds_epi8(x[c], x[w.kind[c] & 2 ? c - 2 : 32]);
  for (int c = 0; c < n; c++) x[c] = _mm_adds_epi8(o[c], o[w.other[c] == -1 ? -1 : w.other[c] >> 1 & 31]);
  std::copy(x, x + n, o);
  for (int c = n; c & 7; c++) o[c] = zero();
}

// Adds to each of the n words of y the word of the cell that its move eats.
S2_IN void eat(const Work& w, int n, Y* y) {
  alignas(16) int16_t x[33], z[32];
  memcpy(x + 1, y, 64);
  memcpy(z, y, 64);
  x[0] = 0;
  for (int c = 0; c < n; c++) z[c] += x[w.other[c] == -1 ? 0 : 1 + (w.other[c] >> 1 & 31)];
  memcpy(y, z, 64);
}

// For each of the n moves the live pairs that fit after it, as words in c[0], c[1]; g: their margins now.
S2_IN void fitting(const Work& w, int n, Q g, Y* c) {
  for (int u = 0; u < 4; u++) {
    Q s = zero();
    if (8 * u < n) {
      // 255 a pair that does not fit, for each half of the pairs; then two, four and eight cells side by side
      auto one = [&](int i) S128_M {
        return _mm_sad_epu8(over8(zero(), _mm_adds_epi8(w.shift[1 + 8 * u + i], g)), zero());
      };
      auto two = [&](int i) S128_M { return _mm_packs_epi32(one(i), one(i + 1)); };
      auto four = [&](int i) S128_M { return dot(_mm_packs_epi32(two(i), two(i + 2)), w16(1)); };
      s = _mm_packs_epi32(four(0), four(4));
    }
    ((Q*)c)[u] = sub16(w16(16), _mm_srli_epi16(add16(s, w16(255)), 8));
  }
}
}  // namespace q

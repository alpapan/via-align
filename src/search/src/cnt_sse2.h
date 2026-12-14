// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// cnt_sse2.h: part of cnt2.h, tile() and rows_out() for plain x86-64; the same sums as the other forms.
// A vector of bytes holds one row against the sixteen columns of a tile. A first pass forms the squared distances and
// keeps the rows that have a near couple; a second pass takes their roots and counts the thresholds passed.

// Column tile t against the row groups named in r.hit[t] (all: every group from 4 t + 2 on). Adds the sums of its
// columns to w.nc and those of the rows, as bytes, to w.row: two vectors a row, for A and B.
static __attribute__((noinline)) void tile(Work& w, Room& r, int t, int G, bool all) {
  using namespace q;
  Q *const c = r.col, *const rows = (Q*)w.row, *g = r.got;
  uint32_t* l = r.kept;
  for (int k = 0; k < 4; k++) q::columns(c + 4 * k, w.p[k] + 16 * t);
  // Over T2.less of a group where row k of the group and the column are SEP apart.
  for (int k = 0; k < 4; k++)
    c[16 + k] = add8(add8(q::ld(w.back + 16 * t), q::ld(TB.skew + 16 * k)), q::b8(-127));
  // One row: the indices in A and B, made far where the couple does not count, and their offsets into the table of
  // knots. They stay only if a couple is near.
  auto one = [&](const Q* x, Q less, uint32_t at, auto k) __attribute__((always_inline)) {
    const Q in = either(over8(c[16 + k()], less), q::b8(-128)), a = q::both(index<k()>(c, x), in),
            b = q::both(index<k()>(c + 8, x + 3), in);
    g[0] = a;
    g[1] = b;
    g[2] = paired(a);
    g[3] = paired(b);
    *l = at + 2 * k();
    const bool near = _mm_movemask_epi8(over8(_mm_max_epu8(a, b), q::b8(CLOSE)));
    g += near ? 4 : 0;
    l += near;
  };
  // The kept rows: s[0], s[2] count the near couples of each column in A and B; s[1], s[3] and the rows take 32 plus
  // the thresholds passed for each of them.
  auto sums = [&] __attribute__((always_inline)) {
    Q s[4] = {};
    l = r.kept;
    for (const Q* x = r.got; x != g; x += 4) {
      const Q o = add8(fails(root(x, x + 2), root(x + 1, x + 3)), q::b8(36));
      Q* const row = rows + *l++;
      for (int j = 0; j < 2; j++) {
        const Q k = over8(x[j], q::b8(CLOSE)), y = q::both(o, k);
        s[2 * j] = sub8(s[2 * j], k);
        s[2 * j + 1] = add8(s[2 * j + 1], y);
        row[j] = add8(row[j], y);
      }
    }
    for (int j = 0; j < 4; j++) {
      Q* o = (Q*)(w.nc[j >> 1] + 32 * t) + 2 * (j & 1);
      if (j & 1) s[j] = sub8(s[j], q::both(_mm_slli_epi16(s[j - 1], 5), q::b8(-32)));
      o[0] = add16(o[0], _mm_unpacklo_epi8(s[j], zero()));
      o[1] = add16(o[1], _mm_unpackhi_epi8(s[j], zero()));
    }
    g = r.got;
    l = r.kept;
  };
  for (int k = (4 * t + 2) >> 6; 64 * k < G; k++)
    for (uint64_t on =
             _bzhi_u64(all ? ~0ull : r.hit[t][k], std::min(G - 64 * k, 64)) & ~0ull << std::max(4 * t + 2 - 64 * k, 0);
         on; on &= on - 1) {
      const int i = 64 * k + __builtin_ctzll(on);
      const Q less = q::d32(T2.less[i - 4 * t]);
      v3::each<4>([&](auto j) __attribute__((always_inline)) { one(r.row[i], less, 8 * i, j); });
      if (l > r.kept + Room::KEPT - 4) sums();
    }
  if (l != r.kept) sums();
}

// Adds what the rows of tiles u to T - 1 have gathered in w.row to w.nc, and clears it. A byte of w.row holds a count
// of couples in its top three bits and a sum of thresholds in its low five.
static inline void rows_out(Work& w, int u, int T) {
  using namespace q;
  // Sums the columns of a row: whole bytes and low bits in A, then in B, as 32-bit lanes.
  auto sum = [](Q* e) __attribute__((always_inline)) {
    auto two = [](Q x) __attribute__((always_inline)) {
      return _mm_packs_epi32(_mm_sad_epu8(x, zero()), _mm_sad_epu8(q::both(x, q::b8(31)), zero()));
    };
    const Q a = e[0], b = e[1];
    e[0] = e[1] = zero();
    return dot(_mm_packs_epi32(two(a), two(b)), q::w16(1));
  };
  for (int h = 2 * u; h < 2 * T; h++) {  // eight rows a turn
    Q x[4];
    for (int k = 0; k < 4; k++) {
      Q* e = (Q*)w.row + 16 * h + 4 * k;
      x[k] = either(sum(e), _mm_slli_epi32(sum(e + 2), 16));
    }
    for (int j = 0; j < 2; j++) {
      const Q a = j ? _mm_unpackhi_epi32(x[0], x[1]) : _mm_unpacklo_epi32(x[0], x[1]),
              b = j ? _mm_unpackhi_epi32(x[2], x[3]) : _mm_unpacklo_epi32(x[2], x[3]), s = _mm_unpackhi_epi64(a, b);
      Q* o = (Q*)w.nc[j] + 4 * (h >> 1) + (h & 1);
      o[0] = add16(o[0], _mm_srli_epi16(sub16(_mm_unpacklo_epi64(a, b), s), 5));
      o[2] = add16(o[2], s);
    }
  }
}

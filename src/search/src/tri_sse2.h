// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tri_sse2.h: part of tri2.h, tile() and count() for plain x86-64; the same sums as the other forms.
// A vector of bytes holds one pair against the sixteen columns of a tile. A first pass forms the squared distances and
// keeps the pairs that have a near couple; a second pass takes their roots and counts the thresholds that fail.

// Sums tile u of the columns against the groups named in r.hit[u] and writes w.out[u].
static __attribute__((noinline)) void tile(Work& w, int u) {
  S2_MORE
  using namespace cnt::q;
  Room& r = *w.room;
  const int G = (w.m + 3) >> 2;
  Q* const c = r.col;
  Q* const out = (Q*)w.out[u];
  for (int k = 0; k < 4; k++) columns(c + 4 * k, w.q[k] + 15 * u);
  c[16] = _mm_xor_si128(lu(w.u + 15 * u), b8(-128));  // positions, top bit flipped for the signed compare
  for (int i = 0; i < 16; i++) out[i] = zero();
  Q n1 = zero(), n2 = n1, *g = r.got;
  // One pair: six vectors (indices, their offsets into the table of knots, masks of the couples that count; A, then B)
  // that stay only if a mask is not empty.
  auto one = [&](const Q* x, auto k) __attribute__((always_inline)) {
    const Q a = index<k()>(c, x), b = index<k()>(c + 8, x + 3),
            in = over8(add8(lane<k()>(x[6]), c[16]), b8(2 * SEP - 2 - 128)), ka = both(over8(a, b8(CLOSE)), in),
            kb = both(over8(b, b8(CLOSE)), in);
    g[0] = a;
    g[1] = b;
    g[2] = paired(a);
    g[3] = paired(b);
    g[4] = ka;
    g[5] = kb;
    n1 = sub8(n1, ka);
    n2 = sub8(n2, kb);
    g += _mm_movemask_epi8(either(ka, kb)) ? 6 : 0;
  };
  // The kept pairs: minus the failed thresholds at the column (c), with the next column in B (p) and in A (m), under
  // the mask of A (1) and of B (2). Four times the couples plus these are the thresholds passed.
  auto sums = [&] __attribute__((always_inline)) {
    Q c1 = zero(), c2 = c1, p1 = c1, p2 = c1, m1 = c1, m2 = c1;
    for (const Q* x = r.got; x != g; x += 6) {
      const Q a = root(x, x + 2), b = root(x + 1, x + 3), o = fails(a, b), p = fails(a, _mm_srli_si128(b, 1)),
              m = fails(_mm_srli_si128(a, 1), b);
      c1 = add8(c1, both(o, x[4]));
      c2 = add8(c2, both(o, x[5]));
      p1 = add8(p1, both(p, x[4]));
      p2 = add8(p2, both(lu((const char*)(x + 5) + 1), p));
      m1 = add8(m1, both(lu((const char*)(x + 4) + 1), m));
      m2 = add8(m2, both(m, x[5]));
    }
    auto more = [&](int i, Q s) __attribute__((always_inline)) {
      out[2 * i] = add16(out[2 * i], _mm_unpacklo_epi8(s, zero()));
      out[2 * i + 1] = add16(out[2 * i + 1], _mm_unpackhi_epi8(s, zero()));
    };
    // The last column has no neighbour in the vector.
    const Q f1 = add8(add8(n1, n1), add8(n1, n1)), f2 = add8(add8(n2, n2), add8(n2, n2)),
            most = _mm_srli_si128(b8(-1), 1);
    more(N1, n1);
    more(N2, n2);
    more(C1, add8(c1, f1));
    more(C2, add8(c2, f2));
    more(P1, both(add8(p1, f1), most));
    more(P2, both(add8(p2, _mm_srli_si128(f2, 1)), most));
    more(M1, both(add8(m1, _mm_srli_si128(f1, 1)), most));
    more(M2, both(add8(m2, f2), most));
    n1 = n2 = zero();
    g = r.got;
  };
  for (int k = 0; 64 * k < G; k++)
    for (uint64_t on = _bzhi_u64(r.hit[u][k], std::min(G - 64 * k, 64)); on; on &= on - 1) {
      const Q* x = r.row[64 * k + __builtin_ctzll(on)];
      v3::each<4>([&](auto j) __attribute__((always_inline)) { one(x, j); });
      if (g > r.got + 6 * (Room::KEPT - 4)) sums();
    }
  if (g != r.got) sums();
}

// Fills w.out for a line laid out by Lay and returns the number of tiles. also: passed on to lists().
template <class Also> static inline int count(Work& w, Also& also) {
  const int U = (w.M + 13) / 15, G = (w.m + 3) >> 2;
  Room& r = *w.room;
  lists(w, U, also);
  // The vectors of every group of four pairs: coordinates in both chains, then each position four times.
  for (int i = 0; i < G; i++) {
    const s2::Q v = s2::first(w.v + 4 * i), two = _mm_unpacklo_epi8(v, v);
    for (int h = 0; h < 2; h++) cnt::q::rows(r.row[i] + 3 * h, w.p[2 * h] + 4 * i, w.p[2 * h + 1] + 4 * i, w.unit + h);
    r.row[i][6] = _mm_unpacklo_epi16(two, two);
  }
  for (int u = 0; u < U; u++) tile(w, u);
  return U;
}

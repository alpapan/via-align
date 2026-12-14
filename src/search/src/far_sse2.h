// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// far_sse2.h: part of far2.h, the columns, cells() and walk() for plain x86-64; the same blocks as the other forms.
// Few cells lie within the score table. A test on the sums of the four points, in bytes, lists the fours of columns
// that may hold one; only these are scored. Vector j, lane i of walk() holds band position d = 2 N i + j.

namespace q {
S2_MORE
using s2::most;

// BARRED: column term of a barred cell. A cell within the table has a sum of squares of 125 at most, so the sums of its
// points differ by REACH at most on each axis. AWAY: sum of barred columns, which few rows come near. LIFT: added to
// the scores in walk(), so that they are normal floats.
enum { BARRED = -(1 << 30), REACH = 22, AWAY = 128, LIFT = 16 };

// By the mask of the fours that fail the test: the entries of the others (see cells()), and their size in bytes.
static const struct alignas(64) Fours {
  int32_t at[16][4], bytes[16][4];

  Fours() : at(), bytes() {
    for (int m = 0; m < 16; m++)
      for (int i = 0; i < 4; i++)
        if (!(m >> i & 1)) at[m][*bytes[m] / 4] = i * 0x100008, *bytes[m] += 4;
  }
} FOURS;

// The even and the odd signed bytes of x as words.
S2_IN Q even(Q x) { return _mm_srai_epi16(_mm_slli_epi16(x, 8), 8); }

S2_IN Q odd(Q x) { return _mm_srai_epi16(x, 8); }

// The sum of the squares of the four signed bytes of each lane.
S2_IN Q norm(Q x) {
  const Q a = even(x), b = odd(x);
  return q::add(q::dot(a, a), q::dot(b, b));
}

// Four anchors (signed bytes x y z 0) as near() takes them: minus x z; minus y, half of rad2 less the squared length.
S2_IN void anchors(Q* o, Q p, int rad2) {
  const Q n = sub8(q::zero(), p), a = even(n),
          half = _mm_srai_epi32(q::sub(q::d32(rad2), norm(p)), 1),
          b = q::either(q::both(odd(n), q::d32(0xffff)), _mm_slli_epi32(half, 16));
  v3::each<4>([&](auto i) S128_M { o[2 * i] = lane<i>(a), o[2 * i + 1] = lane<i>(b); });
}

// near() of the other forms, with 128 taken off the bytes of u. The sums fit a word, so the maximum of words serves.
S2_IN Q near(Q u, Q n, const Q* p) {
  const Q s = _mm_xor_si128(u, q::d32(0x808080)), a = even(s), b = q::either(odd(s), q::d32(1 << 16));
  auto of = [&](int k) S128_M { return q::add(q::dot(a, p[2 * k]), q::dot(b, p[2 * k + 1])); };
  Q m = of(0);
  for (int k = 1; k < 8; k++) m = here(_mm_max_epi16(m, of(k)));
  return _mm_cmpgt_epi32(m, n);
}

// Bars n columns of set s from column c on; both are multiples of 16.
S2_IN void bar(Mem& k, int s, int c, int n) {
  for (int i = c; i < c + n; i += 16) {
    for (int g = 0; g < 4; g++) k.rec[s][i / 4 + g][6] = q::d32(BARRED);
    for (auto& p : k.sum[s]) q::st(p + i, q::b8(AWAY));
  }
}

// Makes set 0 from k.xy and k.z0, the negated words of n columns, of which the first L - 3 are open.
S2_IN void columns(Mem& k, int n, int L) {
  Q at = _mm_setr_epi32(0, 1, 2, 3);
  for (int c = 0; c < n; c += 16) {
    Q s[2][4];
    for (int g = 0; g < 4; g++, at = q::add(at, q::d32(4))) {
      Q *o = k.rec[0][(PRE + c) / 4 + g], v[6];
      const int16_t* z = k.z0 + c + 4 * g;
      const Q z0 = q::lu(z), z1 = q::lu(z + 1);
      for (int i = 0; i < 4; i++) v[i] = q::lu(k.xy + c + 4 * g + i);
      v[4] = _mm_unpacklo_epi16(z0, z1);
      v[5] = _mm_unpacklo_epi16(_mm_srli_si128(z0, 4), _mm_srli_si128(z1, 4));
      Q sq = q::d32(1);
      for (int i = 0; i < 6; i++) o[i] = v[i], sq = q::add(sq, q::dot(v[i], v[i]));
      o[6] = q::sub(q::both(_mm_cmpgt_epi32(at, q::d32(L - 4)), q::d32(BARRED)), _mm_srli_epi32(sq, 1));
      s[0][g] = add16(add16(v[0], v[1]), add16(v[2], v[3]));
      s[1][g] = q::dot(add16(v[4], v[5]), q::w16(1));
    }
    auto put = [&](int p, auto f) S128_M {
      q::st(k.sum[0][p] + PRE + c,
            sub8(q::zero(), _mm_packs_epi16(_mm_packs_epi32(f(0), f(1)), _mm_packs_epi32(f(2), f(3)))));
    };
    // The low byte of each sum, with its sign.
    put(0, [&](int g) S128_M { return _mm_srai_epi32(_mm_slli_epi32(s[0][g], 24), 24); });
    put(1, [&](int g) S128_M { return _mm_srai_epi32(_mm_slli_epi32(s[0][g], 8), 24); });
    put(2, [&](int g) S128_M { return _mm_srai_epi32(_mm_slli_epi32(s[1][g], 24), 24); });
  }
}

// Copies stretch s of B to place i of set 1; last: its last three columns are barred.
S2_IN void take(Mem& k, int i, int s, bool last) {
  const Q(*from)[8] = k.rec[0] + PRE / 4 + 4 * s;
  Q(*to)[8] = k.rec[1] + PRE / 4 + 4 * i;
  for (int g = 0; g < 4; g++)
    for (int j = 0; j < 7; j++) to[g][j] = from[g][j];
  if (last) to[3][6] = q::either(q::both(from[3][6], _mm_cvtsi32_si128(-1)), _mm_slli_si128(q::d32(BARRED), 4));
  for (int p = 0; p < 3; p++) q::st(k.sum[1][p] + PRE + 16 * i, q::ld(k.sum[0][p] + PRE + 16 * s));
}

// k.gl for the stretches of the columns u.
S2_IN Q left_out(const Mem& k, Q u) {
  const Q i = q::both(_mm_srli_epi32(u, 4), q::d32(63));
  Q x = q::zero();
  v3::each<4>([&](auto j) S128_M { x = _mm_insert_epi16(x, k.gl[_mm_extract_epi16(i, 2 * j)], 2 * j); });
  return x;
}

// Lays out four rows at o. e, f: signed bytes x y of the first and the last two residues of a row, g: z of all four;
// s: the sum of their squares.
S2_IN void rows(Q* o, Q e, Q f, Q g, Q s) {
  auto lo = [](Q x) S128_M { return _mm_srai_epi16(_mm_unpacklo_epi8(x, x), 8); };
  auto hi = [](Q x) S128_M { return _mm_srai_epi16(_mm_unpackhi_epi8(x, x), 8); };
  const Q a = _mm_unpacklo_epi32(e, f), b = _mm_unpackhi_epi32(e, f), u = lo(g), v = hi(g), t = add8(e, f),
          z = add8(g, _mm_slli_epi32(g, 16)),
          sum = add8(q::either(_mm_srli_epi32(add8(t, _mm_slli_epi32(t, 16)), 16),
                               _mm_slli_epi32(_mm_srli_epi32(add8(z, _mm_slli_epi32(z, 8)), 24), 16)),
                     q::b8(REACH)),
          n = q::sub(q::d32(63), _mm_srli_epi32(s, 1)), x = _mm_unpacklo_epi32(n, sum), y = _mm_unpackhi_epi32(n, sum);
  o[0] = lo(a);
  o[1] = _mm_unpacklo_epi64(u, x);
  o[2] = hi(a);
  o[3] = _mm_unpackhi_epi64(u, x);
  o[4] = lo(b);
  o[5] = _mm_unpacklo_epi64(v, y);
  o[6] = hi(b);
  o[7] = _mm_unpackhi_epi64(v, y);
}

// As cells() of the other forms, on the columns of set s from column `from` on. A vector of k.W holds the vectors 2m
// and 2m + 1 of walk() in its low and high words. Returns true if no score of walk() can leave the range of floats.
template <int N> static __attribute__((noinline)) bool cells(Mem& k, const Par& P, int r0, int r1, int s, int from,
                                                             int h, int a0, int base, Ahead& next) {
  const uint16_t* tab = P.tw[h];
  const char *row = (const char*)k.row - 8 * a0, *bn = (const char*)(P.bon[h] - 1);
  char *now = (char*)k.now, *l = (char*)k.list;
  Ahead ah = next;
  Q* o = (Q*)k.W;
  const Q none = q::w16(*tab);
  // An entry of the list: the place of its first two cells in k.W, in dwords; above it 16 times the number of the four.
  for (int r = r0; r < r1; r++, o += N, now += 4 * N) {
    ah.step();
    const Q* a = (const Q*)(row + 8 * (uint16_t)k.rv[r]);
    const int u = from + base - k.bk[r];
    const uint8_t* c = k.sum[s][0] + u;
    Q x[4], e = q::d32((u << 18) + 4 * N * (r - r0));
    s2::spread((const char*)a + 28, x);
    q::st(now, a[0]);
    q::st(now + 16, a[1]);
    for (int j = 0; j < N; j++) o[j] = none;
    v3::each<N / 2>([&](auto v) S128_M {
      auto off = [&](int p) S128_M { return add8(q::lu(c + p * sizeof **k.sum + 16 * v), x[p]); };
      const size_t m = 16 * _mm_movemask_ps((__m128)_mm_cmpeq_epi32(
                                under8(q::b8(2 * REACH + 1), _mm_max_epu8(_mm_max_epu8(off(0), off(1)), off(2))),
                                q::zero()));
      q::su(l, q::add(q::ld((const char*)FOURS.at + m), e));
      l += s128_get<uint32_t>((const char*)FOURS.bytes + m);
      e = here(q::add(e, q::d32((64 << 16) + (N == 8 ? 1 : v & 1 ? -31 : 32))));
    });
  }
  next.a = ah.a;
  next.b = ah.b;
  for (const uint32_t* p = k.list; p != (const uint32_t*)l; p++) {
    const size_t at = (uint16_t)*p;
    const Q *a = (const Q*)((const char*)k.now + (at & -4 * N)),
            *c = (const Q*)((const char*)k.rec[s] + 8 * (*p >> 16));
    const Q xy = q::add(q::add(q::dot(lane<0>(a[0]), c[0]), q::dot(lane<1>(a[0]), c[1])),
                        q::add(q::dot(lane<2>(a[0]), c[2]), q::dot(lane<3>(a[0]), c[3]))),
            z = q::add(q::add(q::dot(lane<0>(a[1]), c[4]), q::dot(lane<1>(a[1]), c[5])), q::add(lane<2>(a[1]), c[6])),
            v = q::add(xy, z), w = _mm_packs_epi32(v, v);
    uint64_t i = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(w, w));
    Q t = put<1>(first(tab + (uint8_t)i), tab + s2::second(i));
    s2::next(i);
    t = put<3>(put<2>(t, tab + (uint8_t)i), tab + s2::second(i));
    int32_t* g = (int32_t*)k.W + at;
    g[0] = _mm_cvtsi128_si32(t);
    g[4] = _mm_cvtsi128_si32(lane<1>(t));
  }
  // The bonus, as in the other forms. most: what a path can gain, times 8.
  const int16_t* at = k.at[N == 8];
  const int low = ((-P.iopen >> h) + BIAS) * 8;
  int16_t *w = (int16_t*)k.W, out;
  int most = 8 * (r1 - r0 + 1) * ((P.gain >> h) + 1);
  for (int r = r0; r < r1; r++, w += 8 * N) {
    const uint32_t d = k.cd[r] - base;
    const int more = *(const int16_t*)(bn + (k.bk[r] - k.bk[r + 1]));
    int16_t* g = d < 8 * N ? w + at[d] : &out;
    *g = std::max<int>(*g, low) + more;
    most += abs(more);
  }
  return most < 8 * ((0x7f800000 >> SH) - LIFT - 1);
}

// As walk() of the other forms. NORMAL: from cells(); the first operand of most() may then be a number under zero.
template <int N, bool NORMAL>
static __attribute__((noinline)) uint32_t walk(Mem& k, const Par& P, int n, int h, int lb) {
  enum { S = 2 * N, G = S / 4, K = N / 2 };
  const int op = (P.iopen >> h << SH) + 1, bias = BIAS << SH, lift = NORMAL * LIFT << SH;
  const Q top = q::d32(-(1 << SH)), high = q::d32(-65536), on = q::d32(op - bias), step = q::d32(16 << lb),
          side = q::d32((17 - 16 * K) << lb), down = q::d32(13 << lb);
  auto max = [](Q a, Q b) S128_M { return most<NORMAL>(a, b); };
  Q L[S], F[G], *H = (Q*)k.H, *const D0 = (Q*)k.D,
      id = q::add(_mm_sll_epi32(_mm_setr_epi32(128, 132, 136, 140), _mm_cvtsi32_si128(lb)), q::d32(1 - bias));
  const Q *W = (const Q*)k.W, *D = D0;
  for (int j = 0; j < S; j++) L[j] = F[j / 4] = D0[j] = q::d32(op + lift);
  for (int r = 0;;) {
    for (const int end = std::min(n, r + (1 << lb) - 2); r < end; r++, D = H, H += S, W += N) {
      Q run, t[4], all, g[G];
      v3::each<S>([&](auto i) S128_M {
        constexpr int j = i;
        Q b = max(D[j], F[j / 4]);
        if (j & 3) b = max(b, L[j]);
        const Q v = q::add(b, j & 1 ? q::both(W[j / 2], high) : _mm_slli_epi32(W[j / 2], 16));
        H[j] = q::add(v, on);
        run = max(q::add(q::both(v, top), id), j & 3 ? run : F[j / 4]);
        id = here(q::add(id, j == S - 1 ? down : j % K == K - 1 ? side : step));
        if (j % 4 == 3) {
          all = j > 3 ? max(all, run) : run;
          if (j < S - 1) g[j / 4] = all;
        } else if (j < 3) t[j + 1] = _mm_shuffle_epi32(max(run, L[j + 1]), 0xf9);
        else L[j - 3] = max(run, L[j + 1]);
      });
      // pre: the maximum over the lower lanes, which hold the earlier parts of the band.
      const Q a = _mm_slli_si128(all, 4), b = max(a, _mm_slli_si128(a, 4)), pre = max(b, _mm_slli_si128(b, 8)),
              last = max(max(all, _mm_shuffle_epi32(F[0], 0xf9)), pre);
      for (int i = 0; i < G - 1; i++) F[i] = max(max(g[i], F[i + 1]), pre);
      F[G - 1] = last;
      for (int j = 1; j < 4; j++) L[S - 4 + j] = t[j];
    }
    if (r == n) break;
    for (int j = 0; j < S; j++)
      D0[j] = q::add(q::both(q::sub(D[j], q::d32(op)), top),
                     q::add(id, q::d32(bias + op - 1 + ((j / K - 16 * (K - j % K)) << lb))));
    D = D0;
  }
  return _mm_cvtsi128_si32(lane<3>(F[G - 1])) - lift;
}

// Scores the cells and runs the dynamic programme.
template <int N>
S2_IN uint32_t best(Mem& k, const Par& P, int r0, int r1, int s, int from, int h, int a0, int base, Ahead& ah, int lb) {
  return cells<N>(k, P, r0, r1, s, from, h, a0, base, ah) ? walk<N, true>(k, P, r1 - r0, h, lb)
                                                         : walk<N, false>(k, P, r1 - r0, h, lb);
}
}  // namespace q

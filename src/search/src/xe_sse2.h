// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xe_sse2.h: part of xe.h, count() and the shifts of the live pairs for plain x86-64; the same numbers as the other
// forms. A block is four columns against a group of four rows, a byte a couple: a column a dword, as in Work::d.
// Every column is kept with each of its numbers in all lanes (Work::col), so that a group is read as it lies.

namespace q {
S2_MORE
using s2::Q;
using s2::ld;
using s2::d32;
using s2::b8;

// The vectors of a column: negated x y and z in A and in B, half squared norms, positions + LIFT. A position less that
// of a row is under LIFT + SEP where the two lie within SEP.
enum { X0, X1, Z0, Z1, N0, N1, AT, LIFT = SEP - 1 - 32768 };
typedef const Q (*Col)[AT + 1];

// Fills w.col for the columns from .. to - 1, four at a time.
S2_IN void spread(Work& w, int from, int to) {
  for (int c = from; c < to; c += 4) {
    auto neg = [&](int k) { return sub16(zero(), lu(w.q[k] + c)); };
    const Q zz = neg(ZZ), z = both(zz, d32(0xffff)), at = add16(lu(w.q[AB] + c), w16(LIFT));
    const Q v[] = {neg(0), neg(1), z, _mm_xor_si128(zz, z), lu(w.q[NN] + c), lu(w.q[NN + 1] + c), at};
    v3::each<4>([&](auto j) S128_M {
      for (int k = 0; k <= AT; k++) w.col[c + j][k] = lane<j>(v[k]);
    });
  }
}

// e: 128 + twice the log4 index of Cols, or up to one less; fa, fb: masks of the couples that do not count in A, in B;
// same: the column is the row.
struct Block {
  Q e, fa, fb, same;
};

// The block of the columns c and the rows at p (planes st entries apart). NEAR: with the test of separation. Without
// EXACT, half of ss_apart() is taken as (sum / 2 - root) + root / 2^22, and e is its exponent. The difference is exact
// unless root < sum / 4; then a root of 2^18 or more puts both results beyond the last threshold. low keeps the least
// of the last terms, see sound().
template <bool NEAR, bool EXACT> S2_IN Block block(Col c, const int32_t* rows, size_t st, Q& low) {
  auto one = [&](const Q* c) S128_M {
    const int32_t* p = v8::loop(rows);
    auto half = [&](int h) S128_M {
      return add(here(add(here(add(dot(c[X0 + h], ld(p + h * st)), dot(c[Z0 + h], ld(p + ZZ * st)))), c[N0 + h])),
                 ld(p + (NN + h) * st));
    };
    Block o;
    Q a = half(0), b = half(1);
    if (NEAR) {
      const Q d = sub16(c[AT], ld(p + AB * st)),
              far = _mm_xor_si128(_mm_cmpeq_epi32(_mm_cmpgt_epi16(d, w16(LIFT + SEP - 1)), d32(-1)), w16(0x7fff));
      o.same = _mm_cmpeq_epi32(d, w16(LIFT));
      a = _mm_max_epi16(a, far);
      b = _mm_max_epi16(b, far);
    }
    const __m128 u = _mm_cvtepi32_ps(a), v = _mm_cvtepi32_ps(b), root = _mm_sqrt_ps(u * v);
    if (EXACT) o.e = _mm_srli_epi32((Q)_mm_fnmadd_ps(root, _mm_set1_ps(SS_TWO), u + v), 24);
    else {
      const __m128 most = (__m128)here((Q)((u + v) * _mm_set1_ps(.5f) - root)), last = root * _mm_set1_ps(0x1p-22f);
      o.e = _mm_srli_epi32((Q)(most + last), 23);
      low = here(_mm_min_epi16(low, (Q)last));
    }
    o.fa = _mm_cmpgt_epi32(a, d32(cpl::RAD * cpl::RAD * HALF - 1));
    o.fb = _mm_cmpgt_epi32(b, d32(cpl::RAD * cpl::RAD * HALF - 1));
    return o;
  };
  auto two = [&](int k) S128_M {
    const Block x = one(c[k]), y = one(c[k + 1]);
    auto of = [](Q a, Q b) { return here(_mm_packs_epi32(a, b)); };
    return Block{of(x.e, y.e), of(x.fa, y.fa), of(x.fb, y.fb), NEAR ? _mm_packs_epi32(x.same, y.same) : zero()};
  };
  const Block x = two(0), y = two(2);
  Q e = _mm_packus_epi16(x.e, y.e);
  if (EXACT) e = both(under8(e, b8(64)), b8(15)), e = add8(add8(e, e), b8(128));
  return {e, _mm_packs_epi16(x.fa, y.fa), _mm_packs_epi16(x.fb, y.fb), _mm_packs_epi16(x.same, y.same)};
}

// False if a root lay under 2^18 or was no number; low begins at 0x7fff in all words. 0x3d80: the high word of 2^-4.
S2_IN bool sound(Q low) { return !(_mm_movemask_epi8(_mm_cmpgt_epi16(w16(0x3d80), low)) & 0x8888); }

// The four bytes of every dword added up.
S2_IN Q fours(Q x) { return dot(add16(both(x, w16(255)), _mm_srli_epi16(x, 8)), w16(1)); }

// w.x and w.y of the four columns from x on, over the groups named by the bits of far and of near (W words each).
template <bool EXACT>
static __attribute__((noinline)) void four(Work& w, int x, const uint64_t* far, const uint64_t* near, int W) {
  const Col c = w.col + x;
  Q low = w16(0x7fff), sa = zero(), sb = sa, na = sa, nb = sa;
  int n = 0;
  for (int j = 0; j < W; j++) {
    // 64 groups: thresholds missed, less 4 a couple that does not count, and minus such couples stay within a byte.
    Q ma = zero(), mb = ma, fa = ma, fb = ma;
    auto over = [&](uint64_t k, auto near) S128_M {
      for (; k; k &= k - 1, n += 4) {
        const Block b = block<near(), EXACT>(v8::loop(c), w.p[0] + 256 * j + 4 * (size_t)__builtin_ctzll(k), ST, low);
        const Q miss = _mm_min_epu8(_mm_avg_epu8(under8(b.e, b8(138)), zero()), b8(4));
        fa = here(sub8(fa, b.fa));
        fb = here(sub8(fb, b.fb));
        ma = here(add8(ma, but(miss, b.fa)));
        mb = here(add8(mb, but(miss, b.fb)));
      }
    };
    // At most 63 groups are summed in bytes: the last bit of a full word is done apart.
    const uint64_t all = far[j] | near[j], last = all == ~0ull ? 1ull << 63 : 0;
    for (uint64_t on = ~last; on; on = on == last ? 0 : last) {
      over(far[j] & on, std::false_type());
      over(near[j] & on, std::true_type());
      sa = add(sa, fours(ma)), sb = add(sb, fours(mb)), na = add(na, fours(fa)), nb = add(nb, fours(fb));
      ma = mb = fa = fb = zero();
    }
  }
  if (!EXACT && !sound(low)) return four<true>(w, x, far, near, W);
  na = sub(d32(n), na), nb = sub(d32(n), nb);
  auto words = [](Q a, Q b) { return either(both(a, d32(0xffff)), _mm_slli_epi32(b, 16)); };
  st(w.x + x, words(sub(_mm_slli_epi32(na, 2), sa), sub(_mm_slli_epi32(nb, 2), sb)));
  st(w.y + x, words(nb, na));
}

// brief: both chains are shorter than NONE.
static inline void count(Work& w, const Par& P, int m, int M, bool brief) {
  const int G = (m + 3) >> 2, W = (G + 63) >> 6;
  spread(w, 0, (M + 15) & ~15);
  // w.mid as in the other forms, a vector for four groups; from [6] on the positions of the first rows, then of the
  // last. ok: the bytes of [6] and [7] there.
  alignas(16) uint8_t ok[2][ST / 4];
  for (int g = 0; g < G; g += 16) {
    Q *o = (Q*)w.mid[g >> 4], at[2][4];
    for (int k = 0; k < 4; k++, o++) {
      const int r = 4 * g + 16 * k;
      Q u, v;
      auto ends = [&](const int32_t* p) S128_M {
        auto row = [&](int i) { return first(p + std::min(r + i, m - 1)); };
        auto of = [&](int i) {
          return _mm_unpacklo_epi64(_mm_unpacklo_epi32(row(i), row(i + 4)), _mm_unpacklo_epi32(row(i + 8), row(i + 12)));
        };
        if (r + 16 <= m) {
          const Q a = s2::mix<0xcc>(ld(p + r), ld(p + r + 4)), b = s2::mix<0xcc>(ld(p + r + 8), ld(p + r + 12));
          u = s2::mix<0x88>(a, b), v = s2::mix<0xdd>(a, b);
        } else u = of(0), v = of(3);
      };
      auto mid = [&](const int32_t* p) S128_M {
        ends(p);
        return sub16(sub16(zero(), _mm_srai_epi16(u, 1)), _mm_srai_epi16(v, 1));
      };
      const Q zz = mid(w.p[ZZ]);
      o[8] = both(zz, d32(0xffff));
      o[12] = _mm_xor_si128(zz, o[8]);
      for (int h = 0; h < 2; h++) {
        const Q xy = o[4 * h] = mid(w.p[h]), z = o[8 + 4 * h];
        o[16 + 4 * h] = sub(_mm_srli_epi32(add(dot(xy, xy), dot(z, z)), 1), d32(P.reach * P.reach * HALF));
      }
      ends(w.p[AB]);
      o[24] = u, o[28] = v;
      at[0][k] = both(u, d32(255)), at[1][k] = both(v, d32(255));
    }
    auto low = [](const Q* x) { return _mm_packus_epi16(_mm_packs_epi32(x[0], x[1]), _mm_packs_epi32(x[2], x[3])); };
    const Q u = low(at[0]);
    st(ok[0] + g, add8(u, b8(SEP - 1)));
    st(ok[1] + g, under8(b8(2 * SEP - 1), sub8(low(at[1]), u)));
  }
  for (int x = 0, r = 0; x < M; x += 16) {
    const int g0 = std::max(r - SEP - 3, 0) >> 2;
    r += __builtin_popcount(_mm_movemask_epi8(ld(w.f + x)));
    const int g1 = std::min(((r + SEP + 2) >> 2) + 1, G);
    // The columns that are tried, and hi and wd of their fours.
    Q t[4][5], hi[4], wd[4];
    for (int k = 0; k < 4; k++) {
      const int32_t* p = w.q[0] + x + 4 * k;
      const int8_t a = p[AB * ST], e = p[AB * ST + 3] - a;
      for (int h = 0; h < 5; h++) t[k][h] = s2::bd(p + h * ST + 1 + (k & 1));
      hi[k] = b8(a + std::max<int>(e, 0));
      wd[k] = b8(abs(e));
    }
    uint64_t on[ST / 256] = {}, close[ST / 256];
    for (int j = 0; j < W; j++) {
      auto upto = [&](int g) { return _bzhi_u64(~0ull, std::clamp(g - 64 * j, 0, 64)); };
      close[j] = upto(g1) & ~upto(g0);
    }
    for (int g = 0; g < G; g += 16) {
      const Q* o = (const Q*)w.mid[g >> 4];
      unsigned any = 0, near = 0;
      for (int k = 0; k < 4; k++) {
        auto D = [&](int v) S128_M {
          auto of = [&](int h) S128_M {
            return add(add(dot(o[4 * h + v], t[k][h]), dot(o[8 + 4 * h + v], t[k][ZZ])),
                       add(o[16 + 4 * h + v], t[k][NN + h]));
          };
          return either(of(0), of(1));
        };
        const Q lo = _mm_packs_epi32(D(0), D(1)), in = _mm_packs_epi16(lo, G - g > 8 ? _mm_packs_epi32(D(2), D(3)) : lo),
                s = _mm_adds_epu8(sub8(ld(ok[0] + g), hi[k]), wd[k]);
        any |= _mm_movemask_epi8(in);
        near |= _mm_movemask_epi8(both(in, _mm_cmpeq_epi8(_mm_max_epu8(s, ld(ok[1] + g)), s)));
      }
      const unsigned c = close[g >> 6] >> (g & 63);
      on[g >> 6] |= uint64_t(_bzhi_u32((any & ~c) | (near & c), std::min(G - g, 16))) << (g & 63);
    }
    // For each four columns: a group close along the line whose couples all lie within SEP in one chain is left out,
    // one with no such couple needs no test. Positions are compared as signed words, on short chains alone.
    for (int c = x; c < x + 16; c += 4) {
      uint64_t far[ST / 256], near[ST / 256];
      for (int j = 0; j < W; j++) far[j] = on[j] & ~close[j], near[j] = on[j] & close[j];
      Q lo = ld(w.q[AB] + c), up = lo;
      lo = _mm_min_epi16(lo, _mm_shuffle_epi32(lo, 0x4e)), up = _mm_max_epi16(up, _mm_shuffle_epi32(up, 0x4e));
      lo = _mm_min_epi16(lo, _mm_shuffle_epi32(lo, 0xb1)), up = _mm_max_epi16(up, _mm_shuffle_epi32(up, 0xb1));
      for (int g = g0 & ~3; brief && g < g1; g += 4) {
        const Q *o = (const Q*)w.mid[g >> 4] + (g >> 2 & 3), a = sub16(o[28], lo), b = sub16(up, o[24]),
                some = _mm_cmpeq_epi32(_mm_cmpgt_epi16(w16(SEP), _mm_max_epi16(a, b)), zero()),
                none = _mm_cmpeq_epi32(_mm_cmpgt_epi16(_mm_min_epi16(a, b), w16(-SEP)), zero());
        const uint64_t k = near[g >> 6] >> (g & 63) & 15, n = _mm_movemask_ps((__m128)none);
        far[g >> 6] |= (k & n) << (g & 63);
        near[g >> 6] ^= (k & ~(_mm_movemask_ps((__m128)some) & ~n)) << (g & 63);
      }
      if (c < M) four<false>(w, c, far, near, W);
      else st(w.x + c, zero()), st(w.y + c, zero());
    }
  }
}

// The tables of group g of live pairs, from the quarters t1, t2 of run(): for A, then for B, the shift of the margins
// by a couple that meets all four thresholds and its change with each one missed, a byte a pair.
S2_IN void tables(Work& w, int g, Q t1, Q t2) {
  auto low = [](Q x) { return _mm_srai_epi32(_mm_slli_epi32(x, 16), 16); };
  const Q by = _mm_packs_epi32(low(t1), low(t2)), less = _mm_packs_epi32(_mm_srai_epi32(t1, 16), _mm_srai_epi32(t2, 16));
  Q *T = (Q*)w.tab + 10 * g, was = zero();
  for (int k = 0; k < 5; k++) {
    Q v = _mm_srai_epi16(_mm_adds_epi16(_mm_subs_epi16(_mm_mullo_epi16(by, w16(4 - k)), less), w16(32)), 6);
    v = _mm_max_epi16(_mm_min_epi16(v, w16(15)), w16(-15));
    v = _mm_packs_epi16(v, v);
    T[k] = lane<0>(sub8(v, was));
    T[5 + k] = lane<1>(sub8(v, was));
    was = v;
  }
}

// x moved by n dwords (0 to 4) to higher lanes (UP) or to lower ones; zeros follow.
struct Move {
  Q by, rest, more;

  S128_M Move(int n)
      : by(_mm_cvtsi32_si128(32 * n)), rest(_mm_cvtsi32_si128(64 - 32 * n)), more(_mm_cvtsi32_si128(32 * n - 64)) {}

  template <bool UP> S128_M Q of(Q x) const {
    if (UP) {
      const Q y = _mm_slli_si128(x, 8);
      return either(either(_mm_sll_epi64(x, by), _mm_srl_epi64(y, rest)), _mm_sll_epi64(y, more));
    }
    const Q y = _mm_srli_si128(x, 8);
    return either(either(_mm_srl_epi64(x, by), _mm_sll_epi64(y, rest)), _mm_srl_epi64(y, more));
  }
};

// The running sums and differences of the 16 lanes d of a gap, by the sum `add` and the difference `sub`, to o.
template <class Add, class Sub> S2_IN void moved(Q* o, Q* d, const Move& m, Add add, Sub sub) {
  for (int k = 0; k < 4; k++) {
    d[k] = add(d[k], k & 1 ? _mm_slli_si128(d[k], 4) : _mm_srli_si128(d[k], 4));
    d[k] = add(d[k], k & 1 ? _mm_slli_si128(d[k], 8) : _mm_srli_si128(d[k], 8));
  }
  o[1] = sub(d[1], m.of<true>(d[3]));
  o[2] = sub(d[2], m.of<false>(d[0]));
  o[0] = sub(zero(), d[0]);
  o[3] = sub(zero(), d[3]);
}

// w.stat[g] and w.d[g] for gap g, whose columns begin at x; ng groups of live pairs.
template <bool EXACT> static __attribute__((noinline)) void shifts(Work& w, int g, int x, int ng) {
  const Move m(w.cls[g]);
  Q d[4], low = w16(0x7fff);
  for (int k = 0; k < 4; k++) d[k] = lu(w.w + x + 4 * k);
  moved(d, d, m, add, sub);
  for (int k = 0; k < 4; k++) ((Q*)(w.stat + g))[k] = either(but(d[k], d32(127)), d32(g & 127));
  // The columns are two runs of eight positions; a group without a row within SEP of them needs no test of separation.
  for (int t = 0; t < ng; t++) {
    const int32_t* p = w.lp[0] + 4 * t;
    const Q* T = (const Q*)w.tab + 10 * t;
    auto by = [&](int k) S128_M {
      return _mm_cmpgt_epi16(w16(LIFT + SEP + 7), sub16(add16(ld(p + AB * (LIVE + 16)), w16(2 * LIFT)), w.col[x + k][AT]));
    };
    auto all = [&](auto near) S128_M {
#pragma GCC unroll 1
      for (int k = 0; k < 4; k++) {
        const Block b = block<near(), EXACT>(w.col + x + 4 * k, p, LIVE + 16, low);
        const Q e = under8(b.e, b8(128));
        Q u = T[0], v = T[5];
        for (int j = 1; j < 5; j++) {
          const Q miss = over8(e, b8(8 + 2 * j));
          u = here(add8(u, both(miss, T[j])));
          v = here(add8(v, both(miss, T[5 + j])));
        }
        d[k] = add8(but(u, b.fa), but(v, b.fb));
        if (near()) d[k] = either(d[k], both(b.same, b8(127)));
      }
    };
    if (_mm_movemask_epi8(either(by(0), by(8)))) all(std::true_type());
    else all(std::false_type());
    moved((Q*)&w.d[g][t], d, m, _mm_adds_epi8, _mm_subs_epi8);
  }
  if (!EXACT && !sound(low)) shifts<true>(w, g, x, ng);
}

// The best move of all gaps, packed as in run(). tab: the 16 gains by the change of the number of pairs; room: the
// margins of the ng groups of live pairs.
S2_IN int best(const Work& w, int nb, int ng, const Q* tab, const I* room) {
  // By the quarters of a gap; up[g]: the moves that add cells where g are free.
  const Q u = lu((const int32_t*)tab + 9), all = d32(4 * ng * PAIR), bit = _mm_setr_epi32(1, 2, 4, 8),
          up[5] = {lane<0>(tab[2]), lane<0>(u), _mm_shuffle_epi32(u, 0x54), _mm_shuffle_epi32(u, 0xa4), u};
  auto back = [](Q x) { return _mm_shuffle_epi32(x, 0x1b); };
  Q top[4] = {};
  for (int g = 0; g < nb; g++) {
    if (!w.ok[g]) continue;
    const Q by[4] = {tab[1], up[w.cls[g]], back(up[w.cls[g]]), back(tab[1])}, ok = d32(w.ok[g]);
    Q lost[4] = {};  // pairs that do not fit after the move, by bytes
    for (int t = 0; t < ng; t++)
      for (int k = 0; k < 4; k++)
        lost[k] = sub8(lost[k], over8(zero(), _mm_adds_epi8(((const Q*)&w.d[g][t])[k], *(const Q*)(room + t))));
    for (int k = 0; k < 4; k++) {
      const Q v = add(add(((const Q*)(w.stat + g))[k], by[k]), sub(all, _mm_slli_epi32(fours(lost[k]), 13))),
              at = _mm_slli_epi32(bit, 4 * k);
      top[k] = pick(top[k], v, both(_mm_cmpgt_epi32(v, top[k]), _mm_cmpeq_epi32(both(ok, at), at)));
    }
  }
  static_assert(PAIR == 1 << 13);
  int most = INT32_MIN;
  for (int i = 0; i < 16; i++) most = std::max(most, int((uint32_t)s128_get<int>((const int*)top + i) << 4 | i));
  return most;
}
}  // namespace q

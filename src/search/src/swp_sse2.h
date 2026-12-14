// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// swp_sse2.h: part of swp2.h, cull(), codes(), gains() and the rows of walk() for plain x86-64; the same numbers as the
// other forms. A vector of bytes holds eight rows or columns, a byte for either anchor of a pair.
// The agreement of a row and a column is not looked up but computed from the difference of their codes (Quick::loss).
// Rows and columns that take no part get codes far from all others. What a couple gets that is too near along one
// chain stands in a byte of the column (v): the high four bits serve a row that is too near, whose weight is ONE / 16,
// the low ones the other rows. A byte of the row (m) masks it.

namespace q {
S2_MORE
typedef __m128 F4;

// Codes of one pair of anchors. By eight rows: a the codes, m the masks, f and g the weights as gains() multiplies
// with them (first anchor; second less 256 times the first). By column: b the codes, v as above.
struct alignas(64) Two {
  Q a[2], m[2], f[2], g[2];
  uint8_t b[64], v[64];
};

static_assert(sizeof(Two) == sizeof(y::Two), "they share Tmp::q");

// Sixteen points as far() takes them, in order: xy, z with a constant, and the constant term less 32768.
struct Six {
  Q p[4][3];
};

// Distance terms of eight points (half h) to the anchor x, z, as words less 32768, saturated.
S2_IN Q far(const Six& s, int h, Q x, Q z) {
  auto four = [&](const Q* p) __attribute__((always_inline)) { return add(add(dot(p[0], x), p[2]), dot(p[1], z)); };
  return _mm_packs_epi32(four(s.p[2 * h]), four(s.p[2 * h + 1]));
}

S2_IN Q bd(const void* p) { return lane<0>(first(p)); }
}  // namespace q

// Picks the anchors that the current tile uses, as cull() of the other forms.
static SWP_IN void cull(Line& k, const Par& P) {
  using namespace q;
  const int32_t* t = k.t;
  Q x[4], z[4];
  for (int i = 0; i < 4; i++) x[i] = q::d32(k.ax[t[(S0 + i) * W]]), z[i] = q::d32(k.az[t[(S0 + i) * W]]);
  int32_t* o = k.now;
  for (long s = 0, n = k.ns; s < n; s += 8) {
    auto four = [&](long s) __attribute__((always_inline)) {
      const Q a = q::ld(k.ax + s), c = q::ld(k.ac + s), bound = q::ld(k.an + s);
      auto in = [&](int i) __attribute__((always_inline)) {
        return _mm_cmpgt_epi32(q::add(q::dot(a, x[i]), q::dot(c, z[i])), bound);
      };
      return q::but(q::either(q::either(in(0), in(1)), q::either(in(2), in(3))), q::ld(k.at + W + s));
    };
    const unsigned m = _mm_movemask_ps((F4)four(s)) | _mm_movemask_ps((F4)four(s + 4)) << 4;
    if (m)
      for (int i = 0; i < 8; i++) *o = k.at[W + s + i], o += m >> i & 1;
  }
  q::su(o, q::d32(P.pad));
  q::su(o + 4, q::d32(P.pad));
  k.nq = (o - k.now + 1) >> 1;
}

// Fills w.q for the rows and columns of the tile, sums the weights and hands the sums to shares(), as codes() of the
// other forms. A first pass stores the places in the tables, a second one reads them.
static SWP_IN void codes(Line& k, Tmp& w, const Par& P) {
  using namespace q;
  typedef Par::Quick T;
  const int32_t* t = k.t;
  const Cols& cs = *k.c;
  const long n = k.nq;
  const auto& z = P.z;
  if (__builtin_expect(n > TWOS || k.vast, 0)) return plain(k, w, P);
  // k.m: for each word of k.now, the offset into z.near of its mask, as in the other forms.
  for (long u = 0; u < 2 * n; u += 4) {
    const Q x = sub16(q::ld(k.now + u), q::d32(SWP_T(ORG))), y = sub16(x, _mm_subs_epu16(x, q::w16(63)));
    q::st(k.m + u, _mm_srli_epi16(add16(_mm_mullo_epi16(y, q::ld(z.by)), q::ld(z.from)), 7));
  }
  q::Six r, c[2];
  {
    const int32_t *xy = k.xy + SWP_T(X), *zw = k.zw + SWP_T(X);
    alignas(16) int32_t part[2][W];
    // Rows that the stretch before has covered count as zero and are not read.
    if (const uint32_t live = SWP_T(LIVE); __builtin_expect(~live & 0xffff, 0)) {
      for (int i = 0; i < W; i++) part[0][i] = live >> i & 1 ? xy[i] : 0, part[1][i] = live >> i & 1 ? zw[i] : 0;
      xy = part[0];
      zw = part[1];
    }
    for (int i = 0; i < 4; i++) {
      const Q v = q::lu(zw + 4 * i);
      r.p[i][0] = q::lu(xy + 4 * i);
      r.p[i][1] = q::either(q::both(v, q::d32(0xffff)), q::d32(k.one));
      r.p[i][2] = q::sub(_mm_sra_epi32(q::both(v, q::d32(-65536)), k.by), q::d32(32768));
    }
    for (int i = 0; i < 8; i++) {
      Q* p = c[i >> 2].p[i & 3];
      const long j = SWP_T(COL) + 4 * i;
      p[0] = q::lu(cs.bx + j);
      p[1] = q::lu(cs.bc + j);
      p[2] = q::sub(q::lu(cs.bn + j), q::d32(32768));
    }
  }
  q::Two *const all = (q::Two*)w.q, *const end = all + n;
  const uint16_t* e = (const uint16_t*)k.now;
  // Mask of the eight rows or columns from 8 h on that are too near either anchor of the pair at e.
  auto near = [&](const uint16_t* e, int h) __attribute__((always_inline)) {
    e += 2 * SLOTS;
    return q::either(q::lu(z.near[0] + 16 * h + e[0]), q::lu(z.near[1] + 16 * h + e[2]));
  };
  Q some = q::zero(), every = q::b8(-1);  // the bits set in some and in all indices of rows
  for (q::Two* p = all; p != end; p++, e += 4) {
    const char *u = (const char*)k.ax + e[0], *v = (const char*)k.ax + e[2];
    Q x0 = q::bd(u), z0 = q::bd(u + sizeof k.ax), x1 = q::bd(v), z1 = q::bd(v + sizeof k.ax);
    for (int h = 0; h < 2; h++) {
      const Q u = q::either(_mm_srli_epi16(far(r, h, x0, z0), 8), q::both(far(r, h, x1, z1), q::w16(0xff00))),
              no = near(e, h);
      some = q::either(some, u);
      every = q::both(every, u);
      p->a[h] = q::either(u, no);
      p->m[h] = no;
    }
    x0 = q::d32(cs.cx[e[1]]), z0 = q::d32(cs.cz[e[1]]), x1 = q::d32(cs.cx[e[3]]), z1 = q::d32(cs.cz[e[3]]);
    for (int h = 0; h < 4; h++) {
      const Q a = far(c[h >> 1], h & 1, x0, z0), b = far(c[h >> 1], h & 1, x1, z1);
      q::st(p->b + 16 * h, add16(_mm_srli_epi16(a, 8), q::both(_mm_srli_epi16(b, 2), q::w16(63 << 6))));
    }
  }
  // An index of a row over 63 is outside the table. Those of columns are not (VAST), unless the column lies off the
  // chain, where the cells are barred.
  if (__builtin_expect(_mm_movemask_epi8(q::but(every, add8(some, some))) != 0xffff, 0)) return plain(k, w, P);
  const Q* const by = (const Q*)P.quick.by[k.lev];
  const Q low = q::w16(255);
  Q n0[2] = {}, s[4] = {};
  e = (const uint16_t*)k.now + 1;
  for (q::Two* p = all; p != end; p++, e += 4) {
    for (int h = 0; h < 2; h++) {
      const Q x = eight(P.quick.row, s128_get<uint64_t>(p->a + h)),
              y = eight(P.quick.row, s128_get<uint64_t>((const char*)(p->a + h) + 8)), no = p->m[h],
              f = _mm_packus_epi16(_mm_srli_epi16(x, 8), _mm_srli_epi16(y, 8));
      n0[h] = _mm_adds_epu8(n0[h], q::but(f, no));
      p->a[h] = _mm_packus_epi16(q::both(x, low), q::both(y, low));
      p->m[h] = _mm_xor_si128(q::b8(15), no);
      p->f[h] = q::both(f, low);
      p->g[h] = sub16(_mm_srli_epi16(f, 8), _mm_slli_epi16(f, 8));
    }
#pragma GCC unroll 4
    for (int h = 0; h < 4; h++) {
      const Q no = near(e, h), b = _mm_max_epu8(q::words<2>(P.quick.col, p->b + 16 * h), q::both(no, q::b8(T::NONE)));
      auto from = [&](int x) __attribute__((always_inline)) { return over8(b, q::b8(T::BASE + x - 1)); };
      const Q off = from(CODES);
      s[h] = add8(s[h], off);
      q::st(p->b + 16 * h, b);
      q::st(p->v + 16 * h,
            add8(add8(add8(by[0], q::both(from(CODES - 3), by[1])),
                      add8(q::both(from(CODES - 2), by[2]), q::both(from(CODES - 1), by[3]))),
                 add8(q::both(off, by[4]), q::both(no, by[5]))));
    }
  }
  // Bytes to words: the two anchors of a pair are added. If a byte of n0 may have saturated, the weights are summed
  // again in four parts.
  auto two = [&](Q x) __attribute__((always_inline)) { return add16(q::both(x, low), _mm_srli_epi16(x, 8)); };
  const bool full = _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_max_epu8(n0[0], n0[1]), q::b8(-1)));
  for (int h = 0; h < 2; h++) {
    n0[h] = two(n0[h]);
    if (__builtin_expect(full, 0)) {
      Q f[2] = {};
      for (long i = 0; i < n; i++)
        f[i & 1] = _mm_adds_epu8(f[i & 1], q::but(q::either(all[i].f[h], _mm_slli_epi16(all[i].g[h], 8)),
                                                  over8(q::zero(), all[i].m[h])));
      n0[h] = add16(two(f[0]), two(f[1]));
    }
  }
  for (Q& x : s) x = _mm_slli_epi16(two(add8(x, q::b8(n))), 5);
  static_assert(ONE == 32, "the shift above");
  shares(k, w, P, s128_mki(n0[0], n0[1]), s128_mki(s[0], s[1]), s128_mki(s[2], s[3]));
}

// Computes the cells w.D from the codes in w.q, eight rows by eight diagonals at a time.
static SWP_IN void gains(Line& k, Tmp& w, const Par& P) {
  using namespace q;
  typedef Par::Quick T;
  if (k.nq < 0) return;  // plain() has filled w.D
  const q::Two *const all = (const q::Two*)w.q, *const end = all + k.nq;
#pragma GCC unroll 1
  for (int part = 0; part < 4; part++) {
    const int h = part >> 1, d = part & 1;  // rows from 8 h on, diagonals from 8 d on
    Q c[8];
    // Four diagonals at a time, so that all stays in registers.
    for (int e0 = 0; e0 < 8; e0 += 4) {
      Q s[4] = {};
      for (const q::Two* p = all; p != end; p++) {
        const Q a = p->a[h], m = p->m[h], f = p->f[h], g = p->g[h];
        const uint8_t* at = p->b + 16 * (h + d) + 2 * e0;
        v3::each<4>([&](auto e) __attribute__((always_inline)) {
          const Q u = apart(a, q::lu(at + 2 * e)), y = under8(u, q::b8(2)),
                  loss = add8(u, _mm_min_epu8(add8(y, _mm_min_epu8(_mm_avg_epu8(y, q::zero()), q::b8(2))),
                                              _mm_max_epu8(y, q::b8(9)))),
                  x = q::either(under8(q::b8(T::BEST), loss), q::both(q::lu(at + 64 + 2 * e), m));
          s[e] = add16(add16(s[e], _mm_mullo_epi16(x, f)), _mm_mullo_epi16(_mm_srli_epi16(x, 8), g));
        });
      }
      for (int e = 0; e < 4; e++) c[e0 + e] = s[e];
    }
    const Q hi = q::d32(-65536), low = q::d32(0xffff), half = q::d32(P.part), odd = q::d32((uint32_t)P.part >> 16);
    const int32_t* rs = w.rs[0] + 4 * h;
    Q* D = (Q*)w.D[8 * h] + d;
    // Row r of the eight: x holds its sums, diagonals 2 m and 2 m + 1 in lane m; the cells as in the other forms.
    auto row = [&](int r, Q x) __attribute__((always_inline)) {
      const char* on = (const char*)P.on - 32 + w.cur[8 * h + r] + 16 * d;
      const int j = row_at(r);
      D[4 * r] = q::add(q::both(q::dot(q::either(q::both(x, low), half),
                                       add16(q::d32(rs[4 * W + j]), q::lu(rs + 4 * d + (r & 1) * W + r / 2))),
                                hi),
                        q::ld(on));
      D[4 * r + 2] =
          q::add(q::both(q::dot(q::either(q::both(x, hi), odd),
                                add16(q::d32(rs[5 * W + j]), q::lu(rs + 4 * d + (3 - (r & 1)) * W + (r + 1) / 2))),
                         hi),
                 q::ld(on + 32));
    };
    auto four = [&](int r, Q p, Q s, Q u, Q v) __attribute__((always_inline)) {
      const Q a = _mm_unpacklo_epi32(p, s), b = _mm_unpackhi_epi32(p, s), c = _mm_unpacklo_epi32(u, v),
              d = _mm_unpackhi_epi32(u, v);
      row(r, _mm_unpacklo_epi64(a, c));
      row(r + 1, _mm_unpackhi_epi64(a, c));
      row(r + 2, _mm_unpacklo_epi64(b, d));
      row(r + 3, _mm_unpackhi_epi64(b, d));
    };
    four(0, _mm_unpacklo_epi16(c[0], c[1]), _mm_unpacklo_epi16(c[2], c[3]), _mm_unpacklo_epi16(c[4], c[5]),
         _mm_unpacklo_epi16(c[6], c[7]));
    four(4, _mm_unpackhi_epi16(c[0], c[1]), _mm_unpackhi_epi16(c[2], c[3]), _mm_unpackhi_epi16(c[4], c[5]),
         _mm_unpackhi_epi16(c[6], c[7]));
  }
}

// The rows of walk(). all: C, N, Z and G, even and odd diagonals each. With LIFT added, the scores that count are
// floats of the same order, so maxps serves as the missing integer maximum. Returns false, with nothing changed that
// walk() reads, if a score came near the ends of its word. The delayed rows end in w.late.
static SWP_IN bool quick(Tmp& w, const Par& P, Y* all, long rows, uint32_t* b, const int32_t* first, int32_t* le,
                         const int32_t* he, const int32_t* ho) {
  using namespace q;
  enum { LIFT = 128 };
  if (!rows) return false;
  const Q lift = q::d32(LIFT << 16), hi = q::d32(-65536), low = q::d32(0xffff), open = q::d32(P.wopen);
  auto most = [](Q a, Q b) { return (Q)_mm_max_ps((F4)a, (F4)b); };  // a may be anything under b
  Q C[4], N[4], Z[4], G[4];  // even diagonals, low and high half, then odd ones
  for (int i = 0; i < 4; i++) {
    auto half = [&](int k) { return i & 1 ? all[k + (i >> 1)].hi : all[k + (i >> 1)].lo; };
    C[i] = q::add(half(0), lift), N[i] = half(2), Z[i] = half(4), G[i] = q::add(half(6), lift);
  }
  // The largest and the least high word of a score; those of G lie from LIFT on.
  Q top = _mm_max_epi16(_mm_max_epi16(G[0], G[1]), _mm_max_epi16(G[2], G[3])),
    end = _mm_srai_epi32(q::sub(_mm_min_epi16(_mm_min_epi16(G[0], G[1]), _mm_min_epi16(G[2], G[3])), lift), 31);
  end = q::both(end, q::d32(INT32_MIN));
  const Q* D = (const Q*)w.D[0];
  int32_t *const late = w.late, *const left = le;
  auto row = [&](int j, const int32_t* pe, const int32_t* po) __attribute__((always_inline)) {
    const Q f = q::d32(first[j]);
    Q m[4];
    for (int i = 0; i < 4; i++) {
      const Q h = q::lu((i & 2 ? po : pe) + 4 * (i & 1)), on = _mm_cmpgt_epi32(h, N[i]);
      C[i] = q::add(C[i], D[4 * j + i]);
      Z[i] = _mm_xor_si128(Z[i], q::both(_mm_xor_si128(Z[i], q::either(q::both(h, low), f)), on));
      N[i] = _mm_xor_si128(N[i], q::both(_mm_xor_si128(N[i], h), on));
      q::st(b + 8 * j + 4 * (i & 1) + (i >> 1) * 32768, Z[i]);
      m[i] = q::add(C[i], q::both(N[i], hi));
      top = _mm_max_epi16(top, m[i]);
      end = _mm_min_epi16(end, m[i]);
    }
    // x: the running maximum over the lanes.
    Q x[2];
    for (int i = 0; i < 2; i++) {
      m[i] = most(m[i], lift);
      x[i] = most(m[2 + i], m[i]);
      x[i] = most(_mm_slli_si128(x[i], 4), x[i]);
      x[i] = most(_mm_slli_si128(x[i], 8), x[i]);
    }
    const Q y = lane<3>(x[0]);
    x[1] = most(x[1], y);
    le[(j & 1) * 3 * W + j / 2] = _mm_cvtsi128_si32(G[0]);
    const Q u0 = _mm_shuffle_epi32((Q)_mm_move_ss((F4)G[0], (F4)G[1]), 0x39),
            u1 = (Q)_mm_shuffle_ps((F4)G[1], _mm_shuffle_ps((F4)G[1], (F4)G[3], 0xff), 0x89);
    G[0] = most(_mm_slli_si128(x[0], 4), most(G[2], m[0]));
    G[1] = most((Q)_mm_move_ss((F4)_mm_slli_si128(x[1], 4), (F4)y), most(G[3], m[1]));
    G[2] = most(u0, x[0]);
    G[3] = most(u1, x[1]);
    for (int i = 0; i < 4; i++) q::st(late + (2 * j + (i >> 1)) * W + 4 * (i & 1), q::sub(G[i], q::add(C[i], open)));
  };
  const int32_t *e3 = (const int32_t*)w.h3, *o3 = e3 + 8;
  he += 4 * W, ho += 4 * W;
  for (const Q* stop = D + 4 * rows; D != stop; D += 16, b += 32, first += 4, le += 2) {
    row(0, he, ho);
    row(1, he + 2 * W, ho + 2 * W);
    row(2, he + 4 * W, ho + 4 * W);
    row(3, e3, o3);
    he = late, ho = late + W, e3 = late + 6 * W, o3 = late + 7 * W;
  }
  if (__builtin_expect(_mm_movemask_epi8(q::either(_mm_cmpgt_epi16(top, q::w16(0x7f7f)),
                                                   _mm_cmpgt_epi16(q::w16(LIFT - 32768), end))) &
                           0xcccc,
                       0))
    return false;
  for (int i = 0; i < 4; i++) {
    int32_t* p = left + (i >> 1) * 3 * W + 4 * (i & 1);
    q::st(p, q::sub(q::ld(p), lift));
    C[i] = q::sub(C[i], lift), G[i] = q::sub(G[i], lift);
  }
  for (int i = 0; i < 2; i++)
    all[i] = s128_mki(C[2 * i], C[2 * i + 1]), all[2 + i] = s128_mki(N[2 * i], N[2 * i + 1]),
    all[4 + i] = s128_mki(Z[2 * i], Z[2 * i + 1]), all[6 + i] = s128_mki(G[2 * i], G[2 * i + 1]);
  return true;
}

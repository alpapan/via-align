// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xs_sse2.h: the kernels of xs2.h for plain SSE2, giving the same blocks; all numbers are those of xs.h.
// SSE2 has no byte shuffle, so a vector is one row of a tile: 16 diagonals against one residue of A. The code of that
// residue picks a set of bounds from a table, and the value of a couple is a sum of range tests on the codes of B.
// Codes of B: 0 to 31 near, RING to RING + 2, FAR, NONE. Codes of A: twice the number of the class (0: far).
// In the DP vector j holds the diagonals j, j + 4, j + 8 and j + 12.

namespace x1 {
S2_NAMES

enum {
  TOP = 92,  // squared distances from here on are far; they are clamped to TOP
  RING = 41,
  FAR = 64,
  CLASSES = 36  // of A: far, 32 near codes, three of the ring
};

// Tests of a class of A on a code b of B. Each hit adds one to C: b lies in one of four ranges, the first of which
// begins at first and ends before end, the others are first + 6 to 17, 9 to 15 and 11 to 13; or (b - first - 13 + 127) &
// mask == is. The couple counts in N if b < counts. first and end are stored as couples() reads them.
struct Tests {
  uint8_t first[CLASSES][16], end[CLASSES][16], mask[CLASSES][16], is[CLASSES][16], counts[CLASSES][16];
};

// The window of tf as a line with steps: base + slope u, plus by[k] where u > from[k], u = place in the window.
struct Ramp {
  enum { STEPS = 4 };

  uint8_t start[16], base[16], top[16], from[STEPS][16], by[STEPS][16];
  int slope;
};

struct Tables {
  alignas(64) Tests t;
  Ramp f[NS];
  s2::Twice<TOP + 1> ca, cb;
  s2::Twice<128> ln, lc;
};

inline Tables TB;

// Fills TB from the tables of xs.h and checks every entry against them.
static inline void fill(const Par& P) {
  uint8_t a[TOP + 1], b[TOP + 1], old[128];  // old: the code of xs.h for a code of B, 0xff: no such code
  memset(old, 0xff, sizeof old);
  for (int t = 0; t <= TOP; t++) {
    a[t] = 2 * (P.ta[t] >= 92 ? P.ta[t] - 91 : P.ta[t] ? P.ta[t] - 44 : 0);
    b[t] = P.tb[t] < 32 ? P.tb[t] : P.ta[t] ? P.tb[t] - 79 + RING : FAR;
    old[b[t]] = P.tb[t];
  }
  bool good = !a[TOP] && a[TOP - 1];
  for (int t = TOP; t < 128; t++) good &= P.ta[t] == P.ta[TOP] && P.tb[t] == P.tb[TOP];
  for (int c = 0; c < CLASSES; c++) {
    // The ranges lie round the code of a near class; those of the far class hold no code.
    const int ta = c > 32 ? c + 44 : c ? c + 91 : 0, first = c > 32 ? c - 12 : c ? c - 13 : FAR + 1;
    int want[128], counts = -128, all = 255, any = 0, end = std::max(first, 0);
    auto value = [&](int x) { return P.tk[std::max(ta - old[x], 0)]; };
    auto seen = [&](int x) { return uint8_t(x - first + 114); };
    for (int x = 0; x < 128; x++) {
      const int d = x - first;
      want[x] = old[x] == 0xff ? 0 : (value(x) & 31) - (d >= 6 && d <= 17) - (d >= 9 && d <= 15) - (d >= 11 && d <= 13);
      if (old[x] != 0xff && value(x) >= 32) counts = x + 1;
    }
    // The first range runs as long as something is left to count; in the ring it stays empty. What is then left must be
    // the codes that agree in some of their bits.
    for (int x = end; c <= 32 && x < FAR && (want[x] > 0 || old[x] == 0xff); x++)
      if (want[x]) want[x]--, end = x + 1;
    for (int x = 0; x < 128; x++)
      if (want[x]) all &= seen(x), any |= seen(x);
    const int mask = any ? ~(all ^ any) & 255 : 0, is = any ? all : 1;
    for (int x = 0; x < 128; x++)
      if (old[x] != 0xff || x == NONE)
        good &= want[x] == ((seen(x) & mask) == is) && (x < counts) == (old[x] != 0xff && value(x) >= 32);
    memset(TB.t.first[c], first + 128, 16);
    memset(TB.t.end[c], end - first - 128, 16);
    memset(TB.t.mask[c], mask, 16);
    memset(TB.t.is[c], is, 16);
    memset(TB.t.counts[c], counts, 16);
  }
  for (int q = 0; q < NS; q++) {
    const uint8_t* t = P.s[q].tf;
    Ramp& f = TB.f[q];
    int lo = 0, n = 0, end = 1;
    while (lo < 112 && t[lo + 1] == t[0]) lo++;
    while (end < 15 && t[lo + end] != t[127]) end++;
    good &= t[lo + end] == t[127];
    f.slope = t[lo + 1] - t[lo];
    // The last step of the window may be cut short by top.
    for (int u = 1; u <= end; u++)
      if (const int by = t[lo + u] - t[lo + u - 1] - f.slope; by && (u < end || by > 0)) {
        if (n == Ramp::STEPS) abort();
        memset(f.from[n], u - 1, 16);
        memset(f.by[n++], by, 16);
      }
    memset(f.start, lo, 16);
    memset(f.base, t[0], 16);
    memset(f.top, t[127], 16);
    good &= f.slope == 2 << q && t[0] + 15 * f.slope + Ramp::STEPS < 256;
  }
  if (!good) abort();
  TB.ca.fill(a);
  TB.cb.fill(b);
  TB.ln.fill(P.ln);
  TB.lc.fill(P.lc);
}

// Copies points lo to hi of P, in eights (so up to 7 more are written), to place `at` of x: x[0] takes the words of
// P.xy, x[1] those of P.zw, every 16-bit half times 8. t takes their indices in P.
static inline void take(const Pts& P, int lo, int hi, int at, int32_t (*x)[ST], uint16_t* t) {
  for (X v = _mm_add_epi16(_mm_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7), w16(lo)); lo <= hi;
       lo += 8, at += 8, v = _mm_add_epi16(v, w16(8))) {
    for (int h = 0; h < 8; h += 4)
      su(x[0] + at + h, _mm_slli_epi16(lu(P.xy + lo + h), 3)), su(x[1] + at + h, _mm_slli_epi16(lu(P.zw + lo + h), 3));
    su(t + at, v);
  }
}

// Pads x behind its r points as xs2.h does and lays them out as planes at p: for every eight points a vector each of x,
// y and z in 16 bits. Returns whether the points lie within 2^14 of each other; if so, the planes are doubled. tail gets
// the last 32 points as they are.
static inline bool planes(int32_t (*x)[ST], int r, X* p, X* tail) {
  const X far = _mm_add_epi16(d32(x[0][0]), w16(0x4000));
  X lo = d32(x[0][0]), hi = lo, lz = d32(x[1][0]), hz = lz;
  for (int i = 0; i < r; i += 4) {
    const int j = std::min(i, r - 4);
    const X a = lu(x[0] + j), b = lu(x[1] + j);
    lo = _mm_min_epi16(lo, a), hi = _mm_max_epi16(hi, a), lz = _mm_min_epi16(lz, b), hz = _mm_max_epi16(hz, b);
  }
  auto wide = [](X lo, X hi) {
    lo = _mm_min_epi16(lo, _mm_shuffle_epi32(lo, 0x4e)), hi = _mm_max_epi16(hi, _mm_shuffle_epi32(hi, 0x4e));
    lo = _mm_min_epi16(lo, _mm_shuffle_epi32(lo, 0xb1)), hi = _mm_max_epi16(hi, _mm_shuffle_epi32(hi, 0xb1));
    return _mm_cvtsi128_si32(_mm_sub_epi16(hi, lo));
  };
  const bool narrow = !(wide(lo, hi) & 0xc000c000) && !(wide(lz, hz) & 0xc000);
  for (int u = 0; u < 64; u += 4)
    su(x[0] + r + u, far), su(x[1] + r + u, add(_mm_setr_epi32(0x20000, 0x60004, 0xa0008, 0xe000c), d32((u & 12) * 0x40004)));
  const int n = (r + 31) >> 5 << 2;
  const X by = _mm_cvtsi32_si128(narrow);
  auto low = [](X v) { return _mm_srai_epi32(_mm_slli_epi32(v, 16), 16); };
  for (int c = 0; c < n; c++, p += 3) {
    const X a = ld(x[0] + 8 * c), b = ld(x[0] + 8 * c + 4);
    const X v[3] = {_mm_packs_epi32(low(a), low(b)), _mm_packs_epi32(_mm_srai_epi32(a, 16), _mm_srai_epi32(b, 16)),
                    _mm_packs_epi32(low(ld(x[1] + 8 * c)), low(ld(x[1] + 8 * c + 4)))};
    for (int k = 0; k < 3; k++) {
      p[k] = _mm_sll_epi16(v[k], by);
      tail[3 * (c & 3) + k] = v[k];
    }
  }
  return narrow;
}

static inline void planes(Work& w, int ra, int rb) {
  w.narrow[1] = planes(w.xb, rb, (X*)w.pb, w.tail);
  w.narrow[0] = planes(w.xa, ra, (X*)w.pa, w.tail);
}

// The three rounded squares (a a + 2^14 >> 15) of the differences between the point x and the eight points at p; the
// first two are added in xy. TWICE: x and p are doubled.
template <bool TWICE> S2_IN void squares(const X* x, const X* p, X& xy, X& z) {
  auto of = [&](int k) S128_M {
    const X a = _mm_sub_epi16(p[k], x[k]), b = _mm_sub_epi16(x[k], p[k]);
    return TWICE ? _mm_avg_epu16(_mm_mulhi_epi16(a, a), zero()) : _mm_mulhrs_epi16(b, b);
  };
  xy = _mm_add_epi16(of(0), of(1));
  z = of(2);
}

// Rows of codes for `count` anchors; place(k) gives the point, row(k) the row of anchor k. bins(squares of two vectors,
// place less point) gives sixteen squared distances as table indices. They are stored in the row and put through the
// table while the next row is made; then done(k) is called. A: the last 32 points are read from the plain copy, and
// empty(k, c, bits) notes the groups of four points of which all have index top.
template <bool A, bool NARROW, int N, class Place, class Row, class Bins, class Empty, class Done>
S2_IN void coded(Work& w, int n, long count, const s2::Twice<N>& tab, Place place, Row row, Bins bins, Empty empty,
                 Done done) {
  const X* const p0 = (const X*)(A ? w.pa : w.pb);
  const int16_t *xy = (const int16_t*)(A ? w.xa : w.xb)[0], *zw = (const int16_t*)(A ? w.xa : w.xb)[1];
  uint8_t* last = nullptr;
  auto make = [&](long k, auto more) S128_M {
    const long i = place(k);
    const X x[3] = {w16(xy[2 * i]), w16(xy[2 * i + 1]), w16(zw[2 * i])};
    const X y[3] = {_mm_add_epi16(x[0], x[0]), _mm_add_epi16(x[1], x[1]), _mm_add_epi16(x[2], x[2])};
    uint8_t* const o = row(k);
    auto part = [&](long c, const X* p, auto twice) S128_M {
      unsigned bits = 0;
      for (int h = 0; h < 2; h++) {
        X s[2], z[2];
        squares<twice()>(twice() ? y : x, p + 6 * h, s[0], z[0]);
        squares<twice()>(twice() ? y : x, p + 6 * h + 3, s[1], z[1]);
        const X t = bins(s, z, 32 * c + 16 * h - i, twice);
        st(o + 32 * c + 16 * h, t);
        if (A) bits |= _mm_movemask_ps((__m128)_mm_cmpeq_epi32(t, b8(N - 1))) << 4 * h;
        if (more()) st(last + 32 * c + 16 * h, tab(last + 32 * c + 16 * h));
      }
      if (A) empty(k, c, bits);
    };
    const long m = A && NARROW ? n - 1 : n;
    for (long c = 0; c < m; c++) part(c, p0 + 12 * c, std::bool_constant<NARROW>());
    if (A && NARROW) part(m, w.tail, std::false_type());
    last = o;
  };
  if (count <= 0) return;
  make(0, std::false_type());
  for (long k = 1; k < count; k++) make(k, std::true_type()), done(k - 1);
  for (long c = 0; c < 32 * n; c += 16) st(last + c, tab(last + c));
  done(count - 1);
}

// Rows of codes for the anchors from `from` to `to` - 1, as in xs2.h.
template <bool ISA, bool NARROW> static void rows_in(Work& w, int from, int to, int n) {
  const long stride = w.stride, gs = w.gs, qs = 64 * w.nb;
  uint8_t* const gm = (uint8_t*)w.gm + from;
  auto place = [&](long k) S128_M { return (ISA ? w.pi : w.pj)[from + k]; };
  auto row = [&](long k) S128_M { return w.rows + (ISA ? (from + k) * stride + qs : 8 * (long)w.po[from + k]); };
  coded<ISA, NARROW>(
      w, n, to - from, ISA ? TB.ca : TB.cb, place, row,
      [](const X* s, const X* z, long, auto twice) S128_M {
        const X t = _mm_packs_epi16(_mm_adds_epi16(s[0], z[0]), _mm_adds_epi16(s[1], z[1]));
        return _mm_min_epu8(twice() ? t : t & b8(127), b8(TOP));
      },
      [&](long k, long c, unsigned bits) S128_M { gm[k + c * gs] = bits; },
      [&](long k) S128_M {
        const long i = place(k);
        if (ISA) {
          const int g0 = (i >> 2) - 2, m = 31 << (g0 & 7);
          uint8_t* g = gm + k + (g0 >> 3) * gs;
          g[0] |= m;
          g[gs] |= m >> 8;
        } else {
          uint8_t* o = row(k) + std::min(std::max(i - 9, 0l), qs - 19);
          su(o, b8(NONE));
          su(o + 3, b8(NONE));
        }
      });
}

template <bool ISA> static inline void rows_of(Work& w, const Par&, int from, int to, int n) {
  if (w.narrow[!ISA]) rows_in<ISA, true>(w, from, to, n);
  else rows_in<ISA, false>(w, from, to, n);
}

// The lists of xs2.h without the zeros that fill them; the room is counted as if they were there.
static inline int lists(Work& w, int n, int slots, int& est) {
  const int ng = w.ng, mw = (slots + 15) >> 4, m8 = (slots + 7) >> 3;
  const long gs = w.gs;
  uint16_t *M = w.ga, *l = w.list;
  int q = 0;
  est = 0;
  for (int c = 0; 8 * c < ng; c++) {
    uint8_t* g = (uint8_t*)w.gm + c * gs;
    su(g + slots, b8(-1));
    *g = 255;
    for (int k = 0; k < mw; k++) {
      X x = ~ld(g + 16 * k);
#pragma GCC unroll 8
      for (int b = 7; b >= 0; b--) M[(8 * c + b) * mw + k] = _mm_movemask_epi8(x), x = _mm_add_epi8(x, x);
    }
  }
  const X by = w16(w.act[1]), step = _mm_slli_epi16(by, 3);
  for (int g = 0; g < ng; g++) {
    const uint8_t* b = (const uint8_t*)(M + g * mw);
    uint16_t* const l0 = l;
    X at = zero();
    for (int k = 0; k < m8; k++, at = _mm_add_epi16(at, step)) {
      const X i = _mm_unpacklo_epi8(_mm_loadl_epi64((const X*)v3::PLACES.at[b[k]]), zero());
      su(l, _mm_add_epi16(_mm_mullo_epi16(i, by), at));
      l += s2::ONES.in[b[k]];
    }
    const int m = l - l0;
    est += m * s2::ONES.in[w.was[g >> 3] >> 4 * (g & 7) & 15];
    q += SEV * ((m + 6) * 9363 >> 16);
    w.end[g] = l - w.list;
    if (q + n + 64 > w.lroom) return -1;
  }
  return q;
}

// The place of cell p in w.Y.
S2_IN int cell(int p) { return (p & ~15) + (p & 3) * 4 + (p >> 2 & 3); }

// Adds the couples of the anchors l to e - 1 (at least one) to c and n, a vector for each of four rows. pa, pb: the
// codes of the four rows and of the first column in slot 0. In assembly, since the loop needs all but one of the vector
// registers.
S2_IN void couples(const uint16_t* l, const uint16_t* e, const uint8_t* pa, const uint8_t* pb, X* c, X* n) {
#define X1_AT(k) #k "*576(%[T],%%rcx,8)"
#define X1_HIT(sum) "psubb %%xmm15,%[" #sum "]\n\t"
#define X1_ROW(r)                                                                                          \
  "movzbl " #r "(%[pa],%%rax,8),%%ecx\n\tmovdqu " #r "(%[pb],%%rax,8),%%xmm14\n\t"                         \
  "movdqa " X1_AT(4) ",%%xmm15\n\tpcmpgtb %%xmm14,%%xmm15\n\t" X1_HIT(n##r)                                \
  "psubb " X1_AT(0) ",%%xmm14\n\tmovdqa " X1_AT(1) ",%%xmm15\n\tpcmpgtb %%xmm14,%%xmm15\n\t" X1_HIT(c##r)   \
  "paddb %[on],%%xmm14\n\tmovdqa %%xmm14,%%xmm15\n\tpcmpgtb %[w2],%%xmm15\n\t" X1_HIT(c##r)                \
  "paddb %[two],%%xmm14\n\tmovdqa %%xmm14,%%xmm15\n\tpcmpgtb %[w3],%%xmm15\n\t" X1_HIT(c##r)               \
  "paddb %[two],%%xmm14\n\tmovdqa " X1_AT(2) ",%%xmm15\n\tpand %%xmm14,%%xmm15\n\t"                        \
  "pcmpeqb " X1_AT(3) ",%%xmm15\n\t" X1_HIT(c##r) "pcmpgtb %[w4],%%xmm14\n\tpsubb %%xmm14,%[c" #r "]\n\t"
  static_assert(sizeof TB.t.first == 576);
  asm("1:\n\tmovzwl (%[l]),%%eax\n\tadd $2,%[l]\n\t" X1_ROW(0) X1_ROW(1) X1_ROW(2) X1_ROW(3) "cmp %[l],%[e]\n\tjne 1b"
      : [l] "+r"(l), [c0] "+x"(c[0]), [c1] "+x"(c[1]), [c2] "+x"(c[2]), [c3] "+x"(c[3]), [n0] "+x"(n[0]),
        [n1] "+x"(n[1]), [n2] "+x"(n[2]), [n3] "+x"(n[3])
      // The first range begins at -128, the others end at 127.
      : [e] "r"(e), [pa] "r"(pa), [pb] "r"(pb), [T] "r"(&TB.t), [on] "x"(b8(-18)), [two] "x"(b8(2)),
        [w2] "x"(b8(127 - 12)), [w3] "x"(b8(127 - 7)), [w4] "x"(b8(127 - 3))
      : "rax", "rcx", "xmm14", "xmm15", "cc", "memory");
#undef X1_AT
#undef X1_HIT
#undef X1_ROW
}

// Couples, gains and dynamic programming as in xs2.h. Without SH all values are raised by 2^27, which keeps them among
// the normal floats (see s2::most): no path can gain 2^30 + 2^24 or lose 2^25, and NO lies 2^26 lower.
template <int FIRST, int SH> static int sweep(Work& w, const Par&, Kit& K) {
  const uint16_t* l = w.list;
  const uint8_t* const rows = w.rows;
  const int ng = w.ng, one = 2 << K.PB >> K.sh;
  const Ramp& F = TB.f[!FIRST];
  // xa: states along the diagonals, four rows of four vectors, each followed by one of NO. gp: states across the
  // diagonals, each vector between one of NO and copies of the top value.
  int32_t *const xa = w.dp + 4, *const gp = w.dp + 136;
  const X NO = d32(SH ? -(1 << 30) : 1 << 26);
  X c[4][4], sc = zero(), sn = sc, id = _mm_setr_epi32(16, 20, 24, 28), *out = (X*)(w.Y + 1);
  alignas(16) uint8_t C[64], N[64], H[64], I[64], B[64], col[32];
  for (int i = 0; i < 192; i += 4) st(w.dp + i, NO);
  for (int j = 0; j < 4; j++) st(gp + 12 * j, d32(SH ? 0 : 1 << 27)), st(gp + 12 * j + 4, d32(SH ? 0 : 1 << 27));
  for (long n = 0;; n++) {
    const long c0 = w.c0[n];
    const uint8_t* const pb = rows + c0;
    if (n < ng) {
      const uint8_t* const pa = rows + 64 * w.nb + 4 * n;
      const uint16_t* const end = w.list + w.end[n];
      X m[4] = {}, sum[4] = {};
      // At most 63 anchors are summed in a byte before they go to the saturating sum.
      if (l != end) {
        const uint16_t* e = std::min(end, l + 63);
        couples(l, e, pa, pb, sum, m);
        for (l = e; __builtin_expect(l != end, 0); l = e) {
          X more[4] = {};
          for (int r = 0; r < 4; r++) st(C + 16 * r, sum[r]);
          couples(l, e = std::min(end, l + 63), pa, pb, more, m);
          for (int r = 0; r < 4; r++) sum[r] = _mm_adds_epu8(ld(C + 16 * r), more[r]);
        }
      }
      // The indices of the look-ups are stored before the DP and read after it.
      const uint8_t *tot = w.tot + 64 + c0, *less = pb + w.qo[n + 5], *more = pb + w.qo[n];
#pragma GCC unroll 4
      for (int r = 0; r < 4; r++) {
        const X b = _mm_add_epi8(_mm_sub_epi8(lu(tot + r), lu(less + r)), lu(more + r)), nn = _mm_avg_epu8(m[r], b);
        st(C + 16 * r, sum[r]);
        st(H + 16 * r, _mm_srli_epi16(sum[r], 1) & b8(127));
        st(N + 16 * r, m[r] & b8(127));
        st(B + 16 * r, nn);
        st(I + 16 * r, nn & b8(127));
        if (r % 3 == 0) st(col + 16 * (r / 3), b & b8(127));
      }
    }
    if (n) {
      const long d = w.sh[n - 1], e = std::min(d, 15l);
      auto got = [&](long k) S128_M { return lu(gp + (k & 3) * 12 + (k >> 2)); };
      const X hi = d32(-2 << K.PB), open = d32(K.open);
      const int32_t* from[4];
      X P[4], G[4], O[4], E[4];
#pragma GCC unroll 4
      for (int j = 0; j < 4; j++)
        from[j] = xa + (j + d & 3) * 8 + (j + d >> 2), P[j] = lu(from[j]), G[j] = got(e + j + 1),
        O[j] = add(j ? G[j - 1] : got(e), open), E[j] = add(c[3][j], open);
#pragma GCC unroll 4
      for (int r = 0; r < 4; r++, out += 4) {
        X t[4];
#pragma GCC unroll 4
        for (int j = 0; j < 4; j++) {
          const X o = r < 3 ? lu(from[j] + 32 * r + 32) : O[j], me = add(id, d32(j));
          out[j] = most<!SH>(P[j], o);
          P[j] = most<!SH>(P[j], o & hi | me);
          t[j] = add(P[j], c[r][j]) & hi | me;
        }
        id = add(id, d32(16));
        // Running maximum over the 16 diagonals: m includes the four of its own lane, below only those of lower lanes.
        X m = most<!SH>(most<!SH>(t[0], t[1]), most<!SH>(t[2], t[3]));
        m = most<!SH>(m, _mm_shuffle_epi32(m, 0x90));
        m = most<!SH>(m, _mm_shuffle_epi32(m, 0x40));
        X below = _mm_slli_si128(m, 4);
        if (SH) below |= _mm_srli_si128(NO, 12);
        G[0] = most<!SH>(most<!SH>(G[0], t[0]), below);
        G[1] = most<!SH>(most<!SH>(G[1], t[1]), G[0]);
        G[2] = most<!SH>(most<!SH>(G[2], t[2]), G[1]);
        G[3] = most<!SH>(G[3], m);
        if (r < 3) {
          for (int j = 0; j < 4; j++) st(xa + 32 * r + 32 + 8 * j, add(G[j], sub(E[j], c[r][j])));
          const X g = mix<0x89>(G[0], mix<0xff>(G[0], G[3]));
          G[0] = G[1];
          G[1] = G[2];
          G[2] = G[3];
          G[3] = g;
        }
      }
      const X top = _mm_shuffle_epi32(G[3], 0xff);
      if (n == ng) {
        if (FIRST) {
          K.c = _mm_cvtsi128_si32(add(sc, _mm_shuffle_epi32(sc, 0x4e)));
          K.a = _mm_cvtsi128_si32(add(sn, _mm_shuffle_epi32(sn, 0x4e)));
        }
        return _mm_cvtsi128_si32(top);
      }
      for (int j = 0; j < 4; j++) st(xa + 8 * j, add(P[j], c[3][j])), st(gp + 12 * j, G[j]), st(gp + 12 * j + 4, top);
    }
    // Gains of tile n, row by row, and their sums c along the diagonals.
    X e[4], rp[4], ev = zero(), od = ev;
    spread(w.e + 4 * n, e);
    spread(w.rowp + 4 * n, rp);
    const X lb0 = TB.ln(col), lb3 = s2::words_at<2, 2>(TB.ln.at, col + 28);  // columns 0 to 15 and 15 to 18
    uint8_t* const keep = (uint8_t*)(w.keep + n);
    v3::each<4>([&](auto k) S128_M {
      constexpr int r = k;
      const X h = ld(H + 16 * r), nn = ld(B + 16 * r), wc = w16(K.wc), wn = w16(K.wn),
              lb = r ? _mm_srli_si128(lb0, r) | _mm_slli_si128(lb3, 15 - r) : lb0,
              on = _mm_cmpeq_epi8(e[r], _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)),
              z = _mm_subs_epu8(_mm_adds_epu8(TB.ln(I + 16 * r), _mm_subs_epu8(TB.lc(H + 16 * r), TB.ln(N + 16 * r))),
                                lb) &
                  b8(127),
              u = _mm_min_epu8(_mm_subs_epu8(z, ld(F.start)), b8(15)), m = _mm_sub_epi8(ld(I + 16 * r), b8(1));
      X f = _mm_add_epi8(u, u);
      if (!FIRST) f = _mm_add_epi8(f, f);
      f = _mm_add_epi8(f, ld(F.base));
      for (int s = 0; s < Ramp::STEPS; s++) f = _mm_add_epi8(f, _mm_cmpgt_epi8(u, ld(F.from[s])) & ld(F.by[s]));
      f = _mm_min_epu8(f, ld(F.top));
      // The rounded products of xs2.h, from the high words of four and eight times the first factor.
      auto xc = [&](X v) S128_M { return _mm_avg_epu16(_mm_mulhi_epu16(v, wc), zero()); };
      auto yn = [&](X v) S128_M { return _mm_srai_epi16(_mm_add_epi16(_mm_mulhi_epi16(v, wn), w16(2)), 2); };
      const X x = _mm_packus_epi16(xc(_mm_unpacklo_epi8(b8(64), h)), xc(_mm_unpackhi_epi8(b8(64), h))),
              y = _mm_packus_epi16(yn(_mm_unpacklo_epi8(b8(192), m)), yn(_mm_unpackhi_epi8(b8(192), m)));
      X s = _mm_subs_epu8(_mm_adds_epu8(f, _mm_subs_epu8(x, y)), _mm_subs_epu8(y, x));
      if (FIRST)
        sc = add(sc, _mm_sad_epu8(ld(C + 16 * r) & on, zero())), sn = add(sn, _mm_sad_epu8(nn & on, zero())),
        st(keep + 16 * r, s);
      else {
        static const uint8_t mk[48] = {0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
                                       0,   0,   0,   0,   0,   255, 255, 255, 255, 255, 255,
                                       255, 255, 255, 255, 255, 255, 255, 255, 255, 255};
        const long d = w.mv[n];
        s = _mm_avg_epu8(s, s ^ (s ^ lu(keep + 16 * r + d)) & lu(mk + 16 + d));
      }
      s = _mm_subs_epu8(_mm_subs_epu8(_mm_adds_epu8(s, on & b8(K.stay)), rp[r]), lu(w.colp + 64 + c0 + r)) ^ b8(128);
      if (SH) s &= b8(255 << K.sh);
      ev = _mm_add_epi16(ev, _mm_srai_epi16(_mm_slli_epi16(s, 8), 8));
      od = _mm_add_epi16(od, _mm_srai_epi16(s, 8));
      c[r][0] = _mm_madd_epi16(ev, d32(one));
      c[r][1] = _mm_madd_epi16(od, d32(one));
      c[r][2] = _mm_madd_epi16(ev, d32(one << 16));
      c[r][3] = _mm_madd_epi16(od, d32(one << 16));
    });
  }
}
}  // namespace x1

using x1::lists;
using x1::rows_of;
using x1::sweep;
using x1::take;

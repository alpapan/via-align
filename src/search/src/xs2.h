// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xs2.h: the steps of xs.h on 256-bit vectors, giving the same bytes; all numbers are those of xs.h.
// The distance codes are laid out anew, so that the value of a difference (code in A less code in B, saturating) lies
// in four tables of sixteen bytes: differences 0 to 15 (A in the ring class of xs.h, or nothing to count), from 48 on
// (B in the ring) and from 79 on (both near). All other differences share one value.
// Anchors are addressed by their slots. A tile is four residues of A by 16 diagonals: its couples lie in two vectors,
// diagonals 0-3 8-11 and 4-7 12-15; all later steps keep one vector of even and one of odd diagonals.

constexpr int NONE = 127;  // code in a row of B for a point that must not be counted

// Builds the tables of this file from those of xs.h: ca, cb map a clamped squared distance (0 to 95) to the new codes,
// wk gives the value of a code difference, cl, cc, cf are ln, lc, tf. chain() puts a table into the form that chained
// 16-byte lookups read.
#if !S128_SSE2
inline void Par::init2() {
  using v3::chain;
  uint8_t a[96], b[96], k[32];
  // The old codes are moved together so that the differences fall into the ranges named at the head of the file.
  for (int t = 0; t < 96; t++) a[t] = ta[t] ? ta[t] - (ta[t] >= 92 ? 1 : 45) : 0, b[t] = tb[t] - (tb[t] < 32 ? 0 : 16);
  for (int i = 0; i < 32; i++) {
    const int j = i & 15;
    // wk[0]: differences 0 to 15; wk[1]: 48 to 59; wk[2], wk[3]: 79 to 110. All values are stored less 32.
    wk[0][i] = tk[j ? 45 + j : 0] - 32;
    wk[1][i] = j < 12 ? tk[33 + j] - 32 : 0;
    k[i] = tk[80 + i] - 32;
  }
  chain(ca, a, 6);
  chain(cb, b, 6);
  chain(wk + 2, k, 2);
  chain(cl, ln, 8);
  chain(cc, lc, 8);
  for (int q = 0; q < NS; q++) {
    const uint8_t* t = s[q].tf;
    int lo = 0, hi = 127;
    chain(cf[q], t, 8);
    // Where tf changes only within a window of 16 entries, from[q] is the start of the window and wf[q] holds it, so
    // that one lookup serves; else from[q] = -1 and the chained table cf[q] is read.
    while (lo < 112 && t[lo + 1] == t[0]) lo++;
    while (hi && t[hi - 1] == t[127]) hi--;
    from[q] = hi - lo < 16 ? lo : -1;
    for (int i = 0; i < 32; i++) wf[q][i] = t[lo + (i & 15)];
  }
}
#endif

namespace y {
V3_NAMES
#if !S128_SSE2

// Copies points lo to hi of P, in sixteens (so up to 15 more are written), to place `at` of x: x[0] takes the words of
// P.xy, x[1] those of P.zw, every 16-bit half times 8. t takes their indices in P.
static inline void take(const Pts& P, int lo, int hi, int at, int32_t (*x)[ST], uint16_t* t) {
  for (Y v = _mm256_add_epi16(_mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), w16(lo));
       lo <= hi; lo += 16, at += 16, v = _mm256_add_epi16(v, w16(16))) {
    for (int h = 0; h < 16; h += 8)
      su(x[0] + at + h, _mm256_slli_epi16(lu(P.xy + lo + h), 3)),
          su(x[1] + at + h, _mm256_slli_epi16(lu(P.zw + lo + h), 3));
    su(t + at, v);
  }
}

// Pads x behind its r points and turns n x 64 points into planes: for every 32 points six vectors, two each of x, y and
// z in 16 bits. A vector holds points 0-7 16-23 or 8-15 24-31, so that the pack in rows_of gives bytes in order.
static inline void planes(int32_t (*x)[ST], int r, int n, V (*pp)[6]) {
  const Y far = _mm256_add_epi16(d32(x[0][0]), w16(0x4000)),
          ix = _mm256_setr_epi32(0x05040100, 0x0d0c0908, 0x07060302, 0x0f0e0b0a, 0x05040100, 0x0d0c0908, 0x07060302,
                                 0x0f0e0b0a);
  Y* p = (Y*)pp;
  // 64 padding points: x and y are those of the first point plus 0x4000.
  for (int u = 0; u < 64; u += 8)
    su(x[0] + r + u, far),
        su(x[1] + r + u,
           _mm256_setr_epi32(0x20000 + (u & 8) * 0x40004, 0x60004 + (u & 8) * 0x40004, 0xa0008 + (u & 8) * 0x40004,
                             0xe000c + (u & 8) * 0x40004, 0x120010 + (u & 8) * 0x40004, 0x160014 + (u & 8) * 0x40004,
                             0x1a0018 + (u & 8) * 0x40004, 0x1e001c + (u & 8) * 0x40004));
  for (int c = 0; c < 2 * n; c++, p += 6)
    for (int h = 0; h < 2; h++) {
      const int32_t *a = x[0] + 32 * c + 8 * h, *b = x[1] + 32 * c + 8 * h;
      const Y u = look(two(a, a + 16), ix), v = look(two(a + 4, a + 20), ix);
      p[h] = _mm256_unpacklo_epi64(u, v);
      p[2 + h] = _mm256_unpackhi_epi64(u, v);
      p[4 + h] = _mm256_unpacklo_epi64(look(two(b, b + 16), ix), look(two(b + 4, b + 20), ix));
    }
}

// Rows of codes for the anchors from `from` to `to` - 1: from the anchor's own point (w.pi[k] in A, w.pj[k] in B) to n
// x 32 points of the same chain. A squared distance is summed in 16 bits, saturating, packed to a byte, clamped to 95
// and mapped through ca or cb. For A, w.gm also notes which groups of four points are empty.
template <bool ISA> static inline void rows_of(Work& w, const Par& P, int from, int to, int n) {
  const uint8_t(*t)[32] = ISA ? P.ca : P.cb;
  const Y t0 = ld(t[0]), t1 = ld(t[1]), t2 = ld(t[2]), t3 = ld(t[3]), t4 = ld(t[4]), t5 = ld(t[5]),
          c16 = b8(16), *const p0 = (const Y*)(ISA ? w.pa : w.pb), *const pe = p0 + 6 * n;
  const int16_t *xy = (const int16_t*)(ISA ? w.xa : w.xb)[0], *zw = (const int16_t*)(ISA ? w.xa : w.xb)[1];
  const long stride = w.stride, gs = w.gs, qs = 64 * w.nb;
// NEON: one table lookup over all 96 bytes takes the place of the six chained ones.
#ifdef S128_MAC
  const s128_table<6> tab(t);
#endif
  for (long k = from; k < to; k++) {
    const long i = ISA ? w.pi[k] : w.pj[k];
    const Y x = bw(xy + 2 * i), y = bw(xy + 2 * i + 1), z = bw(zw + 2 * i);
    uint8_t *const row = w.rows + (ISA ? k * stride + qs : 8 * (long)w.po[k]), *o = row, *g = (uint8_t*)w.gm + k;
    for (const Y* p = p0; p != pe; p += 6, o += 32, g += gs) {
      auto d = [&](int h) __attribute__((always_inline)) {
        const Y a = _mm256_sub_epi16(x, p[h]), b = _mm256_sub_epi16(y, p[2 + h]), e = _mm256_sub_epi16(z, p[4 + h]);
        return _mm256_adds_epi16(_mm256_add_epi16(_mm256_mulhrs_epi16(a, a), _mm256_mulhrs_epi16(b, b)),
                                 _mm256_mulhrs_epi16(e, e));
      };
#ifdef S128_MAC
      const Y r = tab(_mm256_min_epu8(both(_mm256_packs_epi16(d(0), d(1)), b8(127)), b8(95)));
#else
      const Y i0 = _mm256_min_epu8(both(_mm256_packs_epi16(d(0), d(1)), b8(127)), b8(95)),
              i1 = _mm256_sub_epi8(i0, c16), i2 = _mm256_sub_epi8(i1, c16), i3 = _mm256_sub_epi8(i2, c16),
              i4 = _mm256_sub_epi8(i3, c16),
              r = other(other(other(look(t0, i0), look(t1, i1)), other(look(t2, i2), look(t3, i3))),
                        other(look(t4, i4), look(t5, _mm256_sub_epi8(i4, c16))));
#endif
      st(o, r);
      if (ISA) *g = signs(_mm256_cmpeq_epi32(r, zero()));  // a bit per group of 4 points: set if all 4 codes are 0
    }
    if (ISA) {
      // The five groups round the anchor's own point are marked as empty too.
      const int g0 = (i >> 2) - 2, m = 31 << (g0 & 7);
      g = (uint8_t*)w.gm + k + (g0 >> 3) * gs;
      g[0] |= m;
      g[gs] |= m >> 8;
    } else {
      // An odd n is filled up to whole 64 bytes with NONE. Points less than ten apart in the chain do not count: the 19
      // codes round the anchor's own point become NONE (two overlapping stores of 16 bytes, held within the row).
      if (n & 1) st(o, b8(NONE));
      o = row + std::min(std::max(i - 9, 0l), qs - 19);
      _mm_storeu_si128((__m128i*)o, _mm_set1_epi8(NONE));
      _mm_storeu_si128((__m128i*)(o + 3), _mm_set1_epi8(NONE));
    }
  }
}

// For every group of four residues of A, the list of the entries of w.act whose slot has a code in that group, filled
// with zeros to a multiple of SEV; w.end[g] is where the list of group g ends in w.list. est: an estimate of the
// couples to come. Returns the total length, or -1 if w.list has no room.
static inline int lists(Work& w, int n, int slots, int& est) {
  const int ng = w.ng, mw = (slots + 31) >> 5;
  const long gs = w.gs;
  uint32_t* M = (uint32_t*)w.ga;
  int q = 0;
  est = 0;
  // The bits of w.gm (a byte per slot, a bit per group, set = empty) are inverted and transposed into M: for every
  // group a bit per slot. Slot 0 and the slots behind the last are set empty first.
  for (int c = 0; 8 * c < ng; c++) {
    uint8_t* g = (uint8_t*)w.gm + c * gs;
    su(g + slots, b8(-1));
    *g = 255;
    for (int k = 0; k < mw; k++) {
      Y x = other(ld(g + 32 * k), b8(-1));
#pragma GCC unroll 8
      for (int b = 7; b >= 0; b--) M[(8 * c + b) * mw + k] = _mm256_movemask_epi8(x), x = _mm256_add_epi8(x, x);
    }
  }
  const int m8 = (slots + 7) >> 3;
  for (int g = 0; g < ng; g++) {
    const uint8_t* b = (const uint8_t*)(M + g * mw);
    uint16_t *const l0 = w.list + q, *l = l0;
    for (int k = 0; k < m8; k++)
      words(l, _mm_load_si128((const __m128i*)(w.act + 8 * k)), b[k]), l += __builtin_popcount(b[k]);
    _mm_storeu_si128((__m128i*)l, _mm_setzero_si128());
    const int m = l - l0;
    est += m * __builtin_popcount(w.was[g >> 3] >> 4 * (g & 7) & 15);
    q += SEV * ((m + 6) * 9363 >> 16);  // m rounded up to a multiple of SEV (* 9363 >> 16: / 7)
    w.end[g] = q;
    if (q + n + 64 > w.lroom) return -1;
  }
  return q;
}
#endif

// Running counts over N vectors of 32 columns of B, from vector c on. Step k adds, per column, how many of the rows
// named in w.g4[k] (16-bit fields, in units of 8 bytes; E > 2: all four, else fields 0 and 2) have a code under 32,
// that is near. The sums after each step lie below w.xa, 64 * w.nb bytes apart, going down; totals go to w.tot + 64.
template <int N, int E> static inline void sums(Work& w, int c, int n) {
  const uint8_t* p = w.rows + 32 * c;
  const long qs = 64 * w.nb;
  uint8_t* q = (uint8_t*)w.xa - qs + 32 * c;
  Y s[N];
  const Y near = b8(32);
  for (int u = 0; u < N; u++) st(q + 32 * u, s[u] = zero());
  for (int k = 0; k < n; k++) {
    const uint64_t x = w.g4[k];
    q -= qs;
    const uint8_t *a = p + 8 * (x & 0xffff), *b = p + 8 * (x >> 32 & 0xffff), *d = p + 8 * (x >> 16 & 0xffff),
                  *e = p + 8 * (x >> 48);
#pragma GCC unroll 8
    for (int u = 0; u < N; u++) {
      auto f = [&](const uint8_t* r) { return _mm256_cmpgt_epi8(near, ld(r + 32 * u)); };
      Y t = _mm256_add_epi8(f(a), f(b));
      if (E > 2) t = _mm256_add_epi8(t, _mm256_add_epi8(f(d), f(e)));
      st(q + 32 * u, s[u] = _mm256_sub_epi8(s[u], t));
    }
  }
  for (int u = 0; u < N; u++) st(w.tot + 64 + 32 * (c + u), s[u]);
}

// The same over all 2 * w.nb column vectors, six at a time; the last call takes the 2, 4, 6 or 8 that are left.
template <int E> static inline void sums(Work& w, int n) {
  int c = 0;
  const int nb = 2 * w.nb;
  for (; nb - c > 8; c += 6) y::sums<6, E>(w, c, n);
  if (nb - c == 8) y::sums<8, E>(w, c, n);
  else if (nb - c == 6) y::sums<6, E>(w, c, n);
  else if (nb - c == 4) y::sums<4, E>(w, c, n);
  else y::sums<2, E>(w, c, n);
}

// Numbers of one sweep. PB: a DP value holds its score above bit PB; sh: low bits of a gain that are dropped; open:
// added where a path changes its diagonal; stay: bonus of a cell on the present path; wc, wn: fixed-point weights of
// the linear terms of a gain. c, a: results, the sums along the present path (first sweep only).
struct Kit {
  int PB, sh, open, stay, wc, wn, c, a;
};
#if S128_SSE2
#include "xs_sse2.h"
#else

// Couples, gains and dynamic programming in one loop over the tiles, as in xs.h. Pass n sums the couples of tile n,
// runs the DP over the gains of tile n - 1 and then makes the gains of tile n. FIRST: the first sweep, which keeps its
// gains in w.keep and sums K.c, K.a; the second averages its gains with those. SH: K.sh is not 0. Returns the DP value
// at the end of the best path.
template <int FIRST, int SH> static int sweep(Work& w, const Par& P, Kit& K) {
  const uint16_t* l = w.list;
  const uint8_t* const rows = w.rows;
  const int ng = w.ng, sp = !FIRST, one = 2 << K.PB >> K.sh;  // one: a unit of gain on the scale of DP values
  // xa: states along the diagonals, 32 words a row, even diagonals first and odd ones 16 words on. gp: states across
  // the diagonals, even ones at 0 and odd ones at 24, each followed by eight copies of the top value.
  int32_t *const xa = w.dp + 8, *const gp = w.dp + 144;
  const Y NO = d32(-(1 << 30)), ev = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
  Y s0 = zero(), s1 = s0, sc = s0, sn = s0, id = add(ev, d32(16));
  Y* out = (Y*)(w.Y + 1);  // two vectors for every row of A, left in w.Y
  for (int i = 0; i < 192; i += 8) st(w.dp + i, NO);
  st(gp, s0);
  st(gp + 8, s0);
  st(gp + 24, s0);
  st(gp + 32, s0);
  for (long n = 0;; n++) {
    Y Ca = zero(), Cb = Ca, Na = Ca, Nb = Ca;
    const uint8_t* pb = rows + w.c0[n];
    // Couples of tile n. In a vector each 32-bit lane is a diagonal and each of its bytes one of the four residues of
    // A; sk picks from 16 codes of B the four that a diagonal meets.
    if (n < ng) {
      const uint8_t* pa = rows + 64 * w.nb + 4 * n;
      const Y k0 = ld(P.wk[0]), k1 = ld(P.wk[1]), k2 = ld(P.wk[2]), k3 = ld(P.wk[3]),
              sk = _mm256_setr_epi32(0x03020100, 0x04030201, 0x05040302, 0x06050403, 0x0b0a0908, 0x0c0b0a09, 0x0d0c0b0a,
                                     0x0e0d0c0b);
// NEON form of the same loop: the three ranges of the table lie apart, and any other difference gives its last byte.
#ifdef S128_MAC
      const uint8x16_t last = vdupq_laneq_u8(NE_u8(k2.hi), 15);
      const uint8x16x2_t k4 = ne_t2(_mm256_sub_epi8(k2, s128_mki(NE_I(last), NE_I(last))));
      for (const uint16_t* end = w.list + w.end[n]; l != end; l += SEV) {
        uint8x16_t t[4];
        t[0] = t[1] = t[2] = t[3] = (last + 32) * (uint8_t)SEV;
#pragma GCC unroll 7
        for (int u = 0; u < SEV; u++) {
          const size_t i = l[u];
          const uint8x16_t a = NE_u8(bd(pa + 8 * i).lo);
          for (int j = 0; j < 4; j++) {
            const uint8x16_t x =
                vqsubq_u8(a, vqtbl1q_u8(NE_u8(bq(pb + 8 * i + 4 * (j >> 1)).lo), NE_u8(j & 1 ? sk.hi : sk.lo)));
            t[j] += vqtbx2q_u8(vqtbx1q_u8(vqtbl1q_u8(NE_u8(k0.lo), x), NE_u8(k1.lo), x - 48), k4, x - 79);
          }
        }
        const Y ta = s128_mki(NE_I(t[0]), NE_I(t[1])), tb = s128_mki(NE_I(t[2]), NE_I(t[3]));
#else
      // Seven anchors at a time are summed in bytes. The start value SEV * 32 makes up for the 32 taken off every table
      // byte; after seven the low five bits add to C and the top three bits to N.
      for (const uint16_t* end = w.list + w.end[n]; l != end; l += SEV) {
        Y ta = b8(SEV * 32), tb = ta;
        auto cell = [&](Y & t, Y a, const uint8_t* b) __attribute__((always_inline)) {
          const Y x = _mm256_subs_epu8(a, look(bq(b), sk)), u = _mm256_min_epu8(_mm256_sub_epi8(x, b8(79)), b8(31));
          t = _mm256_add_epi8(_mm256_add_epi8(t, other(look(k2, u), look(k3, _mm256_sub_epi8(u, b8(16))))),
                              _mm256_add_epi8(look(k0, _mm256_add_epi8(x, b8(112))),
                                              look(k1, _mm256_min_epu8(_mm256_sub_epi8(x, b8(48)), b8(15)))));
        };
#pragma GCC unroll 7
        for (int u = 0; u < SEV; u++) {
          const size_t i = l[u];
          const Y a = bd(pa + 8 * i);
          cell(ta, a, pb + 8 * i);
          cell(tb, a, pb + 8 * i + 4);
        }
#endif
        Ca = _mm256_adds_epu8(Ca, both(ta, b8(31)));
        Cb = _mm256_adds_epu8(Cb, both(tb, b8(31)));
        Na = _mm256_add_epi8(Na, both(_mm256_srli_epi16(ta, 5), b8(7)));
        Nb = _mm256_add_epi8(Nb, both(_mm256_srli_epi16(tb, 5), b8(7)));
      }
    }
    // DP over tile n - 1, whose gains lie in s0 (even diagonals) and s1 (odd). w.sh[n - 1] says by how many diagonals
    // the band has moved. A value holds the score above bit PB and a cell number (id) in the bits below.
    if (n) {
      const long d = w.sh[n - 1], e = std::min(d, 15l);
      const int32_t *xe = xa + (d & 1) * 16 + (d >> 1), *xo = xa + (~d & 1) * 16 + (d + 1 >> 1);
      auto got = [&](long k) __attribute__((always_inline)) { return lu(gp + (k & 1) * 24 + (k >> 1)); };
      const Y hi = d32(-2 << K.PB), open = d32(K.open), lo = d32(one), up = d32(one << 16);
      Y c[4][2], X0 = lu(xe), X1 = lu(xo), G0 = got(e + 1), G1 = got(e + 2);
      const Y O0 = add(got(e), open), O1 = add(G0, open);
      // c[r][h]: the signed gains of rows 0 to r of each diagonal, summed and scaled by `one`.
      for (int h = 0; h < 2; h++) {
        Y s = h ? s1 : s0;
        if (SH) s = both(s, b8(255 << K.sh));
        const Y p = _mm256_maddubs_epi16(b8(1), s), q = _mm256_maddubs_epi16(w16(1), s);
        c[0][h] = dot(q, lo);
        c[1][h] = dot(p, lo);
        c[2][h] = add(c[1][h], dot(q, up));
        c[3][h] = dot(p, either(lo, up));
      }
      const Y e0 = add(c[3][0], open), e1 = add(c[3][1], open);
#pragma GCC unroll 4
      for (int r = 0; r < 4; r++, out += 2) {
        const Y o0 = r < 3 ? lu(xe + 32 * r + 32) : O0, o1 = r < 3 ? lu(xo + 32 * r + 32) : O1, ie = id,
                io = add(id, d32(1));
        out[0] = most(X0, o0);
        out[1] = most(X1, o1);
        X0 = most(X0, either(both(o0, hi), ie));
        X1 = most(X1, either(both(o1, hi), io));
        const Y x0 = either(both(add(X0, c[r][0]), hi), ie);
        Y m = most(x0, either(both(add(X1, c[r][1]), hi), io));
        id = add(id, d32(16));
        // Running maximum over the diagonals of the vector, from the lowest up.
        m = most(m, _mm256_shuffle_epi32(m, 0x90));
        m = most(m, _mm256_shuffle_epi32(m, 0x40));
        const Y y = _mm256_permute2x128_si256(m, NO, 0x02);
        m = most(m, _mm256_shuffle_epi32(y, 0xff));
        G0 = most(most(G0, x0), _mm256_alignr_epi8(m, y, 12));
        G1 = most(G1, m);
        if (r < 3) {
          st(xa + 32 * r + 32, add(G0, sub(e0, c[r][0])));
          st(xa + 32 * r + 48, add(G1, sub(e1, c[r][1])));
          const Y g = _mm256_blend_epi32(_mm256_alignr_epi8(_mm256_permute2x128_si256(G0, G0, 0x81), G0, 4), G1, 0x80);
          G0 = G1;
          G1 = g;
        }
      }
      // Behind the last tile: the sums of C and of the counts along the present path, and the top value as the result.
      if (n == ng) {
        if (FIRST) {
          const Y x = add(sc, _mm256_slli_epi64(sn, 32));
          const __m128i z = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)),
                        t = _mm_add_epi32(z, _mm_shuffle_epi32(z, 0x4e));
          K.c = _mm_cvtsi128_si32(t);
          K.a = _mm_extract_epi32(t, 1);
        }
        return _mm256_extract_epi32(G1, 7);
      }
      const Y top = _mm256_permutevar8x32_epi32(G1, d32(7));
      st(xa, add(X0, c[3][0]));
      st(xa + 16, add(X1, c[3][1]));
      st(gp, G0);
      st(gp + 8, top);
      st(gp + 24, G1);
      st(gp + 32, top);
    }
    // part: from the two vectors of a tile, the even (k false) or the odd diagonals in rising order.
    auto part = [](Y a, Y b, auto k) __attribute__((always_inline)) {
      return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), k() ? 0xdd : 0x88));
    };
    auto cols = [](const uint8_t* p) __attribute__((always_inline)) { return two(p, p + 8); };
    // b: for the columns of the tile, the total count of near anchors less one running count of sums() plus another. e:
    // per row, the diagonal of the present path. ha, hb: C halved.
    const Y b = _mm256_add_epi8(_mm256_sub_epi8(cols(w.tot + 64 + w.c0[n]), cols(pb + w.qo[n + 5])),
                                cols(pb + w.qo[n])),
            cp = cols(w.colp + 64 + w.c0[n]), e = bd(w.e + 4 * n), ha = both(_mm256_srli_epi16(Ca, 1), b8(127)),
            hb = both(_mm256_srli_epi16(Cb, 1), b8(127));
    Y* keep = (Y*)(w.keep + n);
    // Gains of tile n. wide: the indices may reach 64 or more, so the tables are read with eight chained lookups and
    // indices masked to 127, else with four.
    auto gains = [&](auto wide) __attribute__((always_inline)) {
      constexpr int T = wide() ? 8 : 4;
      auto in = [&](Y x) __attribute__((always_inline)) { return wide() ? both(x, b8(127)) : x; };
      const Y lb = chained<T>(P.cl, in(b));
      auto half = [&](auto k) __attribute__((always_inline)) {
        const Y sk = _mm256_setr_epi32(0x03020100 + k() * 0x1010101, 0x05040302 + k() * 0x1010101,
                                       0x07060504 + k() * 0x1010101, 0x09080706 + k() * 0x1010101,
                                       0x03020100 + k() * 0x1010101, 0x05040302 + k() * 0x1010101,
                                       0x07060504 + k() * 0x1010101, 0x09080706 + k() * 0x1010101),
                // on: bytes of the cells on the present path. z: index made of table values of the counts and of C,
                // which tf maps to the gain f. x, y: fixed-point products of h with wc and of ni - 1 with wn; the gain
                // is f + x - y, saturating.
                N = part(Na, Nb, k), h = part(ha, hb, k), nn = _mm256_avg_epu8(N, look(b, sk)), ni = in(nn),
                on = _mm256_cmpeq_epi8(e, _mm256_mullo_epi32(add(ev, d32(k())), d32(0x1010101))),
                z = both(
                    _mm256_subs_epu8(_mm256_adds_epu8(chained<T>(P.cl, ni),
                                                      _mm256_subs_epu8(chained<T>(P.cc, h), chained<T>(P.cl, in(N)))),
                                     look(lb, sk)),
                    b8(127)),
                f = __builtin_expect(P.from[sp] >= 0, 1)
                        ? look(ld(P.wf[sp]), _mm256_min_epu8(_mm256_subs_epu8(z, b8(P.from[sp])), b8(15)))
                        : chained<8>(P.cf[sp], z),
                wc = w16(K.wc), wn = w16(K.wn), m = _mm256_sub_epi8(ni, b8(1)),
                x = _mm256_packus_epi16(_mm256_mulhrs_epi16(_mm256_srli_epi16(_mm256_unpacklo_epi8(b8(64), h), 2), wc),
                                        _mm256_mulhrs_epi16(_mm256_srli_epi16(_mm256_unpackhi_epi8(b8(64), h), 2), wc)),
                y = _mm256_packus_epi16(
                    _mm256_mulhrs_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(b8(192), m), 3), wn),
                    _mm256_mulhrs_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(b8(192), m), 3), wn));
        Y s = _mm256_subs_epu8(_mm256_adds_epu8(f, _mm256_subs_epu8(x, y)), _mm256_subs_epu8(y, x));
        if (FIRST)
          sc = add(sc, _mm256_sad_epu8(both(part(Ca, Cb, k), on), zero())),
          sn = add(sn, _mm256_sad_epu8(both(nn, on), zero())), keep[k()] = s;
        else {
          // Second sweep: the mean of the gain and that of the first sweep, read w.mv[n] diagonals on; where the first
          // sweep has no cell the gain stands alone.
          static const int32_t mk[24] = {0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1};
          const long d = w.mv[n] + k();
          s = _mm256_avg_epu8(s, pick(s, lu((const int32_t*)keep + (d & 1) * 8 + (d >> 1)), lu(mk + 8 + (d >> 1))));
        }
        // Plus the bonus on the present path, less w.rowp of the row and w.colp of the column; XOR 128 makes the byte
        // signed.
        return other(_mm256_subs_epu8(_mm256_subs_epu8(_mm256_adds_epu8(s, both(on, b8(K.stay))), bd(w.rowp + 4 * n)),
                                      look(cp, sk)),
                     b8(128));
      };
      s0 = half(std::false_type());
      s1 = half(std::true_type());
    };
    // The narrow tables serve if no count, halved sum or column count has bit 6 or 7 set.
    if (__builtin_expect(_mm256_testz_si256(either(either(either(Na, Nb), either(ha, hb)), b), b8(0xc0)), 1))
      gains(std::false_type());
    else gains(std::true_type());
  }
}
#endif

// Writes an alignment into the tables of Work. Blocks are given last first, in the compact numbering of run(): map[row]
// = column, and for each group of four rows L = the block at or left of it (diagonal << 16 | its end in A) and R = the
// block at or right of it (diagonal << 16 | its start in A).
struct Lay {
  Work& w;
  int l, r;  // L is filled from group l on, R from r on; r < 0: no block yet
  Y next;  // entry of R for the groups below r: the block laid last

  // Fills p[lo, hi) with v from the top down, eight entries a store. It may also write up to eight entries below lo: a
  // later call on the lower range sets these, and the array needs that much room in front.
  static inline void down(int32_t* p, int lo, int hi, Y v) {
    do hi -= 8, su(p + hi, v);
    while (hi > lo);
  }

  inline void block(int a, int b, int n) {
    const Y io = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    Y v = _mm256_add_epi16(io, w16(b));
    int i = a, k = n;
    for (; k > 16; k -= 16, i += 16, v = _mm256_add_epi16(v, w16(16))) su(w.map + i, v);
    // The last, partial vector: only its first k words are replaced.
    su(w.map + i, pick(lu(w.map + i), v, _mm256_cmpgt_epi16(w16(k), io)));
    const unsigned d = (unsigned)(b - a) << 16;
    const int gl = (a + 2) >> 2, gr = (a + n + 1) >> 2;
    down(w.L, gl, l, d32(d | (a + n)));
    l = gl;
    const Y me = d32(d | a);
    if (r < 0) next = me, r = w.ng;
    down(w.R, gr, r, next);
    r = gr;
    next = me;
  }

  // After the last call of block(): the groups before the first block get that block in both tables.
  inline void end() {
    down(w.L, 0, l, next);
    down(w.R, 0, r, next);
  }
};

// Refines the line blk[0, nblk) of chains A and B (points in fixed point, lengths LA and LB) in up to NS rounds. The
// residues round the blocks are copied into compact arrays; in each round every K-th aligned row is an anchor, the
// cells of a band of 16 columns round the present line are scored against the anchors and a DP (sweep) lays the new
// blocks. Returns the number of blocks written to out, numbered as in the chains; 0: the line stays as it came.
static inline int run(Work& w, const Par& P, const Pts& A, int LA, const Pts& B, int LB, const Blk* blk, int nblk,
                      Blk* out) {
  int ra = 0, rb = 0, m = 0, nc = nblk, PB = 4, sh = 0;
  Blk* cur = w.cur[0];
  uint8_t* const colp = w.colp + 64;  // 64 bytes in front may be read: columns under 0
  const Y none = d32(-1), io = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  {
    // span bounds the rows of the compact copy. A cell of the DP is named by row * 16 + place in the band, in PB bits;
    // for long copies scores are shifted right by sh, so that the sum of a path fits in the bits above.
    int span = 2 * P.ext + 8 + blk[0].n;
    for (int u = 1; u < nblk; u++) span += blk[u].n + std::min(blk[u].a - blk[u - 1].a - blk[u - 1].n, 2 * P.gap + 1);
    if (span > MAXR || nblk > NG) return NO_ROOM("xs.h");
    PB = 36 - _lzcnt_u32(span);
    if (PB > 12)
      for (sh = PB - 13; 4 * U * span >> sh >> (30 - PB);) sh++;
  }
  // The compact copy: P.ext residues beyond both ends; of a gap longer than twice ga (in B: gb) plus one only that many
  // residues on either side stay, with one spare entry between them. cut[0], cut[1]: these entries in A and B, nu:
  // their number. ta, tb hold the place in the chain of each entry; cur = the blocks in compact numbers; m = aligned
  // pairs.
  int cut[2][64], nu[2] = {0, 0};
  {
    int lo = std::max(0, blk[0].a - P.ext), lob = std::max(0, blk[0].b - P.ext);
    const int ga = P.gap, gb = P.gap + 8;
    for (int u = 0; u < nblk; u++) {
      const Blk b = blk[u];
      const int ae = b.a + b.n, be = b.b + b.n;
      const bool last = u + 1 == nblk;
      if (ra + ae - lo + 2 * ga + P.ext + 8 > MAXR || rb + be - lob + 2 * gb + P.ext + 24 > MAXR)
        return NO_ROOM("xs.h");
      cur[u] = Blk{(uint16_t)(ra + b.a - lo), (uint16_t)(rb + b.b - lob), b.n};
      m += b.n;
      if (last || blk[u + 1].a - ae > 2 * ga + 1) {
        const int hi = last ? std::min(LA, ae + P.ext) : ae + ga;
        take(A, lo, hi, ra, w.xa, w.ta);
        ra += hi - lo;
        if (!last) cut[0][nu[0]++ & 63] = ra++, lo = blk[u + 1].a - ga;
      }
      if (last || blk[u + 1].b - be > 2 * gb + 1) {
        const int hi = last ? std::min(LB, be + P.ext) : be + gb;
        take(B, lob, hi, rb, w.xb, w.tb);
        rb += hi - lob;
        if (!last) cut[1][nu[1]++ & 63] = rb++, lob = blk[u + 1].b - gb;
      }
    }
  }
  if (m < 8) return 0;
  if ((nu[0] | nu[1]) > 63) return NO_ROOM("xs.h");
  // ng: groups of four rows; na, nb: vectors of 64 entries of A and B; stride: bytes of the codes of one anchor (B part
  // of qs bytes, then the A part); s8: the same in units of 8 bytes, so that offsets fit 16 bits; gs: stride of gm, ga.
  const int ng = w.ng = (ra + 3) >> 2, na = w.na = (ra + 63) >> 6, nb = w.nb = (rb + 63) >> 6,
            stride = w.stride = 64 * (na + nb), s8 = stride >> 3, qs = 64 * nb, R32 = (ra + 31) & ~31,
            gs = w.gs = R32 + 32;
  const int room = std::min<int>(ROOM / stride, 65535 / s8) - 1;  // anchor slots that fit in ROOM and in 16-bit offsets
  {
    // The other arrays are carved from w.low, from its upper part downward.
    V* p = w.low + LOW / 64 - (std::min(ng, room) + 2) * nb - 1;
    auto cut = [&](int n) { return p -= n; };
    w.pa = (V(*)[6])cut(6 * na);
    w.pb = (V(*)[6])cut(6 * nb);
    w.gm = (uint16_t*)cut((na + 1) * gs / 32 + 1) + gs / 2;
    w.ga = (uint16_t*)cut(na * gs / 32 + 1);
    w.lroom = std::min<int>(LROOM, ng * (m + 2 * P.ext + 8) + 2 * gs);
    w.list = (uint16_t*)cut(w.lroom / 32 + 1);
  }
  int K = 1;
  // Every K-th row that is aligned is an anchor. K doubles until there are at most P.big anchors and one and a half
  // times their number fits in the slots.
  while (m > K * P.big || 3 * m > 2 * K * (room - 16)) K *= 2;
  if (K > 16) return NO_ROOM("xs.h");
  const Y par = _mm256_cmpeq_epi16(both(io, w16(K - 1)), zero());  // lanes whose row is a multiple of K
  // A byte per row (rowp) and column (colp) for the sweep: 0 by default, P.lout * U on up to 64 rows before the first
  // and behind the last block, 255 at the cuts and outside the copy.
  {
    const Y lo = b8(lrintf(P.lout * U));
    const int f = cur[0].a, e = cur[nc - 1].a + cur[nc - 1].n;
    auto fill = [](uint8_t* p, Y x) {
      su(p, x);
      su(p + 32, x);
    };
    for (int c = 0; c < 2 * na; c++) st(w.rowp + 32 * c, zero());
    for (int c = 0; c < 2 * nb; c++) st(colp + 32 * c, zero());
    memset(w.rowp, lrintf(P.lout * U), std::min(f, 64));
    fill(w.rowp + e, lo);
    fill(w.rowp + ra, none);
    fill(w.colp, none);
    fill(colp + rb, none);
    for (int k = 0; k < nu[0]; k++) w.rowp[cut[0][k]] = 255;
    for (int k = 0; k < nu[1]; k++) colp[cut[1][k]] = 255;
  }
#if S128_SSE2
  x1::planes(w, ra, rb);
#else
  planes(w.xa, ra, na, w.pa);
  planes(w.xb, rb, nb, w.pb);
#endif
  uint8_t* const rows = w.rows;
  int slots = 1;
  uint16_t* const was = (uint16_t*)w.was;
  // Slot 0 is the empty anchor: NONE in its B part, 0 in its A part.
  for (int c = 0; c < 2 * (na + nb); c++) st(rows + 32 * c, c < 2 * nb ? b8(NONE) : zero());
  // By row: map = aligned column (-1: none), made = the column for which its B codes were made, slot = its anchor slot
  // (0: none), act = row * s8; was: a bit per row, 16 rows a word, the anchors of the round before.
  {
    Y v = _mm256_mullo_epi16(io, w16(s8));
    for (int i = 0; i < gs; i += 16, v = _mm256_add_epi16(v, w16(16 * s8)))
      st(w.map + i, none), st(w.made + i, none), st(w.slot + i, zero()), st(w.act + i, v), was[i >> 4] = 0;
  }
  {
    Lay y{w, ng, -1, zero()};
    for (int u = nc - 1; u >= 0; u--) y.block(cur[u].a, cur[u].b, cur[u].n);
    y.end();
  }
  float L = P.l0, per = 0;  // estimates that scale the gains; set anew after round 0
  for (int sp = 0; sp < NS; sp++) {
    const Step& S = P.s[sp];
    // Places the band: c0[g] = first of the 16 columns of group g, from the diagonals dl, dr of the blocks left and
    // right of it (their mean if they differ by P.lim or less). After round 0 a band that would move by P.stick or less
    // stays.
    {
      Y mid = _mm256_setr_epi32(3, 11, 19, 27, 35, 43, 51, 59), last = d32(-16), before = zero();
      const Y lo16 = d32(0xffff);
      for (int g = 0; g < ng; g += 8, mid = add(mid, d32(64))) {
        const Y l = ld(w.L + g), r = ld(w.R + g), old = ld(w.c0 + g);
        const Y dl = _mm256_srai_epi32(l, 16), dr = _mm256_srai_epi32(r, 16), t = add(both(l, lo16), both(r, lo16)),
                sum = add(dl, dr), p = add(mid, add(dl, dl)), q = add(mid, add(dr, dr));
        Y y = pick(least(p, most(add(t, sum), q)), pick(q, p, over(t, mid)), over(dr, dl));
        y = _mm256_srai_epi32(sub(pick(add(mid, sum), y, over(_mm256_abs_epi32(sub(dl, dr)), d32(P.lim))), d32(18)), 1);
        if (sp) y = pick(old, y, over(_mm256_abs_epi32(sub(y, old)), d32(P.stick)));
        // Held at rb or less, and by a running maximum over lanes and vectors never falling from group to group.
        y = least(most(y, last), d32(rb));
        y = most(y, _mm256_shuffle_epi32(y, 0x90));
        y = most(y, _mm256_shuffle_epi32(y, 0x40));
        y = most(y, _mm256_shuffle_epi32(_mm256_permute2x128_si256(y, last, 0x02), 0xff));
        if (!g) before = sub(_mm256_permutevar8x32_epi32(y, zero()), d32(4));
        st(w.c0 + g, y);
        // sh: how far the band steps off the diagonal from the group before (at most 16); mv: its move since the round
        // before, held within -16 and 16.
        st(w.sh + g,
           least(sub(sub(y, _mm256_alignr_epi8(y, _mm256_permute2x128_si256(before, y, 0x21), 12)), d32(4)), d32(16)));
        st(w.mv + g, sub(_mm256_min_epu32(add(sub(y, old), d32(16)), d32(32)), d32(16)));
        before = y;
        last = _mm256_permutevar8x32_epi32(y, d32(7));
      }
    }
    int n1 = 0, n2 = 0, n = 0, n4 = 0;  // new slots, B rows to remake, anchors, groups with anchors
    uint32_t any = 0;  // nonzero: an anchor came, went or changed its column
    uint8_t has[NG / 8 + 8];  // a bit per group of four rows: it holds an anchor
    // The anchors of this round, 16 rows at a time. on: rows that are anchors; nw: those without a slot yet; ch: those
    // whose column is not the one their B codes were made for. pi lists the rows of new slots, pj and po the columns
    // and offsets of the B codes to make, g4 the four offsets (0: no anchor) of each group that holds an anchor.
    {
      const Y by4 = _mm256_setr_epi32(0x01000100, 0x01000100, 0x05040504, 0x05040504, 0x09080908, 0x09080908,
                                      0x0d0c0d0c, 0x0d0c0d0c),
              r4 = both(io, w16(3));
      Y at = io;
      for (int i = 0; i < R32; i += 16, at = _mm256_add_epi16(at, w16(16))) {
        const Y b = ld(w.map + i), c = ld(w.made + i);
        Y o = ld(w.slot + i);
        const Y on = but(par, _mm256_cmpeq_epi16(b, none)), nw = both(on, _mm256_cmpeq_epi16(o, zero())),
                ch = but(on, _mm256_cmpeq_epi16(b, c));
        const unsigned x = signs16(on), y = signs16(nw), z = signs16(ch);
        // Prefix sums of nw (0 or -1) within each half of 128 bits: new slots are numbered in the order of the rows.
        Y u = _mm256_add_epi16(nw, _mm256_slli_si256(nw, 2));
        u = _mm256_add_epi16(u, _mm256_slli_si256(u, 4));
        u = _mm256_add_epi16(u, _mm256_slli_si256(u, 8));
        o = pick(o,
                 _mm256_sub_epi16(_mm256_setr_m128i(_mm_set1_epi16(slots + n1 - 1),
                                                    _mm_set1_epi16(slots + n1 - 1 + __builtin_popcount(y & 255))),
                                  u),
                 nw);
        const Y po = _mm256_mullo_epi16(o, w16(s8)), zz = both(po, on);
        const unsigned k = ~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(zz, zero()))) & 15;
        n1 += words(w.pi + slots + n1, at, y);
        words(w.pj + n2, (Y)b, z);
        n2 += words(w.po + n2, po, z);
        st(w.slot + i, o);
        st(w.made + i, pick(c, b, ch));
        su(w.g4 + n4, packed(zz, _pdep_u32(k, 0x55) * 3));
        n4 += __builtin_popcount(k);
        has[i >> 5] = i & 16 ? has[i >> 5] | k << 4 : k;
        // An anchor of the round before that is none now: its bytes in gm are set to 255.
        for (unsigned gone = was[i >> 4] & ~x; gone; gone &= gone - 1)
          for (int c = 0; c < 2 * na; c++) ((uint8_t*)w.gm)[c * gs + w.slot[i + __builtin_ctz(gone)]] = 255;
        any |= z | (x ^ was[i >> 4]);
        was[i >> 4] = x;
        n += __builtin_popcount(x);
        // col: the first column of the band in each row (it follows the diagonal within a group); e: the aligned column
        // less col as a byte (0 to 15: its place in the band), 255 if there is none or it lies before the band.
        const Y col = _mm256_add_epi16(look(bq(w.c0 + (i >> 2)), by4), r4),
                e = _mm256_min_epu16(either(_mm256_sub_epi16(b, col), _mm256_srai_epi16(b, 15)), w16(255));
        st(w.col + i, col);
        _mm_store_si128((__m128i*)(w.e + i),
                        _mm_packus_epi16(_mm256_castsi256_si128(e), _mm256_extracti128_si256(e, 1)));
        st(w.map + i, none);  // the traceback below lays the new line
      }
    }
    // Nothing has changed, or the slots are used up: the blocks of the round before stand (round 0: the line as it
    // came).
    if (!any || slots + n1 > room) {
      if (any) (void)NO_ROOM("a round of xs.h");
      if (!sp) return 0;
      break;
    }
    // Codes from the new anchors to all entries of A, and from the new or moved anchors to all entries of B.
    rows_of<true>(w, P, slots, slots + n1, R32 >> 5);
    rows_of<false>(w, P, 0, n2, (rb + 31) >> 5);
    slots += n1;
    int est;
    if (lists(w, n, slots, est) < 0) {
      (void)NO_ROOM("a round of xs.h");
      if (!sp) return 0;
      break;
    }
    if (K > 1) y::sums<2>(w, n4);
    else y::sums<4>(w, n4);
    // qo[g + 3]: offset from w.rows of the row of running sums that holds the sum up to group g. These rows of qs bytes
    // lie below w.xa, in falling order, one for each group that holds an anchor.
    {
      const Y q0 = d32((uint8_t*)w.xa - qs - w.rows), qv = d32(-qs);
      int n = 0;
      has[R32 >> 5] = 0;
      st(w.qo, q0);
      for (int g = 0; g < ng + 3; g += 8) {
        const int b = has[g >> 3];
        su(w.qo + g + 3, add(q0, _mm256_mullo_epi32(add(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(
                                                            _pdep_u64(b, 0x0101010101010101) * 0x0101010101010101)),
                                                        d32(n)),
                                                    qv)));
        n += __builtin_popcount(b);
      }
    }
    if (!sp) per = std::max(1.f, P.rho * K * est) / m;
    const float g = S.mu * U * 1024 * std::min(1.f, P.fa + P.fb * L) / per;
    // The numbers of this round in fixed point (units of U) for the sweep; the two multipliers are held to 16 bits.
    Kit k{PB,
          sh,
          (1 << PB) - ((int)lrintf(S.open * U) >> sh << PB << 1),
          (int)lrintf(S.stay * U),
          (int)std::min(32767.f, g / L),
          (int)std::min(32767.f, 4 * g)};
    // Template arguments: first round or not, scores shifted by sh or not. p = the cell where the best path ends.
    int p = sh ? sp ? sweep<0, 1>(w, P, k) : sweep<1, 1>(w, P, k) : sp ? sweep<0, 0>(w, P, k) : sweep<1, 0>(w, P, k);
    // After round 0, L and per follow from the sums k.c and k.a that the sweep has made.
    if (!sp) {
      const float c = (uint32_t)k.c, a = std::max(1.f, 2.f * (uint32_t)k.a - .5f * m);
      L = P.ln1 * std::max(.05f, .5f * c / a);
      per = a / m;
    }
    const int low = (1 << PB) - 1;
    int mm = 0;
    p &= low;
    // Traceback. The new blocks come last first: they are written downward from the end of the other buffer of w.cur,
    // and laid into the tables for the next round.
    Blk *const top = w.cur[~sp & 1] + NG + 8, *nw = top;
    Lay y{w, ng, -1, zero()};
    // The cell p of w.Y: within a row the even places lie in the first eight lanes, the odd ones in the second.
#if S128_SSE2
    auto at = [&](int p) { return ((const int*)w.Y)[x1::cell(p)]; };
#else
    auto at = [&](int p) { return ((const int*)w.Y)[(p & ~15) + (p & 1) * 8 + (p >> 1 & 7)]; };
#endif
    while (p) {
      // A cell holds in its low PB bits the cell where its gapless run began, or with bit PB set begins one itself; the
      // cell f at the start holds the end of the run before. r = row behind the end of the run, k = pairs in the run.
      const int r = p >> 4, x = p & 15, j = w.col[r - 1] + x, y0 = at(p), f = y0 >> PB & 1 ? p : y0 & low,
                k = r - (f >> 4) + 4;
      p = at(f) & low;
      if (p >> 4 >= r) p = 0;  // a path must go back in rows, else it ends here
      // The run as a block, clipped to the entries of the compact copy.
      int a = r - k, b = j + 1 - k, n = k - std::max({0, r - ra, j + 1 - rb});
      const int c = std::max(0, -b);
      a += c;
      b += c;
      n -= c;
      // A block that crosses a cut (places in a chain jump): the longer of its first and last unbroken parts stays.
      if (n >= 4 && (w.ta[a + n - 1] - w.ta[a] | w.tb[b + n - 1] - w.tb[b]) >= n) {
        int t = 1;
        while (w.ta[a + t] - w.ta[a] == t && w.tb[b + t] - w.tb[b] == t) t++;
        int z = n - 2;
        while (w.ta[a + n - 1] - w.ta[a + z] == n - 1 - z && w.tb[b + n - 1] - w.tb[b + z] == n - 1 - z) z--;
        if (t >= n - 1 - z) n = t;
        else a += z + 1, b += z + 1, n -= z + 1;
      }
      // Blocks under four pairs are dropped.
      if (n >= 4) *--nw = Blk{(uint16_t)a, (uint16_t)b, (uint16_t)n}, mm += n, y.block(a, b, n);
    }
    y.end();
    // Under eight pairs are left: the blocks of the round before stand (round 0: the line as it came).
    if (mm < 8) {
      if (!sp) return 0;
      break;
    }
    nc = top - nw;
    cur = nw;
    m = mm;
  }
  // Back to the numbering of the chains; blocks that continue each other without a gap are joined.
  int no = 0;
  for (int u = 0; u < nc; u++) {
    const Blk b = cur[u];
    const int a = w.ta[b.a], c = w.tb[b.b];
    if (no && out[no - 1].a + out[no - 1].n == a && out[no - 1].b + out[no - 1].n == c) out[no - 1].n += b.n;
    else out[no++] = Blk{(uint16_t)a, (uint16_t)c, b.n};
  }
  return no;
}
}  // namespace y
#if S128_SSE2
inline void Par::init2() { y::x1::fill(*this); }
#endif

using y::run;

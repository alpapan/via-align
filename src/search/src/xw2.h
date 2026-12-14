// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xw2.h: the wide step of polish of xw.h on 256-bit vectors: the line is aligned anew in a band round its present
// blocks, each cell scored by how well its distances to anchor pairs agree.
// It must produce the same bytes as xw.h, and all its numbers are those of xw.h.
// A tile is a group of four rows (residues of A) by 32 diagonals. Vector k of a tile holds the diagonals 4 j + k; its
// byte 4 j + r is row r on that diagonal, so its 32 bytes are consecutive columns (residues of B), from column k of the
// tile on.
// Distance codes are bytes: those of A are stored + 168, those of B + 64 (far ones have the sign bit set), 0 means
// none; the difference A - B is 104 where the codes are equal.

// Builds the 256-bit forms of the lookup tables of Par: v3::chain lays a byte table out in pieces of 16 entries for
// byte shuffles (last argument: the number of pieces).
#if !S128_SSE2
inline void Par::init2() {
  using v3::chain;

  enum { UP = 104 };  // code of A less code of B where the two are equal

  uint8_t a[96], b[128];
  // The tables are clipped at their ends: indices of ta under 6 take entry 6, those over 101 take entry 101 (which must
  // be none), those of ex over 111 take entry 111. Abort if the ends do not allow that.
  if (ta[0] != ta[6] || ta[101] || ex[111] != ex[127]) abort();
  for (int t = 0; t < 96; t++) a[t] = ta[t + 6] ? ta[t + 6] - C + N + UP : 0;
  for (int t = 0; t < 128; t++) b[t] = tb[t] + N;
  // wk: value of a couple by the difference of its codes, UP + e for e = 0 .. 12, indexed by the low four bits of the
  // difference; the same 16 bytes in both halves of the vector.
  for (int e = 0; e <= 12; e++) wk[UP + e & 15] = wk[16 + (UP + e & 15)] = tk[C + e] - 32;
  chain(ca, a, 6);
  chain(cb, b, 8);
  chain(cl, ln, 8);
  chain(cc, lc, 8);
  chain(cx, ex, 7);
  chain(cf, tf, 8);
  // If tf changes only within a window of fewer than 32 entries, from is the start of that window and wf holds it as a
  // table of 32; else from = -1 and count() reads the whole table cf.
  int lo = 0, hi = 127;
  while (lo < 96 && tf[lo + 1] == tf[0]) lo++;
  while (hi && tf[hi - 1] == tf[127]) hi--;
  from = hi - lo < 32 ? lo : -1;
  chain(wf, tf + lo, 2);
}
#endif

namespace z {
V3_NAMES
#if !S128_SSE2

// Writes, for each anchor 1 .. n, a row of distance codes from the anchor to m x 32 points of chain A (ISA) or B. Row k
// lies at w.rows + k * w.stride: the codes of B first, those of A from byte 64 * w.nb on.
template <bool ISA> static inline void rows_of(Work& w, const Par& P, int n, int m) {
  const Y *const p0 = (const Y*)(ISA ? w.pa : w.pb), *const pe = p0 + 6 * m;
  const int16_t *xy = (const int16_t*)(ISA ? w.xa : w.xb)[0], *zw = (const int16_t*)(ISA ? w.xa : w.xb)[1];
  const long stride = w.stride, gs = w.gs;
  for (long k = 1; k <= n; k++) {
    const long i = ISA ? w.pi[k] : w.pj[k];
    const Y x = bw(xy + 2 * i), y = bw(xy + 2 * i + 1), z = bw(zw + 2 * i);
    uint8_t *o = w.rows + k * stride + (ISA ? 64 * w.nb : 0), *g = (uint8_t*)w.gm + k;
    const uint8_t* hole = P.hole + ST - i;
    for (const Y* p = p0; p != pe; p += 6, o += 32, g += gs, hole += 32) {
      // d(h): squared distance from the anchor to sixteen points in 16-bit fixed point, saturating, divided by four.
      auto d = [&](int h) __attribute__((always_inline)) {
        const Y a = _mm256_sub_epi16(x, p[h]), b = _mm256_sub_epi16(y, p[2 + h]), e = _mm256_sub_epi16(z, p[4 + h]);
        return _mm256_srli_epi16(
            _mm256_adds_epu16(_mm256_add_epi16(_mm256_mulhrs_epi16(a, a), _mm256_mulhrs_epi16(b, b)),
                              _mm256_mulhrs_epi16(e, e)),
            2);
      };
      // The distances, as bytes of at most 127, index the code table. P.hole, indexed by the offset of the point from
      // the anchor along the chain, clears codes.
      const Y t = _mm256_packs_epi16(d(0), d(1)),
              r = but(ISA ? chained<6>(P.ca, _mm256_min_epu8(_mm256_subs_epu8(t, b8(6)), b8(95))) : chained<8>(P.cb, t),
                      lu(hole));
      st(o, r);
      if (ISA) *g = signs(_mm256_cmpeq_epi32(r, zero()));  // a bit per four points: none of them has a code
    }
    if (!ISA && m & 1) st(o, zero());  // a row of B is cleared up to a multiple of 64 bytes
  }
}
#endif

// Prefix sums, for N vectors of 32 columns from vector c on, of the anchors whose code of B is positive (there and not
// far). Each of the n words of w.g4 holds four 16-bit offsets of code rows (units of 8 bytes; 0 is the empty row 0); E
// of them are read. Sum k lies k + 1 rows of 64 * w.nb bytes below w.xa; the total goes to w.tot + 64.
template <int N, int E> static inline void sums(Work& w, int c, int n) {
  const uint8_t* p = w.rows + 32 * c;
  const long qs = 64 * w.nb;
  uint8_t* q = (uint8_t*)w.xa - qs + 32 * c;
  Y s[N];
  for (int u = 0; u < N; u++) st(q + 32 * u, s[u] = zero());
  for (int k = 0; k < n; k++) {
    const uint64_t x = w.g4[k];
    q -= qs;
    const uint8_t *a = p + 8 * (x & 0xffff), *b = p + 8 * (x >> 32 & 0xffff), *d = p + 8 * (x >> 16 & 0xffff),
                  *e = p + 8 * (x >> 48);
#pragma GCC unroll 8
    for (int u = 0; u < N; u++) {
      auto f = [&](const uint8_t* r) { return _mm256_cmpgt_epi8(ld(r + 32 * u), zero()); };
      Y t = _mm256_add_epi8(f(a), f(b));
      if (E > 2) t = _mm256_add_epi8(t, _mm256_add_epi8(f(d), f(e)));
      st(q + 32 * u, s[u] = _mm256_sub_epi8(s[u], t));
    }
  }
  for (int u = 0; u < N; u++) st(w.tot + 64 + 32 * (c + u), s[u]);
}

// The same over all columns, in strips of six vectors; the last strip has 8, 6, 4 or 2.
template <int E> static inline void sums(Work& w, int n) {
  int c = 0;
  const int nb = 2 * w.nb;
  for (; nb - c > 8; c += 6) z::sums<6, E>(w, c, n);
  if (nb - c == 8) z::sums<8, E>(w, c, n);
  else if (nb - c == 6) z::sums<6, E>(w, c, n);
  else if (nb - c == 4) z::sums<4, E>(w, c, n);
  else z::sums<2, E>(w, c, n);
}

#if !S128_SSE2
// The number of the diagonal, 4 j + k, in every byte of vector k of a tile.
static inline Y lane(int k) {
  return add(_mm256_setr_epi32(0, 0x04040404, 0x08080808, 0x0c0c0c0c, 0x10101010, 0x14141414, 0x18181818, 0x1c1c1c1c),
             d32(k * 0x01010101));
}

// Counts for every cell of the band. c1, n1: summed value and number of the couples chosen by the code of A; c2, n2:
// those chosen by the code of B (sign bit clear). keep gets three vectors for each vector of a tile: fit, mean value /
// 2, mean number of couples - 1. s gets the sums over the cells of the present line: c1, n1, c2, n2, fit. slots: bits
// in the anchor mask of a group.
static inline void count(Work& w, const Par& P, Y* keep, int slots, int* s) {
  const int mw = (slots + 31) >> 5;
  const uint32_t* M = (const uint32_t*)w.ga;
  const uint16_t* l = w.list;
  Y sum[5] = {};
  for (int g = 0; g < w.ng; l = w.list + w.end[g], g++) {
    const uint8_t *pa = w.rows + 64 * w.nb + 4 * g, *pb = w.rows + w.c0[g];
    int m = 0;
    for (int k = 0; k < mw; k++) m += __builtin_popcount(*M++);  // m: anchors listed for this group
    for (int h = 0; h < 4; h += 2) {
      Y c1[2] = {}, c2[2] = {}, n1[2] = {};
      const Y tab = ld(P.wk), top = b8(207);
      for (const uint16_t *u = l, *e = l + m; u != e; u++) {
        const size_t i = *u;
        // a: the codes of the four rows towards anchor i, repeated over the vector; ka: bytes whose code of A is there
        // and under 232.
        const Y a = bd(pa + 8 * i), ka = _mm256_cmpgt_epi8(b8(-24), a), one = _mm256_abs_epi8(ka);
#pragma GCC unroll 2
        for (int k = 0; k < 2; k++) {
          const Y b = lu(pb + 8 * i + h + k), d = _mm256_sub_epi8(a, b),
                  x = look(tab, _mm256_min_epi8(_mm256_max_epu8(d, _mm256_sub_epi8(top, d)), b8(116)));
          c1[k] = _mm256_adds_epu8(c1[k], both(x, ka));
          c2[k] = pick(_mm256_adds_epu8(c2[k], x), c2[k], b);
          n1[k] = _mm256_add_epi8(n1[k], _mm256_min_epu8(_mm256_min_epu8(other(d, b8(143)), b), one));
        }
      }
#pragma GCC unroll 2
      for (int k = 0; k < 2; k++, keep += 3) {
        // n2 comes from the prefix sums of sums(): the total of a column less the anchors in the groups g - 2 to g + 2.
        const Y low = b8(127),
                n2 = _mm256_add_epi8(_mm256_sub_epi8(lu(w.tot + 64 + w.c0[g] + h + k), lu(pb + w.qo[g + 5] + h + k)),
                                     lu(pb + w.qo[g] + h + k));
        // own: maps a sum c and a count n to one byte through the tables cc (of c / 2), cl (of n) and cx (of their
        // saturated difference).
        auto own = [&](Y c, Y n) __attribute__((always_inline)) {
          return chained<7>(P.cx,
                            _mm256_min_epu8(both(_mm256_subs_epu8(chained<8>(P.cc, both(_mm256_srli_epi16(c, 1), low)),
                                                                  chained<8>(P.cl, both(n, low))),
                                                 low),
                                            b8(111)));
        };
        // y: mean of the two bytes; on: the cells of the present line; f: the fit of the cell, from the table tf.
        const Y y = both(_mm256_srli_epi16(_mm256_add_epi8(own(c1[k], n1[k]), own(c2[k], n2)), 1), low),
                on = _mm256_cmpeq_epi8(bd(w.e + 4 * g), lane(h + k)),
                f = __builtin_expect(P.from >= 0, 1)
                        ? chained<2>(P.wf, _mm256_min_epu8(_mm256_subs_epu8(y, b8(P.from)), b8(31)))
                        : chained<8>(P.cf, y);
        keep[0] = f;
        keep[1] = both(_mm256_srli_epi16(_mm256_avg_epu8(c1[k], c2[k]), 1), low);
        keep[2] = _mm256_sub_epi8(both(_mm256_avg_epu8(n1[k], n2), low), b8(1));
        auto more = [&](Y & t, Y x) __attribute__((always_inline)) {
          t = add(t, _mm256_sad_epu8(both(x, on), zero()));
        };
        more(sum[0], c1[k]);
        more(sum[1], n1[k]);
        more(sum[2], c2[k]);
        more(sum[3], n2);
        more(sum[4], f);
      }
    }
  }
  // The four partial sums of each vector are added up.
  for (int k = 0; k < 5; k++) {
    const __m128i t = _mm_add_epi32(_mm256_castsi256_si128(sum[k]), _mm256_extracti128_si256(sum[k], 1));
    s[k] = _mm_cvtsi128_si32(t) + _mm_extract_epi32(t, 2);
  }
}
#endif

// Numbers of path(). PB: bits of a cell id; sh: right shift of the gains; open: gap cost in the score field, with the
// flag bit PB set; there: added to the gain of every cell (includes the offset 128); stay: bonus on the present line;
// wc, wn: weights of value and couples.
struct Kit {
  int PB, sh, open, there, stay, wc, wn;
};
#if S128_SSE2
#include "xw_sse2.h"
#else

// Turns the counts of count() into gains and runs the dynamic programme tile by tile; returns the best final word. A
// word holds the score above bit PB, a flag at bit PB and a cell id, 32 * (row + 1) + diagonal, below it; one word per
// cell goes to w.Y for the traceback. SH: gains are shifted by K.sh. dp: X and three waiting rows A, each four rows of
// 16 words (eight values, eight of none); then G, rows of 24 (none, eight values, the last value); a fifth row of G is
// the first moved on by one place.
template <bool SH> static int path(Work& w, const Y* keep, const Kit& K, int32_t* dp) {
  int32_t *const xa = dp + 8, *const gp = dp + 8 + 256 + 8;
  const Y NO = d32(-(1 << 30)), hi = d32(-2 << K.PB), open = d32(K.open);
  Y id = _mm256_setr_epi32(32, 36, 40, 44, 48, 52, 56, 60), *out = (Y*)(w.Y + 2), top = zero();
  for (int i = 0; i < 264 + 120; i += 8) st(dp + i, NO);
  for (int k = 0; k < 5; k++) st(gp + 24 * k, top), st(gp + 24 * k + 8, top);
  for (int g = 0; g < w.ng; g++) {
    Y c[4][4], e[4];
    {
      const uint8_t* cp = w.colp + 64 + w.c0[g];
      const Y rp = bd(w.rowp + 4 * g), at = bd(w.e + 4 * g), wc = w16(K.wc), wn = w16(K.wn);
      // Gain of a cell in saturating bytes: fit + K.there + weighted value - weighted couples, + K.stay on the present
      // line, less the larger of the penalties of its row and its column; bit 7 is then flipped to make it signed.
#pragma GCC unroll 4
      for (int k = 0; k < 4; k++, keep += 3) {
        const Y h = keep[1], m = keep[2],
                u = _mm256_packus_epi16(_mm256_mulhrs_epi16(_mm256_srli_epi16(_mm256_unpacklo_epi8(b8(32), h), 2), wc),
                                        _mm256_mulhrs_epi16(_mm256_srli_epi16(_mm256_unpackhi_epi8(b8(32), h), 2), wc)),
                v = _mm256_packus_epi16(
                    _mm256_mulhrs_epi16(_mm256_srai_epi16(_mm256_unpacklo_epi8(b8(192), m), 3), wn),
                    _mm256_mulhrs_epi16(_mm256_srai_epi16(_mm256_unpackhi_epi8(b8(192), m), 3), wn));
        Y s = _mm256_subs_epu8(_mm256_adds_epu8(_mm256_adds_epu8(keep[0], b8(K.there)), _mm256_subs_epu8(u, v)),
                               _mm256_subs_epu8(v, u));
        s = _mm256_adds_epu8(s, both(_mm256_cmpeq_epi8(at, lane(k)), b8(K.stay)));
        s = other(_mm256_subs_epu8(s, _mm256_max_epu8(rp, lu(cp + k))), b8(128));
        // c[r][k]: the gains of rows 0 .. r of the tile summed along each diagonal, placed above bit PB; e[k]: all four
        // rows plus the gap term.
        const Y p = _mm256_maddubs_epi16(b8(SH ? 1 : 2), s), q = _mm256_maddubs_epi16(w16(SH ? 1 : 2), s),
                lo = d32(SH ? 1 : 1 << K.PB), up = d32(SH ? 1 << 16 : 1 << K.PB << 16);
        c[0][k] = dot(q, lo);
        c[1][k] = dot(p, lo);
        c[2][k] = add(c[1][k], dot(q, up));
        c[3][k] = dot(p, either(lo, up));
        if (SH)
          for (int r = 0; r < 4; r++)
            c[r][k] = _mm256_sll_epi32(_mm256_sra_epi32(c[r][k], _mm_cvtsi32_si128(K.sh)), _mm_cvtsi32_si128(K.PB + 1));
        e[k] = add(c[3][k], open);
      }
    }
    // d: by how many diagonals this tile is moved against the tile before; the stored rows are read at that offset.
    const long d = std::min(w.sh[g], 32), f = std::min(d, 31l);
    const int32_t* from[4];
    Y X[4], G[4], last[4];
    auto got = [&](long k) __attribute__((always_inline)) { return lu(gp + (k == 4 ? 96 : (k & 3) * 24 + (k >> 2))); };
#pragma GCC unroll 4
    for (int k = 0; k < 4; k++)
      from[k] = xa + (k + d & 3) * 16 + (k + d >> 2), X[k] = lu(from[k]), G[k] = got(f + k + 1),
      last[k] = add(k ? G[k - 1] : got(f), open);
    // Row by row. X: best path whose block runs on along the diagonal, less the gains of this tile so far. o: a block
    // opened four rows ago, so every block has at least four pairs. The word kept in out has the flag set where o wins,
    // and then names the last cell of the block before; else it names the cell where the block entered X.
#pragma GCC unroll 4
    for (int r = 0; r < 4; r++, out += 4) {
      Y t[4];
#pragma GCC unroll 4
      for (int k = 0; k < 4; k++) {
        const Y o = r < 3 ? lu(from[k] + 64 * r + 64) : last[k], me = add(id, d32(k));
        out[k] = most(X[k], o);
        X[k] = most(X[k], either(both(o, hi), me));
        t[k] = either(both(add(X[k], c[r][k]), hi), me);
        if (k) t[k] = most(t[k], t[k - 1]);
      }
      id = add(id, d32(32));
      // Running maximum of t over the 32 diagonals in rising order: m includes the four diagonals of its own lane,
      // before only those of lower lanes. G: the best path that has ended on a lower or equal diagonal.
      Y m = most(t[3], _mm256_shuffle_epi32(t[3], 0x90));
      m = most(m, _mm256_shuffle_epi32(m, 0x40));
      const Y y = _mm256_permute2x128_si256(m, NO, 0x02);
      m = most(m, _mm256_shuffle_epi32(y, 0xff));
      const Y before = _mm256_alignr_epi8(m, y, 12);
      for (int k = 0; k < 3; k++) G[k] = most(most(G[k], t[k]), before);
      G[3] = most(G[3], m);
      // A block opened after row r waits in A[r] with the gains of the rest of this tile; G is then renumbered by one
      // diagonal for the next row.
      if (r < 3) {
        for (int k = 0; k < 4; k++) st(xa + 64 * r + 64 + 16 * k, add(G[k], sub(e[k], c[r][k])));
        const Y n =
            _mm256_blend_epi32(_mm256_alignr_epi8(_mm256_permute2x128_si256(G[0], G[0], 0x81), G[0], 4), G[3], 0x80);
        G[0] = G[1];
        G[1] = G[2];
        G[2] = G[3];
        G[3] = n;
      }
    }
    top = _mm256_permutevar8x32_epi32(G[3], d32(7));
    for (int k = 0; k < 4; k++) st(xa + 16 * k, add(X[k], c[3][k])), st(gp + 24 * k, G[k]), st(gp + 24 * k + 8, top);
    st(gp + 96,
       _mm256_blend_epi32(_mm256_alignr_epi8(_mm256_permute2x128_si256(G[0], G[0], 0x81), G[0], 4), G[3], 0x80));
  }
  return _mm256_cvtsi256_si32(top);
}
#endif

// The wide step on one line. A, B with lengths LA, LB: the points of the two chains; blk, nblk: the present blocks;
// law: the value of a line as a function of its number of pairs. Writes the new blocks, in chain numbering, to out and
// returns their number; 0 if the line has under 8 pairs before or after, or does not fit the buffers (noted by
// NO_ROOM).
template <class Law> static inline int run(Work& w, const Par& P, const Pts& A, int LA, const Pts& B, int LB,
                                           const Blk* blk, int nblk, Blk* out, Law law) {
  int ra = 0, rb = 0, m = 0, nc = nblk, PB, sh = 0;
  Blk* cur = w.cur[0];
  uint8_t* const colp = w.colp + 64;
  const Y none = d32(-1), io = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  {
    // span bounds the rows of the compact matrix. PB: bits for a cell id (32 ids a row); sh: shift of the gains such
    // that their sum along a path fits the bits above.
    int span = 2 * P.ext + 8 + blk[0].n;
    for (int u = 1; u < nblk; u++) span += blk[u].n + std::min(blk[u].a - blk[u - 1].a - blk[u - 1].n, 2 * P.gap + 1);
    if (span > MAXR / 2 || nblk > NG) return NO_ROOM("xw.h");
    PB = 37 - _lzcnt_u32(span);
    while (4 * U * span >> sh >> (30 - PB)) sh++;
  }
  int cut[2][64], nu[2] = {0, 0};  // places left empty where a long gap was cut, by chain
  {
    // The stretches round the blocks are copied into compact arrays (w.xa, w.xb; w.ta, w.tb lead back to chain
    // positions): P.ext residues beyond the ends, and of a long gap only P.gap residues (B: 16 more) on either side,
    // with one empty place between. cur: the blocks in compact numbering; m: their pairs.
    int lo = std::max(0, blk[0].a - P.ext), lob = std::max(0, blk[0].b - P.ext);
    const int ga = P.gap, gb = P.gap + 16;
    for (int u = 0; u < nblk; u++) {
      const Blk b = blk[u];
      const int ae = b.a + b.n, be = b.b + b.n;
      const bool last = u + 1 == nblk;
      if (rb + be - lob + 2 * gb + P.ext + 24 > MAXR) return NO_ROOM("xw.h");
      cur[u] = Blk{(uint16_t)(ra + b.a - lo), (uint16_t)(rb + b.b - lob), b.n};
      m += b.n;
      if (last || blk[u + 1].a - ae > 2 * ga + 1) {
        const int hi = last ? std::min(LA, ae + P.ext) : ae + ga;
        xs::y::take(A, lo, hi, ra, w.xa, w.ta);
        ra += hi - lo;
        if (!last) cut[0][nu[0]++ & 63] = ra++, lo = blk[u + 1].a - ga;
      }
      if (last || blk[u + 1].b - be > 2 * gb + 1) {
        const int hi = last ? std::min(LB, be + P.ext) : be + gb;
        xs::y::take(B, lob, hi, rb, w.xb, w.tb);
        rb += hi - lob;
        if (!last) cut[1][nu[1]++ & 63] = rb++, lob = blk[u + 1].b - gb;
      }
    }
  }
  if (m < 8) return 0;
  if ((nu[0] | nu[1]) > 63) return NO_ROOM("xw.h");
  // ng: groups of four rows; na, nb: units of 64 residues of A and B; stride: bytes of a row of codes (s8: in units of
  // 8); qs: bytes of a row of prefix sums.
  const int ng = w.ng = (ra + 3) >> 2, na = w.na = (ra + 63) >> 6, nb = w.nb = (rb + 63) >> 6,
            stride = w.stride = 64 * (na + nb), s8 = stride >> 3, qs = 64 * nb, R32 = (ra + 31) & ~31,
            gs = w.gs = R32 + 32;
  const int room = std::min<int>(ROOM / stride, 65535 / s8) - 1;  // code rows that fit; their offsets / 8 fit 16 bits
  Y* keep;
  int32_t* dp;
  {
    // Scratch arrays are carved downwards out of w.low, in units of 64 bytes.
    V* p = w.low + LOW / 64 - (std::min(ng, room) + 2) * nb - 1;
    auto cut = [&](int n) { return p -= n; };
    w.pa = (V(*)[6])cut(6 * na);
    w.pb = (V(*)[6])cut(6 * nb);
    w.gm = (uint16_t*)cut(na * gs / 32 + 1);
    w.ga = (uint16_t*)cut(na * gs / 32 + 1);
    keep = (Y*)cut(6 * ng);
    dp = (int32_t*)cut(24);
    w.lroom = std::min<int>(LROOM, ng * (m + 8) + 2 * gs);
    w.list = (uint16_t*)cut(w.lroom / 32 + 1);
  }
  int K = 1;
  // Only aligned rows whose number is a multiple of K become anchors; K doubles until they are at most P.big and fit
  // the room.
  while (m > K * P.big || m > K * (room - 16)) K *= 2;
  if (K > 16) return NO_ROOM("xw.h");
  const Y par = _mm256_cmpeq_epi16(both(io, w16(K - 1)), zero());
  // The coordinates are doubled, then laid out as planes of x, y and z for rows_of.
  for (int k = 0; k < 2; k++) {
    for (int i = 0; i < ra; i += 8) st(w.xa[k] + i, _mm256_slli_epi16(ld(w.xa[k] + i), 1));
    for (int i = 0; i < rb; i += 8) st(w.xb[k] + i, _mm256_slli_epi16(ld(w.xb[k] + i), 1));
  }
#if S128_SSE2
  xs::y::x1::planes(w, ra, rb);
#else
  xs::y::planes(w.xa, ra, na, w.pa);
  xs::y::planes(w.xb, rb, nb, w.pb);
#endif
  for (int c = 0; c < 2 * (na + nb); c++) st(w.rows + 32 * c, zero());  // row 0 holds no code: the target of offset 0
  {
    // w.map: the column aligned to each row, -1 for none; w.act[i] = i * s8, the offset of code row i in units of 8
    // bytes.
    Y v = _mm256_mullo_epi16(io, w16(s8));
    for (int i = 0; i < gs; i += 16, v = _mm256_add_epi16(v, w16(16 * s8))) st(w.map + i, none), st(w.act + i, v);
  }
  {
    // The present blocks are entered, the last one first.
    xs::y::Lay y{w, ng, -1, zero()};
    for (int u = nc - 1; u >= 0; u--) y.block(cur[u].a, cur[u].b, cur[u].n);
    y.end();
  }
  {
    // The band, from w.L and w.R: w.c0[g] is the first column of tile g, never falling and at most rb; w.sh[g] = c0[g]
    // - c0[g - 1] - 4 is its move in diagonals against the tile before.
    Y mid = _mm256_setr_epi32(3, 11, 19, 27, 35, 43, 51, 59), last = d32(-32), before = zero();
    const Y lo16 = d32(0xffff);
    for (int g = 0; g < ng; g += 8, mid = add(mid, d32(64))) {
      const Y l = ld(w.L + g), r = ld(w.R + g);
      const Y dl = _mm256_srai_epi32(l, 16), dr = _mm256_srai_epi32(r, 16), t = add(both(l, lo16), both(r, lo16)),
              sum = add(dl, dr), p = add(mid, add(dl, dl)), q = add(mid, add(dr, dr));
      Y y = pick(least(p, most(add(t, sum), q)), pick(q, p, over(t, mid)), over(dr, dl));
      y = _mm256_srai_epi32(sub(pick(add(mid, sum), y, over(_mm256_abs_epi32(sub(dl, dr)), d32(P.lim))), d32(34)), 1);
      y = least(most(y, last), d32(rb));
      y = most(y, _mm256_shuffle_epi32(y, 0x90));
      y = most(y, _mm256_shuffle_epi32(y, 0x40));
      y = most(y, _mm256_shuffle_epi32(_mm256_permute2x128_si256(y, last, 0x02), 0xff));
      if (!g) before = sub(_mm256_permutevar8x32_epi32(y, zero()), d32(4));
      st(w.c0 + g, y);
      st(w.sh + g, sub(sub(y, _mm256_alignr_epi8(y, _mm256_permute2x128_si256(before, y, 0x21), 12)), d32(4)));
      before = y;
      last = _mm256_permutevar8x32_epi32(y, d32(7));
    }
  }
  int n = 0, n4 = 0;
  uint8_t has[NG / 8 + 8];  // a bit per group of four rows: it has an anchor
  {
    // The anchors: w.pi, w.pj get their rows and columns (from index 1 on), w.was a bit per row, w.g4 one word per
    // group that has any, with the offsets of the code rows of its four places (0: no anchor).
    const Y by4 = _mm256_setr_epi32(0x01000100, 0x01000100, 0x05040504, 0x05040504, 0x09080908, 0x09080908, 0x0d0c0d0c,
                                    0x0d0c0d0c),
            r4 = both(io, w16(3));
    Y at = io;
    for (int i = 0; i < R32; i += 16, at = _mm256_add_epi16(at, w16(16))) {
      const Y b = ld(w.map + i), on = but(par, _mm256_cmpeq_epi16(b, none));
      const unsigned x = signs16(on);
      Y u = _mm256_add_epi16(on, _mm256_slli_si256(on, 2));
      u = _mm256_add_epi16(u, _mm256_slli_si256(u, 4));
      u = _mm256_add_epi16(u, _mm256_slli_si256(u, 8));
      const Y o =
          both(_mm256_mullo_epi16(
                   _mm256_sub_epi16(
                       _mm256_setr_m128i(_mm_set1_epi16(n), _mm_set1_epi16(n + __builtin_popcount(x & 255))), u),
                   w16(s8)),
               on);
      const unsigned k = ~_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(o, zero()))) & 15;
      words(w.pi + 1 + n, at, x);
      n += words(w.pj + 1 + n, b, x);
      ((uint16_t*)w.was)[i >> 4] = x;
      su(w.g4 + n4, packed(o, _pdep_u32(k, 0x55) * 3));
      n4 += __builtin_popcount(k);
      has[i >> 5] = i & 16 ? has[i >> 5] | k << 4 : k;
      // w.col: the column of diagonal 0 in each row; w.e: the diagonal within its tile of the column aligned to the
      // row; 255 if there is none or it lies before the tile, 32 .. 255 if it lies behind.
      const Y col = _mm256_add_epi16(look(bq(w.c0 + (i >> 2)), by4), r4),
              e = _mm256_min_epu16(either(_mm256_sub_epi16(b, col), _mm256_srai_epi16(b, 15)), w16(255));
      st(w.col + i, col);
      _mm_store_si128((__m128i*)(w.e + i), _mm_packus_epi16(_mm256_castsi256_si128(e), _mm256_extracti128_si256(e, 1)));
    }
  }
  if (n >= room) return NO_ROOM("xw.h");
  // Codes from all anchors to all points of both chains, the lists of anchors by group, and the prefix sums by column.
  rows_of<true>(w, P, n, R32 >> 5);
  rows_of<false>(w, P, n, (rb + 31) >> 5);
  int est;
  if (xs::y::lists(w, n, n + 1, est) < 0) return NO_ROOM("xw.h");
  if (K > 1) z::sums<2>(w, n4);  // K > 1: anchors only at places 0 and 2 of a group
  else z::sums<4>(w, n4);
  {
    // w.qo[g + 3]: offset from w.rows of the row of prefix sums that includes all anchors up to group g; the first
    // three entries point at the empty sum.
    const Y q0 = d32((uint8_t*)w.xa - qs - w.rows), qv = d32(-qs);
    int n = 0;
    has[R32 >> 5] = 0;
    st(w.qo, q0);
    for (int g = 0; g < ng + 3; g += 8) {
      const int b = has[g >> 3];
      su(w.qo + g + 3,
         add(q0, _mm256_mullo_epi32(
                     add(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(_pdep_u64(b, 0x0101010101010101) * 0x0101010101010101)),
                         d32(n)),
                     qv)));
      n += __builtin_popcount(b);
    }
  }
  int s[5];
  count(w, P, keep, n + 1, s);
  Kit kit;
  {
    // From the sums along the present line: L, the mean value per couple; F, the total fit in units of U; more, what
    // one more pair adds under law, at most P.most.
    float t[5];
    for (int k = 0; k < 5; k++) t[k] = std::max(1, s[k]);
    const float L = std::max(.05f, .125f * (t[0] / t[1] + t[2] / t[3])), F = t[4] / U,
                more = std::min(P.most, F * (law(m + 1.f) / law(m) - 1)), g = P.mu * U * 1024 * F / (t[1] + t[3]);
    kit = {PB,
           sh,
           (1 << PB) - ((int)lrintf(P.open * U) >> sh << PB << 1),
           128 + (int)lrintf(U * (P.lam + more)),
           (int)lrintf(U * P.stay),
           (int)std::min(32767.f, g / L),
           (int)std::min(32767.f, 4 * g)};
    // ramp: penalty of a row or column outside the present line, by its distance from it: pe * P.out plus pe * P.slope
    // a place, over 64 places.
    const float pe = U * (F / m + more);
    const Y o = w16(lrintf(pe * P.out)), k = w16(std::min(32767.f, pe * P.slope * 32768));
    alignas(32) uint8_t ramp[96];
    for (int c = 0; c < 64; c += 16) {
      const Y x = _mm256_add_epi16(o, _mm256_mulhrs_epi16(_mm256_add_epi16(io, w16(c)), k));
      _mm_store_si128((__m128i*)(ramp + c),
                      _mm_packus_epi16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
    }
    ramp[0] = 0;
    ramp[64] = ramp[63];
    // lay: penalties of one chain. 0 between first place f and end e of the line, the ramp outwards from both, 255 from
    // the end r of the data on and at the cuts.
    auto lay = [&](uint8_t* p, int nch, int f, int e, int r, const int* cut, int nu) {
      for (int c = 0; c < 2 * nch; c++) st(p + 32 * c, zero());
      for (int i = 0; i < std::min(f & 255, 64); i++) p[i] = ramp[(f & 255) - i & 63];
      su(p + e, lu(ramp + 1));
      su(p + e + 32, lu(ramp + 33));
      su(p + r, none);
      su(p + r + 32, none);
      for (int k = 0; k < nu; k++) p[cut[k]] = 255;
    };
    lay(w.rowp, na, cur[0].a, cur[nc - 1].a + cur[nc - 1].n, ra, cut[0], nu[0]);
    lay(colp, nb, cur[0].b, cur[nc - 1].b + cur[nc - 1].n, rb, cut[1], nu[1]);
    st(w.colp, none);  // columns before the first are barred
    st(w.colp + 32, none);
  }
  const int low = (1 << PB) - 1;
#if S128_SSE2
  if (!x1::normal(PB, ng)) sh = 1;  // path<true> also serves kit.sh = 0
#endif
  int p = (sh ? path<true>(w, keep, kit, dp) : path<false>(w, keep, kit, dp)) & low, mm = 0;
  Blk *const top = w.cur[1] + NG + 8, *nw = top;
  // at(p): the traceback word of cell id p; vector p & 3, lane p >> 2 & 7 of its row.
  auto at = [&](int p) { return ((const int*)w.Y)[(p & ~31) + (p & 3) * 8 + (p >> 2 & 7)]; };
  // Traceback from the last cell p of a block: f is the cell where the block entered (its fourth pair), k its length;
  // the word at f names the last cell of the block before. Blocks are clipped to the data.
  while (p) {
    const int r = p >> 5, x = p & 31, j = w.col[r - 1] + x, y0 = at(p), f = y0 >> PB & 1 ? p : y0 & low,
              k = r - (f >> 5) + 4;
    p = at(f) & low;
    if (p >> 5 >= r) p = 0;
    int a = r - k, b = j + 1 - k, n = k - std::max({0, r - ra, j + 1 - rb});
    const int c = std::max(0, -b);
    a += c;
    b += c;
    n -= c;
    // A block that runs across a cut (chain positions not consecutive) keeps the longer of its first and last unbroken
    // parts.
    if (n >= 4 && (w.ta[a + n - 1] - w.ta[a] | w.tb[b + n - 1] - w.tb[b]) >= n) {
      int t = 1;
      while (w.ta[a + t] - w.ta[a] == t && w.tb[b + t] - w.tb[b] == t) t++;
      int z = n - 2;
      while (w.ta[a + n - 1] - w.ta[a + z] == n - 1 - z && w.tb[b + n - 1] - w.tb[b + z] == n - 1 - z) z--;
      if (t >= n - 1 - z) n = t;
      else a += z + 1, b += z + 1, n -= z + 1;
    }
    if (n >= 4) *--nw = Blk{(uint16_t)a, (uint16_t)b, (uint16_t)n}, mm += n;
  }
  if (mm < 8) return 0;
  // Back to chain numbering; blocks that follow each other without a gap are merged.
  int no = 0;
  for (; nw < top; nw++) {
    const int a = w.ta[nw->a], c = w.tb[nw->b];
    if (no && out[no - 1].a + out[no - 1].n == a && out[no - 1].b + out[no - 1].n == c) out[no - 1].n += nw->n;
    else out[no++] = Blk{(uint16_t)a, (uint16_t)c, nw->n};
  }
  return no;
}
}
#if S128_SSE2
inline void Par::init2() { z::x1::fill(*this); }
#endif

using z::run;

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// climb.h: moves the ends of the blocks of an alignment, the best move first, while more aligned pairs fit (own lDDT of
// 0.4 or more; lDDT after Mariani et al., Bioinformatics 29:2722, 2013). The kinds of move follow xe.h.
// Counts are exact, on the integer points of fit16.h. A cell is a candidate pair just beyond the end of a block. An end
// takes up to four cells, each with an own lDDT of sf.own and contacts in both chains, over pairs of the next block if
// need be, or gives up pairs that do not fit.
// Pairs whose own lDDT lies close to the fit threshold are called live: a move is credited with the live pairs that it
// carries over the threshold. The new line has to pass the test of sift.h, its new pairs (fresh) by their own lDDT
// alone.
// With a cost on moved pairs (pen, aim) the aim is the value of the line: pairs that fit x their share x lDDT. A line
// never ends with fewer fitting pairs than it came with.

#pragma once
#include "cpl.h"
#include "fit16.h"
#if SS_NARROW
#include "v8.h"
#ifdef S128_SSE2
#include "apart_sse2.h"
#endif
#endif
namespace climb {
typedef __m512i I;
typedef __m512 F;
typedef __m128i Q;
using fit16::Res;

enum {
  SEP = cpl::SEP,
  MINB = cpl::MINB,
  CAP = 496,  // room for the pairs of a line
  ST = 528,  // stride of the arrays with one entry a pair
  NK = 32,  // most blocks; a joint is the gap behind a block
  LV = 32,  // most live pairs: two vectors of 16
  CELLS = 8 * NK + 16,  // room for cells: four at each of the two ends of a joint
  // UP: 4096 in the high 16-bit word. Squared norms are kept in units of 4096 squared coordinate steps, so that a word
  // holds the square of 64 A. OFF lies beyond any gain: moves with an own gain of -OFF / 2 or less are not listed.
  UP = 4096 << 16,
  OFF = 8192
};

// Columns of Work::p, c and lp, 32 bits a point: 0, 1 = x and y (16 bits each) in A, in B; 2, 3 = z and the squared
// norm in A, in B; AB = the positions in both chains; NN, NN + 1 (cells only) = the squared norms in full, in A, in B.
enum { AB = 4, NN = 5 };

// The settings of this step. Gains are whole numbers in which one fitting pair counts 64.
struct Par {
  float wide;
  int few, low, pen, bar, drop, rounds, aim;

  void read() {
    wide = P("cb.wide", 20);  // margin round the fit threshold within which a pair is live
    few = P("cb.few", 20);  // up to so many live pairs are cut down to one vector of 16
    pen = P("cb.pen", 1);  // cost of a moved pair
    bar = P("cb.bar", 32);  // a move is made only if it gains more than this
    drop = P("cb.drop", -32);  // a move that gains less is not tried again
    rounds = P("cb.rounds", 8);  // most moves on a line
    aim = P("cb.aim", 8);  // weight of the lDDT of the line in its value
    // The term by which Own lowers its test from an own lDDT of 0.4 to one of sf.own (see Own::pass).
    low = lrintf(40 * (.4f - P("sf.own", .3)));
  }
};

// Under SS_NARROW the form on 256-bit vectors in climb2.h takes the place of all that follows.
#if SS_NARROW
#include "climb2.h"
#else
// Scratch for one line. z[i][v]: what move i changes on the live pairs of vector v (layout: see moves). a, n: Own::a
// and Own::n of the live pairs. cell, gone, info: the list of moves (index, bit mask of the live pairs that go, packed
// record); xc, xg, xi, eat: the same for moves that grow, and the move that gives up the pairs they take over. fit: the
// number of fitting pairs that the new line has to beat. fresh: a bit for each new pair. has, by block: 0 = ends shut
// (bits 1, 2), 1 = pairs, 2 = room of the gap behind it, 3, 4 = new pairs at its head, at its tail.
struct alignas(64) Work {
  int32_t p[5][ST], c[7][CELLS], lp[5][LV + 16];  // columns (see AB, NN) of the pairs, the cells, the live pairs
  I row[ST], col[ST / 16], z[2 * CELLS][2];
  int64_t raw[2][ST + 16];
  int32_t a[LV + 16], n[LV + 16], ga[ST], gn[ST], cell[2 * CELLS], gone[2 * CELLS], info[2 * CELLS], eat[CELLS],
      xc[CELLS], xg[CELLS], xi[CELLS], from[NK + 16], len[NK + 16], gap[NK + 16], end[2 * NK + 16];
  float r[ST];
  int fit;
  uint64_t got[2][4], fresh[CAP / 64 + 4];
  Blk out[cpl::CAP / 4 + 16];
  alignas(64) uint8_t id[ST + 48], due[ST + 48], dear[CELLS + 64], most[64], list[64], has[5][NK];
};

#define CB static inline __attribute__((always_inline))  // a free or static member function that is always inlined
using fit16::ld;
using fit16::ldu;

CB I d32(int x) { return _mm512_set1_epi32(x); }

CB I w16(int x) { return _mm512_set1_epi16(x); }

CB void st(void* p, I x) { _mm512_storeu_si512(p, x); }

// Constant tables by lane. c[i], d[i]: what one couple adds that keeps s = max(4 - i, 0) of the four lDDT tolerances
// (0.5 A = 2^7 coordinate steps, 1, 2, 4 A), in both 16-bit words: c = s << 7 | 1 (input of Own), d = 5 s - 8 in the
// high byte and 1 in the low (change of Own::a, n). The others: lane = joint (of two) << 3 | end h << 2 | place k at
// that end.
struct alignas(64) Tabs {
  int32_t c[16], d[16], xy[2][16], lane[16], four[16], len[16], step[2][16], pre[16], j[16], info[16];
  uint8_t one[64], turn[16];

  Tabs() {
    for (int i = 0; i < 16; i++) {
      const int s = std::max(4 - i, 0), h = i >> 2 & 1, k = i & 3;
      c[i] = (s << 7 | 1) * 0x10001;
      d[i] = ((5 * s - 8 & 255) << 8 | 1) * 0x10001;
      xy[0][i] = 2 * i;
      xy[1][i] = 2 * (h ? i ^ 3 : i);
      lane[i] = i * 0x10001;
      four[i] = i >> 2;
      len[i] = (i >> 3) + h;
      step[0][i] = h ? k : -1 - k;
      step[1][i] = ((h ? -1 - k : k) + SEP - 1 & 0xffff) * 0x10001;
      pre[i] = (2 << i) - (1 << (i & 12));
      j[i] = k + 1;
      info[i] = (i >> 3) << 8 | h << 6 | (k + 1) << 3;
      turn[i] = h ? i : i ^ 3;
    }
    for (int i = 0; i < 64; i++) one[i] = i;
  }
};

static const Tabs TB;
#define CI inline __attribute__((always_inline))

// Sixteen points, or one cell in all lanes, prepared so that two 16-bit dot products give squared distances to other
// points, in A (n0, x0, z0) and in B (n1, x1, z1): x = -2 (x, y), z = (-2 z, 4096), n = the term of the own squared
// norm. ab: the positions in both chains, 16 bits each.
struct Side {
  I n0, n1, x0, x1, z0, z1, ab;

  CI Side(const int32_t* p, size_t s) {  // 16 pairs from columns that lie s entries apart
    auto set = [&](int h, I& n, I& x, I& z) {
      const I zero = _mm512_setzero_si512(), u = _mm512_sub_epi16(zero, ld(p + h * s)), y = ld(p + (2 + h) * s),
              v = _mm512_sub_epi16(zero, y);
      x = _mm512_add_epi16(u, u);
      z = _mm512_mask_add_epi16(d32(UP), 0x55555555, v, v);
      n = d32(1 << 28);
      dpwssd(n, y, d32(UP));
    };
    set(0, n0, x0, z0);
    set(1, n1, x1, z1);
    ab = ld(p + AB * s);
  }

  // One cell of Work::c in all lanes; its columns are taken as they are stored.
  CI Side(const int32_t* c)
      : n0(d32(c[NN * CELLS])),
        n1(d32(c[(NN + 1) * CELLS])),
        x0(d32(*c)),
        x1(d32(c[CELLS])),
        z0(d32(c[2 * CELLS])),
        z1(d32(c[3 * CELLS])),
        ab(d32(c[AB * CELLS])) {}

  // t: the entry of table T for the number of tolerances that each couple keeps, 0 where the couple does not count. k:
  // by 16-bit word, whether the two points lie within cpl::RAD of each other in A (even words), in B (odd words).
  struct Tile {
    I t;
    __mmask32 k;
  };

  // Compares the squared distances a (in A) and b (in B) of 16 couples; `on` names the couples that count. The index
  // into T is read from the float exponent of ss_apart: one step for each two binary orders, 0 below 2^14.
  CB Tile tile(I a, I b, I T, __mmask16 on) {
    const F e = ss_apart(_mm512_cvtepi32_ps(a), _mm512_cvtepi32_ps(b));
    return {_mm512_maskz_permutexvar_epi32(
                on, _mm512_srli_epi32(_mm512_subs_epu16(_mm512_castps_si512(e), d32(139 << 23)), 24), T),
            _mm512_cmplt_epu16_mask(
                _mm512_mask_shuffle_epi8(b, 0x3333333333333333, a, _mm512_set4_epi32(0x0f0e, 0x0b0a, 0x0706, 0x0302)),
                w16(cpl::RAD * cpl::RAD))};
  }

  CB __mmask16 none(I s) { return _mm512_testn_epi32_mask(s, s); }  // the lanes that are zero
#if SS_NATIVE
  // Squared distances to one pair of Work::p. The same two dot products as the form below, with their operands
  // broadcast from memory.
  CB I far(I n, I x, I z, const int32_t* p) {
    __asm__("vpdpwssd %3%{1to16%}, %1, %0\n\tvpdpwssd %4%{1to16%}, %2, %0"
            : "+v"(n)
            : "v"(x), "v"(z), "m"(*p), "m"(p[2 * ST]));
    return n;
  }
#else
  CB I far(I n, I x, I z, const int32_t* p) {
    dpwssd(n, x, d32(*p));
    dpwssd(n, z, d32(p[2 * ST]));
    return n;
  }
#endif
  // Squared distances, lane by lane, to 16 points whose columns lie st entries apart.
  CB I far(I n, I x, I z, const int32_t* p, size_t st) {
    dpwssd(n, x, ld(p));
    dpwssd(n, z, ld(p + 2 * st));
    return n;
  }

  // Against one pair of Work::p. HOW 0: all couples count (the caller knows that they are far apart along the chains);
  // 1: the pair lies before, and counts from SEP residues on in both chains; 2: it lies anywhere, and counts from SEP
  // residues on either way in both chains (ab must then hold the positions + SEP - 1).
  template <int HOW> CI Tile one(const int32_t* p, I T) const {
    return tile(far(n0, x0, z0, p), far(n1, x1, z1, p + ST), T,
                !HOW       ? 0xffff
                : HOW == 1 ? none(_mm512_subs_epu16(w16(SEP), _mm512_subs_epu16(ab, d32(p[AB * ST]))))
                           : none(_mm512_subs_epu16(w16(2 * SEP - 1), _mm512_sub_epi16(ab, d32(p[AB * ST])))));
  }

  // Against 16 points, lane by lane, with the test of HOW 2: ab must hold the positions + SEP - 1.
  CI Tile many(const int32_t* p, size_t st, I T) const {
    return tile(far(n0, x0, z0, p, st), far(n1, x1, z1, p + st, st), T,
                none(_mm512_subs_epu16(w16(2 * SEP - 1), _mm512_sub_epi16(ab, ld(p + AB * st)))));
  }
};

// Lane i of the result: the 16-bit words of r[i] added over its 16 lanes, low and high words apart.
CB I sums(const I* r) {
  I a[8], b[4], c[2];
  for (int i = 0; i < 8; i++)
    a[i] =
        _mm512_add_epi16(_mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]), _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]));
  for (int i = 0; i < 4; i++)
    b[i] =
        _mm512_add_epi16(_mm512_unpacklo_epi64(a[2 * i], a[2 * i + 1]), _mm512_unpackhi_epi64(a[2 * i], a[2 * i + 1]));
  for (int i = 0; i < 2; i++)
    c[i] = _mm512_add_epi16(_mm512_shuffle_i32x4(b[2 * i], b[2 * i + 1], 0x88),
                            _mm512_shuffle_i32x4(b[2 * i], b[2 * i + 1], 0xdd));
  return _mm512_add_epi16(_mm512_shuffle_i32x4(c[0], c[1], 0x88), _mm512_shuffle_i32x4(c[0], c[1], 0xdd));
}

// The own lDDT of 16 pairs from their sums s: tolerances kept << 7 | couples, in A in the low word, in B in the high
// one. n = couples (at least 1), a = 5 x kept - 8 x couples, by chain; g = a_A n_B + a_B n_A is 0 or more exactly where
// the mean of the lDDT on both chains is 0.4 or more.
struct Own {
  I a, n, g;
  __mmask16 fit, pass;  // fit: own lDDT >= 0.4; pass: >= sf.own, couples in both chains

  inline __attribute__((always_inline)) Own(I s, int low) {
    const I y = _mm512_and_si512(s, w16(127)), c = _mm512_srli_epi16(s, 7), zero = _mm512_setzero_si512(),
            both = _mm512_madd_epi16(y, _mm512_srli_epi32(y, 16));
    n = _mm512_max_epu16(y, w16(1));
    a = _mm512_sub_epi16(_mm512_mullo_epi16(c, w16(5)), _mm512_slli_epi16(n, 3));
    g = _mm512_madd_epi16(a, _mm512_rol_epi32(n, 16));
    fit = _mm512_cmpge_epi32_mask(g, zero);
    I t = g;
    // Adding low x n_A n_B moves the threshold from 0.4 down to sf.own.
    dpwssd(t, both, d32(low));
    pass = _mm512_mask_cmpge_epi32_mask(_mm512_test_epi32_mask(both, both), t, zero);
  }
};

// Makes the moves on the nb blocks of out, the best first, and returns how many. NV: vectors of live pairs (nl of
// them). Moves 1 .. nt - 1 give up pairs (k.cell: offset of the pair in k.p), nt .. nx - 1 take cells (k.xc, xi, xg,
// eat); 0 is none. info: own gain << 16 | 4 + the fitting pairs in it << 13 | joint << 8 | grows << 7 | at the head of
// the next block << 6 | pairs << 3 | pairs taken over from the other block. z: by 16-bit word (A, B), change of Own::a
// in the high byte, of n in the low one.
template <int NV> static inline int moves(Work& k, const Par& P, int nb, int nl, int nt, int nx, Blk* out) {
  const I zero = _mm512_setzero_si512(), T = ld(TB.d);
  I a[NV], n[NV];
  uint32_t alive = _bzhi_u32(~0u, nl);
  for (int v = 0; v < NV; v++) a[v] = ld(k.a + 16 * v), n[v] = ld(k.n + 16 * v);
  // Bit mask of the live pairs that would not fit once the change z is added to their sums.
  auto lost = [&](const I* z) {
    uint32_t m = 0;
    for (int v = 0; v < NV; v++) {
      const I y = _mm512_add_epi16(n[v], _mm512_srai_epi16(_mm512_slli_epi16(z[v], 8), 8));
      I g = _mm512_madd_epi16(_mm512_add_epi16(a[v], _mm512_srai_epi16(z[v], 8)), _mm512_rol_epi32(y, 16));
      dpwssd(g, _mm512_subs_epu16(w16(1), y), d32(-1));
      m |= mask_bits(_mm512_movepi32_mask(g)) << 16 * v;
    }
    return m;
  };
  const I nil[2] = {zero, zero};
  // What each single pair that may be given up contributes to the sums of the live pairs.
  for (int v = 0; v < NV; v++) {
    Side c(k.lp[0] + 16 * v, LV + 16);
    c.ab = _mm512_add_epi16(c.ab, w16(SEP - 1));
    k.z[0][v] = zero;
    for (int i = 1; i < nt; i++) {
      const auto t = c.one<2>(k.p[0] + k.cell[i], T);
      k.z[i][v] = _mm512_maskz_mov_epi16(t.k, t.t);
    }
  }
  // The same for each cell.
  for (int i = nt; i < nx; i++) {
    const Side c(k.c[0] + k.xc[i - nt]);
    for (int v = 0; v < NV; v++) {
      const auto t = c.many(k.lp[0] + 16 * v, LV + 16, T);
      k.z[i][v] = _mm512_maskz_mov_epi16(t.k, t.t);
    }
  }
  // Running sums turn single pairs into moves: the move of j pairs at an end is the sum over its first j entries,
  // negative where pairs go; a move that grows adds the move that gives up the pairs it takes over.
  {
    I s[NV] = {};
    for (int i = 1; i < nt; i++) {
      const __mmask16 on = -((k.info[i] & 0x30) > 0);  // two pairs or more: goes on from the entry before
      for (int v = 0; v < NV; v++) k.z[i][v] = s[v] = _mm512_sub_epi8(_mm512_maskz_mov_epi32(on, s[v]), k.z[i][v]);
    }
    for (int i = nt; i < nx; i++) {
      const __mmask16 on = -((k.xi[i - nt] & 0x30) > 0);
      for (int v = 0; v < NV; v++)
        s[v] = _mm512_add_epi8(_mm512_maskz_mov_epi32(on, s[v]), k.z[i][v]),
        k.z[i][v] = _mm512_add_epi8(s[v], k.z[k.eat[i - nt]][v]);
    }
  }
  int left = 0, made = 0, won = 0;
  const I lane = _mm512_and_si512(ld(TB.lane), d32(15));
  // Appends the chosen lanes to the list of open moves; from here on k.cell holds the index into k.z.
  auto list = [&](__mmask16 on, I x, I info, I gone) {
    st(k.cell + left, _mm512_maskz_compress_epi32(on, x));
    st(k.info + left, _mm512_maskz_compress_epi32(on, info));
    st(k.gone + left, _mm512_maskz_compress_epi32(on, gone));
    left += __builtin_popcount(mask_bits(on));
  };
  for (int i = 1; i < nt; i += 16) {
    const I x = ldu(k.info + i);
    list(_mm512_mask_cmpgt_epi32_mask(_bzhi_u32(0xffff, std::min(nt - i, 16)), x, d32(-OFF << 15)),
         _mm512_add_epi32(lane, d32(i)), x, ldu(k.gone + i));
  }
  for (int i = nt; i < nx; i += 16)
    list(_bzhi_u32(0xffff, std::min(nx - i, 16)), _mm512_add_epi32(lane, d32(i)), ldu(k.xi + i - nt),
         ldu(k.xg + i - nt));
  // A round: every open move is valued on the live pairs as they stand, and the best one is made.
  for (;;) {
    for (int t = 0; t < left; t++) k.xg[t] = lost(k.z[k.cell[t]]);
    const int all = left, now = 64 * __builtin_popcount(alive & ~lost(nil));
    I top = d32(P.bar << 16);
    left = 0;
    for (int t = 0; t < all; t += 16) {
      const I x = ld(k.cell + t), info = ld(k.info + t), gone = ld(k.gone + t);
      const __mmask16 in = _bzhi_u32(0xffff, std::min(all - t, 16));
      // live: 64 x the change in the number of live pairs that fit, without those that the move removes.
      const I live = _mm512_sub_epi32(
                  _mm512_slli_epi32(
                      _mm512_popcnt_epi32(_mm512_ternarylogic_epi32(d32(alive), gone, ld(k.xg + t), 0x10)), 6),
                  d32(now)),
              gain = _mm512_add_epi32(_mm512_srai_epi32(info, 16), live);
      const __mmask16 on = _mm512_mask_cmpge_epi32_mask(in, gain, d32(P.drop));
      // The best move, as gain << 16 | place in the new list. A move that grows may not lose fitting pairs; another may
      // lose no more than the moves so far have won.
      top = _mm512_mask_max_epi32(
          top,
          _mm512_mask_cmpge_epi32_mask(
              on, _mm512_add_epi32(live, _mm512_and_si512(_mm512_srli_epi32(info, 7), d32(7 << 6))),
              _mm512_mask_mov_epi32(d32(4 - won << 6), _mm512_test_epi32_mask(info, d32(128)), d32(4 << 6))),
          top,
          _mm512_or_si512(_mm512_slli_epi32(gain, 16),
                          _mm512_maskz_expand_epi32(on, _mm512_add_epi32(lane, d32(left)))));
      list(on, x, info, gone);
    }
    const int best = _mm512_reduce_max_epi32(top);
    if (best >> 16 <= P.bar) break;
    const int t = best & 0xffff, i = k.cell[t], v = k.info[t], g = v >> 8 & 31, h = g + 1 == nb ? 0 : g + 1,
              f = g ? g - 1 : nb - 1, j = v >> 3 & 7, e = v & 7, l = v >> 6 & 1, grow = v >> 7 & 1;
    won += ((best >> 16) - (v >> 16) >> 6) + (v >> 13 & 7) - 4;  // fitting pairs won so far
    for (int u = 0; u < NV; u++)
      a[u] = _mm512_add_epi16(a[u], _mm512_srai_epi16(k.z[i][u], 8)),
      n[u] = _mm512_add_epi16(n[u], _mm512_srai_epi16(_mm512_slli_epi16(k.z[i][u], 8), 8));
    alive &= ~k.gone[t];
    // R is the block before the joint, L the one behind it (behind the last: the first). r: change of the length of R;
    // s: shift of the start of L.
    const int by = grow ? j : -j, r = l ? -e : by, s = l ? -by : e, got = grow ? j : 0;
    Blk &R = out[g], &L = out[h];
    R.n += r;
    L.a += s;
    L.b += s;
    L.n -= s;
    k.has[1][g] += r;
    k.has[1][h] -= s;
    k.has[2][g] -= got;
    k.has[4][g] += l ? 0 : got;
    k.has[3][h] += l ? got : 0;
    // An end that has moved is shut; both ends of the joint are shut if pairs were taken over or a block is empty, and
    // an empty block also shuts the joint on its other side.
    k.has[0][f] |= R.n ? 0 : 3;
    k.has[0][h] |= L.n ? 0 : 3;
    k.has[0][g] |= e | !R.n | !L.n ? 3 : 1 << l;
    if (++made == P.rounds) break;
    const int kept = left;
    const I t0 = ld(k.has), t1 = ld(k.has + 2);
    left = 0;
    // Moves that can still be made stay listed. Bytes of v: the shut ends of the joint, the pairs of the block that
    // loses some, the room of the gap. The ends that the move needs must be open, that block must keep four pairs or
    // more, or none, and the gap must hold the new pairs.
    for (int t = 0; t < kept; t += 16) {
      const I info = ld(k.info + t), g = _mm512_and_si512(_mm512_srli_epi32(info, 8), d32(31)),
              j = _mm512_and_si512(_mm512_srli_epi32(info, 3), d32(7)), e = _mm512_and_si512(info, d32(7));
      const __mmask16 l = _mm512_test_epi32_mask(info, d32(64)), grow = _mm512_test_epi32_mask(info, d32(128)),
                      eats = _mm512_test_epi32_mask(e, e);
      I b = _mm512_mask_add_epi32(g, _kxor_mask16(l, grow), g, d32(1));
      b = _mm512_maskz_mov_epi32(_mm512_cmplt_epi32_mask(b, d32(nb)), b);
      const I v = _mm512_permutex2var_epi8(
                  t0,
                  _mm512_ternarylogic_epi32(_mm512_mullo_epi32(g, d32(0x10001)), _mm512_slli_epi32(b, 8),
                                            d32(32 << 8 | 64 << 16), 0xfe),
                  t1),
              d = _mm512_sub_epi8(v, _mm512_or_si512(_mm512_slli_epi32(_mm512_mask_mov_epi32(j, grow, e), 8),
                                                     _mm512_maskz_slli_epi32(_kandn_mask16(eats, grow), j, 16))),
              bad = _mm512_ternarylogic_epi32(
                  _mm512_and_si512(
                      d, _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(d32(1 | 128 << 16), l, d32(2 | 128 << 16)), eats,
                                               d32(3))),
                  _mm512_subs_epu8(d32(3 << 8), _mm512_sub_epi8(d, d32(1 << 8))), zero, 0xfc);
      list(_mm512_mask_testn_epi32_mask(_bzhi_u32(0xffff, std::min(kept - t, 16)), bad, bad), ld(k.cell + t), info,
           ld(k.gone + t));
    }
  }
  return made;
}

// Moves the block ends of one line. A, B: fixed-point points of the two chains (fit16.h), LA, LB: their lengths; blk:
// the `all` blocks of the line. Writes the new blocks to out (room for all + 2 blocks) and returns their number, with
// the new pairs marked in k.fresh. Returns 0 if the line stays as it came: no move was made, or the line does not fit
// the buffers (NO_ROOM notes that).
static inline int run(Work& k, const Par& P, const Res* A, int LA, const Res* B, int LB, const Blk* blk, int all,
                      Blk* out) {
  int nb = 0, m = 0;
  // Only blocks of at least MINB pairs take part; a shorter one is overwritten by the next copy.
  for (int i = 0; i < all; i++) memcpy(out + nb, blk + i, 8), nb += blk[i].n >= MINB;
  if (nb > NK) return NO_ROOM("climb.h");
  if (!nb) return 0;
  const I zero = _mm512_setzero_si512();
  st(k.most, zero);
  // Copies of the first block close the list, so that the last block has a next one too.
  out[nb] = out[nb + 1] = out[0];
  // Per block: copy the points of its pairs, note their places (a | b << 16) and set how many cells each end may take.
  // A cell is a residue pair just beyond a block end, on the diagonal of that block.
  for (int g = 0; g < nb; g++) {
    const Blk &R = out[g], &L = out[g + 1];
    // a, b: the places just behind block R; gap: free residues up to the next block L in the tighter chain, at most 8;
    // same: L lies on the diagonal of R.
    const int n = R.n, a = R.a + n, b = R.b + n, last = g + 1 == nb, ga = L.a - a, gb = L.b - b,
              gap = last ? 8 : std::min({ga, gb, 8}), same = ga == gb;
    if (m + n > CAP) return NO_ROOM("climb.h");
    const Res *x = A + R.a, *y = B + R.b;
    const int ab = R.a | R.b << 16;
    int t = 0;
    do
      st(k.raw[0] + m + t, ldu(x + t)), st(k.raw[0] + m + t + 8, ldu(x + t + 8)), st(k.raw[1] + m + t, ldu(y + t)),
          st(k.raw[1] + m + t + 8, ldu(y + t + 8)),
          st(k.p[AB] + m + t, _mm512_add_epi16(ld(TB.lane), d32(ab + t * 0x10001)));
    while ((t += 16) < n);
    k.from[g] = m;  // index of the first pair of block g in the pair arrays
    k.len[g] = n;
    k.has[1][g] = std::min(n, 200);
    k.gap[g] = gap;
    k.has[0][g] = k.has[3][g] = k.has[4][g] = 0;
    k.has[2][g] = gap;
    m += n;
    // End 2 g grows behind block g, end 2 g + 1 grows before the next block.
    k.end[2 * g] = a | b << 16;
    k.end[2 * g + 1] = L.a | L.b << 16;
    // An end takes at most four cells and stays inside both chains. It may eat into the neighbouring block as far as
    // that keeps MINB pairs, or take a block of exactly MINB pairs whole; on one diagonal it only fills the gap.
    k.most[2 * g] = std::min({4, same ? gap : L.n == MINB ? 4 : gap + L.n - MINB, LA - a, LB - b});
    k.most[2 * g + 1] = std::min<int>({4, same ? gap : n == MINB ? 4 : gap + n - MINB, L.a, L.b});
  }
  if (m < 2 * MINB) return 0;
  k.from[nb] = k.from[nb + 1] = m;
  k.len[nb] = k.len[nb + 1] = k.len[0];
  // mid: a point near the middle of the line in each chain, made from the first, the middle and the last aligned
  // residue. All coordinates below are relative to it.
  I mid[2];
  for (int h = 0; h < 2; h++) {
    const Res* X = h ? B : A;
    auto at = [&](int g, int t) { return _mm_loadl_epi64((const Q*)(X + (h ? out[g].b : out[g].a) + t)); };
    const Q c = at(nb >> 1, 0);
    mid[h] = _mm512_broadcastq_epi64(_mm_add_epi16(
        c, _mm_srai_epi16(_mm_adds_epi16(_mm_sub_epi16(at(0, 0), c), _mm_sub_epi16(at(nb - 1, out[nb - 1].n - 1), c)),
                          2)));
  }
  // Takes 16 points (u, v: 8 each) of chain h relative to mid, in the lane order of table `at`: xy gets x and y as two
  // words a lane, z gets z in the low word. Returns the squared norm of each point.
  auto split = [&](I u, I v, int h, const int32_t* at, I& xy, I& z) {
    u = _mm512_sub_epi16(u, mid[h]);
    v = _mm512_sub_epi16(v, mid[h]);
    xy = _mm512_permutex2var_epi32(u, ld(at), v);
    z = _mm512_maskz_mov_epi16(0x55555555, _mm512_permutex2var_epi32(u, _mm512_add_epi32(ld(at), d32(1)), v));
    I e = _mm512_madd_epi16(xy, xy);
    dpwssd(e, z, z);
    return e;
  };
  // The cells beyond the ends, two blocks (16 cells) a turn: four residues behind a block and four before the next.
  for (int g = 0; g < nb; g += 2) {
    for (int h = 0; h < 2; h++) {
      const Res* X = h ? B : A;
      auto two = [&](const Blk* b) {
        return _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(X + (h ? b->b : b->a) + b->n))),
            _mm256_loadu_si256((const __m256i*)(X + (h ? b[1].b : b[1].a) - 4)), 1);
      };
      I xy, z;
      const I e = split(two(out + g), two(out + g + 1), h, TB.xy[1], xy, z);
      // Cells are stored doubled and negated. A cell whose squared norm reaches 1 << 28 is zeroed and gets 1 << 29 as
      // norm.
      const __mmask16 in = _mm512_cmplt_epu32_mask(e, d32(1 << 28));
      xy = _mm512_maskz_mov_epi32(in, _mm512_sub_epi16(_mm512_sub_epi16(zero, xy), xy));
      z = _mm512_maskz_mov_epi32(in, z);
      st(k.c[h] + 8 * g, xy);
      st(k.c[2 + h] + 8 * g, _mm512_mask_sub_epi16(d32(UP), 0x55555555, _mm512_sub_epi16(zero, z), z));
      // squared norm in full, plus 1 << 27
      st(k.c[NN + h] + 8 * g, _mm512_mask_add_epi32(d32(1 << 29), in, e, d32(1 << 27)));
    }
    // places of the cells
    st(k.c[AB] + 8 * g, _mm512_add_epi16(_mm512_permutexvar_epi32(ld(TB.four), ldu(k.end + 2 * g)), ld(TB.step[1])));
  }
  const int top = (m + 15) & ~15;
  I wide2 = zero;
  // The pairs of the line, 16 a turn. k.p[h]: x, y; k.p[2 + h]: z in the low word and, in the high word, the low 16
  // bits of the squared norm plus 1 << 27 rounded to steps of 4096. Lanes behind the last pair are zero.
  for (int x = 0; x < top; x += 16) {
    const __mmask16 in = _bzhi_u32(0xffff, std::min(m - x, 16));
    for (int h = 0; h < 2; h++) {
      I xy, z;
      const I e = split(ld(k.raw[h] + x), ld(k.raw[h] + x + 8), h, TB.xy[0], xy, z);
      wide2 = _mm512_mask_max_epu32(wide2, in, wide2, e);
      st(k.p[h] + x, _mm512_maskz_mov_epi32(in, xy));
      st(k.p[2 + h] + x,
         _mm512_maskz_ternarylogic_epi32(in, _mm512_slli_epi32(_mm512_add_epi32(e, d32((1 << 27) + 2048)), 4),
                                         d32(0xffff0000), z, 0xea));
    }
  }
  // A line with a point too far from mid for this number range is left as it came.
  if (mask_bits(_mm512_cmpge_epu32_mask(wide2, d32((1 << 28) - 2048)))) return NO_ROOM("climb.h");
  const I T = ld(TB.c);
  // Counts every couple once: each group of 16 pairs against the pairs before it. A count is added to the group's lanes
  // (k.col) and to the row of the other pair (k.row, summed over its lanes later).
  for (int x = 0; x < top; x += 16) {
    const Side c(k.p[0] + x, ST);
    // Rows under `far` are at least SEP away from the whole group in both chains. Rows from there to `end` are tested
    // for it lane by lane; `end` counts the pairs of the group that lie SEP or more before its last pair.
    const I d = _mm512_subs_epu16(w16(SEP), _mm512_subs_epu16(d32(k.p[AB][std::min(x + 15, m - 1)]), c.ab));
    const int far = std::max(x - SEP + 1, 0), end = x + __builtin_popcount(mask_bits(_mm512_mask_testn_epi32_mask(
                                                            _bzhi_u32(0xffff, std::min(m - x, 16)), d, d)));
    I s = zero;
    for (int r = x; r < x + 16; r++) k.row[r] = zero;
#if SS_NATIVE
    const int32_t* p = k.p[0];
    I* y = k.row;
    // The same computation as the C++ loops under #else, with the distances computed two rows ahead of the sums.
    __asm__ volatile(
        ".macro CLIMB t n\n.if \\t\nvcvtdq2ps %%zmm5, %%zmm0\n.endif\n.if \\n\nvpbroadcastd %c[st]*4-8(%[p]), %%zmm10\n.endif\n.if \\t>1\nvpcmpltuw %[r2], %%zmm1, %%k2\n.endif\nvmovdqa64 %[n0], %%zmm5\nvpdpwssd (%[p])%{1to16%}, %[x0], %%zmm5\n"
        ".if \\n\nvpsubusw %[lim], %%zmm10, %%zmm10\n.endif\n.if \\t\nvmulps %%zmm0, %%zmm4, %%zmm6\nvsqrtps %%zmm6, %%zmm6\n.endif\n.if \\t>1\nvmovdqa64 (%[y]), %%zmm7\n.endif\n.if \\n\nvptestnmd %%zmm10, %%zmm10, %%k3%{%[ok]%}\n.endif\n.if \\t\nvmovdqa64 %%zmm2, %%zmm1\n.endif\nvmovdqa64 %[n1], %%zmm2\n"
        ".if \\t>1\nvpsubusw %[low], %%zmm3, %%zmm3\nvpsrld $24, %%zmm3, %%zmm3\n.if \\n\nvpermd %[T], %%zmm3, %%zmm9%{%%k3%}%{z%}\n.else\nvpermd %[T], %%zmm3, %%zmm9\n.endif\n.endif\n"
        "vpdpwssd %c[st](%[p])%{1to16%}, %[x1], %%zmm2\nvpdpwssd %c[st]*2(%[p])%{1to16%}, %[z0], %%zmm5\nvpdpwssd %c[st]*3(%[p])%{1to16%}, %[z1], %%zmm2\n"
        ".if \\t\nvaddps %%zmm4, %%zmm0, %%zmm3\nvfnmadd231ps %[two], %%zmm6, %%zmm3\n.endif\n.if \\t>1\nvpaddw %%zmm9, %%zmm7, %%zmm7%{%%k2%}\n.endif\nvcvtdq2ps %%zmm2, %%zmm4\nvpshufb %[hi], %%zmm5, %%zmm2%{%[k1]%}\n"
        ".if \\t>1\nvmovdqa64 %%zmm7, (%[y])\nvpaddw %%zmm9, %[s], %[s]%{%%k2%}\nadd $64, %[y]\n.endif\nadd $4, %[p]\n.endm\n"
        "CLIMB 0 0\nCLIMB 1 0\njmp 2f\n.p2align 5\n1:\nCLIMB 2 0\n2:\ncmp %[far], %[y]\njb 1b\njmp 4f\n.p2align 5\n3:\nCLIMB 2 1\n4:\ncmp %[end], %[y]\njb 3b\n.purgem CLIMB\n"
        : [p] "+&r"(p), [y] "+&r"(y), [s] "+&v"(s)
        : [far] "r"(k.row + far), [end] "r"(k.row + end), [n0] "v"(c.n0), [n1] "v"(c.n1), [x0] "v"(c.x0),
          [x1] "v"(c.x1), [z0] "v"(c.z0), [z1] "v"(c.z1), [T] "v"(T),
          [hi] "v"(_mm512_set4_epi32(0x0f0e, 0x0b0a, 0x0706, 0x0302)), [r2] "v"(w16(cpl::RAD * cpl::RAD)),
          [low] "v"(d32(139 << 23)), [two] "v"(_mm512_set1_ps(SS_TWO)), [lim] "v"(_mm512_sub_epi16(c.ab, w16(SEP))),
          [k1] "Yk"((__mmask64)0x3333333333333333), [ok] "Yk"(Side::none(_mm512_subs_epu16(w16(SEP), c.ab))),
          [st] "i"(4 * ST)
        : "memory", "cc", "k2", "k3", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9",
          "xmm10");
#else
    auto add = [&](int r, Side::Tile t) {
      s = _mm512_mask_add_epi16(s, t.k, s, t.t);
      const I y = k.row[r];
      k.row[r] = _mm512_mask_add_epi16(y, t.k, y, t.t);
    };
    for (int r = 0; r < far; r++) add(r, c.one<0>(k.p[0] + r, T));
    for (int r = far; r < end; r++) add(r, c.one<1>(k.p[0] + r, T));
#endif
    k.col[x >> 4] = s;
  }
  int nl = 0, nf = 0;  // live pairs; pairs that fit
  float wide = P.wide;
  I sa = zero, sn = zero;  // sums of o.a and o.n over the line
  // Mask of the live pairs among 16: those whose distance k.r from the fit threshold is under `wide`. A move counts the
  // live pairs that it carries over the threshold.
  auto under = [&](int x) { return _mm512_cmp_ps_mask(_mm512_load_ps(k.r + x), _mm512_set1_ps(wide), _CMP_LT_OQ); };
  // The state of every pair: its sums (ga, gn), whether it fits (value 64, bit 6, of id), and k.r = |o.g| over its
  // count (1e9 in the padding).
  for (int x = 0; x < top; x += 16) {
    const Own o(_mm512_add_epi16(sums(k.row + x), k.col[x >> 4]), 0);
    _mm512_store_ps(k.r + x, _mm512_mask_mul_ps(_mm512_set1_ps(1e9f), _bzhi_u32(0xffff, std::min(m - x, 16)),
                                                _mm512_cvtepi32_ps(_mm512_abs_epi32(o.g)),
                                                ss_rcp(_mm512_cvtepi32_ps(_mm512_madd_epi16(o.n, w16(1))))));
    const __mmask16 in = _bzhi_u32(0xffff, std::min(m - x, 16));
    nf += __builtin_popcount(mask_bits(_kand_mask16(o.fit, in)));
    dpwssd(sa, _mm512_maskz_mov_epi32(in, o.a), w16(1));
    dpwssd(sn, _mm512_maskz_mov_epi32(in, o.n), w16(1));
    st(k.ga + x, o.a);
    st(k.gn + x, o.n);
    nl += __builtin_popcount(mask_bits(under(x)));
    _mm_store_si128((Q*)(k.id + x), _mm_maskz_mov_epi8(o.fit, _mm_set1_epi8(64)));
  }
  // Lowers `wide` until the live pairs fit one vector of 16, or LV lanes where there were more than P.few. Under 1e-3
  // it drops to 0, so that pairs right on the threshold cannot hold the loop.
  for (const int most = nl > P.few ? LV : 16; nl > most;) {
    wide = wide < 1e-3f ? 0 : wide * (.85f * most / nl + .1f);
    nl = 0;
    for (int x = 0; x < top; x += 16) nl += __builtin_popcount(mask_bits(under(x)));
  }
  // What a pair costs, where a fitting pair counts 64: P.pen times the share of the pairs that fit, less what the pair
  // adds to the lDDT of the line (both directions taken as one), weighted by P.aim.
  const float ta = _mm512_reduce_add_epi32(sa), tn = _mm512_reduce_add_epi32(sn), by = P.aim * nf / (ta + 8 * tn + 1);
  k.fit = nf - (P.bar < 32);  // pairs that fit at the start, one less where P.bar < 32
  const F c0 = _mm512_set1_ps((float)P.pen * nf / m), ca = _mm512_set1_ps(-by), cn = _mm512_set1_ps(by * ta / tn);
  // The cost of 16 pairs or cells from their sums a and counts n, saturated to signed bytes.
  auto price = [&](I a, I n) {
    return _mm512_cvtsepi32_epi8(
        _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(a, w16(1))), ca,
                                           _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_madd_epi16(n, w16(1))), cn, c0))));
  };
  nl = 0;
  // Packs the live pairs into k.lp, k.a, k.n and sets the cost k.due of every pair. k.id: lane among the live pairs |
  // not live << 5 | fits << 6.
  for (int x = 0; x < top; x += 16) {
    const __mmask16 on = under(x);
    _mm_store_si128((Q*)(k.due + x), price(ld(k.ga + x), ld(k.gn + x)));
    for (int h = 0; h < 5; h++) st(k.lp[h] + nl, _mm512_maskz_compress_epi32(on, ld(k.p[h] + x)));
    st(k.a + nl, _mm512_maskz_compress_epi32(on, ld(k.ga + x)));
    st(k.n + nl, _mm512_maskz_compress_epi32(on, ld(k.gn + x)));
    _mm_store_si128((Q*)(k.id + x), _mm_or_si128(_mm_load_si128((const Q*)(k.id + x)),
                                                 _mm_mask_expand_epi8(_mm_set1_epi8(32), on,
                                                                      _mm_loadu_si128((const Q*)(TB.one + nl)))));
    nl += __builtin_popcount(mask_bits(on));
  }
  for (int h = 0; h < 5; h++) st(k.lp[h] + nl, zero);
  // Tests the cells beyond the ends, cell j + 1 of an end only where cell j passed. `on` has a bit for each end.
  // got[0]: cells that passed, got[1]: those that also fit; bit 4 * end + j, 16 ends a word.
  uint64_t on = ~0ull, got[2][4] = {};
  for (int j = 0; j < 4 && (on &= _cvtmask64_u64(_mm512_cmpgt_epu8_mask(ld(k.most), _mm512_set1_epi8(j)))); j++) {
    const int nu = __builtin_popcountll(on);
    uint64_t pass = 0, fit = 0;
    st(k.list, _mm512_maskz_compress_epi8(on, ld(TB.one)));
    // Each cell is counted against all pairs of the line.
    for (int i = 0; i < nu; i++) {
      const Side c(k.c[0] + 4 * k.list[i] + j);
      I s = zero;
      for (int x = 0; x < top; x += 16) {
        const auto t = c.many(k.p[0] + x, ST, T);
        s = _mm512_mask_add_epi16(s, t.k, s, t.t);
      }
      k.row[i] = s;
    }
    for (int i = 0; i < nu; i += 16) {
      const Own o(sums(k.row + i), P.low);
      _mm_store_si128((Q*)(k.list + i), price(o.a, o.n));
      pass |= (uint64_t)mask_bits(o.pass) << i;
      fit |= (uint64_t)mask_bits(o.fit) << i;
    }
    st(k.list, _mm512_maskz_expand_epi8(on, ld(k.list)));
    // k.dear[4 * end + j]: the cost of the cell.
    for (int q = 0; q < 2 * nb; q += 16)
      _mm512_mask_storeu_epi8(k.dear + 4 * q + j, 0x1111111111111111,
                              _mm512_cvtepu8_epi32(_mm_load_si128((const Q*)(k.list + q))));
    fit = _pdep_u64(fit & pass, on);
    on = _pdep_u64(pass, on);
    for (int q = 0; q < 4; q++)
      got[0][q] |= _pdep_u64(on >> 16 * q, 0x1111111111111111) << j,
          got[1][q] |= _pdep_u64(fit >> 16 * q, 0x1111111111111111) << j;
  }
  memcpy(k.got, got, sizeof got);
  // The first four pairs are repeated behind the last, as the first block follows the last one.
  memcpy(k.id + m, k.id, 4);
  memcpy(k.due + m, k.due, 4);
  int nt = 1, nx = 0;  // entries for pairs given up (from 1); growing moves
  // Lists the moves: two joints a turn, that is four ends, with four pairs (given up) or four cells (taken) an end, one
  // lane each. The layout of the info word is given above moves().
  for (int g = 0; g < nb; g += 2) {
    // The bytes of p for the four pairs on either side of both joints, put in lane order by TB.turn.
    auto near = [&](const uint8_t* p) {
      uint64_t w[2];
      memcpy(w, p + k.from[g + 1] - 4, 8);
      memcpy(w + 1, p + k.from[g + 2] - 4, 8);
      return _mm_shuffle_epi8(_mm_set_epi64x(w[1], w[0]), _mm_load_si128((const Q*)TB.turn));
    };
    // Running sums of signed bytes within each group of four lanes.
    auto upto = [](Q x) {
      I v = _mm512_cvtepi8_epi32(x);
      v = _mm512_add_epi32(v, _mm512_bslli_epi128(v, 4));
      return _mm512_add_epi32(v, _mm512_bslli_epi128(v, 8));
    };
    const I id = _mm512_cvtepu8_epi32(near(k.id)), len = _mm512_permutexvar_epi32(ld(TB.len), ldu(k.len + g)),
            j = ld(TB.j), gap = _mm512_permutexvar_epi32(_mm512_srli_epi32(ld(TB.four), 1), ldu(k.gap + g));
    // in: lanes of joints that exist; pass, fits: the cells of these ends that passed, that fit; fit: pairs that fit;
    // fix: pairs that fit and are not live, so they fit for sure.
    const uint32_t in = g + 1 < nb ? 0xffff : 0xff, pass = got[0][g >> 3] >> 8 * (g & 7) & in,
                   fits = got[1][g >> 3] >> 8 * (g & 7) & in, fit = mask_bits(_mm512_test_epi32_mask(id, d32(64))),
                   fix = fit & mask_bits(_mm512_test_epi32_mask(id, d32(32)));
    const __mmask16 four = _mm512_cmpeq_epi32_mask(len, d32(MINB));
    // surely fitting pairs that the move gives up
    const I sure = _mm512_popcnt_epi32(_mm512_and_si512(d32(fix), ld(TB.pre)));
    // ends: the block keeps MINB pairs, or has exactly MINB and goes whole. may: such a move may stand alone if it
    // gives up at most one pair that fits for sure, or drops a whole block.
    const uint32_t ends = mask_bits(_mm512_cmpge_epi32_mask(_mm512_sub_epi32(len, j), d32(MINB))) |
                          (mask_bits(four) & 0x8888),
                   may = in & ends & (mask_bits(_mm512_cmplt_epi32_mask(sure, d32(2))) | mask_bits(four));
    // the cell of the opposite end that eats this pair
    const I by = _mm512_add_epi32(gap, _mm512_mask_mov_epi32(j, four, d32(1)));
    // need: entries that are listed, those that may stand alone and those whose pair a passed cell of the opposite end
    // would eat; an entry for j pairs brings those for fewer pairs of the same end.
    uint32_t need =
        may | mask_bits(_mm512_mask_test_epi32_mask(
                  _mm512_cmple_epi32_mask(by, d32(4)),
                  _mm512_srlv_epi32(d32(2 * pass),
                                    _mm512_add_epi32(by, _mm512_slli_epi32(_mm512_xor_si512(ld(TB.four), d32(1)), 2))),
                  d32(1)));
    need |= need >> 1 & 0x7777;
    need |= need >> 2 & 0x3333;
    // own: the gain of giving the pairs up, their summed cost less 64 for each that fits for sure.
    const I own = _mm512_sub_epi32(upto(near(k.due)), _mm512_slli_epi32(sure, 6)),
            info = _mm512_add_epi32(ld(TB.info), d32(g << 8));
    // gone: the bits of the lanes (low six bits of id) of all pairs that the move gives up.
    I gone = _mm512_sllv_epi32(d32(1), _mm512_and_si512(id, d32(63)));
    gone = _mm512_or_si512(gone, _mm512_bslli_epi128(gone, 4));
    gone = _mm512_or_si512(gone, _mm512_bslli_epi128(gone, 8));
    // x: the index of the pair of each lane, wrapped round from the end of the line to its start.
    I x = _mm512_add_epi32(_mm512_permutexvar_epi32(_mm512_srli_epi32(ld(TB.four), 1), ldu(k.from + g + 1)),
                           ld(TB.step[0]));
    x = _mm512_mask_sub_epi32(x, _mm512_cmpge_epi32_mask(x, d32(m)), x, d32(m));
    st(k.cell + nt, _mm512_maskz_compress_epi32(need, x));
    st(k.gone + nt, _mm512_maskz_compress_epi32(need, gone));
    // An entry that may not stand alone gets -OFF, which lies under any gain.
    st(k.info + nt,
       _mm512_maskz_compress_epi32(
           need, _mm512_ternarylogic_epi32(info, _mm512_slli_epi32(_mm512_sub_epi32(d32(4), sure), 13),
                                           _mm512_slli_epi32(_mm512_mask_mov_epi32(d32(-OFF), may, own), 16), 0xfe)));
    // Growing moves. e: pairs of the neighbouring block that the cells eat, the whole block where it has MINB pairs;
    // at: the lane of the opposite end's entry that gives up these e pairs; of(): its value, 0 if nothing is eaten.
    I e = _mm512_max_epi32(_mm512_sub_epi32(j, gap), zero);
    const __mmask16 eats = _mm512_test_epi32_mask(e, e);
    e = _mm512_mask_mov_epi32(e, _kand_mask16(eats, (mask_bits(four) >> 4 & 0x0f0f) | (mask_bits(four) << 4 & 0xf0f0)),
                              d32(4));
    const I at = _mm512_add_epi32(_mm512_slli_epi32(_mm512_xor_si512(ld(TB.four), d32(1)), 2),
                                  _mm512_sub_epi32(e, d32(1))),
            lane = _mm512_and_si512(ld(TB.lane), d32(15));
    auto of = [&](I v) { return _mm512_maskz_permutexvar_epi32(eats, at, v); };
    // more: new cells that fit; gain: 64 each, less the cost of the cells, plus the gain of the pairs eaten; won: 4 +
    // the change in pairs that fit for sure, at most 7.
    const I more = _mm512_popcnt_epi32(_mm512_and_si512(d32(fits), ld(TB.pre))),
            gain = _mm512_add_epi32(
                _mm512_sub_epi32(_mm512_slli_epi32(more, 6), upto(_mm_loadu_si128((const Q*)(k.dear + 8 * g)))),
                of(own)),
            won = _mm512_min_epi32(_mm512_sub_epi32(_mm512_add_epi32(more, d32(4)), of(sure)), d32(7));
    st(k.xc + nx, _mm512_maskz_compress_epi32(pass, _mm512_add_epi32(lane, d32(8 * g))));
    st(k.xg + nx, _mm512_maskz_compress_epi32(pass, of(gone)));
    // k.eat: the index of the listed entry for the pairs that the move eats.
    st(k.eat + nx,
       _mm512_maskz_compress_epi32(pass, of(_mm512_maskz_expand_epi32(need, _mm512_add_epi32(lane, d32(nt))))));
    st(k.xi + nx, _mm512_maskz_compress_epi32(
                      pass, _mm512_ternarylogic_epi32(_mm512_ternarylogic_epi32(info, d32(128), e, 0xfe),
                                                      _mm512_slli_epi32(won, 13), _mm512_slli_epi32(gain, 16), 0xfe)));
    nt += __builtin_popcount(need);
    nx += __builtin_popcount(pass);
  }
  nx += nt;  // growing moves are numbered nt .. nx - 1
  // One or two vectors of live pairs. Without any move the line stays.
  if (!(nl > 16 ? moves<2>(k, P, nb, nl, nt, nx, out) : moves<1>(k, P, nb, nl, nt, nx, out))) return 0;
  int no = 0;
  memset(k.fresh, 0, sizeof k.fresh);
  m = 0;
  // Sets n bits (at most four) of k.fresh from bit `at` on; bit i stands for pair i of the new line.
  auto mark = [&](int at, int n) {
    const unsigned __int128 x = (unsigned __int128)_bzhi_u32(15, n) << (at & 63);
    k.fresh[at >> 6] |= x;
    k.fresh[(at >> 6) + 1] |= x >> 64;
  };
  // Marks the new pairs (k.has[3]: at the start of a block, k.has[4]: at its end), joins blocks that now touch on one
  // diagonal and drops empty ones.
  for (int g = 0; g < nb; g++) {
    const Blk x = out[g];
    Blk& y = out[no - 1];
    if (k.has[3][g] | k.has[4][g]) mark(m, k.has[3][g]), mark(m + x.n - k.has[4][g], k.has[4][g]);
    m += x.n;
    if (no && y.a + y.n == x.a && y.b + y.n == x.b) y.n += x.n;
    else out[no] = x, no += x.n > 0;
  }
  return no;
}
#endif
}  // namespace climb

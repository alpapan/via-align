// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// aln_dp.h: the dynamic-programming matrix of the gapped local alignment: the striped copy of the columns, the
// declaration of the vector kernel, and the traceback. Included by aln.cpp only, which describes the methods and cites
// their papers.
// A matrix row has n segments of 32 cells of 16 bits; segment s, lane w holds column w * n + s.
// Cells lie on a ramp: cell (i, j) stores its score plus (i + j) * ge plus a base, so a gap keeps its stored value as
// it grows.
// A row of H holds the cells without the gap that crosses lanes, then one vector with that gap as it enters each lane;
// the true value of a cell is the larger of the two.
// All cells of a group of KG rows are lowered by one common amount, so that they fit unsigned 16 bits.

#pragma once
#include "common.h"

enum { LN = 32 };  // 16-bit lanes of a vector, cells of a segment

enum { NG = ZG, SEG = 2 * NG * 64 };  // planes of Chain::zp; bytes of a segment of the striped copy

enum { KG = 6 };  // rows that are scored together and share one floor

enum { SH = 8 };  // one cell unit is 256 (1 << SH) units of the raw sums

enum { LB = 5, PADX = 31, TOP = 64 * NG };  // bits of a letter; letter of a padding column; 4*NG*64*64 >> SH

enum { QB = NG * KG * 4 };  // bytes of a group of rows in Job::q

enum { MAXJ = 4 };  // most inserts of a chain that may be stepped over

// Rows of the work buffer Job::W: gaps down, the lowered row, scores of 2 * KG rows, gaps before inserts.
enum { WORK = 2 + 2 * KG + MAXJ };

// Integer parameters of the matrix. bias: added to the raw sums; o: cost of the first residue of a gap less ge; ge:
// cost of each gap residue (slope of the ramp); base: floor of cell (0, 0); T: cost of starting a new hit; most: number
// of rows after which the ramp is taken off.
struct IPar {
  int bias, o, ge, base, T, most;
  float unit;
};

// A likely insert that a gap may step over at a fixed price: c and e are its first and last residue.
struct Step {
  int c, e, price;
};

// All that the kernel and the traceback need for one matrix: rows (one chain), striped columns (the other), buffers.
struct Job {
  const char* q;  // rows by groups: for each plane KG words of 32 bits
  int nr;  // number of rows
  const char *tl, *prof;  // striped columns; their scores by letter
  int nc, n, lds;  // columns; segments; bytes of a row of prof
  IPar P;
  int ld;  // vectors in a row of H
  uint16_t* H;  // (nr + 1) matrix rows, row 0 = zeros
  uint16_t* W;  // work buffer: WORK * (n + 1) vectors
  uint16_t* G;  // by group, from vector 1: largest gaps leaving lanes, over floor
  const uint16_t* at;  // offset of each column within a row, see places()
  const int32_t *rc, *let;  // by row: start value of the sums; byte offset into prof
  int *low, *Z;  // by group: amount its cells were lowered by; its floor
  uint32_t from;  // first row + 1 | (first column + 1) << 16
  int turn;  // 16 if the rows are those of chain B, else 0
  int nrj, ncj;  // number of entries in rj, cj
  Step rj[MAXJ], cj[MAXJ];  // inserts of the rows, of the columns
};

// The vector kernel that fills the matrix (aln_k.cpp). rose tells whether groups were lowered, so that J.low and J.Z
// apply.
int dp_simd(const Job& J, bool& rose);
#define INL static inline __attribute__((always_inline))
typedef const char* cp;
typedef __m512i V;

INL V ld(cp p) { return _mm512_load_si512(p); }

INL void st(char* p, V v) { _mm512_store_si512(p, v); }

INL V all16(int x) { return _mm512_set1_epi16((short)x); }

INL V vmax(V a, V b) { return _mm512_max_epu16(a, b); }

INL V vadd(V a, V b) { return _mm512_add_epi16(a, b); }

INL V vsub(V a, V b) { return _mm512_sub_epi16(a, b); }

// The largest of 32 lanes, all of which must be >= 0 as signed 16-bit values.
INL int top16(V m) {
  const __m256i a = _mm256_max_epi16(_mm512_castsi512_si256(m), _mm512_extracti64x4_epi64(m, 1));
  const __m128i b = _mm_max_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
  return (uint16_t)~_mm_cvtsi128_si32(_mm_minpos_epu16(_mm_xor_si128(b, _mm_set1_epi32(-1))));
}

INL unsigned mask_bits32(__mmask32 k) { return _cvtmask32_u32(k); }

// The lane numbers 0 .. 31 as 16-bit values.
INL V lanes() {
  return _mm512_cvtepu8_epi16(
      _mm256_setr_epi64x(0x0706050403020100, 0x0f0e0d0c0b0a0908, 0x1716151413121110, 0x1f1e1d1c1b1a1918));
}

#ifndef ALN_KERNEL
// Where k is set, replaces the 32-bit index x by the word it selects from the 32 words of a and b. The assembly form
// keeps the compiler from copying and spilling x.
INL void pick2(V& x, V a, __mmask16 k, V b) {
#if SS_NATIVE
  asm volatile("vpermi2d %3, %1, %0%{%2%}" : "+v"(x) : "v"(a), "Yk"(k), "v"(b));
#else
  x = _mm512_mask2_permutex2var_epi32(a, x, k, b);
#endif
}

// Striped copy of m residues of the planes at z (zld bytes apart) for S segments from s on, which share the loads: for
// each plane a segment gets two vectors of 16 words. The last plane holds a letter (low LB bits) and a term per
// residue; these are left in the first two rows of prof for stripe().
template <int S> INL void stripes(cp z, ptrdiff_t zld, int m, int n, int s, char* out, char* prof, ptrdiff_t lds) {
  const V up = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), w = _mm512_set1_epi32(32),
          lo = vadd(lanes(), lanes());
  V x[S][NG + 1], y[S], j[S];
  uint32_t in[S];
  for (int u = 0; u < S; u++) {
    // j: residue index of lanes 0..15 of the segment; in: bit w is set where lane w holds a real column (< m).
    j[u] = _mm512_add_epi32(_mm512_mullo_epi32(up, _mm512_set1_epi32(n)), _mm512_set1_epi32(s + u));
    in[u] = mask_bits32(_mm512_cmplt_epu16_mask(vadd(_mm512_mullo_epi16(lanes(), all16(n)), all16(s + u)), all16(m)));
  }
  // h selects lanes 0..15 or 16..31; the second half starts 16 * n residues (64 * n bytes) further on.
#pragma GCC unroll 2
  for (int h = 0; h < 2; h++) {
    V left[S];
    cp p = z + 64 * h * n;
    for (int u = 0; u < S; u++) {
      // x starts as the index and is overwritten once by its word. Padding lanes hold bytes of 64 (0x40404040), which
      // as an index never falls under 32, so they stay as they are.
      left[u] = _mm512_mask_mov_epi32(_mm512_set1_epi8(64), in[u] >> 16 * h, j[u]);
      for (V& v : x[u]) v = left[u];
    }
    // Pass over the plane 32 words at a time; a lane picks its word when its remaining index falls under 32.
    for (int t = 0; t < n; t += 2, p += 128) {
      __mmask16 k[S];
      cp r = p;
      for (int u = 0; u < S; u++) k[u] = _mm512_cmplt_epu32_mask(left[u], w), left[u] = _mm512_sub_epi32(left[u], w);
#pragma GCC unroll 32
      for (int g = 0; g <= NG; g++, r += zld) {
        const V a = _mm512_loadu_si512(r), b = _mm512_loadu_si512(r + 64);
        for (int u = 0; u < S; u++) pick2(x[u][g], a, k[u], b);
      }
    }
    for (int u = 0; u < S; u++)
      for (int g = 0; g < NG; g++) st(out + SEG * (s + u) + 128 * g + 64 * h, x[u][g]);
    if (!h)
      for (int u = 0; u < S; u++) y[u] = x[u][NG];
  }
#pragma GCC unroll 2
  for (int u = 0; u < S; u++) {
    // Low 16-bit halves of the last plane's words, both halves of lanes joined: letters (PADX in the padding) to row 0
    // of prof, words shifted right by LB to row 1, with a fixed negative term in the padding.
    st(prof + 64 * (s + u), _mm512_mask_mov_epi16(all16(PADX), in[u], _mm512_permutex2var_epi16(y[u], lo, x[u][NG])));
    st(prof + 64 * (s + u) + lds, _mm512_mask_mov_epi16(all16(-32 * NG << (SH - LB)), in[u],
                                                        _mm512_permutex2var_epi16(_mm512_srai_epi32(y[u], LB), lo,
                                                                                  _mm512_srai_epi32(x[u][NG], LB))));
  }
}

// Makes the striped copy of all n segments in out, and prof: one row of lds bytes per letter, holding for each column
// the score of tabs for (row letter, column letter) plus the term of the column, in cell units.
static void stripe(cp z, ptrdiff_t zld, int m, int n, char* out, const int16_t* tabs, char* prof, ptrdiff_t lds) {
  // two segments at a time
  for (int s = 1; s < n; s += 2) stripes<2>(z, zld, m, n, s - 1, out, prof, lds);
  for (int s = n & ~1; s < n; s++) stripes<1>(z, zld, m, n, s, out, prof, lds);
  for (int s = 0; s < n; s++, prof += 64) {
    const V a = ld(prof), c = ld(prof + lds);
    char* o = prof;
#pragma GCC unroll 32
    for (int y = 0; y < NAA; y++, o += lds)
      st(o, _mm512_srai_epi16(vadd(_mm512_permutexvar_epi16(a, ld((cp)tabs + 64 * y)), c), SH - LB));
  }
}

// Lays the nr rows out by groups of KG in q (for each plane KG words), and fills for each row rc (term of the last
// plane plus bias, the start of its sums) and let (offset of its letter's row in prof). Rows past nr get rc = bias and
// let = 0; their words in q are whatever lies behind the planes.
static void group_rows(cp z, ptrdiff_t zld, int nr, int bias, int lds, char* q, int32_t* rc, int32_t* let) {
  for (int i = 0; i < nr + KG; i += KG, q += QB)
#pragma GCC unroll 16
    for (int g = 0; g < NG; g++)
      _mm256_storeu_si256((__m256i*)(q + 4 * KG * g), _mm256_loadu_si256((const __m256i*)(z + g * zld + 4 * i)));
  const V m = _mm512_set1_epi32(PADX);
  for (int i = 0; i <= nr + KG; i += 16) {
    const V x = _mm512_maskz_loadu_epi32(_bzhi_u32(~0u, std::clamp(nr - i, 0, 16)), z + NG * zld + 4 * i);
    _mm512_storeu_si512(rc + i, _mm512_add_epi32(_mm512_andnot_si512(m, x), _mm512_set1_epi32(bias)));
    _mm512_storeu_si512(let + i, _mm512_mullo_epi32(_mm512_and_si512(m, x), _mm512_set1_epi32(lds)));
  }
}

// First column j of a striped row whose stored value equals v + j * ge; LN * n if there is none.
static inline int find_in_row(const uint16_t* row, int n, int v, int ge) {
  int best = LN * n;
  V x = vadd(_mm512_mullo_epi16(lanes(), all16(n * ge)), all16(v));
  for (int s = 0; s < n; s++, x = vadd(x, all16(ge)))
    best = std::min<int>(best, _tzcnt_u32(mask_bits32(_mm512_cmpeq_epi16_mask(x, ((const V*)row)[s]))) * n + s);
  return best;
}

// Fills o[column] = offset of the column in a striped row (segment * 32 + lane). A store may write beyond its lane's
// stretch; a later store sets that right, hence the falling order of s.
static inline void places(int n, uint16_t* o) {
  for (int s = (n - 1) & ~15; s >= 0; s -= 16) {
    __m256i x = _mm256_slli_epi16(_mm512_castsi512_si256(vadd(lanes(), all16(s))), 5);
#pragma GCC unroll 8
    for (int w = 0; w < LN; w++, x = _mm256_add_epi16(x, _mm256_set1_epi16(1)))
      _mm256_storeu_si256((__m256i*)(o + w * n + s), x);
  }
}

// Finds the best cell: returns its score over the last floor and sets its row (the first one on ties). top: the largest
// gap that left a lane, over the floor at the head of the lane. The cells of a lane are raised to the ramp of its last
// cell, for which headroom is left in the 16 bits. Rows past the last read the memory behind them and count nothing.
static inline int best_cell(const Job& J, bool rose, int top, int& row) {
  const int n = J.n, ge = J.P.ge, last = rose ? J.Z[(J.nr - 1) / KG] : 0;
  const V step = all16(ge), ramp = _mm512_mullo_epi16(lanes(), all16(n * ge));
  const ptrdiff_t d = 64l * J.ld;
  V best = _mm512_setzero_si512(), at = best;
  for (int g = 0, i = 0; i < J.nr; g++, i += KG) {
    // Skip a group in which no lane's entry of G reaches top, adjusted by the ramp of a lane and the group's floor.
    if (!mask_bits32(_mm512_cmpge_epi16_mask(ld((cp)J.G + 64 * (g + 1)),
                                             all16(std::min(top - (n - 1) * ge + (rose ? last - J.Z[g] : 0), 32767)))))
      continue;
    const int off = J.P.base + last - (rose ? J.low[g] : 0) + (n - 1 + i) * ge;
    V m[KG] = {}, c = all16((n - 1) * ge);
    cp p = (cp)J.H + (i + 1) * d;
    for (int s = 0; s < n; s++, p += 64, c = vsub(c, step))
#pragma GCC unroll 8
      for (int r = 0; r < KG; r++) m[r] = vmax(m[r], vadd(c, ld(p + r * d)));
#pragma GCC unroll 8
    for (int r = 0; r < KG; r++) {
      // Take off ramp, base and lowering with saturation; 65535 zeroes the rows past the last.
      const V x =
          _mm512_subs_epu16(m[r], _mm512_adds_epu16(ramp, all16(i + r < J.nr ? std::min(off + r * ge, 65535) : 65535)));
      at = _mm512_mask_mov_epi16(at, _mm512_cmpgt_epu16_mask(x, best), all16(i + r));
      best = vmax(best, x);
    }
  }
  const int v = top16(best);
  row = 32767 - top16(_mm512_maskz_sub_epi16(_mm512_cmpeq_epi16_mask(best, all16(v)), all16(32767), at));
  return v;
}

// The nearest last residue of an insert at or before `at`, or -1.
static inline int last_end(const Step* q, int n, int at) {
  int x = -1;
  for (int k = 0; k < n; k++)
    if (q[k].e <= at) x = std::max(x, q[k].e);
  return x;
}

// A gap of value h stands at residue `at`: returns the residue before its first one, or -1 if no start is found, trying
// steps over the inserts q[0..n). cell(x) gives the cell at residue x. On success h is the value of that cell and nj
// has counted the inserts stepped over. The cells that a gap passes are never lower than the gap.
template <class F> static int origin(const Step* q, int n, const IPar& P, int at, int& h, int& nj, const F& cell) {
  for (; at > 0; at--) {
    for (int k = 0; k < n; k++)
      if (q[k].e == at) {
        int y = h + q[k].price - (at - q[k].c) * P.ge;
        if (cell(q[k].c) < y) continue;
        const int x = origin(q, n, P, q[k].c, y, nj, cell);
        if (x >= 0) {
          h = y;
          nj++;
          return x;
        }
      }
    const int x = cell(at - 1);
    if (x == h + P.o) {
      h = x;
      return at - 1;
    }
    if (x < h) break;
  }
  return -1;
}

// Traceback from the best cell of row i. A cell can end a gap only if the cell above or to its left is not lower, if
// the gap that crosses lanes gives its value, or if an insert ends there; else, or if no start of a gap is found, the
// step is diagonal. ANY: handles inserts and lowered cells. Blocks are stored downwards from blk; returns their number.
// sc: on entry the score over the last floor, on return over the floor at the start. nj counts inserts.
template <bool ANY>
static __attribute__((noinline)) int trace(const Job& J, bool rose, int i, int& sc, int& nj, Blk* blk) {
  const int n = J.n, ge = J.P.ge;
  const ptrdiff_t m = J.ld * LN, c0 = n * LN;
  const IPar& P = J.P;
  auto Z = [&](int i) { return ANY && rose ? J.Z[i / KG] : 0; };
  auto low = [&](int i) { return ANY && rose ? J.low[i / KG] : 0; };  // row -1 counts to the first group

  // A cell: r is its matrix row, o points to the offset of its column in J.at.
  struct At {
    const uint16_t *r, *o;
  };

  auto at = [&](int i, int j) { return At{J.H + (i + 1) * m, J.at + j}; };
  auto before = [](At a) { return At{a.r, a.o - 1}; };
  auto above = [&](At a) { return At{a.r - m, a.o}; };
  auto own = [](At a) -> int { return a.r[*a.o]; };  // stored cell, without the gap across lanes
  auto in = [&](At a) -> int { return a.r[c0 + *a.o % LN]; };  // the gap that enters the lane of the cell
  auto cell = [&](At a) { return std::max(own(a), in(a)); };
  sc += Z(J.nr - 1);
  int j = find_in_row(J.H + (size_t)(i + 1) * m, n, P.base + sc + i * ge - low(i), ge);
  if (j >= J.nc) return 0;  // not expected; guards against a cell not found
  // fl: ramp at (i, j); h: the cell; both not lowered
  int fl = P.base + (i + j) * ge, h = fl + sc, run = 0, nb = 0, floor_;
  At a = at(i, j);
  // Ends the running block at (i, j). Row and column are packed into the halves of one word; the rotation by J.turn
  // swaps them if the rows are those of B.
  auto close = [&] {
    if (run) {
      const uint32_t x = __rold(J.from + i + j * 0x10000u, J.turn);
      blk[-++nb] = Blk{(uint16_t)x, (uint16_t)(x >> 16), (uint16_t)run};
    }
    run = 0;
  };
  // Invariant at the top of the loop: h is the value of cell (i, j), not lowered, and lies over its floor.
  for (;;) {
    const int d = low(i), z = (floor_ = Z(i)) - d;
    // room: diagonal steps that may be taken by the fast loop, without meeting the first column, the end of an insert
    // or a change of group; 0 if the gap that enters the lane gives the cell.
    int room = in(a) + d >= h ? 0 : j;
    if (ANY) room = std::min({room, i - last_end(J.rj, J.nrj, i), j - last_end(J.cj, J.ncj, j), rose ? i % KG : j});
    int left = room, t = 0;
    h -= d;
    while (left) {  // diagonal steps within a group, on lowered values
      const At b = before(a);
      if (std::max(own(above(a)), own(b)) >= h) break;
      a = above(b);
      h = own(a);
      t = in(a);
      left--;
      fl -= 2 * ge;
      if (t >= h || h <= fl + z) break;
    }
    run += room - left;
    i -= room - left;
    j -= room - left;
    h = std::max(h, t) + d;
    if (h <= fl + floor_) break;
    const At b = before(a);
    // Look for the start of a gap, first along the row, then up the column: a cell that exceeds h by exactly P.o. The
    // search ends at a cell lower than h.
    if (!ANY) {
      At c = b, u = above(a);
      int g = 1;
      const int want = h + P.o;
      for (; g <= j; g++, c = before(c)) {
        const int x = cell(c);
        if (x == want) goto along;
        if (x < h) break;
      }
      for (g = 1;; g++, u = above(u)) {
        const int y = own(u);
        if (y == want) goto down;
        if (y < h) goto step;
      }
    along:
      close();
      h = want;
      j -= g;
      a = c;
      fl -= g * ge;
      continue;
    down:
      close();
      h = want;
      i -= g;
      a = u;
      fl -= g * ge;
      continue;
    } else {
      // The same with inserts and lowered groups, through origin().
      int x = origin(J.cj, J.ncj, P, j, h, nj, [&](int y) { return cell(at(i, y)) + d; });
      if (x >= 0) {
        close();
        fl -= (j - x) * ge;
        a = at(i, j = x);
        continue;
      }
      x = origin(J.rj, J.nrj, P, i, h, nj, [&](int y) { return own(at(y, j)) + low(y); });
      if (x >= 0) {
        close();
        fl -= (i - x) * ge;
        a = at(i = x, j);
        continue;
      }
    }
  step:
    run++;
    i--;
    j--;
    a = above(b);
    fl -= 2 * ge;
    if (j < 0 || (h = cell(a) + low(i)) <= fl + floor_) break;
  }
  close();
  sc -= floor_;
  return nb;
}
#endif

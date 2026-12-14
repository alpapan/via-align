// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// band2.h: the banded alignment of band.h in 256-bit registers, with the same cells, traceback and result.
// As there, three products take the place of four (Winograd 1980). Included by band.h only.
// The sums of products are kept in 16 bits: they are correct modulo 65,536, and fits() checks from the lengths of the
// rows (Cauchy-Schwarz) that they span no more than that; otherwise band.h handles the pair.
// Even lanes and odd lanes are a vector each, so that most steps from lane to lane need no shuffle. Lanes above LASTL
// hold arbitrary values: LASTL keeps its own gap, which in band.h goes round through them.

#pragma once
typedef __m256i Y;

#if !S128_SSE2
// Layout of the prepared columns: each unit of UNIT2 columns has a block of ALL2 bytes, made of arrays of P2 bytes. An
// array holds a 16-bit word for every fourth column of the unit and then of the next unit, so that no vector load
// crosses a cache line.
enum {
  CAP2 = 1024,  // columns held at once
  UNIT2 = 64,  // columns of a unit
  P2 = 64,  // bytes of one array in a block
  OA = 4 * NG * P2,  // offset of the arrays A (those of M start at 0)
  OB = 2 * OA,  // offset of the arrays B
  OS = 3 * OA,  // offset of the start values of the sums
  OD = OS + 2 * P2,  // offset of what B adds to the start values
  OL = OD + 2 * P2,  // offset of the letter scores, four arrays a letter
  ALL2 = OL + 4 * (NAA + 1) * P2,  // bytes of a block
  PADH = 0xfa,  // high byte of a letter score in padding
  PADV = PADH * 256 - 65536  // letter score in padding, as a signed 16-bit value
};
#endif

enum { RMAX = 4096 };  // limit on how far a residue's term R (side()) lies off its middle

enum { MID2 = -48 * 128 };  // centre of the sums within 16 bits; the result does not depend on it
#if SS_AVX2
// Empty asm that makes the compiler hold x in a vector register at this point (AVX2 build only).
#define BD_PIN(x) asm volatile("" : "+x"(x))
#else
#define BD_PIN(x)
#endif
// Short names for 256-bit intrinsics: aligned and unaligned load, aligned store, broadcasts, 16-bit add and subtract,
// unsigned 16-bit maximum, mask of the sign bits of the bytes.
INL Y yl(const void* p) { return _mm256_load_si256((const Y*)p); }

INL Y yu(const void* p) { return _mm256_loadu_si256((const Y*)p); }

INL void ys(void* p, Y v) { _mm256_store_si256((Y*)p, v); }

INL Y y16(int x) { return _mm256_set1_epi16((short)x); }

INL Y y32(int x) { return _mm256_set1_epi32(x); }

INL Y ya(Y a, Y b) { return _mm256_add_epi16(a, b); }

INL Y yd(Y a, Y b) { return _mm256_sub_epi16(a, b); }

INL Y ym(Y a, Y b) { return _mm256_max_epu16(a, b); }

INL uint32_t bits(Y a) { return _mm256_movemask_epi8(a); }

#if S128_SSE2
#include "band_sse2.h"
#else
// NF rows of LN words, filled by floors<true>() of band.h.
alignas(64) static uint16_t FL2[NF][LN];

// Scores of letter a with letters 0..15 and 16..31, as two 16-byte tables for byte shuffles: TAB less PADS plus a
// constant offset (init2); entries from NAA on are 0.
alignas(32) static uint8_t TAB2[NAA][2][16];
#endif

// g_two: this form may be used; g_odd: what odd columns add; g_pairs: the most that ChCache::one of two chains may sum
// to; g_rest: the term of two rows without the rows' own terms.
static int g_two, g_odd, g_pairs, g_rest;
#if !S128_SSE2

// Position of lane a in its row: even lanes take words 0..15, odd lanes words 16..31.
INL int spot(long a) { return (a & 1) * 16 + (a >> 1); }
#endif

// Builds TAB2 and the constants above from those of band.h. g_two is set only if all byte and word ranges on which this
// form relies hold.
static void init2() {
  int lo = 0, hi = 0;
  for (int a = 0; a < NAA; a++)
    for (int x = 0; x < NAA; x++)
      lo = std::min(lo, TAB[a][x ^ PADX] - PADS), hi = std::max(hi, TAB[a][x ^ PADX] - PADS);
  const int both = 256 + MID2 / 128 + g_top, even = both / 2;
  g_odd = both - 2 * even;
#if S128_SSE2
  init1(even, even + g_odd - 256);
#else
  for (int a = 0; a < NAA; a++)
    for (int x = 0; x < 32; x++) TAB2[a][x >> 4][x & 15] = x < NAA ? TAB[a][x ^ PADX] - PADS + even : 0;
  g_made<true> = 0;
  if (G.nthreads > 1) floors<true>(FL2, NF);
#endif
  g_rest = 2 * g_b - 64 - ((2048 + g_top) << 7) + 131072;
  // Chosen so that a block of one cell with padding and one cell without (three real pairs and one with padding) earns
  // nothing.
  g_pairs = std::min(21000, ((g_go - 5 - (((RMAX + g_b) >> 7) - MID + hi + PADS)) / 3 + MID - hi) * 128 - g_b - 1);
  g_two = even + lo - RMAX / 128 >= 0 && even + 1 + hi + RMAX / 128 < 256 && g_go < 1024;
}

// Writes one 32-bit word for each residue lo..hi of c to w. Bits 0-15: where the sums of its column start, with the
// letter in the low 5 bits; bits 16-23: what its column adds to the score; bits 24-31: 128 + what is taken from the row
// of cells that begins here. Also sets the bounds on the sums: c.up and c.dn (the chain as rows, upwards and
// downwards), c.half (as columns), c.one (a single pair).
static __attribute__((noinline)) void side(ChCache& c, int lo, int hi, int32_t* w) {
  static thread_local Buf b;
  int32_t *n = b.get<int32_t>(2 * (hi - lo + 32)) - lo, *r = n + (hi - lo + 32);
  const Y one = y16(1);
  Y bad = y32(0);
  // First pass, eight residues at a time: n[i] = half the squared length of the row about 64, rounded up; r[i] = R.
  for (int i = lo; i <= hi; i += 8) {
    cp z = c.z + 4 * i;
    Y q = y32(0), s = q;
    const Y in = _mm256_cmpgt_epi32(y32(hi - i), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    for (int g = 0; g < NG; g += 2, z += 2 * c.ld) {
      const Y x = yu(z), y = yu(z + c.ld);
      q = _mm256_add_epi32(q, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(x, x), one),
                                               _mm256_madd_epi16(_mm256_maddubs_epi16(y, y), one)));
      s = ya(s, _mm256_maddubs_epi16(_mm256_add_epi8(x, y), _mm256_set1_epi8(1)));
      // The spare byte, the first of plane 0, must hold 64.
      if (!g)
        bad = _mm256_or_si256(bad, _mm256_and_si256(in, _mm256_and_si256(_mm256_xor_si256(x, y32(64)), y32(255))));
    }
    // R is the residue's own term about its middle; h = R >> 7 goes to the score of the column, the rest stays in the
    // start value. A letter code of NAA or more, or |R| >= RMAX, marks the chain as bad.
    const Y t = yu(z), l = _mm256_and_si256(t, y32(PADX)), sum = _mm256_madd_epi16(s, y16(64)),
            R = _mm256_sub_epi32(_mm256_add_epi32(_mm256_sub_epi32(t, l), sum), y32(65536)),
            h = _mm256_srai_epi32(R, 7);
    bad = _mm256_or_si256(
        bad, _mm256_and_si256(in, _mm256_or_si256(_mm256_cmpgt_epi32(l, y32(NAA - 1)),
                                                  _mm256_cmpgt_epi32(_mm256_abs_epi32(R), y32(RMAX - 1)))));
    _mm256_storeu_si256(
        (Y*)(n + i),
        _mm256_and_si256(
            in, _mm256_srli_epi32(_mm256_add_epi32(_mm256_sub_epi32(q, _mm256_add_epi32(sum, sum)), y32(131073)), 1)));
    _mm256_storeu_si256((Y*)(r + i), R);
    _mm256_storeu_si256((Y*)(w + i),
                        _mm256_or_si256(_mm256_and_si256(_mm256_sub_epi32(t, _mm256_slli_epi32(h, 7)), y32(0xffff)),
                                        _mm256_slli_epi32(_mm256_and_si256(h, y32(255)), 16)));
  }
  // Second pass, over each residue and its successor: t, which must lie in 0..127, is what is taken from the row of
  // cells that begins at i; the maxima bound the sums.
  Y up = y32(0), dn = up, half = up, most = up;
  _mm256_storeu_si256((Y*)(n + hi + 1), up);
  for (int i = lo; i < hi; i += 8) {
    const Y at = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), in = _mm256_cmpgt_epi32(y32(hi - 1 - i), at), a = yu(n + i),
            R = yu(r + i), two = _mm256_add_epi32(a, yu(n + i + 1));
    const Y t = _mm256_and_si256(
                in, _mm256_srai_epi32(_mm256_sub_epi32(y32(127 - g_rest), _mm256_add_epi32(R, yu(r + i + 1))), 7)),
            u = _mm256_slli_epi32(t, 7);
    bad = _mm256_or_si256(bad, _mm256_andnot_si256(y32(127), t));
    up = _mm256_max_epi32(up, _mm256_and_si256(in, _mm256_sub_epi32(two, u)));
    dn = _mm256_max_epi32(dn, _mm256_add_epi32(two, u));
    half = _mm256_max_epi32(half, two);
    most = _mm256_max_epi32(most, _mm256_and_si256(_mm256_cmpgt_epi32(y32(hi - i), at), _mm256_add_epi32(a, R)));
    _mm256_storeu_si256((Y*)(w + i), _mm256_or_si256(yu(w + i), _mm256_slli_epi32(_mm256_or_si256(t, y32(128)), 24)));
  }
  auto top = [](Y x) {
    alignas(32) int32_t o[8];
    ys(o, x);
    return *std::max_element(o, o + 8);
  };
  c.up = top(up);
  c.dn = top(dn);
  c.one = top(most);
  // Any value out of range makes half so large that fits() fails for this chain.
  c.half = _mm256_testz_si256(bad, bad) ? top(half) : 1 << 20;
}

// Runs when a chain is first met: computes side() once for the whole chain (g_cache[c.top]) and copies the bounds and
// the pointer to c. The pointer is stored last, with release order, so a reader that sees it sees the bounds.
static __attribute__((noinline, cold)) void side_of(ChCache& c) {
  ChCache& t = g_cache[c.top];
  const int32_t* w = __atomic_load_n(&t.side, __ATOMIC_ACQUIRE);
  ChCache u = t;
  if (!w) {
    // The extra room lets whole vectors and units be read past the end.
    int32_t* p = (int32_t*)spent.get(4 * (t.L + 16), 4 * UNIT2 + 64);
    side(u, 0, t.L, p);
    w = p;
    if (&t != &c)
      t.up = u.up, t.dn = u.dn, t.half = u.half, t.one = u.one, __atomic_store_n(&t.side, w, __ATOMIC_RELEASE);
  }
  c.up = u.up;
  c.dn = u.dn;
  c.half = u.half;
  c.one = u.one;
  __atomic_store_n(&c.side, w, __ATOMIC_RELEASE);
}

// True if the pair, A as rows and B as columns, can be aligned here: the sums stay within 16 bits and single pairs
// within g_pairs. Computes the side words of either chain on first use.
INL bool fits(const ChCache& A, const ChCache& B) {
  for (const ChCache* c : {&A, &B})
    if (__builtin_expect(!__atomic_load_n(&c->side, __ATOMIC_ACQUIRE), 0)) side_of(*(ChCache*)c);
  return (A.up + B.half + 256 - MID2 < 32768) & (A.dn + B.half + MID2 <= 32768) & (A.half + B.half <= 35000) &
         (A.one + B.one <= g_pairs);
}

#if !S128_SSE2
// Transposes eight vectors of eight residues with two 16-bit words each (64 residues): o[k] holds word k & 1 of
// residues k / 2, k / 2 + 4, ..., k / 2 + 60.
INL void turn8(const Y* x, Y* o) {
  Y a[8], b[8];
#pragma GCC unroll 4
  for (int m = 0; m < 4; m++)
    a[2 * m] = _mm256_permute2x128_si256(x[m], x[m + 4], 0x20),
          a[2 * m + 1] = _mm256_permute2x128_si256(x[m], x[m + 4], 0x31);
#pragma GCC unroll 4
  for (int m = 0; m < 8; m += 2)
    b[m / 2] = _mm256_unpacklo_epi16(a[m], a[m + 1]), b[m / 2 + 4] = _mm256_unpackhi_epi16(a[m], a[m + 1]);
#pragma GCC unroll 4
  for (int m = 0; m < 8; m += 2)
    a[m / 4 * 4 + m / 2 % 2] = _mm256_unpacklo_epi32(b[m], b[m + 1]),
                          a[m / 4 * 4 + m / 2 % 2 + 2] = _mm256_unpackhi_epi32(b[m], b[m + 1]);
#pragma GCC unroll 4
  for (int m = 0; m < 8; m += 2)
    o[m] = _mm256_unpacklo_epi64(a[m], a[m + 1]), o[m + 1] = _mm256_unpackhi_epi64(a[m], a[m + 1]);
}

// Stores v in its array and again in the second half of the same array of the block before, which holds the words of
// the next unit.
INL void twice(char* p, Y v) {
  ys(p, v);
  ys(p + 32 - ALL2, v);
}

// The prepared columns of one chain, a block for each unit. `before` takes the second copy that twice() writes for the
// first unit.
struct Cols2 {
  alignas(64) char before[ALL2], z[CAP2 / UNIT2 + 1][ALL2];
  const ChCache* of;
  int c0;
  uint32_t have, pads;
};

// Fills the blocks at `to` for the units named by the bits of todo (bit u: columns c0 + UNIT2 * u on) of chain c. For
// columns a, b, c of a cell it stores b - 64 (M), b - a (A) and c - b (B) by pairs of bytes, even cells and odd cells
// apart; then the start values and the score of each letter with each column. A unit whose bit in `real` is clear is
// padding: only its letter scores are set, to PADV.
static __attribute__((noinline)) void planes2(const ChCache& c, int c0, uint32_t todo, uint32_t real, char* to) {
  const long ld = c.ld;
  for (; todo; todo &= todo - 1) {
    const int j = c0 + UNIT2 * _tzcnt_u32(todo);
    char* o = to + (j - c0) / UNIT2 * ALL2;
    Y x[8], t[8];
    if (!(real & todo & -todo)) {
      for (int k = 0; k < 4 * NAA; k++) twice(o + OL + k * P2, y16(PADV));
      continue;
    }
    cp z = c.z + 4 * j;
    for (int g = 0; g < NG; g++, z += ld) {
      // Differences of neighbouring columns: those that start at an even column go to A, the others to B.
#pragma GCC unroll 8
      for (int m = 0; m < 8; m++) x[m] = _mm256_sub_epi8(yu(z + 32 * m + 4), yu(z + 32 * m));
      turn8(x, t);
#pragma GCC unroll 8
      for (int k = 0; k < 8; k++) twice(o + (k & 2 ? OB : OA) + (4 * g + 2 * (k & 1) + k / 4) * P2, t[k]);
      if (g & 1) continue;
      // in plane 0 the spare byte (64) becomes -128
      const Y mid = _mm256_set1_epi64x(g ? 0x4040404040404040 : 0x40404040404040c0);
      // The odd columns of planes g and g + 1 less 64, for M.
#pragma GCC unroll 8
      for (int m = 0; m < 8; m++)
        x[m] = _mm256_sub_epi8(_mm256_blend_epi32(yu(z + 32 * m + 4), yu(z + ld + 32 * m), 0xaa), mid);
      turn8(x, t);
#pragma GCC unroll 8
      for (int k = 0; k < 8; k++) twice(o + (4 * g + 2 * (k & 3) + k / 4) * P2, t[k]);
    }
    // The words of side(): start values without the letter bits, summed over the two columns of a cell, and the
    // differences between successive even columns.
#pragma GCC unroll 8
    for (int m = 0; m < 8; m++) x[m] = yu(c.side + j + 8 * m);
    turn8(x, t);
    const Y low = y16(PADX), s0 = _mm256_andnot_si256(low, t[0]), s2 = _mm256_andnot_si256(low, t[4]),
            more = y16(64 - MID2);
    twice(o + OS, ya(ya(s0, more), _mm256_andnot_si256(low, t[2])));
    twice(o + OS + P2, ya(ya(s2, more), _mm256_andnot_si256(low, t[6])));
    twice(o + OD, yd(s2, s0));
    twice(o + OD + P2,
          yd(_mm256_alignr_epi8(_mm256_permute2x128_si256(s0, y16(c.side[j + UNIT2] & ~PADX), 0x21), s0, 2), s2));
    const Y at = _mm256_setr_epi16(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60),
            from = y16(std::max(c.lo - j - 1, -1)), end = y16(std::min(c.hi - j, 99));
    for (int e = 0; e < 2; e++) {  // e = 0: even columns, 1: odd columns
      auto in = [&](int k) {
        const Y i = ya(at, y16(k));
        return _mm256_and_si256(_mm256_cmpgt_epi16(i, from), _mm256_cmpgt_epi16(end, i));
      };
      const Y* u = t + 2 * e;
      // l: letters of the columns. i0 and i1 are shuffle indices whose top bit is set, giving 0, where the letter
      // belongs to the other half of TAB2. high: PADH for columns outside [c.lo, c.hi), else -e.
      const Y l = _mm256_packus_epi16(_mm256_and_si256(u[0], low), _mm256_and_si256(u[4], low)),
              i0 = _mm256_adds_epu8(l, _mm256_set1_epi8(0x70)), i1 = _mm256_sub_epi8(l, _mm256_set1_epi8(16)),
              h = _mm256_add_epi8(
                  _mm256_packus_epi16(_mm256_and_si256(u[1], y16(255)), _mm256_and_si256(u[5], y16(255))),
                  _mm256_set1_epi8(e * g_odd)),
              high = _mm256_blendv_epi8(_mm256_set1_epi8(PADH - 256), _mm256_set1_epi8(-e),
                                        _mm256_packs_epi16(in(e), in(e + 2)));
      char* p = o + OL + 2 * e * P2;
#pragma GCC unroll 3
      for (int a = 0; a < NAA; a++, p += 4 * P2) {
        auto tab = [&](int k, Y i) {
          return _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)TAB2[a][k])), i);
        };
        const Y v = _mm256_add_epi8(_mm256_add_epi8(tab(0, i0), h), tab(1, i1));
        twice(p, _mm256_unpacklo_epi8(v, high));
        twice(p + P2, _mm256_unpackhi_epi8(v, high));
      }
    }
  }
}

// State of one run of the kernel. The assembly form addresses the fields by fixed offsets, which are asserted there.
struct alignas(64) Job2 {
  // W: the sums u + v; M: what A and B share; P: the last P of row2(); go, top, last, pad: constants; sc: the scores of
  // a panel, a cache line each.
  Y W[NG], M[8], P[4], go, top, last, pad, sc[16][2];
  // e, o: the columns of the even and of the odd lanes; a: the rows.
  cp e, o, a, in, ahead[2];
  const int32_t* let;  // offsets of the rows' letter scores; top byte as in side()
  char *cells, *mk, *end;  // cells, mk and in (above) belong to row 0
  long ld, ald;
  int n;
};

// Calls f(Num<0>()) to f(Num<N - 1>()) in order, unrolled at compile time.
template <int N, class F> INL void each(F&& f) {
  if constexpr (N > 0) {
    each<N - 1>(f);
    f(Num<N - 1>());
  }
}

// Head of an always-inlined generic lambda that captures by reference.
#define BD_G(x) [&](auto x) __attribute__((always_inline))

// Empty asm that makes the pointer j opaque to the compiler.
#define BD_MEM asm volatile("" : "+r"(j))
#if SS_AVX2
// A vector constant: read from the Job2 in the AVX2 build, built in place elsewhere.
#define BD_K(name, ...) J.name
#else
#define BD_K(name, ...) __VA_ARGS__
#endif
// Vectors that pass from one part of a row of cells to the next (row2).
struct Held {
  Y m0, m1, te, x;
};

// Part Q (0..4) of the work on row H of cells of a panel; c, mk and in point at row 0. MEM: the row before was stored
// long ago, so it can be read from memory one lane up; otherwise the shift is done in registers.
template <int H, int Q, bool MEM> INL void row2(Job2* j, Held& r, char* c, char* mk, cp in) {
  BD_MEM;
  Job2& J = *j;

  // Byte offsets into the scores of row H for the even and for the odd lanes.
  enum { E = H & 1 ? 64 + H - 1 : H, O = H & 1 ? H + 1 : 64 + H };

  c += ROW * H;
  mk += 4 * H;
  in += 64 * H;
  cp p = c - ROW, s = (cp)J.sc + 256 * H;
  // Lane i takes the word of lane i + 1 of the vector at q.
  auto up = [](cp q) __attribute__((always_inline)) {
    if (MEM) return yu(q + 2);
    const Y x = yl(q);
    return _mm256_alignr_epi8(_mm256_permute2x128_si256(x, x, 0x11), x, 2);
  };
  // Parts 0 and 1: a run of pairs either goes on (P + score) or opens from the cell of the row before at the cost go.
  // One traceback bit for each word says that going on was at least as good.
  if constexpr (Q < 2) {
    Y M[2], eq[2];
    each<2>(BD_G(k) {
      Y x = yu(s + 128 * Q + (k ? O : E));
      BD_PIN(x);
      const Y n = ya(yd(x, J.go), yl(p + 64 * Q + 32 * k));
      M[k] = ya(x, J.P[2 * Q + k]);
      const Y y = ym(n, M[k]);
      J.P[2 * Q + k] = y;
      eq[k] = _mm256_cmpeq_epi16(y, M[k]);
    });
    const uint32_t m = bits(_mm256_packs_epi16(eq[0], eq[1]));
    memcpy(mk + MB * Q, &m, 4);
    if (Q) r.te = ym(r.m0, M[0]), r.x = ym(ym(r.m1, M[1]), r.te);
    else r.m0 = M[0], r.m1 = M[1];
    // Parts 2 and 3: running maximum of r.x over the 16 lanes: within 64 bits, within 128 bits, then across the halves.
  } else if constexpr (Q == 2) {
    r.x = ym(r.x, _mm256_slli_epi64(r.x, 16));
    r.x = ym(r.x, _mm256_slli_epi64(r.x, 32));
    r.x = ym(ym(r.x, yl(in + 32)),
             _mm256_shuffle_epi8(r.x, BD_K(top, _mm256_set_epi64x(0x0706070607060706, -1, 0x0706070607060706, -1))));
    const Y u = _mm256_blend_epi32(yl(p + 96), yl(p + 64), 0x80);
    r.te = ym(ym(r.te, yl(in)), u);
    r.m0 = ym(r.m0, _mm256_blend_epi32(yl(p + 32), u, 0x80));
  } else if constexpr (Q == 3) {
    const Y x = ym(r.x, up(p + 64)), t = _mm256_permute2x128_si256(x, x, 8),
            bo = ym(x, _mm256_shuffle_epi8(t, BD_K(last, y16(0x0f0e))));
    ys(c + 96, bo);
    r.x = _mm256_alignr_epi8(bo, t, 14);
    // Part 4: the remaining three vectors of the row of cells are stored.
  } else {
    const Y be = ym(r.te, r.x);
    ys(c, ym(r.m0, r.x));
    ys(c + 32, ym(ym(up(p), r.m1), be));
    ys(c + 64, be);
  }
  if (Q < 4) {
    BD_PIN(r.m0);
    BD_PIN(r.m1);
    if (Q) {
      BD_PIN(r.te);
      BD_PIN(r.x);
    }
  }
}

// One step of the dot products for four rows of cells: multiplies the byte pairs of the columns at e (even lanes) and o
// (odd lanes) by the 16-bit word of each row, at r + AT, 8 bytes apart, and adds the result to the sums (LESS:
// subtracts it). s[2k], s[2k + 1]: even and odd lanes of row k.
template <bool LESS, int AT = 0> INL void step(Y* s, cp e, cp o, cp r) {
  Y x = yu(e), y = yu(o);
  BD_PIN(x);
  BD_PIN(y);
  each<4>(BD_G(k) {
#ifdef S128_MAC
    s[2 * k] = s128_mac2<LESS, false>(s[2 * k], x, r, 8 * k + AT);
    s[2 * k + 1] = s128_mac2<LESS, false>(s[2 * k + 1], y, r, 8 * k + AT);
#else
    const Y b = y16(*(const int16_t*)(r + 8 * k + AT)), f = _mm256_maddubs_epi16(b, x), g = _mm256_maddubs_epi16(b, y);
    s[2 * k] = LESS ? yd(s[2 * k], f) : ya(s[2 * k], f); s[2 * k + 1] = LESS ? yd(s[2 * k + 1], g) : ya(s[2 * k + 1], g);
#endif
    BD_PIN(s[2 * k]);
    BD_PIN(s[2 * k + 1]);
  });
}
#if SS_AVX2
// The layout numbers that the assembly below holds as literals.
static_assert(P2 == 64 && ALL2 == 376 * 32 && NG == 8 && ROW == 128 && MB == 52736 && offsetof(Job2, sc) == 768 &&
                  offsetof(Job2, e) == 1792 && offsetof(Job2, ald) == 1880,
              "band2_panels");
// Assembly form of panel(1) in run2(), repeated until mk reaches J.end. It mirrors the C++ form; the order of its
// instructions, laid for Zen 3, affects speed only.
extern "C" void band2_panels(Job2*);

// bd_t0 .. bd_t4: a plane (two steps) woven with part 0 .. 4 of a row of cells; bd_t5: a plane alone; the jump in each
// keeps it once in the op cache. ymm0 .. 7: the sums, ymm12 .. 15: Held; rax J + 128, rsi e, rdi o, rbx a, r15 a3, r12
// ld, r13 ld3, r8 c, r9 mk, r10 in, r11 let.
asm(R"(
.set bd_P,64; .set bd_A,32*bd_P; .set bd_S,3*bd_A; .set bd_D,bd_S+2*bd_P; .set bd_L,bd_D+2*bd_P; .set bd_M,128; .set bd_Q,384; .set bd_go,512; .set bd_sc,640; .set bd_e,1664
.macro bd_sum op,of,t,r
.if bd_n
\op \t,\r,\r
.else
vpaddw bd_S\of,\t,\r
.endif
.endm
.macro bd_t0 op,at,a:vararg
vmovdqu bd_s+bd_x(%rax),%ymm13; vmovdqu 128*bd_n(%rsi),%ymm8; vmovdqu 128*bd_n(%rdi),%ymm9; vmovdqu bd_s+bd_y(%rax),%ymm10; vpbroadcastw \at\a,%ymm11; vpaddw bd_Q(%rax),%ymm13,%ymm12
vpmaddubsw %ymm9,%ymm11,%ymm14; vpmaddubsw %ymm8,%ymm11,%ymm15; bd_sum \op,(%rsi),%ymm15,%ymm0; vpbroadcastw \at+8\a,%ymm11; bd_sum \op,(%rdi),%ymm14,%ymm1; vpsubw bd_go(%rax),%ymm13,%ymm15
vpaddw bd_Q+32(%rax),%ymm10,%ymm13; vpmaddubsw %ymm9,%ymm11,%ymm14; vpmaddubsw %ymm8,%ymm11,%ymm11; bd_sum \op,(%rsi),%ymm11,%ymm2; vpbroadcastw \at+16\a,%ymm11; bd_sum \op,(%rdi),%ymm14,%ymm3
vpsubw bd_go(%rax),%ymm10,%ymm14; vpmaddubsw %ymm9,%ymm11,%ymm10; vpmaddubsw %ymm8,%ymm11,%ymm11; bd_sum \op,(%rsi),%ymm11,%ymm4; vpaddw bd_p+32(%r8),%ymm14,%ymm11; vpbroadcastw \at+24\a,%ymm14
vpmaddubsw %ymm8,%ymm14,%ymm8; vpaddw bd_p(%r8),%ymm15,%ymm15; vpmaddubsw %ymm9,%ymm14,%ymm14; vmovdqu 128*bd_n+128(%rdi),%ymm9; bd_sum \op,(%rsi),%ymm8,%ymm6; bd_sum \op,(%rdi),%ymm14,%ymm7
vpmaxuw %ymm12,%ymm15,%ymm8; vmovdqu 128*bd_n+128(%rsi),%ymm14; vpbroadcastw \at+2\a,%ymm15; vmovdqa %ymm8,bd_Q(%rax); bd_sum \op,(%rdi),%ymm10,%ymm5; vpmaddubsw %ymm14,%ymm15,%ymm10
vpmaddubsw %ymm9,%ymm15,%ymm15; vpmaxuw %ymm13,%ymm11,%ymm11; \op %ymm10,%ymm0,%ymm0; vmovdqa %ymm11,bd_Q+32(%rax); vpbroadcastw \at+10\a,%ymm10; vpcmpeqw %ymm12,%ymm8,%ymm8
\op %ymm15,%ymm1,%ymm1; vpmaddubsw %ymm14,%ymm10,%ymm15; \op %ymm15,%ymm2,%ymm2; vpcmpeqw %ymm13,%ymm11,%ymm15; vpmaddubsw %ymm9,%ymm10,%ymm11; vpbroadcastw \at+18\a,%ymm10
\op %ymm11,%ymm3,%ymm3; vpmaddubsw %ymm14,%ymm10,%ymm11; vpacksswb %ymm15,%ymm8,%ymm8; vpmaddubsw %ymm9,%ymm10,%ymm15; jmp 9f; 9: \op %ymm15,%ymm5,%ymm5
vpbroadcastw \at+26\a,%ymm10; vpmovmskb %ymm8,%ecx; vpmaddubsw %ymm14,%ymm10,%ymm15; \op %ymm11,%ymm4,%ymm4; vpmaddubsw %ymm9,%ymm10,%ymm8; \op %ymm15,%ymm6,%ymm6
\op %ymm8,%ymm7,%ymm7; mov %ecx,4*bd_h(%r9)
.endm
.macro bd_t1 op,at,a:vararg
vmovdqu bd_s+bd_y(%rax),%ymm14; vmovdqu bd_s+bd_x(%rax),%ymm15; vpsubw bd_go(%rax),%ymm14,%ymm8; vpaddw bd_Q+64(%rax),%ymm15,%ymm9; vpaddw bd_p+96(%r8),%ymm8,%ymm10; vmovdqu 128*bd_n(%rsi),%ymm11
jmp 9f; 9: vpaddw bd_Q+96(%rax),%ymm14,%ymm8; vpmaxuw %ymm8,%ymm10,%ymm10; vmovdqa %ymm10,bd_Q+96(%rax); vpmaxuw %ymm12,%ymm9,%ymm14; vpsubw bd_go(%rax),%ymm15,%ymm15
vpaddw bd_p+64(%r8),%ymm15,%ymm15; vpmaxuw %ymm9,%ymm15,%ymm15; vpcmpeqw %ymm9,%ymm15,%ymm9; vmovdqa %ymm15,bd_Q+64(%rax); vpbroadcastw \at\a,%ymm15; vpcmpeqw %ymm8,%ymm10,%ymm10
vpacksswb %ymm10,%ymm9,%ymm9; vpmaxuw %ymm13,%ymm8,%ymm10; vpmovmskb %ymm9,%ecx; vmovdqu 128*bd_n(%rdi),%ymm8; vpmaddubsw %ymm8,%ymm15,%ymm9; \op %ymm9,%ymm1,%ymm1
vpmaddubsw %ymm11,%ymm15,%ymm9; vpmaxuw %ymm14,%ymm10,%ymm15; \op %ymm9,%ymm0,%ymm0; vpbroadcastw \at+8\a,%ymm10; vpmaddubsw %ymm11,%ymm10,%ymm9; \op %ymm9,%ymm2,%ymm2
vpbroadcastw \at+16\a,%ymm9; vpmaddubsw %ymm8,%ymm10,%ymm10; \op %ymm10,%ymm3,%ymm3; vpmaddubsw %ymm11,%ymm9,%ymm10; vpmaddubsw %ymm8,%ymm9,%ymm9; \op %ymm9,%ymm5,%ymm5
vpbroadcastw \at+24\a,%ymm9; vpmaddubsw %ymm11,%ymm9,%ymm11; vpmaddubsw %ymm8,%ymm9,%ymm9; \op %ymm10,%ymm4,%ymm4; vmovdqu 128*bd_n+128(%rdi),%ymm8; \op %ymm9,%ymm7,%ymm7
vmovdqu 128*bd_n+128(%rsi),%ymm10; vpbroadcastw \at+2\a,%ymm9; \op %ymm11,%ymm6,%ymm6; vpmaddubsw %ymm8,%ymm9,%ymm11; \op %ymm11,%ymm1,%ymm1; vpmaddubsw %ymm10,%ymm9,%ymm11
\op %ymm11,%ymm0,%ymm0; vpbroadcastw \at+10\a,%ymm9; vpmaddubsw %ymm10,%ymm9,%ymm11; \op %ymm11,%ymm2,%ymm2; vpmaddubsw %ymm8,%ymm9,%ymm11; mov %ecx,4*bd_h+52736(%r9)
vpbroadcastw \at+18\a,%ymm9; \op %ymm11,%ymm3,%ymm3; vpmaddubsw %ymm8,%ymm9,%ymm11; vpmaddubsw %ymm10,%ymm9,%ymm9; \op %ymm9,%ymm4,%ymm4; vpbroadcastw \at+26\a,%ymm9
vpmaddubsw %ymm10,%ymm9,%ymm10; \op %ymm11,%ymm5,%ymm5; vpmaddubsw %ymm8,%ymm9,%ymm11; \op %ymm11,%ymm7,%ymm7; \op %ymm10,%ymm6,%ymm6
.endm
.macro bd_t2 op,at,a:vararg
vpsllq $16,%ymm15,%ymm8; vmovdqa bd_p+96(%r8),%ymm9; vmovdqu 128*bd_n(%rsi),%ymm10; vpmaxuw %ymm8,%ymm15,%ymm15; vpsllq $32,%ymm15,%ymm11; vpmaxuw %ymm11,%ymm15,%ymm15
vpblendd $128,bd_p+64(%r8),%ymm9,%ymm8; vpblendd $127,bd_p+32(%r8),%ymm8,%ymm11; vpmaxuw 64*bd_h+32(%r10),%ymm15,%ymm9; jmp 9f; 9: vpmaxuw 64*bd_h(%r10),%ymm14,%ymm14; vpshufb bd_go+32(%rax),%ymm15,%ymm15
vpmaxuw %ymm11,%ymm12,%ymm12; vpbroadcastw \at\a,%ymm11; vpmaxuw %ymm8,%ymm14,%ymm14; vpmaxuw %ymm15,%ymm9,%ymm15; vpmaddubsw %ymm10,%ymm11,%ymm8; \op %ymm8,%ymm0,%ymm0
vmovdqu 128*bd_n(%rdi),%ymm9; vpmaddubsw %ymm9,%ymm11,%ymm8; \op %ymm8,%ymm1,%ymm1; vpbroadcastw \at+8\a,%ymm11; vpmaddubsw %ymm10,%ymm11,%ymm8; \op %ymm8,%ymm2,%ymm2
vpbroadcastw \at+16\a,%ymm8; vpmaddubsw %ymm9,%ymm11,%ymm11; \op %ymm11,%ymm3,%ymm3; vpmaddubsw %ymm9,%ymm8,%ymm11; vpmaddubsw %ymm10,%ymm8,%ymm8; \op %ymm8,%ymm4,%ymm4
\op %ymm11,%ymm5,%ymm5; vpbroadcastw \at+24\a,%ymm8; vpmaddubsw %ymm9,%ymm8,%ymm11; vpmaddubsw %ymm10,%ymm8,%ymm9; \op %ymm9,%ymm6,%ymm6; vmovdqu 128*bd_n+128(%rsi),%ymm10
\op %ymm11,%ymm7,%ymm7; vmovdqu 128*bd_n+128(%rdi),%ymm8; vpbroadcastw \at+2\a,%ymm9; vpmaddubsw %ymm8,%ymm9,%ymm11; vpmaddubsw %ymm10,%ymm9,%ymm9; \op %ymm11,%ymm1,%ymm1
\op %ymm9,%ymm0,%ymm0; vpbroadcastw \at+10\a,%ymm11; vpmaddubsw %ymm10,%ymm11,%ymm9; vpmaddubsw %ymm8,%ymm11,%ymm11; \op %ymm11,%ymm3,%ymm3; vpbroadcastw \at+18\a,%ymm11
\op %ymm9,%ymm2,%ymm2; vpmaddubsw %ymm8,%ymm11,%ymm9; \op %ymm9,%ymm5,%ymm5; vpmaddubsw %ymm10,%ymm11,%ymm9; vpbroadcastw \at+26\a,%ymm11; vpmaddubsw %ymm8,%ymm11,%ymm8
vpmaddubsw %ymm10,%ymm11,%ymm10; \op %ymm8,%ymm7,%ymm7; \op %ymm10,%ymm6,%ymm6; \op %ymm9,%ymm4,%ymm4
.endm
.macro bd_t3 op,at,a:vararg
vpmaxuw bd_p+66(%r8),%ymm15,%ymm15; vmovdqu 128*bd_n(%rdi),%ymm8; vmovdqu 128*bd_n(%rsi),%ymm9; vperm2i128 $8,%ymm15,%ymm15,%ymm10; vpshufb bd_go+64(%rax),%ymm10,%ymm11; vpmaxuw %ymm11,%ymm15,%ymm15
vpbroadcastw \at\a,%ymm11; vmovdqa %ymm15,bd_p+224(%r8); vpalignr $14,%ymm10,%ymm15,%ymm15; vpmaddubsw %ymm8,%ymm11,%ymm10; jmp 9f; 9: \op %ymm10,%ymm1,%ymm1
vpbroadcastw \at+8\a,%ymm10; vpmaddubsw %ymm9,%ymm11,%ymm11; \op %ymm11,%ymm0,%ymm0; vpmaddubsw %ymm8,%ymm10,%ymm11; vpmaddubsw %ymm9,%ymm10,%ymm10; \op %ymm11,%ymm3,%ymm3
vpbroadcastw \at+16\a,%ymm11; \op %ymm10,%ymm2,%ymm2; vpmaddubsw %ymm8,%ymm11,%ymm10; vpmaddubsw %ymm9,%ymm11,%ymm11; \op %ymm11,%ymm4,%ymm4; vpbroadcastw \at+24\a,%ymm11
vpmaddubsw %ymm8,%ymm11,%ymm8; vpmaddubsw %ymm9,%ymm11,%ymm11; \op %ymm11,%ymm6,%ymm6; vmovdqu 128*bd_n+128(%rdi),%ymm9; vpbroadcastw \at+2\a,%ymm11; \op %ymm8,%ymm7,%ymm7
vmovdqu 128*bd_n+128(%rsi),%ymm8; \op %ymm10,%ymm5,%ymm5; vpmaddubsw %ymm8,%ymm11,%ymm10; vpmaddubsw %ymm9,%ymm11,%ymm11; \op %ymm10,%ymm0,%ymm0; \op %ymm11,%ymm1,%ymm1
vpbroadcastw \at+10\a,%ymm10; vpmaddubsw %ymm9,%ymm10,%ymm11; vpmaddubsw %ymm8,%ymm10,%ymm10; \op %ymm10,%ymm2,%ymm2; vpbroadcastw \at+18\a,%ymm10; \op %ymm11,%ymm3,%ymm3
vpmaddubsw %ymm9,%ymm10,%ymm11; \op %ymm11,%ymm5,%ymm5; vpbroadcastw \at+26\a,%ymm11; vpmaddubsw %ymm8,%ymm10,%ymm10; vpmaddubsw %ymm8,%ymm11,%ymm8; \op %ymm8,%ymm6,%ymm6
vpmaddubsw %ymm9,%ymm11,%ymm8; \op %ymm10,%ymm4,%ymm4; \op %ymm8,%ymm7,%ymm7
.endm
.macro bd_t4 op,at,a:vararg
vmovdqu 128*bd_n(%rsi),%ymm8; vpmaxuw %ymm15,%ymm14,%ymm9; vpmaxuw bd_p+2(%r8),%ymm13,%ymm10; vpbroadcastw \at+8\a,%ymm11; vpmaxuw %ymm9,%ymm10,%ymm14; jmp 9f; 9:
vmovdqa %ymm9,bd_p+192(%r8); vmovdqu 128*bd_n(%rdi),%ymm13; vpmaddubsw %ymm8,%ymm11,%ymm10; vpbroadcastw \at\a,%ymm9; vpmaxuw %ymm15,%ymm12,%ymm15; vpmaddubsw %ymm13,%ymm9,%ymm12
vmovdqa %ymm15,bd_p+128(%r8); \op %ymm12,%ymm1,%ymm1; vpmaddubsw %ymm13,%ymm11,%ymm15; vpmaddubsw %ymm8,%ymm9,%ymm12; vpbroadcastw \at+2\a,%ymm11; \op %ymm12,%ymm0,%ymm0
vpbroadcastw \at+16\a,%ymm9; vmovdqa %ymm14,bd_p+160(%r8); vmovdqu 128*bd_n+128(%rdi),%ymm12; vpmaddubsw %ymm13,%ymm9,%ymm14; \op %ymm15,%ymm3,%ymm3; vpbroadcastw \at+24\a,%ymm15
vpmaddubsw %ymm8,%ymm9,%ymm9; vpmaddubsw %ymm8,%ymm15,%ymm8; \op %ymm14,%ymm5,%ymm5; vpmaddubsw %ymm13,%ymm15,%ymm14; vpbroadcastw \at+10\a,%ymm13; \op %ymm14,%ymm7,%ymm7
vpbroadcastw \at+18\a,%ymm15; \op %ymm10,%ymm2,%ymm2; vpmaddubsw %ymm12,%ymm11,%ymm14; vmovdqu 128*bd_n+128(%rsi),%ymm10; \op %ymm9,%ymm4,%ymm4; vpmaddubsw %ymm10,%ymm13,%ymm9
\op %ymm9,%ymm2,%ymm2; vpmaddubsw %ymm12,%ymm13,%ymm9; vpmaddubsw %ymm10,%ymm11,%ymm13; vpmaddubsw %ymm12,%ymm15,%ymm11; \op %ymm13,%ymm0,%ymm0; \op %ymm11,%ymm5,%ymm5
vpmaddubsw %ymm10,%ymm15,%ymm13; \op %ymm9,%ymm3,%ymm3; \op %ymm8,%ymm6,%ymm6; \op %ymm13,%ymm4,%ymm4; \op %ymm14,%ymm1,%ymm1; vpbroadcastw \at+26\a,%ymm11
vpmaddubsw %ymm10,%ymm11,%ymm15; vpmaddubsw %ymm12,%ymm11,%ymm9; \op %ymm15,%ymm6,%ymm6; \op %ymm9,%ymm7,%ymm7
.endm
.macro bd_t5 op,at,a:vararg
vmovdqu 128*bd_n(%rdi),%ymm8; vpbroadcastw \at\a,%ymm9; vmovdqu 128*bd_n(%rsi),%ymm10; vpmaddubsw %ymm8,%ymm9,%ymm11; vpmaddubsw %ymm10,%ymm9,%ymm12; vpbroadcastw \at+16\a,%ymm13
vpbroadcastw \at+24\a,%ymm14; \op %ymm11,%ymm1,%ymm1; vpmaddubsw %ymm10,%ymm14,%ymm15; vpmaddubsw %ymm8,%ymm14,%ymm9; \op %ymm12,%ymm0,%ymm0; vpbroadcastw \at+2\a,%ymm11
vpbroadcastw \at+8\a,%ymm14; vpmaddubsw %ymm10,%ymm13,%ymm12; vpmaddubsw %ymm10,%ymm14,%ymm10; \op %ymm12,%ymm4,%ymm4; \op %ymm10,%ymm2,%ymm2; vpmaddubsw %ymm8,%ymm13,%ymm12
vpmaddubsw %ymm8,%ymm14,%ymm10; vmovdqu 128*bd_n+128(%rdi),%ymm13; vpbroadcastw \at+10\a,%ymm8; \op %ymm12,%ymm5,%ymm5; vmovdqu 128*bd_n+128(%rsi),%ymm14; \op %ymm10,%ymm3,%ymm3
\op %ymm9,%ymm7,%ymm7; vpbroadcastw \at+26\a,%ymm12; vpmaddubsw %ymm14,%ymm8,%ymm10; vpmaddubsw %ymm14,%ymm11,%ymm9; \op %ymm9,%ymm0,%ymm0; vpmaddubsw %ymm13,%ymm8,%ymm9
\op %ymm15,%ymm6,%ymm6; vpbroadcastw \at+18\a,%ymm8; vpmaddubsw %ymm13,%ymm8,%ymm15; vpmaddubsw %ymm14,%ymm8,%ymm8; vpmaddubsw %ymm13,%ymm11,%ymm11; \op %ymm8,%ymm4,%ymm4
\op %ymm10,%ymm2,%ymm2; vpmaddubsw %ymm13,%ymm12,%ymm8; \op %ymm8,%ymm7,%ymm7; \op %ymm11,%ymm1,%ymm1; \op %ymm15,%ymm5,%ymm5; \op %ymm9,%ymm3,%ymm3
vpmaddubsw %ymm14,%ymm12,%ymm10; jmp 9f; 9: \op %ymm10,%ymm6,%ymm6
.endm
.macro bd_plane op,at,a:vararg
.set bd_h,bd_n/10; .set bd_q,bd_n%10/2; .set bd_p,128*bd_h-128; .set bd_s,bd_sc+256*bd_h+128*bd_q; .set bd_x,bd_h+63*(bd_h&1); .set bd_y,bd_h+64-63*(bd_h&1)
.if bd_n>=16 && bd_n<32
vmovdqu 32\a,%ymm8; vpaddb 36\a,%ymm8,%ymm8
.if bd_n==16
vmovdqu 32(%r11),%ymm9; vpsrld $24,%ymm9,%ymm9; vpaddb %ymm9,%ymm8,%ymm8
.endif
vmovdqa %ymm8,16*bd_n-384(%rax)
.endif
.irp q,0,1,2,3,4
.if bd_n<40 && bd_q==\q
bd_t\q \op,\at,\a
.endif
.endr
.if bd_n>=40
bd_t5 \op,\at,\a
.endif
.set bd_n,bd_n+2
.endm
.macro bd_planes op,at
bd_plane \op,\at,(%rbx)
bd_plane \op,\at,(%rbx,%r12)
bd_plane \op,\at,(%rbx,%r12,2)
bd_plane \op,\at,(%r15)
bd_plane \op,\at,(%rbx,%r12,4)
bd_plane \op,\at,(%r15,%r12,2)
bd_plane \op,\at,(%rbx,%r13,2)
bd_plane \op,\at,(%r15,%r12,4)
.endm
.macro bd_done h,r,s
movzwl 4*\r(%r11),%ecx; movzwl 4*\s(%r11),%edx; vpsraw $7,%ymm\r,%ymm\r; vpsraw $7,%ymm\s,%ymm\s
vpaddw bd_L+2*bd_P*\h(%rsi,%rcx),%ymm\r,%ymm\r; vpaddw bd_L+2*bd_P*\h(%rdi,%rcx),%ymm\s,%ymm\s
.if \h
vpaddw bd_L(%rdi,%rdx),%ymm\r,%ymm\r; vpaddw bd_L+2(%rsi,%rdx),%ymm\s,%ymm\s
.else
vpaddw bd_L+2*bd_P(%rsi,%rdx),%ymm\r,%ymm\r; vpaddw bd_L+2*bd_P(%rdi,%rdx),%ymm\s,%ymm\s
.endif
vmovdqa %ymm\r,bd_sc+128*(\r+\h)(%rax); vmovdqa %ymm\s,bd_sc+128*(\r+\h)+64(%rax)
.endm
.pushsection .text.band2_panels,"ax",@progbits
.p2align 6
.type band2_panels,@function
band2_panels:
push %rbx; push %r12; push %r13; push %r14; push %r15
lea 128(%rdi),%rax; mov bd_e(%rax),%rsi; mov bd_e+8(%rax),%rdi; mov bd_e+16(%rax),%rbx; mov bd_e+24(%rax),%r10; mov bd_e+32(%rax),%r14; mov bd_e+48(%rax),%r11
mov bd_e+56(%rax),%r8; mov bd_e+64(%rax),%r9; mov bd_e+80(%rax),%r12; lea (%r12,%r12,2),%r13; lea (%rbx,%r13),%r15
jmp 1f
.p2align 6
1:
.set bd_n,0
.rept 8
bd_plane vpaddw,bd_n/2*32-128,(%rax)
.endr
.irp r,0,1,2,3,4,5,6,7
vmovdqa %ymm\r,bd_M+32*\r(%rax)
.endr
bd_planes vpsubw,0
bd_done 0,0,1; bd_done 0,2,3; bd_done 0,4,5; bd_done 0,6,7
vmovdqu bd_D(%rsi),%ymm8; vmovdqu bd_D(%rdi),%ymm9
.irp r,0,2,4,6
vpaddw bd_M+32*\r(%rax),%ymm8,%ymm\r
.endr
.irp r,1,3,5,7
vpaddw bd_M+32*\r(%rax),%ymm9,%ymm\r
.endr
mov bd_e+88(%rax),%rdx; prefetcht1 (%r14); prefetcht1 (%r14,%rdx); prefetcht1 (%r14,%rdx,2); lea (%r14,%rdx,2),%rcx; prefetcht1 (%rcx,%rdx)
lea 64(%r14),%rcx; mov bd_e+40(%rax),%r14; mov %rcx,bd_e+40(%rax)
bd_planes vpaddw,4
bd_done 1,0,1; bd_done 1,2,3; bd_done 1,4,5; bd_done 1,6,7
add $4,%rsi; add $4,%rdi; mov %esi,%ecx; mov %edi,%edx; and $32,%ecx; and $32,%edx; imul $375,%ecx; imul $375,%edx; add %rcx,%rsi; add %rdx,%rdi
add $32,%rbx; add $32,%r15; add $32,%r11; add $512,%r8; add $256,%r10; add $16,%r9
cmp bd_e+72(%rax),%r9; jne 1b
mov %r14,bd_e+32(%rax); pop %r15; pop %r14; pop %r13; pop %r12; pop %rbx
ret
.size band2_panels,.-band2_panels
.popsection
)");
#endif
// Fills the cells and masks of the strip that J describes: J.n rows of cells (a multiple of four), in panels of four
// rows, which are eight residues of A. The match scores of a panel are computed together with the cells of the panel
// before it, so the first panel gets scores only and the last one cells only.
static __attribute__((noinline)) void run2(Job2& J) {
  cp e = J.e, o = J.o, a = J.a, in = J.in;
  const int32_t* let = J.let;
  char *c = J.cells, *mk = J.mk, *const end = mk + 4 * J.n - 16;
  long ld = J.ld, ld3 = 3 * ld;
  cp a3 = a + ld3;
  Held r;
  // Address of plane g of the rows, a + g * ld, written through a and a3 = a + 3 * ld.
  auto row = BD_G(g) {
    return g == 0   ? a
           : g == 1 ? a + ld
           : g == 2 ? a + 2 * ld
           : g == 3 ? a3
           : g == 4 ? a + 4 * ld
           : g == 5 ? a3 + 2 * ld
           : g == 6 ? a + 2 * ld3
                    : a3 + 4 * ld;
  };
  // J.W[g]: in plane g, the bytes of each residue plus those of the next residue (u + v of the three products for
  // four), for the eight residues from byte `at` on; plane 0 also adds the top byte of let.
  auto sum = [&](auto g, int at) __attribute__((always_inline)) {
    const Y w = _mm256_add_epi8(yu(row(g) + at), yu(row(g) + at + 4));
    J.W[g] = g ? w : _mm256_add_epi8(w, _mm256_srli_epi32(yu((cp)let + at), 24));
  };
  // The match scores of one panel, into J.sc; all: also the cells of the panel before it, woven between the steps.
  auto panel = BD_G(all) {
    Y s[8];
    // Product t of the three (0: array M, 1: A, subtracted, 2: B) over all planes; q(g): the words of the rows for
    // plane g. With `all` the 48 steps of a panel are unrolled and carry between them the 20 parts of row2, the sums
    // for the next panel and four prefetches.
    auto steps = [&](auto t, auto&& q) __attribute__((always_inline)) {
      constexpr int AT = OA * t;
      if constexpr (all)
        each<2 * NG>(BD_G(p) {
          constexpr int n = 2 * NG * t + p;
          if constexpr (n < 40 && !(n & 1)) row2<n / 10, n % 10 / 2, true>(&J, r, c, mk, in);
          if constexpr (n >= 17 && n < 33 && n & 1) sum(Num<(n - 17) / 2>(), 32);
          if constexpr (n >= 40 && n < 44) line_ahead(J.ahead[0] + (n - 40) * J.ald);
          step<t == 1, 2 * (p & 1)>(s, e + AT + 2 * p * P2, o + AT + 2 * p * P2, q(Num<p / 2>()));
        });
      else {
        cp w = q(Num<0>());
        const long by = q(Num<1>()) - w;  // bytes from plane to plane
#pragma GCC unroll 1
        for (long p = AT; p < AT + OA; p += 4 * P2, w += by)
          step<t == 1>(s, e + p, o + p, w), step<t == 1, 2>(s, e + p + 2 * P2, o + p + 2 * P2, w);
      }
    };
    // Half h of the scores: the sums shifted right by 7 bits, plus the scores of the letters of the two residues of
    // each row with their columns (tables at OL; the low 16 bits of let are the byte offset of a letter's table).
    auto done = BD_G(h) {
      each<4>(BD_G(k) {
        const long u = (uint16_t)let[2 * k], v = (uint16_t)let[2 * k + 1];
        *J.sc[4 * k + 2 * h] = ya(ya(_mm256_srai_epi16(s[2 * k], 7), yu(e + u + OL + 2 * P2 * h)),
                                  yu(h ? o + v + OL : e + v + OL + 2 * P2));
        *J.sc[4 * k + 2 * h + 1] = ya(ya(_mm256_srai_epi16(s[2 * k + 1], 7), yu(o + u + OL + 2 * P2 * h)),
                                      yu(h ? e + v + OL + 2 : o + v + OL + 2 * P2));
      });
    };
    {
      // The shared product: the start values of the columns plus (u + v) times array M; kept in J.M for both halves.
      const Y x = yu(e + OS), y = yu(o + OS);
      each<4>(BD_G(k) {
        s[2 * k] = x;
        s[2 * k + 1] = y;
      });
    }
    steps(Num<0>(), BD_G(g) { return (cp)(J.W + g); });
    each<8>(BD_G(k) { J.M[k] = s[k]; });
    if constexpr (!all) each<NG>(BD_G(g) { sum(g, 32); });
    // First half: less array A times the words of the rows.
    steps(Num<1>(), row);
    done(Num<0>());
    {
      // Second half: the shared product, what the array at OD adds, and array B times the words of the next residues.
      const Y x = yu(e + OD), y = yu(o + OD);
      Job2* j = &J;
      BD_MEM;
      each<4>(BD_G(k) {
        s[2 * k] = ya(x, j->M[2 * k]);
        s[2 * k + 1] = ya(y, j->M[2 * k + 1]);
      });
    }
    steps(Num<2>(), BD_G(g) { return row(g) + 4; });
    done(Num<1>());
    // On by 4 bytes in the columns; once the offset in a 64-byte array reaches 32, go on at the start of the same array
    // in the block of the next unit.
    e += 4;
    e += ((long)e & 32) * (ALL2 / 32 - 1);
    o += 4;
    o += ((long)o & 32) * (ALL2 / 32 - 1);
    a += 32;
    a3 += 32;
    let += 8;
    // The two pointers of J.ahead serve four planes each and take turns: a cache line of every plane is prefetched in
    // two panels.
    if constexpr (all) c += 4 * ROW, mk += 16, in += 256, J.ahead[0] += 64, std::swap(J.ahead[0], J.ahead[1]);
  };
  each<NG>(BD_G(g) { sum(g, 0); });
  panel(Num<0>());
#if SS_AVX2
  // The assembly takes its pointers from J and does all further panels; the pointers that are still used here follow.
  if (mk != end) {
    J.e = e;
    J.o = o;
    J.a = a;
    J.let = let;
    J.end = end;
    band2_panels(&J);
    c += ROW / 4 * (end - mk);
    in += 16 * (end - mk);
    mk = end;
  }
#else
  while (mk != end) panel(Num<1>());
#endif
  // The cells of the last panel; the row before has just been stored (MEM false).
  each<20>(BD_G(n) { row2<n / 5, n % 5, false>(&J, r, c, mk, in); });
}

// Traceback, as back() of band.h, on the layouts of this file. It starts in strip s (S: the first strip) at lane a, in
// the four rows of cells from y on, where the value `best` stands. Blocks are written backwards from blk[nb - 1];
// returns the index of the first block, or -1 if a check fails. sw: the score in integer steps; at: gets a pointer to
// every block that leaves free residues of both chains before the next block, for mend2().
static __attribute__((noinline)) int back2(const Strip* S, const Strip* s, int best, long y, long a, bool down,
                                           Blk* blk, int nb, int& sw, Blk**& at) {
  const int ge = g_ge;
  long h;
  {
    // Find the row among the four in which the best value stands, and which of the two diagonals of the lane (h) holds
    // it.
    const uint16_t* p = s->row(y) + LN + spot(a);
    const int v = best + s->tilt + ge * (4 * y + 2 * a + 1);
    const long n0 = p[0] != v, n1 = n0 & (p[RW] != v + 4 * ge);
    y += n0 + n1 + (n1 & (p[2 * RW] != v + 8 * ge));
    h = s->row(y)[spot(a)] != best + s->tilt + ge * (4 * y + 2 * a + 1);
    sw = best + g_go + ge * !h;
  }
  for (;;) {
    const long y1 = y, i = a >> 1;
    // The bit of lane a in the mask word of a row, in the order that the pack and movemask of row2 leave.
    const Y bit = y32(1u << ((i & 7) + 8 * (a & 1) + 2 * (i & 8)));
    // Go up the diagonal, sixteen rows a round, to the nearest row whose mask bit is clear: there the block begins. The
    // zero mask of row -1 ends the search.
    for (cp c = s->mk + MB * h + 4 * y - 64;; c -= 64, y -= 16) {
      auto t = [&](cp p) -> uint32_t {
        return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(yu(p), bit), y32(0))));
      };
      if (const uint32_t m = t(c) << 16 | t(c + 32) << 24; __builtin_expect(m != 0, 1)) {
        y -= 1 + _lzcnt_u32(m);
        break;
      }
    }
    if (y < 0 || !nb) return -1;  // should not happen
    // first residue in A, in B; pairs of the block
    const long r = s->r0 + 2 * y, c = r + s->d0 + 2 * a + h, n = 2 * (y1 - y + 1);
    *at = blk + nb - 1;
    // Keep the pointer only if the next block starts beyond the end of this one in both chains.
    at += (blk[nb].a > r + n) & (blk[nb].b > c + n);
    blk[--nb] = Blk{(uint16_t)r, (uint16_t)c, (uint16_t)n};
    const uint16_t* row = s->row(--y);
    const unsigned g = row[spot(a) + LN * h];
    const Y want = y16(g);
    // The value before the block is at or under its floor: the local alignment starts with this block.
    if (const int z = g - s->tilt - ge * (4 * y + 2 * a + h); z <= 0) {
      sw -= z;
      return nb;
    }
    // Follow the value g back through the gap to the cell that opened it.
    for (;;) {
      // Up to four steps at once, each one lane up and one row of cells back, which is the same column of B.
      if (__builtin_expect(a < LASTL - 3, 1)) {
        const uint16_t *own = row + spot(a) + LN * h, *odd = own + (a & 1 ? -15 : 16) - RW;
        const long b = (odd[0] >= g) + (own[1 - 2 * RW] >= g) + (odd[1 - 2 * RW] >= g) + (own[2 - 4 * RW] >= g);
        a += b;
        y -= b;
        row -= b * RW;
        if (__builtin_expect(b == 4, 0)) continue;
        // Near the last lane one step at a time; lane LASTL goes on within itself.
      } else if (const long v = a < LASTL, k = h | !v; row[spot(a + v) + LN * k - RW] == g) {
        y--;
        row -= RW;
        a += v;
        h = k;
        continue;
      }
      if (s != S) {  // the value may have come from the strip before
        const Strip* e = s - 1;
        const long z = y + ((s->r0 - e->r0) >> 1) - s->lag,
                   in = (2 * a + h > (down ? STRIP : 0)) & (z >= 0) & (z < e->n);
        if (in & (e->row(z & -in)[LN + spot(s->from - LN)] == g)) {
          a = s->from - LN;
          h = 1;
          s = e;
          row = s->row(y = z);
          continue;
        }
      }
      // Otherwise the gap runs along the row: take the lowest lane that holds g. The compare masks of even and odd
      // lanes, interleaved, give one bit a lane in lane order.
      const uint32_t m = (bits(_mm256_cmpeq_epi16(yl(row + LN), want)) & 0x55555555) |
                         (bits(_mm256_cmpeq_epi16(yl(row + LN + 16), want)) & 0xaaaaaaaa);
      a = std::min<long>(a, _tzcnt_u32(m));
      h = row[spot(a)] != g;
      break;
    }
  }
}

#endif

// As mend() of band.h: at every gap noted in at .. end, the pair just behind the first block and the pair just before
// the second join their blocks if their match score is positive. Returns the sum of the scores added, in integer steps.
static __attribute__((noinline)) int mend2(const ChCache& A, const ChCache& B, Blk** at, Blk** end) {
  const long la = A.ld, lb = B.ld;
  int sw = 0;
  for (; at != end; at++) {
    Blk &u = **at, &v = (&u)[1];
    const long i0 = u.a + u.n, j0 = u.b + u.n, i1 = v.a - 1, j1 = v.b - 1;
    cp p = A.z, q = B.z;
    __m128i d = _mm_setzero_si128();
    auto four = [](cp z, long ld, long x, long y) {  // the words of residues x and y in two planes
      auto w = [](cp p) { return _mm_set1_epi32(*(const int32_t*)p); };
      return _mm_blend_epi32(_mm_blend_epi32(w(z + 4 * x), w(z + 4 * y), 2),
                             _mm_blend_epi32(w(z + ld + 4 * x), w(z + ld + 4 * y), 8), 12);
    };
#pragma GCC unroll 4
    for (int g = 0; g < NG; g += 2, p += 2 * la, q += 2 * lb)
      d = _mm_add_epi16(d, _mm_maddubs_epi16(four(p, la, i0, i1), four(q, lb, j0, j1)));
    d = _mm_add_epi16(d, _mm_srli_si128(d, 8));
    d = _mm_add_epi16(d, _mm_srli_epi32(d, 16));
    // The match score of pair (i, j) from its dot product d, which is right modulo 65,536, and the side words of both
    // residues; the sum is taken back into the range from -44000 on.
    auto score = [&](int d, long i, long j) {
      const int a = A.side[i], b = B.side[j],
                x = d + (a & ~PADX) + (b & ~PADX) + 128 * ((int8_t)(a >> 16) + (int8_t)(b >> 16));
      return ((((x + 44000) & 0xffff) - 44000 + g_b) >> (SH - 1)) - MID - PADS + TAB[a & PADX][~b & PADX];
    };
    const int s0 = score(_mm_cvtsi128_si32(d), i0, j0), s1 = score(_mm_extract_epi16(d, 2), i1, j1),
              one = -((i1 == i0) | (j1 == j0));  // -1: room for one pair only, the better is taken
    const int x = s0 > std::max(0, s1 & one), y = s1 > std::max(0, (s0 - 1) & one);
    sw += (s0 & -x) + (s1 & -y);
    u.n += x;
    v.a -= y;
    v.b -= y;
    v.n += y;
  }
  return sw;
}

#if !S128_SSE2
// The second half of align(): the m strips S are laid out over columns c0 .. c1 of B and rows i0 .. i1 of A. Prepares
// columns and letters, runs each strip, finds the best cell, traces back and mends. lift is added to the tilt of each
// strip; room: bytes for all cells; N, from: chain and residue whose planes are prefetched meanwhile. Returns 1 and
// fills out (its blocks last until the thread's next call), 0 without a hit, -1 if the best value passes `left` or a
// check of the traceback fails.
static int align2(const ChCache& A, const ChCache& B, Strip* S, int m, int c0, int c1, int i0, int i1, int by,
                  bool down, int f0, int lift, int left, size_t room, const ChCache& N, int from, AlnHit& out) {
  // State kept between calls: the job and two sets of prepared columns. col[1] serves chains with top < 0 and is
  // prepared anew at every call.
  struct Own {
    Job2 J;
    Cols2 col[2];
  };

  Own* own = (Own*)OWN[1];
  static thread_local Buf bc_, bi, bb, bm, bl;
  const int ge = g_ge;
  if (!own) {
    OWN[1] = own = (Own*)page_of(sizeof(Own));
    Job2& J = own->J;
    for (Cols2& c : own->col) {
      c.of = nullptr;
      c.pads = 0;
      // The last table of each block, the scores of the padding letter (index NAA), is set once.
      for (char* z : c.z)
        for (int k = 0; k < 4 * P2; k += 32) ys(z + ALL2 - 4 * P2 + k, y16(PADV));
    }
    J.go = y16(g_go);
    // shuffle: word 3 of each 128 bits to words 4 .. 7, else 0
    J.top = _mm256_set_epi64x(0x0706070607060706, -1, 0x0706070607060706, -1);
    J.last = y16(0x0f0e);  // shuffle: word 7 of each 128 bits to all its words
  }
  // Extend the table of floors FL2 if this call reads beyond what has been made.
  if (f0 + S->n + 12 > g_made<true>) floors<true>(FL2, f0 + S->n + 12);
  Job2& J = own->J;
  Cols2& C = own->col[B.top < 0];
  // The prepared columns serve again if they are of the same chain and their window of CAP2 columns holds c0 .. c1;
  // else a new window starts, over the whole chain if it fits, from c0 otherwise, at a multiple of UNIT2.
  if (C.of != &B || c0 < C.c0 || c1 > C.c0 + CAP2)
    C.of = B.top < 0 ? nullptr : &B, C.c0 = (B.hi - B.lo + 256 <= CAP2 ? B.lo - 64 : c0) & -UNIT2, C.have = 0;
  // Bit mask of the units of 64 columns, sixteen in the window, that columns x .. y - 1 touch.
  auto units = [&](int x, int y) {
    return _bzhi_u32(~0u << std::clamp((x - C.c0) >> 6, 0, 16), std::clamp((y - C.c0 + 63) >> 6, 0, 16));
  };
  uint32_t need = 0;
  const uint32_t real = units(B.lo, B.hi);
  for (int b = 0; b < m; b++) need |= units(S[b].r0 + S[b].d0, S[b].r0 + S[b].d0 + 2 * S[b].n + STRIP + 1);
  // Prepare the units that the strips need and that are not there; real: units with residues of B. A unit without any
  // that already holds padding (C.pads) is left as it is.
  if (const uint32_t todo = need & ~C.have & (real | ~C.pads))
    planes2(B, C.c0, todo, real, *C.z), C.pads = (C.pads | todo) & ~(todo & real);
  C.have |= need;
  // let[i], for row residue i: in the low 16 bits the byte offset of the score table of its letter (letter * 4 * P2),
  // in the high 16 bits those of A.side[i]. Eight rows before and behind the chain get the padding letter.
  int32_t* const let = bl.get<int32_t>(i1 - i0 + 40) + 8 - i0;
  for (int i = i0; i < i1 + 8; i += 8) {
    const Y x = yu(A.side + i);
    _mm256_storeu_si256((Y*)(let + i),
                        _mm256_blend_epi16(_mm256_slli_epi16(_mm256_and_si256(x, y32(PADX)), 8), x, 0xaa));
  }
  _mm256_storeu_si256((Y*)(let + std::max<int>(A.lo, i0) - 8), y32(NAA * 4 * P2));
  _mm256_storeu_si256((Y*)(let + std::min<int>(A.hi, i1)), y32(NAA * 4 * P2));
  char* cells = bc_.get<char>(room);
  char* mk = bm.get<char>(2 * MB) + 256;
  int best = 0, bs = 0, y0 = 0, a0 = 0;
  // Prefetch pointers: planes 0 .. 3 and planes 4 .. 7 of N, from the cache line of residue `from`.
  J.ahead[1] = (J.ahead[0] = N.z + (4 * from & ~63)) + 4 * (J.ald = N.ld);
  J.ld = A.ld;
  // ramp: how the floors rise from lane to lane within a vector (4 * ge, as its lanes are two apart); rise: from row to
  // row.
  const Y ramp = _mm256_mullo_epi16(_mm256_setr_epi16(0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60),
                                    y16(ge)),
          rise = y16(4 * ge);
  for (int b = 0; b < m; b++) {
    Strip& s = S[b];
    s.tilt += lift;
    J.cells = s.cells = cells + 4 * ROW;
    cells += (size_t)(s.n + 4) * ROW;
    J.mk = s.mk = mk + 16;
    mk += 4 * s.n + 16;
    J.n = s.n;
    // Where the columns of the even and of the odd lanes of row 0 lie in the blocks of the units.
    const int x = (s.r0 + s.d0 - C.c0) >> 1;
    J.e = C.z[x >> 5] + (x & 1) * P2 + (x & 30);
    J.o = C.z[(x + 1) >> 5] + (~x & 1) * P2 + ((x + 1) & 30);
    J.a = A.z + 4 * s.r0;
    J.let = let + s.r0;
    J.in = (cp)FL2[f0 + 8];
    // z0, z1: the floors of the even and odd lanes in row 0.
    const Y z0 = ya(ramp, y16(s.tilt + ge)), z1 = ya(z0, y16(2 * ge)), was = yd(z0, rise);
    // A later strip takes in, row by row, the value of lane s.from - LN of the strip before: `in` holds the greater of
    // the floor and that value (down: only in the top two words of each vector). The first strip reads plain floors
    // from FL2.
    if (b) {
      const Strip& p = S[b - 1];
      s.from = LN + (down ? std::max(LASTL - by / 2, 0) : std::min<int>(by / 2, LASTL));
      const int r0 = ((p.r0 - s.r0) >> 1) + (s.lag = down ? std::max(0, by / 2 - LASTL) : 0),
                at = LN + spot(s.from - LN);
      const Y fed = down ? _mm256_setr_epi32(0, 0, 0, 0, 0, 0, 0, -1) : y32(-1);
      char* in = bi.get<char>(64 * s.n);
      J.in = in;
      Y z = z0, u = z1;
      for (int y = 0; y < s.n; y++, in += 64, z = ya(z, rise), u = ya(u, rise)) {
        const bool on = y >= r0 && y < r0 + p.n;
        const Y v = _mm256_and_si256(fed, y16(p.row(on ? y - r0 : 0)[at] & -on));
        ys(in, ym(z, v));
        ys(in + 32, ym(u, v));
      }
    }
    // Before the first row: a row of floors, three rows of zeros before it, low values for blocks that run on (J.P),
    // and a zero mask for row -1, which ends the search of back2().
    char* c = s.cells - ROW;
    ys(c, _mm256_insert_epi16(yd(was, y16(2 * ge)), s.tilt - 7 * ge, 0));
    ys(c + 32, was);
    ys(c + 64, was);
    ys(c + 96, yd(z1, rise));
    for (int k = 1; k <= 12; k++) ys(c - 32 * k, y32(0));
    for (Y& p : J.P) p = y16(BASE / 2);
    memset(s.mk - 4, 0, 4);
    memset(s.mk + MB - 4, 0, 4);
    run2(J);
    const Y r2 = ya(rise, rise), r3 = ya(r2, rise), r4 = ya(r2, r2);
    Y v[2] = {}, at[2] = {}, y = y32(0), z[2] = {ya(z0, r3), ya(z1, r3)};
    // The best of each lane above its floor, by groups of four rows, and the first row of the group in which it first
    // stands.
    for (cp c = s.cells + 64, e = c + s.n * ROW; c != e; c += 4 * ROW, y = ya(y, y16(4))) {
#pragma GCC unroll 2
      for (int k = 0; k < 2; k++) {
        cp p = c + 32 * k;
        const Y t = ym(
            v[k], yd(ym(ym(ya(yl(p), r3), ya(yl(p + ROW), r2)), ym(ya(yl(p + 2 * ROW), rise), yl(p + 3 * ROW))), z[k]));
        at[k] = _mm256_blendv_epi8(y, at[k], _mm256_cmpeq_epi16(t, v[k]));
        v[k] = t;
        z[k] = ya(z[k], r4);
      }
    }
    // Lanes 29 to 31 are left out.
    v[0] = _mm256_insert_epi16(v[0], 0, 15);
    v[1] = _mm256_blend_epi32(v[1], y32(0), 0x80);
    const Y t = ym(v[0], v[1]);
    // The greatest of all lanes: the least of the complements.
    const int top = (uint16_t)~_mm_cvtsi128_si32(_mm_minpos_epu16(
        _mm_xor_si128(_mm_max_epu16(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1)), _mm_set1_epi32(-1))));
    if (top > best) {
      alignas(32) uint16_t o[LN];
      ys(o, at[0]);
      ys(o + 16, at[1]);
      best = top;
      bs = b;
      // The lowest lane that holds the best value, and the row noted for it.
      y0 = o[spot(a0 = _tzcnt_u32((bits(_mm256_cmpeq_epi16(v[0], y16(top))) & 0x55555555) |
                                  (bits(_mm256_cmpeq_epi16(v[1], y16(top))) & 0xaaaaaaaa)))];
    }
  }
  if (!best) return 0;
  if (best > left) return -1;
  // Room for the blocks, which back2() fills from the end, behind the pointers for mend2(); the empty block at the end
  // stands for the one behind the last.
  int sw, nb = (i1 - (i0 & ~15) + 32) / 3;
  Blk **const at = bb.get<Blk*>(2 * nb + 1), **to = at, *blk = (Blk*)(at + nb);
  const int end = nb;
  blk[nb] = Blk{};
  if ((nb = back2(S, S + bs, best, y0, a0, down, blk, end, sw, to)) < 0) return -1;
  blk += nb;
  nb = end - nb;
  const Blk& e = blk[nb - 1];
  // should not happen
  if (blk->a < A.lo || blk->b < B.lo || blk->b >= B.hi || e.a + e.n > A.hi || e.b + e.n > B.hi) return -1;
  sw += mend2(A, B, at, to);
  out = AlnHit{sw * g_unit, blk, nb, 0};
  return 1;
}
#endif

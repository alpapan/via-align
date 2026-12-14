// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xs.h: polish of an alignment by damped steps on the distances within each chain; no superposition is used.
// The objective is (pairs that fit) x lDDT (lDDT after Mariani et al., Bioinformatics 29:2722, 2013). A step gives
// every cell of a band of 16 diagonals its gain against the pairs aligned at present (the anchors), and a DP picks the
// best path made of blocks of four pairs or more.
// This is the linear step of a conditional-gradient method (Frank & Wolfe, Naval Res. Logist. Q. 3:95, 1956), damped by
// averaging the gains with those of the step before.
// Distances are byte codes of a third of an Angstrom. A tile is 4 rows x 16 diagonals: the cell of diagonal x and row r
// is byte 4 x + r of a vector.

#pragma once
#include "common.h"
#include "cpl.h"
#include "v3.h"
#if S128_SSE2
#include "s2.h"
#endif
#include <cstddef>

namespace xs {
typedef __m512i V;
using cpl::Pts;

enum {
  MAXR = 4096 - 64,  // most rows of the band
  ST = MAXR + 160,  // length of the arrays by place, with padding
  NG = MAXR / 4,  // most tiles (groups of four rows)
  TS = NG + 80,  // length of the arrays by tile, with padding
  BS = ST + 96,  // length of the byte arrays by place, with padding
  NS = 2,  // steps of one polish
  LOW = 9 << 18,  // bytes of Work::low
  ROOM = 1 << 19,  // bytes of Work::rows
  LROOM = 1 << 17,  // room for the anchor lists
  U = 32,  // units of a gain byte per 1.0
  SEV = 7  // anchors whose tk entries are added in one byte
};

// Settings of one of the NS steps, and the table made from them by Par::init().
struct Step {
  float mu, thr, soft, lam, open, stay;  // thr, soft: centre, width of the ramp of tf; lam: its base
  alignas(64) uint8_t tf[128];  // gain byte (128 = zero) by log code of a cell's own lDDT
};

// Settings of the polish and the lookup tables of its kernels; init() fills the tables.
struct Par {
  int ext, gap, lim, big, stick;
  float lout, fa, fb, l0, ln1, rho;
  Step s[NS];
  // Distance codes of chain A (ta) and chain B (tb) by a squared distance in seven bits. The saturating difference ta -
  // tb is the index into tk.
  alignas(64) uint8_t ta[128], tb[128];
  int16_t io[128];  // index with bits 3, 4 moved to 4, 5 and bit 5 to 3
  // tk: by ta - tb, lDDT thresholds kept (0 to 4), plus 32 where the couple counts in the total of A. ln, lc: logarithm
  // codes of a count. sk, lane: column offset (diagonal + row) and diagonal of each byte of a tile.
  uint8_t tk[128], ln[128], lc[128], sk[64], lane[64];
  // Lane indices. go: 0, 1 finish a running maximum over 16 lanes, 2 shifts by one diagonal, 3 is the first per-lane
  // tag merged into the scores. old[d], ix[k]: earlier gains and DP state for a band moved by d - 16 or k - 16
  // diagonals. The assembly sweep addresses tk to ix by fixed offsets from tk: their order must stay.
  int32_t go[4][16], old[33][16], ix[33][3][16];
#if SS_V3
  // The tables in pieces of sixteen entries for the 256-bit form in xs2.h, filled by init2().
  alignas(32) uint8_t ca[6][32], cb[6][32], wk[4][32], cl[8][32], cc[8][32], cf[NS][8][32], wf[NS][32];
  int from[NS];
  void init2();
#endif
  enum { KL = 28, OFF = 50 };  // log codes: steps per natural-log unit; code of log = 0

  // Fills all tables. sig: standard deviation (A) of the Gaussian blur of the lDDT thresholds. The fields of s[] that
  // tf is made from must be set before.
  void init(float sig) {
    enum { N = 32, AL = 47, C = 92 };  // near codes; shift of the far codes; centre of tk

    const float step = 512 / cpl::UNIT2;  // squared distance (A^2) per table index
    // A code is a third of an Angstrom; distances under 4.5 A share code 0. Near distances (index up to cpl::NEAR) take
    // codes 0 to N - 1, longer ones N to N + 2; from 16 A on the entries make ta - tb fall where tk keeps nothing.
    for (int t = 0; t < 128; t++) {
      const float d = sqrtf(t * step);
      int c = std::max(0, (int)lrintf(3 * d - 13.5f));
      const bool near = t <= cpl::NEAR, far = d >= 16;
      c = near ? std::min<int>(c, N - 1) : std::min(std::max<int>(c, N), N + 2);
      ta[t] = far ? 0 : near ? C + c : C - AL + c;
      tb[t] = far ? C - 1 : near ? c : c + AL;
    }
    // Expected number of the four lDDT thresholds (0.5, 1, 2, 4 A) kept by a difference of d codes under the blur.
    auto kept = [&](int d) {
      double x = abs(d) / 3., s = 0;
      for (double t : {.5, 1., 2., 4.})
        s += .5 * (dm::erf((t - x) / (sig * 1.41421)) - dm::erf((-t - x) / (sig * 1.41421)));
      return s;
    };
    // Two near distances give indices round C and count fully; one near and one longer give indices round C - AL and
    // count half. Twelve codes are 4 A, the widest threshold.
    for (int x = 0; x < 128; x++) {
      const int d = x - C, e = x - (C - AL);
      int k = 0;
      if (abs(d) <= 12) k = (int)floor(kept(d) + (d > 0 ? .51 : .49));
      else if (abs(e) <= 12) k = (int)floor(.5 * kept(e) + (e & 1 ? .25 : .75));
      tk[x] = k + (x >= 1 && (x < C - AL || x >= C - N + 1) ? 32 : 0);
    }
    // lc takes a count that was halved, at the middle of its bin (2 x + 0.5); ln takes a plain count.
    for (int x = 0; x < 128; x++) {
      lc[x] = lrintf(OFF + KL * dm::logf(x ? 2 * x + .5f : .5f));
      ln[x] = lrintf(KL * dm::logf(std::max(x, 1)));
      io[x] = (x & 64) | (x & 7) | (x & 24) << 1 | (x & 32) >> 2;
    }
    // tf: the index codes the logarithm of 4 x own lDDT, where own lDDT = C / 8 x (n1 + n2) / (n1 n2), C = thresholds
    // kept, n1 and n2 = near anchors in A and B. The gain is lam plus a ramp from 0 to 1 of width soft centred at thr.
    for (int k = 0; k < NS; k++) {
      Step& q = s[k];
      for (int x = 0; x < 128; x++)
        q.tf[x] =
            128 +
            lrintf(U * (q.lam +
                        std::min(1.f, std::max(0.f, (dm::expf((x - OFF) / (float)KL) / 4 - q.thr) / q.soft + .5f))));
    }
    for (int x = 0; x < 16; x++)
      go[0][x] = x < 4 ? x : (x & 12) - 1, go[1][x] = std::min(x, 7), go[2][x] = std::min(x + 1, 15), go[3][x] = 16 + x;
    for (int x = 0; x < 64; x++) lane[x] = x >> 2, sk[x] = (x >> 2) + (x & 3);
    for (int d = 0; d < 33; d++)
      // 16 + lane: earlier gain; lane itself where there is none
      for (int x = 0; x < 16; x++) old[d][x] = (unsigned)(x + d - 16) < 16 ? x + d : x;
    for (int k = 0; k < 33; k++)
      for (int x = 0; x < 16; x++) {
        const int y = k + x - 16;
        ix[k][0][x] = (unsigned)y < 16 ? y : 16;  // index 16 picks the fill value of the second operand
        ix[k][1][x] = y < 0 ? 16 : std::min(y, 15);
        ix[k][2][x] = y < -1 ? 16 : std::min(y + 1, 15);
      }
#if SS_V3
    init2();
#endif
  }
};

// Scratch for the polish of one line. A place is the index of a residue among those taken from its chain (take()). The
// assembly sweep addresses several groups of fields by offsets, so the order within these groups must stay.
struct Work {
  V low[LOW / 64];  // divided anew for every line, from its end downwards
  // xa, xb: packed coordinates by place, [0] = x, y and [1] = z, w as 16-bit words. c0 to qo: one entry a tile,
  // addressed by the sweep in this order from c0; end: byte offset in Work where the anchor list of the tile ends. L,
  // R: for every group of four rows the block on its left and on its right.
  alignas(64) int32_t xa[2][ST], xb[2][ST], c0[TS], c1[TS], so[TS], sh[TS], mv[TS], end[TS], qo[TS], pad0[16],
      L[NG + 48], pad1[16], R[NG + 48];
  alignas(64) int16_t map[ST], made[ST], col[ST];
  // ta, tb: residue of each place. pi, pj: places of the anchors in A and B. po: start of an anchor's row of B codes in
  // rows, in units of 8 bytes. act: the entry of each anchor that lists() copies into the lists.
  alignas(64) uint16_t ta[ST], tb[ST], slot[ST], pi[ST], pj[ST], po[ST], act[ST];
  // Addressed by the sweep in this order. e: diagonal of the present path in each row; rowp, colp: bytes taken off the
  // gains of a row or column; tot: near anchors of every column of B (from byte 64 on).
  alignas(64) uint8_t e[BS], rowp[BS], colp[BS], tot[BS];
  uint64_t g4[NG + 16];  // by group with anchors: four row offsets as po, 16 bits each
  uint32_t was[ST / 32];  // a bit a row: the row is on the present path
  V kc[12];  // vector constants and results of the sweep, see there
  int32_t kd[16];  // scalar constants of the sweep, set in run()
  V keep[NG + 1], Y[MAXR + 1];  // keep: gains of the step before, by tile; Y: DP rows
  Blk cur[2][NG + 8];
#if SS_V3
  alignas(64) int32_t dp[192];  // used by xs2.h
#endif
#if S128_SSE2
  __m128i tail[12];  // see planes() in xs_sse2.h
  bool narrow[2];
#endif
  V (*pa)[6], (*pb)[6];  // coordinate planes of A and B, 64 places each (planes())
  // gm: by chunk of 64 places and anchor place, a bit for each group of four places of A with a code other than 0; ga:
  // the masks that lists() reads, by anchor; list: the anchor lists of all tiles.
  uint16_t *gm, *ga, *list;
  int na, nb, ng, stride, gs, lroom;  // na, nb: chunks of 64 places; ng: tiles; gs: stride of gm, ga
  alignas(64) uint8_t pad2[64], rows[ROOM + 256];  // by anchor: codes to the places of B, then of A
};

// The numbers 0 to 31 in 16-bit lanes; iota32: 0 to 15 in 32-bit lanes. The functions after them are shorthands.
static inline V iota16() {
  return _mm512_set_epi16(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8,
                          7, 6, 5, 4, 3, 2, 1, 0);
}

static inline V iota32() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

static inline V ld(const void* p) { return _mm512_load_si512(p); }

static inline V ldu(const void* p) { return _mm512_loadu_si512(p); }

static inline void st(void* p, V v) { _mm512_store_si512(p, v); }

static inline void stu(void* p, V v) { _mm512_storeu_si512(p, v); }

static inline V d32(int x) { return _mm512_set1_epi32(x); }

static inline V w16(int x) { return _mm512_set1_epi16(x); }

static inline V b8(int x) { return _mm512_set1_epi8(x); }

// Fills p[lo .. hi-1] with v, sixteen entries at a time from the top; may write up to 16 entries below lo.
static inline void down(int32_t* p, int lo, int hi, V v) {
  do hi -= 16, stu(p + hi, v);
  while (hi > lo);
}

// Copies residues lo .. hi-1 of the chain to the places from `at` on: packed coordinates of cpl.h times eight into x,
// residue numbers into t. It works in sixteens and may write past the last place.
static inline void take(const Pts& P, int lo, int hi, int at, int32_t (*x)[ST], uint16_t* t) {
  __m256i v = _mm256_add_epi16(_mm512_castsi512_si256(iota16()), _mm256_set1_epi16(lo));
  for (; lo <= hi; lo += 16, at += 16, v = _mm256_add_epi16(v, _mm256_set1_epi16(16))) {
    stu(x[0] + at, _mm512_slli_epi16(ldu(P.xy + lo), 3));
    stu(x[1] + at, _mm512_slli_epi16(ldu(P.zw + lo), 3));
    _mm256_storeu_si256((__m256i*)(t + at), v);
  }
}

// Splits the r places of x into n chunks of 64: p[c][0,1] = x, [2,3] = y, [4,5] = z. The two vectors of a coordinate
// hold alternate 128-bit lanes, so that the pack in rows_of() gives the 64 bytes in the order of the places. The 64
// places behind r are first set far from all others.
static inline void planes(int32_t (*x)[ST], int r, int n, V (*p)[6]) {
  const V far = _mm512_add_epi16(d32(x[0][0]), w16(0x4000)), ev = _mm512_add_epi16(iota16(), iota16()),
          od = _mm512_add_epi16(ev, w16(1));
  for (int u = 0; u < 64; u += 16) stu(x[0] + r + u, far), stu(x[1] + r + u, ev);
  for (int c = 0; c < n; c++) {
    const int32_t *a = x[0] + 64 * c, *b = x[1] + 64 * c;
    auto two = [&](const int32_t* s, V ix, V* o) {
      const V u = _mm512_permutex2var_epi16(ld(s), ix, ld(s + 16)),
              v = _mm512_permutex2var_epi16(ld(s + 32), ix, ld(s + 48));
      o[0] = _mm512_shuffle_i64x2(u, v, 0x88);
      o[1] = _mm512_shuffle_i64x2(u, v, 0xdd);
    };
    two(a, ev, p[c]);
    two(a, od, p[c] + 2);
    two(b, ev, p[c] + 4);
  }
}

// Rows of distance codes from n anchors to the N chunks of 64 places from chunk c on, in chain A (ISA) or B. The
// squared distance saturates to seven bits and is looked up in tab (Par::ta or tb). For A, gm is filled as well.
template <int N, bool ISA> static inline void rows_of(Work& w, int c, int n, uint8_t* dst, const uint8_t* tab) {
  const V t0 = ld(tab), t1 = ld(tab + 64);
  V p[N][6];
  const uint16_t* at = ISA ? w.pi : w.pj;
  const int16_t *xy = (const int16_t*)(ISA ? w.xa : w.xb)[0], *zw = (const int16_t*)(ISA ? w.xa : w.xb)[1];
  for (int u = 0; u < N; u++)
    for (int d = 0; d < 6; d++) p[u][d] = (ISA ? w.pa : w.pb)[c + u][d];
  const int stride = w.stride, gs = w.gs;
  dst += 64 * c;
  for (int k = 0; k < n; k++) {
    const size_t i = at[k];
    const V x = w16(xy[2 * i]), y = w16(xy[2 * i + 1]), z = w16(zw[2 * i]);
    uint8_t* o = ISA ? dst : dst + 8 * (size_t)w.po[k];
#pragma GCC unroll 3
    for (int u = 0; u < N; u++) {
      V d[2];
#pragma GCC unroll 2
      for (int h = 0; h < 2; h++) {
        const V a = _mm512_sub_epi16(p[u][h], x), b = _mm512_sub_epi16(p[u][2 + h], y),
                e = _mm512_sub_epi16(p[u][4 + h], z);
        d[h] = _mm512_adds_epi16(_mm512_add_epi16(_mm512_mulhrs_epi16(a, a), _mm512_mulhrs_epi16(b, b)),
                                 _mm512_mulhrs_epi16(e, e));
      }
      const V r = _mm512_permutex2var_epi8(t0, _mm512_packs_epi16(d[0], d[1]), t1);
      st(o + 64 * u, r);
      if (ISA) _store_mask16((__mmask16*)&w.gm[(c + u) * gs + i], _mm512_test_epi32_mask(r, r));
    }
    if (ISA) dst += stride;
  }
}

// rows_of() over all nch chunks, two or three at a time.
template <bool ISA> static inline void part(Work& w, int nch, int n, uint8_t* dst, const uint8_t* tab) {
  int c = 0;
  for (; nch - c > 3 || nch - c == 2; c += 2) rows_of<2, ISA>(w, c, n, dst, tab);
  if (nch - c == 3) rows_of<3, ISA>(w, c, n, dst, tab);
  else if (nch - c == 1) rows_of<1, ISA>(w, c, n, dst, tab);
}

// Makes one list for all tiles: for tile g the entries of the anchors (of n) whose mask in ga has its bit, padded with
// zeros to a multiple of SEV. est: couples on the present path. Returns the length of the list, -1 if it lacks room.
static inline int lists(Work& w, int n, int& est) {
  int q = 0;
  est = 0;
  const int ng = w.ng, l0 = (char*)w.list - (char*)&w;
  for (int g = 0; g < ng; g++) {
    const V bit = w16(1 << (g & 15));
    const uint16_t* gm = w.ga + (g >> 4) * w.gs;
    uint16_t* l = w.list + q;
    int m = 0;
    for (int k = 0; k < n; k += 32) {
      const __mmask32 on = _mm512_test_epi16_mask(ld(gm + k), bit);
#if SS_NATIVE
      V x;
      asm("vpxord %0, %0, %0\n\tvpcompressw %1, %0%{%2%}%{z%}" : "=&v"(x) : "v"(ld(w.act + k)), "Yk"(on));
#else
      const V x = _mm512_maskz_compress_epi16(on, ld(w.act + k));
#endif
      stu(l + m, x);
      m += __builtin_popcount(_cvtmask32_u32(on));
    }
    _mm_storeu_si128((__m128i*)(l + m), _mm_setzero_si128());
    est += m * __builtin_popcount(w.was[g >> 3] >> 4 * (g & 7) & 15);
    q += SEV * ((m + 6) * 9363 >> 16);  // (m + 6) * 9363 >> 16 is (m + 6) / 7
    w.end[g] = l0 + 2 * q;
    if (q + n + 64 > w.lroom) return -1;
  }
  w.end[ng] = l0 + 2 * q;
  return q;
}

// Counts the near anchors of every column of B (codes without bit 6) in N chunks from c on, as running sums after each
// of the n groups that have anchors (E = 2 or 4 rows read a group). The sums lie in rows of 64 * nb bytes that run
// downwards from xa into low; the totals go to tot.
template <int N, int E> static inline void sums(Work& w, int c, int n) {
  const uint8_t* p = w.rows + 64 * c;
  const V bit = _mm512_set1_epi64(0x40ull << 56);
  const int qs = 64 * w.nb;
  uint8_t* q = (uint8_t*)w.xa - qs + 64 * c;
  V s[N];
  for (int u = 0; u < N; u++) st(q + 64 * u, s[u] = _mm512_setzero_si512());
  for (int k = 0; k < n; k++) {
    const uint64_t x = w.g4[k];
    q -= qs;
    const uint8_t *a = p + 8 * (x & 0xffff), *b = p + 8 * (x >> 32 & 0xffff), *d = p + 8 * (x >> 16 & 0xffff),
                  *e = p + 8 * (x >> 48);
#pragma GCC unroll 4
    for (int u = 0; u < N; u++) {
      // 1 where bit 6 of the code is clear, else 0
      auto f = [&](const uint8_t* r) { return _mm512_gf2p8affine_epi64_epi8(ld(r + 64 * u), bit, 1); };
      V t = _mm512_add_epi8(f(a), f(b));
      if (E > 2) t = _mm512_add_epi8(t, _mm512_add_epi8(f(d), f(e)));
      st(q + 64 * u, s[u] = _mm512_add_epi8(s[u], t));
    }
  }
  for (int u = 0; u < N; u++) st(w.tot + 64 + 64 * (c + u), s[u]);
}

// The same over all nb chunks, up to four at a time.
template <int E> static inline void sums(Work& w, int n) {
  int c = 0;
  const int nb = w.nb;
  for (; nb - c > 4; c += 3) sums<3, E>(w, c, n);
  if (nb - c == 4) sums<4, E>(w, c, n);
  else if (nb - c == 3) sums<3, E>(w, c, n);
  else if (nb - c == 2) sums<2, E>(w, c, n);
  else sums<1, E>(w, c, n);
}

// Couples, gains and DP of a step in one loop: the DP waits on its own results, the couples wait on loads. kc: 0, 1 =
// Step::tf; 2 = bonus for staying on the path; 3 = even bytes; 4 = ones; 5, 6 = worth of C; 7, 8 = worth of (n1 + n2) /
// 2. Results: 9, 10 = sums of these two along the present path; 11 = the last row of the DP.
#if SS_NATIVE
// One anchor against a tile: the codes of the four rows of A, less the codes of B gathered for the 64 cells, through
// tk.
#define XS_ONE(a, b, i)                                                                                             \
  "vpbroadcastd (%[pa],%[" i "],8), %%zmm" a "\n vpermb (%[pb],%[" i "],8), %%zmm10, %%zmm" b "\n vpsubusb %%zmm" b \
  ", %%zmm" a ", %%zmm" a "\n vpermi2b %%zmm19, %%zmm18, %%zmm" a "\n"
// Operands: entry of tile g (XS_NEXT: of the next tile) in the k-th array from Work::c0; kc[k]; kd[k]; the k-th 64
// bytes from Par::tk.
#define XS_TILE(k) "%c[T]+" #k "*%c[TS](%[w],%[g])"
#define XS_NEXT(k) "4+" XS_TILE(k)
#define XS_KC(k) "%c[K]+64*" #k "(%[w])"
#define XS_KD(k) "%c[K]+768+4*" #k "(%[w])"
#define XS_P(k) "%c[PT]+64*" #k "(%[P])"

// XS_SCAN: one stage of a running maximum over the lanes. XS_ROW: one row of the DP, stored in Work::Y. XS_MID: a row
// that is not the last of its tile.
#define XS_SCAN(op, a) op ", %%zmm0\n vpmaxsd %%zmm0, %%zmm7, %%zmm7\n"
#define XS_ROW(r, O, C, M)                                                                                             \
  "vpmaxsd %%zmm" O ", %%zmm15, %%zmm7\n vmovdqa64 %%zmm7, %c[Y]+64*" #r                                               \
  "(%[w],%[k],8)\n vpternlogd $0xea, %%zmm16, %%zmm24, %%zmm" O "\n vpmaxsd %%zmm" O ", %%zmm15, %%zmm15\n" M          \
  "vpternlogd $0xea, %%zmm16, %%zmm24, %%zmm7\n vpaddd %%zmm26, %%zmm16, %%zmm16\n" XS_SCAN("vpshufd $0x90, %%zmm7", ) \
      XS_SCAN("vpshufd $0x40, %%zmm7", ) XS_SCAN("vpermd %%zmm7, %%zmm27", ) XS_SCAN("vpermd %%zmm7, %%zmm28", )
#define XS_MID(r, O, C)                                                                                             \
  XS_ROW(r, O, C, "vpaddd %%zmm" C ", %%zmm15, %%zmm7\n")                                                           \
  "vpmaxsd %%zmm7, %%zmm14, %%zmm14\n vpsubd %%zmm" C ", %%zmm17, %%zmm" O "\n vpaddd %%zmm14, %%zmm" O ", %%zmm" O \
  "\n vpermd %%zmm14, %%zmm29, %%zmm14\n"

// One step over all tiles. FIRST: there are no earlier gains to average with. LAST: the gains are not kept and the sums
// along the path are not taken. SH: the gains are masked with kd[0] before the DP. Fills Work::Y and kc[9..11].
template <int FIRST, int LAST, int SH> static inline void sweep(Work& w, const Par& P) {
  const void *l = w.list, *pa = w.rows + 64 * w.nb;
  size_t g = -4, k = -32, e, pb, x, y, t, u;
  asm volatile(
    "vmovdqa64 " XS_P(0) ", %%zmm18\n vmovdqa64 " XS_P(1) ", %%zmm19\n vmovdqa64 " XS_P(2) ", %%zmm22\n vmovdqa64 " XS_P(3) ", %%zmm23\n"
    "vmovdqa64 " XS_P(8) ", %%zmm27\n vmovdqa64 " XS_P(9) ", %%zmm28\n vmovdqa64 " XS_P(10) ", %%zmm29\n vmovdqa64 " XS_P(11) ", %%zmm16\n"
    "vpbroadcastq " XS_KD(8) ", %%zmm20\n vpbroadcastd " XS_KD(10) ", %%zmm21\n vpbroadcastd " XS_KD(1) ", %%zmm24\n vpbroadcastd " XS_KD(5) ", %%zmm25\n vpbroadcastd " XS_KD(11) ", %%zmm26\n"
    "vmovdqa64 %%zmm25, %%zmm11\n vmovdqa64 %%zmm25, %%zmm12\n vmovdqa64 %%zmm25, %%zmm13\n vmovdqa64 %%zmm25, %%zmm15\n vpxor %%xmm14, %%xmm14, %%xmm14\n vpxord %%xmm30, %%xmm30, %%xmm30\n vpxord %%xmm31, %%xmm31, %%xmm31\n"
    ".p2align 6\n1:\n"  // couples of the next tile, SEV anchors a round
    "movslq " XS_NEXT(1) ", %[pb]\n mov " XS_NEXT(5) ", %k[e]\n vmovdqa64 " XS_P(6) ", %%zmm10\n vpaddd " XS_NEXT(2) "%{1to16%}, %%zmm10, %%zmm10\n"
    "lea %c[R](%[w],%[pb]), %[pb]\n add %[w], %[e]\n vpxor %%xmm8, %%xmm8, %%xmm8\n vpxor %%xmm9, %%xmm9, %%xmm9\n cmp %[l], %[e]\n je 3f\n"
    "2:\n mov (%[l]), %[x]\n mov 6(%[l]), %[y]\n add $14, %[l]\n"
    "movzwl %w[x], %k[t]\n" XS_ONE("0", "1", "t") "bextr %[b16], %[x], %[u]\n" XS_ONE("2", "3", "u") "bextr %[b32], %[x], %[t]\n" XS_ONE("4", "5", "t") "vpaddusb %%zmm2, %%zmm0, %%zmm0\n"
    "shr $48, %[x]\n" XS_ONE("6", "7", "x") "bextr %[b16], %[y], %[u]\n" XS_ONE("1", "3", "u") "vpaddusb %%zmm6, %%zmm4, %%zmm4\n bextr %[b32], %[y], %[t]\n" XS_ONE("2", "5", "t")
    "vpaddusb %%zmm4, %%zmm0, %%zmm0\n shr $48, %[y]\n" XS_ONE("6", "7", "y") "vpaddusb %%zmm2, %%zmm1, %%zmm1\n vpaddusb %%zmm6, %%zmm0, %%zmm0\n vpaddusb %%zmm1, %%zmm0, %%zmm0\n"
    "vpandd %%zmm21, %%zmm0, %%zmm1\n vgf2p8affineqb $0, %%zmm20, %%zmm0, %%zmm0\n vpaddusb %%zmm1, %%zmm8, %%zmm8\n vpaddb %%zmm0, %%zmm9, %%zmm9\n cmp %[l], %[e]\n jne 2b\n"
    "3:\n test %[g], %[g]\n js 4f\n"  // four rows of the DP
    "movslq " XS_TILE(3) ", %[t]\n .if %c[SH]\n vpandd " XS_KD(0) "%{1to16%}, %%zmm17, %%zmm17\n .endif\n"
    "vmovdqa64 " XS_KC(3) ", %%zmm0\n vpmaddubsw %%zmm17, %%zmm0, %%zmm0\n vpsraw $8, %%zmm17, %%zmm1\n vpmaddwd " XS_KC(4) ", %%zmm0, %%zmm2\n"
    "vmovdqa64 %%zmm2, %%zmm3\n vpdpwssd " XS_KD(2) "%{1to16%}, %%zmm1, %%zmm3\n vmovdqa64 %%zmm3, %%zmm4\n vpdpwssd " XS_KD(3) "%{1to16%}, %%zmm0, %%zmm4\n vmovdqa64 %%zmm4, %%zmm5\n vpdpwssd " XS_KD(3) "%{1to16%}, %%zmm1, %%zmm5\n"
    "vmovdqa64 %c[PT]+64*45(%[P],%[t]), %%zmm0\n vpermt2d %%zmm25, %%zmm0, %%zmm15\n vpermt2d %%zmm25, %%zmm0, %%zmm11\n vpermt2d %%zmm25, %%zmm0, %%zmm12\n vpermt2d %%zmm25, %%zmm0, %%zmm13\n"
    "vpbroadcastd " XS_KD(4) ", %%zmm1\n vmovdqa64 %c[PT]+64*46(%[P],%[t]), %%zmm6\n vpermi2d %%zmm25, %%zmm14, %%zmm6\n vpaddd %%zmm1, %%zmm6, %%zmm6\n vpaddd %%zmm1, %%zmm5, %%zmm17\n"
    "vmovdqa64 %c[PT]+64*47(%[P],%[t]), %%zmm0\n vpermt2d %%zmm25, %%zmm0, %%zmm14\n"
    XS_MID(0, "11", "2") XS_MID(1, "12", "3") XS_MID(2, "13", "4") XS_ROW(3, "6", "5", "vpaddd %%zmm5, %%zmm15, %%zmm15\n vmovdqa64 %%zmm15, %%zmm7\n") "vpmaxsd %%zmm7, %%zmm14, %%zmm14\n"
    "cmp " XS_KD(6) ", %k[g]\n je 5f\n"
    "4:\n movslq 20+" XS_NEXT(6) ", %[t]\n movslq " XS_NEXT(6) ", %[u]\n"  // gains of the next tile
    "vmovdqu64 %c[E]+3*%c[BS]+64-%c[R](%[pb]), %%zmm0\n vpsubb (%[pb],%[t]), %%zmm0, %%zmm0\n vpaddb (%[pb],%[u]), %%zmm0, %%zmm0\n vpermb %%zmm0, %%zmm10, %%zmm0\n"
    "vpsrlw $1, %%zmm8, %%zmm1\n vpavgb %%zmm0, %%zmm9, %%zmm2\n vpbroadcastd %c[E]+4(%[w],%[g]), %%zmm3\n vpcmpeqb " XS_P(7) ", %%zmm3, %%k1\n"
    ".if !%c[LAST]\n vpmovm2b %%k1, %%zmm3\n vpdpbusd %%zmm3, %%zmm8, %%zmm30\n vpdpbusd %%zmm3, %%zmm2, %%zmm31\n .endif\n"
    "vmovdqa64 " XS_P(4) ", %%zmm4\n vpermt2b " XS_P(5) ", %%zmm1, %%zmm4\n vpermi2b %%zmm23, %%zmm22, %%zmm9\n vpsubusb %%zmm9, %%zmm4, %%zmm4\n"
    "vmovdqa64 %%zmm22, %%zmm5\n vpermt2b %%zmm23, %%zmm2, %%zmm5\n vpaddusb %%zmm4, %%zmm5, %%zmm5\n vpermi2b %%zmm23, %%zmm22, %%zmm0\n vpsubusb %%zmm0, %%zmm5, %%zmm5\n"
    "vmovdqa64 " XS_KC(0) ", %%zmm17\n vpermt2b " XS_KC(1) ", %%zmm5, %%zmm17\n"
    "vmovdqa64 " XS_KC(5) ", %%zmm6\n vpermt2b " XS_KC(6) ", %%zmm1, %%zmm6\n vmovdqa64 " XS_KC(7) ", %%zmm7\n vpermt2b " XS_KC(8) ", %%zmm2, %%zmm7\n"
    "vpsubusb %%zmm7, %%zmm6, %%zmm0\n vpsubusb %%zmm6, %%zmm7, %%zmm7\n vpaddusb %%zmm0, %%zmm17, %%zmm17\n vpsubusb %%zmm7, %%zmm17, %%zmm17\n"
    ".if !%c[FIRST]\n movslq " XS_NEXT(4) ", %[t]\n vmovdqa64 %c[PT]+64*12(%[P],%[t]), %%zmm0\n vpermi2d %c[KP]+64(%[w],%[k],2), %%zmm17, %%zmm0\n vpavgb %%zmm0, %%zmm17, %%zmm17\n .endif\n"
    ".if !%c[LAST]\n vmovdqa64 %%zmm17, %c[KP]+64(%[w],%[k],2)\n .endif\n"
    "vpaddusb " XS_KC(2) ", %%zmm17, %%zmm17%{%%k1%}\n vpbroadcastd %c[E]+%c[BS]+4(%[w],%[g]), %%zmm0\n vpermb %c[E]+2*%c[BS]+64-%c[R](%[pb]), %%zmm10, %%zmm1\n"
    "vpsubusb %%zmm0, %%zmm17, %%zmm17\n vpsubusb %%zmm1, %%zmm17, %%zmm17\n vpxord " XS_KD(12) "%{1to16%}, %%zmm17, %%zmm17\n"
    "add $4, %[g]\n add $32, %[k]\n add $4, %[pa]\n jmp 1b\n"
    "5:\n vmovdqa64 %%zmm30, " XS_KC(9) "\n vmovdqa64 %%zmm31, " XS_KC(10) "\n vmovdqa64 %%zmm14, " XS_KC(11) "\n"
    : [l] "+r"(l), [pa] "+r"(pa), [g] "+r"(g), [k] "+r"(k), [e] "=&r"(e), [pb] "=&r"(pb), [x] "=&r"(x), [y] "=&r"(y), [t] "=&r"(t), [u] "=&r"(u)
    : [w] "r"(&w), [P] "r"(&P), [b16] "r"(0x1010ul), [b32] "r"(0x1020ul), [T] "i"(offsetof(Work, c0)), [TS] "i"(4 * TS), [E] "i"(offsetof(Work, e)), [BS] "i"((int)BS), [K] "i"(offsetof(Work, kc)),
      [KP] "i"(offsetof(Work, keep)), [Y] "i"(offsetof(Work, Y) + 64), [R] "i"(offsetof(Work, rows)), [PT] "i"(offsetof(Par, tk)), [FIRST] "i"(FIRST), [LAST] "i"(LAST), [SH] "i"(SH)
    : "cc", "memory", "k1", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
      "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25", "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31");
}
#endif
// Takes the blocks of a path from the last to the first and records the pair of every row and, for every group of four
// rows, the block on its left and the block on its right.
struct Lay {
  Work& w;
  int l, r;
  V next;

  // Records one block (window rows a..a+n-1 on columns b..b+n-1): writes the column of each row to w.map and extends
  // w.L and w.R, the block to the left and to the right of each group of four rows. Call from the last block to the
  // first.
  inline void block(int a, int b, int n) {
    V v = _mm512_add_epi16(iota16(), w16(b));
    int i = a, k = n;
    for (; k > 32; k -= 32, i += 32, v = _mm512_add_epi16(v, w16(32))) stu(w.map + i, v);
    _mm512_mask_storeu_epi16(w.map + i, _bzhi_u32(~0u, k), v);
    const unsigned d = (unsigned)(b - a) << 16;  // entries of L, R: diagonal (b - a) << 16 | a row
    const int gl = (a + 2) >> 2, gr = (a + n + 1) >> 2;
    // L holds the end row of the left block, R the first row of the right block; behind the last block R names that
    // block.
    down(w.L, gl, l, d32(d | (a + n)));
    l = gl;
    const V me = d32(d | a);
    if (r < 0) next = me, r = w.ng;
    down(w.R, gr, r, next);
    r = gr;
    next = me;
  }

  // Closes the lists: the groups before the first block get that block on both sides.
  inline void end() {
    down(w.L, 0, l, next);
    down(w.R, 0, r, next);
  }
};
#if SS_V3
#include "xs2.h"
#else
// Refines the alignment blk[0..nblk) of chains A (LA residues) and B (LB residues) in NS damped steps and writes the
// new blocks, in chain numbering, to out. Returns their number; 0 means that the alignment stays as it came (too short,
// too long for the buffers, or nothing changed in the first step).
static inline int run(Work& w, const Par& P, const Pts& A, int LA, const Pts& B, int LB, const Blk* blk, int nblk,
                      Blk* out) {
  // Both chains are copied into windows: the aligned stretch with P.ext residues on either side, long gaps cut short.
  // ra, rb: rows of A and columns of B taken so far; m: aligned pairs; PB: bits of a path pointer; sh: shift of gains.
  int ra = 0, rb = 0, m = 0, nc = nblk, PB = 4, sh = 0;
  Blk* cur = w.cur[0];
  uint8_t* const colp = w.colp + 64;
  const V zero = _mm512_setzero_si512(), none = d32(-1);
  {
    // An upper bound on the window of A sets the width of the pointer field and, in long windows, the shift of the
    // gains.
    int span = 2 * P.ext + 8 + blk[0].n;
    for (int u = 1; u < nblk; u++) span += blk[u].n + std::min(blk[u].a - blk[u - 1].a - blk[u - 1].n, 2 * P.gap + 1);
    if (span > MAXR || nblk > NG) return NO_ROOM("xs.h");
    PB = 36 - _lzcnt_u32(span);
    if (PB > 12)
      for (sh = PB - 13; 4 * U * span >> sh >> (30 - PB);) sh++;
  }
  int cut[2][64], nu[2] = {0, 0};  // window places of the shortened gaps, and their counts
  {
    int lo = std::max(0, blk[0].a - P.ext), lob = std::max(0, blk[0].b - P.ext);
    const int ga = P.gap, gb = P.gap + 8;  // residues kept on each side of a shortened gap, in A and B
    for (int u = 0; u < nblk; u++) {
      const Blk b = blk[u];
      const int ae = b.a + b.n, be = b.b + b.n;
      const bool last = u + 1 == nblk;
      if (ra + ae - lo + 2 * ga + P.ext + 8 > MAXR || rb + be - lob + 2 * gb + P.ext + 24 > MAXR)
        return NO_ROOM("xs.h");
      cur[u] = Blk{(uint16_t)(ra + b.a - lo), (uint16_t)(rb + b.b - lob), b.n};  // the block in window numbering
      m += b.n;
      // A gap of more than twice the kept margin plus one residue is shortened; one place of the window is left free to
      // mark the cut.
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
  // ng: groups of four rows; na, nb: vectors of 64 places in A and B; stride: bytes of the distance row of an anchor.
  const int ng = w.ng = (ra + 3) >> 2, na = w.na = (ra + 63) >> 6, nb = w.nb = (rb + 63) >> 6,
            stride = w.stride = 64 * (na + nb), s8 = stride >> 3, qs = 64 * nb, R32 = (ra + 31) & ~31,
            gs = w.gs = R32 + 32;
  const int room = std::min<int>(ROOM / stride, 65535 / s8) - 1;  // anchor rows that fit the buffer and a 16-bit offset
  {
    // The arrays whose size depends on the window are carved downwards from the top of w.low.
    V* p = w.low + LOW / 64 - (std::min(ng, room) + 2) * nb - 1;
    auto cut = [&](int n) { return p -= n; };
    w.pa = (V(*)[6])cut(6 * na);
    w.pb = (V(*)[6])cut(6 * nb);
    w.gm = (uint16_t*)cut(na * gs / 32);
    w.ga = (uint16_t*)cut(na * gs / 32 + 1);
    w.lroom = std::min<int>(LROOM, ng * (m + 2 * P.ext + 8) + 2 * gs);
    w.list = (uint16_t*)cut(w.lroom / 32 + 1);
  }
  int K = 1;
  while (m > K * P.big || 3 * m > 2 * K * (room - 16)) K *= 2;  // every K-th pair is an anchor
  if (K > 16) return NO_ROOM("xs.h");
  // mask of the rows, 32 at a time, that may be anchors
  const __mmask32 par = K == 1 ? ~0u : K == 2 ? 0x55555555u : K == 4 ? 0x11111111u : K == 8 ? 0x01010101u : 0x00010001u;
  {
    // Bytes per row and per column: P.lout (in steps of 1/U) on rows outside the present alignment, 255 on the places
    // of cuts and beyond the ends of the windows, 0 elsewhere.
    const V lo = b8(lrintf(P.lout * U));
    const int f = cur[0].a, e = cur[nc - 1].a + cur[nc - 1].n;
    for (int c = 0; c < na; c++) st(w.rowp + 64 * c, zero);
    for (int c = 0; c < nb; c++) st(colp + 64 * c, zero);
    _mm512_mask_storeu_epi8(w.rowp, _bzhi_u64(~0ull, f), lo);
    stu(w.rowp + e, lo);
    stu(w.rowp + ra, none);
    st(w.colp, none);
    stu(colp + rb, none);
    for (int k = 0; k < nu[0]; k++) w.rowp[cut[0][k]] = 255;
    for (int k = 0; k < nu[1]; k++) colp[cut[1][k]] = 255;
  }
  planes(w.xa, ra, na, w.pa);
  planes(w.xb, rb, nb, w.pb);
  uint8_t* const rows = w.rows;
  // Slot 0 is an empty anchor row; real anchors take slots from 1 on.
  for (int c = 0; c < na + nb; c++) st(rows + 64 * c, c < nb ? none : zero);
  int slots = 1;
  for (int i = 0; i < R32; i += 32) st(w.map + i, none), st(w.made + i, none), st(w.slot + i, zero), w.was[i >> 5] = 0;
  {
    Lay y{w, ng, -1, zero};
    for (int u = nc - 1; u >= 0; u--) y.block(cur[u].a, cur[u].b, cur[u].n);
    y.end();
  }
  float L = P.l0, per = 0;  // L: estimate of the lDDT of the line, starting at P.l0
  {
    // Constants of the sweep that hold for all steps (scalars kd, vectors kc).
    const int one = 2 << PB >> sh, c = 255 << sh & 255;
    int32_t* k = w.kd;
    k[0] = c * 0x1010101u;
    k[1] = -2 << PB;
    k[2] = one;
    k[3] = one << 16;
    k[5] = -(1 << 30);
    k[6] = 4 * ng - 4;
    k[8] = 0;
    k[9] = 0x20408000;
    k[10] = 0x1f1f1f1f;
    k[11] = 16;
    k[12] = 0x80808080;
    w.kc[3] = w16(1);
    w.kc[4] = d32(one);
  }
  for (int sp = 0; sp < NS; sp++) {
    const Step& S = P.s[sp];
    // The band: the first column c0 of each group of four rows, from the diagonals of the blocks on its left and right.
    {
      V mid = _mm512_add_epi32(_mm512_slli_epi32(iota32(), 3), d32(3)), last = d32(-16), before = zero;
      const V lo16 = d32(0xffff);
      for (int g = 0; g < ng; g += 16, mid = _mm512_add_epi32(mid, d32(128))) {
        const V l = ld(w.L + g), r = ld(w.R + g), was = ld(w.c0 + g);
        const V dl = _mm512_srai_epi32(l, 16), dr = _mm512_srai_epi32(r, 16),
                t = _mm512_add_epi32(_mm512_and_si512(l, lo16), _mm512_and_si512(r, lo16)),
                sum = _mm512_add_epi32(dl, dr);
        const V p = _mm512_add_epi32(mid, _mm512_add_epi32(dl, dl)),
                q = _mm512_add_epi32(mid, _mm512_add_epi32(dr, dr));
        V y = _mm512_min_epi32(p, _mm512_max_epi32(_mm512_add_epi32(t, sum), q));
        y = _mm512_mask_mov_epi32(y, _mm512_cmpgt_epi32_mask(dr, dl),
                                  _mm512_mask_mov_epi32(q, _mm512_cmplt_epi32_mask(mid, t), p));
        y = _mm512_mask_add_epi32(y, _mm512_cmple_epi32_mask(_mm512_abs_epi32(_mm512_sub_epi32(dl, dr)), d32(P.lim)),
                                  mid, sum);
        y = _mm512_srai_epi32(_mm512_sub_epi32(y, d32(18)), 1);
        // After the first step a group keeps its former column if the new one is within P.stick of it.
        if (sp)
          y = _mm512_mask_mov_epi32(
              y, _mm512_cmple_epi32_mask(_mm512_abs_epi32(_mm512_sub_epi32(y, was)), d32(P.stick)), was);
        // Running maximum across lanes and vectors: the first columns never fall from one group to the next.
        y = _mm512_min_epi32(_mm512_max_epi32(y, last), d32(rb));
        y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 15));
        y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 14));
        y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 12));
        y = _mm512_max_epi32(y, _mm512_alignr_epi32(y, last, 8));
        if (!g) before = _mm512_sub_epi32(_mm512_permutexvar_epi32(zero, y), d32(4));
        const V in = _mm512_and_si512(y, d32(63)),
                // offset in the 64-byte line if it holds all 19 columns of a tile
                so = _mm512_maskz_mov_epi32(_mm512_cmple_epi32_mask(in, d32(45)), in);
        st(w.c1 + g, _mm512_sub_epi32(y, so));
        st(w.so + g, _mm512_mullo_epi32(so, d32(0x1010101)));
        st(w.c0 + g, y);
        // sh: shift of the band against the group before, as an offset into a table of Par; mv: its shift against the
        // former step (32 << 6 in the first step).
        st(w.sh + g,
           _mm512_mullo_epi32(
               _mm512_min_epi32(_mm512_add_epi32(_mm512_sub_epi32(y, _mm512_alignr_epi32(y, before, 15)), d32(12)),
                                d32(32)),
               d32(192)));
        st(w.mv + g,
           sp ? _mm512_slli_epi32(_mm512_min_epu32(_mm512_add_epi32(_mm512_sub_epi32(y, was), d32(16)), d32(32)), 6)
              : d32(32 << 6));
        before = y;
        last = _mm512_permutexvar_epi32(d32(15), y);
      }
      w.c1[ng] = 0;
    }
    // What changed since the last step. n: anchors; n1: anchors that need a new slot; n2: anchors whose column changed;
    // n4: groups of four rows with an anchor; any: nonzero if the set of anchors or a column changed.
    int n1 = 0, n2 = 0, n = 0, n4 = 0;
    uint32_t any = 0;
    {
      const V by4 = _mm512_slli_epi16(_mm512_srli_epi16(iota16(), 2), 1), r4 = _mm512_and_si512(iota16(), w16(3)),
              ios = _mm512_mullo_epi16(iota16(), w16(s8));
      V at = iota16();
      for (int i = 0; i < R32; i += 32, at = _mm512_add_epi16(at, w16(32))) {
        const V b = ld(w.map + i), c = ld(w.made + i);
        V o = ld(w.slot + i);
        // on: rows that are anchors now; nw: those without a slot; ch: those whose column differs from the one computed
        // for.
        const __mmask32 on = _mm512_mask_cmpneq_epi16_mask(par, b, none), nw = _mm512_mask_testn_epi16_mask(on, o, o),
                        ch = _mm512_mask_cmpneq_epi16_mask(on, b, c);
        o = _mm512_mask_expand_epi16(o, nw, _mm512_add_epi16(ios, w16((slots + n1) * s8)));
        stu(w.pi + n1, _mm512_maskz_compress_epi16(nw, at));
        stu(w.pj + n2, _mm512_maskz_compress_epi16(ch, b));
        stu(w.po + n2, _mm512_maskz_compress_epi16(ch, o));
        stu(w.act + n, _mm512_maskz_compress_epi16(on, o));
        st(w.slot + i, o);
        st(w.made + i, _mm512_mask_mov_epi16(c, ch, b));
        {
          const V z = _mm512_maskz_mov_epi16(on, o);
          const __mmask8 k = _mm512_test_epi64_mask(z, z);
          stu(w.g4 + n4, _mm512_maskz_compress_epi64(k, z));
          n4 += __builtin_popcount(k);
          ((uint8_t*)w.qo)[i >> 5] = k;
        }
        const uint32_t x = _cvtmask32_u32(on), y = _cvtmask32_u32(nw), z = _cvtmask32_u32(ch);
        any |= z | (x ^ w.was[i >> 5]);
        w.was[i >> 5] = x;
        n += __builtin_popcount(x);
        n1 += __builtin_popcount(y);
        n2 += __builtin_popcount(z);
        // col: first band column of each row; e: place of its present pair in the band (saturated to 255 if unaligned).
        const V col = _mm512_add_epi16(
            _mm512_permutexvar_epi16(by4, _mm512_castsi256_si512(_mm256_load_si256((const __m256i*)(w.c0 + (i >> 2))))),
            r4);
        st(w.col + i, col);
        _mm256_store_si256((__m256i*)(w.e + i),
                           _mm512_cvtusepi16_epi8(_mm512_or_si512(_mm512_sub_epi16(b, col), _mm512_srai_epi16(b, 15))));
        st(w.map + i, none);
      }
    }
    // Nothing changed, or no room for the new anchor rows: the result of the step before stands.
    if (!any || slots + n1 > room) {
      if (any) (void)NO_ROOM("a round of xs.h");
      if (!sp) return 0;
      break;
    }
    // Distance codes of the new anchors within A, and of the changed anchors within B.
    part<true>(w, na, n1, rows + slots * stride + qs, P.ta);
    part<false>(w, nb, n2, rows, P.tb);
    slots += n1;
    // The 19 columns round the column of an anchor (nearer than ten residues along the chain) are set to 255 in its
    // row.
    for (int k = 0; k < n2; k += 32)
      st(w.pj + k, _mm512_min_epu16(_mm512_subs_epu16(ld(w.pj + k), w16(9)), w16(qs - 19)));
    for (int k = 0; k < n2; k++)
      _mm256_mask_storeu_epi8(rows + 8 * (size_t)w.po[k] + w.pj[k], 0x7ffff, _mm512_castsi512_si256(none));
    {
      // The group masks of the anchors, compressed to the anchors in use.
      int k = 0;
      V g0 = _mm512_sub_epi16(_mm512_srli_epi16(iota16(), 2), w16(2));
      const V five = w16(31);
      for (int i = 0; i < R32; i += 32, g0 = _mm512_add_epi16(g0, w16(8))) {
        const __mmask32 on = _load_mask32((__mmask32*)&w.was[i >> 5]);
        V g = g0;
        for (int c = 0; c < na; c++, g = _mm512_sub_epi16(g, w16(16)))
          stu(w.ga + c * gs + k, _mm512_maskz_compress_epi16(
                                     on, _mm512_ternarylogic_epi32(_mm512_sllv_epi16(five, g),
                                                                   _mm512_srlv_epi16(five, _mm512_sub_epi16(zero, g)),
                                                                   // without the five groups round its own
                                                                   ld(w.gm + c * gs + i), 0x02)));
        k += __builtin_popcount(w.was[i >> 5]);
      }
      for (int c = 0; c < na; c++) stu(w.ga + c * gs + k, zero);
    }
    int est;
    const int nq = lists(w, n, est);
    if (nq < 0) {
      (void)NO_ROOM("a round of xs.h");
      if (!sp) return 0;
      break;
    }
    // Sums of near anchors for every column of B, up to each group that has anchors.
    if (K > 1) sums<2>(w, n4);
    else sums<4>(w, n4);
    {
      const V tri = _mm512_sub_epi32(_mm512_sllv_epi32(d32(2), iota32()), d32(1)),
              q0 = d32((uint8_t*)w.xa - qs - w.rows), qv = d32(-qs);
      int n = 0;
      uint16_t x[NG / 16 + 4];  // bit per group: it has anchors (copy of the bytes in qo)
      // qo[g + 3]: offset of the row of sums that holds the sum up to group g; the rows run downwards, qs bytes apart.
      ((uint8_t*)w.qo)[R32 >> 5] = 0;
      ((uint8_t*)w.qo)[(R32 >> 5) + 1] = 0;
      ((uint8_t*)w.qo)[(R32 >> 5) + 2] = 0;
      memcpy(x, w.qo, sizeof x);
      st(w.qo, q0);
      for (int g = 0; g < ng + 3; g += 16) {
        const int b = x[g >> 4];
        stu(w.qo + g + 3,
            _mm512_add_epi32(
                q0,
                _mm512_mullo_epi32(_mm512_add_epi32(_mm512_popcnt_epi32(_mm512_and_si512(d32(b), tri)), d32(n)), qv)));
        n += __builtin_popcount(b);
      }
    }
    {
      // Weights of this step, as byte tables for the sweep. per: estimated couples per aligned pair.
      if (!sp) per = std::max(1.f, P.rho * K * est) / m;
      // gain = 4 mu F / (a L) x (C / 4 - L (n1 + n2) / 2)
      const float g = S.mu * U * 1024 * std::min(1.f, P.fa + P.fb * L) / per;
      const V wc = w16(std::min(32767.f, g / L)), wn = w16(std::min(32767.f, 4 * g));
      for (int h = 0; h < 2; h++) {
        const V u = ld(P.io + 64 * h), v = ld(P.io + 64 * h + 32);
        auto f = [&](V x, V y) { return _mm512_mulhrs_epi16(x, y); };
        auto odd = [&](V x) { return _mm512_add_epi16(_mm512_slli_epi16(x, 6), w16(16)); };
        w.kc[5 + h] = _mm512_packus_epi16(f(odd(u), wc), f(odd(v), wc));
        auto less = [&](V x) { return _mm512_sub_epi16(_mm512_slli_epi16(x, 5), w16(8)); };
        w.kc[7 + h] = _mm512_packus_epi16(f(less(u), wn), f(less(v), wn));
      }
      w.kc[0] = ld(S.tf);
      w.kc[1] = ld(S.tf + 64);
      w.kc[2] = b8(lrintf(S.stay * U));
      // cost of opening a block, in the score field above the pointer
      w.kd[4] = (1 << PB) - ((int)lrintf(S.open * U) >> sh << PB << 1);
    }
    const bool more = !sp;
    // Couples, gains and dynamic programming over all tiles; template arguments: first step, last step, shifted gains.
    if (sh) {
      if (sp) sweep<0, 0, 1>(w, P);
      else sweep<1, 0, 1>(w, P);
    } else if (sp) sweep<0, 1, 0>(w, P);
    else sweep<1, 0, 0>(w, P);
    int p = ((const int*)(w.kc + 11))[15];  // the cell where the best path ends, in its low PB bits
    // After the first step L and per are set anew from the sums that the sweep took along the present path.
    if (more) {
      V x = _mm512_add_epi32(_mm512_unpacklo_epi32(w.kc[9], w.kc[10]), _mm512_unpackhi_epi32(w.kc[9], w.kc[10]));
      x = _mm512_add_epi32(x, _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0x4e));
      x = _mm512_add_epi32(x, _mm512_shuffle_i32x4(x, x, 0x4e));
      x = _mm512_add_epi32(x, _mm512_shuffle_i32x4(x, x, 0xb1));
      x = _mm512_sub_epi32(zero, x);
      const uint64_t two = _mm_cvtsi128_si64(_mm512_castsi512_si128(x));
      const float c = (uint32_t)two, a = std::max(1.f, 2.f * (two >> 32) - .5f * m);
      L = P.ln1 * std::max(.05f, .5f * c / a);
      per = a / m;
    }
    // Traceback. A pointer is row << 4 | diagonal of the band, rows counted from 1; a cell of Y holds the cell in which
    // the first four pairs of its block were complete, and that cell (bit PB set) holds the end of the block before.
    const int low = (1 << PB) - 1;
    int mm = 0;
    p &= low;
    Blk *const top = w.cur[~sp & 1] + NG + 8, *nw = top;
    Lay y{w, ng, -1, zero};
    while (p) {
      const int r = p >> 4, x = p & 15, j = w.col[r - 1] + x, y0 = ((const int*)w.Y)[p],
                f = y0 >> PB & 1 ? p : y0 & low, k = r - (f >> 4) + 4;
      p = ((const int*)w.Y)[f] & low;
      if (p >> 4 >= r) p = 0;  // a pointer must lead to an earlier row, else the path ends
      // The block is clipped to the windows of both chains.
      int a = r - k, b = j + 1 - k, n = k - std::max({0, r - ra, j + 1 - rb});
      const int c = std::max(0, -b);
      a += c;
      b += c;
      n -= c;
      // block spans a shortened gap: keep its longer part
      if (n >= 4 && (w.ta[a + n - 1] - w.ta[a] | w.tb[b + n - 1] - w.tb[b]) >= n) {
        int t = 1;
        while (w.ta[a + t] - w.ta[a] == t && w.tb[b + t] - w.tb[b] == t) t++;
        int z = n - 2;
        while (w.ta[a + n - 1] - w.ta[a + z] == n - 1 - z && w.tb[b + n - 1] - w.tb[b + z] == n - 1 - z) z--;
        if (t >= n - 1 - z) n = t;
        else a += z + 1, b += z + 1, n -= z + 1;
      }
      if (n >= 4) *--nw = Blk{(uint16_t)a, (uint16_t)b, (uint16_t)n}, mm += n, y.block(a, b, n);
    }
    y.end();
    if (mm < 8) {
      if (!sp) return 0;
      break;
    }
    nc = top - nw;
    cur = nw;
    m = mm;
  }
  // Back to chain numbering; blocks that continue each other without a gap are merged.
  int no = 0;
  for (int u = 0; u < nc; u++) {
    const Blk b = cur[u];
    const int a = w.ta[b.a], c = w.tb[b.b];
    if (no && out[no - 1].a + out[no - 1].n == a && out[no - 1].b + out[no - 1].n == c) out[no - 1].n += b.n;
    else out[no++] = Blk{(uint16_t)a, (uint16_t)c, b.n};
  }
  return no;
}
#endif
}

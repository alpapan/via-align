// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// swp.h: re-aligns a line to raise the number of pairs that fit times the lDDT (lDDT after Mariani et al.,
// Bioinformatics 29:2722, 2013), without a superposition.
// A cell (i, j) of a band along the given path is scored by how well its distances to anchors agree in both chains; an
// anchor is the centre of four aligned pairs in a row. One sweep runs down the rows in tiles of 16 rows x 16 diagonals;
// after each tile the best path so far gives the anchors behind it (block Gauss-Seidel: Golub & Van Loan, Matrix
// Computations, 4th ed., 2013, 11.2).
// Distances are coded in 64 steps of d^2 (as in cpl.h, half as fine), four anchors to a dword, rows in the lanes. The
// dynamic programme allows blocks of four or more pairs, with running sums along the diagonals; the low word of a score
// is the number of the cell where its last block ends.

#pragma once
#include "common.h"
#include "cpl.h"
#include "v3.h"
#include "v8.h"
#ifdef S128_SSE2
#include "s2_more.h"
#endif

namespace swp {
typedef __m512i I;
using cpl::Pts;
using cpl::Col;
#define SWP_IN inline __attribute__((always_inline))

// W: lanes, the rows and the diagonals of a tile; MINB: shortest block; STEPS: most steps (rows) of a sweep; SLOTS:
// room for anchors, one for four rows; OFF: padding on either side of the columns, COLS with it; BIAS: constant of the
// fixed point of squared distances (Fix) and of Line::dia.
enum { W = 16, MINB = 4, STEPS = 4096, SLOTS = STEPS / 4 + 64, OFF = 64, COLS = STEPS + 2 * OFF, BIAS = 16384 };

// Fixed-point scales: ONE = a weight of 1, U = an agreement of 1, S = a score of 1. BAR: score of a column off the
// chain; TOP: highest score kept; NL: levels of the expected lDDT of a line.
enum { ONE = 32, U = 32, S = 24, BAR = -1500, TOP = 4096, NL = 16 };

// Distance codes: Q codes an Angstrom, from LEAST A on, CODES of them; HALF: reach of the agreement table, in codes of
// difference; NOA: the code of a row that is too near the anchor in the chain.
enum { Q = 2, LEAST = 3, CODES = 38, HALF = 11, NOA = HALF + 4 * CODES };

static SWP_IN I d32(int x) { return _mm512_set1_epi32(x); }

// Dword q of the array p in all lanes.
static SWP_IN I bc4(const void* p, int q) { return d32(((const int32_t*)p)[q]); }

static SWP_IN I ld(const void* p) { return _mm512_load_si512(p); }

static SWP_IN I ldu(const void* p) { return _mm512_loadu_si512(p); }

static SWP_IN void st(void* p, I x) { _mm512_store_si512(p, x); }

// The settings of the sweep (the floats and ints at the top) and all tables and constants that prep() derives from
// them. The kernels take it as const.
struct Par {
  // sig, wid: smoothing and scale of the agreement table. rad, rw (rows), radb, rwb (columns): centre and width in A of
  // the ramp on which the weight of an anchor falls to 0. cull: distance in A that puts an anchor in reach of a tile.
  // fill: share given to couples that are too near in one chain.
  float sig, wid, rad, rw, radb, rwb, cull, fill;
  // Terms of the gain of a cell: its own lDDT, the lDDT of the line, a price. lc, lh, flat give the expected lDDT of
  // the line (level()).
  float own, mu, lam, lm, pc, stay, lout, open, lc, lh, flat;
  int sep, ext, eend, marg, slack, lag, least;  // sep: anchors this near in the chain are left out (see away)
  // ra, rb: high byte of a biased distance to the code of a row, of a column; fa: the same byte to the weight of the
  // anchor; kept[level]: code difference to agreement; pick, meta, twice: byte shuffles.
  alignas(64) uint8_t ra[64], rb[64], fa[64], kept[NL][128], pick[64], meta[64], twice[64];
  uint64_t away[2][8];  // bit masks: anchor places far enough in the chain
  // Index tables for permutations of words (int16_t) and of dwords (int32_t).
  int16_t twin[32], high[32], dia[8][32], turn[4][32], dup[32], place[32], mids[32], rec[2][32], take[3][32];
  int32_t pre[2][W], io[W], io4[W], mid[W], cell[W], flip[W];
  // Scalars that the kernels broadcast from memory; those made by word() hold one 16-bit value in both halves.
  int32_t gq[NL], g, base, wstay, wout, wopen, far, reach, part, low, no, pad, w16, bar, lane[4], one, two, three, four,
      w15, off, bias1, ext2, room, w63, lead;
  float ka, kb, la, lb;
  int32_t first[STEPS];  // number of the first cell of step i, in the high word
// Tables of the 256-bit form, filled by prep2() in swp2.h.
#if SS_NARROW
  alignas(64) struct {
    int8_t near[2][512], w[4][32], a[3][32], one[32], top[64], less[2][64], nil[64], mid[32], b[3][32], over[32],
        ones[32];
    int16_t high[16], most[16], by[16], from[16], low[16], cur[16];
  } z;

  int8_t bump[NL][16];
  alignas(64) int32_t on[W + 1][W];
  bool lanes;
  void prep2();
#ifdef S128_SSE2
  // Tables of swp_sse2.h. BASE: added to a code; NONE: code of a column that takes no part; BEST: the agreement of
  // equal codes. row: by 128 + the high byte of a distance, code | weight << 8; 255 stands for a row too near the
  // anchor. col: the codes of two such bytes u, v at 128 + u + 64 v. by[level]: the byte v of a column, and what changes it
  // from the last three codes on, for a column too far and for one too near.
  struct Quick {
    enum { BASE = 32, NONE = 100, BEST = 22 };
    alignas(16) uint8_t by[NL][6][16];
    uint16_t row[257], col[64 * 64 + 256];

    // BEST less the agreement of two codes that differ by u, or more where that is 0; gains() computes the same.
    static int loss(int u) {
      const int y = std::max(u - 2, 0);
      return u + std::min(y + std::min((y + 1) / 2, 2), std::max(y, 9));
    }
  } quick;
#endif
// Tables of the form in swp4.h, filled by prep4().
#elif SS_WIDE
  alignas(64) uint16_t row4[64];
  int8_t from4[2][64], low4[64], same4[5][64], col4[4][16], bump[NL][16];
  int32_t on4[W + 1][W], first4[STEPS];
  bool lanes;
  void prep4();
#endif
  // Fills all tables and constants from the settings above; to be called once these are set.
  void prep() {
    // ramp from 1 to 0, centred at r, w wide
    auto near = [](float d, float r, float w) { return std::min(1.f, std::max(0.f, .5f + (r - d) / w)); };
    // x rounded to 16 bits, in both halves of a dword
    auto word = [](float x) { return (lrintf(x) & 0xffff) * 0x10001; };
    // The bias of the distances of columns: the scaled squared distance at which the codes end, so that columns count
    // anchors as far as the codes go.
    reach = lrintf((LEAST + CODES / Q) * (LEAST + CODES / Q) * cpl::UNIT2 / 8);
    // i is the high byte of BIAS - d^2 / 8 (rows) or of reach - d^2 / 8 (columns); d and e are the distances in A at
    // the middle of that step. i = 0 marks a row too near in the chain, or a column too far away.
    for (int i = 0; i < 64; i++) {
      const float d = sqrtf((63.5f - i) * 2048 / cpl::UNIT2),
                  e = sqrtf(std::max(0.f, reach / 256.f - .5f - i) * 2048 / cpl::UNIT2);
      auto code = [](float d) { return std::min<int>(CODES - 1, std::max<int>(0, lrintf(Q * (d - LEAST)))); };
      ra[i] = i ? code(d) + HALF + 1 + CODES : NOA;
      rb[i] = i ? code(e) + CODES : 255;
      fa[i] = i > 1 ? lrintf(ONE * near(d, rad, rw)) : i ? 0 : ONE;
    }
    // kept[l][i], in units of 1 / U, for i = code of the row less code of the column (saturating). Round HALF + 1 this
    // is the difference x of the two distances in A: the mean over the four lDDT thresholds (.5, 1, 2, 4 A, times wid)
    // of the chance to lie within, under a Gaussian of width sig.
    for (int i = 0; i < 128; i++) {
      double s = 0;
      const double x = (i - HALF - 1.) / Q;
      for (double t : {.5, 1., 2., 4.})
        s += .125 * (dm::erf((t * wid - x) / (sig * M_SQRT2)) - dm::erf((-t * wid - x) / (sig * M_SQRT2)));
      // A couple that is too near in one chain is counted in the other: it gets the share fill of the lDDT of the line,
      // which at level l is (l + 8) / 32; where the row is too near, weighted by the distance of the column.
      for (int l = 0; l < NL; l++) {
        const float f = fill * (l + 8) / 32;
        kept[l][i] = lrint(U * (i > HALF + 2 * CODES     ? f * near(LEAST + (NOA - CODES - i) / (float)Q, radb, rwb)
                                : i > HALF + CODES       ? f
                                : i && i <= 2 * HALF + 1 ? s
                                                         : 0));
      }
    }
    // By level: the fixed-point factor of the mu term, in inverse proportion to the lDDT of the level.
    for (int l = 0; l < NL; l++) gq[l] = word(131072.f * S * mu * 32 / ((l + 8) * U * ONE));
    // pick: byte 4 c + r takes the high byte of the distance of lane c to anchor r out of two vectors packed to words,
    // so that four anchors share a dword. meta: see Cull::close().
    for (int c = 0; c < 16; c++)
      for (int r = 0; r < 4; r++) {
        pick[4 * c + r] = 64 * (r >> 1) + 16 * (c >> 2) + 8 * (r & 1) + 2 * (c & 3) + 1;
        meta[4 * c + r] = 4 * r + 2 * (c & 1);
        twice[4 * c + r] = 4 * (c & 3) + (r & 1);
      }
    for (int w = 0; w < 32; w++) {
      const int r = 4 * (w >> 3) + (w & 3), h = w >> 2 & 1, d = w >> 1;
      for (int k = 0; k < 8; k++) dia[k][w] = 2 * (k + 8 * (w & 1)) + 1;
      for (int j = 0; j < 4; j++) turn[j][w] = w & 1 ? 32 * (d >> 2 & 1) + 8 * j + 2 * (d & 3) + (d >> 3) : W;
      mids[w] = 4 * d + 1 + (w & 1);
      for (int h : {0, 1}) {
        const int i = w + 32 * h;
        rec[h][w] = i % 3 == 2 ? 32 + i / 3 * 2 : i / 3 * 2 + i % 3;
      }
      take[0][w] = 3 * d + (w & 1);
      take[1][w] = 3 * d + 2;
      take[2][w] = take[0][w] + 3;
      dup[w] = r;
      twin[w] = d;
      high[w] = w & 1 ? 32 + w : w + 1;
      place[w] = r + 16 * h;
    }
    for (int d = 0; d < W; d++) {
      io[d] = d;
      io4[d] = d * 0x40004;
      mid[d] = 4 * d + 1;
      cell[d] = d | -W * d * 65536;
      flip[d] = 4 * (d & 3) + (d >> 2);
      pre[0][d] = std::max(0, (d | 3) - 4);
      pre[1][d] = W / 2 - 1;
    }
    far = BIAS / 2 - lrintf(cull * cull * cpl::UNIT2 / 32);  // Cull: a biased distance over this is in reach
    // One qword for two residues, read bit by bit with the place of an anchor: a set bit says that the anchor is far
    // enough in the chain.
    for (int c = 0; c < 16; c++) away[c >> 3][c & 7] = ~(((2ull << 2 * sep) - 1) << (2 * c + 1));
    la = 32 * lh;
    lb = 32 * lc - 8;
    ka = 32768.f * S * own / U;
    kb = pc * ONE;
    g = word(-131072.f * lm * S * mu / ONE);
    base = word(4 * S * lam + 2);
    wstay = word(S * stay);
    wout = word(4 * S * lout);
    part = 16384 << 16;
    wopen = (lrintf(S * open) - 1) * 65536 + MINB * W;  // opening a block: score in the high word, cells in the low
    low = 0xffff;
    for (int i = 0; i < STEPS; i++) first[i] = i * W << 16;
    no = -(1 << 30);
    pad = 4 * (SLOTS - 1) | (COLS - 1) << 16;  // filler anchor: offset of the last slot | last column << 16
    w16 = W;
    bar = word(4 * BAR);
    one = 1;
    two = 2;
    three = 3;
    four = 4;
    w15 = W - 1;
    off = OFF;
    bias1 = BIAS + 1;
    ext2 = 2 * ext;
    w63 = 63 * 0x10001;
    lead = (sep + 2) * 0x10001;
    room = W - 1 - 2 * marg;
    // Lane masks.
    lane[0] = 0xaaaaaaaa;
    lane[1] = 0xfff0;
    lane[2] = 0xff00;
    lane[3] = 0x7fff;
#if SS_NARROW
    prep2();
#elif SS_WIDE
    prep4();
#endif
  }
};

// Fields of the record of a tile (Line::tile, read with SWP_T): X first row, STEP first step, END the step after the
// last; the others are what the stages read. A set holds 16 tiles field by field. SETS: room for sets; MOST: room in
// the arrays of Plan.
enum {
  X,
  STEP,
  END,
  S0,
  S1,
  S2,
  S3,
  ORG,
  LIVE,
  COL,
  BAR2,
  X2,
  C2,
  C3,
  CUR,
  SHIFT,
  KEEP,
  ROW,
  DIA,
  CELL,
  HI,
  HI4,
  AT,
  NEXT,
  FIELDS,
  SETS = 200,
  MOST = 1040
};

// Chain B in fixed point, index = residue + OFF. bx, bc, bn: the atoms as dist() takes them (xy, z with a constant,
// norm; see lanes()); cx, cz: the centre of the four residues from this one on (Fix). key and L tell which chain is
// held, [lo, hi) which residues have been made.
struct alignas(64) Cols {
  int32_t bx[COLS], bc[COLS], bn[COLS], cx[COLS], cz[COLS];
  const int32_t* key;
  int L, lo, hi;
};

// Bytes of padding between the arrays of Line, which keep them apart within a page and in the sets of the cache. They
// affect speed only.
enum { GQ = 3392, GN = 2880, GB = 64, GR = 3136, GC = 384, GT = 2688, GD = 1664, GL = 3392 };

// The state of one line while it is swept: the centres and anchors of its rows, the anchors in reach of the current
// tile with their codes, the registers of the dynamic programme, the ways back and the records of the tiles.
struct alignas(64) Line {
  const int32_t *t, *last, *xy, *zw;  // t: record of the current tile; xy, zw: coordinates of A
  Cols* c;
  const uint8_t* kept;  // the agreement table in use (a row of Par::kept)
  int job, r0, ns, nq, lp, one, gq, LB, span[2];  // ns: anchor slots; nq: fours of anchors in reach of the tile
  __m128i by;  // one, by: arguments of lanes() for the rows of A
#if SS_NARROW
  int lev, vast;
  // swp2.h: N, Z, H of even and odd diagonals; G and what has left it, by even and odd places.
  alignas(64) int32_t was[11 * W], left[2][3 * W];
#else
  // L: what has left G at its low end, from lp on. q, for each four anchors in reach: codes of the rows, weights, codes
  // of the columns (two vectors).
  I G, L[2], C, N, Z, H[3], r[3], D[8], q[SLOTS / 4][4];
#endif
#if SS_WIDE
  int lev, vast;
  I D4[W];  // used by swp4.h
#endif
  char g0[GQ];
  // By slot (four rows): ax, az the centre as Fix makes it, ac, an the same taken apart by lanes(); at (W entries lie
  // in front): the anchor, 4 x slot | column in Cols << 16, negative if there is none.
  int32_t ax[SLOTS], az[SLOTS], ac[SLOTS], an[SLOTS], at[W + SLOTS];
  char g1[GN];
  // now: the anchors in reach of the tile, packed; m: their rows and columns from the origin of the tile
  // (Cull::close()). m must follow now directly: codes() reads it at now + SLOTS.
  int32_t now[SLOTS], m[SLOTS];
  char g2[GB];
  uint32_t B[(STEPS + 16) * W];  // by cell (step x W + lane): the way back, see before()
  char g3[GR];
  int32_t row[STEPS + 16];
  char g4[GC];
  int32_t col[STEPS + 16];
  char g5[GT];
  int32_t tile[SETS][FIELDS * W];  // records of the tiles, sixteen to a set
  char g6[GD];
  uint16_t dia[STEPS + 192];  // BIAS + 2 x diagonal, + 1 on the path
  char g7[GL];
};

// Field f of the tile whose record starts at t.
#define SWP_T(f) t[f * W]

// One line to be re-aligned: the fixed-point coordinates and lengths of both chains and its blocks. score divided by
// the number of pairs predicts the lDDT of the line; 0: no prediction.
struct Job {
  const Pts &A, &B;
  int LA, LB;
  const Blk* blk;
  int nb;
  float score;
};

// The level, 0 to NL - 1, of the lDDT expected of a line of m pairs: a linear function of score / m, or of P.flat where
// score is not positive. Level l stands for an lDDT of (l + 8) / 32.
static SWP_IN long level(const Par& P, float score, int m) {
  const __m128 z = _mm_setzero_ps(), q = _mm_set_ss(score),
               hint = _mm_blendv_ps(_mm_set_ss(P.flat), _mm_div_ss(q, _mm_cvtsi32_ss(z, m)), _mm_cmpgt_ss(q, z));
  return _mm_cvtss_si32(
      _mm_min_ss(_mm_max_ss(_mm_fmadd_ss(hint, _mm_set_ss(P.la), _mm_set_ss(P.lb)), z), _mm_set_ss(NL - 1)));
}

// The 256-bit form in swp2.h takes the place of the code up to the matching #endif.
#if SS_NARROW
#include "swp2.h"
#else
// The plan of a line while begin() makes it. By block: its rows, its diagonal, the first row of its stretch; the other
// arrays go by stretch (rows that are swept in one go).
struct alignas(64) Plan {
  int32_t a[MOST], e[MOST], d[MOST], on[MOST], x[MOST], stop[MOST], pad[MOST], gap[W - 1], from[MOST + 1];
};

// The fixed point of centres. A centre p is a quarter of the mean of its four points; norm() gives z | (bias - |p|^2 /
// 8 >> s) << 16 with |p| at full scale, and low, one, by serve lanes() to take that apart. both: the lanes that meet
// these centres in dist() hold centres too, not atoms.
struct Fix {
  int s;
  I half, low, one, part;
  __m128i sh, by;

  SWP_IN Fix(int p, int bias, bool both)
      : s(std::max(p, 2)),
        half(d32(bias / 2 + (1 << (s - 2)))),
        low(d32(0xffff)),
        one(d32(1 << (s + (both ? 14 : 16)))),
        part(d32(0x8000800)),
        sh(_mm_cvtsi32_si128(s - 1)),
        by(_mm_cvtsi32_si128(18 - (both ? s : p))) {}

  // u: x and y of a centre as two words; v: z in the low word, high word 0.
  SWP_IN I norm(I u, I v) const {
    I q = _mm512_madd_epi16(u, u);
    dpwssd(q, v, v);
    return _mm512_or_si512(v, _mm512_slli_epi32(_mm512_sra_epi32(_mm512_sub_epi32(half, q), sh), 16));
  }
};

// Takes z | norm << 16 apart for the lane side of dist(): zc = z with the constant of `one` in the high word, n = the
// norm as a dword, shifted right by `by`.
static SWP_IN void lanes(I zw, I low, I one, __m128i by, I& zc, I& n) {
  zc = _mm512_ternarylogic_epi32(zw, low, one, 0xe2);
  n = _mm512_sra_epi32(_mm512_andnot_si512(low, zw), by);
}

// Makes the entries of k for residues lo to hi - 1 of B (clipped to the chain, rounded out to sixteens). What was made
// before stays as long as the chain is the same, which B.xy and L tell.
static SWP_IN void columns(Cols& k, const Par& P, const Pts& B, int L, int lo, int hi) {
  lo = std::max(lo, 0) & ~15;
  hi = (std::min(hi, L) + 15) & ~15;
  if (k.key != B.xy || k.L != L) k.key = B.xy, k.L = L, k.lo = k.hi = lo;
  auto make = [&](int a, int b) {
    const Fix f(B.sh, P.reach, false);
    for (int j = a; j < b; j += 16) {
      // A quarter of the mean of four residues in a row (0x800 in mulhrs divides the sum by 16).
      auto four = [&](const int32_t* p, I x) {
        return _mm512_mulhrs_epi16(
            _mm512_adds_epi16(_mm512_adds_epi16(x, ldu(p + 1)), _mm512_adds_epi16(ldu(p + 2), ldu(p + 3))), f.part);
      };
      const I xy = ldu(B.xy + j), zw = ldu(B.zw + j), u = four(B.xy + j, xy);
      I zc, n;
      lanes(zw, f.low, f.one, f.by, zc, n);
      st(k.bx + OFF + j, xy);
      st(k.bc + OFF + j, zc);
      st(k.bn + OFF + j, n);
      st(k.cx + OFF + j, u);
      st(k.cz + OFF + j, f.norm(u, _mm512_and_si512(four(B.zw + j, zw), f.low)));
    }
    // One place before the first centre and one behind the last repeat their neighbour.
    for (int32_t* p : {k.cx + OFF, k.cz + OFF}) {
      if (!a) p[-1] = p[0];
      if (b >= L) p[L - 3] = p[L - 4];
    }
  };
  if (lo < k.lo) make(lo, k.lo), k.lo = lo;
  if (hi > k.hi) make(k.hi, hi), k.hi = hi;
}

// The centres of n fours of rows of A from row r on, into slots 0 to n - 1 (in sixteens); clears the matching part of
// k.dia.
static SWP_IN void centres(Line& k, const Par& P, const Pts& A, int L, long r, int n) {
  const I flip = ld(P.flip);
  const long last = ((L + 31) & ~15) - 16;
  const Fix f(A.sh, BIAS, true);
  const int32_t *xy = A.xy, *zw = A.zw;
  int s = 0;
  do {
    // loads are clamped at the end of the chain
    const long r1 = std::min(r + 16, last), r2 = std::min(r + 32, last), r3 = std::min(r + 48, last);
    // Sums four rows in a row across four vectors by unpacking; flip puts the sixteen centres in rising order.
    auto four = [&](const int32_t* p) __attribute__((always_inline)) {
      const I a = ldu(p + r), b = ldu(p + r1), c = ldu(p + r2), d = ldu(p + r3),
              e = _mm512_adds_epi16(_mm512_unpacklo_epi32(a, b), _mm512_unpackhi_epi32(a, b)),
              g = _mm512_adds_epi16(_mm512_unpacklo_epi32(c, d), _mm512_unpackhi_epi32(c, d));
      return _mm512_permutexvar_epi32(
          flip,
          _mm512_mulhrs_epi16(_mm512_adds_epi16(_mm512_unpacklo_epi64(e, g), _mm512_unpackhi_epi64(e, g)), f.part));
    };
    const I u = four(xy), v = f.norm(u, _mm512_and_si512(four(zw), f.low));
    I zc, nn;
    lanes(v, f.low, f.one, f.by, zc, nn);
    st(k.dia + 32 + 4 * s, _mm512_setzero_si512());
    st(k.dia + 64 + 4 * s, _mm512_setzero_si512());
    st(k.ax + s, u);
    st(k.az + s, v);
    st(k.ac + s, zc);
    st(k.an + s, nn);
    r += 64;
  } while ((s += 16) < n);
}

static inline void bars(Line&) {}  // no work in this form

// n + xy . xy + zc . zw in every lane: the bias less d^2 / 8 between the point of the lane (c) and the point (xy, zw).
// The assembly is the same instructions as the intrinsics.
static SWP_IN I dist(const Col& c, I xy, I zw) {
#if SS_NATIVE
  I d;
  __asm__("vmovdqa64 %1, %0\n\tvpdpwssd %4, %2, %0\n\tvpdpwssd %5, %3, %0"
          : "=&v"(d)
          : "v"(c.n), "v"(c.xy), "v"(c.zc), "v"(xy), "v"(zw));
  return d;
#else
  return _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(c.n, c.xy, xy), c.zc, zw);
#endif
}

// The same to the centre at byte offset e of k.ax and k.az, broadcast from memory. line = 1: the address is counted
// from the start of the Line, not from the array; the result is the same.
template <int line = 0> static SWP_IN I dist(const Col& c, const Line& k, long e) {
#if SS_NATIVE
  I d;
  constexpr long o = line ? offsetof(Line, ax) : 0;
  __asm__("vmovdqa64 %1, %0\n\tvpdpwssd %c6(%4,%5)%{1to16%}, %2, %0\n\tvpdpwssd %c7(%4,%5)%{1to16%}, %3, %0"
          : "=&v"(d)
          : "v"(c.n), "v"(c.xy), "v"(c.zc), "r"((const char*)k.ax - o), "r"(e), "i"(o), "i"(o + sizeof k.ax), "m"(k.ax),
            "m"(k.az));
  return d;
#else
  return dist(c, bc4(k.ax, e / 4), bc4(k.az, e / 4));
#endif
}

// Adds to c, for sixteen rows on one diagonal, the weighted agreement with four anchors: row codes a less the column
// codes at b (saturating) index the 128 bytes of k0, k1; the results times the weights w are summed within each dword.
static SWP_IN void cell(I& c, I a, I w, I k0, I k1, const int32_t* b) {
#if SS_NATIVE
  I t;
  __asm__("vpsubusb %6, %2, %1\n\tvpermi2b %5, %4, %1\n\tvpdpbusd %3, %1, %0"
          : "+v"(c), "=&v"(t)
          : "v"(a), "v"(w), "v"(k0), "v"(k1), "m"(*(const __m512i_u*)b));
#else
  dpbusd(c, _mm512_permutex2var_epi8(k0, _mm512_subs_epu8(a, ldu(b)), k1), w);
#endif
}

// The same with the column codes taken from lo and hi, moved down by d dwords.
template <int d> static SWP_IN void cell(I& c, I a, I w, I k0, I k1, I lo, I hi) {
#if SS_NATIVE
  I t;
  if (d)
    __asm__("valignd %8, %6, %7, %1\n\tvpsubusb %1, %2, %1\n\tvpermi2b %5, %4, %1\n\tvpdpbusd %3, %1, %0"
            : "+v"(c), "=&v"(t)
            : "v"(a), "v"(w), "v"(k0), "v"(k1), "v"(lo), "v"(hi), "i"(d));
  else
    __asm__("vpsubusb %6, %2, %1\n\tvpermi2b %5, %4, %1\n\tvpdpbusd %3, %1, %0"
            : "+v"(c), "=&v"(t)
            : "v"(a), "v"(w), "v"(k0), "v"(k1), "v"(lo));
#else
  dpbusd(c, _mm512_permutex2var_epi8(k0, _mm512_subs_epu8(a, _mm512_alignr_epi32(hi, lo, d)), k1), w);
#endif
}
#if SS_NATIVE
// Makes the compiler keep x in a register at this point.
#define SWP_HOLD(x) __asm__("" : "+v"(x))
#else
#define SWP_HOLD(x)
#endif
// An aligned load that the compiler must carry out here, into a register.
static SWP_IN I held(const void* p) {
#if SS_NATIVE
  I x;
  __asm__("vmovdqa64 %1, %0" : "=v"(x) : "m"(*(const I*)p));
  return x;
#else
  return ld(p);
#endif
}

// Permutation of dwords with masked lanes set to zero; the assembly spares the clearing of the target that the compiler
// would put first.
static SWP_IN I perm(__mmask16 k, I i, I x) {
#if SS_NATIVE
  I r;
  __asm__("vpermd %2, %1, %0%{%3%}%{z%}" : "=v"(r) : "v"(i), "v"(x), "Yk"(k));
  return r;
#else
  return _mm512_maskz_permutexvar_epi32(k, i, x);
#endif
}

// Collects the anchors in reach of the current tile into k.now. A step takes sixteen slots and has four parts, part(0)
// to part(3), so that they can run between the rows of the other line's dynamic programme. An anchor is in reach if its
// centre lies near enough (P.far) to one of four centres of the tile, fields S0 to S3.
struct Cull {
  Line& k;
  const Par& P;
  long e0, e1, e2, e3, K = 0, s = 0;  // e0..e3: byte offsets of these centres; K: found; s: next slot
  Col A;
  I d;

  SWP_IN Cull(Line& k, const Par& P) : k(k), P(P) {
    const int32_t* t = k.t;
    e0 = 4l * SWP_T(S0), e1 = 4l * SWP_T(S1), e2 = 4l * SWP_T(S2), e3 = 4l * SWP_T(S3);
  }

  SWP_IN void part(int j) {
// Here the norm of the lanes is added once, after the maximum, not in each distance.
#if SS_WIDE
    if (j == 0) A = {ld(k.ax + s), ld(k.ac + s), _mm512_setzero_si512()}, d = dist<1>(A, k, e0);
    if (j == 3) d = _mm512_add_epi32(d, ld(k.an + s));
#else
    if (j == 0) A = {ld(k.ax + s), ld(k.ac + s), ld(k.an + s)}, d = dist<1>(A, k, e0);
#endif
    if (j == 1) d = _mm512_max_epi32(d, dist<1>(A, k, e1));
    if (j == 2) d = _mm512_max_epi32(d, _mm512_max_epi32(dist<1>(A, k, e2), dist<1>(A, k, e3)));
    if (j < 3) return;
    const I at = ld(k.at + W + s);
    // Slots that are near enough and hold an anchor are packed behind those found so far; the rest of the store is
    // filler.
    const __mmask16 on =
        _mm512_mask_cmpge_epi32_mask(_mm512_cmpgt_epi32_mask(d, d32(P.far)), at, _mm512_setzero_si512());
    _mm512_storeu_si512(k.now + K, _mm512_mask_compress_epi32(d32(P.pad), on, at));
    K += __builtin_popcount(mask_bits(on));
    s += W;
  }

  SWP_IN void upto(long n) {  // whole steps until slot n is passed
    while (s < n) part(0), part(1), part(2), part(3);
  }

  // Takes the slots that are left, pads the list to a multiple of four with filler, fills k.m and sets k.nq.
  SWP_IN void close() {
    const int32_t* t = k.t;
    upto(k.ns);
    _mm_storeu_si128((__m128i*)(k.now + K), _mm_set1_epi32(P.pad));
    const I org = d32(SWP_T(ORG)), meta = ld(P.meta), top = d32(P.w63);
    // Rows and columns of the anchors from the origin of the tile, at most 63, as bytes: for each four anchors a dword
    // of rows, then a dword of columns.
    auto four = [&](int u) __attribute__((always_inline)) {
      const I r = _mm512_sub_epi16(ld(k.now + u), org);
      st(k.m + u, _mm512_shuffle_epi8(_mm512_min_epu16(r, top), meta));
    };
    four(0);
    four(16);
    for (int u = 32; __builtin_expect(u < K, 0); u += 16) four(u);
    k.nq = (K + 3) >> 2;
  }
};

// For each four anchors in reach: the codes of their distances to the 16 rows (q[0]) and the 32 columns (q[2], q[3]) of
// the tile, and their weights (q[1]); then the sums of weights by row and the counts by column, and what follows from
// these.
static SWP_IN void codes(Line& k, const Par& P) {
  const int32_t* t = k.t;
  const Cols& c = *k.c;
  const __mmask16 live = SWP_T(LIVE);
  const long x = SWP_T(X), o = SWP_T(COL);
  const I pick = held(P.pick), t0 = held(P.away[0]), t1 = held(P.away[1]), one = _mm512_set1_epi8(1), ra = held(P.ra),
          fa = held(P.fa), rb = held(P.rb);
  I n0 = _mm512_setzero_si512(), n1 = n0, n2 = n0;
  // A: the rows of the tile in the lanes, zero where the tile has none; U, V: its columns.
  Col A;
  A.xy = _mm512_maskz_loadu_epi32(live, k.xy + x);
  lanes(_mm512_maskz_loadu_epi32(live, k.zw + x), d32(P.low), d32(k.one), k.by, A.zc, A.n);
  const Col U = {ldu(c.bx + o), ldu(c.bc + o), ldu(c.bn + o)},
            V = {ldu(c.bx + o + 16), ldu(c.bc + o + 16), ldu(c.bn + o + 16)};
  I* q = k.q[0];
  for (const int32_t *p = k.now, *end = p + 4 * k.nq; p != end; p += 4, q += 4) {
    const uint16_t* e = (const uint16_t*)p;
    // High bytes of the biased distances of the rows to four anchors, one dword a row.
    const I u = _mm512_permutex2var_epi8(_mm512_packus_epi32(dist(A, k, e[0]), dist(A, k, e[2])), pick,
                                         _mm512_packus_epi32(dist(A, k, e[4]), dist(A, k, e[6])));
    // ok: the anchor is far enough from the row in the chain. Byte 0 then stands for too near, and any other is at
    // least 1.
    const __mmask64 ok = _mm512_bitshuffle_epi64_mask(t0, bc4(p, SLOTS));
    const I u1 = _mm512_maskz_max_epu8(ok, u, one), w = _mm512_permutexvar_epi8(u1, fa);
    n0 = _mm512_mask_adds_epu8(n0, ok, n0, w);
    q[0] = _mm512_permutexvar_epi8(u1, ra);
    q[1] = w;
    // Distances of all columns to the column centres of two anchors, packed to words.
    auto two = [&](long i, long j, I& x, I& y) __attribute__((always_inline)) {
      const I p = bc4(c.cx + i, 0), z = bc4(c.cz + i, 0), t = bc4(c.cx + j, 0), v = bc4(c.cz + j, 0);
      x = _mm512_packus_epi32(dist(U, p, z), dist(U, t, v));
      y = _mm512_packus_epi32(dist(V, p, z), dist(V, t, v));
    };
    I x0, y0, x1, y1;
    two(e[1], e[3], x0, y0);
    two(e[5], e[7], x1, y1);
    const I at = bc4(p, SLOTS + 1);
    // Codes of sixteen columns; an anchor too near in the chain gives 0. n counts the anchors that are neither too near
    // nor too far.
    auto side = [&](I v, I t, I & n) __attribute__((always_inline)) {
      const __mmask64 ok = _mm512_bitshuffle_epi64_mask(t, at);
      n = _mm512_adds_epu8(n, _mm512_maskz_min_epu8(ok, v, one));
      return _mm512_maskz_permutexvar_epi8(ok, v, rb);
    };
    q[2] = side(_mm512_permutex2var_epi8(x0, pick, x1), t0, n1);
    q[3] = side(_mm512_permutex2var_epi8(y0, pick, y1), t1, n2);
  }
  // Sums over the four bytes of each dword: weights by row; by column the count in units of ONE.
  auto sum = [](I & n, I by) __attribute__((always_inline)) {
    I s = _mm512_setzero_si512();
    dpbusd(s, n, by);
    n = s;
  };
  sum(n0, one);
  sum(n1, _mm512_set1_epi8(ONE));
  sum(n2, _mm512_set1_epi8(ONE));
// The rest of the function: what follows from these sums.
#include "swp_sums.h"
}

// Computes the gains of the 16 x 16 cells of the current tile from the codes and weights in k.q and stores them in k.D,
// transposed so that walk() can take a row of the tile from two vectors.
static SWP_IN void gains(Line& k, const Par& P) {
  const int32_t* t = k.t;
  const I zero = d32(P.part), k0 = ld(k.kept), k1 = ld(k.kept + 64);
  I c0 = zero, c1 = zero, c2 = zero, c3 = zero, c4 = zero, c5 = zero, c6 = zero, c7 = zero, c8 = zero, c9 = zero,
    c10 = zero, c11 = zero, c12 = zero, c13 = zero, c14 = zero, c15 = zero;
  // Each step adds one group of four anchors: a = codes of the rows, w = weights, lo and hi = codes of 32 columns. c<d>
  // sums diagonal d of the tile, with the rows in the lanes.
  for (const I *q = k.q[0], *end = k.q[k.nq]; q != end; q += 4) {
    const int32_t* b = (const int32_t*)(q + 2);
    const I a = q[0], w = q[1], lo = q[2], hi = q[3];
#define SWP_M(d) cell(c##d, a, w, k0, k1, b + d);
#define SWP_R(d) cell<d>(c##d, a, w, k0, k1, lo, hi);
    SWP_R(0)
    SWP_M(1)
    SWP_M(2)
    SWP_M(3)
    SWP_R(4)
    SWP_M(5)
    SWP_M(6)
    SWP_M(7)
    SWP_R(8)
    SWP_M(9)
    SWP_M(10)
    SWP_M(11)
    SWP_R(12)
    SWP_M(13)
    SWP_M(14)
    SWP_M(15)
  }
  // cur: the diagonal of the given path at each row, relative to the tile.
  const I cur = _mm512_permutexvar_epi16(ld(P.twin), _mm512_sub_epi16(ldu(k.dia + 32 + SWP_T(ROW)), d32(SWP_T(CUR)))),
          r = k.r[0], high = held(P.high), stay = d32(P.wstay);
  const I ra = k.r[1], rb = k.r[2];
  // Scales the sums of diagonals d and d + 8, packs them as 16-bit words into one vector, and adds P.wstay to the cells
  // that lie on the given path.
  auto pair = [&](auto D, I u, I v) __attribute__((always_inline)) {
    constexpr int d = decltype(D)::value;
    const I x =
        _mm512_permutex2var_epi16(_mm512_madd_epi16(u, _mm512_add_epi16(r, d ? _mm512_alignr_epi32(rb, ra, d) : ra)),
                                  high, _mm512_madd_epi16(v, _mm512_add_epi16(r, _mm512_alignr_epi32(rb, ra, d + 8))));
    return _mm512_mask_add_epi16(x, _mm512_cmpeq_epi16_mask(cur, ld(P.dia[d])), x, stay);
  };
  // Transposes four vectors as 4 x 4 dwords within each 128-bit lane into k.D[h .. h + 3].
  auto turn = [&](int h, I p, I q, I r, I s) __attribute__((always_inline)) {
    const I a = _mm512_unpacklo_epi32(p, q), b = _mm512_unpackhi_epi32(p, q), e = _mm512_unpacklo_epi32(r, s),
            f = _mm512_unpackhi_epi32(r, s);
    k.D[h] = _mm512_unpacklo_epi64(a, e);
    k.D[h + 1] = _mm512_unpackhi_epi64(a, e);
    k.D[h + 2] = _mm512_unpacklo_epi64(b, f);
    k.D[h + 3] = _mm512_unpackhi_epi64(b, f);
  };
  const I p0 = pair(std::integral_constant<int, 0>(), c0, c8), p1 = pair(std::integral_constant<int, 1>(), c1, c9),
          p2 = pair(std::integral_constant<int, 2>(), c2, c10), p3 = pair(std::integral_constant<int, 3>(), c3, c11),
          p4 = pair(std::integral_constant<int, 4>(), c4, c12), p5 = pair(std::integral_constant<int, 5>(), c5, c13),
          p6 = pair(std::integral_constant<int, 6>(), c6, c14), p7 = pair(std::integral_constant<int, 7>(), c7, c15);
  turn(0, p0, p1, p2, p3);
  turn(4, p4, p5, p6, p7);
}
#if SS_WIDE
#include "swp4.h"
#define SWP_Z z4::  // this build takes codes() and gains() from swp4.h
#else
#define SWP_Z
#endif
// Runs the DP over the rows of the current tile of line k; between the rows it runs the parts of the anchor selection
// (Cull) of the other line. Returns score << 16 | number of the cell where the best path so far ends. The low word of H
// and N never borrows from the score. An entry of k.B holds the row in its low word and the link back to the end of the
// previous block in its high word.
static SWP_IN unsigned walk(Line& k, const Par& P, Cull& other) {
  const int32_t* t = k.t;
  const long step = SWP_T(STEP);
  int32_t* left = (int32_t*)k.L;
  const I L0 = ldu(left + k.lp);
  k.lp = SWP_T(END) - step;
  const I p0 = held(P.pre[0]), p1 = held(P.pre[1]), low = d32(P.low), open = d32(P.wopen);
  // The state left by the previous tile is moved by SHIFT diagonals into the band of this tile. Lanes that come from
  // outside the old band, and all lanes where KEEP is clear (the tile does not continue the previous one), start at NO.
  const I io = ld(P.io), NO = d32(P.no), w16 = d32(P.w16), sg = d32(SWP_T(SHIFT)), ix = _mm512_add_epi32(io, sg),
          c = _mm512_andnot_si512(low, k.C), e = _mm512_add_epi32(c, sg),
          on = _mm512_mask_mov_epi32(w16, _mm512_mask_cmplt_epu32_mask(SWP_T(KEEP), ix, w16), ix);
  I N = _mm512_permutex2var_epi32(_mm512_max_epi32(_mm512_add_epi32(k.N, c), NO), on, NO),
    Z = _mm512_add_epi32(_mm512_permutexvar_epi32(ix, k.Z), _mm512_slli_epi32(sg, 16)),
    H0 = _mm512_permutex2var_epi32(_mm512_add_epi32(k.H[0], e), on, NO),
    H1 = _mm512_permutex2var_epi32(_mm512_add_epi32(k.H[1], e), on, NO),
    H2 = _mm512_permutex2var_epi32(_mm512_add_epi32(k.H[2], e), on, NO), top = d32(2 * W - 1),
    iy = _mm512_add_epi32(ix, w16),
    G = _mm512_maskz_permutex2var_epi32(_mm512_cmpge_epi32_mask(iy, _mm512_setzero_si512()), L0,
                                        _mm512_min_epi32(iy, top), k.G),
    L = _mm512_maskz_permutex2var_epi32(_mm512_cmpge_epi32_mask(ix, _mm512_setzero_si512()), L0,
                                        _mm512_min_epi32(ix, top), k.G),
    C = _mm512_add_epi32(io, d32(SWP_T(CELL))), H3 = _mm512_sub_epi32(G, _mm512_add_epi32(C, open));
  // k.row: the row of each step. k.col: the same row in the low word, and in the high word the diagonal less the number
  // of the first cell of the step.
  _mm512_storeu_si512(k.row + step, _mm512_add_epi32(io, d32(SWP_T(ROW))));
  _mm512_storeu_si512(k.col + step, _mm512_add_epi16(ld(P.cell), d32(SWP_T(DIA))));
  uint32_t* b = k.B + W * step;
  const int32_t* first = P.first + step;
  const auto end = k.B + W * ((long)SWP_T(END) - 4);
  const __mmask32 odd = P.lane[0];
  const __mmask16 k0 = P.lane[1], k1 = P.lane[2], most = P.lane[3];
  st(left, L);
  left += W;
#if SS_WIDE
  first = P.first4 + step;
#endif
  // One row of the DP. C: running sums of the diagonals, with the cell number in the low word; H: a start of a block
  // made MINB rows earlier (G less C and the opening cost); N: the best start on each diagonal; Z: the entry of k.B.
  auto row = [&](long h, int j, I& H) __attribute__((always_inline)) {
#if SS_WIDE
    C = _mm512_add_epi32(C, k.D4[4 * h + j]);
    Z = _mm512_mask_or_epi32(Z, _mm512_cmpgt_epi32_mask(H, N), _mm512_slli_epi32(H, 16), d32(*first++));
#else
    C = _mm512_add_epi32(C, _mm512_mask2_permutex2var_epi16(k.D[j], ld(P.turn[h]), odd, k.D[j + 4]));
    Z = _mm512_mask_shldi_epi32(Z, _mm512_cmpgt_epi32_mask(H, N), H, d32(*first++), 16);
#endif
    N = _mm512_max_epi32(N, H);
    st(b, Z);
    b += W;
    I m = _mm512_mask_add_epi16(C, odd, N, C), o = _mm512_add_epi32(C, open);
    SWP_HOLD(o);
    // Prefix maximum over the sixteen lanes: within 128-bit lanes, then across them.
    m = _mm512_max_epi32(m, _mm512_shuffle_epi32(m, (_MM_PERM_ENUM)0x90));
    m = _mm512_max_epi32(m, _mm512_shuffle_epi32(m, (_MM_PERM_ENUM)0x40));
    m = _mm512_max_epi32(m, perm(k0, p0, m));
    m = _mm512_max_epi32(m, perm(k1, p1, m));
    _mm_storeu_si32(left++, _mm512_castsi512_si128(G));  // the lane of G that leaves the band is kept in k.L
    G = _mm512_max_epi32(_mm512_mask_alignr_epi32(G, most, G, G, 1), m);
    H = _mm512_sub_epi32(G, o);
  };
  long h = 0;
  for (; b != end; h++)
    other.part(0), row(h, 0, H0), other.part(1), row(h, 1, H1), other.part(2), row(h, 2, H2), other.part(3),
        row(h, 3, H3);
  other.close();
  row(h, 0, H0), row(h, 1, H1), row(h, 2, H2), row(h, 3, H3);
  k.G = G;
  k.C = C;
  k.N = N;
  k.Z = Z;
  k.H[0] = H0;
  k.H[1] = H1;
  k.H[2] = H2;
  return _mm_extract_epi32(_mm512_extracti32x4_epi32(G, 3), 3);  // the last lane holds the maximum over the band
}

// The cell where the previous block ends, from the entry v of k.B at cell id.
static SWP_IN unsigned before(unsigned v, unsigned id) { return (v + id % W + (v >> 16)) & 0xffff; }

// Looks at the last three blocks of the best path so far: the groups of four rows on them become anchors, those between
// them are dropped. Also moves k.t on to the next tile.
static SWP_IN void back(Line& k, const Par& P, unsigned best) {
  const int32_t* t = k.t;
  k.t += SWP_T(NEXT);
  unsigned id[3], v[3];
  // A best score over TOP is brought back to TOP: the excess is taken from the running sums and the kept scores.
  if (__builtin_expect(best > (unsigned)TOP << 16, 0)) {
    const I less = d32((best & 0xffff0000) - (TOP << 16));
    k.C = _mm512_sub_epi32(k.C, less);
    for (I* g : {&k.G, k.L, k.L + 1}) *g = _mm512_max_epi32(_mm512_sub_epi32(*g, less), _mm512_setzero_si512());
  }
  id[0] = best & 0xffff;
  v[0] = k.B[id[0]];
  id[1] = before(v[0], id[0]);
  v[1] = k.B[id[1]];
  id[2] = before(v[1], id[1]);
  v[2] = k.B[id[2]];
  int32_t* to = k.at + SWP_T(HI);
  const I rows = _mm512_add_epi32(ld(P.mid), d32(SWP_T(HI4))), base = _mm512_add_epi32(ld(P.io4), d32(SWP_T(AT))),
          none = d32(-1);
  I at = ldu(to);
  // From the oldest block to the newest: groups from the start of the block on are cleared, those before its end are
  // set to its place.
  for (int u = 2; u >= 0; u--) {
    const unsigned long e = id[u] >> 4;
    const __mmask16 from = _mm512_cmpgt_epi32_mask(rows, d32(k.row[e] - (int)e + (uint16_t)v[u] / W - MINB));
    at = _mm512_mask_add_epi32(_mm512_mask_mov_epi32(at, from, none),
                               _mm512_mask_cmplt_epi32_mask(from, rows, d32(k.row[e])), base,
                               d32((id[u] << 16) + k.col[e]));
  }
  _mm512_storeu_si512(to, _mm512_ternarylogic_epi32(at, d32(P.low), base, 0xb8));
}
#endif
// The working memory of one thread: two lines that are swept by turns, two sets of columns of B, and the plan.
struct Work {
  Line l[2];
  Cols c[2];
  Plan p;
  Blk blk[1120];  // buffer of the scalar traceback in finish()
  alignas(64) uint32_t id[2][W];  // traceback: cells, and their entries of B
  const int32_t none[FIELDS * W] = {};  // the tile of a line without a job
#if SS_NARROW
  Tmp t;
#endif
  // Sets the last slot of the anchors and of the columns to fixed values, and clears the entries of dia for the rows
  // before the first one, which may fill a group of four.
  Work() {
    for (int i : {0, 1})
      l[i].az[SLOTS - 1] = c[i].cz[COLS - 1] = INT32_MIN, l[i].ax[SLOTS - 1] = c[i].cx[COLS - 1] = 0, l[i].c = c + i,
                      c[i].key = nullptr, memset(l[i].dia, 0, 64), bars(l[i]);
  }
};
#if !SS_NARROW
// Plans the sweep of job j in line k: its blocks, the stretches (runs of rows that are swept in one go) and the tiles,
// each computed in the lanes of a vector; also prepares columns, centres, first anchors and the DP state. Returns false
// if the job has no block, or is too long or too fragmented for the buffers (noted by NO_ROOM).
static SWP_IN bool begin(Line& k, Cols& c, Plan& w, const Par& P, const Job& j) {
  const Blk* blk = j.blk;
  const long nb = j.nb;
  if (nb - 1ul > 999 || std::max(j.LA, j.LB) > STEPS - 32) return nb && NO_ROOM("swp.h");
  const Blk f = blk[0], z = blk[nb - 1];
  const int x0 = std::max(0, f.a - P.eend), end = std::min(j.LA, z.a + z.n + P.eend), r0 = x0 & ~3,
            ns = (end - r0 + 3) >> 2;
  auto add = [](I a, I b) __attribute__((always_inline)) { return _mm512_add_epi32(a, b); };
  auto sub = [](I a, I b) __attribute__((always_inline)) { return _mm512_sub_epi32(a, b); };
  auto lo16 = [&](I a) __attribute__((always_inline)) { return _mm512_and_si512(a, d32(P.low)); };
  auto hi16 = [](I a) __attribute__((always_inline)) { return _mm512_srli_epi32(a, 16); };
  auto both = [&](I a, I b) __attribute__((always_inline)) {
    return _mm512_ternarylogic_epi32(a, d32(P.low), _mm512_slli_epi32(b, 16), 0xe2);
  };
  auto stu = [](int32_t * p, I x) __attribute__((always_inline)) { _mm512_storeu_si512(p, x); };
  const I low = d32(P.low), io = ld(P.io), zero = _mm512_setzero_si512(), twice = ld(P.twice), w16 = d32(P.w16),
          one = d32(P.one);
  long g = 0;
  w.from[0] = x0;
  {
    I open = d32(x0 | std::max(0, f.a - x0 - P.least) << 16), done = zero;
    const I shut = d32(end | std::max(0, end - z.a - z.n - P.least) << 16);
    // Fifteen blocks a step, read from two vectors. For each block: start a, end e, diagonal d and the gap to the next
    // one; far marks a gap too long in A (P.ext2) or too unequal (P.room), and the last block: a stretch ends there.
    for (long u = 0;; u += W - 1) {
      const long left = std::min(nb - u, 21L);
      const uint64_t in = _bzhi_u64(-1, 3 * left);
      const __mmask16 on = _bzhi_u32(0x7fff, left), last = _mm512_cmpeq_epi32_mask(io, d32(left - 1));
      const I v = _mm512_maskz_loadu_epi16(in, blk + u),
              y = _mm512_maskz_loadu_epi16(in >> 32, (const uint16_t*)(blk + u) + (in >> 32 ? 32 : 0)),
              ab = _mm512_permutex2var_epi16(v, ld(P.take[0]), y),
              ee = _mm512_add_epi16(ab, _mm512_permutex2var_epi16(v, ld(P.take[1]), y)),
              nx = _mm512_permutex2var_epi16(v, ld(P.take[2]), y), gap = _mm512_sub_epi16(nx, ee), a = lo16(ab),
              e = lo16(ee), d = sub(hi16(ab), a), ga = lo16(gap), gb = hi16(gap), ext = d32(P.ext2),
              use = _mm512_min_epi32(_mm512_min_epi32(ga, ext), add(gb, d32(P.slack))), h = _mm512_srli_epi32(use, 1),
              h1 = sub(use, h), to = sub(lo16(nx), h1);
      const __mmask16 far =
          _kand_mask16(on, _kor_mask16(_kor_mask16(_mm512_cmpgt_epi32_mask(ga, ext),
                                                   _mm512_cmpgt_epi32_mask(_mm512_abs_epi32(sub(gb, ga)), d32(P.room))),
                                       last));
      // w.from[u + 1]: the row from which the next block counts for the band of a tile in place of block u.
      stu(w.from + u + 1,
          _mm512_mask_mov_epi32(_mm512_mask_mov_epi32(add(e, _mm512_srli_epi32(ga, 1)), far, to), last, low));
      stu(w.a + u, a);
      stu(w.e + u, e);
      stu(w.d + u, d);
      stu(w.on + u, _mm512_shuffle_epi8(add(add(d, d), d32(P.bias1)), twice));
      // A stretch gives up free rows at its ends if that saves a tile; otherwise it begins earlier, so that the number
      // of its rows is a multiple of four.
      const I p = _mm512_maskz_compress_epi32(
                  far, _mm512_mask_mov_epi32(both(add(e, h), _mm512_srli_epi32(h, 1)), last, shut)),
              q = _mm512_alignr_epi32(_mm512_maskz_compress_epi32(far, both(to, _mm512_srli_epi32(h1, 1))), open, 15),
              r = _mm512_and_si512(sub(p, q), d32(P.w15)), m = _mm512_min_epi32(hi16(p), r), n = sub(r, m);
      const __mmask16 stay = _mm512_cmpgt_epi32_mask(n, hi16(q));
      const I pad = _mm512_maskz_and_epi32(stay, sub(zero, r), d32(P.three)),
              x = _mm512_mask_sub_epi32(add(lo16(q), n), stay, lo16(q), pad),
              stop = _mm512_mask_mov_epi32(sub(lo16(p), m), stay, lo16(p)), was = _mm512_alignr_epi32(stop, done, 15);
      stu(w.x + g, x);
      stu(w.stop + g, stop);
      stu(w.pad + g, both(pad, _mm512_max_epi32(sub(was, x), zero)));
      const int cnt = __builtin_popcount(mask_bits(far));
      g += cnt;
      if (__builtin_expect(left < W, 1)) break;
      open = _mm512_permutexvar_epi32(d32(cnt), q);
      done = _mm512_permutexvar_epi32(d32(cnt), was);
    }
  }
  k.xy = j.A.xy;
  k.zw = j.A.zw;
  // Shifts of the fixed point of the coordinates of A.
  k.one = 1 << (16 + std::max(j.A.sh, 2));
  k.by = _mm_cvtsi32_si128(18 - j.A.sh);
  k.c = &c;
  k.r0 = r0;
  k.ns = ns;
  k.LB = j.LB * 0x10001;  // 0x10001: the value in both 16-bit halves
  k.span[0] = (z.a + z.n - f.a) * 0x10001;
  k.span[1] = (z.b + z.n - f.b) * 0x10001;
  columns(c, P, j.B, j.LB, f.b - P.eend - 2 * W, z.b + z.n + P.eend + 2 * W);
  centres(k, P, j.A, j.LA, r0, ns);
  // k.dia holds for each row on the given path 2 * diagonal + P.bias1, and 0 for the other rows; m counts the aligned
  // pairs. The expected level of lDDT then picks the table of agreement.
  {
    uint16_t* dia = k.dia + 32 - r0;
    long u = 0;
    int m = 0;
    do {
      long a = w.a[u];
      const long e = w.e[u];
      const I on = d32(w.on[u]);
      m += e - a;
#pragma GCC unroll 1
      do _mm512_storeu_si512(dia + a, on);
      while (__builtin_expect((a += 32) < e, 0));
      _mm512_storeu_si512(dia + e, zero);
    } while (++u < nb);
    const long lev = level(P, j.score, m);
    k.kept = P.kept[lev];
    k.gq = P.gq[lev];
#if SS_WIDE
    k.lev = lev;
    k.vast = j.B.sh > z4::VAST || !P.lanes;
#endif
  }
  int32_t* t = k.tile[0];
  int step = 1;
  I was = low, cw = low;
  const I first = d32(r0);
  // Eight stretches at a time: a prefix sum gives the first step (low word) and the first tile (high word) of each.
  for (long s = 0;;) {
    const __mmask16 in = _bzhi_u32(-1, std::min(g - s, 8L));
    const I x1 = ldu(w.x + s), stop = ldu(w.stop + s), len = sub(stop, x1),
            v = _mm512_maskz_add_epi32(in, len, _mm512_slli_epi32(_mm512_srli_epi32(add(len, d32(P.w15)), 4), 16));
    I p = add(v, _mm512_alignr_epi32(v, zero, 15));
    p = add(p, _mm512_alignr_epi32(p, zero, 14));
    p = add(p, _mm512_alignr_epi32(p, zero, 12));
    const unsigned all = _mm256_extract_epi32(_mm512_castsi512_si256(p), 7);
    p = sub(p, v);
    const I off = _mm512_mask_srli_epi32(low, in, p, 16), xo = sub(x1, _mm512_slli_epi32(off, 4)),
            so = add(sub(lo16(p), x1), d32(step)), pad = ldu(w.pad + s);
    if ((step += all & 0xffff) > STEPS - 16) return NO_ROOM("swp.h");
    long left = all >> 16;
    I at = io;
    // Sixteen tiles at a time; a binary search over the eight stretches finds the stretch i of each tile.
    for (;;) {
      I i = _mm512_maskz_mov_epi32(_mm512_cmple_epi32_mask(_mm512_permutexvar_epi32(d32(P.four), off), at),
                                   d32(P.four)),
        n = add(i, d32(P.two));
      i = _mm512_mask_mov_epi32(i, _mm512_cmple_epi32_mask(_mm512_permutexvar_epi32(n, off), at), n);
      n = add(i, one);
      i = _mm512_mask_mov_epi32(i, _mm512_cmple_epi32_mask(_mm512_permutexvar_epi32(n, off), at), n);
      const I x = add(_mm512_permutexvar_epi32(i, xo), _mm512_slli_epi32(at, 4)),
              y = _mm512_min_epi32(add(x, w16), _mm512_permutexvar_epi32(i, stop)),
              go = add(_mm512_permutexvar_epi32(i, so), x),
              pb =
                  _mm512_maskz_permutexvar_epi32(_mm512_cmpeq_epi32_mask(_mm512_permutexvar_epi32(i, off), at), i, pad),
              xp = add(x, lo16(pb)), bar = hi16(pb);
      I lo = low, up = sub(zero, low);
      long u = 0;
      // The lowest and the highest diagonal of the blocks that count for the rows of the tile; the band is centred
      // between them.
      do {
        const __mmask16 on =
            _mm512_mask_cmplt_epi32_mask(_mm512_cmpgt_epi32_mask(y, d32(w.from[u])), xp, d32(w.from[u + 1]));
        lo = _mm512_mask_min_epi32(lo, on, lo, d32(w.d[u]));
        up = _mm512_mask_max_epi32(up, on, up, d32(w.d[u]));
      } while (++u < nb);
      // put stores a field of sixteen tiles; two stores its low word in both halves of the dword.
      auto put = [&](int f, I v) __attribute__((always_inline)) { st(&SWP_T(f), v); };
      auto two = [&](int f, I v) __attribute__((always_inline)) { put(f, _mm512_shuffle_epi8(v, twice)); };
      const I cell = _mm512_slli_epi32(go, 4), d = _mm512_srai_epi32(sub(add(lo, up), d32(P.w15)), 1), c = add(x, d),
              row = sub(x, first), ye = sub(y, first), s3 = _mm512_srai_epi32(sub(ye, one), 2),
              s0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(add(add(row, bar), d32(P.two)), 2), zero), s3),
              col = add(c, d32(P.off)), next = add(y, d),
              hi = _mm512_max_epi32(_mm512_srai_epi32(sub(ye, d32(P.lag - 1)), 2), zero),
              hi4 = _mm512_slli_epi32(sub(hi, w16), 2);
      put(X, x);
      put(STEP, go);
      put(END, add(go, sub(y, x)));
      put(S0, s0);
      put(S1, _mm512_min_epi32(add(s0, one), s3));
      put(S2, _mm512_min_epi32(add(s0, d32(P.two)), s3));
      put(S3, _mm512_min_epi32(add(s0, d32(P.three)), s3));
      put(COL, col);
      put(ROW, row);
      put(ORG, _mm512_sub_epi16(both(row, col), d32(P.lead)));
      put(LIVE, _mm512_sllv_epi32(d32(-1), bar));
      two(BAR2, bar);
      two(X2, sub(x, d32(f.a)));
      two(C2, c);
      two(C3, sub(c, d32(f.b)));
      two(CUR, add(add(d, d), d32(P.bias1 - 1)));
      put(SHIFT,
          _mm512_max_epi32(_mm512_min_epi32(sub(c, _mm512_alignr_epi32(next, cw, 15)), d32(2 * W)), d32(-2 * W)));
      put(KEEP, _mm512_movm_epi32(_mm512_cmpeq_epi32_mask(x, _mm512_alignr_epi32(y, was, 15))));
      put(DIA, both(row, sub(add(d, d32(r0 + OFF)), cell)));
      put(CELL, sub(cell, w16));
      put(HI, hi);
      put(HI4, hi4);
      put(AT, add(hi4, _mm512_slli_epi32(hi4, 16)));
      const long now = std::min(left, (long)W);
      left -= now;
      k.last = t + now - 1;
      put(NEXT, one);
      if (__builtin_expect(!left && s + 8 >= g, 1)) goto planned;
      // NEXT is the offset to the next tile: 1 within a set of sixteen, and from the last tile used to the next set.
      t[NEXT * W + now - 1] = FIELDS * W + 1 - now;
      t += FIELDS * W;
      was = _mm512_permutexvar_epi32(d32(now - 1), y);
      cw = _mm512_permutexvar_epi32(d32(now - 1), next);
      at = add(at, w16);
      if (!left) break;
    }
    s += 8;
  }
planned:
  k.t = k.tile[0];
  // The first anchors: a group of four rows is an anchor if its two middle rows lie on the given path, on one diagonal.
  {
    const I mids = ld(P.mids), top = d32((j.LA - r0) & ~3);
    I base = add(ld(P.io4), d32((r0 + OFF - BIAS / 2) * 65536)), mid = ld(P.mid);
    long s = 0;
    st(k.at + 2 * W, d32(-1));
    st(k.at + 3 * W, d32(-1));
    do {
      const I x = _mm512_permutex2var_epi16(ld(k.dia + 32 + 4 * s), mids, ld(k.dia + 64 + 4 * s));
      const __mmask16 on = _mm512_mask_cmpeq_epi32_mask(
          _mm512_mask_test_epi32_mask(_mm512_cmplt_epi32_mask(mid, top), x, one), x, _mm512_rol_epi32(x, 16));
      st(k.at + W + s, _mm512_mask_add_epi32(d32(-1), on, base, _mm512_andnot_si512(low, _mm512_srli_epi32(x, 1))));
      base = add(base, d32(W * 0x40004));
      mid = add(mid, d32(4 * W));
    } while ((s += 16) < ns);
  }
  // The start of the DP; cell 0 ends every traceback.
  k.G = k.L[0] = zero;
  k.B[0] = MINB * W * -65535;
  k.lp = 0;
  k.row[0] = -1;
  k.col[0] = 0;
  return true;
}

// Traces the path back from cell id and writes its blocks to o in rising order; returns their number. Up to sixteen
// blocks are made at once (96 bytes are then written, and a lone block under 2 * MINB pairs gives 0); if there are
// more, or two of them adjoin, a scalar loop is used, which merges adjoining blocks.
static SWP_IN int finish(Work& w, const Line& k, const Par& P, unsigned id, Blk* o) {
  unsigned u = id;
#pragma GCC unroll 16
  for (int i = 0; i < W; i++) {
    w.id[0][i] = u;
    u = before(w.id[1][i] = k.B[u], u);
  }
  const I ids = ld(w.id[0]), e = _mm512_srli_epi32(ids, 4),
          n = _mm512_add_epi32(_mm512_sub_epi32(e, _mm512_srli_epi32(_mm512_and_si512(ld(w.id[1]), d32(P.low)), 4)),
                               d32(MINB)),
          r = _mm512_add_epi32(_mm512_i32gather_epi32(e, k.col, 4), _mm512_slli_epi32(ids, 16)),
          to = _mm512_add_epi16(_mm512_add_epi16(r, _mm512_slli_epi32(r, 16)), d32(1 + k.r0 | (1 - OFF) * 65536)),
          from = _mm512_sub_epi16(to, _mm512_shuffle_epi8(n, ld(P.twice)));
  const __mmask16 on = _mm512_test_epi32_mask(ids, ids);
  const int m = __builtin_popcount(mask_bits(on));
  // The fast path holds if the traceback has ended and no block begins where the block before it ends.
  if (__builtin_expect(!u && !mask_bits(_mm512_mask_cmpeq_epi32_mask(on >> 1, from, _mm512_alignr_epi32(to, to, 1))),
                       1)) {
    const I ix = _mm512_sub_epi32(d32(m - 1), ld(P.io)), ab = _mm512_permutexvar_epi32(ix, from),
            nn = _mm512_permutexvar_epi32(ix, n);
    _mm512_storeu_si512(o, _mm512_permutex2var_epi16(ab, ld(P.rec[0]), nn));
    _mm256_storeu_si256((__m256i*)o + 2, _mm512_castsi512_si256(_mm512_permutex2var_epi16(ab, ld(P.rec[1]), nn)));
    return m == 1 && _mm512_cvtsi512_si32(n) < 2 * MINB ? 0 : m;
  }
  Blk *const last = w.blk + 1100, *p = last;
  *p = Blk{0, 0, 0};
  for (; id; id = before(k.B[id], id)) {
    const unsigned e = id >> 4, n = e - (uint16_t)k.B[id] / W + MINB;
    const int r = k.row[e] + 1, a = r + k.r0, b = (int16_t)((k.col[e] >> 16) + id) - OFF + r;
    if (p->a == a && p->b == b) *p = Blk{(uint16_t)(a - n), (uint16_t)(b - n), (uint16_t)(p->n + n)};
    else *--p = Blk{(uint16_t)(a - n), (uint16_t)(b - n), (uint16_t)n};
  }
  memcpy(o, p, (last - p) * sizeof(Blk));
  return last - p;
}
#endif
#if SS_NARROW
// One turn of run() in the narrow form (swp2.h): line a walks its tile while the next tile of line b is prepared.
// Returns whether a has more tiles. Not inlined, so that the code stands once in the program.
__attribute__((noinline)) static bool turn(Work& w, const Par& P, Line* a, Line* b, unsigned& best) {
  bool more = false;
  if (b->job >= 0) cull(*b, P);
  if (a->job >= 0) best = walk(*a, w.t, P), more = a->t != a->last;
  if (b->job >= 0) codes(*b, w.t, P);
  if (more) back(*a, P, best);
  if (b->job >= 0) gains(*b, w.t, P);
  return more;
}
#endif
// Re-aligns the lines get(0 .. n - 1). The blocks of a line that was made anew are written at o, which moves on by
// their number, and reported by put(i, blocks, number); at least sixteen blocks are written, so o needs that room. Two
// lines are processed by turns: while one runs the DP of a tile, the anchors, codes and gains of the next tile of the
// other are prepared.
template <class Get, class Put> static inline void run(Work& w, const Par& P, int n, Get get, Blk*& o, Put put) {
  Line *a = w.l, *b = w.l + 1;
  auto idle = [&](Line* l) {
    l->job = -1;
    l->t = w.none;
    l->ns = 0;
  };
  idle(a);
  idle(b);
  for (int i = 0;; std::swap(a, b)) {
    unsigned best = 0;
    bool more = false;
#if SS_NARROW
    more = turn(w, P, a, b, best);
#else
    {
      Cull c(*b, P);
      if (a->job >= 0) c.upto(b->ns - 3 * W), best = walk(*a, P, c), more = a->t != a->last;
      else c.close();
    }
    if (b->job >= 0) SWP_Z codes(*b, P);
    if (more) back(*a, P, best);
    if (b->job >= 0) SWP_Z gains(*b, P);
#endif
    // Line a has walked its last tile: its blocks are written, and it takes the next job that can be planned.
    if (!more) {
#if SS_NARROW
      if (a->job >= 0)
        if (const int m = finish(w.blk + 1100, *a, best & 0xffff, o)) put(a->job, o, m), o += m;
#else
      if (a->job >= 0)
        if (const int m = finish(w, *a, P, best & 0xffff, o)) put(a->job, o, m), o += m;
#endif
      for (idle(a); i < n && a->job < 0; i++) {
        const Job j = get(i);
        // The columns of the other line are shared if it has the same chain B; else the set that it does not use is
        // taken.
        if (begin(*a, b->c->key == j.B.xy ? *b->c : w.c[b->c == w.c], w.p, P, j)) a->job = i;
      }
      if (a->job < 0 && b->job < 0) return;
    }
  }
}
}  // namespace swp

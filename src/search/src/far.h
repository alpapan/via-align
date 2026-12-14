// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// far.h: one wide re-alignment of a line under a rigid superposition. It reaches blocks that no band along the given
// alignment holds, for example past an insert or in another register.
// Superposition followed by dynamic programming on a distance score: Gerstein & Levitt 1998 (Protein Sci 7:445).
// All coordinates are reduced to signed bytes in the frame of B. Eight of the given pairs that fit decide which
// residues count as near. A row is four consecutive residues of A, a column one residue of B; a cell scores the mean
// square distance of its four pairs. The given pairs always take part.
// H(r, u) = s + max(H(r-1, u-4), best H(r' < r, u' < u) - open, 0), in a band of 128 diagonals d = u - 4 r - base.
// Vector k, lane l holds d = 8 l + k as one 32-bit number: value, cell where the previous block ended, rows of this
// block.
// Where little lies free before and behind the given pairs, 64 diagonals d = 4 l + k are used. Given rows that fit well
// are merged with the row before them.

#pragma once
#include "common.h"
#include "sup.h"
#include "cpl.h"
#if SS_NARROW
#include "v3.h"
#include "v8.h"
#endif
#ifdef S128_SSE2
#include "s2_more.h"
#endif
namespace far {
using namespace sup;
typedef __m512i I;

// Capacities: MAXP rows of A, MAXR rows taken, WALK rows stored by one walk, NT stretches of B (16 residues each), LD
// words in a plane of columns for the band of 128 diagonals, LW for the band of 64. SH: number of bits below the value
// in a 32-bit cell.
enum { MAXP = 1056, MAXR = 640, WALK = 255, NT = 255, LD = 576, LW = 2 * LD, SH = 19 };

// SCALE: integer steps per unit of score. STEP: 32768 x bytes per coordinate step (see BY). EDGE: largest byte
// magnitude accepted as in range. OUT: column sum that bars a cell.
enum { SCALE = 32, STEP = 1457, EDGE = 126, OUT = 1 << 20 };

// U1: coordinate steps per Angstrom; BY: bytes per step
static const float U1 = sqrtf(cpl::UNIT2), BY = STEP / 32768.f;

static inline I d32(int x) { return _mm512_set1_epi32(x); }

static inline I ld(const void* p) { return _mm512_loadu_si512(p); }

static inline void st(void* p, I x) { _mm512_storeu_si512(p, x); }

static inline I iota() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

// mask of the first min(n, 16) lanes
static inline __mmask16 tail(int n) { return _bzhi_u32(0xffff, std::min(n, 16)); }

static inline I adds(I a, I b) { return _mm512_adds_epi16(a, b); }

static inline I add(I a, I b) { return _mm512_add_epi32(a, b); }

static inline I sub(I a, I b) { return _mm512_sub_epi32(a, b); }

static inline I four(int a, int b, int c, int d) { return _mm512_setr4_epi32(a, b, c, d); }

// Load whose value the compiler must keep in a register instead of loading it again at each use.
static inline I ld1(const void* p) {
  I x = ld(p);
#ifdef __AVX512F__
  asm("" : "+v"(x));
#endif
  return x;
}

// Settings of the re-alignment and the integer tables that prep() derives from them.
struct Par {
  // A cell scores 1/(1 + d2/d0^2) - thr; open: cost of starting a new block; bonus: added to cells of given pairs;
  // core, rad, radb, sure: radii in Angstrom; held: score assumed for a row that is merged with another.
  float d0, thr, open, bonus, core, rad, radb, sure, held;
  // keep: shortest piece that is put back; holes: stretches of B not worth leaving out; reach, reachb: residues taken
  // past the ends; need: number of diagonals in play that the narrow band accepts.
  int keep, holes, reach, reachb, need;
  alignas(64) int16_t tab[64];  // cell score less iopen, x 8, by half the sum of 4 squares
  // Integer forms: iopen in steps of 1/SCALE; the *2 fields are squared radii in byte units (sure2: twice that; less2 =
  // rad2 - radb^2). bon[h][k]: bonus of a given row that stands for k more rows, in both 16-bit halves; h = 1: half the
  // score steps.
  int iopen, core2, rad2, less2, sure2, bon[2][MAXR];
#if SS_NARROW
#ifdef S128_SSE2
  uint16_t tw[2][256];  // cell scores as cells() stores them
  int gain;  // the most that a row adds to a path, without the bonus
#else
  alignas(32) uint8_t tc[2][4][32];
#endif
  bool lanes;
  void prep2();  // tables of the 256-bit form (far2.h)
#endif
  // Fills the integer fields and tables from the float settings; call after these are set.
  void prep() {
    const float q = BY * U1, d = d0 * d0 * q * q;
    iopen = lrintf(SCALE * open);
    sure2 = lrintf(2 * sure * sure * q * q);
    const int b = lrintf(SCALE * bonus), c = lrintf(SCALE * (held - thr)) + b;
    for (int h = 0; h < 2; h++)
      for (int k = 0; k < MAXR; k++) bon[h][k] = std::min((b >> h) + (c >> h) * k, 4000) * 0x80008;
    // Index k is half the sum of the four squared distances in byte units; the factor 8 leaves SH - 16 low bits free.
    for (int k = 0; k < 63; k++) tab[k] = (lrintf(SCALE * (d / (d + 0.5f * k) - thr)) - iopen) * 8;
    tab[63] = -4000;  // last entry: barred cell
    core2 = lrintf(core * core * q * q);
    rad2 = lrintf(rad * rad * q * q);
    less2 = rad2 - lrintf(radb * radb * q * q);
#if SS_NARROW
    prep2();
#endif
  }
};

// Fixed-point points of a chain: xy holds x and y of a residue as two 16-bit words, zw holds z; L residues.
struct Pts {
  const int32_t *xy, *zw;
  int L, big;  // big: the chain's extent does not fit into bytes
};

// View of the points of cpl.h; beyond scale shift 7 the chain is too wide for bytes.
static inline Pts of(const cpl::Pts& p, int L) { return {p.xy, p.zw, L, p.sh > 7}; }

// Scratch memory of one thread for the whole re-alignment.
struct alignas(64) Mem {
  I H[8 * (WALK + 2)];  // stored cells, eight vectors per row
  // col: planes of column sums followed by planes of coordinate bytes ([0]: all of B by u & 3, [1]: the stretches
  // taken); id: cell numbers for the three widths of the length field; one, one4: mask bits of one diagonal; back[r] =
  // -4 r.
  int32_t col[2][16 * LD], id[3][8 * WALK + 8], one[129 * 4], one4[65 * 2], back[MAXR + 16];
  // w: bytes of the four residues of each row of A and a term from their squares; tm, tn: midpoints of the stretches of
  // B and half their squares; the others are working arrays.
  int32_t w[5][MAXP], tm[NT + 33], tn[NT + 33], rv[MAXR], cd[MAXR], bk[MAXR], pt[16], lo[16], hi[16], d[16], p0[16],
      p3[16];
  int16_t jr[MAXP + 128];
  uint8_t tl[192], on[WALK + 65];
  Blk o[MAXR];
};

namespace y {
struct Mem;
}

// Per-thread handle of the scratch memory. key, keyL: a points array and a length that are remembered between calls;
// forget() clears the key.
struct Work {
  Mem* m = nullptr;
  const int32_t* key = nullptr;
  int keyL;
#if SS_NARROW
  y::Mem* m2 = nullptr;
  const int32_t* key2 = nullptr;
  int keyL2;
  bool small;

  void forget() { key = key2 = nullptr; }
#else
  void forget() { key = nullptr; }
#endif
  // Allocates the scratch memory on first use and fills its constant tables.
  void room() {
    if (m) return;
    m = (Mem*)memset(placed(47, sizeof(Mem)), 0, sizeof(Mem));
    // bar the first 16 cells of eight planes
    for (int p = 0; p < 8; p++) st(m->col[0] + p * LD, d32(OUT)), st(m->col[1] + p * LD, d32(OUT));
    for (int r = 0; r < 8 * WALK + 8; r++)
      // Cell number: all bits above SH set, vector number above 4 bits of lane and 4 to 6 bits of length; length 1.
      for (int h = 0; h < 3; h++) m->id[h][r] = -(1 << SH) | r << (8 + h) | 1;
    // Mask bit of diagonal c = 8 l + k at the position where the 16-bit pack in walk() puts it; entry 128 stays empty.
    for (int c = 0; c < 128; c++) m->one[4 * c + (c >> 1 & 3)] = 1u << ((c >> 2 & 24) + (c << 2 & 4) + (c >> 3 & 3));
    // the same for c = 4 l + k (walk4)
    for (int c = 0; c < 64; c++) m->one4[2 * c + (c >> 1 & 1)] = 1u << ((c >> 1 & 24) + (c << 2 & 4) + (c >> 2 & 3));
    for (int r = 0; r < MAXR + 16; r++) m->back[r] = -4 * r;  // four residues per row
  }
};

struct Info {
  float score;
  int core;
};

// Prefetch of the points that are needed next: x y from a to ae, z at da bytes further on; likewise b, be, db. The walk
// fetches one cache line of each array per row.
struct Ahead {
  const char *a, *ae, *b, *be;
  long da, db;

  void step() {
    line_ahead(a);
    line_ahead(a + da);
    line_ahead(b);
    line_ahead(b + db);
    a = std::min(a + 64, ae);
    b = std::min(b + 64, be);
  }

  void rest() {  // fetches all that remains
    while (a < ae || b < be) step();
  }
};

// Adds to s, per lane, the squares of the three coordinates, which u holds as bytes 128 - coordinate.
static inline I squares(I u, I s) {
  const I a = _mm512_abs_epi8(_mm512_xor_si512(u, d32(0x808080)));
  dpbusd(s, a, a);
  return s;
}

// Lays the stretches t0 .. t1-1 of B (16 residues each) out as columns in k.col[0]: four planes of bytes by u & 3 and
// four planes of sums over four consecutive residues; also the midpoint of each stretch (k.tm, k.tn). BIG: coordinates
// are taken relative to cx (x y) and cz (z); residues beyond EDGE bytes are barred.
template <bool BIG> static inline void fill(Mem& k, const Par& P, const Pts& B, int t0, int t1, I cx, I cz) {
  const I f = _mm512_set1_epi16(STEP), fz = d32(STEP), top = d32(0x80808080), out = d32(-4 * OUT), low = d32(0x10101),
          // ia, ib: byte shuffles that sort residues into planes; ic: picks one lane per stretch for the midpoints.
          ia = add(_mm512_mullo_epi32(_mm512_and_si512(iota(), d32(7)), d32(0x10101010)),
                   _mm512_mask_set1_epi32(d32(0x09080100), 0xff00, 0x0b0a0302)),
          ib = add(ia, d32(0x04040404)), ic = _mm512_setr_epi32(1, 5, 9, 13, 17, 21, 25, 29, 0, 0, 0, 0, 0, 0, 0, 0);
  // Halves a sum with its sign turned, offset so that the last table entry is reached where 16-bit words saturate.
  auto half = [](I a) { return _mm512_srai_epi32(sub(d32(1 + 2 * (32768 - 64)), a), 1); };
  const int last = (B.L - 1) & ~15, end = std::min(B.L, 16 * t1) - 16 * t0;
  int32_t* y = k.col[0] + 16;
  I a0 = out, a1 = out, a2 = out, s1 = out, s2 = out, s3 = out;
  // Stores the sums of planes 1 to 3 of the previous group, whose four residues reach into the next lane.
  auto rest = [&](I b0, I b1, I b2) {
    st(y + LW - 16, half(add(s1, _mm512_alignr_epi32(b0, a0, 1))));
    st(y + 2 * LW - 16, half(add(s2, _mm512_alignr_epi32(b1, a1, 1))));
    st(y + 3 * LW - 16, half(add(s3, _mm512_alignr_epi32(b2, a2, 1))));
  };
  for (int t = t0; t < t1; t += 4, y += 16) {
    I v[4], p[4], u[4], n[4];
    for (int q = 0; q < 4; q++) {
      const int i = std::min(16 * (t + q), last);
      I x = ld(B.xy + i), z = ld(B.zw + i);
      if (BIG) x = _mm512_subs_epi16(x, cx), z = _mm512_subs_epi16(z, cz);
      // Scale to bytes with rounding and saturate.
      v[q] = _mm512_packs_epi16(_mm512_mulhrs_epi16(x, f), _mm512_mulhrs_epi16(z, fz));
    }
    for (int h = 0; h < 2; h++) {
      const I a = _mm512_permutex2var_epi8(v[0], h ? ib : ia, v[1]),
              b = _mm512_permutex2var_epi8(v[2], h ? ib : ia, v[3]);
      p[2 * h] = _mm512_shuffle_i64x2(a, b, 0x44);
      p[2 * h + 1] = _mm512_shuffle_i64x2(a, b, 0xee);
    }
    for (int q = 0; q < 4; q++) {
      n[q] = d32(0);
      u[q] = _mm512_sub_epi8(top, p[q]);
      dpbusd(n[q], top, p[q]);
      dpbusd(n[q], u[q], p[q]);  // n = 256 x sum of bytes - |b|^2
      if (BIG) {
        const I e = _mm512_subs_epu8(_mm512_abs_epi8(p[q]), _mm512_set1_epi8(EDGE));
        n[q] = _mm512_mask_mov_epi32(n[q], _mm512_test_epi32_mask(e, e), out);
      }
      st(y + (4 + q) * LW, p[q]);
    }
    // Midpoint of a stretch: average of eight of its residues, corrected for the three averages that round up.
    I m = _mm512_avg_epu8(_mm512_avg_epu8(u[0], u[1]), _mm512_avg_epu8(u[2], u[3]));
    m = _mm512_max_epu8(_mm512_subs_epu8(_mm512_avg_epu8(m, _mm512_shuffle_epi32(m, _MM_PERM_DBCA)), d32(0x80010101)),
                        low);
    m = _mm512_permutex2var_epi32(m, ic, _mm512_srai_epi32(squares(m, d32(P.less2)), 1));
    _mm_storeu_si128((__m128i*)(k.tm + t - t0), _mm512_castsi512_si128(m));
    _mm_storeu_si128((__m128i*)(k.tn + t - t0), _mm512_extracti32x4_epi32(m, 1));
    const I b1 = add(n[0], n[1]), b2 = add(b1, n[2]);
    rest(n[0], b1, b2);
    st(y, half(add(b2, n[3])));
    a0 = n[0];
    a1 = b1;
    a2 = b2;
    s3 = n[3];
    s2 = add(n[2], s3);
    s1 = add(n[1], s2);
  }
  rest(a0, a1, a2);
  // Bar all cells that would reach past the last residue.
  for (int p = 0; p < 4; p++) {
    int32_t* x = k.col[0] + p * LW + 16 + ((end - p) >> 2);
    st(x, d32(OUT));
    st(x + 16, d32(OUT));
  }
  // An incomplete last stretch takes one residue near its middle as midpoint.
  if (const int r = (16 * (t1 - t0) - 16 + end) >> 1; end & 15) {
    const I m = _mm512_max_epu8(_mm512_sub_epi8(d32(0x808080), d32(k.col[0][(4 + (r & 3)) * LW + 16 + (r >> 2)])), low);
    k.tm[t1 - 1 - t0] = _mm512_cvtsi512_si32(m);
    k.tn[t1 - 1 - t0] = _mm512_cvtsi512_si32(squares(m, d32(P.less2))) >> 1;
  }
}

// Mask of the lanes (among in) that lie near one of eight points. u: lanes as bytes 128 - coordinate, n: half their
// squares. p[0..7]: the negated bytes of the points, p[8..15]: 128 x sum + (r^2 - |p|^2) / 2.
static inline __mmask16 near(I u, I n, __mmask16 in, const int32_t* p) {
  I t[8];
  for (int k = 0; k < 8; k++) t[k] = _mm512_dpbusd_epi32(d32(p[8 + k]), u, d32(p[k]));
  for (int h = 4; h; h >>= 1)
    for (int k = 0; k < h; k++) t[k] = _mm512_max_epi32(t[k], t[k + h]);
  return _mm512_mask_cmpgt_epi32_mask(in, t[0], n);
}

// Dynamic programming over rows r0 .. r1-1 in 128 diagonals; stores the cells in k.H and returns the best cell. col:
// planes of columns; h = 1: half the score steps; lb: bits of the length field; base: first diagonal. The best earlier
// cell before a column is max(L, E) for vectors 0-3 and max(L, Y) for vectors 4-7. The cells of the next row are scored
// one row ahead.
static inline uint32_t walk(Mem& k, const Par& P, int r0, int r1, const int32_t* col, int h, int lb, int a0, int base,
                            Ahead& next) {
  // op: gap-open cost in the value field plus one row of length; A: lane number in the cell-number field.
  const I op = d32((P.iopen >> h << SH) + 1), low = _mm512_set1_epi16((-P.iopen >> h) * 8),
          A = _mm512_or_si512(_mm512_slli_epi32(iota(), lb), d32(-(1 << SH))),
          // last lanes of the groups of four before
          t1 = sub(_mm512_or_si512(iota(), d32(3)), d32(4)), t2 = sub(t1, d32(4));
  I S0 = ld(P.tab), S1 = ld(P.tab + 32), L0 = op, L1 = op, L2 = op, L3 = op, L4 = op, L5 = op, L6 = op, L7 = op, E = op,
    Y = op, x0, x1, x2, x3, *H = k.H + 8, *const again = k.H + 8 * (WALK + 1);
  // half the score steps, low 3 bits clear
  if (h) S0 = _mm512_slli_epi16(_mm512_srai_epi16(S0, 4), 3), S1 = _mm512_slli_epi16(_mm512_srai_epi16(S1, 4), 3);
  const int32_t* id = k.id[lb - 4] + 8;
  const I* D = k.H;
  const char *w = (const char*)k.w - a0, *bn = (const char*)(P.bon[h] - 1);
  Ahead ah = next;
  auto mx = [](I a, I b) { return _mm512_max_epi32(a, b); };
  // Scores the 128 cells of row r as 16-bit words in four vectors.
  auto row = [&](int r, I& y0, I& y1, I& y2, I& y3) __attribute__((always_inline)) {
    const int32_t* a = (const int32_t*)(w + (uint16_t)k.rv[r]);
    // mask of the given pair's diagonal, none if out of band
    __mmask32* gm = (__mmask32*)k.one + 4 * std::min<uint32_t>(k.cd[r] - base, 128);
    const I a0 = d32(a[0]), a1 = d32(a[MAXP]), a2 = d32(a[2 * MAXP]), a3 = d32(a[3 * MAXP]), q = d32(a[4 * MAXP]),
            bon = d32(*(const int32_t*)(bn + (k.bk[r] - k.bk[r + 1])));
    // Two vectors of cells: column sums plus dot products with the four residues of the row, packed to words and looked
    // up in the table; the cell of the given pair is raised to at least low and gets the bonus.
    auto cells = [&](const int32_t* s, I p0, I p1, I p2, I p3, I p4, int g) __attribute__((always_inline)) {
      I u = ld(s), v = ld(s + LD);
      dpbusd(u, a0, p0);
      dpbusd(v, a0, p1);
      dpbusd(u, a1, p1);
      dpbusd(v, a1, p2);
      dpbusd(u, a2, p2);
      dpbusd(v, a2, p3);
      dpbusd(u, a3, p3);
      dpbusd(v, a3, p4);
      const I x = _mm512_permutex2var_epi16(S0, adds(_mm512_packs_epi32(u, v), q), S1);
      return _mm512_mask_add_epi16(x, _load_mask32(gm + g), _mm512_max_epi16(x, low), bon);
    };
    const int u = (base - k.bk[r]) >> 2;
    // c: plane of the first column of the row, e: four planes further on; the bytes lie eight planes behind the sums.
    const int32_t *c = col + (u >> 1) + (u & 1) * 4 * LD, *e = col + ((u + 1) >> 1) + (~u & 1) * 4 * LD,
                  *pc = c + 8 * LD, *pe = e + 8 * LD;
    const I p2 = ld1(pc + 2 * LD), p3 = ld1(pc + 3 * LD), p4 = ld1(pe);
    y0 = cells(c, ld(pc), ld1(pc + LD), p2, p3, p4, 0);
    const I p5 = ld1(pe + LD), p6 = ld1(pe + 2 * LD);
    y1 = cells(c + 2 * LD, p2, p3, p4, p5, p6, 1);
    const I p7 = ld1(pe + 3 * LD), p8 = ld1(pc + 1);
    y2 = cells(e, p4, p5, p6, p7, p8, 2);
    y3 = cells(e + 2 * LD, p6, p7, p8, ld1(pc + LD + 1), ld(pc + 2 * LD + 1), 3);
  };
  row(r0, x0, x1, x2, x3);
  for (int r = r0;;) {
    // Run only as far as the length field can count.
    for (const int end = std::min(r1, r + (1 << lb) - 2); r < end; r++, D = H, H += 8, id += 8) {
      I y0, y1, y2, y3;
      ah.step();
      row(r + 1, y0, y1, y2, y3);
      // One vector of cells: extend the block on the diagonal or open a new one after the best earlier cell. Returns
      // the value with this cell's own number, as a candidate predecessor.
      auto step = [&](I L, I F, I x, int at) __attribute__((always_inline)) {
        const I s = at & 1 ? _mm512_maskz_unpackhi_epi16(0xaaaaaaaa, x, x)
                           : _mm512_maskz_unpacklo_epi16(0xaaaaaaaa, x, x),
                v = H[at] = _mm512_add_epi32(mx(mx(_mm512_add_epi32(D[at], op), L), F), s);
        return _mm512_ternarylogic_epi32(v, A, d32(id[at]), 0xe6);
      };
      auto up = [&](I x) { return _mm512_maskz_alignr_epi32(0x7fff, x, x, 1); };
      const I m0 = step(L0, E, x0, 0), m1 = step(L1, E, x0, 1), m01 = mx(m0, m1), g = mx(m01, step(L2, E, x1, 2)),
              m3 = step(L3, E, x1, 3), c4 = mx(m3, step(L4, Y, x2, 4)), c5 = mx(c4, step(L5, Y, x2, 5)),
              b3 = mx(c5, mx(step(L6, Y, x3, 6), L7)), gy = mx(g, Y), all = mx(mx(gy, step(L7, Y, x3, 7)), b3),
              // e, f: running max over the lanes of a group of four
              e = mx(all, _mm512_shuffle_epi32(all, _MM_PERM_CBAA)), f = mx(e, _mm512_shuffle_epi32(e, _MM_PERM_BAAA)),
              n4 = up(L0), n5 = up(mx(m0, L1)), n6 = up(mx(m01, L2)), n7 = up(mx(g, L3));
      // Complete the running maximum over all lanes with the last lanes of the groups of four before.
      Y = mx(mx(mx(f, up(E)), _mm512_maskz_permutexvar_epi32(0xfff0, t1, f)),
             mx(_mm512_maskz_permutexvar_epi32(0xff00, t2, f), _mm512_maskz_permutexvar_epi32(0xf000, d32(3), f)));
      E = mx(_mm512_maskz_alignr_epi32(0xfffe, Y, Y, 15), gy);
      L0 = mx(m3, L4);
      L1 = mx(c4, L5);
      L2 = mx(c5, L6);
      L3 = b3;
      L4 = n4;
      L5 = n5;
      L6 = n6;
      L7 = n7;
      x0 = y0;
      x1 = y1;
      x2 = y2;
      x3 = y3;
    }
    if (r == r1) break;
    // The length field is full: the running blocks go on as new blocks that point to their last cell, at no cost.
    for (int q = 0; q < 8; q++)
      again[q] = _mm512_sub_epi32(_mm512_ternarylogic_epi32(D[q], A, d32(id[q - 8]), 0xe6), d32(1));
    D = again;
  }
  next.a = ah.a;
  next.b = ah.b;
  return _mm_extract_epi32(_mm512_extracti32x4_epi32(Y, 3), 3);
}

// The same as walk() in 64 diagonals, four vectors per row. The best earlier cell before a column is max(L, Y); Y
// carries the maximum over all lanes to the left.
static inline uint32_t walk4(Mem& k, const Par& P, int r0, int r1, const int32_t* col, int h, int lb, int a0, int base,
                             Ahead& next) {
  const I op = d32((P.iopen >> h << SH) + 1), low = _mm512_set1_epi16((-P.iopen >> h) * 8),
          A = _mm512_or_si512(_mm512_slli_epi32(iota(), lb), d32(-(1 << SH))),
          on = _mm512_min_epi32(_mm512_add_epi32(iota(), d32(1)), d32(15)),  // next lane, the last one stays
          // last lanes of the groups of four before
          t1 = _mm512_sub_epi32(_mm512_or_si512(iota(), d32(3)), d32(4)), t2 = _mm512_sub_epi32(t1, d32(4));
  I S0 = ld(P.tab), S1 = ld(P.tab + 32), L1 = op, L2 = op, L3 = op, Y = op, D0 = op, D1 = op, D2 = op, D3 = op, x0, x1,
    *H = k.H + 8;
  if (h) S0 = _mm512_slli_epi16(_mm512_srai_epi16(S0, 4), 3), S1 = _mm512_slli_epi16(_mm512_srai_epi16(S1, 4), 3);
  const int32_t* id = k.id[lb - 4] + 8;
  const char *w = (const char*)k.w - a0, *bn = (const char*)(P.bon[h] - 1), *c0 = (const char*)col + base;
  Ahead ah = next;
  auto mx = [](I a, I b) { return _mm512_max_epi32(a, b); };
  auto row = [&](int r, I& y0, I& y1) __attribute__((always_inline)) {
    // The bytes lie four planes (of LW words) behind the sums.
    const int32_t *a = (const int32_t*)(w + (uint16_t)k.rv[r]), *c = (const int32_t*)(c0 - k.bk[r]), *p = c + 4 * LW;
    // mask of the given pair's diagonal, none if out of band
    __mmask32* gm = (__mmask32*)k.one4 + 2 * std::min<uint32_t>(k.cd[r] - base, 64);
    const I a0 = d32(a[0]), a1 = d32(a[MAXP]), a2 = d32(a[2 * MAXP]), a3 = d32(a[3 * MAXP]), q = d32(a[4 * MAXP]),
            bon = d32(*(const int32_t*)(bn + (k.bk[r] - k.bk[r + 1])));
    auto cells = [&](const int32_t* s, I p0, I p1, I p2, I p3, I p4, int g) __attribute__((always_inline)) {
      I u = ld(s), v = ld(s + LW);
      dpbusd(u, a0, p0);
      dpbusd(v, a0, p1);
      dpbusd(u, a1, p1);
      dpbusd(v, a1, p2);
      dpbusd(u, a2, p2);
      dpbusd(v, a2, p3);
      dpbusd(u, a3, p3);
      dpbusd(v, a3, p4);
      const I x = _mm512_permutex2var_epi16(S0, adds(_mm512_packs_epi32(u, v), q), S1);
      return _mm512_mask_add_epi16(x, _load_mask32(gm + g), _mm512_max_epi16(x, low), bon);
    };
    const I p2 = ld1(p + 2 * LW), p3 = ld1(p + 3 * LW), p4 = ld1(p + 1);
    y0 = cells(c, ld(p), ld1(p + LW), p2, p3, p4, 0);
    y1 = cells(c + 2 * LW, p2, p3, p4, ld1(p + LW + 1), ld(p + 2 * LW + 1), 1);
  };
  row(r0, x0, x1);
  for (int r = r0;;) {
    // Run only as far as the length field can count, as in walk().
    for (const int end = std::min(r1, r + (1 << lb) - 2); r < end; r++, H += 4, id += 4) {
      I y0, y1;
      ah.step();
      row(r + 1, y0, y1);
      auto step = [&](I & d, I L, I x, int at) __attribute__((always_inline)) {
        const I s = at & 1 ? _mm512_maskz_unpackhi_epi16(0xaaaaaaaa, x, x)
                           : _mm512_maskz_unpacklo_epi16(0xaaaaaaaa, x, x),
                v = H[at] = _mm512_add_epi32(mx(at ? mx(d, L) : d, Y), s);
        d = _mm512_add_epi32(v, op);
        return _mm512_ternarylogic_epi32(v, A, d32(id[at]), 0xe6);
      };
      auto up = [&](I x) { return _mm512_maskz_alignr_epi32(0x7fff, x, x, 1); };
      const I m0 = step(D0, Y, x0, 0), m1 = step(D1, L1, x0, 1), m01 = mx(m0, m1), m2 = step(D2, L2, x1, 2),
              all = mx(m01, mx(m2, step(D3, L3, x1, 3))), e = mx(all, _mm512_shuffle_epi32(all, _MM_PERM_CBAA)),
              f = mx(e, _mm512_shuffle_epi32(e, _MM_PERM_BAAA));  // running max over the lanes of a group of four
      Y = mx(mx(mx(f, _mm512_permutexvar_epi32(on, Y)), _mm512_maskz_permutexvar_epi32(0xfff0, t1, f)),
             mx(_mm512_maskz_permutexvar_epi32(0xff00, t2, f), _mm512_maskz_permutexvar_epi32(0xf000, d32(3), f)));
      L3 = up(mx(mx(m01, m2), L3));
      L2 = up(mx(m01, L2));
      L1 = up(mx(m0, L1));
      x0 = y0;
      x1 = y1;
    }
    if (r == r1) break;
    // The length field is full: the running blocks go on as new blocks, as in walk().
    auto again = [&](int q) {
      return add(_mm512_ternarylogic_epi32(H[q - 4], A, d32(id[q - 4]), 0xe6), sub(op, d32(1)));
    };
    D0 = again(0);
    D1 = again(1);
    D2 = again(2);
    D3 = again(3);
  }
  next.a = ah.a;
  next.b = ah.b;
  return _mm_extract_epi32(_mm512_extracti32x4_epi32(Y, 3), 3);
}

// Merges the new blocks o_[0..no) with the given blocks blk[0..nb): parts of given blocks that fit between the new
// blocks without crossing them in either chain, and hold at least P.keep pairs, are put back. Adjoining runs on one
// diagonal are joined. Writes to out and returns the number of blocks.
static inline __attribute__((always_inline)) int again(const Par& P, const Pts& A, const Pts& B, const Blk* blk, int nb,
                                                       const Blk* o_, int no, Blk* out) {
  int m = 0;
  for (int u = 0, t = 0, ea = 0, eb = 0; u <= no; u++) {
    const int na = u < no ? o_[u].a : A.L, nc2 = u < no ? o_[u].b : B.L;
    for (; t < nb; t++) {
      const int d = blk[t].b - blk[t].a, lo = std::max({(int)blk[t].a, ea, eb - d}), end = blk[t].a + blk[t].n,
                hi = std::min({end, na, nc2 - d});
      if (hi - lo >= P.keep) {
        if (m && out[m - 1].a + out[m - 1].n == lo && out[m - 1].b + out[m - 1].n == lo + d) out[m - 1].n += hi - lo;
        else out[m++] = Blk{(uint16_t)lo, (uint16_t)(lo + d), (uint16_t)(hi - lo)};
        ea = hi;
        eb = hi + d;
      }
      if (end > na) break;
    }
    if (u == no) break;
    const Blk b = o_[u];
    if (m && out[m - 1].a + out[m - 1].n == b.a && out[m - 1].b + out[m - 1].n == b.b) out[m - 1].n += b.n;
    else out[m++] = b;
    ea = b.a + b.n;
    eb = b.b + b.n;
  }
  return m;
}

// The wide re-alignment of A on B under the rigid superposition `pose`, starting from the given blocks blk[0..nb). It
// picks the rows (four residues of A) and columns (residues of B) near the given pairs that fit, runs the banded DP and
// turns its path into blocks. Returns the number of blocks in out (room for nb + A.L / 4 + 1); 0 means leave the line
// as it is. inf receives the number of fitting sample pairs (core) and the DP score.
#if SS_NARROW
static __attribute__((noinline, cold)) int slow(
#else
static inline int run(
#endif
    Work& wk, const Par& P, const Pts& A, const Pts& B, const Blk* blk, int nb, Blk* out, Info* inf, const Kept* pose,
    Ahead& ah) {
  wk.room();
  Mem& k = *wk.m;
  const I io = iota(), none = d32(-1), zero = _mm512_setzero_si512();
  *inf = {};
  if (std::max(A.L, B.L) > 16 * NT) return NO_ROOM("far.h");
  const Blk &bf = blk[0], &bl = blk[nb - 1], &bm = blk[nb >> 1];
  // k0 .. k1: rows of four residues of A, t0 .. t1: stretches of 16 residues of B, within P.reach and P.reachb of the
  // given blocks (at most 128 stretches). mi, mj: the middle aligned pair. tf: first stretch held in the planes.
  const int K = A.L >> 2, nT = (B.L + 15) >> 4, k0 = std::max(0, bf.a - P.reach) >> 4 << 2,
            k1 = std::min(K, (bl.a + bl.n + P.reach) >> 2), t0 = std::max(0, bf.b - P.reachb) >> 4,
            t1 = std::min({nT, ((bl.b + bl.n + P.reachb) >> 4) + 1, t0 + 128}), mi = bm.a + (bm.n >> 1),
            mj = bm.b + (bm.n >> 1), tf = B.big ? t0 : 0;
  // Columns of B as bytes. A chain too large for bytes is expressed relative to the middle pair and filled anew each
  // time; otherwise the planes of the whole chain are reused while wk.key and wk.keyL name the same B.
  if (B.big) fill<true>(k, P, B, t0, t1, d32(B.xy[mj]), d32(B.zw[mj])), wk.key = nullptr;
  else if (wk.key != B.xy || wk.keyL != B.L) fill<false>(k, P, B, 0, nT, zero, zero), wk.key = B.xy, wk.keyL = B.L;
  // The superposition in fixed point, one entry per axis: 65536 * (128 - byte) = to + rx . (x, y) + rz . z.
  I rx[3], rz[3], to[3];
  {  // lane numbers and scales follow the layout of Kept
    const I v = _mm512_mask_set1_epi16(_mm512_zextsi128_si512(_mm_loadu_si128((const __m128i*)pose)), 0x100,
                                       pose->r[5]),  // set apart: a masked load would also wait for the next cache line
            b = _mm512_mask_set1_epi32(_mm512_mask_set1_epi32(v, B.big ? 0 : 0x100, B.xy[mj]), B.big ? 0 : 0x200,
                                       B.zw[mj]),
            q = _mm512_permutexvar_epi16(four(0x70008, 0x80006, 0x60007, 0), v),
            c = _mm512_madd_epi16(_mm512_permutexvar_epi16(four(0x50004, 0x30005, 0x40003, 0), v),
                                  _mm512_mask_sub_epi16(q, 0xaaaaaaaa, zero, q)),
            n = _mm512_mulhrs_epi16(
                _mm512_mask_mov_epi32(v, 0xf00, c),
                _mm512_mask_mov_epi32(_mm512_set1_epi16(-2 * STEP), 0xf00, _mm512_set1_epi16(-4 * STEP))),
            x = _mm512_permutexvar_epi16(four(0x40003, 0x70006, 0x130011, 0), n),
            z = _mm512_maskz_permutexvar_epi16(0x55555555, four(5, 8, 0x15, 0), n);
    I s = d32((128 << 16) + (1 << 15));
    dpwssd(s, _mm512_permutexvar_epi16(four(0x10, 0x10011, 0x20012, 0), b), d32((-2 * STEP & 0xffff) - (154 << 16)));
    dpwssd(s, _mm512_sub_epi16(zero, d32(A.xy[mi])), x);
    dpwssd(s, _mm512_sub_epi16(zero, d32(A.zw[mi])), z);
    auto three = [](I a, I* o) {
      o[0] = _mm512_shuffle_epi32(a, _MM_PERM_AAAA);
      o[1] = _mm512_shuffle_epi32(a, _MM_PERM_BBBB);
      o[2] = _mm512_shuffle_epi32(a, _MM_PERM_CCCC);
    };
    three(x, rx);
    three(z, rz);
    three(s, to);
  }
  // Coordinate p of residues of A in the frame of B, in the fixed-point form above.
  auto turn = [&](int p, I xy, I zw) { return _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(to[p], xy, rx[p]), zw, rz[p]); };
  const int32_t* const bytes = k.col[0] + 4 * LW + 16;  // plane that holds the byte coordinates of the columns
  // Index in `bytes` of residue j of B: plane j & 3 (LW words apart), entry j >> 2.
  auto place = [](I j) {
    return add(_mm512_mullo_epi16(_mm512_and_si512(j, d32(3)), d32(LW)), _mm512_srai_epi32(j, 2));
  };
  // e plus the squared distance, in byte units, between a column p and a turned residue y of A.
  auto off = [](I p, I y, I e) {
    const I d = _mm512_min_epu8(_mm512_abs_epi8(_mm512_adds_epi8(p, _mm512_xor_si512(y, d32(0x808080)))),
                                _mm512_set1_epi8(127));
    dpbusd(e, d, d);
    return e;
  };
  // Loads up to 21 blocks (three 16-bit words each) from blk + u into two vectors, zero beyond the last block.
  auto blocks = [&](int u, I& b0, I& b1) {
    const uint64_t in = _bzhi_u64(-1, 3 * std::min(nb - u, 21));
    b0 = _mm512_maskz_loadu_epi16(in, blk + u);
    // pointer stays put when the mask is empty: no extra line touched
    b1 = _mm512_maskz_loadu_epi16(in >> 32, (const int16_t*)(blk + u) + (in >> 32 ? 32 : 0));
  };
  I b0, b1;
  blocks(0, b0, b1);
  // Sixteen sample pairs are spread evenly over the blocks. Of those closer than P.core2 (nc of them), eight are stored
  // in k.pt as the reference places for near().
  int nc;
  {
    const I odd = add(_mm512_mullo_epi16(io, d32(2)), d32(1)),
            s = _mm512_mullo_epi16(_mm512_or_si512(odd, _mm512_slli_epi32(odd, 16)), _mm512_set1_epi16(nb)),
            at = _mm512_mullo_epi16(_mm512_srli_epi16(s, 5), _mm512_set1_epi16(3));
    I ab, n;  // s: sample position in 32nds of a block; at: its word index in blk
    if (nb <= 21)
      ab = _mm512_permutex2var_epi16(b0, add(at, d32(0x10000)), b1),
      n = _mm512_permutex2var_epi16(b0, add(at, d32(0x20002)), b1);
    else {
      const I u = _mm512_srli_epi32(at, 16);
      ab = _mm512_i32gather_epi32(u, blk, 2);
      n = _mm512_i32gather_epi32(u, (const int16_t*)blk + 1, 2);
      n = _mm512_mask_mov_epi16(n, 0x55555555, _mm512_srli_epi32(n, 16));
    }
    const I ij = add(ab, _mm512_mulhi_epu16(_mm512_slli_epi16(s, 11), n)), i = _mm512_and_si512(ij, d32(0xffff)),
            j = sub(_mm512_srli_epi32(ij, 16), d32(16 * tf)), xy = _mm512_i32gather_epi32(i, A.xy, 4),
            zw = _mm512_i32gather_epi32(i, A.zw, 4);
    const __mmask16 in = _mm512_cmplt_epu32_mask(j, d32(16 * (t1 - tf)));
    const I p = _mm512_mask_i32gather_epi32(zero, in, place(j), bytes, 4), z = turn(2, xy, zw),
            u = _mm512_shuffle_epi8(_mm512_packus_epi16(turn(0, xy, zw), turn(1, xy, zw)),
                                    four(0x80800901, 0x80800b03, 0x80800d05, 0x80800f07)),
            y = _mm512_or_si512(u, _mm512_shuffle_epi8(_mm512_packus_epi16(z, z),
                                                       four(0x80018080, 0x80038080, 0x80058080, 0x80078080))),
            e = off(p, y, zero), top = d32(0x80808080);
    I c = d32(P.rad2);
    dpbusd(c, top, p);
    dpbusd(c, _mm512_sub_epi8(top, p), p);
    const __mmask16 core = _mm512_mask_cmplt_epi32_mask(in, e, d32(P.core2));
    nc = __builtin_popcount(mask_bits(core));
    const I pick =
        _mm512_permutexvar_epi32(_mm512_srli_epi32(_mm512_mullo_epi16(_mm512_and_si512(odd, d32(15)), d32(nc)), 4),
                                 // eight picks spread evenly over the nc fitting samples
                                 _mm512_maskz_compress_epi32(core, io));
    st(k.pt, _mm512_permutex2var_epi32(_mm512_subs_epi8(zero, p), _mm512_mask_add_epi32(pick, 0xff00, pick, d32(16)),
                                       _mm512_srai_epi32(c, 1)));
  }
  // For every row of A that the given pairs cover by half or more: its diagonal in jr (-32768 = none) and the byte
  // coordinates of the partners of its first and last residue in k.w[0], k.w[3]. M collects, one bit per stretch from
  // t0 on, the stretches of B that these rows reach.
  int16_t* const jr = k.jr - k0;
  uint64_t M[2];
  for (int t = 0; t < 128; t += 32) st(k.jr + t, _mm512_set1_epi16(-32768));
  for (int t = k0 + 128; t < k1; t += 32) st(jr + t, _mm512_set1_epi16(-32768));
  {
    I was = zero, m0 = zero, m1 = zero;
    const I by = _mm512_mullo_epi16(io, d32(3)), one = _mm512_set1_epi64(1), low = _mm512_set1_epi64(0xffffffff);
    for (int u = 0;;) {
      auto word = [&](int w) { return _mm512_maskz_permutex2var_epi16(0x55555555, b0, add(by, d32(w)), b1); };
      const I a = word(0), d = sub(word(1), a),
              h = _mm512_min_epi32(_mm512_min_epi32(_mm512_srli_epi32(add(add(a, word(2)), d32(2)), 2), d32(K)),
                                   _mm512_srai_epi32(sub(d32(B.L), d), 2)),
              lo = _mm512_max_epi32(
                  _mm512_max_epi32(_mm512_srli_epi32(add(a, d32(1)), 2), _mm512_srai_epi32(sub(d32(3), d), 2)),
                  _mm512_alignr_epi32(h, was, 15)),
              hi = _mm512_max_epi32(h, lo), x = sub(_mm512_srai_epi32(add(_mm512_slli_epi32(lo, 2), d), 4), d32(t0)),
              y = _mm512_mask_min_epi32(x, _mm512_cmpgt_epi32_mask(h, lo),
                                        _mm512_srai_epi32(add(add(_mm512_slli_epi32(hi, 2), d), d32(15 - 16 * t0)), 4),
                                        d32(t1 - t0));
      auto bits = [&](I x, I y) {
        return _mm512_or_si512(_mm512_sub_epi64(_mm512_sllv_epi64(one, _mm512_and_si512(y, low)),
                                                _mm512_sllv_epi64(one, _mm512_and_si512(x, low))),
                               _mm512_sub_epi64(_mm512_sllv_epi64(one, _mm512_srli_epi64(y, 32)),
                                                _mm512_sllv_epi64(one, _mm512_srli_epi64(x, 32))));
      };
      m0 = _mm512_or_si512(m0, bits(x, y));
      if (t1 - t0 > 64)
        m1 =
            _mm512_or_si512(m1, bits(_mm512_max_epi32(sub(x, d32(64)), zero), _mm512_max_epi32(sub(y, d32(64)), zero)));
      st(k.lo, lo);
      st(k.hi, hi);
      st(k.d, d);
      st(k.p0, place(d));
      st(k.p3, place(add(d, d32(3))));
      was = hi;
      for (int q = 0, m = std::min(nb - u, 16); q < m; q++) {
        const I v = _mm512_broadcastw_epi16(_mm_loadu_si32(k.d + q));
        int t = k.lo[q];
        const int end = k.hi[q];
        const int32_t *p0 = bytes - 4 * tf + k.p0[q], *p3 = bytes - 4 * tf + k.p3[q];
        do st(jr + t, v), st(k.w[0] + t - k0, ld(p0 + t)), st(k.w[3] + t - k0, ld(p3 + t));
        while ((t += 16) < end);
        st(jr + end, _mm512_set1_epi16(-32768));
      }
      if ((u += 16) >= nb) break;
      blocks(u, b0, b1);
    }
    M[0] = _mm512_reduce_or_epi64(m0);
    M[1] = t1 - t0 > 64 ? _mm512_reduce_or_epi64(m1) : 0;
  }
  inf->core = nc;
  if (!nc) return 0;
  // Add the stretches of B whose middles lie near one of the eight places. If at most P.holes stretches between the
  // first and the last are unset, all of them are taken (whole = -1).
  for (int t = t0; t < t1; t += 16)
    M[(t - t0) >> 6] |= (uint64_t)mask_bits(near(ld(k.tm + t - tf), ld(k.tn + t - tf), tail(t1 - t), k.pt))
                        << ((t - t0) & 63);
  const int first = M[0] ? __builtin_ctzll(M[0]) : 64 + _tzcnt_u64(M[1]),
            end = M[1] ? 128 - _lzcnt_u64(M[1]) : 64 - _lzcnt_u64(M[0]);
  if (!(M[0] | M[1])) return 0;
  const long whole = -long(end - first - __builtin_popcountll(M[0]) - __builtin_popcountll(M[1]) <= P.holes);
  if (M[1]) M[1] |= _bzhi_u64(M[0] ? -1 : -M[1] | M[1], end - 64) & whole;
  M[0] |= _bzhi_u64(-M[0] | M[0], end) & whole;
  const int n0 = __builtin_popcountll(M[0]), nt = n0 + __builtin_popcountll(M[1]);
  unsigned __int128 U = ((unsigned __int128)M[1] << 64 | M[0]) >> first;
  // Stretches before a given one that are left out, plus t0 (bytes): r0, r1 indexed by the stretch's place in B counted
  // from t0; g0, g1 indexed by its place among the stretches taken.
  I r0, r1, g0, g1;
  {
    alignas(64) static const uint8_t b64[64] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
                                                32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
                                                48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63};
    const I b = ld(b64), at = _mm512_add_epi8(b, _mm512_set1_epi8(t0)), same = _mm512_set1_epi8(t0 + first);
    r0 = _mm512_sub_epi8(at, _mm512_maskz_expand_epi8(M[0], b));
    g0 = _mm512_maskz_compress_epi8(M[0], at);
    r1 = g1 = same;
    if (M[1]) {
      const I c = _mm512_add_epi8(at, _mm512_set1_epi8(64));
      r1 = _mm512_sub_epi8(c, _mm512_maskz_expand_epi8(M[1], _mm512_add_epi8(b, _mm512_set1_epi8(n0))));
      st(k.tl, g0);
      st(k.tl + n0, _mm512_maskz_compress_epi8(M[1], c));
      g0 = ld(k.tl);
      g1 = _mm512_mask_sub_epi8(same, ~whole, ld(k.tl + 64), _mm512_add_epi8(b, _mm512_set1_epi8(64)));
    }
    g0 = _mm512_mask_sub_epi8(same, ~whole, g0, b);
  }
  // Choose the rows. k.rv holds first residue of A | partner << 16 (negative: not a given row), k.cd the given cell as
  // column - 4 * row (30000: none). nr: rows kept, na: rows that take part, n: given rows, rf, rl: first and last kept
  // row with a given cell.
  int nr = 0, na = 0, n = 0, lost = 0, rf = MAXR, rl = 0;
  __mmask16 was = 0;
  I lo = d32(30000), hi = d32(-30000);  // least and greatest diagonal of the given cells
  {
    // Byte shuffle that gathers x, y, z of one residue into a 32-bit lane, ordered by residue within a row and by row.
    alignas(64) static const int32_t by[16] = {0x410901, 0x511911, 0x612921, 0x713931, 0x430b03, 0x531b13,
                                               0x632b23, 0x733b33, 0x450d05, 0x551d15, 0x652d25, 0x753d35,
                                               0x470f07, 0x571f17, 0x672f27, 0x773f37};
    const I ia = ld(by), ib = add(ia, d32(0x80000)), up = _mm512_slli_epi32(io, 16);
    const int last = (A.L - 1) & ~15;
    I aa = _mm512_mullo_epi16(_mm512_or_si512(up, io), _mm512_set1_epi16(4));
    aa = add(aa, d32(4 * k0 * 0x10001));
    for (int t = k0; t < k1; t += 16, aa = add(aa, d32(64 * 0x10001))) {
      // Turn 64 residues of A into the frame of B; after the transposition v[q] holds residue q of sixteen rows.
      I v[4];
      for (int q = 0; q < 4; q += 2) {
        const int i = std::min(4 * t + 16 * q, last), j = std::min(4 * t + 16 * q + 16, last);
        const I x0 = ld1(A.xy + i), z0 = ld1(A.zw + i), x1 = ld1(A.xy + j), z1 = ld1(A.zw + j),
                z = _mm512_packus_epi16(turn(2, x0, z0), turn(2, x1, z1));
        v[q] = _mm512_maskz_permutex2var_epi8(0x7777777777777777, _mm512_packus_epi16(turn(0, x0, z0), turn(1, x0, z0)),
                                              ia, z);
        v[q + 1] = _mm512_maskz_permutex2var_epi8(0x7777777777777777,
                                                  _mm512_packus_epi16(turn(0, x1, z1), turn(1, x1, z1)), ib, z);
      }
      const I a = _mm512_shuffle_i64x2(v[0], v[1], 0x44), b = _mm512_shuffle_i64x2(v[0], v[1], 0xee),
              c = _mm512_shuffle_i64x2(v[2], v[3], 0x44), d = _mm512_shuffle_i64x2(v[2], v[3], 0xee);
      v[0] = _mm512_shuffle_i64x2(a, c, 0x88);
      v[1] = _mm512_shuffle_i64x2(a, c, 0xdd);
      v[2] = _mm512_shuffle_i64x2(b, d, 0x88);
      v[3] = _mm512_shuffle_i64x2(b, d, 0xdd);
      const I p0 = ld(k.w[0] + t - k0), p3 = ld(k.w[3] + t - k0);
      for (int q = 0; q < 4; q++) st(k.w[q] + t - k0, v[q] = _mm512_max_epu8(v[q], d32(0x10101)));
      const I s1 = squares(v[1], zero), s = add(squares(v[2], s1), squares(v[3], squares(v[0], zero))),
              rv = add(aa, _mm512_maskz_permutexvar_epi16(0xaaaaaaaa, up, ld(jr + t))), j = _mm512_srli_epi32(rv, 16),
              at = sub(_mm512_srli_epi32(rv, 20), d32(t0));
      // k.w[4]: half the sum of squares of the row's bytes, capped at 0x7fff, the 16-bit word stored twice.
      st(k.w[4] + t - k0, _mm512_shuffle_epi8(_mm512_min_epu32(_mm512_srli_epi32(s, 1), d32(0x7fff)),
                                              four(0x01000100, 0x05040504, 0x09080908, 0x0d0c0d0c)));
      // fits: a given row on the diagonal of the row before, both end pairs within P.sure2 in sum. in: near a reference
      // place or given. keep: `in` rows except fitting ones whose predecessor is in; those go with the row before them.
      const __mmask16 given = _mm512_cmpge_epi32_mask(rv, zero), has = _mm512_cmplt_epu32_mask(at, d32(128)),
                      fits = _mm512_mask_cmplt_epi32_mask(
                          _mm512_mask_cmplt_epu32_mask(_mm512_cmpeq_epi16_mask(ld(jr + t), ld(jr + t - 1)),
                                                       sub(j, d32(16 * tf)), d32(16 * (t1 - tf) - 3)),
                          off(p3, v[3], off(p0, v[0], zero)), d32(P.sure2)),
                      in = _mm512_kand(_mm512_kor(near(v[1], _mm512_srli_epi32(s1, 1), tail(k1 - t), k.pt), given),
                                       // a row out of the range of bytes stays out
                                       _mm512_cmplt_epu32_mask(s, d32(0xfffe))),
                      keep = _mm512_kandn(_mm512_kand(fits, _mm512_kor(_kshiftli_mask16(in, 1), was)), in),
                      cell = _mm512_kand(has, keep);
      if (na + 32 > MAXR) return NO_ROOM("far.h");
      const I bk = _mm512_maskz_expand_epi32(in, ld(k.back + na));
      I cd = j;
      dpwssd(cd, _mm512_maskz_permutex2var_epi8(0x1111111111111111, r0, at, r1), d32(-16 & 0xffff));
      cd = add(cd, bk);
      lo = _mm512_mask_min_epi32(lo, cell, lo, cd);
      hi = _mm512_mask_max_epi32(hi, cell, hi, cd);
      st(k.bk + nr, _mm512_maskz_compress_epi32(keep, bk));
      st(k.rv + nr, _mm512_mask_compress_epi32(none, keep, rv));
      st(k.cd + nr, _mm512_mask_compress_epi32(d32(30000), keep, _mm512_mask_mov_epi32(d32(30000), has, cd)));
      const unsigned kept = mask_bits(keep), g = _pext_u32(mask_bits(has), kept);
      const int no = (int)(g - 1) >> 31 & 2 * MAXR;  // 2 * MAXR if no kept row here has a given cell, so rf, rl stay
      rf = std::min<int>(rf, nr + _tzcnt_u32(g) + no);
      rl = std::max<int>(rl, nr + 31 - _lzcnt_u32(g) - no);
      nr += __builtin_popcount(kept);
      na += __builtin_popcount(mask_bits(in));
      was = _kshiftri_mask16(in, 15);
      n += __builtin_popcount(mask_bits(given));
      lost -= __builtin_popcount(g);
    }
  }
  const int gone = na - nr;  // rows merged with the row before them
  // Sentinel entries behind the last kept row.
  k.rv[nr] = 0xffff0000 | 4 * k0;
  k.cd[nr] = 30000;
  k.bk[nr] = -4 * na;
  k.bk[nr + 1] = -4 * na - 4;
  // lost: given rows that are neither merged nor kept with a cell; if not zero, again() puts their pairs back at the
  // end.
  lost += n - gone;
  if (n < 3 || rf == MAXR) return inf->core = 0;
  // Range of diagonals of the given cells (dl .. dh), and widened by what lies free before the first and behind the
  // last given cell (el .. eh).
  const int dl = _mm512_reduce_min_epi32(lo), dh = _mm512_reduce_max_epi32(hi), df = k.cd[rf], dz = k.cd[rl],
            uf = rf ? df + 4 * rf - 4 : -1, uz = rl < nr - 1 ? 16 * nt - 8 - dz - 4 * (rl + gone) : -1,
            el = std::min({dl, uf < 0 ? dl : df - uf, uz < 0 ? dl : dz - 4 * (nr - 1 - rl)}),
            eh = std::max({dh, uf < 0 ? dh : df + 4 * rf, uz < 0 ? dh : dz + uz});
  const bool thin = dh - dl <= 56 && eh - el <= P.need;  // 64 diagonals hold the given cells and the free ends
  const int half = thin ? 32 : 64,
            base =
                thin ? (std::max(dh - 28, std::min((el + eh) >> 1, dl + 28)) & ~3) - 32 : ((dl + dh + 4) >> 3) * 4 - 64,
            // h: scores are halved on long walks so that values fit their bits
            o0 = std::max(0, 1 - (half >> 1) - base / 4), o1 = std::min(na, 4 * nt - base / 4), h = o1 - o0 > 125;
  if (o1 - o0 > WALK) return NO_ROOM("far.h");
  int q0 = std::min(o0, rf), q1 = std::max(o1 - gone, rl + 1);
  while (k.bk[q0] > -4 * o0) q0++;
  while (q1 > q0 && k.bk[q1 - 1] <= -4 * o1) q1--;
  // nw: rows walked; lb: bits left for the length of a block
  const int nw = q1 - q0, lb = 6 - (nw > 125) - (!thin && nw > 62);
  lost += dh - dl > 120;  // given cells may lie outside the band
  const int32_t* col = k.col[0] + 16 + 4 * (t0 - tf + first);
  // Copy the planes of the stretches taken side by side into k.col[1]: by u & 3 as they are (thin), or split by u & 7.
  // The last three columns before a stretch left out are barred with OUT, as a cell of four pairs would span the gap.
  if (!thin || !whole) {
    int32_t* y = k.col[1] + 16;
    if (thin)
      for (; U; U >>= 4, col += 16) {
        const uint32_t u = U;
        const __mmask8 in = _pdep_u32(u, 0x55) * 3;
        const __mmask16 bar = _pdep_u32(u & ~(u >> 1), 0x8888);
        for (int p = 0; p < 8; p++) {
          const I v = ld(col + p * LW);
          st(y + p * LW, _mm512_maskz_compress_epi64(in, p && p < 4 ? _mm512_mask_mov_epi32(v, bar, d32(OUT)) : v));
        }
        y += 4 * __builtin_popcount(u & 15);
      }
    else
      for (const I ev = add(io, io), od = add(ev, d32(1)); U; U >>= 8, col += 32) {
        const uint32_t u = U;
        const __mmask8 in = u;
        const __mmask16 bar = _pdep_u32(u & ~(u >> 1), 0xaaaa);
        for (int p = 0; p < 8; p++) {
          const I a = ld1(col + p * LW), b = ld1(col + p * LW + 16), v = _mm512_permutex2var_epi32(a, od, b);
          int32_t* o = y + (p + (p & 4)) * LD;
          st(o, _mm512_maskz_compress_epi64(in, _mm512_permutex2var_epi32(a, ev, b)));
          st(o + 4 * LD, _mm512_maskz_compress_epi64(in, p && p < 4 ? _mm512_mask_mov_epi32(v, bar, d32(OUT)) : v));
        }
        y += 2 * __builtin_popcount(u & 255);
      }
    for (int p = 0; p < 8; p++) st(y + p * LD, d32(OUT));
    col = k.col[1] + 16;
  }
  uint32_t g =
      thin ? walk4(k, P, q0, q1, col, h, lb, 4 * k0, base, ah) : walk(k, P, q0, q1, col, h, lb, 4 * k0, base, ah);
  inf->score = (g >> SH << h) / (float)SCALE;  // value bits of the best cell, in score units
  // Trace back from the best cell, block by block: k.on[row] = diagonal of the row within the band, 255 = no cell.
  const uint32_t all = (1 << (SH - lb)) - 1;
  for (int t = 0; t <= nw; t += 64) st(k.on + t, none);
  if (!(g = g >> lb & all)) return 0;
  do {
    const uint32_t e = ((const uint32_t*)k.H)[g], len = _bzhi_u32(e, lb);
    _mm512_mask_storeu_epi8(k.on + (g >> (7 - thin)) - thin - len, _bzhi_u64(-1, len),
                            // diagonal from the lane and vector bits of the cell number
                            _mm512_set1_epi8((half >> 3) * (g & 15) + (g >> 4 & 7 >> thin)));
    g = e >> lb & all;
  } while (g);
  // Rows to blocks, as a | b << 16. Rows that continue by (4, 4) are joined, an overlap in B between two rows is split
  // between them, and a sentinel row far out closes the last block. If given pairs were lost, the blocks go to k.o and
  // again() merges the given ones back.
  Blk* o_ = lost ? k.o : out;
  int no = -1;
  {
    // Word shuffle that interleaves the length of the previous block with a and b of the next one.
    alignas(64) static const int16_t pa[2][32] = {{32, 0,  1,  34, 2,  3,  36, 4,  5,  38, 6,  7,  40, 8,  9,  42,
                                                   10, 11, 44, 12, 13, 46, 14, 15, 48, 16, 17, 50, 18, 19, 52, 20},
                                                  {21, 54, 22, 23, 56, 24, 25, 58, 26, 27, 60, 28, 29, 62, 30, 31}};
    I before = d32(-(1 << 28)), first = before;
    for (int t = 0; t <= nw; t += 16) {
      const I on = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(k.on + t))), d = add(on, d32(base)),
              bk = ld(k.bk + q0 + t), u = sub(d, bk), x = sub(add(bk, d32(-4)), ld(k.bk + q0 + t + 1)),
              aj = ld(k.rv + q0 + t),
              b = add(_mm512_slli_epi32(
                          _mm512_maskz_permutex2var_epi8(0x1111111111111111, g0, _mm512_srli_epi32(u, 4), g1), 20),
                      _mm512_slli_epi32(u, 16));
      const __mmask16 last = nw - t < 16 ? 1 << (nw - t) : 0, was = _mm512_cmpneq_epi32_mask(on, d32(255)),
                      in = was | last;
      const I ab = _mm512_mask_mov_epi32(_mm512_mask_mov_epi16(aj, 0xaaaaaaaa, b), last, d32(0x7fff7fff)),
              c = _mm512_maskz_compress_epi32(in, ab),
              z = _mm512_maskz_compress_epi32(
                  in, _mm512_mask_add_epi32(ab, _mm512_mask_cmpeq_epi32_mask(was, d, ld(k.cd + q0 + t)), ab,
                                            _mm512_or_si512(x, _mm512_slli_epi32(x, 16)))),
              p = _mm512_alignr_epi32(z, before, 15), s = _mm512_sub_epi32(c, p),
              cut = _mm512_srli_epi32(_mm512_subs_epu16(d32(0x40000), s), 16), half = _mm512_srli_epi32(cut, 1),
              e = _mm512_sub_epi32(cut, half);
      const int nv = __builtin_popcount(mask_bits(in));
      const __mmask16 up = _mm512_mask_cmpneq_epi32_mask(_bzhi_u32(0xffff, nv), s, d32(0x40004));
      before = _mm512_permutex2var_epi32(before, d32(15 + nv), z);
      const I st_ = _mm512_maskz_compress_epi32(up, _mm512_add_epi32(c, _mm512_or_si512(e, _mm512_slli_epi32(e, 16)))),
              en = _mm512_maskz_compress_epi32(up, _mm512_sub_epi32(_mm512_add_epi32(p, d32(4)), half)),
              len = _mm512_sub_epi16(en, _mm512_alignr_epi32(st_, first, 15));
      const int ns = __builtin_popcount(mask_bits(up));
      first = _mm512_permutex2var_epi32(first, d32(15 + ns), st_);
      int16_t* w = (int16_t*)(o_ + no) + 2;
      const uint64_t m = _bzhi_u64(no < 0 ? -2 : -1, 3 * ns - (last ? 2 : 0));
      _mm512_mask_storeu_epi16(w, m, _mm512_permutex2var_epi16(st_, ld(pa[0]), len));
      if (m >> 32) _mm512_mask_storeu_epi16(w + 32, m >> 32, _mm512_permutex2var_epi16(st_, ld(pa[1]), len));
      no += ns;
    }
  }
  return lost ? again(P, A, B, blk, nb, o_, no, out) : no;
}
#if SS_NARROW
#include "far2.h"
#endif
}

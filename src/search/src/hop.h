// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// hop.h: finds new blocks for a line under its rigid superposition. The space between and beside its blocks is scanned
// for fours (four consecutive pairs of one diagonal) that lie near; the best runs are taken first, each cuts back the
// others.
// Superposition and a score on distances: Gerstein & Levitt 1998 (Protein Sci 7:445).
// Coordinates are signed bytes in the frame of B. A four is its middle and the step between its first two and its last
// two residues. A tile is 4 fours of A (rows) by 16 of B (columns); tiles whose sixteens of residues lie apart are
// skipped. A cell holds the threshold less half the sum of squares. Lines go in lots (batches), in parts of few blocks.

#pragma once
#include "common.h"
#include "sup.h"
#include "cpl.h"
#include "v3.h"

namespace hop {
typedef __m512i I;

// Sizes of the buffers; a lot is the batch of parts that is processed together.
enum {
  MAXL = 4064,  // most residues of a chain
  CELLS = 4096,  // cells of a lot
  PART = 15,  // most blocks of a part
  WIDE = 240,  // widest reach in residues: fifteen tiles a side
  LOT = 32,  // parts at which a lot is processed
  ITEMS = 64,  // most parts of a lot
  SETS = 160,  // groups of sixteen rows of tiles in a lot
  COLS = 6144,  // columns (fours of B) of a lot
  ROWS = 1024,  // middles of sixteens of A in a lot
  LIFT = 128,  // offset of the cell scores; no threshold exceeds it
  MINB = cpl::MINB  // shortest block, as in cpl.h
};

constexpr float BY = 1.25f;  // bytes per Angstrom: a byte spans 100 A round the centre

static inline I d32(int x) { return _mm512_set1_epi32(x); }

static inline I w16(int x) { return _mm512_set1_epi16(x); }

// The constant X in all 32-bit lanes, broadcast from memory so that the compiler does not pass it through a general
// register.
template <uint32_t X> static inline I c32() {
#if SS_NATIVE
  static const uint32_t x = X;
  I r;
  __asm__("vpbroadcastd %1, %0" : "=v"(r) : "m"(x));
  return r;
#else
  return d32(X);
#endif
}

// The low 16 bits of X in all 16-bit lanes.
template <uint32_t X> static inline I c16() { return c32<(X & 0xffff) * 0x10001>(); }

// The mask constant X, loaded from memory likewise.
template <uint64_t X> static inline __mmask64 km() {
#if SS_NATIVE
  static const uint64_t x = X;
  __mmask64 r;
  __asm__("kmovq %1, %0" : "=k"(r) : "m"(x));
  return r;
#else
  return X;
#endif
}

static inline I ld(const void* p) { return _mm512_loadu_si512(p); }

static inline void st(void* p, I x) { _mm512_storeu_si512(p, x); }

static inline I four(int a, int b, int c, int d) { return _mm512_setr4_epi32(a, b, c, d); }

static inline I add(I a, I b) { return _mm512_add_epi32(a, b); }

static inline I sub(I a, I b) { return _mm512_sub_epi32(a, b); }

static inline I add16(I a, I b) { return _mm512_add_epi16(a, b); }

static inline I sub16(I a, I b) { return _mm512_sub_epi16(a, b); }

static inline I both(I a, I b) { return _mm512_and_si512(a, b); }

// The thresholds and limits of a scan, in byte units; prep() derives them from distances in Angstrom.
struct Par {
  int reach, bar, apart;

  // near, far: distances in Angstrom for the threshold of a cell (bar) and for sixteens that lie apart (apart); r:
  // residues scanned beyond the ends of the line, at most WIDE. q(d) is half the squared distance in byte units.
  void prep(float near, float far, int r) {
    auto q = [](float d) { return (int)lrintf(d * d * BY * BY / 2); };
    const int b = std::min(q(near), +LIFT) / 2;
    reach = std::min<int>(r, WIDE);
    bar = LIFT - 2 * b;
    apart = -(q(far) & ~1);
  }
};

// Constant tables: lane and byte indices for the permutes of this file, and fixed-point factors from cpl::Pts
// coordinates to bytes. Byte k of a tile register is the cell in row (k >> 2) & 3, column (k >> 4) * 4 + (k & 3).
static const struct alignas(64) Tabs {
  uint64_t in[128];  // in[8 c + 4 + r]: cells of a tile with row <= r, column <= c
  // take[0], take[1]: word indices of (a, b) and n in packed Blk
  uint16_t lane[32], even[32], odd[32], back[32], take[2][32], give[3][32];
  uint8_t at[64], pick[64], all[64];  // at[k]: 4 * row | column << 4 of cell k
  int32_t io[16], turn[16];
  int scale, shift;  // scale: mulhrs factor, sum of four to mean in bytes

  Tabs() : in() {
    const float u = BY / sqrtf(cpl::UNIT2);  // bytes per coordinate unit of cpl::Pts
    const int t = lrintf(u * 16384);
    scale = lrintf(u * 8192);
    shift = lrintf(BY * 256) | 4 * t << 16;
    for (int k = 0; k < 64; k++) {
      const int r = k >> 2 & 3, c = (k >> 4) * 4 + (k & 3);
      at[k] = 4 * r | c << 4;
      pick[k] = (k >> 4) * 16 + (k >> 2 & 3) * 2 + 1 + (k & 1) * 8 + (k & 2) * 32;
      all[k] = k;
      for (int j = 0; j < 64; j++)
        in[(k >> 2) * 8 + 4 + (k & 3)] |= uint64_t((j >> 2 & 3) <= (k & 3) && (j >> 4) * 4 + (j & 3) <= k >> 2) << j;
    }
    for (int k = 0; k < 32; k++) {
      lane[k] = k;
      even[k] = 2 * k;
      odd[k] = 2 * k + 1;
      back[k] = k - 1;
      take[0][k] = 3 * (k >> 1) + (k & 1);
      take[1][k] = 3 * (k >> 1) + 2;
      io[k & 15] = k & 15;
      turn[k & 15] = t * ((k & 12) == 8 ? 0x20002 : 0x10001);
      for (int h = 0; h < 3; h++) {
        const int i = 32 * h + k;
        give[h][k] = i / 3 + 32 * (i % 3 == 1);
      }
    }
  }
} TB;

// One line to work on: the points and lengths of its two chains, its blocks and its superposition.
struct Job {
  const cpl::Pts &A, &B;
  int LA, LB;
  const Blk* blk;
  int nb;
  const sup::Kept* pose;  // rigid superposition of A on B
};

// A part of a line: a few consecutive blocks and the space round them. s holds the pieces of the part as from, to,
// diagonal, middle. The members of the inner struct are set by lay() and share their memory with g, which holds the
// runs of the part.
struct alignas(64) Item {
  I s[4];

  union {
    struct {
      // 65536 * byte p (p = 0, 1, 2) = turn[16 + 2 p] + turn[2 p] . (x, y) + turn[6 + 2 p] . z of the sum of four
      // residues; each entry is followed by the same for the step.
      int32_t turn[24];
      const int32_t *xy, *zw;  // coordinates of A
      const Blk* blk;  // first block of the part
      int first, last;  // corners of its space: place in A | place in B << 16
      int mids, id;  // mids: offsets of the sixteens in am (low), cm (high)
    };

    I g[7];
  };

  int line, ns, more, from, end, tiles;  // ns: pieces; more: nonzero if the line has other parts
  __mmask32 left;
};

// Scratch for a lot. job: rows of tiles; bm, bd, bn: middles, steps and minus half their squares of the fours of B; cm,
// cn: the same of the sixteens of B; am, an: of the sixteens of A; then the tiles with their fours of A; cell: score,
// place and tile of each cell. An empty tile may read up to a chain's length before bm.
struct alignas(64) Work {
  int32_t job[SETS][3][16], bm[COLS + 48], bd[COLS + 48], bn[COLS + 48], cm[COLS / 16 + 48], cn[COLS / 16 + 48],
      am[ROWS + 32], an[ROWS + 32], row[(32 << SS_NARROW) * 16], tile[SETS * 256 + 32];
  uint16_t rows[SETS * 16 + 32];
  int16_t by[4][64], of[SETS * 256 + 32];
  uint8_t pos[128], jobs[SETS + 60], cell[3][CELLS + 4416];
  Item item[ITEMS + 1];
  const int32_t* key = nullptr;  // B.xy of the chain whose columns are laid, or null
  int lo, hi, off, top = 0;  // sixteens laid [lo, hi); offset of column 0; first free column
#if SS_NARROW
  int32_t be[COLS + 48], az[ROWS + 32];  // used by hop2.h
#endif
};
#if SS_NARROW
#include "hop2.h"
#else
// s plus, in each 32-bit lane, the sum of the squares of the four signed bytes of x.
static inline I square(I x, I s) {
  x = _mm512_abs_epi8(x);
  dpbusd(s, x, x);
  return s;
}

// Words (x, y) and (z, w) times by / 32768, rounded and saturated, packed as bytes x, y, z, 0 in each 32-bit lane;
// never -128.
static inline I bytes(I xy, I zw, I by) {
  return _mm512_max_epi8(
      _mm512_shuffle_epi8(_mm512_packs_epi16(_mm512_mulhrs_epi16(xy, by), _mm512_mulhrs_epi16(zw, by)),
                          four(0x80080100, 0x800a0302, 0x800c0504, 0x800e0706)),
      _mm512_set1_epi8(-127));
}

// Lays the fours of B from 16 lo to 16 hi into bm, bd, bn, relative to the point (cx, cz), and for a new chain the
// middles of its sixteens into cm, cn. The constant fourth bytes of bm and bd serve to take half the squares of A off.
static __attribute__((noinline)) void columns(Work& w, const cpl::Pts& B, int LB, int lo, int hi, int cx, int cz) {
  const I x4 = _mm512_slli_epi16(d32(cx), 2), z4 = _mm512_slli_epi16(d32(cz), 2), s1 = w16(TB.scale),
          s2 = w16(2 * TB.scale), top = d32(0x808080), zero = _mm512_setzero_si512();
  // A chain other than the one laid gets new columns from w.top on. big (B.sh > 5): only the sixteens asked for are
  // laid, and the next call lays them anew.
  if (const bool big = B.sh > 5; w.key != B.xy) {
    const int n = cpl::mids(LB), from = big ? lo : 0, to = big ? hi + 1 : n;
    const int32_t* m = B.mids();
    w.key = big ? nullptr : B.xy;
    w.lo = w.hi = lo;
    w.off = w.top - 16 * from;
    w.top += 16 * (to - from + 1);
    for (int q = from; q < to; q += 16) {
      const I y = bytes(sub16(ld(m + q), x4), sub16(ld(m + n + q), z4), s1);
      st(w.cm + (w.off >> 4) + q, _mm512_xor_si512(y, top));
      st(w.cn + (w.off >> 4) + q, _mm512_srai_epi32(sub(zero, square(y, zero)), 1));
    }
  }
  auto fill = [&](int from, int to) {
    for (int j = 16 * from, k = j + w.off; j < 16 * to; j += 16, k += 16) {
      const I p = add16(ld(B.xy + j), ld(B.xy + j + 1)), q = add16(ld(B.xy + j + 2), ld(B.xy + j + 3)),
              r = add16(ld(B.zw + j), ld(B.zw + j + 1)), s = add16(ld(B.zw + j + 2), ld(B.zw + j + 3)),
              m = bytes(sub16(add16(p, q), x4), sub16(add16(r, s), z4), s1), d = bytes(sub16(p, q), sub16(r, s), s2),
              n = square(d, square(m, zero)), up = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(d32(-LIFT), top, m), top, d);
      st(w.bm + k, _mm512_or_si512(m, d32(0x80000000)));
      st(w.bd + k, _mm512_or_si512(d, d32(0xff000000)));
      // bn = LIFT - n / 2 - 128 * (sum of the bytes of m and d), n their sum of squares; a four with n >= 126 * 126 is
      // out of the range of bytes and gets -2^20.
      st(w.bn + k, _mm512_mask_sub_epi32(d32(-(1 << 20)), _mm512_cmplt_epi32_mask(n, d32(126 * 126)),
                                         _mm512_srai_epi32(sub(zero, n), 1), up));
    }
  };
  // Only the sixteens that are not laid yet are filled.
  if (lo < w.lo) fill(lo, w.lo), w.lo = lo;
  if (hi > w.hi) fill(w.hi, hi), w.hi = hi;
}

// Sums of four residues (xy, zw) under the transform of Item::turn, where by(k) gives turn[k] in all lanes: bytes x, y,
// z, 0 in each 32-bit lane, never -128.
template <class F> static inline __attribute__((always_inline)) I turned(I xy, I zw, F by) {
  auto one = [&](int p) {
    return _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(by(16 + 2 * p), xy, by(2 * p)), zw, by(6 + 2 * p));
  };
  const I z = one(2);
  return _mm512_max_epi8(_mm512_maskz_permutex2var_epi8(km<0x7777777777777777>(), _mm512_packs_epi16(one(0), one(1)),
                                                        ld(TB.pick), _mm512_packs_epi16(z, z)),
                         c32<0x81818181>());
}
#endif
// Fill state of a lot. ni: parts laid in Work::item; na: entries of Work::am and Work::an in use.
struct Lot {
  int ni, na;
};

// Enters a line into the lot: lays the columns of B that it needs, turns its superposition into fixed-point words, lays
// the middles of the sixteens of A in the frame of B and cuts the line into parts (Item). False: no room (ITEMS parts).
static inline __attribute__((always_inline)) bool lay(Work& w, const Par& P, const Job& J, int line, Lot& lot) {
  const cpl::Pts &A = J.A, &B = J.B;
  const Blk* const blk = J.blk;
  const int nb = J.nb, LA = J.LA, LB = J.LB;
  const int32_t *const axy = A.xy, *const azw = A.zw, *const bxy = B.xy, *const bzw = B.zw;
  const Blk &bf = blk[0], &bl = blk[nb - 1], &bm = blk[nb >> 1];
  // mi, mj: the middle of the middle block; [A0, A1) and [B0, B1): the line widened by P.reach residues on both sides.
  const int mi = bm.a + (bm.n >> 1), mj = bm.b + (bm.n >> 1), A0 = std::max(0, bf.a - P.reach),
            B0 = std::max(0, bf.b - P.reach), A1 = std::min(LA, bl.a + bl.n + P.reach),
            B1 = std::min(LB, bl.b + bl.n + P.reach), q0 = A0 >> 4;
  const bool big = B.sh > 5;
  const I zero = _mm512_setzero_si512();
  // The columns of B are laid unless they are there already; chains of up to 320 residues are laid whole.
  if (const bool all = LB <= 320; w.key != bxy || B0 >> 4 < w.lo || (B1 + 12) >> 4 > w.hi)
    columns(w, B, LB, all ? 0 : B0 >> 4, ((all ? LB : B1) + 12) >> 4, big ? bxy[mj] : 0, big ? bzw[mj] : 0);
  I turn, shift, by[9];  // by[k] = turn[2 k], k < 6; by[6 + p] = turn[16 + 2 p], all lanes
  // The superposition as fixed-point words (layout: Item::turn): six terms of the rotation come from the pose, three
  // from their cross product; the shift takes in residue mi of A and mj of B. For a big B the columns are already
  // centred on residue mj.
  {
    I v = _mm512_mask_set1_epi32(
        _mm512_mask_set1_epi32(_mm512_mask_set1_epi16(_mm512_zextsi128_si512(_mm_loadu_si128((const __m128i*)J.pose)),
                                                      km<0x100>(), J.pose->r[5]),
                               km<0x20>(), bxy[mj]),
        km<0x40>(), bzw[mj]);
    if (__builtin_expect(big, 0)) v = _mm512_maskz_mov_epi32(0x1f, v);
    const I q = _mm512_permutexvar_epi16(four(0x70008, 0x80006, 0x60007, 0), v),
            c = _mm512_mask_madd_epi16(v, km<0xf00>(), _mm512_permutexvar_epi16(four(0x50004, 0x30005, 0x40003, 0), v),
                                       _mm512_mask_sub_epi16(q, km<0xaaaaaaaa>(), zero, q)),
            x = _mm512_maskz_permutexvar_epi16(km<0x555fff>(),
                                               _mm512_setr_epi32(0x40003, 0x40003, 0x70006, 0x70006, 0x130011, 0x130011,
                                                                 5, 5, 8, 8, 0x15, 0x15, 0, 0, 0, 0),
                                               _mm512_mulhrs_epi16(c, ld(TB.turn)));
    I s = _mm512_maskz_madd_epi16(
        km<0x3f>(),
        _mm512_permutexvar_epi16(_mm512_setr_epi32(0xa0000, 0, 0xb0001, 0, 0xc0002, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                                 v),
        d32(TB.shift));
    dpwssd(s, _mm512_mullo_epi16(_mm512_mask_set1_epi32(d32(axy[mi]), km<0xfc0>(), azw[mi]), c16<-4u>()), x);
    turn = _mm512_mask_add_epi16(x, km<0xcccccc>(), x, x);
    shift = add(c32<1 << 15>(), _mm512_maskz_add_epi32(km<0x15>(), s, _mm512_alignr_epi32(s, s, 6)));
    const I lo = _mm512_shuffle_i32x4(x, x, 0), mid = _mm512_shuffle_i32x4(x, x, 0x55),
            hi = _mm512_shuffle_i32x4(x, x, 0xaa), s0 = _mm512_shuffle_i32x4(shift, shift, 0),
            s1 = _mm512_shuffle_i32x4(shift, shift, 0x55);
    auto two = [](I a, I& p, I& q) {
      p = _mm512_shuffle_epi32(a, _MM_PERM_AAAA);
      q = _mm512_shuffle_epi32(a, _MM_PERM_CCCC);
    };
    two(lo, by[0], by[1]);
    two(mid, by[2], by[3]);
    two(hi, by[4], by[5]);
    two(s0, by[6], by[7]);
    by[8] = _mm512_shuffle_epi32(s1, _MM_PERM_AAAA);
  }
  const int mids = ((lot.na - q0) & 0xffff) | w.off >> 4 << 16;
  // The middles of the sixteens of A in the frame of B: am holds the bytes, an = P.apart + 128 * (sum of the bytes) +
  // half the sum of their squares.
  {
    const int32_t* m = A.mids();
    const int n = cpl::mids(LA);
    int q = q0;
#if SS_NARROW
    do y::middles(w, P, lot.na, m + q, m + n + q, by), lot.na += 16;
    while ((q += 16) <= (A1 + 4) >> 4);
  }
#else
    do {
      const I x = turned(ld(m + q), ld(m + n + q), [&](int k) { return by[k / 2 - (k > 15) * 2]; });
      I s = d32(P.apart);
      dpbusd(s, c32<0x808080>(), x);
      st(w.am + lot.na, x);
      st(w.an + lot.na, _mm512_srai_epi32(square(x, add(s, s)), 1));
      lot.na += 16;
    } while ((q += 16) <= (A1 + 4) >> 4);
  }
#endif
  // The line is cut into parts; first and last are the corners of the space that a part may scan.
  for (int u = 0, first = A0 | B0 << 16; u < nb;) {
    if (lot.ni == ITEMS) return false;
    Item* const it = w.item + lot.ni;
    const int was = u;
    st(it->turn, turn);
    _mm256_store_si256((__m256i*)(it->turn + 16), _mm512_castsi512_si256(shift));
    it->blk = blk + u, u += it->ns = std::min<int>(nb - u, PART);
    it->xy = axy;
    it->zw = azw;
    it->line = line;
    it->more = was | (nb - u);  // nonzero: the line has blocks before or behind this part
    it->mids = mids;
    it->id = (w.off * 4 + lot.ni) & 0xffff;
    it->first = first;
    it->last = first = u < nb ? blk[u].a | blk[u].b << 16 : A1 | B1 << 16;
    it->end = it->tiles = 0;
    lot.ni++;
  }
  return true;
}

// Prepares one part of a line. Finds its pieces (gapless segments: start sa, sb and end se, sf in A and B) and leaves
// them in it.s; then lists in w.job, from index sets on, the rows of tiles that cover its rooms, the free regions lo to
// hi between and beside the pieces. Returns false where a fixed capacity does not suffice.
static inline __attribute__((always_inline)) bool rooms(Work& w, Item& it, int& sets) {
  I sa, sb, se, sf, lo, hi;
  int ns, nk;
  {
    // The pieces are the blocks of the part (it.blk, three 16-bit words each).
    nk = ns = it.ns;
    const uint64_t in = _bzhi_u64(-1, 3 * ns);
    const I x = _mm512_maskz_loadu_epi16(in, it.blk),
            y = _mm512_maskz_loadu_epi16(in >> 32, (const uint16_t*)(it.blk) + (in >> 32 ? 32 : 0));
    hi = _mm512_permutex2var_epi16(x, ld(TB.take[0]), y);
    lo = add16(hi, _mm512_permutex2var_epi16(x, ld(TB.take[1]), y));
    sa = _mm512_permutexvar_epi16(ld(TB.even), hi);
    sb = _mm512_permutexvar_epi16(ld(TB.odd), hi);
    se = _mm512_permutexvar_epi16(ld(TB.even), lo);
    sf = _mm512_permutexvar_epi16(ld(TB.odd), lo);
  }
  // Room k reaches from the end of bounding piece k - 1 (it.first before the first) to the start of piece k (it.last
  // behind the last).
  lo = _mm512_alignr_epi32(lo, d32(it.first), 15);
  hi = _mm512_mask_set1_epi32(hi, 1 << nk, it.last);
  // it.s: start in A, end in A, diagonal (b - a), and the sum of both ends in both chains plus 1, which orders pieces
  // and runs along the line.
  it.s[0] = sa;
  it.s[1] = se;
  it.s[2] = sub16(sb, sa);
  it.s[3] = add16(add16(add16(sa, se), add16(sb, sf)), c16<1>());
  // Extent of each room, in A rounded down to a multiple of 4 (fours of A are taken at every fourth residue); the room
  // before the first piece is measured back from that piece. in: rooms of at least MINB in both chains; one: those that
  // a single tile covers.
  const I all = sub16(hi, lo), room = both(_mm512_min_epu16(all, c32<WIDE | (WIDE + 3) << 16>()), c32<~3u>()),
          size = sub16(room, c16<MINB>()), from = _mm512_mask_sub_epi16(lo, km<1>(), hi, room);
  const __mmask16 in = _mm512_mask_testn_epi32_mask(_bzhi_u32(-1, nk ? nk + 1 : 0), size, c16<0x8000>()),
                  one = _mm512_mask_testn_epi32_mask(in, size, c16<0xfff0>()), many = in ^ one;
  // A room that exceeds WIDE in either chain is not handled.
  if (__builtin_expect(mask_bits(_mm512_mask_cmpneq_epi32_mask(in, both(all, c32<~3u>()), room)), 0)) return false;
  I f = _mm512_maskz_compress_epi32(many, from), z = _mm512_maskz_compress_epi32(many, size);
  uint64_t on = mask_bits(one);
  // Bit set of rows of tiles: the low 16 bits are the rooms of one tile, each further 16 bits the rows of one larger
  // room, three such rooms per turn of the loop.
  for (int k = __builtin_popcount(mask_bits(many));; on = 0) {
    on |= _bzhi_u64(_mm_cvtsi128_si64(_mm256_castsi256_si128(_mm512_cvtepi32_epi16(
                        sub(_mm512_sllv_epi32(c32<2>(), both(_mm512_srli_epi32(z, 4), c32<15>())), c32<1>())))),
                    16 * std::min(k, 3))
          << 16;
    st(w.pos, _mm512_maskz_compress_epi8(_cvtu64_mask64(on), ld(TB.all)));
    const int n = __builtin_popcountll(on);
    int t = 0;
    // A set w.job[sets] holds up to sixteen rows of tiles: [0] first row and column with the count of rows in use (top
    // bit: last of the set); [1] columns left and the id of the part; [2] indices of the coarse middles of A and B (0,
    // which always passes, for rooms of one tile).
    do {
      const I at = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(w.pos + t)));
      const __mmask16 wide = _mm512_test_epi32_mask(at, c32<0x30>());
      const int m = std::min(n - t, 16);
      const I r = _mm512_mask_add_epi32(at, wide, _mm512_srli_epi32(at, 4), c32<15>()),
              g = _mm512_maskz_and_epi32(wide, at, c32<15>()), g16 = _mm512_slli_epi32(g, 4),
              x = _mm512_permutex2var_epi32(from, r, f), y = _mm512_permutex2var_epi32(size, r, z),
              mid = _mm512_maskz_mov_epi32(
                  wide, add16(add16(_mm512_srli_epi16(add16(x, c32<8 | 9 << 16>()), 4), g), d32(it.mids)));
      const I tile = add(add(x, g16), add(_mm512_slli_epi32(_mm512_min_epi16(sub16(y, g16), c32<12>()), 10),
                                          _mm512_mask_blend_epi32(wide, c32<0x4000>(), c32<0xc000>())));
      st(w.job[sets][0], _mm512_mask_or_epi32(tile, 1 << m >> 1, tile, c32<1u << 31>()));
      st(w.job[sets][1], _mm512_mask_set1_epi16(y, km<0x55555555>(), it.id));
      st(w.job[sets][2], mid);
      w.jobs[sets++] = m;
    } while (__builtin_expect((t += 16) < n, 0));
    if (__builtin_expect((k -= 3) <= 0, 1)) return true;
    f = _mm512_alignr_epi32(f, f, 3);
    z = _mm512_alignr_epi32(z, z, 3);
  }
}

// Works through a batch (lot) of ni parts in w.item: lists their tiles, scores the cells, joins cells into runs on a
// diagonal, takes the best runs first while each trims the others, and reports the new blocks by done(line, blocks,
// count). room is the output pointer and is advanced. Returns the bit set of lines that exceeded a capacity and stay as
// they were; over is set if candidate cells or runs were dropped.
template <class Done>
static __attribute__((noinline)) uint64_t take(Work& w, const Par& P, int ni, Blk*& room, Done done, bool& over) {
  const I zero = _mm512_setzero_si512(), lane = ld(TB.lane), back = ld(TB.back);
  int sets = 0, nj = 0, nt = 0, nh = 0;
  uint64_t gone = 0, todo = 0, on = 0;
  bool cut = false;
  // Rooms of every part; a part that fails marks its whole line in gone.
  for (int k = 0; k < ni; k++) {
    Item& it = w.item[k];
    const int was = sets;
    if (__builtin_expect(sets > SETS - 21 || !rooms(w, it, sets), 0)) sets = was, gone |= 1ull << it.line;
  }
  // w.rows: the offset of every row of tiles within w.job, in 32-bit words (48 per set).
  {
    __m256i at = _mm512_castsi512_si256(lane);
    for (int k = 0; k < sets; k++, at = _mm256_add_epi16(at, _mm256_set1_epi16(48)))
      _mm256_storeu_si256((__m256i*)(w.rows + nj), at), nj += w.jobs[k];
  }
#if SS_NARROW
  nt = y::tiles(w, nj);
  y::cells(w, P, ni, nt, gone);
#else
  // Expands each row of tiles into tiles of 16 columns along B. A tile stays if columns are left and the coarse test on
  // the middles of its sixteen residues passes. Compressed stores, whose address depends on a count, are delayed by one
  // turn: later loads would otherwise wait for their addresses.
  {
    const I up = _mm512_slli_epi32(ld(TB.io), 20);
    I late[2] = {zero, zero};
    __mmask16 on[2] = {};
    // The spare set SETS - 1 has no columns left and pads the list, for the delayed stores and the step of two.
    const int32_t* was[2] = {w.job[SETS - 1][0], w.job[SETS - 1][0]};
    w.job[SETS - 1][0][0] = w.job[SETS - 1][2][0] = 0;
    w.job[SETS - 1][1][0] = -1;
    st(w.rows + nj, c16<(SETS - 1) * 48>());
    for (int k = 0; k < nj + 2; k += 2) {
      I now[2];
      __mmask16 in[2];
      const int32_t* job[2];
      for (int h = 0; h < 2; h++) {
        job[h] = w.job[0][0] + w.rows[k + h];
        const uint16_t* m = (const uint16_t*)(job[h] + 32);
        const I left = sub(d32(job[h][16]), up);
        in[h] = _mm512_mask_cmpgt_epi32_mask(_mm512_cmpge_epi32_mask(left, zero),
                                             _mm512_dpbusd_epi32(ld(w.cn + m[1]), ld(w.cm + m[1]), d32(w.am[m[0]])),
                                             d32(w.an[m[0]]));
        now[h] =
            _mm512_ternarylogic_epi32(c32<0xf0000000>(), _mm512_slli_epi32(_mm512_min_epi32(left, c32<0xfffff>()), 12),
                                      add(up, d32(job[h][0])), 0xca);
      }
      for (int h = 0; h < 2; h++) {
        const uint32_t last = (uint32_t)*was[h] >> 31;
        st(w.tile + nt, _mm512_maskz_compress_epi32(on[h], late[h]));
        _mm256_storeu_si256((__m256i*)(w.of + nt), _mm256_set1_epi16(*(const int16_t*)(was[h] + 16)));
        // The count of tiles is made even at the end of each set, as tiles are scored two at a time for one part.
        nt = (nt + __builtin_popcount(mask_bits(on[h])) + last) & ~last;
        late[h] = now[h];
        on[h] = in[h];
        was[h] = job[h];
      }
    }
  }
  // Scores the tiles, up to 64 per turn. Cells above zero go to w.cell: [0] score, [1] place within the tile, [2] low
  // byte of the tile number. Stores are again one turn late, hence at starts two below zero and was at a spare item.
  {
    I late[2] = {zero, zero}, at = c32<0xfefefefe>();
    __mmask64 on[2] = {};
    Item* was = w.item + ITEMS;
    const I one = c32<0x01010101>();
    // Stores the cells of the two tiles before, and notes in their part where its cells and its tiles end.
    auto keep = [&](int t) __attribute__((always_inline)) {
      for (int h = 0; h < 2; h++) {
        st(w.cell[0] + nh, _mm512_maskz_compress_epi8(on[h], late[h]));
        st(w.cell[1] + nh, _mm512_maskz_compress_epi8(on[h], ld(TB.at)));
        st(w.cell[2] + nh, at);
        nh += __builtin_popcountll(_cvtmask64_u64(on[h]));
        at = _mm512_add_epi8(at, one);
      }
      was->end = nh;
      was->tiles = t;
    };
    int t = 0;
    for (; t < nt && nh <= CELLS;) {
      const int n = std::min(nt - t, 64);
      // Unpacks the tile words into w.by: [0] first row in A, [1] first column in the arrays of B, [2] index of the
      // mask of cells inside the room (TB.in), [3] byte offset of the part in w.item.
      for (int k = 0; k < n; k += 16) {
        const I x = ld(w.tile + t + k), y = _mm512_cvtepi16_epi32(_mm256_loadu_si256((const __m256i*)(w.of + t + k)));
        auto put = [&](int h, I v) { _mm256_store_si256((__m256i*)(w.by[h] + k), _mm512_cvtepi32_epi16(v)); };
        put(0, both(x, c32<0xfff>()));
        put(1, add(both(_mm512_srli_epi32(x, 16), c32<0xfff>()), _mm512_slli_epi32(_mm512_srai_epi32(y, 6), 4)));
        put(2, _mm512_ternarylogic_epi32(c32<7>(), _mm512_srli_epi32(x, 12),
                                         _mm512_srli_epi32(both(x, c32<0xf0000000>()), 25), 0xca));
        put(3, _mm512_mullo_epi16(both(y, c32<63>()), c32<sizeof(Item)>()));
      }
      // The fours of A for two tiles: sum (middle) and step of four residues, rotated into the frame of B as bytes and
      // made unsigned. The spare fourth bytes of the two words carry the term that depends on A and P.bar alone, split
      // in a high part and a low part of 7 bits.
      for (int k = 0; k < n; k += 2) {
        const Item& it = *(const Item*)((const char*)w.item + (uint16_t)w.by[3][k]);
        const int i = w.by[0][k], j = w.by[0][k + 1];
        auto fours = [&](const int32_t* a) {
          const __m512 x = _mm512_castsi512_ps(ld(a + i)), y = _mm512_castsi512_ps(ld(a + j));
          const I p = add16(_mm512_castps_si512(_mm512_shuffle_ps(x, y, 0x88)),
                            _mm512_castps_si512(_mm512_shuffle_ps(x, y, 0xdd))),
                  q = _mm512_shuffle_epi32(p, _MM_PERM_CDAB);
          return _mm512_mask_sub_epi16(add16(p, q), 0xcccccccc, q, p);
        };
        const I x = turned(fours(it.xy), fours(it.zw),
                           [&](int k) { return _mm512_set1_epi64(*(const long long*)(it.turn + k)); }),
                s = square(x, d32(P.bar)),
                half =
                    _mm512_min_epi32(_mm512_srli_epi32(add(s, _mm512_shuffle_epi32(s, _MM_PERM_CDAB)), 1), d32(32767));
        st(w.row + 8 * k, _mm512_ternarylogic_epi32(_mm512_xor_si512(x, d32(0x808080)),
                                                    _mm512_sllv_epi32(half, _mm512_set1_epi64(17 | 24ll << 32)),
                                                    _mm512_set1_epi64(0x7f000000ff000000), 0xf8));
      }
      // A cell is the term w.bn of the column plus the dot products of the four of A with the middle and the step of
      // the four of B; the saturating packs clamp it to 0..255. Cells that are not zero and lie inside the room stay.
      for (int k = 0; k < n; k += 2, t += 2) {
        I now[2], a[4];
        __mmask64 in[2];
        for (int r = 0; r < 4; r++) a[r] = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*)(w.row + 8 * k) + r));
        for (int h = 0; h < 2; h++) {
          const long j = w.by[1][k + h];
          const I m = ld(w.bm + j), d = ld(w.bd + j), n = ld(w.bn + j);
          auto row = [&](int r) {
            I x = n;
            dpbusd(x, h ? _mm512_shuffle_epi32(a[r], _MM_PERM_CCCC) : _mm512_shuffle_epi32(a[r], _MM_PERM_AAAA), m);
            dpbusd(x, h ? _mm512_shuffle_epi32(a[r], _MM_PERM_DDDD) : _mm512_shuffle_epi32(a[r], _MM_PERM_BBBB), d);
            return x;
          };
          now[h] = _mm512_packus_epi16(_mm512_packs_epi32(row(0), row(1)), _mm512_packs_epi32(row(2), row(3)));
          in[h] = _mm512_mask_test_epi8_mask(_load_mask64((__mmask64*)TB.in + w.by[2][k + h]), now[h], now[h]);
        }
        keep(t);
        was = (Item*)((char*)w.item + (uint16_t)w.by[3][k]);
        for (int h = 0; h < 2; h++) late[h] = now[h], on[h] = in[h];
      }
    }
    keep(t);
    // The buffer of cells is full: the lines of all parts from here on are given up.
    if (__builtin_expect(t < nt, 0))
      for (; was < w.item + ni; was++) gone |= 1ull << was->line;
  }
#endif
  // Range of cells [from, end) of each part; a part without tiles gets an empty range. todo: parts that have cells or
  // carry the flag more.
  for (int k = 0, at = 0, t = 0; k < ni; k++) {
    Item& it = w.item[k];
    const int e = std::max(at, it.end), z = std::max(t, it.tiles);
    it.from = at;
    it.end = e;
    todo |= uint64_t(((e - at) | it.more) != 0) << k;
    // A cell names its tile by one byte, so a part may have 256 tiles at most.
    if (__builtin_expect(z - t > 256, 0)) gone |= 1ull << it.line;
    at = e;
    t = z;
  }
  if (__builtin_expect(gone, 0))
    for (int k = 0; k < ni; k++) todo &= ~((gone >> w.item[k].line & 1) << k);
  // Trims segments [x, y) of A on diagonals z against a segment [a, e) on diagonal d: those in before must end before
  // it in both chains, those in after must begin behind it in both.
  auto yield = [&](__mmask32 before, __mmask32 after, I & x, I & y, I z, I a, I e, I d) __attribute__((always_inline)) {
    z = sub16(d, z);
    y = _mm512_mask_min_epi16(y, before, y, add16(a, _mm512_min_epi16(z, zero)));
    x = _mm512_mask_max_epi16(x, after, x, add16(e, _mm512_max_epi16(z, zero)));
  };
  // Part by part: the cells become at most 32 candidate runs.
  for (uint64_t u = todo; u; u &= u - 1) {
    const int k = _tzcnt_u64(u);
    Item& it = w.item[k];
    const uint8_t* c = w.cell[0] + it.from;
    int nh = it.end - it.from;
    // More than 32 cells: a threshold on the score rises in steps of 2 until at most 32 stay, which are copied to spare
    // room behind the cells. Only the first 128 are considered (cut says that some were dropped).
    if (__builtin_expect(nh > 32, 0)) {
      const I x = ld(c), y = ld(c + 64);
      uint64_t k[2], in[2] = {_bzhi_u64(-1, std::min(nh, 64)), _bzhi_u64(-1, std::clamp(nh - 64, 0, 64))};
      I bar = zero;
      int n;
      cut |= nh > 128;
      do
        bar = _mm512_add_epi8(bar, _mm512_set1_epi8(2)), k[0] = in[0] & _cvtmask64_u64(_mm512_cmpgt_epu8_mask(x, bar)),
        k[1] = in[1] & _cvtmask64_u64(_mm512_cmpgt_epu8_mask(y, bar));
      while ((nh = (n = __builtin_popcountll(k[0])) + __builtin_popcountll(k[1])) > 32);
      uint8_t* to = w.cell[0] + CELLS + 4224;
      for (int h = 0; h < 3; h++)
        st(to + h * sizeof *w.cell, _mm512_maskz_compress_epi8(k[0], ld(c + h * sizeof *w.cell))),
            st(to + h * sizeof *w.cell + n, _mm512_maskz_compress_epi8(k[1], ld(c + h * sizeof *w.cell + 64)));
      c = to;
    }
    // Each cell stands for the run on its diagonal that ends with it, found among the sixteen cells of its vector by
    // conflict detection: x = first row, y = last row | diagonal << 16, s = sum of the scores of at most eight cells
    // (pointer doubling over the cell before, p).
    I x[2], y[2], s[2];
    const int32_t* const tile = w.tile + it.tiles - 32;
    const I t0 = ld(tile), t1 = ld(tile + 16), first = d32(it.tiles);
    // a cell's tile lies more than 32 before the part's end
    const bool many = uint8_t(it.tiles - 1 - c[2 * sizeof *w.cell]) > 31;
    for (int h = 0; h < 2; h++) {
      auto get = [&](int n) {
        return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c + n * sizeof *w.cell) + h));
      };
      const I at = get(1), of = sub(get(2), first),
              in = __builtin_expect(many, 0) ? _mm512_i32gather_epi32(_mm512_or_si512(of, c32<~255u>()), tile + 32, 4)
                                             : _mm512_permutex2var_epi32(t0, of, t1),
              z = add(both(in, c32<0x0fff8fff>()),
                      _mm512_ternarylogic_epi32(at, _mm512_slli_epi32(at, 12), c32<0xf000c>(), 0xa8));
      y[h] = sub(z, _mm512_slli_epi32(z, 16));
      const I c = _mm512_conflict_epi32(sub(
                  y[h], _mm512_slli_epi32(_mm512_popcnt_epi32(_mm512_conflict_epi32(_mm512_srli_epi32(y[h], 16))), 2))),
              n = _mm512_popcnt_epi32(c);
      I p = _mm512_xor_si512(_mm512_lzcnt_epi32(c), c32<31>());
      x[h] = sub(y[h], _mm512_slli_epi32(n, 2));
      s[h] = get(0);
      auto more = [&](I k) {
        s[h] = _mm512_mask_add_epi32(s[h], _mm512_cmpge_epi32_mask(n, k), s[h], _mm512_permutexvar_epi32(p, s[h]));
        p = _mm512_permutexvar_epi32(p, p);
      };
      more(c32<1>());
      more(c32<2>());
      more(c32<4>());
    }
    // As 16-bit lanes: a, e = start and end in A, d = diagonal. key = ~(score << 5 | lane), so that the unsigned
    // minimum is the best run and names its lane. mid = sum of both ends in both chains, on the scale of it.s[3].
    const I ev = ld(TB.even), from = _mm512_permutex2var_epi16(x[0], ev, x[1]),
            d = _mm512_ternarylogic_epi32(_mm512_permutex2var_epi16(y[0], ld(TB.odd), y[1]), from, c16<0x8000>(), 0x78),
            key = _mm512_ternarylogic_epi32(_mm512_slli_epi16(_mm512_permutex2var_epi16(s[0], ev, s[1]), 5), lane, lane,
                                            0x03);
    I a = both(from, c16<0x7fff>()),
      e = both(add16(_mm512_permutex2var_epi16(y[0], ev, y[1]), c16<4>()), c16<0x7fff>()), mid = add16(add16(a, e), d);
    mid = add16(mid, mid);
    __mmask32 left = _bzhi_u32(-1, nh);
    // it.g: [0] start, [1] end, [2] diagonal, [3] key, [4] mid of the runs; [5] what is kept, in order along the line
    // (32 + k: piece k, under 32: a run); [6] the mids of these entries, 0x7fff where empty.
    it.g[0] = a;
    it.g[1] = e;
    it.g[2] = d;
    it.g[3] = key;
    it.g[4] = mid;
    it.g[5] = add16(lane, c16<32>());
    it.g[6] = _mm512_mask_mov_epi16(c16<0x7fff>(), _bzhi_u32(-1, it.ns), it.s[3]);
    _store_mask32(&it.left, left);
    on |= uint64_t(left != 0) << k;
  }
  // Rounds: each part that has runs left takes its best one, trims the other runs against it, and inserts it in the
  // ordered lists g[5], g[6].
  for (int turn = 0; on; turn++) {
    uint64_t u = on;
    // A part whose ordered list of 32 entries is full stops here.
    if (__builtin_expect(turn > 3, 0))
      for (uint64_t x = u; x; x &= x - 1)
        if (w.item[_tzcnt_u64(x)].ns + turn == 32) u &= ~(x & -x), cut = true;
    for (on = 0; u; u &= u - 1) {
      const int k = _tzcnt_u64(u);
      Item& it = w.item[k];
      const __mmask32 left = _load_mask32(&it.left);
      I a = it.g[0], e = it.g[1];
      const I d = it.g[2], mid = it.g[4];
      // Unsigned minimum over the keys of the runs left; the complement of its low five bits is the lane at.
      I x = _mm512_mask_mov_epi16(c32<~0u>(), left, it.g[3]);
      x = _mm512_min_epu16(x, _mm512_shuffle_i64x2(x, x, 0x4e));
      x = _mm512_min_epu16(x, _mm512_shuffle_i64x2(x, x, 0xb1));
      const I at = _mm512_andnot_si512(_mm512_broadcastw_epi16(_mm_minpos_epu16(_mm512_castsi512_si128(x))), c16<31>()),
              m = _mm512_permutexvar_epi16(at, mid), pa = _mm512_permutexvar_epi16(at, a),
              pe = _mm512_permutexvar_epi16(at, e), pd = _mm512_permutexvar_epi16(at, d);
      const __mmask32 live = _mm512_mask_cmpneq_epi16_mask(left, at, lane),
                      before = _mm512_mask_cmplt_epi16_mask(live, mid, m), behind = _mm512_cmpgt_epi16_mask(it.g[6], m),
                      here = behind & ~(behind << 1);
      yield(before, live ^ before, a, e, d, pa, pe, pd);
      it.g[0] = a;
      it.g[1] = e;
      // Entries behind the new run move up by one lane, and it takes the free lane.
      it.g[5] = _mm512_mask_mov_epi16(_mm512_mask_permutexvar_epi16(it.g[5], behind, back, it.g[5]), here, at);
      it.g[6] = _mm512_mask_mov_epi16(_mm512_mask_permutexvar_epi16(it.g[6], behind, back, it.g[6]), here, m);
      const __mmask32 more = _mm512_mask_cmpge_epi16_mask(live, sub16(e, a), c16<MINB>());
      _store_mask32(&it.left, more);
      on |= uint64_t(more != 0) << k;
    }
  }
  over |= cut;
  Blk *o = room, *out = o;
  // Output, in order along the line: an entry that continues the one before on the same diagonal is joined to it, and
  // what is shorter than MINB is dropped.
  for (int line = -1; todo; todo &= todo - 1) {
    const Item& it = w.item[_tzcnt_u64(todo)];
    const I order = it.g[5];
    I a = _mm512_permutex2var_epi16(it.g[0], order, it.s[0]), e = _mm512_permutex2var_epi16(it.g[1], order, it.s[1]),
      d = _mm512_permutex2var_epi16(it.g[2], order, it.s[2]);
    __mmask32 in = _mm512_cmpneq_epi16_mask(it.g[6], c16<0x7fff>());
    // go: entries that begin a new block, that is, do not start at the end of the entry before on its diagonal.
    const __mmask32 go = in & ~_mm512_mask_cmpeq_epi16_mask(
                                  _mm512_mask_cmpeq_epi16_mask(km<~1u>(), a, _mm512_permutexvar_epi16(back, e)), d,
                                  _mm512_permutexvar_epi16(back, d));
    a = _mm512_maskz_compress_epi16(go, a);
    d = _mm512_maskz_compress_epi16(go, d);
    e = sub16(_mm512_maskz_compress_epi16((go >> 1) | (in ^ in >> 1), e), a);
    in = _mm512_cmpge_epi16_mask(e, c16<MINB>());
    d = _mm512_maskz_compress_epi16(in, add16(a, d));
    a = _mm512_maskz_compress_epi16(in, a);
    e = _mm512_maskz_compress_epi16(in, e);
    // Interleaves start in A, start in B and length into records Blk; 32 records are always stored.
    for (int h = 0; h < 3; h++) {
      const I g = ld(TB.give[h]);
      st((uint16_t*)o + 32 * h,
         _mm512_mask_permutexvar_epi16(_mm512_permutex2var_epi16(a, g, d),
                                       h ? h > 1 ? km<0x92492492>() : km<0x49249249>() : km<0x24924924>(), g, e));
    }
    const int got = __builtin_popcount(_cvtmask32_u32(in));
    // Parts with the flag more: the blocks of successive parts of one line are laid one behind the other, and done() is
    // called again with all blocks so far.
    if (__builtin_expect(it.more, 0)) {
      out = it.line != line ? o : out;
      line = it.line;
      o += got;
      if (o != out) done(line, out, int(o - out));
    } else {
      if (got) done(it.line, o, got);
      o += 32;
    }
  }
  room = o;
  return gone;
}

// Searches new blocks for the lines k whose bit is set in on; job(k) describes line k. done(k, blocks, count) is called
// for lines that change, possibly several times: the last call is the valid one. Returns the bit set of lines for which
// a capacity did not suffice. o is the output buffer and is advanced; it needs room for 2 nb + LA / 2 + 64 blocks per
// line.
template <class Jobs, class Done>
static inline uint64_t run(Work& w, const Par& P, uint64_t on, Jobs job, Blk*& o, Done done) {
  Lot lot{0, 1};
  bool over = false;
  uint64_t left = 0;
  // Entry 0 of the coarse middles of A passes the test of every tile; rooms of one tile use it, so lot.na starts at 1.
  w.am[0] = 0;
  w.an[0] = INT32_MIN;
#if SS_NARROW
  w.az[0] = 0;
#endif
  // No columns of B are kept from an earlier call: where a batch ends decides which lines are refused, and this must
  // depend on this call alone.
  w.top = 0, w.key = nullptr;
  while (on) {
    const int k = _tzcnt_u64(on);
    const Job j = job(k);
    on &= on - 1;
    if (std::max(j.LA, j.LB) > MAXL) {
      left |= 1ull << k;
      continue;
    }
    // The batch is processed first if the columns of a new chain B would not fit, or if it holds LOT parts or nearly
    // ROWS middles of A.
    if (const bool full = j.B.xy != w.key && w.top + j.LB + 64 > COLS;
        __builtin_expect(full || lot.ni >= LOT || lot.na > ROWS - 272, 0)) {
      left |= take(w, P, lot.ni, o, done, over);
      lot = {0, 1};
      if (full) w.top = 0;
    }
    if (const Lot was = lot; !lay(w, P, j, k, lot)) lot = was, left |= 1ull << k;
  }
  left |= take(w, P, lot.ni, o, done, over);
  if (over) limit_note("room", "% times lines had more near fours beside them than hop.h holds: it took a part");
  return left;
}
}  // namespace hop

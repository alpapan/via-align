// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// anch.h: builds a short tested core for a pair of chains that has an anchor (a seed, or a point of a path through a
// third chain) but no alignment.
// The line is two blocks: one on the diagonal of the anchor, the other where a stretch (a short run of residues) lies
// that touches it in both chains. It is as long as the test allows: every pair has passed on the coordinates of both
// chains by its own lDDT (Mariani et al., Bioinformatics 29:2722, 2013), the contacts of both directions counted
// together. Such a line holds a core, not all that the chains share. 1. A site (chain, residue) gets one cache line:
// the four nearest stretches before it and after it, each with seven distances and its place. 2. The sites of an anchor
// are compared, stretch against stretch on the same side (likeness of small parts of the distance matrices: Holm &
// Sander, J Mol Biol 233:123, 1993). 3. A try is a tile of 8 x 8 distances in either chain; of its windows of four to
// eight rows and columns the largest one stands whose rows and columns all pass.

#pragma once
#include "common.h"
#include "cpl.h"
#include "fit16.h"
#include "v8.h"

namespace anch {
typedef __m512i I;
using fit16::Res;
using fit16::ld;
using fit16::ldu;
using fit16::st;
using fit16::stu;
#define AN static inline __attribute__((always_inline))  // forced inline, for the small kernel helpers

// The jobs, one per pair: chains x[k], y[k] and the anchor one[k] = residue of x | residue of y << 16, numbered as in
// the files. All three arrays must be readable, and one[] writable, up to the next multiple of 16 entries.
struct Jobs {
  const uint32_t *x, *y;
  uint32_t* one;
  size_t n;
};

// Lines found, as parallel arrays: number of the job; first residues (x | y << 16) of the earlier block (u) and of the
// later block (v); their lengths n = earlier | later << 8.
struct Found {
  uint32_t *job, *u, *v, *n;
  int m;
};

// Settings of the search for a short line.
struct Par {
  int tries = 3;  // tries (tiles) per anchor
  int enough = 12;  // pairs from which no other stretch or anchor is tried
  int margin = 1;  // required above the fit threshold, in a row or column
  int unlike = 60;  // stretches that differ by more are not tried
  int charge = 8, gap = 64;  // residues off the anchor's diagonal: charged up to, allowed
  float near = 14;  // A from the midpoint of residues i - 1 and i + 1
};

// SEP: residues closer than this along the chain are not compared. WIN: residues looked at around a site, so that a
// place fits a byte. TOP: the greatest nearness, also a byte. RING: points kept at hand.
enum { SEP = cpl::SEP, WIN = 256, TOP = 255, RING = 2048 };

// Residues of a block of eight before its middle residue: UP in the earlier block, VP in the later one. END: residues
// of the later block from its middle on.
enum { UP = 4, VP = 3, END = 8 - VP };

// SITES: sites worked on side by side; RUN: jobs worked on side by side; ROOM: RUN plus one spare vector of 16.
enum { SITES = 16, RUN = 128, ROOM = RUN + 16 };

constexpr float STEPS = 3;  // distance steps per Angstrom: 21 A fit six bits

// Constant tables of the kernels: byte and lane orders for permutes, masks and small lookup tables, filled once by the
// constructor.
struct alignas(64) Tabs {
  uint8_t pick[64], next[64], at[4][64], zip[64], byte[64], swap[64], back[64], mark[2][64], root[128], ex[64],
      worth[2][64], rel[64], turn[64], hi[2][64], lo[2][64], len[2][64], run[2][2][2][64], code[2][128], more[2][64],
      bit[64], win[64], kept[64];
  uint16_t high[32], key[32];
  uint64_t sep[16], keep[WIN][4];

  Tabs() {
    // keep[i][r]: bit g is clear where residue 4 g + r of the WIN residues lies closer than SEP along the chain to
    // residue i.
    for (int i = 0; i < WIN; i++) {
      for (auto& k : keep[i]) k = ~0ull;
      for (int x = std::max(i - SEP + 1, 0); x < std::min(i + SEP, +WIN); x++) keep[i][x & 3] &= ~(1ull << (x >> 2));
    }
    // The windows of four to eight places within a row or column of eight, in two sets of eight: first place and length
    // (0: none).
    const int from[2][8] = {{0, 1, 2, 3, 4, 0, 1, 2}, {0, 1, 2, 3, 0, 1, 0, 0}},
              many[2][8] = {{4, 4, 4, 4, 4, 6, 6, 6}, {5, 5, 5, 5, 7, 7, 8, 0}};
    for (int k = 0; k < 128; k++) {
      // root[k]: the distance in units of 1 / STEPS A, at most 63, for a squared distance of k steps of cpl.h.
      root[k] = std::min<int>(63, lrintf(STEPS * cpl::RAD * sqrtf((k + .5f) / cpl::NEAR)));
      for (int s = 0; s < 2; s++) {
        const int w = 31 - __builtin_clz(k | 1);
        // code[s][k]: for a bit mask k of windows of set s, the window of its highest bit as 64 + 8 (length - 4) +
        // first place; 0 if k is empty.
        code[s][k] = k ? 64 + 8 * (many[s][w] - 4) + from[s][w] : 0;
      }
    }
    for (int k = 0; k < 64; k++) {
      const int u = k >> 3, v = k & 7, odd = k & 8, w = k >> 1 & 3, d = 4 * (v >> 1) + 2 * (u >> 1 & 1) + (v & 1);
      pick[k] = 64 * (k >> 5) + 16 * (k >> 2 & 3) + 8 * (k >> 4 & 1) + 2 * (k & 3) + 1;
      next[k] = k + 1;
      zip[k] = k >> 1 | k << 6;
      byte[k] = (k & 3) < 2 ? (k & 60) + 2 * (k & 1) : 64 + (k & 60);
      swap[k] = odd + 2 * (w == 1 || w == 2 ? 3 - w : w) + (k & 1);
      back[k] = 14 - (k & 14) + (k & 1);
      turn[k] = 8 * v + u;
      bit[k] = 1 << v;
      for (int r = 0; r < 4; r++) at[r][k] = 4 * k + r;
      ex[k] = 64 * (u >> 2) + 4 * d + 3;
      if (k < 32) high[k] = 32 * (k >> 4) + 2 * (4 * (v >> 1) + 2 * (u & 1) + (v & 1)) + 1;
      // t: how many of the four lDDT thresholds a couple keeps, by the code k of its squared difference of distances
      // (the exponent of a float; 0.5 A = 2^7 units). A pair fits if 5 t - 8 >= 0 on average; the tables hold such
      // values with 8 added. worth[1] = 5 t; worth[0]: for a couple that is near in one chain only.
      const int t = k < 13 || k > 33 ? 4 : std::max(19 - k + 1 >> 1, 0), lone[5] = {-3, -1, 0, 0, 5};
      worth[0][k] = 8 + lone[t];
      worth[1][k] = 5 * t;
      kept[k] = t;
      for (int s = 0; s < 2; s++) {
        const int f = from[s][v], n = many[s][v], c = 7 - v;
        mark[s][k] = 32 * s + 16 * (u & 1) + 2 * (u >> 1) + (v < 7 ? 64 : 0);
        hi[s][k] = n ? odd + f + n - 1 : 128;
        lo[s][k] = f ? odd + f - 1 : 128;
        len[s][k] = n ? 8 * n : 200;
        more[s][k] = n ? 8 * (n - 4) : 0;
        run[0][s][0][k] = n ? odd + f : 128;
        run[0][s][1][k] = odd + f + std::max(n - 4, 0);
        run[1][s][0][k] = many[s][c] ? odd + from[s][c] : 128;
        run[1][s][1][k] = odd + from[s][c] + std::max(many[s][c] - 4, 0);
      }
      win[k] = from[k >> 3 & 1][v] | many[k >> 3 & 1][v] << 4;
    }
    for (int k = 0; k < 32; k++) {
      key[k] = k << 11;
      rel[2 * k] = 16 * (k >> 3) + 8 * (k & 1) + 7;
      rel[2 * k + 1] = 64 + 16 * (((k >> 3) + (k >> 1)) & 3) + 8 * (k & 1) + 7;
    }
    // sep[g]: bit 8 u + v is set where g + 2 + v - u >= SEP, that is where pair u of the earlier and pair v of the
    // later block are far enough apart along the chain.
    for (int g = 0; g < 16; g++) {
      sep[g] = 0;
      for (int k = 0; k < 64; k++) sep[g] |= uint64_t(g + 2 + (k & 7) - (k >> 3) >= SEP) << k;
    }
  }
};

static const Tabs TB;

AN I b8(int x) { return _mm512_set1_epi8(x); }

AN I w16(int x) { return _mm512_set1_epi16(x); }

AN I d32(int x) { return _mm512_set1_epi32(x); }

// Broadcasts the eight bytes of one residue record to all qwords.
AN I res(const Res* r) {
  int64_t x;
  memcpy(&x, r, 8);
  return _mm512_set1_epi64(x);
}

AN I zero() { return _mm512_setzero_si512(); }

AN I swap(I x) { return _mm512_rol_epi32(x, 16); }  // swaps the two 16-bit words of every dword

// mask of the first min(n, 16) lanes
AN __mmask16 upto(int64_t n) { return _bzhi_u32(0xffff, std::min<int64_t>(n, 16)); }

// A chain among all places: at = the place of its first residue, L = its length.
struct Of {
  uint32_t at, L;
};

// 32 places: bits marks those that are sites, before counts the sites in all earlier words.
struct Word {
  uint32_t bits, before;
};

// Under SS_NARROW anch2.h supplies its own forms in place of the helpers down to the #endif.
#if SS_NARROW
#include "anch2.h"
#else
// Stores the dwords selected by k, packed to the front; a whole vector of 64 bytes is written.
AN void pack(void* p, __mmask16 k, I x) { stu(p, _mm512_maskz_compress_epi32(k, x)); }

AN int count(__mmask16 k) { return __builtin_popcount(mask_bits(k)); }

AN __mmask64 mask(const uint64_t* p) { return _load_mask64((__mmask64*)p); }

// A point is three bytes (coordinates modulo 256) of a dword; 64 squared units are a step of cpl.h. Returns, as
// saturated bytes, the squared distances in such steps between the points of a0 and b0, a1 and b1, c0 and d0, c1 and
// d1, in the lane order of the two pack instructions.
AN I steps(I a0, I b0, I a1, I b1, I c0, I d0, I c1, I d1) {
  auto sq = [](I a, I b) {
    const I d = _mm512_abs_epi8(_mm512_sub_epi8(a, b));
    I s = zero();
    dpbusd(s, d, d);
    return s;
  };
  return _mm512_packs_epi16(_mm512_srli_epi16(_mm512_packus_epi32(sq(a0, b0), sq(a1, b1)), 6),
                            _mm512_srli_epi16(_mm512_packus_epi32(sq(c0, d0), sq(c1, d1)), 6));
}

// Squared distances of the eight points of v (three 16-bit words of a qword each) to the points a and b: dword 4 l + 2
// w + e holds point 2 l + e against a (w = 0) or b (w = 1).
AN I squares(I v, I a, I b) {
  const __m512 x = _mm512_castsi512_ps(_mm512_maskz_sub_epi16(0x77777777, v, a)),
               y = _mm512_castsi512_ps(_mm512_maskz_sub_epi16(0x77777777, v, b));
  const I xy = _mm512_castps_si512(_mm512_shuffle_ps(x, y, 0x88)),
          z = _mm512_castps_si512(_mm512_shuffle_ps(x, y, 0xdd));
  I s = _mm512_madd_epi16(xy, xy);
  dpwssd(s, z, z);
  return s;
}

// Scratch for the SITES sites that are worked on together (chain(), done(), fill()); it must be zero before its first
// use.
struct alignas(64) Lists {
  struct {
    uint8_t pad[64], x[64];
  } l[SITES + 1];

  uint64_t z[SITES / 2][8];
  const uint8_t* from[SITES];
  const uint32_t* at[SITES];
  int32_t* t;
  uint32_t* pts;
  int room, used, m;
};

// Adds to n the dot products of (xy, zc) with sixteen residues: their words x, y lie at a, their words z, w 64 dwords
// further.
AN I dist(I n, I xy, I zc, const int32_t* a) {
  dpwssd(n, xy, ld(a));
  dpwssd(n, zc, ld(a + 64));
  return n;
}

// Finds the stretches near site i among 64 NB residues of which it is number rel: the places where the distance to the
// site is least along the chain, at most one in each four consecutive residues. t: in each block of 64 residues vector
// r holds those of number 4 g + r (see lay()). Writes up to 32 words nearness << 8 | (place - rel) to x, in chain
// order; returns how many lie before i.
template <int NB>
AN int stretches(const cpl::Pts& P, const int32_t* t, I unit, I less, I bar, int i, int rel, uint8_t* x) {
  // The site's point is the sum of the points of residues i - 1 and i + 1, that is their midpoint in doubled units of
  // cpl.h.
  const I xy = _mm512_adds_epi16(d32(P.xy[i - 1]), d32(P.xy[i + 1])),
          zc = _mm512_mask_adds_epi16(unit, 0x55555555, d32(P.zw[i - 1]), d32(P.zw[i + 1]));
  I n = less, v[4];
  dpwssd(n, xy, xy);
  dpwssd(n, zc, zc);
  n = _mm512_sub_epi32(d32(256 * TOP + 255), _mm512_srai_epi32(n, 2));
  // v[r]: the nearness (high byte of the packed word) of residues 4 g + r; residues closer than SEP along the chain are
  // set to zero.
  for (int r = 0; r < 4; r++) {
    auto two = [&](int b) {
      return b < NB ? _mm512_packus_epi32(dist(n, xy, zc, t + 128 * b + 16 * r),
                                          b + 1 < NB ? dist(n, xy, zc, t + 128 * b + 128 + 16 * r) : zero())
                    : zero();
    };
    v[r] = _mm512_maskz_permutex2var_epi8(mask(TB.keep[rel] + r), two(0), ld(TB.pick), two(2));
  }
  // Local maxima of the nearness along the chain; of each four consecutive residues the nearest one stays, with its
  // place in at.
  const __mmask64 c0 = _mm512_cmpgt_epu8_mask(v[1], v[0]), c1 = _mm512_cmpgt_epu8_mask(v[2], v[1]),
                  c2 = _mm512_cmpgt_epu8_mask(v[3], v[2]),
                  c3 = _mm512_cmpgt_epu8_mask(_mm512_permutexvar_epi8(ld(TB.next), v[0]), v[3]),
                  m1 = _kandn_mask64(c1, c0), m3 = _kandn_mask64(c3, c2);
  const I a = _mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(_kandn_mask64(c0, _kshiftli_mask64(c3, 1)), v[0]), m1, v[1]),
          b = _mm512_mask_mov_epi8(_mm512_maskz_mov_epi8(_kandn_mask64(c2, c1), v[2]), m3, v[3]),
          near = _mm512_max_epu8(a, b);
  const I at =
      _mm512_mask_blend_epi8(_mm512_cmpgt_epu8_mask(b, a), _mm512_mask_blend_epi8(m1, ld(TB.at[0]), ld(TB.at[1])),
                             _mm512_mask_blend_epi8(m3, ld(TB.at[2]), ld(TB.at[3])));
  // Those nearer than the threshold bar are packed to the front, place and nearness interleaved into words.
  const __mmask64 on = _mm512_cmpgt_epu8_mask(near, bar);
  st(x, _mm512_permutex2var_epi8(_mm512_maskz_compress_epi8(on, _mm512_sub_epi8(at, b8(rel))), ld(TB.zip),
                                 _mm512_maskz_compress_epi8(on, near)));
  return std::min(__builtin_popcountll(_bzhi_u64(_cvtmask64_u64(on), rel >> 2)), 32);
}

// Of the eight words of each 128 bits the four greatest, in the first four (comparators of K. E. Batcher, Proc. AFIPS
// SJCC 32:307, 1968).
AN I four(I z) {
  auto step = [&](I t, __mmask32 k) { z = _mm512_mask_min_epu16(_mm512_max_epu16(z, t), k, z, t); };
  step(swap(z), 0xaaaaaaaa);
  step(_mm512_shuffle_epi32(z, _MM_PERM_ENUM(0xb1)), 0xcccccccc);
  step(_mm512_shuffle_epi8(z, ld(TB.swap)), 0x44444444);
  return _mm512_max_epu16(z, _mm512_shuffle_epi8(z, ld(TB.back)));
}

AN __m256i ld32(const void* p) { return _mm256_loadu_si256((const __m256i*)p); }

// Two unaligned loads of 32 bytes as the low and the high half of a vector.
AN I both(const void* a, const void* b) { return _mm512_inserti64x4(_mm512_castsi256_si512(ld32(a)), ld32(b), 1); }

// The cache line of one site. p: its point among the byte points of lay(); z[0], z[2]: four words each, whose low bytes
// are the places of the stretches before and after it (places before are negative bytes, hence the base p - WIN).
// Qwords 2 l and 2 l + 1 hold stretch l before and after: distances (table root) from residues -2, -1, +1, +2 round its
// middle to residues i + 1 and i - 1; seven are kept, byte 7 comes from mark.
AN I line(const uint32_t* p, const uint64_t* z, I mark) {
  auto side = [&](const uint32_t* q, uint64_t w) {
    return _mm512_permutex2var_epi32(both(q + (w & 255), q + (w >> 16 & 255)),
                                     _mm512_setr_epi32(0, 1, 3, 4, 8, 9, 11, 12, 16, 17, 19, 20, 24, 25, 27, 28),
                                     both(q + (w >> 32 & 255), q + (w >> 48 & 255)));
  };
  const I a = d32(p[1]), b = d32(p[-1]), x = side(p - 2 - WIN, z[0]), y = side(p - 2, z[2]);
  return _mm512_or_si512(_mm512_maskz_permutex2var_epi8(0x7f7f7f7f7f7f7f7full, ld(TB.root),
                                                        steps(x, a, x, b, y, a, y, b), ld(TB.root + 64)),
                         mark);
}

// Gathers the sixteen 8-byte entries k of table t: a gets their first dwords, b their second.
AN void pairs(const void* t, I k, I& a, I& b) {
  const I x = _mm512_i32gather_epi64(_mm512_castsi512_si256(k), t, 8),
          y = _mm512_i32gather_epi64(_mm512_extracti64x4_epi64(k, 1), t, 8),
          even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
  a = _mm512_permutex2var_epi32(x, even, y);
  b = _mm512_permutex2var_epi32(x, _mm512_add_epi32(even, d32(1)), y);
}
#endif
// The sites of a set of jobs: all chains laid end to end as places, a bitmap of the places that are sites, their
// numbers and their cache lines. all: number of places; the extra place `all` serves anchors without room. n: sites;
// n0: sites that stay from an earlier set; jobs: the jobs, rounded up to 16.
struct Sites {
  Of* of;  // per chain: first place and length; nc + 1 entries
  const Res** res;  // per chain: its residue records
  Word *w, *w0 = nullptr;  // bitmap of the sites; w0: of the sites that stay
  uint32_t *gx, *gy, *site;  // per job: its site in x, in y; site: places of all sites
  uint64_t *lines, *lines0;  // 64 bytes per site; lines0: of the sites that stay
  int nc;
  size_t all, n, n0, jobs;

  template <class T> static T* take(size_t n, bool zero = false) { return (T*)full_alloc(n * sizeof(T), zero); }

  // C[k].r, C[k].L: the residue records and the length of chain k. Each chain takes a multiple of 64 places.
  template <class Ch> void open(const Ch* C, int n_) {
    nc = n_;
    of = take<Of>(nc + 1);
    res = take<const Res*>(nc);
    all = 0;
    for (int k = 0; k < nc; k++) of[k] = {(uint32_t)all, (uint32_t)C[k].L}, res[k] = C[k].r, all += (C[k].L + 63) & ~63;
    of[nc].at = all;
    w = take<Word>(all / 32 + 1);
  }

  void close() {
    if (w0) mem_give(w0, sizeof(Word) * (all / 32 + 1)), mem_give(lines0, 64 * n0);
    mem_give(res, 8 * nc);
    mem_give(w, sizeof(Word) * (all / 32 + 1));
    mem_give(of, sizeof(Of) * (nc + 1));
  }

  // Moves the anchors along their diagonals until both blocks have room (J.one is updated), then marks and numbers
  // their sites and allocates gx, gy, site and lines.
  void mark(const Jobs& J) {
    jobs = (J.n + 15) & ~15;
    gx = take<uint32_t>(2 * jobs);
    gy = gx + jobs;
    memset(w, 0, sizeof(Word) * (all / 32 + 1));
    w[all / 32].bits = 1;  // the extra place is always a site, the last one
#if SS_NARROW
    for (size_t k = 0; k < jobs; k += 8) spots(of, J, k, all, gx, gy);
#else
    for (size_t k = 0; k < J.n; k += 16) {
      I ax, ay, lx, ly;
      const __mmask16 on = upto(J.n - k);
      pairs(of, _mm512_maskz_loadu_epi32(on, J.x + k), ax, lx);
      pairs(of, _mm512_maskz_loadu_epi32(on, J.y + k), ay, ly);
      // top: the last residue that an anchor may take, L - END, for x in the low and y in the high word.
      const I top = _mm512_subs_epu16(_mm512_or_si512(lx, _mm512_slli_epi32(ly, 16)), w16(END));
      I a = ldu(J.one + k);
      // Both residues move by the same amount, the larger of the two shortfalls at the start and at the end, so the
      // diagonal stays.
      const I u = _mm512_subs_epu16(w16(UP), a), d = _mm512_subs_epu16(a, top);
      a = _mm512_sub_epi16(_mm512_add_epi16(a, _mm512_max_epu16(u, swap(u))), _mm512_max_epu16(d, swap(d)));
      // An anchor that is still out of range has no room: it stays as it was in J.one and its sites become the place
      // `all`.
      const I out = _mm512_or_si512(_mm512_subs_epu16(w16(UP), a), _mm512_subs_epu16(a, top));
      const __mmask16 live = _mm512_mask_testn_epi32_mask(on, out, out);
      _mm512_mask_storeu_epi32(J.one + k, live, a);
      st(gx + k, _mm512_mask_add_epi32(d32(all), live, ax, _mm512_and_si512(a, d32(0xffff))));
      st(gy + k, _mm512_mask_add_epi32(d32(all), live, ay, _mm512_srli_epi32(a, 16)));
    }
#endif
    // Sets the bit of every site. gx and gy are walked as eight interleaved streams, because neighbouring entries would
    // wait for the same word.
    for (size_t k = 0, q = jobs / 4; k < q; k++)
      for (int h = 0; h < 8; h++) {
        const uint32_t g = gx[k + h * q];
        w[g >> 5].bits |= 1u << (g & 31);
      }
    n = 0;
    // Sites that stay from an earlier set are not numbered or filled again.
    if (w0)
      for (size_t k = 0; k < all / 32; k++) w[k].bits &= ~w0[k].bits;
    for (size_t k = 0; k <= all / 32; k++) w[k].before = n, n += __builtin_popcount(w[k].bits);
    lines = take<uint64_t>(8 * n);
    memset(lines + 8 * (n - 1), 255, 64);  // the line of the extra place: all bytes 255
    site = take<uint32_t>(n + 32);
    // site[]: the places of the marked bits in rising order; pack() writes whole vectors, hence the 32 spare entries.
    I at = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for (size_t k = 0; k < all / 32; k++, at = _mm512_add_epi32(at, d32(32)))
      if (const uint32_t b = w[k].bits; b || !SS_NARROW) {
        uint32_t* p = site + w[k].before;
        pack(p, b, at);
        pack(p + __builtin_popcount(b & 0xffff), b >> 16, _mm512_add_epi32(at, d32(16)));
      }
#if SS_NARROW
    // From here on gx, gy hold numbers of lines, with the highest bit set for lines that stayed from an earlier set.
    auto number = [](Word x, uint32_t g) { return x.before + __builtin_popcount(_bzhi_u32(x.bits, g & 31)); };
    if (!w0)
      for (size_t k = 0; k < 2 * jobs; k++) gx[k] = number(w[gx[k] >> 5], gx[k]);
    else
      for (size_t k = 0; k < 2 * jobs; k++) {
        const uint32_t g = gx[k], old = w0[g >> 5].bits >> (g & 31) & 1;
        const Word* const z[2] = {w, w0};
        gx[k] = number(z[old][g >> 5], g) | old << 31;
      }
#endif
  }

  // Releases what mark() allocated. stay: the bitmap and the lines of this set are kept as w0, lines0, n0 and serve
  // later sets.
  void spent(bool stay = false) {
    mem_give(site, 4 * (n + 32));
    mem_give(gx, 8 * jobs);
    if (stay) w0 = w, lines0 = lines, n0 = n, w = take<Word>(all / 32 + 1);
    else mem_give(lines, 64 * n);
  }
#if !SS_NARROW
  // Writes the points of a chain in two layouts. o: three bytes of a dword per residue (coordinates divided by the root
  // of 8, modulo 256). t: 128 dwords per 64 residues, the words x, y then z, w, vector r holding residues 4 g + r;
  // there residues that cannot be the middle of a block (before UP or beyond L - END) are made far from all. 192 bytes
  // behind the points must be readable.
  static __attribute__((noinline)) void lay(const cpl::Pts P, int L, uint32_t* o, int32_t* t) {
    const I even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
            odd = _mm512_add_epi32(even, d32(1)), by = w16(11585), last = d32(L - END - UP);  // by: 2^15 / root of 8
    I at = _mm512_setr_epi32(0 - UP, 1 - UP, 2 - UP, 3 - UP, 4 - UP, 5 - UP, 6 - UP, 7 - UP, 8 - UP, 9 - UP, 10 - UP,
                             11 - UP, 12 - UP, 13 - UP, 14 - UP, 15 - UP);
    for (int k = 0; k < L; k += 64, t += 128) {
      I v[2][4];
      for (int q = 0; q < 4; q++, at = _mm512_add_epi32(at, d32(16))) {
        const I a = ld(P.xy + k + 16 * q), b = ld(P.zw + k + 16 * q);
        const __mmask16 on = _mm512_cmple_epu32_mask(at, last);
        st(o + k + 16 * q, _mm512_maskz_permutex2var_epi8(0x7777777777777777ull, _mm512_mulhrs_epi16(a, by),
                                                          ld(TB.byte), _mm512_mulhrs_epi16(b, by)));
        v[0][q] = _mm512_maskz_mov_epi32(on, a);
        v[1][q] = _mm512_mask_mov_epi32(d32(1u << 31), on, b);
      }
      for (int h = 0; h < 2; h++)
        for (int r = 0; r < 2; r++) {
          const I a = _mm512_permutex2var_epi32(v[h][0], r ? odd : even, v[h][1]),
                  b = _mm512_permutex2var_epi32(v[h][2], r ? odd : even, v[h][3]);
          st(t + 64 * h + 16 * r, _mm512_permutex2var_epi32(a, even, b));
          st(t + 64 * h + 16 * r + 32, _mm512_permutex2var_epi32(a, odd, b));
        }
    }
  }

  // Finishes the L.m sites gathered in L, two per vector: keeps the four nearest stretches before and after each site
  // and writes its 64-byte line at o. Empties L and returns the place for the next line.
  __attribute__((noinline)) static uint64_t* done(Lists& L, uint64_t* o) {
    for (int s = 0; s < L.m; s += 2) st(L.z[s >> 1], four(both(L.from[s], L.from[s + 1])));
    for (int s = 0; s < L.m; s += 2, o += 16) {
      // none: words with nearness 0 (no stretch)
      const I z = ld(L.z[s >> 1]), none = _mm512_movm_epi16(_mm512_testn_epi16_mask(z, w16(0xff00)));
      st(o, line(L.at[s], L.z[s >> 1], _mm512_permutex2var_epi8(z, ld(TB.mark[0]), none)));
      if (s + 1 < L.m) st(o + 8, line(L.at[s + 1], L.z[s >> 1] + 4, _mm512_permutex2var_epi8(z, ld(TB.mark[1]), none)));
    }
    o -= 8 * (L.m & 1);  // an odd count leaves half of the last step unused
    L.m = 0;
    return o;
  }
#endif
  // Gathers the stretches near every marked site of chain c (points P, laid out by lay()) and writes their lines
  // through done(), SITES at a time. NB: blocks of 64 residues looked at round a site; near: threshold on the nearness
  // byte of a stretch. Returns the place for the next line; the last sites may still wait in L.
  template <int NB>
  __attribute__((noinline)) uint64_t* chain(const cpl::Pts P, int c, int near, Lists& L, uint64_t* o) const {
    // all + global residue number = its point in L.pts
    const uint32_t first = of[c].at, *const all = L.pts + L.used - first;
    const int u = 2 << std::min(P.sh, 13), most = of[c + 1].at - first - 64 * NB;
    const int32_t* t = L.t;
    int m = L.m;
#if SS_NARROW
    const Y unit = v8::all(u << 16), less = v8::all(-u * u), bar = y::y8(near - 128);
    const int32_t *soon = L.soon, *const end = L.end;
#else
    const I unit = d32(u << 16), less = d32(-u * u), bar = b8(near);
#endif
    for (const uint32_t *p = site + w[first >> 5].before, *e = site + w[of[c + 1].at >> 5].before; p < e; p++) {
      // The window of 64 NB residues starts at a multiple of 64, lies roughly centred on the site and is kept inside
      // the room of the chain.
      const int i = *p - first, lo = NB < 4 ? 0 : std::min(std::max(i - WIN / 2 + 32, 0) & ~63, most);
      // from: eight words before the first stretch after the site, so that done() reads eight words of either side.
      L.from[m] = L.l[m].x - 16 + 2 * stretches<NB>(P, t + 2 * lo, unit, less, bar, i, i - lo, L.l[m].x);
      L.at[m] = all + *p;
#if SS_NARROW
      // prefetches the points of the next chain, bit by bit
      if (soon < end) line_ahead(soon), line_ahead(soon + 16), soon += 32;
#endif
      if (++m == SITES) L.m = m, o = done(L, o), m = 0;
    }
    L.m = m;
#if SS_NARROW
    L.soon = soon;
#endif
    return o;
  }

  // Writes the lines of all marked sites of chains from .. to - 1. C[k].p, C[k].L: points and length of chain k; L:
  // scratch, all zero at first use.
  template <class Ch> void fill(const Ch* C, int from, int to, const Par& par, Lists& L) const {
    uint64_t* o = lines + 8 * (size_t)w[of[from].at >> 5].before;
    const int bar = TOP - int(par.near * par.near * cpl::UNIT2 / 256);  // par.near as a threshold on the nearness byte
    for (int s = 0; s < SITES; s++) L.from[s] = L.l[s].x;
    for (int c = from; c < to; c++)
      if (w[of[c].at >> 5].before != w[of[c + 1].at >> 5].before) {  // chains without a site are passed over
        // With sh over 13 squared distances would not fit a dword: the threshold TOP lets no stretch count as near.
        const int len = C[c].L, near = C[c].p.sh > 13 ? TOP : bar;
        if (near == TOP) limit_note("room", "% times a chain was too wide (over 3,400 A) to look for a short line");
#if SS_NARROW
        int next = c + 1;
        // the next chain that has sites
        while (next < nc - 1 && w[of[next].at >> 5].before == w[of[next + 1].at >> 5].before) next++;
        if (next < nc) L.soon = C[next].p.xy, L.end = C[next].p.zw + C[next].L;
#else
        if (c + 2 < nc)  // prefetches the points of the chain after next
          for (int k = 0; k < C[c + 2].L; k += 16) line_ahead(C[c + 2].p.xy + k), line_ahead(C[c + 2].p.zw + k);
#endif
        // Sites that wait in L point into L.pts, so they are finished before that buffer is filled from its start
        // again.
        if (L.used + len > RING) o = done(L, o), L.used = 0;
        if (len > L.room)
          L.room = std::max<int>(2 * len, RING), L.t = take<int32_t>(3 * L.room + 4 * WIN),
          L.pts = (uint32_t*)L.t + ((2 * L.room + 3 * WIN) & ~63);
        lay(C[c].p, len, L.pts + L.used, L.t);
        o = len > 192   ? chain<4>(C[c].p, c, near, L, o)
            : len > 128 ? chain<3>(C[c].p, c, near, L, o)
            : len > 64  ? chain<2>(C[c].p, c, near, L, o)
                        : chain<1>(C[c].p, c, near, L, o);
        L.used += (len + 63) & ~63;
#if SS_NARROW
        for (; L.soon < L.end; L.soon += 16) line_ahead(L.soon);
#endif
      }
    done(L, o);
  }
#if SS_NARROW
  // Where the line of a site lies: the highest bit of g picks the array (lines, or the member declared after it), the
  // other bits are the number of the line of eight words.
  const uint64_t* slot(uint32_t g) const { return (&lines)[g >> 31] + 8 * size_t(g & INT32_MAX); }
};
#else
  // The addresses of the lines of sixteen sites g (global residue numbers). The number of a line is the count of marked
  // residues before it, from the entries of w (bits of 32 residues, count before them). If w0 is set, a site that is
  // marked there takes its line from lines0.
  void slots(I g, const uint64_t** o) const {
    const I word = _mm512_srli_epi32(g, 5), bit = _mm512_and_si512(g, d32(31));
    I bits, before;
    __mmask16 old = 0;
    pairs(w, word, bits, before);
    if (w0) {
      I b, c;
      pairs(w0, word, b, c);
      old = _mm512_test_epi32_mask(_mm512_srlv_epi32(b, bit), d32(1));
      bits = _mm512_mask_mov_epi32(bits, old, b);
      before = _mm512_mask_mov_epi32(before, old, c);
    }
    const I s = _mm512_add_epi32(_mm512_popcnt_epi32(_mm512_andnot_si512(_mm512_sllv_epi32(d32(-1), bit), bits)),
                                 before),
            a = _mm512_set1_epi64((int64_t)lines), b = _mm512_set1_epi64((int64_t)lines0);
    st(o, _mm512_add_epi64(_mm512_slli_epi64(_mm512_cvtepu32_epi64(_mm512_castsi512_si256(s)), 6),
                           _mm512_mask_mov_epi64(a, old, b)));
    st(o + 8, _mm512_add_epi64(_mm512_slli_epi64(_mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(s, 1)), 6),
                               _mm512_mask_mov_epi64(a, old >> 8, b)));
  }
};

// Compares the lines of two sites, each stretch against the four of the other site on the same side: 32 words of
// (unlikeness + charge) << 5 | number of the word, 0xffff where the stretches lie more than `gap` places off the
// diagonal of the anchor. Unlikeness: sum of absolute differences. rel: the places of both stretches, a byte each.
AN I keys(const uint64_t* la, const uint64_t* lb, I charge, I gap, I& rel) {
  const I a = ld(la), b = _mm512_and_si512(ld(lb), _mm512_set1_epi64(0xff7f7f7f7f7f7f7full));
  const I s = _mm512_packus_epi32(
      _mm512_packus_epi32(_mm512_sad_epu8(a, b), _mm512_sad_epu8(a, _mm512_shuffle_i64x2(b, b, 0x39))),
      _mm512_packus_epi32(_mm512_sad_epu8(a, _mm512_shuffle_i64x2(b, b, 0x4e)),
                          _mm512_sad_epu8(a, _mm512_shuffle_i64x2(b, b, 0x93))));
  rel = _mm512_permutex2var_epi8(a, ld(TB.rel), b);
  const I off = _mm512_abs_epi16(_mm512_maddubs_epi16(rel, w16(0xff01)));  // places off the diagonal of the anchor
  // The sum of differences includes the offset `off`; its part beyond `charge` is taken out again.
  return _mm512_mask_shldi_epi16(w16(-1), _mm512_cmple_epu16_mask(off, gap),
                                 _mm512_sub_epi16(s, _mm512_subs_epu16(off, charge)), ld(TB.key), 5);
}

// The least 16-bit word of each of the sixteen vectors v(0) .. v(15), one dword per vector.
template <class F> AN I least(F v) {
  auto m = [](I a, I b) { return _mm512_min_epu16(a, b); };
  I u[4];
  auto half = [&](int i) {
    const I a = v(i), b = v(i + 4);
    return m(_mm512_mask_blend_epi64(0xf0, a, b), _mm512_shuffle_i64x2(a, b, 0x4e));
  };
  for (int i = 0; i < 4; i++) {
    const I a = half(i), b = half(i + 8);
    u[i] = m(_mm512_shuffle_i64x2(a, b, 0x88), _mm512_shuffle_i64x2(a, b, 0xdd));
  }
  const __m512 a = _mm512_castsi512_ps(m(_mm512_unpacklo_epi64(u[0], u[1]), _mm512_unpackhi_epi64(u[0], u[1]))),
               b = _mm512_castsi512_ps(m(_mm512_unpacklo_epi64(u[2], u[3]), _mm512_unpackhi_epi64(u[2], u[3])));
  const I x = m(_mm512_castps_si512(_mm512_shuffle_ps(a, b, 0x88)), _mm512_castps_si512(_mm512_shuffle_ps(a, b, 0xdd)));
  return m(x, _mm512_srli_epi32(x, 16));  // the high words become 0
}

// Compares the 8 x 8 C-alpha distances between two blocks of eight in both chains. p: earlier block in x, in y, later
// block in x, in y. Byte 8 u + v (pairs u of the earlier, v of the later block): squared difference of the two
// distances, as a float's exponent. near[c]: cells of sep under 15 A (cpl::RAD) in chain c. FAR: any distance.
template <bool FAR> AN I differ(const Res* const* p, __mmask64 sep, __mmask64* near) {
  I s[2][4];
  const I high = ld(TB.high);
  for (int c = 0; c < 2; c++) {
    const I v = ldu(p[2 + c]);
    const Res* u = p[c];
    auto top = [&](int k) {
      const I x = _mm512_permutex2var_epi16(s[c][k], high, s[c][k + 1]);
      return FAR ? _mm512_min_epu16(x, w16(255)) : x;
    };
    for (int k = 0; k < 4; k++)
      s[c][k] = squares(v, res(u + 4 * (k & 1) + (k >> 1)), res(u + 4 * (k & 1) + (k >> 1) + 2));
    near[c] = _mm512_mask_cmplt_epu8_mask(sep, _mm512_packus_epi16(top(0), top(2)), b8(cpl::RAD * cpl::RAD));
  }
  I e[4];
  for (int k = 0; k < 4; k++) {
    auto real = [](I x) { return FAR ? _mm512_cvtepu32_ps(x) : _mm512_cvtepi32_ps(x); };
    const __m512 a = real(s[0][k]), b = real(s[1][k]);
    e[k] = _mm512_castps_si512(ss_apart(a, b));
    e[k] = _mm512_add_epi32(e[k], e[k]);  // shifts the sign out: the exponent is the top byte
  }
  return _mm512_mask2_permutex2var_epi8(
      e[2], _mm512_mask2_permutex2var_epi8(e[0], ld(TB.ex), 0x00ff00ff00ff00ffull, e[1]), 0xff00ff00ff00ff00ull, e[3]);
}

// A tile: byte 8 u + v is the worth of the couple of pair u of the earlier and pair v of the later block, by the
// thresholds that it keeps: from TB.worth[0] if it is under 15 A apart in one chain, from TB.worth[1] if in both, 8 if
// in neither or outside sep.
AN I cells(const Res* const* p, __mmask64 sep) {
  __mmask64 near[2];
  const I x = differ<false>(p, sep, near);
  return _mm512_mask_permutexvar_epi8(
      _mm512_mask_permutexvar_epi8(b8(8), _kxor_mask64(near[0], near[1]), x, ld(TB.worth[0])),
      _kand_mask64(near[0], near[1]), x, ld(TB.worth[1]));
}

enum { BRIEF = 128 };  // fits() reads this many pairs of a line at most

// Counts the pairs of a short line that fit (own lDDT of 0.4 or more, the mean of both directions, four thresholds
// each), couple by couple. x, y: the residues of the two chains; b, nb: the blocks. Blocks under cpl::MINB pairs are
// left out, and only the first BRIEF pairs are read.
static inline int fits(const Res* x, const Res* y, const Blk* b, int nb) {
  alignas(64) Res r[2][BRIEF + 8];  // the residues of the pairs, in x and in y
  alignas(64) uint16_t at[2][BRIEF + 64];  // their positions; 0xffff behind the last
  alignas(64) uint8_t from[BRIEF + 32];  // from[j]: the first later pair that lies apart from j
  I sum[BRIEF / 8][4];  // per 8 pairs: contacts, thresholds kept in x; same in y
  int n = 0, f = 0;
  const I lane = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(ld(TB.next))), col = _mm512_set1_epi64(0x0706050403020100),
          row = _mm512_permutexvar_epi8(ld(TB.turn), col);
  for (const Blk* e = b + nb; b < e; b++)
    if (const int m = std::min<int>(b->n, BRIEF - n); b->n >= cpl::MINB) {
      for (int t = 0; t < m; t += 8) stu(r[0] + n + t, ldu(x + b->a + t)), stu(r[1] + n + t, ldu(y + b->b + t));
      for (int t = 0; t < m; t += 32)
        stu(at[0] + n + t, _mm512_add_epi16(lane, w16(b->a + t))),
            stu(at[1] + n + t, _mm512_add_epi16(lane, w16(b->b + t)));
      n += m;
    }
  stu(at[0] + n, w16(-1));
  stu(at[1] + n, w16(-1));
  // A couple counts only if its two pairs are at least SEP residues apart in both chains.
  for (int j = 0; j < n; j += 32) {
    I k = _mm512_add_epi16(lane, w16(j));
    for (int d = 1; d < SEP; d++)
      k = _mm512_mask_add_epi16(
          k,
          _mm512_cmplt_epu16_mask(_mm512_min_epu16(_mm512_sub_epi16(ldu(at[0] + j + d), ld(at[0] + j)),
                                                   _mm512_sub_epi16(ldu(at[1] + j + d), ld(at[1] + j))),
                                  w16(SEP)),
          k, w16(1));
    _mm256_store_si256((__m256i*)(from + j), _mm512_cvtepi16_epi8(k));
  }
  for (int u = 0; u < n; u += 8)
    for (I& z : sum[u >> 3]) z = zero();
  // Every couple is looked at once, in the tile of its earlier pair u and its later pair v, and counts for both: for
  // the rows in s, for the columns in sum[v >> 3], which TB.turn transposes when those pairs come up as rows.
  for (int u = 0; u < n; u += 8) {
    const I first = _mm512_permutexvar_epi8(row, res((const Res*)(from + u)));
    const uint64_t rows = _bzhi_u64(~0ull, 8 * std::min(n - u, 8));
    I s[4] = {};
    for (int v = from[u] & ~7; v < n; v += 8) {
      const Res* p[4] = {r[0] + u, r[1] + u, r[0] + v, r[1] + v};
      __mmask64 near[2];
      I* z = sum[v >> 3];
      const I t = _mm512_permutexvar_epi8(
          differ<true>(p,
                       _mm512_mask_cmpge_epu8_mask(rows & _bzhi_u64(255, std::min(n - v, 8)) * 0x0101010101010101,
                                                   _mm512_add_epi8(col, b8(v)), first),
                       near),
          ld(TB.kept));
      for (int c = 0; c < 4; c++) {
        const I w = c & 1 ? t : b8(1);
        s[c] = _mm512_mask_add_epi8(s[c], near[c >> 1], s[c], w);
        z[c] = _mm512_mask_add_epi8(z[c], near[c >> 1], z[c], w);
      }
    }
    for (int c = 0; c < 4; c++)
      s[c] = _mm512_sad_epu8(_mm512_add_epi8(s[c], _mm512_permutexvar_epi8(ld(TB.turn), sum[u >> 3][c])), zero());
    // A pair fits if kept_x / (4 n_x) + kept_y / (4 n_y) >= 2 * 0.4 (n: contacts), tested without division as 5 (kept_x
    // n_y + kept_y n_x) >= 16 n_x n_y; a chain without contacts adds nothing.
    const I a = _mm512_max_epu16(s[0], _mm512_set1_epi64(1)), c = _mm512_max_epu16(s[2], _mm512_set1_epi64(1)),
            got = _mm512_add_epi64(_mm512_mul_epu32(s[1], c), _mm512_mul_epu32(s[3], a));
    f += __builtin_popcount(_mm512_cmpge_epu64_mask(_mm512_add_epi64(got, _mm512_slli_epi64(got, 2)),
                                                    _mm512_slli_epi64(_mm512_mul_epu32(a, c), 4)));
  }
  return f;
}

// The working memory of lines() for RUN jobs at a time; arrays of ROOM entries have a vector to spare.
struct alignas(64) Run {
  I key[RUN], rel[RUN], m[RUN];  // per job: words and places of keys(); per try: its tile
  uint64_t ok[4][ROOM];  // per try: the four masks of test()
  const Res *p[ROOM][4], *r[2][RUN];  // per try: its four blocks; per job: residues of x, y
  const uint64_t *a[2][RUN], *b[2][RUN];  // lines of the sites in x and y, this run and the next
  // k: state of a job (see lines()); one: its anchor; bu, bv: starts of its best blocks; u, v: starts of the blocks of
  // the try; g: index of the tried word in key << 16 | index into TB.sep; f: the two lists of results, with the four
  // fields of Found.
  uint32_t k[ROOM], one[ROOM], bu[ROOM], bv[ROOM], u[ROOM], v[ROOM], g[ROOM], f[2][4][ROOM];
};

// Which rows of tile m pass in which window of columns: the sum of the row over the window reaches bar. Bit 8 row +
// window, in a for the first set of eight windows (TB.lo[0], TB.hi[0]) and in b for the second.
AN void passes(I m, const I* bar, uint64_t* a, uint64_t* b) {
  const I s = _mm512_mullo_epi64(m, b8(1));  // running sums along each row of eight bytes
  auto ok = [&](int h) {
    return _mm512_cmpge_epu8_mask(
        _mm512_sub_epi8(_mm512_shuffle_epi8(s, ld(TB.hi[h])), _mm512_shuffle_epi8(s, ld(TB.lo[h]))), bar[h]);
  };
  _store_mask64((__mmask64*)a, ok(0));
  _store_mask64((__mmask64*)b, ok(1));
}

// The largest window of each of eight tiles whose rows and columns all pass; ok: the masks of test(), ROOM apart. Each
// qword of the result holds four words for its tile; their maximum is (64 + 8 * (pairs - 8) + first column) << 8 |
// window of rows, and under 64 << 8 if there is none.
AN I largest(const uint64_t* ok) {
  I a[2], b[2], best[2];
  auto four = [](I k) {  // bit 8 r + w: rows r .. r + 3 all pass in window w
    k = _mm512_and_si512(k, _mm512_srli_epi64(k, 8));
    return _mm512_and_si512(k, _mm512_srli_epi64(k, 16));
  };
  for (int h = 0; h < 2; h++) a[h] = four(ld(ok + h * ROOM)), b[h] = four(ld(ok + (2 + h) * ROOM));
  // A window stands if all its rows pass over its columns and all its columns pass over its rows; r and c run over the
  // two sets of windows of rows and of columns.
  for (int r = 0; r < 2; r++) {
    auto both = [&](int c) {
      const I t = _mm512_gf2p8affine_epi64_epi8(ld(TB.bit),
                                                _mm512_and_si512(_mm512_shuffle_epi8(b[r], ld(TB.run[1][c][0])),
                                                                 _mm512_shuffle_epi8(b[r], ld(TB.run[1][c][1]))),
                                                0);
      const I x = _mm512_ternarylogic_epi64(_mm512_shuffle_epi8(a[c], ld(TB.run[0][r][0])),
                                            _mm512_shuffle_epi8(a[c], ld(TB.run[0][r][1])), t, 0x80),
              y = _mm512_permutex2var_epi8(ld(TB.code[c]), x, ld(TB.code[c] + 64));
      return c ? y : _mm512_mask_mov_epi8(y, _mm512_movepi8_mask(x), b8(64 + 16 + 2));
    };
    best[r] = _mm512_add_epi8(_mm512_max_epu8(both(0), both(1)), ld(TB.more[r]));
  }
  const I i0 = _mm512_set1_epi64(0x0706050403020100), i1 = _mm512_set1_epi64(0x0f0e0d0c0b0a0908);
  const I x = _mm512_max_epu16(_mm512_unpacklo_epi8(i0, best[0]), _mm512_unpacklo_epi8(i1, best[1])),
          y = _mm512_max_epu16(_mm512_unpackhi_epi8(i0, best[0]), _mm512_unpackhi_epi8(i1, best[1]));
  // the maximum over the four words is left to window()
  return _mm512_max_epu16(_mm512_unpacklo_epi64(x, y), _mm512_unpackhi_epi64(x, y));
}

// The largest windows of sixteen tiles, a dword each.
struct Win {
  // sum: pairs in all (under 8: none); rows: those of the earlier block; du, dv: where the earlier and the later block
  // begin within the tile, repeated in both words so that it can be added to x | y << 16.
  I sum, rows, du, dv;
};

// Takes largest() of sixteen tiles to its end and unpacks the fields.
AN Win window(const uint64_t* ok) {
  const I even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), x = largest(ok),
          y = largest(ok + 8),
          z = _mm512_max_epu16(_mm512_permutex2var_epi32(x, even, y),
                               _mm512_permutex2var_epi32(x, _mm512_add_epi32(even, d32(1)), y));
  const I best = _mm512_max_epu16(z, swap(z)),
          w = _mm512_maskz_permutexvar_epi8(0x1111111111111111ull, best, ld(TB.win)), twice = d32(0x10001);
  return {_mm512_srli_epi32(best, 27), _mm512_srli_epi32(w, 4), _mm512_mullo_epi32(_mm512_and_si512(w, d32(15)), twice),
          _mm512_mullo_epi32(_mm512_and_si512(_mm512_srli_epi32(best, 8), d32(7)), twice)};
}

AN Win window(const Run& R, int q) { return window(R.ok[0] + q); }

// Fills the four masks of try q from its tile x: the rows, then the columns (the tile transposed). The threshold of a
// window is that of its length (TB.len) plus par.margin.
AN void test(I x, const Par& par, Run& R, int q) {
  const I bar[2] = {_mm512_add_epi8(ld(TB.len[0]), b8(par.margin)), _mm512_add_epi8(ld(TB.len[1]), b8(par.margin))};
  passes(x, bar, R.ok[0] + q, R.ok[1] + q);
  passes(_mm512_permutexvar_epi8(ld(TB.turn), x), bar, R.ok[2] + q, R.ok[3] + q);
}

// Looks for short lines for the jobs from .. to - 1 (from: a multiple of 16), whose sites S holds, RUN jobs at a time.
// Each job tries its most alike couples of stretches, par.tries at most, and keeps the largest window that passes.
// After every run emit(Found, Found) gets the jobs with par.enough pairs or more, and the other jobs with what they
// have (n = 0: nothing); the arrays belong to R and are overwritten by the next run.
template <class Emit> __attribute__((noinline)) void lines(const Sites& S, const Jobs& J, size_t from, size_t to,
                                                           const Par& par, Run& R, Emit emit) {
  const I lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  auto ahead = [&](size_t at, int h) {  // finds and prefetches the site lines of a run; h: buffer
    const int m = std::min<size_t>(RUN, to - at);
    const uint64_t **a = R.a[h], **b = R.b[h];
    for (int k = 0; k < m; k += 16) S.slots(ld(S.gx + at + k), a + k), S.slots(ld(S.gy + at + k), b + k);
    for (int k = 0; k < m; k++) line_ahead(a[k]), line_ahead(b[k]);
  };
  if (from < to) ahead(from, 0);
  // most: keys from here on are too unlike to try
  const I charge = w16(par.charge), gap = w16(par.gap), most = d32((par.unlike + 1) << 5), low = d32(0xffff);
  for (size_t at = from, h = 0; at < to; at += RUN, h ^= 1) {
    int m = std::min<size_t>(RUN, to - at), f[2] = {};
    const uint64_t **a = R.a[h], **b = R.b[h];
    if (at + RUN < to) ahead(at + RUN, h ^ 1);
    for (int k = 0; k < m; k++) R.key[k] = keys(a[k], b[k], charge, gap, R.rel[k]);
    // R.k: job within the run | lengths of its best line (earlier | later << 8) << 8 | their sum << 24.
    for (int q = 0; q < m; q += 16) st(R.k + q, _mm512_add_epi32(lane, d32(q))), st(R.one + q, ldu(J.one + at + q));
    for (int q = 0; q < m; q++) R.r[0][q] = S.res[J.x[at + q]], R.r[1][q] = S.res[J.y[at + q]];
    // Appends the jobs of mask z, which are done, to the list of those with par.enough pairs or to the other one.
    auto over = [&](__mmask16 z, I k, I u, I v) {
      const __mmask16 to[2] = {_mm512_mask_cmpge_epu32_mask(z, k, d32(par.enough << 24)),
                               _mm512_mask_cmplt_epu32_mask(z, k, d32(par.enough << 24))};
      const I job = _mm512_add_epi32(_mm512_and_si512(k, d32(255)), d32(at)),
              n = _mm512_and_si512(_mm512_srli_epi32(k, 8), low);
      for (int s = 0; s < 2; s++)
        pack(R.f[s][0] + f[s], to[s], job), pack(R.f[s][1] + f[s], to[s], u), pack(R.f[s][2] + f[s], to[s], v),
            pack(R.f[s][3] + f[s], to[s], n), f[s] += count(to[s]);
    };
    // Round t: the m jobs that are still open make their next try.
    for (int t = 1; m; t++) {
      int c = 0;
      stu(R.k + m, zero());  // lanes behind the last job read the keys of job 0
      for (int q = 0; q < m; q += 16) {
        // The most alike couple of stretches that each job has not tried yet; a job without one under `most` is done.
        const I key = least([&](int i) { return R.key[(uint8_t)R.k[q + i]]; }), k = ld(R.k + q), me = ld(R.one + q),
                bu = ld(R.bu + q), bv = ld(R.bv + q);
        const __mmask16 on = upto(m - q), go = _mm512_mask_cmplt_epu32_mask(on, key, most);
        // at2: index of that word in R.key and R.rel (32 words a job).
        const I at2 = _mm512_and_si512(_mm512_ternarylogic_epi32(_mm512_slli_epi32(k, 5), key, d32(31), 0xd8),
                                       d32(32 * RUN - 1)),
                rel = _mm512_i32gather_epi32(at2, R.rel, 2);
        // you: the middle of the second block, the anchor plus the places of the two stretches; stretches before the
        // site (even number of the word) have their places counted from WIN before it.
        I you = _mm512_add_epi16(
            me, _mm512_shuffle_epi8(rel, _mm512_set4_epi32(0x800d800c, 0x80098008, 0x80058004, 0x80018000)));
        you = _mm512_mask_sub_epi32(you, _mm512_testn_epi32_mask(key, d32(1)), you, w16(WIN));
        // u, v: first residues (x | y << 16) of the eight residues of the earlier and of the later block.
        const I u = _mm512_sub_epi16(_mm512_min_epu16(me, you), w16(UP)),
                v = _mm512_sub_epi16(_mm512_max_epu16(me, you), w16(VP)), d = _mm512_sub_epi16(v, u);
        // The low bits of g: the lesser distance between the two starts, less 2 and at most 15, which picks the mask of
        // cells in TB.sep.
        const I g = _mm512_or_si512(
            _mm512_slli_epi32(at2, 16),
            _mm512_and_si512(_mm512_min_epu16(_mm512_subs_epu16(_mm512_min_epu16(d, swap(d)), w16(2)), w16(15)),
                             d32(15)));
        over(on & ~go, k, bu, bv);
        pack(R.k + c, go, k);
        pack(R.one + c, go, me);
        pack(R.bu + c, go, bu);
        pack(R.bv + c, go, bv);
        pack(R.u + c, go, u);
        pack(R.v + c, go, v);
        pack(R.g + c, go, g);
        c += count(go);
      }
      // The residues of the four blocks of each try are prefetched, then the tiles are made and tested.
      for (int q = 0; q < c; q++) {
        const unsigned k = (uint8_t)R.k[q], u = R.u[q], v = R.v[q];
        const Res *x = R.r[0][k], *y = R.r[1][k],
                  *p[4] = {x + (u & 0xffff), y + (u >> 16), x + (v & 0xffff), y + (v >> 16)};
        for (int z = 0; z < 4; z++) R.p[q][z] = p[z], line_ahead(p[z]), line_ahead(p[z] + 7);
      }
      for (int q = 0; q < c; q++) {
        const uint32_t g = R.g[q];
        ((uint16_t*)R.key)[g >> 16] = 0xffff;  // this couple of stretches is not tried again
        R.m[q] = cells(R.p[q], mask(TB.sep + (g & 15)));
      }
      for (int q = 0; q < c; q++) test(R.m[q], par, R, q);
      m = 0;
      for (int q = 0; q < c; q += 16) {
        const auto [sum, rows, du, dv] = window(R.ok[0] + q);
        const I k = ld(R.k + q);
        // won: the window has at least eight pairs and more than the best line of the job so far.
        const __mmask16 on = upto(c - q),
                        won = _mm512_mask_cmpgt_epu32_mask(_mm512_mask_cmpge_epu32_mask(on, sum, d32(8)), sum,
                                                           _mm512_srli_epi32(k, 24));
        // The job number stays, lengths and sum are replaced.
        const I nk = _mm512_mask_ternarylogic_epi32(
            k, won,
            _mm512_or_si512(
                _mm512_slli_epi32(rows, 8),
                _mm512_slli_epi32(_mm512_or_si512(_mm512_slli_epi32(sum, 8), _mm512_sub_epi32(sum, rows)), 16)),
            d32(255), 0xe4);
        const I bu = _mm512_mask_add_epi32(ld(R.bu + q), won, ld(R.u + q), du),
                bv = _mm512_mask_add_epi32(ld(R.bv + q), won, ld(R.v + q), dv), one = ld(R.one + q);
        // still under par.enough, and tries are left
        const __mmask16 again = t < par.tries ? _mm512_mask_cmplt_epu32_mask(on, nk, d32(par.enough << 24)) : 0;
        over(on & ~again, nk, bu, bv);
        pack(R.k + m, again, nk);
        pack(R.one + m, again, one);
        pack(R.bu + m, again, bu);
        pack(R.bv + m, again, bv);
        m += count(again);
      }
    }
    emit(Found{R.f[0][0], R.f[0][1], R.f[0][2], R.f[0][3], f[0]},
         Found{R.f[1][0], R.f[1][1], R.f[1][2], R.f[1][3], f[1]});
  }
}
#endif
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// ge.cpp: the residue encoder, a short program of steps. Model file: SSN1, a text, a blob; "meta ge OFFSET" in the
// text = the program in the blob.
// Steps: local features (points of residues near in the chain, in a frame of the residue's own backbone: Ingraham et
// al., NeurIPS 32 (2019), section 2.1); a table by amino acid; a layer (dot products over rows of several variables,
// which may be shifted along the chain); sums over the 3D neighbours j of i of w(r_ij) * m_j * (1 | offset | axis of
// j), vectors turned into the frame of i: a continuous-filter convolution (Schuett et al., NeurIPS 30 (2017), section
// 4) with fixed filters; last, the planes (layout: enc.cpp).
// ge3.h and ge4.h run the program in 16-bit words. A chain that is too dense for them is encoded in bytes by the code
// of this file: a variable is a few rows of 32-bit words, word i of a row holds four channels of residue i. Its sums
// go by tiles of 16 consecutive i (lanes) x 4 consecutive j (bytes of a lane): distances from 16-bit positions, weights
// from tables, one dot product a channel. Lists of cluster pairs after Pall and Hess, Comput Phys Commun 184:2641
// (2013).

#include "ge.h"
#include "planes.h"
#include "simd.h"
#include "mem.h"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <algorithm>
thread_local int ge_crowded;

#define FI static inline __attribute__((always_inline))
#define NI __attribute__((noinline))
#define UNR _Pragma("GCC unroll 32")

namespace {
// Mask of the first n of 16 words, with n taken between 0 and 16.
FI unsigned upto(int n) { return n >= 16 ? 0xffff : n > 0 ? (1u << n) - 1 : 0; }

// Codes of the steps as the model file stores them; MAXA: most parts of a Geo.
enum { OP_TAB = 2, OP_LIN, OP_GS, OP_ROWS, OP_NORM, OP_GEO, OP_NEAR, MAXA = 8 };

// One step of the program, as stored in the file; what most fields mean depends on op (see the function of each step).
// pad0, padn, pad: the rows that are read shifted along the chain, and their fill.
struct Op {
  int32_t op, dst, n, k4, form, w, b, s, src, pad0, padn, pad, x[4];
};

// Head of the program in the blob: the numbers of variables, steps and rows.
struct Head {
  int32_t nvar, nop, rows, spare, var[28][2];
};

// Geometry of the neighbour sums, as stored. jp: residues j that share a point (2); a group is four points. The values
// of j - i fall into na parts: part c holds groups lo[c]..hi[c]-1, counted from the first of the block. tab, km: places
// in the blob of the weight tables (2) and of the pair masks. tri: a residue gives to the two nearest points by its
// place in the chain (low-pass before thinning: Zhang, ICML 2019).
struct Geo {
  float R, ti, tj, cb[2];
  int32_t na, t, gain, tab, km, jp, lo[MAXA], hi[MAXA], tri;
};

// Settings of the local features, as stored: points of residues i + m in the frame of i, two at a time; pLDDT,
// predicted or not, chain breaks.
struct Near {
  int32_t np, nw, cb, x;
  float ideal[2], unit, brk;
  int16_t pl[8], base[2][8], gap[8], y[16], at[32];
};

struct Pair {
  int16_t at[32], mul[3][32];
};

// Sums of one shape for each of n classes of j - i. of[c]: the ranges of parts of class c, its first row,
// the factors and zero points of its bytes.
struct Pass {
  int32_t shape[5], n, own, at, tab[2], x[6];

  struct {
    int32_t nr, r[4], row, code, x;
  } of[4];
};

// Settings of a step of neighbour sums, as stored. zero: zero points of the rows that are read (no axes then); by:
// factors of their means.
struct Gs {
  int32_t nm, nsv, nsl, src, nsrc, npass, selp, selm, sela, slot, pass, fn, zero, by;
};

// Shape of the record that pairs() writes for every group: channels as bytes, channels times axes as bytes, and the
// channels that go with offsets as words; all are means over the residues of a point. ns: rows read; nm, nsv: vectors
// of words and of bytes written; plain: bit mask of the rows that are summed as they are; nk, kind: the kinds of axes;
// np, of, byte: the products (row, index of the kind; byte of the row); d, s: the vectors that a result is picked from.
struct Two {
  int32_t ns, nm, nsv, plain, nk, np, of[8][2], d[4][2], s[3][4], kind[4], byte[8];
};

enum { TRIES = 128 };  // sizes the list of candidate groups: TRIES / 2 a block

enum { PART = 8192, PIECE = 2 * PART - 256 };  // a 16-bit word holds part and group; most residues a run

enum { TILE = 192, OFFS = 128, CODE = 192 };  // in bytes: a tile, the place of its offsets; the factors of a row

// Sums over neighbours in space. Tiles are selected by bounding spheres of both sides, as the cluster pair lists of
// Pall and Hess, Comput Phys Commun 184:2641 (2013). unit_of: 16-bit coordinate steps per Angstrom, chosen so that the
// scaled squares of the steps add up to 127 at r = R.
FI float unit_of(const Geo& s) { return 2040.f / s.R; }

// Distance in Angstrom within which the spheres are tested: R, an allowance of 2 |ti - tj|, and 0.05 for rounding.
FI float reach_of(const Geo& s) { return s.R + 2 * std::fabs(s.ti - s.tj) + 0.05f; }

// Runs of residues j that share a point start before this position.
FI int end_of(const Geo& s, int L) { return L + s.tri; }

// Number of groups of j: a group holds four points of two residues each.
FI int groups(const Geo& s, int L) { return (end_of(s, L) + 7) / 8; }
}

// A parsed encoder: text and blob of the model file, the program in the blob, and its forms for ge3.h and ge4.h.
struct Ge {
  const char *text, *end, *blob;
  const Head* h;
  const Op* op;
  const Geo* geo;
  const Near* near;
  int gs;  // bytes of the record of a group
  void *fine, *wide;
};

namespace {
// Constant index vectors for permutes and shuffles: places of words and bytes in the records of groups and in tiles.
struct Idx {
  alignas(64) int16_t rec0[2][32], rec1[2][32], ia[32], ib[32], spread[32], dup[32], back[32], iota[32], below[16];
  alignas(64) uint8_t high[64], pair[5][64], axis[2][64];
  alignas(64) int32_t turn[16], lane[16];
  alignas(64) float share[2][2][16];  // share of a residue in its run and in the next

  constexpr Idx()
      : rec0(),
        rec1(),
        ia(),
        ib(),
        spread(),
        dup(),
        back(),
        iota(),
        below(),
        high(),
        pair(),
        axis(),
        turn(),
        lane(),
        share() {
    for (int h = 0; h < 2; h++)
      for (int w = 0; w < 32; w++) {  // record of a group: x0..3 y0..3 z0..3 0000, twice
        const int a = w / 4 % 4, r = 8 * h + w % 4 * 2;
        rec0[h][w] = a == 0 ? 2 * r : 32 + 2 * r;
        rec1[h][w] = 2 * r;
      }
    for (int w = 0; w < 32; w++) {
      const int q = w / 8, m = w / 4 % 2;
      ia[w] = 8 * q + 2 * m;
      ib[w] = ia[w] + 4;
      spread[w] = 8 * q + 32 * m;
      back[w] = w > 2 ? 65536 / w : 32767 / (w + 1) * (w + 1);
      dup[w] = 4 * q + w % 4;
      high[2 * w + 1] = dup[w];
      iota[w] = w;
    }
    for (int b = 0; b < 64; b++) {
      for (int c = 0; c < 5; c++) pair[c][b] = 4 * (b % 16) + (c < 4 ? c : b / 16);
      axis[0][b] = (b < 32 ? b / 16 * 8 : 64) + b % 16 / 4 * 16 + b % 4;
      axis[1][b] = axis[0][b] + 4;
    }
    for (int l = 0; l < 16; l++) {
      below[l] = (1 << l) - 1;
      lane[l] = l;
      for (int h = 0; h < 2; h++) share[h][1][l] = (l % 2 + 0.5f * h) / 4, share[h][0][l] = 0.5f - share[h][1][l];
      turn[l] = l % 4 * 4 + (l < 12 ? l / 4 : 16);
    }
  }
};

constexpr Idx IX;

typedef __m512 F;  // 16 floats
typedef __m512i I;  // 512 bits of integers

// What is kept of a block of 16 residues, in 16 bits: e the frames, es the same for offsets, dx the vector from the
// middle of the block to each residue (a lane holds its four residues twice); the middle; p the points as the tiles
// read them.
struct Blk {
  I e[9], es[9], dx[3], o, k, p[6];
};
}

// Scratch and state of a run of the encoder. mem2 serves ge3.h and ge4.h, the arrays in mem serve the form in bytes.
struct GeWork {
  char *mem = nullptr, *mem2 = nullptr;
  size_t cap = 0, cap2 = 0;
  // The tiles of ge3.h and ge4.h and their record offsets: bounds that a chain seldom fills, so pages come with use.
  struct Tiles : Grow {
    char* p = nullptr;

    char* room(size_t most) {
      if (most > size_t(end - p)) drop(), p = (char*)make(std::max<size_t>(most, 8 << 20), 1, 31 << 16), any = true;
      return p;
    }

    void drop() { done(p), p = nullptr; }
  } tile[3];

  char* arena;  // the rows of all variables
  long ld;  // bytes from one row to the next
  int16_t *ca[3], *cb[3], *piece;  // CA, CB in 16 bits; number of the unbroken stretch
  // Bounding spheres (x y z r): g round the points of 4 residues j, hs round 8 residues i (each 16-bit value twice).
  int16_t* g[4];
  int32_t* hs;
  // rec: a record a group, its positions and then its channels. T: the tiles, each its tables and then a line with the
  // offsets (one half) and the place of the group.
  char *rec, *T;
  // cand: the groups that may be in reach. at: where the parts of the blocks start in cand. edge: the same for tiles,
  // in bytes from rec. room: entries that cand holds.
  uint16_t* cand;
  uint32_t* at;
  int32_t *pos, *edge;
  Blk* blk;
  long room, row, step;
  // km: masks of the pairs by part and step from the block; it points into the middle, so steps may be negative. far:
  // steps filled so far, which follows the longest chain seen.
  uint64_t* km = nullptr;
  int far = 0;
  const GeIn* in;
  uint8_t* zp;  // the planes that are written
  long zld;  // bytes from one plane to the next

  // Lays out the arrays for a chain of L residues in a heap block that grows, and extends km as far as this length
  // needs.
  void size(const Ge& G, int L) {
    const size_t nb = (L + 19) / 16, n = nb * 16 + 96, ng = n / 4 + 32;
    room = TRIES / 2 * nb + 256;
    ld = 64 * ((nb + 1) | 1);  // odd number of cache lines; one of fill between two rows
    const size_t ts = TILE, rows = (nb + 16) * (ng / 8 + 4) * (G.geo->na + 1), nk = G.geo->na;
    const size_t need = ld * (G.h->rows + 1) + n * 4 * (5 + 2 + 1) + ng * (G.gs + 1) + 3 * rows +
                        (room + 32) * (10 + ts) + (nb + 2) * (sizeof(Blk) + 4 * MAXA) + 8192;
    if (need > cap) {
      free(mem);
      cap = (need + need / 2 + 4095) & ~(size_t)4095;
      mem = (char*)aligned_alloc(64, cap);
    }
    char* q = mem;
    auto take = [&](size_t b) {
      char* r = q;
      q += (b + 63) / 64 * 64 + 64;
      return r;
    };
    arena = take(ld * (G.h->rows + 1)) + 64;  // with one spare row
    // The arrays from here to g have one size and follow each other in equal steps.
    for (int c = 0; c < 6; c++) (c < 3 ? ca[c] : cb[c - 3]) = (int16_t*)take(n * 2) + 32;
    take(n * 2);
    piece = (int16_t*)take(n * 2) + 32;
    hs = (int32_t*)take(n * 2);
    for (int c = 0; c < 5; c++) g[c - c / 4] = (int16_t*)take(n * 2);  // g[3] lies four steps behind g[0]
    blk = (Blk*)take((nb + 2) * sizeof(Blk)) + 1;
    rec = take(ng * G.gs + 640) + 640;  // 640 spare bytes before the first record
    edge = (int32_t*)take((nb * G.geo->na + 2) * 4);
    pos = (int32_t*)take((room + 4) * 4) + 2;
    cand = (uint16_t*)take((room + 32) * 2);
    at = (uint32_t*)take(rows);
    T = take(std::max((room + nb + 2) * ts, 2 * rows));
    if (!km) km = (uint64_t*)malloc(8 * PART * nk) + PART / 2;
    // The file holds 64 masks a part, for steps -32..31; steps beyond these take the outermost mask.
    for (const int to = ng / 2; far < to; far++)
      for (size_t c = 0; c < nk; c++)
        for (int r : {far, -far})
          km[c * PART + r] = ((const uint64_t*)(G.blob + G.geo->km))[64 * c + std::max(0, std::min(63, r + 32))];
  }
};

namespace {
#include "ge2.h"  // short names for operations on 256 bits
#include "ge3.h"  // the encoder in words of 16 bits
#if SS_NATIVE || SS_WIDE
#include "ge4.h"  // ge3.h on vectors of 512 bits
#endif
}

// The encoder in bytes runs rarely and is compiled short.
#pragma GCC push_options
#pragma GCC optimize("O1", "fp-contract=off")
namespace {
// The coordinates of 16 points or vectors.
struct V3 {
  F x, y, z;
};

FI F f1(float a) { return _mm512_set1_ps(a); }

FI I i1(int a) { return _mm512_set1_epi32(a); }

FI I ldi(const void* p) { return _mm512_loadu_si512(p); }

FI void sti(void* p, I a) { _mm512_storeu_si512(p, a); }

FI F ld(const float* p) { return _mm512_loadu_ps(p); }

// bc4, bc8, bc16: the 4, 8 or 16 bytes at p repeated through a vector. bc16 needs p aligned to 16 bytes.
FI I bc4(const void* p) {
  int x;
  memcpy(&x, p, 4);
  return _mm512_set1_epi32(x);
}

FI I bc8(const void* p) {
  long long x;
  memcpy(&x, p, 8);
  return _mm512_set1_epi64(x);
}

FI I bc16(const void* p) { return _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*)p)); }

FI V3 sub3(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

FI V3 mul3(V3 a, F s) { return {a.x * s, a.y * s, a.z * s}; }

FI F fma(F a, F b, F c) { return _mm512_fmadd_ps(a, b, c); }

FI V3 axpy(F s, V3 a, V3 b) { return {fma(s, a.x, b.x), fma(s, a.y, b.y), fma(s, a.z, b.z)}; }

FI F dot3(V3 a, V3 b) { return fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)); }

FI I cvt(F a) { return _mm512_cvtps_epi32(a); }

FI F cvf(I a) { return _mm512_cvtepi32_ps(a); }

FI I pk(I a, I b) { return _mm512_packs_epi32(a, b); }  // 32 to 16 bits, saturating, within each 128-bit lane

// Transposes the 4 x 4 bytes of every 128-bit lane.
FI I tr4(I w) {
  return _mm512_shuffle_epi8(
      w, _mm512_broadcast_i32x4(_mm_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)));
}

// Every float becomes the sum of the four floats of its 128-bit lane.
FI F sum4(F a) {
  a = a + _mm512_permute_ps(a, 0xB1);
  return a + _mm512_permute_ps(a, 0x4E);
}

FI F sw4(F a) { return _mm512_shuffle_f32x4(a, a, 0xB1); }  // swaps neighbouring 128-bit lanes

FI F sw8(F a) { return _mm512_shuffle_f32x4(a, a, 0x4E); }  // swaps the 256-bit halves

// A layer, one residue and one column at a time. o.form: 1 bytes 0..127; 3 bytes 0..127, a slope of its own below zero
// (He et al., ICCV 2015, eq. 1) and a zero point; 4 words, two columns a row. y = (s16((x . w + b) >> s) * m + 2^14) >>
// 15, s > 0 for words alone: a factor as a whole number and a shift (Jacob et al., CVPR 2018, section 2.2). o.w: tiles
// of weights as in lnet_k.h; form 3 adds second factors (8 x 8 bytes) and zero points (8 x 4 bytes). o.src: o.b runs of
// ten words: four places (row, byte) as in lk::Seg, then the numbers of plain groups and of triples.
void layer(const Ge& G, const Op& o, GeWork& w, int L) {
  const int32_t* runs = (const int32_t*)(G.blob + o.src);
  const long l = w.ld, tile = (o.form == 3 ? 192 : 96) + 32L * o.k4;
  char* out = w.arena + o.dst * l;
  for (long i = 0; i < (L + 15) / 16 * 16; i++)
    for (int c = 0; c < o.n; c++) {
      const int8_t* t = (const int8_t*)G.blob + o.w + c / 8 * tile;
      const int j = c % 8;
      int32_t s;
      memcpy(&s, t + 4 * j, 4);
      t += 32;
      for (const int32_t* p = runs; p < runs + 10 * o.b; p += 10) {
        const uint8_t* x = (const uint8_t*)w.arena + p[0] * l + p[1] + 4 * i;
        const long d1 = p[2] * l + p[3], d2 = p[4] * l + p[5], step = p[6] * l + p[7];
        for (int k = 0; k < p[8]; k++, x += step, t += 32)
          for (int b = 0; b < 4; b++) s += x[b] * t[4 * j + b];
        // The pair formula of lnet_k.h: v[4] is added to x0, v[0] to x1; v[8] is the plain weight of the third group.
        for (int k = 0; k < p[9]; k++, x += step, t += 96)
          for (int b = 0; b < 4; b++) {
            const int8_t* v = t + 12 * j + b;
            const int x0 = x[b], x1 = x[d1 + b];
            s += (x0 + v[4]) * (x1 + v[0]) - (x0 + 64) * (x1 - 64) + x[d2 + b] * v[8];
          }
      }
      auto scaled = [&](int at) {
        int16_t m;
        memcpy(&m, t + at + 8 * j, 2);
        return (std::clamp(s >> o.s, -32768, 32767) * m + (1 << 14)) >> 15;
      };
      int y = scaled(0);
      if (o.form == 4) {
        const int16_t word = y;
        memcpy(out + c / 2 * l + 4 * i + c % 2 * 2, &word, 2);
        continue;
      }
      if (o.form == 3) y = std::clamp(std::max(y, scaled(64)), -128, 127) + t[128 + 4 * j];
      out[c / 4 * l + 4 * i + c % 4] = std::clamp(y, 0, 127);
    }
}

// The factor of layer normalisation (Ba, Kiros and Hinton 2016, arXiv:1607.06450) for 16 residues: round(K / sqrt(q *
// inv + eps)), at most 32767, from the sums of squares q. par: K, eps.
FI I factor(I q, F inv, const float* par) {
  return cvt(_mm512_min_ps(_mm512_div_ps(f1(par[0]), _mm512_sqrt_ps(cvf(q) * inv + f1(par[1]))), f1(32767.f)));
}

// 16 amino-acid codes as 32-bit words
FI I letters(const uint8_t* aa) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)aa)); }

// A table by amino acid: each of o.n rows gets, for every residue, the word (four channels) of its letter from a table
// of 32 words (128 bytes a row) at o.w.
void table(const Ge& G, const Op& o, GeWork& w, int L) {
  const uint8_t* aa = w.in->aa;
  const int nb = (L + 15) / 16;
  for (int q = 0; q < o.n; q++) {
    const I t0 = ldi(G.blob + o.w + 128 * q), t1 = ldi(G.blob + o.w + 128 * q + 64);
    char* out = w.arena + (o.dst + q) * w.ld;
    for (int b = 0; b < nb; b++) sti(out + 64 * b, _mm512_permutex2var_epi32(t0, letters(aa + 16 * b), t1));
  }
}

// Layer normalisation and output of the planes, from o.n rows of two 16-bit columns each. The first word is the bias
// term a, all others are normalised. Factors and constants are stored by two columns, those of a last. Writes planes 0
// .. ZG - 1 of seven-bit bytes and plane ZG (a word per residue) to w.zp, w.zld bytes apart (layout: enc.cpp).
void planes(const Ge& G, const Op& o, GeWork& w, int L) {
  const long l = w.ld;
  const float* par = (const float*)(G.blob + o.w);
  const char *x = w.arena + o.src * l, *b = G.blob + (&o)[1].s, *k = (const char*)(par + 2);
  const I seven = _mm512_set1_epi8(127), mid = _mm512_set1_epi8(64), one = _mm512_set1_epi8(1),
          Z = _mm512_setzero_si512(), both = i1(G.blob[(&o)[1].w + 4 * ZG + 1] - 255 * 65536),
          // packed bytes back to four columns per residue
          order = _mm512_set4_epi32(0x0f0e0706, 0x0d0c0504, 0x0b0a0302, 0x09080100);
  uint8_t* p = w.zp;
  for (int i = 0; i < L; i += 16, x += 64, p += 64) {
    // Two sums of squares of the words, both halved before they are added; a is left out.
    I q[2] = {Z, Z}, s = Z, t = i1(ZREST);
    for (int g = 0; g < 2 * ZG; g++) {
      const I v = ldi(x + g * l);
      dpwssds(q[g & 1], g ? v : _mm512_maskz_mov_epi16(0xaaaaaaaa, v), v);
    }
    I f = factor(_mm512_add_epi32(_mm512_srli_epi32(q[0], 1), _mm512_srli_epi32(q[1], 1)), f1(2.f / o.k4), par);
    f = _mm512_or_si512(f, _mm512_slli_epi32(f, 16));
    // Row r, normalised, times the factors at e (both as rounded high products), plus the constants behind them.
    auto on = [&](int r, const char* e) {
      return _mm512_add_epi16(_mm512_mulhrs_epi16(_mm512_mulhrs_epi16(ldi(x + r * l), f), bc4(e)), bc4(e + 8));
    };
    for (int g = 0; g < ZG; g++) {
      const I y = _mm512_shuffle_epi8(_mm512_packs_epi16(on(2 * g, k + 16 * g), on(2 * g + 1, k + 16 * g + 4)), order);
      // A signed byte x becomes seven bits with zero at 64: ((x >> 1) & 127) ^ 64.
      const I u = _mm512_ternarylogic_epi32(_mm512_srli_epi16(y, 1), seven, mid, 0x6a);
      sti(p + g * w.zld, u);
      dpbusd(s, u, one);  // s: sum of the bytes of the planes
    }
    // a, clamped to a byte, plus the share of the amino acid (table b).
    const I c = letters(w.in->aa + i);
    I a = _mm512_min_epi16(_mm512_max_epi16(on(0, k + 16 * ZG), _mm512_set1_epi16(-128)), _mm512_set1_epi16(127));
    a = _mm512_max_epi8(_mm512_adds_epi8(a, _mm512_permutex2var_epi32(ldi(b), c, ldi(b + 64))), _mm512_set1_epi8(-127));
    // t += a * (low word of both) + s * (high word of both).
    dpwssd(t,
           _mm512_mask_blend_epi16(0xaaaaaaaa, _mm512_srai_epi16(_mm512_slli_epi16(a, 8), 8), _mm512_slli_epi32(s, 16)),
           both);
    // Plane ZG: the amino acid in the low five bits, the bits of t >> 2 above them.
    sti(p + ZG * w.zld, _mm512_ternarylogic_epi32(i1(31), c, _mm512_srai_epi32(t, 2), 0xca));
  }
}

// Rounded high product of 16-bit words: (a * b + 2^14) >> 15.
FI I mulr(I a, I b) { return _mm512_mulhrs_epi16(a, b); }

FI I addw(I a, I b) { return _mm512_add_epi16(a, b); }

// Rounds floats to saturated 16-bit words; every 128-bit lane holds its four values twice.
FI I twice(F a) {
  const I t = cvt(a);
  return pk(t, t);
}

enum { FMAX = 8 };  // 32767 / (2 * 2040): largest refinement factor of the offsets

// a scaled to length k; the floor of 1e-12 guards against a zero vector.
FI V3 unit(V3 a, float k = 1) { return mul3(a, f1(k) / _mm512_sqrt_ps(_mm512_max_ps(dot3(a, a), f1(1e-12f)))); }

// Stores the low 16 bits of 16 words.
FI void st16(int16_t* p, I a) { _mm256_storeu_si256((__m256i*)p, _mm512_cvtepi32_epi16(a)); }

FI V3 ld3(const float* const* p, int i) { return {ld(p[0] + i), ld(p[1] + i), ld(p[2] + i)}; }

// Prepares the geometry of a chain in 16 bits. First loop, by blocks of 16 residues: C-alpha coordinates in steps of
// unit_of(), numbers of the unbroken chain pieces, the points of j (weighted means of C-alphas) in their records, and
// the raw data of the bounding spheres (w.T). Second loop: backbone frames, the step of the offsets of each block, the
// spheres in 16 bits, and ideal C-beta positions.
void places(const Ge& G, const Geo& s, GeWork& w, int L) {
  const GeIn& in = *w.in;
  const int Lj = end_of(s, L), n = (Lj + 15) / 16 * 16;
  const Near* nr = G.near;
  const F U = f1(unit_of(s)), full = f1(32767.f), brk = f1(nr->brk), Z = _mm512_setzero_ps();
  // room: longest length (A) that 16 bits hold, with slack
  const F reach = f1(reach_of(s)), gain = f1(1 << s.gain), room = f1(32700.f / unit_of(s));
  const I one = i1(32768 >> s.gain);
  // last C-alpha, stands in for positions past L
  const V3 last = {f1(in.p[1][0][L - 1]), f1(in.p[1][1][L - 1]), f1(in.p[1][2][L - 1])};
  // Spheres are kept in 16 bits at 128 steps per Angstrom, which wrap round after 512 A; radii are limited to 120 A, so
  // that two radii and the reach stay under half of that.
  const F fine = f1(128.f), most = f1(120.f);
  char* rec = w.rec;
  const long gs = G.gs, row = w.ca[1] - w.ca[0];
  Blk* k = w.blk;
  int pieces = 0;
  F was[4] = {Z, Z, Z, Z};
  const float *const A[3] = {in.p[1][0], in.p[1][1], in.p[1][2]}, *share = IX.share[1][0];
  int16_t* to = w.ca[0];  // rows x, y, z lie `row` words apart; piece numbers in the eighth
  // Piece number -1 before the first residue (and, below, behind the last): no piece.
  _mm256_storeu_si256((__m256i*)(w.piece - 16), _mm256_set1_epi16(-1));
  for (int i = 0; i < n; i += 16, rec += 2 * gs, k++, to += 16) {
    const __mmask16 in_ = upto(L - i);
    const V3 ca = {_mm512_mask_loadu_ps(last.x, in_, A[0] + i), _mm512_mask_loadu_ps(last.y, in_, A[1] + i),
                   _mm512_mask_loadu_ps(last.z, in_, A[2] + i)};
    const V3 cu = mul3(ca, U);
    I x0 = cvt(cu.x), y = cvt(cu.y), z = cvt(cu.z);
    const V3& pi = ca;
    st16(to, x0);
    st16(to + row, y);
    st16(to + 2 * row, z);
    // Blk::p: x, y, z of the block in the two word orders in which the tiles read them.
    k->p[0] = _mm512_permutexvar_epi16(ldi(IX.ia), x0);
    k->p[1] = _mm512_permutexvar_epi16(ldi(IX.ia), y);
    k->p[2] = _mm512_permutexvar_epi16(ldi(IX.ia), z);
    k->p[3] = _mm512_permutexvar_epi16(ldi(IX.ib), x0);
    k->p[4] = _mm512_permutexvar_epi16(ldi(IX.ib), y);
    k->p[5] = _mm512_permutexvar_epi16(ldi(IX.ib), z);
    // Chain breaks: squared distance to the next C-alpha over nr->brk. The piece number of a residue is the number of
    // breaks before it; positions past L get -1.
    const V3 dn = sub3(ld3(A, i + 1), ca);
    const unsigned bk = mask_bits(_mm512_cmp_ps_mask(dot3(dn, dn), brk, _CMP_GT_OQ));
    _mm256_storeu_si256(
        (__m256i*)(to + 7 * row),
        _mm256_mask_add_epi16(
            _mm256_set1_epi16(-1), in_, _mm256_set1_epi16(pieces),
            _mm256_popcnt_epi16(_mm256_and_si256(_mm256_set1_epi16(bk), _mm256_load_si256((const __m256i*)IX.below)))));
    pieces += __builtin_popcount(bk);
    // Points of j: each residue gives a share w0 to its own point and w1 to the next one (two lanes on, carried from
    // block to block in `was`); the two lanes of a point are then added, so both hold the sum.
    const F w0 = _mm512_maskz_loadu_ps(in_, share), w1 = _mm512_maskz_loadu_ps(in_, share + 16);
    auto mix = [&](F p, F& was) {
      const F v = p * w1,
              y = fma(p, w0,
                      _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(v), _mm512_castps_si512(was), 14)));
      was = v;
      return y + _mm512_permute_ps(y, 0xB1);
    };
    // Divide by the total weight; a point without any residue takes the last C-alpha.
    const F all = mix(f1(1.f), was[3]);
    const __mmask16 has = _mm512_cmp_ps_mask(all, Z, _CMP_GT_OQ);
    const F inv = _mm512_maskz_div_ps(has, f1(1.f), all);
    const V3 pj = {_mm512_mask_mul_ps(last.x, has, mix(ca.x, was[0]), inv),
                   _mm512_mask_mul_ps(last.y, has, mix(ca.y, was[1]), inv),
                   _mm512_mask_mul_ps(last.z, has, mix(ca.z, was[2]), inv)};
    x0 = cvt(pj.x * U);
    y = cvt(pj.y * U);
    z = cvt(pj.z * U);
    // Points past the end are moved 16000 steps in x, out of reach.
    const I x = _mm512_mask_add_epi32(x0, ~upto(Lj - i), x0, i1(16000));
    // Two records per block, gs bytes apart, start with the x, y, z words of their points.
    for (int h = 0; h < 2; h++) sti(
        rec + gs * h, _mm512_mask_permutexvar_epi16(_mm512_maskz_permutex2var_epi16(0x00ff00ffu, x, ldi(IX.rec0[h]), y),
                                                    0x0f000f00u, ldi(IX.rec1[h]), z));
    // Bounding spheres: round the points of four residues (lane 0 of every four), round the block (lane 1) and round
    // its halves (lanes 2, 3). Both points of a residue count as one; the reach allows for it.
    auto far = [](V3 a, V3 c) {
      const V3 d = sub3(a, c);
      return dot3(d, d);
    };
    const V3 s4 = {sum4(pi.x), sum4(pi.y), sum4(pi.z)},
             // c8, c16: mean C-alpha of a half and of the block
             c8 = mul3({s4.x + sw4(s4.x), s4.y + sw4(s4.y), s4.z + sw4(s4.z)}, f1(0.125f)),
             c16 = mul3({c8.x + sw8(c8.x), c8.y + sw8(c8.y), c8.z + sw8(c8.z)}, f1(0.5f)), d16 = sub3(pi, c16),
             cg = mul3({pj.x + _mm512_permute_ps(pj.x, 0x4E), pj.y + _mm512_permute_ps(pj.y, 0x4E),
                        pj.z + _mm512_permute_ps(pj.z, 0x4E)},
                       f1(0.5f));  // cg: mean of the two points of four residues
    const F a8 = far(pi, c8), a16 = dot3(d16, d16), ag = far(pj, cg);
    // Largest squared distance within every four lanes, for the three kinds of sphere at once.
    const F m1 = _mm512_max_ps(_mm512_shuffle_ps(ag, a16, 0x44), _mm512_shuffle_ps(ag, a16, 0xEE)),
            m2 = _mm512_max_ps(a8, _mm512_permute_ps(a8, 0x4E));
    auto xyz = [](V3 c) { return _mm512_mask_blend_ps(0x4444, _mm512_mask_blend_ps(0x2222, c.x, c.y), c.z); };
    F* f = (F*)w.T + 6 * (i / 16);  // six vectors per block, read by the second loop
    f[0] = _mm512_max_ps(_mm512_shuffle_ps(m1, m2, 0x08), _mm512_shuffle_ps(m1, m2, 0x5D));
    f[1] = xyz(c8);
    f[2] = d16.x;
    f[3] = d16.y;
    f[4] = d16.z;
    f[5] = xyz(cg);
    // Blk::o: the middle of the block in steps (x, y, z) and the constant `one`.
    k->o = _mm512_permutex2var_epi16(cvt(_mm512_mask_blend_ps(0xf0f0, c16.x, c16.z) * U), ldi(IX.spread),
                                     _mm512_mask_cvtps_epi32(one, 0x0f0f, c16.y * U));
  }
  _mm256_storeu_si256((__m256i*)(w.piece + n), _mm256_set1_epi16(-1));
  const float *const N[3] = {in.p[0][0], in.p[0][1], in.p[0][2]}, *const C[3] = {in.p[2][0], in.p[2][1], in.p[2][2]};
  const long gr = w.g[1] - w.g[0];
  const F i0 = f1(nr->ideal[0]), i1_ = f1(nr->ideal[1]);
  int16_t *g = w.g[0], *cb = w.cb[0];
  int32_t* hs = w.hs;
  const F* f = (const F*)w.T;
  k = w.blk;
  for (int i = 0; i < n; i += 16, k++, f += 6, g += 4, hs += 8, cb += 16) {
    // Finish the maxima across the 128-bit lanes (halves, then the block) and take the root: radii in Angstrom.
    F r = f[0];
    r = _mm512_mask_max_ps(r, 0xEEEE, r, sw4(r));
    r = _mm512_sqrt_ps(_mm512_mask_max_ps(r, 0x2222, r, sw8(r)));
    const V3 ca = ld3(A, i);
    // Frame of a residue from unit vectors n (N to CA) and c (C to CA): e0 along n - c, e1 along n + c, e2 = e0 x e1;
    // axes are scaled to 32767.
    const V3 u = sub3(ca, ld3(N, i)), c = unit(sub3(ca, ld3(C, i)));
    const F ra = f1(1) / _mm512_sqrt_ps(_mm512_max_ps(dot3(u, u), f1(1e-12f)));
    const V3 e0 = unit({_mm512_fmsub_ps(u.x, ra, c.x), _mm512_fmsub_ps(u.y, ra, c.y), _mm512_fmsub_ps(u.z, ra, c.z)},
                       32767.f),
             h = unit({u.x * ra + c.x, u.y * ra + c.y, u.z * ra + c.z}), e1 = mul3(h, full),
             e2 = {_mm512_fmsub_ps(e0.y, h.z, e0.z * h.y), _mm512_fmsub_ps(e0.z, h.x, e0.x * h.z),
                   _mm512_fmsub_ps(e0.x, h.y, e0.y * h.x)};
    // Offsets from the middle of the block get the finest step that still holds them in 16 bits: a whole factor fi, 1
    // to FMAX, on the coordinate step, set by the radius rho of the block.
    const F rho = _mm512_permute_ps(r, 0x55);
    const I fi = _mm512_max_epi32(
                i1(1), _mm512_cvttps_epi32(_mm512_min_ps(f1(FMAX), room / _mm512_max_ps(rho + reach, rho * gain)))),
            fw = pk(fi, fi);
    const F fg = cvf(fi) * (gain * U);
    const I back = _mm512_permutexvar_epi16(fw, ldi(IX.back));
    // Blk::dx: the vector from the middle of the block to each residue, in the finer step.
    k->dx[0] = twice(f[2] * fg);
    k->dx[1] = twice(f[3] * fg);
    k->dx[2] = twice(f[4] * fg);
    // -fi for the x, y, z words, 1 for the constant
    k->k = _mm512_mask_sub_epi16(_mm512_set1_epi16(1), 0x0fff0fffu, _mm512_setzero_si512(), fw);
    r = _mm512_min_ps(r, most);
    // Centres and radii of the four spheres of four residues go to rows 0, 1, 2 and 4 of w.g.
    const __m256i gw = _mm512_cvtepi32_epi16(cvt(_mm512_permutex2var_ps(f[5], ldi(IX.turn), r) * fine));
    const __m128d x = _mm_castsi128_pd(_mm256_castsi256_si128(gw)),
                  y = _mm_castsi128_pd(_mm256_extracti128_si256(gw, 1));
    _mm_storel_pd((double*)g, x);
    _mm_storeh_pd((double*)(g + gr), x);
    _mm_storel_pd((double*)(g + 2 * gr), y);
    _mm_storeh_pd((double*)(g + 4 * gr), y);
    // Spheres of the two halves for w.hs: centre, and radius plus reach plus 0.15 A of slack for four rounded squares;
    // each 16-bit value is stored twice in its word.
    const I hw = _mm512_shuffle_epi8(cvt(_mm512_mask_add_ps(f[1], 0x8888, r, reach + f1(0.15f)) * fine),
                                     _mm512_set4_epi32(0x0d0c0d0c, 0x09080908, 0x05040504, 0x01000100));
    _mm256_storeu_si256((__m256i*)hs, _mm512_castsi512_si256(_mm512_shuffle_i32x4(hw, hw, 0x08)));
    // Blk::e: the frame axes; Blk::es: the same times the table entry `back` for fi, for offsets in the finer step.
    auto put = [&](int c, V3 x) {
      const I e[3] = {twice(x.x), twice(x.y), twice(x.z)};
      for (int j = 0; j < 3; j++) k->e[c + j] = e[j], k->es[c + j] = mulr(e[j], back);
    };
    put(0, e0);
    put(3, e1);
    put(6, e2);
    // Ideal C-beta in coordinate steps: C-alpha plus fixed multiples of e1 and e2.
    const V3 b = axpy(i0, e1, axpy(i1_, e2, mul3(ca, U)));
    st16(cb, cvt(b.x));
    st16(cb + row, cvt(b.y));
    st16(cb + 2 * row, cvt(b.z));
  }
}

// Packs two vectors of words to saturated bytes, adds the zero point, clamps at 0 from below and transposes the 4 x 4
// bytes of every lane (tr4), as rows are stored.
FI I bytes(I a, I b, I zero) {
  return tr4(_mm512_max_epi8(_mm512_adds_epi8(_mm512_packs_epi16(a, b), zero), _mm512_setzero_si512()));
}

// Local features of each residue i as rows of bytes at o.dst: points (C-alpha or C-beta) of residues i + m in the frame
// of i, two per Pair; pLDDT and whether the chain is predicted; chain breaks.
void near(const Ge& G, const Op& o, GeWork& w) {
  const GeIn& in = *w.in;
  const Near& s = *G.near;
  const Pair* pr = (const Pair*)(&s + 1);
  const char* zero = (const char*)(pr + s.np);
  // own: the residue itself in a window that starts 8 before
  const I own = addw(ldi(IX.dup), _mm512_set1_epi16(8)), base = bc16(s.base[in.pred != 0]);
  for (int b = 0; b < (in.L + 15) / 16; b++) {
    const int i = 16 * b - 8;  // the window of 32 words starts 8 residues before the block
    const I *e = w.blk[b].e, pc = ldi(w.piece + i), op = _mm512_permutexvar_epi16(own, pc);
    I v[14];
    for (int p = 0; p < s.np; p++) {
      const I at = ldi(pr[p].at);
      // Only neighbours in the same unbroken piece of the chain count; the others give zero.
      const __mmask32 m = _mm512_cmpeq_epi16_mask(_mm512_permutexvar_epi16(at, pc), op);
      // The index picks from C-alphas and C-betas.
      auto from = [&](int c) {
        const I a = ldi(w.ca[c] + i);
        return _mm512_sub_epi16(_mm512_permutex2var_epi16(a, at, ldi(w.cb[c] + i)), _mm512_permutexvar_epi16(own, a));
      };
      const I x = from(0), y = from(1), z = from(2);
      // Offset turned into the frame of i and scaled by the factors of the pair.
      for (int c = 0; c < 3; c++)
        v[3 * p + c] = _mm512_maskz_mulhrs_epi16(
            m, addw(addw(mulr(x, e[3 * c]), mulr(y, e[3 * c + 1])), mulr(z, e[3 * c + 2])), ldi(pr[p].mul[c]));
    }
    // pLDDT (as the high byte of a word) times its factor, plus a constant that depends on predicted or not.
    v[12] = addw(mulr(_mm512_maskz_permutexvar_epi8(0xAAAAAAAAAAAAAAAAull, ldi(IX.high), ldi(in.plddt + 16 * b)),
                      bc16(s.pl)),
                 base);
    // Break flags: s.gap where the residue at s.at lies in another piece than i.
    v[13] = _mm512_maskz_mov_epi16(_mm512_cmpneq_epi16_mask(_mm512_permutexvar_epi16(ldi(s.at), pc), op), bc16(s.gap));
    // Two vectors of words make one row of bytes.
    for (int q = 0; q < 14; q += 2)
      sti(w.arena + (o.dst + q / 2) * w.ld + 64 * b, bytes(v[q], v[q + 1], ldi(zero + 32 * q)));
  }
}

// Builds w.cand: for each block of 16 residues i, the groups (eight residues j, four points) that may lie in reach,
// block by block and part by part. A part is a range s.lo .. s.hi - 1 of groups, counted from the first group of the
// block. An entry is part << 13 | group. The working tables are rows of 32-bit words over the blocks: hit = masks of 32
// groups, by = the same for each part, w.at = places in the list.
void cull(const Geo& s, GeWork& w, int L) {
  const int ng = groups(s, L), nb = (L + 15) / 16, nw = (ng + 31) / 32, na = s.na;
  const long row = w.row = (nb + 15) / 16 * 16;
  const int16_t *gx = w.g[0], *gy = w.g[1], *gz = w.g[2], *gr = w.g[3];
  uint32_t *hit = (uint32_t*)w.T, *by = hit + nw * std::max<long>(row, na), *at = w.at;
  w.step = nw * row;
  // Step 1, bounding spheres: a group has two and a block has two; the bit of a group is set if any of the four pairs
  // of spheres passes the test below.
  for (int q = 0; q < 2 * ng; q += 32) {
    const I x = ldi(gx + q), y = ldi(gy + q), z = ldi(gz + q), r = ldi(gr + q);
    const int32_t* h = w.hs;
    char* to = (char*)(hit + q / 64 * row) + q / 32 % 2 * 2;
    // Mask of the 32 group spheres whose centre is nearer to the sphere h (x, y, z, r) than the sum of the two radii.
    auto in = [&](const int32_t* h) {
      auto sq = [](I a, I b) {
        const I d = _mm512_sub_epi16(a, b);
        return mulr(d, d);
      };
      const I t = addw(r, bc4(h + 3));
      return _mm512_cmplt_epu16_mask(_mm512_adds_epu16(addw(sq(x, bc4(h)), sq(y, bc4(h + 1))), sq(z, bc4(h + 2))),
                                     mulr(t, t));
    };
    for (int b = 0; b < nb; b++, h += 8, to += 4) {
      unsigned m = _cvtmask32_u32(_kor_mask32(in(h), in(h + 4)));
      m = _pext_u32(m | m >> 1, ~0u / 3);  // OR of the two spheres of a group: 32 bits become 16
      memcpy(to, &m, 2);
    }
  }
  const I Z = _mm512_setzero_si512(), all = i1(-1), most = i1(w.room);
  I was = Z;
  // Step 2, 16 blocks a vector: each mask is cut to the groups of each part and its bits are counted. w.at first holds
  // the count before each word within its block; a prefix sum over the blocks makes it a place in the list, at most
  // w.room.
  for (int b = 0; b < nb; b += 16) {
    const I g = _mm512_mullo_epi32(_mm512_add_epi32(i1(b), ldi(IX.lane)), i1(2));  // first group of each block
    I n = Z;
    const __mmask16 in_ = upto(nb - b);
    uint32_t *m = by + b, *p = at + b;
    for (int c = 0; c < na; c++) {
      I lo = _mm512_add_epi32(g, i1(s.lo[c])), hi = _mm512_min_epi32(_mm512_add_epi32(g, i1(s.hi[c])), i1(ng));
      for (int v = 0; v < nw;
           v++, m += row, p += row, lo = _mm512_sub_epi32(lo, i1(32)), hi = _mm512_sub_epi32(hi, i1(32))) {
        const I x = _mm512_maskz_ternarylogic_epi32(in_, ldi(hit + v * row + b),
                                                    _mm512_sllv_epi32(all, _mm512_max_epi32(lo, Z)),
                                                    // hit & (all << lo) & ~(all << hi)
                                                    _mm512_sllv_epi32(all, _mm512_max_epi32(hi, Z)), 0x40);
        sti(m, x);
        sti(p, n);
        n = _mm512_add_epi32(n, _mm512_popcnt_epi32(x));
      }
    }
    sti(p, n);
    I t = n;
    // Inclusive prefix sum over the 16 lanes, plus the total of the blocks before (was).
    t = _mm512_add_epi32(t, _mm512_alignr_epi32(t, Z, 15));
    t = _mm512_add_epi32(t, _mm512_alignr_epi32(t, Z, 14));
    t = _mm512_add_epi32(t, _mm512_alignr_epi32(t, Z, 12));
    t = _mm512_add_epi32(_mm512_add_epi32(t, was), _mm512_alignr_epi32(t, Z, 8));
    was = _mm512_permutexvar_epi32(all, t);  // lane 15 to all lanes: the total so far
    t = _mm512_sub_epi32(t, n);
    for (; p >= at + b; p -= row) sti(p, _mm512_min_epi32(_mm512_add_epi32(ldi(p), t), most));
  }
  // The list is longer than its room: the chain is counted in ge_crowded.
  if (_mm_cvtsi128_si32(_mm512_castsi512_si128(was)) > w.room) ge_crowded++;
  uint16_t* cand = w.cand;
  unsigned long n = 0;
  uint32_t *first = hit, *end = first;  // reuses hit, which is not read any more
  const long far = at + row - by;
  const I iota = ldi(IX.iota);
  // For each (part, word of 32 groups) the id of its first group, twice in a 32-bit word, to be added to iota.
  for (int c = 0; c < na; c++)
    for (int v = 0; v < nw; v++) *end++ = (c * PART + 32 * v) * 0x10001u;
  // Step 3: the ids of the set bits are compressed and a whole vector is stored; the next store overwrites the surplus.
  // The place of the next store is read from w.at, not counted here.
  for (int b = 0; b < nb; b++) {
    const uint32_t* m = by + b;
    for (const uint32_t* f = first; f < end; f++, m += row) {
      const unsigned long next = m[far];  // w.at of the next (part, word) of block b
      const I id = _mm512_add_epi32(iota, bc4(f));
      sti(cand + n, _mm512_mask_compress_epi16(id, _load_mask32((__mmask32*)m), id));
      n = next;
    }
  }
}

// Every entry of w.cand gets a tile of TILE bytes, from w.T on: twice 64 weights (16 residues i x 4 points j,
// from two tables), 32 bytes of offsets between the points and the middle of the block, and the byte offset of the
// record of the group in w.rec. A tile without a pair in reach is overwritten by the next one. w.pos: offset of the
// tile of each entry from w.rec; w.edge: the offset at which each part of each block starts.
void tiles(const Ge& G, const Geo& s, GeWork& w, int L) {
  const int nb = (L + 15) / 16, S = 2;
  const I top = _mm512_set1_epi8(127);
  const char* tab = G.blob + s.tab;
  long i = 0, n = w.T - w.rec;
  for (int b = 0; b < nb; b++) {
    const Blk& k = w.blk[b];
    for (; i < w.at[s.na * w.step + b]; i++) {
      const int u = w.cand[i], a = u % PART * G.gs;
      const char* r = w.rec + a;
      char* t = w.rec + n;
      const I bx = bc8(r), by = bc8(r + 8), bz = bc8(r + 16);
      auto sq = [](I a, I b) {
        const I d = _mm512_sub_epi16(a, b);
        return mulr(d, d);
      };
      auto adds = [](I a, I b) { return _mm512_adds_epi16(a, b); };
      // Squared distances in 16-bit steps, saturated to bytes: 127 = out of reach (see unit_of()).
      const I code = _mm512_packs_epi16(adds(adds(sq(bx, k.p[0]), sq(by, k.p[1])), sq(bz, k.p[2])),
                                        adds(adds(sq(bx, k.p[3]), sq(by, k.p[4])), sq(bz, k.p[5])));
      // pairs that count and are in reach
      const __mmask64 m = _mm512_mask_cmpneq_epi8_mask(w.km[u - 2 * b], code, top);
      for (int h = 0; h < S; h++)
          // a table has 128 entries
          sti(t + 64 * h, _mm512_maskz_permutex2var_epi8(m, ldi(tab + 128 * h), code, ldi(tab + 128 * h + 64)));
      sti(t + 64 * S, _mm512_mullo_epi16(_mm512_sub_epi16(k.o, ldi(r)), k.k));
      memcpy(t + 64 * S + 32, &a, 4);
      w.pos[i] = n;
      n += m ? 64 * S + 64 : 0;  // an empty tile is overwritten by the next
    }
  }
  w.pos[i] = n;
  for (int b = 0; b < nb; b++)
    for (int c = 0; c <= s.na; c++) w.edge[b * s.na + c] = w.pos[w.at[c * w.step + b]];
}

// Writes the records of all groups for the sums s, block by block (two groups, G.gs bytes apart). A vector of words
// holds the eight points of a block for four channels (a 128-bit lane each), or for one channel times three axes. A
// pair of residues gives to its own point and to the next one.
void pairs(const Ge& G, const Gs& s, GeWork& w, int L) {
  const Two& t = *(const Two*)(G.blob + s.slot);
  const int tri = G.geo->tri;
  const char *selp = G.blob + s.selp, *selm = G.blob + s.selm, *m = w.arena + s.src * w.ld;
  char* rec = w.rec + 64;
  const Blk* k = w.blk;
  // q0, q1: the shares that the two residues of a pair give to their own and to the next point, in quarters; c0: the
  // same on a scale of 127, for the axes. mean, gain (shifted by geo->gain) and back turn the sums into means. c1, c2:
  // the direction of CB from the second and third axis, on a scale of 32767.
  const I q0 = _mm512_set1_epi16(0x103), q1 = _mm512_set1_epi16(0x301), gain = _mm512_set1_epi16(4096 << G.geo->gain),
          mean = _mm512_set1_epi16(4096), c0 = _mm512_mask_blend_epi64(0xAA, i1(0x20005f), i1(0x5f0020)),
          c1 = _mm512_set1_epi16(lrintf(G.geo->cb[0] * 32767)), c2 = _mm512_set1_epi16(lrintf(G.geo->cb[1] * 32767)),
          back = _mm512_set1_epi16(129);
  I was[12] = {}, M[4], W[4], V[12], A[8];  // was: what both() carries over from the block before
  // Products of bytes, summed two by two into words. The instruction wants unsigned bytes first and signed bytes
  // second; channels with a zero point are signed.
  auto by = [&](I x, I a) { return s.zero ? _mm512_maddubs_epi16(a, x) : _mm512_maddubs_epi16(x, a); };
  // x times the shares own, plus x times the shares next moved one point (one word) on; what passes the last point of a
  // block reaches the next block through was.
  auto both = [&](I x, I own, I next, I& was) {
    const I y = by(x, next), r = addw(by(x, own), _mm512_alignr_epi8(y, was, 14));
    was = y;
    return r;
  };
  for (int left = L; left > -tri; left -= 16, rec += 2 * G.gs, m += 64, k++) {
    // Residues past the end count as the zero point. Plain rows are summed over the points: W for the words that go
    // with offsets, V for the bytes.
    for (int r = 0; r < t.ns; r++) {
      const I z = s.zero ? bc4(G.blob + s.zero + 4 * r) : _mm512_setzero_si512(),
              x = M[r] = _mm512_sub_epi8(_mm512_mask_mov_epi32(z, upto(left), ldi(m + r * w.ld)), z);
      if (t.plain >> r & 1) {
        const I y = both(_mm512_permutexvar_epi8(ldi(IX.pair[4]), x), q0, q1, was[r]);
        const char* by = G.blob + s.by + 128 * r;
        W[r] = mulr(y, s.by ? ldi(by) : gain);
        V[r] = mulr(y, s.by ? ldi(by + 64) : mean);
      }
    }
    // Axes of the residues times their shares, as bytes: kinds 0..2 are the axes of the frame, 3 is the direction of
    // CB.
    for (int a = 0; a < t.nk; a++) {
      const I* e = k->e + 3 * t.kind[a];
      I v[3];
      for (int f = 0; f < 3; f++) v[f] = mulr(t.kind[a] < 3 ? e[f] : addw(mulr(e[f - 6], c1), mulr(e[f - 3], c2)), c0);
      const I x = _mm512_packs_epi16(v[0], v[1]), y = _mm512_packs_epi16(v[2], v[2]);
      A[2 * a] = _mm512_permutex2var_epi8(x, ldi(IX.axis[0]), y);
      A[2 * a + 1] = _mm512_permutex2var_epi8(x, ldi(IX.axis[1]), y);
    }
    // Products of a channel with an axis, summed over the points.
    for (int p = 0; p < t.np; p++) {
      const int* o = t.of[p];
      V[4 + p] = mulr(
          both(_mm512_permutexvar_epi8(ldi(IX.pair[t.byte[p]]), M[o[0]]), A[2 * o[1]], A[2 * o[1] + 1], was[4 + p]),
          back);
    }
    // Output: nm vectors of words, then nsv vectors of bytes, picked by the tables selp and selm (one table for each of
    // the two groups).
    for (int g = 0; g < 2; g++) {
      for (int v = 0; v < t.nm; v++)
        sti(rec + g * G.gs + 64 * v, _mm512_permutex2var_epi16(W[t.d[v][0]], ldi(selp + 128 * v + 64 * g), W[t.d[v][1]]));
      for (int v = 0; v < t.nsv; v++) {
        const int* o = t.s[v];
        sti(rec + g * G.gs + 64 * (t.nm + v),
            _mm512_permutex2var_epi32(_mm512_packs_epi16(V[o[0]], V[o[1]]), ldi(selm + 128 * v + 64 * g),
                                      _mm512_packs_epi16(V[o[2]], V[o[3]])));
      }
    }
  }
}

// The sums of one pass, for every block of 16 residues and every class: D channels with offsets (x
// y z 1) and S alone, each under two weight tables; H0 and H1 vectors under the first and the second table. Two sums
// make a vector of words; vectors are turned into the frames of the block; all are written as bytes.
template <int D, int S, int H0, int H1> void sums(const Ge& G, const Pass& p, GeWork& w, int L) {
  const int nb = (L + 15) / 16;
  constexpr int E = 4 * D + S, H = H0 + H1, V = (H + 1) / 2;
  const long ld_ = w.ld;
  const I Z = _mm512_setzero_si512();
  const char *T0 = w.rec + p.tab[0], *T1 = w.rec + p.tab[1], *rec = w.rec + 64 + p.at;
  alignas(64) char x[32 * D];
  for (int b = 0; b < nb; b++)
    for (int c = 0; c < p.n; c++) {
      const Blk& k = w.blk[b];
      const auto& of = p.of[c];
      I a[E + 1], a2[E + 1], h[3 * H + 1];  // sums under table 1, table 2; components of the vectors
      for (int e = 0; e < E; e++) a[e] = a2[e] = Z;
      for (int e = 0; e < 3 * H; e++) h[e] = Z;
      for (int r = 0; r < of.nr; r += 2) {
        const int32_t* edge = w.edge + b * G.geo->na;
        for (long t = edge[of.r[r]], end = edge[of.r[r + 1]]; t < end; t += TILE) {
          const char* last = w.rec + t + OFFS;  // the offsets of the tile; its group's offset lies 32 bytes on
          // off: the lower half of the offsets, twice.
          const I u = ldi(T0 + t), v = ldi(T1 + t), off = _mm512_shuffle_i32x4(ldi(last), ldi(last), 0x44);
          const char* y = rec + *(const int32_t*)(last + 32);  // the record of the tile's group
          // Channels times offsets, packed to bytes in the scratch x.
          for (int e = 0; 2 * e < D; e++) {
            const I m = mulr(off, ldi(y + p.own - p.at + 64 * e));
            sti(x + 64 * e, _mm512_packs_epi16(m, m));
          }
          // e < 4 D: a product, at the place where the packing has left it; else a plain channel from the record.
          for (int e = 0; e < E; e++) {
            const I m = bc4(e < 4 * D ? x + 64 * (e / 8) + 16 * (e % 8 / 2) + 4 * (e % 2) : y + 4 * (e - 4 * D));
            dpbusd(a[e], u, m);
            dpbusd(a2[e], v, m);
          }
          for (int e = 0; e < 3 * H; e++) dpbusd(h[e], e < 3 * H0 ? u : v, bc4(y + 4 * (S + e)));
        }
      }
      const char* code = G.blob + of.code;
      char* out = w.arena + of.row * ld_ + 64 * b;
      // Writes one row: two vectors of words times their factors, as bytes round a zero point. A row reads three
      // vectors of code.
      auto put = [&](I x, I y) {
        sti(out, bytes(mulr(x, ldi(code)), mulr(y, ldi(code + 64)), ldi(code + 128)));
        out += ld_;
        code += CODE;
      };
      // Turns (x, y, z) by the nine vectors e of a frame, row by row, and writes two rows: components 0 and 1, then
      // component 2 beside `more`.
      auto turn = [&](const I* e, I x, I y, I z, I more) {
        put(addw(addw(mulr(x, e[0]), mulr(y, e[1])), mulr(z, e[2])),
            addw(addw(mulr(x, e[3]), mulr(y, e[4])), mulr(z, e[5])));
        put(addw(addw(mulr(x, e[6]), mulr(y, e[7])), mulr(z, e[8])), more);
      };
      // Sum e under both tables as one vector of words; zero past the last.
      auto two = [&](int e) { return e < E ? pk(a[e], a2[e]) : Z; };
      // Offsets were taken from the middle of the block: the plain sum m times the way from there to each residue
      // (Blk::dx) is subtracted before the turn.
      for (int e = 0; e < 4 * D; e += 4) {
        const I m = two(e + 3);
        turn(k.es, _mm512_sub_epi16(two(e), mulr(m, k.dx[0])), _mm512_sub_epi16(two(e + 1), mulr(m, k.dx[1])),
             _mm512_sub_epi16(two(e + 2), mulr(m, k.dx[2])), m);
      }
      // Vectors, two to a vector of words (an odd last one with itself); a plain channel goes beside them.
      for (int v = 0; v < V; v++) {
        const int o = 2 * v + 1 < H;
        const I* x = h + 6 * v;
        turn(k.e, pk(x[0], x[3 * o]), pk(x[1], x[1 + 3 * o]), pk(x[2], x[2 + 3 * o]), two(4 * D + v));
      }
      // The plain channels that are left, two a row.
      for (int e = 4 * D + V; e < E; e += 2) put(two(e), two(e + 1));
    }
}

// Padding of the o.padn rows from row o.pad0 on: the fill word of each row is written to the 8 words before its start
// and to the 8 words behind residue L - 1.
void pads(const Ge& G, const Op& o, GeWork& w, int L) {
  const int32_t* fill = (const int32_t*)(G.blob + o.pad);
  char* p = w.arena + o.pad0 * w.ld;
  for (int r = 0; r < o.padn; r++, p += w.ld) {
    const __m256i v = _mm512_castsi512_si256(i1(fill[r]));
    _mm256_storeu_si256((__m256i*)(p - 32), v);
    _mm256_storeu_si256((__m256i*)(p + 4 * L), v);
  }
}

// The eleven steps of the program, whose order and shapes g2::f3::make() has checked.
NI void in_bytes(const Ge& G, GeWork& w, int L) {
  const Op* o = G.op;
  const Gs &first = *(const Gs*)(G.blob + o[4].w), &second = *(const Gs*)(G.blob + o[7].w);
  const Pass *p = (const Pass*)(G.blob + first.pass), *q = (const Pass*)(G.blob + second.pass);
  w.size(G, L);
  places(G, *G.geo, w, L);
  cull(*G.geo, w, L);
  tiles(G, *G.geo, w, L);
  near(G, o[1], w);
  table(G, o[2], w, L);
  layer(G, o[3], w, L);
  pairs(G, first, w, L);
  sums<2, 2, 3, 0>(G, p[0], w, L);
  sums<2, 2, 1, 2>(G, p[1], w, L);
  layer(G, o[5], w, L);
  pads(G, o[5], w, L);
  layer(G, o[6], w, L);
  pairs(G, second, w, L);
  sums<2, 2, 0, 0>(G, q[0], w, L);
  sums<2, 2, 0, 0>(G, q[1], w, L);
  layer(G, o[8], w, L);
  planes(G, o[9], w, L);
}
}
#pragma GCC pop_options

// Looks for a line 'meta <key> <value>' in the text of the model file; returns a pointer to the value (it is not
// terminated by a zero) or null.
const char* ge_meta(const Ge* g, const char* key) {
  const size_t n = strlen(key);
  for (const char* p = g->text; p && p + 6 + n < g->end;
       p = (const char*)memchr(p, '\n', g->end - p), p += p != nullptr)
    if (!memcmp(p, "meta ", 5) && !memcmp(p + 5, key, n) && p[5 + n] == ' ') return p + 6 + n;
  return nullptr;
}

// Reads a model file: 'SSN1', the length of the text in 32 bits, the text, and the blob at the next multiple of 64
// bytes. Returns null if the file is not such a program or has another shape than the kernels expect.
Ge* ge_parse(const void* data, size_t n) {
  const char* p = (const char*)data;
  uint32_t tl;
  if (n < 64 || memcmp(p, "SSN1", 4)) return nullptr;
  memcpy(&tl, p + 4, 4);
  static Ge g;
  g.text = p + 8;
  g.end = p + 8 + tl;
  g.blob = p + (8 + tl + 63) / 64 * 64;
  const char* m = ge_meta(&g, "ge");
  if (!m) return nullptr;
  g.h = (const Head*)(g.blob + atoi(m));
  g.op = (const Op*)(g.h + 1);
  if (!(g.fine = g2::f3::make(g))) return nullptr;
#if SS_NATIVE || SS_WIDE
  if (!(g.wide = g2::f3::z::make(*(const g2::f3::Net*)g.fine))) return nullptr;
#endif
  g.geo = (const Geo*)(g.blob + g.op[0].w);
  g.near = (const Near*)(g.blob + g.op[1].w);
  for (int k : {4, 7}) {
    const Gs& s = *(const Gs*)(g.blob + g.op[k].w);
    g.gs = std::max(g.gs, 64 * (1 + s.nm + s.nsv));
  }
  return &g;
}

// Table of what a letter (amino acid) adds to a row, for the query side or, with t, the target side. dz receives the
// form field of the last op: the number of leading columns that come from the net.
const int8_t* ge_letters(const Ge* g, int& dz, bool t) {
  const Op& o = g->op[g->h->nop - 1];
  dz = o.form;
  return (const int8_t*)g->blob + (t ? o.b : o.w);
}

// A new work area; its buffers are sized by ge_run().
GeWork* ge_work() { return new GeWork; }

// Frees the buffers of a work area; the area itself stays.
void ge_drop(GeWork* w) {
  free(w->mem);
  free(w->mem2);
  for (auto& t : w->tile) t.drop();
  w->mem = w->mem2 = nullptr;
  w->cap = w->cap2 = 0;
}

// Encodes one chain into the planes p, a 32-bit word a residue, ld bytes apart: in 16-bit words, or in bytes if that
// form declines the chain.
void ge_run(const Ge* g, GeWork* wk, const GeIn& in, uint8_t* p, long ld) {
  const Ge& G = *g;
  GeWork& w = *wk;
  const int L = in.L;
  if (L <= 0) return;
  // Longer chains are encoded in pieces of PIECE residues, each as a chain of its own.
  if (L > PIECE) {
    GeIn a = in;
    a.L = PIECE;
    ge_run(g, wk, a, p, ld);
    for (auto& x : a.p)
      for (auto& y : x) y += PIECE;
    a.aa += PIECE;
    a.plddt += PIECE;
    a.L = L - PIECE;
    return ge_run(g, wk, a, p + 4 * PIECE, ld);
  }
  w.in = &in;
  w.zp = p;
  w.zld = ld;
#if SS_NATIVE || SS_WIDE
  if (g2::f3::z::run(G, *(const g2::f3::Net*)G.fine, *(const g2::f3::z::More*)G.wide, w, L)) return;
#else
  if (g2::f3::run(G, *(const g2::f3::Net*)G.fine, w, L)) return;
#endif
  in_bytes(G, w, L);
}

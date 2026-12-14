// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// seedk.h: SIMD kernels of the seed search over an index of keypoint tokens (called from preseed.cpp).
// Keypoints are the residues of largest saliency in every window of residues (minimizers: Roberts, Hayes, Hunt, Mount
// and Yorke, Bioinformatics 20:3363, 2004; learnt so that they repeat: Revaud et al., NeurIPS 32, 2019).
// A token is a vector of TD bytes made from the window round a keypoint. Tokens lie in an index of cells, of which a
// query visits only the nearest (Jegou, Douze and Schmid, IEEE TPAMI 33:117, 2011, section IV; tree of k-means: Nister
// and Stewenius, CVPR 2006).
// Hits that rise in both chains are chained (Wilbur and Lipman, PNAS 80:726, 1983).
// The kernels under !SS_V3 use 512-bit vectors; under SS_V3 seedk2.h and seeds2.h take their place.

#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <type_traits>
#include "simd.h"
#include "planes.h"
#if SS_V3
#include "v8.h"
#endif
namespace seedk {
typedef __m512i V;  // a vector of 512 bits
// Loop over i in [0, n) that the compiler is asked to unroll (up to 32 times).
#define SK_ALL(i, n) _Pragma("GCC unroll 32") for (int i = 0; i < (n); i++)
#define SK_IN static inline __attribute__((always_inline))
#define SK_MY inline __attribute__((always_inline))

enum {
  TD = 32,  // bytes of a token
  NG = TD / 4,  // groups of four bytes in a token
  FAN = 32,  // branches at each of the two levels of the tree of cells
  TILE = 32,  // tokens that the scan holds in registers
  SUB = 128,  // tokens in a block
  FEW = SUB / 2,  // tokens in the tables of the look (the second scoring of hits)
  QB = 26,  // shift of the number in the block in an entry of scan()
  VB = 3,  // shift of the visitor in an entry of scan()
  POSB = 12,  // bits of a place in a chain
  LAG = 24,  // windows of the look that are prefetched ahead
  WORD = 32,  // visitors a word of 32 bits, one bit each
  MET = 1024,  // words in a page; stores that cross a page are slow
  TOP = 63,  // largest size of a token byte: the sum of two fits a byte
  BY = 6,  // groups of a token that the scan multiplies by pairs
  NC = 64  // cells listed for each cell
};

// Header of the seed model file; Model::open() checks the shapes. D: bytes a residue read from the encoder planes (four
// a plane), W: places of a token window, T: saliency taps, win: basic keypoint window in residues, K: cells, NC: cells
// listed for a cell.
struct Head {
  char magic[4];
  int32_t D, W, T, win, K, NC;
  float sc, lam, mula, adda;  // sc: see Model::unit(); the others: terms of the bias, branch()
  uint32_t sum;
  float sa, sb, s0, dv;
};

// The arrays of a seed model file, as pointers into the file.
struct Model {
  const Head* h;
  const int8_t *sal, *wt, *wb, *c1, *c2;  // sal: saliency taps; wt, wb: token weights; c1, c2: centres
  const float *mul, *add;  // scale and offset from a sum to a token byte
  const int32_t *mean, *bl, *b1, *b2, *cb;  // mean: see open(); b1: biases of the centres c1
  const char* tl;  // tables of what a letter adds to a token
  const uint16_t* cand;  // the NC cells listed for each cell
  const float *wide, *weak;

  // Sets the pointers from a file of n bytes at p. False if the magic, the shapes or the size are not those that this
  // code serves.
  bool open(const uint8_t* p, size_t n) {
    h = (const Head*)p;
    const uint8_t* e = p + n;
    p += sizeof(Head);
    // The next array of b bytes; every array is padded to a multiple of 64 bytes.
    auto take = [&](size_t b) {
      const uint8_t* q = p;
      p += (b + 63) & ~(size_t)63;
      return q;
    };
    if (n < sizeof(Head) || memcmp(h->magic, "SEEZ", 4) || h->K != FAN * FAN || h->NC != NC ||
        h->D != 4 * ZG || h->W != 8 || h->T != 7 || h->win > 32 || h->win < 4)
      return false;
    mean = (const int32_t*)take(h->D + 8);  // D mid values of plane bytes, then two words, see below
    sal = (const int8_t*)take(h->T * h->D);
    wt = (const int8_t*)take(h->W * h->D * TD);
    wb = (const int8_t*)take(h->W * h->D);
    take(h->T * 128);  // an array that is not used
    tl = (const char*)take(h->W * 2048);  // a place: 32 letters of 32 words of 16 bits
    bl = (const int32_t*)take(h->W * 256);  // a place: 32 letters of two numbers
    mul = (const float*)take(TD * 4);
    add = (const float*)take(TD * 4);
    c1 = (const int8_t*)take(FAN * TD);
    b1 = (const int32_t*)take(FAN * 4);
    c2 = (const int8_t*)take(h->K * TD);
    b2 = (const int32_t*)take(h->K * 4);
    cb = (const int32_t*)take(h->K * 4);
    cand = (const uint16_t*)take(h->K * h->NC * 2);
    wide = (const float*)take(h->K * 4);
    weak = (const float*)take(4);
    // Behind the mid values lie a constant of enc.cpp, by which lay() divides, and the step of tl. The last byte of a
    // token must be empty (scale 0).
    return p <= e && mean[h->D / 4] > 0 && !mul[TD - 1];
  }

  float unit() const { return 32 / h->sc; }  // nats a step of the weight of a hit
};

SK_IN V ld(const void* p) { return _mm512_load_si512(p); }

SK_IN V ldu(const void* p) { return _mm512_loadu_si512(p); }

// The four bytes at p in every lane.
SK_IN V bc(const void* p) {
  int32_t x;
  memcpy(&x, p, 4);
  return _mm512_set1_epi32(x);
}

// Compiler barrier: x stays in a register, instead of being loaded again for every use.
SK_IN V once(V x) {
#ifdef __AVX512F__
  asm("" : "+v"(x));
#endif
  return x;
}

// Compiler barrier: x is made at this place among the dots(), which are volatile too.
SK_IN V here(V x) {
#ifdef __AVX512F__
  asm volatile("" : "+v"(x));
#endif
  return x;
}

SK_IN V flip(V x) { return _mm512_xor_si512(x, _mm512_set1_epi8(-128)); }  // adds 128 to every byte: signed to unsigned

SK_IN V iota() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

// The numbers 0 to 31 as 32 words of 16 bits.
SK_IN V count32() {
  return _mm512_or_si512(_mm512_slli_epi32(iota(), 1),
                         _mm512_add_epi32(_mm512_slli_epi32(iota(), 17), _mm512_set1_epi32(1 << 16)));
}

// Of the 32 lanes of a, then b: the even ones (odd = 0) or the odd ones (odd = 1).
SK_IN V evens(V a, V b, int odd) {
  return _mm512_permutex2var_epi32(a, _mm512_add_epi32(_mm512_slli_epi32(iota(), 1), _mm512_set1_epi32(odd)), b);
}

// mask of the first n lanes, n held within 0 to 16
SK_IN __mmask16 upto(int n) { return _bzhi_u32(0xffff, std::clamp(n, 0, 16)); }

// Gathers the 16 words at p + S * i, as two gathers of 256 bits, which is quicker.
template <int S = 4> SK_IN V fetch(const void* p, V i) {
  return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_i32gather_epi32((const int*)p, _mm512_castsi512_si256(i), S)),
                            _mm256_i32gather_epi32((const int*)p, _mm512_extracti64x4_epi64(i, 1), S), 1);
}

// c += in every lane the dot product of four unsigned bytes of a and four signed bytes of w. The assembly forms stay in
// the order in which they are written; the form with a pointer sends the four bytes at w to every lane.
#if SS_NATIVE
SK_IN void dots(V& c, V a, V w) { asm volatile("vpdpbusd %2, %1, %0" : "+v"(c) : "v"(a), "v"(w)); }

SK_IN void dots(V& c, V a, const char* w) {
  asm volatile("vpdpbusd %2%{1to16%}, %1, %0" : "+v"(c) : "v"(a), "m"(*(const int*)w));
}
#endif
// Lane k of the result = the sum of the 16 lanes of a[k], k = 0 to 15.
SK_IN V sums(const V* a) {
  V b[8], c[4], d[2];
  SK_ALL (k, 8)
    b[k] =
        _mm512_add_epi32(_mm512_unpacklo_epi32(a[2 * k], a[2 * k + 1]), _mm512_unpackhi_epi32(a[2 * k], a[2 * k + 1]));
  SK_ALL (k, 4)
    c[k] =
        _mm512_add_epi32(_mm512_unpacklo_epi64(b[2 * k], b[2 * k + 1]), _mm512_unpackhi_epi64(b[2 * k], b[2 * k + 1]));
  SK_ALL (k, 2)
    d[k] = _mm512_add_epi32(_mm512_shuffle_i32x4(c[2 * k], c[2 * k + 1], 0x88),
                            _mm512_shuffle_i32x4(c[2 * k], c[2 * k + 1], 0xdd));
  return _mm512_add_epi32(_mm512_shuffle_i32x4(d[0], d[1], 0x88), _mm512_shuffle_i32x4(d[0], d[1], 0xdd));
}

// TAPS: saliency taps; TT: tokens made by one call of tokens(); MID: middle of a plane byte; GAP: places of a token
// window, and as many spare places (padding that holds the mid values); HELD: places of a plane; LD: bytes from plane
// to plane, an odd number of cache lines.
enum { TAPS = 7, TT = 8, MID = 64, GAP = 8, HELD = 5248, LD = 4 * HELD + 320 };

// Keypoints and tokens are made from the planes of the encoder (enc.cpp: four bytes of 0..127 a word, 16 residues a
// vector). Some of the planes are multiplied by pairs, as in lnet_k.h (Winograd, IEEE Trans. Comput. C-17:693, 1968).
// The last byte of a token is empty: its column of the weights sums the linear part of the bias.
#if SS_V3
#include "seedk2.h"
#else
// Of g planes the first 2 * pairs(g) are multiplied by pairs.
constexpr int pairs(int g) { return (g + 1) / 3; }

// The weights of a Model, laid out for lay(), keypoints() and tokens(). What the letters add comes from one table a
// place of the window; spare places have the last letter, which adds nothing.
struct Front {
  int weak = INT32_MIN, few = 0, idle = 0;  // idle: the paired products at a spare place
  float knee = 1, slope = 0, by = 0;  // growth of the keypoint window with length, see keypoints()
  int32_t sal[ZG][8], none[8];  // sal: plane g, tap t, four bytes; none: a tap at a spare place
  alignas(64) int32_t rest[TD];  // constant terms of the paired products, by token byte
  alignas(64) int8_t w[GAP * ZG * 128];  // weights: place, plane, then 32 columns of four bytes
  alignas(64) int16_t tl[GAP * 1024];  // letter tables: place, letter, 32 words

  bool open(const Model& m) {
    const int D = m.h->D, G = D / 4;
    memset(rest, 0, sizeof rest);
    memcpy(w, m.wt, GAP * G * 128);
    memcpy(tl, m.tl, sizeof tl);
    // Column 31 of the weights and of the letter tables takes the linear part of the bias, the letters in steps of
    // mean[G + 1].
    for (int k = 0; k < GAP * G; k++) memcpy(w + 128 * k + 124, m.wb + 4 * (k % G * GAP + k / G), 4);
    for (int k = 0; k < GAP * 32; k++) tl[32 * k + 31] = m.bl[2 * k] / m.mean[G + 1];
    // What the products of paired planes give at a place that holds the mid values.
    for (int k = 0; k < 4 * pairs(G); k++) {
      const int8_t* x = (const int8_t*)m.mean + k / 4 * 4 + k;
      idle += (x[0] + MID) * (x[4] - MID);
    }
    // The saliency weights regrouped by plane and tap, and what each tap gives at a place that holds the mid values.
    for (int t = 0; t < TAPS; t++) {
      none[t] = 0;
      for (int k = 0; k < D; k++)
        none[t] += ((const int8_t*)m.mean)[k] * (((int8_t*)&sal[k / 4][t])[k % 4] = m.sal[t * D + k]);
    }
    // Paired planes: the weights are shifted by -MID and +MID as tokens() adds them to the data, and rest takes the
    // constant terms of the products out again.
    for (int p = 0; p < m.h->W; p++)
      for (int k = 0; k < 128 * pairs(G); k++) {
        int8_t &a = w[128 * (p * G + k / 128) + k], &b = (&a)[128];
        rest[k % 128 / 4] -= a * b + MID * (a - b);
        a -= MID;
        b += MID;
      }
    return true;
  }
};

// Working arrays of one chain. x: the planes, LD bytes apart; aa: eight times the letter, a byte a place; s: saliency
// (see lay()); u, t: scratch of keypoints(); p: sum of the paired products over the window of GAP places that ends
// here; is: a bit a residue, set for a keypoint.
struct Rows {
  uint8_t *x, *aa;
  uint16_t* is;
  int32_t *s, *t, *u, *p;
};

// Lays a chain into r for n places: L residues, then spare places. z: the planes of the encoder, ld_ bytes apart. Fills
// r.x, r.aa, r.p and r.s, where s[i + TAPS / 2] is the saliency of residue i. The first G of the ZG planes are read;
// the others only add to the value that fills the first byte of plane 0.
template <int G> __attribute__((noinline, noclone)) void lay(const Model& m, const Front& f, const Rows& r,
                                                             const uint8_t* z, long ld_, int L, long n) {
  struct {
    uint8_t *x, *aa;
    int32_t *s, *p;
  } o{r.x, r.aa, r.s, r.p};

  enum { NP = G, Q = pairs(G) };

  // off, by: constants that invert the term of enc.cpp from which the first byte is rebuilt.
  const V mid = _mm512_set1_epi8(MID), off = _mm512_set1_epi32(128 * m.mean[NP] - (ZREST - 64)),
          by = _mm512_set1_epi32(16384 / m.mean[NP]);
  const int32_t* const mean = m.mean;
  V was[TAPS], run[3], left = _mm512_set1_epi32(L);
  // Before the chain the taps and the running sums start from their values at spare places.
  SK_ALL (t, TAPS) was[t] = bc(f.none + t);
  SK_ALL (t, 3) run[t] = _mm512_set1_epi32(f.idle * (1 << t));
  for (long i = 0; i < n; i += 16) {
    const __mmask16 on = _mm512_cmpgt_epi32_mask(left, iota());  // lanes that hold residues
    V x[NP], a[TAPS] = {}, y = {}, b = {};
    const uint8_t* q = z + 4 * i;
    left = _mm512_sub_epi32(left, _mm512_set1_epi32(16));
    // The planes that are read; lanes behind L take the mid values. Prefetches run four cache lines ahead.
    SK_ALL (g, NP) {
      __builtin_prefetch(q + 256);
      __builtin_prefetch(o.x + g * LD + 4 * i + 256);
      x[g] = _mm512_mask_loadu_epi32(bc(mean + g), on, q);
      q += ld_;
      asm("" : "+r"(q));
    }
    __builtin_prefetch(q + 256);
    // The last plane: the letter in the low five bits (31 at spare places), a further number above them.
    const V l = _mm512_mask_loadu_epi32(_mm512_set1_epi32(31), on, q);
    SK_ALL (g, NP / 2) dpbusd(b, _mm512_add_epi8(x[2 * g], x[2 * g + 1]), _mm512_set1_epi8(1));
    // The first byte of plane 0, which a net that ends in a norm leaves empty, is rebuilt from the last plane and the
    // byte sums.
    b = _mm512_dpwssd_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_srai_epi32(l, 5), 7), off), b,
                            _mm512_set1_epi32(255));
    x[0] = _mm512_mask_ternarylogic_epi32(x[0], on, _mm512_set1_epi32(255), _mm512_mulhrs_epi16(b, by), 0xb8);
    _mm_store_si128((__m128i*)(o.aa + i), _mm512_cvtepi32_epi8(_mm512_slli_epi32(l, 3)));
    // Stores the planes and sums the saliency taps, plane 0 last, as it is ready last.
    SK_ALL (k, NP) {
      const int g = NP - 1 - k;
      _mm512_store_si512(o.x + g * LD + 4 * i, x[g]);
      SK_ALL (t, TAPS) dots(a[t], x[g], (const char*)&f.sal[g][t]);
    }
    // Products of the paired planes, then by doubling their sum over the eight places that end at each place.
    SK_ALL (q, Q) dpbusd(y, _mm512_add_epi8(x[2 * (Q - q) - 2], mid), _mm512_sub_epi8(x[2 * (Q - q) - 1], mid));
    b = _mm512_add_epi32(y, _mm512_alignr_epi32(y, run[0], 15));
    run[0] = y;
    y = _mm512_add_epi32(b, _mm512_alignr_epi32(b, run[1], 14));
    run[1] = b;
    _mm512_store_si512(o.p + i, _mm512_add_epi32(y, _mm512_alignr_epi32(y, run[2], 12)));
    run[2] = y;
// Tap t moved along the chain, so that the TAPS taps of one residue meet in a lane.
#define SK_TAP(t) _mm512_alignr_epi32(a[t], was[t], 17 - TAPS + t)
    _mm512_store_si512(o.s + i, _mm512_add_epi32(_mm512_add_epi32(_mm512_add_epi32(SK_TAP(0), SK_TAP(1)),
                                                                  _mm512_add_epi32(SK_TAP(2), SK_TAP(3))),
                                                 _mm512_add_epi32(_mm512_add_epi32(SK_TAP(4), SK_TAP(5)), a[6])));
    SK_ALL (t, TAPS) was[t] = a[t];
  }
}

// Marks the keypoints of a chain of L residues for windows of win residues, 2^A <= win <= 2^(A + 1): a residue that is
// the largest of some window that holds it. Sliding maxima and minima by doubling. Fills o.is, uses o.u and o.t;
// returns the number of keypoints.
template <int A> __attribute__((noinline)) int keypoints(int win, const Rows& o, int L) {
  const int nb = (L + 15) / 16, d = win - (1 << A), na = std::max(1, L - win + 1);
  const V low = _mm512_set1_epi32(63), least = _mm512_set1_epi32(INT32_MIN), most = _mm512_set1_epi32(INT32_MAX);
  V n[5], far = _mm512_add_epi32(iota(), _mm512_set1_epi32(d));
  SK_ALL (k, 5) n[k] = least;
  // From the end backwards: t = the largest value of the window that starts here. u = the saliency with the place in
  // its low six bits, so that no two values of a window are equal.
  for (int b = nb - 1; b >= 0; b--) {
    V x = _mm512_ternarylogic_epi32(low, _mm512_add_epi32(iota(), _mm512_set1_epi32(16 * b)),
                                    ldu(o.s + 16 * b + TAPS / 2), 0xca),
      y;
    _mm512_store_si512(o.u + 16 * b, x = _mm512_mask_mov_epi32(least, upto(L - 16 * b), x));
    y = _mm512_max_epi32(x, _mm512_alignr_epi32(n[0], x, 1));
    n[0] = x;
    x = _mm512_max_epi32(y, _mm512_alignr_epi32(n[1], y, 2));
    n[1] = y;
    if (A > 2) {
      y = _mm512_max_epi32(x, _mm512_alignr_epi32(n[2], x, 4));
      n[2] = x;
      x = y;
    }
    y = _mm512_max_epi32(x, _mm512_permutex2var_epi32(x, far, n[4]));
    n[4] = x;
    _mm512_store_si512(o.t + 16 * b, _mm512_mask_mov_epi32(most, upto(na - 16 * b), y));
  }
  int k = 0;
  far = _mm512_add_epi32(iota(), _mm512_set1_epi32(16 - d));
  SK_ALL (k, 5) n[k] = most;
  // Forwards: a residue is a keypoint if the least t of the windows that hold it is its own value.
  for (int b = 0; b < nb; b++) {
    V x = ld(o.t + 16 * b), y = _mm512_min_epi32(x, _mm512_alignr_epi32(x, n[0], 15));
    n[0] = x;
    x = _mm512_min_epi32(y, _mm512_alignr_epi32(y, n[1], 14));
    n[1] = y;
    if (A > 2) {
      y = _mm512_min_epi32(x, _mm512_alignr_epi32(x, n[2], 12));
      n[2] = x;
      x = y;
    }
    y = _mm512_min_epi32(x, _mm512_permutex2var_epi32(n[4], far, x));
    n[4] = x;
    k += __builtin_popcount(o.is[b] = mask_bits(_mm512_cmpeq_epi32_mask(y, ld(o.u + 16 * b))));
  }
  o.is[nb] = 0;
  return k;
}

// The window grows with the length: win + slope * log2(L / knee), the change within -by to by. Widths from 4 to 16
// are handled; the built-in model gives 8 to 12. The keypoints of a wider window are among those of a narrower one.
inline int keypoints(const Model& m, const Front& f, const Rows& o, int L) {
  const int w =
      std::clamp<int>(m.h->win + lrintf(std::clamp(f.slope * dm::log2f(std::max(L, 1) / f.knee), -f.by, f.by)), 4, 32);
  return (w > 8 ? keypoints<3> : keypoints<2>)(w, o, L);
}

// Tokens of the TT keypoints key[0 .. TT), each from the GAP places that start at key - GAP / 2. tok: TT rows of TD
// bytes within -TOP to TOP; lin[r]: the linear part of the bias of token r. G: planes that are read.
template <int G> __attribute__((noinline)) void tokens(const Model& m, const Front& f, const Rows& o,
                                                       const uint16_t* key, int8_t* tok, int32_t* lin) {
  enum { T = TT, W = GAP, Q = pairs(G), N = Q > G - 2 * Q ? Q : G - 2 * Q };

  V a[T][2];
  const uint8_t* p[T];
  const int8_t* w = f.w;
  // Start of the sums: the letter tables of the window times their step (even words: columns 0 to 15, odd words: 16 to
  // 31), the constants of Front::rest, less the paired products of the data.
  SK_ALL (r, T) {
    const long i = key[r] - W / 2;
    p[r] = o.x + 4 * i;
    uint64_t l;
    memcpy(&l, o.aa + i, 8);
    V y = {};
    SK_ALL (j, W) y = _mm512_add_epi16(y, ld(f.tl + 1024 * j + 4 * (l >> 8 * j & 255)));
    SK_ALL (u, 2)
      a[r][u] = _mm512_dpwssd_epi32(_mm512_sub_epi32(ld(f.rest + 16 * u), bc(o.p + i + W - 1)), y,
                                    _mm512_set1_epi32(m.mean[G + 1] << 16 * u));
  }
  // Place by place, a pair of planes and a plain plane in turn. A pair: (x0 + w1) * (x1 + w0) in one dot product.
  for (long j = 0; j < W; j++, w += 128 * G)
    SK_ALL (q, N) {
      V y[6];
      SK_ALL (u, 2) {
        if (q < Q) y[u] = ld(w + 256 * q + 64 * u), y[2 + u] = ld(w + 256 * q + 128 + 64 * u);
        if (2 * Q + q < G) y[4 + u] = ld(w + 128 * (2 * Q + q) + 64 * u);
      }
      SK_ALL (r, T) {
        if (2 * Q + q < G) {
          const V x = bc(p[r] + 4 * j + (2 * Q + q) * LD);
          SK_ALL (u, 2) dots(a[r][u], x, y[4 + u]);
        }
        if (q < Q) {
          const V x0 = bc(p[r] + 4 * j + 2 * q * LD), x1 = bc(p[r] + 4 * j + (2 * q + 1) * LD);
          SK_ALL (u, 2) dots(a[r][u], _mm512_add_epi8(x0, y[2 + u]), _mm512_add_epi8(x1, y[u]));
        }
      }
    }
  SK_ALL (r, T) _mm512_mask_storeu_epi32(lin + r - 15, 0x8000, a[r][1]);  // column 31, the last lane
  // undoes the packing within 128-bit lanes
  const V turn = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
  // Sums to bytes: scaled and shifted by mul and add, rounded, packed with saturation, then held within -TOP to TOP.
  auto out = [&](int r) {
    auto y = [&](int u) {
      return _mm512_cvtps_epi32(
          _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[r][u]), _mm512_load_ps(m.mul + 16 * u), _mm512_load_ps(m.add + 16 * u)));
    };
    return _mm512_packs_epi32(y(0), y(1));
  };
  SK_ALL (r, T / 2)
    _mm512_storeu_si512(tok + 2 * r * TD,
                        _mm512_max_epi8(_mm512_set1_epi8(-TOP),
                                        _mm512_min_epi8(_mm512_set1_epi8(TOP),
                                                        _mm512_permutexvar_epi32(
                                                            turn, _mm512_packs_epi16(out(2 * r), out(2 * r + 1))))));
}
#endif
#if !SS_V3
// Transposes 16 tokens. In: a[k] = tokens k and k + 8 (a is overwritten). Out: one token a lane, z[g] holds their bytes
// 4g to 4g + 3.
SK_IN void turn(V* a, V* z) {
  V b[8];
  SK_ALL (k, 4) {
    b[2 * k] = _mm512_unpacklo_epi32(a[2 * k], a[2 * k + 1]);
    b[2 * k + 1] = _mm512_unpackhi_epi32(a[2 * k], a[2 * k + 1]);
  }
  SK_ALL (k, 2)
    SK_ALL (u, 2) {
      a[4 * k + 2 * u] = _mm512_unpacklo_epi64(b[4 * k + u], b[4 * k + u + 2]);
      a[4 * k + 2 * u + 1] = _mm512_unpackhi_epi64(b[4 * k + u], b[4 * k + u + 2]);
    }
  // Here the 128-bit quarters of a[g] (g < 4) are: tokens 0-3 group g, tokens 0-3 group g + 4, tokens 8-11 group g,
  // tokens 8-11 group g + 4; a[4 + g] holds the same of tokens 4-7 and 12-15.
  const V lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13), hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
  SK_ALL (g, 4) {
    z[g] = _mm512_permutex2var_epi64(a[g], lo, a[4 + g]);
    z[g + 4] = _mm512_permutex2var_epi64(a[g], hi, a[4 + g]);
  }
}

// Tokens that lie side by side are loaded in twos, so after turn() lane k holds token 2k and lane 8 + k token 2k + 1:
// twos() gives the token of each lane, back() puts the lanes in the order of the tokens.
SK_IN V twos() { return _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15); }

SK_IN V back(V x) {
  return _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15), x);
}

// For N x 16 tokens (z: bytes + 128, as turn() leaves them) the centre among FAN with the largest dot product plus bias
// b; n[u] in the order of the tokens. The number of the centre takes the low bits of the score, so that one maximum
// finds it.
template <int N> SK_IN void nearest(const V (*z)[NG], const int8_t* c, const int32_t* b, V* n) {
  const V low = _mm512_set1_epi32(FAN - 1), one = _mm512_set1_epi32(1);
  V k = _mm512_setzero_si512();
  SK_ALL (u, N) n[u] = _mm512_set1_epi32(INT32_MIN);
  for (int i = 0; i < FAN; i += 4, c += 4 * TD) {  // four centres in turn: no dot waits for the one before it
    V a[4][N];
    SK_ALL (j, 4)
      SK_ALL (u, N) a[j][u] = here(bc(b + i + j));
    SK_ALL (g, NG)
      SK_ALL (j, 4) {
        const V w = bc(c + TD * j + 4 * g);
        SK_ALL (u, N) dots(a[j][u], z[u][g], w);
      }
    SK_ALL (j, 4) {
      SK_ALL (u, N) n[u] = _mm512_max_epi32(n[u], _mm512_ternarylogic_epi32(a[j][u], low, k, 0xb8));
      k = _mm512_add_epi32(k, one);
    }
  }
  SK_ALL (u, N) n[u] = back(_mm512_and_si512(n[u], low));
}

// For 32 tokens: lin = the bias, mula * part + adda + lam * squared norm, from its linear part; br = the nearest centre
// of the first level, plus FAN for a token whose score with itself (squared norm + 2 bias) is under weak.
inline void branch(const Model& m, int weak, const int8_t* tok, const int32_t* part, int32_t* lin, uint8_t* br) {
  enum { N = 2 };

  V z[N][NG], n[N];
  __mmask16 out[N];
  SK_ALL (u, N) {
    V a[8], y[NG], sq[2] = {};
    SK_ALL (k, 8) a[k] = ldu(tok + 512 * u + 64 * k);
    turn(a, y);
    SK_ALL (g, NG) {
      z[u][g] = flip(y[g]);
      y[g] = _mm512_abs_epi8(y[g]);
      dpbusd(sq[g % 2], y[g], y[g]);
    }
    const V n2 = back(_mm512_add_epi32(sq[0], sq[1])),
            b = _mm512_add_epi32(
                _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(ldu(part + 16 * u)), _mm512_set1_ps(m.h->mula),
                                                   _mm512_set1_ps(m.h->adda))),
                _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_set1_ps(m.h->lam), _mm512_cvtepi32_ps(n2))));
    _mm512_storeu_si512(lin + 16 * u, b);
    out[u] = _mm512_cmplt_epi32_mask(_mm512_add_epi32(n2, _mm512_add_epi32(b, b)), _mm512_set1_epi32(weak));
  }
  nearest<N>(z, m.c1, m.b1, n);
  SK_ALL (u, N)
    _mm_storeu_si128((__m128i*)(br + 16 * u),
                     _mm512_cvtepi32_epi8(_mm512_mask_add_epi32(n[u], out[u], n[u], _mm512_set1_epi32(FAN))));
}

// Transposes 16 tokens of a cell into z as bytes + 128. The scan multiplies BY groups by pairs (Winograd, IEEE Trans.
// Comput. C-17:693, 1968): for it (no norm) the second group of a pair stays signed. Returns what the bias of a visitor
// (a token that is scanned against a cell) lacks to that of a token in registers; with norm: what the dots add to the
// score of a visitor, and *norm gains the squared norms.
SK_IN V lift(const V* row, V* z, V* norm = nullptr) {
  V a[8], y[NG], sum[2] = {};
  SK_ALL (k, 8) a[k] = row[k];
  turn(a, y);
  SK_ALL (g, NG) {
    const bool second = g < BY && g % 2;
    z[g] = second && !norm ? y[g] : flip(y[g]);
    dpbusd(sum[second], _mm512_set1_epi8(-128), y[g]);
    if (norm) dpbusd(*norm, z[g], y[g]);
  }
  if (norm) {
    *norm = _mm512_sub_epi32(*norm, _mm512_add_epi32(sum[0], sum[1]));
    SK_ALL (g, BY / 2) dpbusd(sum[0], z[2 * g], y[2 * g + 1]);
  }
  return _mm512_sub_epi32(sum[0], sum[1]);
}
#endif
// The scan holds the tokens of a tile against those that visit their cell: one bit a pair, set if the score reaches the
// threshold. Of the tokens that were met, met[n] = the bits, met[MET + n] = number in the block << QB | the visitor of
// the highest bit << VB (both serve as addresses).
#if !SS_V3
// The TILE tokens of a tile, 16 a vector, as lift() lays them, with their biases and numbers.
struct Tile {
  V z[2][NG], bias[2], number[2];
};
#endif
// The tokens that visit a cell.
struct Guests {
  char* row;
  int32_t* bias;
  uint64_t* who;  // part and place << 32 | window of the look
  V *gone, *win;  // gone: the bits that do not count, two vectors a word
  size_t room;
};

// Work that the scan does on its way: the rows, biases and places of the next visitors are prefetched, and the windows
// of the look are copied.
struct Ahead {
  const uint32_t *slot, *last;
  const uint64_t *spot, *end;
  V* to;
  size_t gap;  // from the first halves of the windows to the second
  const char *row, *note, *look;
};

// In the loops of SK_OUT functions four loads come before four stores: a load waits for the addresses of the stores
// before it.
#define SK_OUT static __attribute__((noinline))
typedef uint32_t* __restrict U;
typedef const uint32_t* __restrict CU;
#if !SS_V3
// Numbers (a number = the 64 slots of two tiles) of n cells in a row: tag = first slot of each number, first = first
// number of each cell. home[c] = first slot of cell c | its numbers << 32. Cells are read in fours and whole vectors
// are stored, so both arrays need spare room.
SK_OUT void tags(const uint16_t* cell, size_t n, const uint64_t* home, U tag, U first) {
  const V step = _mm512_slli_epi32(iota(), 6);  // 64 slots a number
  size_t o = 0;
  for (size_t i = 0; i < n; i += 4) {
    uint64_t x[4];
    SK_ALL (u, 4) x[u] = home[cell[i + u]];
    SK_ALL (u, 4) {
      V y = _mm512_add_epi32(_mm512_set1_epi32(x[u]), step);
      first[i + u] = o;
      size_t j = o;
      o += x[u] >> 32;
      while (_mm512_storeu_si512(tag + j, y), __builtin_expect((j += 16) < o, 0))
        y = _mm512_add_epi32(y, _mm512_set1_epi32(32 * TILE));
    }
  }
}

// Of the n cell numbers in cell[], finds those that are greater than d and occur in the list cand[0..NC). Writes (index
// in cell) << 16 | (index in cand) for each to `to` and returns their count. Whole vectors are stored, so `to` needs 16
// spare entries.
SK_OUT uint32_t twins(const uint16_t* cell, int n, int d, const uint16_t* cand, U to) {
  uint32_t k = 0;
  for (int i = 0; i < n; i += 32) {
    const V c = ldu(cell + i);
    const __mmask32 in = _mm512_mask_cmpgt_epu16_mask(_bzhi_u32(~0u, std::min(n - i, 32)), c, _mm512_set1_epi16(d));
    if (!_cvtmask32_u32(in)) continue;
    // x[0] takes matches at even list positions, x[1] at odd ones; -1 = no match, so the AND merges the two.
    V x[2] = {_mm512_set1_epi16(-1), x[0]}, j = _mm512_setzero_si512();
    for (int l = 0; l < NC; l += 2)
      SK_ALL (u, 2)
        x[u] = _mm512_mask_mov_epi16(x[u], _mm512_cmpeq_epi16_mask(c, _mm512_set1_epi16(cand[l + u])), j),
        j = _mm512_sub_epi16(j, _mm512_set1_epi16(-1));
    x[0] = _mm512_and_si512(x[0], x[1]);
    const uint32_t on = _cvtmask32_u32(_mm512_mask_cmpge_epi16_mask(in, x[0], _mm512_setzero_si512()));
    SK_ALL (u, 2) {
      const V y =
          _mm512_or_si512(_mm512_cvtepu16_epi32(u ? _mm512_extracti64x4_epi64(x[0], 1) : _mm512_castsi512_si256(x[0])),
                          _mm512_slli_epi32(_mm512_add_epi32(iota(), _mm512_set1_epi32(i + 16 * u)), 16));
      _mm512_storeu_si512(to + k, _mm512_maskz_compress_epi32(on >> 16 * u, y));
      k += __builtin_popcount(on >> 16 * u & 0xffff);
    }
  }
  return k;
}

// Expands n 64-bit masks k[] into slot numbers: a set bit j of k[i] gives tag[i] + byte j of `byte`. end[i + 1] = slots
// written up to and including mask i. Masks go in fours and stores in whole vectors, so k and tag are read, and slot
// and end written, a little past their ends.
SK_OUT void guests(const uint64_t* k, CU tag, size_t n, V byte, U slot, U end) {
  size_t at = end[0] = 0;
  for (size_t i = 0; i < n; i += 4) {
    V y[4], o[4];
    size_t to[5] = {at};
    SK_ALL (u, 4) {
      y[u] = _mm512_maskz_compress_epi8(k[i + u], byte);
      o[u] = bc(tag + i + u);
      to[u + 1] = to[u] + __builtin_popcountll(k[i + u]);
    }
    SK_ALL (u, 4)
      for (end[i + u + 1] = at = to[u + 1];; y[u] = _mm512_alignr_epi32(y[u], y[u], 4)) {
        _mm512_storeu_si512(slot + to[u], _mm512_add_epi32(o[u], _mm512_cvtepu8_epi32(_mm512_castsi512_si128(y[u]))));
        if (__builtin_expect((to[u] += 16) >= at, 1)) break;
      }
  }
}
#endif
// One entry for strike(): visitor bits that do not count for some tokens of a tile.
struct Item {
  uint32_t word, bits, see;  // index into gone; the bits; index into see of the token mask
  int32_t keep;  // 0 for the first item of a word (starts anew), else all ones
};
#if !SS_V3
// Builds the masks gone[] that scan() removes from its result. For each item, `bits` is set in the lanes (tokens) of
// gone[word] and gone[word + 1] whose bit is set in see[item.see]; items of one word follow each other and accumulate.
SK_OUT void strike(const Item* item, int n, CU see, V* __restrict gone) {
  V y[2] = {};
  for (int i = 0; i < n; i++)
    SK_ALL (u, 2)
      // 0xea = (y & keep) | new. pext picks the 16 bits of vector u: in the packed order of probe() the bits alternate
      // in fours between the two vectors of tokens.
      gone[item[i].word + u] = y[u] = _mm512_ternarylogic_epi32(
          y[u], _mm512_set1_epi32(item[i].keep),
          _mm512_maskz_set1_epi32(_pext_u32(see[item[i].see], 0x0f0f0f0fu << 4 * u), item[i].bits), 0xea);
}
#endif
// Loads two neighbouring 32-bit values with one 64-bit load; the empty asm keeps the compiler from splitting it.
SK_IN uint64_t both(const uint32_t* p) {
  uint64_t x;
  memcpy(&x, p, 8);
  asm("" : "+r"(x));
  return x;
}

// Interleaves 32-bit lanes: a0, b0, a1, b1 and so on, from lanes 0..7 (u = 0) or 8..15 (u = 1) of a and b.
SK_IN V turns(V a, V b, int u) {
  return _mm512_permutex2var_epi32(
      a,
      _mm512_add_epi32(_mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
                       _mm512_set1_epi32(8 * u)),
      b);
}
#if !SS_V3
// Collects for scan() the tokens that visit a cell: the n tokens at slot[], then the cell's own slots from .. to.
// row[s] = the TD bytes of a token; note[s] = bias (low 32 bits) | unit << POSB | place (high 32 bits). Fills g.row,
// g.bias and g.who = (base[unit] + place) | high word of the note << 32. With `look`, the windows of the first LAG
// visitors (8 bytes a place) are prefetched early, as scan() copies them first.
SK_OUT void gather(const uint32_t* slot, size_t n, size_t from, size_t to, const __m256i* row, const uint64_t* note,
                   const uint32_t* base, const char* look, const Guests g) {
  // Splits 16 notes (a, b) into biases and places and stores them at index i of g.
  auto name = [&](size_t i, V a, V b) {
    const V t = evens(a, b, 1), w = _mm512_add_epi32(fetch(base, _mm512_srli_epi32(t, POSB)),
                                                     _mm512_and_si512(t, _mm512_set1_epi32((1 << POSB) - 1)));
    _mm512_storeu_si512(g.bias + i, evens(a, b, 0));
    SK_ALL (u, 2) _mm512_storeu_si512(g.who + i + 8 * u, turns(w, t, u));
  };
  // Two passes, the first WORD visitors and then the rest, so that the prefetch below starts early. g.who holds the raw
  // notes until name() replaces them.
  for (size_t a = 0, e = std::min<size_t>(n, WORD); a < n; a = e, e = n) {
    for (size_t i = a; i < e; i += 2) {
      const uint64_t x = both(slot + i), s = (uint32_t)x, t = x >> 32;
      _mm512_store_si512(g.row + i * TD, _mm512_inserti64x4(_mm512_castsi256_si512(row[s]), row[t], 1));
      _mm_store_ps((float*)(g.who + i), _mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((const __m128i*)(note + s))),
                                                     (const __m64*)(note + t)));
    }
    for (size_t i = a; i < e; i += 16)
      name(i, _mm512_maskz_loadu_epi64(upto(e - i), g.who + i),
           _mm512_maskz_loadu_epi64(upto(e - i) >> 8, g.who + i + 8));
    if (!a && look)
      for (int i = 0; i < LAG; i++) {
        const char* w = look + 8ul * (uint32_t)g.who[i];
        SK_ALL (u, 3) __builtin_prefetch(w + 64 * u - u / 2);  // the three cache lines that a 128-byte window may touch
      }
  }
  for (; from < to; from += 16, n += 16) {
    SK_ALL (u, 8) ((V*)g.row)[n / 2 + u] = ld(row + from + 2 * u);
    name(n, ld(note + from), ld(note + from + 8));
  }
}

// Scores the U x 16 tokens of tile t against the visitors at .. stop of v, WORD visitors a round. Every token gets a
// word with one bit a visitor, the first visitor of the round in the highest bit, set if score plus biases is >= 0.
// Non-zero words go to out[], and to out[MET + ..] goes t.number | first visitor of the round << VB. Ends when out
// reaches `full`; returns the visitor to go on with. W: the windows of the look are copied on the way. `next` carries
// the prefetch and copy state from call to call.
template <int U, bool W> __attribute__((noinline)) size_t scan(const Tile& t, const Guests& v, Ahead& next, size_t at,
                                                               size_t stop, uint32_t*& out, const uint32_t* full) {
  const V zero = _mm512_setzero_si512();
  V z[U][NG], b[U], held[U];
  uint32_t *met = out, was = 0;
  Ahead h = next;
  SK_ALL (u, U) {
    b[u] = t.bias[u];
    held[u] = zero;
    SK_ALL (g, NG) z[u][g] = t.z[u][g];
  }
  // Stores the words of the previous round. It runs one round late, since loads wait for the addresses of the stores
  // before them.
  auto put = [&]()
      __attribute__((always_inline)){SK_ALL (u, U){const __mmask16 k = _mm512_test_epi32_mask(held[u], held[u]);
  _mm512_storeu_si512(met, _mm512_maskz_compress_epi32(k, held[u]));
  _mm512_storeu_si512(met + MET, _mm512_maskz_compress_epi32(k, _mm512_or_si512(t.number[u], _mm512_set1_epi32(was))));
  met += __builtin_popcount(mask_bits(k));
}
};
while (at < stop && met < full) {
  const size_t n = std::min<size_t>(WORD, stop - at);
  const char* x = v.row + at * TD;
  const int32_t *c = v.bias + at, *end = c + n;
  V s[U];
  SK_ALL (u, U) s[u] = zero;
  do {
    // Four visitors; each sum is kept in two accumulators to shorten the dependency chains.
    SK_ALL (r, 4) {
      V a[2][U];
      SK_ALL (u, U) a[0][u] = b[u], a[1][u] = once(bc(c + r));
      for (int g = BY; g < NG; g++)
        SK_ALL (u, U) dots(a[g % 2][u], z[u][g], x + TD * r + 4 * g);
      // The first BY groups are multiplied in pairs, (z0 + w1) * (z1 + w0); the biases made by lift() cancel the extra
      // terms.
      SK_ALL (g, BY / 2) {
        const V w0 = bc(x + TD * r + 8 * g), w1 = bc(x + TD * r + 8 * g + 4);
        SK_ALL (u, U) dots(a[g % 2][u], _mm512_add_epi8(z[u][2 * g], w1), _mm512_add_epi8(z[u][2 * g + 1], w0));
      }
      // Shifts the sign bit of the sum into the word of the round.
      SK_ALL (u, U) s[u] = _mm512_shldi_epi32(s[u], _mm512_add_epi32(a[0][u], a[1][u]), 1);
    }
    x += 4 * TD;
    // Work for later rounds: prefetch row and note of one coming visitor; with W, prefetch the window LAG places ahead
    // and copy one window, its two halves h.gap bytes apart.
    const size_t i = *h.slot++;
    __builtin_prefetch(h.row + i * TD);
    __builtin_prefetch(h.note + 8 * i);
    if (W) {
      const char *w = h.look + 8ul * (uint32_t)h.spot[LAG], *y = h.look + 8ul * (uint32_t)*h.spot++;
      SK_ALL (u, 3) __builtin_prefetch(w + 64 * u - u / 2);
      SK_ALL (u, 2) *(V*)((char*)h.to + u * h.gap) = ldu(y + 64 * u);
      h.to++;
    }
  } while ((c += 4) < end);
  put();
  was = at << VB;
  // Inverted sign bits mark the visitors that pass; a short round is shifted up to the highest bit, and the bits in
  // v.gone are removed.
  SK_ALL (u, U)
    held[u] = _mm512_andnot_si512(v.gone[at / 16 + u], _mm512_sllv_epi32(_mm512_xor_si512(s[u], _mm512_set1_epi32(-1)),
                                                                         _mm512_set1_epi32(WORD - n)));
  at += WORD;
  // The look-ahead pointers may have run past their lists; set them back.
  h.slot = std::min(h.slot, h.last);
  if (h.spot > h.end) h.to -= h.spot - h.end, h.spot = h.end;
}
put();
out = met;
next = h;
return at;
}
#endif
// Settings of probe(), which decides the cells that a query token visits.
struct Visit {
  const uint32_t *size, *wide;  // by cell, two 16-bit words each: tokens held; spread
  int share, most, slope, top;  // share: of the best, Q15; slope: x 2^-16; top: most it rises
};
#if !SS_V3
// Scores 32 query tokens (z: bytes + 128) against the NC cells listed in cand and marks the cells that each visits:
// those whose score, raised by the spread of the cell times `norm`, reaches share x the best + own. This threshold
// rises by slope for what the passing cells hold beyond v.most tokens, by v.top at most. see[spot[k]] gets one bit a
// query (only those in `in`) for cell k; sc: NC vectors of scratch. Returns the best plain score / 4 of each query.
// spot[NC .. 2 NC) is read for prefetching.
inline V probe(const Model& m, const V (*z)[NG], const uint16_t* cand, const Visit& v, V norm, V own, V* sc,
               __mmask32 in, uint32_t* see, const uint32_t* spot, bool odd) {
  V top = _mm512_set1_epi16(INT16_MIN), best = top;
#pragma GCC unroll 2
  for (int k = 0; k < NC; k++) {
    const int d = cand[k];
    const int8_t* c = m.c2 + d * TD;
    V a0 = _mm512_set1_epi32(m.cb[d]), a1 = a0;
    __builtin_prefetch(see + spot[k + NC], 1);
    SK_ALL (g, NG) {
      const V w = bc(c + 4 * g);
      dpbusd(a0, z[0][g], w);
      dpbusd(a1, z[1][g], w);
    }
    // Scores are 16-bit words, a quarter of the dot product; packs_epi32 sets the lane order of the 32 queries, which
    // the bits in see follow.
    const V s = _mm512_packs_epi32(_mm512_srai_epi32(a0, 2), _mm512_srai_epi32(a1, 2));
    top = _mm512_max_epi16(top, s);
    best = _mm512_max_epi16(best, sc[k] = _mm512_adds_epi16(s, _mm512_mulhi_epi16(norm, _mm512_set1_epi32(v.wide[d]))));
  }
  V lo = _mm512_adds_epi16(_mm512_mulhrs_epi16(best, _mm512_set1_epi16(v.share)), own);
  V a[4] = {};
  // Saturating sum of the sizes of the cells that pass the first threshold.
  for (int k = 0; k < NC; k += 4)
    SK_ALL (u, 4)
      a[u] = _mm512_mask_adds_epu16(a[u], _mm512_cmpge_epi16_mask(sc[k + u], lo), a[u],
                                    _mm512_set1_epi32(v.size[cand[k + u]]));
  const V over = _mm512_subs_epu16(_mm512_adds_epu16(_mm512_adds_epu16(a[0], a[1]), _mm512_adds_epu16(a[2], a[3])),
                                   _mm512_set1_epi16(v.most));
  lo = _mm512_adds_epi16(
      lo, _mm512_min_epu16(_mm512_set1_epi16(v.top), _mm512_mulhi_epu16(over, _mm512_set1_epi16(v.slope))));
  // odd: only the 32 bits are written; else 64 bits, the upper half zero.
  if (odd)
    for (int k = 0; k < NC; k++)
      _store_mask32((__mmask32*)(see + spot[k]), _mm512_mask_cmpge_epi16_mask(in, sc[k], lo));
  else
    for (int k = 0; k < NC; k++) {
      const uint64_t x = _cvtmask32_u32(_mm512_mask_cmpge_epi16_mask(in, sc[k], lo));
      memcpy(see + spot[k], &x, 8);
    }
  return top;
}
#endif

// Chaining of hits, 32 pairs of chains side by side; gain and gap cost of a step in the manner of Li, Bioinformatics
// 34:3094 (2018), section 2.1.1. A hit is a 32-bit word: place in the first chain (bits 20..31), place in the second
// (bits 8..19), weight (bits 0..7). NONE fills unused rows.
enum : uint32_t { NONE = ~0u };

// LANES: pairs a block (16-bit words a vector); MOST: hits kept of a pair, so that their sum fits a 16-bit word; NCLS:
// size classes of blocks.
enum { LANES = 32, MOST = 256, NCLS = 16 };

// Parameters of chains(). Diagonals are counted as 4 x (place in first chain - place in second). w0: added to the
// weight of a hit; go: cost of any change of diagonal; ge, cap: cost per unit of change (x 2^-16) and its limit; wide,
// shift: gain = value x min(step, wide) >> shift; skip: cost per residue of step beyond wide (x 2^-16); look: earlier
// hits that are tried; least: lowest score that singles() and chained() record; over: cost of stepping over a likely
// insert, added to the change of diagonal.
struct Costs {
  int w0, go, ge, skip, wide, shift, look, least, cap, over;
  const uint32_t* hole;  // by chain number: end | 4 x length << 16 of a likely insert
};

// Output list of pairs: a, b = the two chains; s = score | hits << 16; first, last = first and last hit of the best
// chain of hits, place in a << 16 | place in b; n = pairs so far. Whole vectors are stored behind n.
struct Found {
  uint32_t *a, *b, *s, *first, *last;
  size_t n;
};

// Sorting network for n rows by merge exchange (Batcher, AFIPS 32:307, 1968; Knuth, TAOCP 3, 5.2.2 M). Writes the two
// row numbers of every comparison to o and returns the number of comparisons.
inline int network(int n, uint8_t* o) {
  int t = 1, k = 0;
  while (t < n) t *= 2;
  for (int p = t / 2; p > 0; p /= 2)
    for (int q = t / 2, r = 0, d = p;; d = q - p, q /= 2, r = p) {
      for (int i = 0; i + d < n; i++)
        if ((i & p) == r) o[k++] = i, o[k++] = i + d;
      if (q == p) break;
    }
  return k / 2;
}

// Packs two vectors of 32-bit values into 16-bit words; within each 128 bits four words of a precede four of b.
SK_IN V words(V a, V b) { return _mm512_packus_epi32(a, b); }

// Writes the records of the lanes in `on`, compressed: x = lo (second chain) | hit << bits | hi (first chain) << 32 +
// bits. With bits > 16 the first chain does not fit and is also written to a. Returns the number of records.
SK_IN int wait(__mmask16 on, V hi, V lo, V hit, int bits, uint32_t* a, uint64_t* x) {
  const V p = _mm512_maskz_compress_epi32(on, _mm512_or_si512(lo, _mm512_sll_epi32(hit, _mm_cvtsi32_si128(bits)))),
          q = _mm512_maskz_compress_epi32(on, _mm512_or_si512(_mm512_srl_epi32(hit, _mm_cvtsi32_si128(32 - bits)),
                                                              _mm512_sll_epi32(hi, _mm_cvtsi32_si128(bits))));
  if (bits > 16) _mm512_storeu_si512(a, _mm512_maskz_compress_epi32(on, hi));
  SK_ALL (u, 2) _mm512_storeu_si512(x + 8 * u, turns(p, q, u));
  return __builtin_popcount(mask_bits(on));
}

// Numbers the hits within each pair, for the k records of one chain (low[i] = the other chain): row[i] = earlier hits
// of the same pair. at[] must be zero on entry and ends as the number of hits of each pair. The assembly does what the
// scalar loop below does; its form affects speed only.
SK_OUT void number(CU low, size_t k, U at, U row) {
  size_t i = 0;
#if !__SANITIZE_ADDRESS__ && !SS_128
  for (; i + 4 <= k; i += 4) {
    const uint64_t w[2] = {both(low + i), both(low + i + 2)};
    __m128i r;
    SK_ALL (j, 4) {
      uint32_t& c = at[uint32_t(w[j / 2] >> 32 * (j % 2))];
      if (j) asm("vpinsrd %2, %1, %0, %0; incl %1" : "+v"(r), "+m"(c) : "n"(j));
      else asm("vmovd %1, %0; incl %1" : "=v"(r), "+m"(c));
    }
    _mm_store_si128((__m128i*)(row + i), r);
  }
#endif
  for (; i < k; i++) row[i] = at[low[i]]++;
}
#if !SS_V3
// Extracts the first record of every pair (row == 0): fb = other chain, fh = hit; returns the number of pairs. row[]
// then becomes an offset in words, min(row, MOST - 1) x LANES, so that beyond MOST hits the last row is overwritten.
SK_OUT int firsts(CU low, CU hit, U row, int k, U fb, U fh) {
  int n = 0;
  for (int i = 0; i < k; i += 16) {
    const V r = ld(row + i);
    const __mmask16 f = _mm512_mask_cmpeq_epi32_mask(upto(k - i), r, _mm512_setzero_si512());
    _mm512_storeu_si512(fb + n, _mm512_maskz_compress_epi32(f, ld(low + i)));
    _mm512_storeu_si512(fh + n, _mm512_maskz_compress_epi32(f, ld(hit + i)));
    n += __builtin_popcount(mask_bits(f));
    _mm512_store_si512(row + i, _mm512_slli_epi32(_mm512_min_epu32(r, _mm512_set1_epi32(MOST - 1)), 5));
  }
  return n;
}

// Handles the n pairs of chain a by their number of hits at[b]. A pair with one hit is recorded in o if its weight plus
// w0 reaches c.least; pairs with more hits go to more (chain) and many (hits). Returns the number of the latter.
SK_OUT int singles(uint32_t a, CU fb, CU fh, int n, CU at, const Costs& c, U more, U many, Found& o) {
  const V byte = _mm512_set1_epi32(255), one = _mm512_set1_epi32(1), least = _mm512_set1_epi32(c.least - c.w0),
          add = _mm512_set1_epi32(c.w0 + (1 << 16));
  const Found f = o;
  size_t k = o.n;
  int nm = 0;
  for (int i = 0; i < n; i += 16) {
    const __mmask16 in = upto(n - i);
    const V b = _mm512_maskz_load_epi32(in, fb + i), v = fetch(at, b), x = ld(fh + i);
    const __mmask16 m = _mm512_mask_cmpgt_epu32_mask(in, v, one),
                    s = _mm512_mask_cmpge_epi32_mask(_mm512_mask_cmpeq_epi32_mask(in, v, one),
                                                     _mm512_and_si512(x, byte), least);
    const V h = _mm512_maskz_compress_epi32(s, x);
    // 0xca selects by mask: place in the second chain in the low 12 bits, place in the first from bit 16 on.
    const V p = _mm512_ternarylogic_epi32(_mm512_set1_epi32(4095), _mm512_srli_epi32(h, 8),
                                          _mm512_slli_epi32(_mm512_srli_epi32(h, 20), 16), 0xca);
    _mm512_storeu_si512(f.a + k, _mm512_set1_epi32(a));
    _mm512_storeu_si512(f.b + k, _mm512_maskz_compress_epi32(s, b));
    _mm512_storeu_si512(f.s + k, _mm512_add_epi32(_mm512_and_si512(h, byte), add));
    _mm512_storeu_si512(f.first + k, p);
    _mm512_storeu_si512(f.last + k, p);
    k += __builtin_popcount(mask_bits(s));
    _mm512_storeu_si512(more + nm, _mm512_maskz_compress_epi32(m, b));
    _mm512_storeu_si512(many + nm, _mm512_maskz_compress_epi32(m, v));
    nm += __builtin_popcount(mask_bits(m));
  }
  o.n = k;
  return nm;
}
#endif

// Size class of a pair by its hits less one: twice the exponent plus the first mantissa bit of that number as a float.
struct Sizes {
  uint8_t of[MOST];
};

constexpr Sizes sizes() {
  Sizes s{};
  for (int k = 1; k < MOST; k++) {
    int e = 0;
    while (k >> e + 1) e++;
    s.of[k] = 2 * e + (e ? k >> e - 1 & 1 : 0);
  }
  return s;
}

inline constexpr Sizes SIZES = sizes();

// Rows (hits of a pair) of a block of class y: 2 for the first two classes, then 3, 4, 6, 8, 12 and so on up to MOST.
constexpr uint32_t rows_of(int y) { return y < 2 ? 2 : (3 + y % 2 << y / 2) / 2; }

// Writes every hit to its place: buf[at[low[i]] + row[i]] = hit[i]; at: the seats of the pairs, row from firsts(). The
// assembly does what the scalar loop below does; its form affects speed only.
SK_OUT void spread(CU low, CU row, CU hit, size_t k, CU at, U buf) {
  size_t i = 0;
#if !__SANITIZE_ADDRESS__ && !SS_128
  for (; i + 4 <= k; i += 4) {
    const uint64_t l[2] = {both(low + i), both(low + i + 2)}, r[2] = {both(row + i), both(row + i + 2)};
    const __m128i h = _mm_load_si128((const __m128i*)(hit + i));
    SK_ALL (j, 4) {
      uint32_t& x = buf[at[uint32_t(l[j / 2] >> 32 * (j % 2))] + uint32_t(r[j / 2] >> 32 * (j % 2))];
      if (j) asm("vpextrd %2, %1, %0" : "=m"(x) : "v"(h), "n"(j));
      else asm("vmovd %1, %0" : "=m"(x) : "v"(h));
    }
  }
#endif
  for (; i < k; i++) buf[at[low[i]] + row[i]] = hit[i];
}

// Clears at[] for the chains in fb[0..n). It goes by twos: with odd n, fb[n] is read and its entry cleared too.
SK_OUT void wipe(CU fb, size_t n, U at) {
  for (size_t i = 0; i < n; i += 2) {
    const uint64_t x = both(fb + i);
    at[(uint32_t)x] = at[x >> 32] = 0;
  }
}
#if !SS_V3
// Finds the best chain of hits for every pair of a block. h: m rows of LANES hits (two vectors a row, one lane a pair);
// net, nn: the sorting network for m rows; who: four vectors of first chain << 32 | second chain; w: scratch of 7 m
// vectors; o: the five arrays of Found, LANES words each, one entry a lane. Two hits may also be joined as if the likely
// insert of either chain were cut out, at the cost c.over.
inline void chains(V* h, int m, const uint8_t* net, int nn, const V* who, const Costs& c, V* w, uint32_t* o) {
  const V low = _mm512_set1_epi32(4095), byte = _mm512_set1_epi32(255), w0 = _mm512_set1_epi16(c.w0),
          go = _mm512_set1_epi16(c.go), ge = _mm512_set1_epi16(c.ge), skip = _mm512_set1_epi16(c.skip),
          wide = _mm512_set1_epi16(c.wide), cap = _mm512_set1_epi16(c.cap), zero = _mm512_setzero_si512(),
          one = _mm512_set1_epi16(1), none = _mm512_set1_epi32(NONE), over = _mm512_set1_epi16(c.over);
  const __m128i shift = _mm_cvtsi32_si128(c.shift);
  // Sort the hits of every lane in rising order, that is by place in the first chain; NONE goes last.
  for (int k = 0; k < nn; k++) {
    V *x = h + 2 * net[2 * k], *y = h + 2 * net[2 * k + 1];
    SK_ALL (u, 2) {
      const V p = x[u], q = y[u];
      x[u] = _mm512_min_epu32(p, q);
      y[u] = _mm512_max_epu32(p, q);
    }
  }
  // End and 4 x length of the likely insert of the second (s = 0) and the first chain (s = 1), as 16-bit words.
  V end[2], len[2];
  SK_ALL (s, 2) {
    V x[2];
    SK_ALL (u, 2)
      x[u] = _mm512_mask_i32gather_epi32(zero, _mm512_cmpneq_epi32_mask(h[u], none),
                                         evens(who[2 * u], who[2 * u + 1], s), c.hole, 4);
    end[s] = words(_mm512_and_si512(x[0], low), _mm512_and_si512(x[1], low));
    len[s] = words(_mm512_srli_epi32(x[0], 16), _mm512_srli_epi32(x[1], 16));
  }
  V best = _mm512_set1_epi16(-1), fa = zero, fb = zero, la = zero, lb = zero, count = zero;
  // Dynamic programming over the rows; it ends at the first row without a hit in any lane.
  for (int y = 0; y < m; y++) {
    const V h0 = h[2 * y], h1 = h[2 * y + 1];
    const __mmask32 is =
        _mm512_cmpneq_epi16_mask(_mm512_packs_epi32(_mm512_xor_si512(h0, none), _mm512_xor_si512(h1, none)), zero);
    if (!_cvtmask32_u32(is)) break;
    // pa, pb: places in the two chains; v: value of the hit; dg: diagonal x 4; d2: the same with the inserts removed.
    const V pa = words(_mm512_srli_epi32(h0, 20), _mm512_srli_epi32(h1, 20)),
            pb = words(_mm512_and_si512(_mm512_srli_epi32(h0, 8), low),
                       _mm512_and_si512(_mm512_srli_epi32(h1, 8), low));
    const V v = _mm512_add_epi16(words(_mm512_and_si512(h0, byte), _mm512_and_si512(h1, byte)), w0),
            dg = _mm512_slli_epi16(_mm512_sub_epi16(pa, pb), 2);
    const V d1 = _mm512_mask_sub_epi16(dg, _mm512_cmpge_epi16_mask(pa, end[1]), dg, len[1]),
            d2 = _mm512_mask_add_epi16(d1, _mm512_cmpge_epi16_mask(pb, end[0]), d1, len[0]);
    // a predecessor must beat the hit alone; ties: the nearest
    V val = v, sa = pa, sb = pb, top = _mm512_add_epi16(v, one);
    for (int l = std::max(0, y - c.look); l < y; l++) {
      const V* p = w + 7 * l;
      // mn: step in residues, which must be positive in both chains; dd: change of diagonal, plain or over the
      // inserts.
      const V mn = _mm512_min_epi16(_mm512_sub_epi16(pa, p[0]), _mm512_sub_epi16(pb, p[1]));
      const V dd = _mm512_min_epu16(_mm512_abs_epi16(_mm512_sub_epi16(dg, p[2])),
                                    _mm512_adds_epu16(_mm512_abs_epi16(_mm512_sub_epi16(d2, p[6])), over));
      const V gain = _mm512_srl_epi16(_mm512_mullo_epi16(v, _mm512_min_epu16(mn, wide)), shift);
      V cost = _mm512_add_epi16(_mm512_min_epu16(cap, _mm512_mulhi_epu16(dd, ge)),
                                _mm512_mulhi_epu16(_mm512_subs_epu16(mn, wide), skip));
      cost = _mm512_mask_add_epi16(cost, _mm512_test_epi16_mask(dd, dd), cost, go);
      const V x = _mm512_maskz_adds_epi16(_mm512_cmpgt_epi16_mask(mn, zero), p[3], _mm512_sub_epi16(gain, cost));
      const __mmask32 k = _mm512_cmpge_epi16_mask(x, top);
      val = _mm512_max_epi16(val, x);
      top = _mm512_max_epi16(top, x);
      sa = _mm512_mask_mov_epi16(sa, k, p[4]);
      sb = _mm512_mask_mov_epi16(sb, k, p[5]);
    }
    // Row of w: places, diagonal, best score ending here, start of that chain in both chains, diagonal without
    // inserts.
    V* p = w + 7 * y;
    p[0] = pa;
    p[1] = pb;
    p[2] = dg;
    p[3] = val;
    p[4] = sa;
    p[5] = sb;
    p[6] = d2;
    // Keep the best chain of the lane so far, with its first and last hit, and count the hits.
    const __mmask32 k = _mm512_mask_cmpgt_epi16_mask(is, val, best);
    best = _mm512_mask_mov_epi16(best, k, val);
    fa = _mm512_mask_mov_epi16(fa, k, sa);
    fb = _mm512_mask_mov_epi16(fb, k, sb);
    la = _mm512_mask_mov_epi16(la, k, pa);
    lb = _mm512_mask_mov_epi16(lb, k, pb);
    count = _mm512_mask_add_epi16(count, is, count, one);
  }
  // unpacklo/unpackhi undo the lane order of words(): half u belongs to vector u of a row and to who[2u], who[2u +
  // 1].
  SK_ALL (u, 2) {
    auto half = [&](V x, V y) { return u ? _mm512_unpackhi_epi16(x, y) : _mm512_unpacklo_epi16(x, y); };
    const V x[5] = {evens(who[2 * u], who[2 * u + 1], 1), evens(who[2 * u], who[2 * u + 1], 0), half(best, count),
                    half(fb, fa), half(lb, la)};
    SK_ALL (k, 5) _mm512_storeu_si512(o + LANES * k + 16 * u, x[k]);
  }
}
#else
// The forms of these kernels on 256-bit vectors.
#include "seeds2.h"
using s2::Tile;
using s2::tags;
using s2::firsts;
using s2::singles;
#endif
}

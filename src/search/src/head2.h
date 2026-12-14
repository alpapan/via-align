// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// head2.h: a second encoded row for every residue, kept until the last score, and the sums of products of such rows
// along a line.
// A row is D signed bytes h, made from the planes of the encoder (enc.cpp) and the letters around the residue, directly
// and through a hidden layer (ReLU). A pair has two scores, sums of +h h' or -h h' over the columns; each group of four
// columns has its own scale in either. Residues cut out by the mask have rows of zeros. vpdpbusd needs one unsigned
// operand: h ^ 128 = 128 + h, h ^ 127 = 127 - h; what the constant adds is subtracted. weights/h2.bin: Head, a layer
// for every 64 hidden numbers, then the layer of the rows. A layer: 128 x (tap, plane) of the words read (word: four
// bytes of a residue in a plane; tap: offset along the chain) | start, factor of the letters, shift: int32 [W] each |
// letters: int16 [tap][22][32 or 64] | weights: int8 [word][W / 16, or 1][16 columns][4], the hidden words last. W:
// columns in whole sixteens.

#pragma once
#include "common.h"
#include "planes.h"
#include "simd.h"
#ifdef S128_SSE2
#include "s2_more.h"
#endif

namespace h2 {
typedef __m512i I;  // a vector of 512 bits

enum {
  MINB = 4,  // least length of a block, in pairs
  MID = 64,  // middle of the seven-bit range of a plane byte
  MOST_TAP = 16,  // residues of padding for taps past the ends of a chain
  OUTSIDE = 21,  // letter code of a position where there is no residue
  MOST_IN = 128,  // most words of planes that a layer reads
  MOST_H = 512,  // most hidden numbers
  SLACK = 512,  // bytes that may be read or written behind a chain
  HALF = 320 * (OUTSIDE + 1)  // bytes of letter tables for 32 columns: 5 taps x 22 x 64
};

// Header of h2.bin. D: bytes of a row (24); planes: encoder planes read, those of z and one of a; H:
// hidden numbers (a multiple of 64); reach: taps of the letters on either side (0 to 2); n: words of planes read by a
// hidden layer and by the layer of the rows; thin: further words that only the first sixteen columns of the rows read,
// as then the hidden words too. unit: scale of each group of four columns in the two scores; flip: a byte per column,
// for its sign.
struct Head {
  char magic[4];
  int32_t D, planes, H, reach, n[2], thin;
  float unit[2][8];
  uint8_t flip[32];
};

// One layer. n: words read by all columns; thin: words read by the first sixteen alone; in: byte offset of each word, 4
// * tap + M.l * plane; c: start, factor of the letters, shift, W int32 each (fans() appends twice the start); e: letter
// tables; w: weights.
struct Layer {
  int n, thin, in[MOST_IN];
  const int32_t* c;
  const char* e;
  const int8_t* w;
};

// The model as loaded. y: the hidden layers, then the layer of the rows at index H / 64; l: bytes from plane to plane;
// back: 0.5 / the factor c given to init(); unit, flip: those of Head repeated as rows lying end to end need them;
// turn: byte permutation that undoes the packing; fan[0 .. fans): byte offsets of the planes that all layers read at
// the taps -T .. T; v3: result of v3::init() in the build on 256-bit vectors.
struct Model {
  Head h;
  Layer y[MOST_H / 64 + 1];
  long l;
  float back, unit[2][64];
  uint8_t turn[64], flip[256];
  int T, fans, fan[MOST_IN];
  bool v3;
};

static Model M;

static inline I ld(const void* p) { return _mm512_loadu_si512(p); }

static inline void st(void* p, I x) { _mm512_storeu_si512(p, x); }

static inline I all(int x) { return _mm512_set1_epi32(x); }

static inline I add(I a, I b) { return _mm512_add_epi32(a, b); }

static inline I sub(I a, I b) { return _mm512_sub_epi32(a, b); }

// s + sums of four products of unsigned bytes of a and signed bytes of b per 32-bit lane. Passed and returned by value
// so that arrays of sums stay in registers.
static inline I dot(I s, I a, I b) {
  dpbusd(s, a, b);
  return s;
}

// s + sums of two products of signed 16-bit numbers per 32-bit lane.
static inline I dot2(I s, I a, I b) {
  dpwssd(s, a, b);
  return s;
}
#if SS_V3
#include "head2_v3.h"  // twin on 256-bit vectors
#endif

// Where the weights beside tap 0 are small, the words at opposite taps are taken in pairs (Winograd, IEEE Trans Comput
// C-17:693, 1968, eq. 2, as in lnet_k.h): one product and two sums of bytes serve two words. Finds the planes that
// every layer reads at all taps -T .. T, T = 2 (a fan), lists them in M.fan, and lays the constants and weights of all
// layers out anew in fresh memory, fans first.
static inline void fans() {
  const Head& h = M.h;
  Layer* const z = M.y + h.H / 64;
  auto G = [&](const Layer& y) { return &y == z ? (h.D + 15) / 16 : 4; };  // groups of sixteen columns of a layer
  // index of offset `in` among the words of y; n + thin if absent
  auto at = [&](const Layer& y, int in) { return int(std::find(y.in, y.in + y.n + y.thin, in) - y.in); };
  // weights of word j of y
  auto of = [&](const Layer& y, int j) { return y.w + 64 * (j < y.n ? G(y) * j : G(y) * y.n + j - y.n); };
  M.T = 2;
  {
    for (int g = 0; g < h.planes; g++) {
      bool ok = true;
      for (Layer* y = M.y; y <= z; y++)
        for (int t = -M.T; t <= M.T && ok; t++) {
          const int j = at(*y, g * M.l + 4 * t);
          ok = t && y->thin ? j >= y->n && j < y->n + y->thin : j < y->n;
          // Weights at the side taps must lie in -64 .. 63, so that byte + weight stays within a byte.
          for (int b = 0; ok && t && b < 64 * (y->thin ? 1 : G(*y)); b++) ok = uint8_t(of(*y, j)[b] + MID) < 128;
          // For fir(): the sum of the weights at taps 0 and -1 must fit a signed byte.
          for (int b = 0; ok && !t && y < z && b < 256; b++)
            ok = unsigned(of(*y, j)[b] + of(*y, at(*y, g * M.l - 4))[b] + 128) < 256;
        }
      if (ok) M.fan[M.fans++] = g * M.l;
    }
  }
  const int T = M.T;
  for (Layer* y = M.y; y <= z; y++) {
    const int W = 16 * G(*y), rest = y == z ? h.H * 16 : 0;
    Layer u = *y;
    bool gone[MOST_IN] = {};
    int32_t* c = (int32_t*)aligned_alloc(64, 16 * W + 8 * W * MOST_IN + rest);
    int8_t* w = (int8_t*)(c + 4 * W);
    memcpy(c, y->c, 12 * W);
    u.c = c;
    u.w = w;
    u.n = u.thin = 0;
    for (int k = 0; k < W; k++) c[3 * W + k] = 2 * c[k];  // fourth array: twice the start, for fir()
    // Weights of fan g at tap t for column group k; marks the word as laid out.
    auto tap = [&](int g, int t, int k) {
      const int j = at(*y, M.fan[g] + 4 * t);
      gone[j] = true;
      return of(*y, j) + 64 * k;
    };
    // Taps -t and t as a pair, their weights shifted by -MID and +MID; the product of the two shifted weights, plus MID
    // * MID, is taken off the start.
    auto pair = [&](int g, int t, int k) {
      for (int b = 0; b < 64; b++)
        w[b] = tap(g, -t, k)[b] - MID, w[64 + b] = tap(g, t, k)[b] + MID,
        c[16 * k + b / 4] -= w[b] * w[64 + b] + MID * MID;
      w += 128;
    };
    // A single tap; more: the weights of tap t - 1 are added, for the sums of taps in fir().
    auto one = [&](int g, int t, int k, int more) {
      for (int b = 0; b < 64; b++) *w++ = tap(g, t, k)[b] + (more ? tap(g, t - 1, k)[b] : 0);
    };
    // The hidden layers are laid out in two halves of 32 columns, in the order in which fir() reads them.
    const int halves = 1 + (y < z);
    for (int h = 0; h < halves; h++) {
      for (int g = 0; g < M.fans; g++) {
        if (halves == 1)
          for (int k = 0; k < W / 16; k++) {
            const bool far = !k || !y->thin;
            if (far) pair(g, T, k);
            one(g, 0, k, 0);
            if (far) pair(g, 1, k);
          }
        else
          for (int o = 0; o < 12; o++) {
            const int k = 2 * h + o % 2;
            o < 2 || o / 2 == 4 ? pair(g, 1 + o / 8, k) : o < 8 ? one(g, (o & 6) - 4, k, o > 3) : one(g, 0, k, 0);
          }
      }
      // The words outside the fans follow, in their old order.
      for (int j = 0; j < y->n + y->thin; j++)
        if (!gone[j]) {
          const int n = j < y->n ? 4 * W / halves : 64;
          memcpy(w, of(*y, j) + n * h, n);
          w += n;
          if (!h) u.in[u.n + u.thin] = y->in[j], (j < y->n ? u.n : u.thin)++;
        }
    }
    // Last the weights of the hidden words (layer of the rows only).
    for (int b = 0; b < rest; b++) *w++ = of(*y, y->n + y->thin)[b];
    *y = u;
  }
}

// Loads the model from the n bytes of h2.bin at p into M; the run fails if its head or size is wrong. c: what a is
// multiplied by in the last plane; most: residues of the longest chain. Returns whether the file was made for the ZG +
// 1 planes of the encoder.
static inline bool init(const void* p, size_t n, int c, int most) {
  const Head& h = M.h;
  if (p) memcpy(&M.h, p, std::min(n, sizeof h));
  const char* q = (const char*)p + sizeof h;
  M.l = 64 * (((most + 15) / 16 + 4) | 1);  // 4 bytes a residue plus room, an odd number of cache lines
  bool ok = n >= sizeof h && !memcmp(p, "H2B3", 4) && !(h.D - 8 & ~24) && (h.D > 8 || !h.H) && !(h.H & 63) &&
            (unsigned)h.H <= MOST_H && (unsigned)h.reach <= 2 && std::max(h.n[0], h.n[1] + h.thin) <= MOST_IN;
  for (int k = 0; ok && k <= h.H / 64; k++) {
    const bool last = k == h.H / 64;
    const int W = last ? h.D + 15 & ~15 : 64;
    Layer& y = M.y[k];
    y.n = h.n[last];
    y.thin = last * h.thin;
    for (int j = 0; j < MOST_IN; j++) y.in[j] = 4 * (int8_t)q[2 * j] + M.l * q[2 * j + 1];
    y.c = (const int32_t*)(q += 2 * MOST_IN);
    y.e = q += 12 * W;
    y.w = (const int8_t*)(q += (2 * h.reach + 1) * (OUTSIDE + 1) * (last ? 64 : 128));
    q += y.n * 4 * W + last * (64 * h.thin + 16 * h.H);
  }
  if (!ok || q > (const char*)p + n) run_fail("model", "no h2.bin that fits");
  // The letter tables are copied to a fixed shape: always five taps (absent ones zero), in halves of 32 columns, HALF
  // bytes each, 64 bytes per tap and letter.
  for (int k = 0, n = (2 * h.reach + 1) * (OUTSIDE + 1); k <= h.H / 64; k++) {
    const int V = 1 + (k < h.H / 64);
    char* e = (char*)memset(aligned_alloc(64, 2 * HALF), 0, 2 * HALF);
    for (int j = 0; j < V * n; j++)
      memcpy(e + j % V * HALF + 64 * (j / V + (2 - h.reach) * (OUTSIDE + 1)), M.y[k].e + 64 * j, 64);
    M.y[k].e = e;
  }
  M.back = 0.5f / c;
  M.T = M.fans = 0;
#if SS_V3
  M.v3 = v3::init();
#endif
  if (!M.v3) fans();
  for (int o = 0; o < 256; o++) M.flip[o] = h.flip[o % h.D];
  for (int o = 0; o < 64; o++) {
    const int c = o % h.D, j = c & 15, k = o / h.D * 2 + (c >> 4);
    M.turn[o] = 16 * (j >> 2) + 4 * k + (j & 3);  // where the packing leaves byte o of the output
    for (int u : {0, 1}) M.unit[u][o] = h.unit[u][4 * o % h.D / 4];
  }
  return h.planes == ZG + 1;
}

// Adds one word of each of R residues, STEP bytes apart, to the first N of the G sums (sixteen columns each) of that
// residue, and moves w past its weights. STEP 32: hidden numbers stored two residues a vector, as fir() writes them.
template <int R, int G, int N, int STEP>
__attribute__((always_inline)) static inline void word(I* s, const int8_t*& w, const uint8_t* x) {
  I v[N];
#pragma GCC unroll 4
  for (int k = 0; k < N; k++) v[k] = ld(w + 64 * k);
  w += 64 * N;
#pragma GCC unroll 8
  for (int r = 0; r < R; r++) {
    const I u = all(*(const int32_t*)(x + (STEP == 32 ? (r + 1) / 2 * 64 + (~r & 1) * 8 : r * STEP)));
#pragma GCC unroll 4
    for (int k = 0; k < N; k++) s[r * G + k] = dot(s[r * G + k], u, v[k]);
  }
}

// Adds the taps -T .. T of one fan plane (p: word of the first residue) to the sums of R residues. Opposite taps go as
// pairs into the first N column groups only, tap 0 alone into all G; the weights are read in the order of fans().
template <int R, int G, int N, int T>
__attribute__((always_inline)) static inline void fan(I* s, const int8_t*& w, const uint8_t* p) {
  I x[R + 2 * T];
#pragma GCC unroll 12
  for (int r = 0; r < R + 2 * T; r++) x[r] = all(((const int32_t*)p)[r - T]);
  auto pair = [&](int k, int a, int b) __attribute__((always_inline)) {
    const I u = ld(w), v = ld(w + 64);
    w += 128;
#pragma GCC unroll 8
    for (int r = 0; r < R; r++)
      s[r * G + k] = dot(s[r * G + k], _mm512_add_epi8(x[r + a], v), _mm512_add_epi8(x[r + b], u));
  };
  auto one = [&](int k, int a) __attribute__((always_inline)) {
    const I u = ld(w);
    w += 64;
#pragma GCC unroll 8
    for (int r = 0; r < R; r++) s[r * G + k] = dot(s[r * G + k], x[r + a], u);
  };
#pragma GCC unroll 4
  for (int k = 0; k < G; k++) {
    if (k < N) pair(k, 0, 2 * T);
    one(k, T);
    if (k < N) pair(k, 1, 3);
  }
}

// Sums the letter tables e under the five taps round a residue into t, V halves of 32 columns. a: bytes of 8 x letter.
// One 8-byte load from a - 2 fetches all letters, as small loads take the slots of wide ones.
template <int V = 1>
__attribute__((always_inline)) static inline void five(I* t, const char* e, const uint8_t* a) {
  uint64_t q;
  memcpy(&q, a - 2, 8);
#pragma GCC unroll 2
  for (int v = 0; v < V; v++, e += HALF) {
    auto at = [&](int k) { return e + HALF / 5 * k + 8 * (q >> 8 * k & 255); };
    auto of = [&](int k) { return ld(at(k)); };
    t[v] = _mm512_add_epi16(_mm512_add_epi16(_mm512_add_epi16(of(0), of(1)), _mm512_add_epi16(of(3), of(4))), of(2));
  }
}

// Computes D columns of the residues [0, L). F: the T of the fans; p: the words of the
// planes, with neutral ones around the chain; at: letters, 8 x letter; less: per residue, what the products of pairs
// add beyond the wanted sum; hid: the hidden numbers; ask .. end: memory to be prefetched meanwhile. A turn handles R
// residues, each with G sums of sixteen columns.
template <int D, int F>
__attribute__((noinline)) static void layer(const Layer& y, const uint8_t* p, const uint8_t* at, const int32_t* less,
                                            int L, const uint8_t* hid, int8_t* out, const char* ask, const char* end) {
  enum { R = 8, G = (D + 15) / 16, V = (G + 1) / 2 };

  // by: bytes by which out moves per stored vector
  const int H = M.h.H, by = 2 * M.h.D, n = M.fans, some = std::min<int>(R, n);
  const I T = ld(M.turn);
  const int32_t* const c = y.c;
  const long l = M.l;
  for (int i = 0; i < L; i += R) {
    I s[R * G], t[R * V];
    const int8_t* w = y.w;
    for (int k = 0; k < 4 && ask < end; k++, ask += 64) line_ahead(ask);
    for (int j = some; j < R; j++) five<V>(t + V * j, y.e, at + i + j);
    // The sums begin at the start values, less the surplus of the pairs.
#pragma GCC unroll 24
    for (int k = 0; k < R * G; k++) {
      s[k] = ld(c + 16 * (k % G));
      if (!(k & 1)) s[k] = sub(s[k], all(less[i + k / G]));
    }
    auto first = [&](int j) __attribute__((always_inline)) {
      fan<R, G, 1, F>(s, w, p + 4 * i + M.fan[j]);
    };
    // The letter lookups are interleaved with the first words, where load slots are spare.
    for (int j = 0; j < some; j++) five<V>(t + V * j, y.e, at + i + j), first(j);
    for (int j = some; j < n; j++) first(j);
    // Letters times their factor, then the words outside the fans, the thin words and the hidden words.
#pragma GCC unroll 24
    for (int k = 0; k < R * G; k++) s[k] = dot2(s[k], ld(c + 16 * (G + k % G)), t[k / G * V + k % G / 2]);
    for (int j = 0; j < y.n; j++) word<R, G, G, 4>(s, w, p + 4 * i + y.in[j]);
    for (int j = y.n; j < y.n + y.thin; j++) word<R, G, 1, 4>(s, w, p + 4 * i + y.in[j]);
    for (int j = 0; j < H; j += 4)
      word<R, G, 1, 32>(s, w, hid + (j >> 6) * 16 * l + ((j & 8) * l + 32 * i + (j & 52)));
    // Shift down and saturate to signed bytes, permuted into column order.
#pragma GCC unroll 8
    for (int k = 0; k < R * G; k += 4, out += by) {
      auto down = [&](int j) { return _mm512_srav_epi32(s[j], ld(c + 16 * (2 * G + j % G))); };
      auto two = [&](int j) { return _mm512_packs_epi32(down(j), down(j + 1)); };
      st(out, _mm512_permutexvar_epi8(T, _mm512_packs_epi16(two(k), two(k + 2))));
    }
  }
}

// Half h (32 columns) of 64 hidden columns under five taps, two residues at once (Mou and Duhamel, IEEE Trans Signal
// Process 39:1322, 1991): P, the even taps over the even residues; Q, the odd taps over the odd ones; S, the sums of
// taps over the sums of residues. An even residue has P + Q, an odd one S - P - Q. A turn begins with an odd residue,
// whose S - P is kept from the turn before. out: two residues a vector, from residue -1 on; other arguments as layer().
__attribute__((noinline)) static void fir(const Layer& y, int h, const uint8_t* p, const uint8_t* at,
                                          const int32_t* less, int L, int8_t* out, const char* ask, const char* end) {
  enum { R = 6 };

  I kept[2] = {}, t[R];
  const int some = std::min<int>(R, M.fans);
  const int32_t* const c = y.c + 32 * h;
  const char* const e = y.e + HALF * h;
  const int8_t* const from = y.w + h * (1024 * M.fans + 128 * y.n);
  // The letters of a turn are looked up during the turn before, among the planes; here those of the first turn.
  for (int g = 0; g < some; g++) five(t + g, e, at + g);
  for (int i = -1; i < L; i += R, out += 32 * R) {
    const int8_t* w = from + 1024 * M.fans;
    I P[R], Q[R], S[R], s[2 * R];
    for (int k = 0; k < 2 && ask < end; k++, ask += 64) line_ahead(ask);
    for (int g = some; g < R; g++) five(t + g, e, at + i + 1 + g);
    // Per residue: letters times their factor, then the words outside the fans.
#pragma GCC unroll 12
    for (int k = 0; k < 2 * R; k++)
      s[k] = dot2(k & 2 ? sub(ld(c + 192 + 16 * (k & 1)), all(less[i + 1 + k / 2])) : all(0), ld(c + 64 + 16 * (k & 1)),
                  t[k / 2]);
    for (int j = 0; j < y.n; j++) word<R, 2, 2, 4>(s, w, p + 4 * i + 4 + y.in[j]);
#pragma GCC unroll 6
    for (int k = 0; k < R; k++) {
      const int o = 2 * k - (k & 1);
      P[k] = s[o];
      S[k] = add(s[o], s[o + 2]);
      Q[k] = sub(ld(c + 16 * (k & 1)), all(less[i + 1 + (k & 6)]));
    }
    w = from;
    // One fan plane. z: the odd residues, later their sums with the even residues a.
    auto plane = [&](int g) __attribute__((always_inline)) {
      const int32_t* x = (const int32_t*)(p + M.fan[g]) + i;
      I a[5], z[5];
      auto pair = [&](I * s, const I* a, int k, int far) __attribute__((always_inline)) {
        const I u = ld(w), v = ld(w + 64);
        w += 128;
#pragma GCC unroll 3
        for (int j = 0; j < 3; j++)
          s[2 * j + k] = dot(s[2 * j + k], _mm512_add_epi8(a[j], v), _mm512_add_epi8(a[j + far], u));
      };
      auto one = [&](I * s, const I* a, int k) __attribute__((always_inline)) {
        const I u = ld(w);
        w += 64;
#pragma GCC unroll 3
        for (int j = 0; j < 3; j++) s[2 * j + k] = dot(s[2 * j + k], a[j], u);
      };
#pragma GCC unroll 5
      for (int j = 0; j < 5; j++) z[j] = all(x[2 * j]);
      pair(Q, z, 0, 1);
      pair(Q, z, 1, 1);
#pragma GCC unroll 5
      for (int j = 0; j < 5; j++) a[j] = all(x[2 * j - 1]), z[j] = _mm512_add_epi8(z[j], a[j]);
#pragma GCC unroll 6
      for (int k = 0; k < 6; k++) one(S, z + k / 2, k & 1);
      pair(P, a, 0, 2);
      pair(P, a, 1, 2);
      one(P, a + 1, 0);
      one(P, a + 1, 1);
    };
    for (int g = 0; g < some; g++) five(t + g, e, at + i + R + 1 + g), plane(g);
    for (int g = some; g < M.fans; g++) plane(g);
    // Combine: the odd residue from the S - P of the pair before less Q, the even one from P + Q.
#pragma GCC unroll 6
    for (int k = 0; k < R; k++) {
      const int o = 2 * k - (k & 1);
      s[o] = sub(k < 2 ? kept[k] : sub(S[k - 2], P[k - 2]), Q[k]);
      s[o + 2] = add(P[k], Q[k]);
    }
    kept[0] = sub(S[R - 2], P[R - 2]);
    kept[1] = sub(S[R - 1], P[R - 1]);
    // Shift down and saturate to unsigned bytes (the ReLU).
    auto two = [&](int k) {
      return _mm512_packs_epi32(_mm512_srav_epi32(s[k], ld(c + 128)), _mm512_srav_epi32(s[k + 1], ld(c + 144)));
    };
#pragma GCC unroll 3
    for (int k = 0; k < R; k += 2) st(out + 32 * k, _mm512_packus_epi16(two(2 * k), two(2 * k + 2)));
  }
}

// Computes the rows of one cut chain (512-bit form). zp, zld: its encoder planes and the bytes from plane to plane; L:
// its residues; out receives L rows of M.h.D bytes, side by side. ask .. end is memory that the layers prefetch while
// they run (the planes of the next chain).
static inline void rows(const uint8_t* zp, long zld, int L, int8_t* out, const char* ask, const char* end) {
  static thread_local Buf b;
  const long l = M.l;
  // Scratch in planes l bytes apart, behind 64 bytes of lead: copies of the ZG planes, the plane a, the letters e (8 x
  // letter, a byte a residue), two planes of corrections (less), then the hidden columns (hid).
  uint8_t *p = b.get<uint8_t>(l * (ZG + 5 + M.h.H / 4)) + 4 * MOST_TAP, *hid = p + l * (ZG + 4), *e = p + l * (ZG + 1);
  int32_t* less = (int32_t*)(e + l);
  const I mid = _mm512_set1_epi8(MID), one = _mm512_set1_epi8(1), low = all(31);
  // The 64 bytes before each plane hold neutral values (MID; letters: OUTSIDE), as taps reach before residue 0.
  for (int g = 0; g <= ZG + 1; g++)
    st(p + g * l - 64, g < ZG ? mid : g == ZG ? all(MID) : _mm512_set1_epi8(8 * OUTSIDE));
  // Copy the planes, sixteen residues (a word of 4 bytes each) at a time; behind L they are neutral too.
  for (int i = 0; i < L + 2 * MOST_TAP; i += 16) {
    const __mmask16 on = _bzhi_u32(0xffff, std::clamp(L - i, 0, 16));
    I s = _mm512_setzero_si512();
    for (int g = 0; g < ZG; g++) {
      const I u = _mm512_mask_loadu_epi32(mid, on, zp + g * zld + 4 * i);
      st(p + g * l + 4 * i, u);
      dpbusd(s, u, one);
    }
    // The last plane holds the letter in its low five bits. Its other bits and the byte sums of the planes give
    // the number a, which is scaled by M.back, centred on MID and clamped to 0 .. 127.
    const I r = _mm512_maskz_loadu_epi32(on, zp + ZG * zld + 4 * i);
    const I ca = add(_mm512_slli_epi32(_mm512_or_si512(_mm512_andnot_si512(low, r), all(16)), 2),
                     sub(_mm512_slli_epi32(s, 8), add(s, all(ZREST))));
    const I a =
        _mm512_cvtps_epi32(_mm512_fmadd_ps(_mm512_cvtepi32_ps(ca), _mm512_set1_ps(M.back), _mm512_set1_ps(MID)));
    st(p + ZG * l + 4 * i, _mm512_mask_min_epi32(all(MID), on, _mm512_max_epi32(a, _mm512_setzero_si512()), all(127)));
    _mm_storeu_si128((__m128i*)(e + i),
                     _mm512_cvtepi32_epi8(_mm512_mask_slli_epi32(all(8 * OUTSIDE), on, _mm512_and_si512(r, low), 3)));
  }
  I was2 = mid, was4 = mid;
  // Corrections for the words that are multiplied by pairs: for residue i, summed over the fan planes, the product of
  // the words at i - 1 and i + 1 and of those at i - 2 and i + 2. The second table (less + l / 4) holds
  // them in the form that fir() reads.
  for (int i = -16; i < L + 16; i += 16) {
    I s2 = _mm512_setzero_si512(), s4 = s2;
    for (int g = 0; g < M.fans; g++) {
      uint8_t* x = p + M.fan[g] + 4 * i;
      const I u = ld(x), v = _mm512_add_epi8(u, mid);
      s2 = dot(s2, v, _mm512_sub_epi8(ld(x + 8), mid));
      s4 = dot(s4, v, _mm512_sub_epi8(ld(x + 16), mid));
    }
    const I a = _mm512_alignr_epi32(s4, was4, 14), both = add(_mm512_alignr_epi32(s2, was2, 15), a);
    st(less + i, both);
    st(less + l / 4 + i, _mm512_mask_mov_epi32(_mm512_slli_epi64(sub(s4, a), 32), 0x5555, both));
    was2 = s2;
    was4 = s4;
  }
  // The hidden layers, 64 columns each, made by halves in fir(), then the layer of the rows.
  auto run = [&](auto f) {
    for (int k = 0; k < M.h.H; k += 64, ask += (L + 5) / 6 * 256) {
      for (int h : {0, 1})
        fir(M.y[k / 64], h, p, e, less + l / 4, L, (int8_t*)hid + (k / 4 + 8 * h) * l, ask + h * (L + 5) / 6 * 128,
            end);
    }
    layer<32, f>(M.y[M.h.H / 64], p, e, less, L, hid, out, ask, end);
  };
  run(std::integral_constant<int, 2>());
}

// Rows for a chain as in its file: out receives Lf rows of M.h.D bytes. orig maps the L residues of the cut chain to
// their places in the file (null: nothing was cut); residues that the mask has cut get zeros. The other arguments are
// those of rows().
static inline void make(const uint8_t* zp, long zld, int L, const uint16_t* orig, int Lf, int8_t* out, const char* ask,
                        const char* end) {
  const int D = M.h.D, first = orig ? orig[0] : 0;
#if SS_V3
  if (M.v3) v3::rows(zp, zld, L, out + first * D, ask, end);
  else
#endif
    rows(zp, zld, L, out + first * D, ask, end);
  if (orig)
    // The rows lie side by side from the first kept residue on. Each run of consecutive kept residues moves to its
    // place, the last run first, and the gap behind it is zeroed.
    for (int end = L, next = Lf, i; end; next = orig[i], end = i) {
      // i = start of the last run before end: orig[k] - k is constant within a run.
      i = std::partition_point(orig, orig + end,
                               [&](const uint16_t& o) { return o - (&o - orig) < orig[end - 1] - (end - 1); }) -
          orig;
      if (i) memmove(out + orig[i] * D, out + (first + i) * D, (end - i) * D);
      memset(out + (orig[end - 1] + 1) * D, 0, (next - orig[end - 1] - 1) * D);
    }
  memset(out, 0, first * D);
}

// One line for along(): A, B are the rows of its two chains, indexed by the residue numbers of the blocks; b: its nb
// blocks; out receives the two scores.
struct Job {
  const int8_t *A, *B;
  const Blk* b;
  int nb;
  float* out;
};

// LOT: most lines a call; PAIRS: most pairs of a line; LIST: room for the steps of a line, in dwords.
enum { LOT = 16, PAIRS = 4096, LIST = PAIRS / MINB + 16 };

// Both scores of n <= LOT lines of at most PAIRS pairs each, for rows of D bytes; job(r) returns the Job of line r. ab:
// scratch of 2 n LIST dwords. Blocks under MINB pairs are not read. All lines are first cut into steps of up to RES
// residues of one block, so that the summing loop has no branch for each block.
template <int D, class F> static inline void along(int n, F job, uint32_t* ab) {
  enum { N = 3, RES = 64 * N / D };  // vectors a step, residues a step

  I flip[N];
  uint32_t* const len = ab + n * LIST;  // dwords of the rows that each step reads
  int end[LOT], at = 0;

  // Indices that pick (a, b) as one dword, and n, out of sixteen Blk of three uint16 held in two vectors.
  static constexpr struct Tab {
    alignas(64) uint16_t ab[32], n[32];

    constexpr Tab() : ab(), n() {
      for (int i = 0; i < 32; i++) ab[i] = i / 2 * 3 + i % 2, n[i] = i / 2 * 3 + 2;
    }
  } tab;

  // List the steps as residue of a | residue of b << 16. Of sixteen blocks at a time: the first step of each, then the
  // second, and so on; blocks that have ended are squeezed out.
  for (int r = 0; r < n; end[r++] = at) {
    const Job z = job(r);
    const uint16_t* b = (const uint16_t*)z.b;
    int c = z.nb;
    do {
      const uint64_t in = _bzhi_u64(~0ull, 3 * std::min(c, 16));
      const I u = _mm512_maskz_loadu_epi16(in, b), v = _mm512_maskz_loadu_epi16(in >> 32, b + (c > 10) * 32);
      I x = _mm512_permutex2var_epi16(u, ld(tab.ab), v),
        k = _mm512_maskz_permutex2var_epi16(0x55555555, u, ld(tab.n), v);
      __mmask16 on = _mm512_cmpge_epi32_mask(k, all(MINB));
      k = _mm512_mullo_epi32(k, all(D / 4));
      do {
        st(ab + at, _mm512_maskz_compress_epi32(on, x));
        st(len + at, _mm512_maskz_compress_epi32(on, _mm512_min_epi32(k, all(16 * N))));
        at += __builtin_popcount(mask_bits(on));
        x = add(x, all(RES * 0x10001));
        k = sub(k, all(16 * N));
        on = _mm512_mask_cmpgt_epi32_mask(on, k, all(0));
      } while (!_kortestz_mask16_u8(on, on));
      b += 48;
    } while (__builtin_expect((c -= 16) > 0, 0));
  }
  // Rows of 24 bytes repeat their pattern of signs every 192 bytes.
#pragma GCC unroll 4
  for (int j = 0; j < N; j++) flip[j] = ld(M.flip + 64 * j);
  for (int r = 0, i = 0; r < n; r++) {
    const Job z = job(r);
    I s[N], t[N];
    __m512 u = _mm512_setzero_ps(), v = u;
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) s[j] = t[j] = _mm512_setzero_si512();
    for (; i < end[r]; i++) {
      const int8_t *x = z.A + D * size_t(ab[i] & 0xffff), *y = z.B + D * size_t(ab[i] >> 16);
      const uint64_t on = _bzhi_u64(~0ull, len[i]);
#pragma GCC unroll 4
      for (int j = 0; j < N; j++) {
        // zero behind the end of the block; one side is enough
        const I q = _mm512_maskz_loadu_epi32(on >> 16 * j, y + 64 * j);
        // flip ^ h is 128 + h or 127 - h, unsigned as the byte product needs; t sums what the constant adds.
        s[j] = dot(s[j], _mm512_xor_si512(flip[j], ld(x + 64 * j)), q);
        t[j] = dot(t[j], flip[j], q);
      }
    }
    // Each dword (four columns) is weighed by its unit in either score; then the lanes are summed into out[0], out[1].
#pragma GCC unroll 4
    for (int j = 0; j < N; j++) {
      const __m512 q = _mm512_cvtepi32_ps(sub(s[j], t[j]));
      u = _mm512_fmadd_ps(q, _mm512_loadu_ps(M.unit[0] + 16 * j), u);
      v = _mm512_fmadd_ps(q, _mm512_loadu_ps(M.unit[1] + 16 * j), v);
    }
    u = _mm512_add_ps(_mm512_unpacklo_ps(u, v), _mm512_unpackhi_ps(u, v));
    u = _mm512_add_ps(u, _mm512_shuffle_f32x4(u, u, 0x4e));
    u = _mm512_add_ps(u, _mm512_shuffle_f32x4(u, u, 0xb1));
    _mm_storel_pi((__m64*)z.out, _mm512_castps512_ps128(_mm512_add_ps(u, _mm512_permute_ps(u, 0x4e))));
  }
}
#if SS_V3
// The same sums for rows of 24 bytes on 256-bit vectors: the signs go to one operand, the magnitudes to the other. A
// byte of -128 cannot be negated: a line that meets one is summed again in 16-bit words.
namespace v3 {
enum { D = 24, RES = 8, BY = D * RES };  // bytes a row, residues a step, bytes a step

// The sign (+1 or -1) of every byte of a step, then BY zeros: read from an offset that is a multiple of D, the zeros
// blank the residues behind the end of a block.
struct alignas(64) Sign {
  int8_t s[2 * BY];

  Sign() : s() {
    for (int i = 0; i < BY; i++) s[i] = M.flip[i] == 128 ? 1 : -1;
  }
};

static inline const Sign& signs() {
  static const Sign sign;
  return sign;
}

// Adds the products x * y * m of 32 bytes to s, as |x| times y with the signs of m and x. low keeps the least signed
// operand, which shows whether a -128 was met.
H3 void times(J& s, J& low, const int8_t* x, const int8_t* y, const int8_t* m) {
  J a = ldu(x);
  SS_HOLD(a);
  const J q = _mm256_sign_epi8(_mm256_sign_epi8(ldu(y), ldu(m)), a);
  low = _mm256_min_epi8(low, q);
  wide(s, _mm256_maddubs_epi16(_mm256_abs_epi8(a), q));
  SS_HOLD(s);
  SS_HOLD(low);
}

// Ends a line: s holds its R integer sums, low is as times() left it; at(t, x, y, m) gives the rows and signs of step t
// in [from, to). Writes both scores to out.
template <class F> H3 void sums(J* s, J low, int from, int to, F at, float* out) {
  // Where a -128 was met, and always in builds without AVX2, the steps are summed anew in 16-bit words and brought to
  // one dword for four columns, in order.
  if (!SS_AVX2 || __builtin_expect(_mm256_movemask_epi8(_mm256_cmpeq_epi8(low, _mm256_set1_epi8(-128))), 0)) {
    J w[2 * R] = {};
    auto words = [](const int8_t* p) { return _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)p)); };
    for (int t = from; t < to; t++) {
      const int8_t *x, *y, *m;
      at(t, x, y, m);
      for (int j = 0; j < 2 * R; j++)
        w[j] = _mm256_add_epi32(
            w[j], _mm256_madd_epi16(words(x + 16 * j), _mm256_sign_epi16(words(y + 16 * j), words(m + 16 * j))));
    }
#pragma GCC unroll 6
    for (int j = 0; j < R; j++) s[j] = _mm256_permute4x64_epi64(_mm256_hadd_epi32(w[2 * j], w[2 * j + 1]), 0xd8);
  }
  // Weighed by the units and added in the order of the 512-bit form, whose halves are the even and odd vectors.
  __m256 h[2];
#pragma GCC unroll 2
  for (int g = 0; g < 2; g++) {
    __m256 u = _mm256_setzero_ps(), v = u;
#pragma GCC unroll 3
    for (int j = g; j < R; j += 2) {
      const __m256 q = _mm256_cvtepi32_ps(s[j]);
      u = _mm256_fmadd_ps(q, _mm256_loadu_ps(M.unit[0] + 8 * j), u);
      v = _mm256_fmadd_ps(q, _mm256_loadu_ps(M.unit[1] + 8 * j), v);
    }
    h[g] = _mm256_add_ps(_mm256_unpacklo_ps(u, v), _mm256_unpackhi_ps(u, v));
  }
  const __m256 u = _mm256_add_ps(h[0], h[1]);
  const __m128 v = _mm_add_ps(_mm256_castps256_ps128(u), _mm256_extractf128_ps(u, 1));
  _mm_storel_pi((__m64*)out, _mm_add_ps(v, _mm_shuffle_ps(v, v, 0x4e)));
}

// As along<24>: n <= LOT lines, ab scratch of 2 n LIST dwords. Here len holds each step's offset into Sign::s.
template <class F> static inline void along(int n, F job, uint32_t* ab) {
  uint32_t* const len = ab + n * LIST;
  int end[LOT], at = 0;
  const Sign& sign = signs();
  for (int r = 0; r < n; end[r++] = at) {
    const Job z = job(r);
    for (const Blk *b = z.b, *e = b + z.nb; b < e; b++) {
      uint32_t u;
      memcpy(&u, b, 4);
      const int k = b->n;
      // Four steps of a block are written at once; those beyond its end are overwritten by the next block.
      __m128i x = _mm_add_epi32(_mm_set1_epi32(u),
                                _mm_setr_epi32(0, RES * 0x10001, 2 * RES * 0x10001, 3 * RES * 0x10001)),
              y = _mm_add_epi32(_mm_set1_epi32(BY - D * k), _mm_setr_epi32(0, BY, 2 * BY, 3 * BY));
      auto put = [&](int t) {
        _mm_storeu_si128((__m128i*)(ab + at + t), x);
        _mm_storeu_si128((__m128i*)(len + at + t), _mm_max_epi32(y, _mm_setzero_si128()));
      };
      put(0);
      if (__builtin_expect(k > 4 * RES, 0))
        for (int t = 4; RES * t < k; t += 4)
          x = _mm_add_epi32(x, _mm_set1_epi32(4 * RES * 0x10001)), y = _mm_add_epi32(y, _mm_set1_epi32(4 * BY)), put(t);
      at += (k + RES - 1) / RES & -(k >= MINB);  // no step for a block under MINB
    }
  }
  for (int r = 0, i = 0; r < n; r++) {
    const Job z = job(r);
    const int from = i;
    J low = _mm256_setzero_si256(), s0 = low, s1 = low, s2 = low, s3 = low, s4 = low, s5 = low;
    auto step = [&](int t, const int8_t*& x, const int8_t*& y, const int8_t*& m) {
      x = z.A + D * size_t(ab[t] & 0xffff);
      y = z.B + D * size_t(ab[t] >> 16);
      m = sign.s + len[t];
    };
    if (!SS_AVX2) i = end[r];  // the byte loop is skipped; sums() works in words
    for (const int to = end[r]; i < to; i++) {
      const int8_t *x, *y, *m;
      step(i, x, y, m);
      times(s0, low, x, y, m);
      times(s1, low, x + 32, y + 32, m + 32);
      times(s2, low, x + 64, y + 64, m + 64);
      times(s3, low, x + 96, y + 96, m + 96);
      times(s4, low, x + 128, y + 128, m + 128);
      times(s5, low, x + 160, y + 160, m + 160);
    }
    J s[R] = {s0, s1, s2, s3, s4, s5};
    sums(s, low, from, i, step, z.out);
  }
}
#if SS_AVX2
// MANY: steps (or lines) listed at a time; ON: steps ahead that are prefetched; WIDE: room of one list. They change no
// sum.
enum { MANY = 1024, ON = 12, WIDE = MANY + LIST + ON + 16 };

// The same for any number of lines whose rows lie far apart in memory: the steps are listed as addresses (rows of A,
// rows of B, signs), and each step prefetches the rows of a later one. X: scratch of 4 WIDE addresses.
template <class F> static inline void afar(int n, F job, const int8_t** X) {
  const int8_t **const Y = X + WIDE, **const S = Y + WIDE;
  int* const end = (int*)(S + WIDE);
  const int8_t* const sign = signs().s;
  auto ask = [&](int i) __attribute__((always_inline)) {
    for (const int8_t* p : {X[i], Y[i]}) line_ahead(p), line_ahead(p + 64), line_ahead(p + 128), line_ahead(p + BY - 1);
  };
  for (int r0 = 0, r1 = 0; r0 < n; r0 = r1) {
    int at = 0;
    for (; r1 < n && std::max(at, r1 - r0) < MANY; end[r1++ - r0] = at) {
      const Job z = job(r1);
      for (const Blk *b = z.b, *e = b + z.nb; b < e; b++) {
        const int k = b->n;
        const J on = _mm256_setr_epi64x(0, BY, 2 * BY, 3 * BY), from = _mm256_set1_epi64x((int64_t)sign);
        J x = _mm256_add_epi64(_mm256_set1_epi64x(int64_t(z.A + D * b->a)), on),
          y = _mm256_add_epi64(_mm256_set1_epi64x(int64_t(z.B + D * b->b)), on);
        __m128i m = _mm_add_epi32(_mm_set1_epi32(BY - D * k), _mm_setr_epi32(0, BY, 2 * BY, 3 * BY));
        auto put = [&](int t) {
          stu(X + at + t, x);
          stu(Y + at + t, y);
          stu(S + at + t, _mm256_add_epi64(from, _mm256_cvtepu32_epi64(_mm_max_epi32(m, _mm_setzero_si128()))));
        };
        put(0);
        if (__builtin_expect(k > 4 * RES, 0))
          for (int t = 4; RES * t < k; t += 4)
            x = _mm256_add_epi64(x, _mm256_set1_epi64x(4 * BY)), y = _mm256_add_epi64(y, _mm256_set1_epi64x(4 * BY)),
            m = _mm_add_epi32(m, _mm_set1_epi32(4 * BY)), put(t);
        at += (k + RES - 1) / RES & -(k >= MINB);
      }
    }
    // Valid addresses behind the list, for the prefetch that runs past its end.
    std::fill_n(X + at, +ON, sign);
    std::fill_n(Y + at, +ON, sign);
    for (int i = 0; i < ON; i++) ask(i);
    for (int r = r0, i = 0; r < r1; r++) {
      const int from = i;
      J low = _mm256_setzero_si256(), s0 = low, s1 = low, s2 = low, s3 = low, s4 = low, s5 = low;
      auto step = [&](int t, const int8_t*& x, const int8_t*& y, const int8_t*& m) {
        x = X[t];
        y = Y[t];
        m = S[t];
      };
      for (const int to = end[r - r0]; i < to; i++) {
        const int8_t *x, *y, *m;
        step(i, x, y, m);
        ask(i + ON);
        times(s0, low, x, y, m);
        times(s1, low, x + 32, y + 32, m + 32);
        times(s2, low, x + 64, y + 64, m + 64);
        times(s3, low, x + 96, y + 96, m + 96);
        times(s4, low, x + 128, y + 128, m + 128);
        times(s5, low, x + 160, y + 160, m + 160);
      }
      J s[R] = {s0, s1, s2, s3, s4, s5};
      sums(s, low, from, i, step, job(r).out);
    }
  }
}
#endif
}  // namespace v3
#endif
// Both scores of n <= LOT lines (see along<D>), in the form of the build.
template <class F> static inline void along(int n, F job, uint32_t* ab) {
#if SS_V3
  if (M.v3) return v3::along(n, job, ab);
#endif
  along<24>(n, job, ab);
}
}  // namespace h2

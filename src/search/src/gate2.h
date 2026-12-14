// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gate2.h: the 256-bit vector form of the kernels of gate.h: evaluation of the small nets and the counts over a line.
// Every sum is added in the same order as in the 512-bit form: terms of even and of odd index are accumulated
// separately and the two partial sums are added last. F is a vector of sixteen floats, G one half of it (eight floats).

typedef __m256 G;  // eight floats, one half of an F

// Loads (at8) or stores (to8) the h-th group of eight floats at the 32-byte aligned address p.
V8 G at8(const void* p, int h) { return _mm256_load_ps((const float*)p + 8 * h); }

V8 void to8(void* p, int h, G x) { _mm256_store_ps((float*)p + 8 * h, x); }

// Broadcasts one float to all eight lanes.
V8 G one(const float* p) { return _mm256_broadcast_ss(p); }

#ifdef S128_SSE2
#include "gate_sse2.h"
#else
// Evaluates net N on four lines at once. x0[s] and x1[s] hold the 32 raw inputs of line s (s = 0..3); out[s] gets its
// sixteen outputs. Each input feeds 16 hidden units and, directly, the 16 outputs; the hidden units feed the outputs.
static inline void eval(const Net& N, const F* x0, const F* x1, F* out) {
  alignas(64) float x[4][NX + 16], h[4][16];
  F a[4][2], y[4][2];  // [line][parity]: partial sums of hidden units, of outputs
  // Normalise each input to (x - mu) * by, clamp it to [-4, 4], and pack the inputs whose bit is set in N.used to the
  // front of x[s], eight at a time; n counts the inputs packed so far. One zero follows the last input.
  for (int g = 0, n = 0; g < 4; g++) {
    const unsigned k = N.used >> 8 * g & 255;
    const v8::Y to = v8::close(k), in = v8::upto(__builtin_popcount(k));
    const G mu = at8(N.mu, g), by = at8(N.by, g);
    V8_ALL (s, 4)
      _mm256_storeu_ps(
          x[s] + n,
          _mm256_and_ps(
              _mm256_castsi256_ps(in),
              _mm256_permutevar8x32_ps(
                  _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(at8(g < 2 ? x0 + s : x1 + s, g & 1), mu), by),
                                              _mm256_set1_ps(-4)),
                                _mm256_set1_ps(4)),
                  to)));
    n += __builtin_popcount(k);
    if (g == 3)
      V8_ALL (s, 4) x[s][n] = 0;
  }
  // First layer, two lines (s, s + 1) at a time: first the even inputs (j = 0, starting from the bias N.b), then the
  // odd. A row of weights has 32 floats: 16 for the hidden units (to a), 16 for the direct part of the outputs (to y).
  for (int c = 0; c < 4; c++) {
    const int s = c & 2, j = c & 1;
    G t[2][4];
    const float* w = N.w[j][0];
    V8_ALL (k, 8) t[k / 4][k % 4] = j ? _mm256_setzero_ps() : at8(N.b, k % 4);
    for (int i = j; i < N.nx; i += 2, w += 64) {
      const G p = one(x[s] + i), q = one(x[s + 1] + i);
      V8_ALL (k, 4) {
        const G u = at8(w, k);
        t[0][k] = _mm256_fmadd_ps(p, u, t[0][k]);
        t[1][k] = _mm256_fmadd_ps(q, u, t[1][k]);
      }
    }
    V8_ALL (k, 4) to8(&a[s + k / 2][j], k & 1, t[k / 2][k & 1]), to8(&y[s + k / 2][j], k & 1, t[k / 2][2 + (k & 1)]);
  }
  V8_ALL (s, 4) _mm512_store_ps(h[s], soft(a[s][0] + a[s][1]));
  // Second layer: the hidden units of even and of odd index are added to the matching partial sum of the outputs.
  for (int j = 0; j < 2; j++) {
    G t[4][2];
    V8_ALL (k, 8) t[k / 2][k & 1] = at8(&y[k / 2][j], k & 1);
    for (int i = j; i < 16; i += 2) {
      const G u = at8(N.v[i], 0), v = at8(N.v[i], 1);
      V8_ALL (s, 4) {
        const G p = one(h[s] + i);
        t[s][0] = _mm256_fmadd_ps(p, u, t[s][0]);
        t[s][1] = _mm256_fmadd_ps(p, v, t[s][1]);
      }
    }
    V8_ALL (k, 8) to8(&y[k / 2][j], k & 1, t[k / 2][k & 1]);
  }
  V8_ALL (s, 4) out[s] = chance(y[s][0] + y[s][1]);
}

// Transposed form for sixteen rows at once: x[i] holds input i, h[i] hidden unit i, y[i] output i of all sixteen rows.
// Computes the K sums g .. g + K - 1: sums below 16 are hidden units (written to h), the others outputs (to y). Outputs
// also read h, so all hidden units must be done first.
template <int K> V8 void sums(const Net& N, const F* x, F* h, F* y, int g) {
  alignas(64) G s[2][K][2];  // [parity][sum][half of the sixteen rows]
  for (int j = 0; j < 2; j++) {
    G t[K][2];
    V8_ALL (k, K) t[k][0] = t[k][1] = j ? _mm256_setzero_ps() : one(N.b[0] + g + k);
    // Adds the inputs in[j], in[j + 2], .. below m, times their weights; `by` is the stride of w over two inputs.
    auto add = [&](const F* in, int m, const float* w, int by) __attribute__((always_inline)) {
      for (int i = j; i < m; i += 2, w += by) {
        const G p = at8(in + i, 0), q = at8(in + i, 1);
        V8_ALL (k, K) {
          const G u = one(w + k);
          t[k][0] = _mm256_fmadd_ps(p, u, t[k][0]);
          t[k][1] = _mm256_fmadd_ps(q, u, t[k][1]);
        }
      }
    };
    add(x, N.nx, N.w[j][0] + g, 64);
    if (g >= 16) add(h, 16, N.v[j] + g - 16, 32);
    V8_ALL (k, K) s[j][k][0] = t[k][0], s[j][k][1] = t[k][1];
  }
  for (int k = 0; k < K; k++) {
    const F t = _mm512_load_ps((const float*)s[0][k]) + _mm512_load_ps((const float*)s[1][k]);
    if (g < 16) h[g + k] = soft(t);
    else y[g - 16 + k] = chance(t);
  }
}

// The whole net for sixteen rows (layout as in sums): the 16 hidden units, then only the first NO + N.n outputs.
static inline void layer(const Net& N, const F* x, F* h, F* y) {
  for (int g = 0, e = 16; g < 16 + NO + N.n; g == e && (e += NO + N.n)) {
    // Split what is left of the layer evenly into groups of at most six sums, which the registers can hold.
    const int left = e - g, k = (left - 1) / ((left + 5) / 6) + 1;
    if (k == 6) sums<6>(N, x, h, y, g);
    else if (k == 5) sums<5>(N, x, h, y, g);
    else sums<4>(N, x, h, y, g);
    g += k;
  }
}

#endif

// Returns the number of aligned pairs in the parts of line z, and adds to f[0..2] the number of them whose byte in
// z.own[0] is at least bar - d, bar and bar + d. Up to 31 bytes behind a part are read and masked off.
static inline int count(const gx::Line& z, int bar, int d, int* f) {
  using namespace v8;
  // 32 bytes of -1, then 32 of 0: a load at offset k gives a mask of the first 32 - k lanes.
  alignas(64) static const int8_t IN[64] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  Y b[3];
  int m = 0;
  V8_ALL (k, 3) b[k] = _mm256_set1_epi8(bar + (k - 1) * d);
  for (int i = z.parts; i--;) {
    const uint32_t p = z.was[1][i];  // offset into own[0] in the low 16 bits, length above
    const int8_t* q = z.own[0] + (p & 0xffff);
    const int n = p >> 16;
    m += n;
    for (int t = 0; t < n; t += 32) {
      const Y v = ld(q + t), in = ld(IN + std::max(32 - n + t, 0));
      V8_ALL (k, 3) f[k] += __builtin_popcount(_mm256_movemask_epi8(but(in, _mm256_cmpgt_epi8(b[k], v))));
    }
  }
  return m;
}

// Of the four likely domains u[0..3], finds the first that shares at least `need` residues with [from, to) or that ends
// the list (n = 0). Returns four times its index, 16 if there is none.
V8 unsigned holding(const Dun* u, int from, int to, int need) {
  using namespace v8;
  using v8::all;
  // Gather (s, n) of the four records in order, then spread s and n so that each record fills two 32-bit lanes. The bit
  // at 0x100 stops the scan after the eight lanes; twice the lane index is four times the record index.
  const Y v = _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(ld(u), ld(u + 2)), 0xd8),
          s = _mm256_shuffle_epi32(v, 0xa0), n = _mm256_shuffle_epi32(v, 0xf5);
  return 2 * _tzcnt_u32(bits(but(over(all(need), sub(least(all(to), add(s, n)), most(all(from), s))), same(n, nil()))) ^
                        0x1ff);
}

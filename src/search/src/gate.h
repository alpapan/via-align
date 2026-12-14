// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gate.h: chooses which steps of the polish (refinement on the coordinates) a line gets.
// For each choice, small nets from weights/gate.bin estimate the chance that the line then covers half of the shared
// domain with pairs that fit, and the value of the line. The choice that earns most beyond its cost in microseconds is
// taken.
// Net 0 chooses before the polish. Nets 1 and 2 choose after the first exact step (gx.h), from what that step has
// counted.
// The choice only distributes work; it never changes a score.

#pragma once
#include "pol2.h"
#include "v8.h"
#ifdef S128_SSE2
#include "s2_more.h"
#endif

namespace gate {
typedef __m512 F;  // sixteen floats

// NX: inputs of a net; NO: choices of a net; NETS: nets; GATE: a flag beside the step bits of pol2.h, the line is to
// choose again after an exact step; MORE: distance from a choice of net 0 to the entry that holds its later cost.
enum { NX = 32, NO = 8, NETS = 3, GATE = 256, MORE = 3 };

// One net. An input x becomes (x - mu) * by. w[i][0] leads from input i to the 16 inner nodes, w[i][1] directly to the
// 16 outputs, v from the inner nodes to the outputs; b[0], b[1] are their biases. Outputs 0..7 are the chances of the
// choices, 8..15 their values. Choice k costs c0[k] + c1[k] * pairs microseconds and means the step bits how[k]. n:
// choices in use; nx: rows of w; used: bit i is set if input i is read.
struct alignas(64) Net {
  float mu[NX], by[NX], w[NX][2][16], v[16][16], b[2][16], c0[16], c1[16];
  int how[NO], n, nx;
  uint32_t used;
#ifdef S128_SSE2
  // For gate_sse2.h. The sum of output k is off by doubt[0][k] + doubt[1][k] x the length of the inputs at most.
  // dear: twice the largest c0 and c1.
  alignas(16) float doubt[2][16];
  float dear[2];

  // A term that is rounded m times moves by m steps of rounding times its size at most (Higham, Accuracy and Stability
  // of Numerical Algorithms, 2nd ed., 2002, 3.1); m is counted over both forms. Inner nodes are under 1, and soft()
  // passes a difference on as it is. The series of chance() is within 6e-5 of exp, as a share.
  void bound() {
    const double step = 0x1.02p-24;
    const int even = (nx + 1) / 2;
    double d[2][32];
    for (int k = 0; k < 32; k++) {
      const int o = k / 16, j = k % 16;
      double s = 0;
      for (int i = 0; i < nx; i++) {
        const double t = (even - i / 2 + nx - i + 2 + 24 * o) * w[i][o][j];
        s += t * t;
      }
      d[0][k] = step * ((even + nx + 1 + 24 * o) * fabs(b[o][j]) + 5 * !o);
      d[1][k] = step * sqrt(s);
      for (int i = 0; i < 16 * o; i++) {
        d[0][k] += fabs(v[i][j]) * (d[0][i] + step * (26 - i / 2 - i));
        d[1][k] += fabs(v[i][j]) * d[1][i];
      }
    }
    for (int k = 0; k < 16; k++) {
      // The slope of the logistic function changes by less than a hundredth within the doubt.
      const bool near = d[0][16 + k] + 4 * sqrt(nx) * d[1][16 + k] < .005;
      doubt[0][k] = near ? 1.01 * (d[0][16 + k] + 1.23e-4) : INFINITY;
      doubt[1][k] = 1.01 * d[1][16 + k];
    }
    for (int k = 0; k < NO; k++)
      dear[0] = std::max(dear[0], 2 * fabsf(c0[k])), dear[1] = std::max(dear[1], 2 * fabsf(c1[k]));
  }
#endif
};

// All parameters of the gate: the nets and the settings of the exact step in four situations.
struct Par {
  Net net[NETS];
  gx::Par y[4];  // exact step: line as it comes, after sweep, xs.h, gx.h
  float wide;  // margin of own lDDT round the threshold, see behind()

  // Reads the settings g<k>.<name> of the exact step into y[k]. Rows of Y are the defaults for k = 0..3: the line as it
  // comes, after a sweep, after xs.h, after gx.h; the columns are those of name[].
  void read() {
    const float Y[4][11] = {{.2, 1, .38, .16, .11, .3, .3, .78, .12, 9, 10},
                            {.18, .74, .386, .076, .12, .5, .44, 1.15, .03, 14, 6},
                            {-.19, .38, .384, .12, .11, .19, .08, .73, .1, 14, 4},
                            {-.16, .21, .389, .1, .17, .3, .31, 1.35, .47, 8, 11}};
    const char* name[] = {"lam", "mu", "thr", "tg", "stay", "lout", "fa", "fb", "cap", "R", "E"};
    for (int k = 0; k < 4; k++) {
      float v[11];
      for (int i = 0; i < 11; i++) v[i] = P(("g" + std::to_string(k) + "." + name[i]).c_str(), Y[k][i]);
      y[k] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], (int)v[9], (int)v[10]};
      y[k].prep();
    }
    y[0].T = P("g0.T", 4);  // least margin of a block where no sweep went before
    wide = P("g.wide", .05);  // own lDDT this far over and under 0.4 is counted too
  }

  // Reads the nets from the model file. A net: n, nx, used (12 bytes), how, c0, c1 (NO entries each), mu, by (NX floats
  // each), b (32 floats), then as half-precision floats the nx rows of w and the 16 rows of v. Returns false if p is
  // null or the data end before the first 12 bytes of a net.
  bool load(const uint8_t* p, size_t n) {
    const uint8_t* e = p + n;
    for (Net& N : net) {
      auto get = [&](void* to, size_t m) {
        memcpy(to, p, m);
        p += m;
      };
      auto half = [&](float* to) {
        _mm512_store_ps(to, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p)));
        p += 32;
      };
      if (!p || p + 12 > e) return false;
      memset(&N, 0, sizeof N);
      get(&N.n, 12);
      get(N.how, 4 * NO);
      get(N.c0, 4 * NO);
      get(N.c1, 4 * NO);
      get(N.mu, 4 * NX);
      get(N.by, 4 * NX);
      get(N.b, 128);
      for (int i = 0; i < N.nx; i++) half(N.w[i][0]), half(N.w[i][1]);
      for (auto& v : N.v) half(v);
#ifdef S128_SSE2
      N.bound();
#endif
    }
    return true;
  }
};

static inline F all(float x) { return _mm512_set1_ps(x); }

// Approximate log2, within .01 and exact at powers of two.
static inline F lg(F x) {
  const SsSplit s = ss_split(x);
  const F t = s.m - all(1);
  return _mm512_fmadd_ps(t, _mm512_fnmadd_ps(t, all(1.f / 3), all(4.f / 3)), s.e);
}

// Activation of the inner nodes: s / (1 + |s|).
static inline F soft(F s) { return s / (all(1) + _mm512_abs_ps(s)); }

// Logistic function 1 / (1 + exp(-y)); exp as a power of two times a series of degree four.
static inline F chance(F y) {
  const F z = y * all(-1.44269504f), n = _mm512_roundscale_ps(z, 0), t = (z - n) * all(.693147181f);
  const F e = _mm512_fmadd_ps(
      _mm512_fmadd_ps(_mm512_fmadd_ps(_mm512_fmadd_ps(t, all(1.f / 24), all(1.f / 6)), t, all(.5f)), t, all(1)), t,
      all(1));
  return ss_rcp(all(1) + ss_scale(e, n));
}

// The 256-bit form of eval() and of the helpers holding(), layer() and count() lies in gate2.h.
#if SS_NARROW
#include "gate2.h"
#else
// Evaluates net N for four lines side by side. x0[s], x1[s]: raw inputs 0..15 and 16..31 of line s. out[s]: lanes 0..7
// the chances of the choices, lanes 8..15 their values.
static inline void eval(const Net& N, const F* x0, const F* x1, F* out) {
  alignas(64) float x[4][NX + 16], h[4][16];
  auto ld = [](const float* p) { return _mm512_load_ps(p); };
  F a[4][2], y[4][2];
  // Normalises sixteen inputs, limits them to -4..4 and packs those that the net uses to the front.
  auto norm = [&](F x, int at) {
    return _mm512_maskz_compress_ps(N.used >> at,
                                    _mm512_min_ps(_mm512_max_ps((x - ld(N.mu + at)) * ld(N.by + at), all(-4)), all(4)));
  };
#define FOUR _Pragma("GCC unroll 4") for (int s = 0; s < 4; s++)
  FOUR _mm512_store_ps(x[s], norm(x0[s], 0)),
      _mm512_storeu_ps(x[s] + __builtin_popcount(N.used & 0xffff), norm(x1[s], 16)),
      a[s][0] = ld(N.b[0]), y[s][0] = ld(N.b[1]), a[s][1] = y[s][1] = all(0);
  // Inputs to inner nodes (a) and directly to outputs (y); even and odd inputs are summed apart.
  for (int i = 0; i < N.nx; i += 2) _Pragma("GCC unroll 2") for (int j = 0; j < 2; j++) {
      const F u = ld(N.w[i + j][0]), v = ld(N.w[i + j][1]);
      FOUR {
        const F t = all(x[s][i + j]);
        a[s][j] = _mm512_fmadd_ps(t, u, a[s][j]);
        y[s][j] = _mm512_fmadd_ps(t, v, y[s][j]);
      }
    }
  FOUR _mm512_store_ps(h[s], soft(a[s][0] + a[s][1]));
  for (int i = 0; i < 16; i += 2) _Pragma("GCC unroll 2") for (int j = 0; j < 2; j++) {
      const F v = ld(N.v[i + j]);
      FOUR y[s][j] = _mm512_fmadd_ps(all(h[s][i + j]), v, y[s][j]);
    }
  FOUR out[s] = chance(y[s][0] + y[s][1]);
#undef FOUR
}
#endif
// The choices that earn most, for two lines with outputs y[0], y[1] of eval(). Lanes 0..7 belong to the first line,
// 8..15 to the second. pay0: microseconds that a sure line is worth; pay1: those of a unit of value; pairs: aligned
// pairs. Returns a byte for each line whose lowest set bit is the choice; the bit of the last choice is always set.
static inline unsigned best(const Net& N, const F* y, F pay0, F pay1, F pairs) {
  auto two = [](const float* p) { return _mm512_broadcast_f32x8(_mm256_load_ps(p)); };
  const __mmask16 in = ((1 << N.n) - 1) * 0x101;  // the N.n valid choices of both lines
  // u = chance * pay0 + value * pay1 - (c0 + c1 * pairs)
  const F u = _mm512_mask_mov_ps(all(-INFINITY), in,
                                 _mm512_fmadd_ps(_mm512_shuffle_f32x4(y[0], y[1], 0x44), pay0,
                                                 _mm512_fmsub_ps(_mm512_shuffle_f32x4(y[0], y[1], 0xee), pay1,
                                                                 _mm512_fmadd_ps(two(N.c1), pairs, two(N.c0)))));
  // Maximum over the eight lanes of each line.
  F t = _mm512_max_ps(u, _mm512_shuffle_f32x4(u, u, 0xb1));
  t = _mm512_max_ps(t, _mm512_permute_ps(t, 0x4e));
  return _cvtmask16_u32(_mm512_mask_cmp_ps_mask(in, u, _mm512_max_ps(t, _mm512_permute_ps(t, 0xb1)), _CMP_GE_OQ)) |
         0x101 << (N.n - 1);
}

#ifdef S128_SSE2
// eval() and best() for one line: the number of its choice.
static inline int best(const Net& N, const F& x0, const F& x1, float pay0, float pay1, float pairs) {
  using namespace q;
  alignas(16) float t[NX], x[NX];
  F4 s = {}, most[2], least = all4(-INFINITY), all = {};
  for (int i = 0; i < NX; i += 4)
    _mm_store_ps(t + i, _mm_min_ps(_mm_max_ps((((const F4*)(i < 16 ? &x0 : &x1))[i / 4 & 3] - _mm_load_ps(N.mu + i)) *
                                                  _mm_load_ps(N.by + i),
                                              all4(-4)),
                                   all4(4)));
  int n = 0;
  for (uint32_t u = N.used; u; u &= u - 1, n++) x[n] = t[__builtin_ctz(u)], s += all4(x[n]) * all4(x[n]);
  while (n < N.nx) x[n++] = 0;
  F y;
  line<false>(N, x, 1, y);
  const F4 *p = (const F4*)&y, l = _mm_sqrt_ps(s), p0 = all4(pay0), p1 = all4(pay1),
           r = rounding(N, size(p0) + size(p1), all4(pairs));
  auto by = [&](int k) { return off(p[k], _mm_load_ps(N.doubt[0] + 4 * k) + _mm_load_ps(N.doubt[1] + 4 * k) * l); };
  for (int h = 0; h < 2; h++) {
    const F4 u = p[h] * p0 + (p[2 + h] * p1 - (_mm_load_ps(N.c1 + 4 * h) * all4(pairs) + _mm_load_ps(N.c0 + 4 * h))),
             d = by(h) * size(p0) + by(2 + h) * size(p1) + r,
             in = (F4)_mm_cmpgt_epi32(s2::d32(N.n - 4 * h), _mm_setr_epi32(0, 1, 2, 3));
    most[h] = u + d;
    all += most[h];
    least = _mm_max_ps(least, (F4)s2::pick((s2::Q)least, (s2::Q)(u - d), (s2::Q)in));
  }
  least = _mm_max_ps(least, _mm_shuffle_ps(least, least, 0x4e));
  least = _mm_max_ps(least, _mm_shuffle_ps(least, least, 0xb1));
  auto reach = [&](int h) { return _mm_movemask_ps(_mm_cmpge_ps(most[h], least)) << 4 * h; };
  const unsigned c = (reach(0) | reach(1)) & ((1 << N.n) - 1);
  if (c && !(c & c - 1) && !_mm_movemask_ps(_mm_cmpunord_ps(all, all))) return __builtin_ctz(c);
  F z[2];
  line<true>(N, x, 1, z[0]);
  z[1] = z[0];
  return __builtin_ctz(best(N, z, gate::all(pay0), gate::all(pay1), gate::all(pairs)));
}
#endif

// What is known of a row before the choice. id: identical residues.
struct Row {
  const pol2::Pts &A, &B;
  float s, src, id;
};

// Sizes round an aligned stretch, as box() finds them. lo, hi: lengths of the shorter and the longer chain; unit:
// length of the smaller likely domain (Dun) that holds the stretch, else lo; has: 1 if both chains have such a domain.
struct Box {
  // odds: product of the odds of the two domains, never zero; part: 1 if the stretch leaves one of them; room: 1 +
  // residues free in both chains before and behind the stretch; span: the shorter extent of the stretch.
  float lo, hi, unit, has, odds, part, room, span;
};

// Box of the stretch [a0, a1) of A on [b0, b1) of B: in each chain the first likely domain that holds most of the
// stretch is taken; without such domains the shorter chain stands for the unit.
static inline Box box(const trim3::Par& P, const Row& r, int a0, int a1, int b0, int b1) {
  // First domain of the list u that overlaps [from, to) by at least the share P.holds of it, or the entry n = 0 that
  // ends the list. Four domains of 16 bytes fill a vector, so lane k belongs to domain k / 4.
  auto holds = [&](const Dun* u, int from, int to) {
    static const Dun none[4] = {};
    const int need = P.holds * (to - from);
    for (u = u ? u : none;; u += 4) {
#if SS_NARROW
      const unsigned k = holding(u, from, to, need);
#else
      const __m512i v = _mm512_loadu_si512(u), s = _mm512_shuffle_epi32(v, _MM_PERM_AAAA),
                    n = _mm512_shuffle_epi32(v, _MM_PERM_BBBB);
      const unsigned k = _tzcnt_u32(_cvtmask16_u32(
          _mm512_testn_epi32_mask(n, n) |
          _mm512_cmpge_epi32_mask(_mm512_sub_epi32(_mm512_min_epi32(_mm512_set1_epi32(to), _mm512_add_epi32(s, n)),
                                                   _mm512_max_epi32(_mm512_set1_epi32(from), s)),
                                  _mm512_set1_epi32(need))));
#endif
      if (__builtin_expect(k < 16, 1)) return u + k / 4;
    }
  };
  const int LA = r.A.f.L, LB = r.B.f.L;
  const Dun *a = holds(r.A.un, a0, a1), *b = holds(r.B.un, b0, b1), *p = a->n < b->n ? a : b, *q = a->n < b->n ? b : a;
  const int has = -(p->n > 0);
  return {(float)std::min(LA, LB),
          (float)std::max(LA, LB),
          float(has & p->n | ~has & std::min(LA, LB)),
          float(-has),
          __builtin_fmaf(P.odds * -has, p->small * q->large, 1e-3f),  // 1e-3 keeps it over zero for lg()
          float(has & (a0<(int)a->s | a1> int(a->s + a->n) | b0<(int)b->s | b1> int(b->s + b->n))),
          1.f + std::min(a0, b0) + std::min(LA - a1, LB - b1),
          (float)std::min(a1 - a0, b1 - b0)};
}

// x / y, limited to 1.5.
static inline F ratio(F x, F y) { return _mm512_min_ps(x / y, all(1.5f)); }

// What the inputs of net 0 are made from, one row in each lane: the fields of Box and Row; n: pairs, nb: blocks of the
// line; q: pairs by the rigid fit, lq: ln(1 + q), ts: their share, pl: sure residues (lean_fit.h); pay: as pay0, pay1
// of best().
struct Rows {
  F lo, hi, unit, has, odds, part, room, span, n, nb, s, src, q, lq, ts, id, pl, pay[2];
};

// The NX inputs of net 0: first ten logarithms (lg), then plain numbers and ratios, then zeros.
static inline void inputs(const Rows& r, F* x) {
  int k = 0;
  for (F v : {r.n, r.lo, r.hi, r.unit, r.odds, r.room, r.span, r.nb, r.pay[0], r.pay[1]}) x[k++] = lg(v);
  for (F v : {r.has, r.src, r.s, r.part, r.lq, r.ts, ratio(r.n, r.lo), ratio(r.n, r.unit), ratio(r.q, r.lo),
              ratio(r.q, r.unit), ratio(r.q, r.n), ratio(r.nb, r.n), ratio(r.id, all(1)), ratio(r.pl, all(1))})
    x[k++] = v;
  while (k < NX) x[k++] = all(0);
}

// eval() and best() of net 0 for sixteen rows, one in each lane. x: the NX inputs from inputs(), overwritten; pay,
// pairs: as in best(). Choices NO - 2 * MORE .. NO - MORE - 1 (those with GATE) cost more later on: the cost of entry k
// + MORE times the chance in that entry. toll: what all choices but the first cost besides. Returns the number of the
// choice; us receives what it will cost in microseconds. loose (plain x86-64 alone): us may be off by what it receives.
static inline __m512i choose(const Net& N, F* x, const F* pay, F pairs, F toll, F& us, F* loose = nullptr) {
  int n = 0;
  F h[16], y[16];
  // Normalise the inputs in use, limit them to -4..4 and pack them to the front, as in eval().
  for (uint32_t u = N.used; u; u &= u - 1) {
    const int k = _tzcnt_u32(u);
    x[n++] = _mm512_min_ps(_mm512_max_ps((x[k] - all(N.mu[k])) * all(N.by[k]), all(-4)), all(4));
  }
  while (n < N.nx) x[n++] = all(0);
#ifdef S128_SSE2
  if (__m512i at; q::choose(N, x, y, pay, pairs, toll, at, us, loose)) return at;
#elif SS_NARROW
  layer(N, x, h, y);
#else
  // Adds m inputs to eight sums at a time; even and odd inputs are summed apart, in the order of eval().
  auto sums = [](F(&s)[2][8], const F* in, int m, const float* w, int by) {
    for (int i = 0; i < m; i += 2, w += 2 * by)
#pragma GCC unroll 16
      for (int k = 0; k < 16; k++)
        s[k / 8][k % 8] = _mm512_fmadd_ps(in[i + k / 8], all(w[k / 8 * by + k % 8]), s[k / 8][k % 8]);
  };
  // g = 0, 8: the inner nodes; g = 16, 24: the outputs, which also read the inner nodes.
  for (int g = 0; g < 32; g += 8) {
    F s[2][8];
    for (int k = 0; k < 8; k++) s[0][k] = all(N.b[g / 16][g % 16 + k]), s[1][k] = all(0);
    sums(s, x, N.nx, N.w[0][0] + g, 32);
    if (g >= 16) sums(s, h, 16, N.v[0] + g - 16, 16);
    for (int k = 0; k < 8; k++) {
      const F t = s[0][k] + s[1][k];
      if (g < 16) h[g + k] = soft(t);
      else y[g - 16 + k] = chance(t);
    }
  }
#endif
  F most = all(0);
  __m512i at = _mm512_setzero_si512();
  auto cost = [&](int k) { return _mm512_fmadd_ps(all(N.c1[k]), pairs, all(N.c0[k])); };
  for (int k = 0; k < N.n; k++) {
    F c = cost(k);
    if (k >= NO - 2 * MORE && k < NO - MORE) c = _mm512_fmadd_ps(cost(k + MORE), y[k + MORE], c);
    // Instead of charging the toll to all other choices it is credited to the first.
    const F u = _mm512_fmadd_ps(y[k], pay[0], _mm512_fmsub_ps(y[k + NO], pay[1], k ? c : c - toll));
    const __mmask16 up = k ? _mm512_cmp_ps_mask(u, most, _CMP_GT_OQ) : 0xffff;
    most = _mm512_mask_mov_ps(most, up, u);
    at = _mm512_mask_set1_epi32(at, up, k);
    us = _mm512_mask_mov_ps(us, up, c);
  }
  return at;
}

// The inputs x0, x1 of nets 1 and 2 for line l, whose exact step (parameters y) has just ended with state z. far: 1 if
// a wide step went before; half: the share of the unit that is to be covered; sets l.per = 1 / (half * unit). Returns
// pairs that fit times lDDT, as far as the step could see them.
static inline float behind(const trim3::Par& P, const gx::Par& y, float wide, const gx::Line& z, const Row& r,
                           pol2::Line& l, float far, float half, F& x0, F& x1) {
  // bar: own lDDT 0.4 on the byte scale of z.own (gx::SC, y.thr, y.tg); d: `wide` on that scale.
  const int bar = ceilf(gx::SC * (.5f + (.4f - y.thr) / y.tg)), d = wide * gx::SC / y.tg;
  int m = 0, f[3] = {};  // m: pairs; f: pairs from bar - d, bar, bar + d on
#if SS_NARROW
  m = count(z, bar, d, f);
#else
  for (int i = z.parts; i--;) {
    const uint32_t p = z.was[1][i];  // a part: offset in z.own[0] | pairs << 16
    const int8_t* q = z.own[0] + (p & 0xffff);
    const int n = p >> 16;
    m += n;
    for (int t = 0; t < n; t += 64) {
      const __m512i v = _mm512_loadu_si512(q + t);
      const __mmask64 in = _bzhi_u64(~0ull, std::min(n - t, 64));
      for (int k = 0; k < 3; k++)
        f[k] += __builtin_popcountll(
            _cvtmask64_u64(_mm512_mask_cmpge_epi8_mask(in, v, _mm512_set1_epi8(bar + (k - 1) * d))));
    }
  }
#endif
  const Blk &u = l.b[0], &e = l.b[l.nb - 1];
  const Box x = box(P, r, u.a, e.a + e.n, u.b, e.b + e.n);
  l.per = 1 / (half * x.unit);
  // L: lDDT of the line from the sums of the step (four steps, two directions: 1/8), at least .05.
  const float L = std::max(.125f * (z.sum[2] / (float)std::max(z.sum[0], 1) + z.sum[3] / (float)std::max(z.sum[1], 1)),
                           .05f),
              n = std::max(m, 1), f0 = std::max(z.fit / L, 1.f), f1 = std::max(f[1], 1);
  // x0: lanes 0..8 logarithms, lanes 9..15 plain numbers; x1: ratios.
  x0 =
      _mm512_mask_mov_ps(lg(_mm512_setr_ps(n, x.lo, x.hi, x.unit, x.odds, x.room, x.span, f0, f1, 1, 1, 1, 1, 1, 1, 1)),
                         0xfe00, _mm512_setr_ps(0, 0, 0, 0, 0, 0, 0, 0, 0, r.id, x.has, r.src, r.s, x.part, L, far));
  x1 = ratio(_mm512_setr_ps(f0, f1, f0, f1, f1, f[0], f[2], n, l.nb, 0, 0, 0, 0, 0, 0, 0),
             _mm512_setr_ps(x.unit, x.unit, x.lo, x.lo, n, n, n, std::max(z.m, 1), n, 1, 1, 1, 1, 1, 1, 1));
  return f1 * L;
}

// For the lines h[k], k a bit of `on`, that hold GATE in how[k]: an exact step, the choice, and those of the chosen
// steps that come before xw.h. row(k) gives the Row of line k; o: where new blocks are written; fit[k]: as behind()
// returns it. pick(m, k, net, x0, x1, n) sets how[k[0 .. m)] for m <= 4 lines; x0, x1 always hold four sets of inputs,
// n the pairs.
template <class Of, class Pick> static inline void run(pol2::Work& w, const pol2::Par& P, const Par& G, uint64_t on,
                                                       uint16_t* how, pol2::Line* h, float* fit, Blk*& o, Of row,
                                                       Pick pick) {
  using namespace pol2;
  uint64_t s = 0, x = 0, g = 0, again = 0;
  gx::Sizes sz;
  uint8_t at[64];  // numbers of the lines at work, one for each bit of `on`
  auto exact = [&](uint64_t on, auto y, auto own, auto then) {
    pol2::exact(
        w, y, sz.list(on, at), at,
        [&](int k) {
          const Row r = row(k);
          return pol2::Ends{r.A, r.B, true};
        },
        h, o, own, then);
  };
  auto edge = [&](int k, gx::Line& z) {
    const Row r = row(k);
    touch(w, P, z, r.A, r.B, h[k], o);
  };
  // Note which lines had a sweep (s) or a wide step (g) before; how[] is cleared for the choice.
  for (uint64_t u = on; u; u &= u - 1) {
    const int k = _tzcnt_u64(u);
    sz.add(k, h[k].b, h[k].nb);
    s |= uint64_t(!!(how[k] & SWEEP)) << k;
    g |= uint64_t(!!(how[k] & (FAR | HOP))) << k;
    how[k] = 0;
  }
  // First exact step and choice: c = 0 for lines as they come (net 1), c = 1 for lines after a sweep (net 2).
  for (int c = 0; c < 2; c++)
    exact(
        on & (c ? s : ~s), [&](int) { return G.y + c; }, [](int) { return true; },
        [&](int m, const int* k) {
          F x0[4], x1[4];
          float n[4];
          for (int i = 0; i < m; i++)
            fit[k[i]] =
                behind(P.t, G.y[c], G.wide, w.z->line[i], row(k[i]), h[k[i]], g >> k[i] & 1, P.half, x0[i], x1[i]),
            n[i] = w.z->line[i].m;
          for (int i = m; i < 4; i++) x0[i] = x0[0], x1[i] = x1[0];  // fill up to four with copies of the first
          pick(m, k, 1 + c, x0, x1, n);
          for (int i = 0; i < m; i++)
            // EDGE without a further exact step: the ends of blocks are moved now, from the state at hand.
            if ((how[k[i]] & (EDGE | GROW)) == EDGE) edge(k[i], w.z->line[i]);
        });
  s = g = 0;
  // Collect the chosen steps as bit sets over the lines.
  for (uint64_t u = on; u; u &= u - 1) {
    const int k = _tzcnt_u64(u), b = how[k];
    s |= uint64_t(!!(b & SWEEP)) << k;
    x |= uint64_t(!!(b & STEPS)) << k;
    g |= uint64_t(!!(b & GROW)) << k;
    again |= uint64_t(!!(b & REGROW)) << k;
  }
  // Sweeps; a result replaces the line only if it is sound.
  if (s) {
    int n = 0;
    for (uint64_t u = s; u; u &= u - 1) at[n++] = _tzcnt_u64(u);
    swp::run(
        *w.s, P.s, n,
        [&](int i) {
          const Row r = row(at[i]);
          const Line& l = h[at[i]];
          return swp::Job{r.A.c, r.B.c, r.A.f.L, r.B.f.L, l.b, l.nb, l.i.core ? l.i.score : 0};
        },
        o,
        [&](int i, const Blk* b, int m) {
          const Row r = row(at[i]);
          Line l = h[at[i]];
          l.b = b;
          l.nb = m;
          if (sound(l, r.A.f.L, r.B.f.L)) h[at[i]] = l;
        });
  }
  for (uint64_t u = x; u; u &= u - 1) {
    const int k = _tzcnt_u64(u);
    const Row r = row(k);
    step<STEPS>(w, P, r.A, r.B, h[k], o);
  }
  sz = {};
  // Further exact steps: c = 0 for GROW, c = 1 for REGROW. Parameters follow the step before: 2 after STEPS, 1 after a
  // sweep, else 3.
  for (uint64_t u = g | again; u; u &= u - 1) {
    const int k = _tzcnt_u64(u);
    sz.add(k, h[k].b, h[k].nb);
  }
  for (int c = 0; c < 2; c++) {
    // last(k): EDGE was chosen and this is the final exact step of line k, so the ends are moved from its state.
    auto last = [&](int k) { return (how[k] & (c ? EDGE : EDGE | REGROW)) == EDGE; };
    exact(
        c ? again : g,
        [&](int k) {
          return G.y + (c ? 3 : x >> k & 1 ? 2 : s >> k & 1 ? 1 : 3);
        },
        last,
        [&](int m, const int* k) {
          for (int i = 0; i < m; i++)
            if (fit[k[i]] = std::max(fit[k[i]], w.z->line[i].fit); last(k[i])) edge(k[i], w.z->line[i]);
        });
  }
}
}

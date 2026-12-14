// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// score3.h: part of lean.cpp; the score of a pair computed from its line as printed and its two chains alone.
// The inputs are columns of three kinds: counts over the couples of the line (cnt.h), the sums left by the rigid fit of
// the row (lean_fit.h), and products of the encoded rows of its aligned pairs (head2.h). Chain lengths enter only as
// the reference against which a measure of fit is set.
// The score is a bias plus a weighted sum of clipped columns, read as the log odds that the pair is related
// (weights/score3.bin).

#pragma once
#include "lean_fit.h"
#include "gath.h"
#include "v8.h"

namespace {
namespace s3 {
// The list of columns, in order: T* from the counts of the line, Q* from the rigid fit of the row, H* from the products
// of encoded rows. OLD is the score that steered the earlier work and serves debug output alone.
#define S3_COLS(X) \
  X(TN)            \
  X(TFIT)          \
  X(TOWN)          \
  X(TTOP)          \
  X(TLDDT)         \
  X(TKEPT)         \
  X(TNEAR)         \
  X(TCS)           \
  X(TCL)           \
  X(TBLK)          \
  X(TSPAN)         \
  X(TGAP)          \
  X(QT3)           \
  X(QT8)           \
  X(QG0)           \
  X(QG12)          \
  X(QGN)           \
  X(QTS)           \
  X(QGA)           \
  X(QTB)           \
  X(QNB)           \
  X(QID)           \
  X(QDN)           \
  X(QIDN)          \
  X(QPL)           \
  X(QTL)           \
  X(HD)            \
  X(HM)            \
  X(HN)            \
  X(HO)            \
  X(OLD)           \
  X(S3)

// Index of each column; NCOL is their number.
enum Col {

#define X(n) n,
  S3_COLS(X)
#undef X
      NCOL
};

// Column names as text, in the order of Col; read() matches them against the names in a model file.
const char* const NAME[] = {
#define X(n) #n,
    S3_COLS(X)
#undef X
};

// A linear model over clipped columns: column k is clipped to [lo[k], hi[k]] and weighted by w[k]. used[0..n) lists the
// columns that the model file names. M is the full model; GEO scores by the fit alone (weights/geo3.bin).
struct Model {
  float w[NCOL], lo[NCOL], hi[NCOL], bias;
  int used[NCOL], n;
} M, GEO;

// Reads a model from a built-in text file; the run fails if the file is missing. Each line holds a column name, weight,
// lower and upper clip limit, separated by spaces; the name ONE gives the bias (its weight).
void read(const char* file, Model& M) {
  const Blob b = model_file(file);
  if (!b.p) run_fail("model", "no $", file);
  for (const char *p = (const char*)b.p, *e = p + b.n; p && p < e; p = (const char*)memchr(p, '\n', e - p), p += !!p) {
    const char* ne = strchr(p, ' ');
    char* q;
    const float w = strtof(ne, &q), lo = strtof(q, &q), hi = strtof(q, &q);
    if (!strncmp(p, "ONE ", 4)) M.bias = w;
    for (int k = 0; k < NCOL; k++)
      if (!strncmp(p, NAME[k], ne - p) && !NAME[k][ne - p]) M.w[k] = w, M.lo[k] = lo, M.hi[k] = hi, M.used[M.n++] = k;
  }
}

// Scores sixteen lines at once: x[k] holds column k of all sixteen, one line a lane. Returns bias + sum of w[k] *
// clip(x[k], lo[k], hi[k]) over the columns in use.
inline VF eval(const Model& M, const VF* x) {
  VF s = vf(M.bias);
  for (int i = 0; i < M.n; i++) {
    const int k = M.used[i];
    s = _mm512_fmadd_ps(lesser(greater(x[k], vf(M.lo[k])), vf(M.hi[k])), vf(M.w[k]), s);
  }
  return s;
}

// Slots of Raw, the raw numbers of one line. counts() fills W_N to W_KB: pairs kept, pairs that fit, sum of own lDDT,
// sum of the excess of own lDDT over 0.6, then two totals (NA, KA and NB, KB) for each side of the count. The other
// slots are filled elsewhere; columns() shows how each is used.
enum { W_N, W_FIT, W_OWN, W_TOP, W_NA, W_KA, W_NB, W_KB, W_BLK, W_SPA, W_SPB, W_DOT, W_NET, W_LA, W_LB, W_OLD };

// The raw numbers of one line, indexed by W_*; sixteen floats, the size of one 512-bit vector.
struct alignas(64) Raw {
  float v[16];
};
#if SS_NARROW
// The same as the 512-bit form below, on vectors of eight lanes. In each group of sixteen pairs, x[0] holds pairs 0-3
// and 8-11 and x[1] the others.
inline void counts(const cnt::Work& w, const uint64_t* keep, Raw& r) {
  using v8::Y, v8::ld, v8::nil, v8::both, v8::all16;
  typedef __m256 G;
  auto real = [](float x) { return _mm256_set1_ps(x); };
  const Y bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
  G own[2] = {real(0), real(0)}, top[2] = {real(0), real(0)};
  Y sum[4] = {nil(), nil(), nil(), nil()}, fit = nil();
  int n = 0;
  for (int p = 0; p < w.m; p += 16) {
    const unsigned on = ((const uint16_t*)keep)[p >> 4];
    // k: 16-bit lanes that are all ones for kept pairs, so madd with k yields negated sums, which are subtracted.
    const Y k = _mm256_cmpeq_epi16(both(all16(on), bit), bit);
    G x[2][2];
    V8_ALL (h, 2) {
      // a: the denominators of sixteen pairs, c: their numerators; b avoids a division by zero.
      const Y a = ld(w.nc[h] + 2 * p), c = ld(w.nc[h] + 2 * p + 16), b = _mm256_max_epu16(a, all16(1));
      sum[2 * h] = v8::sub(sum[2 * h], _mm256_madd_epi16(a, k));
      sum[2 * h + 1] = v8::sub(sum[2 * h + 1], _mm256_madd_epi16(c, k));
      x[0][h] = _mm256_div_ps(v8::real(_mm256_unpacklo_epi16(c, nil())), v8::real(_mm256_unpacklo_epi16(b, nil())));
      x[1][h] = _mm256_div_ps(v8::real(_mm256_unpackhi_epi16(c, nil())), v8::real(_mm256_unpackhi_epi16(b, nil())));
    }
    V8_ALL (g, 2) {
      const G o = _mm256_and_ps(_mm256_mul_ps(_mm256_add_ps(x[g][0], x[g][1]), real(.125f)),
                                _mm256_castsi256_ps(g ? _mm256_unpackhi_epi16(k, k) : _mm256_unpacklo_epi16(k, k)));
      own[g] = _mm256_add_ps(own[g], o);
      top[g] = _mm256_add_ps(top[g], _mm256_max_ps(_mm256_sub_ps(o, real(.6f)), real(0)));
      fit = v8::sub(fit, _mm256_castps_si256(_mm256_cmp_ps(o, real(.4f), _CMP_GE_OQ)));
    }
    n += __builtin_popcount(on);
  }
  // Horizontal sums; the results are stored in the order of the W_ slots, as the static_assert checks.
  auto half = [](G x) { return _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x)); };
  const __m128 a = _mm_add_ps(half(own[1]), half(own[0])), b = _mm_add_ps(half(top[1]), half(top[0])),
               c = _mm_add_ps(_mm_movelh_ps(a, b), _mm_movehl_ps(b, a)), d = _mm_add_ps(c, _mm_shuffle_ps(c, c, 0xb1));
  const Y s = _mm256_hadd_epi32(_mm256_hadd_epi32(sum[0], sum[1]), _mm256_hadd_epi32(sum[2], sum[3]));
  __m128i f = _mm_add_epi32(_mm256_castsi256_si128(fit), _mm256_extracti128_si256(fit, 1));
  f = _mm_add_epi32(f, _mm_shuffle_epi32(f, 0x4e));
  f = _mm_add_epi32(f, _mm_shuffle_epi32(f, 0xb1));
  static_assert(W_N == 0 && W_FIT == 1 && W_OWN == 2 && W_TOP == 3 && W_NA == 4 && W_KA == 5 && W_NB == 6 && W_KB == 7,
                "as they are stored");
  _mm_store_ps(r.v, _mm_shuffle_ps(_mm_cvtepi32_ps(_mm_unpacklo_epi32(_mm_cvtsi32_si128(n), f)), d, 0x84));
  _mm_store_ps(r.v + 4, _mm_cvtepi32_ps(_mm_srai_epi32(
                            _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1)), 1)));
}
#else
// Fills W_N to W_KB of r from the counts w, over the pairs whose bit is set in keep (one bit a pair, w.m pairs). For
// each group of sixteen pairs, w.nc[h] holds sixteen 16-bit denominators and then sixteen numerators of side h. Own
// lDDT of a pair = 0.125 * (sum of both ratios): four steps, two directions.
inline void counts(const cnt::Work& w, const uint64_t* keep, Raw& r) {
  VF own = vf(0), top = own;
  VI sum[2] = {vi(0), vi(0)};
  int n = 0, fit = 0;
  for (int p = 0; p < w.m; p += 16) {
    const __mmask16 on = ((const uint16_t*)keep)[p >> 4];
    auto side = [&](int h) {
      const VI x = vi(w.nc[h] + 2 * p);
      // Adds the 16-bit values of the kept pairs, two neighbours a 32-bit lane, for the totals of this side.
      sum[h] = _mm512_mask_add_epi32(sum[h], 0xffff, sum[h],
                                     _mm512_madd_epi16(x, _mm512_maskz_mov_epi16(on * 0x10001u, _mm512_set1_epi16(1))));
      // Numerator over denominator (at least 1) for each of the sixteen pairs.
      return vf(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(x, 1))) /
             vf(greater(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(x)), vi(1)));
    };
    const VF o = _mm512_maskz_mul_ps(on, side(0) + side(1), vf(.125f));
    own = own + o;
    top = top + greater(o - vf(.6f), vf(0));  // the part above 0.6: a pair that fits well
    n += __builtin_popcount(on);
    fit += __builtin_popcount(_mm512_cmp_ps_mask(o, vf(.4f), _CMP_GE_OQ));  // a pair fits from an own lDDT of 0.4 on
  }
  r.v[W_N] = n;
  r.v[W_FIT] = fit;
  r.v[W_OWN] = _mm512_reduce_add_ps(own);
  r.v[W_TOP] = _mm512_reduce_add_ps(top);
  const cpl::Sums x = cpl::totals(sum);
  // The totals are stored halved.
  r.v[W_NA] = x.n1 >> 1;
  r.v[W_KA] = x.c1 >> 1;
  r.v[W_NB] = x.n2 >> 1;
  r.v[W_KB] = x.c2 >> 1;
}
#endif
// Computes the columns of sixteen lines. r: their Raw records transposed, so that r[k] holds slot k of all sixteen as
// float bits; f: the fit columns of their rows; x: the result, x[k] = column k. S3 is not set here.
inline void columns(const VI* r, const Sheet& f, VF* x) {
  auto raw = [&](int k) { return as_f(r[k]); };
  auto l1 = [](VF v) { return vln(v + vf(1)); };
  // n: pairs kept, at least 1; in = 1 / n; lo, hi: 1 / length of the shorter and of the longer chain.
  const VF n = greater(raw(W_N), vf(1)), in = vf(1) / n, lo = vf(1) / lesser(raw(W_LA), raw(W_LB)),
           hi = vf(1) / greater(raw(W_LA), raw(W_LB)), one = vf(1);
  x[TN] = l1(n);
  x[TFIT] = l1(raw(W_FIT));
  x[TOWN] = l1(raw(W_OWN));
  x[TTOP] = l1(raw(W_TOP));
  // The factor 0.125 is that of counts().
  x[TLDDT] = vf(.125f) * (raw(W_KA) / greater(raw(W_NA), one) + raw(W_KB) / greater(raw(W_NB), one));
  x[TKEPT] = l1(vf(.125f) * (raw(W_KA) + raw(W_KB)));
  x[TNEAR] = l1(vf(.5f) * (raw(W_NA) + raw(W_NB)) * in);
  x[TCS] = raw(W_FIT) * lo;  // fitting pairs as a share of the shorter chain
  x[TCL] = raw(W_FIT) * hi;  // and of the longer chain
  x[TBLK] = raw(W_BLK) * in;
  x[TSPAN] = n / greater(raw(W_SPA), raw(W_SPB));
  x[TGAP] = n / lesser(raw(W_SPA), raw(W_SPB));
  static_assert(QPL - QT3 == F_PL - F_QT3 && QTS - QT3 == F_QTS - F_QT3, "in the same order");
  // The columns QT3 to QPL are copied from the fit, which keeps them in the same order.
  for (int k = QT3; k <= QPL; k++) x[k] = f(F_QT3 + k - QT3);
  x[QTL] = x[QTS] * hi * lesser(raw(W_LA), raw(W_LB));  // QTS times shorter length over longer length
  const VF root = ss_rsq(n);
  // The two products, scaled by root (ss_rsq(n)) and as a mean over the n pairs.
  x[HD] = raw(W_DOT) * root;
  x[HM] = raw(W_DOT) * in;
  x[HN] = raw(W_NET) * root;
  x[HO] = raw(W_NET) * in;
  x[OLD] = raw(W_OLD);
}
}
}

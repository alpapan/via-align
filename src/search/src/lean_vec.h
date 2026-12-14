// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_vec.h: part of lean.h; short names for 512-bit vector operations, vector logarithm and exponential, and Sheet.
// Everything here works on sixteen rows at a time, one 32-bit lane per row (VF: sixteen floats, VI: sixteen dwords).
// The transposes (four, rows4, turn, turned) turn sixteen records in memory into vectors that hold one dword of each.
// Sheet holds the byte columns (features) of sixteen rows in that transposed form and evaluates a model on all at once.

typedef __m512 VF;  // sixteen floats, one lane per row
typedef __m512i VI;  // sixteen dwords, one lane per row

inline VF vf(float x) { return _mm512_set1_ps(x); }

inline VF vf(int x) { return _mm512_set1_ps(x); }

inline VF vf(VI x) { return _mm512_cvtepi32_ps(x); }

inline VF vf(const float* p) { return _mm512_loadu_ps(p); }

inline VI vi(int x) { return _mm512_set1_epi32(x); }

inline VI vi(const void* p) { return _mm512_loadu_si512(p); }

// Same result as vi(x), with the broadcast taken directly from memory.
inline VI spread(const uint32_t& x) {
#if SS_NATIVE
  VI r;
  asm("vpbroadcastd %1, %0" : "=v"(r) : "m"(x));
  return r;
#else
  return vi(x);
#endif
}

inline VF lesser(VF a, VF b) { return _mm512_min_ps(a, b); }

inline VF greater(VF a, VF b) { return _mm512_max_ps(a, b); }

inline VI lesser(VI a, VI b) { return _mm512_min_epi32(a, b); }

inline VI greater(VI a, VI b) { return _mm512_max_epi32(a, b); }

inline VI vlow(VI x) { return _mm512_and_si512(x, vi(0xffff)); }  // low 16 bits of every dword

inline VI vhigh(VI x) { return _mm512_srli_epi32(x, 16); }  // high 16 bits of every dword

// Gathers: lane k gets the 4-byte element p[at[k]].
inline VF pick(const float* p, VI at) { return _mm512_i32gather_ps(at, p, 4); }

inline VI pick(const void* p, VI at) { return _mm512_i32gather_epi32(at, p, 4); }

// The lane numbers 0 to 15.
#define LANE _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)

// Mask of the first n lanes.
inline __mmask16 first(int n) { return _bzhi_u32(~0u, n); }

// Shifts x up by K lanes; zeros enter at the low lanes.
template <int K> inline VI up(VI x) { return _mm512_alignr_epi32(x, vi(0), 16 - K); }

inline void put(void* p, VI x) { _mm512_storeu_si512(p, x); }

inline void put(void* p, VF x) { _mm512_storeu_ps(p, x); }

// Stores the lanes selected by m packed at p. A full vector of 64 bytes is written, the rest of it zero.
inline void squeeze(void* p, __mmask16 m, VI x) { put(p, _mm512_maskz_compress_epi32(m, x)); }

inline void squeeze(void* p, __mmask16 m, VF x) { put(p, _mm512_maskz_compress_ps(m, x)); }

inline VF as_f(VI x) { return _mm512_castsi512_ps(x); }

inline VI as_i(VF x) { return _mm512_castps_si512(x); }

inline VI add(VI a, VI b) { return _mm512_add_epi32(a, b); }

inline VI sub(VI a, VI b) { return _mm512_sub_epi32(a, b); }

// Inclusive prefix sum over the lanes, by doubling the shift.
inline VI run_sum(VI x) {
  x = add(x, up<1>(x));
  x = add(x, up<2>(x));
  x = add(x, up<4>(x));
  return add(x, up<8>(x));
}

// Masks over 16-bit elements: the high and the low word of every dword.
enum : uint32_t { HI = 0xaaaaaaaa, LO = 0x55555555 };

// A stretch of residues is packed as from | to << 16. common(): the intersection of two stretches, that is the larger
// from and the smaller to; where they do not overlap, to is not above from.
inline VI common(VI a, VI b) { return _mm512_mask_min_epu16(_mm512_max_epu16(a, b), HI, a, b); }

// Length of a stretch, to - from (negative for an empty intersection).
inline VI span(VI x) { return sub(vhigh(x), vlow(x)); }

// Length of the overlap of two stretches, 0 if there is none.
inline VI shared(VI a, VI b) { return greater(span(common(a, b)), vi(0)); }

// Gathers and transposes: lane j of o[k], k < 4, is dword k of the record p[i[j] >> SH], where i is the sixteen
// uint32_t indices at `at`. The first sixteen bytes of each record are read.
template <int SH = 0, class T> inline void four(const T* p, const void* at, VI* o) {
  const uint32_t* i = (const uint32_t*)at;
  VI r[4];
  for (int g = 0; g < 4; g++) {
    auto x = [&](int k) { return _mm_loadu_si128((const __m128i*)(p + (i[4 * k + g] >> SH))); };
    r[g] = _mm512_mask_broadcast_i32x4(
        _mm512_mask_broadcast_i32x4(_mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(x(0)), 0xf0, x(1)), 0xf00, x(2)),
        0xf000, x(3));
  }
  const VI a = _mm512_unpacklo_epi32(r[0], r[1]), b = _mm512_unpackhi_epi32(r[0], r[1]),
           c = _mm512_unpacklo_epi32(r[2], r[3]), d = _mm512_unpackhi_epi32(r[2], r[3]);
  o[0] = _mm512_unpacklo_epi64(a, c);
  o[1] = _mm512_unpackhi_epi64(a, c);
  o[2] = _mm512_unpacklo_epi64(b, d);
  o[3] = _mm512_unpackhi_epi64(b, d);
}

// The same transpose for sixteen consecutive records of four dwords each, starting at p.
inline void rows4(const void* p, VI* o) {
  const VI* r = (const VI*)p;
  const VI u = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29), v = add(u, vi(2));
  const VI a = _mm512_permutex2var_epi32(vi(r), u, vi(r + 1)), b = _mm512_permutex2var_epi32(vi(r + 2), u, vi(r + 3)),
           c = _mm512_permutex2var_epi32(vi(r), v, vi(r + 1)), d = _mm512_permutex2var_epi32(vi(r + 2), v, vi(r + 3));
  o[0] = _mm512_shuffle_i32x4(a, b, 0x44);
  o[1] = _mm512_shuffle_i32x4(a, b, 0xee);
  o[2] = _mm512_shuffle_i32x4(c, d, 0x44);
  o[3] = _mm512_shuffle_i32x4(c, d, 0xee);
}

// four() with the sixteen indices given in a vector.
template <class T> inline void four(const T* p, VI at, VI* o) {
  alignas(64) uint32_t i[16];
  put(i, at);
  four(p, i, o);
}

// Polynomial for log2(1 + x) / x on (0, 1], degree 5, constant term first; maximal relative error 8.4e-06.
constexpr float LOG2_T5[6] = {1.442683f, -0.72042827f, 0.46918579f, -0.30306288f, 0.14605947f, -0.034445547f};

// Polynomial for 2^x on [-0.5, 0.5], degree 4, constant term first; maximal relative error 2.6e-06.
constexpr float EXP2_H4[5] = {0.99999926f, 0.69312181f, 0.24024745f, 0.05591786f, 0.0095701019f};
constexpr float LN2 = 0.693147181f, LOG2E = 1.44269504f;  // ln 2 and 1 / ln 2

// Evaluates the polynomial with coefficients c (constant term first) at x by Horner's scheme.
template <int N> inline VF poly(const float (&c)[N], VF x) {
  VF p = vf(c[N - 1]);
  for (int k = N - 2; k >= 0; k--) p = _mm512_fmadd_ps(p, x, vf(c[k]));
  return p;
}

// Natural logarithm by lane; requires x > 0. x is split into a factor s.m and an exponent s.e, and the polynomial gives
// log2 of the factor.
inline VF vln(VF x) {
  const SsSplit s = ss_split(x);
  const VF t = s.m - vf(1);
  return _mm512_fmadd_ps(poly(LOG2_T5, t), t, s.e) * vf(LN2);
}

// e^x by lane: 2^y with y = x * LOG2E, split into the nearest integer n and a rest in [-0.5, 0.5].
inline VF vexp(VF x) {
  x = x * vf(LOG2E);
  const VF n = _mm512_roundscale_ps(x, 0);
  return ss_scale(poly(EXP2_H4, x - n), n);
}

// Logistic function 1 / (1 + e^-x) by lane.
inline VF vsigm(VF x) { return vf(1) / (vf(1) + vexp(-x)); }

// Scalar forms, computed through the vector forms so that both give the same values.
inline float ln(float x) { return _mm512_cvtss_f32(vln(vf(x))); }

inline float ex(float x) { return _mm512_cvtss_f32(vexp(vf(x))); }

// Quantises values of column k to bytes: (v - FLO[k]) / FSTEP[k], rounded and clamped to 0..255; the vector form of
// to_byte.
inline VI to_bytes(int k, VF v) {
  return lesser(greater(_mm512_cvtps_epi32((v - vf(FLO[k])) * vf(1 / FSTEP[k])), vi(0)), vi(255));
}

// The inverse of to_bytes: FLO[k] + q * FSTEP[k].
inline VF of_bytes(int k, VI q) { return _mm512_fmadd_ps(vf(q), vf(FSTEP[k]), vf(FLO[k])); }

// Transposes the 16 x 16 matrix of dwords r and calls out(k, v) once for each row k of the result, not in rising order
// of k.
template <class Out> inline void turn(const VI* r, Out out) {
  VI u[16];
  for (int i = 0; i < 16; i += 4) {
    const VI a = _mm512_unpacklo_epi32(r[i], r[i + 1]), b = _mm512_unpackhi_epi32(r[i], r[i + 1]),
             c = _mm512_unpacklo_epi32(r[i + 2], r[i + 3]), d = _mm512_unpackhi_epi32(r[i + 2], r[i + 3]);
    u[i] = _mm512_unpacklo_epi64(a, c);
    u[i + 1] = _mm512_unpackhi_epi64(a, c);
    u[i + 2] = _mm512_unpacklo_epi64(b, d);
    u[i + 3] = _mm512_unpackhi_epi64(b, d);
  }
  for (int c = 0; c < 4; c++) {
    const VI a = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x44), b = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xee),
             d = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x44), e = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xee);
    out(c, _mm512_shuffle_i32x4(a, d, 0x88));
    out(4 + c, _mm512_shuffle_i32x4(a, d, 0xdd));
    out(8 + c, _mm512_shuffle_i32x4(b, e, 0x88));
    out(12 + c, _mm512_shuffle_i32x4(b, e, 0xdd));
  }
}
#if SS_V3
// 256-bit form of four(): p(k), k < 8, points to sixteen bytes of record k; lane k of o[j], j < 4, is dword j of it.
template <class At> V8 void four8(At p, v8::Y* o) {
  const v8::Y r0 = v8::halves(p(0), p(4)), r1 = v8::halves(p(1), p(5)), r2 = v8::halves(p(2), p(6)),
              r3 = v8::halves(p(3), p(7)), a = _mm256_unpacklo_epi32(r0, r1), b = _mm256_unpackhi_epi32(r0, r1),
              c = _mm256_unpacklo_epi32(r2, r3), d = _mm256_unpackhi_epi32(r2, r3);
  o[0] = _mm256_unpacklo_epi64(a, c);
  o[1] = _mm256_unpackhi_epi64(a, c);
  o[2] = _mm256_unpacklo_epi64(b, d);
  o[3] = _mm256_unpackhi_epi64(b, d);
}
#endif
#if SS_NARROW
// Transposes the first 4 * Q dwords of the sixteen records at row(k): lane k of o[j] is dword j of record k. This form
// works on 256-bit halves and writes only o[0 .. 4 * Q).
template <int Q, class Row> V8 void turned(Row row, VI* o) {
  V8_ALL (h, 2) {
    const char* p[8];
    V8_ALL (k, 8) p[k] = (const char*)row(8 * h + k);
    V8_ALL (q, Q) {
      v8::Y x[4];
      four8([&](int k) { return p[k] + 16 * q; }, x);
      V8_ALL (j, 4) v8::st((char*)(o + 4 * q + j) + 32 * h, x[j]);
    }
  }
}
#endif
// The NF byte columns (features) of sixteen rows, one lane per row. Columns are set by put(k, values) or bytes(k, q),
// give() writes all columns of up to sixteen rows; eval() is the vector form of the eval() of lean.h.
struct Sheet {
  VI x[NF / 4];  // x[g]: columns 4g .. 4g+3, one byte each in a lane's dword

  void clear() {
    for (VI& v : x) v = vi(0);
  }

  // Sets column k to the low bytes of the lanes of q; the other three columns of the dword stay.
  void bytes(int k, VI q) {
    x[k / 4] = _mm512_mask_mov_epi8(x[k / 4], 0x1111111111111111ull << k % 4, _mm512_slli_epi32(q, 8 * (k % 4)));
  }

  // Column k as integers 0..255.
  VI bytes(int k) const { return _mm512_and_si512(_mm512_srli_epi32(x[k / 4], 8 * (k % 4)), vi(255)); }

  // Sets column k from real values, quantised by to_bytes.
  void put(int k, VF v) { bytes(k, to_bytes(k, v)); }

  // Column k as real values.
  VF operator()(int k) const { return of_bytes(k, bytes(k)); }

  // Writes all columns back to row(k), k < n; the lanes from n on go to a dummy record of the thread.
  template <class Row> void give(int n, Row row) const {
    static thread_local Cols none;
    for (int h = 0; h < NF; h += 64)
      turn(x + h / 4, [&](int k, VI v) { _mm512_store_si512((k < n ? row(k) : none).q + h, v); });
  }

  // Score of model m for the sixteen rows: bias + unit * (integer dot product of clamped columns and weights).
  VF eval(int m) const {
    const Model& M = MD[m];
    VI s = vi(0), t = s;
    // One pass per group g of four columns that the model uses (bits of M.used).
    for (uint32_t u = M.used; u; u &= u - 1) {
      const int g = __builtin_ctz(u);
      // layout of Model: w[0] even, w[16] odd columns of g
      const int32_t* w = (const int32_t*)M.w + g / 16 * 32 + g % 16;
      // Clamps each byte to the range [lo, hi] of its column, then multiplies the even and the odd bytes, widened to 16
      // bits, by pairs of 16-bit weights and sums them into s and t.
      const VI y = _mm512_min_epu8(_mm512_max_epu8(x[g], vi(((const int32_t*)M.lo)[g])), vi(((const int32_t*)M.hi)[g]));
      dpwssd(s, _mm512_and_si512(y, vi(0xff00ff)), vi(w[0]));
      dpwssd(t, _mm512_srli_epi16(y, 8), vi(w[16]));
    }
    return _mm512_fmadd_ps(vf(M.unit), vf(_mm512_add_epi32(s, t)), vf(M.bias));
  }
};

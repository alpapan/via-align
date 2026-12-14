// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// fit16_sse2.h: part of fit16_v3.h, judge(), weigh() and columns() for plain x86-64; the same numbers as the other
// forms. SSE2 has no rounding product of words: the coordinates of A are doubled SH times beforehand, as far as their
// range allows, which shortens it. Tables are read from memory (Quick), with indices stored one pass ahead.
// A squared length saturates here where the other forms may wrap round (x = y = -32768); such a batch takes their code.

namespace q {
S2_MORE

S2_IN Q half(Q x) { return _mm_avg_epu16(x, zero()); }  // (x + 1) >> 1 of unsigned words

// s + x r / 2^15, rounded, for x given times 2^SH.
template <int SH> S2_IN Q more(Q s, Q x, Q r) {
  if (SH == 2) return here(add16(s, _mm_srai_epi16(add16(_mm_mulhi_epi16(x, r), q::w16(1)), 1)));
  if (SH == 1) return here(add16(here(add16(s, _mm_mulhi_epi16(x, r))), _mm_srli_epi16(_mm_mullo_epi16(x, r), 15)));
  return here(add16(s, _mm_mulhrs_epi16(x, r)));
}

// R a + t - b for the eight places at p: x, y, z of a and of b lie `by` bytes apart, the entries of the pose r BY
// vectors apart.
template <int SH, int BY> S2_IN void off(const char* p, int by, const Q* r, Q* e) {
  Q a[3];
  for (int k = 0; k < 3; k++) a[k] = _mm_slli_epi16(q::ld(p + by * k), SH);
  for (int k = 0; k < 3; k++) {
    e[k] = sub16(r[BY * (9 + k)], q::ld(p + by * (3 + k)));
    for (int j = 0; j < 3; j++) e[k] = more<SH>(e[k], a[j], r[BY * (3 * k + j)]);
  }
}

// The squared length of ysq() where it is under 8192, else 8192 or more. low keeps the least x.
S2_IN Q length(Q x, Q y, Q z, Q& low) {
  auto sq = [](Q u) {
    u = _mm_adds_epi16(u, u);
    return half(_mm_mulhi_epi16(u, u));
  };
  low = _mm_min_epi16(low, x);
  return add16(add16(sq(x), sq(y)), sq(z));
}

S2_IN bool sound(Q low) { return !_mm_movemask_epi8(_mm_cmpeq_epi16(low, q::w16(-32768))); }

// begin() and end() of fit16_v3.h, four lanes at a time. Quarter r of a set of sixteen lanes lies 16 r bytes into its
// vectors; that of a Half or Root of eight lanes 16 (r & 1) bytes.
static __attribute__((noinline)) void begin(const Sums* m, int n, Half* t, Root& root) {
  typedef s2::Fused<1> F;
  typedef s2::Fused<4> G;
  for (int k = 0; k < n; k++) {
    G a, b, c, x, y, z;
#pragma GCC unroll 1
    for (int r = 0; r < 4; r++) {
      sup::Sum<F> s;
      sup::Part<F> p;
      auto get = [&](F& f, int j) { f.set(0, _mm_cvtepi32_ps(((const Q*)m[k].m)[4 * j + r])); };
      SUP_ALL for (int j = 0; j < 9; j++) get(s.ba[j], j);
      SUP_ALL for (int j = 0; j < 3; j++) get(s.a[j], 9 + j), get(s.b[j], 12 + j), s.b[j] = s.b[j] * bc(1 / 32768.f);
      get(s.w, 15);
      s.w = s.w * bc(1 / 32768.f);
      sup::open(s, p);
      Half& o = t[2 * k + (r >> 1)];
      auto put = [&](W<1>& w, const F& f) { ((__m128*)w.x)[r & 1] = *f.f; };
      SUP_ALL for (int j = 0; j < 9; j++) put(o.B[j], p.B[j]), put(o.C[j], p.C[j]);
      SUP_ALL for (int j = 0; j < 3; j++) put(o.ca[j], p.ca[j]), put(o.cb[j], p.cb[j]);
      put(o.n2, p.n2);
      put(o.det, p.det);
      put(o.c2, p.c2);
    }
    SUP_ALL for (int r = 0; r < 4; r++) {
      const Half& o = t[2 * k + (r >> 1)];
      a.load(r, (const __m128*)o.n2.x + (r & 1));
      b.load(r, (const __m128*)o.det.x + (r & 1));
      c.load(r, (const __m128*)o.c2.x + (r & 1));
    }
    sup::root(a, b, c, x, y, z);
    SUP_ALL for (int r = 0; r < 4; r++) {
      auto put = [&](int j, const G& g) { ((__m128*)(root.v[j] + 2 * k))[r] = g.f[r]; };
      put(0, x);
      put(1, y);
      put(2, z);
    }
  }
  if (s2::small()) fit16::begin(m, n, t, root);
}

static __attribute__((noinline)) void end(Pose* o, int n, const Half* t, const Root& root) {
  typedef s2::Fused<1> F;
#pragma GCC unroll 1
  for (int r = 0; r < 4 * n; r++) {
    const Half& h = t[r >> 1];
    sup::Part<F> p;
    sup::Xf<F> x;
    F k[3];
    auto get = [&](F& f, const void* at) { f.load(0, (const __m128*)at + (r & 1)); };
    SUP_ALL for (int j = 0; j < 9; j++) get(p.B[j], h.B + j), get(p.C[j], h.C + j);
    SUP_ALL for (int j = 0; j < 3; j++) get(p.ca[j], h.ca + j), get(p.cb[j], h.cb + j), get(k[j], root.v[j] + (r >> 1));
    get(p.n2, &h.n2);
    sup::shut(p, k[0], k[1], k[2], x);
    auto put = [&](int j, __m128 v) {
      ((Q*)o[r >> 2].q)[4 * j + (r & 3)] = _mm_shufflehi_epi16(_mm_shufflelo_epi16(_mm_cvtps_epi32(v), 0xa0), 0xa0);
    };
    SUP_ALL for (int j = 0; j < 9; j++)
      put(j, _mm_max_ps(_mm_min_ps(*x.r[j].f * _mm_set1_ps(32768), _mm_set1_ps(32767)), _mm_set1_ps(-32767)));
    SUP_ALL for (int j = 0; j < 3; j++) put(9 + j, *x.t[j].f);
  }
  if (s2::small()) fit16::end(o, n, t, root);
}

// How often the centred coordinates of A may be doubled, 2 at most.
static inline int room(const Work& w) {
  Q lo = zero(), hi = lo;
  for (const char *p = w.a, *end = p + STEP * w.steps; p < end; p += STEP)
    for (int k = 0; k < PB; k += 16) lo = _mm_min_epi16(lo, q::ld(p + k)), hi = _mm_max_epi16(hi, q::ld(p + k));
  hi = _mm_max_epi16(hi, _mm_xor_si128(lo, q::w16(-1)));
  return !_mm_movemask_epi8(_mm_cmpgt_epi16(hi, q::w16(8191))) + !_mm_movemask_epi8(_mm_cmpgt_epi16(hi, q::w16(16383)));
}

// For every d-th searched step from p on, four lanes: the byte offsets into a table by the indices of both pairs, with
// entries of S bytes. Returns the end of the offsets.
template <int SH, int S> S2_IN Q* places(const char* p, const char* end, long d, const Q* r, Q* o, Q& low) {
  for (; p < end; p += d) {
    Q e[3];
    off<SH, 4>(p, 32, anew(r), e);
    *o++ = dot(_mm_srli_epi16(_mm_min_epi16(length(e[0], e[1], e[2], low), q::w16(255)), 2), q::d32(S | 64 * S << 16));
  }
  return o;
}

template <int SH> static __attribute__((noinline)) bool judged(const Par& P, const Work& w, const Pose& pose, int by,
                                                               J* out) {
  Q at[32], low = zero();
  for (int r = 0; r < 4; r++) {
    const char* p = w.some + HALF * (r >> 1) + 16 * (r & 1);
    const Q* end = places<SH, 2>(p + ONE * (by >> 1), p + ONE * w.ns, ONE * by, (const Q*)pose.q + r, at, low);
    uint16_t s[4] = {};
    for (const uint32_t* i = (const uint32_t*)anew(at); i < (const uint32_t*)end; i += 4)
      for (int k = 0; k < 4; k++) s[k] += s128_get<uint16_t>((const char*)P.quick->score + i[k]);
    ((Q*)out)[r] = _mm_setr_epi32(s[0], s[1], s[2], s[3]);
  }
  return sound(low);
}

template <int SH> static __attribute__((noinline)) bool weighed(const Par& P, Work& w, const Pose& pose, Feed& fd) {
  Q at[32], low = zero();
  for (int r = 0; r < 4; r++) {
    char* p = w.some + HALF * (r >> 1) + 16 * (r & 1);
    const Q* end = places<SH, 4>(p, p + ONE * w.ns, ONE, (const Q*)pose.q + r, at, low);
    for (const uint32_t* i = (const uint32_t*)anew(at); i < (const uint32_t*)end; i += 4, p += ONE) {
      if (r & 1) fd.aft();
      auto get = [&](int k) { return first((const char*)P.quick->weight + i[k]); };
      const Q k = _mm_unpacklo_epi64(_mm_unpacklo_epi32(get(0), get(1)), _mm_unpacklo_epi32(get(2), get(3))),
              four = _mm_slli_epi16(k, 2);
      for (int j = 0; j < 3; j++)
        q::st(p + PB + 32 * j, _mm_srai_epi16(add16(_mm_mulhi_epi16(q::ld(p + 32 * j), four), q::w16(1)), 1));
      q::st(p + PB + 96, k);
    }
  }
  return sound(low);
}

template <int SH> static __attribute__((noinline)) bool counted(const Par& P, Work& w, const Pose& pose, Feed& fd) {
  // By step, in w.keep: the offsets into Quick::near, even and kind, each for the first and the second pair.
  enum { NEAR = 0, EVEN = 4, KIND = 8, BY = 16 };
  int32_t(*sum)[LANES] = (int32_t(*)[LANES])w.f;
  Q *const r = (Q*)w.q, e[2][3], was[2] = {q::w16(63), q::w16(63)}, low = zero();
  for (int k = 0; k < 24; k++) {
    const Q* x = (const Q*)pose.q + 4 * (k >> 1) + (k & 1);
    r[k] = _mm_packs_epi32(_mm_srai_epi32(x[0], 16), _mm_srai_epi32(x[2], 16));
  }
  memset(sum, 0, sizeof w.f);
  for (int h = 0; h < 2; h++) off<SH, 2>(w.a + 16 * h, L, r + h, e[h]);
  for (int t0 = 0; t0 < w.steps; t0 += TURN) {
    const int n = std::min<int>(w.steps - t0, TURN);
    for (int h = 0; h < 2; h++) {
      const char *const from = w.a + STEP * t0 + 16 * h, *const end = from + STEP * n;
      Q *o = (Q*)w.keep + h, x[3] = {e[h][0], e[h][1], e[h][2]}, f = was[h];
      // The indices of the pair whose residual vector is x; that of the next pair, at p, takes its place.
      auto pair = [&](const char* p, Q* o) __attribute__((always_inline)) {
        Q y[3];
        o[NEAR] = _mm_slli_epi16(
            _mm_srli_epi16(_mm_min_epi16(length(x[0], x[1], x[2], low), q::w16(1023)), 2), 4);
        off<SH, 2>(p, L, anew(r) + h, y);
        const Q g = _mm_min_epi16(length(sub16(y[0], x[0]), sub16(y[1], x[1]), sub16(y[2], x[2]), low), q::w16(63));
        o[EVEN] = either(g, _mm_slli_epi16(_mm_min_epi16(add16(f, g), q::w16(63)), 6));
        f = g;
        for (int k = 0; k < 3; k++) x[k] = y[k];
      };
      for (const char* p = from; p < end; p += STEP, o += BY) {
        if (h) fd.fore();
        pair(p + 32, o);
        pair(p + STEP, o + 2);
      }
      for (int k = 0; k < 3; k++) e[h][k] = x[k];
      was[h] = f;
      // The labels: upper bytes and top bits are summed; the two classes and a bit for unlike residues make an index.
      Q say = zero(), weak = say;
      o = (Q*)w.keep + h + KIND;
      for (const char* p = from + PC; p < end; p += STEP, o += BY) {
        const Q a[2] = {q::ld(p), q::ld(p + 32)}, b[2] = {q::ld(p + L), q::ld(p + L + 32)};
        for (int k = 0; k < 2; k++) {
          const Q unlike = _mm_min_epi16(q::both(_mm_xor_si128(a[k], b[k]), q::w16(0xf8)), q::w16(8));
          o[2 * k] = either(_mm_slli_epi16(either(q::both(a[k], q::w16(7)), unlike), 5),
                            _mm_srli_epi16(_mm_slli_epi16(b[k], 13), 4));
          say = add16(say, add16(_mm_srli_epi16(a[k], 8), _mm_srli_epi16(b[k], 8)));
        }
        weak = sub8(sub8(weak, over8(zero(), _mm_packs_epi16(a[0], a[1]))), over8(zero(), _mm_packs_epi16(b[0], b[1])));
      }
      weak = add16(_mm_unpacklo_epi8(weak, zero()), _mm_unpackhi_epi8(weak, zero()));
      for (int k = 0; k < 2; k++) {
        auto put = [&](int c, Q x) {
          int32_t* s = sum[c] + 8 * k + 4 * h;
          q::st(s, q::add(q::ld(s), k ? _mm_unpackhi_epi16(x, zero()) : _mm_unpacklo_epi16(x, zero())));
        };
        put(SAY, say);
        put(LOW, weak);
      }
    }
    // Lane by lane: a vector holds the terms of one pair, see Quick.
    for (int j = 0; j < LANES; j++) {
      const Quick& T = *P.quick;
      alignas(16) uint16_t s[4][8];
      Q su = zero(), sv = su, sp = su, sa = su;
      auto pair = [&](const uint16_t* i) __attribute__((always_inline)) {
        const char* c = (const char*)T.kind + i[8 * KIND];
        const Q u = q::ld((const char*)T.near + i[8 * NEAR]),
                v = (Q)_mm_loadh_pi((__m128)_mm_loadl_epi64((const Q*)T.even[i[8 * EVEN]]), (const __m64*)(c + 16));
        su = here(add16(su, u));
        sv = here(add16(sv, v));
        const Q p = half(_mm_mulhi_epu16(here(u), v));
        sp = here(add16(sp, p));
        sa = here(add16(sa, half(_mm_mulhi_epu16(here(add16(p, p)), q::ld(c)))));
      };
      for (const uint16_t *i = (const uint16_t*)w.keep + j, *end = i + 8 * BY * n; i < end; i += 8 * BY)
        pair(i), pair(i + 16);
      q::st(s[0], su);
      q::st(s[1], sv);
      q::st(s[2], sp);
      q::st(s[3], sa);
      const int l = j & 3 | j >> 3 << 2 | (j & 4) << 1;
      sum[TM8][l] += s[0][3];
      sum[TM3][l] += s[0][6];
      sum[TM4][l] += s[0][7];
      sum[G12N][l] += s[1][3];
      sum[NB][l] += s[1][6];
      sum[NID][l] += s[1][7];
      sum[G0][l] += s[2][0];
      sum[G12][l] += s[2][1];
      sum[TB][l] += s[2][4];
      sum[SAME][l] += s[2][5];
      sum[GA][l] += s[3][2];
    }
  }
  for (int l = 0; l < LANES; l++) {
    sum[NP][l] = w.n[l];
    sum[NID][l] += w.n[l] - 2 * w.steps;
    sum[SAY][l] -= sum[LOW][l] << 7;
  }
  fit16::st(sum[G12N], _mm512_add_epi32(fit16::ld(sum[G12N]), absent(P, fit16::ld(w.len), fit16::ld(w.n), w.steps)));
  for (int k = 0; k < NCOL * LANES; k += 4) _mm_store_ps(*w.f + k, _mm_cvtepi32_ps(q::ld(*sum + k)));
  return sound(low);
}

// The steps under their names: the form for the range of the batch, else that of fit16_v3.h.
#define F16_BY(f, ...) (w.sh == 2 ? f<2>(__VA_ARGS__) : w.sh ? f<1>(__VA_ARGS__) : f<0>(__VA_ARGS__))

F16 void judge(const Par& P, const Work& w, const Pose& pose, int by, J* out) {
  if (!F16_BY(judged, P, w, pose, by, out)) fit16::judge(P, w, pose, by, out);
}

F16 void weigh(const Par& P, Work& w, const Pose& pose, Feed& fd) {
  if (!F16_BY(weighed, P, w, pose, fd)) fit16::weigh(P, w, pose, fd);
}

F16 void columns(const Par& P, Work& w, const Pose& pose, Feed& fd) {
  if (!F16_BY(counted, P, w, pose, fd)) fit16::columns(P, w, pose, fd);
}
#undef F16_BY
}  // namespace q

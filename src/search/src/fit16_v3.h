// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// fit16_v3.h: one batch of fit16.h (a rigid fit of sixteen alignments at a time) on 256-bit vectors. It gives the same
// numbers as fit16.h, number for number, and is included by fit16.h.
// Layout: the aligned pairs of each alignment are copied end to end and transposed, with the coordinates of the middle
// pair subtracted. A vector holds one 16-bit number of one pair for all sixteen alignments (lanes), in the lane order
// 0-3, 8-11 | 4-7, 12-15, so that unpacking the vectors of two pairs gives lanes 0-7 and lanes 8-15.
// Tables of 64 16-bit words are read byte by byte, 32 indices at once: one byte shuffle covers sixteen entries, and
// each quarter of a table is stored as its XOR with the next quarter.

// Short names for the 256-bit integer operations used below; a word is 16 bits.
typedef __m256i J;

F16 J yld(const void* p) { return _mm256_load_si256((const J*)p); }

F16 J yldu(const void* p) { return _mm256_loadu_si256((const J*)p); }

F16 void yst(void* p, J x) { _mm256_store_si256((J*)p, x); }

F16 J y8(int x) { return _mm256_set1_epi8(x); }

F16 J y16(int x) { return _mm256_set1_epi16(x); }

F16 J ymul(J a, J b) { return _mm256_mulhrs_epi16(a, b); }  // fixed-point product: a * b / 2^15, rounded

F16 J yadd(J a, J b) { return _mm256_add_epi16(a, b); }

F16 J ysub(J a, J b) { return _mm256_sub_epi16(a, b); }

F16 J yand(J a, J b) { return _mm256_and_si256(a, b); }

F16 J yxor(J a, J b) { return _mm256_xor_si256(a, b); }

F16 J yzero() { return _mm256_setzero_si256(); }

// Byte by byte: b where the top bit of k is set, else a. The asm form emits the blend alone, so that the compiler does
// not first compare k with zero.
F16 J keep(J a, J b, J k) {
#if SS_AVX2
  J r;
  asm("vpblendvb %3, %2, %1, %0" : "=x"(r) : "x"(a), "xm"(b), "x"(k));
  return r;
#else
  return _mm256_blendv_epi8(a, b, k);
#endif
}

// Byte shuffle of the aligned 32-byte table t by the indices i (sixteen entries per 128-bit half); an index byte with
// its top bit set reads 0.
F16 J pick(const void* t, J i) { return _mm256_shuffle_epi8(yld(t), i); }

// Adds the products of the words of a and b to the 32-bit sums s, two adjacent products per sum.
F16 void ydot(J& s, J a, J b) {
  s = _mm256_add_epi32(s, _mm256_madd_epi16(a, b));
  SS_HOLD(s);
}

// Makes p opaque to the optimizer, so that what it points to is read from memory each time instead of being held in one
// of the few registers.
template <class T> F16 T* anew(T* p) {
  asm("" : "+r"(p));
  return p;
}

// Shuffle indices for the four quarters of a 64-entry table, from indices x in 0..63. The added constants set the top
// bit where x lies above quarter k, so that i[k] reads 0 there; at or below it, entry x & 15 is read.
struct Four {
  J i[4];

  F16M Four(J x) : i{_mm256_add_epi8(x, y8(0x70)), _mm256_add_epi8(x, y8(0x60)), _mm256_add_epi8(x, y8(0x50)), x} {}
};

// Low bytes of the table entries at f. The XOR over the quarters from that of the index on restores the entry, as each
// quarter is stored as its XOR with the next.
F16 J low(const Bytes& t, const Four& f) {
  return yxor(yxor(pick(t.lo[0], f.i[0]), pick(t.lo[1], f.i[1])), yxor(pick(t.lo[2], f.i[2]), pick(t.lo[3], f.i[3])));
}

// High bytes of the table entries at f, in the same way.
F16 J high(const Bytes& t, const Four& f) {
  return yxor(yxor(pick(t.hi[0], f.i[0]), pick(t.hi[1], f.i[1])), yxor(pick(t.hi[2], f.i[2]), pick(t.hi[3], f.i[3])));
}

// Interleaves low and high bytes into words. With indices from places(a, b), member a holds the words for its first
// argument and b those for its second.
struct Two {
  J a, b;

  F16M Two(J lo, J hi) : a(_mm256_unpacklo_epi8(lo, hi)), b(_mm256_unpackhi_epi8(lo, hi)) {}
};

// Lookup in a table whose entries are under 256 from the second quarter on: only the first quarter has high bytes.
F16 Two small(const Bytes& t, const Four& f) { return {low(t, f), pick(t.hi[0], f.i[0])}; }

// Table indices from the words of a and b: shifted right by SH, packed to bytes and limited to 63, the last entry of a
// 64-entry table.
template <int SH> F16 J places(J a, J b) {
  return _mm256_min_epu8(_mm256_packus_epi16(_mm256_srli_epi16(a, SH), _mm256_srli_epi16(b, SH)), y8(63));
}

// x^2 + y^2 + z^2 in fixed point (each square divided by 2^15); the last addition saturates as an unsigned word.
F16 J ysq(J x, J y, J z) { return _mm256_adds_epu16(yadd(ymul(x, x), ymul(y, y)), ymul(z, z)); }

// The float vector type with which the templates of sup.h (superposition) are used here: N vectors of eight lanes, that
// is N halves of the sixteen lanes, worked on side by side.
template <int N> struct W {
  __m256 x[N];
  W() = default;

  // A constant: the low half of a 512-bit vector, copied to all N.
  F16M W(V a) {
    for (auto& y : x) y = _mm512_castps512_ps256(a);
  }

  // 32-bit integers converted to floats, in x[0].
  F16M W(J a) : x{_mm256_cvtepi32_ps(a)} {}

#define W_1(f, g)                           \
  friend F16M W f(const W& a) {             \
    W r;                                    \
    for (int i = 0; i < N; i++) r.x[i] = g; \
    return r;                               \
  }
#define W_2(f, g)                                           \
  friend F16M W f(const W& a, const W& b) {                 \
    W r;                                                    \
    for (int i = 0; i < N; i++) r.x[i] = g(a.x[i], b.x[i]); \
    return r;                                               \
  }
#define W_3(f, g)                                                   \
  friend F16M W f(const W& a, const W& b, const W& c) {             \
    W r;                                                            \
    for (int i = 0; i < N; i++) r.x[i] = g(a.x[i], b.x[i], c.x[i]); \
    return r;                                                       \
  }
  // Reciprocals and roots are exact quotients and square roots; no estimating instruction is used.
  W_1(rcp, _mm256_div_ps(_mm256_set1_ps(1), a.x[i]))
  W_1(root2, _mm256_sqrt_ps(a.x[i]))
  W_1(rsq, _mm256_div_ps(_mm256_set1_ps(1), _mm256_sqrt_ps(a.x[i])))
  W_2(operator/, _mm256_div_ps)
  W_2(vmax, _mm256_max_ps)
  W_2(operator*, _mm256_mul_ps)
  W_2(operator+, _mm256_add_ps)
  W_2(operator-, _mm256_sub_ps)
  W_3(fma_, _mm256_fmadd_ps)
  W_3(fnma, _mm256_fnmadd_ps)
  W_3(fms, _mm256_fmsub_ps)
};

// The intermediate state of one superposition (sup.h) for eight lanes.
typedef sup::Part<W<1>> Half;

// The three results of sup::root, one vector each for every half of up to NH superpositions.
struct Root {
  __m256 v[3][2 * NH];
};

// Runs sup::root for the N halves t[0..N) side by side and leaves the results in r.
template <int N> F16 void roots(const Half* t, Root& r) {
  W<N> a, b, c;
  for (int i = 0; i < N; i++) a.x[i] = *t[i].n2.x, b.x[i] = *t[i].det.x, c.x[i] = *t[i].c2.x;
  sup::root(a, b, c, *(W<N>*)r.v[0], *(W<N>*)r.v[1], *(W<N>*)r.v[2]);
}

// First part of the superposition for n sets of moments (n is 1 or NH): converts the integer sums to floats, half by
// half, opens the state t[2 * n] and solves for the roots. Sums::m holds sixteen entries of 16 lanes, two vectors each:
// 0-8 cross moments, 9-11 sums of a, 12-14 sums of b, 15 the weight.
static __attribute__((noipa)) void begin(const Sums* m, int n, Half* t, Root& r) {
#pragma GCC unroll 1
  for (int h = 0; h < 2 * n; h++) {
    const J* x = (const J*)m[h >> 1].m + (h & 1);
    sup::Sum<W<1>> s;
    const W<1> unit = bc(1 / 32768.f);  // a weight k counts k / 2^15
    for (int k = 0; k < 9; k++) s.ba[k] = x[2 * k];
    for (int k = 0; k < 3; k++) s.a[k] = x[18 + 2 * k], s.b[k] = W<1>(x[24 + 2 * k]) * unit;
    s.w = W<1>(x[30]) * unit;
    sup::open(s, t[h]);
  }
  if (n == 1) roots<2>(t, r);
  else roots<2 * NH>(t, r);
}

// Second part: finishes the n superpositions and writes them as words. Pose::q holds twelve entries of 16 lanes, two
// vectors each: 0-8 the rotation times 2^15, limited to +-32767; 9-11 the translation, rounded to whole units.
static __attribute__((noipa)) void end(Pose* o, int n, const Half* t, const Root& r) {
  // Shuffle that copies the low word of every 32-bit lane into both of its words.
  const J twice =
      _mm256_set_epi32(0x0d0c0d0c, 0x09080908, 0x05040504, 0x01000100, 0x0d0c0d0c, 0x09080908, 0x05040504, 0x01000100);
  auto all = [](float x) { return _mm256_set1_ps(x); };
#pragma GCC unroll 1
  for (int h = 0; h < 2 * n; h++) {
    J* q = (J*)o[h >> 1].q + (h & 1);
    sup::Xf<W<1>> x;
    sup::shut(t[h], (const W<1>&)r.v[0][h], (const W<1>&)r.v[1][h], (const W<1>&)r.v[2][h], x);
    for (int k = 0; k < 9; k++)
      q[2 * k] = _mm256_shuffle_epi8(_mm256_cvtps_epi32(_mm256_max_ps(
                                         _mm256_min_ps(_mm256_mul_ps(*x.r[k].x, all(32768)), all(32767)), all(-32767))),
                                     twice);
    for (int k = 0; k < 3; k++) q[18 + 2 * k] = _mm256_shuffle_epi8(_mm256_cvtps_epi32(*x.t[k].x), twice);
  }
}

// Where the alignments of a batch begin and end in memory.
struct alignas(64) Plan {
  const char *from[2 * LANES], *to[2 * LANES];  // first residue and one past the last; 2j: chain A, 2j + 1: B
  const Job* job;
  int most;  // largest Job::n of the batch
};

// Fills p from the LANES jobs at job; each job must have at least one block.
static inline void plan(const Job* job, Plan& p) {
  p.job = job;
  p.most = 0;
  for (int j = 0; j < LANES; j++) {
    const Job& q = job[j];
    const B3 &x = q.blk[0], &y = q.blk[q.nb - 1];
    p.most = std::max(p.most, q.n);
    p.from[2 * j] = (const char*)(q.a + x.a);
    p.from[2 * j + 1] = (const char*)(q.b + x.b);
    p.to[2 * j] = (const char*)(q.a + y.a + y.n);
    p.to[2 * j + 1] = (const char*)(q.b + y.b + y.n);
  }
}

// Prefetches the residues of the next batch, one chain of one job per call: fore() forwards from the first aligned
// residue, aft() backwards from the last. With more false both do nothing. It affects speed only.
struct Feed {
  const char *const *on, *const *end, *const *back, *const *last;  // next and end pointer of fore(), then of aft()
  long ahead, behind;  // 128-byte steps fetched per call of fore(), of aft()

  Feed(const Plan& p, bool more)
      : on(p.from),
        end(on + (more ? 32 : 0)),
        back(p.to),
        last(back + (more ? 32 : 0)),
        ahead(p.most + 81 >> 5),
        behind(p.most + 65 >> 5) {}

  __attribute__((always_inline)) void fore() {
    if (on == end) return;
    const char* a = *on++;
    long k = ahead;
#pragma GCC unroll 1
    do _mm_prefetch(a, _MM_HINT_T0), _mm_prefetch(a + 64, _MM_HINT_T0), a += 128;
    while (--k);
  }

  __attribute__((always_inline)) void aft() {
    if (back == last) return;
    const char* a = *back++;
    long k = behind;
#pragma GCC unroll 1
    do _mm_prefetch(a + 63, _MM_HINT_T0), _mm_prefetch(a - 1, _MM_HINT_T0), a -= 128;
    while (--k);
  }
};

// Sizes and offsets in bytes, except OVER (pairs) and TURN (steps). A step holds two pairs of all sixteen lanes.
enum {
  STEP = 512,  // a step: x y z of A, x y z of B, labels of A and of B
  L = 64,  // one number of a step: two pairs, 16 lanes, 2 bytes
  PB = 192,  // offset of chain B within a step
  PC = 384,  // offset of the labels within a step
  ONE = 320,  // a searched step: a, b, weighted a, weight; eight lanes
  HALF = 33 * ONE,  // the searched steps of one half of the lanes
  NARROW = 21 * 64,  // a short row of pairs end to end; odd count of cache lines
  WIDE = 505 * 64,  // a long row; also an odd count of cache lines
  OVER = 24,  // pairs that are written behind the pairs of a row
  TURN = 64  // steps whose sums stay within a word
};

// The state and buffers of one batch.
struct alignas(64) Work {
  Sums s[NH];  // moments
  Pose h[NH];  // superpositions, on the centred coordinates
  float f[NCOL][LANES];  // result columns by lane
  I mid[8];  // middle pair: x y z of A, 0, x y z of B, FAR; each word twice
  Half half[2 * NH];
  Root root;
  alignas(64) int n[LANES], len[LANES], at[33];  // n: pairs copied by turn(); len: Job::n
  // some: searched steps by halves; rows: rows of NARROW bytes
  alignas(64) char some[2 * HALF], rows[2 * LANES * NARROW];
  J q[12], keep[TURN][8];  // keep: weights that halve() sets aside
  char *a = nullptr, *wide = nullptr;  // a: the transposed steps, on the heap
  Plan plan;
  size_t cap = 0;  // bytes allocated at a
  int steps, ns;  // steps of two pairs; steps that are searched
#ifdef S128_SSE2
  int sh;  // see room() of fit16_sse2.h
#endif
};

// Copies the aligned residues of the sixteen jobs of w.plan end to end into rows BY bytes apart (sixteen rows of chain
// A, then sixteen of B; 8 bytes a residue: x, y, z, label), pads them to one length and transposes them into the steps
// at w.a, centred on the middle pair of each alignment. Sets w.n, w.len, w.steps and w.mid.
template <int BY> static __attribute__((noinline)) void turn(Work& w, char* rows) {
  // Mask r: the first r of the four residues of a vector, which are already written and stay.
  alignas(32) static const int64_t before[4][4] = {{}, {-1}, {-1, -1}, {-1, -1, -1}};
  int most = 0;
  const Job* q = w.plan.job;
  // Copy, in aligned vectors of four residues and at least 128 bytes a block: the loads start up to three residues
  // before a block and run past its end, and the next block overwrites the excess.
  for (int j = 0; j < LANES; j++, q++) {
    const B3 *b = q->blk, *end = b + q->nb;
    char* const o = rows + BY * j;
    long at = 0;
    const Res *A = q->a, *B = q->b;
    do {
      const long n = b->n, r = at & 3;
      const char *x = (const char*)(A + b->a - r), *y = (const char*)(B + b->b - r);
      char* p = o + 8 * (at - r);
      const J k = yld(before[r]);
      yst(p, keep(yldu(x), yld(p), k));
      yst(p + LANES * BY, keep(yldu(y), yld(p + LANES * BY), k));
      for (int t = 32; t < 128; t += 32) yst(p + t, yldu(x + t)), yst(p + t + LANES * BY, yldu(y + t));
      if (__builtin_expect(n + r > 16, 0))
        for (long t = 128; t < 8 * (n + r); t += 32)
          yst(anew(p) + t, yldu(x + t)), yst(p + t + LANES * BY, yldu(y + t));
      at += n & -(long)(n >= MINB);  // a block under MINB pairs is overwritten by the next
    } while (++b < end);
    w.n[j] = at;
    w.len[j] = q->n;
    most = std::max<int>(most, at);
  }
  const long T = w.steps = most + 1 >> 1;
  q = w.plan.job;
  // Padding up to step T: entries that stand for no pair, with A on the middle pair (label cleared) and B at FAR from
  // it. The middle pair itself, the middle residue of the middle block, becomes the second pair of step T.
  for (int j = 0; j < LANES; j++, q++) {
    const B3& m = q->blk[q->nb >> 1];
    int64_t u, v;
    memcpy(&u, q->a + m.a + (m.n >> 1), 8);
    memcpy(&v, q->b + m.b + (m.n >> 1), 8);
    const J none = _mm256_set1_epi64x(u & 0xffffffffffff),
            far = yadd(_mm256_set1_epi64x(v & 0xffffffffffff), _mm256_set1_epi64x(FAR));
    const long at = w.n[j], r = at & 3;
    char *o = rows + BY * j, *p = o + 8 * (at - r);
    const J k = yld(before[r]);
    yst(p, keep(none, yld(p), k));
    yst(p + LANES * BY, keep(far, yld(p + LANES * BY), k));
    for (int t = 32; t < 128; t += 32) yst(p + t, none), yst(p + t + LANES * BY, far);
    for (p += 128; __builtin_expect(p <= o + 16 * T, 0); p += 32) yst(anew(p), none), yst(p + LANES * BY, far);
    memcpy(o + 16 * T + 8, &u, 8);
    memcpy(o + 16 * T + 8 + LANES * BY, &v, 8);
  }
  // w.a needs room for T + 2 steps.
  if (STEP * (T + 2ul) > w.cap) {
    free(w.a);
    w.cap = std::max<size_t>(STEP * (2 * T + 2), 1 << 16);
    w.a = (char*)aligned_alloc(64, w.cap);
  }
  // Transposition, chain by chain. step() turns two residues of all sixteen rows at p into one step: coordinates less
  // (x, y, z) to o, labels to c.
  for (int h = 0; h < 2; h++) {
    auto step = [&](const char* p, char* o, char* c, J x, J y, J z) __attribute__((always_inline)) {
      // Sixteen bytes of row j in the low half and of row j + 4 in the high half, which gives the lane order of the
      // file head.
      auto row = [&](int j) { return _mm256_blend_epi32(yldu(p + BY * j), yldu(p + BY * (j + 4) - 16), 0xf0); };
      // Eight rows transposed: v[0] holds x and y, v[1] z and label of the first residue; v[2] and v[3] those of the
      // second.
      auto four = [&](int j, J* v) {
        const J a = row(j), b = row(j + 1), d = row(j + 2), e = row(j + 3), f = _mm256_unpacklo_epi16(a, b),
                g = _mm256_unpackhi_epi16(a, b), k = _mm256_unpacklo_epi16(d, e), l = _mm256_unpackhi_epi16(d, e);
        v[0] = _mm256_unpacklo_epi32(f, k);
        v[1] = _mm256_unpackhi_epi32(f, k);
        v[2] = _mm256_unpacklo_epi32(g, l);
        v[3] = _mm256_unpackhi_epi32(g, l);
      };
      J u[4], v[4];
      four(0, u);
      four(8, v);
      for (int k = 0; k < 2; k++) {
        yst(o + 32 * k, ysub(_mm256_unpacklo_epi64(u[2 * k], v[2 * k]), x));
        yst(o + L + 32 * k, ysub(_mm256_unpackhi_epi64(u[2 * k], v[2 * k]), y));
        yst(o + 2 * L + 32 * k, ysub(_mm256_unpacklo_epi64(u[2 * k + 1], v[2 * k + 1]), z));
        yst(c + 32 * k, _mm256_unpackhi_epi64(u[2 * k + 1], v[2 * k + 1]));
      }
    };
    const char* p = rows + h * LANES * BY;
    char *o = w.a + PB * h, *c = w.a + PC + L * h, *last = o + STEP * T;
    // Step T comes first, uncentred: its second pair is the middle pair, the centre for all other steps.
    step(p + 16 * T, last, c + STEP * T, yzero(), yzero(), yzero());
    const J x = yld(last + 32), y = yld(last + L + 32), z = yld(last + 2 * L + 32);
    int k = 4 * h;
    // The centre is kept in w.mid in the lane order 0-15, each word twice.
    for (J m : {x, y, z})
      yst(&w.mid[k], _mm256_unpacklo_epi16(m, m)), yst((J*)&w.mid[k++] + 1, _mm256_unpackhi_epi16(m, m));
    w.mid[k] = w16(FAR * h);
    // The first pair of step T is padding and is centred like the rest; the second keeps the raw middle pair.
    yst(last, ysub(yld(last), x));
    yst(last + L, ysub(yld(last + L), y));
    yst(last + 2 * L, ysub(yld(last + 2 * L), z));
    for (; o < last; p += 16, o += STEP, c += STEP) step(p, o, c, x, y, z);
  }
}

// Copies the searched steps (byte offsets w.at[0 .. ns) into w.a) to w.some, ONE bytes a step; the part of lanes 8-15
// lies HALF bytes behind that of lanes 0-7. The two pairs of a step are interleaved word by word, so that one 32-bit
// element holds both pairs of a lane. Also sets the weights of an unweighted fit.
F16 void some(Work& w) {
  // The number of pairs of each line, in both 16-bit words of its element.
  const J n0 = _mm256_mullo_epi32(yld(w.n), _mm256_set1_epi32(0x10001)),
          n1 = _mm256_mullo_epi32(yld(w.n + 8), _mm256_set1_epi32(0x10001));
  char* o = w.some;
  for (int i = 0; i < w.ns; i++, o += ONE) {
    const char* a = w.a + w.at[i];
    const J at = _mm256_set1_epi32((w.at[i] >> 8) * 0x10001 + 0x10000);  // numbers of the step's two pairs, one a word
    for (int k = 0; k < 6; k++) {
      const J x = yld(a + L * k), y = yld(a + L * k + 32), u = _mm256_unpacklo_epi16(x, y),
              v = _mm256_unpackhi_epi16(x, y);
      yst(o + 32 * k, u);
      yst(o + HALF + 32 * k, v);
      // A times the plain weight: 1024 / 32768 = 1 / 32.
      if (k < 3) yst(o + PB + 32 * k, _mm256_srai_epi16(u, 5)), yst(o + HALF + PB + 32 * k, _mm256_srai_epi16(v, 5));
    }
    // Weight 1024 for a pair inside its line, 0 behind its end.
    yst(o + PB + 96, yand(_mm256_cmpgt_epi16(n0, at), y16(1024)));
    yst(o + HALF + PB + 96, yand(_mm256_cmpgt_epi16(n1, at), y16(1024)));
  }
}

// For the searched steps from .. to - 1, splits weighted A and weights, lane by lane, by the half of the line in which
// the step lies. back = false: values of the first half stay, the others move to w.keep[i]. back = true: the saved
// values replace them.
F16 void halve(Work& w, int from, int to, bool back) {
  for (int i = from; i < to; i++)
    for (int h = 0; h < 2; h++) {
      char* o = w.some + HALF * h + ONE * i + PB;
      J* keep = w.keep[i] + 4 * h;
      // lanes whose line has this step in its first half
      const J in = _mm256_cmpgt_epi32(yld(w.n + 8 * h), _mm256_set1_epi32((w.at[i] >> 7) + 2));
      for (int k = 0; k < 4; k++) {
        const J x = yld(o + 32 * k);
        yst(o + 32 * k, back ? keep[k] : yand(in, x));
        keep[k] = _mm256_andnot_si256(in, x);
      }
    }
}

// Weighted sums for the superposition over the searched steps from .. to - 1, a 32-bit integer per lane in s.m: m[3 r +
// c] = sum of b_r * w a_c, m[9 + c] = sum of w a_c, m[12 + r] = sum of w b_r, m[15] = sum of w.
static __attribute__((noinline)) void moments(const Work& w, int from, int to, Sums& s) {
  for (int h = 0; h < 2; h++) {
    const char *first = w.some + HALF * h + ONE * from, *end = first + ONE * (to - from);
    J* o = (J*)s.m + h;
    J m0 = yzero(), m1 = m0, m2 = m0, m3 = m0, m4 = m0, m5 = m0, m6 = m0, m7 = m0;
    for (const char* p = first; p < end; p += ONE) {
      const J x = yld(p + PB), y = yld(p + PB + 32), z = yld(p + PB + 64), k = yld(p + PB + 96), u = yld(p + 96),
              v = yld(p + 128);
      ydot(m0, u, x);
      ydot(m1, u, y);
      ydot(m2, u, z);
      ydot(m3, u, k);
      ydot(m4, v, x);
      ydot(m5, v, y);
      ydot(m6, v, z);
      ydot(m7, v, k);
    }
    o[0] = m0;
    o[2] = m1;
    o[4] = m2;
    o[24] = m3;
    o[6] = m4;
    o[8] = m5;
    o[10] = m6;
    o[26] = m7;
    m0 = m1 = m2 = m3 = m4 = m5 = m6 = m7 = yzero();
    for (const char* p = first; p < end; p += ONE) {
      const J x = yld(p + PB), y = yld(p + PB + 32), z = yld(p + PB + 64), k = yld(p + PB + 96), u = yld(p + 160);
      ydot(m0, u, x);
      ydot(m1, u, y);
      ydot(m2, u, z);
      ydot(m3, u, k);
      // These four are summed in 16-bit words and widened after the loop: the number of steps must keep them in range.
      m4 = yadd(m4, x);
      m5 = yadd(m5, y);
      m6 = yadd(m6, z);
      m7 = yadd(m7, k);
    }
    const J one = y16(1);
    o[12] = m0;
    o[14] = m1;
    o[16] = m2;
    o[28] = m3;
    o[18] = _mm256_madd_epi16(m4, one);
    o[20] = _mm256_madd_epi16(m5, one);
    o[22] = _mm256_madd_epi16(m6, one);
    o[30] = _mm256_madd_epi16(m7, one);
  }
}

// The x, y, z of A at one place (a vector each, `by` bytes apart) and a pointer to those of B behind them. off<BY>(q,
// k, by) is component k of R a + t - b in 16-bit fixed point; the pose q holds R row by row in entries 0-8 and t in
// entries 9-11, an entry every BY vectors.
struct At {
  J x, y, z;
  const char* p;

  F16M At(const char* p, int by) : x(yld(p)), y(yld(p + by)), z(yld(p + 2 * by)), p(p + 3 * by) {}

  template <int BY> F16M J off(const J* q, int k, int by) const {
    return yadd(yadd(ymul(x, q[BY * 3 * k]), ymul(y, q[BY * (3 * k + 1)])),
                yadd(ymul(z, q[BY * (3 * k + 2)]), ysub(q[BY * (9 + k)], yld(p + by * k))));
  }
};

// Squared distances of the pairs at two places a and b of w.some under the pose q, as bytes that index the tables:
// those of a in the low and those of b in the high 8 bytes of each 128-bit half.
F16 J apart(const J* q, const At& a, const At& b) {
  J s, t;
  for (int k = 0; k < 3; k++) {
    const J u = a.off<2>(q, k, 32), v = b.off<2>(q, k, 32), x = ymul(u, u), y = ymul(v, v);
    // The last addition saturates, so that a large distance stays large.
    s = !k ? x : k < 2 ? yadd(s, x) : _mm256_adds_epu16(s, x);
    t = !k ? y : k < 2 ? yadd(t, y) : _mm256_adds_epu16(t, y);
    SS_HOLD(s);
    SS_HOLD(t);
  }
  return places<2>(s, t);
}

// Scores a pose on every by-th searched step, from step by / 2 on: the sum of the entries of table P.bs at the squared
// distances. out[h] gets one 32-bit sum per lane for lanes 8 h .. 8 h + 7.
static __attribute__((noinline)) void judge(const Par& P, const Work& w, const Pose& pose, int by, J* out) {
  // Mask for an odd count of places: the second place of the last round gets index 63, the last table entry.
  alignas(32) static const int64_t none[2][4] = {{}, {0, 0x3f3f3f3f3f3f3f3f, 0, 0x3f3f3f3f3f3f3f3f}};
  for (int h = 0; h < 2; h++) {
    const char *p = w.some + HALF * h + ONE * (by >> 1), *end = w.some + HALF * h + ONE * w.ns;
    J lo = yzero(), hi = lo;
    const long d = ONE * by;
    for (; p < end; p += 2 * d) {
      const bool odd = p + d >= end;
      const Four f(
          _mm256_or_si256(apart(anew((const J*)pose.q + h), At(p, 32), At(odd ? p : p + d, 32)), yld(none[odd])));
      const Bytes& t = anew(&P)->bs;
      // Low bytes of the entries are summed in words, high bytes in bytes; only the first quarter of the table is read
      // for high bytes.
      lo = yadd(lo, _mm256_maddubs_epi16(low(t, f), y8(1)));
      hi = _mm256_add_epi8(hi, pick(t.hi[0], f.i[0]));
    }
    lo = yadd(lo, _mm256_slli_epi16(_mm256_maddubs_epi16(hi, y8(1)), 8));
    // Adds the sums of the two places of each lane, in 32 bits.
    out[h] = _mm256_madd_epi16(_mm256_unpacklo_epi16(lo, _mm256_unpackhi_epi64(lo, lo)), y16(1));
  }
}

// Gives all searched steps new weights, from table P.bw at the squared distance under the pose, and stores weighted A
// and the weight, two steps a round. fd.aft() prefetches data of the next batch on the way.
static __attribute__((noinline)) void weigh(const Par& P, Work& w, const Pose& pose, Feed& fd) {
  for (int h = 0; h < 2; h++)
    for (char *p = w.some + HALF * h, *end = p + ONE * w.ns; p < end; p += 2 * ONE) {
      fd.aft();
      fd.aft();
      const At a(p, 32), b(p + ONE, 32);
      const Two k = small(anew(&P)->bw, apart(anew((const J*)pose.q + h), a, b));
      yst(p + PB, ymul(k.a, a.x));
      yst(p + PB + 32, ymul(k.a, a.y));
      yst(p + PB + 64, ymul(k.a, a.z));
      yst(p + PB + 96, k.a);
      yst(p + ONE + PB, ymul(k.b, b.x));
      yst(p + ONE + PB + 32, ymul(k.b, b.y));
      yst(p + ONE + PB + 64, ymul(k.b, b.z));
      yst(p + ONE + PB + 96, k.b);
    }
}

// Fills w.f[column][lane] with floats: sums over all pairs of each line under the pose, in units of 1/500 (G12N and NB:
// 1/512; counts: 1). Works in rounds of TURN steps, whose sums are kept in 16-bit words; a round makes three passes:
// table indices, terms of the distances, terms of the residue labels.
static __attribute__((noinline)) void columns(const Par& P, Work& w, const Pose& pose, Feed& fd) {
  J(*sum)[2] = (J(*)[2])w.f;
  const J nil = yzero();
  // The pose is narrowed from a 32-bit element to a 16-bit word per lane (its upper word), in the lane order of w.a.
  for (int k = 0; k < 12; k++)
    w.q[k] = _mm256_packus_epi32(_mm256_srli_epi32(((const J*)pose.q)[2 * k], 16),
                                 _mm256_srli_epi32(((const J*)pose.q)[2 * k + 1], 16));
  for (int c = 0; c < NCOL; c++) sum[c][0] = sum[c][1] = nil;
  // Widens the 16-bit sums of a round to 32 bits and adds them to column c.
  auto put = [&](int c, J x) {
    sum[c][0] = _mm256_add_epi32(sum[c][0], _mm256_unpacklo_epi16(x, nil));
    sum[c][1] = _mm256_add_epi32(sum[c][1], _mm256_unpackhi_epi16(x, nil));
  };
  J ex, ey, ez, was = y8(63);  // ex..ez: R a + t - b of the step's first pair; was: last f
  {
    const At a(w.a, L);
    ex = a.off<1>(w.q, 0, L);
    ey = a.off<1>(w.q, 1, L);
    ez = a.off<1>(w.q, 2, L);
  }
  for (int t0 = 0; t0 < w.steps; t0 += TURN) {
    const char* const first = w.a + STEP * t0;
    const int n = std::min<int>(w.steps - t0, TURN);
    // Pass 1: the table indices of a step go to w.keep[t]: [0] and [1] the squared distances on two scales, [2] and [3]
    // the change of the residual vector R a + t - b along the line.
    for (int t = 0; t < n; t++) {
      fd.fore();
      const char* p = first + STEP * t;
      const J* q = anew(w.q);
      J* o = w.keep[t];
      const J d0 = ysq(ex, ey, ez);
      const At a(p + 32, L);
      const J x = a.off<1>(q, 0, L), y = a.off<1>(q, 1, L), z = a.off<1>(q, 2, L), d1 = ysq(x, y, z),
              f0 = ysq(ysub(x, ex), ysub(y, ey), ysub(z, ez));
      o[0] = places<2>(d0, d1);
      o[1] = places<4>(d0, d1);
      q = anew(q);
      const At b(p + STEP, L);
      ex = b.off<1>(q, 0, L);
      ey = b.off<1>(q, 1, L);
      ez = b.off<1>(q, 2, L);
      const J f = _mm256_packus_epi16(_mm256_min_epu16(f0, y16(63)),
                                      _mm256_min_epu16(ysq(ysub(ex, x), ysub(ey, y), ysub(ez, z)), y16(63)));
      // With f the change of the residual vector to the next pair and g that from the pair before (the f of that pair),
      // o[2] = |f|^2 and o[3] = |f|^2 + |g|^2 = (|f + g|^2 + |f - g|^2) / 2, both limited to 63.
      o[2] = f;
      o[3] = _mm256_min_epu8(_mm256_add_epi8(f, _mm256_alignr_epi8(f, was, 8)), y8(63));
      was = f;
    }
    J tm3 = nil, tm4 = nil, tm8 = nil, g0 = nil, g12 = nil, gn = nil;
    // Pass 2: table values. TM3, TM4, TM8 sum the entries of b3, bs, b8 at the distance; G0 and G12 weigh the bs entry
    // by tables b1 at o[2] and bg at o[3]; G12N sums the bg entries. o[4..5] keep the b3 entries and o[6..7] these
    // times the bg entries for pass 3.
    for (int t = 0; t < n; t++) {
      const Par& p = *anew(&P);
      J* o = w.keep[t];
      {
        const Two k = small(p.b8, o[1]);
        tm8 = yadd(tm8, yadd(k.a, k.b));
        SS_HOLD(tm8);
      }
      const Four i(o[0]);
      const Two k3 = small(p.b3, i), k4 = small(p.bs, i);
      tm3 = yadd(tm3, yadd(k3.a, k3.b));
      tm4 = yadd(tm4, yadd(k4.a, k4.b));
      o[4] = k3.a;
      o[5] = k3.b;
      SS_HOLD(tm3);
      SS_HOLD(tm4);
      {
        const Four f(o[2]);
        const Two u(low(p.b1, f), high(p.b1, f));
        g0 = yadd(g0, yadd(ymul(k4.a, u.a), ymul(k4.b, u.b)));
        SS_HOLD(g0);
      }
      const Four g(o[3]);
      const Two u(low(p.bg, g), high(p.bg, g));
      g12 = yadd(g12, yadd(ymul(k4.a, u.a), ymul(k4.b, u.b)));
      // mulhi by 1024 is a shift right by 6
      gn = yadd(gn, yadd(_mm256_mulhi_epu16(u.a, y16(1024)), _mm256_mulhi_epu16(u.b, y16(1024))));
      o[6] = ymul(u.a, o[4]);
      o[7] = ymul(u.b, o[5]);
    }
    put(TM3, tm3);
    put(TM4, tm4);
    put(TM8, tm8);
    put(G0, g0);
    put(G12, g12);
    put(G12N, gn);
    J ga = nil, tb = nil, nb = nil, same = nil, cr = nil, id = nil, lw = nil;
    // Pass 3: labels, a word per residue (A: c[0], c[1]; B: c[2], c[3]). Bits 0-2: a class that indexes the Span
    // tables; bits 3-7: compared between A and B (NID counts equal ones, SAME sums their b3 entries); upper byte:
    // summed in SAY; bit 15: counted in LOW.
    for (int t = 0; t < n; t++) {
      const Par& p = *anew(&P);
      const J *o = w.keep[t], *c = (const J*)(first + STEP * t + PC), a0 = c[0], a1 = c[1], b0 = c[2], b1 = c[3],
              seven = y16(7), up = y16(256);
      const J u = _mm256_packus_epi16(yand(a0, seven), yand(a1, seven)),
              v = _mm256_packus_epi16(yand(b0, seven), yand(b1, seven)), lo = _mm256_min_epu8(u, v),
              hi = _mm256_max_epu8(u, v);
      // Weight of a pair of classes, the same in either order: index = row[larger] + col[smaller], an entry of two
      // bytes.
      auto weight = [&](const Span& s) {
        const J i = _mm256_adds_epu8(pick(s.row, hi), pick(s.col, lo));
        return Two(pick(s.lo, i), pick(s.hi, i));
      };
      {
        const Two x = weight(p.span[0]);
        ga = yadd(ga, yadd(ymul(x.a, o[6]), ymul(x.b, o[7])));
        SS_HOLD(ga);
      }
      {
        const Two x = weight(p.span[1]);
        tb = yadd(tb, yadd(ymul(x.a, o[4]), ymul(x.b, o[5])));
        nb = yadd(nb, yadd(_mm256_mulhi_epu16(x.a, y16(1024)), _mm256_mulhi_epu16(x.b, y16(1024))));
        SS_HOLD(tb);
        SS_HOLD(nb);
      }
      const J e0 = _mm256_cmpeq_epi16(yand(yxor(a0, b0), y16(0xf8)), nil),
              e1 = _mm256_cmpeq_epi16(yand(yxor(a1, b1), y16(0xf8)), nil);
      same = yadd(same, yadd(yand(e0, o[4]), yand(e1, o[5])));
      id = ysub(ysub(id, e0), e1);
      cr = yadd(cr, yadd(yadd(_mm256_mulhi_epu16(a0, up), _mm256_mulhi_epu16(a1, up)),
                         yadd(_mm256_mulhi_epu16(b0, up), _mm256_mulhi_epu16(b1, up))));
      lw = _mm256_sub_epi8(_mm256_sub_epi8(lw, _mm256_cmpgt_epi8(nil, _mm256_packs_epi16(a0, a1))),
                           _mm256_cmpgt_epi8(nil, _mm256_packs_epi16(b0, b1)));
    }
    put(GA, ga);
    put(TB, tb);
    put(NB, nb);
    put(SAME, same);
    put(SAY, cr);
    put(NID, id);
    put(LOW, yadd(_mm256_unpacklo_epi8(lw, nil), _mm256_unpackhi_epi8(lw, nil)));
  }
  // NP is the number of pairs. NID loses the 2 * steps - n padding places of each line; SAY loses the 128 that each set
  // bit 15 added to an upper byte.
  for (int h = 0; h < 2; h++) {
    sum[NP][h] = yld(w.n + 8 * h);
    sum[NID][h] = _mm256_sub_epi32(_mm256_add_epi32(sum[NID][h], sum[NP][h]), _mm256_set1_epi32(2 * w.steps));
    sum[SAY][h] = _mm256_sub_epi32(sum[SAY][h], _mm256_slli_epi32(sum[LOW][h], 7));
  }
  st(sum[G12N], _mm512_add_epi32(ld(sum[G12N]), absent(P, ld(w.len), ld(w.n), w.steps)));
  for (int c = 0; c < NCOL; c++)
    for (int h = 0; h < 2; h++) _mm256_store_ps(w.f[c] + 8 * h, _mm256_cvtepi32_ps(sum[c][h]));
}

// F16_Q: the namespace of the steps that have a form of their own on plain x86-64.
#ifdef S128_SSE2
#include "fit16_sse2.h"
#define F16_Q q::
#else
#define F16_Q
#endif
// Fits one batch of sixteen lines, whose plan lies in w.plan. Leaves the poses in w.h[0], in the centred coordinates of
// w.a, and with cols the sums in w.f[column][lane]. next: the jobs of the following batch, or null; they are planned
// and prefetched here. ask(k), k = 0 .. 3, is called at fixed points between the steps.
template <class A>
static __attribute__((noinline)) void batch(const Par& P, Work& w, const Job* next, bool cols, A ask) {
  Plan& p = w.plan;
  const Par::Kind& kind = P.kind_of(p.job->n);
  // Rows of NARROW bytes in w.rows where the batch fits them, else rows of WIDE bytes in a buffer that is allocated on
  // first use and kept.
  if (8 * (p.most + OVER) <= NARROW) turn<NARROW>(w, w.rows);
  else {
    if (!w.wide) w.wide = (char*)aligned_alloc(64, 2 * LANES * WIDE);
    turn<WIDE>(w, w.wide);
  }
#ifdef S128_SSE2
  w.sh = q::room(w);
#endif
  // w.plan is free now and takes the plan of the next batch, whose data fd prefetches.
  if (next) plan(next, p);
  Feed fd(p, next);
  int lo, hi;
  searched(P, kind, w, lo, hi);
  const int S = w.ns;
  some(w);
  // One start and few steps: a single call covers whole lines, as its 16-bit sums stay in range.
  if (P.starts == 1 && S <= 16) moments(w, 0, S, w.s[0]);
  else {
    // Else the sums over the first and second halves of the lines go to s[1] and s[2], and their total to s[0].
    for (int h = 0; h < 2; h++) halve(w, lo, hi, h), moments(w, h ? lo : 0, h ? S : hi, w.s[h + 1]);
    for (int k = 0; k < 16; k++) w.s[0].m[k] = _mm512_add_epi32(w.s[1].m[k], w.s[2].m[k]);
    if (kind.top == Par::FEW) w.s[1] = w.s[0];
  }
  // begin() and end() turn the sums into poses, one per start.
  F16_Q begin(w.s, P.starts, w.half, w.root);
  ask(0);
  ask(1);
  F16_Q end(w.h, P.starts, w.half, w.root);
  const int by = kind.by;
  J top[2] = {_mm256_set1_epi32(-1), _mm256_set1_epi32(-1)}, t[2];
  // With several starts each lane keeps the pose of the highest score in w.h[0]; on a tie the earlier one stays.
  for (int h = 0; h < NH && P.starts > 1; h++) {
    F16_Q judge(P, w, w.h[h], by, t);
    for (int g = 0; g < 2; g++) {
      const J k = _mm256_cmpgt_epi32(t[g], top[g]);
      J *o = (J*)w.h[0].q + g, *x = (J*)w.h[h].q + g;
      top[g] = _mm256_max_epi32(t[g], top[g]);
      for (int c = 0; h && c < 24; c += 2) o[c] = _mm256_blendv_epi8(o[c], x[c], k);
    }
  }
  ask(2);
  // Refinement: P.steps rounds of new weights and a weighted fit.
  for (int r = 0; r < P.steps; r++)
    F16_Q weigh(P, w, w.h[0], fd), moments(w, 0, S, w.s[0]), F16_Q begin(w.s, 1, w.half, w.root),
        F16_Q end(w.h, 1, w.half, w.root);
  ask(3);
  if (cols) F16_Q columns(P, w, w.h[0], fd);
  // Issues what is left of the prefetches for the next batch.
  while (fd.on != fd.end) fd.fore();
  while (fd.back != fd.last) fd.aft();
}

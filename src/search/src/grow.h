// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// grow.h: lengthens the blocks of sixteen fitted alignments along their diagonals while the added pairs lie close under
// the superposition (pose) of fit16.h.
// Blocks shorter than MINB pairs are dropped first. A "unit" in this file is a place where blocks can grow: a gap with
// room in both chains, or the end of one alignment together with the start of the next.
// A unit may add up to four pairs after the block before it (x) and up to four before the block after it (y). Each side
// takes the count with the best sum of gains; in a gap y yields to x. Blocks that meet are joined.
// Positions are packed in dwords: position in A | position in B << 16. The steps run in the order room, take, form,
// point, gains, join, give, shift.
// Under SS_NARROW grow2.h replaces this 512-bit form.

#pragma once
#include "fit16.h"
#if SS_NARROW
#include "v8.h"
#endif
namespace grow {
using namespace fit16;
using fit16::add;
using fit16::sub;
#if SS_NARROW
#include "grow2.h"
#else
enum : uint32_t { UP = 0xaaaaaaaa };  // epi16 mask: the high word of every dword

// Constant tables: the gain table and the permutation indices of the kernels below. Filled once by prep().
struct Par {
  // t: gain of a pair by distance index. xy, z: collect the coordinates of four pairs a side, those of y in reverse.
  // in: B3 blocks to dwords (a, b) and (n, n); out: the reverse. mid: one coordinate of a Res into both words of a
  // dword. pos: place 0..3 of a pair, compared with the room. unit, best: lane order of gains() on input and on output.
  alignas(64) int16_t t[64], xy[32], z[32], in[2][32], out[32], mid[32], pos[32], unit[32], best[32];
  int8_t both[2][64];  // byte shuffle: word h of a dword into both its words
  int16_t ends[17][8];  // by number of blocks: picks what give() puts in o

  // f: the tables of the fit; price is deducted from the gain of every pair (500 table units for 1). A gain is stored
  // eightfold less one, so the low three bits of a negated sum give its number of pairs (at most four), and of equal
  // sums the one with fewer pairs is the larger.
  void prep(const fit16::Par& f, float price) {
    for (int k = 0; k < 64; k++) {
      t[k] = 8 * (f.ts[k] - lrintf(500 * price)) - 1;
      for (int h : {0, 1}) both[h][k] = (k & 12) + 2 * h + (k & 1);
    }
    for (int w = 0; w < 32; w++) {
      const int at = 32 * (w >> 4) + 4 * (w & 8 ? 7 - (w & 3) : w & 3);
      xy[w] = at + (w >> 2 & 1);
      z[w] = at + 2;
      in[0][w] = w / 2 * 3 + (w & 1);
      in[1][w] = w / 2 * 3 + 2;
      out[w] = w / 3 * 2 + (w % 3 < 2 ? w % 3 : 32);
      mid[w] = w / 2 * 4;
      pos[w] = (w & 3) << 8 | 255;
      unit[w] = (w & 4) + (w >> 3);
      best[w] = (w & 4) + 8 * (w & 3);
    }
    for (int n = 0; n < 17; n++)
      for (int k = 0; k < 8; k++)
        ends[n][k] = k < 4 ? (k & 1) * (30 + 2 * n) + k / 2 : (n & ~1) + (k & 1) + (k & 2) * 16;
  }
};

// Working state of one batch of sixteen lanes (jobs). Arrays by block have one entry more than there are blocks: st =
// start of the block, xp = end of the block before it, rw = its lane in both words. Arrays by unit: us, ux = the same
// start and end, pk = lane | room << 8 (low word for x, high word for y), uc = best sums (x, y), at = addresses of its
// residues. join() reuses us, ux and pk.
struct Work {
  // c: residue arrays, A of lanes 0-7, A of lanes 8-15, then B likewise. lims: chain lengths, packed as positions are
  // (0: the job is left alone). last: copy of upto.
  I c[4], lims, last;
  alignas(64) int32_t upto[LANES];  // blocks kept in lanes 0 .. j
  uint32_t *st = nullptr, *xp, *rw, *us, *ux, *pk, *uc;
  uint16_t* mk;  // per 16 entries: mask of units, mask of lane starts
  uint64_t* at;
  long cap = 0, p, nu;  // cap: entries an array; p: blocks + 1; nu: units
};

static inline __attribute__((always_inline)) I d32(int x) { return _mm512_set1_epi32(x); }

// Mask of the first min(n, 16) lanes.
static inline __attribute__((always_inline)) __mmask16 first(long n) { return _bzhi_u32(~0u, std::min(n, 16l)); }

static inline __attribute__((always_inline)) int bits(__mmask16 k) { return __builtin_popcount(mask_bits(k)); }

// In each dword, the lowest n bits set.
static inline __attribute__((always_inline)) I ones(I n) {
  return _mm512_xor_si512(_mm512_sllv_epi32(d32(-1), n), d32(-1));
}

// Makes the compiler keep x in a vector register as computed here; the value is unchanged.
static inline __attribute__((always_inline)) void hold(I& x) {
#if SS_NATIVE
  asm("" : "+v"(x));
#endif
}

// Same result as _mm512_permutexvar_epi32; the asm form avoids the clearing of the destination that gcc emits first.
static inline __attribute__((always_inline)) I perm(I by, const I& v) {
#if SS_NATIVE
  I o;
  asm("vpermd %2, %1, %0" : "=v"(o) : "v"(by), "vm"(v));
  return o;
#else
  return _mm512_permutexvar_epi32(by, v);
#endif
}

// Hides where a reference comes from, so that its members are addressed from a register with short offsets.
template <class T> static inline __attribute__((always_inline)) T& near(T& x) {
  T* p = &x;
  asm("" : "+r"(p));
  return *p;
}

// Makes the buffers of w large enough for any sixteen of the n jobs; they grow only.
static inline void room(Work& w, const Job* job, int n) {
  long R = 0;
  for (int j = 0; j < n; j++) R = std::max<long>(R, job[j].nb);
  if ((R = 16 * R + 48) <= w.cap) return;
  free(w.st);
  const long m = w.cap = (R | 511) + 49;
  w.st = (uint32_t*)aligned_alloc(64, 64 * m);
  w.xp = w.st + m;
  w.rw = w.xp + m;
  w.us = w.rw + m;
  w.ux = w.us + m;
  w.pk = w.ux + m;
  w.uc = w.pk + m;
  w.at = (uint64_t*)(w.uc + m);
  w.mk = (uint16_t*)(w.at + 4 * m);
  w.rw[-1] = 0x1f001f;  // a lane that no job has: entry 0 starts a lane
}

// Collects the blocks of n <= 16 jobs (sixteen Job records must be readable) into st, xp, rw, dropping those shorter
// than MINB. lim: the lengths of the two chains of each job, packed as positions are; 0: the job is left alone.
static __attribute__((noinline)) void take(const Par& par, Work& work, const Job* job, const uint32_t* lim, int n) {
  const Par& P = near(par);
  Work& w = near(work);
  const I lims = w.lims = _mm512_maskz_loadu_epi32(first(n), lim);
  uint32_t *st_ = w.st, *xp = w.xp, *rw = w.rw;
  const unsigned live = mask_bits(_mm512_test_epi32_mask(lims, lims));
  long p = 0;
  I lane = zero();
  const I least = d32(MINB * 0x10001), i0 = ld(P.in[0]), i1 = ld(P.in[1]);
  // Up to sixteen blocks of 6 bytes. The second load goes beyond byte 64 only if more than ten blocks are left; else it
  // reads the start again, so that nothing far behind the blocks is touched.
  auto take = [&](const B3* b, long hi_at, __mmask16 in) __attribute__((always_inline)) {
    const I lo = ldu(b), hi = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)((const char*)b + hi_at))),
            ab = _mm512_permutex2var_epi16(lo, i0, hi), n = _mm512_permutex2var_epi16(lo, i1, hi);
    const __mmask16 k = _mm512_mask_cmpge_epu32_mask(in, n, least);
    stu(st_ + p, _mm512_maskz_compress_epi32(k, ab));
    stu(xp + p + 1, _mm512_maskz_compress_epi32(k, add(ab, n)));  // the end of a block lies with the next entry
    stu(rw + p, lane);
    p += bits(k);
  };
#pragma GCC unroll 1
  for (int j = 0; j < LANES; j++, lane = add(lane, w16(1))) {
    const B3* b = job[j].blk;
    long left = job[j].nb & -(live >> j & 1);
    take(b, left > 10 ? 64 : 0, first(left));
    if (__builtin_expect(left > 16, 0))
      while ((left -= 16) > 0) take(b += 16, left > 10 ? 64 : 0, first(left));
    w.upto[j] = p;
  }
  // Sentinels: form() finds no room before the first block's entry on side x, and none on side y of the last entry.
  xp[0] = n < LANES ? 0 : lim[LANES - 1];
  st_[p] = 0;
  rw[p] = 0x2f002f;
  w.p = ++p;
}

// Finds the units: the entries with room on side x or y. Fills us, ux, pk, mk and nu.
static __attribute__((noinline)) void form(Work& work) {
  Work& w = near(work);
  const uint32_t *st_ = w.st, *xp = w.xp, *rw = w.rw;
  uint32_t *us = w.us, *ux = w.ux, *pk = w.pk;
  uint16_t* mk = w.mk;
  long nu = 0;
  const long p = w.p;
  const I lims = w.lims;
  for (long k = 0; k < p; k += 16) {
    const __mmask16 in = first(p - k);
    const I s = ld(st_ + k), x = ld(xp + k), r = ld(rw + k), q = ldu(rw + k - 1), g = sub(s, x);
    const __mmask16 f = _mm512_mask_cmpneq_epi32_mask(in, r, q);  // f: first entry of a lane
    // gx: room after the block before (at a lane start: up to the ends of that lane's chains); gy: room before this
    // block (at a lane start: down to position 0). room: the lesser of A and B, at most four pairs; low word x, high
    // word y.
    const I gx = _mm512_mask_sub_epi32(g, f, _mm512_permutexvar_epi32(q, lims), x), gy = _mm512_mask_mov_epi32(g, f, s),
            room = _mm512_min_epu16(_mm512_min_epu16(_mm512_mask_blend_epi16(UP, gx, gy),
                                                     _mm512_rol_epi32(_mm512_mask_blend_epi16(UP, gy, gx), 16)),
                                    w16(4));
    const __mmask16 u = _mm512_mask_test_epi32_mask(in, room, room);
    stu(us + nu, _mm512_maskz_compress_epi32(u, s));
    stu(ux + nu, _mm512_maskz_compress_epi32(u, x));
    stu(pk + nu,
        _mm512_maskz_compress_epi32(u, _mm512_or_si512(_mm512_mask_blend_epi16(UP, q, r), _mm512_slli_epi32(room, 8))));
    mk[k >> 3] = mask_bits(u);
    mk[(k >> 3) + 1] = mask_bits(f);
    nu += bits(u);
  }
  w.nu = nu;
  // Four zero entries behind the last unit, as gains() takes four units at a time.
  for (uint32_t* v : {us, ux, pk}) _mm_storeu_si128((__m128i*)(v + nu), _mm_setzero_si128());
}

// Computes the addresses of the residues at every unit and prefetches them. For each eight units, at holds 8 addresses
// in A and 8 in B at the end ux, then 8 in A and 8 in B at the start us. Also fills w.c from the jobs.
static __attribute__((noinline)) void point(Work& work, const Job* job) {
  static_assert(sizeof(Res) == 8 && sizeof(Job) == 32 && offsetof(Job, b) == 8, "as the places are reckoned");
  Work& w = near(work);
  const uint32_t *us = w.us, *ux = w.ux, *pk = w.pk;
  uint64_t* at = w.at;
  const long nu = w.nu;
  for (int h : {0, 1}) {
    auto four = [&](int k) {
      return _mm512_permutex2var_epi64(ldu(job + 8 * h + k), _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13),
                                       ldu(job + 8 * h + k + 2));
    };
    w.c[h] = _mm512_shuffle_i64x2(four(0), four(4), 0x44);
    w.c[2 + h] = _mm512_shuffle_i64x2(four(0), four(4), 0xee);
  }
  const I c0 = w.c[0], c1 = w.c[1], c2 = w.c[2], c3 = w.c[3], low = _mm512_set1_epi64(0xffff << 3);
  for (long u = 0; u < nu; u += 8, at += 32) {
    auto wide = [&](const uint32_t* v) { return _mm512_cvtepu32_epi64(_mm256_load_si256((const __m256i*)(v + u))); };
    // Address = array of lane j + 8 bytes (sizeof(Res)) * position; A from the low word of v, B from the high word.
    auto put = [&](uint64_t* o, I j, I v) {
      st(o, _mm512_add_epi64(_mm512_permutex2var_epi64(c0, j, c1), _mm512_and_si512(_mm512_slli_epi64(v, 3), low)));
      st(o + 8,
         _mm512_add_epi64(_mm512_permutex2var_epi64(c2, j, c3), _mm512_and_si512(_mm512_srli_epi64(v, 13), low)));
    };
    const I j = wide(pk);
    put(at, j, wide(ux));
    put(at + 16, _mm512_srli_epi64(j, 16), wide(us));
  }
  at = w.at;
  for (long u = 0; u < nu; u += 8, at += 32)
    for (int k = 0; k < 16; k++)
      _mm_prefetch((const char*)at[k] + 31, _MM_HINT_T0), _mm_prefetch((const char*)at[16 + k] - 32, _MM_HINT_T0);
}

// Best sum of gains of every unit, into uc (low word x, high word y), under the poses h, which are taken about the
// middle pairs mid (as Work::mid of fit16.h). Four units at a time; a qword holds the four pairs of x, another those of
// y, in both cases counted outward from the block.
static __attribute__((noinline)) void gains(const Par& par, Work& work, const I* mid, const Pose& h) {
  const Par& P = near(par);
  Work& w = near(work);
  const I* c = &near(*mid);
  Pose q = near(h);
  uint32_t* uc = w.uc;
  const uint32_t* pk = w.pk;
  const Res* const* all = (const Res* const*)w.at;
  for (int k = 0; k < 3; k++) q.q[9 + k] = add(q.q[9 + k], c[4 + k]);
  I xy = ld(P.xy), zz = ld(P.z), unit = ld(P.unit), c0 = c[0], c1 = c[1], c2 = c[2], t0 = ld(P.t);
  hold(xy);
  hold(zz);
  hold(unit);
  hold(c0);
  hold(c1);
  hold(c2);
  hold(t0);
  for (long u = 0, nu = w.nu; u < nu; u += 4) {
    // Loads the four residues after x and the four before y of four units and splits them into planes x, y, z.
    auto turn = [&](const Res* const* r) __attribute__((always_inline)) {
      auto one = [&](int k) __attribute__((always_inline)) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)r[k])),
                                  _mm256_loadu_si256((const __m256i*)(r[16 + k] - 4)), 1);
      };
      const I a = one(0), b = one(1);
      I lo = _mm512_permutex2var_epi16(a, xy, b), z = _mm512_permutex2var_epi16(a, zz, b);
      hold(lo);
      hold(z);
      const I d = one(2), e = one(3), hi = _mm512_permutex2var_epi16(d, xy, e);
      return E{_mm512_unpacklo_epi64(lo, hi), _mm512_unpackhi_epi64(lo, hi),
               _mm512_unpacklo_epi64(z, _mm512_permutex2var_epi16(d, zz, e))};
    };
    const Res* const* at = all + 4 * (u & ~7l) + (u & 4);
    const I e = _mm512_permutexvar_epi16(unit, ldu(pk + u));  // lane | room << 8 for every word
    auto of = [&](const I& v) __attribute__((always_inline)) { return perm(e, v); };
    E x = turn(at);
    x = {sub(x.x, of(c0)), sub(x.y, of(c1)), sub(x.z, of(c2))};
    hold(x.x);
    hold(x.y);
    hold(x.z);
    auto row = [&](int k) __attribute__((always_inline)) {
      I v = add(add(mul(of(q.q[3 * k]), x.x), mul(of(q.q[3 * k + 1]), x.y)),
                add(mul(of(q.q[3 * k + 2]), x.z), of(q.q[9 + k])));
      hold(v);
      return v;
    };
    const E a = {row(0), row(1), row(2)}, y = turn(at + 8);
    // Gain of each pair by table lookup on its squared distance, then prefix sums over the four pairs of a side; sums
    // that reach beyond the room are set to zero. The largest prefix sum of each side is kept.
    I s = _mm512_permutex2var_epi16(t0, fit16::at<2>(sq({sub(a.x, y.x), sub(a.y, y.y), sub(a.z, y.z)})), ld(P.t + 32));
    s = add(s, _mm512_slli_epi64(s, 16));
    s = _mm512_maskz_add_epi16(_mm512_cmpgt_epi16_mask(e, ld(P.pos)), s, _mm512_slli_epi64(s, 32));
    s = _mm512_max_epi16(s, _mm512_shuffle_epi32(s, _MM_PERM_CDAB));
    _mm_store_si128((__m128i*)(uc + u), _mm512_castsi512_si128(_mm512_permutexvar_epi16(
                                            ld(P.best), _mm512_max_epi16(s, _mm512_srli_epi32(s, 16)))));
  }
}

// Lengthens the blocks and joins those that meet. Afterwards us holds the starts of the new blocks and ux, one entry
// later, their ends; pk, by old entry: pairs before it (plus a constant) | new blocks up to and with it << 16.
static __attribute__((noinline)) void join(const Par& par, Work& work) {
  const Par& P = near(par);
  Work& w = near(work);
  const long p = w.p;
  uint32_t *us = w.us, *ux = w.ux, *pk = w.pk;
  const uint32_t *st_ = w.st, *xp = w.xp, *uc = w.uc;
  const uint16_t* mk = w.mk;
  I sum = zero();
  long nb = 0, nu = 0;
  w.last = ld(w.upto);
  for (long k = 0; k < p; k += 16) {
    const __mmask16 u = mk[k >> 3], f = mk[(k >> 3) + 1];
    // n: pairs to add, from the low three bits of the negated best sum (none if it is not positive). x: new end of the
    // block before; s: new start of this block, which in a gap takes only what x has left.
    const I n = _mm512_and_si512(sub(zero(), _mm512_max_epi16(_mm512_maskz_expand_epi32(u, ldu(uc + nu)), zero())),
                                 w16(7)),
            y = _mm512_shuffle_epi8(n, ld(P.both[1])), x = add(ld(xp + k), _mm512_shuffle_epi8(n, ld(P.both[0]))),
            g = sub(ld(st_ + k), x),
            s = sub(ld(st_ + k),
                    _mm512_mask_min_epu32(y, _knot_mask16(f), y, _mm512_min_epu16(g, _mm512_rol_epi32(g, 16))));
    // go: a new block starts here, not joined
    const __mmask16 go = _kor_mask16(_mm512_mask_cmpneq_epi32_mask(first(p - k), s, x), f);
    stu(us + nb, _mm512_maskz_compress_epi32(go, s));
    stu(ux + nb, _mm512_maskz_compress_epi32(go, x));
    // Inclusive prefix sum over the sixteen entries, carried on in sum: low word end - start, high word the count of
    // go.
    I t = _mm512_maskz_sub_epi16(~UP, x, s);
    t = _mm512_mask_or_epi32(t, go, t, d32(0x10000));
    t = add(t, _mm512_alignr_epi32(t, zero(), 15));
    t = add(t, _mm512_alignr_epi32(t, zero(), 14));
    t = add(t, _mm512_alignr_epi32(t, zero(), 12));
    t = add(add(t, sum), _mm512_alignr_epi32(t, zero(), 8));
    sum = perm(d32(15), t);
    st(pk + k, _mm512_mask_add_epi16(t, ~UP, t, s));
    nb += bits(go);
    nu += __builtin_popcount(u);
  }
}

// Writes the new blocks over the old ones of each job. Returns by lane pairs | blocks << 16; 0: the job was left alone.
// o[lane & 3][lane >> 2]: four words, the span in A (from, to) and in B (from, to), then two packed positions, the
// start and the end of the middle block.
static __attribute__((noinline)) I give(const Par& par, Work& work, const Job* job, __m128i (*o)[4]) {
  const Par& P = near(par);
  Work& w = near(work);
  const uint32_t *us = w.us - 1, *ux = w.ux;
  const I now = _mm512_i32gather_epi32(w.last, w.pk, 4), was = _mm512_alignr_epi32(now, d32(*w.pk), 15),
          more = sub(now, was), n = _mm512_srli_epi32(more, 16), ten = _mm512_min_epi32(n, d32(10));
  alignas(64) uint32_t from[LANES], has[LANES], no[LANES];
  st(from, _mm512_srli_epi32(was, 16));
  st(has, ones(add(add(ten, ten), ten)));  // store mask: three words a block, ten at most
  st(no, n);
  const I out = ld(P.out);
#pragma GCC unroll 1
  for (int j = 0; j < LANES; j++) {
    const I s = ldu(us + from[j]), e = ldu(ux + from[j]);
    _mm512_mask_storeu_epi16((B3*)job[j].blk, has[j], _mm512_permutex2var_epi16(s, out, sub(e, s)));
    o[j & 3][j >> 2] = _mm512_castsi512_si128(_mm512_permutex2var_epi16(
        s, _mm512_castsi128_si512(_mm_load_si128((const __m128i*)P.ends[std::min(no[j], 16u)])), e));
  }
  // Lanes with more than ten blocks: the rest in steps of ten, and o computed again without the table.
  for (unsigned g = mask_bits(_mm512_cmpgt_epi32_mask(n, d32(10))); g; g &= g - 1) {
    const int j = __builtin_ctz(g);
    const long c = no[j];
    const uint32_t *s = us + from[j], *e = ux + from[j];
    for (long k = 10; k < c; k += 10)
      _mm512_mask_storeu_epi16((B3*)job[j].blk + k, _bzhi_u32(~0u, 3 * std::min(c - k, 10l)),
                               _mm512_permutex2var_epi16(ldu(s + k), out, sub(ldu(e + k), ldu(s + k))));
    o[j & 3][j >> 2] = _mm_unpacklo_epi64(_mm_unpacklo_epi16(_mm_cvtsi32_si128(*s), _mm_cvtsi32_si128(e[c - 1])),
                                          _mm_setr_epi32(s[c >> 1], e[c >> 1], 0, 0));
  }
  return more;
}

// Moves the translations of the poses from the old middle pairs (mid) to the new ones, the middle pair of the middle
// block that give() left in o. Lanes with more == 0 keep theirs.
static __attribute__((noinline)) void shift(const Par& par, Work& work, const I* mid, Pose& pose, const __m128i (*o)[4],
                                            I more) {
  const Par& P = near(par);
  Work& w = near(work);
  const I* c = &near(*mid);
  Pose& h = near(pose);
  const __mmask16 on = _mm512_test_epi32_mask(more, more);
  const I lo = _mm512_unpackhi_epi32(ld(o[0]), ld(o[1])), hi = _mm512_unpackhi_epi32(ld(o[2]), ld(o[3])),
          ms = _mm512_unpacklo_epi64(lo, hi),
          // packed position of the new middle pair
          at = _mm512_maskz_add_epi32(on, ms, _mm512_srli_epi16(sub(_mm512_unpackhi_epi64(lo, hi), ms), 1));
  I v[4];
  // Gathers the residues there: v[0], v[1] from A (lanes 0-7, 8-15), v[2], v[3] from B.
  for (int k = 0; k < 4; k++) {
    const I x = _mm512_cvtepu32_epi64(k & 1 ? _mm512_extracti64x4_epi64(at, 1) : _mm512_castsi512_si256(at));
    v[k] = _mm512_i64gather_epi64(
        _mm512_add_epi64(w.c[k], _mm512_and_si512(k & 2 ? _mm512_srli_epi64(x, 13) : _mm512_slli_epi64(x, 3),
                                                  _mm512_set1_epi64(0xffff << 3))),
        nullptr, 1);
  }
  auto plane = [&](const I* v, int k) { return _mm512_permutex2var_epi16(v[0], add(ld(P.mid), w16(k)), v[1]); };
  Pose q = h;
  for (int k = 0; k < 3; k++) q.q[9 + k] = add(q.q[9 + k], c[4 + k]);
  const E t = off(q, sub(plane(v, 0), c[0]), sub(plane(v, 1), c[1]), sub(plane(v, 2), c[2]), plane(v + 2, 0),
                  plane(v + 2, 1), plane(v + 2, 2));
  h.q[9] = _mm512_mask_mov_epi32(h.q[9], on, t.x);
  h.q[10] = _mm512_mask_mov_epi32(h.q[10], on, t.y);
  h.q[11] = _mm512_mask_mov_epi32(h.q[11], on, t.z);
}
#endif
}

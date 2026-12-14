// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tail_src.h: part of lean.cpp; for each pair without a line (lean_close.h) it finds where a short line is tried
// (tail.h), and with what score.
// A pair x, y comes with a path through a third chain c: a line x - c and a line c - y. A place is a residue of c that
// lies on both lines, mapped to x and to y. The score is a linear function of the mean over the two families.
// Sixteen pairs are handled at a time, one in each 32-bit lane.

#pragma once
#include "lean_out.h"
#include "v3.h"

namespace {
namespace tail {
// One line of a path: nb blocks at b; h says which field of the blocks counts the third chain c (0: Blk::a, 1: Blk::b).
struct Way {
  const Blk* b;
  int nb, h;
};

// meet() holds at most 16 blocks of p and 15 of q. A line with more is cut to that many consecutive blocks around the
// middle of the range of c that both lines cover.
inline __attribute__((always_inline)) void narrow(Way& p, Way& q) {
  if (__builtin_expect(p.nb <= 16 && q.nb <= 15, 1)) return;
  const int mid =
      std::max((&p.b->a)[p.h], (&q.b->a)[q.h]) + std::min((&p.b[p.nb - 1].a)[p.h], (&q.b[q.nb - 1].a)[q.h]) >> 1;
  auto near = [&](Way& w, int most) {
    int g = 0;
    while (g + most < w.nb && (&w.b[g + most / 2].a)[w.h] < mid) g++;
    w.b += g;
    w.nb = std::min(w.nb, most);
  };
  near(p, 16);
  near(q, 15);
}
#if SS_NARROW
#include "tail2.h"  // the forms used under SS_NARROW below
#else
// Finds the runs of residues of c that lie on both lines. Each block of p takes two 16-bit lanes, which hold it against
// the last two blocks of q that begin before its end. For each lane, o[0] = complement of the run length (at most 2047)
// << 5 | lane, so that the least word is the longest run; o[1], o[2] = first residue of the run in x and in y. Returns
// the mask of the lanes whose run has at least cpl::MINB residues.
inline __attribute__((always_inline)) uint32_t meet(Way p, Way q, VI* o) {
  // Permutation indices into two vectors of blocks, the second of which starts at block 10: field h of block j / 2 for
  // p, of block j % 16 for q. back: 0 for the earlier, 1 for the later of the two blocks of q.
  struct Tab {
    alignas(64) uint16_t p[3][32], q[3][32], back[32], lane[32];

    constexpr Tab() : p(), q(), back(), lane() {
      for (int j = 0; j < 32; j++) {
        for (int h = 0; h < 3; h++)
          p[h][j] = j / 2 * 3 + h + (j >= 20) * 2, q[h][j] = j % 16 * 3 + h + (j % 16 >= 10) * 2;
        back[j] = j % 2;
        lane[j] = j;
      }
    }
  };

  narrow(p, q);
  static constexpr Tab T;
  const Blk *P = p.b, *Q = q.b;
  const int np = p.nb, nq = q.nb, hp = p.h, hq = q.h;
  auto w = [](int x) { return _mm512_set1_epi16(x); };
  // Whole vectors are loaded; lanes beyond np and nq are masked below.
  const VI x0 = vi(P), x1 = vi(P + (np > 10) * 10), y0 = vi(Q), y1 = vi(Q + (nq > 10) * 10);
  const __mmask32 kq = _bzhi_u32(~0u, nq);
  // p0, p1: start and end in c of a block of p (end 0 beyond np); dp: offset from c to x. s, q1, dq: the same for q and
  // y. Beyond nq, q0 is 0xffff and q1 is 0, so that such blocks give no run.
  const VI p0 = _mm512_permutex2var_epi16(x0, vi(T.p[hp]), x1),
           p1 = _mm512_maskz_add_epi16(_bzhi_u32(~0u, 2 * np), p0, _mm512_permutex2var_epi16(x0, vi(T.p[2]), x1)),
           dp = _mm512_sub_epi16(_mm512_permutex2var_epi16(x0, vi(T.p[!hp]), x1), p0),
           s = _mm512_permutex2var_epi16(y0, vi(T.q[hq]), y1), q0 = _mm512_mask_mov_epi16(vi(-1), kq, s),
           q1 = _mm512_maskz_add_epi16(kq, s, _mm512_permutex2var_epi16(y0, vi(T.q[2]), y1)),
           dq = _mm512_sub_epi16(_mm512_permutex2var_epi16(y0, vi(T.q[!hq]), y1), s);
  // Binary search over q0, in all lanes at once, for the last block of q that begins before p1. Odd lanes take that
  // block, even lanes the one before. A negative index reads a lane from 16 on, which is masked since nq <= 15.
  VI t = w(7);
  for (int b = 4; b; b /= 2)
    t = _mm512_mask_add_epi16(_mm512_sub_epi16(t, w(b)), _mm512_cmplt_epu16_mask(_mm512_permutexvar_epi16(t, q0), p1),
                              t, w(b));
  t = _mm512_add_epi16(_mm512_mask_add_epi16(_mm512_sub_epi16(t, w(2)),
                                             _mm512_cmplt_epu16_mask(_mm512_permutexvar_epi16(t, q0), p1), t, w(-1)),
                       vi(T.back));
  const VI from = _mm512_max_epu16(p0, _mm512_permutexvar_epi16(t, s)),
           n = _mm512_subs_epu16(_mm512_min_epu16(p1, _mm512_permutexvar_epi16(t, q1)), from);
  o[0] = _mm512_ternarylogic_epi32(_mm512_slli_epi16(_mm512_min_epu16(n, w(2047)), 5), vi(T.lane), w(-32), 0x56);
  o[1] = _mm512_add_epi16(from, dp);
  o[2] = _mm512_add_epi16(from, _mm512_permutexvar_epi16(t, dq));
  return _cvtmask32_u32(_mm512_cmpge_epu16_mask(n, w(cpl::MINB)));
}

// Splits the lanes behind the first half (rounded up) of the runs in `runs` and takes the least word of o[0], the
// longest run, on each side. key = these words, earlier | later << 16; at = four 16-bit words: the first residues of
// the two runs in x, then in y.
inline __attribute__((always_inline)) void longest(const VI* o, uint32_t runs, uint32_t* key, uint64_t* at) {
  // The lanes before the first run of the later half; all lanes if there is none.
  const __mmask32 early = _pdep_u32(1u << (__builtin_popcount(runs) + 1 >> 1), runs) - 1;
  const VI a = _mm512_mask_mov_epi16(vi(-1), early, o[0]), b = _mm512_mask_mov_epi16(o[0], early, vi(-1));
  const VI u = _mm512_min_epu16(_mm512_shuffle_i64x2(a, b, 0x44), _mm512_shuffle_i64x2(a, b, 0xee)),
           v = _mm512_min_epu16(u, _mm512_shuffle_i64x2(u, u, 0xb1));
  const __m128i two = _mm_unpacklo_epi16(_mm_minpos_epu16(_mm512_castsi512_si128(v)),
                                         _mm_minpos_epu16(_mm512_extracti64x2_epi64(v, 2)));
  const VI z = _mm512_castsi128_si512(_mm_ternarylogic_epi32(_mm_broadcastd_epi32(two), _mm_set1_epi16(31),
                                                             _mm_setr_epi32(0, 32 << 16 | 32, 0, 0), 0xea));
  _mm_storeu_si32(key, two);
  _mm_storel_epi64((__m128i*)at, _mm512_castsi512_si128(_mm512_permutex2var_epi16(o[1], z, o[2])));
}
#endif
// The pairs to be tried, one entry each: chains x, y; places one, two (residue of x | residue of y << 16, numbered as
// in the files; equal if there is only one place); score s.
struct Work {
  std::vector<uint32_t, Raw<uint32_t>> x, y, one, two;
  std::vector<float, Raw<float>> s;
  size_t n = 0;  // entries in use
  float top = 0, again[2] = {};  // top: cap on printed score; again: least s for 2nd, 3rd round

  // Sizes all arrays for m entries, with one vector of 16 lanes to spare.
  void size(size_t m) {
    for (auto* v : {&x, &y, &one, &two}) v->resize(m + 16);
    s.resize(m + 16);
    n = m;
  }
};

// Setting tail.two: a pair gets a second round if its mean is at least this many times the least mean.
inline float twice() { return P("tail.two", 2.5); }

// Fills W from the waiting pairs S, sixteen at a time: finds the runs of c shared by the two lines of each path, puts a
// place at the middle of the longest run of the earlier and of the later half, and sets s = s0 + sm * e, where e is the
// mean over the two families. Pairs whose lines share no residue of c are dropped. low: the least mean, from which the
// thresholds of the further rounds follow. S is released at the end.
void places(Work& W, Shorts& S, float low) {
  // tail.s0, tail.sm: the score at a mean of zero, and its slope over the mean.
  const float s0 = P("tail.s0", -9.5), sm = P("tail.sm", 4);
  const int far = P("tail.far", 24);  // a single run of at least so many residues gives two places
  W.top = P("tail.top", 0);  // highest score that is printed
  W.again[0] = s0 + sm * low * twice();
  W.again[1] = s0 + sm * low * P("tail.three", 7);  // third round: multiple of the least mean

  enum { AHEAD = 16 };  // prefetch distance, in pairs

  const int64_t all = S.n;
  int64_t done = 0;
  W.size(all);
  // Copies of S[0] behind the end, so that the prefetches below read valid entries.
  S.upto(all + 3 * AHEAD);
  std::fill_n(&S[all], 3 * AHEAD, S[0]);
  // Unpacks STEPS[p].at: bits 0-47 pointer to the blocks, bits 48-59 their number, bit 63 (flipped by turn) the side on
  // which c lies.
  auto way = [](uint32_t p, int turn) {
    const uint64_t z = STEPS[p].at;
    return Way{(const Blk*)_bzhi_u64(z, 48), int(z >> 48 & 0xfff), int(z >> 63) ^ turn};
  };
  for (int64_t g = 0; g < all; g += 16) {
    alignas(64) uint32_t x[16], y[16], key[16];
    alignas(64) float e[16];
    // Prefetch in bursts: the steps of the pairs 2 * AHEAD on, then the first blocks of the pairs AHEAD on; each() asks
    // for the rest of those blocks.
    for (const Short *j = &S[g + 2 * AHEAD], *z = j + 16; j < z; j++)
      line_ahead(&STEPS[j->p]), line_ahead(&STEPS[j->q]);
    for (const Short *j = &S[g + AHEAD], *z = j + 16; j < z; j++)
      line_ahead(way(j->p, 0).b), line_ahead(way(j->q, 1).b);
    // Calls fn(k, line x - c, line c - y) for the sixteen pairs and copies their chains and means.
    auto each = [&](auto fn) __attribute__((always_inline)) {
      for (int k = 0; k < 16; k++) {
        const Short* j = &S[g + k];
        for (const Way w : {way(j[AHEAD].p, 0), way(j[AHEAD].q, 1)})
          line_ahead((const char*)w.b + 63), line_ahead(w.b + std::min(w.nb, 20));
        fn(k, way(j->p, 0), way(j->q, 1));
        x[k] = j->x;
        y[k] = j->y;
        e[k] = j->e;
      }
    };
#if SS_NARROW
    y::Met o[16];
    alignas(64) uint32_t at[2][16];
    uint32_t wide = 0;
    each([&](int k, Way p, Way q) __attribute__((always_inline)) { wide |= y::meet(p, q, o[k]) << k; });
    for (; wide; wide &= wide - 1) y::more(o[__builtin_ctz(wide)]);
    for (int k = 0; k < 16; k++) y::longest(o[k], key + k, at[0] + k, at[1] + k);
    VI r[3] = {_mm512_srli_epi16(_mm512_xor_si512(vi(key), vi(-1)), 5), vi(at[0]), vi(at[1])};
#else
    uint32_t runs[16];
    alignas(64) uint64_t at[16];
    VI o[16][3];
    each([&](int k, Way p, Way q) __attribute__((always_inline)) { runs[k] = meet(p, q, o[k]); });
    for (int k = 0; k < 16; k++) longest(o[k], runs[k], key + k, at + k);
    const VI even = add(LANE, LANE);  // picks the low dwords of at[] (x); + 1: the high ones (y)
    VI r[3] = {_mm512_srli_epi16(_mm512_xor_si512(vi(key), vi(-1)), 5),
               _mm512_permutex2var_epi32(vi(at), even, vi(at + 8)),
               _mm512_permutex2var_epi32(vi(at), add(even, vi(1)), vi(at + 8))};
#endif
    // r[0]: lengths of the two runs, earlier | later << 16; r[1], r[2]: their first residues in x and in y. met: pairs
    // with a run; one: no run in the later half; turn: the later run is the longer.
    const __mmask16 met = _mm512_mask_test_epi32_mask(first(std::min<int64_t>(all - g, 16)), r[0], r[0]),
                    one = _mm512_cmplt_epu32_mask(r[0], vi(1 << 16)),
                    turn = _mm512_cmpgt_epi32_mask(vhigh(r[0]), vlow(r[0]));
    // A single run is copied to both halves; of two runs the longer comes first.
    for (VI& v : r)
      v = _mm512_mask_rol_epi32(_mm512_mask_ternarylogic_epi32(v, one, _mm512_slli_epi32(v, 16), vi(0xffff), 0xec),
                                turn, v, 16);
    const __mmask16 ends = _mm512_mask_cmpge_epi32_mask(one, vlow(r[0]), vi(far));
    // A place lies at the middle of its run; a single long run gives two places, at a quarter and at three quarters.
    const VI n = r[0], h = _mm512_mask_mov_epi32(n, ends, _mm512_srli_epi16(n, 1)),
             mid = _mm512_add_epi16(_mm512_srli_epi16(h, 1), _mm512_maskz_slli_epi32(ends, h, 16)),
             i = _mm512_add_epi16(mid, r[1]), j = _mm512_add_epi16(mid, r[2]);
    // Only the entries of the pairs that met are stored, one behind the other.
    squeeze(&W.x[done], met, vi(x));
    squeeze(&W.y[done], met, vi(y));
    squeeze(&W.one[done], met, _mm512_mask_mov_epi16(i, HI, _mm512_slli_epi32(j, 16)));
    squeeze(&W.two[done], met, _mm512_mask_mov_epi16(j, LO, vhigh(i)));
    squeeze(&W.s[done], met, vf(s0) + vf(sm) * vf(e));
    done += __builtin_popcount(met);
  }
  W.n = done;
  S.drop();
}
}
}

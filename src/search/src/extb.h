// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// extb.h: a second look at the pairs that the seed search found, on the 16-byte rows of lookk.h.
// From the first and the last seed of a pair the match is extended to both sides: first 8 rows along the seed's
// diagonal, then, if that scored, blocks of 8 residues on 16 diagonals, at one price for a change of diagonal, until
// the score has dropped (the drop-off rule of Altschul et al., Nucleic Acids Res 25:3389 (1997)).
// A vector lane is a seed, or one side of a seed. Side 0 runs backwards from the seed, side 1 forwards.
// This file holds the 512-bit form; under SS_V3 extb2.h gives the 256-bit form.

#pragma once
#include "simd.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace extb {
typedef __m512i V;  // 16 words of 32 bits

// R: residues a block; NW: diagonals of a block, a lane each; PAD: rows that may be read before and after a chain; LOT:
// pairs worked on side by side; CAP: room for their seeds; ROW: bytes a row; MID: lane of the middle diagonal in the
// lane order of wide(); FAR, NEAR: seeds and blocks prefetched ahead.
enum { R = 8, NW = 16, PAD = 16, LOT = 512, CAP = 2 * LOT + 64, ROW = 16, MID = 2, FAR = 40, NEAR = 32 };

// Settings of the extension. In steps of the dot product: off is added to every block, drop is the drop-off, jump the
// price of a change of diagonal, join the price of joining two seeds. apart: residues between the two seeds from which
// both are extended; rounds: most blocks a side. A pair goes on while its sum, with the score it came with (own steps a
// unit), reaches from + step x blocks done.
struct Par {
  int off, drop, jump, join, apart, rounds, from, step;
  float own;
};

#define EX_FI static inline __attribute__((always_inline))
#define EX_ALL(k, n) _Pragma("GCC unroll 32") for (int k = 0; k < (n); k++)  // fully unrolled loop
#if !SS_V3
EX_FI V all(int x) { return _mm512_set1_epi32(x); }

EX_FI V add(V a, V b) { return _mm512_add_epi32(a, b); }

EX_FI V sub(V a, V b) { return _mm512_sub_epi32(a, b); }

EX_FI V most(V a, V b) { return _mm512_max_epi32(a, b); }

EX_FI V least(V a, V b) { return _mm512_min_epi32(a, b); }

EX_FI V ld(const void* p) { return _mm512_loadu_si512(p); }
// Pins a constant in a register, so that the compiler does not load it again for every use.
EX_FI V once(V x) {
  asm("" : "+v"(x));
  return x;
}
EX_FI void st(void* p, V x) { _mm512_storeu_si512(p, x); }

// Stores the lanes of x selected by k, packed to the front; a whole vector is written, zeros behind them.
EX_FI void pack(void* p, __mmask16 k, V x) { st(p, _mm512_maskz_compress_epi32(k, x)); }

// Mask of the first n lanes (all 16 from n = 16 on).
EX_FI __mmask16 lanes(int n) { return n < 16 ? (1 << n) - 1 : 0xffff; }

// Reduces each of N vectors over its words with f (add or max); a is overwritten. With N = 16, lane j of the result is
// the reduction of a[j].
template <int N, class F> EX_FI V fold(V* a, F f) {
  EX_ALL (k, N / 2)
    a[k] = f(_mm512_unpacklo_epi32(a[2 * k], a[2 * k + 1]), _mm512_unpackhi_epi32(a[2 * k], a[2 * k + 1]));
  EX_ALL (k, N / 4)
    a[k] = f(_mm512_unpacklo_epi64(a[2 * k], a[2 * k + 1]), _mm512_unpackhi_epi64(a[2 * k], a[2 * k + 1]));
  EX_ALL (k, N / 8)
    a[k] = f(_mm512_shuffle_i32x4(a[2 * k], a[2 * k + 1], 0x88), _mm512_shuffle_i32x4(a[2 * k], a[2 * k + 1], 0xDD));
  EX_ALL (k, N / 16)
    a[k] = f(_mm512_shuffle_i32x4(a[2 * k], a[2 * k + 1], 0x88), _mm512_shuffle_i32x4(a[2 * k], a[2 * k + 1], 0xDD));
  return a[0];
}

// Byte products of R rows (128 bytes) of q and t along one diagonal; the 16 words of the result are still to be added.
EX_FI V narrow(const int8_t* q, const int8_t* t) {
  V a = _mm512_setzero_si512();
  EX_ALL (k, 2) dpbusd(a, ld(q + 64 * k), ld(t + 64 * k));
  return a;
}
// a + sums of four byte products a word (u unsigned, s signed). The volatile asm keeps the steps in the written order.
EX_FI V dot(V a, V u, V s) {
  asm volatile("vpdpbusd %2, %1, %0" : "+v"(a) : "v"(u), "v"(s));
  return a;
}

// Barrier that keeps the step that made x in its place among the calls of dot().
EX_FI V here(V x) {
  asm volatile("" : "+v"(x));
  return x;
}

// The result of whole(), by instructions that run on other execution ports: the first 8 bytes go to all halves of 8
// bytes, then the next 8 bytes to the odd ones.
EX_FI V halves(const int8_t* q) {
  V x;
  asm volatile("vpbroadcastq %1, %0\n vpsllq $0, %2%{1to8%}, %0%{%3%}"
               : "=&v"(x)
               : "m"(*(const long*)q), "m"(*(const long*)(q + 8)), "Yk"((__mmask8)0xaa));
  return x;
}
// One row of 16 bytes, repeated four times.
EX_FI V whole(const int8_t* q) { return here(_mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)q))); }

// The 64 bytes that start S rows into lo, followed by hi.
template <int S> EX_FI V shift(V lo, V hi) { return here(_mm512_alignr_epi64(hi, lo, 2 * S)); }

// Sums of a block: R rows of q on NW diagonals of t, where row i of q meets row i + d of t on diagonal d = 0..15. Word
// 4 * (d % 4) + d / 4 of the result holds diagonal d; every word of start is counted four times a diagonal. Loads,
// shifts and products are interleaved to keep the execution ports busy; their order affects speed only.
EX_FI V wide(const int8_t* q, const int8_t* t, V start) {
  asm("" : "+r"(q), "+r"(t));
  V a[2][4], y[6], x[4][5], u[8];
  EX_ALL (k, 4) a[0][k] = start, a[1][k] = _mm512_setzero_si512();
  EX_ALL (k, 6) y[k] = here(ld(t + 64 * k));
  u[0] = halves(q);
  u[1] = whole(q + ROW);
  u[4] = halves(q + 4 * ROW);
  u[5] = whole(q + 5 * ROW);
  EX_ALL (k, 5) x[0][k] = y[k], x[1][k] = shift<1>(y[k], y[k + 1]);
  // Rows s and s + 4 of q meet the same shifted copies x[s] of t, one vector apart.
  EX_ALL (i, 32) {
    const int s = i / 16 * 2 + i / 4 % 2, h = i / 8 % 2, k = i % 4;
    a[s % 2][k] = dot(a[s % 2][k], u[s + 4 * h], x[s][k + h]);
    if (i == 0) u[2] = halves(q + 2 * ROW);
    else if (i < 6) x[2][i - 1] = shift<2>(y[i - 1], y[i]);
    else if (i == 6) u[3] = whole(q + 3 * ROW);
    else if (i < 12) x[3][i - 7] = shift<3>(y[i - 7], y[i - 6]);
    else if (i == 12) u[6] = halves(q + 6 * ROW);
    else if (i == 13) u[7] = whole(q + 7 * ROW);
  }
  EX_ALL (k, 4) a[0][k] = add(a[0][k], a[1][k]);
  const V v = add(_mm512_unpacklo_epi32(a[0][0], a[0][1]), _mm512_unpackhi_epi32(a[0][0], a[0][1])),
          w = add(_mm512_unpacklo_epi32(a[0][2], a[0][3]), _mm512_unpackhi_epi32(a[0][2], a[0][3]));
  return add(_mm512_unpacklo_epi64(v, w), _mm512_unpackhi_epi64(v, w));
}
#endif
// Prefetches so many cache lines from p on.
EX_FI void fetch(const int8_t* p, int lines) {
  asm("" : "+r"(p));
  EX_ALL (k, lines) _mm_prefetch((const char*)p + 64 * k, _MM_HINT_T0);
}

// The rows at a seed: q in chain A, t in chain B.
struct At {
  const int8_t *q, *t;
};

// Bits of an entry of Lot::who: 0..9 seed slot (mask SEED), from PAIR the pair, from LEFT the blocks left (at most
// MOST), from FROM the place of the entry in the list of the round before.
enum { PAIR = 10, LEFT = 19, FROM = 22, SEED = (1 << PAIR) - 1, MOST = 7 };

static_assert(2 * LOT == 1 << PAIR && LOT == 512, "a bit a pair in one vector");  // see ok[] in extend()

// Prefetches the lines that the block at byte offset `by` from seed p on side d reads and earlier blocks have not; one:
// it is the first block of 16 diagonals on that side.
EX_FI void ask(int d, bool one, const At& p, long by) {
  if (one) fetch(p.t + by - (d ? 0 : NW / 2 * ROW), 4);
  else fetch(p.t + by + (d ? 128 : -NW / 2 * ROW), 2);
  fetch(p.q + by + (d ? 63 : 0), 2);
}

// Byte offset from the seed to block r of side d (block 0 is the step along the seed's diagonal).
EX_FI long ahead(int d, int r) { return (d ? R * r : -R * r - R) * ROW; }
#if !SS_V3
// A batch of up to LOT pairs. Seed slots: the first seed of pair k at k, the second seeds packed from LOT up to m. at:
// place in A << 16 | place in B; end: the last places of the two chains of a pair, packed alike; who[d]: the seeds that
// are still extended on side d (bits above).
struct Lot {
  alignas(64) At at0[CAP];  // rows at each seed, by slot
  uint32_t at[CAP], end[LOT], who[2][CAP];
  int own[LOT], n, m;  // own: incoming score in steps; n: pairs; m: end of slots
  __mmask16 two[LOT / 16];  // bit k: pair k has a second seed
};

// Block r of side D for the n seeds listed in who. G: their sums by diagonal; top: best sum less jump; keep: best word
// so far, by list place; best: the same by seed slot; on: mask of the seeds that may go on. ONE: first block of the
// side, the sum so far lies on the middle diagonal. then: the list of the other side, whose lines are prefetched at the
// end.
template <int D, bool ONE> __attribute__((noinline)) void blocks(const Par& P, const At* at0, const uint32_t* who,
                                                                 const uint32_t* then, V* G, int* top, int* keep,
                                                                 int* best, __mmask16* on, int n, int r) {
  const long by = ahead(D, r), turn = std::max(n - NEAR, 0);
  // diag: the diagonal of each lane in the order of wide(); start: a quarter of off, as four words make a diagonal;
  // mid: jump in the lane of the middle diagonal alone.
  const V diag = once(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)), jump = all(P.jump),
          start = once(all(P.off / 4)), low = once(all(15)), mid = once(_mm512_maskz_mov_epi32(1 << MID, jump));
  // Ends the block for 16 seeds: the maximum over diagonals, which carries its diagonal in the low four bits, gets the
  // number of blocks in bits 4..7 and replaces the best word if larger; a seed goes on while the maximum is within drop
  // of its best and it has blocks left.
  auto close = [&](int k) __attribute__((always_inline)) {
    V x[16];
    EX_ALL (j, 16) x[j] = G[k + j];
    const V t = fold<16>(x, most), c = ld(who + k), was = ld(keep + k),
            word = _mm512_ternarylogic_epi32(all(0xf0), all(r + 1 << 4), t, 0xca), b = most(was, word);
    const __mmask16 in = lanes(n - k);
    _mm512_mask_i32scatter_epi32(best, _mm512_mask_cmpgt_epi32_mask(in, word, was), _mm512_and_si512(c, all(SEED)),
                                 word, 4);
    st(keep + k, b);
    st(top + k, sub(t, jump));
    on[k / 16] =
        _mm512_mask_test_epi32_mask(_mm512_mask_cmpge_epi32_mask(in, t, sub(b, all(P.drop))), c, all(MOST << LEFT));
  };
  // Where the block of list entry j starts: in t half the diagonals before the seed's own.
  auto of = [&](long j) {
    const At& x = at0[who[j] & SEED];
    return At{x.q + by, x.t + by - NW / 2 * ROW};
  };
  At y = of(0), z = of(1);
  for (int k = 0; k < n; k += 16) {
    for (long j = k, e = std::min(k + 16, n); j < e; j++) {
      const At p = y;
      y = z;
      z = of(j + 2);
      // Prefetch: the block NEAR entries ahead, or at the end of the list the next block of the other side; then, two
      // entries ahead, the lines that the round before has read.
      if (j < turn) ask(D, ONE, at0[who[j + NEAR] & SEED], by);
      else ask(!D, ONE && !D, at0[then[j - turn] & SEED], ahead(!D, r + D));
      fetch(z.t + (D ? 0 : ONE ? 256 : 128), ONE ? 2 : 4);
      fetch(z.q + (D ? 0 : 127), 1);
      // A diagonal goes on from its own sum, or from the best one less jump. The low four bits of a sum give way to the
      // number of its diagonal.
      const V x = wide(p.q, p.t, start), was = ONE ? add(mid, all(top[j])) : most(G[who[j] >> FROM], all(top[j]));
      G[j] = _mm512_ternarylogic_epi32(add(x, was), diag, low, 0xd8);
    }
    if (k) close(k - 16);  // each group of 16 is closed one group late
  }
  if (n) close(n - 1 & -16);
}

// Extends the seeds of n pairs (A[k], B[k]). rows[c]: row 0 of chain c, with PAD readable rows outside on either side;
// len[c]: its length; S: the scores so far (low 16 bits). first and last hold the first and the last seed of each pair
// (place in A << 16 | place in B) and receive the two ends of the extended match; score receives the sum of the
// extension in the units of S.
inline void extend(const Par& P, const int8_t* const* rows, const int* len, size_t n, const uint32_t* A,
                   const uint32_t* B, const uint32_t* S, uint32_t* first, uint32_t* last, uint32_t* score) {
  // Scratch of a thread. g: sums by diagonal, by side and list place. top: best sum of the last block less jump; keep,
  // best: the best sum of a side so far, its low byte = blocks << 4 | diagonal. top and keep go by place in who[], best
  // by seed slot.
  struct Own {
    V g[2][CAP];
    alignas(64) int top[2][CAP], keep[2][CAP], best[2][CAP];
    Lot lot[2];
  };

  static thread_local Own* const mine = (Own*)mem_space(sizeof(Own));
  auto& lot = mine->lot;
  auto& g = mine->g;
  auto &top = mine->top, &keep = mine->keep, &best = mine->best;
  alignas(64) uint32_t a2[CAP], b2[CAP];  // the two chains of each seed slot
  alignas(64) __mmask16 ok[LOT / 16] = {}, on[2][CAP / 16];  // ok: a bit a pair; on[d]: a bit a list place
  const V zero = _mm512_setzero_si512(), one = all(1), low = all(0xffff),
          iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  // Lays out the batch of the pairs from k0 on: seeds, room on either side, incoming scores.
  auto lay = [&](size_t k0, Lot& o) {
    o.n = std::min<size_t>(LOT, n - k0);
    o.m = LOT;
    for (int k = 0; k < o.n; k += 16) {
      const __mmask16 in = lanes(o.n - k);
      // One past the seed, moved back along its diagonal until its place in B is a multiple of 4, the rows of a cache
      // line.
      auto even = [&](const uint32_t* p) {
        const V x = add(_mm512_maskz_loadu_epi32(in, p), all(0x10001)), d = _mm512_and_si512(x, all(3));
        return _mm512_subs_epu16(x, _mm512_or_si512(d, _mm512_slli_epi32(d, 16)));
      };
      const V a = _mm512_maskz_loadu_epi32(in, A + k0 + k), b = _mm512_maskz_loadu_epi32(in, B + k0 + k),
              f = even(first + k0 + k), l = even(last + k0 + k);
      // The last places of both chains, packed as a seed.
      const V e = sub(
          _mm512_or_si512(_mm512_slli_epi32(_mm512_i32gather_epi32(a, len, 4), 16), _mm512_i32gather_epi32(b, len, 4)),
          all(0x10001));
      // Whole blocks of R in the lesser of the two packed halves.
      auto blocks = [&](V x) {
        return _mm512_srai_epi32(least(_mm512_srli_epi32(x, 16), _mm512_and_si512(x, low)), 3);
      };
      // gap: residues of A between the two seeds; half: half the blocks in it.
      const V gap = sub(_mm512_srli_epi32(l, 16), _mm512_srli_epi32(f, 16)), half = _mm512_srai_epi32(gap, 4),
              pair = _mm512_slli_epi32(add(iota, all(k)), PAIR);
      const __mmask16 two = o.two[k / 16] = _mm512_mask_cmpge_epi32_mask(in, gap, all(P.apart));
      // Entry of who[]: the pair and the blocks allowed, which are room, at most P.rounds and MOST, at least 0.
      auto who = [&](V room) {
        return _mm512_or_si512(pair,
                               _mm512_slli_epi32(most(zero, least(room, all(std::min<int>(P.rounds, MOST)))), LEFT));
      };
      // The incoming score, turned into steps of the dot product.
      const V own = _mm512_cvtps_epi32(_mm512_mul_ps(
          _mm512_set1_ps(P.own), _mm512_cvtepi32_ps(_mm512_and_si512(low, _mm512_maskz_loadu_epi32(in, S + k0 + k)))));
      const V right = blocks(_mm512_subs_epu16(e, f));
      st(o.own + k, own);
      st(o.end + k, e);
      st(o.at + k, f);
      st(a2 + k, a);
      st(b2 + k, b);
      st(o.who[0] + k, who(blocks(f)));
      // Two seeds of a pair share the blocks that lie between them.
      st(o.who[1] + k, who(_mm512_mask_min_epi32(right, two, right, sub(sub(_mm512_srai_epi32(gap, 3), half), one))));
      // The second seeds are packed into the slots from LOT on.
      pack(o.at + o.m, two, l);
      pack(a2 + o.m, two, a);
      pack(b2 + o.m, two, b);
      pack(o.who[0] + o.m, two, who(least(blocks(l), sub(half, one))));
      pack(o.who[1] + o.m, two, who(blocks(_mm512_subs_epu16(e, l))));
      o.m += __builtin_popcount(mask_bits(two));
    }
    auto seeds = [&](int lo, int hi) {
      for (int k = lo; k < hi; k++)
        o.at0[k] = {rows[a2[k]] + (o.at[k] >> 16) * ROW, rows[b2[k]] + (o.at[k] & 0xffff) * ROW};
    };
    seeds(0, o.n);
    seeds(LOT, o.m);
    // Prefetches the input of the batch after this one.
    for (const uint32_t* p : {A, B, S, (const uint32_t*)first, (const uint32_t*)last})
      fetch((const int8_t*)(p + k0 + LOT), LOT / 16);
  };
  // Prefetches what the first step reads at seed slot k.
  auto seed = [](const Lot& o, int k) {
    fetch(o.at0[k].q - R * ROW, 4), fetch(o.at0[k].q + R * ROW - 1, 1), fetch(o.at0[k].t - R * ROW, 4);
  };
  const V jump = all(P.jump);
  if (n) lay(0, lot[0]);
  // Two batches alternate: the next one is laid out while this one is in work.
  for (size_t k0 = 0, u = 0; k0 < n; k0 += LOT, u ^= 1) {
    Lot& o = lot[u];
    int nl[2] = {o.m, o.m};
    uint32_t had = o.m - LOT < FAR ? 0 : FAR;  // entries of side 0 that are prefetched already
    memset(on, 0, sizeof on);
    // First step: R rows along the diagonal on either side of every seed, 16 seeds at a time; k skips the unused slots
    // between n and LOT.
    for (int k = 0; k < o.m; k = k < LOT && k + 16 >= o.n ? LOT : k + 16) {
      const int w = std::min(16, (k < LOT ? o.n : o.m) - k);
      alignas(64) V x[2][16];
      for (int i = 0; i < w; i++) {
        const int8_t *q = o.at0[k + i].q, *t = o.at0[k + i].t;
        const int z = k + i + FAR;
        if (z < o.m) seed(o, z);
        else ask(0, 1, o.at0[z - o.m], ahead(0, 1));  // at the end: first blocks of side 0
        x[0][i] = narrow(q - R * ROW, t - R * ROW), x[1][i] = narrow(q, t);
      }
      EX_ALL (d, 2) {
        // Word of a side: where the sum is positive, the sum with its low byte set to one block on the middle diagonal;
        // else sum 0 and no block. A seed goes on if its sum is at least -drop and it has blocks left.
        const V s = add(fold<16>(x[d], add), all(P.off)), c = ld(o.who[d] + k),
                b = _mm512_mask_ternarylogic_epi32(all(NW / 2), _mm512_cmpgt_epi32_mask(s, zero), s, all(-256), 0xf8);
        const V word = _mm512_mask_or_epi32(b, _mm512_cmpgt_epi32_mask(s, zero), b, all(16));
        st(best[d] + k, word);
        st(keep[d] + k, word);
        st(top[d] + k, sub(s, jump));
        st(o.who[d] + k, _mm512_or_si512(c, add(iota, all(k))));  // the seed slot enters the low bits
        on[d][k / 16] =
            _mm512_mask_test_epi32_mask(_mm512_mask_cmpge_epi32_mask(lanes(w), s, all(-P.drop)), c, all(MOST << LEFT));
      }
    }
    if (k0 + LOT < n) {
      lay(k0 + LOT, lot[u ^ 1]);
      for (int k = 0; k < FAR; k++) seed(lot[u ^ 1], k);
    }
    // Sums of the 16 pairs from k, whose second seeds start at slot m: both seeds less join where each gives more than
    // join (both), else the better seed (late: the second one).
    auto sums = [&](int k, int m, __mmask16& both, __mmask16& late) {
      const __mmask16 two = o.two[k / 16];
      const V s = add(ld(best[0] + k), ld(best[1] + k)),
              z = _mm512_maskz_expand_epi32(two, add(ld(best[0] + m), ld(best[1] + m))), join = all(P.join);
      both = _mm512_mask_cmpgt_epi32_mask(two, least(s, z), join), late = _mm512_mask_cmpgt_epi32_mask(~both, z, s);
      return _mm512_mask_sub_epi32(most(s, z), both, add(s, z), join);
    };
    // Round r: block r on either side of every seed that is still extended.
    for (int r = 1; nl[0] + nl[1]; r++) {
      // ok: the bit of a pair is set if its sum with the incoming score reaches the threshold of this round.
      for (int k = 0, m = LOT; k < o.n; m += __builtin_popcount(mask_bits(o.two[k / 16])), k += 16) {
        __mmask16 x, y;
        ok[k / 16] = _mm512_cmpge_epi32_mask(add(sums(k, m, x, y), ld(o.own + k)), all(P.from + P.step * (r - 1)));
      }
      const V bits = ld(ok);
      EX_ALL (d, 2) {
        int to = 0;
        uint32_t* who = o.who[d];
        for (int k = 0; k < nl[d]; k += 16) {
          const V c = ld(who + k), t = ld(top[d] + k), b = ld(keep[d] + k);
          // go: the seed may go on and the bit of its pair is set in ok (32 pairs a word).
          const __mmask16 go =
              _mm512_mask_test_epi32_mask(on[d][k / 16], _mm512_permutexvar_epi32(_mm512_srli_epi32(c, PAIR + 5), bits),
                                          _mm512_rolv_epi32(one, _mm512_srli_epi32(c, PAIR)));
          // The lists are compacted: an entry has one block less left and notes its place in the old list, where G
          // holds its sums.
          pack(who + to, go,
               _mm512_ternarylogic_epi32(all((1 << FROM) - 1), sub(c, all(1 << LEFT)),
                                         _mm512_slli_epi32(add(iota, all(k)), FROM), 0xca));
          pack(top[d] + to, go, t);
          pack(keep[d] + to, go, b);
          to += __builtin_popcount(mask_bits(go));
        }
        nl[d] = to;
        st(who + to, zero);  // blocks() looks two entries past the end
        // Prefetch for the head of the list, as far as blocks() of the other side does not cover it.
        for (int k = std::min<int>(to, NEAR); k-- && (d ? k >= nl[0] : who[k] >> FROM >= had);)
          ask(d, r == 1, o.at0[who[k] & SEED], ahead(d, r));
      }
      had = std::min<int>(nl[1], NEAR);  // entries of side 0 that blocks<1> prefetches
      EX_ALL (d, 2)
        (r == 1 ? d ? blocks<1, 1> : blocks<0, 1>
         : d ? blocks<1, 0>
                : blocks<0, 0>)(P, o.at0, o.who[d], o.who[!d], g[d], top[d], keep[d], best[d], on[d], nl[d], r);
    }
    // Results: the sum in the units of S, and the two ends of the match.
    for (int k = 0, m = LOT; k < o.n; m += __builtin_popcount(mask_bits(o.two[k / 16])), k += 16) {
      const __mmask16 in = lanes(o.n - k), two = o.two[k / 16];
      __mmask16 both, late;
      const __m512 sum = _mm512_cvtepi32_ps(sums(k, m, both, late));
      // End of the match on side d, of the second seed where `second` is set: the seed moved by the blocks of the best
      // sum, in B also by the diagonal of that sum, and held within the chains.
      auto place = [&](int d, __mmask16 second) {
        auto of = [&](const void* p) {
          return _mm512_mask_mov_epi32(ld((const int*)p + k), second,
                                       _mm512_maskz_expand_epi32(two, ld((const int*)p + m)));
        };
        // far: the number of blocks in bits 4..7 of the word, times R.
        const V w = of(best[d]), far = _mm512_and_si512(_mm512_srli_epi32(w, 1), all(15 * R)),
                by = d ? most(sub(far, one), zero) : sub(zero, far);
        const V x = _mm512_add_epi16(
            of(o.at), _mm512_ternarylogic_epi32(low, add(by, sub(_mm512_and_si512(w, all(15)), all(NW / 2))),
                                                _mm512_slli_epi32(by, 16), 0xca));
        // Places before the start of a chain have wrapped round and become 0.
        return _mm512_min_epu16(ld(o.end + k),
                                _mm512_maskz_mov_epi16(_mm512_cmplt_epu16_mask(x, _mm512_set1_epi16(-256)), x));
      };
      _mm512_mask_storeu_epi32(score + k0 + k, in, _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_set1_ps(1 / P.own), sum)));
      _mm512_mask_storeu_epi32(first + k0 + k, in, place(0, late));
      _mm512_mask_storeu_epi32(last + k0 + k, in, place(1, both | late));
    }
  }
}
#endif
}
#if SS_V3
#include "extb2.h"  // the same on 256 bits
#endif

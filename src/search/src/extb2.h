// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// extb2.h: the extension of seed hits of extb.h on 256-bit vectors; it gives the same numbers.
// Each seed is extended to both sides in blocks of R residue pairs over NW neighbouring diagonals; a change of diagonal
// between blocks costs P.jump.
// Both rows hold bytes of 0..127, so four products fit an unsigned 16-bit word. The word less 2^15 (LOST) is widened as
// a signed one, and the 2^15 are added back with the offset.
// A score word carries tags in its low byte: bits 0-3 the diagonal, bits 4-7 the number of blocks reached.

#pragma once
#include "v8.h"

namespace extb {
using namespace v8;

// Sixteen 32-bit sums, one a diagonal. Lane order: a holds diagonals 0 2 4 6 1 3 5 7, b the same from 8 on.
struct Two {
  Y a, b;
};

enum { LOST = 32768 };  // 2^15, taken from each 16-bit word in widen()

// 32 bytes of q times 32 bytes at t: sixteen words, each the sum of two products.
V8 Y dot(Y q, const int8_t* t) { return _mm256_maddubs_epi16(q, ld(t)); }

// Adds two results of dot() as unsigned words, takes 2^15 from each (the xor flips the top bit) and adds neighbouring
// words into 32-bit lanes; each lane is then 2 * LOST short.
V8 Y widen(Y a, Y b) { return _mm256_madd_epi16(_mm256_xor_si256(_mm256_add_epi16(a, b), all16(LOST)), all16(1)); }

// Dot product of 128 bytes at q and at t, left as eight partial sums of 32 bits that the caller folds.
V8 Y narrow(const int8_t* q, const int8_t* t) {
  const Y one = all16(1);
  Y a[4];
  V8_ALL (k, 4) a[k] = _mm256_madd_epi16(dot(ld(q + 32 * k), t + 32 * k), one);
  return add(add(a[0], a[1]), add(a[2], a[3]));
}

// Eight rows at q against sixteen diagonals of t: diagonal k sums row i of q times row k + i of t. A vector holds two
// rows of t, hence two diagonals. Every sum comes out 32 * LOST short; blocks() adds that back.
V8 Two wide(const int8_t* q, const int8_t* t) {
// NEON form: four products are summed in an unsigned word; 32 * LOST is taken off to match the form below.
#ifdef S128_MAC
  {
    uint32x4_t d[16];
    auto row = [](const int8_t* p) { return s128_get<uint8x16_t>(p); };
    V8_ALL (s, 4) {
      const uint8x16_t u = row(q + 2 * s * ROW), v = row(q + (2 * s + 1) * ROW);
      V8_ALL (k, 16) {
        const uint8x16_t x = row(t + (k + 2 * s) * ROW), y = row(t + (k + 2 * s + 1) * ROW);
        const uint16x8_t z = vmlal_high_u8(
            vmlal_u8(vmlal_high_u8(vmull_u8(vget_low_u8(u), vget_low_u8(x)), u, x), vget_low_u8(v), vget_low_u8(y)), v,
            y);
        d[k] = s ? vpadalq_u16(d[k], z) : vpaddlq_u16(z);
      }
    }
    auto four = [&](int k) {
      return NE_I(vpaddq_u32(vpaddq_u32(d[k], d[k + 2]), vpaddq_u32(d[k + 4], d[k + 6])) - 32 * LOST);
    };
    return {s128_mki(four(0), four(1)), s128_mki(four(8), four(9))};
  }
#endif
  Y a[8];
  V8_ALL (s, 4) {
    asm("" : "+r"(t));  // so that each product loads its own row
    const Y u = twice(q + 2 * s * ROW), v = twice(q + (2 * s + 1) * ROW);
    V8_ALL (k, 8) {
      const Y x = widen(dot(u, t + (2 * k + 2 * s) * ROW), dot(v, t + (2 * k + 2 * s + 1) * ROW));
      a[k] = here(s ? add(a[k], x) : x);
    }
  }
  // The four partial sums of each diagonal are added by interleaving, which gives the lane order of Two.
  V8_ALL (k, 4)
    a[k] = add(_mm256_unpacklo_epi32(a[2 * k], a[2 * k + 1]), _mm256_unpackhi_epi32(a[2 * k], a[2 * k + 1]));
  V8_ALL (k, 2)
    a[k] = add(_mm256_unpacklo_epi64(a[2 * k], a[2 * k + 1]), _mm256_unpackhi_epi64(a[2 * k], a[2 * k + 1]));
  return {a[0], a[1]};
}

// Round r of the extension on side D (0: towards the start, 1: towards the end) for the n seeds listed in who; ONE:
// this is the first round. Each seed gets the sums of its next block on all diagonals, added to the better of the
// diagonal's score so far (G) and top (the seed's best less P.jump). Updates G, top, keep (best word so far), best (the
// same by seed slot) and on (a bit a seed that goes on). `then` lists the seeds of the next call, for prefetch.
template <int D, bool ONE> __attribute__((noinline)) void blocks(const Par& P, const At* at0, const uint32_t* who,
                                                                 const uint32_t* then, Two* G, int* top, int* keep,
                                                                 int* best, uint8_t* on, int n, int r) {
  const long by = ahead(D, r), turn = std::max(n - NEAR, 0);  // by: byte offset of this round's block from the seed
  const int start = P.off / 4 * 4 + 32 * LOST;  // the offset, plus what wide() left out
  // Closes eight seeds from k: the best of their diagonals, tagged with r + 1 blocks, goes to keep and best if it is
  // higher. A seed goes on unless its best now lies more than P.drop under its best so far or it has no rounds left.
  auto close = [&](int k) __attribute__((always_inline)) {
    Y x[8];
    V8_ALL (j, 8) x[j] = most(G[k + j].a, G[k + j].b);
    const Y t = fold(x, most), c = ld(who + k), was = ld(keep + k),
            word = any(but(t, all(0xf0)), all(r + 1 << 4 & 0xf0)), b = most(was, word), in = upto(n - k);
    alignas(32) int w[8];
    st(w, word);
    for (unsigned u = bits(both(in, over(word, was))); u; u &= u - 1)
      best[who[k + __builtin_ctz(u)] & SEED] = w[__builtin_ctz(u)];
    st(keep + k, b);
    st(top + k, sub(t, all(P.jump)));
    on[k / 8] = bits(but(but(in, over(sub(b, all(P.drop)), t)), same(both(c, all(MOST << LEFT)), nil())));
  };
  // Rows of seed j for this round; t starts NW / 2 diagonals before the seed's own.
  auto of = [&](long j) {
    const At& x = at0[who[j] & SEED];
    return At{x.q + by, x.t + by - NW / 2 * ROW};
  };
  At y = of(0), z = of(1);
  for (int k = 0; k < n; k += 8) {
    for (long j = k, e = std::min(k + 8, n); j < e; j++) {
      const At p = y;
      y = z;
      z = of(j + 2);
      // Prefetch: the seed NEAR places on, or near the end of the list the first seeds of the next call.
      if (j < turn) ask(D, ONE, at0[who[j + NEAR] & SEED], by);
      else ask(!D, ONE && !D, at0[then[j - turn] & SEED], ahead(!D, r + D));
      fetch(z.t + (D ? 0 : ONE ? 256 : 128), ONE ? 2 : 4);
      fetch(z.q + (D ? 0 : 127), 1);
      const Two x = wide(p.q, p.t);
      // low: the four bits of a word that hold the diagonal; diag: the diagonals in the lane order of wide().
      const Y bar = all(top[j]), more = all(start), low = all(15), diag = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
      Two was;
      // all start at top; the middle diagonal pays no jump
      if (ONE) was = {bar, add(bar, _mm256_setr_epi32(P.jump, 0, 0, 0, 0, 0, 0, 0))};
      else {
        const Two& g = G[who[j] >> FROM];  // old slot; never below j, so G is updated in place
        was = {most(g.a, bar), most(g.b, bar)};
      }
      G[j] = {any(but(add(add(x.a, more), was.a), low), diag),
              any(but(add(add(x.b, more), was.b), low), add(diag, all(NW / 2)))};
    }
    if (k) close(k - 8);  // a group of eight is closed one group late
  }
  if (n) close(n - 1 & -8);
}

// Extends the seeds of n records. rows, len: rows and length of each unit; A, B: the two units of a record; S: its seed
// score in the low 16 bits; first, last: its first and last hit, place in A << 16 | place in B. Writes score (in the
// steps of S) and moves first and last to the ends of the extension. Records are worked in batches of LOT, one laid out
// and prefetched while the other runs. Scratch is thread-local.
inline void extend(const Par& P, const int8_t* const* rows, const int* len, size_t n, const uint32_t* A,
                   const uint32_t* B, const uint32_t* S, uint32_t* first, uint32_t* last, uint32_t* score) {
  // A batch of records. Seed slots 0..n-1 hold the first hits; slots LOT..m-1 the last hits of those records whose two
  // hits lie P.apart or more residues of A apart, packed in order.
  struct Lot {
    alignas(64) At at0[CAP];  // rows of both chains at each seed
    uint32_t at[CAP], end[LOT], who[2][CAP];  // at: seed place; end: last places; who: work word a side
    int own[LOT], n, m;  // own: seed score in the units of the sums
    uint8_t two[LOT / 8];  // a bit a record: it has a second seed
  };

  // Scratch of a thread: two batches, and for each side the diagonal scores g and the words top, keep, best of
  // blocks().
  struct alignas(64) Own {
    Lot lot[2];
    alignas(64) Two g[2][CAP];
    int top[2][CAP], keep[2][CAP], best[2][CAP];
  };

  static thread_local Own* const mine = new Own();  // allocated once a thread, never freed
  auto& lot = mine->lot;
  auto& g = mine->g;
  auto &top = mine->top, &keep = mine->keep, &best = mine->best;
  alignas(64) uint32_t a2[CAP], b2[CAP];  // the two units of each seed slot
  alignas(64) uint8_t ok[LOT / 8] = {}, on[2][CAP / 8];  // ok: a bit a record; on: a bit a live seed, by side
  const Y zero = nil(), one = all(1), low = all(0xffff);
  // Lays out the batch of records from k0 on: seed places, rounds allowed on each side, row addresses.
  auto lay = [&](size_t k0, Lot& o) {
    o.n = std::min<size_t>(LOT, n - k0);
    o.m = LOT;
    for (int k = 0; k < o.n; k += 8) {
      const Y in = upto(o.n - k);
      auto row = [&](const uint32_t* p) {
        return k + 8 <= o.n ? ld(p + k0 + k) : _mm256_maskload_epi32((const int*)p + k0 + k, in);
      };
      // One pair on, then back along the diagonal until the place in B is a multiple of four (four rows a cache line).
      auto even = [&](const uint32_t* p) {
        const Y x = add(row(p), all(0x10001)), d = both(x, all(3));
        return _mm256_subs_epu16(x, any(d, _mm256_slli_epi32(d, 16)));
      };
      const Y a = row(A), b = row(B), f = even(first), l = even(last);
      st(a2 + k, a);
      st(b2 + k, b);
      const uint32_t *pa = k + 8 <= o.n ? A + k0 + k : a2 + k, *pb = k + 8 <= o.n ? B + k0 + k : b2 + k;
      // last places of both chains
      const Y e = sub(any(_mm256_slli_epi32(v8::fetch(len, pa), 16), v8::fetch(len, pb)), all(0x10001));
      // whole blocks of R that fit in both chains
      auto blocks = [&](Y x) { return _mm256_srai_epi32(least(_mm256_srli_epi32(x, 16), both(x, low)), 3); };
      // gap: residues of A between the two hits. With two seeds, each gets about half of the blocks between them.
      const Y gap = sub(_mm256_srli_epi32(l, 16), _mm256_srli_epi32(f, 16)), half = _mm256_srai_epi32(gap, 4),
              pair = _mm256_slli_epi32(add(iota(), all(k)), PAIR);
      const Y is = but(in, over(all(P.apart), gap));
      const unsigned two = o.two[k / 8] = bits(is);
      // A who word: the number of the record at PAIR, the rounds that the seed may still run at LEFT (at most P.rounds
      // and MOST); later the seed slot in the bits SEED, and the slot of the round before at FROM.
      auto who = [&](Y room) {
        return any(pair, _mm256_slli_epi32(most(zero, least(room, all(std::min<int>(P.rounds, MOST)))), LEFT));
      };
      const Y own = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_set1_ps(P.own), real(both(low, row(S))))),
              right = blocks(_mm256_subs_epu16(e, f));
      st(o.own + k, own);
      st(o.end + k, e);
      st(o.at + k, f);
      st(o.who[0] + k, who(blocks(f)));
      st(o.who[1] + k, who(pick(is, least(right, sub(sub(_mm256_srai_epi32(gap, 3), half), one)), right)));
      // The second seeds are packed into the slots from LOT on.
      const Y to = close(two);
      st(o.at + o.m, v8::by(l, to));
      st(a2 + o.m, v8::by(a, to));
      st(b2 + o.m, v8::by(b, to));
      st(o.who[0] + o.m, v8::by(who(least(blocks(l), sub(half, one))), to));
      st(o.who[1] + o.m, v8::by(who(blocks(_mm256_subs_epu16(e, l))), to));
      o.m += __builtin_popcount(two);
    }
    auto seeds = [&](int lo, int hi) {
      for (int k = lo; k < hi; k++)
        o.at0[k] = {rows[a2[k]] + (o.at[k] >> 16) * ROW, rows[b2[k]] + (o.at[k] & 0xffff) * ROW};
    };
    seeds(0, o.n);
    seeds(LOT, o.m);
    // Prefetch of the records of the batch after this one.
    for (const uint32_t* p : {A, B, S, (const uint32_t*)first, (const uint32_t*)last})
      fetch((const int8_t*)(p + k0 + LOT), LOT / 16);
  };
  // Prefetch of the rows of both chains round seed k.
  auto seed = [](const Lot& o, int k) {
    fetch(o.at0[k].q - R * ROW, 4), fetch(o.at0[k].q + R * ROW - 1, 1), fetch(o.at0[k].t - R * ROW, 4);
  };
  if (n) lay(0, lot[0]);
  for (size_t k0 = 0, u = 0; k0 < n; k0 += LOT, u ^= 1) {
    Lot& o = lot[u];
    int nl[2] = {o.m, o.m};
    uint32_t had = o.m - LOT < FAR ? 0 : FAR;  // seeds of side 0 whose rows are asked for already
    memset(on, 0, sizeof on);
    // Start: the block before each seed and the block at it, on the seed's own diagonal, give the first words of the
    // two sides.
    for (int k = 0; k < o.m; k = k < LOT && k + 8 >= o.n ? LOT : k + 8) {
      const int w = std::min(8, (k < LOT ? o.n : o.m) - k);
      Y x[2][8];
      auto take = [&](int i) __attribute__((always_inline)) {
        const int8_t *q = o.at0[k + i].q, *t = o.at0[k + i].t;
        const int z = k + i + FAR;
        if (z < o.m) seed(o, z);
        else ask(0, 1, o.at0[z - o.m], ahead(0, 1));
        x[0][i] = narrow(q - R * ROW, t - R * ROW), x[1][i] = narrow(q, t);
      };
      if (w < 8)
        V8_ALL (i, 8) x[0][i] = x[1][i] = zero;
      for (int i = 0; i < w; i++) take(i);
      V8_ALL (d, 2) {
        // A sum above zero counts as one block on the middle diagonal; else the word holds that diagonal alone. A side
        // goes on unless its sum is under -P.drop or it has no round left.
        const Y s = add(fold(x[d], add), all(P.off)), c = ld(o.who[d] + k),
                word = any(all(NW / 2), both(over(s, zero), any(both(s, all(-256)), all(16))));
        st(best[d] + k, word);
        st(keep[d] + k, word);
        st(top[d] + k, sub(s, all(P.jump)));
        st(o.who[d] + k, any(c, add(iota(), all(k))));
        on[d][k / 8] = bits(but(but(upto(w), over(all(-P.drop), s)), same(both(c, all(MOST << LEFT)), zero)));
      }
    }
    // The next batch is laid out now, and the rows of its first seeds are prefetched.
    if (k0 + LOT < n) {
      lay(k0 + LOT, lot[u ^ 1]);
      for (int k = 0; k < FAR; k++) seed(lot[u ^ 1], k);
    }
    // Scores of eight records from k, whose second seeds start at slot m. pair: both seeds score over P.join and are
    // added, less P.join; else the better one counts (late: the second).
    auto sums = [&](int k, int m, Y& pair, Y& late) {
      const unsigned two = o.two[k / 8];
      const Y is = lanes(two), s = add(ld(best[0] + k), ld(best[1] + k)),
              z = both(is, v8::by(add(ld(best[0] + m), ld(best[1] + m)), open(two))), join = all(P.join);
      pair = both(is, over(least(s, z), join)), late = but(over(z, s), pair);
      return pick(pair, sub(add(s, z), join), most(s, z));
    };
    // Rounds, until no seed is live on either side.
    for (int r = 1; nl[0] + nl[1]; r++) {
      // A record goes on while its score plus its seed score reaches a threshold that rises by P.step a round.
      for (int k = 0, m = LOT; k < o.n; m += __builtin_popcount(o.two[k / 8]), k += 8) {
        Y x, y;
        ok[k / 8] = ~bits(over(all(P.from + P.step * (r - 1)), add(sums(k, m, x, y), ld(o.own + k))));
      }
      const Y ok0 = ld(ok), ok1 = ld(ok + 32);
      V8_ALL (d, 2) {
        int to = 0;
        uint32_t* who = o.who[d];
        // The live seeds of records that go on are packed to the front; each has one round less left and notes its old
        // slot at FROM.
        for (int k = 0; k < nl[d]; k += 8) {
          if (!on[d][k / 8]) continue;
          const Y c = ld(who + k), t = ld(top[d] + k), b = ld(keep[d] + k), at = _mm256_srli_epi32(c, PAIR + 5);
          // w: the 32-bit word of ok that holds the bit of the seed's record, picked by the upper bits of its number;
          // the shift below brings that bit to the sign.
          const Y w = _mm256_castps_si256(_mm256_blendv_ps(_mm256_castsi256_ps(v8::by(ok0, at)),
                                                           _mm256_castsi256_ps(v8::by(ok1, at)),
                                                           _mm256_castsi256_ps(_mm256_slli_epi32(c, 31 - PAIR - 8))));
          const unsigned go = on[d][k / 8] & bits(_mm256_sllv_epi32(w, but(all(31), _mm256_srli_epi32(c, PAIR))));
          const Y way = close(go);
          st(who + to, v8::by(any(both(sub(c, all(1 << LEFT)), all((1 << FROM) - 1)),
                                  _mm256_slli_epi32(add(iota(), all(k)), FROM)),
                              way));
          st(top[d] + to, v8::by(t, way));
          st(keep[d] + to, v8::by(b, way));
          to += __builtin_popcount(go);
        }
        nl[d] = to;
        V8_ALL (i, 2) st(who + to + 8 * i, zero);  // blocks() reads a few entries past the end
        // Prefetch for the first seeds of the list, except those asked for already.
        for (int k = std::min<int>(to, NEAR); k-- && (d ? k >= nl[0] : who[k] >> FROM >= had);)
          ask(d, r == 1, o.at0[who[k] & SEED], ahead(d, r));
      }
      had = std::min<int>(nl[1], NEAR);
      V8_ALL (d, 2)
        (r == 1 ? d ? blocks<1, 1> : blocks<0, 1>
         : d ? blocks<1, 0>
                : blocks<0, 0>)(P, o.at0, o.who[d], o.who[!d], g[d], top[d], keep[d], best[d], on[d], nl[d], r);
    }
    // Results: the score, and the ends of the extension from the tags of the best words.
    for (int k = 0, m = LOT; k < o.n; m += __builtin_popcount(o.two[k / 8]), k += 8) {
      Y pair, late;
      const __m256 sum = real(sums(k, m, pair, late));
      const Y fro = open(o.two[k / 8]), is = lanes(o.two[k / 8]);
      // End on side d of the first seed or (lanes of `second`) of the second: the blocks reached times R along the
      // diagonal, and in B the shift of diagonal as well.
      auto place = [&](int d, Y second) {
        auto of = [&](const void* p) {
          return pick(second, both(is, v8::by(ld((const int*)p + m), fro)), ld((const int*)p + k));
        };
        const Y w = of(best[d]), far = both(_mm256_srli_epi32(w, 1), all(15 * R)),
                by = d ? most(sub(far, one), zero) : sub(zero, far);
        const Y x = _mm256_add_epi16(of(o.at), _mm256_blend_epi16(add(by, sub(both(w, all(15)), all(NW / 2))),
                                                                  _mm256_slli_epi32(by, 16), 0xaa)),
                end = all16(-256);
        // Places before the start have wrapped (from 0xff00 on) and become 0; none passes the last place of its chain.
        return _mm256_min_epu16(ld(o.end + k), _mm256_andnot_si256(_mm256_cmpeq_epi16(_mm256_max_epu16(x, end), x), x));
      };
      auto put = [&](uint32_t* p, Y x) {
        if (k + 8 <= o.n) st(p + k0 + k, x);
        else _mm256_maskstore_epi32((int*)p + k0 + k, upto(o.n - k), x);
      };
      put(score, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_set1_ps(1 / P.own), sum)));  // back to the steps of S
      put(first, place(0, late));
      put(last, place(1, any(pair, late)));
    }
  }
}
}

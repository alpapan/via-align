// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// link.h: agglomerative clustering of nodes into families, and the level at which two nodes come to lie in one family.
// Clusters are joined best first, as in hierarchical clustering of similarity scores (Holm & Laakso, Nucleic Acids Res
// 44, W351 (2016), by average linkage). The tie of two clusters is ln(sum of exp(beta s) over their links / size of the
// smaller / size of the larger ^ wide) / beta, at most the best link + ln(most) / beta; beyond `many` members the
// larger counts by ^ steep more. Ties wait in a queue of score steps; a tie that has fallen since is put back when its
// turn comes.
// The level of two nodes is a soft minimum over the joins h on the path between them, -soft ln(sum of share exp(-h /
// soft)); a side bears the share that the other side has of the squared sizes.
// Below the level `fork` four trees (forks) are grown, the ties of every cluster shifted a little up or down, and their
// levels are averaged (consensus over perturbed clusterings: Monti, Tamayo, Mesirov & Golub, Mach Learn 52, 91 (2003)).

#pragma once
#include "simd.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace agg {
// Parameters of the clustering. Links that score at least `low` take part and count as at most `top`; there are no
// joins under `low`. beta, most, wide, many, steep: the tie formula; soft: the level; fork: the level below which the
// four trees differ; each cluster is then shifted with a deviation of spread / size ^ shrink.
struct Par {
  float low, top, beta, most, wide, many, steep, soft, fork, spread, shrink;
};

// A link between the nodes u and v; its score lies in a parallel array.
struct Link {
  int32_t u, v;
};

// State of one clustering: the ties in a hash table and in a queue by score step, the clusters as chains of members,
// the joins, and the tables from which levels are read. All arrays come from the caller's take().
struct Tree {
  // STEP: queue steps per unit of score; NB: number of steps in the queue; NONE: null index; WHOLE: fixed-point value
  // that stands for a join at `low` (64 of them fill 32 bits).
  enum { STEP = 16, NB = 256, NONE = -1, WHOLE = 1 << 26 };

  // FORKS: number of perturbed trees; OFF: steps added in these trees, so that a shifted tie stays above 0.
  enum { FORKS = 4, OFF = 64 };

  typedef __m512i VI;
  typedef __m512 VF;

  // The tie between the clusters x and y, 16 bytes (x == y: the tie is gone). sum: sum of exp(beta (s - low)) over its
  // links; best: its best link, in steps above `low`; at: its place in the queue, in steps.
  struct Tie {
    int32_t x, y;
    float sum;
    uint16_t best, at;
  };

  // Queue entry: the number of a tie, and the next entry of the same step or of the free list.
  struct Item {
    int32_t tie, next;
  };

  // A cluster. size: members; from, n: its ties, as a range of nb; more, end: chain of the members that hold ties;
  // next, last: chain of all members in a row; joint: number of the join with the next member.
  struct Node {
    int32_t size, from, n, more, end, next, last, joint;
  };

  // Record of one join, in J.
  struct Join {
    int32_t x, y;
    float all, part;
  };

  // Tables for level queries over n nodes. pos: place of a node in the row of members; way: fixed-point sum from a node
  // to the top of its tree; least: for each tree `deep` rows from `base` on, minima of twice that sum from a join, + 1
  // (0: none).
  struct Rows {
    int32_t n, *pos, base[FORKS], deep[FORKS];
    uint32_t *way, *least;
  };

  // Place and way (see Rows) of one node in each of the perturbed trees.
  struct Seat {
    int32_t pos[FORKS];
    uint32_t way[FORKS];
  };

  Node* D;  // clusters, N + 1 entries
  Tie* T;  // ties 1 .. e; T[0] stands for none
  Item* Q;  // queue entries
  Join* J;  // joins
  Seat* S;
  Rows R, F;  // tables for level queries; run() fills R
  uint32_t *H, *gone, lines, bits;  // H: hash table; gone: a bit per dropped tie; lines, bits: see MUL
  // room: entries that H may still take; e: number of ties; nb: tie numbers grouped by cluster; head[b]: first queue
  // entry of step b; from[b]: number of ties that begin at step b; cur: highest step of the queue in use; spare, nq,
  // cap: free list, used entries and capacity of Q.
  int32_t room, e, *nb, *by, head[NB], from[NB + 1], cur, spare, nq, cap, now, forks;
  // per: steps per unit of ln, STEP / beta; over: steps that a tie may lie above its best link; many: ln of Par::many;
  // open: level below which no joins were made; lsize[x]: ln of the size of cluster x.
  float per, over, wide, many, steep, low, soft, open, *lsize;
  // Hash table H of the ties, keyed by their two clusters: `lines` lines of sixteen 32-bit entries, each the tie number
  // in its low `bits` bits under some bits of the hash (0: free). The entry of a tie that has gone to another cluster
  // matches nothing and stays until anew(). MUL: multiplier of the hash.
  static constexpr uint64_t MUL = 0xbddd422d07e9240bull;

  // 64-bit hash of a pair of clusters, the same for (x, y) and (y, x).
  static uint64_t hash(uint32_t x, uint32_t y) { return ((uint64_t)std::min(x, y) << 32 | std::max(x, y)) * MUL; }

  // Index in H of the line where the search for hash c begins: the upper half of c scaled to [0, lines), times 16.
  uint32_t home(uint64_t c) const { return (c >> 32) * lines >> 32 << 4; }

  // Tag of an entry: bits of the hash, placed above the `bits` bits of the tie number.
  uint32_t mark(uint64_t c) const { return (uint32_t)(c >> 16) << bits; }

  // Returns the entry of the tie of x and y, or else a free entry, probing line by line from `at` (home()) with the tag
  // mk (mark()).
  uint32_t* slot(uint32_t at, uint32_t mk, int x, int y) {
    for (;; at = at + 16 == lines << 4 ? 0 : at + 16) {
      const VI v = _mm512_load_si512(H + at);
      const uint32_t used = _mm512_test_epi32_mask(v, v);
      // Used entries whose upper bits equal the tag: the xor leaves a value under 1 << bits, the tie number.
      for (uint32_t m = _mm512_mask_cmplt_epu32_mask(used, _mm512_xor_si512(v, _mm512_set1_epi32(mk)),
                                                     _mm512_set1_epi32(1u << bits));
           m; m &= m - 1) {
        uint32_t* p = H + at + __builtin_ctz(m);
        const Tie& t = T[*p ^ mk];
        if ((t.x == x && t.y == y) || (t.x == y && t.y == x)) return p;
      }
      // Lines fill from the front, so the number of used entries is the index of the first free one.
      if (used != 0xffff) return H + at + __builtin_popcount(used);
    }
  }

  // Rebuilds H from the ties that still exist, which removes the stale entries.
  __attribute__((noinline)) void anew() {
    memset(H, 0, 64ull * lines);
    room = 12 * lines;  // 12 of 16 entries a line: at most three quarters full
    for (int32_t i = 1; i <= e; i++)
      if (const Tie& t = T[i]; t.x != t.y) {
        const uint64_t c = hash(t.x, t.y);
        *slot(home(c), mark(c), t.x, t.y) = mark(c) | i;
        room--;
      }
  }

  // Marks tie i as gone.
  void drop(uint32_t i) { gone[i >> 5] |= 1u << (i & 31); }

  // Natural logarithm of sixteen floats: split into exponent and mantissa m, then the series of artanh in z = (m - 1) /
  // (m + 1).
  static VF ln(VF x) {
    const SsSplit s = ss_split(x);
    const VF m = s.m, one = _mm512_set1_ps(1), z = (m - one) / (m + one), w = z * z;
    return s.e * 0.69314718f + 2 * z * (1 + w * (1.f / 3 + w * (1.f / 5 + w * (1.f / 7))));
  }

  static float ln(float x) { return _mm512_cvtss_f32(ln(_mm512_set1_ps(x))); }

  // Strength of sixteen ties in steps above `low`, by the formula in the head of the file. sum: as Tie::sum; la, lb: ln
  // of the two cluster sizes; best: best link in steps.
  VF tie(VF sum, VF la, VF lb, VI best) const {
    const VF large = _mm512_max_ps(la, lb);
    return _mm512_min_ps(
        (ln(sum) - _mm512_min_ps(la, lb) - wide * large - steep * _mm512_max_ps(large - many, _mm512_setzero_ps())) *
            per,
        _mm512_cvtepi32_ps(best) + over);
  }

  // The same for one tie.
  float tie(const Tie& t) const {
    return _mm512_cvtss_f32(
        tie(_mm512_set1_ps(t.sum), _mm512_set1_ps(lsize[t.x]), _mm512_set1_ps(lsize[t.y]), _mm512_set1_epi32(t.best)));
  }

  // Queue step for a tie of strength v (in steps): v + 1 truncated, clamped to [0, NB - 1].
  static int step(float v) { return std::min(std::max((int)(v + 1), 0), NB - 1); }

  static VI step(VF v) {
    return _mm512_min_epi32(_mm512_max_epi32(_mm512_cvttps_epi32(v + 1), _mm512_setzero_si512()),
                            _mm512_set1_epi32(NB - 1));
  }

  // Puts tie t into the queue at step b; a freed entry of Q is used again if there is one.
  void push(int t, int b) {
    int i = spare;
    if (i != NONE) spare = Q[i].next;
    else i = nq++;
    Q[i] = {t, head[b]};
    head[b] = i;
    cur = std::max(cur, b);
  }

  // Loads sixteen ties by their numbers and transposes them: o[k] = 32-bit word k of T[i[0 .. 16)].
  void ties(const int32_t* i, VI* o) const {
    VI r[4];
    for (int g = 0; g < 4; g++) {
      auto x = [&](int k) { return _mm_load_si128((const __m128i*)(T + i[4 * k + g])); };
      r[g] = _mm512_mask_broadcast_i32x4(
          _mm512_mask_broadcast_i32x4(_mm512_mask_broadcast_i32x4(_mm512_broadcast_i32x4(x(0)), 0xf0, x(1)), 0xf00,
                                      x(2)),
          0xf000, x(3));
    }
    turn(r, o);
  }

  // 4 x 4 transposition of 32-bit words within each 128-bit lane: element g of o[k] = element k of r[g].
  static void turn(const VI* r, VI* o) {
    const VI a = _mm512_unpacklo_epi32(r[0], r[1]), b = _mm512_unpackhi_epi32(r[0], r[1]),
             c = _mm512_unpacklo_epi32(r[2], r[3]), d = _mm512_unpackhi_epi32(r[2], r[3]);
    o[0] = _mm512_unpacklo_epi64(a, c);
    o[1] = _mm512_unpackhi_epi64(a, c);
    o[2] = _mm512_unpacklo_epi64(b, d);
    o[3] = _mm512_unpackhi_epi64(b, d);
  }

  // home() and mark() of sixteen pairs of clusters; even and odd lanes go through separate 64-bit products.
  void hashes(VI x, VI y, VI& at, VI& mk) const {
    const VI lo = _mm512_min_epi32(x, y), hi = _mm512_max_epi32(x, y), M = _mm512_set1_epi64(MUL),
             L = _mm512_set1_epi64(lines);
    const VI a = _mm512_mullo_epi64(_mm512_mask_blend_epi32(0xaaaa, hi, _mm512_slli_epi64(lo, 32)), M),
             b = _mm512_mullo_epi64(_mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64(hi, 32), lo), M);
    at = _mm512_slli_epi32(
        _mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64(_mm512_mul_epu32(_mm512_srli_epi64(a, 32), L), 32),
                                _mm512_mul_epu32(_mm512_srli_epi64(b, 32), L)),
        4);
    mk = _mm512_sll_epi32(_mm512_mask_blend_epi32(0xaaaa, _mm512_srli_epi64(a, 16), _mm512_slli_epi64(b, 16)),
                          _mm_cvtsi32_si128(bits));
  }

  // Mask of the first min(n, 16) lanes.
  static __mmask16 first(int64_t n) { return _bzhi_u32(~0u, std::min<int64_t>(n, 16)); }

  static void put(void* p, VI x) { _mm512_storeu_si512(p, x); }

  static VI get(const void* p) { return _mm512_loadu_si512(p); }

  static VI all(int x) { return _mm512_set1_epi32(x); }

  // Stores the lanes chosen by m packed at the front; a whole vector is written.
  static void squeeze(void* p, __mmask16 m, VI x) { put(p, _mm512_maskz_compress_epi32(m, x)); }

  static VI lanes() { return _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); }

  // Sets the constants from p and resets the counts. odds[k] = exp(beta k / STEP), the weight of a link k steps above
  // `low`. Returns the highest step of a link.
  int start(const Par& p, float* odds) {
    low = p.low;
    soft = p.soft;
    wide = p.wide;
    many = ln(p.many);
    steep = p.steep;
    per = STEP / p.beta;
    over = 1 + ln(p.most) * per;
    // at most NB - 2: a tie starts in the queue at best + 1
    const int top = std::min<int>((p.top - p.low) * STEP, NB - 2);
    e = forks = 0;
    for (int k = 0; k <= top; k++) odds[k] = dm::expf(k / per);
    return top;
  }

  // Takes the arrays for e ties of N nodes; some have spare entries for whole-vector reads and writes.
  template <class A> void rooms(int N, A take) {
    T = (Tie*)take(sizeof(Tie) * (e + 49));
    H = (uint32_t*)take(8ull * e + 128);
    D = (Node*)take(sizeof(Node) * (N + 1));
    lsize = (float*)memset(take(4ull * N), 0, 4ull * N);
    gone = (uint32_t*)take(e / 8 + 8);
    nb = (int32_t*)take(8ull * e);
    Q = (Item*)take(sizeof(Item) * (cap = e / 3 + 16));
    J = (Join*)take(sizeof(Join) * (N + 1));
    by = (int32_t*)take(4ull * e);
    R = {N, (int32_t*)take(4ull * (N + 1)), {}, {}, (uint32_t*)take(4ull * N)};
  }

  // If set (join.cpp), run() ends before the perturbed trees and leaves the cluster of every node here.
  int32_t** clusters = nullptr;

  // Clusters N nodes by the m links uv with scores s. take(bytes) returns memory at a multiple of 64, with room for one
  // vector more behind it. Joins above the level p.fork are made once, then the tables for level queries are built and
  // the perturbed trees are grown below that level.
  template <class A> void run(int64_t m, const Link* uv, const float* s, int N, const Par& p, A take) {
    float odds[NB];
    const int top = start(p, odds);
    // Count the links that score at least `low`.
    for (int64_t k = 0; k < m; k += 16)
      e += __builtin_popcount(_mm512_mask_cmp_ps_mask(first(m - k), _mm512_maskz_loadu_ps(first(m - k), s + k),
                                                      _mm512_set1_ps(p.low), _CMP_GE_OQ));
    rooms(N, take);
    // Write these links as ties T[1 ..]: x, y, sum 0, best = steps above `low` (at most top), sixteen scores at a time.
    // The chosen lanes are packed and permuted so that turn() gives consecutive records.
    for (int64_t k = 0, i = 1; k < m; k += 16) {
      const VF x = _mm512_maskz_loadu_ps(first(m - k), s + k);
      const __mmask16 on = _mm512_mask_cmp_ps_mask(first(m - k), x, _mm512_set1_ps(p.low), _CMP_GE_OQ);
      if (!on) continue;
      const VI a = _mm512_maskz_loadu_epi64(on, uv + k), b = _mm512_maskz_loadu_epi64(on >> 8, uv + k + 8),
               q = _mm512_min_epi32(_mm512_cvttps_epi32((x - p.low) * (float)STEP), all(top)),
               by = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15),
                                             _mm512_maskz_compress_epi32(on, lanes())),
               at = _mm512_add_epi32(by, by), c = _mm512_permutexvar_epi32(by, q),
               r[4] = {_mm512_permutex2var_epi32(a, at, b),
                       _mm512_permutex2var_epi32(a, _mm512_add_epi32(at, all(1)), b), _mm512_setzero_si512(), c};
      VI o[4];
      turn(r, o);
      for (int l = 0; l < 4; l++) put(T + i + 4 * l, o[l]);
      i += __builtin_popcount(on);
    }
    // Index the ties; each tie that stays starts with the weight of its best link, one step above that link.
    std::fill_n(from, NB, 0);
    index(N, R.pos, [&](Tie& t) {
      t.sum = odds[t.best];
      from[t.at = t.best + 1]++;
    });
    const int end = std::clamp<int>((p.fork - p.low) * STEP, 0, top);  // step of the level `fork`
    cur = top + 1;
    grow(end, take);
    int big = 1;
    open = low + cur * (1.f / STEP);
    for (int x = 0; x < N; x++) big = std::max(big, D[x].size);
    // A row of N entries for every bit in the size of the largest cluster.
    R.least = (uint32_t*)take(4ull * N * (32 - __builtin_clz(big)) + 64);
    int32_t* of = (int32_t*)take(4 * N);
    rows(R, 0, 16, of);
    if (clusters) *clusters = of;
    else if (end) fork(p, of, take);
  }

  // Builds the hash table, the clusters and their lists of ties for the ties T[1 .. e] of N clusters; T[0] stands for
  // none. pos: scratch of N + 1 entries; each(t) is called for every tie that stays.
  template <class Fn> void index(int N, int32_t* pos, Fn each) {
    lines = e / 8 + 2;
    room = 12 * lines;
    bits = 32 - __builtin_clz(e + 1);
    memset(H, 0, 64ull * lines);
    memset(gone, 0, e / 8 + 8);
    memset(pos, 0, 4 * (N + 1));
    memset(T + e + 1, 0, sizeof(Tie) * 48);  // zeroed padding for reads ahead of e
    T[0] = {};
    gone[0] = 1;
    alignas(64) int32_t w0[2][16], w1[2][16];
    // Enter the ties in H. Of several links between two nodes the first stays and takes the best step; the others, and
    // links of a node to itself, are dropped. Hashes are computed and their lines prefetched sixteen ties ahead (w0,
    // w1).
    for (int32_t i = 1 - 16, f = 0; i <= e; i += 16, f ^= 1) {
      const Tie* r = T + i + 16;
      const VI u = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29),
               a = _mm512_permutex2var_epi32(get(r), u, get(r + 4)),
               b = _mm512_permutex2var_epi32(get(r + 8), u, get(r + 12));
      VI at, mk;
      hashes(_mm512_shuffle_i32x4(a, b, 0x44), _mm512_shuffle_i32x4(a, b, 0xee), at, mk);
      put(w0[f], at);
      put(w1[f], mk);
      for (int j = 0; j < 16; j++) __builtin_prefetch(H + w0[f][j]);
      if (i > 0)
        for (int j = 0, c = std::min(e + 1 - i, 16); j < c; j++) {
          Tie& t = T[i + j];
          const uint32_t mk = w1[f ^ 1][j];
          uint32_t* o = slot(w0[f ^ 1][j], mk, t.x, t.y);
          if (__builtin_expect(*o || t.x == t.y, 0)) {
            Tie& d = T[t.x == t.y ? 0 : *o ^ mk];
            d.best = std::max(d.best, t.best);
            t.y = t.x;
            drop(i + j);
          } else *o = mk | i + j, room--, pos[t.x + 1]++, pos[t.y + 1]++;
        }
    }
    // Turn the counts of ties per cluster into start offsets in nb, and set up clusters of one member.
    for (int x = 0, at = 0; x <= N; x++) {
      const int c = x < N ? pos[x + 1] : 0;
      D[x] = {1, at, c, NONE, x, NONE, x, N};
      pos[x] = at;
      at += c;
    }
    // List every remaining tie under both of its clusters.
    for (int32_t i = 1; i <= e; i++)
      if (Tie& t = T[i]; __builtin_prefetch(nb + pos[T[i + 16].y], 1), t.x != t.y)
        nb[pos[t.x]++] = i, nb[pos[t.y]++] = i, each(t);
  }

  // Joins clusters best first, from step `cur` down to just above step `end`. On entry from[b] is the number of ties
  // that begin at step b. take(bytes) gives memory. Each join is recorded in J[now++], and the ties of the smaller
  // cluster pass to the larger one.
  template <class A> void grow(int end, A take) {
    nq = now = 0;
    spare = NONE;
    std::fill_n(head, NB, NONE);
    // Makes sure that the queue Q has room for sixteen more items.
    auto wider = [&] {
      if (__builtin_expect(nq + 16 > cap, 0)) Q = (Item*)memcpy(take(sizeof(Item) * (cap *= 2)), Q, sizeof(Item) * nq);
    };
    // Counting sort of the live ties by their first step into by[], lowest step first. Afterwards from[b] is the end of
    // step b, and `wait` counts the ties not yet taken, which are popped from the back.
    int32_t wait = 0;
    for (int k = 0; k < NB; k++) {
      const int c = from[k];
      from[k] = wait;
      wait += c;
    }
    for (int32_t i = 1; i <= e; i++)
      if (const Tie& t = T[i]; t.x != t.y) by[from[t.at]++] = i;

    enum { SOME = 256 };  // ties of the smaller cluster handled per batch

    // c[1 .. 5], per tie of a batch: the other cluster, sum, best | at << 16, index of its home line in H, mark.
    alignas(64) int32_t id[SOME + 32], c[6][SOME + 32], to[16], at[16], kept[SOME + 32], w[3][16];
    alignas(64) Tie rec[16];
    for (;;) {
      int i;
      // Next tie of step cur: first those that were queued again, then those that wait in by[]; else one step down.
      if (head[cur] != NONE) {
        const int j = head[cur], z = Q[j].next;
        i = Q[j].tie;
        head[cur] = z;
        Q[j].next = spare;
        spare = j;
        __builtin_prefetch(Q + z);
      } else if (wait > from[cur - 1]) {
        i = by[--wait];
        // Prefetch, sixteen at a time, the ties that come sixteen to 32 places later.
        if (wait % 16 == 0)
          for (int k = std::max(wait - 32, 0); k < wait - 16; k++) __builtin_prefetch(T + by[k]);
      } else if (--cur > end) continue;
      else return;
      if (gone[i >> 5] >> (i & 31) & 1) continue;  // the tie is gone (merged or used)
      Tie& t = T[i];
      if (t.at != cur) continue;  // stale entry: the tie is queued at another step
      // A tie that has fallen below the step at which it was queued goes back at its present step (step 0: not at all).
      const float high = tie(t);
      if (const int b = step(high); b < cur) {
        t.at = b;
        if (b) wider(), push(i, b);
        continue;
      }
      // Join: x is the larger cluster and keeps its number, y is emptied; the tie itself is marked as gone (x = y).
      int x = t.x, y = t.y;
      t.y = x;
      drop(i);
      if (D[x].size < D[y].size) std::swap(x, y);
      const float big = D[x].size / (float)D[y].size, lx = lsize[x] = ln(D[x].size += D[y].size);
      D[y].size = 0;
      // all: exp(-height / soft) in fixed point, where WHOLE is a join at `low`. part: the share that the larger side
      // bears, which is the share of the smaller side in the squared sizes.
      J[now] = {x, y, WHOLE * dm::expf(-high / (STEP * soft)) + 1, 1 / (1 + big * big)};
      // The ties of the smaller cluster pass to the larger one, SOME at a time. Those whose records stay are written
      // back into the tie lists of y's members, from the first member on (og, on: the list being filled, its count).
      int g = y, done = 0, og = y, on = 0;
      while (g != NONE) {
        int n = 0, k = 0, nk = 0;
        // Collect the numbers of the live ties from the lists of y's members (g, done: where the batch stopped).
        for (; g != NONE && n < SOME; g = D[g].more, done = 0) {
          const int32_t* in = nb + D[g].from;
          const int c = D[g].n;
          for (; done < c && n < SOME; done += 16) {
            const VI v = get(in + done);
            const __mmask16 live = _mm512_mask_testn_epi32_mask(
                first(c - done), _mm512_mask_i32gather_epi32(v, first(c - done), _mm512_srli_epi32(v, 5), gone, 4),
                _mm512_rolv_epi32(all(1), v));
            squeeze(id + n, live, v);
            n += __builtin_popcount(live);
          }
          if (done < c) break;
        }
        put(id + n, all(0));  // pad with tie 0 (none)
        for (int j = 0; j < n; j += 16) {
          VI o[4], a, mk;
          ties(id + j, o);
          // z = the cluster at the other end of the tie: x ^ y of the record ^ y (0x96 is a three-way XOR). Then the
          // new pair (x, z) is hashed.
          const VI z = _mm512_maskz_ternarylogic_epi32(first(n - j), o[0], o[1], all(y), 0x96);
          hashes(all(x), z, a, mk);
          put(c[1] + j, z);
          put(c[2] + j, o[2]);
          put(c[3] + j, o[3]);
          put(c[4] + j, a);
          put(c[5] + j, mk);
          for (int l = 0; l < 16; l++) __builtin_prefetch(H + c[4][j + l]);
        }
        k = n;
        if (room < k + 16) anew();  // rebuild the hash table if it might fill up
        for (int j = 0; j < k; j += 16) {
          const __mmask16 in = first(k - j);
          const VI me = get(id + j), z = get(c[1] + j), mk = get(c[5] + j), was = get(c[3] + j);
          // A guess per lane: the first entry of the home line whose high bits equal the mark, else the last place of
          // the line.
          for (int l = 0; l < 16; l++) {
            const uint32_t a = c[4][j + l],
                           m = _mm512_cmplt_epu32_mask(_mm512_xor_si512(_mm512_load_si512(H + a), all(c[5][j + l])),
                                                       all(1u << bits));
            at[l] = a + __builtin_ctz(m | 0x8000);
            to[l] = H[at[l]];
          }
          put(to, _mm512_maskz_and_epi32(in, get(to), all((1u << bits) - 1)));
          VI d[4];
          ties(to, d);
          // has: the guessed tie does join x and z. The other lanes go through slot(), which returns the entry of such
          // a tie or a free place, where this tie is then entered.
          __mmask16 has = _mm512_mask_cmpeq_epi32_mask(
              _mm512_mask_cmpeq_epi32_mask(in, d[0], all(x)) | _mm512_mask_cmpeq_epi32_mask(in, d[1], all(x)),
              _mm512_ternarylogic_epi32(d[0], d[1], all(x), 0x96), z);
          if (uint32_t rest = in & ~has) {
            uint32_t late = 0;
            for (; rest; rest &= rest - 1) {
              const int l = __builtin_ctz(rest);
              uint32_t* o = slot(c[4][j + l], c[5][j + l], x, c[1][j + l]);
              at[l] = o - H;
              if (*o) to[l] = *o ^ c[5][j + l], late |= 1 << l;
              else *o = c[5][j + l] | id[j + l], room--;
            }
            if (late) has |= late, ties(to, d);
          }
          // Merge with the tie that x already had with z: the sums add, best link and queue step take the maximum.
          const VF sum = _mm512_mask_add_ps(_mm512_castsi512_ps(get(c[2] + j)), has, _mm512_castsi512_ps(get(c[2] + j)),
                                            _mm512_castsi512_ps(d[2]));
          const VI two = _mm512_max_epu16(was, _mm512_maskz_mov_epi32(has, d[3])), up = _mm512_srli_epi32(two, 16),
                   best = _mm512_and_si512(two, all(0xffff));
          // stays: the record from y is kept, unless the record of x is queued at the same or a higher step.
          const __mmask16 stays = in & ~_mm512_mask_cmpge_epu32_mask(has, _mm512_or_si512(d[3], all(0xffff)), was);
          const VI b = step(tie(sum, _mm512_i32gather_ps(z, lsize, 4), _mm512_set1_ps(lx), best)),
                   win = _mm512_mask_mov_epi32(get(to), stays, me);
          // a merged tie now above its queue step is pushed
          const __mmask16 rise = _mm512_mask_cmpgt_epi32_mask(has, b, up);
          VI r[4] = {all(x), z, _mm512_castps_si512(sum),
                     _mm512_mask_or_epi32(two, rise, best, _mm512_slli_epi32(b, 16))},
             o[4];
          turn(r, o);
          for (int l = 0; l < 4; l++) put(rec + 4 * l, o[l]);  // record l lies at rec[l % 4 * 4 + l / 4]
          put(w[0], win);
          put(w[1], _mm512_maskz_ternarylogic_epi32(has, win, me, get(to), 0x96));
          put(w[2], _mm512_or_si512(mk, win));
          // Write the winning record, mark the losing one as gone (x = y = 0; tie 0 where there is none) and point the
          // hash entry at the winner.
          for (int l = 0, e = std::min(k - j, 16); l < e; l++)
            T[w[0][l]] = rec[l % 4 * 4 + l / 4], *(uint64_t*)&T[w[1][l]] = 0, drop(w[1][l]), H[at[l]] = w[2][l];
          squeeze(kept + nk, stays, me);
          nk += __builtin_popcount(stays);
          put(w[1], b);
          wider();
          for (uint32_t u = rise; u; u &= u - 1) push(w[0][__builtin_ctz(u)], w[1][__builtin_ctz(u)]);
        }
        for (int j = 0; j < nk; j++) {
          // When the list of member og is full, go on in the list of the next member that holds ties.
          while (on == D[og + 1].from - D[og].from) D[og].n = on, on = 0, og = D[og].more;
          nb[D[og].from + on++] = kept[j];
        }
      }
      D[og].n = on;
      // Append y's members that still hold ties to those of x, then all members of y to the row of x; joint of the
      // former last member of x names this join.
      if (on || og != y) D[og].more = NONE, D[D[x].end].more = y, D[x].end = og;
      D[D[x].last].next = y;
      D[D[x].last].joint = now++;
      D[x].last = D[y].last;
    }
  }

  // Turns the joins J[0 .. now) into the tables from which levels are read. way[g]: sum of the weights that the side of
  // node g bears in all its joins. pos[g]: place of g in a row where the members of a cluster lie side by side. least,
  // from index base on: per place a value of the join with the next place (0: no join), with a sparse table of range
  // minima (Bender & Farach-Colton, LATIN 2000, section 3): the join that united two places has the least value between
  // them. Serves trees q .. FORKS - 1; of[g]: number of g's final cluster. Returns the end of the table.
  int rows(Rows& r, int q, int base, int32_t* of) {
    const int N = r.n;
    int big = 1;
    uint32_t* a = r.least + base;
    memset(r.way, 0, 4 * N);
    *r.least = J[N].x = 0;
    // From the last join back: each side adds its share of the join's weight to the way that the joined cluster had so
    // far (w); j.x becomes the value for the table, 2 * w + 1.
    while (now--) {
      Join& j = J[now];
      const uint32_t a = j.all, b = a * j.part, w = r.way[j.x];
      r.way[j.y] = w + a - b;
      r.way[j.x] = w + b;
      j.x = 2 * w + 1;
    }
    for (int x = 0, at = 0, c = 0; x < N; c += D[x++].size > 0)
      if (const int was = at; D[x].size) {
        for (int g = x; g != NONE; g = D[g].next) a[r.pos[g] = at++] = J[D[g].joint].x, of[g] = c;
        big = std::max(big, at - was);
      }
    const int deep = 32 - __builtin_clz(big);  // levels of the table, by the largest cluster
    // The table also stands for the later trees until they get their own.
    std::fill(r.base + q, r.base + FORKS, base);
    std::fill(r.deep + q, r.deep + FORKS, deep);
    for (int k = 1; k < deep; k++, a += N)
      for (int i = 0, d = 1 << (k - 1); i < N - d; i++) a[N + i] = std::min(a[i], a[i + d]);
    return base + deep * N;
  }

  // Grows FORKS trees over the clusters that the first stage left (of: cluster of each node), each with the ties of
  // every cluster moved a little up or down. Fills F (the tables of all trees) and S (place and way of every node in
  // each tree); `forks` counts the trees grown.
  template <class A> void fork(const Par& p, const int32_t* of, A take) {
    int n = 0, k = 0;
    int32_t *size = (int32_t*)take(4 * R.n), *move = (int32_t*)take(4 * FORKS * R.n);
    float *l0 = (float*)take(4 * R.n), more[OFF + 1];
    // Number the remaining clusters 0 .. n - 1 and move the live ties to T[1 .. e] under these numbers.
    for (int x = 0; x < R.n; x++) size[n] = D[x].size, l0[n] = lsize[x], n += size[n] > 0;
    for (int w = 0; w <= e >> 5; w++)
      for (uint32_t z = _bzhi_u32(~gone[w], std::min(e + 1 - 32 * w, 32)); z; z &= z - 1) {
        const Tie t = T[32 * w + __builtin_ctz(z)];
        T[++k] = {of[t.x], of[t.y], t.sum, t.best};
      }
    e = k;
    F = {n,  (int32_t*)take(4 * (n + 1)), {},
         {}, (uint32_t*)take(4 * n),      (uint32_t*)take(4ull * FORKS * n * (32 - __builtin_clz(n | 1)) + 64)};
    S = (Seat*)take(sizeof(Seat) * R.n);
    index(n, F.pos, [](Tie&) {});
    // The moves of a cluster in the FORKS trees: evenly spaced values with standard deviation spread / size ^ shrink,
    // in steps, in pseudo-random order (Durstenfeld, Commun ACM 7, 420 (1964)). They are limited to OFF / 4 either way
    // and held in both halves of a dword.
    for (int c = 0; c < n; c++) {
      const float by = p.spread * STEP * sqrtf(3.f / (FORKS * FORKS - 1)) * dm::expf(-p.shrink * l0[c]);
      uint64_t z = c + 1;
      D[c].size = size[c];
      for (int i = 0; i < FORKS; i++) {
        z *= MUL;
        z ^= z >> 32;
        const int j = (uint32_t)z * (i + 1ull) >> 32;
        move[i * n + c] = move[j * n + c];
        move[j * n + c] = (uint16_t)std::clamp<int>(lrintf((2 * i + 1 - FORKS) * by), -OFF / 4, OFF / 4) * 0x10001;
      }
    }
    // factor on a sum for a move of d - OFF / 2 steps
    for (int d = 0; d <= OFF; d++) more[d] = dm::expf((d - OFF / 2) / per);
    Tie* T0 = (Tie*)take(sizeof(Tie) * (e + 17));
    auto copy = [&](void* x, size_t n) { return memcpy(take(n), x, n); };
    // Copies of the hash table, the tie lists and the clusters, restored before every tree but the first.
    const void *H0 = copy(H, 64ull * lines), *nb0 = copy(nb, 8ull * e), *D0 = copy(D, sizeof(Node) * (n + 1));
    const int room0 = room;
    // Applies fn to all ties, sixteen at a time, as four vectors of one field each (x, y, sum, best | at << 16).
    auto each = [&](const Tie* in, Tie* out, auto fn) {
      for (int i = 1; i <= e; i += 16) {
        VI r[4] = {get(in + i), get(in + i + 4), get(in + i + 8), get(in + i + 12)}, o[4];
        turn(r, o);
        fn(o);
        turn(o, r);
        for (int l = 0; l < 4; l++) put(out + i + 4 * l, r[l]);
      }
    };
    // T0: the ties with OFF added to the best link and to the queue step, so that a moved value stays above 0.
    each(T, T0, [&](VI* o) {
      const VF b =
          tie(_mm512_castsi512_ps(o[2]), _mm512_i32gather_ps(o[0], l0, 4), _mm512_i32gather_ps(o[1], l0, 4), o[3]) +
          (1.f + OFF);
      o[3] = _mm512_add_epi32(_mm512_add_epi32(o[3], all(OFF)),
                              _mm512_slli_epi32(_mm512_cvttps_epi32(_mm512_max_ps(b, _mm512_set1_ps(OFF / 2))), 16));
    });
    over -= OFF;
    for (int at = 16; forks < FORKS; forks++) {  // F.least[0] is the zero entry; tables start at 16
      const int32_t* by = move + forks * n;
      // The ties of this tree: the moves of both ends are added to best link and step, and the sum is scaled to match;
      // the step loses OFF again, saturating at 0 and NB - 1.
      each(T0, T, [&](VI* o) {
        const VI d = _mm512_add_epi16(_mm512_i32gather_epi32(o[0], by, 4), _mm512_i32gather_epi32(o[1], by, 4));
        o[2] = _mm512_castps_si512(_mm512_castsi512_ps(o[2]) *
                                   _mm512_i32gather_ps(_mm512_srai_epi32(d, 16), more + OFF / 2, 4));
        o[3] = _mm512_min_epu16(_mm512_subs_epu16(_mm512_add_epi16(o[3], d), all(OFF << 16)),
                                all((NB - 1) << 16 | 0xffff));
      });
      std::fill_n(from, NB, 0);
      for (int i = 1; i <= e; i++) from[T[i].at]++;
      if (forks) memcpy(H, H0, 64ull * lines), memcpy(nb, nb0, 8ull * e), memcpy(D, D0, sizeof(Node) * (n + 1));
      memcpy(lsize, l0, 4 * n);
      memset(gone, 0, e / 8 + 8);
      gone[0] = 1;
      T[0] = {};
      room = room0;
      cur = NB - 1;
      grow(0, take);
      at = rows(F, forks, at, size);
      open = low;
      // Seats of this tree; the way adds the node's way within its first-stage cluster.
      for (int u = 0; u < R.n; u++) S[u].pos[forks] = F.pos[of[u]], S[u].way[forks] = F.way[of[u]] + R.way[u];
    }
  }

  // For sixteen couples of places (x, y), lane l in tree l % 4: the indices i, j in t.least of the two sparse-table
  // entries that cover the places between them. Both are 0, the zero entry, where x = y or the two lie further apart
  // than the table reaches.
  static void spots(const Rows& t, VI x, VI y, VI& i, VI& j) {
    auto four = [](const int32_t* p) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)p)); };
    const VI a = _mm512_min_epi32(x, y), b = _mm512_max_epi32(x, y),
             k = _mm512_sub_epi32(all(31), _mm512_lzcnt_epi32(_mm512_or_si512(_mm512_sub_epi32(b, a), all(1)))),
             r = _mm512_add_epi32(four(t.base), _mm512_mullo_epi32(k, all(t.n)));
    const __mmask16 near = _mm512_mask_cmplt_epi32_mask(_mm512_cmpneq_epi32_mask(a, b), k, four(t.deep));
    i = _mm512_maskz_add_epi32(near, r, a);
    j = _mm512_maskz_sub_epi32(near, _mm512_add_epi32(r, b), _mm512_sllv_epi32(all(1), k));
  }

  // Level of sixteen couples of nodes. way: sum of the ways of both nodes; least: the table minimum between them, which
  // takes off the part above their common join. Result: low - soft * ln(sum / WHOLE), at least `under`; where least is
  // 0 (never joined) it is `under`.
  VF level(VI way, VI least, VF under) const {
    return _mm512_mask_max_ps(
        under, _mm512_test_epi32_mask(least, least), under,
        low - soft * ln(_mm512_cvtepu32_ps(_mm512_sub_epi32(_mm512_add_epi32(way, all(1)), least)) * (1.f / WHOLE)));
  }

  enum { LOT = 1024, FEW = 64 };  // most links per call of levels(); links per inner batch

  // lev[k] = level at which the ends of link uv[k] come to lie in one family, for m <= LOT links; it is never under
  // min(s[k], open). With forks it is the mean over the FORKS trees, or the level in the first tree R where both ends
  // lie in one first-stage cluster. s is read and lev written sixteen at a time, so both need room up to a multiple of
  // 16.
  void levels(const Link* uv, const float* s, int m, float* lev) const {
    alignas(64) int32_t in[LOT + 16], at[4][4 * FEW];
    __mmask16 one[FEW / 4];
    int n = 0;
    const VF far = _mm512_set1_ps(1e9f);
    // Without forks every link is read from the first tree R, in the last loop.
    if (!forks)
      for (n = m; m > 0; m -= 16) put(in + n - m, _mm512_add_epi32(lanes(), all(n - m)));
    for (int k0 = 0; k0 < m; k0 += FEW) {
      const int c = std::min(m - k0 + 15 & ~15, +FEW);
      // A last, shorter batch is padded with links (0, 0).
      Link pad[FEW];
      const Link* w =
          m - k0 < FEW ? (Link*)memcpy(memset(pad, 0, sizeof pad), uv + k0, sizeof(Link) * (m - k0)) : uv + k0;
      auto two = [&](int a, int b) {
        return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_load_si256((const __m256i*)(S + a))),
                                  _mm256_load_si256((const __m256i*)(S + b)), 1);
      };
      // Group g holds the links g / 4 * 16 + g % 4 + {0, 4, 8, 12}, four lanes (trees) each. A Seat is 32 bytes: four
      // places, then four ways.
      for (int g = 0; g < c / 4; g++) {
        const Link* l = w + g / 4 * 16 + g % 4;
        const VI a = two(l[0].u, l[4].u), b = two(l[8].u, l[12].u), d = two(l[0].v, l[4].v), e = two(l[8].v, l[12].v),
                 x = _mm512_shuffle_i32x4(a, b, 0x88), y = _mm512_shuffle_i32x4(d, e, 0x88);
        VI i, j;
        spots(F, x, y, i, j);
        one[g] = _mm512_cmpeq_epi32_mask(x, y);  // both ends in one first-stage cluster
        put(at[0] + 16 * g, i);
        put(at[1] + 16 * g, j);
        put(at[2] + 16 * g, _mm512_shuffle_i32x4(_mm512_add_epi32(a, d), _mm512_add_epi32(b, e), 0xdd));
      }
      // Single loads in place of a gather, for speed.
      auto four = [&](const int32_t* i) {
        return _mm_insert_epi32(
            _mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(F.least[i[0]]), F.least[i[1]], 1), F.least[i[2]], 2),
            F.least[i[3]], 3);
      };
      for (int j = 0; j < 4 * c; j += 4)
        _mm_store_si128((__m128i*)(at[3] + j), _mm_min_epu32(four(at[0] + j), four(at[1] + j)));
      for (int k = k0; k < k0 + c; k += 16) {
        const VF under = _mm512_min_ps(_mm512_loadu_ps(s + k), _mm512_set1_ps(open));
        VI r[4], o[4];
        auto of = [&](int g, VF under) {
          const int j = (k - k0) / 4 + g;
          r[g] = _mm512_castps_si512(
              _mm512_mask_mov_ps(level(get(at[2] + 16 * j), get(at[3] + 16 * j), under), one[j], far));
        };
        of(0, _mm512_permute_ps(under, 0));
        of(1, _mm512_permute_ps(under, 0x55));
        of(2, _mm512_permute_ps(under, 0xaa));
        of(3, _mm512_permute_ps(under, 0xff));
        // Transpose to one vector per tree and take the mean; links within one first-stage cluster (all four lanes
        // `far`) are listed in in[].
        turn(r, o);
        const VF x = (_mm512_castsi512_ps(o[0]) + _mm512_castsi512_ps(o[1]) +
                      (_mm512_castsi512_ps(o[2]) + _mm512_castsi512_ps(o[3]))) *
                     (1.f / FORKS);
        const __mmask16 same = _mm512_mask_cmp_ps_mask(first(m - k), x, far, _CMP_GE_OQ);
        _mm512_storeu_ps(lev + k, x);
        squeeze(in + n, same, _mm512_add_epi32(lanes(), all(k)));
        n += __builtin_popcount(same);
      }
    }
    // Links whose ends lie in one cluster of the first stage: their level comes from R.
    for (int k = 0; k < n; k += 16) {
      const __mmask16 on = first(n - k);
      const VI i = _mm512_maskz_mov_epi32(on, get(in + k)), u = _mm512_i32gather_epi32(i, &uv->u, 8),
               v = _mm512_i32gather_epi32(i, &uv->v, 8);
      VI a, b;
      spots(R, _mm512_i32gather_epi32(u, R.pos, 4), _mm512_i32gather_epi32(v, R.pos, 4), a, b);
      _mm512_mask_i32scatter_ps(
          lev, on, i,
          level(_mm512_add_epi32(_mm512_i32gather_epi32(u, R.way, 4), _mm512_i32gather_epi32(v, R.way, 4)),
                _mm512_min_epu32(_mm512_i32gather_epi32(a, R.least, 4), _mm512_i32gather_epi32(b, R.least, 4)),
                _mm512_min_ps(_mm512_i32gather_ps(i, s, 4), _mm512_set1_ps(open))),
          4);
    }
  }
};
}  // namespace agg

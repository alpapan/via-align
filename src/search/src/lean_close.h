// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_close.h: part of lean.cpp; pairs of chains without a line whose families support them get one, by transitive
// alignment through a partner that both share (neighbours of neighbours: Holm, Kaariainen, Rosenstrom & Schenkel,
// Bioinformatics 24, 2780 (2008), section 2.3).
// A node is an entry of evid::Graph (g.of gives its chain); its family is the node and up to 15 of its best partners.
// The evidence for a pair is the mean of kin.h over the two families, with weaker partners let in; it chooses the
// pairs. An ask is a pair proposed for a new row. Pairs under the threshold wait in SHORT for a short line (tail.h).

#pragma once
#include "lean_final.h"
#include "lean_walk.h"
#include "evid.h"
#include "aln.h"
#include "link.h"

namespace {
// Indexed by Short::back, in steps of half an octave: the share of a pair's mean that counts in Short::key().
alignas(64) float BACK[16] = {1};

// A pair without a line: an ask for a new row, or a pair that waits for a short line.
struct Short {
  int32_t x, y;  // its two nodes; after close_up() its two chains
  uint32_t p : 28, back : 4, q;  // p, q: places of the steps x to partner, partner to y; back: see BACK
  float e;  // the mean over the two families

  float key() const { return e * BACK[back]; }  // what limits on the number of pairs go by
};

// A link as one of its two nodes sees it (12 bytes, packed).
struct __attribute__((packed)) Step {
  uint32_t sp;  // stretch at the other node: start | end << 16
  // bits 0..47: where the blocks of the row lie (low bits of Ln::o.x); 48..59: their number; 60..62: tenths of the
  // shorter stretch that fit, less two (0..7); bit 63: the other node is on side b of the row.
  uint64_t at;
};

// The steps of all nodes, list by list; filled by close_up() and kept for the short lines.
Lazy<Step> STEPS;

// Estimated bytes of a short line: two ids of mean length, and 39 bytes for two blocks of numbers up to 999, the signs,
// the score and the fifth field.
inline double short_bytes() {
  double ids = 0;
  for (int c = 0; c < G.nchain; c++) ids += G.ch[C[c].u0].idlen;
  return 2 * ids / G.nchain + 39;
}

// Bytes of output expected for a waiting pair; cl.yield is the share that is written, as not every pair has a core.
inline double short_text() { return P("cl.yield", .85) * short_bytes(); }

Lost UNTRIED("short");  // counts the pairs that were not tried for a short line

// The pairs that wait for a short line, with a histogram of their keys by which the list is cut to a limit.
struct Shorts : Lazy<Short> {
  int64_t n = 0, lost = 0;  // n: entries; lost: entries that were dropped
  float low;  // the least mean that is held
  const int32_t* of = nullptr;  // chain of a node, while entries are named by nodes

  enum { FINE = 512, NB = 8 * FINE };  // histogram steps a unit of the key; steps in all (keys 0..8)

  int64_t h[NB + 1];  // after count(): entries whose key reaches step k

  // Fills h with the cumulative counts, from the highest key down.
  void count() {
    std::fill_n(h, NB + 1, 0);
    for (int64_t k = 0; k < n; k++) h[int(FINE * p[k].key())]++;
    for (int k = NB; k--;) h[k] += h[k + 1];
  }

  // The lowest step of the cumulative histogram h that no more than `most` entries reach.
  static int step(const int64_t* h, int64_t most) {
    int cut = NB;
    while (cut > 0 && h[cut - 1] <= most) cut--;
    return cut;
  }

  float bar(int64_t most) const { return (float)step(h, most) / FINE; }  // the same as a key

  // entries with a key of e or more, as counted
  int64_t from(float e) const { return h[std::min<int>(ceilf(FINE * e), NB)]; }

  // Keeps at most the `most` entries with the best keys. With o, half as many of the next best move to o. The others
  // are dropped and counted in `lost` and UNTRIED.
  void best(int64_t most, Shorts* o = nullptr) {
    count();
    const float cut = bar(most), next = bar(most + (o ? most / 2 : 0));
    int64_t to = 0, out = 0;
    Short* q = p;
    if (o)
      o->start(from(next) - from(cut) + 64), o->upto(from(next) - from(cut)), o->low = std::max(low, next), q = o->p;
    for (int64_t k = 0; k < n; k += 16) {
      const __mmask16 on = first(std::min<int64_t>(n - k, 16));
      // A Short is five dwords: gather, for sixteen entries, the word after y (its top four bits are `back`) and e, and
      // compare the keys with `next`.
      const VI at = _mm512_mullo_epi32(LANE, vi(5)),
               t = _mm512_srli_epi32(_mm512_mask_i32gather_epi32(vi(0), on, at, &p[k].y + 1, 4), 28);
      const uint32_t stay =
          from_on(on, _mm512_mask_i32gather_ps(vf(0), on, at, &p[k].e, 4) * _mm512_permutexvar_ps(t, vf(BACK)), next);
      for (uint32_t m = mask_bits(on) & ~stay; m; m &= m - 1) {
        const Short& s = p[k + __builtin_ctz(m)];
        if (of) UNTRIED(of[s.x], of[s.y]);
        else UNTRIED(s.x, s.y);
      }
      for (uint32_t m = stay; m; m &= m - 1) {
        const Short s = p[k + __builtin_ctz(m)];
        const bool up = s.key() >= cut;
        *(up ? p + to : q + out) = s;
        to += up;
        out += !up;
      }
    }
    lost += n - to - out;
    n = to;
    low = std::max(low, cut);
    if (o) o->n = out, o->lost = lost;
  }
} SHORT;

// Compare-exchange stages of a bitonic sorter on sixteen signed 32-bit lanes (K. E. Batcher, Proc. AFIPS SJCC 32:307,
// 1968), at lane distances J, J/2 and so on down to 1. Lane i takes the lesser value where exactly one of the bits J
// and K of i is set (K < 0: the other lanes), else the greater.
template <int J, int K> inline VI compared(VI x) {
  constexpr auto less = [] {
    int m = 0;
    for (int i = 0; i < 16; i++) m |= (!(i & J) != !(i & K)) << i;
    return m;
  }();
  const VI y = J == 1   ? _mm512_shuffle_epi32(x, _MM_PERM_ENUM(0xb1))
               : J == 2 ? _mm512_shuffle_epi32(x, _MM_PERM_ENUM(0x4e))
                        : _mm512_shuffle_i32x4(x, x, J == 4 ? 0xb1 : 0x4e);
  x = _mm512_mask_min_epi32(greater(x, y), K < 0 ? ~less & 0xffff : less, x, y);
  if constexpr (J > 1) return compared<J / 2, K>(x);
  else return x;
}

// Sorts sixteen numbers that fall and then rise into falling order.
inline VI falling(VI x) { return compared<8, 16>(x); }

// Sorts any sixteen numbers into rising order.
inline VI rising(VI x) { return compared<8, -16>(compared<4, 8>(compared<2, 4>(compared<1, 2>(x)))); }

// cl.direct: the mean over the families from which a pair is aligned directly.
inline float direct_from() {
  static const float x = P("cl.direct", 1.5);
  return x;
}

// The stage close. g: the graph of links (rows between nodes; g.q holds their scores as floats). Builds the lists of
// links of every node, the families, and by chain the chains with which it has a line already; then rates the pairs
// that the families name. The likeliest get rows through a shared partner, weaker ones wait in SHORT.
void close_up(evid::Graph& g) {
  enum {
    STEP = 16,  // steps of a link's score a unit, as in kin.h
    QS = 256,  // number of such steps: a byte
    ONE = (1 << 12) - 16,
    WAY = 1 << 19,
    TURN = 1 << 20,
    TURNS = 2047,
    YB = 20,  // bits of a chain number
    KB_ = 28,  // bits of a place in the lists of links
    AHEAD = 16,  // links ahead at which memory is prefetched
    VAIN = 1 << KB_  // marks a pair that was laid in vain
  };

  // cl.zero: the score from which a link counts (step 0); a partner weighs 0 at cl.from and 1 from cl.full on; cl.bar:
  // threshold of the mean for a new line; cl.pol: the mean from which a new line is polished.
  const float zero = P("cl.zero", -4.2), from = P("cl.from", -4.2), full = P("cl.full", 1), bar = P("cl.bar", 1.5),
              pol = P("cl.pol", 1.5);
  // most: a link's score counts up to this step (cl.top units)
  const int most = STEP * P("cl.top", 5), fewest = P("cl.least", 16);
  const VI least = vi(fewest);
  // cl.short: the mean from which a pair is tried for a short line.
  SHORT.low = std::min<float>(bar, P("cl.short", .1));
  // Pairs that stay when SHORT is cut: tail.lines a chain, or the square of the number of chains with the cap off.
  const int64_t hold = std::min((cap_on() ? P("tail.lines", 48) : G.nchain) * G.nchain, INT32_MAX / 2.);
  if (!g.m) return;
  // Chain numbers must fit YB bits.
  if (NC >> YB) return limit_note("chains", "no lines through families: more chains than the numbers hold");
  int cut = 0;  // links count above this step of their score
  // The links that the lists below can hold, by the bits of a place. If that is fewer than g.m, a histogram of the score
  // steps raises `cut` so that the best links count; the others are reported.
  if (double may = (1 << KB_ - 1) - 64. - 4. * g.N; may < g.m) {
    int64_t h[QS] = {}, out = 0;
    for (int64_t k = 0; k < g.m; k++) h[std::clamp<int>(lrintf((((float*)g.q)[k] - zero) * STEP), 0, QS - 1)]++;
    for (cut = QS - 1; cut && (may -= h[cut]) >= 0;) cut--;
    for (int x = 1; x <= cut; x++) out += h[x];
    if (cut) limit_note("rows", "the % weakest of % links lead to no lines through families", out, g.m);
    if (Left left{"links"}; cut)
      for (int64_t k = 0; k < g.m; k++)
        if (const int x = lrintf((((float*)g.q)[k] - zero) * STEP); x > 0 && x <= cut)
          left(g.of[g.uv[k].u], g.of[g.uv[k].v]);
    if (cut >= most) return;
  }

  // Every way out of the function returns to the stage link.
  struct Back {
    ~Back() { stage("link"); }
  } back;

  stage("close");
  const int N = g.N;
  const int64_t m = g.m;
  const int32_t* of = g.of.data();
  int64_t n = 0;

  // The links of every node lie in two parallel arrays, each list from a multiple of eight places on (a cache line of
  // Two). L[k]: x = other node << 8 | score steps, sp = the stretch at this node; R[k]: the same link as a Step.
  struct Two {
    uint32_t x, sp;
  };

  Lazy<int32_t> on(m + 48, true);  // indices in g of the links that count
  Lazy<uint8_t> q(m + 16, true);  // their score steps
  // lo, hi: the list of node u is [lo[u], hi[u]); key: by chain, its number of link ends (packed further below); hat:
  // offsets into `has`, two for a chain.
  std::vector<uint32_t> lo(N + 1), hi(N), key(NC), hat(2 * NC + 2);
  uint32_t wide = 0;  // the longest list of a node
  // Quantise the scores to steps, sixteen at a time, and keep the links above `cut`.
  for (int64_t k = 0; k < m; k += 16) {
    const VI x = _mm512_cvtps_epi32(lesser(greater((vf((float*)g.q + k) - vf(zero)) * vf(STEP), vf(0)), vf(QS - 1)));
    const __mmask16 y = _mm512_mask_cmpgt_epi32_mask(first(std::min<int64_t>(m - k, 16)), x, vi(cut));
    on.upto(n + 48);
    q.upto(n + 16);
    squeeze(&on[n], y, add(vi(k), LANE));
    _mm_storeu_si128((__m128i*)&q[n], _mm512_cvtepi32_epi8(_mm512_maskz_compress_epi32(y, x)));
    n += __builtin_popcount(y);
  }
  // Valid indices behind the end: the prefetch below reads on[] past n.
  put(&on[n], vi(0));
  put(&on[n + 16], vi(0));
  for (int64_t j = 0; j < n; j++) {
    const auto [u, v] = g.uv[on[j]];
    hi[u]++;
    hi[v]++;
  }
  for (int u = 0; u < N; u++)
    key[of[u]] += hi[u], wide = std::max(wide, hi[u]), lo[u + 1] = lo[u] + (hi[u] + 7 & ~7), hi[u] = lo[u];
  // Long lists reserve address space for all places that KB_ bits can name, so that they may grow in place.
  const uint32_t places = lo[N] >> 21 ? 1 << KB_ : 0;
  Lazy<Two> L(std::max(lo[N] + 16, places));
  Lazy<Step>& R = STEPS;
  R.start(std::max(lo[N] + 1, places));
  L.upto(lo[N] + 16);
  R.upto(lo[N] + 1);
  // Enters the link of row l between nodes u (side a) and v (side b), with score steps q, in the lists of both.
  auto enter = [&](const Ln& l, uint32_t u, uint32_t v, uint32_t q) __attribute__((always_inline)) {
    const uint32_t sa = l.a0 | (uint32_t)l.a1 << 16, sb = l.b0 | (uint32_t)l.b1 << 16, a = hi[u]++, b = hi[v]++;
    const uint64_t at =
        _bzhi_u64(l.o.x, 48) | std::min<uint64_t>(l.no, 0xfff) << 48 |
        (uint64_t)std::clamp(int(10.f * (fit_of(l) & GUESS - 1) / std::min(l.a1 - l.a0, l.b1 - l.b0)) - 2, 0, 7) << 60;
    L[a] = {v << 8 | q, sa};
    R[a] = {sb, at | 1ull << 63};
    L[b] = {u << 8 | q, sb};
    R[b] = {sa, at};
  };
  // Zero the last eight places of every list, so that the padding behind its links is empty.
  for (int u = 1; u <= N; u++) put(&L[std::max(lo[u], 8u) - 8], vi(0));
  std::fill_n(&L[lo[N]], 16, Two{});
  for (int64_t j = 0; j < n; j++) {
    const int k = on[j];
    const Ln& l = LN[g.row[k]];
    const uint32_t u = g.uv[k].u, v = g.uv[k].v;
    // Prefetch in bursts of eight: the rows and the places in L and R of the links AHEAD.
    if (j % 8 == 0)
      for (int64_t i = j + AHEAD; i < j + AHEAD + 8; i++) {
        const evid::Link w = g.uv[on[i]];
        line_ahead(LN + g.row[on[i]]);
        for (const uint32_t t : {hi[w.u], hi[w.v]}) __builtin_prefetch(&L[t], 1), __builtin_prefetch(&R[t], 1);
      }
    enter(l, u, v, q[j]);
  }
  on.drop();
  q.drop();
  // even, odd: lanes that pick every second dword of two vectors
  const VI even = add(LANE, LANE), odd = add(even, vi(1)), top = vi(most);
  // Two folders: good links within a folder (score from cl.side on) come first, so that they make the families.
  const VI good = vi(int(STEP * (P("cl.side", 0) - zero)));
  // Where all members would be likely links (score from cl.drawn on), only the cl.kept best stay; the other places go
  // by lot among the likely links.
  const int kept = P("cl.kept", 4), drawn = STEP * (P("cl.drawn", -1) - zero);

  // The families, best first, lane 0 being the node itself. F[u]: node << 8 | weight (0..255); K[u].at: places in L and
  // R of the steps to the members; K[u].sp: the stretches at the members.
  struct alignas(64) Kin {
    uint32_t at[16], sp[16];
  };

  enum { AT = 22 };  // bits of a place within the list of one node

  Lazy<evid::List> F(N);
  F.upto(N);
  Lazy<Kin> K(N);
  K.upto(N);
  std::vector<uint8_t> fam(N);  // members of the family with a weight
  std::vector<float> inv(N);  // 1 / the sum of their weights
  // rank: key[] of a node's chain; nat, nodes: the nodes by chain
  std::vector<uint32_t> rank(N + 16), nat(NC + 2), nodes(N + 1);
  // key[c] = number of the chain's links << YB | c: a pair is looked for from the chain with the lesser key. Queries
  // get the count 0, so that they look for their pairs.
  for (int c = 0; c < NC; c++)
    key[c] = (G.some() && c < G.n0 ? 0 : std::min(key[c], (1u << 31 - YB) - 1)) << YB | c;
  // Makes the family of node u (F, K, fam, inv) from its list of links; draw: seed of the lot.
  auto family = [&](int u, uint32_t draw) __attribute__((always_inline)) {
    VI best = vi(0);
    const VI last = vi((1 << AT) - 1);
    // Sort key of the sixteen links from place k on: x << AT | (all ones - place in the list), 0 outside `in`. Of equal
    // x the earlier place is greater, and the place is read back as ~key & last.
    auto placed = [&](uint32_t k, __mmask16 in, VI x) {
      return _mm512_maskz_sub_epi32(in, _mm512_or_si512(_mm512_slli_epi32(x, AT), last), add(vi(k - lo[u]), LANE));
    };
    // The score steps of link words t; with two folders a good link within a folder gets bit QS and so sorts first.
    auto steps = [&](VI t) {
      const VI x = _mm512_and_si512(t, vi(QS - 1));
      return G.dir2 ? _mm512_mask_or_epi32(
                          x, _mm512_cmpge_epi32_mask(x, good) & ~across(vi(of[u]), pick(of, _mm512_srli_epi32(t, 8))),
                          x, vi(QS))
                    : x;
    };
    // the x words of sixteen links
    auto links = [&](uint32_t k) { return _mm512_permutex2var_epi32(vi(&L[k]), even, vi(&L[k + 8])); };
    // Running best sixteen: the lane-wise greater of a falling and a rising vector holds the best sixteen of both and
    // falls, then rises.
    for (uint32_t k = lo[u]; k < hi[u]; k += 16)
      best = falling(greater(best, rising(placed(k, first(std::min(hi[u] - k, 16u)), steps(links(k))))));
    // x: the fifteenth best (lane 14). If it is a likely link and the list has more than 15, the places behind the
    // `kept` best are filled by a deterministic pseudo-random draw (hash of the node number and `draw`) among the
    // likely links below them.
    if (const int x = _mm_extract_epi32(_mm512_extracti32x4_epi32(best, 3), 2) >> AT;
        (x & QS - 1) >= drawn && hi[u] - lo[u] > 15) {
      const VI under = _mm512_permutexvar_epi32(vi(kept - 1), best);
      VI lot = vi(0);
      for (uint32_t k = lo[u]; k < hi[u]; k += 16) {
        const VI t = links(k), y = steps(t);
        const __mmask16 in = first(std::min(hi[u] - k, 16u)),
                        on = _mm512_mask_cmpge_epi32_mask(_mm512_mask_cmplt_epi32_mask(in, placed(k, in, y), under), y,
                                                          vi(x & QS | drawn));
        lot = falling(greater(
            lot, rising(placed(k, on,
                               _mm512_srli_epi32(
                                   _mm512_mullo_epi32(add(_mm512_srli_epi32(t, 8), vi(draw * (uint32_t)agg::Tree::MUL)),
                                                      vi(agg::Tree::MUL >> 32)),
                                   AT + 1)))));
      }
      // The drawn links get their keys by score again, are put behind the kept ones, and the fifteen are sorted to
      // fall.
      const VI at = _mm512_andnot_si512(lot, last),
               y = sub(
                   _mm512_or_si512(
                       _mm512_slli_epi32(
                           steps(_mm512_mask_i32gather_epi32(vi(0), first(15 - kept), add(at, vi(lo[u])), L.p, 8)), AT),
                       last),
                   at);
      best = _mm512_permutexvar_epi32(
          sub(vi(15), LANE), rising(_mm512_maskz_mov_epi32(
                                 0x7fff, _mm512_mask_permutexvar_epi32(best, ~first(kept), sub(LANE, vi(kept)), y))));
    }
    const __mmask16 in = first(std::min(hi[u] - lo[u], 15u));
    // x: the node itself in lane 0 with the highest score that counts, then the members; w: weights, the capped steps
    // mapped linearly to 0 at `from` and QS - 1 at `full`.
    const VI at = add(vi(lo[u]), _mm512_andnot_si512(best, last)),
             x = _mm512_alignr_epi32(_mm512_mask_i32gather_epi32(vi(0), in, at, L.p, 8), vi(u << 8 | most), 15),
             w = _mm512_cvtps_epi32(
                 greater(vf(0), lesser(vf(QS - 1), _mm512_fmsub_ps(vf(lesser(_mm512_and_si512(x, vi(QS - 1)), top)),
                                                                   vf((QS - 1) / (full - from) / STEP),
                                                                   vf((QS - 1) * (from - zero) / (full - from))))));
    const __mmask16 y = _mm512_test_epi32_mask(w, w);
    put(&F[u], _mm512_maskz_ternarylogic_epi32(y, x, vi(~255), w, 0xea));
    fam[u] = __builtin_popcount(y);
    inv[u] = 1.f / _mm512_reduce_add_epi32(w);
    put(K[u].at, up<1>(at));
    put(K[u].sp,
        // A Step is three dwords, sp the first. The node itself spans 0..0x7fff.
        _mm512_alignr_epi32(_mm512_mask_i32gather_epi32(vi(0), in, add(at, add(at, at)), R.p, 4), vi(0x7fff0000), 15));
  };
  for (int u = 0; u < N; u++) family(u, u), rank[u] = key[of[u]], nat[of[u] + 2]++;
  const int64_t all = m + g.nweak;
  // has: by chain (the one of the pair with the lesser key), the chains with which it has a line, then those with which
  // it has a weak one (chain, then index of the line): a weak line gives way to a better one between other nodes.
  // end[0]: 2 * that chain + 1 if weak; end[1]: the other chain.
  Lazy<int32_t> has, end[2];
  std::vector<int32_t> mark(NC, -1), slot(NC, -1);
  const VI chain = vi((1 << YB) - 1);  // mask of the chain number in a key
  // cl.soft: a line under this score is weak and does not bar its pair; cl.anew: the mean from which another row is
  // tried.
  const float soft = P("cl.soft", -3), again = P("cl.anew", 1.5);

  struct Old {
    int32_t by, k;
  };

  std::vector<Old> old(NC, {-1}), anew;
  for (auto& x : end) x.start(all + 16), x.upto(all + 16);
  // Stores end[] for sixteen lines from `at` on; a, b: the keys of their chains; yields: the weak ones.
  auto ends = [&](int64_t at, VI a, VI b, __mmask16 yields) {
    const VI x = _mm512_and_si512(lesser(a, b), chain), y = add(x, x);
    put(&end[0][at], _mm512_mask_add_epi32(y, yields, y, vi(1)));
    put(&end[1][at], _mm512_and_si512(greater(a, b), chain));
  };
  for (int64_t k = 0; k < m; k += 16) {
    const __mmask16 in = first(std::min<int64_t>(m - k, 16));
    const VI a = vi(g.uv + k), b = vi(g.uv + k + 8);
    const VF s = vf((float*)g.q + k);
    ends(k, pick(rank.data(), _mm512_maskz_permutex2var_epi32(in, a, even, b)),
         pick(rank.data(), _mm512_maskz_permutex2var_epi32(in, a, odd, b)),
         from_on(in, s, g.deaf) & ~from_on(in, s, soft));  // weak: from g.deaf on and under soft
  }
  for (int64_t k = 0; k < g.nweak; k += 16) {
    auto of = [&](int d) { return _mm512_maskz_loadu_epi32(first(std::min<int64_t>(g.nweak - k, 16)), &g.weak[d][k]); };
    // weak where the sign bit of g.weak[2] is clear
    ends(m + k, pick(key.data(), of(0)), pick(key.data(), of(1)), ~_mm512_movepi32_mask(of(2)));
  }
  // Calls f for every line in four interleaved streams: neighbours often update the same counter and would wait for
  // each other.
  auto each = [&](auto f) {
    const int64_t q = all / 4;
    for (int64_t k = 0; k < q; k++) f(k), f(k + q), f(k + 2 * q), f(k + 3 * q);
    for (int64_t k = 4 * q; k < all; k++) f(k);
  };
  // Counting sort by end[0]: counts (two words for a weak line), offsets, then the entries.
  each([&](int64_t k) { hat[end[0][k] + 2] += 1 + (end[0][k] & 1); });
  for (int c = 0; c < NC; c++) nat[c + 2] += nat[c + 1];
  for (int c = 0; c < 2 * NC; c++) hat[c + 2] += hat[c + 1];
  has.start(hat[2 * NC + 1] + 1);
  has.upto(hat[2 * NC + 1] + 1);
  each([&](int64_t k) {
    uint32_t& h = hat[end[0][k] + 1];
    const int y = end[0][k] & 1;
    has[h + y] = k;
    has[h] = end[1][k];
    h += 1 + y;
  });
  for (auto& x : end) x.drop();
  for (int u = 0; u < N; u++) nodes[nat[of[u] + 1]++] = u;
  typedef Short Ask;
  int64_t room = std::max<int64_t>(0, CAPL - NL);  // new rows that the limit on rows allows
  const int64_t spill = room + room / 4;  // asks that are buffered: a quarter more
  // Scratch by node (B, seen, way, far: what the family at hand says of every node, and the first member that leads
  // there) and by chain (M: the asks of a chain, the fields of Short and the other chain).
  std::vector<int32_t> mem(4 * (N + 48) + 7 * (NC + 32));
  int32_t *B = mem.data(), *seen = B + N + 48, *way = seen + N + 48, *far = way + N + 48, *M[7], base = 0;
  Lazy<Ask> ask(spill + NC + 64, true);
  Lazy<uint16_t> val(spill + NC + 64, true);
  int64_t na = 0, over = 0;  // na: asks held
  for (int k = 0; k < 7; k++) M[k] = far + N + 48 + k * (NC + 32);
  int32_t said_ = 0;
  SHORT.start(2 * (hold + spill + 2 * NC + 64), true);  // address space alone; pages come as the list grows
  // A vector of sixteen lanes from four calls four(first lane), each of which returns four lanes.
  auto sixteen = [](auto four) __attribute__((always_inline)) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_set_m128i(four(4), four(0))),
                              _mm256_set_m128i(four(12), four(8)), 1);
  };
  // B at four nodes, as four lanes.
  auto said = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) __attribute__((always_inline)) {
    return _mm_insert_epi32(_mm_insert_epi32(_mm_insert_epi32(_mm_cvtsi32_si128(B[a]), B[b], 1), B[c], 2), B[d], 3);
  };

  // Tables that interleave five vectors of sixteen dwords into sixteen records of five dwords (Short), vector by vector
  // of the output. at: lane to take (+16: from the second operand, for fields 1 and 3); on[][0]: lanes of fields 2 and
  // 3; on[][1]: lanes of field 4.
  struct Zip {
    alignas(64) uint32_t at[5][16];
    uint16_t on[5][2];

    constexpr Zip() : at(), on() {
      for (int j = 0; j < 80; j++)
        at[j / 16][j % 16] = j / 5 + j % 5 % 2 * 16, on[j / 16][0] |= (j % 5 / 2 == 1) << j % 16,
                       on[j / 16][1] |= (j % 5 == 4) << j % 16;
    }
  };

  static constexpr Zip zip;

  enum { SOON = 24 };

  // Work list filled by plan(). One job covers 16 links of the list of one family member: position in L in the low KB_
  // bits, index of the member in the family above them.
  std::vector<uint32_t> jobs(wide + 128);
  uint32_t* job = jobs.data();
  alignas(64) int32_t w[16], to[16];  // w: weight of each member; to: end of its list, tagged as a job
  int nj = 0, own_jobs = 0;  // jobs in all; jobs of the first member's list
  // Prefetches the two cache lines (16 links) that a job will read.
  auto fetch = [&](uint32_t at) {
    const Two* z = &L[_bzhi_u32(at, KB_)];
    line_ahead(z);
    line_ahead(z + 8);
  };
  // Prepares the search from node u (a stretch of a chain): fixed-point weights of its family members (weight byte
  // times inv[u] * ONE), one job for every 16 links of each member's list, and prefetches for the first SOON jobs.
  auto plan = [&](int u) {
    alignas(64) int32_t at[16];
    const VI x = vi(&F[u]), i = _mm512_srli_epi32(x, 8), k = _mm512_slli_epi32(LANE, KB_);
    nj = 0;
    put(w, _mm512_cvtps_epi32(vf(_mm512_and_si512(x, vi(255))) * vf(inv[u] * ONE)));
    put(at, add(pick(lo.data(), i), k));
    put(to, add(pick(hi.data(), i), k));
    line_ahead(K[u].at);
    line_ahead(K[u].sp);
    for (int k = 0; k < fam[u]; k++) {
      VI x = add(vi(at[k]), _mm512_slli_epi32(LANE, 4));
      const int m = to[k] - at[k] + 15 >> 4;
      put(job + nj, x);
      for (int t = 16; __builtin_expect(t < m, 0); t += 16) put(job + nj + t, x = add(x, vi(256)));
      nj += m;
      if (!k) own_jobs = nj;
    }
    // Zero jobs behind the last one, so that fetch() ahead of the end reads a valid place.
    put(job + nj, vi(0));
    put(job + nj + 16, vi(0));
    for (int j = 0; j < SOON; j++) fetch(job[j]);
  };
  // An ask is a pair of nodes that wants a row; where asks exceed the room, rate() ranks them by a worth. cl.usual:
  // usual number of fitting pairs of a row; cl.long: power of that number in the cost; cl.level: where the worth levels
  // off; cl.mob: asks of one chain beyond which later ones stand back; cl.back: nats per unit of ln(place).
  const float usual = P("cl.usual", 36), power = P("cl.long", 1.3), level = P("cl.level", 10), mob = P("cl.mob", 300),
              yield = P("cl.back", 3), half = 2 / M_LN2;  // half: half octaves per unit of natural log
  int64_t behind = 0;  // asks that stood back, for the status note
  for (int t = 1; t < 16; t++) BACK[t] = t & 1 ? M_SQRT1_2 * BACK[t - 1] : .5f * BACK[t - 2];  // BACK[t] = 2^(-t/2)
  // cl.cover: weight of the share of the shorter stretch that should fit; cl.sure: weight of the two step scores, per
  // unit of score (the link bytes count STEP steps a unit).
  const float cover = P("cl.cover", 5), sure = P("cl.sure", .2) / STEP;
  Lost left("rows"), direct("direct");  // per-chain counts of what a limit left out
  int floor = 0;  // least worth that an ask needs for a row; 0: none set yet
  SHORT.of = of;  // the waiting pairs are named by nodes for now
  // Renames the waiting pairs of SHORT from nodes to chains and clears the flag bits of q from VAIN up.
  auto chains = [&] {
    for (int64_t i = 0; i < SHORT.n; i++)
      SHORT[i].x = of[SHORT[i].x], SHORT[i].y = of[SHORT[i].y], SHORT[i].q &= VAIN - 1;
    SHORT.of = nullptr;
    R.most = lo[N] + 1;
  };
  // Fills val[] with the worth of the asks from k on, sixteen at a time. fit = pairs expected to fit where the two
  // steps overlap on the partner. Worth = min(ln(mean * fit) + cover * share of the shorter stretch + sure * step
  // scores, level) - power * max(ln(fit / usual), 0) - the term for standing back; stored as 200 * worth + 400, held in
  // 0 .. NB - 1.
  auto rate = [&](int64_t k) {
    for (val.upto(na + 16); k < na; k += 16) {
      const __mmask16 in = first(std::min<int64_t>(na - k, 16));
      auto get = [&](const void* x, VI k) { return _mm512_mask_i32gather_epi32(vi(0), in, k, x, 4); };
      auto wide = [](VI s) { return greater(vf(span(s)), vf(1)); };
      // An Ask has five dwords, hence the gather stride of 5; w is the word that holds p (low KB_ bits) and back.
      const VI at = _mm512_mullo_epi32(LANE, vi(5)), w = get(&ask[k].y + 1, at),
               p = _mm512_and_si512(w, vi((1 << KB_) - 1)), q = get(&ask[k].q, at);
      const VF e = as_f(get(&ask[k].e, at));
      const VI p2 = add(p, p), q2 = add(q, q), p3 = add(p2, p), q3 = add(q2, q), a = get(R.p, p3),
               c = get(&L[0].sp, q2);
      const VF px = wide(get(&L[0].sp, p2)), qy = wide(get(R.p, q3));
      // Tenths of the step's shorter stretch that fit (three bits of Step::at, stored less two), taken relative to the
      // stretch v on the partner.
      auto dense = [&](VI k, VF u, VF v) {
        return (vf(_mm512_and_si512(_mm512_srli_epi32(get((char*)R.p + 8, k), 28), vi(7))) + vf(2.5f)) * lesser(u, v) /
               v;
      };
      auto score = [&](VI k) { return lesser(_mm512_and_si512(get(L.p, k), vi(255)), top); };
      const VF fit = vf(.1f) * wide(common(a, c)) * lesser(dense(p3, px, wide(a)), dense(q3, qy, wide(c))),
               v = lesser(vln(greater(e * fit, vf(1e-9f))) + vf(cover) * lesser(vf(1), fit / lesser(px, qy)) +
                              vf(sure) * vf(add(score(p2), score(q2))),
                          vf(level)) -
                   vf(power) * greater(vln(fit * vf(1 / usual)), vf(0)) -
                   vf(yield / half) * vf(_mm512_srli_epi32(w, KB_));
      VI z = lesser(greater(_mm512_cvtps_epi32(v * vf(200) + vf(400)), vi(0)), vi(SHORT.NB - 1));
      // With chosen queries the pairs that may be printed lie NB higher, so that they are cut last.
      if (picked())
        z = _mm512_mask_add_epi32(z, written(pick(of, get(&ask[k].x, at)), pick(of, get(&ask[k].y, at))), z,
                                  vi(SHORT.NB));
      _mm256_storeu_si256((__m256i*)&val[k], _mm512_cvtepi32_epi16(z));
    }
  };
  // Compacts the asks from k on: those under the floor go; they wait for a short line if their pair has no row yet and
  // may be printed. The entries of anew (asks that challenge an existing row) follow their asks to the new places.
  auto sift = [&](int64_t k) {
    auto o = std::lower_bound(anew.begin(), anew.end(), k, [](const Old& a, int64_t k) { return a.by < k; }), z = o;
    int64_t to = k;
    SHORT.upto(SHORT.n + na - k + 16);
    for (; k < na; k++) {
      const Ask s = ask[k];
      const bool in = val[k] >= floor;
      if (o < anew.end() && o->by == k) {
        if (in) *z++ = {(int32_t)to, o->k};
        o++;
      } else if (!in && written(of[s.x], of[s.y])) SHORT[SHORT.n++] = s, left(of[s.x], of[s.y]);
      ask[to] = s;
      val[to] = val[k];
      to += in;
    }
    anew.erase(z, anew.end());
    over += na - to;
    na = to;
  };
  // Raises the floor until no more than `room` asks lie at or over it, then sifts all asks. The upper half of the scale
  // (pairs that may be printed, see rate()) is served first.
  auto fewer = [&] {
    if (!floor) rate(0);
    std::vector<int64_t> h(2 * SHORT.NB + 1);
    for (int64_t k = 0; k < na; k++) h[val[k]]++;
    for (int k = 2 * SHORT.NB; k--;) h[k] += h[k + 1];
    const int64_t own = h[SHORT.NB];  // asks in the upper half of the scale
    floor = own > room ? SHORT.NB + SHORT.step(&h[SHORT.NB], room)
                       : SHORT.step(h.data(), std::max(own, room - std::max<int64_t>(ASKED - own, 0)));
    sift(0);
  };
  const float low = std::min(bar, SHORT.low);  // the least mean that counted when the search began
  // A node that wins cl.crowd firm links in a round shows gaps in the searched lists. Chains with such a node in a
  // family search again (new links, new draw) while they win firm links, at most cl.turns rounds; two sure steps are
  // laid whatever the mean. A query sweeps its sure partners' lists in turn and rests after cl.draws rounds without a
  // win.
  const int crowd = P("cl.crowd", 16), turns = P("cl.turns", 32), draws = P("cl.draws", 3);
  const float firm = P("cl.firm", 1);  // score of a firm link
  // firm link and sure step (cl.path), in steps of the link byte
  const uint32_t firm_ = STEP * (firm - zero), sure_ = STEP * (P("cl.path", 3) - zero);
  // won: firm links won, by node; wat: by chain, where its pairs begin in wait; swept: by node, links of its list that
  // a query has gone through.
  std::vector<uint32_t> won(N + 16), wat, swept;
  std::vector<uint8_t> act;  // by chain: nonzero if it searches in the coming round
  Lazy<Short> wait;  // waiting short-line pairs of the chains that search again
  std::vector<evid::Link> faint;  // new lines too weak for a link
  int turn = 0;  // number of the round, from 0
  bool more = false, tight = false;  // more: a further round is wanted; tight: the room for rows ran out
  // The three arrays of the graph by link; with the first new rows they move to copies that can grow (own_).
  int32_t *row = g.row, *sc = g.q;
  evid::Link* uv = g.uv;
  Lazy<char>* own_[3] = {};
  int64_t k = m, plain = 0, skipped = 0;  // k: entries of row, sc and uv in use
  double may1 = cap_of("cl.cap1", 1), may2 = cap_of("cl.cap2", 1);  // caps on the counted work for the new rows
  Cols* ring = nullptr;
  std::vector<int32_t> from_;
  const int nx = G.some() ? G.n0 : NC;  // chains that search: with known lines the queries alone
  // True if only the lines of queries are written and chain c is one.
  auto query = [&](int c) { return G.only && (G.some() ? c < nx : QUERY[c]); };
  // True if node u has at least `crowd` sure links, that is more sure partners than a family holds.
  auto wide_of = [&](int u) {
    int c = 0;
    for (uint32_t k = lo[u]; k < hi[u]; k++) c += (L[k].x & 255) >= sure_;
    return c >= crowd;
  };
  // Queries with that many sure partners are marked to search again from the start.
  if (G.only) {
    swept.resize(N);
    for (int u = 0; u < N; u++)
      if (query(of[u]) && wide_of(u)) act.resize(NC), act[of[u]] = draws + 1, more = true;
  }
// One round: every (active) chain x collects, over its nodes, the chains without a line to x for which the two families
// speak; these become asks for rows or wait for a short line.
round:
  plan(nodes[0]);
  for (int x = 0; x < nx; x++) {
    if (turn && !act[x]) continue;
    const int32_t own = said_;  // slot[] values below this are not of chain x
    // mark[c] == x: x has a line with chain c, or is c. old[c] = {x, link}: x has only a weak row with c, which does
    // not bar the pair.
    mark[x] = x;
    for (uint32_t k = hat[2 * x]; k < hat[2 * x + 1]; k++) mark[has[k]] = x;
    for (uint32_t k = hat[2 * x + 1]; k < hat[2 * x + 2]; k += 2) old[has[k]] = {x, has[k + 1]};
    for (uint32_t h = nat[x]; h < nat[x + 1]; h++) {
      const int u = nodes[h];
      // A family of one member offers no path.
      if (fam[u] < 2) {
        plan(nodes[h + 1]);
        continue;
      }
      // B holds one sum per node, stamped with `base`: a value under the current base is stale, so B is cleared only
      // every TURNS nodes. Below the stamp: bit WAY (the node needs no listing) and the weighted sum of link scores.
      if (base / TURN == TURNS) memset(B, base = 0, 4 * N);
      base += TURN;
      const VI vb = vi(base);
      const uint32_t* sp = K[u].sp;
      int ns = 0, nt = 0;
      // The members themselves start with their weight times the top score, and with WAY set.
      _mm512_mask_i32scatter_epi32(B, first(fam[u]), _mm512_srli_epi32(vi(&F[u]), 8),
                                   _mm512_or_si512(add(vb, _mm512_mullo_epi32(vi(w), top)), vi(WAY)), 4);
      // First sum: for every node v linked to a member k, B[v] += w[k] * score of the link. Two passes: the nodes met
      // in the first list are summed and flagged, but the list of fresh nodes restarts after them.
      for (int j = 0, end = own_jobs; j < nj; end = nj) {
        for (ns = 0; j < end; j++) {  // nodes of the first list already have lines with u
          const uint32_t at = job[j], k = at >> KB_;
          const Two* a = &L[_bzhi_u32(at, KB_)];
          fetch(job[j + SOON]);
// The same step on vectors of 256 bits.
#if SS_NARROW
          alignas(32) uint32_t i[16], v[16];
          v8::Y s[2], t[2];
          V8_ALL (h, 2) {
            const __m256 p = _mm256_castsi256_ps(v8::halves(a + 8 * h, a + 8 * h + 4)),
                         q = _mm256_castsi256_ps(v8::halves(a + 8 * h + 2, a + 8 * h + 6));
            t[h] = _mm256_castps_si256(_mm256_shuffle_ps(p, q, 0x88));
            s[h] = _mm256_castps_si256(_mm256_shuffle_ps(p, q, 0xdd));
            v8::st(i + 8 * h, _mm256_srli_epi32(t[h], 8));
          }
          asm("" : "+m"(i));
          V8_ALL (h, 2) {
            using v8::Y;
            using v8::all;
            using v8::both;
            const Y was = v8::fetch(B, i + 8 * h), b = v8::most(was, all(base)), z = v8::bc(sp + k),
                    in = v8::upto(to[k] - at - 8 * h),
                    // meet: the stretch of this link on the member and that of the step from u overlap by `fewest`
                    // residues or more (least end less greatest start, by one multiply-add of the 16-bit halves).
                    meet = v8::over(_mm256_madd_epi16(
                                        _mm256_blend_epi16(_mm256_max_epu16(s[h], z), _mm256_min_epu16(s[h], z), 0xaa),
                                        all(0x1ffff)),
                                    all(fewest - 1));
            const unsigned fresh = v8::bits(v8::but(both(in, meet), _mm256_slli_epi32(b, 12)));
            const Y o = v8::close(fresh);
            static_assert(WAY << 12 == INT32_MIN, "its bit is the sign");
            v8::st(v + 8 * h,
                   v8::pick(in,
                            v8::add(v8::any(b, both(meet, all(WAY))),
                                    _mm256_madd_epi16(v8::least(both(t[h], all(255)), all(most)), v8::bc(w + k))),
                            was));
            v8::st(seen + ns, v8::by(v8::ld(i + 8 * h), o));
            v8::st(way + ns, v8::add(o, all(at + 8 * h)));
            ns += __builtin_popcount(fresh);
          }
          asm("" : "+m"(v));
          V8_ALL (l, 16) B[i[15 - l]] = v[15 - l];
#else
          // t: node << 8 | score of 16 links. meet: the stretches of the two steps overlap enough on the member. fresh:
          // first such path to a node; the node goes to seen[], the place of the link (with the member's index) to
          // way[].
          const __mmask16 in = first(std::min<int>(to[k] - at, 16));
          const VI p = vi(a), q = vi(a + 8), t = _mm512_permutex2var_epi32(p, even, q),
                   was = sixteen(
                       [&](int i) { return said(a[i].x >> 8, a[i + 1].x >> 8, a[i + 2].x >> 8, a[i + 3].x >> 8); }),
                   b = greater(was, vb);
          const __mmask16 meet = _mm512_cmpge_epi32_mask(
                              _mm512_madd_epi16(common(_mm512_permutex2var_epi32(p, odd, q), vi(sp[k])), vi(0x1ffff)),
                              least),
                          fresh = _mm512_mask_testn_epi32_mask(in & meet, b, vi(WAY));
          alignas(64) int32_t v[16];
          put(v, _mm512_mask_mov_epi32(was, in,
                                       _mm512_dpwssd_epi32(_mm512_mask_or_epi32(b, meet, b, vi(WAY)),
                                                           lesser(_mm512_and_si512(t, vi(255)), top), vi(w[k]))));
          squeeze(seen + ns, fresh, _mm512_srli_epi32(t, 8));
          squeeze(way + ns, fresh, add(vi(at), LANE));
          ns += __builtin_popcount(fresh);
          // past the list the old value; of a node met twice the first lane
#pragma GCC unroll 16
          for (int l = 15; l >= 0; l--) B[a[l].x >> 8] = v[l];
#endif
        }
      }
      // The jobs of the next node are laid out and prefetched while this one is finished.
      plan(nodes[h + 1]);
      put(seen + ns, vi(0));
      // Compacts seen, way and far (the chain of the node) to the lanes of m.
      auto keep = [&](__mmask16 m, int j, VI y) {
        const VI v = vi(seen + j), p = vi(way + j);
        squeeze(seen + nt, m, v);
        squeeze(way + nt, m, p);
        squeeze(far + nt, m, y);
        nt += __builtin_popcount(m);
      };
      // Kept are nodes of chains that may pair with x and whose rank word exceeds key[x]: a pair is searched from one
      // of its chains only, the one with fewer links.
      for (int j = 0; j < ns; j += 16) {
        const VI t = pick(rank.data(), vi(seen + j)), y = _mm512_and_si512(t, chain);
        keep(_mm512_mask_cmpgt_epi32_mask(first(std::min(ns - j, 16)) & across(vi(x), y), t, vi(key[x])), j, y);
      }
      put(far + nt, vi(0));
      ns = std::exchange(nt, 0);
      // Chains with which x already has a line go.
      for (int j = 0; j < ns; j += 16) {
        const VI y = vi(far + j);
        keep(_mm512_mask_cmpneq_epi32_mask(first(std::min(ns - j, 16)), pick(mark.data(), y), vi(x)), j, y);
      }
      put(seen + nt, vi(0));
      put(seen + nt + 16, vi(0));
      const VI steps = vi(K[u].at);
      for (int j = 0; j < 16; j++) line_ahead(&F[seen[j]]);
      // Second sum: for each remaining node v the sums in B over v's own family, by weight; scaled by inv[v], this is
      // the mean link score between the two families.
      for (int j = 0; j < nt; j += 16) {
        // The sixteen products weight * B of the family of candidate j + k (stale entries of B count as zero).
        auto one = [&](int k) __attribute__((always_inline)) {
          const uint32_t* t = F[seen[j + k]].x;
          line_ahead(&F[seen[j + k + 16]]);
          const VI b = sixteen([&](int i) {
            uint64_t p, q;
            memcpy(&p, t + i, 8);
            memcpy(&q, t + i + 2, 8);
            return said((uint32_t)p >> 8, p >> 40, (uint32_t)q >> 8, q >> 40);
          });
          return _mm512_mullo_epi32(_mm512_and_si512(vi(t), vi(255)), _mm512_and_si512(greater(b, vb), vi(WAY - 1)));
        };
        // two and fold add vectors while transposing them, so that sixteen vectors end as one with a sum per candidate.
        auto two = [&](int k) __attribute__((always_inline)) {
          const VI p = one(k), q = one(k + 1);
          return add(_mm512_unpacklo_epi32(p, q), _mm512_unpackhi_epi32(p, q));
        };
        auto fold = [](VI p, VI q) { return add(_mm512_shuffle_i32x4(p, q, 0x88), _mm512_shuffle_i32x4(p, q, 0xdd)); };
        VI s[4] = {};
#pragma GCC unroll 1
        for (int k = 0, e = std::min(nt - j, 16); k < e; k += 4) {
          const VI p = two(k), q = two(k + 2);
          s[k >> 2] = add(_mm512_unpacklo_epi64(p, q), _mm512_unpackhi_epi64(p, q));
        }
        const VI v = vi(seen + j), y = vi(far + j), p = vi(way + j);
        const VF mean = vf(fold(fold(s[0], s[1]), fold(s[2], s[3]))) * pick(inv.data(), v) * vf(1.f / STEP / ONE);
        // The threshold of the short lines has risen since the start: pairs between the old and the new one are counted
        // as not tried, unless they have a weak row.
        if (__builtin_expect(SHORT.low > low, 0) && !turn)
          for (uint32_t z = mask_bits(from_on(first(std::min(nt - j, 16)), mean, low)) &
                            ~mask_bits(from_on(0xffff, mean, std::min(bar, SHORT.low)));
               z; z &= z - 1)
            if (const int to = far[j + __builtin_ctz(z)]; old[to].by != x) UNTRIED(x, to), SHORT.lost++;
// Columns of M, one record per chain that x asks for (slot[chain] numbers it): 0 node u, 1 node v, 2 step from u to the
// partner, 3 step from there to v, 4 mean (float bits), 5 chain of v. Of several node pairs the best mean stays. On 256
// bits the records are entered one by one.
#if SS_NARROW
        alignas(64) int32_t by[2][16];
        put(by[0], _mm512_permutexvar_epi32(_mm512_srli_epi32(p, KB_), steps));
        put(by[1], as_i(mean));
        for (uint32_t on = mask_bits(from_on(first(std::min(nt - j, 16)), mean, std::min(bar, SHORT.low))); on;
             on &= on - 1) {
          const int l = __builtin_ctz(on), to = far[j + l], had = slot[to], fresh = had < own, at = fresh ? said_ : had,
                    // a loser is written to a dump record behind all others
                    e = by[1][l], t = fresh | e > M[4][at - own] ? at - own : NC + 16;
          slot[to] = at;
          said_ += fresh;
          M[0][t] = u;
          M[1][t] = seen[j + l];
          M[2][t] = by[0][l];
          M[3][t] = way[j + l] & (1 << KB_) - 1;
          M[4][t] = e;
          M[5][t] = to;
        }
        continue;
#endif
        // on: the mean reaches the threshold; lone: no earlier lane names the same chain; fresh: of these, chains that
        // x has not asked for yet, which get new records.
        const __mmask16 on = from_on(first(std::min(nt - j, 16)), mean, std::min(bar, SHORT.low)),
                        lone = _mm512_mask_testn_epi32_mask(
                            on, _mm512_conflict_epi32(_mm512_mask_mov_epi32(sub(vi(-1), LANE), on, y)), vi(-1)),
                        fresh = _mm512_mask_cmplt_epi32_mask(
                            lone, _mm512_mask_i32gather_epi32(vi(0), lone, y, slot.data(), 4), vi(own));
        const VI c[6] = {vi(u),
                         v,
                         _mm512_permutexvar_epi32(_mm512_srli_epi32(p, KB_), steps),
                         _mm512_and_si512(p, vi((1 << KB_) - 1)),
                         as_i(mean),
                         y};
        _mm512_mask_i32scatter_epi32(slot.data(), fresh, y, _mm512_maskz_expand_epi32(fresh, add(vi(said_), LANE)), 4);
        for (int k = 0; k < 6; k++) squeeze(M[k] + said_ - own, k ? fresh : 0xffff, c[k]);
        said_ += __builtin_popcount(fresh);
        // The other lanes meet an existing record: the better mean stays.
        if (uint32_t again = mask_bits(on) & ~mask_bits(fresh)) {
          alignas(64) int32_t a[5][16];
          for (int k = 0; k < 5; k++) put(a[k], c[k]);
          for (; again; again &= again - 1)
            if (const int l = __builtin_ctz(again), t = slot[far[j + l]] - own; a[4][l] > M[4][t])
              for (int k = 0; k < 5; k++) M[k][t] = a[k][l];
        }
      }
    }
    // True if both steps (places in L) score at least sure_.
    auto sure = [&](uint32_t p, uint32_t q) { return std::min(L[p].x & 255, L[q].x & 255) >= sure_; };
    // Later rounds, queries: the lists of the node's sure partners in turn, some 16 * NC links a round (swept keeps the
    // place). A path of two sure steps that overlap gets a record with mean 0, or replaces the path of a record whose
    // mean is under the bar and whose own path is not sure.
    if (turn && query(x))
      for (uint32_t h = nat[x]; h < nat[x + 1]; h++) {
        const int u = nodes[h];
        for (int64_t more = 16ll * NC; more > 0 && swept[u] < hi[u] - lo[u];)
          if (const uint32_t p = lo[u] + swept[u]++, v = L[p].x >> 8; (L[p].x & 255) >= sure_) {
            const VI sp = vi(R[p].sp);
            more -= hi[v] - lo[v];
            for (uint32_t k = lo[v]; k < hi[v]; k += 16) {
              const VI a = vi(&L[k]), b = vi(&L[k + 8]), t = _mm512_permutex2var_epi32(a, even, b);
              __mmask16 on =
                  _mm512_mask_cmpge_epi32_mask(first(std::min(hi[v] - k, 16u)), _mm512_and_si512(t, vi(255)),
                                               vi(sure_)) &
                  _mm512_cmpge_epi32_mask(
                      _mm512_madd_epi16(common(_mm512_permutex2var_epi32(a, odd, b), sp), vi(0x1ffff)), least);
              const VI r = pick(rank.data(), _mm512_maskz_srli_epi32(on, t, 8)), y = _mm512_and_si512(r, chain);
              on = _mm512_mask_cmpneq_epi32_mask(_mm512_mask_cmpgt_epi32_mask(on & across(vi(x), y), r, vi(key[x])),
                                                 pick(mark.data(), y), vi(x));
              for (uint32_t z = mask_bits(on); z; z &= z - 1)
                if (const uint32_t q = k + __builtin_ctz(z), w = L[q].x >> 8, to = of[w];
                    std::exchange(mark[to], x) != x) {
                  int at = slot[to] - own;
                  if (at < 0) at = (slot[to] = said_++) - own, M[4][at] = 0, M[5][at] = to;
                  else if (((float*)M[4])[at] >= bar || sure(M[2][at], M[3][at])) continue;
                  M[0][at] = u;
                  M[1][at] = w;
                  M[2][at] = p;
                  M[3][at] = q;
                }
            }
          }
      }
    int many = said_ - own;  // records of chain x in M
    ask.upto(na + many);
    SHORT.upto(SHORT.n + many + 16);
    const int64_t had = na;
    // Later rounds: the records are merged with the pairs of x that wait already. Of a pair found twice the better mean
    // stays; a pair that was laid in vain (VAIN in q) is not laid again; a pair under the bar whose path has two sure
    // steps becomes an ask. Records marked -1 are dropped and the rest compacted.
    if (turn) {
      const int some = many + wat[x + 1] - wat[x];
      SHORT.upto(SHORT.n + some + 16);
      ask.upto(na + some);
      float* const e = (float*)M[4];
      int to = 0;
      for (uint32_t i = wat[x]; i < wat[x + 1]; i++) {
        const Short& s = wait[i];
        const int t = slot[of[s.x] ^ of[s.y] ^ x] - own;  // record of the other chain of the pair, if any
        const bool may = s.e < bar && s.q < VAIN;
        if (t >= 0 && may && (e[t] >= s.e || sure(M[2][t], M[3][t]))) {
          e[t] = std::max(e[t], s.e);
          continue;
        }
        if (t >= 0) e[t] = -1;
        if (may && sure(s.p, s.q)) ask[na++] = s;
        else SHORT[SHORT.n++] = s;
      }
      for (int t = 0; t < many; t++) {
        if (e[t] >= 0 && e[t] < bar && sure(M[2][t], M[3][t]))
          ask[na++] = {M[0][t], M[1][t], (uint32_t)M[2][t], 0, (uint32_t)M[3][t], e[t]}, e[t] = -1;
        if (e[t] >= 0) {
          for (int d = 0; d < 6; d++) M[d][to] = M[d][t];
          to++;
        }
      }
      many = to;
    }
    // More than cl.mob records: they are ranked by the mean (counting sort, 32 steps a unit), and those beyond cl.mob
    // get their distance in half octaves, 15 at most, in the bits of column 2 above KB_ (Short::back).
    if (many > mob) {
      int c[257] = {};
      auto step = [&](int i) { return 255 - int(32 * ((float*)M[4])[i]); };
      for (int i = 0; i < many; i++) c[step(i) + 1]++;
      for (int k = 0; k < 256; k++) c[k + 1] += c[k];
      for (int i = 0; i < many; i++) M[6][i] = ++c[step(i)];
      put(M[6] + many, vi(1));
      behind += many - mob;
      for (int i = 0; i < many; i += 16)
        put(M[2] + i,
            _mm512_or_si512(
                vi(M[2] + i),
                _mm512_slli_epi32(
                    lesser(_mm512_cvtps_epi32(greater(vln(vf(vi(M[6] + i)) * vf(1 / mob)), vf(0)) * vf(half)), vi(15)),
                    KB_)));
    }
    // The records are shared out. weak: the pair has a weak row; any: it has none; up: its mean reaches the bar, so it
    // becomes an ask; the others wait in SHORT if the pair may be printed.
    for (int i = 0; i < many; i += 16) {
      const __mmask16 in = first(std::min(many - i, 16)),
                      weak = _mm512_mask_cmpeq_epi32_mask(
                          in, _mm512_mask_i32gather_epi32(vi(x), in, vi(M[5] + i), old.data(), 8), vi(x)),
                      any = in & ~weak;
      const uint32_t up = mask_bits(from_on(any, vf((float*)M[4] + i), bar));
      VI c[5];
      const __mmask16 on = picked() ? any & written(vi(x), _mm512_maskz_mov_epi32(in, vi(M[5] + i))) : any;
      // Appends record k to the asks. If both steps are firm the two nodes win a link each; a node that reaches `crowd`
      // calls for a further round.
      auto asked = [&](int k) {
        const Ask& a = ask[na++] = {M[0][k],           M[1][k],          (uint32_t)M[2][k], (uint32_t)M[2][k] >> KB_,
                                    (uint32_t)M[3][k], ((float*)M[4])[k]};
        if (std::min(L[a.p].x & 255, L[a.q].x & 255) >= firm_) more |= (++won[a.x] >= crowd) | (++won[a.y] >= crowd);
      };
      for (uint32_t y = up; __builtin_expect(y, 0); y &= y - 1) asked(i + __builtin_ctz(y));
      // A pair with a weak row asks anew if its mean reaches `again` and the row does not join the same two nodes; anew
      // notes which link the ask challenges.
      for (uint32_t y = mask_bits(from_on(weak, vf((float*)M[4] + i), again)); y; y &= y - 1)
        if (const int k = i + __builtin_ctz(y), o = old[M[5][k]].k;
            o >= m || std::minmax(g.uv[o].u, g.uv[o].v) != std::minmax(M[0][k], M[1][k]))
          anew.push_back({(int32_t)na, o}), asked(k);
// On 256 bits: each record of 20 bytes is written in turn, and the output advances only past those that stay.
#if SS_NARROW
      {
        char* o = (char*)&SHORT[SHORT.n];
        const uint32_t go = mask_bits(on) & ~up;
        V8_ALL (h, 2) {
          auto col = [&](int k) { return v8::ld(M[k] + i + 8 * h); };
          const v8::Y a = _mm256_unpacklo_epi32(col(1), col(2)), b = _mm256_unpackhi_epi32(col(1), col(2)),
                      d = _mm256_unpacklo_epi32(col(3), col(4)), e = _mm256_unpackhi_epi32(col(3), col(4)),
                      r[4] = {_mm256_unpacklo_epi64(a, d), _mm256_unpackhi_epi64(a, d), _mm256_unpacklo_epi64(b, e),
                              _mm256_unpackhi_epi64(b, e)};
          V8_ALL (k, 8) {
            memcpy(o, M[0] + i + 8 * h + k, 4);
            _mm_storeu_si128((__m128i*)(o + 4),
                             k < 4 ? _mm256_castsi256_si128(r[k & 3]) : _mm256_extracti128_si256(r[k & 3], 1));
            o += sizeof(Short) & -(go >> (8 * h + k) & 1);
          }
        }
        SHORT.n += __builtin_popcount(go);
        continue;
      }
#endif
      // The five columns are compressed to the records that stay and interleaved into records of five dwords (tables
      // zip).
      for (int k = 0; k < 5; k++) c[k] = _mm512_maskz_compress_epi32(on & ~up, vi(M[k] + i));
      for (int k = 0; k < 5; k++) {
        const VI at = vi(zip.at[k]);
        put((VI*)&SHORT[SHORT.n] + k,
            _mm512_mask_permutexvar_epi32(
                _mm512_mask_blend_epi32(zip.on[k][0], _mm512_permutex2var_epi32(c[0], at, c[1]),
                                        _mm512_permutex2var_epi32(c[2], at, c[3])),
                zip.on[k][1], at, c[4]));
      }
      SHORT.n += __builtin_popcount(on & ~up);
    }
    // Once a floor is set, new asks are rated and sifted at once; too many asks raise it.
    if (floor) rate(had), sift(had);
    if (na > spill) fewer();
    if (SHORT.n > hold + hold / 4) SHORT.best(hold);  // a quarter over `hold`: only the best `hold` stay
  }
  wait.drop();
  if (na > room - ASKED) fewer();
  val.drop();
  if (behind && (over || SHORT.lost))
    limit_note("candidates",
               "% pairs whose families speak for them stood back: their chain had hundreds of likelier ones (cl.mob)",
               std::exchange(behind, 0));
  if (over)
    limit_note(
        "rows",
        "% pairs whose families speak for them are left to short lines: those of most worth filled the room for rows (ln.most: more than the list may hold)",
        over),
        work_left(over / (over + na + 0.));
  tight |= std::exchange(over, 0) > 0;
  more = (more || turn) && (!tight || ASKED);  // when tight, room is left for the pairs of queries alone
  if (!more)
    for (int d : {0, 1}) g.weak[d].drop();
  if (!na && !turn && !more) return chains();
  const int64_t had = k;  // links before this round
  if (na) {
    // The least key() such that at most `most` of the asks whose mean reaches e lie at or over it; nothing is counted
    // where all asks fit under `most`. Serves the caps on the work for the new rows.
    auto least_of = [&](float e, double most) {
      std::vector<int64_t> h(SHORT.NB + 1);
      for (int64_t i = 0; i < na * (na > most); i++)
        if (ask[i].e >= e) h[int(SHORT.FINE * ask[i].key())]++;
      for (int k = SHORT.NB; k--;) h[k] += h[k + 1];
      return (float)SHORT.step(h.data(), most) / SHORT.FINE;
    };
    const float shine = least_of(pol, may1);  // least key of a row that is polished
    if (!more) L.drop(), F.drop(), K.drop();
    has.drop();
    ask.upto(na + 48);
    std::fill_n(&ask[na], 48, ask[na - 1]);  // three vectors of padding: copies of the last ask
    // The asks now get their lines: laid, fitted, the likeliest polished, tested. Before the first rows, row, sc and uv
    // move to arrays that can grow (with room for all later rounds if there may be any) and the old arrays are
    // released.
    if (!ring) {
      const int64_t most = more ? m + CAPL - NL + 64 : m + na;
      const void* was[3] = {row, sc, uv};
      for (int d = 0; d < 3; d++) {
        const int b = d > 1 ? 8 : 4;  // bytes per entry: row and sc 4, uv 8
        (own_[d] = &g.all.emplace_back(most * b + 128))->upto((m + na) * b + 128);
        memcpy(own_[d]->p, was[d], m * b);
      }
      row = (int32_t*)own_[0]->p;
      sc = (int32_t*)own_[1]->p;
      uv = (evid::Link*)own_[2]->p;
      g.sure.wider(g.ns + na + 1, g.ns, g.ns + most - m + 1);
      for (auto& x : g.all)
        if (x.p == (char*)g.row || x.p == (char*)g.q || x.p == (char*)g.uv) x.drop();
      ring = (Cols*)g_fn.lazy(sizeof(Cols) * (ring_rows() + 64), true);
      from_.resize(ring_rows() + 16);
      RAW.start(RAWS);
      // Later rounds only extend the arrays.
    } else {
      for (int d = 0; d < 3; d++) own_[d]->upto((k + na) * (d > 1 ? 8 : 4) + 128);
      g.sure.upto(g.ns + na + 1);
    }

    // value of Ln::round for rows made here; polish tier of directly aligned rows
    enum { ROUND = 15, DIRECT = PART2 + 3 };

    raw_at = 0;
    NW0 = INT64_MAX;
    KB = 0;
    RING = NL;
    FN = ring - RING;
    alignas(64) Edge T[64];
    int32_t e1[32], e2[32];  // indices into T of the two steps of each path, for compose()
    int tier = P("cl.tier", FILLED);  // polish tier of rows laid through a shared partner
    const int price = P("cl.pay", 128 << 8 | 128);  // what each polished row pays: two bytes as made by pay_byte()
    anew.push_back({(int32_t)na});
    const Old* o = anew.data();
    // cl.few: a likely pair whose tested line keeps fewer aligned pairs than this is dropped here and aligned directly
    // below; 0 where its cap (may2) is spent.
    int few = (may2 > 0) * P("cl.few", 20);
    // Finishes the batch of new rows RING..NL: rigid fit, polish of the likeliest within the caps may1 / may2, the
    // final test and score. Rows that pass enter the graph as links (row, sc, uv); then the batch buffers are reset.
    auto done = [&] {
      fit_rows(RING, NL, M_CFIT);
      std::vector<int32_t> w;
      std::vector<uint32_t> by, pay;
      for (int64_t i = RING; i < NL; i++)
        if (Ln& l = LN[i]; l.w = l.o = keep(l.w, l.nw), l.s = 0, ask[from_[i - RING]].e >= pol) {
          if (tier == DIRECT || ask[from_[i - RING]].key() >= shine)
            spans(l), w.push_back(i), by.push_back(l.b << 4 | tier), pay.push_back(price),
                (tier == DIRECT ? may2 : may1)--;
          else plain++;  // counted: not polished, under the cap's threshold
        }
      polish_all(w.data(), by.data(), pay.data(), w.size());
      final_rows(-1, RING, NL);
      for (int64_t i = RING; i < NL; i++)
        if (Ln& l = LN[i]; l.no) {
          Ask& a = ask[from_[i - RING]];
          const bool up = of[a.x] == l.a;
          while (o->by < from_[i - RING]) o++;
          // Too few pairs on a likely pair with no earlier row: the row goes, its ask keeps e and is aligned directly.
          if (l.len < few && a.e >= direct_from() && o->by != from_[i - RING]) {
            l.no = 0;
            l.s = -1e9f;
            continue;
          }
          TESTED++;
          a.e = l.s >= g.deaf ? -2 : -1;  // marks: -2 a line that counts as a link, -1 a weaker line
          // The pair already had a row: the one with the higher score stays, the other is cleared.
          if (o->by == from_[i - RING]) {
            Ln &was = LN[o->k < m ? row[o->k] : std::exchange(g.weak[2][o->k - m], -1)], &z = l.s > was.s ? was : l;
            z.no = 0;
            z.s = -1e9f;
            TESTED--;
            if (!l.no) continue;
            if (o->k < m) memcpy(sc + o->k, &z.s, 4);
          }
          row[k] = i;
          memcpy(sc + k, &l.s, 4);
          uv[k] = {up ? a.x : a.y, up ? a.y : a.x};
          g.note(k, l);
          // Slot k is kept only for a row of at least g.deaf; a weaker one is remembered in faint if rounds follow.
          if (l.s >= g.deaf) k++;
          else if (more) faint.push_back({l.a, l.b});
        }
      RING = NL;
      FN = ring - RING;
      raw_at = 0;
    };
    // Unpacks the two steps of asks i..i+15 into one half of T (the halves alternate) as Edges: low 48 bits of Step::at
    // are the block pointer, the upper bits go to info. Prefetches the steps of the next sixteen asks.
    auto edges = [&](int64_t i) {
      for (int j = 0; j < 32; j++) {
        const Ask &a = ask[i + j / 2], &b = ask[i + j / 2 + 16];
        const bool far = (j & 1) == (of[a.x] < of[a.y]);
        const uint64_t z = R[far ? a.q : a.p].at;
        Edge& e = T[(i & 16) * 2 + j];
        e.w = (const Blk*)_bzhi_u64(z, 48);
        e.info = z >> 48 << 16 ^ far << 31;
        line_ahead(&R[j & 1 ? b.q : b.p]);
      }
    };
    edges(0);
    // Sixteen asks at a time: compose the two lines of each path into an alignment of the pair and make rows of them.
    for (int64_t i = 0, pairs = 0; i < na; i += 16) {
      edges(i + 16);
      for (int j = 0; j < 32; j++) e1[j] = (i * 2 + 2 * j) & 63, e2[j] = e1[j] + 1;
      Lines r;
      const int made = compose(T, e1, e2, std::min<int64_t>(na - i, 16), r);
      alignas(64) int32_t t[6][16];
      put(t[0], r.k);
      put(t[1], r.len);
      put(t[2], r.from);
      put(t[3], r.to);
      put(t[4], r.sa);
      put(t[5], r.sb);
      rows_upto(NL + 16);
      for (int j = 0; j < made; j++)
        if (t[1][j] >= 8) {  // a composed line needs at least 8 aligned pairs
          const Ask& a = ask[i + t[0][j]];
          Ln& l = LN[NL];
          put(&l, vi(0));
          l.a = std::min(of[a.x], of[a.y]);
          l.b = std::max(of[a.x], of[a.y]);
          l.w = l.o = r.b + t[2][j];
          l.nw = l.no = t[3][j] - t[2][j];
          memcpy(&l.a0, &t[4][j], 4);
          memcpy(&l.b0, &t[5][j], 4);
          l.src = 1;
          l.round = ROUND;
          pairs += l.len = t[1][j];
          from_[NL++ - RING] = i + t[0][j];
        }
      // Go on collecting while the batch has room for rows, raw blocks and aligned pairs; else finish it.
      if (NL + 16 - RING <= ring_rows() && raw_at + RAW1CALL <= RAWS && pairs < 128 * ring_rows()) continue;
      done();
      pairs = 0;
    }
    done();
    few = 0;
    TI[tier = DIRECT] = P("cl.how", FAR | SWEEP | GROW);  // cl.how: the polish steps given to directly aligned rows
    // Pairs that already had a row are not aligned directly.
    for (const Old& z : anew) ask[z.by].e = -1;
    // Likely pairs (mean of at least direct_from()) that still have no line are aligned directly (aln.cpp), within the
    // stretches that their two steps name, then fitted and tested as any row.
    const int wide_ = P("cl.by", 6);  // cl.by: residues added on either side of those stretches
    const float likely = least_of(direct_from(), may2);  // least key that the cap may2 lets through
    for (int64_t i = 0; i < na; i++)
      if (const Ask& a = ask[i]; a.e >= direct_from()) {
        if (NL >= CAPL) {
          limit_note("rows", "likely pairs without a line were not all aligned directly: the room for rows was full");
          for (; i < na; i++)
            if (ask[i].e >= direct_from()) direct(of[ask[i].x], of[ask[i].y]);
          break;
        }
        if (a.key() < likely) {
          skipped++;
          direct(of[a.x], of[a.y]);
          continue;
        }
        int w[4], u[2];
        // For each end: its whole chain u[t] and the window w[2t], w[2t+1], from the first to the last block of its
        // step. Blocks are numbered as in the file; at() maps them to the masked chain.
        for (int s : {0, 1}) {
          const uint64_t z = R[s ? a.q : a.p].at;
          const Blk *b = (const Blk*)_bzhi_u64(z, 48), &e = b[(z >> 48 & 0xfff) - 1];
          const int h = z >> 63 == s, t = s ^ (of[a.x] > of[a.y]);
          const Chain& c = G.ch[u[t] = G.ch[C[of[s ? a.y : a.x]].u0].top];
          auto at = [&](int x) {
            return c.orig ? int(std::lower_bound(c.orig, c.orig + c.L, x) - c.orig) : std::clamp(x, 0, c.L);
          };
          w[2 * t] = at((&b->a)[h] - wide_);
          w[2 * t + 1] = at((&e.a)[h] + e.n + wide_);
        }
        AlnHit h;
        if (!aln_pair(u[0], u[1], {w[0], w[1], w[2], w[3]}, h)) continue;
        rows_upto(NL + 16);
        RAW.upto(raw_at + h.nb + UN[u[0]].segs + UN[u[1]].segs + 16);
        Ln& l = LN[NL];
        put(&l, vi(0));
        l.a = std::min(of[a.x], of[a.y]);
        l.b = std::max(of[a.x], of[a.y]);
        to_file(UN[u[0]], UN[u[1]], false, {(Blk*)h.blk, h.nb}, RAW.p + raw_at, l);
        spans(l);
        l.src = 1;
        l.round = ROUND;
        if (l.len < 8) continue;  // at least 8 aligned pairs, as for composed lines
        raw_at += l.no;
        from_[NL++ - RING] = i;
        if (NL + 16 - RING > ring_rows() || raw_at + RAW1CALL > RAWS) done();
      }
    done();
  }
  // Is another round needed: count the firm links (score of at least firm) that each node has won in this round. It is
  // if a node won crowd of them (one, if its chain is active), or an active chain has links still unswept.
  if (more) {
    std::fill(won.begin(), won.end(), 0);
    act.resize(NC);
    more = false;
    for (int64_t j = had; j < k; j++)
      if (((float*)sc)[j] >= firm) won[uv[j].u]++, won[uv[j].v]++;
    for (int u = 0; u < N; u++)
      more |= act[of[u]] > 1 && swept[u] < hi[u] - lo[u] || won[u] >= (act[of[u]] ? 1 : crowd);
  }
  // Frees the encoder planes and the batch buffers, so that their memory serves the short lines.
  auto spent = [&] {
    encode_done();
    if (ring) RAW.drop(), g_fn.done(ring);
  };
  if (!more) spent();
  SHORT.wider(SHORT.n + na + 64, SHORT.n, more ? SHORT.n + na + hold / 4 + spill + 2 * NC + 64 : 0);
  // Asks of printable pairs for which no line passed (e still >= 0) wait for a short line, marked VAIN in q.
  for (int64_t i = 0; i < na; i++)
    if (const Ask& a = ask[i]; written(of[a.x], of[a.y])) {
      ASKED -= ASKED > 0;
      if (a.e >= 0) SHORT[SHORT.n] = a, SHORT[SHORT.n++].q |= VAIN;
    }
  // Prepare the next round: add the new links to the lists of their nodes, rebuild the families, choose the chains that
  // look again and index their lines and waiting pairs.
  if (more) {
    std::vector<uint32_t> add(N), up(N + 1);
    // score of link j in quantised steps
    auto steps = [&](int64_t j) { return std::clamp<int>(lrintf((((float*)sc)[j] - zero) * STEP), 0, QS - 1); };
    const uint32_t idle = (1u << 31 - YB) - 1;  // sort key of a chain that does not look
    if (!turn++) std::fill(old.begin(), old.end(), Old{-1});
    for (int64_t j = had; j < k; j++)
      if (steps(j) > cut) add[uv[j].u]++, add[uv[j].v]++;
    // up[u]: by how many places the list of node u must move. A list that overflows gets a quarter to spare, rounded up
    // to a multiple of eight.
    for (int u = 0; u < N; u++) {
      const uint32_t x = hi[u] - lo[u] + add[u], has = lo[u + 1] - lo[u];
      up[u + 1] = up[u] + (x > has ? (x + x / 4 + 7 & ~7) - has : 0);
    }
    const int64_t need = (int64_t)lo[N] + up[N];
    const bool full = need + 16 >> KB_;
    // The lists stay contiguous: from the last one down they move up, and every stored index into them (K[u].at,
    // Short::p and q) moves by the same amount.
    if (!full) {
      L.wider(need + 16, lo[N] + 16, 1 << KB_);
      R.wider(need + 1, lo[N], 1 << KB_);
      lo[N] = need;
      std::fill_n(&L[need], 16, Two{});
      for (int u = N; u-- && up[u + 1];) {
        const uint32_t len = hi[u] - lo[u], to = lo[u] + up[u];
        memmove(&L[to], &L[lo[u]], sizeof(Two) * len);
        memmove(&R[to], &R[lo[u]], sizeof(Step) * len);
        memset(&L[to + len], 0, sizeof(Two) * (lo[u + 1] - to - len));
        lo[u] = to;
        hi[u] = to + len;
        wide = std::max(wide, lo[u + 1] - to);
        put(K[u].at, _mm512_add_epi32(vi(K[u].at), vi(up[u])));
      }
      for (int64_t i = 0, n = up[N] ? SHORT.n : 0; i < n; i++) {
        Short &s = SHORT[i], &z = SHORT[std::min(i + AHEAD, n - 1)];
        __builtin_prefetch(&L[z.p + up[z.x]]);
        s.p += up[s.x];
        s.q += up[L[s.p].x >> 8];
      }
      for (int64_t j = had; j < k; j++) {
        if (j % 8 == 0)
          for (int64_t i = j + AHEAD, e = std::min(k, i + 8); i < e; i++) {
            line_ahead(LN + row[i]);
            for (const uint32_t t : {hi[uv[i].u], hi[uv[i].v]})
              __builtin_prefetch(&L[t], 1), __builtin_prefetch(&R[t], 1);
          }
        if (const int x = steps(j); x > cut) enter(LN[row[j]], uv[j].u, uv[j].v, x);
      }
      for (int u = 0; u < N; u++)
        if (add[u] || act[of[u]] > 1) family(u, u + turn * N);
    }
    std::vector<uint8_t> now(NC);
    std::fill(key.begin(), key.end(), 0);
    std::fill(nat.begin(), nat.end(), 0);
    // now[c]: rounds for which chain c stays active. Renewed where an active chain won a firm link or a family member
    // won crowd of them; else counted down while links remain unswept.
    for (int u = 0; u < N; u++) {
      const int c = of[u];
      key[c] += hi[u] - lo[u];
      if (c < nx && (!tight || QUERY[c]))
        now[c] = act[c] && won[u] || _mm512_mask_cmpge_epu32_mask(
                                         first(fam[u]), pick(won.data(), _mm512_srli_epi32(vi(&F[u]), 8)), vi(crowd))
                     ? (query(c) ? draws : 1)
                     : std::max<int>(now[c], act[c] > 1 && swept[u] < hi[u] - lo[u] ? act[c] - 1 : 0);
    }
    act.swap(now);
    // Stop if the lists could not grow or the rounds (cl.turns) are spent; note the chains that would have looked
    // again.
    if (full || turn > turns) {
      Lost undone("step");
      int c = 0;
      for (int x = 0; x < nx; x++)
        if (act[x]) undone.one(x), c++;
      limit_note(
          "rows",
          "% chains in crowds did not look through their families again: the rounds (cl.turns) or the numbers were spent",
          c);
      spent();
    } else {
      // Sort key of a chain: number of links << YB | chain; queries first, inactive chains last. nodes / nat: the nodes
      // of the active chains, grouped by chain.
      for (int c = 0; c < NC; c++) key[c] = (!act[c] ? idle : query(c) ? 0 : std::min(key[c], idle - 1)) << YB | c;
      for (int u = 0; u < N; u++) rank[u] = key[of[u]], nat[of[u] + 2] += act[of[u]] > 0;
      for (int c = 0; c < NC; c++) nat[c + 2] += nat[c + 1];
      for (int u = 0; u < N; u++)
        if (act[of[u]]) nodes[nat[of[u] + 1]++] = u;
      nodes[nat[NC]] = 0;
      jobs.resize(wide + 128);
      job = jobs.data();
      // Index of pairs that already have a line (links, weak and faint rows), listed under the chain with the lesser
      // key, and of the waiting pairs of active chains.
      int64_t e = 0, to = 0;
      for (auto& x : end) x.start(k + g.nweak + faint.size() + 16, true);
      // Appends up to sixteen pairs of keys whose lesser key belongs to an active chain: that chain to end[0], the
      // other to end[1].
      auto line = [&](__mmask16 in, VI a, VI b) {
        const VI x = lesser(a, b);
        in = _mm512_mask_cmplt_epi32_mask(in, x, vi(idle << YB));
        for (auto& y : end) y.upto(e + 16);
        squeeze(&end[0][e], in, _mm512_and_si512(x, chain));
        squeeze(&end[1][e], in, _mm512_and_si512(greater(a, b), chain));
        e += __builtin_popcount(in);
      };
      for (int64_t j = 0; j < k; j += 16) {
        const __mmask16 in = first(std::min<int64_t>(k - j, 16));
        const VI a = vi(uv + j), b = vi(uv + j + 8);
        line(in, pick(rank.data(), _mm512_maskz_permutex2var_epi32(in, a, even, b)),
             pick(rank.data(), _mm512_maskz_permutex2var_epi32(in, a, odd, b)));
      }
      for (int64_t j = 0; j < g.nweak; j += 16) {
        const __mmask16 in = first(std::min<int64_t>(g.nweak - j, 16));
        auto of = [&](int d) { return pick(key.data(), _mm512_maskz_loadu_epi32(in, &g.weak[d][j])); };
        line(in, of(0), of(1));
      }
      for (auto [a, b] : faint) line(1, vi(key[a]), vi(key[b]));
      // Counting sort of the pairs by end[0] into has, with offsets in hat.
      std::fill(hat.begin(), hat.end(), 0);
      has.start(e + 1);
      has.upto(e + 1);
      for (int64_t j = 0; j < e; j++) hat[2 * end[0][j] + 2]++;
      for (int c = 0; c < 2 * NC; c++) hat[c + 2] += hat[c + 1];
      for (int64_t j = 0; j < e; j++) has[hat[2 * end[0][j] + 1]++] = end[1][j];
      for (auto& x : end) x.drop();
      // Waiting pairs of active chains move from SHORT to wait, grouped by the chain with the lesser key (offsets wat).
      auto by = [&](const Short& s) { return std::min(rank[s.x], rank[s.y]) & (1 << YB) - 1; };
      wat.assign(NC + 2, 0);
      for (int64_t i = 0; i < SHORT.n; i++) {
        const int x = by(SHORT[i]);
        wat[x + 2] += act[x] > 0;
      }
      for (int c = 0; c < NC; c++) wat[c + 2] += wat[c + 1];
      wait.start(wat[NC + 1] + 1, true);
      wait.upto(wat[NC + 1] + 1);
      for (int64_t i = 0; i < SHORT.n; i++)
        if (const int x = by(SHORT[i]); act[x]) wait[wat[x + 1]++] = SHORT[i];
        else SHORT[to++] = SHORT[i];
      SHORT.n = to;
      na = floor = 0;
      anew.clear();
      val.start(spill + NC + 64, true);
      room = std::max<int64_t>(0, CAPL - NL);
      goto round;
    }
  }
  for (int d : {0, 1}) g.weak[d].drop();
  // waiting pairs without a positive mean go
  if (turn) SHORT.n = std::remove_if(SHORT.p, SHORT.p + SHORT.n, [](const Short& s) { return !(s.e > 0); }) - SHORT.p;
  // Only the steps that the waiting pairs name are kept. Long lists: each used step once, compacted in place; a bitmap
  // (on) with prefix counts (at) gives the new index. The VAIN mark in q is dropped.
  if (places) {
    L.drop();
    std::vector<uint64_t> on(lo[N] / 64 + 1);
    std::vector<uint32_t> at(on.size());
    uint32_t to = 0;
    for (int64_t i = 0; i < SHORT.n; i++)
      for (const uint32_t x : {SHORT[i].p + 0u, SHORT[i].q & VAIN - 1}) on[x >> 6] |= 1ull << (x & 63);
    for (size_t w = 0; w < on.size(); w++) {
      at[w] = to;
      for (uint64_t z = on[w]; z; z &= z - 1) R[to++] = R[64 * w + __builtin_ctzll(z)];
    }
    // new index of step x
    auto now = [&](uint32_t x) { return at[x >> 6] + __builtin_popcountll(_bzhi_u64(on[x >> 6], x & 63)); };
    for (int64_t i = 0; i < SHORT.n; i++) {
      Short& s = SHORT[i];
      s.p = now(s.p);
      s.q = now(s.q & VAIN - 1);
    }
    R.cut((lo[N] = to) + 1);
    // Otherwise, if that is smaller, the two steps of every waiting pair are copied side by side into a new array.
  } else if (turn && 2 * SHORT.n < lo[N]) {
    Lazy<Step> t(2 * SHORT.n + 1);
    t.upto(lo[N] = 2 * SHORT.n);
    for (int64_t i = 0; i < SHORT.n; i++) {
      Short& s = SHORT[i];
      t[2 * i] = R[s.p];
      t[2 * i + 1] = R[s.q & VAIN - 1];
      s.p = 2 * i;
      s.q = 2 * i + 1;
    }
    std::swap((Grow&)t, (Grow&)R);
    std::swap(t.p, R.p);
  }
  chains();
  if (plain)
    limit_note("work", "% lines through families were not polished: the likeliest filled the cap (cl.cap1)", plain);
  if (skipped)
    limit_note("work",
               "% likely pairs without a line were not aligned directly: the likeliest filled the cap (cl.cap2)",
               skipped);
  // The graph takes over the arrays of links, now k long.
  g.row = row;
  g.q = sc;
  g.uv = uv;
  g.m = k;
}
}

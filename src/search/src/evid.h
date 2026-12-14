// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// evid.h: part of lean.cpp; the evidence that third chains give for a row, as one number, the size of the families of
// its two ends, and how high chance rows of these ends score. That neighbours of neighbours speak for a pair: Holm,
// Kaariainen, Rosenstrom & Schenkel, Bioinformatics 24, 2780 (2008), section 2.3.
// A node is a stretch of a chain that rows align. Its family is the node itself and its best sure partners, weighted by
// how sure they are. The evidence of a row u - v is the mean over the two families, sum_i sum_j w(u,i) e(i,j) w(v,j) /
// (sum_i w(u,i) sum_j w(v,j)), where e(i,j) is the score of the best row i - j above `low`, at most `top`; `top` for i
// = j; 0 without a row.

#pragma once
#include "lean.h"
#include "kin.h"

namespace {
namespace evid {
// Settings of the graph. low, top: e counts the score from `low` on, up to `top`. A partner weighs 0 at score `from`
// and 1 from `full` on. join: share of the shorter stretch that an end must have in common with a node to belong to it.
// lone: a node whose family weighs no more than this counts as lone.
struct Par {
  float low, top, from, full, join, lone;
};

enum { STEP = 16, QS = 256 };  // quantised score: STEP steps a unit, values below QS (one byte)

// The family list of a node, one vector: the node itself, then its best partners, best first. An entry is node << 8 |
// quantised score over `low`; 0 marks an unused entry.
struct alignas(64) List {
  uint32_t x[16];
};

// Per node. lsize: ln of the summed weights of its list; noise: e of its third best row to a lone partner, a measure of
// how high chance rows of this node reach.
struct Side {
  float lsize, noise;
};

// The nodes of the two ends of a row (-1: the end has no node).
struct Link {
  int32_t u, v;
};

enum { INSERT = 40 };  // residues; a gap of this length or more may be an insert
// The longest gap of a line of n blocks w in chain A (dword 0) and in chain B (dword 1), as from | to << 16, or 0 if it
// is shorter than INSERT. While searching, a dword holds the gap length in its high word over the start of the block
// behind the gap. Whole vectors are loaded, so memory behind the last block is read.
#if SS_NARROW
// Form on 256 bits: sixteen bytes hold two gaps of either chain, a call of four() covers four gaps.
inline __m128i gaps(const Blk* w, int n) {
  using v8::Y;

  enum { Z = -128 };  // shuffle index that yields a zero byte

  auto twice = [](__m128i x) { return _mm256_set_m128i(x, x); };
  const Y to = twice(_mm_setr_epi8(6, 7, 6, 7, 8, 9, 8, 9, 12, 13, 12, 13, 14, 15, 14, 15)),
          at = twice(_mm_setr_epi8(Z, Z, 0, 1, Z, Z, 2, 3, Z, Z, 6, 7, Z, Z, 8, 9)),
          len = twice(_mm_setr_epi8(Z, Z, 4, 5, Z, Z, 4, 5, Z, Z, 10, 11, Z, Z, 10, 11));
  auto four = [&](int k) {
    const Y x = v8::halves(w + k, w + k + 2);
    return _mm256_sub_epi16(_mm256_sub_epi16(_mm256_shuffle_epi8(x, to), _mm256_shuffle_epi8(x, at)),
                            _mm256_shuffle_epi8(x, len));
  };
  // Windows are clamped to the last full one, so they overlap instead of passing the last gap; shorter lines are
  // masked.
  const int last = std::max(n - 5, 0);
  Y y = v8::most(v8::most(four(0), four(std::min(4, last))), v8::most(four(std::min(8, last)), four(last)));
  for (int k = 12; __builtin_expect(k < last, 0); k += 4) y = v8::most(y, four(k));
  y = v8::both(y, v8::upto(2 * n - 2));
  __m128i g = _mm_max_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1));
  g = _mm_max_epi32(g, _mm_shuffle_epi32(g, 0x4e));
  // Turn length << 16 | to into from | to << 16, and clear gaps under INSERT.
  const __m128i s = _mm_slli_epi32(g, 16);
  return _mm_and_si128(_mm_cmpgt_epi32(g, _mm_set1_epi32((INSERT << 16) - 1)),
                       _mm_or_si128(s, _mm_srli_epi32(_mm_sub_epi16(s, g), 16)));
}
#else
// Form on 512 bits: a call of eight() covers eight gaps of either chain.
inline __m128i gaps(const Blk* w, int n) {
  // Word permutations: len spreads the length of each block over its three words; at interleaves the start of the next
  // block (even words) with the gap length (odd words), for A and B in turn.
  struct Tab {
    alignas(64) uint16_t len[32], at[32];

    constexpr Tab() : len(), at() {
      for (int j = 0; j < 32; j++) len[j] = j / 3 * 3 + 2, at[j] = j / 4 * 3 + j / 2 % 2 + j % 2 * 32;
    }
  };

  static constexpr Tab T;
  auto eight = [&](int k) {
    const VI x = vi(w + k), y = vi(w + k + 1);
    return _mm512_permutex2var_epi16(y, vi(T.at),
                                     _mm512_sub_epi16(y, _mm512_add_epi16(x, _mm512_permutexvar_epi16(vi(T.len), x))));
  };
  // Windows are clamped to the last full one, so they overlap instead of passing the last gap; shorter lines are
  // masked.
  const int last = std::max(n - 9, 0);
  VI g = greater(greater(eight(0), eight(std::min(8, last))), eight(last));
  for (int k = 16; __builtin_expect(k < last, 0); k += 8) g = greater(g, eight(k));
  g = _mm512_maskz_mov_epi32(first(2 * std::min(n - 1, 8)), g);
  g = greater(g, _mm512_shuffle_i32x4(g, g, 0x4e));
  g = greater(g, _mm512_shuffle_i32x4(g, g, 0xb1));
  g = greater(g, _mm512_shuffle_epi32(g, _MM_PERM_BADC));
  // Turn length << 16 | to into from | to << 16, and clear gaps under INSERT.
  const VI r = _mm512_rol_epi32(g, 16);
  return _mm512_castsi512_si128(
      _mm512_maskz_mov_epi32(_mm512_cmpge_epi32_mask(g, vi(INSERT << 16)), _mm512_mask_sub_epi16(r, LO, g, r)));
}
#endif

// The graph of nodes and rows. nodes() and knit() build it from the rows LN; run() then fills the family lists L, the
// evidence e of every row and the figures D of every node. All arrays live as long as the Graph.
struct Graph {
  int32_t N;  // number of nodes
  int64_t m;  // number of rows in the graph
  int32_t *row, *q;  // by row: index in LN; quantised score (RAW: the float's bits)
  Link* uv;  // by row: the nodes of its two ends
  float* e;  // by row: its evidence
  Side* D;  // by node
  Par p;
  List* L;  // by node: its family list
  std::deque<Lazy<char>> all;  // the buffers that take() has handed out
  std::vector<int32_t> of;  // the chain of each node
  Lazy<int32_t> weak[3];  // RAW: rows without nodes: chain a, chain b, row
  int64_t nweak = 0;
  float deaf = 0;  // RAW: rows under `low` from this score on join nodes they fit
  Lazy<kin::Sure> sure;  // the rows over `keep` steps, with stretches and gaps
  int64_t ns = 0;
  int keep = QS;  // QS: no such row is recorded
  Lazy<int32_t> spans;  // the stretches of rows that are not in LN
  size_t knitted;  // so many buffers of `all` hold the rows and their nodes

  // An array of n T, not zeroed, with 128 spare bytes behind it for vector access; it stays until the Graph goes.
  template <class T> T* take(size_t n) {
    Lazy<char>& x = all.emplace_back(n = n * sizeof(T) + 128);
    x.upto(n);
    return (T*)x.p;
  }

  template <class T> T* zeros(size_t n) { return (T*)memset(take<T>(n), 0, n * sizeof(T)); }

  // Collects the rows of LN that score `low` or more, lists their two ends (chain, stretch, longest gap) and calls
  // knit() to give every end a node. RAW: q keeps the raw scores; rows under `low` make no node: from `deaf` on they
  // join the nodes that they fit, the others are listed in `weak`.
  template <bool RAW = false> void nodes() {
    Lazy<int32_t> end[4];
    // Arrays over ends, two a row: chain << 8 | steps, stretch, gap, and (for knit) the original place of an end.
    for (auto& x : end) x.start(2 * (NL + 16), &x == end + 3);
    int32_t *c = end[0].p, *sp = end[1].p, *gp = end[2].p;
    // Queue of lines that may hold an insert: pointer to the blocks (low and high half), their number, place of the
    // row.
    uint32_t* hole[4];
    int64_t nh = 0;

    enum { AHEAD = 40, SOME = 4096 };  // prefetch distance in lines; lines queued at a time

    for (auto& x : hole) x = take<uint32_t>(SOME + AHEAD + 16);
    row = take<int32_t>(NL);
    q = take<int32_t>(NL);
    m = N = 0;
    if (RAW)
      for (auto& x : weak) x.start(NL + 16, true);
    // Works the queue off: stores the longest gaps of each queued line in gp, fetching the blocks AHEAD lines ahead.
    auto holes = [&] {
      for (auto& x : hole) memset(x + nh, 0, 4 * AHEAD);
      auto line = [&](int64_t k) { return (const Blk*)(hole[0][k] | (uint64_t)(uint16_t)hole[1][k] << 32); };
      for (int64_t k = 0; k < nh; k++) {
        const Blk* w = line(k + AHEAD);
        line_ahead(w);
        line_ahead(w + 10);
        line_ahead(w + hole[2][k + AHEAD] + 2);
        _mm_storeu_si64(gp + 2 * hole[3][k], gaps(line(k), hole[2][k]));
      }
      nh = 0;
    };
    // Writes the lanes of a and b that `on` selects side by side (a0 b0 a1 b1 and so on); always stores 32 dwords.
    auto both = [](int32_t* to, __mmask16 on, VI a, VI b) {
      const VI lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
      a = _mm512_maskz_compress_epi32(on, a);
      b = _mm512_maskz_compress_epi32(on, b);
      put(to, _mm512_permutex2var_epi32(a, lo, b));
      put(to + 16, _mm512_permutex2var_epi32(a, add(lo, vi(8)), b));
    };
    // Sixteen rows at a time, from the transposed heads of the rows.
    for (int64_t i = 0; i < NL; i += 16) {
      const int k = std::min<int64_t>(NL - i, 16);
      VI h[16];
      heads(LN + i, k, h);
      // x: quantised score, 1 + STEP * (s - low) cut to 0 .. QS - 1; it is 0 for rows under `low`.
      const VI x = _mm512_cvttps_epi32(
                   lesser(greater((as_f(h[HEAD_AT(s)]) - vf(p.low)) * vf(STEP) + vf(1), vf(0)), vf(QS - 1))),
               a = h[HEAD_AT(a0)], b = h[HEAD_AT(b0)];
      __mmask16 on = _mm512_mask_test_epi32_mask(first(k), x, x);
      for (int d = 0; d < 3; d++) end[d].upto(2 * m + 48);
      if (RAW) {
        __mmask16 z = _mm512_mask_test_epi32_mask(first(k) & ~on, h[HEAD_AT(no)], vi(~0u << 16));
        on |= from_on(z, as_f(h[HEAD_AT(s)]), deaf);
        z &= ~on;
        for (int d : {0, 1, 2})
          weak[d].upto(nweak + 16),
              squeeze(&weak[d][nweak], z, d > 1 ? add(vi(i), LANE) : h[d ? HEAD_AT(b) : HEAD_AT(a)]);
        nweak += __builtin_popcount(z);
      }
      squeeze(row + m, on, add(vi(i), LANE));
      squeeze(q + m, on, RAW ? h[HEAD_AT(s)] : x);
      both(c + 2 * m, on, add(_mm512_slli_epi32(h[HEAD_AT(a)], 8), x), add(_mm512_slli_epi32(h[HEAD_AT(b)], 8), x));
      both(sp + 2 * m, on, a, b);
      put(gp + 2 * m, vi(0));
      put(gp + 2 * m + 16, vi(0));
      // Only a line whose longer stretch exceeds its aligned length by INSERT or more can hold such a gap: queue it.
      const __mmask16 z =
          _mm512_mask_cmpge_epi32_mask(on, sub(greater(span(a), span(b)), vhigh(h[HEAD_AT(len)])), vi(INSERT));
      for (int d = 0; d < 2; d++) squeeze(hole[d] + nh, z, h[HEAD_AT(w) + d]);
      squeeze(hole[2] + nh, z, vlow(h[HEAD_AT(nw)]));
      squeeze(hole[3] + nh, z, _mm512_maskz_expand_epi32(on, add(vi(m), LANE)));
      nh += __builtin_popcount(z);
      m += __builtin_popcount(on);
      if (nh > SOME - 16) holes();
    }
    holes();
    knit(end, NC);
    if (!RAW) return;
    // RAW: rows of which an end found no node leave the graph for `weak`; the row numbers in `sure` follow the move.
    int64_t to = 0;
    for (int64_t k = 0, j = 0; k < m; k++) {
      if (j < ns && sure[j].k == k) sure[j++].k = to;
      if (row[to] = row[k], q[to] = q[k], uv[to] = uv[k]; (uv[to].u | uv[to].v) >= 0) {
        to++;
        continue;
      }
      for (auto& x : weak) x.upto(nweak + 1);
      weak[0][nweak] = LN[row[to]].a;
      weak[1][nweak] = LN[row[to]].b;
      weak[2][nweak++] = row[to];
    }
    m = to;
  }

  // Gives the 2 m ends their nodes (uv), in rounds. In each round the best end left on every chain makes a new node,
  // and every end left joins that node if it shares enough with its stretch (gaps taken out); the others go to the next
  // round. So an end joins the oldest node of its chain that it fits. An end with zero steps makes no node and may get
  // -1.
  void knit(Lazy<int32_t>* end, int NC) {
    int32_t *c = end[0].p, *sp = end[1].p, *gp = end[2].p, *at = end[3].p;
    uv = take<Link>(m + 8);
    end[0].upto(2 * m + 16);

    // The newest node of each chain: stretch, gap, number, and the end that made it (-1 throughout: none yet).
    struct Node {
      int32_t sp, gp, id, maker;
    }* nd = (Node*)memset(take<Node>(NC), -1, sizeof(Node) * NC);

    uint8_t* best = zeros<uint8_t>(NC);  // by chain: most steps among the ends left; place[]: where that end is
    int32_t* place = take<int32_t>(NC);
    if (keep < QS) sure.start(m + 8, true), sure.upto(8);
    // n: ends left. In the first round an end stands at its own place; later at[] says where it came from.
    for (int64_t n = 2 * m, later = 0; n; later = 1) {
      const int had = N;
      for (int64_t j = 0; j < n; j++)
        if (const uint32_t x = c[j]; __builtin_expect((uint8_t)x > best[x >> 8], 0))
          best[x >> 8] = x, place[x >> 8] = j;
      for (int i0 = 0; i0 < NC; i0 += 64) {
        const VI x = vi(best + i0);
        put(best + i0, vi(0));
        for (uint64_t on = _mm512_test_epi8_mask(x, x) & _bzhi_u64(~0ull, std::min(NC - i0, 64)); on; on &= on - 1) {
          const int i = i0 + __builtin_ctzll(on), j = place[i];
          nd[i] = {sp[j], gp[j], N++, later ? at[j] : j};
          of.push_back(i);
        }
      }
      int64_t k = 0;
      put(c + n, vi(0));
      for (int64_t j = 0; j < n; j += 16) {
        const __mmask16 in = first(std::min<int64_t>(n - j, 16));
        const VI ch = vi(c + j), x = vi(sp + j), y = vi(gp + j), me = later ? vi(at + j) : add(vi(j), LANE);
        VI d[4];
        four<8>(nd, c + j, d);
        // First round only: rows over `keep` steps (tested on the first end of each row) are recorded in `sure`.
        if (uint32_t z =
                later ? 0 : _mm512_mask_cmpgt_epi32_mask(in & 0x5555, _mm512_and_si512(ch, vi(QS - 1)), vi(keep)))
          for (sure.upto(ns + 9); z; z &= z - 1) {
            const int64_t i = j + __builtin_ctz(z);
            sure[ns++] = {(int32_t)(i / 2), {sp[i], sp[i + 1]}, {gp[i], gp[i + 1]}};
          }
        // o: residues shared by the two stretches, each without its gap; least: the shorter of the two, without gaps.
        // The share p.join is applied as a fixed-point factor of 16 bits.
        const VI o = sub(add(shared(x, d[0]), shared(y, d[1])), add(shared(y, d[0]), shared(x, d[1]))),
                 least = lesser(sub(span(x), span(y)), sub(span(d[0]), span(d[1])));
        const __mmask16 fits =
                            _mm512_mask_cmpgt_epi32_mask(in, o, _mm512_mulhi_epu16(least, vi((int)(p.join * 65535)))) |
                            _mm512_mask_cmpeq_epi32_mask(in, me, d[3]),
                        // none: this chain got no new node
                        none = _mm512_mask_cmplt_epi32_mask(in, d[2], vi(had)), rest = in & ~(fits | none);
        if (later) _mm512_mask_i32scatter_epi32(uv, fits | none, me, _mm512_mask_mov_epi32(d[2], none, vi(-1)), 4);
        else put((int32_t*)uv + j, d[2]);
        end[3].upto(k + 16);
        squeeze(c + k, rest, ch);
        squeeze(sp + k, rest, x);
        squeeze(gp + k, rest, y);
        squeeze(at + k, rest, me);
        k += __builtin_popcount(rest);
      }
      n = k;
    }
  }

  // Records a row that came later, as number k, in `sure` if it reaches `keep` steps; does not grow `sure` itself.
  void note(int32_t k, const Ln& l) {
    if ((l.s - p.low) * STEP >= keep)
      memcpy(sure[ns].sp, &l.a0, 8), _mm_storeu_si64(sure[ns].gp, gaps(l.w, l.nw)), sure[ns++].k = k;
  }

  // Appends node v with quantised score q to the list of u, unless v is there already or the list is full. Called best
  // rows first, so the best row of two nodes is the one that counts.
  void enter(int u, int v, int q) {
    const __m512i x = _mm512_load_si512(L + u);
    const unsigned used = _mm512_test_epi32_mask(x, x),
                   has = _mm512_mask_cmpeq_epi32_mask(used, _mm512_srli_epi32(x, 8), _mm512_set1_epi32(v));
    _mm512_store_si512(L + u, _mm512_mask_set1_epi32(x, has ? 0 : used + 1, v << 8 | q));
  }

  // e of the entries of a list: steps / STEP, at most `top`.
  __m512 worth(__m512i x) const {
    return _mm512_min_ps(
        _mm512_set1_ps(p.top),
        _mm512_mul_ps(_mm512_set1_ps(1.f / STEP), _mm512_cvtepi32_ps(_mm512_and_si512(x, _mm512_set1_epi32(QS - 1)))));
  }

  // B at the sixteen nodes of a list x, by scalar loads in place of a gather.
  static VF of_list(const float* B, const uint32_t* x) {
    auto one = [&](int i) { return _mm_load_ss(B + (x[i] >> 8)); };
    auto four = [&](int i) {
      return _mm_insert_ps(_mm_insert_ps(_mm_insert_ps(one(i), one(i + 1), 0x10), one(i + 2), 0x20), one(i + 3), 0x30);
    };
    return _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set_m128(four(4), four(0))),
                              _mm256_set_m128(four(12), four(8)), 1);
  }

  // Builds the graph and computes L, D and e as the head of the file defines them.
  void run(const Par& par) {
    p = par;
    nodes();
    knitted = all.size();
    uint32_t at[QS] = {}, s = 0;
    Link* r = zeros<Link>(m + 8);
    auto own_e = [&](int x) { return std::min(x * (1.f / STEP), p.top); };
    // Counting sort of the rows by falling quantised score into r; afterwards at[x] is the end of the rows of score x.
    for (int64_t k = 0; k < m; k++) at[q[k]]++;
    for (int k = QS - 1; k >= 0; k--) {
      const uint32_t d = at[k];
      at[k] = s;
      s += d;
    }
    for (int64_t k = 0; k < m; k++) r[at[q[k]]++] = uv[k];
    L = take<List>(N);
    D = take<Side>(N);
    e = take<float>(m);
    // Every list starts with its own node at the highest score; then the rows enter both lists, best first.
    for (int u = 0; u < N; u++) _mm512_store_si512(L + u, _mm512_maskz_set1_epi32(1, u << 8 | (QS - 1)));
    for (int64_t k = 0, x = QS - 1; x > 0; x--)
      for (; k < at[x]; k++) enter(r[k].u, r[k].v, x), enter(r[k].v, r[k].u, x);
    // By node: entries of positive weight, whether it is lone, lone partners seen so far (at most 3), 1 / summed
    // weight.
    uint8_t *fam = take<uint8_t>(N), *lone = take<uint8_t>(N), *seen = zeros<uint8_t>(N);
    float* inv = take<float>(N);
    const __m512 g = _mm512_set1_ps(1 / (p.full - p.from)), e0 = _mm512_set1_ps((p.from - p.low) / (p.full - p.from)),
                 zero = _mm512_setzero_ps();
    // Weight of list entries: linear from 0 at score `from` to 1 at `full`.
    auto weight = [&](__m512i x) {
      return _mm512_max_ps(zero, _mm512_min_ps(_mm512_set1_ps(1), _mm512_fmsub_ps(worth(x), g, e0)));
    };
    for (int u = 0; u < N; u++) {
      const __m512 w = weight(_mm512_load_si512(L + u));
      const float size = _mm512_reduce_add_ps(w);
      fam[u] = __builtin_popcount(_mm512_cmp_ps_mask(w, zero, _CMP_GT_OQ));
      lone[u] = size <= p.lone;
      inv[u] = 1 / size;
      D[u] = {dm::logf(size), 0};
    }
    // A row is computed from the node with the smaller family. Where both nodes have only themselves the families add
    // nothing: such rows get the owner N and keep their own e.
    auto owner = [&](const Link& z) { return fam[z.u] + fam[z.v] == 2 ? N : fam[z.u] <= fam[z.v] ? z.u : z.v; };
    // Counts the lone partners of u; at the third, e becomes the noise of u. Other calls write to the spare slot D[N].
    auto chance = [&](int u, int v, float e) {
      const int was = seen[u], is = std::min(was + lone[v], 3);
      seen[u] = is;
      D[was + is == 2 + 3 ? u : N].noise = e;
    };
    int32_t* some = (int32_t*)e;  // borrows the memory of e, which is filled later
    int64_t c = 0;  // number of rows with a lone end
    for (int64_t k = 0; k < m; k++) some[c] = k, c += lone[r[k].u] | lone[r[k].v];
    for (int64_t i = 0, x = QS - 1; i < c; i++) {
      const uint32_t k = some[i];
      while (k >= at[x]) x--;
      chance(r[k].u, r[k].v, own_e(x));
      chance(r[k].v, r[k].u, own_e(x));
    }
    // Counting sort of the rows by owner; q now holds the owner, and e starts as the row's own e.
    uint32_t* own = zeros<uint32_t>(N + 2);
    for (int64_t k = 0; k < m; k++) e[k] = own_e(q[k]), own[(q[k] = owner(uv[k])) + 1]++;
    s = 0;
    for (int u = 1; u <= N + 1; u++) {
      const uint32_t d = own[u];
      own[u] = s;
      s += d;
    }

    // A row and the node at its other end, sorted by owner; reuses the memory of r.
    struct Job {
      int32_t k, to;
    }* job = (Job*)r;

    for (int64_t k = 0; k < m; k++) job[own[q[k] + 1]++] = {(int32_t)k, uv[k].u + uv[k].v - q[k]};
    float* B = zeros<float>(N);  // by node j: sum over the family of u of w(u,i) e(i,j) / size
    for (int u = 0; u < N; u++) {
      if (own[u] == own[u + 1]) continue;
      alignas(64) float w[16];
      const uint32_t* f = L[u].x;
      _mm512_store_ps(w, _mm512_mul_ps(weight(_mm512_load_si512(f)), _mm512_set1_ps(inv[u])));
      // Add the list of every family member of u, times its normalised weight, into B.
      for (int k = 0; k < fam[u]; k++) {
        const __m512i x = _mm512_load_si512(L + (f[k] >> 8)), to = _mm512_srli_epi32(x, 8);
        const __mmask16 on = _mm512_test_epi32_mask(x, x);
        _mm512_mask_i32scatter_ps(
            B, on, to, _mm512_fmadd_ps(_mm512_set1_ps(w[k]), worth(x), _mm512_mask_i32gather_ps(zero, on, to, B, 4)),
            4);
      }
      // The evidence of each row of u: weighted mean of B over the family of the other node.
      for (uint32_t j = own[u]; j < own[u + 1]; j++) {
        const uint32_t* x = L[job[j].to].x;
        line_ahead(L + job[j + 6].to);
        e[job[j].k] = inv[job[j].to] * _mm512_reduce_add_ps(weight(vi(x)) * of_list(B, x));
      }
      // Clear the entries of B that were touched.
      for (int k = 0; k < fam[u]; k++)
        for (const uint32_t x : L[f[k] >> 8].x) B[x >> 8] = 0;
    }
  }
};
}
}

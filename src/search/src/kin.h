// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// kin.h: the evidence that the families of its two end nodes give for a link. That neighbours of neighbours speak for a
// pair: Holm, Kaariainen, Rosenstrom & Schenkel, Bioinformatics 24, 2780 (2008), section 2.3.
// A family is a node and its best partners, weighted by a logistic curve of their score. Evidence of u - v: sum_ij
// w(u,i) e(i,j) w(v,j) / (sum_i w(u,i) sum_j w(v,j)); e = link score above `zero`, at most `top` (i = j: `top`; no
// link: 0).
// A node may span several domains: a sure link hears only partners whose stretch overlaps its own, and ends that share
// few partners with the rest form a further node. Near copies (`copy`) join no other family.
// A node and those linked to it from `close` on (a star: Aslam, Pelekhov & Rus, J Graph Algorithms Appl 8, 95 (2004))
// send at most `twins` members into a family, `ours` into that of one of them.

#pragma once
#include "simd.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace kin {
// Settings of run(). zero, top: a link counts by its score above `zero`, at most `top`; mid, wide: midpoint and width
// of the weight curve; brief: links under this score hear only the first SOME members of the smaller family.
struct Par {
  // in, same: used with `side` (see run); share: two stretches overlap from this share of the shorter one on; half:
  // share of the partners' weight that an end must overlap to stay with its node; sure: score from which a link is
  // sure; close, twins, ours: limits on close relatives (default 99: no limit).
  float zero, top, mid, wide, brief, in, same, share, half, sure, close = 99, twins = 99, ours = 99;

  // weight of a partner whose link scores s, 0 to 1
  float weight(float s) const { return 1 / (1 + dm::expf((mid - s) / wide)); }
};

// A link between the nodes u and v.
struct Link {
  int32_t u, v;
};

// A sure link: k = its index in uv; sp, gp = the stretch that it covers at each end (0: u, 1: v) and its gap, packed as
// from | to << 16; x = scratch that run() fills.
struct Sure {
  int32_t k, sp[2], gp[2];
  uint32_t x[2];
};

// Access to the stretches of any link: operator()(k) gives the two packed stretches (u, v) of link k, read at `at` +
// index * `by` bytes, where the index is row[k] if row is set, else k.
struct Spans {
  const char* at;
  const int32_t* row;
  int by;

  const uint32_t* operator()(int64_t k) const { return (const uint32_t*)(at + (row ? row[k] : k) * (int64_t)by); }
};

enum { STEP = 16, QS = 256, SOME = 8 };  // steps per score unit; score levels (a byte); members at a time

enum { FAM = 32 };  // most members of a family, the node itself included

constexpr float FAINT = .01f, SLIGHT = .025f;  // least weight of a member; least weight x e of a term

// CROWD: from this product of families made so far and sure ends of the node on, further ends are thinned. SEVEN: bit
// mask that keeps seven partners, which with the node itself fill SOME.
enum { CROWD = 512, SEVEN = 127 };

inline int64_t thinned;  // number of ends that were thinned

// A family: x[0] is the node itself, then its partners, best first, each as node << 8 | square root of the weight (0 to
// 255); unused entries are 0.
struct alignas(64) List {
  uint32_t x[FAM];
};

// Computes e[k], the evidence for each of the m links uv[k] with score s[k] among N nodes (at most one link per pair of
// nodes), and returns the number of nodes including the further ones; ends in uv that moved to a further node are
// renumbered. `sure` (ns entries) is overwritten; lists: growable array that receives the families. take(bytes) gives
// memory at a multiple of 64 with one vector more than asked.
// side: folder (0 or 1) of each node, read as a dword, for when fewer links within a folder were
// searched: such a couple weighs p.in and i = j brings p.same x top. of: stretches of all links; copy: marks near
// copies.
template <class G, class A>
int run(int64_t m, Link* uv, const float* s, int N, const Par& p, float* e, Sure* sure, int64_t ns, G& lists, A take,
        const uint8_t* side = nullptr, Spans of = {}, const uint8_t* copy = nullptr) {
  auto room = [&](auto* t, size_t n) { return (decltype(t))take(n * sizeof(*t)); };  // typed memory from take()
  auto zeros = [&](size_t n) { return (uint32_t*)memset(take(4 * n), 0, 4 * n); };  // n zeroed dwords
  // mask of the first min(n, 16) lanes
  auto first = [](int64_t n) { return (__mmask16)_bzhi_u32(~0u, std::min<int64_t>(n, 16)); };
  auto all = [](int x) { return _mm512_set1_epi32(x); };
  auto get = [](const void* p) { return _mm512_loadu_si512(p); };
  auto put = [](void* p, __m512i x) { _mm512_storeu_si512(p, x); };
  // Scores of the 16 links from k on as steps: (s - zero) * STEP, limited to 0 .. QS - 1.
  auto steps = [&](int64_t k) {
    return _mm512_cvtps_epi32(_mm512_min_ps(
        _mm512_max_ps((_mm512_maskz_loadu_ps(first(m - k), s + k) - p.zero) * (float)STEP, _mm512_setzero_ps()),
        _mm512_set1_ps(QS - 1)));
  };
  // eight links from k + h on
  auto half = [&](int64_t k, int h) { return _mm512_maskz_loadu_epi64(first(m - k) >> h, uv + k + h); };

  enum { AHEAD = 16, WIPE = 16 };  // links prefetched ahead; see the clearing of B

  const int most = std::min<int>(p.top * STEP, QS - 1);  // `top` in steps
  // from: place of each node's links in L (built by counting, two entries ahead); till: links by step.
  uint32_t *from = zeros(N + 2), till[QS] = {};
  int64_t n = 0;
  // at, head: the ends of the sure links counted by step and by node; wide: how many ends (End) the job buffer holds.
  uint32_t at[QS] = {}, *head = zeros(N + 2), sum = 0, wide = m / 2;
  // Fill the scratch of every sure link (partner << 8 | steps, for either end) and count its ends.
  for (Sure* z = sure; z < sure + ns; z++) {
    const uint32_t x = std::lrint(std::clamp((s[z->k] - p.zero) * STEP, 0.f, QS - 1.f));
    const Link l = uv[z->k];
    z->x[0] = l.v << 8 | x;
    z->x[1] = l.u << 8 | x;
    at[x] += 2;
    head[l.u + 2]++;
    head[l.v + 2]++;
  }
  for (int u = 0; u < N; u++) wide = std::max(wide, head[u + 2]), head[u + 2] += head[u + 1];

  // A link k to be evaluated against family `to`. The buffer also serves as r, E and todo below.
  struct Job {
    int32_t k, to;
  }* job = room((Job*)0, 2ll * wide + 5 * AHEAD + 1);

  // The links with at least one step, packed: r (in the job buffer) and their steps q (in e).
  uint8_t* q = (uint8_t*)e;
  Link* r = (Link*)job;
  for (int64_t k = 0; k < m; k += 16) {
    const __m512i x = steps(k);
    const unsigned on = mask_bits(_mm512_mask_test_epi32_mask(first(m - k), x, x));
    _mm_mask_storeu_epi8(q + n, first(m - k), _mm512_cvtepi32_epi8(_mm512_maskz_compress_epi32(on, x)));
    put(r + n, _mm512_maskz_compress_epi64(on, half(k, 0)));
    n += __builtin_popcount(on & 255);
    put(r + n, _mm512_maskz_compress_epi64(on >> 8, half(k, 8)));
    n += __builtin_popcount(on >> 8);
  }
  for (int64_t k = 0; k < n; k++) from[r[k].u + 2]++, from[r[k].v + 2]++, till[q[k]]++;
  // Every list is rounded up to a multiple of SOME and ends with at least one zero.
  for (int u = 0; u < N; u++) from[u + 2] = from[u + 1] + (from[u + 2] | SOME - 1) + 1;
  // Counting sort by falling steps into `best`; afterwards till[x] = number of links with x steps or more.
  for (uint32_t x = QS, c = 0; --x;) c += std::exchange(till[x], c);
  Link* best = room((Link*)0, n + AHEAD);
  memset(best + n, 0, sizeof(Link) * AHEAD);
  for (int64_t k = 0; k < n; k++) best[till[q[k]]++] = r[k];
  // L: the links of every node as partner << 8 | steps, best first, then zeros up to a multiple of SOME.
  uint32_t* L = room((uint32_t*)0, from[N + 1] + FAM);
  for (uint32_t x = QS, k = 0; --x;)
    for (; k < till[x]; k++) {
      const Link l = best[k];
      if (k % (AHEAD / 2) == 0)  // prefetch in bursts of AHEAD / 2
        for (const Link *z = best + k + AHEAD / 2, *e = z + AHEAD / 2; z < e; z++)
          __builtin_prefetch(L + from[z->u + 1], 1), __builtin_prefetch(L + from[z->v + 1], 1);
      L[from[l.u + 1]++] = l.v << 8 | x;
      L[from[l.v + 1]++] = l.u << 8 | x;
    }
  // Write the closing zeros; from[u] .. from[u + 1] now bounds the list of node u.
  for (int u = 1; u <= N; u++) {
    const uint32_t z = (from[u] | SOME - 1) + 1;
    _mm512_mask_storeu_epi32(L + from[u], first(z - from[u]), all(0));
    from[u] = z;
  }
  // clan[u]: centre of the star of close relatives of u (-1: none yet); sent, mark: members that each clan has sent
  // into the family at hand, counted from `mark` so that nothing is cleared between families.
  uint32_t *clan = (uint32_t*)memset(room((uint32_t*)0, N), -1, 4 * N), *sent = zeros(N), mark = 0;
  alignas(64) int32_t member[FAM] = {};  // places of the chosen members in the list given
  const uint32_t twins = p.twins, ours = p.ours, close = std::clamp<int>((p.close - p.zero) * STEP, 1, QS - 1);
  // Best links first: of two free nodes linked from `close` on, the one with more such links becomes a centre and takes
  // all its free partners of that kind.
  for (uint32_t k = 0; k < till[close]; k++)
    if (auto [u, v] = best[k]; !~(clan[u] & clan[v])) {
      int j = 0;
      while (std::min(L[from[u] + j] & 255, L[from[v] + j] & 255) >= close) j++;
      if ((L[from[v] + j] & 255) >= close) u = v;
      for (const uint32_t* a = L + from[clan[u] = u]; (*a & 255) >= close; a++)
        clan[*a >> 8] = ~clan[*a >> 8] ? clan[*a >> 8] : u;
    }
  for (int u = 0; u < N; u++) clan[u] = ~clan[u] ? clan[u] : u;  // the others are clans of their own
  // Chooses the members of the family of u among c partners x[0], x[by] and so on (best first, as in List) with more
  // than `over` in the low byte, within the limits twins and ours and without near copies. Stores their offsets from
  // member[1] on; returns a bit for each (bit 0, the node itself, is clear).
  auto members = [&](int u, const uint32_t* x, int by, int c, int over, const uint8_t* copy) {
    int k = 1;
    mark += twins + ours + 1;
    sent[clan[u]] = mark + 1;
    for (int j = 0; j < c * by && k<FAM&& int(x[j] & 255)> over; j += by) {
      const uint32_t y = clan[x[j] >> 8];
      uint32_t& z = sent[y];
      z = std::max(z, mark);
      const bool in = z < mark + (y == clan[u] ? ours : twins) && !(copy && copy[x[j] >> 8]);
      member[k] = j;
      k += in;
      z += in;
    }
    return (uint32_t)_bzhi_u64(~1u, k);
  };
  // Gathers the dword x[member[i]] for half h (16 lanes) of the members `in`; 0 elsewhere.
  auto of_members = [&](uint32_t in, int h, const void* x) {
    return _mm512_mask_i32gather_epi32(all(0), in >> 16 * h, get(member + 16 * h), x, 4);
  };
  alignas(64) uint8_t root[QS];  // step to 255 x square root of the weight
  int least = 0;  // highest step whose weight is under FAINT
  for (int k = 0; k < QS; k++) {
    const float w = p.weight(p.zero + (float)k / STEP);
    root[k] = lrintf((QS - 1) * sqrtf(w));
    least = w < FAINT ? k : least;
  }
  // Looks every byte of x up in the table t of 256 bytes.
  auto byte = [&](const uint8_t* t, __m512i x) {
    return _mm512_mask_blend_epi8(_mm512_movepi8_mask(x), _mm512_permutex2var_epi8(get(t), x, get(t + 64)),
                                  _mm512_permutex2var_epi8(get(t + 128), x, get(t + 192)));
  };
  // Weight from the low byte (the root) of each lane, in units of 1 / (255 x 255).
  auto weight = [&](__m512i x) {
    const __m512 r = _mm512_cvtepi32_ps(_mm512_and_si512(x, all(QS - 1)));
    return r * r;
  };

  // The sure ends of every node, best first: x = partner as in List, sp, gp = stretch and gap of this end, at = place
  // of the end in uv read as int32.
  struct End {
    uint32_t x;
    int32_t sp, gp, at;
  }* E = (End*)job + 1;

  // The nodes are handled in batches (`lot`, at most LOTS) whose sure ends fit into E. row: the ends (2 x index in sure
  // + end) sorted by batch, then by falling steps; stop: first node of each batch; to: offsets of the sort.
  enum { LOTS = 12 };

  uint32_t *row = ns <= n ? (uint32_t*)best : room((uint32_t*)0, 2 * ns + AHEAD), stop[LOTS + 1] = {},
           to[LOTS * QS] = {};
  int lots = 0;
  uint8_t* lot = room((uint8_t*)0, N);
  for (int u = 0; u < N; lot[u++] = lots)
    if (head[u + 2] - head[stop[lots] + 1] > wide) stop[++lots] = u;
  stop[++lots] = N;
  // Sort key of end i: batch of its node, then falling steps.
  auto place = [&](uint32_t i) {
    const Sure& z = sure[i / 2];
    return lot[z.x[~i & 1] >> 8] * QS + QS - 1 - (z.x[0] & 255);
  };
  if (lots > 1)
    for (uint32_t i = 0; i < 2 * ns; i++) to[place(i)]++;
  else std::reverse_copy(at, at + QS, to);
  for (int x = 0; x < lots * QS; x++) sum += std::exchange(to[x], sum);
  for (uint32_t i = 0; i < sum; i++) row[to[place(i)]++] = i;
  memset(row + sum, 0, 4 * AHEAD);
  // Families: one per node, then further ones from N on, at most one per sure end.
  lists.start(N + 2 * ns + 1, true);
  lists.upto(N);
  List* F = lists.p;
  int M = N, T = N;  // M: families so far; T: nodes so far
  uint32_t* home = row - N;  // home[i], i >= N: node of family i; lies over row
  std::vector<uint32_t> spot;  // per further node: stretch of its best end
  for (int l = 0; l < lots; l++) {
    const uint32_t base = head[stop[l] + 1];
    E -= base;
    // Lay the ends of this batch into E by node; a partner that is a near copy gets the least weight (root 1).
    for (uint32_t j = base; j < to[l * QS + QS - 1]; j++) {
      const Sure& z = sure[row[j] / 2];
      const int h = row[j] & 1;
      if (j % (AHEAD / 2) == 0)
        for (uint32_t i = j + AHEAD / 2; i < j + AHEAD; i++) __builtin_prefetch(sure + row[i] / 2);
      E[head[(z.x[!h] >> 8) + 1]++] = {z.x[h] & ~255u | (copy && copy[z.x[h] >> 8] ? 1 : root[z.x[h] & 255]), z.sp[h],
                                       z.gp[h], 2 * z.k + h};
    }
    // Split each node. One pass per node number (u itself, then further nodes) over the c ends that are left; ends that
    // overlap too little of the pass's partners wait in `rest` for the next pass. Afterwards head[u] = first further
    // node (less N) << 8 | their count (at most 255).
    for (int u = stop[l], t = T - N; u < (int)stop[l + 1]; head[u++] = t << 8 | std::min(T - N - t, 255), t = T - N)
      for (int c = head[u + 1] - head[u], node = u, rest; c > (node == u); c = rest) {
        End* a = E + head[u];
        // Ends to near copies go last and are members only if there are no others.
        const int heard = copy ? std::stable_partition(a, a + c, [&](const End& z) { return !copy[z.x >> 8]; }) - a : c;
        const uint32_t in = members(u, &a->x, 4, heard ?: c, -1, nullptr);
        const int was = M;
        uint32_t* who = (uint32_t*)e - was;  // who[i]: member bits of family i of this pass (in e)
        __m512i X[2], S[2], H[2];  // members: entry as in List, stretch, gap
        rest = 0;
        // Length of the overlap of two packed ranges per lane, 0 if none.
        auto both = [](__m512i x, __m512i y) {
          return _mm512_subs_epu16(_mm512_srli_epi32(_mm512_min_epu16(x, y), 16), _mm512_max_epu16(x, y));
        };
        // Summed weight of the members `on`.
        auto part = [&](uint32_t on) {
          return _mm512_reduce_add_ps(weight(_mm512_maskz_mov_epi32(on, X[0])) +
                                      weight(_mm512_maskz_mov_epi32(on >> 16, X[1])));
        };
        for (int h : {0, 1})
          X[h] = of_members(in, h, &a->x), S[h] = of_members(in, h, &a->sp), H[h] = of_members(in, h, &a->gp);
        X[0] = _mm512_mask_mov_epi32(X[0], 1, all(u << 8 | 255));
        float bar = p.half * part(in);  // least shared weight for an end to stay
        uint32_t mine = in;  // partners that define this node
        for (int j = 0; j < c; j++) {
          const End z = a[j];
          const __m512i x = all(z.sp), y = all(z.gp);
          // Members of half h whose stretch overlaps that of end z, gaps not counted, by more than `share` of the
          // shorter of the two.
          auto meet = [&](int h) {
            const __m512i less = _mm512_min_epi32(_mm512_sub_epi32(both(x, x), both(y, y)),
                                                  _mm512_sub_epi32(both(S[h], S[h]), both(H[h], H[h])));
            return mask_bits(_mm512_cmpgt_epi32_mask(_mm512_sub_epi32(_mm512_add_epi32(both(x, S[h]), both(y, H[h])),
                                                                      _mm512_add_epi32(both(y, S[h]), both(x, H[h]))),
                                                     _mm512_mulhi_epu16(less, all(p.share * 65535))));
          };
          uint32_t on = (meet(0) | (c > 15 ? meet(1) << 16 : 0)) & in;
          int i = was;
          if (on == in && node == u) continue;  // overlaps all: keeps the family of the node
          // A further node is defined by its best end and the partners that overlap it.
          if (!j && node != u) bar = p.half * part(mine = on), spot.push_back(z.sp);
          if (j && part(on & mine) < bar) {
            a[rest++] = z;
            continue;
          }
          // Find a family of this pass with the same members (who[M] is the sentinel). In a crowd the end is cut to its
          // seven best partners and takes any family that holds only partners overlapping it and no fewer members.
          if (const uint32_t off = ~on; (M - was) * (head[u + 1] - head[u]) < CROWD)
            for (who[M] = on; who[i] != on;) i++;
          else
            for (thinned++, who[M] = on = _pdep_u32(SEVEN, on);
                 who[i] & off || __builtin_popcount(who[i]) < __builtin_popcount(on);)
              i++;
          ((int32_t*)uv)[z.at] = i;  // the end now names its family
          if (i < M) continue;
          // None found: a new family of the node itself and the members `on`.
          lists.upto(M + 2);
          put(F[M].x + 16, all(0));
          put(F[M].x, _mm512_maskz_compress_epi32(on | 1, X[0]));
          put(F[M].x + __builtin_popcount((uint16_t)on) + 1, _mm512_maskz_compress_epi32(on >> 16, X[1]));
          home[M++] = node;
        }
        if (rest) node = T++;
      }
    E += base;
  }
  // Ends of links under `sure` on a node that has further nodes move to the first family of the further node whose best
  // stretch they overlap most, if by more than `half` of the shorter. lead: first family of each further node; todo:
  // the ends to look at.
  if (T > N) {
    int32_t *lead = room((int32_t*)0, T - N), *to = (int32_t*)uv, *todo = (int32_t*)job, c = 0;
    for (int i = M; i-- > N;)
      if (home[i] >= (uint32_t)N) lead[home[i] - N] = i;
    for (int64_t j = 0; j < 2 * m; j += 16) {
      const __m512i x = get(to + j);
      const __mmask16 on = _mm512_test_epi32_mask(
          _mm512_mask_i32gather_epi32(all(0), _mm512_mask_cmplt_epi32_mask(first(2 * m - j), x, all(N)), x, head, 4),
          all(255));
      put(todo + c,
          _mm512_maskz_compress_epi32(
              on, _mm512_add_epi32(all(j), _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))));
      c += __builtin_popcount(on);
    }
    put(todo + c, all(0));
    for (int i = 0; i < c; i++) {
      const int j = todo[i], k = j / 2;
      __builtin_prefetch(of(todo[i + AHEAD] / 2));
      if (s[k] >= p.sure) continue;
      const uint32_t a = of(k)[j & 1], h = head[to[j]];
      float best = p.half;
      auto both = [](uint32_t x, uint32_t y) { return int(std::min(x, y) >> 16) - std::max<uint16_t>(x, y); };
      for (uint32_t t = h >> 8; t < (h >> 8) + (h & 255); t++)
        if (const uint32_t b = spot[t]; both(a, b) > best * std::min(both(a, a), both(b, b)))
          best = both(a, b) / (float)std::min(both(a, a), both(b, b)), to[j] = lead[t];
    }
  }
  uint8_t* fam = room((uint8_t*)0, M);  // members of each family (plus OWN)
  float *inv = room((float*)0, M), *few = room((float*)0, M);  // 1 / weight of all members, of the first SOME

  enum { OWN = 64 };  // added to fam of the first N families: they own a link first

  float* second = room((float*)0, side ? M : 0);  // share of the family's weight in the second folder
  const int itself = side ? most * p.same : most;  // what i = j brings, in steps
  // Lanes of `in` whose node (x >> 8) lies in the second folder.
  auto there = [&](__mmask16 in, __m512i x) {
    return _mm512_test_epi32_mask(_mm512_mask_i32gather_epi32(all(0), in, _mm512_srli_epi32(x, 8), side, 1), all(1));
  };
  // Size and weights of the further families.
  for (int u = N; u < M; u++) {
    const __m512i x = get(F[u].x), y = get(F[u].x + 16);
    fam[u] =
        __builtin_popcount(mask_bits(_mm512_test_epi32_mask(x, x)) | mask_bits(_mm512_test_epi32_mask(y, y)) << 16);
    inv[u] = 1 / _mm512_reduce_add_ps(weight(x) + weight(y));
    few[u] = 1 / _mm512_mask_reduce_add_ps(first(SOME), weight(x));
    if (side)
      second[u] = inv[u] * _mm512_reduce_add_ps(_mm512_maskz_mov_ps(there(0xffff, x), weight(x)) +
                                                _mm512_maskz_mov_ps(there(0xffff, y), weight(y)));
  }
  // The family of every node itself: members from L with a weight of FAINT or more, steps replaced by roots.
  for (int u = 0; u < N; u++) {
    uint32_t *a = L + from[u], *z = L + from[u + 1];
    const uint32_t has = members(u, a, 1, z - a, least, copy);
    __m512 sum = _mm512_setzero_ps(), far = sum;
    for (int j = 0; j < FAM; j += 16) {
      __m512i x = of_members(has, j / 16, a);
      x = _mm512_mask_mov_epi32(_mm512_maskz_ternarylogic_epi32(has >> j, all(255), byte(root, x), x, 0xca), !j,
                                all(u << 8 | 255));
      _mm512_store_si512(F[u].x + j, x);
      sum += weight(x);
      if (side) far = _mm512_mask_add_ps(far, there(0xffff, x), far, weight(x));
    }
    fam[u] = 1 + OWN + __builtin_popcount(has);
    inv[u] = 1 / _mm512_reduce_add_ps(sum);
    few[u] = 1 / _mm512_mask_reduce_add_ps(first(SOME), weight(get(F + u)));
    if (side) second[u] = inv[u] * _mm512_reduce_add_ps(far);
    // From here on L holds e in steps: limited to `most`; with `side`, links within one folder times p.in, but at least
    // 1.
    for (; a < z; a += 16) {
      const __m512i x = get(a), y = _mm512_and_si512(x, all(255));
      const __mmask16 in = first(z - a);
      __m512i t = _mm512_min_epi32(y, all(most));
      if (side)
        t = _mm512_max_epi32(_mm512_mask_mulhrs_epi16(t, _pdep_u32(mask_bits(there(in, x)) ^ side[u] - 1, 0x55555555),
                                                      t, all(p.in * 32767)),
                             _mm512_min_epi32(y, all(1)));
      _mm512_mask_storeu_epi32(a, in, _mm512_add_epi32(_mm512_sub_epi32(x, y), t));
    }
  }

  // Each link is evaluated from the end with the larger family, in one of KINDS classes by the size of the other family
  // in groups of SOME (class 0 for links under `brief`). ONE: the sum of a family's weights in 16-bit fixed point, with
  // room for rounding.
  enum { KINDS = FAM / SOME, ONE = (1 << 15) - FAM };

  uint32_t *own = zeros(KINDS * M + 2), *by = (uint32_t*)e;  // own: job offsets by family and class; by: keys (in e)
  for (int64_t k = 0; k < m; k++) {
    const Link l = uv[k];
    const uint32_t a = fam[l.u], b = fam[l.v], up = -(a >= b);
    own[(by[k] = KINDS * (l.v ^ (l.u ^ l.v) & up) + (((a ^ (a ^ b) & up) - 1) / SOME % KINDS & -(s[k] >= p.brief))) +
        2]++;
  }
  for (int u = 1; u < KINDS * M; u++) own[u + 1] += own[u];
  // Sort the jobs by key; e meanwhile gets the default, the link's own score above `zero`, at most `top`.
  for (int64_t k = 0; k < m; k += 16) {
    for (int64_t j = k + AHEAD, z = std::min(j + 16, m); j < z; j++) __builtin_prefetch(job + own[by[j] + 1], 1);
    for (int64_t j = k, z = std::min(k + 16, m); j < z; j++)
      job[own[by[j] + 1]++] = {(int32_t)j, int32_t(uv[j].u + uv[j].v - by[j] / KINDS)};
    _mm512_mask_storeu_ps(e + k, first(m - k),
                          _mm512_cvtepi32_ps(_mm512_min_epi32(steps(k), all(most))) * (1.f / STEP));
  }
  memset(job + m, 0, sizeof(Job) * AHEAD);
  // B[i]: what the family of u says of node i, the sum over its members of weight x e, in fixed point.
  int16_t* B = (int16_t*)zeros(N / 2 + 16);
  int eight = 8;
  asm("" : "+r"(eight));  // the shift count 8, made opaque to the compiler
  for (int u = 0; u < M; u++) {
    const uint32_t *o = own + KINDS * u, *f = F[u].x, *end[FAM];
    const int size = fam[u] % OWN;
    int64_t terms = 0;
    if (o[0] == o[KINDS]) continue;
    // w: weights of the members, summing to ONE; bar: least step of a link whose term reaches SLIGHT (with `side`:
    // all).
    alignas(64) uint32_t w[FAM], bar[FAM];
    for (int j = 0; j < FAM; j += 16) {
      const __m512 x = weight(get(f + j)) * (inv[u] * ONE);
      put(w + j, _mm512_cvtps_epi32(x));
      put(bar + j, _mm512_cvttps_epi32(_mm512_min_ps((side ? 0 : SLIGHT * STEP * ONE) / x + 1, _mm512_set1_ps(QS))));
    }
    // Add the links of every member to B, SOME at a time, until the last of a group falls under the bar.
    for (int k = 0; k < size; k++) {
      const uint32_t i = f[k] >> 8, c = w[k], *a = L + from[i], *next = L + from[f[k + 2 & FAM - 1] >> 8];
      for (int t : {0, 16, 32, 48}) __builtin_prefetch(next + t);
      B[i] += itself * c >> 8;
      if ((uint8_t)*a >= bar[k]) do {
          for (int l = 0; l < SOME; l++) B[a[l] >> eight] += *(const uint8_t*)(a + l) * c >> 8;
          a += SOME;
        } while ((uint8_t)a[-1] >= bar[k]);
      terms += (end[k] = a) - (L + from[i]);
    }
    // Evaluates the jobs of one class: the dot product of B with the weights of the first kind + 1 groups of the other
    // family (root squared >> 2, which fits a signed word). B is read by single loads, not by a gather.
    auto ask = [&](auto kind) {
      for (uint32_t j = o[kind]; j < o[kind + 1]; j++) {
        const int to = job[j].to;
        const uint32_t *x = F[to].x, *next = F[job[j + 6].to].x;
        __m256i t = _mm256_setzero_si256();
        __builtin_prefetch(next);
        if (kind > 1) __builtin_prefetch(next + 16);
        for (int g = 0; g <= kind; g++, x += SOME) {
          auto four = [&](int i) {
            return _mm_insert_epi16(
                _mm_insert_epi16(_mm_insert_epi16(_mm_loadu_si32(B + (x[i] >> eight)), B[x[i + 1] >> eight], 2),
                                 B[x[i + 2] >> eight], 4),
                B[x[i + 3] >> eight], 6);
          };
          const __m256i y = _mm256_and_si256(_mm256_load_si256((const __m256i*)x), _mm256_set1_epi32(255));
          t = _mm256_dpwssd_epi32(t, _mm256_set_m128i(four(4), four(0)),
                                  _mm256_srli_epi16(_mm256_mullo_epi16(y, y), 2));
        }
        const __m256 y = _mm256_cvtepi32_ps(t);
        __m128 z = _mm256_castps256_ps128(y) + _mm256_extractf128_ps(y, 1);
        z += _mm_movehl_ps(z, z);
        // mean weight of the couples of the two families
        const float couples = side ? p.in + (1 - p.in) * (second[u] + second[to] - 2 * second[u] * second[to]) : 1;
        // 4, QS, STEP and ONE undo the shifts by 2 and 8, the steps and the fixed point.
        e[job[j].k] = (kind ? inv : few)[to] / couples * (4.f * QS / STEP / ONE * (z[0] + z[1]));
      }
    };
    ask(std::integral_constant<int, 0>());
    ask(std::integral_constant<int, 1>());
    ask(std::integral_constant<int, 2>());
    ask(std::integral_constant<int, 3>());
    // Clear B: as a whole where many entries were touched, else only those.
    if (WIPE * terms > N)
      for (int i = 0; i < N; i += 32) put(B + i, all(0));
    else
      for (int k = 0; k < size; k++) {
        B[f[k] >> 8] = 0;
        for (const uint32_t* a = L + from[f[k] >> 8]; a < end[k]; a++) B[*a >> eight] = 0;
      }
  }
  // Ends that name a further family get the number of its node.
  for (int64_t k = 0; k < 2 * m && M > N; k += 16) {
    const __m512i x = get((int32_t*)uv + k);
    if (const __mmask16 on = _mm512_mask_cmpge_epi32_mask(first(2 * m - k), x, all(N)))
      _mm512_mask_storeu_epi32((int32_t*)uv + k, on, _mm512_mask_i32gather_epi32(x, on, x, home, 4));
  }
  return T;
}
}

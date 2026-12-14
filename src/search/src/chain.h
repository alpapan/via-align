// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// chain.h: merges several local alignments (hits) of one pair of chains into a single alignment whose blocks rise in
// both chains.
// The best hit is kept whole. Each further hit, best first, contributes the blocks, or parts of blocks of at least four
// pairs, that fit into the gaps between the blocks taken so far in both chains. It is taken only if those pairs make up
// a sufficient share of the hit.

#pragma once
#include "common.h"

// h[0..n): the hits by falling score, n >= 1, all in the same residue numbering. A hit is taken if at least one part of
// it fits and the fitting pairs, plus its positions in A that the result already covers on a diagonal within `near` of
// its own, reach `share` of its pairs. out needs room for the blocks of all hits. *used receives the number of hits
// taken. Returns the number of blocks in out.
inline int chain_hits(const Aln* h, int n, float share, int near, Blk* out, int* used) {
  enum { MINB = 4 };  // shortest part of a block that is taken, in pairs

  static thread_local Buf bt;
  int no = h[0].nb;
  memcpy(out, h[0].blk, sizeof(Blk) * no);
  *used = 1;
  for (int k = 1; k < n; k++) {
    const Aln& x = h[k];
    // t receives the merged list: the blocks of out and the fitting parts of x, in rising order. out is untouched until
    // the hit is accepted.
    Blk* t = bt.get<Blk>(2 * (no + x.nb) + 2);
    int nt = 0, all = 0, fit = 0, p = 0;  // all: pairs of x; fit: those that fit; p: next block of out
    for (int y = 0; y < x.nb; y++) {
      int a = x.blk[y].a, b = x.blk[y].b, m = x.blk[y].n;
      all += m;
      while (m >= MINB) {
        while (p < no && out[p].a + out[p].n <= a) t[nt++] = out[p++];  // copy the blocks that end at or before a
        // The free gap lies between the end of block p - 1 and the start of block p, in both chains. [lo, hi) is the
        // part of the current block, as offsets from (a, b), that lies inside it.
        const int a0 = p ? out[p - 1].a + out[p - 1].n : 0, b0 = p ? out[p - 1].b + out[p - 1].n : 0;
        const int a1 = p < no ? out[p].a : MAXL, b1 = p < no ? out[p].b : MAXL;
        const int lo = std::max({0, a0 - a, b0 - b}), hi = std::min({m, a1 - a, b1 - b});
        if (hi - lo >= MINB) {
          t[nt++] = Blk{(uint16_t)(a + lo), (uint16_t)(b + lo), (uint16_t)(hi - lo)};
          fit += hi - lo;
        }
        if (p == no) break;
        // Drop the part of the block up to the end of block p in A and try the rest in the next gap.
        const int skip = out[p].a + out[p].n - a;
        a += skip;
        b += skip;
        m -= skip;
      }
    }
    int same = 0;  // positions of x in A already covered on a near diagonal
    // Merge scan over both block lists by their ends in A, summing the overlap in A of blocks on near diagonals.
    for (int y = 0, z = 0; y < x.nb && z < no;) {
      const Blk &u = x.blk[y], &w = out[z];
      const int ue = u.a + u.n, we = w.a + w.n;
      if (std::abs((u.b - u.a) - (w.b - w.a)) <= near) same += std::max(0, std::min(ue, we) - std::max<int>(u.a, w.a));
      if (ue <= we) y++;
      else z++;
    }
    if (fit + same < share * all || !fit) continue;
    // Accepted: append the remaining old blocks and make t the new result.
    while (p < no) t[nt++] = out[p++];
    memcpy(out, t, sizeof(Blk) * nt);
    no = nt;
    ++*used;
  }
  return no;
}

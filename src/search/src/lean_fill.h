// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_fill.h: part of lean.cpp; after the polish, extends lines that end early with pairs taken from third chains.
// A line between chains A and B that leaves room before or behind its blocks takes over what two sure lines, A to M and
// M to B, align between and beyond its blocks when composed through the third chain M (transitive alignment: Holm et
// al., Bioinformatics 24:2780, 2008, section 2.3).
// The extended line is polished again and replaces the old one only if enough pairs remain.
// A "sure" line is one whose score reaches the setting fl.sure; a "way" is one choice of the two sure lines through a
// third chain.

#pragma once
#include "lean_pol.h"

namespace {
// Number of aligned pairs in n blocks: the sum of Blk::n. Masked loads take ten blocks (30 words of 16 bits) a vector
// and keep every third word, the field n; words beyond the n blocks are masked off.
inline int pairs(const Blk* b, int n) {
  VI s = vi(0);
  for (int k = 0; k < n; k += 10)
    s = _mm512_add_epi16(s, _mm512_maskz_loadu_epi16(_bzhi_u32(0x24924924, 3 * std::min(n - k, 10)), b + k));
  return _mm512_reduce_add_epi32(add(vlow(s), vhigh(s)));
}

// A sure line as the fill sees it; index 0 and 1 are the sides a and b of its blocks.
struct Sure {
  int32_t c[2], row;  // the two chains; index of the row in LN
  uint16_t from[2], to[2], no, done;  // span [from, to) in each chain; number of blocks; 1: polished
  const Blk* o;  // the blocks of the line
};

// Composes two lines that share a middle chain: p aligns x with the middle, q aligns the middle with y. fp and fq say
// which side (0 = a, 1 = b) of p holds x and of q holds y. Writes the x to y blocks to t and returns their number; t
// needs room for p.no + q.no + 1 blocks, as a slot is written before it is known to count.
inline int through(const Sure& p, int fp, const Sure& q, int fq, Blk* t) {
  int n = 0;
  for (const Blk *u = p.o, *ue = u + p.no, *v = q.o, *ve = v + q.no; u < ue && v < ve;) {
    // Overlap [lo, hi) of the two current blocks on the middle chain; the block that ends first is then passed.
    const int mu = (&u->a)[!fp], mv = (&v->a)[!fq], lo = std::max(mu, mv), eu = mu + u->n, ev = mv + v->n,
              hi = std::min(eu, ev);
    t[n] = {uint16_t((&u->a)[fp] + lo - mu), uint16_t((&v->a)[fq] + lo - mv), uint16_t(hi - lo)};
    n += hi > lo;
    u += eu <= ev;
    v += ev <= eu;
  }
  return n;
}

// Merges the blocks of l with the parts of t[0 .. n) that lie between and beyond them in both chains, in rising order.
// Writes to o and returns the number of blocks; the blocks of l are kept whole.
int lay(const Sure& l, const Blk* t, int n, Blk* o) {
  for (int k = 0, m = 0, q = 0, a0 = 0, b0 = 0;; k++) {
    // The gap before block k of l: from (a0, b0) to (a1, b1); behind the last block it has no upper end (0xffff).
    const int a1 = k < l.no ? l.o[k].a : 0xffff, b1 = k < l.no ? l.o[k].b : 0xffff;
    while (q < n && t[q].a + t[q].n <= a0) q++;
    for (int j = q; j < n && t[j].a < a1; j++) {
      // Clip block j of t to the gap in both chains; an empty rest is overwritten by the next block.
      const int lo = std::max({0, a0 - t[j].a, b0 - t[j].b}), hi = std::min({(int)t[j].n, a1 - t[j].a, b1 - t[j].b});
      o[m] = {uint16_t(t[j].a + lo), uint16_t(t[j].b + lo), uint16_t(hi - lo)};
      m += hi > lo;
    }
    if (k == l.no) return m;
    o[m++] = l.o[k];
    a0 = a1 + l.o[k].n;
    b0 = b1 + l.o[k].n;
  }
}

// The fill step: note() collects the sure lines, run() then extends those that end early and polishes them again.
struct Fill {
  // For one chain: the stretch [from, to) that its sure lines span together, and how many they are.
  struct Hull {
    uint16_t from = 0xffff, to = 0;
    uint32_t n = 0;
  };

  Lazy<Sure> su;  // the sure lines noted so far
  uint32_t ns = 0, left = 0;  // number of entries in su; sure lines refused by fl.crowd
  std::vector<Hull> of;  // by chain
  const float sure = P("fl.sure", 6);  // least score of a sure line
  // few: fewest pairs that a fill must be able to add. crowd: most sure lines of the two chains together for a line to
  // be filled; a line whose chains both have more than that is not noted at all.
  const int few = P("fl.few", 16), crowd = P("fl.crowd", 50);

  // Makes room for RUN trial rows behind the NL rows of LN. su[0] is cleared so that it can be read while su is empty.
  Fill() : of(NC) {
    rows_upto(NL + RUN);
    su.start(NL + 1);
    su.upto(1);
    su[0] = {};
  }

  // Records a sure line (the caller has checked its score against `sure`) and widens the hulls of its two chains. done:
  // the row has been polished. Returns whether the line may still be filled: polished, not crowded, and with room for
  // at least `few` pairs before and behind it within the whole chains.
  bool note(int32_t row, int32_t a, int32_t b, const Blk* o, int no, bool done) {
    if ((int)std::min(of[a].n, of[b].n) > crowd) return left++, false;
    su.upto(ns + 1);
    const Blk &x = o[0], &y = o[no - 1];
    const Sure& r =
        su[ns++] = {{a, b}, row, {x.a, x.b}, {uint16_t(y.a + y.n), uint16_t(y.b + y.n)}, (uint16_t)no, done, o};
    for (int h : {0, 1}) {
      Hull& z = of[r.c[h]];
      z = {std::min(z.from, r.from[h]), std::max(z.to, r.to[h]), z.n + 1};
    }
    return done & ((int)(of[a].n + of[b].n) <= crowd) &
           (beyond(r, Hull{0, (uint16_t)D.L[a]}, Hull{0, (uint16_t)D.L[b]}) >= few);
  }

  // Room for further pairs before and behind the line r: on each side the lesser of the free stretches in its two
  // chains, within the bounds [from, to) given by a (first chain) and b (second chain).
  template <class T> static int beyond(const Sure& r, const T& a, const T& b) {
    return std::max(0, std::min(r.from[0] - a.from, r.from[1] - b.from)) +
           std::max(0, std::min(a.to - r.to[0], b.to - r.to[1]));
  }

  void run() {
    // more: share of the line's pairs that a fill must add; keep: factor on the old number of pairs that must remain
    // after the polish; most: ways tried for a line.
    const float more = P("fl.more", .2), keep = P("fl.keep", 1.15);
    const int most = P("fl.most", 3);

    // A line that asks to be filled.
    struct Ask {
      Sure* r;
      int had, need;  // pairs it has; pairs a fill must add (at first: its room)
    };

    // A sure line seen from one of its chains: it leads to chain m, id is its index in su.
    struct Step {
      int32_t m, id;
      uint16_t from, to, lo, hi;  // span [from, to) in this chain, [lo, hi) in chain m
    };

    // One way to fill the line x: two sure lines through a shared third chain.
    struct Way {
      uint32_t out, k, p, q;  // upper bound on pairs added; tie-break key; indices in su
      const Ask* x;
    };

    enum { AHEAD = 8 };  // prefetch distance, in lines or ways

    if (left) limit_note("candidates", "% sure lines of large families took no part in the fill (fl.crowd)", left);
    // The AHEAD spare entries point to su[0], so that the prefetch below may read past the end.
    std::vector<Ask> ask(ns + AHEAD, Ask{&su[0]});
    std::vector<Way> way;
    std::vector<uint32_t> at(NC + 2), by(NC, -1);  // at: start offsets of S by chain; by: step of A to a chain
    size_t n0 = 0, nq = 0;
    // First choice, without reading blocks: polished lines of uncrowded chains with room for `few` pairs within the
    // hulls of the sure lines of their chains.
    for (uint32_t i = 0; i < ns; i++) {
      Sure& r = su[i];
      const Hull &a = of[r.c[0]], &b = of[r.c[1]];
      const int x = beyond(r, a, b);
      ask[n0] = {&r, 0, x};
      n0 += r.done & ((int)(a.n + b.n) <= crowd) & (x >= few);
    }
    // Second choice: the room must also hold the share `more` of the line's pairs. The chains of the lines that stay
    // have the number of their sure lines entered in at[].
    for (size_t i = 0; i < n0; i++) {
      Sure& r = *ask[i].r;
      const Blk* o = ask[i + AHEAD].r->o;
      line_ahead(o);
      line_ahead(o + 10);  // ten blocks fill a cache line
      if (const int n = pairs(r.o, r.no), y = std::max<int>(few, more * n); ask[i].need >= y)
        ask[nq++] = {&r, n, y}, at[r.c[0] + 2] = of[r.c[0]].n, at[r.c[1] + 2] = of[r.c[1]].n;
    }
    // Prefix sums turn the counts into offsets; of[c].n now only marks the chains whose steps are wanted.
    for (int c = 0; c < NC; c++) of[c].n = at[c + 2] > 0, at[c + 2] += at[c + 1];
    std::vector<Step, Raw<Step>> S(at[NC + 1] + 1);
    // Lists the sure lines by chain; afterwards the steps of chain c are S[at[c] .. at[c + 1]).
    for (uint32_t i = 0; i < ns; i++)
      for (int h : {0, 1})
        if (const Sure& r = su[i]; of[r.c[h]].n)
          S[at[r.c[h] + 1]++] = {r.c[!h], (int32_t)i, r.from[h], r.to[h], r.from[!h], r.to[!h]};
    // For every asking line, the ways that may add most: third chains reached from both A and B. The bound `out` is the
    // lesser of the room within the spans of the two steps and the overlap of these on the third chain.
    for (size_t i = 0; i < nq; i++) {
      const Ask& x = ask[i];
      const int A = x.r->c[0], B = x.r->c[1];
      const size_t was = way.size();
      for (uint32_t k = at[A]; k < at[A + 1]; k++) by[S[k].m] = k;
      for (uint32_t k = at[B]; k < at[B + 1]; k++)
        // by[] is never reset: an entry counts only if it lies among the steps of A.
        if (const uint32_t j = by[S[k].m]; j - at[A] < at[A + 1] - at[A])
          if (const int out =
                  std::min(beyond(*x.r, S[j], S[k]), std::min(S[j].hi, S[k].hi) - std::max(S[j].lo, S[k].lo));
              out >= x.need)
            way.push_back({(uint32_t)out, k, (uint32_t)S[j].id, (uint32_t)S[k].id, &x});
      std::sort(way.begin() + was, way.end(),
                [](const Way& a, const Way& b) { return a.out != b.out ? a.out > b.out : a.k > b.k; });
      if (way.size() > was + most)
        limit_note("candidates", "% ways to fill a line were not tried (fl.most a line)", way.size() - was - most),
            way.resize(was + most);
    }
    static Buf bf;
    // Trial rows wait at LN[NL .. NL + n) and are polished RUN at a time; to[k] is the line that trial row k would
    // replace.
    int32_t u[2 * RUN + 4];
    const Ask* to[RUN];
    int n = 0;
    // Polishes the waiting trial rows; a row that keeps at least `keep` times the old number of pairs hands its blocks
    // to the row of its line and to the entry in su, so that later ways build on them.
    auto flush = [&] {
      // index list padded with the last row, as polish() reads it
      for (int k = 0; k < 2 * RUN + 4; k++) u[k] = NL + std::min(k, n - 1);
      polish(u, n, FILLED);
      while (n--)
        if (const Ln& z = LN[NL + n]; pairs(z.o, z.no) >= keep * to[n]->had) {
          Sure& r = *to[n]->r;
          Ln& l = LN[r.row];
          r.o = l.o = z.o;
          r.no = l.no = z.no;
        }
      n = 0;
    };
    const Ask* full = nullptr;  // the last line that got a trial row; its other ways are passed
    for (size_t i = 0, nw = way.size(); i < nw; i++) {
      // Prefetch: the records of the way AHEAD places on, the blocks of the way AHEAD / 2 places on.
      const Way &w = way[i], &y = way[std::min(i + AHEAD / 2, nw - 1)], &z = way[std::min(i + AHEAD, nw - 1)];
      const Ask& x = *w.x;
      const Sure &l = *x.r, &p = su[w.p], &q = su[w.q];
      line_ahead(&su[z.p]);
      line_ahead(&su[z.q]);
      line_ahead(z.x->r);
      for (const Blk* o : {su[y.p].o, su[y.q].o, y.x->r->o}) line_ahead(o), line_ahead(o + 10);
      if (&x == full) continue;
      // Compose the two sure lines, merge the result with the line, and make a trial row if enough pairs come in.
      Blk* t = bf.get<Blk>(p.no + q.no + 1);
      const int c = through(p, p.c[0] != l.c[0], q, q.c[0] != l.c[1], t);
      Blk* o = room(2 * l.no + c + 2);
      const int m = lay(l, t, c, o);
      if (pairs(o, m) < x.had + x.need) continue;
      took(m);
      Ln& e = LN[NL + n] = LN[l.row];
      to[n++] = full = &x;
      e.w = e.o = o;
      e.nw = e.no = m;
      if (n == RUN) flush();
    }
    if (n) flush();
  }
};
}

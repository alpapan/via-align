// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// over.h: gapped alignment across likely inserts. Included by aln.cpp only.
// The banded alignment of band.h is run on copies of the encoder planes from which the inserts have been removed.
// While the cells are filled, the junction where an insert was removed (the seam) costs nothing. Afterwards the price
// of a gap that steps over the insert is subtracted from the score and the blocks are mapped back to chain positions.

#pragma once

namespace band {
// The inserts [c,d) removed from one chain, sorted by position, with the mapping between positions in the chain and
// positions in the copy without them.
struct Cuts {
  int n = 0;
  Skip q[2];  // at most ROUNDS (2) inserts, see step_over()

  // Chain position x to its position in the copy; a position inside an insert maps to the seam.
  int in(int x) const {
    int y = x;
    for (int k = 0; k < n; k++) y -= std::clamp(x - q[k].c, 0, q[k].d - q[k].c);
    return y;
  }

  // Position y of the copy back to the chain. At a seam, behind = true gives the residue after the insert, false the
  // start of the insert.
  int out(int y, bool behind) const {
    for (int k = 0; k < n; k++) y += y + behind > q[k].c ? q[k].d - q[k].c : 0;
    return y;
  }

  // Inserts s in sorted order; returns false, changing nothing, if s overlaps or touches an insert already held.
  bool add(const Skip& s) {
    int k = n;
    for (int u = 0; u < n; u++)
      if (s.c <= q[u].d && q[u].c <= s.d) return false;
    for (; k && q[k - 1].c > s.c; k--) q[k] = q[k - 1];
    q[k] = s;
    n++;
    return true;
  }
};

// Returns a view of chain c restricted to positions lo .. hi, counted in the chain without the inserts of u. With no
// inserts it shares the planes of c; otherwise the planes are copied into buf (4 bytes a residue), which must stay
// untouched while the result is in use.
static ChCache without(const ChCache& c, const Cuts& u, int lo, int hi, Buf& buf) {
  lo = std::max(lo, 0);
  hi = std::max(lo, std::min(hi, u.in(c.L)));
#if SS_V3
  fits(c, c);  // makes sure that c has its side words
#endif
  ChCache o = c;
  o.top = -1;
  o.lo = lo;
  o.hi = hi;
  o.nins = 0;
  if (!u.n) return o;
  // The copy starts at a multiple of 16 residues (64 under SS_V3, where band2.h reads 64 at a time). z is offset so
  // that it is indexed by position, as the planes of c are.
  lo &= ~(15 + 48 * SS_V3);
  o.ld = 64 * ((hi - lo + 31 + 64 * SS_V3) / 16 | 1);
  char* z = buf.get<char>((NG + 1 + SS_V3) * o.ld) - 4 * lo;
  o.z = z;
  // Copy each stretch from .. to between two inserts to position `at` of the copy, 16 residues a store, plane by plane.
  for (int k = 0, at = 0; k <= u.n; k++) {
    const int from = k ? u.q[k - 1].d : 0, to = k < u.n ? u.q[k].c : c.L, end = std::min(at + to - from, hi);
    for (int x = std::max(at, lo); x < end; x += 16)
      for (int g = 0; g <= NG; g++)
        _mm512_storeu_si512(z + g * o.ld + 4 * x, _mm512_loadu_si512(c.z + g * c.ld + 4 * (x - at + from)));
    at += to - from;
  }
#if SS_V3
  o.side = (int32_t*)(z + (NG + 1) * o.ld);
  side(o, o.lo, hi, (int32_t*)o.side);
#endif
  return o;
}

// Settings of step_over(), read once by init_over().
static int g_in0, g_in1, g_left, g_far, g_fit, g_look;
static float g_sure, g_least, g_cover, g_seen;

static void init_over() {
  g_in0 = P("ov.in0", 24);  // residues outside an insert's edge where a hit may end
  g_in1 = P("ov.in1", 30);  // residues inside the edge where a hit may end
  g_sure = P("ov.sure", .4);  // Skip::p from which a hit may end anywhere inside
  g_left = P("ov.left", 16);  // least residues left in the other chain beyond the hit
  g_least = P("ov.least", 60);  // least score of a hit that ends at an insert
  g_far = P("ov.far", 150);  // rows of A searched beyond the seam
  g_fit = P("ov.fit", 30);  // seeds: limit on |diagonal shift - insert length|
  g_cover = P("ov.cover", .7);  // seeds: share of their span that the result must align
  g_look = P("ov.look", 32);  // rows of the short trial alignment beyond the seam
  g_seen = P("ov.seen", 30);  // least score of that trial alignment
}

// Tries to carry hit h across likely inserts of A or B that it spans, or at whose edge it ends, and replaces h if the
// score after the price of the seams is higher. seeds: h holds only two seeds (two blocks). N, from: passed on to
// align(). Returns true if h crosses an insert and, with seeds, aligns more than ov.cover of their span. The blocks of
// the result lie in thread-local buffers and last until the thread's next call.
static bool step_over(const ChCache& A, const ChCache& B, AlnHit& h, bool seeds, const ChCache& N, int from) {
  // ROUNDS: inserts taken one after the other; SLACK: margin round the hit, in diagonals and rows; SHIFT: shift of the
  // diagonal on which the search goes on beyond a seam; WIDE: diagonals searched on either side of it.
  enum { ROUNDS = 2, SLACK = 4, SHIFT = 8, WIDE = 20 };

  static thread_local Buf bo[3], bs[2];  // bo: blocks of hits; bs: plane copies of A and B
  const ChCache* C[2] = {&A, &B};
  Cuts cut[2];  // inserts accepted in earlier rounds, for A and B
  const int least = seeds ? g_cover * std::min(h.blk[1].a - h.blk[0].a, h.blk[1].b - h.blk[0].b) : 0;
  // Each round tries every remaining insert of both chains on top of those accepted and keeps the best-scoring one.
  for (int round = 0; round < ROUNDS; round++, seeds = false) {
    const Blk* b = h.blk;
    // s, e: start and end of h in A and B
    const int nb = h.nb, s[2] = {b->a, b->b}, e[2] = {b[nb - 1].a + b[nb - 1].n, b[nb - 1].b + b[nb - 1].n};
    AlnHit best = h;
    const Skip* took = nullptr;
    int side = 0;
    bool kept = round || seeds;  // the blocks of h are safe from further align() calls
    for (int x = 0; x < 2; x++)
      for (int u = 0; u < C[x]->nins; u++) {
        const Skip& q = C[x]->ins[u];
        // drop: how much longer h is in chain x than in the other. span: h crosses the insert; on: h ends near its
        // start and may continue behind it; back: h starts near its end and may continue before it.
        const int drop = e[x] - s[x] - e[!x] + s[!x], in = q.p >= g_sure ? q.d - q.c : g_in1;
        const bool span = spans(q, s[x], e[x], drop) && (!seeds || std::abs(drop - q.d + q.c) < g_fit),
                   near = !span && h.sw >= g_least,
                   on = near && e[x] >= q.c - g_in0 && e[x] <= q.c + in && s[x] < q.c && C[!x]->L - e[!x] >= g_left,
                   back = near && !on && s[x] <= q.d + g_in0 && s[x] >= q.d - in && e[x] > q.d && s[!x] >= g_left;
        Cuts c[2] = {cut[0], cut[1]};
        if (!(span | on | back) || !c[x].add(q)) continue;
        // Copy the caller's blocks first, as the align() calls below may overwrite them.
        if (!kept) h.blk = best.blk = b = (Blk*)memcpy(bo[0].get<Blk>(nb), b, nb * sizeof *b), kept = true;
        // Over the parts of h outside the insert, in coordinates of the copies: range of diagonals lo .. hi, first and
        // last diagonal d0, d1, first row a0 and end row a1.
        int lo = 1 << 20, hi = -lo, d0 = 0, d1 = 0, a0 = -1, a1 = 0;
        for (int k = 0; k < nb; k++) {
          const int at = x ? b[k].b : b[k].a, i = at < q.c ? 0 : std::max(0, q.d - at),
                    n = at < q.c ? std::min<int>(b[k].n, q.c - at) : b[k].n;
          if (i >= n) continue;
          const int a = c[0].in(b[k].a + i), d = c[1].in(b[k].b + i) - a;
          if (a0 < 0) a0 = a, d0 = d;
          a1 = a + n - i;
          d1 = d;
          lo = std::min(lo, d);
          hi = std::max(hi, d);
        }
        // Widen the range of diagonals by the margins, then pull both ends in by g_w, at most to the middle.
        if (!seeds) {
          lo -= SLACK;
          hi += SLACK;
          if (!span) {
            int& d = on ? d1 : d0;
            d += x == on ? SHIFT : -SHIFT;
            lo = std::min(lo, d - WIDE);
            hi = std::max(hi, d + WIDE);
          }
          const int mid = (lo + hi) >> 1;
          lo = std::min(lo + g_w, mid);
          hi = std::max(hi - g_w, mid);
        }
        const int more = seeds ? g_cut : SLACK;
        a0 -= back ? g_far : more;
        a1 += on ? g_far : more;
        // A hit that only ends at the insert: first a short alignment of g_look rows on the uncut chains just beyond
        // the insert, on one diagonal; the full attempt follows only if it scores at least g_seen.
        if (!span) {
          const int d = on ? d1 : d0, y = c[x].in(q.c) - x * d, i = c[0].out(y, on), e = c[1].out(y + d, on) - i,
                    r = i - back * g_look;
          const ChCache a = without(A, Cuts(), r, r + g_look, bs[0]),
                        t = without(B, Cuts(), r + e - STRIP, r + g_look + e + STRIP, bs[1]);
          AlnHit n;
          if (align(a, B.hi - B.lo == B.L ? B : t, a.lo, a.hi, a.lo, a.hi, e, e, N, from, n) < 1 || n.sw < g_seen)
            continue;
        }
        // Align the copies without the inserts; B itself serves where nothing is removed from it and it is whole.
        const ChCache a = without(A, c[0], a0, a1, bs[0]),
                      t = without(B, c[1], a0 + lo - STRIP, a1 + hi + STRIP, bs[1]);
        AlnHit n;
        if (align(a, !c[1].n && B.hi - B.lo == B.L ? B : t, a.lo, a.hi, a.lo, a.hi, d1 < d0 ? hi : lo,
                  d1 < d0 ? lo : hi, N, from, n) < 1)
          continue;
        Blk* o = bo[2].get<Blk>(n.nb + ROUNDS);
        // Map the blocks back to chain positions: a block that crosses a seam is split there, and each seam crossed
        // costs the insert's price plus a gap term, and counts in nj. was: end of the previous block in each chain.
        int m = 0, was[2] = {};
        for (int k = 0; k < n.nb; k++)
          for (int i = 0, run; (run = n.blk[k].n - i) > 0; i += run) {
            int at[2] = {n.blk[k].a + i, n.blk[k].b + i};
            for (int y = 0; y < 2; y++)
              for (int j = 0; j < c[y].n; j++) {
                const Skip& z = c[y].q[j];
                if (at[y] < z.c) {
                  run = std::min(run, z.c - at[y]);
                  break;
                }
                at[y] += z.d - z.c;
                if (m && was[y] <= z.c) n.sw -= z.price + (was[y] < z.c || at[y] > z.d ? ALN.ge : ALN.go), n.nj++;
              }
            o[m++] = Blk{(uint16_t)at[0], (uint16_t)at[1], (uint16_t)run};
            was[0] = at[0] + run;
            was[1] = at[1] + run;
          }
        if (n.sw > best.sw)
          best = AlnHit{n.sw, (Blk*)memcpy(bo[!round].get<Blk>(m), o, m * sizeof *o), m, n.nj}, took = &q, side = x;
      }
    h = best;
    // Stop unless this round has added a crossed insert; otherwise fix the chosen insert for the next round.
    if (h.nj <= round) break;
    cut[side].add(*took);
  }
  int n = 0;
  for (int k = 0; k < h.nb; k++) n += h.blk[k].n;
  return h.nj && n > least;
}
}

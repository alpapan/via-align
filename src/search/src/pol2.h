// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// pol2.h: the polish of a line, that is, the refinement of an alignment on the coordinates of its two chains.
// It binds the single steps into one interface: new blocks under a rigid superposition (hop.h; far.h where the room is
// wide), a sweep against near anchors (swp.h), exact steps in a band (xs.h) and beside the line (gx.h), wider steps
// (xw.h) that are judged stretch by stretch (xch.h), and moves of the block ends (edge.h, xe.h).
// Every step reads the blocks of a Line, writes new blocks at an output pointer o, points the Line at them and moves o
// on; a step that yields nothing leaves the Line as it was.

#pragma once
#include "far.h"
#include "hop.h"
#include "swp.h"
#include "xs.h"
#include "trim3.h"
#include "gx.h"
#include "xch.h"
#include "xe.h"
#include "xw.h"
#include "edge.h"

namespace pol2 {
// Bit flags that name the steps of the polish; also the template argument S of step().
enum {
  FAR = 1,  // new blocks under a rigid fit, wide room (far.h)
  STEPS = 4,  // exact steps in a band (xs.h)
  HOP = 8,  // new blocks under a rigid fit (hop.h)
  SWEEP = 32,  // sweep against near anchors (swp.h)
  GROW = 64,  // exact step beside the line (gx.h), settings y
  REGROW = 128,
  WIDE = 1024,  // wider step (xw.h), judged by xch.h
  TWO = 2048,  // gx.h step with settings j, judged by xch.h
  EDGE = 4096,  // moves of the block ends (edge.h)
  FINE = 32768  // moves of the block ends (xe.h)
};

// The settings of all steps, one member per step; read() fills them once from P().
struct Par {
  swp::Par s;
  far::Par f;
  hop::Par o;  // lines composed through a third chain
  xs::Par x;
  xw::Par w;
  trim3::Par t;
  gx::Par j, y;  // j: step TWO (judged), y: step GROW
  xch::Par h;
  xe::Par e;
  edge::Par ed;
  float law, half;  // law: constant term of worth()

  void read() {
    f.d0 = P("f.d0", 5.4);
    f.thr = P("f.thr", .14);
    f.open = P("f.open", .22);
    f.bonus = P("f.bonus", .14);
    f.core = P("f.core", 12);
    f.keep = P("f.keep", 4);
    f.sure = P("f.sure", 3);
    f.held = P("f.held", .85);
    f.rad = P("f.rad", 15);
    f.radb = P("f.radb", 15);
    f.holes = P("f.holes", 1);
    f.reach = P("f.reach", 256);
    f.reachb = P("f.reachb", 448);
    f.need = P("f.need", 96);
    f.prep();
    o.prep(P("o.near", 9), P("o.apart", 20), P("o.reach", 128));
// F(n, v): field n of the sweep's settings from the setting "s.n" with default v.
#define F(n, v) s.n = P("s." #n, v);
    F(sig, 1.43)
    F(wid, 1.08)
    F(rad, 16.5)
    F(rw, 17)
    F(radb, 21.5)
    F(rwb, 2.4)
    F(fill, .3)
    F(own, 5.1)
    F(mu, .116)
    F(lam, -.56)
    F(lm, 1)
    F(pc, 1)
    F(stay, .195)
    F(lout, .277)
    F(open, .197)
    F(lc, .1)
    F(lh, 2.1)
    F(ext, 13)
    F(eend, 22)
    F(cull, 16)
    F(sep, 9)
    F(marg, 2)
    F(slack, 7)
    F(least, 2)
    F(lag, 2)
    F(flat, .1)
#undef F
    s.prep();
    // Defaults of xs.h. X: one row per step of xs with the columns mu, thr, soft, lam, open, stay; x0: lout, fa, fb,
    // l0, ln, sig.
    const float X[xs::NS][6] = {{1.87, .377, .195, .07, .28, .1}, {2.4, .364, .11, .72, .27, .04}},
                x0[6] = {.11, .56, .67, .37, .88, .3};
    // Reads the setting "x." + s + k; k is the digit of the step for the settings that exist once per step.
    auto Q = [&](const char* s, double d, const char* k = "") {
      return (float)P((std::string("x.") + s + k).c_str(), d);
    };
    // ext, gap: reach; lim: widest shift; big: size from which anchors are thinned.
    x.ext = Q("ext", 24);
    x.gap = Q("gap", 11);
    x.lim = Q("lim", 12);
    x.big = Q("big", 150);
    x.stick = Q("stick", 3);
    x.rho = Q("rho", 1.25);
    x.lout = Q("lout", x0[0]);
    x.fa = Q("fa", x0[1]);
    x.fb = Q("fb", x0[2]);
    x.l0 = Q("l0", x0[3]);
    x.ln1 = Q("ln", x0[4]);
    for (int k = 0; k < xs::NS; k++) {
      const float* v = X[k];
      const char c[2] = {char('0' + k)};
      x.s[k] = {Q("mu", v[0], c),  Q("thr", v[1], c),  Q("soft", v[2], c),
                Q("lam", v[3], c), Q("open", v[4], c), Q("stay", v[5], c)};
    }
    x.init(Q("sig", x0[5]));
#define F(n, v) w.n = P("u." #n, v);
    // ext, gap: reach at the ends and into gaps; lim: widest shift; big: size from which anchors are thinned.
    F(ext, 24)
    F(gap, 16)
    F(lim, 24)
    F(big, 150)
    F(thr, .385)
    F(soft, .025)
    F(mu, .33)
    F(lam, -.3)
    F(most, .19)
    F(open, .06)
    F(stay, .04)
    F(out, .07)
    F(slope, .002)
#undef F
    w.init();
    h = {(float)P("h.out", .05), (float)P("h.slope", .002)};
    law = P("h.law", .6);
    half = P("h.half", .43);
#define F(n, v) e.n = P("e." #n, v);
    F(out, .45)
    F(slope, .005)
    F(soft, .01)
    F(bar, .011)
    F(mu, .5)
    F(wide, 3)
    F(fine, 4)
    F(reach, 19)
    F(rounds, 4)
#undef F
    t = {(float)P("t.odds", 9e-5), (float)P("t.holds", .74)};
    auto V = [&](const char* s, double d) { return (float)P(s, d); };
    // edge.h. most: columns at most; trim: pairs given up; keep, top: floor and largest gain of the choice; two, three:
    // lanes that ask for a second and a third tile; flip: a pair that comes to fit, in 1/128; fine: steps of a margin.
    ed = {V("d.out", .07),       V("d.gain", .13),     V("d.thr", .394),    V("d.tg", .022),     V("d.mu", .5),
          V("d.l1", .79),        V("d.fa", .26),       V("d.fb", .27),      V("d.lam", -.11),    (int)V("d.most", 480),
          (int)V("d.trim", 2),   (int)V("d.keep", 15), (int)V("d.top", 24), (int)V("d.two", 22), (int)V("d.three", 42),
          (int)V("d.flip", 115), V("d.fine", 4)};
    // gx.h, step GROW: aims at the number of pairs that fit.
    y = {V("y.lam", .05), V("y.mu", .73), V("y.thr", .365), V("y.tg", .14),   V("y.stay", .09), V("y.lout", .21),
         V("y.fa", .23),  V("y.fb", .9),  V("y.cap", .1),   (int)V("y.R", 8), (int)V("y.E", 10)};
    y.prep();
    // gx.h, step TWO: its result is judged by xch.h.
    j = {V("j.lam", -.14), V("j.mu", .2),  V("j.thr", .387), V("j.tg", .042),  V("j.stay", .018), V("j.lout", .05),
         V("j.fa", .7),    V("j.fb", .37), V("j.cap", .4),   (int)V("j.R", 7), (int)V("j.E", 3)};
    j.prep();
  }

  // Value of a line of n pairs: law plus u / (1 + u) with u = (n * per)^8, a steep curve for the chance that the line
  // covers half of the domain. per: 1 / the pairs that cover half of it (see Line::per). T is float or a vector of
  // floats.
  template <class T> T worth(float per, T n) const {
    T y = n * per;
    y *= y;
    y *= y;
    y *= y;
    return law + y / (1.f + y);
  }
};

// All that the polish reads of one chain; aligned to a cache line.
struct alignas(64) Pts {
  cpl::Pts c;  // the chain as the steps on distances read it (cpl.h)
  const fit16::Res* r;  // per-residue records for edge.h and xe.h
  const Dun* un;  // likely domains (Dun in common.h)

  struct {
    int L;  // length of the chain in residues
  } f;
};

static inline Pts pack(int L, const cpl::Pts& c, const fit16::Res* r, const Dun* un) { return {c, r, un, {L}}; }
struct Line;

// The scratch of all steps, for one thread.
struct Work {
  far::Work f;
  far::Ahead ah = {(char*)this, (char*)this, (char*)this, (char*)this, 0, 0};

  // Place of each scratch block within its page, in cache lines (see placed()). It affects speed only, not the output.
  enum { T_AT = 2, X_AT = 20, S_AT = 12, Z_AT = 47, ED_AT = 32 };

  trim3::Work* t = new (placed(T_AT, sizeof(trim3::Work))) trim3::Work();
  xs::Work* x = (xs::Work*)placed(X_AT, sizeof(xs::Work), true);
  swp::Work* s = new (placed(S_AT, sizeof(swp::Work), true)) swp::Work;
  gx::Work* z = new (placed(Z_AT, sizeof(gx::Work), true)) gx::Work;
  hop::Work* o = new (placed(0, sizeof(hop::Work), true)) hop::Work;
  xe::Work* e = (xe::Work*)aligned_alloc(64, sizeof(xe::Work));
  xch::Work* h = (xch::Work*)aligned_alloc(64, sizeof(xch::Work));
  edge::Work* ed = (edge::Work*)memset(placed(ED_AT, sizeof(edge::Work)), 0, sizeof(edge::Work));
  bool busy = false;  // set by open()

  // Call before work starts. If busy is still set, a fault has dropped the rows before (guard.cpp): no line is left
  // pending, and the scratch that must be zero between calls is cleared again.
  void open() {
    if (busy)
      memset(t->g.mark, 0, sizeof t->g.mark), memset(t->c.row, 0, sizeof t->c.row),
          o->key = s->c[0].key = s->c[1].key = nullptr, f.forget();
    busy = true;
  }
};

// A line between two steps. A step leaves its blocks at the output pointer o and moves o on; the caller provides room()
// blocks there.
struct Line {
  const Blk* b;  // current blocks
  int nb;  // their number
  const sup::Kept* pose;  // superposition of the line as it comes
  far::Info i;  // what far.h or hops() tells the sweep (score, core)
  xch::Tot tot;  // totals kept by xch.h between judged steps
  float per;  // 1 / pairs that cover half of the domain; 0: not known
};

// Number of blocks for which there must be room at o for all steps on a line that comes with nb blocks.
static inline int room(const Pts& A, int nb) { return 2 * nb + 6 * A.f.L + 96; }

// The two chains of a line, as the callbacks ends(k) return them; on = false hands the line to the sweep without
// blocks.
struct Ends {
  const Pts &A, &B;
  bool on;
};

// Step SWEEP for the lines h[0 .. n) between the chains ends(k); each line is pointed at its new blocks.
template <class F> static inline void sweep(Work& w, const Par& P, int n, F ends, Line* h, Blk*& o) {
  swp::run(
      *w.s, P.s, n,
      [&](int k) {
        const Ends e = ends(k);
        const Line& l = h[k];
        return swp::Job{e.A.c, e.B.c, e.A.f.L, e.B.f.L, l.b, e.on ? l.nb : 0, l.i.core ? l.i.score : 0};
      },
      o,
      [&](int k, const Blk* b, int m) {
        h[k].b = b;
        h[k].nb = m;
      });
}

constexpr far::Info HOPPED{1e-3f, 1};  // Line::i after a hop: a later sweep is told to expect its lowest lDDT

// Step HOP for the lines h[k] whose bit k is set in `on`. Returns the bits of the lines that hop.h leaves to far.h.
template <class F> static inline uint64_t hops(Work& w, const Par& P, uint64_t on, F ends, Line* h, Blk*& o) {
  return hop::run(
      *w.o, P.o, on,
      [&](int k) {
        const Ends e = ends(k);
        Line& l = h[k];
        l.i = HOPPED;
        return hop::Job{e.A.c, e.B.c, e.A.f.L, e.B.f.L, l.b, l.nb, l.pose};
      },
      o,
      [&](int k, const Blk* b, int m) {
        h[k].b = b;
        h[k].nb = m;
      });
}

// True if the blocks rise without overlap in both chains and end within the lengths LA and LB. Needed because atoms
// that share one place can outweigh the thresholds of the sweep.
static inline bool sound(const Line& l, int LA, int LB) {
  // Ten blocks (30 words of 16 bits: a, b, n each) per vector. Masks: 0x09249249 the words a, 0x12492492 the words b,
  // 0x1b6db6db both. `end` holds the limit for the last block: LA in the lanes of a, LB in those of b.
  const __m512i end = _mm512_mask_set1_epi16(_mm512_set1_epi16(LA), 0x12492492, LB);
  __mmask32 bad = 0;
  for (int u = 0; u < l.nb; u += 10) {
    const uint16_t* p = &l.b[u].a;
    // An eleventh block, if there is one, is counted so that the tenth is compared with its successor.
    const int n = 3 * std::min(l.nb - u, 11);
    const __mmask32 in = _bzhi_u32(0x1b6db6db, n);
    // len: the n of each block in its lanes a and b. Bad if a + n or b + n (saturating) exceeds the start of the next
    // block, or the chain length where no block follows.
    const __m512i len =
        _mm512_mask_loadu_epi16(_mm512_maskz_loadu_epi16(in & 0x09249249, p + 2), in & 0x12492492, p + 1);
    bad |= _mm512_mask_cmpgt_epu16_mask(in, _mm512_adds_epu16(_mm512_maskz_loadu_epi16(in, p), len),
                                        _mm512_mask_loadu_epi16(end, _bzhi_u32(-1, n - 3), p + 3));
  }
  return !bad;
}

// The job record of gx.h for the line l with the settings y.
static inline gx::Job job(const Pts& A, const Pts& B, const Line& l, const gx::Par& y) {
  return {A.c, B.c, A.f.L, B.f.L, l.b, l.nb, y};
}

// Exact steps (gx.h) for the lines h[at[i]], i < n, between the chains ends(k) with the settings *y(k); own(k) is
// passed on to gx::run. then(m, k) is called when the lines h[k[s]], s < m, have their results in w.z->line[s]; by then
// h points at the new blocks of those lines that got any.
template <class Y, class F, class Own, class Then>
static inline void exact(Work& w, Y y, int n, const uint8_t* at, F ends, Line* h, Blk*& o, Own own, Then then) {
  gx::run(
      *w.z, n,
      [&](int i) {
        const Ends e = ends(at[i]);
        return job(e.A, e.B, h[at[i]], *y(at[i]));
      },
      o, [&](int i) { return own(at[i]); },
      [&](int m, int* k) {
        for (int s = 0; s < m; s++)
          if (const gx::Line& z = w.z->line[s]; k[s] = at[k[s]], z.got) h[k[s]].b = z.end - z.got, h[k[s]].nb = z.got;
        then(m, k);
      });
}

// Step EDGE: moves the block ends of the line l, whose state after an exact step lies in z.
__attribute__((noinline)) static void touch(Work& w, const Par& P, gx::Line& z, const Pts& A, const Pts& B, Line& l,
                                            Blk*& o) {
  if (const int m = edge::run(*w.ed, P.ed, z, {A.r, A.f.L, A.c.sh}, {B.r, B.f.L, B.c.sh}, l.b, o))
    l.b = o, l.nb = m, o += m;
}

// One step S on one line between the chains A and B. New blocks are written at o, l is pointed at them and o moves on;
// if the step gives none, l stays.
template <int S> static inline void step(Work& w, const Par& P, const Pts& A, const Pts& B, Line& l, Blk*& o) {
  int m = 0;
  const int LA = A.f.L, LB = B.f.L;
  auto law = [&](float n) { return P.worth(l.per, n); };
  if (S == FAR) m = far::run(w.f, P.f, far::of(A.c, LA), far::of(B.c, LB), l.b, l.nb, o, &l.i, l.pose, w.ah);
  if (S == STEPS) m = xs::run(*w.x, P.x, A.c, LA, B.c, LB, l.b, l.nb, o);
  // gx::run moves o past its m blocks itself; o is set back so that the common tail below applies.
  if (S == TWO)
    gx::run(
        *w.z, 1, [&](int) { return job(A, B, l, P.j); }, o, [](int) { return false; },
        [&](int, int*) { m = w.z->line->got; }),
        o -= m;
  if (S == WIDE) m = xw::run(*w.x, P.w, A.c, LA, B.c, LB, l.b, l.nb, o, law);
  // WIDE and TWO are judged stretch by stretch against the old line: n > 0 takes the n mixed blocks written at o + m, n
  // = 0 keeps the m new blocks, n < 0 keeps the old line.
  if (S >= WIDE && m) {
    const int n = xch::run(*w.h, P.h, A.c, B.c, l.b, l.nb, o, m, o + m, l.tot, law);
    if (n > 0) o += m;
    m = n ? std::max(n, 0) : m;
  }
  if (m) l.b = o, l.nb = m, o += m;
}

// Step FINE: moves of the block ends by xe.h, valued by Par::worth().
static inline void fine(Work& w, const Par& P, const Pts& A, const Pts& B, Line& l, Blk*& o) {
  const int m = xe::run(*w.e, P.e, A.r, A.f.L, B.r, B.f.L, l.b, l.nb, o, [&](__m512 n) { return P.worth(l.per, n); });
  if (m) l.b = o, l.nb = m, o += m;
}
}

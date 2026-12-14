// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// plan.cpp: fixes how much work each step of the search does.
// The work follows from the chains alone, never from a clock, a budget or the memory, so two runs print the same lines.
// One plan holds for folders of every size.
// Thresholds and prices decide what is done for a pair; caps, so much a residue at every size, bound what crowds of
// relatives cost, and what they cut is reported.
// The tables below are texts of name=value pairs that become defaults of P(), over the defaults given where a setting
// is read.

#include "stages.h"
#include "dmath.h"

Work PL;  // the planned amounts of work, filled by plan_work()

// The defaults. Beyond gr.from residues some settings grow with the folder (GROWS).
static const char* const BY_ALL =
    "pay.at=2 fin.few=20 first.low=-2.2 "
    "wk.tau=-3.8 wk.sum=-6 wk.tau1=-.6 wk.sum1=0 wk.thin=-3 wk.top=160 wk.rival=-.5 wk.rlow=-1 ln.low=-9 "
    "thin.reach=1 "
    "wk.part=.45 wk.part1=.45 "
    "wk.second=.5 wk.paid=9 seed.v0=-.3 cl.bar=.85 cl.pol=2 pay.ins=1 pay.top=1.5 "
    "pay.vn=.54 w.p0=.036 wk.gate=-4.9 wk.gate1=-4.6 wk.zero=-3 wk.near=11";
// Candidate rows a unit (k.aln) and prices. Four steps (first, last, rw, md) have two prices: what pays .high is done,
// what pays .price only as far as an allowance holds (.room: microseconds a residue, as the steps count them; room_of()
// in lean.h). cl.short: the mean from which a waiting pair gets a short line.
static const char* const PRICES =
    "k.aln=17.5 first.price=.003 first.high=.011 first.room=.115 last.price=.005 last.high=.014 last.room=.1 rw.price=.004 rw.high=.0066 rw.room=.035 md.price=.002 md.high=.0045 md.room=.02 md.room1=.01 ml.price=.0092 hn.price=.027 cl.short=.035";
// What the value of a line pays in the polish (pay.v), and how much more on very long chains (lg.*).
static const char* const VALUE = "pay.v=1 lg.value=7 lg.try=1.5";
// One folder against another: fewer rows, paths and lines, and less polish.
static const char* const BY_CROSS =
    "x.first=.5 ln.low=-4.5 wk.gate=-2.1 wk.gate1=-4 hn.price=0 pay.v=.3 pay.ins=0 first.price=.016 first.high=.016 last.price=.009 last.high=.009 rw.price=.007 rw.high=.007";
// Applied together with BY_CROSS; x.aln scales the number of candidate rows in plan_work().
static const char* const NO_WIDEN = "wd.from=99 x.aln=1.4";

// Caps on work, so much a residue at every size (cap_of() in lean.h): microseconds as the steps count them (first,
// last, rw, md, ml, hn, wd), paths (wk.dare), rows (cl). None bounds the total number of rows.
static const char* const CAPS =
    "first.cap=.25 last.cap=.6 wk.dare=.13 cl.cap1=.02 cl.cap2=.005 rw.cap=.15 md.cap=.06 ml.cap=.045 hn.cap=.05 wd.cap=.05";

// Database, build and query alike: both go deeper than a list of all against all.
static const char* const BY_DB =
    "pay.v=2 wk.gate=-9 wk.gate1=-8 wk.rival=-.8 wk.rlow=-9 wk.zero=-3.2 cl.short=.02 pay.ins=.7 tail.lines=200 pay.at=1.2 first.low=-2.6 wk.tau1=-1.2 wk.sum1=-3 thin.reach=3 cl.pol=1 rw.price=.001 rw.high=.001 ml.price=.001 hn.price=.005";
// Further defaults for building a database.
static const char* const BY_BUILD =
    "k.aln=130 seed.v0=1 seed.v2=2 seed.phi=.01 seed.th0=-7 first.price=.0005 first.high=.0005 last.price=.0005 last.high=.0005 md.price=.0005 md.high=.0005 k.caps=20";
// Further defaults for a query against a database.
static const char* const BY_QUERY =
    "first.price=.001 first.high=.001 last.price=.001 last.high=.001 md.price=.001 md.high=.001";

// One setting whose value grows with the folder. With h from plan_grow() and s = a h / (1 + h / m) (m = 0: s = a h),
// the value is multiplied by e^s, or s is added to it if add is set. m bounds the growth of what takes memory or bytes
// of the list; what takes time alone has none.
struct Grows {
  const char* name;  // name of the setting, as given to P()
  float def, a, m;  // def: default where it is read; a: slope; m: s stays under a m
  bool add;  // true: s is added; false: the value is multiplied by e^s
};

// The settings that grow: more candidates, seeds, steps and lines, higher caps, lower thresholds and prices. For a name
// that plan_class() always sets, def is not used and is 0; a slope of 0 leaves a value as it is.
static const Grows GROWS[] = {{"k.aln", 0, 1.9, 1.55},
                              {"seed.most", 3500, .92, 0},
                              {"seed.room", 20, 7, .13},
                              {"seed.pairs", 4, 2.2, .62},
                              {"seed.ds", 0, -2.7, 1.5, true},
                              {"seed.v2", 1, -3.8, .6, true},
                              {"ln.most", 400, 0, 1},
                              {"wk.top", 0, .55, 2},
                              {"wk.near", 12, .35, 3},
                              {"wk.near1", 6, .35, 3},
                              {"wk.gate", 0, 0, 0, true},
                              {"wk.gate1", 0, 0, 0, true},
                              {"cl.crowd", 16, -7.7, .18},
                              {"cl.bar", 0, 0, 2},
                              {"cl.direct", 1.5, -.43, 2},
                              {"cl.firm", 1, 0, 1, true},
                              {"cl.short", 0, 0, 0},
                              {"first.cap", 0, 1.1, 0},
                              {"last.cap", 0, .7, 0},
                              {"wk.dare", 0, 1.1, 0},
                              {"cl.cap1", 0, 1.4, 0},
                              {"cl.cap2", 0, 1.4, 0},
                              {"rw.cap", 0, 1.1, 0},
                              {"md.cap", 0, 1.2, 0},
                              {"ml.cap", 0, 1.2, 0},
                              {"hn.cap", 0, 1.4, 0},
                              {"wd.cap", 0, 1.4, 0},
                              {"first.high", 0, -.6, 0},
                              {"first.price", 0, 0, 0},
                              {"last.high", 0, -.4, 0},
                              {"last.price", 0, 0, 0},
                              {"rw.high", 0, -.4, 0},
                              {"rw.price", 0, 0, 0},
                              {"md.high", 0, -.8, 0},
                              {"md.price", 0, 0, 0},
                              {"ml.price", 0, -.4, 0},
                              {"hn.price", 0, 0, 0}};

// Rescales the settings of GROWS for a folder of `kept` residues. Does nothing up to gr.from residues or with a
// database.
static void plan_grow(double kept) {
  // h = 0 up to gr.from residues; beyond, with x = ln(kept / gr.from), a parabola x^2 / (2 w) that passes at x = w =
  // gr.bend into the line x - w / 2, so h and its slope are continuous.
  const double x = dm::log(std::max(kept, 1.) / P("gr.from", 1.2e6)), w = P("gr.bend", 1),
               h = G.db || x <= 0 ? 0
                   : x < w        ? x * x / (2 * w)
                                  : x - w / 2;
  if (!h) return;
  std::string all;
  char t[64];
  for (const Grows& g : GROWS) {
    const double a = g.a, m = g.m,
                 s = a * (m ? h / (1 + h / m) : h), was = P(g.name, g.def);
    snprintf(t, sizeof t, "%s=%.6g ", g.name, g.add ? was + s : was * dm::exp(s));
    all += t;
  }
  P_defaults(all.c_str(), true);
  info_note("grown", "the work for a chain has grown with the % residues of the folder (plan.cpp: h is % thousandths)",
            kept, 1e3 * h);
}

// Sets the defaults; called first of all. The tables for databases override the others.
void plan_class() {
  P_defaults(PRICES);
  P_defaults(VALUE);
  P_defaults(BY_ALL);
  P_defaults(CAPS);
  if (G.db) P_defaults(BY_DB, true), P_defaults(G.known ? BY_QUERY : BY_BUILD, true);
}

// Fills PL from the chains; called after make_units(). Also applies the defaults for two folders and the growth with
// the size of the folder.
void plan_work() {
  if (G.dir2) P_defaults(BY_CROSS, true), P_defaults(NO_WIDEN, true);
  double kept = 0;  // residues that are searched
  for (int i = 0; i < G.nall; i++)
    if (!G.ch[i].npc) kept += G.ch[i].L;  // a chain cut in pieces counts through its pieces alone
  plan_grow(kept);
  // n: the folder in nominal units of k.res residues, so that chains of many domains count as several.
  const double n = kept / P("k.res", 185), pairs = 0.5 * G.n * (G.n - 1.0);
  // Two folders: share = the share of the pairs that lie across; across = the factor on the candidate rows, x.aln times
  // that share and at least x.least.
  const double share = G.dir2 ? 2.0 * G.n0 * (G.nchain - G.n0) / ((double)G.nchain * G.nchain) : 1,
               across = G.dir2 ? std::max(P("x.aln", 2) * share, P("x.least", .45)) : 1;
  // candidates to align: k.aln a nominal unit, at most all pairs
  PL.aln = std::min(pairs, P("k.aln", 12) * n * across);
  PL.more = P("k.caps", 1);  // factor on the caps
  PL.res = PL.more * std::max(kept, P("k.few", 2e5));  // residues for the caps; a small folder counts as k.few
  PL.own = kept * share;  // residues by which the allowances go
  // Query against a database: all amounts go by the queries alone (the units of chains before G.n0): db.aln candidates
  // a unit; for caps and allowances each residue counts db.res times.
  if (G.known) {
    double units = 0, res = 0;
    for (int i = 0; i < G.n && G.ch[i].parent < G.n0; i++) units++, res += G.ch[i].L;
    PL.aln = P("db.aln", 600) * units;
    PL.own = PL.res = PL.more * P("db.res", 5000) * res;
  }
}

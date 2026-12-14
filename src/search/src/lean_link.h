// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_link.h: part of lean.cpp, the step that turns the score of each pair into the score that a list prints.
// Three inputs are combined for every row: the score of the pair, the mean score between the partners of its two ends
// (kin.h), and the level at which its two ends join one family when stretches of chains are clustered (link.h).
// Rows are handled sixteen at a time. The last three digits of a printed score repeat the pair's own score in steps.

#pragma once
#include "lean_final.h"
#include "evid.h"
#include "kin.h"
#include "link.h"
#include "lean_close.h"

namespace {
// The pair's own score is repeated in the last three digits of the printed score (of a negative one, from 999 down).
// PAIRS: number of codes; PAIR: steps per unit of score; LOWEST: the score that maps to code 0.
enum { PAIRS = 1000, PAIR = 32, LOWEST = -12 };

struct Kinship;

// Defined in lean_db.h: keep the family trees in a database, and take the levels from a database.
void db_trees(const evid::Graph& g, const agg::Tree& t, const agg::Par& p),
    db_levels(evid::Graph& g, const Kinship& K, const float* floor);
// By row: the bits of the pair's score as a float, for the fifth output field. Its lowest bit (STUB) says that the
// blocks it belongs to have given way to a short line.
Lazy<uint32_t> OWN;

enum { STUB = 1 };

// Settings and formulas of the step: from the score of a pair and the evidence of its families to the printed score.
// The vector members work on sixteen rows at a time.
struct Kinship {
  // Settings of the clustering into families (agg::Par, link.h).
  const agg::Par p = {(float)P("lk.low", -2),     (float)P("lk.top", 4),    (float)P("lk.beta", 1.3),
                      (float)P("lk.most", 2),     (float)P("lk.wide", .1),  (float)P("lk.many", 100),
                      (float)P("lk.steep", .7),   (float)P("lk.soft", .45), (float)P("lk.fork", 3.9),
                      (float)P("lk.spread", .35), (float)P("lk.shrink", .5)};
  // mix: weight of the level against told(); from bend on, told() adds `over` times its excess to the printed score.
  const float mix = P("lk.mix", .85), bend = P("lk.bend", 1.9), over = P("lk.over", 5);
  // Settings of the mean over the partners of both ends (kin::Par, kin.h).
  const kin::Par kp = {(float)P("kin.zero", -3.5), (float)P("kin.top", 10),   (float)P("kin.mid", 3),
                       (float)P("kin.wide", 1),    (float)P("kin.brief", -3), (float)P("kin.in", .17),
                       (float)P("kin.same", .4),   (float)P("kin.share", .3), (float)P("kin.half", .7),
                       (float)P("kin.sure", .5),   (float)P("kin.close", 7),  (float)P("kin.twins", 2),
                       (float)P("kin.ours", 2)};
  // Coefficients of told(): own * score + off + by * ln(1 + mean over partners).
  const float own = P("kin.own", .22), by = P("kin.by", 3.3), off = P("kin.off", -4.47);
  // node: rows that score under this make no node of the graph; join: passed to the graph as its p.join.
  const float node = P("lk.node", -6), join = P("lk.join", .35);
  // Coefficients of floor().
  const float drop = P("lk.drop", 1), sure = P("lk.sure", 3.7), rise = P("lk.rise", 2);
  // Near copies: of two nodes whose link has at least the score `near` and the share `same` of equal letters (as a
  // byte), the later one is no witness for others. The lowest bit of the pair's digits records this.
  const float near = P("kin.near", 5);
  const int same = to_byte(F_ID, P("kin.copy", .5));

  // Lower bound of the printed score for a pair of score s: third chains cannot press a line below it.
  VF floor(VF s) const { return s - drop + rise * greater(s - sure, vf(0)); }

  // Rows under `node` take evidence from the families but give none: `less` is taken off their score, which is then at
  // most `heard`.
  const float less = P("lk.less", 2), heard = P("lk.heard", 2);

  enum { AWAY = 64 };  // offset that puts such rows out of the tree's reach

  // Lanes whose floor() lies under node - drop, taken as the rows that score under `node`.
  __mmask16 quiet(VF floor) const { return ~from_on(0xffff, floor, node - drop); }

  // The score by which the clustering goes, from the pair's score x and the mean e over its partners. Quiet rows are
  // moved down by AWAY; printed() undoes this.
  VF told(VF x, VF e) const {
    const VF y = _mm512_fmadd_ps(vln(vf(1) + e), vf(by), _mm512_fmadd_ps(x, vf(own), vf(off)));
    return _mm512_mask_sub_ps(y, quiet(floor(x)), y, vf(AWAY));
  }

  // The printed score. f: floor(), s: told(), lev: level at which the two ends join one family, open: upper limit on
  // told() where it stands in for a lower level. Never under f; for quiet rows never under own * score + off.
  VF printed(VF f, VF s, VF lev, float open) const {
    const __mmask16 q = quiet(f);
    const VF x = _mm512_mask_add_ps(s, q, s, vf(AWAY)),
             y = x + mix * (greater(lev, lesser(x, vf(open))) - x) + over * greater(x - bend, vf(0));
    return greater(_mm512_mask_min_ps(y, q, y - less, vf(heard)), _mm512_mask_mov_ps(f, q, own * (f + drop) + off));
  }

  // The three-digit codes of rows with own scores x and transposed heads h, clamped to 0 .. PAIRS - 1. From `near` on
  // the lowest bit is set for near copies and cleared otherwise.
  VI digits(VF x, const VI* h) const {
    const VI w = _mm512_cvttps_epi32(lesser(greater((x - vf(LOWEST)) * vf(PAIR), vf(0)), vf(PAIRS - 1)));
    const __mmask16 z = from_on(0xffff, x, near);
    return !z ? w
              : _mm512_mask_or_epi32(
                    _mm512_mask_and_epi32(w, z, w, vi(~1)),
                    _mm512_mask_cmpge_epi32_mask(z, _mm512_and_si512(vhigh(h[HEAD_AT(o) + 1]), vi(255)), vi(same)), w,
                    vi(1));
  }

  // Sets the thresholds of the graph before its nodes are made.
  void start(evid::Graph& g) const {
    g.p.low = node;
    g.deaf = P("lk.deaf", LOWEST);
    g.p.join = join;
    g.keep = (kp.sure - node) * evid::STEP;
  }

  // On entry g.q holds the scores of the g.m links of the graph, on return the scores that are printed. thin: two
  // folders, with fewer rows within each of them; the nodes are then marked by folder for kin::run.
  void scores(evid::Graph& g, bool thin = false) const {
    float *s = (float*)g.q, *e = g.take<float>(g.m);
    static agg::Tree t;
    auto take = [&](size_t n) { return g.take<char>(n); };
    const size_t had = g.all.size();
    uint8_t* side = thin ? g.take<uint8_t>(g.N) : nullptr;
    if (thin)
      for (int u = 0; u < g.N; u++) side[u] = g.of[u] >= G.n0;
    uint8_t* copy = nullptr;
    // Mark the later node of every near copy: by the lowest bit of the digits where the graph has its own spans, else
    // by the byte of equal letters in the row.
    for (int64_t k = 0; k < g.m; k += 16)
      for (uint32_t z = from_on(first(std::min<int64_t>(g.m - k, 16)), vf(s + k), near); z; z &= z - 1) {
        const int64_t i = k + __builtin_ctz(z);
        if (g.spans.p ? (int)((s[i] - LOWEST) * PAIR) & 1 : (int)(LN[g.row[i]].o.q() & 255) >= same)
          (copy = copy ?: g.zeros<uint8_t>(g.N))[std::max(g.uv[i].u, g.uv[i].v)] = 1;
      }
    // e gets the mean over the partners of both ends of every link.
    {
      Lazy<kin::List> lists;
      g.N = kin::run(
          g.m, (kin::Link*)g.uv, s, g.N, kp, e, g.sure.p, g.ns, lists, take, side,
          g.spans.p ? kin::Spans{(char*)g.spans.p, nullptr, 8} : kin::Spans{(char*)&LN->a0, g.row, sizeof(Ln)}, copy);
      g.sure.drop();
      g.spans.drop();
    }
    if (kin::thinned)
      limit_note("families", "% ends of lines on stretches with very many partners at many places heard fewer of them",
                 std::exchange(kin::thinned, 0));
    while (g.all.size() > had) g.all.pop_back();
    // s becomes told(), e becomes the floor.
    for (int64_t k = 0; k < g.m; k += 16) {
      const VF x = vf(s + k), y = told(x, vf(e + k));
      put(s + k, y);
      put(e + k, floor(x));
    }
    if (G.known) return db_levels(g, *this, e);
    t.run(g.m, (const agg::Link*)g.uv, s, g.N, p, take);
    if (G.db) db_trees(g, t, p);
    alignas(64) float lev[t.LOT + 16];
    // Levels are fetched LOT links at a time. Families that look alike join below the bend; above it the link counts.
    for (int64_t k = 0; k < g.m; k += 16) {
      if (k % t.LOT == 0) t.levels((const agg::Link*)g.uv + k, s + k, std::min<int64_t>(g.m - k, t.LOT), lev);
      put(s + k, printed(vf(e + k), vf(s + k), vf(lev + k % t.LOT), t.open));
    }
  }

  // The printed score of a pair of own score s that has no evidence from third chains.
  float alone(float s) const {
    const float x = own * s + off + by * dm::log1pf(std::clamp(s - kp.zero, 0.f, kp.top));
    return std::max(x + mix * (std::min(x, p.top) - x) + over * std::max(x - bend, 0.f), floor(vf(s))[0]);
  }
};

// Writes the scores of g and the digits to their rows. Unless `last`, also fills OWN and puts the numbers of the rows
// that have blocks and score at least `low` into `live`; returns their count (0 if last).
int64_t heard(const Kinship& K, float low, Lazy<int32_t>& live, evid::Graph& g, bool last) {
  const size_t had = g.all.size();
  for (K.scores(g, G.dir2); g.all.size() > had;) g.all.pop_back();
  const float* s = (float*)g.q;
  int64_t n = 0;
  if (!last) live.start(NL + 16, true);
  static_assert(HEAD_AT(pair) == HEAD_AT(s) + 1, "side by side");
  // Sixteen rows a turn; k walks the links of g, whose row numbers are taken as rising.
  for (int64_t i = 0, k = 0; i < NL; i += 16) {
    const int c = std::min<int64_t>(NL - i, 16);
    VI h[16];
    heads(LN + i, c, h);
    // has: rows that have blocks; here: the next links whose rows lie in this group; in: the lanes of those rows.
    const __mmask16 may = first(std::min<int64_t>(g.m - k, 16)),
                    has = _mm512_mask_test_epi32_mask(first(c), h[HEAD_AT(no)], vi(~0u << 16));
    const VI at = sub(_mm512_maskz_loadu_epi32(may, g.row + k), vi(i));
    const __mmask16 here = _mm512_mask_cmplt_epu32_mask(may, at, vi(16)),
                    in = _mm512_mask_reduce_or_epi32(here, _mm512_sllv_epi32(vi(1), at));
    const VF x = as_f(h[HEAD_AT(s)]);
    // Rows with a link get its score, the others own * score + off.
    const VF y =
        _mm512_mask_expand_ps(_mm512_fmadd_ps(vf(K.own), x, vf(K.off)), in, _mm512_maskz_loadu_ps(here, s + k));
    k += __builtin_popcount(here);
    if (!last) put(&OWN[i], _mm512_andnot_si512(vi(STUB), as_i(x)));
    const VI w = _mm512_mask_mov_epi16(h[HEAD_AT(pair)], LO, K.digits(x, h));
    // Score and digits lie side by side in a row and are stored as one qword; the index in back() undoes the order in
    // which the unpack instructions interleave the 128-bit lanes.
    alignas(64) uint64_t q[16];
    put(q, _mm512_unpacklo_epi32(as_i(y), w));
    put(q + 8, _mm512_unpackhi_epi32(as_i(y), w));
    auto back = [&](int c) {
      for (int j = 0; j < c; j++) memcpy(&LN[i + j].s, q + (j & 2) * 4 + (j >> 2) * 2 + (j & 1), 8);
    };
    if (c == 16) back(16);
    else back(c);
    if (last) continue;
    const __mmask16 on = from_on(has, y, low);
    live.upto(n + 16);
    squeeze(&live[n], on, add(vi(i), LANE));
    n += __builtin_popcount(on);
  }
  return n;
}

// The link step on all rows: builds the graph of nodes, runs close_up(), frees the planes of the encoder, then scores.
// Lines within one of two folders are not printed but count as evidence. The scores steer the further work on lines.
// Arguments and result as in heard().
int64_t families(float low, Lazy<int32_t>& live, evid::Graph& g) {
  const Kinship K;
  static int32_t none;
  g.row = &none;
  g.m = 0;
  K.start(g);
  g.nodes<true>();
  close_up(g);
  encode_done();
  OWN.start(NL + 16);
  OWN.upto(NL + 16);
  return heard(K, low, live, g, false);
}
}

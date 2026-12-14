// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_mile.h: part of lean.cpp; the stages mile and hone, which move the ends of the blocks of likely lines. mile()
// takes lines whose fitting pairs still stay under half of the likely domain; hone() takes likely lines in general.
// Both rank their rows by expected gain, keep the best within a cap on counted work and pass them to climbed().
// climbed() moves block ends (climb.h) and tests the result again (sift.h), new pairs by their own lDDT alone. The
// scores of a row are not changed here.

#pragma once
#include "lean_redo.h"
#include "climb.h"

namespace {
// Moves the block ends of the rows LN[row[0..n)] with the settings y, tests each changed line again and keeps it if all
// of it passes or more pairs fit than before. row[] must be readable (valid row numbers) up to 9 entries past n.
void climbed(const int32_t* row, int64_t n, const climb::Par& y) {
  parallel(n, 8, RUN, [&](int64_t lo, int64_t hi, int) {
    trim3::Work* const tw = PW.t;
    static thread_local climb::Work* w = new climb::Work();
    Counted kept;
    for (int64_t k = lo; k < hi; k++) {
      // Prefetch: the row 9 ahead, blocks and chain records of the row 6 ahead, coordinates under the row 3 ahead.
      {
        const Ln &x = LN[row[k + 6]], &z = LN[row[k + 3]];
        line_ahead(LN + row[k + 9]);
        line_ahead(x.o);
        line_ahead(x.o + 10);
        line_ahead(C + x.a);
        line_ahead(C + x.b);
        for (int s : {0, 1}) {
          const Ch& c = C[s ? z.b : z.a];
          // a0 and the three fields after it hold the span of the line in A, then in B; step of 16 residues per
          // prefetch.
          for (int q = std::max(0, (&z.a0)[2 * s] - 8), e = (&z.a0)[2 * s + 1] + 16; q < e; q += 16)
            line_ahead(c.p.xy + q), line_ahead(c.p.zw + q), line_ahead(c.r + q), line_ahead(c.r + q + 8);
        }
      }
      Ln& l = LN[row[k]];
      const Ch &A = C[l.a], &B = C[l.b];
      const int nb = climb::run(*w, y, A.r, A.L, B.r, B.L, l.o, l.no, w->out);
      if (!nb) continue;  // no move was made: the line stays as it is
      Blk* t = room(sift::room(A.L));
      // Every pair is tested again on the coordinates of both chains; the pairs marked in w->fresh are the new ones.
      const sift::Got g = sift::run<true>(*tw, SP, A.p, B.p, w->out, nb, t, 0, w->fresh);
      // Where the test removed pairs, the new line is taken only if more pairs fit than before the moves.
      if (!g.all && g.fit <= w->fit) continue;
      if (g.all) renew(l, w->out, nb);
      else renew(l, t, g.nb, t);
      // The working line becomes the written one; spans and the count of fitting pairs follow the new blocks.
      l.w = l.o;
      l.nw = l.no;
      spans(l);
      fit_of(l) = g.fit;
      if (g.all) kept(l, *tw);
    }
  });
}

// Stage mile: of the rows in MAY (may_n of them) those that cover less than rw.most of the likely domain and whose
// modelled odds of gain (mile.bin) pay for the cost of a try get their block ends moved. MAY is released at the end.
void mile() {
  using namespace rw;
  static rw::Odds odds[2];
  read("mile.bin", odds);
  // ml.c0, ml.c1: cost of a try in microseconds, fixed and per aligned pair; ml.price: least gain per microsecond for a
  // try; far: weight of the bonus for lines of very long chains.
  const float c0 = P("ml.c0", .5), c1 = P("ml.c1", .017), price = P("ml.price", .008), far = ramp_try();
  const float most = P("rw.most", .6);  // rows at or above this share of the domain are left out
  if (!may_n) return;
  climb::Par y;
  y.read();

  enum { CLASSES = 64, STEP = 8 };  // gain classes; classes per unit of gain

  Lazy<int32_t> due(may_n + 16);  // per row: gain class | cost in 1/16 microsecond << 8
  double us[CLASSES] = {};  // summed cost of each gain class, 1/16 microsecond
  int64_t n = 0;
  std::fill_n(&MAY[may_n], 48, 0);  // padding: the loop prefetches up to 47 entries ahead
  // Sixteen rows at a time: gain = log odds less ln(price * cost), plus the bonus for long chains. Rows with gain of 0
  // or more are packed to the front of MAY, their class and cost into due.
  for (int64_t i = 0; i < may_n; i += 16) {
    for (int j = 32; j < 48; j++) line_ahead(LN + MAY[i + j]);
    const VI row = vi(&MAY[i]);
    const Face z(&MAY[i]);
    const VF cost = vf(c0) + vf(c1) * z.len,
             gain = odds->of(z.x) - vln(vf(price) * cost) + vf(far) * ramp(z.h[HEAD_AT(a)], z.h[HEAD_AT(b)]);
    const __mmask16 on = from_on(
        _mm512_mask_cmp_ps_mask(first(std::min<int64_t>(may_n - i, 16)), z.x[COV], vf(most), _CMP_LT_OQ), gain, 0);
    due.upto(n + 16);
    squeeze(&due[n], on,
            add(_mm512_cvttps_epi32(lesser(greater(gain * vf(STEP), vf(0)), vf(CLASSES - 1))),
                _mm512_slli_epi32(_mm512_cvtps_epi32(vf(16) * cost), 8)));
    squeeze(&MAY[n], on, row);
    n += __builtin_popcount(on);
  }
  for (int64_t i = 0; i < n; i++) us[due[i] & 255] += due[i] >> 8;
  // Where the summed cost exceeds the cap ml.cap, only the rows of the gain classes from bar on stay.
  if (const int bar = held_from(us, CLASSES, 16 * cap_of("ml.cap", 1))) {
    const int64_t all = n;
    for (int64_t i = n = 0; i < all; i++) MAY[n] = MAY[i], n += (due[i] & 255) >= bar;
    limit_note(
        "work",
        "% of % lines under half of their domain kept their ends: those that promise most filled the cap (ml.cap)",
        all - n, all);
  }
  std::fill_n(&MAY[n], 16, 0);  // padding for the prefetches of climbed()
  climbed(MAY.p, n, y);
  stage_items(n);
  MAY.drop();
}

// Stage hone: likely rows in BY (by_n of them), weighted by beside(), have their block ends moved while the value of
// the line rises and no fewer pairs fit; new pairs pass by their own lDDT. BY is released at the end.
void hone() {
  using namespace rw;
  // hn.cov: share of the likely domain at which the weight of a line is one half; hn.steep: slope of that logistic
  // curve; hn.price: least weighted gain for a try.
  const float even = P("hn.cov", .4), steep = P("hn.steep", 12), price = P("hn.price", .03);
  climb::Par y;
  y.read();
  y.pen = 32;
  y.aim = 64;
  y.bar = 1;
  y.low = 0;
  if (!by_n) return;

  enum { CLASSES = 64, STEP = 8 };

  Lazy<int32_t> due(by_n + 16);  // gain class | cost in 1/16 microsecond << 8, as in mile()
  double us[CLASSES] = {};
  int64_t n = 0;
  std::fill_n(&BY[by_n], 48, 0);  // padding: the loop prefetches up to 47 entries ahead
  // Sixteen rows at a time: rows whose gain reaches the price are packed to the front of BY; the class is STEP *
  // ln(gain / price), limited to CLASSES - 1.
  for (int64_t i = 0; i < by_n; i += 16) {
    for (int j = 32; j < 48; j++) line_ahead(LN + BY[i + j]);
    const VI row = vi(&BY[i]);
    const Face z(&BY[i]);
    const VF gain = beside(z.h) * vsigm(vf(steep) * (z.x[COV] - vf(even)));
    const __mmask16 on = from_on(first(std::min<int64_t>(by_n - i, 16)), gain, price);
    due.upto(n + 16);
    squeeze(&due[n], on,
            add(_mm512_cvttps_epi32(lesser(vln(greater(gain * vf(1 / price), vf(1))) * vf(STEP), vf(CLASSES - 1))),
                _mm512_slli_epi32(_mm512_cvtps_epi32(vf(16) * honing(z.len)), 8)));
    squeeze(&BY[n], on, row);
    n += __builtin_popcount(on);
  }
  for (int64_t i = 0; i < n; i++) us[due[i] & 255] += due[i] >> 8;
  // Where the summed cost exceeds the cap hn.cap, only the rows of the gain classes from bar on stay.
  if (const int bar = held_from(us, CLASSES, 16 * cap_of("hn.cap", 1))) {
    const int64_t all = n;
    for (int64_t i = n = 0; i < all; i++) BY[n] = BY[i], n += (due[i] & 255) >= bar;
    limit_note("work", "% of % lines were not honed: those that promise most filled the cap (hn.cap)", all - n, all);
  }
  std::fill_n(&BY[n], 16, 0);  // padding for the prefetches of climbed()
  climbed(BY.p, n, y);
  stage_items(n);
  BY.drop();
}
}

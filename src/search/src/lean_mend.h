// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_mend.h: part of lean.cpp; further refinement of likely lines whose fitting pairs stay under about half of the
// likely domain (mend), and of sure long lines between multi-part chains that leave much of the shorter chain out
// (widen).
// A copy of the row is polished again, in some rounds with the two chains exchanged, and passes the full test of
// sift.h. The new blocks replace the old ones only if more pairs fit; the score of the row is not changed. mend picks
// rows by the odds that a try succeeds (small model, weights/mend.bin) per estimated microsecond of its cost, against a
// price, an allowance and a cap on counted work; widen picks by score, under a cap.

#pragma once
#include "lean_redo.h"

namespace {
// ROUNDS: number of models, one per round of mend. RETRY: index in TI[] of the polish steps used for a try. MEND: most
// spare rows, i.e. tries, handled in one batch.
enum { ROUNDS = 2, RETRY = PART2 + 1, MEND = 4096 };

// Feature names as they appear in mend.bin. The index is that of Rated::x; "ONE" (index 6) is the constant term.
const char* const MNAME[] = {"S", "COV", "FN", "ID", "SRC", "TRIED", "ONE"};

// Model of one round: log odds that a try succeeds = one + sum over i < n of w[i] * clamp(x[k[i]], lo[i], hi[i]).
struct Odds {
  int k[16], n;
  float w[16], lo[16], hi[16], one;
} ODDS[ROUNDS];

// md_price: least gain per microsecond for a try. md_most: highest covered share at which a row is still tried. md_c0,
// md_c1: cost of a try in microseconds, fixed and per aligned pair. wd_from: least score of a row for widen().
float md_price, md_most, md_c0, md_c1, wd_from;
Lazy<int32_t> WIDER;  // rows that mend() collects as candidates for widen()
int64_t wider;  // number of entries in WIDER

// One planned try on a row of LN.
struct Try {
  int32_t row;
  uint32_t due;  // class of gain, low byte | cost in 1/16 microsecond << 8
};

// Features, cost and expected gain of the sixteen rows row[0 .. 16), one row per lane. Precondition: row[] is readable
// and holds valid row numbers up to index 47, as the rows 32 places ahead are prefetched.
struct Rated {
  VF x[6], us, gain[ROUNDS];  // x: as MNAME; us: cost, microseconds; gain: odds per microsecond
  VI ends[2];  // the two chains (a, b) of each row
  __mmask16 may;  // lanes whose row may be tried at all

  explicit Rated(const int32_t* row) {
    VI r[16], h[16], a[4] = {}, b[4] = {};
    for (int k = 0; k < 16; k++) r[k] = vi(LN + row[k]), line_ahead(LN + row[k + 32]);
    // Transpose: h[g] holds 32-bit word g of the head of all sixteen rows.
    turn(r, [&](int g, VI v) { h[g] = v; });
    ends[0] = h[HEAD_AT(a)];
    ends[1] = h[HEAD_AT(b)];
    const __mmask16 has = Asked::unit(h[HEAD_AT(a)], vlow(h[HEAD_AT(a0)]), vhigh(h[HEAD_AT(a0)]), a) &
                          Asked::unit(h[HEAD_AT(b)], vlow(h[HEAD_AT(b0)]), vhigh(h[HEAD_AT(b0)]), b);
    const VF lo = lesser(pick(D.L, h[HEAD_AT(a)]), pick(D.L, h[HEAD_AT(b)])), f = vf(rw::fits(h)),
             n = vf(vhigh(h[HEAD_AT(len)]));
    auto bit = [&](int k) { return _mm512_maskz_mov_ps(_mm512_test_epi32_mask(h[HEAD_AT(got)], vi(k)), vf(1)); };
    // Features: score; fitting pairs over the smaller likely domain (over the shorter chain unless both chains have
    // one); fitting pairs over the length of the line; identity byte decoded by F_ID; the flags with mask 2 and mask 4
    // of `got`.
    x[0] = as_f(h[HEAD_AT(s)]);
    x[1] = f / _mm512_mask_mov_ps(lo, has, vf(lesser(a[1], b[1])));
    x[2] = f / n;
    x[3] = of_bytes(F_ID, _mm512_and_si512(vhigh(h[HEAD_AT(o) + 1]), vi(255)));
    x[4] = bit(2);
    x[5] = bit(4);
    // A row may be tried if across() admits its pair of chains and its fitting pairs stay under md_most both of the
    // shorter chain and of the likely domain.
    may = _mm512_mask_cmp_ps_mask(
        _mm512_mask_cmp_ps_mask(across(h[HEAD_AT(a)], h[HEAD_AT(b)]), f, vf(md_most) * lo, _CMP_LT_OQ), x[1],
        vf(md_most), _CMP_LT_OQ);
    us = vf(md_c0) + vf(md_c1) * n;
    static const float by = ramp_try();
    // ramp() weighs up the lines of very long chains in this choice of work.
    const VF far = vf(by) * ramp(ends[0], ends[1]);
    for (int r = 0; r < ROUNDS; r++) {
      const Odds& o = ODDS[r];
      VF z = vf(o.one) + far;
      for (int i = 0; i < o.n; i++)
        z = _mm512_fmadd_ps(lesser(greater(x[o.k[i]], vf(o.lo[i])), vf(o.hi[i])), vf(o.w[i]), z);
      gain[r] = _mm512_maskz_div_ps(may, vexp(z), us);
    }
  }
};

// Exchanges the two chains of row z: the written blocks o, with a and b swapped, become both the working line w and o.
inline void turn_over(Ln& z) {
  Blk* o = room(z.no);
  took(z.no);
  for (int j = 0; j < z.no; j++) o[j] = {z.o[j].b, z.o[j].a, z.o[j].n};
  z.w = z.o = o;
  z.nw = z.no;
  std::swap(z.a, z.b);
  spans(z);
}

// Carries out the tries T in batches of at most MEND: each row is copied to a spare row behind NL, fitted, polished,
// tested by sift.h, and its blocks replace those of the original row only if more pairs fit. turn: polish with the
// chains exchanged. us: microseconds that the gate of the polish may spend on a sure line.
void tries(const std::vector<Try>& T, bool turn, float us) {
  const int64_t base = NL + 2 * RUN, lot = std::min<int64_t>(MEND, T.size() + RUN);
  g_ln.upto(LN + base + lot);
  // The spare rows get feature columns of their own, since those of the rows have been released by now.
  Lazy<Cols> spare(lot);
  spare.upto(lot);
  FN = spare.p;
  NW0 = 0;
  RING = base;
  std::vector<int32_t> row(lot);
  std::vector<uint32_t> by(lot), pay(lot + 16);
  const size_t blks = 40 * lot;  // room for 40 blocks per try, exchanged and polished
  Lazy<Blk> aside(blks);
  aside.upto(blks);
  // md.pa, md.pb: offset and slope of the logistic curve that turns the score of a row into its share of us.
  const float pa = P("md.pa", -1), pb = P("md.pb", .8);
  for (size_t at = 0; at < T.size(); at += lot) {
    const int64_t n = std::min<int64_t>(lot, T.size() - at);
    const Try* t = &T[at];
    {
      Aside a(aside.p, blks);
      // Copy each row to its spare row, mark the original as tried, and set the sort key (chain b and tier) and the
      // score from which the allowance for polish_all() is made.
      for (int64_t k = 0; k < n; k++) {
        Ln &l = LN[t[k].row], &z = LN[row[k] = base + k] = l;
        l.tried = 1;
        z.pair = l.path;
        line_ahead(LN + t[std::min(k + 16, n - 1)].row);
        line_ahead(LN[t[std::min(k + 8, n - 1)].row].o);
        if (turn) turn_over(z);
        by[k] = z.b << 4 | RETRY;
        (float&)pay[k] = z.s;
      }
      // Replace the scores in pay[] by the encoded allowance, sixteen lanes at a time.
      for (int64_t k = 0; k < n; k += 16) put(&pay[k], pay_byte(vf(us) * vsigm(vf(pa) + vf(pb) * vf((float*)&pay[k]))));
      fit_rows(base, base + n, NMOD);
      polish_all(row.data(), by.data(), pay.data(), n);
    }
    // Test every polished line pair by pair on the coordinates; keep it only if strictly more pairs fit than before.
    parallel(n, 16, RUN, [&](int64_t lo, int64_t hi, int) {
      trim3::Work* const tw = PW.t;
      Counted kept;
      for (int64_t k = lo; k < hi; k++) {
        Ln &z = LN[base + k], &l = LN[t[k].row];
        const Ch &A = C[z.a], &B = C[z.b];
        Blk* o = room(sift::room(A.L));
        const sift::Got g = sift::run(*tw, SP, A.p, B.p, z.o, z.no, o, SP.cut(A.L, B.L));
        if (g.fit <= (fit_of(l) & GUESS - 1)) continue;  // low bits of fit_of: the count of fitting pairs
        if (!g.all) took(g.nb), z.o = o, z.no = g.nb;
        if (turn) turn_over(z);
        renew(l, z.o, z.no);
        l.w = l.o;
        l.nw = l.no;
        spans(l);
        fit_of(l) = g.fit;
        if (g.all) kept(l, *tw);
      }
    });
  }
}

// One round of mend over the rows K[0 .. m) (padded as Rated requires): picks the rows whose gain per microsecond
// reaches md_price, drops the weakest classes beyond the allowance and the cap, and tries the rest; even rounds
// exchange the chains.
void mend(int round, const int32_t* K, int64_t m) {
  enum { CLASSES = 64, STEP = 8 };  // classes of gain; classes per unit of ln(gain / md_price)

  std::vector<Try> T;
  const int model = std::min(round, ROUNDS - 1);
  double takes[CLASSES] = {};  // cost per class, in 1/16 microsecond
  for (int64_t i = 0; i < m; i += 16) {
    const Rated z(K + i);
    uint32_t on = mask_bits(from_on(first(std::min<int64_t>(m - i, 16)), z.gain[model], md_price));
    if (!on) continue;
    alignas(64) uint32_t due[16];
    // due = clamp(STEP * ln(gain / md_price), 0, CLASSES - 1) in the low byte, 16 * cost in microseconds above it.
    put(due, add(_mm512_cvttps_epi32(
                     lesser(greater(vln(greater(z.gain[model], vf(1e-30f)) * vf(1 / md_price)) * vf(STEP), vf(0)),
                            vf(CLASSES - 1))),
                 _mm512_slli_epi32(_mm512_cvtps_epi32(vf(16) * z.us), 8)));
    for (; on; on &= on - 1) {
      const int j = __builtin_ctz(on);
      T.push_back({K[i + j], due[j]});
      takes[due[j] & 255] += due[j] >> 8;
    }
  }
  // paid: lowest class that the allowance (md.room, md.room1) still holds, given that all from md.high on is done;
  // held: lowest class within the cap on work (md.cap). Both limits are scaled by 16 to match the unit of takes[].
  const uint32_t paid = paid_from(takes, CLASSES, STEP, md_price, P("md.high", .006),
                                  16 * (round ? room_of("md.room1", 1) : room_of("md.room", 1))),
                 held = held_from(takes, CLASSES, 16 * cap_of("md.cap", 1));
  if (const uint32_t bar = std::max(paid, held)) {
    const size_t all = T.size();
    T.erase(std::remove_if(T.begin(), T.end(), [&](const Try& t) { return (t.due & 255) < bar; }), T.end());
    if (held)
      limit_note("work", "% of % further tries were left: those that promise most filled the cap (md.cap)",
                 all - T.size(), all);
    else
      limit_note("price", "% of % further tries that pay the lowest price were left: the allowance (md.room) was spent",
                 all - T.size(), all);
  }
  // md.pay: pairs that a sure line may buy; divided by the price reached in this round it gives microseconds.
  tries(T, !(round & 1), P("md.pay", .7) / (md_price * dm::expf((float)paid / STEP)));
}

// Entry of the stage mend, over the rows live[0 .. many): reads the model and the settings, collects the rows worth a
// try in either round, runs the rounds, and collects in WIDER the candidates for widen().
void mend(Lazy<int32_t>& live, int64_t many) {
  const Blob b = model_file("mend.bin");
  char name[8];
  int r, used;
  float w, lo, hi;
  // mend.bin is text; each record holds: round, feature name, weight, lower clamp, upper clamp.
  for (const char* p = (const char*)b.p; p && sscanf(p, "%d %7s %f %f %f%n", &r, name, &w, &lo, &hi, &used) == 5;
       p += used) {
    Odds& o = ODDS[r];
    int k = 0;
    while (strcmp(name, MNAME[k])) k++;
    if (k == 6) o.one = w;
    else o.k[o.n] = k, o.w[o.n] = w, o.lo[o.n] = lo, o.hi[o.n++] = hi;
  }
  md_c0 = P("md.c0", 2);
  md_c1 = P("md.c1", .073);
  md_price = P("md.price", .006);
  md_most = P("md.most", .53);
  const int rounds = P("md.rounds", ROUNDS);  // number of rounds that are run
  TI[RETRY] = P("md.how", FAR | SWEEP | gate::GATE);  // steps of the polish in a try
  Lazy<int32_t> K(many + 48, true);
  int64_t n = 0;
  // 48 padding entries (row 0) behind the list, which Rated reads ahead.
  live.wider(many + 48, many);
  std::fill_n(&live[many], 48, 0);
  // For widen(): several[c] is set if chain c has a likely domain that does not overlap its first one, or no likely
  // domain at all, or a likely insert of at least wd.gap residues.
  const int gap = P("wd.gap", 40);
  wd_from = P("wd.from", 5);
  std::vector<int32_t> several(NC);
  WIDER.start(many + 32, true);
  for (int c = 0; c < NC; c++) {
    const Dun* u = C[c].un;
    // ins: end of the insert << 16 | its start
    bool x = !u->n || int(D.of[c].ins >> 16) - int(D.of[c].ins & 0xffff) >= gap;
    for (const Dun* v = u + 1; !x && v->n; v++) x = v->s >= u->s + u->n || v->s + v->n <= u->s;
    several[c] = x;
  }
  // Sixteen rows at a time: K takes those whose better gain of the two rounds reaches md_price; WIDER those that score
  // wd_from or more, are admitted by across(), and join two chains that are both marked in several[].
  for (int64_t i = 0; i < many; i += 16) {
    const Rated z(&live[i]);
    const __mmask16 on = from_on(first(std::min<int64_t>(many - i, 16)), greater(z.gain[0], z.gain[1]), md_price);
    K.upto(n + 16);
    squeeze(&K[n], on, vi(&live[i]));
    n += __builtin_popcount(on);
    if (__mmask16 w = from_on(first(std::min<int64_t>(many - i, 16)), z.x[0], wd_from)) {
      w = _mm512_mask_test_epi32_mask(w & across(z.ends[0], z.ends[1]), pick(several.data(), z.ends[0]),
                                      pick(several.data(), z.ends[1]));
      WIDER.upto(wider + 16);
      squeeze(&WIDER[wider], w, vi(&live[i]));
      wider += __builtin_popcount(w);
    }
  }
  K.upto(n + 48);
  std::fill_n(&K[n], 48, 0);
  for (int r = 0; r < rounds; r++) mend(r, K.p, n);
}

// Stage widen: the rows of WIDER that are long, have few identical residues and leave much of the shorter chain out are
// tried once more, and those that still leave much out once again with the chains exchanged.
void widen() {
  // wd.most: share of the shorter chain from which a line counts as full; wd.id: highest share of identical residues;
  // wd.len: least number of aligned pairs; wd.how: steps of the polish.
  const float most = P("wd.most", .7), like = P("wd.id", .3);
  const int least = P("wd.len", 160);
  TI[RETRY] = P("wd.how", FAR | SWEEP | GROW);

  enum { CLASSES = 64, STEP = 2 };  // classes of the score above wd_from; classes per unit

  std::vector<Try> T;
  double takes[CLASSES] = {};  // cost per class, in 1/16 microsecond
  auto full = [&](const Ln& l) { return (fit_of(l) & GUESS - 1) >= most * std::min(D.L[l.a], D.L[l.b]); };
  for (int64_t k = 0; k < wider; k++) {
    const Ln& l = LN[WIDER[k]];
    line_ahead(LN + WIDER[std::min(k + 16, wider - 1)]);
    if (!l.no || l.len < least || FLO[F_ID] + FSTEP[F_ID] * (l.o.q() & 255) > like || full(l)) continue;
    const uint32_t c = std::min<float>(STEP * (l.s - wd_from), CLASSES - 1), us = lrintf(16 * (md_c0 + md_c1 * l.len));
    T.push_back({WIDER[k], c});  // here due holds the class alone
    takes[c] += us;
  }
  WIDER.drop();
  // Cap on counted work (wd.cap): the highest scores go first, classes below the bar are dropped.
  if (const uint32_t bar = held_from(takes, CLASSES, 16 * cap_of("wd.cap", 1))) {
    const size_t all = T.size();
    T.erase(std::remove_if(T.begin(), T.end(), [&](const Try& t) { return t.due < bar; }), T.end());
    limit_note(
        "work",
        "% of % sure lines between chains of several parts were not polished again: the surest filled the cap (wd.cap)",
        all - T.size(), all);
  }
  tries(T, false, 0);
  stage_items(T.size());
  T.erase(std::remove_if(T.begin(), T.end(), [&](const Try& t) { return full(LN[t.row]); }), T.end());
  tries(T, true, 0);
}
}

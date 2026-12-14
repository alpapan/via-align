// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_final.h: part of lean.cpp; brings every row (struct Ln, the working record of a candidate pair) to the line that
// may be printed.
// Lines that end early are filled through third chains, every line is tested pair by pair on the coordinates of both
// chains, and the survivors are scored.
// Afterwards a row either has no = 0 and no score (s = -1e9, never written), or its working line w equals its output
// line o, with the spans and the score of the pair set.
// Rows are handled sixteen at a time, one row per 32-bit lane of a 512-bit vector.

#pragma once
#include "lean_fill.h"
#include "lean_rigid.h"
#include "lean_head.h"
#include "score3.h"
#include "anch.h"
#include <mutex>

namespace {
int64_t TESTED;  // rows that may be printed, as counted by fill_rows()

// Notes the sure rows for the fill step (Fill, lean_fill.h), runs it, and counts the rows from score low on that may be
// printed. Returns the least score that is tested: low, or a higher threshold where there are more rows than
// G.max_lines, so that the weakest rows are dropped at once.
float fill_rows(float low) {
  // Score histogram: FINE bins per unit of score, starting LOW units below zero, N bins in all.
  enum { FINE = 64, LOW = 16, N = 32 * FINE };

  std::vector<int32_t> at(N);
  Fill F;
  int k = 0, nq = 0;
  int64_t all = 0;
  alignas(64) uint32_t q[64];  // queued rows: row index * 2 | 1 if the pair may be printed
  for (int64_t i = 0; i < NL; i += 16) {
    const int c = std::min<int64_t>(16, NL - i);
    VI h[16];
    heads(LN + i, c, h);
    const VF s = as_f(h[HEAD_AT(s)]);
    alignas(64) int32_t by[16];
    // on: rows with a line and a score of at least low; x: of these, pairs across folders; y: pairs that are written.
    const __mmask16 on = from_on(_mm512_mask_test_epi32_mask(first(c), h[HEAD_AT(no)], vi(~0u << 16)), s, low),
                    x = on & across(h[HEAD_AT(a)], h[HEAD_AT(b)]),
                    y = picked() ? x & written(h[HEAD_AT(a)], h[HEAD_AT(b)]) : x;
    const int n = __builtin_popcount(y);
    all += n;
    if (NL > G.max_lines) {
      squeeze(by, y, _mm512_cvttps_epi32(lesser(greater(vf(FINE) * (s + vf(LOW)), vf(0)), vf(N - 1))));
      for (int j = 0; j < n; j++) at[by[j]]++;
    }
    const VF got = got_of(_mm512_and_si512(_mm512_srli_epi32(h[HEAD_AT(got)], HEAD_BIT(got)), vi(255)),
                          of_bytes(F_QT3, _mm512_and_si512(vhigh(h[HEAD_AT(w) + 1]), vi(255))));
    // Rows whose score plus KV times their got term reaches F.sure are queued for the fill step.
    const __mmask16 m = from_on(on, s + vf(KV) * got, F.sure);
    const VI me = add(vi((int)i), LANE);
    squeeze(q + nq, m, _mm512_mask_add_epi32(add(me, me), x, add(me, me), vi(1)));
    nq += __builtin_popcount(m);
    if (nq < 32 && i + 16 < NL) continue;
    // Prefetch the blocks of all queued rows in one burst, then hand the rows to F.
    for (int j = 0; j < nq; j++) {
      const Ln& l = LN[q[j] >> 1];
      line_ahead(l.o);
      line_ahead(l.o + l.no - 1);
    }
    for (int j = 0; j < nq; j++) {
      const Ln& l = LN[q[j] >> 1];
      F.note(q[j] >> 1, l.a, l.b, l.o, l.no, l.got && q[j] & 1);
    }
    nq = 0;
  }
  F.run();
  // out.weak: only rows that score under this may be dropped here; better rows are left to a later cut.
  const int top = FINE * (P("out.weak", -1) + LOW);
  // Raise the threshold bin by bin until the remaining rows fit into G.max_lines, or the limit top is reached.
  for (TESTED = all; TESTED > G.max_lines && k < top;) TESTED -= at[k++];
  if (TESTED == all) return low;
  limit_note("bytes", "% of % rows were not tested: the file holds no more", all - TESTED, all);
  work_left(1 - (double)TESTED / all);
  const float bar = (float)k / FINE - LOW;
  Lost left("bytes");
  for (int64_t i = 0; i < NL; i++)
    if (const Ln& l = LN[i]; l.no && l.s >= low && l.s < bar) left(l.a, l.b);
  return bar;
}

// A row whose tested line keeps few pairs that fit, with two places on the line where tail.h looks for a core: the
// middles of the longest block of either half of the line, or the quarter points of a single long block.
struct Thin {
  int32_t row;  // index of the row in LN
  uint32_t one, two;  // the two places: residue of a | residue of b << 16
  uint16_t fit, len, was[4];  // pairs that fit; Ln::len; the four span ends before the test
  int has = -1;  // pairs that fit once counted one by one; -1: not yet
  int road = 0;  // how it came to the full test: at once, after the cheap test, after the second look
};

std::vector<Thin> THIN;
std::mutex thin_lock;  // guards THIN, which worker threads append to
// Rows that took the cheap test and may keep few pairs, and their number.
Lazy<int32_t> UNSURE;
int64_t unsure;

// The eight bytes of a row from a0 on (its four span ends) as one word.
inline uint64_t ends_of(const Ln& l) {
  uint64_t x;
  memcpy(&x, &l.a0, 8);
  return x;
}

// Appends row l to THIN. fit: its pairs that fit; was: ends_of(l) before the spans were set anew. Thread safe.
inline void thin(const Ln& l, int fit, uint64_t was, int road = 0) {
  static const int far = P("tail.far", 24);  // a single block this long gives two places
  const Blk *b = l.o, *mid = b + (l.no + 1) / 2;
  auto less = [](const Blk& x, const Blk& y) { return x.n < y.n; };
  const Blk *x = std::max_element(b, mid, less), *y = l.no > 1 ? std::max_element(mid, b + l.no, less) : x;
  const bool two = x == y && x->n >= far;
  if (y->n > x->n) std::swap(x, y);
  // The pair q quarters of the way along block k, packed as a | b << 16.
  auto at = [](const Blk* k, int q) { return uint32_t((k->a | k->b << 16) + k->n * q / 4 * 0x10001); };
  std::lock_guard<std::mutex> hold(thin_lock);
  THIN.push_back({int32_t(&l - LN), at(x, two ? 1 : 2), at(y, two ? 3 : 2), (uint16_t)fit, l.len});
  memcpy(THIN.back().was, &was, 8);
  THIN.back().road = road;
}

float OVER, PAST;  // settings geo.over and geo.past, see capped()

// MID: models of the second look for the two sums of own_score(). SPLIT[g][h]: model g (0 s3::M, 1 s3::GEO) restricted
// to the columns without (h = 0) or with (h = 1) the counts; used in lean_own.h.
s3::Model MID[2], SPLIT[2][2];

// Reads the score models and their settings, and splits each model into its count columns and the others.
void final_models() {
  s3::read("score3.bin", s3::M);
  s3::read("geo3.bin", s3::GEO);
  c3::read();
  OVER = P("geo.over", 1.5);  // most that the full sum may exceed the fit-only sum
  for (int g : {0, 1}) {
    const s3::Model& M = g ? s3::GEO : s3::M;
    SPLIT[g][0] = SPLIT[g][1] = M;
    SPLIT[g][0].n = SPLIT[g][1].n = 0;
    SPLIT[g][1].bias = 0;
    for (int i = 0; i < M.n; i++) {
      const int k = M.used[i];
      s3::Model& z = SPLIT[g][k >= s3::TFIT && k <= s3::TCL];
      z.used[z.n++] = k;
    }
  }
  PAST = P("geo.past", 4);  // an excess beyond this is added again
  s3::read("mid3.bin", MID[0]), s3::read("midg.bin", MID[1]);
}

// Fills r with the raw counts of line l as the full test (sift.h) has left it in w, plus the number of blocks of at
// least cpl::MINB pairs, the spans, the chain lengths and the previous score.
inline void raw_of(const Ln& l, const trim3::Work& w, s3::Raw& r) {
  s3::counts(w.c, w.keep, r);
  int k = 0;
  for (const Blk *x = l.o, *e = x + l.no; x < e; x++) k += x->n >= cpl::MINB;
  r.v[s3::W_BLK] = k;
  r.v[s3::W_SPA] = l.a1 - l.a0;
  r.v[s3::W_SPB] = l.b1 - l.b0;
  r.v[s3::W_LA] = C[l.a].Lc;
  r.v[s3::W_LB] = C[l.b].Lc;
  r.v[s3::W_OLD] = l.s;
}

// For sixteen lines (t: their s3::Raw records transposed, one field per vector) computes the count columns x, as
// s3::columns() does, and by[0], by[1]: what these columns add to the two sums of the own score (lean_own.h).
inline void tally(const VI* t, VF* x, VF* by) {
  using namespace s3;
  auto of = [&](int k) { return as_f(t[k]); };
  auto l1 = [](VF v) { return vln(v + vf(1)); };
  const VF one = vf(1);
  x[TFIT] = l1(of(W_FIT));
  x[TOWN] = l1(of(W_OWN));
  x[TTOP] = l1(of(W_TOP));
  x[TLDDT] = vf(.125f) * (of(W_KA) / greater(of(W_NA), one) + of(W_KB) / greater(of(W_NB), one));
  x[TKEPT] = l1(vf(.125f) * (of(W_KA) + of(W_KB)));
  x[TNEAR] = l1(vf(.5f) * (of(W_NA) + of(W_NB)) / of(W_N));
  x[TCS] = of(W_FIT) / lesser(of(W_LA), of(W_LB));
  x[TCL] = of(W_FIT) / greater(of(W_LA), of(W_LB));
  by[0] = eval(SPLIT[0][1], x);
  by[1] = eval(SPLIT[1][1], x);
}

// Collects rows whose new line has passed the full test (sift.h) whole, and stores what its counts add to the two sums
// in the row's memo, sixteen rows at a time. A row must be passed only once.
struct Counted {
  s3::Raw raw[16];
  Ln* of[16];
  int n = 0;

  ~Counted() { out(); }

  void operator()(Ln& l, const trim3::Work& w) {
    s3::counts(w.c, w.keep, raw[n]);
    raw[n].v[s3::W_LA] = C[l.a].Lc;
    raw[n].v[s3::W_LB] = C[l.b].Lc;
    of[n] = &l;
    if (++n == 16) out();
  }

  // Evaluates the collected rows, writes their memos and marks them counted.
  __attribute__((noinline)) void out() {
    if (!n) return;
    VI t[16];
    VF x[s3::NCOL], by[2];
    std::fill(raw + n, raw + 16, raw[0]);
    turn((const VI*)raw, [&](int g, VI v) { t[g] = v; });
    tally(t, x, by);
    for (; n; of[n]->counted = 1) n--, memo(*of[n]).by[0] = by[0][n], memo(*of[n]).by[1] = by[1][n];
  }
};

// Limits the full sum s by the fit-only sum g: at most g + OVER, plus whatever s exceeds g by beyond PAST.
inline VF capped(VF s, VF g) { return lesser(s, g + vf(OVER) + greater(s - g - vf(PAST), vf(0))); }

// Score of sixteen lines from their transposed raw counts t and fit columns f; x receives the columns of score3.h.
inline VF own_score(const VI* t, const Sheet& f, VF* x) {
  s3::columns(t, f, x);
  return capped(x[s3::S3] = s3::eval(s3::M, x), s3::eval(s3::GEO, x));
}

// Second look at the rows in d, which passed the cheap test: estimates both sums of own_score() from the columns of
// that test, of the fit, and the products of head rows along the pairs that stay (mid3.bin, midg.bin). Rows that stay
// under c3::top, and firm rows whose upper estimate reaches c3::high, are settled here; the others are appended to the
// m rows in row[], which take the full test. Returns the new m. steps: scratch for h2::along().
int second_look(Mid& d, int32_t* row, int m, uint32_t* steps) {
  enum { AT = F_QT3 / 16 };  // which sixteen bytes of a row's columns hold the fit

  const int D = h2::M.h.D;
  int firm = 0;
  // Pad the lists so that whole vectors and the prefetch can read past the end.
  d.b.resize(d.b.size() + 32);
  for (auto& x : d.q) std::fill_n(x + d.n, 48, x[d.n - 1]);
  // Prefetches in one burst what the sixteen rows from j on will read, and the head rows at the span ends of the next.
  auto ask = [&](int j) {
    for (int i = j + 16; i < j + 32; i++) {
      const Ln& l = LN[d.q[Mid::ROW][i]];
      line_ahead(HR[l.b] + D * (d.q[Mid::SB][i] & 0xffff));
      line_ahead(HR[l.b] + D * (d.q[Mid::SB][i] >> 16));
    }
    for (int i = j; i < j + 16; i++) {
      const Ln& l = LN[d.q[Mid::ROW][i]];
      cols_ahead(&l - LN);
      for (const Blk *x = &d.b[d.q[Mid::FROM][i]], *e = &d.b[d.q[Mid::TO][i]]; x < e; x++)
        for (int k = 0; k < x->n * D + 63; k += 64)
          line_ahead(HR[l.a] + D * x->a + k), line_ahead(HR[l.b] + D * x->b + k);
    }
  };
  ask(0);
  for (int j = 0; j < d.n; j += 16) {
    const int c = std::min(d.n - j, 16);
    auto q = [&](int g) { return d.q[g] + j; };
    alignas(64) float two[32] = {}, s[16];
    __m128i fit[16];
    VF x[s3::NCOL], y[c3::NCOL];
    Sheet f;
    if (j + 16 < d.n) ask(j + 16);
    // two[2k], two[2k + 1]: the two sums of h2::along() (dot, net) over the kept blocks of row k.
    h2::along(
        c,
        [&](int k) {
          const Ln& l = LN[q(Mid::ROW)[k]];
          return h2::Job{HR[l.a], HR[l.b], &d.b[q(Mid::FROM)[k]], int(q(Mid::TO)[k] - q(Mid::FROM)[k]), two + 2 * k};
        },
        steps);
    // The fit columns of the sixteen rows, transposed into f.
    for (int k = 0; k < 16; k++) fit[k] = _mm512_extracti32x4_epi32(vi(cols_of(q(Mid::ROW)[k]).q), AT);
    rows4(fit, f.x + 4 * AT);
    for (int k = s3::QT3; k <= s3::QPL; k++) x[k] = f(F_QT3 + k - s3::QT3);
    // Both sums enter scaled by 1/sqrt(n) and by 1/n, n being the kept pairs.
    const VF n = vf(vi(q(Mid::LEN))), root = ss_rsq(n), in = vf(1) / n,
             dot = _mm512_permutex2var_ps(vf(two), add(LANE, LANE), vf(two + 16)),
             net = _mm512_permutex2var_ps(vf(two), add(add(LANE, LANE), vi(1)), vf(two + 16));
    y[c3::CHD] = dot * root;
    y[c3::CHM] = dot * in;
    y[c3::CHN] = net * root;
    y[c3::CHO] = net * in;
    // es, eg: estimates of the full and the fit-only sum; z: the estimated score; hi: the estimate used for firm rows.
    const VF es = c3::sum(c3::MID[0], y, c3::CHD, c3::C4, s3::eval(MID[0], x) + vf((float*)q(Mid::S3))),
             eg = s3::eval(MID[1], x) + vf((float*)q(Mid::GEO)), z = capped(es, eg),
             hi = capped(lesser(es + vf(.3f), _mm512_fmadd_ps(es, vf(.65f), vf(4.2f))), eg + vf(.35f));
    y[c3::C4] = greater(z, _mm512_fmadd_ps(z, vf(c3::MID[0].u), vf(c3::MID[0].v)));
    auto may = [&](int bit) { return _mm512_mask_test_epi32_mask(first(c), vi(q(Mid::FIT)), vi(bit)); };
    const __mmask16 sure = _mm512_mask_cmp_ps_mask(may(Mid::FIRM), hi, vf(c3::high), _CMP_GE_OQ),
                    k = _mm512_mask_cmp_ps_mask(may(Mid::UNDER), y[c3::C4], vf(c3::top), _CMP_LT_OQ) | sure;
    squeeze(row + m, first(c) & ~k, vi(q(Mid::ROW)));
    m += __builtin_popcount(first(c) & ~k);
    put(s, _mm512_mask_mov_ps(y[c3::C4], sure, hi));
    firm += __builtin_popcount(sure);
    // Settle the rows of mask k with the estimated score; their dot and net sums go to the memo.
    for (uint32_t g = k; g; g &= g - 1) {
      const int i = __builtin_ctz(g);
      Ln& l = LN[q(Mid::ROW)[i]];
      settle(l, &d.b[q(Mid::FROM)[i]], q(Mid::TO)[i] - q(Mid::FROM)[i], q(Mid::LEN)[i], q(Mid::FIT)[i], q(Mid::SA)[i],
             q(Mid::SB)[i], ((uint32_t*)s)[i]);
      l.summed = 1;
      memcpy(&memo(l), two + 2 * i, 8);
    }
  }
  if (firm)
    limit_note("sure", "% sure lines that one rigid fit holds nearly whole were tested by that fit alone (fin.whole)",
               firm);
  return m;
}

// Tests and scores the rows [from, to), in parallel parts of up to PART rows. A row takes the cheap test (lean_rigid.h,
// second_look()) or the full test (sift.h), which keeps only pairs that hold on the coordinates of both chains. A line
// that keeps nothing gets no = 0 and s = -1e9; the others get w = o, spans, fit count, score and memo. low: least score
// that is tested.
void final_rows(float low, int64_t from, int64_t to) {
  enum { PART = 2048, LANES = 16, AT = F_QT3 / 16 };  // AT: the sixteen bytes of a row's columns with the fit

  enum { AHEAD = 4, MOSTR = 256 };  // prefetch distance in rows; most residues prefetched

  static const float cut = P("fin.cut", -1);  // score from which the full test also cuts a line
  static const int few = P("fin.thin", anch::Par().enough);  // fewer fitting pairs than this: noted in THIN
  const float twin = P("out.twin", -2);  // no out_twins() at or under this score
  const size_t thins = THIN.size();
  if (G.known) heads_for(from, to);
  parallel(to - from, 4 * LANES, PART, [&](int64_t lo, int64_t hi, int) {
    trim3::Work* const tw = PW.t;
    static thread_local Buf b;
    const int most = hi - lo + 5 * LANES & -LANES;
    s3::Raw* raw = b.get<s3::Raw>(2 * most);
    __m128i* fit = (__m128i*)(raw + most);
    int32_t* row = (int32_t*)(fit + most);
    const int64_t at = from + lo, end = from + hi;
    int n = 0;
    static thread_local Mid* mid = new Mid;
    static thread_local Buf hb;
    uint32_t* steps = hb.get<uint32_t>(2 * LANES * h2::LIST);
    // row[0..m): the rows of this part that need the full test.
    int m = cheap_road(at, end, low, inside(), row, *mid);
    const int cheap = m;
    if (mid->n) m = second_look(*mid, row, m, steps);
    if (!m) return;
    std::fill_n(row + m, 3 * LANES, row[m - 1]);
    int summed = 0;
    static_assert(h2::PAIRS == +cpl::CAP && h2::LOT == +LANES, "room");
    // Sums the head products of the rows that passed since the last call; done in groups, apart from the test loop, to
    // keep the code of that loop short.
    auto heads_of = [&] {
      h2::along(n - summed, [&](int k) { return head_job(LN[row[summed + k]], raw[summed + k].v + s3::W_DOT); }, steps);
      summed = n;
    };
    // Per side, the chain and the residue range [lo, hi) that earlier rows have already prefetched.
    struct Has {
      int c, lo, hi;
    } has[2] = {{-1}, {-1}};
    for (int j = 0; j < m; j++) {
      Ln& l = LN[row[j]];
      const Ch &A = C[l.a], &B = C[l.b];
      // Every sixteen rows, prefetch in bursts: the records of the rows two groups ahead, then through them the first
      // coordinates and head rows of the rows one group ahead.
      if (j % LANES == 0) {
        heads_of();
        for (int i = j ? j + 2 * LANES : 0; i < j + 3 * LANES; i++) {
          const int64_t r = row[i];
          const Ln& z = LN[r];
          line_ahead(z.o);
          line_ahead(z.o + 10);
          line_ahead(z.o + z.no);
          line_ahead(C + z.a);
          line_ahead(C + z.b);
          line_ahead(HR + z.b);
          line_ahead(r < NW0 ? (const char*)(FN + r) : (const char*)PKD + KB * (r - NW0));
        }
        for (int i = j ? j + LANES : 0; i < j + 2 * LANES; i++) {
          const Ln& z = LN[row[i]];
          const Blk &x = z.o[0], &y = z.o[z.no - 1];
          const Ch &U = C[z.a], &V = C[z.b];
          const int D = h2::M.h.D;
          line_ahead(U.p.xy + x.a);
          line_ahead(U.p.zw + y.a);
          line_ahead(V.p.xy + x.b);
          line_ahead(V.p.zw + y.b);
          line_ahead(HR[z.a] + D * x.a);
          line_ahead(HR[z.b] + D * x.b);
          line_ahead(HR[z.b] + D * y.b);
        }
      }
      // Prefetch coordinates and head rows over the span of the row AHEAD rows on, except what was already asked for.
      {
        const Ln& z = LN[row[j + AHEAD]];
        const Blk &x = z.o[0], &y = z.o[z.no - 1];
        for (int h : {0, 1}) {
          // rounded to 16; head2.h reads past the last block
          const int c = (&z.a)[h], q = (&x.a)[h] & ~15, e = std::min((&y.a)[h] + y.n + 23 & ~15, q + MOSTR);
          const cpl::Pts& p = C[c].p;
          Has& w = has[h];
          auto ask = [&](int q, int e) {
            for (; q < e; q += 16) line_ahead(p.xy + q), line_ahead(p.zw + q), head_ahead(c, q);
          };
          if (c != w.c || q > w.hi || e < w.lo) ask(q, e), w = {c, q, e};
          else if (__builtin_expect(q < w.lo || e > w.hi, 0))
            ask(q, w.lo), ask(w.hi, e), w = {c, std::min(q, w.lo), std::max(e, w.hi)};
        }
      }
      const float old = l.s + KV * got_of(l);
      // Chains of nearly one sequence: the line is extended along the equal letters before the test.
      if (old > twin && FLO[F_ID] + FSTEP[F_ID] * (uint8_t)l.o.q() >= ALIKE) {
        const Aln x = out_twins(A.u0, B.u0, {(Blk*)&l.o[0], l.no});
        if (x.blk != &l.o[0]) l.o = keep(x.blk, x.nb), l.no = x.nb;
      }
      Blk* o = room(sift::room(A.L));
      // The full test: o receives the blocks that stay.
      const sift::Got g = sift::run(*tw, SP, A.p, B.p, l.o, l.no, o, l.s < cut ? 0 : SP.cut(A.L, B.L));
      const int len = g.n;
      // Nothing stays: the row is never written.
      if (!len) {
        l.no = 0;
        l.s = -1e9f;
        continue;
      }
      if (!g.all) renew(l, o, g.nb, o);  // some pairs were removed: the row takes the kept blocks
      const uint64_t was = ends_of(l);
      l.w = l.o;
      l.nw = l.no;
      spans(l);
      fit_of(l) = g.fit;
      l.path = l.src;
      l.summed = 1;
      l.counted = g.all;
      l.s = old + KC * len / std::max(A.L, B.L);
      if (__builtin_expect(g.fit < few, 0) && row[j] < NL && !G.within(l.a, l.b))
        thin(l, g.fit, was, (j >= mid->full) + (j >= cheap));
      raw_of(l, *tw, raw[n]);
      fit[n] = _mm512_extracti32x4_epi32(vi(cols_of(row[j]).q), AT);
      row[n++] = row[j];
    }
    if (!n) return;
    heads_of();
    std::fill_n(raw + n, +LANES, raw[n - 1]);
    std::fill_n(fit + n, +LANES, fit[n - 1]);
    // Score the n rows that passed, sixteen at a time, and store their sums in the memo for lean_own.h.
    for (int j = 0; j < n; j += LANES) {
      VI t[LANES];
      VF x[s3::NCOL];
      Sheet f;
      alignas(64) float s[LANES];
      const int count = std::min<int>(LANES, n - j);
      turn((const VI*)(raw + j), [&](int g, VI v) { t[g] = v; });
      rows4(fit + j, f.x + 4 * AT);
      put(s, own_score(t, f, x));
      VF by[2];
      tally(t, x, by);
      for (int k = 0; k < count; k++) {
        Ln& l = LN[row[j + k]];
        const float* v = raw[j + k].v;
        l.s = s[k];
        memo(l) = {v[s3::W_DOT], v[s3::W_NET], by[0][k], by[1][k]};
      }
    }
  });
  // The order of the new entries of THIN must not depend on the threads: by PART rows, then by road, then by row.
  auto key = [&](const Thin& t) { return std::tuple((t.row - from) / PART, t.road, t.row); };
  std::sort(THIN.begin() + thins, THIN.end(), [&](const Thin& a, const Thin& b) { return key(a) < key(b); });
  // Parts that a fault has ended were not tested: none of their rows is written.
  for (int k = 0; k < lost_n; k++)
    for (int64_t i = from + lost_at[k]; i < from + lost_to[k]; i++) LN[i].no = 0, LN[i].s = -1e9f;
}
}

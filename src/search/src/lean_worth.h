// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_worth.h: part of lean.cpp; chooses which rows (candidate pairs with their lines) get polish, the refinement of
// an alignment on the coordinates, and how much.
// Every row without polish gets a pay: the expected gain of polishing it, held as two log-scaled bytes at the reference
// price PRICE. A step (struct Asked) collects the rows whose pay passes a minimum, raises its price where the estimated
// cost exceeds an allowance or a cap, lets the nets of gate.h pick a tier for each row, and hands the chosen rows to
// polish_all().
// Rows are handled sixteen at a time, one row a vector lane, on their transposed head words (HEAD_AT, lean_head.h).

#pragma once
#include "lean.h"
#include "lean_pol.h"
#include "worth.h"
#include "lean_head.h"

namespace {
// Calls fn(rows, n, heads) for the rows LN[from, to) in groups of n <= 16; heads holds the head words of the group,
// transposed so that each vector has one word of all rows.
template <class Fn> void sheets(int64_t from, int64_t to, Fn fn) {
  for (int64_t i = from; i < to; i += 16) {
    const int n = std::min<int64_t>(to - i, 16);
    VI h[16];
    heads(LN + i, n, h);
    fn(LN + i, n, h);
  }
}

// The lanes of `in` where x >= y.
inline __mmask16 from_on(__mmask16 in, VF x, float y) { return _mm512_mask_cmp_ps_mask(in, x, vf(y), _CMP_GE_OQ); }

constexpr float PRICE = .01f;  // reference price at which pay bytes are stored
uint8_t* KIN;  // by row: ln(1 + family evidence) in KINS steps (lean_evid.h), or null

enum { KINS = 64 };  // steps of a KIN byte per unit

// The pay of sixteen rows for polish at `step`, at PRICE: byte 0 for the chance that the pair counts as related, byte 1
// for the value of its line. s: score; v: features of the rows (like, family, host); few: a factor on the pay; kin:
// bytes of KIN or null; far: the weight of very long chains from ramp().
inline VI pays(VF s, int step, const Look& v, VF few, const uint8_t* kin, VF far) {
  // ln of the pay per unit of far: count byte, value byte
  static const float lc = P("lg.count", 1), lv = P("lg.value", 0);
  // Coefficients of the chance without family evidence (a[step], b, c, d) and with it (ka[step], kb, kc, kd, kk);
  // pay.id lowers it with v.like. The others weigh the terms of the two bytes below.
  static const float b = P("pay.b", .7), c = P("pay.c", .3), d = P("pay.d", -.4), ki = P("pay.id", 3.8),
                     a[] = {(float)P("pay.a0", -1.15), (float)P("pay.a1", -1.15), (float)P("pay.a2", -.72)},
                     top = P("pay.top", 1), at = P("pay.at", 2), kv = P("pay.v", 2), kn = P("pay.vn", .5),
                     ks = P("pay.step", 2.5), as = P("pay.sure", 3), kh = P("pay.ins", .7), kb = P("pay.kb", .3),
                     kc = P("pay.kc", .1), kd = P("pay.kd", -.25), kk = P("pay.k", 1.4),
                     ka[] = {0, (float)P("pay.k1", -2.95), (float)P("pay.k2", -2.6)};
  // Piecewise linear in the score, with changes of slope at 1 and 4.
  auto knees = [&](float a, float b, float c, float d) {
    return vf(a) + vf(b) * lesser(s, vf(1)) + vf(c) * greater(s - vf(1), vf(0)) + vf(d) * greater(s - vf(4), vf(0));
  };
  // The chance that the pair counts as related, a logistic curve, in units of PRICE.
  const VF p = few * vf(1 / PRICE) *
               vsigm((kin ? knees(ka[step], kb, kc, kd) +
                                vf(kk / KINS) * vf(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)kin)))
                          : knees(a[step], b, c, d)) -
                     vf(ki) * v.like);
  // pay falls by pay.fam per unit of v.family (ln of its size) above pay.many
  static const float kf = P("pay.fam", 0), many = P("pay.many", 4);
  // Byte 0 pays up to pay.top times more for scores above pay.at. Byte 1 rises with v.host (a likely insert), falls
  // with the family and, before the walk (W_FIRST), adds what a sure line is worth as a step for others.
  return _mm512_or_si512(
      pay_byte(p * exq(vf(lc) * far + vf(-kf) * greater(v.family - vf(many), vf(0))) *
               (vf(1) + vf(top) * vsigm(s - vf(at)))),
      _mm512_slli_epi32(pay_byte(vf(kv) * p * exq(vf(lv) * far + vf(kh) * v.host - vf(kn) * v.family) +
                                 (step == W_FIRST ? few * vf(ks / PRICE) * vsigm(s - vf(as)) : vf(0))),
                        8));
}

// Visits those of the rows [lo, hi) that `step` may polish: no polish yet and a score of at least `from`. Call after
// crowds(). fn(rows, mask of such rows, their lots, second chains, pay at PRICE). Only W_FIRST also takes rows within
// one folder.
template <class Fn> void asks(int step, float from, int64_t lo, int64_t hi, Fn fn) {
  sheets(lo, hi, [&](Ln* l, int n, const VI* h) {
    const VF s = as_f(h[HEAD_AT(s)]);
    const __mmask16 out = across(h[HEAD_AT(a)], h[HEAD_AT(b)]),
                    on = from_on(_mm512_mask_testn_epi32_mask(first(n), h[HEAD_AT(got)], vi(0xff << HEAD_BIT(got))), s,
                                 from) &
                         (step == W_FIRST ? 0xffff : out);
    if (!on) return;
    // Factors on the pay of a first polish: for a row marked SPARE, and for a row within one folder of two.
    static const float spare = P("tw.k", .2), inside = P("x.first", 1);
    VF few = vf(1);
    if (step == W_FIRST)
      few = _mm512_mask_mov_ps(few, ~out, vf(inside)),
      few = _mm512_mask_mul_ps(few, _mm512_test_epi32_mask(h[HEAD_AT(round)], vi(SPARE << HEAD_BIT(round))), few,
                               vf(spare));
    const Look v = look(h);
    fn(l, on, add(pick(D.lot, h[HEAD_AT(a)]), pick(D.lot, h[HEAD_AT(b)])), h[HEAD_AT(b)],
       pays(s, step, v, few, KIN ? KIN + (l - LN) : nullptr, ramp(h[HEAD_AT(a)], h[HEAD_AT(b)])));
  });
}

// The lowest score of a line that is written.
inline float least() { return P("ln.low", -6); }

// The rows that one step may polish, kept as parallel columns, and the price of the step. Use: take(), cap(), pass(),
// tell().
struct Asked {
  const int step;
  int by;  // shift of the pay bytes for the price, see steps()
  const size_t R = NL + 48;  // capacity of a column: all rows plus vector slack
  size_t m = 0;  // rows taken so far

  enum { COLS = 4, SHARE = 2048, GATES = 512 };  // columns; rows that a thread takes at a time to price, to gate

  Lazy<int32_t> mem[COLS], u, ub, up;  // u, ub, up: rows chosen by pass(), (b << 4) + tier, pay
  int32_t *row, *lot, *b, *pay;  // columns: row index, lot, second chain, pay at PRICE

  // A price as a shift of the pay bytes, which hold 16 steps per unit of ln: positive for a price under PRICE.
  static int steps(float price) { return std::clamp<int>(lrintf(-16 * ln(price / PRICE)), -255, 255); }

  Asked(int s, float price) : step(s), by(steps(price)) {
    for (auto& x : mem) x.start(R);
    row = mem[0].p;
    lot = mem[1].p;
    b = mem[2].p;
    pay = mem[3].p;
  }

  // Pay bytes at PRICE converted to the price of this step, by saturating addition or subtraction.
  VI priced(VI pay) const {
    return by < 0 ? _mm512_subs_epu8(pay, _mm512_set1_epi8(-by)) : _mm512_adds_epu8(pay, _mm512_set1_epi8(by));
  }

  // The lanes of `on` whose two pay bytes together are worth at least gate.low microseconds; under that no step pays.
  static __mmask16 may(__mmask16 on, VI pay) {
    static const float least = P("gate.low", 4);
    return from_on(on, paid(_mm512_and_si512(pay, vi(255))) + paid(_mm512_srli_epi32(vlow(pay), 8)), least);
  }

  // For the stretches [from, to) of sixteen chains c: the first likely domain (Dun) that overlaps the stretch by at
  // least the share PP.t.holds of it, as gate::box() does. u[0..3] get its s, n, small, large in the lanes that have
  // one, which are returned; other lanes of u stay.
  static __mmask16 unit(VI c, VI from, VI to, VI* u) {
    alignas(64) int32_t at[16];
    VI r[16], x[16];
    __mmask16 has = 0, open = -1;
    put(at, c);
#if SS_NARROW
    const VI need = _mm512_cvttps_epi32(vf(PP.t.holds) * vf(sub(to, from)));
    alignas(64) uint32_t by[16];
    put(by, _mm512_slli_epi32(c, 6));
    // by[k]: byte offset of the first four units of chain k in U4 (64 bytes a chain).
    asm("" : "+m"(by));
    open = 0;
    // The same search as in the branch below, eight lanes a vector.
    V8_ALL (h, 2) {
      using namespace v8;
      auto of = [&](VI z) { return h ? _mm512_extracti64x4_epi64(z, 1) : _mm512_castsi512_si256(z); };
      Y left = all(-1), got = nil(), v[4];
      V8_ALL (i, 4) v[i] = of(u[i]);
      V8_ALL (g, 4) {
        Y y[4];
        four8([&](int k) { return (const char*)(U4 + g) + by[8 * h + k]; }, y);
        left = but(left, same(y[1], nil()));
        const Y m = but(left, over(of(need), v8::sub(v8::least(of(to), v8::add(y[0], y[1])), most(of(from), y[0]))));
        got = any(got, m);
        left = but(left, m);
        V8_ALL (i, 4) v[i] = v8::pick(m, y[i], v[i]);
      }
      V8_ALL (i, 4) st((char*)(u + i) + 32 * h, v[i]);
      has |= bits(got) << 8 * h;
      open |= bits(left) << 8 * h;
    }
#else
    // Load the first four units of each chain and transpose: x[4 g + i] is field i of unit g. A unit with n = 0 ends a
    // list.
    for (int k = 0; k < 16; k++) r[k] = vi(U4 + 4 * at[k]);
    const VI need = _mm512_cvttps_epi32(vf(PP.t.holds) * vf(sub(to, from)));
    turn(r, [&](int g, VI v) { x[g] = v; });
    for (int g = 0; g < 16; g += 4) {
      open = _mm512_mask_test_epi32_mask(open, x[g + 1], x[g + 1]);
      const __mmask16 m =
          _mm512_mask_cmpge_epi32_mask(open, sub(lesser(to, add(x[g], x[g + 1])), greater(from, x[g])), need);
      has |= m;
      open &= ~m;
      for (int i = 0; i < 4; i++) u[i] = _mm512_mask_mov_epi32(u[i], m, x[g + i]);
    }
#endif
    // Rare: lanes whose first four units do not match and whose list goes on are searched one by one.
    if (__builtin_expect(open, 0)) {
      alignas(64) int32_t y[3][16];
      put(y[0], from);
      put(y[1], to);
      put(y[2], need);
      for (uint32_t z = mask_bits(open); z; z &= z - 1) {
        const int k = __builtin_ctz(z);
        const Dun* q = PT[at[k]].un + 4;
        while (q->n && std::min<int>(y[1][k], q->s + q->n) - std::max<int>(y[0][k], q->s) < y[2][k]) q++;
        if (q->n) {
          has |= 1 << k;
          for (int i = 0; i < 4; i++) u[i] = _mm512_mask_mov_epi32(u[i], 1 << k, vi(((const int*)q)[i]));
        }
      }
    }
    return has;
  }

  // Lets the net of gate.h choose the polish tier of the rows row[0..16) given their priced pay; returns the tier, -1
  // for no polish, and in cost the estimated microseconds. row[16..32) must hold valid row indices: they are
  // prefetched. loose: as in gate::choose().
  static VI gated(const int32_t* row, VI pay, VF& cost, VF* loose = nullptr) {
    // gate.toll: microseconds per aligned pair by which the last test of a polished line costs more (lean_rigid.h),
    // charged to rows that score under gate.under.
    static const float toll = P("gate.toll", .006), under = P("gate.under", -2);
    VI h[16], r[16], a[4] = {}, b[4] = {};
    VF x[gate::NX];
#if SS_NARROW
    for (int k = 0; k < 16; k++) line_ahead(LN + row[k + 16]);
    turned<3>([&](int k) { return LN + row[k]; }, h);
#else
    for (int k = 0; k < 16; k++) r[k] = vi(LN + row[k]), line_ahead(LN + row[k + 16]);
    turn(r, [&](int g, VI v) { h[g] = v; });
#endif
    // [a0, a1) and [b0, b1): the stretches of the two chains that the line spans.
    const VI a0 = vlow(h[HEAD_AT(a0)]), a1 = vhigh(h[HEAD_AT(a0)]), b0 = vlow(h[HEAD_AT(b0)]),
             b1 = vhigh(h[HEAD_AT(b0)]), by = vi(255), w = h[HEAD_AT(w) + 1], o = h[HEAD_AT(o) + 1];
    // has: both stretches lie on a likely domain; less: that of a is the shorter; part: the line reaches beyond a
    // domain.
    const __mmask16 has = unit(h[HEAD_AT(a)], a0, a1, a) & unit(h[HEAD_AT(b)], b0, b1, b),
                    less = _mm512_cmplt_epu32_mask(a[1], b[1]),
                    part = has & (_mm512_cmplt_epi32_mask(a0, a[0]) | _mm512_cmpgt_epi32_mask(a1, add(a[0], a[1])) |
                                  _mm512_cmplt_epi32_mask(b0, b[0]) | _mm512_cmpgt_epi32_mask(b1, add(b[0], b[1])));
    const VF la = pick(D.L, h[HEAD_AT(a)]), lb = pick(D.L, h[HEAD_AT(b)]), lo = lesser(la, lb),
             n = vf(vhigh(h[HEAD_AT(len)])), s = as_f(h[HEAD_AT(s)]),
             q = of_bytes(F_QT3, _mm512_and_si512(vhigh(w), by)),
             us[2] = {paid(_mm512_and_si512(pay, by)), paid(_mm512_srli_epi32(vlow(pay), 8))};
    gate::inputs({lo,
                  greater(la, lb),
                  _mm512_mask_mov_ps(lo, has, vf(lesser(a[1], b[1]))),
                  _mm512_maskz_mov_ps(has, vf(1)),
                  _mm512_mask3_fmadd_ps(vf(PP.t.odds),
                                        _mm512_mask_blend_ps(less, as_f(b[2]) * as_f(a[3]), as_f(a[2]) * as_f(b[3])),
                                        vf(1e-3f), has),
                  _mm512_maskz_mov_ps(part, vf(1)),
                  vf(1) + vf(lesser(a0, b0)) + lesser(la - vf(a1), lb - vf(b1)),
                  vf(lesser(sub(a1, a0), sub(b1, b0))),
                  n,
                  vf(vlow(h[HEAD_AT(nw)])),
                  s,
                  vf(_mm512_and_si512(h[HEAD_AT(src)], by)),
                  vexp(q) - vf(1),
                  q,
                  of_bytes(F_QTS, _mm512_srli_epi32(w, 24)),
                  of_bytes(F_ID, _mm512_and_si512(vhigh(o), by)),
                  of_bytes(F_PL, _mm512_srli_epi32(o, 24)),
                  {us[0], us[1]}},
                 x);
    return sub(gate::choose(*GT.net, x, us, n,
                            _mm512_maskz_mul_ps(_mm512_cmp_ps_mask(s, vf(under), _CMP_LT_OQ), vf(toll), n), cost,
                            loose),
               vi(1));
  }

  // Fills the columns with the rows that score at least `from` and whose pay at the current price passes may(). W_LAST
  // takes the rows from ND on first, as W_COMP.
  void take(float from) {
    auto rows = [&](int step, int64_t lo, int64_t hi) {
      m = in_order(
          lo, hi, SHARE, m,
          [&](size_t n) {
            for (auto& x : mem) x.upto(n + 48);  // room for a whole vector store and rows read ahead
          },
          [&](int64_t lo, int64_t hi, size_t at, int) {
            asks(step, from, lo, hi, [&](Ln* l, __mmask16 on, VI n, VI to, VI y) {
              on = may(on, priced(y));
              squeeze(row + at, on, add(vi(l - LN), LANE));
              squeeze(lot + at, on, n);
              squeeze(b + at, on, to);
              squeeze(pay + at, on, y);
              at += __builtin_popcount(on);
            });
            return at;
          },
          [&](size_t to, size_t at, size_t n) {
            for (auto& x : mem) memmove(&x[to], &x[at], 4 * n);
          });
    };
    if (step == W_LAST && ND) rows(W_COMP, ND, NL);
    rows(step, 0, step == W_LAST && ND ? ND : NL);
  }

  // fn(i, mask of valid lanes) over [from, to) in steps of sixteen.
  template <class Fn> void each(size_t from, size_t to, Fn fn) {
    for (size_t i = from; i < to; i += 16) fn(i, first(std::min<size_t>(to - i, 16)));
  }

  // Two prices and a cap. The cost of all rows is estimated by gated() on a sample. If it exceeds the allowance `room`
  // (microseconds), the price rises until it fits, at most to `high`; if it still exceeds `most`, it rises further
  // until that holds. spent, what: the texts of the limit notes.
  void cap(float high, double room, const char* spent, double most, const char* what) {
    const int low = by, top = std::min(by, steps(high));
    if (low == top && m * P("gate.dear", 40) <= most) return;  // gate.dear: upper bound on microseconds a row
    // About gate.sample rows are drawn by their lot, so that the presence of one row does not change the draw of
    // others.
    const double share = std::min(1., P("gate.sample", 4096) / (m + 1.));
    Lazy<int32_t> r(m + 48), p(m + 48);
    size_t n = 0;
    each(0, m, [&](size_t i, __mmask16 on) {
      on = _mm512_mask_cmplt_epu32_mask(on, vi(lot + i), vi(uint32_t(share * UINT32_MAX)));
      r.upto(n + 48);
      p.upto(n + 48);
      squeeze(&r[n], on, vi(row + i));
      squeeze(&p[n], on, vi(pay + i));
      n += __builtin_popcount(on);
    });
    if (!n) return;
    std::fill_n(&r[n], 32, r[0]);  // valid indices for the prefetch of gated()
    // Estimated microseconds of all rows at the price shift `at`; leaves by = at. The sums of sixteen are added in order.
    // With off, the estimate may be off by the sum of what off receives.
    std::vector<float> part((n + 15) / 16);
    auto takes = [&](int at, float* off = nullptr) {
      by = at;
      parallel_all(n, GATES, GATES, [&](int64_t lo, int64_t hi, int) {
        each(lo, hi, [&](size_t i, __mmask16 on) {
          const VI y = priced(vi(&p[i]));
          VF c, loose;
          part[i / 16] = 0;
          if ((on = may(on, y))) {
            on = _mm512_mask_cmpge_epi32_mask(on, gated(&r[i], y, c, off ? &loose : nullptr), vi(0));
            part[i / 16] = _mm512_mask_reduce_add_ps(on, c);
            if (off) off[i / 16] = _mm512_mask_reduce_add_ps(on, loose);
          }
        });
      });
      return std::accumulate(part.begin(), part.end(), 0.) / share;
    };
    // -1 or 1 if a quicker estimate shows that takes(at) lies under or over x, else 0.
    auto side = [&](int at, double x) {
#ifdef S128_SSE2
      std::vector<float> off(part.size());
      const double us = takes(at, off.data()), doubt = std::accumulate(off.begin(), off.end(), 0.) / share;
      return (us - doubt > x) - (us + doubt < x);
#else
      return 0;
#endif
    };
    // Bisection between the shifts lo (fits) and hi (does not): sets by to the lowest price whose cost is within room.
    auto fit = [&](double room, int lo, int hi) {
      while (hi - lo > 1) {
        const int k = lo + hi >> 1;
        const int s = side(k, room);
        ((s ? s < 0 : takes(k) <= room) ? lo : hi) = k;
      }
      by = lo;
    };
    if (side(low, top < low ? std::min(room, most) : most) < 0) return;
    const double all = takes(low);
    double now = all;
    if (top < low && all > room) {
      if (side(top, room) < 0 || (now = takes(top)) < room) fit(now = room, top, low);
      limit_note("price", spent, now, all);
    }
    if (now > most) fit(most, -255, by), limit_note("work", what, m), work_left(1 - most / now);
  }

  // The rows [lo, hi) of the columns get the tier that earns most beyond its cost; those that got one are written to u,
  // ub, up from place g on. Returns their end.
  size_t choose(size_t lo, size_t hi, size_t g) {
    enum { WAIT = 48 };

    // Rows that passed may() wait here, so that gated() always sees the sixteen rows that follow and can prefetch them.
    alignas(64) int32_t q[COLS][WAIT + 16] = {};
    int nq = 0;
    // Gates the first c <= 16 waiting rows, appends the chosen ones in the layout that polish_all() reads, and moves
    // the queue down by sixteen.
    auto gate = [&](int c) {
      VF us, loose;
      const VI tier = gated(q[0], vi(q[3]), us, &loose);
      const __mmask16 on = _mm512_mask_cmpge_epi32_mask(first(c), tier, vi(0));
      squeeze(&u[g], on, vi(q[0]));
      squeeze(&ub[g], on, add(_mm512_slli_epi32(vi(q[2]), 4), tier));
      squeeze(&up[g], on, vi(q[3]));
      g += __builtin_popcount(on);
      for (auto& x : q)
        for (int k = 0; k < WAIT; k += 16) put(x + k, vi(x + k + 16));
      nq -= c;
    };
    each(lo, hi, [&](size_t i, __mmask16 on) {
      const VI y = priced(vi(pay + i));
      on = may(on, y);
      squeeze(q[0] + nq, on, vi(row + i));
      squeeze(q[2] + nq, on, vi(b + i));
      squeeze(q[3] + nq, on, y);
      if ((nq += __builtin_popcount(on)) >= WAIT - 16) gate(16);
    });
    while (nq) gate(std::min(nq, 16));
    return g;
  }

  // Polishes the rows that get a tier.
  void pass() {
    for (auto* x : {&u, &ub, &up}) x->start(m + 16);
    const size_t g = in_order(
        0, m, GATES, 0,
        [&](size_t n) {
          for (auto* x : {&u, &ub, &up}) x->upto(n + 16);
        },
        [&](int64_t lo, int64_t hi, size_t at, int) { return choose(lo, hi, at); },
        [&](size_t to, size_t at, size_t n) {
          for (auto* x : {&u, &ub, &up}) memmove(x->p + to, x->p + at, 4 * n);
        });
    polish_all(u.p, (uint32_t*)ub.p, (uint32_t*)up.p, g);
    stage_items(g);
  }
};


// Before the walk: the direct rows that gain most by polish get it at once, so that the walk builds on better lines.
void polish_first() {
  Asked q(W_FIRST, P("first.price", .01));  // price of a microsecond in related pairs; lower polishes more
  crowds();
  q.take(P("first.low", -2.2));  // lowest score of a row that may get the first polish
  q.cap(P("first.high", .01), room_of("first.room", 1),
        "the first polish got % of the % microseconds that its lowest price asks: its allowance (first.room) was spent",
        cap_of("first.cap", 1),
        "the first polish that % lines could take was over its cap (first.cap): those that gain most got it");
  early = true;
  q.pass();
  early = false;
  // From here on the wide jump of the polish searches less far.
  PP.f.reach = P("fl.reach", 96);
  PP.f.reachb = P("fl.reachb", 192);
  PP.f.need = P("fl.need", 128);
}

// After the last score: polish for the rows that have none yet. Returns the lowest score that is written.
float polish_last() {
  Asked q(W_LAST, P("last.price", .01));
  const float low = least();
  crowds();
  q.take(low);
  q.cap(P("last.high", .01), room_of("last.room", 1),
        "the last polish got % of the % microseconds that its lowest price asks: its allowance (last.room) was spent",
        cap_of("last.cap", 1),
        "the last polish that % lines could take was over its cap (last.cap): those that gain most got it");
  q.pass();
  return low;
}

}

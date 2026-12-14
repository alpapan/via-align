// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_own.h: part of lean.cpp; computes the own score of a pair, the fifth field of an output line.
// The score depends only on the two chains and the printed blocks, not on how the line was found, the setting, the
// mode, other lines or the order of the work. It uses the kernels and weights of the last test (fit16.h, head2.h,
// cnt.h, score3.h).
// Every line is first put into one canonical form: blocks under four pairs are not read, adjacent blocks without a gap
// are merged, and the shorter chain is laid on the longer one (for equal lengths, the chain whose letters, points or
// block positions come first).
// The rigid superposition also reads a few pairs along each block into the gaps. Lines whose sums are low or high are
// not counted couple by couple; the contribution of the counts is estimated instead.

#pragma once
#include "lean_link.h"
#include "db.h"

namespace {
namespace own {
// FILL: pairs read into a gap from either side of a block; MOST: most pairs of a line that are scored; PART: lines
// handled together (sorted by length); LANES: lines per vector; BINS: length bins of that sort.
enum { FILL = 4, MOST = fit16::MOST, PART = 8192, LANES = 16, BINS = 256, FINE = BINS - fit16::Par::KINDS };

// One line to be scored: the two chains in the forms that the kernels read, and its blocks.
struct Ask {
  const Fat *A, *B;  // the two chains (residue records, length)
  const cpl::Pts *pa, *pb;  // their points for the counts of couples (cpl.h)
  const int8_t *ha, *hb;  // their rows for the sums of head2.h
  const Blk* b;
  int nb;
  bool bare, summed, counted;  // summed, counted: same meaning as the fields of Ln
};

// Per-line numbers: n pairs, nb blocks; then the stretches (wide, slim), the residues kept (lo, hi) and the two sums of
// head2.h (dot, net).
struct alignas(32) Rec {
  float n, nb, wide, slim, lo, hi, dot, net;
};

constexpr float UNCOUNTED = 1e30f;  // marks a sum without counts; larger than any real sum

// Feature columns added behind those of score3.h: CS, CL = pairs over either chain length; LF = ln(1 + pairs that the
// fit has read); NX = number of columns in all.
enum { CS = s3::NCOL, CL, LF, NX };

// Linear estimate of what the counts of couples would add to either of the two sums: w[k][0] is the constant, w[k][i +
// 1] the weight of column col[i].
struct Guess {
  int col[9];
  float w[2][10];
};

// The estimates for lines with low sums (LOW) and with high sums (HIGH), which are not counted couple by couple. In
// each, the first row of weights serves the first sum, the second the sum of geometry.
constexpr Guess LOW = {{s3::QT3, s3::QTS, s3::QT8, s3::TBLK, LF, CL, s3::QGA, s3::TGAP, s3::QNB},
                       {{-1.481, 4.09, 1.206, -4.906, 3.092, 2.077, .977, -.215, .568, .106},
                        {-2.44, 4.209, 1.491, -4.796, 3.878, 2.24, 1.13, -.228, .745, .156}}},
                HIGH = {{s3::QGN, CL, s3::QTL, CS, s3::QGA, s3::QIDN, s3::QTS, s3::TBLK, LF},
                        {{.327, .811, .831, .194, 2.134, -.219, 1.603, -1.711, -3.654, .323},
                         {.209, .817, .871, .38, 2.422, -.231, 1.452, -1.787, -3.816, .587}}};

// Settings of the own score: parameters of the rigid fit, clamping ranges of the feature columns, thresholds and the
// final scale. Built once, see par().
struct Par {
  fit16::Par fit;
  float lo[NX], hi[NX];  // range to which each column is clamped
  // Sums between own.from and own.upto are counted couple by couple; own.wide is the width over which the count takes
  // over from the estimate.
  const float from = P("own.from", -3), upto = P("own.upto", 4), wide = P("own.wide", .5);
  // Final scale, see scale(): offset own.zero; below own.knee, down to own.foot, the score is lowered by own.more per
  // unit.
  const float zero = P("own.zero", -.1), knee = P("own.knee", 2), more = P("own.more", .12), foot = P("own.foot", -3.5);

  Par() : fit(FP) {
    fit.starts = 3;
    fit.steps = 1;
    fit.most = 16;
    fit.look = 8;
    fit.kinds(P("own.grow", 304), 0);  // own.grow sets how the length kinds of the fit grow
    std::copy_n(s3::M.lo, s3::NCOL, lo);
    std::copy_n(s3::M.hi, s3::NCOL, hi);
    // Ranges of the added columns: the shares lie in 0..1, LF takes the range of column TN.
    lo[CS] = lo[CL] = 0;
    hi[CS] = hi[CL] = 1;
    lo[LF] = lo[s3::TN];
    hi[LF] = hi[s3::TN];
  }

  // Evaluates estimate g for sum k (0 or 1) on the columns x, one line per lane; each column is clamped to its range.
  VF guess(const Guess& g, int k, const VF* x) const {
    VF s = vf(g.w[k][0]);
    for (int i = 0; i < 9; i++)
      s = _mm512_fmadd_ps(lesser(greater(x[g.col[i]], vf(lo[g.col[i]])), vf(hi[g.col[i]])), vf(g.w[k][i + 1]), s);
    return s;
  }

  // Maps a raw sum to the printed scale: adds zero, then adds more * clamp(s - knee, foot - knee, 0), which lowers weak
  // lines.
  VF scale(VF s) const {
    s = s + vf(zero);
    return _mm512_fmadd_ps(greater(lesser(s - vf(knee), vf(0)), vf(foot - knee)), vf(more), s);
  }
};

inline const Par& par() {
  static const Par p;
  return p;
}

// The score rounded to four decimals, as a reader of the output list finds it.
inline VF printed(VF s) { return vf(_mm512_cvtps_epi32(s * vf(1e4f))) / vf(1e4f); }

// For chains of equal length: true if B is to be laid on A. Decided by the first difference in the letters, then in the
// points, then in the positions of the blocks that are read.
inline bool turned(const Ask& q) {
  const fit16::Res *a = q.A->r, *b = q.B->r;
  for (int i = 0; i < q.A->L; i++)
    if (const int d = (a[i].c & 0xf8) - (b[i].c & 0xf8)) return d > 0;  // 0xf8: the bits of c that hold the letter
  for (int i = 0; i < q.A->L; i++)
    if (const int d = memcmp(a + i, b + i, 6)) return d > 0;  // the first 6 bytes of a Res are its point
  for (int k = 0; k < q.nb; k++)
    if (q.b[k].n >= cpl::MINB && q.b[k].a != q.b[k].b) return q.b[k].a > q.b[k].b;
  return false;
}

// Writes the canonical form of blocks b[0..nb) to o and returns their number: blocks under cpl::MINB pairs are dropped,
// and a kept block that continues the previous kept one without a gap is merged into it.
inline int plain(const Blk* b, int nb, Blk* o) {
  int k = 0;
  for (const Blk* e = b + nb; b < e; b++)
    if (b->n >= cpl::MINB) {
      if (k && o[k - 1].a + o[k - 1].n == b->a && o[k - 1].b + o[k - 1].n == b->b) o[k - 1].n += b->n;
      else o[k++] = *b;
    }
  return k;
}

// For a line of n > MOST pairs: cuts the blocks in place to the middle MOST pairs, drops remnants under cpl::MINB
// pairs, notes the limit, and returns the new number of blocks.
inline int middle(Blk* b, int nb, int n) {
  int skip = n - MOST + 1 >> 1, left = MOST, k = 0;
  for (int j = 0; j < nb; j++) {
    const int d = std::min<int>(skip, b[j].n), c = std::min(b[j].n - d, left);
    skip -= d;
    left -= c;
    if (c >= cpl::MINB) b[k++] = {uint16_t(b[j].a + d), uint16_t(b[j].b + d), uint16_t(c)};
  }
  limit_note("room", "% lines were scored by their middle part alone (lean_own.h)");
  return k;
}

// Per-thread working memory of score(), for up to PART lines at a time. All the pointer members are carved from the
// single buffer b by open().
struct Mine {
  fit16::Work w;
  trim3::Work t;
  uint32_t steps[2 * LANES * h2::LIST];
  Buf b;
  bool busy;  // true once open() has run
  fit16::Job *one, *job;
  Ask* q;
  Rec* r;
  Memo* had;
  int32_t *of, *wait;
  float *s[4], *id;
  uint8_t* cls;

  // Lays out the arrays for m lines. From the second call on the marks of the test's scratch are cleared first, since
  // lines dropped by a fault may have left them set.
  void open(int m) {
    if (std::exchange(busy, true)) memset(t.g.mark, 0, sizeof t.g.mark), memset(t.c.row, 0, sizeof t.c.row);
    // n: m plus room for two vectors, rounded up to 16; most: also a vector of padding for every length kind.
    const size_t n = m + 2 * LANES + 15 & ~15, most = n + LANES * fit16::Par::KINDS;
    char* p =
        b.get<char>(n * (sizeof *one + sizeof *q + sizeof *r + sizeof *had + 4 * 6 + 1) + most * (sizeof *job + 4));
    auto take = [&](auto*& x, size_t n) {
      x = (std::remove_reference_t<decltype(x)>)p;
      p += n * sizeof *x;
    };
    take(job, most);
    take(one, n);
    take(r, n);
    take(q, n);
    take(had, n);
    take(of, most);
    take(wait, n);
    for (auto& x : s) take(x, n);
    take(id, n);
    take(cls, n);
  }

  // The calling thread's instance, made at first use and never freed.
  static Mine& get() {
    static thread_local Mine* const z = new Mine();
    return *z;
  }
};

// Computes the own score of m <= PART lines on the calling thread. ask(k, q, had) fills the request and the saved sums
// (Memo) of line k; odd(k, blocks, n) reports that line k was not in canonical form (a block under MINB pairs, or two
// blocks without a gap) and hands over the canonical blocks, n may be 0; give(k, score, share of identical letters)
// delivers the result. Steps: extended blocks, products of head2.h, rigid fits sixteen at a time, then counts couple by
// couple for the lines whose estimates lie between own.from and own.upto.
template <class A, class O, class Gv> void score(int m, A ask, O odd, Gv give) {
  using namespace fit16;
  using s3::Raw;
  const Par& P = par();
  Mine& z = Mine::get();
  static thread_local Buf room;
  size_t all = 64;  // blocks of all lines, plus spare ones read past the last
  int at[BINS] = {}, n = 0, waits = 0, sums = 0;
  z.open(m);
  for (int k = 0; k < m; k++) ask(k, z.q[k], z.had[k]), all += z.q[k].nb;
  Blk* o = room.get<Blk>(4 * all);
  // Step 1: copy the blocks of each line to o, shorter chain first, each block extended by up to FILL pairs into the
  // gaps beside it. A Blk is handled as a qword: a in bits 0-15, b in 16-31, n in 32-47; adding k * 0x10001 moves a and
  // b by k.
  for (int k = 0; k < m; k++) {
    {
      const Ask& y = z.q[std::min(k + 12, m - 1)];  // prefetch for the line 12 ahead
      line_ahead(y.b);
      line_ahead(y.b + y.nb);
      line_ahead(y.B);
    }
    Ask& q = z.q[k];
    int turn, len, all, may = FILL;  // len: aligned pairs; all: with extensions; may: most a side
    uint64_t x;
    uint32_t first, end;
    for (;;) {
      // turn = 1: B is laid on A, so a and b are exchanged in the copy (B is the shorter chain; equal lengths:
      // turned()).
      turn = __builtin_expect(q.A->L == q.B->L, 0) ? turned(q) : q.A->L > q.B->L;
      memcpy(&x, q.b, 8);
      first = x;
      len = all = x >> 32 & 0xffff;
      end = first + len * 0x10001;
      bool bad = len < MINB;
      uint32_t at = first;
      int n = len;
      // Stores the running block (start at, n + up pairs) as o[j], with the halves of `at` exchanged if turn is set.
      auto lay = [&](int j, int up) {
        const uint64_t y = (at << 16 * turn | at >> 16 * turn & 0xffff * turn) | uint64_t(n + up) << 32;
        memcpy(o + j, &y, 8);
      };
      for (int j = 1; j < q.nb; j++) {
        memcpy(&x, q.b + j, 8);
        const uint32_t ab = x, d = ab - end;
        // g: the shorter side of the gap. The block before it takes up to half of g (rounded up), the block after it up
        // to half (rounded down), each at most `may` pairs.
        const int c = x >> 32 & 0xffff, g = std::min(d & 0xffff, d >> 16), up = std::min(g + 1 >> 1, may),
                  down = std::min(g >> 1, may);
        lay(j - 1, up);
        bad |= (c < MINB) | !d;  // a short block, or no gap at all: not canonical
        at = ab - down * 0x10001;
        n = c + down;
        end = ab + c * 0x10001;
        len += c;
        all += c + up + down;
      }
      lay(q.nb - 1, 0);
      if (__builtin_expect(!bad & (all <= own::MOST), 1)) break;
      // Rare case: rewrite the line with plain(), drop its saved sums and go round again. A canonical line that is only
      // too long loses the extensions, and of more than MOST pairs it keeps the middle.
      Blk* p = o;
      o += q.nb;
      q.nb = plain(q.b, q.nb, p);
      q.b = p;
      q.summed = q.counted = false;
      if (bad) odd(k, p, q.nb);
      else if (may = 0; len > own::MOST) q.nb = middle(p, q.nb, len);
      if (!q.nb) break;
    }
    if (!q.nb) {  // no block is left: lowest score, no fit
      z.cls[k] = 0;
      give(k, LOWEST, 0);
      continue;
    }
    const uint32_t sp = end - first;
    const int sa = sp & 0xffff, sb = sp >> 16, t = all + 1 >> 1;
    // Bin for the sort below: half the extended length, and for long lines FINE plus the kind of fit (P.fit.of). Bin 0
    // marks a line without blocks.
    at[z.cls[k] = __builtin_expect(t < FINE, 1) ? t : FINE + P.fit.of[t]]++;
    z.r[k] = {(float)len,
              (float)q.nb,
              (float)std::max(sa, sb),
              (float)std::min(sa, sb),
              (float)std::min(q.A->Lc, q.B->Lc),
              (float)std::max(q.A->Lc, q.B->Lc),
              z.had[k].dot,
              z.had[k].net};
    if (!q.counted) z.had[k].by[0] = UNCOUNTED;  // marks the counts as missing
    // wait[0 .. sums): the lines whose products of head2.h are not saved.
    z.wait[sums] = k;
    sums += !q.summed;
    z.one[k] = {(turn ? q.B : q.A)->r, (turn ? q.A : q.B)->r, (const B3*)o, q.nb, all};
    o += q.nb;
  }
  // Step 2: the products of head2.h. head(j) is the job of line wait[j]; its sums go to Rec::dot and the field behind.
  auto head = [&](int j) {
    const Ask& q = z.q[j = z.wait[j]];
    return h2::Job{q.ha, q.hb, q.b, q.nb, &z.r[j].dot};
  };
#if SS_AVX2
  // z.steps serves as scratch for four lists of pointers
  static_assert(sizeof z.steps >= 4 * h2::v3::WIDE * sizeof(void*), "room");
  if (h2::M.v3) h2::v3::afar(sums, head, (const int8_t**)z.steps);
  else
#endif
  {
    const int D = h2::M.h.D;
    // Prefetches the head rows under all blocks of waiting line k.
    auto ahead = [&](int k) {
      if (const Ask& q = z.q[z.wait[std::min(k, sums - 1)]]; k < sums)
        for (const Blk *x = q.b, *e = x + q.nb; x < e; x++)
          for (int i = 0; i < x->n * D + 63; i += 64) line_ahead(q.ha + D * x->a + i), line_ahead(q.hb + D * x->b + i);
    };
    for (int k = 0; k < sums; k += LANES) {
      for (int j = k ? k + LANES : 0; j < k + 2 * LANES; j++) ahead(j);  // prefetch one batch ahead
      h2::along(std::min<int>(LANES, sums - k), [&](int j) { return head(k + j); }, z.steps);
    }
  }
  // Step 3: counting sort by bin. at[] becomes the first slot of each bin; where the kind of fit changes, the slot is
  // rounded up to a multiple of LANES, so that a batch of sixteen holds one kind.
  for (int i = 0, was = 0; i < BINS; i++) {
    const int kind = i < FINE ? P.fit.of[i] : std::max(i - FINE, was), c = at[i];
    at[i] = n = kind != was ? n + LANES - 1 & -LANES : n;
    n += c;
    was = kind;
  }
  if (!n) return void(z.busy = false);
  // Slots without a line have of = -1 and repeat the job before them.
  std::fill_n(z.of, n + 2 * LANES, -1);
  for (int k = 0; k < m; k++)
    if (const int c = z.cls[k]) z.job[at[c]] = z.one[k], z.of[at[c]++] = k;
  for (int j = 1; j < n + 2 * LANES; j++)
    if (z.of[j] < 0) z.job[j] = z.job[j - 1];
  // The score where the counts are known: s and g plus the parts by[] of the counts, blended over a width of own.wide
  // into the estimate `high` as that nears own.upto, and into `low` as that nears own.from.
  auto counted = [&](VF s, VF g, VF low, VF high, const VF* by) {
    const VF all = capped(s + by[0], g + by[1]), per = vf(1 / P.wide),
             top = _mm512_fmadd_ps(lesser((vf(P.upto) - high) * per, vf(1)), all - high, high);
    return _mm512_fmadd_ps(lesser((low - vf(P.from)) * per, vf(1)), top - low, low);
  };
  // Step 4: rigid fits, sixteen jobs a batch. The callback gets the first slot of a fitted batch, builds the feature
  // columns x (a lane a line) and scores the lanes.
  run(
      P.fit, z.w, z.job, n, true,
      [&](int first, int) {
        using namespace s3;
        fit16::Work& w = z.w;
        const VI of = vi(z.of + first);
        const __mmask16 on = ~_mm512_movepi32_mask(of);  // lanes that hold a line
        alignas(64) int32_t at[LANES], row[LANES];
        VI u[4], v[4];
        VF x[NX];
        put(row, _mm512_maskz_mov_epi32(on, of));
        // A Rec is two halves of 16 bytes, hence index 2 * row: u = n, nb, wide, slim; v = lo, hi, dot, net.
        put(at, add(vi(row), vi(row)));
        four((const __m128i*)z.r, at, u);
        four((const __m128i*)z.r + 1, at, v);
        auto col = [&](int c) { return _mm512_load_ps(w.f[c]); };
        auto l1 = [](VF v) { return vln(v + vf(1)); };
        const VF np = col(NP), n = as_f(u[0]), in = vf(1) / n, lo = vf(1) / as_f(v[0]), hi = vf(1) / as_f(v[1]),
                 root = ss_rsq(n);
        // Lines of chains whose letters are unknown: the columns of identical letters are set to 0.2 of NP and of TM3.
        if (nameless) {
          __mmask16 k = 0;
          for (int j = 0; j < LANES; j++) k |= z.q[row[j]].bare << j;
          for (auto [c, of] : {std::pair{NID, NP}, {SAME, TM3}}) _mm512_mask_store_ps(w.f[c], k, col(of) * vf(.2f));
        }
        // The sums of the fit enter as ln(1 + sum / 500); the column index steps over one place from GA on.
        for (int c = 0; c <= SAME; c++) x[QT3 + c + (c >= GA)] = vln(_mm512_fmadd_ps(col(c), vf(1 / 500.f), vf(1)));
        const VF tm = col(TM4) * vf(1 / 500.f);
        x[QTS] = tm * lo;
        x[QTL] = tm * hi;
        x[QIDN] = col(NID) / np;
        x[QDN] = col(SAY) / np;
        x[QPL] = greater(vf(1) - col(fit16::LOW) / np, vf(0));
        x[TN] = l1(n);
        x[TBLK] = as_f(u[1]) * in;
        x[TSPAN] = n / as_f(u[2]);
        x[TGAP] = n / as_f(u[3]);
        x[CS] = n * lo;
        x[CL] = n * hi;
        x[LF] = l1(np);
        x[HD] = as_f(v[2]) * root;
        x[HM] = as_f(v[2]) * in;
        x[HN] = as_f(v[3]) * root;
        x[HO] = as_f(v[3]) * in;
        // s, g: the two sums without the counts; low, high: the score with the parts of the counts estimated by LOW and
        // HIGH.
        const VF s = eval(SPLIT[0][0], x), g = eval(SPLIT[1][0], x),
                 low = capped(s + P.guess(own::LOW, 0, x), g + P.guess(own::LOW, 1, x)),
                 high = capped(s + P.guess(HIGH, 0, x), g + P.guess(HIGH, 1, x));
        // Where low is under own.from the score is low; else where high reaches own.upto it is high; the lanes between
        // (mid) use the counts.
        const __mmask16 up = from_on(on, low, P.from), mid = up & ~from_on(up, high, P.upto);
        alignas(64) float y[LANES], id[LANES];
        four(z.had, row, u);  // Memo as four floats; u[2], u[3]: saved parts of the counts
        const VF by[2] = {as_f(u[2]), as_f(u[3])};
        const __mmask16 go = from_on(mid, by[0], UNCOUNTED);  // lanes whose counts are still to be made
        put(y,
            printed(P.scale(_mm512_mask_mov_ps(_mm512_mask_mov_ps(low, up, high), mid, counted(s, g, low, high, by)))));
        put(id, x[QIDN]);
        for (uint32_t k = on & ~go; k; k &= k - 1) {
          const int j = __builtin_ctz(k);
          give(row[j], y[j], id[j]);
        }
        // Lanes in go are packed into the waiting lists for step 5.
        squeeze(z.wait + waits, go, of);
        squeeze(z.s[0] + waits, go, s);
        squeeze(z.s[1] + waits, go, g);
        squeeze(z.s[2] + waits, go, low);
        squeeze(z.s[3] + waits, go, high);
        squeeze(z.id + waits, go, x[QIDN]);
        waits += __builtin_popcount(go);
      },
      [](int) {});
  // Pads the list, so that prefetches a little past its end read a valid line.
  std::fill_n(z.wait + waits, LANES + 2, z.wait[std::max(waits - 1, 0)]);
  // Step 5: counts couple by couple, sixteen lines a batch: gather the points of the aligned pairs, count with every
  // pair marked as kept, transpose, and score with counted().
  for (int i = 0; i < waits; i += LANES) {
    using namespace s3;
    Raw raw[LANES];
    const int c = std::min<int>(LANES, waits - i);
    VI t[LANES];
    VF x[NX];
    alignas(64) float y[LANES];
    for (int j = 0; j < LANES; j++) {
      if (j >= c) {
        raw[j] = raw[0];  // unused lanes repeat lane 0
        continue;
      }
      {
        // Prefetch the points of the line two ahead, from its first block to its last, at most 256 residues a chain.
        const Ask& q = z.q[z.wait[i + j + 2]];
        const Blk &x = q.b[0], &y = q.b[q.nb - 1];
        for (int h : {0, 1}) {
          const cpl::Pts& p = *(h ? q.pb : q.pa);
          for (int a = (&x.a)[h] & ~15, e = std::min((&y.a)[h] + y.n + 15, a + 256); a < e; a += 16)
            line_ahead(p.xy + a), line_ahead(p.zw + a);
        }
      }
      const int k = z.wait[i + j];
      const Ask& q = z.q[k];
      const int n = gath::gather(*q.pa, *q.pb, q.b, q.nb, z.t.c, z.t.g);
      cnt::count(z.t.c);
      // keep: a bit a pair, all n set.
      std::fill_n(z.t.keep, n >> 6, ~0ull);
      z.t.keep[n >> 6] = _bzhi_u64(~0ull, n & 63);
      counts(z.t.c, z.t.keep, raw[j]);
      raw[j].v[W_LA] = z.r[k].lo;
      raw[j].v[W_LB] = z.r[k].hi;
    }
    turn((const VI*)raw, [&](int g, VI v) { t[g] = v; });  // transpose: a vector a column, a lane a line
    VF by[2];
    tally(t, x, by);
    put(y, printed(P.scale(counted(vf(z.s[0] + i), vf(z.s[1] + i), vf(z.s[2] + i), vf(z.s[3] + i), by))));
    for (int j = 0; j < c; j++) give(z.wait[i + j], y[j], z.id[i + j]);
  }
  z.busy = false;
}

// Fills the request q for chains a, b (indices of C, FAT, HR) and blocks o[0 .. no), no > 0, without saved sums.
inline void asked(int a, int b, const Blk* o, int no, Ask& q) {
  q = {FAT + a, FAT + b, &C[a].p, &C[b].p, HR[a], HR[b], o, no, nameless && G.ch[C[a].u0].bare | G.ch[C[b].u0].bare,
       false,   false};
}

// The same for a row; the sums and counts that the row has saved may be used.
inline void asked(const Ln& l, Ask& q) {
  asked(l.a, l.b, l.o, l.no, q);
  q.summed = l.summed;
  q.counted = l.counted;
}

// Own scores, into OWN[], of the rows LN[row(0 .. n - 1)] that are printed: those with blocks, not within one folder
// (G.within) and not marked STUB (a short line has replaced their blocks). form: a row that is not in canonical form is
// rewritten to it.
template <class R> void rows(int64_t n, bool form, R row) {
  parallel((n + PART - 1) / PART, 1, [&](int64_t part, int64_t, int) {
    static thread_local std::vector<int32_t> of(PART);
    int m = 0;
    for (int64_t k = part * PART, e = std::min<int64_t>(n, k + PART); k < e; k++) {
      const int32_t i = row(k);
      const Ln& l = LN[i];
      line_ahead(LN + row(std::min(k + 16, e - 1)));  // prefetch the row 16 ahead
      of[m] = i;
      m += l.no && !(OWN[i] & STUB) && !G.within(l.a, l.b);
    }
    score(
        m,
        [&](int k, Ask& q, Memo& had) {
          const Ln& l = LN[of[k]];
          asked(l, q);
          had = memo(l);
        },
        // Not canonical: with form, the row takes the new blocks as working and as written line; without blocks it is
        // not written.
        [&](int k, const Blk* b, int nb) {
          Ln& l = LN[of[k]];
          if (!form) return;
          if (l.summed = l.counted = 0; (l.nw = l.no = nb)) l.w = l.o = keep(b, nb), spans(l);
          else l.s = -1e9f;
        },
        // The score is stored as float bits with the STUB bit clear; the share of identical letters as a byte in bits
        // 48-55 of the row's At.
        [&](int k, float s, float id) {
          uint32_t x;
          memcpy(&x, &s, 4);
          OWN[of[k]] = x & ~STUB;
          At& o = LN[of[k]].o;
          o.x = o.x & ~(255ull << 48) | (uint64_t)to_byte(F_ID, id) << 48;
        });
  });
  // Rows of the parts that a fault has dropped are not written.
  for (int k = 0; k < lost_n; k++)
    for (int64_t i = PART * lost_at[k]; i < std::min<int64_t>(n, PART * (lost_at[k] + 1)); i++)
      LN[row(i)].no = 0, LN[row(i)].s = -1e9f;
}

// Last scoring step: every line as it is printed gets its own score, and the family scores are made again
// from the own scores, as join.cpp would make them from the list. A database build skips all of it. A query of a
// database (G.known) keeps the scores that steered the work; only the own score and the three digits are renewed.
void last() {
  if (db_building()) return;
  stage("own");
  const Kinship K;
  if (G.known) {
    // db.less: share of the pair score held in OWN so far, clamped to db.from .. db.upto, that is taken off the row's
    // score.
    const float less = P("db.less", .03), low = P("db.from", -6), top = P("db.upto", 3);
    for (int64_t i = 0; i < NL; i++)
      if (Ln& l = LN[i]; l.no && !G.within(l.a, l.b)) l.s -= less * std::clamp(*(const float*)&OWN[i], low, top);
  }
  rows(NL, true, [](int64_t k) { return (int32_t)k; });
  if (!G.known) stage("hear");
  evid::Graph g;
  static int32_t none;
  Lazy<int32_t> live;
  g.row = &none;
  g.m = 0;
  // Sixteen rows at a time: the own score (STUB bit cleared) becomes the row's score, or with G.known its three digits.
  for (int64_t i = 0; i < NL; i += 16) {
    const int c = std::min<int64_t>(NL - i, 16);
    VI h[16];
    alignas(64) float s[16];
    heads(LN + i, c, h);
    const VF x = as_f(_mm512_andnot_si512(vi(STUB), vi(&OWN[i])));
    const __mmask16 has = _mm512_test_epi32_mask(h[HEAD_AT(no)], vi(~0u << 16));  // rows that have blocks
    if (G.known) {
      put(s, as_f(K.digits(x, h)));
      for (int j = 0; j < c; j++) memcpy(&LN[i + j].pair, s + j, 2);
      continue;
    }
    // Rows without blocks get -1e9 (not written); rows selected by across() the score rounded as printed.
    put(s, _mm512_mask_mov_ps(vf(-1e9f), has,
                              _mm512_mask_mov_ps(x, has & across(h[HEAD_AT(a)], h[HEAD_AT(b)]), printed(x))));
    for (int j = 0; j < c; j++) LN[i + j].s = s[j];
  }
  if (G.known) return;
  K.start(g);
  g.nodes<true>();
  heard(K, 0, live, g, true);
}
}  // namespace own
}  // namespace

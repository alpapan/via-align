// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_redo.h: part of lean.cpp. Lines whose fitting pairs, as counted by the last test, stay under half of the likely
// domain are laid anew.
// The new alignment is a transitive alignment through the nearest partners of the line's two ends (Holm et al.,
// Bioinformatics 24:2780, 2008, section 2.3). It is polished and tested by sift.h, and replaces the old line only if
// more of its pairs fit. Scores are not changed.
// Which rows are tried is decided by two models from weights/redo.bin, each a weighted sum of clipped feature columns:
// one is evaluated before the paths are looked for, the other after.

#pragma once
#include "lean_link.h"

namespace {
namespace rw {
// Feature columns of a row, read by the models of redo.bin. DLO, DHI, ALO, AHI: ln(1 + number of partner rows) of the
// two ends, the smaller and the larger count (D: rows from rw.sure on, A: from rw.low on). ONE: constant 1.
#define RW_COLS(X) \
  X(S)             \
  X(COV)           \
  X(FIT)           \
  X(COVL)          \
  X(SPAN)          \
  X(ROOM)          \
  X(NB)            \
  X(ID)            \
  X(QTS)           \
  X(GOT)           \
  X(HAS)           \
  X(LUN)           \
  X(RAT)           \
  X(ODDS)          \
  X(RIGID)         \
  X(OWN)           \
  X(Q3U)           \
  X(Q3N)           \
  X(LNU)           \
  X(PL)            \
  X(KU)            \
  X(LU)            \
  X(KF)            \
  X(NP)            \
  X(DLO)           \
  X(DHI)           \
  X(ALO)           \
  X(AHI)           \
  X(ONE)

enum Col {

#define X(n) n,
  RW_COLS(X)
#undef X
      NCOL
};

// Column names as text, used to match the names in the model file.
const char* const NAME[] = {
#define X(n) #n,
    RW_COLS(X)
#undef X
};

// A model: sum over n terms of w * clamp(column k, lo, hi). The result is the log odds that a try brings the pair to
// cover enough of its domain. M[0]: before the paths are looked for, M[1]: after.
struct Odds {
  enum { MOST = 48 };  // capacity: most terms of a model

  int n, k[MOST];
  float w[MOST], lo[MOST], hi[MOST];

  // Evaluates the model for sixteen rows at once; x[c] holds column c, one lane a row.
  VF of(const VF* x) const {
    VF s = vf(0);
    for (int i = 0; i < n; i++) s = _mm512_fmadd_ps(lesser(greater(x[k[i]], vf(lo[i])), vf(hi[i])), vf(w[i]), s);
    return s;
  }
} M[2];

// Reads the two models from a built-in text file. Each record: model number (its low bit is used), column name, weight,
// lower clip, upper clip. Unknown names and terms beyond MOST are ignored.
void read(const char* file, Odds* M) {
  const Blob b = model_file(file);
  char name[8];
  int r, used;
  float w, lo, hi;
  for (const char* p = (const char*)b.p; p && sscanf(p, "%d %7s %f %f %f%n", &r, name, &w, &lo, &hi, &used) == 5;
       p += used)
    for (int k = 0; k < NCOL; k++)
      if (Odds& o = M[r & 1]; !strcmp(name, NAME[k]) && o.n < o.MOST)
        o.k[o.n] = k, o.w[o.n] = w, o.lo[o.n] = lo, o.hi[o.n++] = hi;
}

// The 16-bit field Ln::pose of sixteen rows, from their transposed heads h: it is the upper half of its 32-bit word. It
// holds the count of fitting pairs (bits below GUESS) and the flag GUESS.
inline VI fits(const VI* h) {
  static_assert(offsetof(Ln, pose) % 4 == 2, "fit_of()");
  return vhigh(h[HEAD_AT(pose)]);
}

// The heads of the sixteen rows row[0 .. 16), transposed to one lane a row, and their columns before KU (and ONE). The
// other columns are filled by the caller.
struct Face {
  VI h[16];  // word g of the first 64 bytes of each row
  VF x[NCOL], fit, unit, len;  // columns; fitting pairs; size of the smaller unit; pairs of the line

  explicit Face(const int32_t* row) {
    VI r[16], a[4] = {}, b[4] = {};
    for (int k = 0; k < 16; k++) r[k] = vi(LN + row[k]);
    turn(r, [&](int g, VI v) { h[g] = v; });
    const VI a0 = vlow(h[HEAD_AT(a0)]), a1 = vhigh(h[HEAD_AT(a0)]), b0 = vlow(h[HEAD_AT(b0)]),
             b1 = vhigh(h[HEAD_AT(b0)]), f = fits(h);
    auto one = [](__mmask16 m) { return _mm512_maskz_mov_ps(m, vf(1)); };
    // has: both ends have a likely domain at the line's place. unit is then the smaller of the two domains, else the
    // length of the shorter chain.
    const __mmask16 has = Asked::unit(h[HEAD_AT(a)], a0, a1, a) & Asked::unit(h[HEAD_AT(b)], b0, b1, b),
                    less = _mm512_cmplt_epu32_mask(a[1], b[1]);
    const VF la = pick(D.L, h[HEAD_AT(a)]), lb = pick(D.L, h[HEAD_AT(b)]), lo = lesser(la, lb);
    unit = _mm512_mask_mov_ps(lo, has, vf(lesser(a[1], b[1])));
    fit = vf(_mm512_and_si512(f, vi(GUESS - 1)));
    len = vf(vhigh(h[HEAD_AT(len)]));
    const VF per = ss_rcp(unit), each = ss_rcp(len);
    x[S] = as_f(h[HEAD_AT(s)]);
    x[COV] = fit * per;
    x[FIT] = fit * each;
    x[COVL] = fit / lo;
    x[SPAN] = vf(lesser(sub(a1, a0), sub(b1, b0))) * per;
    x[ROOM] = (vf(lesser(a0, b0)) + lesser(la - vf(a1), lb - vf(b1))) * per;
    x[NB] = vf(vhigh(h[HEAD_AT(no)])) * each;
    x[ID] = of_bytes(F_ID, _mm512_and_si512(vhigh(h[HEAD_AT(o) + 1]), vi(255)));
    x[QTS] = of_bytes(F_QTS, _mm512_srli_epi32(h[HEAD_AT(w) + 1], 24));
    x[GOT] = one(_mm512_test_epi32_mask(h[HEAD_AT(got)], vi(255 << HEAD_BIT(got))));
    x[HAS] = one(has);
    x[LUN] = vln(unit);
    x[RAT] = vln(greater(la, lb) * per);
    x[ODDS] = vln(_mm512_mask3_fmadd_ps(
        vf(PP.t.odds), _mm512_mask_blend_ps(less, as_f(b[2]) * as_f(a[3]), as_f(a[2]) * as_f(b[3])), vf(1e-3f), has));
    x[RIGID] = one(_mm512_test_epi32_mask(f, vi(GUESS)));
    x[ONE] = vf(1);
    const VF q = vexp(of_bytes(F_QT3, _mm512_and_si512(vhigh(h[HEAD_AT(w) + 1]), vi(255)))) - vf(1);
    x[OWN] = vf(vlow(h[HEAD_AT(pair)])) * vf(1.f / PAIR) + vf(LOWEST);
    x[Q3U] = q * per;
    x[Q3N] = q * each;
    x[LNU] = len * per;
    x[PL] = of_bytes(F_PL, _mm512_srli_epi32(h[HEAD_AT(o) + 1], 24));
  }
};

// Row lists for lean_mile.h. MAY: rows that may stay under half of their domain; BY: rows that may be honed.
Lazy<int32_t> MAY, BY;
int64_t may_n, by_n;

// Estimated cost in microseconds of honing a line of len pairs: hn.c0 a try, hn.c1 a pair, hn.c2 a couple (quadratic in
// len).
inline VF honing(VF len) {
  static const float c0 = P("hn.c0", .5), c1 = P("hn.c1", .011), c2 = P("hn.c2", 7e-5);
  return vf(c0) + len * (vf(c1) + vf(c2) * len);
}

// Expected value per microsecond of honing a row: lower in large families, higher beside a likely insert and on very
// long chains. h: transposed heads of sixteen rows.
inline VF beside(const VI* h) {
  // hn.even: score at which the logistic weight is one half; hn.base: ln of the weight of any line; hn.long: its gain
  // per unit of ln(length of the longer chain / hn.chain), counted from hn.chain residues on; hn.top: its maximum.
  static const float even = P("hn.even", 2), base = P("hn.base", .7), steep = P("hn.long", 8),
                     from = P("hn.chain", 700), top = P("hn.top", 3.4);
  const Look v = look(h);
  const VF any = lesser(
      vf(base) +
          vf(steep) * greater(lnq(greater(pick(D.L, h[HEAD_AT(a)]), pick(D.L, h[HEAD_AT(b)])) * vf(1 / from)), vf(0)),
      vf(top));
  return exq(greater(any, v.host) - v.family) * vsigm(as_f(h[HEAD_AT(s)]) - vf(even)) / honing(v.len);
}
}

// The stage redo: picks the rows worth a try, finds paths through the partners of their ends, lays, polishes and tests
// the new lines, and keeps those in which more pairs fit. g: the graph of rows (edges) between nodes.
void redo(evid::Graph& g) {
  using namespace rw;

  enum {
    YB = 20,  // bits of a chain number in a packed word
    FULL = (1 << 32 - YB) - 1,  // largest count of pairs in the remaining bits
    SLOTS = 8,  // entries of 8 bytes in a cache line
    ANEW = PART2 + 2,  // index in TI of the polish steps of this stage
    CLASSES = 64,  // classes of gain
    STEP = 8,  // classes per nat of gain
    PART = 2048,  // rows handled at a time
    SOME = 256,  // lines handled at a time
    WAYS = SOME * SLOTS + 64,
    BLKS = 1 << 19  // blocks handled at a time
  };

  // rw.low: least score at which a line is tried or serves as a step; rw.sure: least score of a first step; rw.like: a
  // path is laid if its stretches promise this share of the best path.
  const float weak = P("rw.low", -2), sure = P("rw.sure", .5), like = P("rw.like", .75);
  // near: lane mask of rw.near partners per end (four at most); rw.least: fewest pairs of a path.
  const int near = first(std::min<int>(P("rw.near", 4), 4)), least = P("rw.least", 12);
  const float most = P("rw.most", .6);  // largest share of its domain that a tried line may cover
  // Costs in microseconds: rw.cp to look for the paths, rw.c0 + rw.c1 * pairs for a try; rw.pass: share of the lines
  // that are tried. rw.price: pairs per microsecond from which a try is made; rw.ask: factor on it before the paths.
  const float cp = P("rw.cp", .37), c0 = P("rw.c0", .3), c1 = P("rw.c1", .034), pass = P("rw.pass", .4),
              price = P("rw.price", .02), ask = P("rw.ask", .5), far = ramp_try();
  TI[ANEW] = P("rw.how", SWEEP | GROW);  // polish steps applied to a new line
  read("redo.bin", M);
  if (!g.m) return;
  // Chain numbers must fit in YB bits of the packed words below.
  if (NC >> YB)
    return limit_note("chains", "no lines were laid anew, no ends moved: more chains than the numbers hold");
  const float* s = (float*)g.q;  // score of each edge of g
  // Count the edges with a score of at least `weak` and size the hash table (2^bits lines of eight entries, filled to at
  // most 5 of 8 on average).
  int64_t all = 0;
  int bits = 4;
  for (int64_t k = 0; k < g.m; k += 16)
    all += __builtin_popcount(from_on(first(std::min<int64_t>(g.m - k, 16)), vf(s + k), weak));
  while (5ll << bits < all) bits++;
  if (!all) return;
  // tab: hash table of the rows by their two chains, entries mark << 32 | row + 1, eight to a cache line. nr: per node
  // the partners with which it fits best, stored as (pairs << YB | chain, row << 1 | partner is the row's b).
  uint64_t *tab = g.zeros<uint64_t>(SLOTS << bits), *nr = g.zeros<uint64_t>(SLOTS * (g.N + 1ll));
  uint8_t* held = g.zeros<uint8_t>(1 << bits);
  const uint32_t mask = (1u << bits) - 1;
  uint64_t* deg = g.zeros<uint64_t>(g.N + 1);  // by node: rows from sure on << 32 | rows from weak on
  for (int64_t k = 0; k < g.m; k++) {
    const uint64_t x = (s[k] >= weak) + (uint64_t(s[k] >= sure) << 32);
    deg[g.uv[k].u] += x;
    deg[g.uv[k].v] += x;
  }
  // Fills the columns DLO .. AHI of z from deg, for the nodes u and v of sixteen rows.
  auto crowd = [&](Face& z, VI u, VI v) {
    for (int d : {0, 1}) {
      const VI x = _mm512_i32gather_epi32(u, (int32_t*)deg + d, 8), y = _mm512_i32gather_epi32(v, (int32_t*)deg + d, 8);
      z.x[d ? DLO : ALO] = vln(vf(lesser(x, y)) + vf(1));
      z.x[d ? DHI : AHI] = vln(vf(greater(x, y)) + vf(1));
    }
  };
  // Hashes sixteen unordered chain pairs (a, b): at = line of tab (top `bits` bits of one multiplicative hash), mark =
  // a second hash, made odd so that it is never 0, that identifies the pair within the line.
  auto place = [&](VI a, VI b, uint32_t* at, uint32_t* mark) {
    const VI lo = lesser(a, b), hi = greater(a, b);
    auto mix = [&](uint32_t x, uint32_t y) {
      return add(_mm512_mullo_epi32(lo, vi(x)), _mm512_mullo_epi32(hi, vi(y)));
    };
    put(at, _mm512_srl_epi32(mix(0xbddd422d, 0xdf7bd629), _mm_cvtsi32_si128(32 - bits)));
    put(mark, _mm512_or_si512(mix(0xe9db362f, 0x8bfd9863), vi(1)));
  };

  // Columns of the list of rows whose paths are looked for. DUE: class of the gain beyond the price | cost in
  // sixteenths of a microsecond << 8.
  enum { ROW, U, V, A, B, DUE, COLS };

  // The lines that pass the first model, one array a column (ROW, U, V, A, B, DUE): the row, the nodes of its two ends,
  // its two chains, and in DUE the class of gain (low 8 bits) with 16 times the expected cost above it.
  Lazy<int32_t> c[COLS];
  int64_t nc = 0;
  const VI even = add(LANE, LANE), odd = add(even, vi(1));  // lane indices that split interleaved (u, v) pairs
  double due[CLASSES] = {};  // summed cost (times 16) of the lines, by class of gain
  for (auto& x : c) x.start(all + 16, true);
  MAY.start(all + 4 * RUN, true);
  BY.start(all + 4 * RUN, true);
  // hn.price: least value of beside() at which a line enters BY, the list of lines to hone (0 or less: none); hn.from:
  // least score of such a row.
  const float hone = P("hn.price", .03), from = P("hn.from", 0);
  // thin.brief: a line whose number of fitting pairs is only an estimate (bit GUESS) below this value enters UNSURE;
  // tail::mend() counts these lines.
  const VI brief = vi((int)P("thin.brief", 22));
  UNSURE.start(all + 32);
  // ml.least: a line under `most` that covers at least this share enters MAY even if it is not laid anew.
  const float close = P("ml.least", .35);
  {
    // Buffers of one part. r: rows and the nodes of their two ends; q: the same for rows that may be tried; e: entries
    // for the partner table nr (low word, high word, node); at, mark: slot and check word of a chain pair in the hash
    // table tab.
    alignas(64) static int32_t r[3][PART + 64], q[3][PART + 32], e[3][2 * PART + 64];
    alignas(64) static uint32_t at[PART + 48], mark[PART + 48];
    int nq = 0;
    // One pass over the rows of the graph, in parts: it fills the hash table of chain pairs, the partner table nr and
    // the lists BY, UNSURE and MAY, and judges the lines that may be tried by the first model.
    for (int64_t k0 = 0; k0 < g.m || nq;) {
      int n = 0, m = 0, ne = 0;
      // Collect the rows whose score s is at least `weak`, with their two nodes (g.uv holds the nodes interleaved).
      for (; k0 < g.m && n < PART - 16; k0 += 16) {
        const __mmask16 on = from_on(first(std::min<int64_t>(g.m - k0, 16)), vf(s + k0), weak);
        const VI u = vi(g.uv + k0), v = vi(g.uv + k0 + 8);
        squeeze(r[0] + n, on, vi(g.row + k0));
        squeeze(r[1] + n, on, _mm512_permutex2var_epi32(u, even, v));
        squeeze(r[2] + n, on, _mm512_permutex2var_epi32(u, odd, v));
        n += __builtin_popcount(on);
      }
      for (int i = 0; i < 48; i += 16) put(r[0] + n + i, vi(0));  // zero rows, so that reading ahead is safe
      // Sixteen rows at a time: the first 64 bytes of each Ln are loaded and transposed, so that h[d] holds word d of
      // all.
      for (int i = 0; i < n; i += 16) {
        VI z[16], h[16];
        for (int j = 0; j < 16; j++) z[j] = vi(LN + r[0][i + j]), line_ahead(LN + r[0][i + j + 32]);
        turn(z, [&](int d, VI v) { h[d] = v; });
        // top: the fitting pairs, clipped to 1 .. FULL, above the YB bits of a chain number: the sort key of a partner.
        const VI a = h[HEAD_AT(a)], b = h[HEAD_AT(b)], row = vi(r[0] + i), fit = fits(h),
                 top = _mm512_slli_epi32(greater(lesser(fit, vi(FULL)), vi(1)), YB);
        const VF sc = as_f(h[HEAD_AT(s)]);
        // on: rows that hold a written line; step: those of score `sure` or more whose fitting pairs were counted, not
        // estimated (bit GUESS clear), which serve as steps of paths; may: pairs that across() admits whose fitting
        // pairs stay under the share `most` of the smaller D.L.
        const __mmask16 on = _mm512_mask_test_epi32_mask(first(std::min(n - i, 16)), h[HEAD_AT(no)], vi(~0xffff)),
                        step = _mm512_mask_testn_epi32_mask(from_on(on, sc, sure), fit, vi(GUESS)),
                        may = _mm512_mask_cmp_ps_mask(on & across(a, b), vf(_mm512_and_si512(fit, vi(GUESS - 1))),
                                                      vf(most) * lesser(pick(D.L, a), pick(D.L, b)), _CMP_LT_OQ);
        if (const __mmask16 by = from_on(on & across(a, b), sc, from); by && hone > 0) {
          const __mmask16 x = from_on(by, beside(h), hone);
          BY.upto(by_n + 4 * RUN);
          squeeze(&BY[by_n], x, row);
          by_n += __builtin_popcount(x);
        }
        // The xor clears GUESS where it is set and sets it elsewhere, so the unsigned compare holds only for estimates
        // below `brief`.
        const __mmask16 few = _mm512_mask_cmplt_epu32_mask(on & across(a, b), _mm512_xor_si512(fit, vi(GUESS)), brief);
        UNSURE.upto(unsure + 16);
        squeeze(&UNSURE[unsure], few, row);
        unsure += __builtin_popcount(few);
        // Every row with a line goes into the hash table from chain pairs to rows; place() gives slot and check word.
        place(_mm512_maskz_compress_epi32(on, a), _mm512_maskz_compress_epi32(on, b), at + m, mark + m);
        // A step is entered at the nodes of both its ends: row * 2 + (the partner is the row's b), the key with the
        // partner's chain, the node.
        for (int d : {0, 1})
          squeeze(e[0] + ne, step, add(add(row, row), vi(!d))), squeeze(e[1] + ne, step, add(top, d ? a : b)),
              squeeze(e[2] + ne, step, vi(r[1 + d] + i)), ne += __builtin_popcount(step);
        for (int d = 0; d < 3; d++) squeeze(q[d] + nq, may, vi(r[d] + i));
        squeeze(r[0] + m, on, row);
        m += __builtin_popcount(on);
        nq += __builtin_popcount(may);
      }
      put(at + m, vi(0));
      put(at + m + 16, vi(0));
      put(e[2] + ne, vi(0));
      put(e[2] + ne + 16, vi(0));
      // Hash table tab: SLOTS entries a slot (held[] counts them), each check word << 32 | row + 1; a full slot passes
      // the entry on to the next slot.
      for (int i = 0; i < m; i++) {
        if (i % 16 == 0)
          for (int j = i + 16; j < i + 32; j++) line_ahead(tab + SLOTS * at[j]), line_ahead(&held[at[j]]);
        uint32_t x = at[i];
        while (__builtin_expect(held[x] == SLOTS, 0)) x = x + 1 & mask;
        tab[SLOTS * x + held[x]++] = (uint64_t)mark[i] << 32 | r[0][i] + 1;
      }
      // nr keeps for each node its SLOTS greatest entries in falling order. Insertion without branches: lane i becomes
      // max(x[i], min(x[i-1], new)), with all ones before lane 0.
      for (int i = 0; i < ne; i++) {
        if (i % 16 == 0)
          for (int j = i + 16; j < i + 32; j++) line_ahead(nr + SLOTS * e[2][j]);
        uint64_t* z = nr + SLOTS * e[2][i];
        const VI x = vi(z);
        put(z, _mm512_max_epu64(x, _mm512_min_epu64(_mm512_alignr_epi64(x, vi(-1), 7),
                                                    _mm512_set1_epi64((uint64_t)e[1][i] << 32 | (uint32_t)e[0][i]))));
      }
      // Only whole vectors of sixteen are judged before the last part; the remainder moves to the front of q.
      const int whole = k0 < g.m ? nq & ~15 : nq;
      for (auto& x : q) put(x + nq, vi(0));
      for (int i = 0; i < whole; i += 16) {
        Face z(q[0] + i);
        crowd(z, vi(q[1] + i), vi(q[2] + i));
        // First model, before paths are looked for: log odds that a try helps, less ln of the priced cost cp + us (us =
        // c0 + c1 * length), plus the weight of very long chains (ramp).
        const VF us = vf(c0) + vf(c1) * z.len, gain = M[0].of(z.x) - vln(vf(ask * price) * (vf(cp) + us)) +
                                                      vf(far) * ramp(z.h[HEAD_AT(a)], z.h[HEAD_AT(b)]);
        int d = 0;
        // under: the line covers less than `most`; on: its gain is not negative; may: these and the lines that cover at
        // least `close`, for MAY.
        const __mmask16 under = _mm512_mask_cmp_ps_mask(first(std::min(whole - i, 16)), z.x[COV], vf(most), _CMP_LT_OQ),
                        on = from_on(under, gain, 0), may = on | from_on(under, z.x[COV], close);
        MAY.upto(may_n + 4 * RUN);
        squeeze(&MAY[may_n], may, vi(q[0] + i));
        may_n += __builtin_popcount(may);
        for (VI v : {vi(q[0] + i), vi(q[1] + i), vi(q[2] + i), z.h[HEAD_AT(a)], z.h[HEAD_AT(b)],
                     add(_mm512_cvttps_epi32(lesser(greater(gain * vf(STEP), vf(0)), vf(CLASSES - 1))),
                         _mm512_slli_epi32(_mm512_cvtps_epi32(vf(16) * (vf(cp) + vf(pass) * us)), 8))})
          c[d].upto(nc + 16), squeeze(&c[d++][nc], on, v);
        nc += __builtin_popcount(on);
      }
      for (auto& x : q) put(x, vi(x + whole));
      nq -= whole;
    }
  }
  for (int64_t i = 0; i < nc; i++) due[c[DUE][i] & 255] += c[DUE][i] >> 8;
  // bar: the lowest class of gain that is tried, the higher of what the two prices with their allowance (rw.high,
  // rw.room) and the cap on work (rw.cap) admit; costs count in sixteenths, as in DUE.
  const int paid = paid_from(due, CLASSES, STEP, price, P("rw.high", .02), 16 * room_of("rw.room", 1)),
            capped = held_from(due, CLASSES, 16 * cap_of("rw.cap", 1)), bar = std::max(paid, capped);
  // The tries are copies of their rows behind LN[NL], at most `full` a batch, with their blocks in `lot`. The size of a
  // batch does not follow the number of threads, since later tries read the lines that earlier batches replaced.
  const int full = 8 * RUN;
  Lazy<Blk> lot(BLKS, true);
  size_t used = 0;
  int n = 0;
  int64_t tried = 0, left = 0;  // lines tried, under the bar
  std::vector<int32_t> of(full + 16), u(full + 3 * RUN);  // of: the row behind each try; u: row numbers for polish()
  uint8_t tier[2 * RUN];  // every try is polished at tier ANEW
  memset(tier, ANEW, sizeof tier);
  g_ln.upto(LN + NL + full + 16);
  RAW.start(RAWS);
  // Polishes the n waiting tries and tests each on the coordinates (sift::run). A try replaces the line of its row if
  // more of its pairs fit than the row had; the scores of the row stay. The batch is empty afterwards.
  auto flush = [&] {
    for (int k = 0; k < n + 3 * RUN; k++) u[k] = NL + std::min(k, n - 1);  // padded with the last try, for reads ahead
    parallel(n, 4, RUN, [&](int64_t lo, int64_t hi, int) {
      trim3::Work* const tw = PW.t;
      Counted kept;
      {
        Aside a;
        polish(&u[lo], tier, hi - lo, nullptr, 3 * RUN - 1);
      }
      for (int64_t k = lo; k < hi; k++) {
        const Ln& z = LN[NL + k];
        Ln& l = LN[of[k]];
        const Ch &A = C[z.a], &B = C[z.b];
        Blk* o = room(sift::room(A.L));
        const sift::Got t = sift::run(*tw, SP, A.p, B.p, z.o, z.no, o, SP.cut(A.L, B.L));
        if (l.tried = 1; t.fit <= (fit_of(l) & GUESS - 1)) continue;
        // t.all: the test kept every pair, so the polished blocks are taken; else the blocks that it kept.
        if (t.all) renew(l, z.o, z.no);
        else renew(l, o, t.nb, o);
        l.w = l.o;
        l.nw = l.no;
        spans(l);
        fit_of(l) = t.fit;
        l.path = 1;
        if (t.all) kept(l, *tw);
      }
    });
    tried += n;
    n = used = 0;
  };

  // The best path of a line through a third chain.
  struct Best {
    float key;  // expected number of fitting pairs
    int32_t len;  // aligned pairs of the composed line
    const Blk* b;  // its blocks
    int32_t nb, np;  // number of blocks; paths of the line that were long enough
  };

  // One entry a path. am: the partner (middle chain); ap: the row from the end to it * 2 + (the partner is that row's
  // b); ao: the chain at the other end; ac: index of the line in this group * 2 + (the end is its b); aq: the row from
  // the partner to the other end. Some arrays are used again for other values below.
  static uint32_t am[WAYS], ap[WAYS], ao[WAYS], ac[WAYS], at[WAYS], mark[WAYS];
  // e: the two edges in T of each path that is kept; share: products of the two steps' fitting pairs [0] and lengths
  // [1].
  static int32_t aq[WAYS], e[2][WAYS], share[2][WAYS];
  static Edge T[2 * WAYS];
  static Best best[SOME + 16];
  const VI side = _mm512_maskz_set1_epi32(0xff00, 1);  // 1 in the upper eight lanes: partners of end b
  // SOME lines at a time: find their paths, compose these, judge the best by the second model, lay the tries.
  for (int64_t i0 = 0; i0 < nc; i0 += SOME) {
    int m = 0, na = 0, nb = 0, np = 0;
    size_t blks = 0;
    const int all = std::min<int64_t>(SOME, nc - i0);
    alignas(64) int32_t now[DUE][SOME + 48];
    const int32_t *row = now[ROW], *cu = now[U], *cv = now[V], *ca = now[A], *cb = now[B];
    // Keep the lines whose class of gain reaches the bar.
    for (int i = 0; i < all; i += 16) {
      const __mmask16 on = _mm512_mask_cmpge_epi32_mask(first(std::min(all - i, 16)),
                                                        _mm512_and_si512(vi(&c[DUE][i0 + i]), vi(255)), vi(bar));
      for (int d = 0; d < DUE; d++) squeeze(now[d] + m, on, vi(&c[d][i0 + i]));
      m += __builtin_popcount(on);
    }
    for (auto& x : now) put(x + m, vi(0)), put(x + m + 16, vi(0));
    left += all - m;
    for (int i = 0; i < m; i++) {
      if (i % 16 == 0)
        for (int j = i ? i + 16 : 0; j < i + 32; j++)
          line_ahead(nr + SLOTS * cu[j]), line_ahead(nr + SLOTS * cv[j]), line_ahead(LN + row[j]);
      // The partners of both ends in one vector: node u in lanes 0 to 7, node v in lanes 8 to 15. Empty entries and the
      // other end itself are dropped.
      const VI x = vi(nr + SLOTS * cu[i]), y = vi(nr + SLOTS * cv[i]), hi = _mm512_permutex2var_epi32(x, odd, y),
               to = _mm512_and_si512(hi, vi((1 << YB) - 1)), other = _mm512_mask_set1_epi32(vi(cb[i]), 0xff00, ca[i]);
      uint32_t on = mask_bits(_mm512_mask_cmpneq_epi32_mask(_mm512_test_epi32_mask(hi, hi), to, other));
      // Of the partners of each end, best first, those stay whose rank is a set bit of `near`; a chain that is a
      // partner of both ends counts once.
      on = _pdep_u32(near, on & 255) | _pdep_u32(near, on & 0xff00);
      on &= mask_bits(_mm512_testn_epi32_mask(_mm512_conflict_epi32(to), vi(on)));
      squeeze(am + na, on, to);
      squeeze(ap + na, on, _mm512_permutex2var_epi32(x, even, y));
      squeeze(ao + na, on, other);
      squeeze(ac + na, on, add(vi(2 * i), side));
      na += __builtin_popcount(on);
    }
    // Look up the row between each partner and the other end in the hash table.
    for (int j = 0; j < na + 32; j += 16) place(vi(am + j), vi(ao + j), at + j, mark + j);
    for (int j = 0; j < na; j++) {
      if (j % 16 == 0)
        for (int k = j ? j + 16 : 0; k < j + 32; k++) line_ahead(tab + SLOTS * at[k]);
      uint32_t x = at[j], r;
      // Check words lie in the odd words of a slot. Without a match k is 15 and the last check word is read: 0 means
      // the slot is not full and the search ends without a row; else it goes on in the next slot.
      for (;; x = x + 1 & mask) {
        const uint32_t* w = (uint32_t*)(tab + SLOTS * x);
        const int k = __builtin_ctz(mask_bits(_mm512_mask_cmpeq_epi32_mask(0xaaaa, vi(w), vi(mark[j]))) | 1 << 16) - 1;
        r = w[k];
        if (__builtin_expect(k < 15 || !r, 1)) break;
      }
      aq[nb] = r - 1;
      am[nb] = am[j];
      ap[nb] = ap[j];
      ao[nb] = ao[j];
      ac[nb] = ac[j];
      nb += r != 0;
    }
    put(aq + nb, vi(0));
    put(aq + nb + 16, vi(0));
    put(ap + nb, vi(0));
    put(ap + nb + 16, vi(0));
    // Put the two steps of each path into T, the one from chain a first. info: blocks << 16, bit 31 set if the middle
    // chain is the row's b. From here on at and mark hold the stretch of the middle chain that each step covers.
    for (int j = 0; j < nb; j++) {
      if (j % 16 == 0)
        for (int k = j ? j + 16 : 0; k < j + 32; k++) line_ahead(LN + aq[k]), line_ahead(LN + (ap[k] >> 1));
      const Ln &p = LN[ap[j] >> 1], &q = LN[aq[j]];
      const uint32_t h = ac[j] & 1;
      Edge &x = T[2 * np + h], &y = T[2 * np + !h];
      x.w = p.o;
      x.info = std::min<int>(p.no, 0x3fff) << 16 | ap[j] << 31;
      y.w = q.o;
      y.info = std::min<int>(q.no, 0x3fff) << 16 | uint32_t(q.b == (int)am[j]) << 31;
      share[0][np] = (fit_of(p) & GUESS - 1) * (fit_of(q) & GUESS - 1);
      share[1][np] = p.len * q.len;
      ac[np] = ac[j] >> 1;
      blks += p.no + q.no;
      memcpy(at + np, &p.a0 + 2 * (ap[j] & 1), 4);
      memcpy(mark + np, &q.a0 + 2 * (q.b == (int)am[j]), 4);
      // Check words may collide: the path counts only if q does join the partner and the other end, and while RAW has
      // room.
      np += (uint32_t)(q.a ^ q.b) == (am[j] ^ ao[j]) && (q.a == (int)am[j] || q.b == (int)am[j]) && blks < RAWS - 64;
    }
    if (blks >= RAWS - 64) limit_note("room", "% times not all paths found room to be laid");
    memset(best, 0, sizeof best);
    raw_at = 0;
    int nk = 0;
    // Estimate of a path (a float, kept in am): the product of the fitting pairs of both steps times the overlap of
    // their stretches on the middle chain, over the product of the lengths of these stretches.
    for (int j = 0; j < np; j += 16) {
      const VI x = vi(at + j), y = vi(mark + j);
      put(am + j, vf(shared(x, y)) * vf(vi(share[0] + j)) / (vf(span(x)) * vf(span(y))));
    }
    {
      // Only paths within the factor `like` of the best estimate of their line are composed. Floats that are not
      // negative compare like unsigned words, hence the integer max.
      alignas(64) uint32_t top[SOME] = {};
      for (int j = 0; j < np; j++) top[ac[j]] = std::max(top[ac[j]], am[j]);
      for (int j = 0; j < np; j += 16) {
        const __mmask16 in = first(std::min(np - j, 16));
        const VI who = vi(ac + j), x = vi(share[0] + j), y = vi(share[1] + j);
        const __mmask16 on = _mm512_mask_cmp_ps_mask(
            in, vf((float*)am + j), vf(like) * _mm512_mask_i32gather_ps(vf(0), in, who, top, 4), _CMP_GE_OQ);
        const VI at = add(vi(2 * j), even);
        squeeze(e[0] + nk, on, at);
        squeeze(e[1] + nk, on, add(at, vi(1)));
        squeeze(ac + nk, on, who);
        squeeze(share[0] + nk, on, x);
        squeeze(share[1] + nk, on, y);
        nk += __builtin_popcount(on);
      }
    }
    for (auto& x : e) put(x + nk, vi(0)), put(x + nk + 16, vi(0));
    np = nk;
    // Compose sixteen paths at a time (r.k: the path behind each result). Of those with at least `least` pairs a line
    // keeps the one with the greatest key: its length times the shares of fitting pairs in the two steps.
    for (int j = 0; j < np; j += 16) {
      Lines r;
      const int made = compose(T, e[0] + j, e[1] + j, std::min(np - j, 16), r);
      auto by = [&](const void* p) { return _mm512_permutexvar_epi32(r.k, vi(p)); };
      const VI who = by(ac + j);
      alignas(64) int32_t t[5][16];
      const __mmask16 on = _mm512_mask_cmpge_epi32_mask(first(made), r.len, vi(least));
      put(t[0], who);
      put(t[1], vf(r.len) * vf(by(share[0] + j)) / vf(by(share[1] + j)));
      put(t[2], r.len);
      put(t[3], r.from);
      put(t[4], r.to);
      for (uint32_t x = mask_bits(on); x; x &= x - 1) {
        const int k = __builtin_ctz(x);
        Best& b = best[t[0][k]];
        const float key = ((float*)t[1])[k];
        b.np++;
        if (key > b.key) b.key = key, b.len = t[2][k], b.b = r.b + t[3][k], b.nb = t[4][k] - t[3][k];
      }
    }
    // w: the lines that have a path: row, index in the group, the two nodes.
    alignas(64) int32_t w[4][SOME + 16];
    int nw = 0;
    for (int i = 0; i < m; i++)
      w[0][nw] = row[i], w[1][nw] = i, w[2][nw] = cu[i], w[3][nw] = cv[i], nw += best[i].np != 0;
    for (auto& x : w) put(x + nw, vi(0));
    // Second model, with the columns of the best path: KU, LU: key and length over z.unit; KF: key over the present
    // fitting pairs; NP: number of paths. The odds must pay the cost of the polish at the price and reach the bar.
    for (int i = 0; i < nw; i += 16) {
      Face z(w[0] + i);
      crowd(z, vi(w[2] + i), vi(w[3] + i));
      const VI at = _mm512_mullo_epi32(vi(w[1] + i), vi(sizeof(Best) / 4));
      const VF key = pick(&best->key, at), len = vf(pick(&best->len, at)), per = ss_rcp(z.unit);
      z.x[KU] = key * per;
      z.x[LU] = len * per;
      z.x[KF] = key / greater(z.fit, vf(1));
      z.x[NP] = vf(pick(&best->np, at));
      uint32_t on = mask_bits(_mm512_mask_cmp_ps_mask(
          first(std::min(nw - i, 16)), M[1].of(z.x) + vf(far) * ramp(z.h[HEAD_AT(a)], z.h[HEAD_AT(b)]),
          vln(vf(price) * (vf(c0) + vf(c1) * greater(len, z.len))) + vf(bar * (1.f / STEP)), _CMP_GE_OQ));
      for (uint32_t x = on; x; x &= x - 1) {
        const Ln& l = LN[w[0][i + __builtin_ctz(x)]];
        line_ahead(l.o);
        line_ahead(l.o + 10);
        line_ahead(l.o + l.no);
      }
      for (; on; on &= on - 1) {
        const int k = __builtin_ctz(on);
        const Ln& l = LN[w[0][i + k]];
        const Best& b = best[w[1][i + k]];
        const size_t need = 2 * b.nb + l.no + 32;  // room asked for the blocks of the try
        if (n == full || used + need > BLKS) flush();
        if (need > BLKS) {
          limit_note("room", "% lines were too broken to be laid anew");
          continue;
        }
        // The try: a copy of the row whose blocks lay() makes from the best path and the present line.
        Sure p;
        p.o = b.b;
        p.no = b.nb;
        lot.upto(used + need);
        Blk* o = &lot[used];
        Ln& y = LN[NL + n] = l;
        y.w = y.o = o;
        used += y.nw = y.no = lay(p, l.o, l.no, o);
        spans(y);
        of[n++] = &l - LN;
      }
    }
  }
  if (n) flush();
  if (left && capped)
    limit_note("work", "% of % lines were not laid anew: those that promise most filled the cap (rw.cap)", left, nc);
  else if (left)
    limit_note("price", "% of % lines that pay the lowest price were not laid anew: the allowance (rw.room) was spent",
               left, nc);
  RAW.drop();
  stage_items(tried);
}
}

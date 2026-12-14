// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// aln.cpp: the alignment stage, a gapped local alignment with traceback on the encoder planes (Chain::zp), in 16-bit
// cells. Holds the integer scores, aln_pair() (full matrix: aln_k.cpp; traceback from the cells alone: aln_dp.h) and
// align(); most pairs take the band (band.h).
// Affine gaps: Smith & Waterman 1981, J Mol Biol 147:195; Gotoh 1982, J Mol Biol 162:705. Very long hits: the "repeated
// matches" recursion of Durbin, Eddy, Krogh & Mitchison 1998, Biological Sequence Analysis, section 2.3: cells are kept
// relative to a floor, the best cell of earlier rows less a fixed cost, so they fit 16 bits; the last hit is taken.
// Columns in stripes over the lanes: Farrar 2007, Bioinformatics 23:156. Gaps across lanes by a prefix maximum (the
// idea of Khajeh-Saeed, Poole & Perot 2010, J Comput Phys 229:4247). Letter profile per column: Rognes & Seeberg 2000,
// Bioinformatics 16:699.
// A gap at the first residue of a stretch in Chain::ins may continue at its last one for a fixed price, so a domain
// split by an insert is one hit.

#include "stages.h"
#include "aln.h"
#include "aln_dp.h"
#include "v8.h"
#if S128_SSE2
#include "s2.h"
#endif

AlnPar ALN;
static const float JUMP_MIN = 200;  // least distance of a floor below the best cell (DP units)
static int g_most;  // most columns (or rows) of a window that 16-bit cells can span
static int g_up, g_down;  // bounds on how far a match score lies above, below zero
static IPar g_par;  // integer parameters shared by all pairs (align_numbers)

// Letter-against-letter part of the match score: row = letter of the DP row, column = letter of the DP column, in steps
// of 1 << LB. Columns from NAA on hold a large negative value.
alignas(64) static int16_t g_X[NAA][LN];

// What the 16-bit range leaves for the floor and the ramp of the cells when a row has n segments of LN columns.
static inline int room(int n) { return 65535 - g_par.base - g_par.o - (LN * n + 2 * KG) * g_par.ge - KG * g_up; }

// Integer parameters of one pair whose rows have n segments: the shared g_par, with r.T and r.most set so that seven
// eighths of room(n) go to T (also held within 15 bits) and the rest, in gap extensions, to most.
static inline void ipar(IPar& r, int n) {
  const int free_ = room(n);
  r = g_par;
  r.T = free_ - free_ / 8;
  r.T = std::min(r.T, 32767 - KG * g_up - n * r.ge - r.o);
  r.most = (free_ - r.T) / r.ge;
}

// What the alignment reads of a unit, packed for the cache. A piece is aligned inside its whole chain `top`: z, ld, L,
// nins and ins are those of `top`; windows keep to lo .. hi, except where they reach over an insert.
struct alignas(32) ChCache {
  cp z;  // planes of chain `top`
  int ld;  // bytes between two planes (Chain::zld)
  int32_t top;  // index in G.ch of the whole chain
  uint16_t L, lo, hi;  // length of `top`; the unit is residues [lo, hi) of it
  uint8_t nins;
  const Skip* ins;  // likely inserts of `top`; one copy shared by its pieces
#if SS_V3
  const int32_t* side;
  int up, dn, half, one;  // side and these: used by band2.h
#endif
};

static ChCache* g_cache;  // one entry per entry of G.ch

// Rebuilds g_cache after G.ch has grown: entries before `from` are copied, the others are made. It covers the units
// and, behind them, the chains that are searched in pieces; going downwards fills those before their pieces.
void align_more(int from) {
  const int n = std::max(G.n, G.nall);
  const ChCache* was = g_cache;
  g_cache = (ChCache*)full_alloc(sizeof(ChCache) * n, false);
  std::copy_n(was, from, g_cache);
  for (int c = n; c-- > from;) {
    const Chain &h = G.ch[c], &t = G.ch[h.top];
    const int lo = h.npc ? h.off : 0;
    const Skip* ins = h.top != c ? g_cache[h.top].ins
                      : t.nins   ? (Skip*)memcpy(tl_new<Skip>(t.nins), t.ins, t.nins * sizeof(Skip))
                                 : nullptr;
    if (h.top == c && t.nins > MAXJ)
      limit_note("room", "% chains have more likely inserts than an alignment steps over");
    g_cache[c] = ChCache{(cp)t.zp, t.zld, h.top, (uint16_t)t.L, (uint16_t)lo,
                         (uint16_t)(lo + h.L),  (uint8_t)t.nins, ins};
  }
}

// Estimated cycles of the full-matrix kernel for a matrix of rows x cols; used only to choose which chain runs down the
// rows.
static inline int64_t cost_of(int rows, int cols) {
  const int n = (cols + LN - 1) / LN;
  return (int64_t)(rows + KG) * std::max(10 * n + 8, 40 + 4 * n) + n * (110 + 10 * n);
}

static int g_turn;  // extra cost of inserts in the column chain, in 1/64

// True if the matrix is cheaper with B (lb residues) down the rows and A (la residues) along the columns.
static inline bool b_down(const ChCache* a, int la, const ChCache* b, int lb) {
  return cost_of(lb, la) * (64 + (a->nins ? g_turn : 0)) < cost_of(la, lb) * (64 + (b->nins ? g_turn : 0));
}

// Writes to o the inserts of c that lie inside residues [at, at + len), at most MAXJ, sorted from left to right, with
// positions relative to `at` and the price in integer steps of `unit` (at most 4000). Returns their number.
static int steps_in(const ChCache& c, int at, int len, float unit, Step* o) {
  int m = 0;
  for (int k = 0; k < c.nins && m < MAXJ; k++) {
    const Skip& q = c.ins[k];
    if (q.c - at >= 1 && q.d - at < len && q.d - q.c > 1)
      o[m++] = Step{q.c - at, q.d - 1 - at, (int)std::lrintf(std::min(4000.f, q.price / unit))};
  }
  std::sort(o, o + m, [](const Step& x, const Step& y) { return x.c < y.c; });
  return m;
}

// Full-matrix local alignment of window w of chains A and B (indices of whole chains in g_cache). Returns false if
// there is no hit; else out holds the score in DP units, the blocks and the number of inserts stepped over. The blocks
// lie in a thread-local buffer and last until the thread's next call.
bool aln_pair(int A, int B, AlnWin w, AlnHit& out) {
  static thread_local Buf bH, bS, bT, bB;
  const ChCache *ka = g_cache + A, *kb = g_cache + B;
  if (std::max(w.a1 - w.a0, w.b1 - w.b0) > g_most)
    limit_note("room", "% windows were cut to what the alignment spans"), w.a1 = std::min(w.a1, w.a0 + g_most),
                                                                          w.b1 = std::min(w.b1, w.b0 + g_most);
  const int la = w.a1 - w.a0, lb = w.b1 - w.b0;
  if (la < 1 || lb < 1) return false;
  const bool sw = b_down(ka, la, kb, lb);
  const ChCache *kr = sw ? kb : ka, *kc = sw ? ka : kb;  // kr runs down the rows, kc along the columns
  const int r0 = sw ? w.b0 : w.a0, c0 = sw ? w.a0 : w.b0;
  Job J;
  // nr rows, n segments of LN columns, nz groups of KG rows with spare ones, as the kernel scores rows past the last.
  const int nr = J.nr = sw ? lb : la, n = J.n = ((J.nc = sw ? la : lb) + LN - 1) / LN, nz = nr / KG + 2;
  ipar(J.P, n);
  J.nrj = kr->nins ? steps_in(*kr, r0, nr, J.P.unit, J.rj) : 0;
  J.ncj = kc->nins ? steps_in(*kc, c0, J.nc, J.P.unit, J.cj) : 0;
  // Strides are padded so that rows do not lie a multiple of 1,024 bytes apart.
  J.ld = n + 1 + ((n & 15) == 15);
  J.lds = 64 * (n + !(n & 15));
  char *tl = bT.get<char>((size_t)n * SEG + NAA * J.lds + (nz + 1) * QB), *prof = tl + (size_t)n * SEG,
       *q = prof + NAA * J.lds;
  int32_t *rc = bS.get<int>(2 * (nr + 32) + 2 * nz), *let = rc + nr + 32;
  // Lay the column chain out in stripes with its letter profile, and the row chain in groups of rows.
  stripe(kc->z + 4 * c0, kc->ld, J.nc, n, tl, g_X[0], prof, J.lds);
  group_rows(kr->z + 4 * r0, kr->ld, nr, J.P.bias, J.lds, q, rc, let);
  J.tl = tl;
  J.prof = prof;
  J.q = q;
  J.rc = rc;
  J.let = let;
  J.Z = let + nr + 32;
  J.low = J.Z + nz;
  const size_t hv = (size_t)(nr + 1) * J.ld;
  J.H = bH.get<uint16_t>((hv + WORK * (n + 1) + nz) * LN);
  J.W = J.H + hv * LN;
  J.G = J.W + WORK * (n + 1) * LN;
  bool rose;
  const int top = dp_simd(J, rose);
  places(n, J.W);
  J.at = J.W;  // the kernel's work area is free now and is reused
  int row, nj = 0, sc = best_cell(J, rose, top, row);
  if (sc < 1) return false;
  // The traceback fills the blocks backwards from the end of this buffer.
  Blk* blk = bB.get<Blk>(nr + 1) + nr + 1;
  // from: offsets of the window, row in the low and column in the high 16 bits; turn: 16 swaps the halves if B is down.
  J.from = r0 + c0 * 0x10000u + 0x10001;
  J.turn = 16 * sw;
  const int nb =
      rose | J.nrj | J.ncj ? trace<true>(J, rose, row, sc, nj, blk) : trace<false>(J, false, row, sc, nj, blk);
  out = AlnHit{sc * J.P.unit, blk - nb, nb, nj};
  return nb > 0;
}

#include "band.h"
#include "over.h"

// Settings of the stage, in residues, read in align_init().
static int g_edge, g_redo, g_over, g_in;
static float g_whole;

// Residues taken on either side of the seeds of the seed search, for seeds that span `span` residues: aln.win plus the
// share aln.win1 of the span.
static int align_margin(int span) {
  static const float w0 = P("aln.win", 32), w1 = P("aln.win1", 0.25);
  return (int)w0 + (int)(w1 * span);
}

// Runs once, on one thread, before the first align(): reads the settings, builds the integer parameters and g_cache.
void align_init() {
  ALN.go = P("aln.go", 6);  // cost of opening a gap (DP units)
  ALN.ge = P("aln.ge", 1);  // cost of extending a gap (DP units)
  ALN.off = P("aln.off", 0);  // added to the offset of every match score (DP units)
  g_whole = P("aln.whole", 0.8);  // a window over this share of a chain takes all of it
  g_edge = (int)P("aln.edge", 6);  // a hit this near a window edge is searched again
  g_redo = std::max(2, (int)P("aln.redo", 64));  // the window is then widened by redo, 2 redo, ...
  g_turn = (int)P("aln.turn", 6);
  g_over = (int)P("aln.over", 48);  // residues taken beyond an insert
  g_in = (int)P("aln.in", 8);  // slack at the ends of an insert
  align_numbers();
  align_more(0);
  band::init();
  band::init_over();
}

// Ends the stage: the memory of the banded kernel is released for the next stages.
void align_done() {
  each_thread([] {
    band::spent.drop();
    band::OWN[0] = band::OWN[1] = nullptr;
  });
#if SS_V3
  for (int c = std::max(G.n, G.nall); c--;) g_cache[c].side = nullptr;
#endif
}

// Sets the integer parameters g_par, the letter table g_X and the range bounds g_up, g_down, g_most from the scale of
// the encoder.
void align_numbers() {
  IPar& r = g_par;
  const float step = 4 * G.escale;
  r.unit = step * (1 << SH);  // DP units per integer step of a cell
  r.ge = std::max(1, (int)std::lrintf(ALN.ge / r.unit));
  // gap opening beyond one extension, never negative
  r.o = std::max(r.ge, (int)std::lrintf(ALN.go / r.unit)) - r.ge;
  const int b = std::lrint((G.eoff + ALN.off) / step), c = G.xq[G.dz + 1] / 8 + 2;
  int far = 0;
  // The offset, with the terms that round the shifted sums to nearest and two gap extensions added.
  r.bias = b + (1 << (SH - 1)) - (1 << (LB - 1)) + (2 * r.ge << SH);
  for (int a = 0; a < NAA; a++)
    for (int x = 0; x < LN; x++) {
      // v: product of the letter columns (from G.dz + 2 on) of letters a and x; columns that are no letter get a
      // penalty.
      int v = x < NAA ? 0 : -((c + 4 + std::max(b >> SH, 0)) << (SH + 2));
      for (int k = G.dz + 2; k < G.xs && x < NAA; k++) v += G.xq[G.xs * a + k] * G.xt[G.xs * x + k];
      g_X[a][x] = ((v + 64) >> (LB + 2)) + (1 << (SH - LB - 1));
      far = std::max(far, std::abs(v) >> (SH + 2));
    }
  g_up = TOP + 2 * c + far + std::max(r.bias >> SH, 0);
  g_down = TOP + 2 * c + far - std::min(r.bias >> SH, 0);
  r.base = 2 * g_down + r.o + 2 * r.ge;
  // The most segments for which the room still holds a floor of JUMP_MIN, with a margin for the share of ipar().
  int n = 1;
  while (n < 1000 && room(n + 1) > 1.2 * JUMP_MIN / r.unit) n++;
  g_most = n * LN;
}

// The window to align for candidate c, in residues of the whole chains: the hit of the seed search with its margin.
static inline AlnWin window(const Cand& c) {
  const ChCache &A = g_cache[c.a], &B = g_cache[c.b];
  const int sa = c.pre_sa + A.lo, ea = c.pre_ea + A.lo, sb = c.pre_sb + B.lo, eb = c.pre_eb + B.lo,
            m = align_margin(std::max(ea - sa, eb - sb));
  AlnWin x{std::max<int>(A.lo, sa - m), std::min<int>(A.hi, ea + 1 + m), std::max<int>(B.lo, sb - m),
           std::min<int>(B.hi, eb + 1 + m)};
  // Where an insert lies at an end of the hit [s, e], the window reaches g_over residues beyond it, in both chains.
  if (A.nins | B.nins) {
    int lo = 0, hi = 0;
    auto over = [&](const ChCache& h, int s, int e, int& x0, int& x1) {
      const int y0 = x0, y1 = x1;
      for (int k = 0; k < std::min<int>(h.nins, MAXJ); k++) {
        const Skip& q = h.ins[k];
        if (s + g_in < q.c && q.c < y1 && e < q.d + g_in)
          x1 = std::max(x1, std::min<int>(h.L, q.d + g_over)), hi = g_over;
        if (e - g_in > q.d && q.d > y0 && s > q.c - g_in) x0 = std::min(x0, std::max(0, q.c - g_over)), lo = g_over;
      }
    };
    over(A, sa, ea, x.a0, x.a1);
    over(B, sb, eb, x.b0, x.b1);
    x.a0 = std::max(0, std::min(x.a0, sa - lo));
    x.b0 = std::max(0, std::min(x.b0, sb - lo));
    x.a1 = std::min<int>(A.L, std::max(x.a1, ea + 1 + hi));
    x.b1 = std::min<int>(B.L, std::max(x.b1, eb + 1 + hi));
  }
  // A window that covers most of a chain that is not a piece takes the whole chain.
  if (A.hi - A.lo == A.L && x.a1 - x.a0 > g_whole * A.L) x.a0 = 0, x.a1 = A.L;
  if (B.hi - B.lo == B.L && x.b1 - x.b0 > g_whole * B.L) x.b0 = 0, x.b1 = B.L;
  return x;
}

// Sets [lo, hi), the rows of A that the band covers for c. Returns 1 for a plain band, 2 if the seeds lie on both sides
// of an insert.
static inline int banded(const Cand& c, int& lo, int& hi) {
  const ChCache &A = g_cache[c.a], &B = g_cache[c.b];
  lo = A.lo + std::max(0, c.pre_sa - band::g_cut);
  hi = std::min<int>(A.hi, A.lo + c.pre_ea + 1 + band::g_cut);
  return 1 + ((A.nins | B.nins) && band::over(A, B, A.lo + c.pre_sa, A.lo + c.pre_ea, B.lo + c.pre_sb,
                                              B.lo + c.pre_eb, c.pre_d[0] - c.pre_d[1]));
}

// The chain that align() lays along the columns for c.
int align_column(const Cand& c) { return c.b; }

// Widens w by `by` residues, within the units, on each side where hit h comes within g_edge of an edge that can still
// move. Returns false if there is no such side.
static inline bool widen(AlnWin& w, const AlnHit& h, const ChCache& A, const ChCache& B, int by) {
  const Blk &u = h.blk[0], &v = h.blk[h.nb - 1];
  const bool lo = (w.a0 > A.lo && u.a < w.a0 + g_edge) || (w.b0 > B.lo && u.b < w.b0 + g_edge);
  const bool hi = (w.a1 < A.hi && v.a + v.n > w.a1 - g_edge) || (w.b1 < B.hi && v.b + v.n > w.b1 - g_edge);
  if (lo) w.a0 = std::min(w.a0, std::max<int>(A.lo, w.a0 - by)), w.b0 = std::min(w.b0, std::max<int>(B.lo, w.b0 - by));
  if (hi) w.a1 = std::max(w.a1, std::min<int>(A.hi, w.a1 + by)), w.b1 = std::max(w.b1, std::min<int>(B.hi, w.b1 + by));
  return lo || hi;
}

// Prefetches one cache line (16 residues from i on) of each plane of c that the banded kernel reads.
static inline void planes_ahead(const ChCache& c, int i) {
  for (int g = 0; g < NG + SS_NATIVE; g++) line_ahead(c.z + 4 * i + g * c.ld);
#if SS_V3
  line_ahead(c.side + i);
#endif
}

// Prefetch queue for what the banded kernel does not fetch itself: the columns (chain b) of pairs to come. Bit k of a
// mask stands for the 32 residues from (of->lo & ~31) + 32 k on.
struct Soon {
  const ChCache* of;  // the column chain that the masks refer to
  uint64_t asked, todo;  // groups requested so far; those still to prefetch

  // Prefetches the lowest waiting group of 32 residues.
  void one() {
    if (todo) {
      const int i = (of->lo & ~31) + 32 * _tzcnt_u64(todo);
      planes_ahead(*of, i);
      planes_ahead(*of, i + 16);
      todo &= todo - 1;
    }
  }

  // Queues the columns round the seeds of pair p that were not asked before; a new chain first empties the queue.
  void ask(const Cand& p) {
    enum { ROUND = 80 };  // columns taken on either side of the seeds

    if (of != g_cache + p.b) {
      while (todo) one();
      of = g_cache + p.b;
      asked = 0;
    }
    const uint64_t need = _bzhi_u64(~0ull << std::min(std::max(p.pre_sb - ROUND, 0) >> 5, 63),
                                    std::min((std::min(p.pre_eb + ROUND, of->hi - of->lo) >> 5) + 2, 64));
    todo |= need & ~asked;
    asked |= need;
  }
};

// Aligns candidates c[0 .. n): sets nhit, sw and aln, and replaces a, b by the whole chains (top), in whose
// numbering the blocks are. `more` candidates behind these, likely to come in the next call, are only prefetched. Each
// pair goes through the band or, if the band declines (result < 0), through windows of the full matrix.
// The blocks lie in thread-local memory that the thread's next call reuses.
void align(Cand* const* c, int n, int more) {
  static thread_local Cand* const* was;
  static thread_local Soon soon;
  const int all = n + more;
  if (was != c) {  // else the previous call has prefetched them
    for (int x = 0; x < n; x++) __builtin_prefetch(c[x], 1);
    for (int x = 0; x < n; x++) {
      __builtin_prefetch(g_cache + c[x]->a);
      __builtin_prefetch(g_cache + c[x]->b);
    }
  }
  was = c + n;
  static thread_local Blk *room, *end;
  Blk* at = room;
  // next, from, to: mode and band rows of the following pair, computed one pair ahead so that it can be prefetched.
  for (int x = 0, from, to, next = n ? banded(**c, from, to) : 0; x < n; x++) {
    Cand& k = *c[x];
    const Cand& e = *c[std::min(x + 1, all - 1)];
    AlnHit h;
    int by = g_redo / 2, nh = -1;
    const int how = next, lo = from, hi = to;
    const ChCache &A = g_cache[k.a], &B = g_cache[k.b];
    // Prefetch in stages: the record 16 pairs ahead, its cache entries 12 ahead, its columns 8 ahead.
    if (x + 16 < all) line_ahead(c[x + 16]);
    if (x + 12 < all) line_ahead(g_cache + c[x + 12]->a), line_ahead(g_cache + c[x + 12]->b);
    if (x + 8 < all) soon.ask(*c[x + 8]);
    soon.one();
    next = banded(e, from, to);
    {
      // d0, d1: diagonals (b - a) of the first and last seed in the whole chains; sa, ea: their rows, clipped to B.
      const int d0 = k.pre_d[0] + B.lo - A.lo, d1 = k.pre_d[1] + B.lo - A.lo, sa = std::max(A.lo + k.pre_sa, -d0),
                ea = std::min(A.lo + k.pre_ea, B.L - 1 - d1);
      const Blk two[2] = {{(uint16_t)sa, (uint16_t)(sa + d0), 1}, {(uint16_t)ea, (uint16_t)(ea + d1), 1}};
      const ChCache& N = g_cache[e.a];
      // band::g_tf is in 64ths of the seed span
      const int in = band::g_trim - ((k.pre_ea - k.pre_sa) * band::g_tf >> 6);

      enum { ONCE = 128 };  // most rows prefetched here at once

      // The kernel prefetches 16 rows of the next pair for every 12 of its own (band2.h: 16); the rows of the next pair
      // that this will not reach are prefetched here.
      for (int r = (from & ~15) + (hi - lo) / (12 + 4 * SS_V3) * 16, z = std::min(to, r + ONCE); r < z; r += 16)
        planes_ahead(N, r);
#if SS_V3
      for (int r = from & ~15, z = std::min(to, r + hi - lo); r < z; r += 16) line_ahead(N.side + r);
#endif
      // Seeds on both sides of an insert: align over it from the two end seeds. Else the plain band, and then an
      // attempt to extend the hit over an insert.
      if (how > 1 && ea > sa && ea + d1 > sa + d0 && band::step_over(A, B, h = AlnHit{0, two, 2, 0}, true, N, from))
        nh = 1;
      else if ((nh = band::align(A, B, lo, hi, std::max(lo, A.lo + k.pre_sa - in),
                                 std::min(hi, A.lo + k.pre_ea + 1 + in), d0, d1, N, from, h)) > 0 &&
               (A.nins | B.nins))
        band::step_over(A, B, h, false, N, from);
    }
    soon.one();
    // Full matrix in a window, repeated in a wider window while the hit comes near an edge.
    if (nh < 0) {
      AlnWin w = window(k);
      do nh = aln_pair(A.top, B.top, w, h);
      while (nh && widen(w, h, A, B, by *= 2));
    }
    k.a = A.top;
    k.b = B.top;
    k.nhit = nh;
    if (!k.nhit) continue;
    // Copy the blocks out of the kernel's buffer; 16 spare entries leave room for a whole vector store.
    if (h.nb + 16 > end - at) {
      const size_t m = 2 * (end - room + h.nb) + 1024;
      end = (at = room = tl_new<Blk>(m)) + m;
    }
#if SS_V3
    v8::spill(at, h.blk, h.nb * sizeof(Blk));
    k.sw = h.sw;
    k.aln = {at, h.nb};
    at += h.nb;
#else
    k.sw = h.sw;
    k.aln = {(Blk*)memcpy(at, h.blk, h.nb * sizeof(Blk)), h.nb};
    at += h.nb;
#endif
  }
}

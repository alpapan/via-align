// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean.h: records, feature columns and scoring models of the back end of list mode (lean.cpp and its parts lean_*.h,
// which form one translation unit).
// A candidate pair is a row (struct Ln, one cache line) with two block lists: the line being worked on and the line to
// be written. Each row also has NF feature columns of one quantised byte each, which small linear models read.
// From the alignment stage on, all positions are those of the chains as in their files (0-based).

#pragma once
#include "stages.h"
#include "aln.h"
#include "cpl.h"
#include "fit16.h"
#include "v8.h"
#include <numeric>
#include <sys/mman.h>

namespace {
// The feature columns of a row, one byte each: X(name, least, most); the range is quantised in 255 steps. Groups in
// order: both chains and the line (NPRED is empty, no model reads it); scores; evidence of neighbours and a spare byte;
// gapped alignment; path through a third chain; rigid fit.
#define FEATS(X)    \
  X(K300, 0, 2.6)   \
  X(K800, 0, 1.7)   \
  X(LMIN, 3, 8.4)   \
  X(LMAX, 3, 8.4)   \
  X(NPRED, 0, 2)    \
  X(LN, 2, 8.4)     \
  X(SRC, 0, 1)      \
  X(S0, -14, 18)    \
  X(S4, -14, 18)    \
  X(S1, -6, 14)     \
  X(CA, 0, 2.55)    \
  X(DL, 0, 2.8)     \
  X(DH, 0, 2.8)     \
  X(ZL, 0, 12.75)   \
  X(ZH, 0, 12.75)   \
  X(FREE, 0, 1)     \
  X(LPRE, 0, 5.6)   \
  X(PREZ, 2, 22.4)  \
  X(SW, 0, 2040)    \
  X(LSW, 2, 8.4)    \
  X(LSPMIN, 2, 8.4) \
  X(LSPMAX, 2, 8.4) \
  X(COVS, 0, 1)     \
  X(COVL, 0, 1)     \
  X(NBLK, 0, .25)   \
  X(SWN, 0, 400)    \
  X(SWL, 0, 400)    \
  X(MN, -14, 18)    \
  X(MX, -14, 18)    \
  X(LOV, 2, 8.4)    \
  X(OVS, 0, 1)      \
  X(LNP, 0, 5.1)    \
  X(LSUM, -2, 6)    \
  X(RND, 0, 8)      \
  X(QT3, 0, 6.4)    \
  X(QT8, 0, 6.4)    \
  X(QG0, 0, 6.4)    \
  X(QG12, 0, 6.4)   \
  X(QGN, 0, 6.4)    \
  X(QTS, 0, 1)      \
  X(QGA, 0, 5.1)    \
  X(QTB, 0, 5.1)    \
  X(QNB, 0, 6.4)    \
  X(QID, 0, 6.4)    \
  X(QDN, 0, 255)    \
  X(ID, 0, 1)       \
  X(PL, 0, 1)

// Column indices F_<name>. NF0 = columns in use; NF = NF0 rounded up to whole 64-byte vectors.
enum Feat {

#define X(n, lo, hi) F_##n,
  FEATS(X)
#undef X
      NF0,
  NF = (NF0 + 63) / 64 * 64
};

// Column names as text, indexed by Feat.
const char* const FNAME[] = {
#define X(n, lo, hi) #n,
    FEATS(X)
#undef X
};

// Dequantisation of column k: value = FLO[k] + FSTEP[k] * byte.
constexpr float FLO[] =
    {
#define X(n, lo, hi) lo,
        FEATS(X)
#undef X
},
                FSTEP[] = {
#define X(n, lo, hi) ((hi) - (lo)) / 255.f,
                    FEATS(X)
#undef X
};

// Quantises value v of column k to its byte, rounded and clamped to 0..255.
inline uint8_t to_byte(int k, float v) {
  return std::min(std::max(0, _mm_cvtss_si32(_mm_set_ss((v - FLO[k]) * (1 / FSTEP[k])))), 255);
}

// The columns of one row.
struct alignas(64) Cols {
  uint8_t q[NF];  // quantised bytes, indexed by Feat
};

// The models: after the alignment; of a path; after the rigid fit of a direct row and of a composed row (one made
// through a third chain); M_LAST and M_LAST + 1: the last model of either kind.
enum { M_ALN, M_PATH, M_FIT, M_CFIT, M_LAST, NMOD = M_LAST + 2 };

// One linear model over the column bytes, each byte clipped to [lo, hi] first.
struct alignas(64) Model {
  uint8_t lo[NF], hi[NF];
  int16_t w[NF];  // weights; per 64-column vector: even columns, then odd
  float unit, bias;
  uint32_t used;  // bit mask of the groups of four columns that are read
  uint64_t cols;  // bit mask of the columns that are read
  bool have;
};

Model MD[NMOD + 1];  // the extra last entry means no model: scores stay
#include "lean_vec.h"

// What the back end keeps of one whole chain.
struct Ch {
  cpl::Pts p;
  const fit16::Res* r;
  int L;
  float lnL, Lc, k300, k800;
  int u0, nu;  // its nu pieces (search units) in G.ch, from u0 on
  const Dun* un;  // its likely domains
};

Ch* C;  // all chains, NC of them
int NC;
Dun* U4;  // the first four likely domains of every chain

// Pointer to blocks in the low 48 bits of a word. The high 16 bits are free for other data (q()) and survive an
// assignment of the pointer.
struct At {
  uint64_t x;

  operator const Blk*() const { return (const Blk*)_bzhi_u64(x, 48); }

  const Blk* operator=(const Blk* p) {
    x = (x & ~0ull << 48) | (uint64_t)p;
    return p;
  }

  const Blk* operator=(const At& p) { return *this = (const Blk*)p; }

  uint32_t q() const { return x >> 48; }
};

enum { SPARE = 1, WON = 2 };  // bits of Ln::round in a direct row, see there

// A row: the working record of a candidate pair and its line, exactly one cache line, copied as one vector. The area of
// pose is reused later, see Known and Memo.
struct alignas(64) Ln {
  int32_t a, b;  // the two chains
  // w: blocks of the line being worked on; o: blocks of the line to be written. From the fit on their spare 16 bits
  // hold the columns QT3, QTS (in w) and ID, PL (in o).
  At w, o;
  uint16_t nw, no, a0, a1, b0, b1;  // blocks in w, in o; the stretches of a and b that w spans
  float s;  // current score

  // round: round of the walk; in a direct row the bits SPARE and WON (WON: its line is that of a path). pair: takes the
  // place of both once the families are made (lean_link.h).
  union {
    struct {
      uint8_t src, round;
    };

    uint16_t pair;
  };

  uint16_t len;  // aligned pairs in w
  // again: a composed row whose pair has another row; path: holds src from the last test on; tried: set by lean_mend.h;
  // summed, counted: which parts of Memo are valid.
  uint8_t again : 1, path : 1, tried : 1, summed : 1, counted : 1;
  uint8_t got;  // what the polish found (got_of()); 0: none yet
  sup::Kept pose;  // superposition of w, from its fit

  Ln& operator=(const Ln& l) {
    put(this, vi(&l));
    return *this;
  }
};

// A line of an earlier run (lean_db.h) keeps this in place of the pose. fit: its pairs that fit; own, said: the pair's
// own score and the printed one, KNOWN steps a unit; side: for each end the bytes DL, ZL of evidence(); node: for each
// end the node of families().
struct __attribute__((packed, aligned(2))) Known {
  uint16_t fit;
  int16_t own, said;
  uint8_t side[2][2];
  int32_t node[2];
};

enum { KNOWN = 256, UNHEARD = 255 };  // fixed-point steps a score unit; byte value for none

// The Known record that overlays the pose of l.
inline Known& known(const Ln& l) { return *(Known*)&l.pose; }

// A tested line caches here what lean_own.h would otherwise compute again from the blocks of o: the sums of head2.h
// (valid if Ln::summed) and what the counts add to either score (valid if Ln::counted). Code that changes o other than
// through renew() must clear both flags.
struct Memo {
  float dot, net, by[2];
};

// The Memo of l: the last sizeof(Memo) bytes of the row, from two bytes into the pose on.
inline Memo& memo(const Ln& l) {
  static_assert(offsetof(Ln, pose) + 2 + sizeof(Memo) == sizeof(Ln), "behind fit_of()");
  return ((Memo*)(&l + 1))[-1];
}

// LN: the NL rows; the ND direct rows come first. FN: the columns of the rows before NW0. The columns of later rows
// wait behind them, from row RING on, until the row is fitted; then only the columns in the mask KEEP, which later
// models read, stay, packed in PKD at KB bytes a row.
Ln* LN;
Cols* FN;

// CAPL: capacity in rows, of which ASKED is reserved for the pairs of queries (picked()).
int64_t NL, ND, CAPL, ASKED, NW0 = INT64_MAX, RING;
uint64_t KEEP;
int KB;
uint8_t* PKD;
Grow g_ln, g_fn, g_kc;  // page supply of LN, FN and PKD

enum { TRIAL = 8192 };  // room behind the rows for working copies, in rows

// The columns of a row; valid only for rows before NW0.
inline Cols& cols(const Ln& l) { return FN[&l - LN]; }

// The columns of row i while it waits for its fit.
inline Cols* unfit(int64_t i) { return FN + (i < NW0 ? i : NW0 + i - RING); }

// Makes the pages of the row arrays ready for rows [0, n); PKD with one vector of slack.
inline void rows_upto(int64_t n) {
  g_ln.upto(LN + n);
  g_fn.upto(unfit(n));
  if (KB) g_kc.upto(PKD + KB * (n - NW0) + 64);
}

thread_local Blk *t_at, *t_end;  // the thread's current stretch of free blocks

// Very large folders (TIDY): each thread's blocks lie in a pool of their own, so that tidy() can release those that no
// row holds any more. at, end point to the owning thread's t_at, t_end.
struct Yard {
  Pool pool;
  Blk **at = &t_at, **end = &t_end;
  Yard* next;
};

std::atomic<Yard*> YARDS;  // lock-free list of the yards of all threads
bool TIDY;

// Memory from the calling thread's yard, which is created and linked into YARDS at the first call.
__attribute__((noinline)) void* yard(size_t bytes) {
  static thread_local Yard* y;
  if (!y)
    for (y = new Yard, y->next = YARDS; !YARDS.compare_exchange_weak(y->next, y);) {}
  return y->pool.get(bytes);
}

// Returns space for n blocks plus a vector of slack behind them, without reserving it; took(n) then says how many of
// them stay.
inline Blk* room(size_t n) {
  enum { MORE = 1 << 13, VEC = 11 };  // blocks fetched at a time; blocks of slack

  if (__builtin_expect(t_at + n + VEC > t_end, 0)) {
    const size_t m = n + MORE;
    t_at = (Blk*)(TIDY ? yard(m * sizeof(Blk)) : tl_alloc(m * sizeof(Blk), 64));
    t_end = t_at + m;
  }
  return t_at;
}

inline void took(size_t n) { t_at += n; }

// While an Aside lives, room() on this thread takes blocks from a buffer that is used again: for the blocks of working
// copies, which last only until the next Aside on that buffer. The destructor restores the former stretch.
struct Aside {
  enum { FEW = 1 << 13 };  // blocks of the thread's own buffer

  Blk *at = t_at, *end = t_end;  // the saved stretch

  Aside(Blk* p, size_t n) {
    t_at = p;
    t_end = p + n;
  }

  Aside() : Aside(own(), FEW) {}

  ~Aside() {
    t_at = at;
    t_end = end;
  }

  // The thread's own buffer of FEW blocks, 64-byte aligned, allocated once.
  static Blk* own() {
    static thread_local Blk* const p = tl_new<Blk>(FEW, 64);
    return p;
  }
};
#if SS_NARROW
// Copies n blocks (6 bytes each) from b to o and touches no byte beyond them: the last 32-byte or 8-byte piece is moved
// back so that it ends at the end and overlaps the one before.
V8 void copy(Blk* o, const Blk* b, int n) {
  char* to = (char*)o;
  const char* p = (const char*)b;
  const long m = 6 * n;
  if (m >= 32)
    for (long k = 0, last = m - 32;; k += 96) {
      V8_ALL (j, 3) {
        const long at = std::min(k + 32 * j, last);
        v8::st(to + at, v8::ld(p + at));
      }
      if (__builtin_expect(k + 64 >= last, 1)) return;
    }
  if (m > 6)
    V8_ALL (j, 4) {
      const long at = std::min(8l * j, m - 8);
      memcpy(to + at, p + at, 8);
    }
  else if (m) *o = *b;
}
#endif
// Copies n blocks into the thread's block memory and returns the copy.
inline const Blk* keep(const Blk* b, int n) {
  Blk* o = room(n);
  took(n);
#if SS_NARROW
  return copy(o, b, n), o;
#endif
  // Ten blocks (30 words) a vector: the load is masked to the blocks left, the full-width store may run into the slack
  // that room() leaves.
  for (int k = 0; k < n; k += 10)
    _mm512_storeu_si512(o + k, _mm512_maskz_loadu_epi16(_bzhi_u32(~0u, 3 * std::min(n - k, 10)), b + k));
  return o;
}

// Very large folders (TIDY): copies the blocks that rows still hold into new pools and drops the old pools of all
// threads. Precondition: only rows hold blocks, and w and o of a row are the same blocks.
void tidy() {
  int64_t all = 0;
  for (int64_t i = 0; i < NL * TIDY; i++) all += LN[i].no;
  if (!all) return;
  std::vector<Pool> was;
  for (Yard* y = YARDS; y; y = y->next) was.push_back(std::exchange(y->pool, Pool())), *y->at = *y->end = nullptr;
  for (int64_t i = 0; i < NL; i++)
    if (Ln& l = LN[i]; line_ahead(LN[std::min(i + 16, NL - 1)].o), l.no) l.w = l.o = keep(l.o, l.no);
  for (Pool& p : was) p.drop();
}

// Gives row l the new written line b[0 .. n). Precondition: l alone holds the blocks of o. They are overwritten in
// place if n <= l.no (not for copies behind the rows); else o becomes `at`, if given, or a copy of b.
// Clears the memo flags summed and counted.
inline void renew(Ln& l, const Blk* b, int n, const Blk* at = nullptr) {
  Blk* o = (Blk*)&l.o[0];
  const bool over = n <= l.no && &l < LN + NL;
  if (!over) l.o = at ? (took(n), at) : keep(b, n);
#if SS_NARROW
  else if (true) copy(o, b, n);
#endif
  else
    // Ten blocks (30 words of 16 bits) a vector; the mask stops at the last block.
    for (int k = 0; k < n; k += 10) {
      const __mmask32 m = _bzhi_u32(~0u, 3 * std::min(n - k, 10));
      _mm512_mask_storeu_epi16(o + k, m, _mm512_maskz_loadu_epi16(m, b + k));
    }
  l.no = n;
  l.summed = l.counted = 0;
}

enum { NLN = 8192 };  // size of LG: whole numbers with a tabulated logarithm

float LG[NLN];  // table behind ln_of(), indexed by the whole number

// The score cutoff from which a line counts as sure (setting out.sure).
inline float sure_score() { return P("out.sure", 2.9); }

// A cap on work in counted units: the setting is an amount a residue, times the residues searched (PL.res).
inline double cap_of(const char* name, double def) { return P(name, def) * PL.res; }

// cost[0 .. n) holds the costs of n classes, the best last. The best classes go on as far as `room` holds their costs;
// returns the index of the first that goes on, and reports the share of the cost that is left undone.
inline int held_from(const double* cost, int n, double room) {
  const int all = n;
  while (n > 0 && (room -= cost[n - 1]) >= 0) n--;
  if (n) work_left(std::accumulate(cost, cost + n, 0.) / std::accumulate(cost, cost + all, 0.));
  return n;
}

// An allowance for work at the low price: the setting is an amount a residue, times PL.own.
inline double room_of(const char* name, double def) { return P(name, def) * PL.own; }

// Two thresholds on n classes of cost, `step` classes to a factor e above `price`, the best last. Classes from `high`
// on always go on; lower ones as far as the allowance `room` holds their costs. The costs of the classes that do not go
// on are set to 0; returns the index of the first class that goes on.
inline int paid_from(double* cost, int n, int step, float price, float high, double room) {
  while (n > 0 && (room -= cost[n - 1]) >= 0) n--;
  n = std::min<int>(n, std::max(0l, lrintf(step * ln(high / price))));
  std::fill_n(cost, n, 0);
  return n;
}

// Tabulated logarithm of x; x is limited to NLN - 1.
inline float ln_of(int x) { return LG[std::min<int>(x, NLN - 1)]; }

// Reads the linear models MD from lean.bin and converts them to work on the byte columns: weights as 16-bit integers in
// steps of `unit`, the lower ends of the column ranges folded into the bias, clip limits as bytes.
void read_models() {
  const Blob b = model_file("lean.bin");
  model_fits(b.n >= 8, "lean.bin");
  if (b.n < 8) return;
  const char* p = (const char*)b.p;
  const char* e = p + b.n;
  float W[NMOD][NF] = {};
  while (p < e) {  // a text line: model, column name, weight, least, most
    char* q;
    const int m = strtol(p, &q, 10);
    const char* nm = q + 1;
    const char* ne = strchr(nm, ' ');
    if (!ne || q == p) break;
    const float w = strtof(ne, &q), lo = strtof(q, &q), hi = strtof(q, &q);
    p = q + 1;
    if (m >= NMOD) continue;
    Model& M = MD[m];
    M.have = true;
    if (!strncmp(nm, "ONE ", 4)) M.bias += w;  // the name ONE is the constant term
    for (int k = 0; k < NF0; k++)
      if (!strncmp(nm, FNAME[k], ne - nm) && !FNAME[k][ne - nm])
        W[m][k] = w * FSTEP[k], M.bias += w * FLO[k], M.lo[k] = to_byte(k, lo), M.hi[k] = to_byte(k, hi);
  }
  for (int m = 0; m < NMOD; m++) {
    float most = 1e-9f;
    for (int k = 0; k < NF; k++) most = std::max(most, std::abs(W[m][k]));
    MD[m].unit = most / 32000;  // the largest weight becomes 32000, within 16 bits
    // Within each 64 columns the weights of the even columns come first, then those of the odd ones, as eval() reads
    // them. used: a bit for each group of four columns with a weight; cols: a bit for each column.
    for (int k = 0; k < NF; k++)
      MD[m].w[k / 64 * 64 + (k & 1) * 32 + k % 64 / 2] = lrintf(W[m][k] / MD[m].unit),
                                                    MD[m].used |= (W[m][k] != 0) << k / 4,
                                                    MD[m].cols |= uint64_t(W[m][k] != 0) << k;
  }
}

// Score of model m on the columns f: each byte is clipped to the model's [lo, hi] and multiplied by its 16-bit weight.
inline float eval(int m, const Cols& f) {
  const Model& M = MD[m];
  __m512i s = _mm512_setzero_si512();
  for (int k = 0; k < NF; k += 64) {
    const __m512i x = _mm512_min_epu8(_mm512_max_epu8(_mm512_load_si512(f.q + k), _mm512_load_si512(M.lo + k)),
                                      _mm512_load_si512(M.hi + k));
    s = _mm512_add_epi32(
        s,
        // even bytes as 16-bit words
        _mm512_add_epi32(_mm512_madd_epi16(_mm512_maskz_mov_epi8(0x5555555555555555ull, x), _mm512_load_si512(M.w + k)),
                         _mm512_madd_epi16(_mm512_srli_epi16(x, 8), _mm512_load_si512(M.w + k + 32))));  // odd bytes
  }
  return M.bias + M.unit * _mm512_reduce_add_epi32(s);
}

// Per-chain values in plain arrays, for gathers into vector lanes.
struct Dense {
  float *lnL, *Lc, *L;  // ln and number of the residues kept; length
  uint32_t* lot;  // pseudo-random word by place in folder; a pair's is the sum

  struct Of {
    // q: the bytes of K300, K800, LMIN, LMAX; l: length | chance of the insert << 16. Added by worth.h: ins: the
    // likeliest long insert (from | to << 16); at: the first part.
    uint32_t q, l, ins, at;
  }* of;
} D;

// Fills D from C[0 .. NC); of Dense::Of only q and the length in l are set here.
void dense_init() {
  static_assert(F_K300 == 0 && F_K800 == 1 && F_LMIN == 2 && F_LMAX == 3, "one dword");
  D.lnL = tl_new<float>(NC);
  D.Lc = tl_new<float>(NC);
  D.L = tl_new<float>(NC);
  D.of = tl_new<Dense::Of>(NC + 1, 16);
  D.lot = tl_new<uint32_t>(NC);
  uint64_t k = 0;
  const uint64_t M = 0xbddd422d07e9240bull;
  // The k-th draw is a multiplicative hash of the counter k. Chains take theirs in the order of their units in G.ch,
  // the remaining draws go to the numbers from k on, up to NC.
  auto lot = [&](int c) {
    const uint64_t z = ++k * M;
    D.lot[c] = (z ^ z >> 32) * M >> 32;
  };
  for (int u = 0; u < G.n; u += std::max(G.ch[u].npc, 1)) lot(G.ch[u].parent);
  while ((int)k < NC) lot(k);
  for (int i = 0; i < NC; i++) {
    const Ch& c = C[i];
    D.lnL[i] = c.lnL;
    D.Lc[i] = c.Lc;
    D.L[i] = c.L;
    D.of[i] = {to_byte(F_K300, c.k300) | to_byte(F_K800, c.k800) << 8 | to_byte(F_LMIN, c.lnL) << 16 |
                   (uint32_t)to_byte(F_LMAX, c.lnL) << 24,
               (uint32_t)c.L};
  }
}

// Of sixteen pairs of chains, the mask of those that may be written: with two folders the pairs across; beside lines of
// earlier runs (G.some()) the pairs with a chain before G.n0 and both chains before G.nchain; else all.
inline __mmask16 across(VI a, VI b) {
  return G.dir2     ? _mm512_cmplt_epi32_mask(a, vi(G.n0)) ^ _mm512_cmplt_epi32_mask(b, vi(G.n0))
         : G.some() ? _mm512_mask_cmplt_epi32_mask(_mm512_cmplt_epi32_mask(greater(a, b), vi(G.nchain)), lesser(a, b),
                                                   vi(G.n0))
                    : 0xffff;
}

std::vector<int32_t> QUERY;  // by chain: nonzero for a query

// True if only the lines of queries are written and the queries are marked in QUERY, not numbered before G.n0.
inline bool picked() { return G.only && !G.some(); }

// Of sixteen pairs, those whose lines are written: across(), and where picked() holds, one chain must be a query.
inline __mmask16 written(VI a, VI b) {
  const __mmask16 m = across(a, b);
  if (!picked()) return m;
  const VI q = _mm512_or_si512(pick(QUERY.data(), a), pick(QUERY.data(), b));
  return _mm512_mask_test_epi32_mask(m, q, q);
}

// The same for one pair.
inline bool written(int a, int b) { return !G.within(a, b) && (!picked() || QUERY[a] | QUERY[b]); }

// Counts by chain what a limit has left out, for the status file; only pairs that would be written count.
struct Lost : Left {
  Lost(const char* what) : Left{what} {}

  void operator()(int a, int b) {
    if (written(a, b)) Left::operator()(a, b);
  }

  void none() {  // clears the counts
    if (n) std::fill_n(n, NC, 0);
  }

  void from(int x, int to) {  // a step was left undone for the chains [x, to)
    for (; x < to; x++) one(x);
  }
};

// The records Dense::Of of both chains of sixteen pairs: a[k], b[k] hold dword k of the record, a lane a pair.
struct Ends {
  VI a[4], b[4];

  Ends(VI x, VI y) {
    four(D.of, x, a);
    four(D.of, y, b);
  }
};

// The first four columns of sixteen pairs: the larger byte of the two chains for K300, K800, LMAX, the smaller for
// LMIN.
inline void pair_feats(const Ends& e, Sheet& f) {
  f.x[0] = _mm512_mask_min_epu8(_mm512_max_epu8(e.a[0], e.b[0]), 0x4444444444444444ull, e.a[0], e.b[0]);
}

// Where a field of Ln lies in the output of heads(): index of its dword, and its bit offset within that dword.
#define HEAD_AT(x) (offsetof(Ln, x) / 4)
#define HEAD_BIT(x) (offsetof(Ln, x) % 4 * 8)

// Transposes the rows l[0 .. n), n <= 16, a lane a row: h[HEAD_AT(field)] holds that dword of all rows; lanes from n on
// repeat row n - 1. Q: groups of four dwords that are read. Also prefetches the rows 32 to 47 ahead.
template <int Q = 3> inline void heads(const Ln* l, int n, VI* h) {
  static_assert(
      sizeof(Ln) == 64 && offsetof(Ln, a0) % 4 == 0 && offsetof(Ln, nw) % 4 == 0 && offsetof(Ln, len) % 4 == 2,
      "as the readers take it");
#if SS_NARROW
  for (int k = 0; k < 16; k++) line_ahead(l + 32 + k);
  return turned<Q>([&](int k) { return l + std::min(k, n - 1); }, h);
#endif
  VI r[16];
  for (int k = 0; k < 16; k++) {
    r[k] = _mm512_load_si512(l + std::min(k, n - 1));
    line_ahead(l + 32 + k);
  }
  turn(r, [&](int g, VI v) { h[g] = v; });
}

// The columns that are stored in the rows themselves, in the two spare bytes of Ln::w (QT3, QTS) and Ln::o (ID, PL).
constexpr uint64_t HELD = 1ull << F_QT3 | 1ull << F_QTS | 1ull << F_ID | 1ull << F_PL;

// The HELD columns of one row, laid out as Cols; only the bytes of HELD mean anything.
inline VI held(const Ln& l) { return _mm512_mask_mov_epi8(vi(l.w.q() << 16), 3ull << F_ID, vi(l.o.q() << 8)); }
#if SS_V3
// Shuffle tables for rows packed in 16 bytes (KB == 16). PACK[0]: packing, within each 16 columns; PACK[1]: for each
// column its packed byte (128 gives zero); PACK[2]: 255 for columns that are not kept, 0 for kept ones.
alignas(64) uint8_t PACK[3][NF];

inline void pack_init() {
  memset(PACK, 128, sizeof PACK);
  for (int k = 0, n = 0; k < NF; k++)
    if (KEEP >> k & 1) PACK[0][(k & 48) + (n & 15)] = k & 15, PACK[1][k] = n++, PACK[2][k] = 0;
    else PACK[2][k] = 255;
}
#endif
// The columns of row i after its fit. Before NW0 they are read from FN; from NW0 on they are expanded from the packed
// bytes in PKD, and only the columns of KEEP and HELD mean anything.
inline Cols cols_of(int64_t i) {
  Cols f;
  static_assert(NF == 64, "one vector");
  const uint8_t* p = PKD + KB * (i - NW0);
#if SS_V3
  if (KB == 16 && i >= NW0) {
    using namespace v8;
    const Y x = twice(p), w = all(LN[i].w.q() << 16),
            o = _mm256_blendv_epi8(w, all(LN[i].o.q() << 8), _mm256_setr_epi32(0, 0, 0, 0xffff00, 0, 0, 0, 0));
    static_assert(F_ID == 45, "as the blend has it");
    st(f.q, any(_mm256_shuffle_epi8(x, ld(PACK[1])), both(w, ld(PACK[2]))));
    st(f.q + 32, any(_mm256_shuffle_epi8(x, ld(PACK[1] + 32)), both(o, ld(PACK[2] + 32))));
    return f;
  }
#endif
  put(f.q, i < NW0 ? vi(FN + i)
                   : _mm512_mask_expand_epi8(held(LN[i]), KEEP,
                                             KB ? _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)p))
                                                : vi(0)));
  return f;
}

// Prefetches what cols_of(i) will read.
inline void cols_ahead(int64_t i) {
  const char* p = i < NW0 ? (char*)(FN + i) : (char*)PKD + KB * (i - NW0);
  line_ahead(p);
  line_ahead(p + 31);
}

// Stores the columns of row i: whole in FN before NW0, from there on only the columns of KEEP, packed in PKD.
inline void cols_put(int64_t i, const Cols& f) {
#if SS_V3
  if (KB == 16 && i >= NW0) {
    using namespace v8;
    const Y x = any(_mm256_shuffle_epi8(ld(f.q), ld(PACK[0])), _mm256_shuffle_epi8(ld(f.q + 32), ld(PACK[0] + 32)));
    return _mm_storeu_si128((__m128i*)(PKD + 16 * (i - NW0)),
                            _mm_or_si128(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
  }
#endif
  if (i < NW0) FN[i] = f;
  else if (KB)
    _mm512_mask_storeu_epi8(PKD + KB * (i - NW0), _bzhi_u64(~0ull, KB), _mm512_maskz_compress_epi8(KEEP, vi(f.q)));
}

// Fills o with the row numbers from .. to - 1 by falling score, ties in rising order: a stable counting sort on a
// 16-bit key.
template <class Score> void order(std::vector<int32_t, Raw<int32_t>>& o, int64_t from, int64_t to, Score score) {
  const size_t n = to - from;
  o.reserve(n + 16);
  // 1024 steps a unit of score, clipped to about -32 .. 32
  auto key = [&](int64_t i) { return (uint32_t)std::max(0.f, std::min(65535.f, 32768 - 1024 * score(i))); };
  // From 2^20 rows on: one pass over all 65536 keys, without a scratch buffer; score() is called twice a row.
  if (n >> 20) {
    std::vector<uint32_t> at(65537);
    for (int64_t i = from; i < to; i++) at[key(i) + 1]++;
    for (int q = 0; q < 65536; q++) at[q + 1] += at[q];
    o.resize(n);
    for (int64_t i = from; i < to; i++) o[at[key(i)]++] = i;
    return;
  }
  // Else two passes of a radix sort by bytes, on records key << 32 | row.
  Lazy<uint64_t> bf(2 * n + 1);
  bf.upto(2 * n);
  uint64_t *k = bf.p, *t = k + n;
  uint32_t h[2][257] = {};
  for (int64_t i = from; i < to; i++) {
    const uint32_t x = key(i);
    k[i - from] = (uint64_t)x << 32 | i;
    h[0][(x & 255) + 1]++;
    h[1][(x >> 8) + 1]++;
  }
  for (int q = 0; q < 256; q++) h[0][q + 1] += h[0][q], h[1][q + 1] += h[1][q];
  for (size_t i = 0; i < n; i++) t[h[0][k[i] >> 32 & 255]++] = k[i];
  o.resize(n);
  for (size_t i = 0; i < n; i++) o[h[1][t[i] >> 40]++] = t[i];
}

}

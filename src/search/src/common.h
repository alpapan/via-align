// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// common.h: the records that all stages share (chains, alignments, candidates, the global context G) and the common
// services: clock, settings, model files, threads, fault and limit handling, status notes, memory.
// All positions inside the program are 0-based; only the output is 1-based.
// Terms used in the comments of all files:
// - list: the output of a folder search. line: one alignment of two chains in it, made of blocks (gapless runs of
// aligned residue pairs). Of the two chains A is the shorter.
// - row: the working record of a candidate pair of chains and its line (struct Ln in lean.h). unit: a chain, or a piece
// of a long chain, as the seed search and the first alignment see it.
// - own score: the score of a line from its two chains and its blocks alone. own lDDT: the lDDT of one aligned pair
// within its line; the pair fits if that is 0.4 or more. couple: two aligned pairs whose distances are compared.
// - polish: refinement of a line on the coordinates. walk: new lines composed of two lines through a third chain. short
// line, stub: a core of two blocks that is printed in place of a full line.
// - price, allowance, cap: thresholds and limits on counted work (plan.cpp). by lot: by a fixed pseudo-random draw (the
// names Lot and LOT mean a batch).
// - Most files named x2.h or x_v3.h hold 256-bit forms of kernels of x.h (dom2.h, head2.h and pol2.h do not), x4.h
// 512-bit forms, x_neon.h NEON forms (simd.h). Every form must give the same results as the others.

#pragma once
#include <cstdint>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <deque>
#include <functional>
#include <algorithm>
#include <atomic>
#include <array>
#include <numeric>
#include <string_view>
#include <tuple>
#include <utility>
#include <csetjmp>
#include "planes.h"
#include "simd.h"
#include "mem.h"

// One-letter codes. Chain::aa holds an index into AA1 (20 = unknown).
static const char AA1[] = "ACDEFGHIKLMNPQRSTVWYX";

enum { AA_X = 20, NAA = 21 };

enum { A_N, A_CA, A_C, NATOM };  // atom slots of Chain::x, y, z

enum { MAXL = 65000 };  // limit on chain length, so that positions fit uint16_t

enum { PADL = 64 };  // every per-residue array has >= PADL spare entries after L

static const float FARPAD = 2.0e4f;  // padding coordinate, beyond what a file's columns can hold

// A predicted domain: nseg segments of residues [s[k], e[k]).
struct Dom {
  int nseg;
  uint16_t s[4], e[4];
  float p;
};

// A likely domain, numbered as in the file: residues s .. s + n - 1. small, large: its term in the odds that it is the
// true domain, as the smaller and as the larger unit of a pair (gate.h). In the list Chain::unit the likeliest comes
// first; entries with n = 0 end the list and fill it up to four.
struct Dun {
  uint32_t s, n;
  float small, large;
};

// A likely insert, residues [c, d). price: what the alignment stage pays to step over it, in DP units (see
// Ctx::escale).
struct Skip {
  uint16_t c, d;
  float p, price;
};

// One protein chain. After mask() it is the cut chain (full and orig lead back to the file); after make_units() it is a
// search unit, a chain or a piece of a long chain (parent and top lead back).
struct Chain {
  const char* id;  // chain id, idlen characters long
  int idlen;
  int L;  // number of residues
  // Coordinates, one array per atom slot (A_N .. A_C), 64-byte aligned, padded with FARPAD behind L.
  float* x[NATOM];
  float* y[NATOM];
  float* z[NATOM];
  uint8_t* aa;  // index into AA1
  uint8_t* plddt;  // pLDDT 0..100 (100 for experimental chains)
  bool predicted;  // the B column is a confidence (pLDDT); see model_or_solved()
  bool ca_only;  // N, C or O missing in the file for some residue; see catrace()
  bool bare;  // one residue name throughout: the sequence is unknown
  bool query;  // with G.only set: the lines of this chain are written
  uint8_t solved;  // why a model is read as solved, or 0; see model_or_solved()
  // mask() cuts disordered stretches out of predicted chains, and all stages work on the cut chain. full is the chain
  // as in the file (its letters alone; equal to this if nothing was cut); orig[i] is the residue of full for residue i (null
  // if nothing was cut).
  const Chain* full;
  const uint16_t* orig;
  // ZG + 1 planes of one word per residue, zld bytes apart (enc.cpp). PADL words before and behind each
  // plane may be read and hold arbitrary values.
  uint8_t* zp;
  int zld;
  int nins;
  Skip* ins;  // nins likely inserts, by falling p
  // Filled by make_units(): index of the chain as loaded (ids sorted). Units of one chain are adjacent in G.ch.
  int parent;
  // A long chain is searched in npc pieces (piece[k], from cut_chain()). A piece starts at residue off of its chain,
  // which is G.ch[top].
  int npc, off, top;
  Dom* piece;
  Dun* unit;  // likely domains, see Dun
  void* ext[3];  // private data of a stage, indexed by EXT_*
};

// Slots of Chain::ext, used by lean.cpp and preseed.cpp.
enum { EXT_POL, EXT_EXACT, EXT_SEED };

// A gapless block: residues a .. a+n-1 of chain A aligned to b .. b+n-1 of chain B.
struct Blk {
  uint16_t a, b, n;
};

// An alignment: nb blocks that ascend in both chains. The block memory comes from tl_alloc and is never freed.
struct Aln {
  Blk* blk = nullptr;
  int nb = 0;

  int len() const {  // number of aligned residue pairs
    int s = 0;
    for (int k = 0; k < nb; k++) s += blk[k].n;
    return s;
  }
};

// A candidate pair from the seed search (stage PRE), with its alignment and scores. It fills one cache line.
struct alignas(64) Cand {
  int a, b;  // chain indices; L[a] <= L[b] (ties: a < b); A = a, B = b
  float pre = 0;  // raw score of the seed search (PRE)
  float prez = 0;  // normalised PRE score, set by the selection
  uint16_t pre_ea = 0xffff, pre_eb = 0xffff;  // end of PRE's best hit in a and b, if known
  uint16_t pre_sa = 0, pre_sb = 0;  // approximate start of that hit
  int32_t pre_d[2] = {};  // diagonals (b - a) of its first and last seed
  uint8_t nhit = 0;  // 1: align() has found a hit
  float sw = 0;  // score of the hit found by align()
  Aln aln;  // its blocks
};

// A compact copy of what the users of PreList ask of a unit: len = Chain::L, kin = Chain::parent, all = L of the whole
// chain, off = Chain::off, hole = likely_hole(), npc = Chain::npc.
struct Facts {
  const void* keys;
  int len, kin, all, off;
  uint32_t hole;
  uint16_t npc;
};

// The pairs of units that the seed search found, each once, as parallel arrays of n entries. a > b are the G.rank[]
// values of the two units; s = score (low 16 bits, in steps of `unit` nats) | hits << 16; first, last = first and last
// hit of the best chain of hits, each as position in a << 16 | position in b.
struct PreList {
  size_t n = 0;
  uint32_t *a = nullptr, *b, *s, *first, *last;
  float unit, nat;  // nats per step: of s; of the products of row[]
  const int8_t** row = nullptr;  // by rank: the bytes of lookk.h, if there are any
  const Facts* of;  // by rank: the facts of each unit
};

// The global state of a run; G is its single instance.
struct Ctx {
  void (*listed)() = nullptr;  // load() calls it once the chain count is known, before reading
  int n = 0;  // chains loaded, sorted by id
  // nchain: number of chains before make_units(). From then on n counts units, and the chains that were cut into pieces
  // lie behind the units, up to index nall.
  int nchain = 0, nall = 0;
  int n_folder = 0;  // chains in the folder
  // Two folders searched against each other: the chains as loaded (Chain::parent) from n0 on belong to the second
  // folder, and only pairs across the folders are written.
  const char* dir2 = nullptr;
  int n0 = 0;

  // A line of an earlier run (SS_KNOWN): chains a < b numbered as Chain::parent, blocks numbered as in the files.
  struct Told {
    int32_t a, b;
    float own;  // own score of the line
    uint16_t nb;  // number of blocks
    bool copy;
    uint64_t at;
  };

  // told: the lines of SS_KNOWN between chains of this run, one per pair.
  std::vector<Told> told;
  std::vector<Blk> told_blk;
  // known: the chains before n0 are queries; lines between the others come from earlier runs (lean_db.h) and are not
  // searched again.
  bool known = false;

  bool some() const { return known; }

  // True if the pair (indices as loaded) lies on one side: with two folders, both chains in the same folder; otherwise,
  // with known, both chains at or beyond n0.
  bool within(int a, int b) const {
    return dir2 ? (a < n0) == (b < n0) : some() && a >= n0 && b >= n0;
  }

  const char* db = nullptr;  // file of a database (db.h), or the folder of its parts
  bool fuse = false;  // the lines are held back and fused at the end (db_fuse.h)
  bool only = false;  // only lines of queries (Chain::query) are written
  bool form = false;  // process handles one part of a database
  int side = 1;  // database parts queried side by side, sharing the memory
  Chain* ch = nullptr;  // the chains or units, see n and nall
  std::vector<int> bylen;  // chain indices by rising length (ties by index)
  std::vector<int> rank;  // inverse: rank[bylen[r]] = r
  int64_t residues = 0;  // total residues, as in the files
  int maxL = 0;  // longest chain in the files
  // xq, xt: what a residue letter adds to an embedding row, xs bytes per letter; from column dz + 2 on the row holds
  // that alone.
  int dz = 0;
  static const int xs = 64;
  const int8_t *xq, *xt;
  float escale = 1, eoff = 0;  // match in DP units = escale * dot(e_i, e_j) + eoff
  PreList pl;  // result of the seed search
  std::vector<Cand, Raw<Cand>> cand;  // addresses are stable after the selection
  // read_lines: number of lines from which the bound on rows follows (lean.cpp); max_lines: rows that are tested, no
  // more than the file can hold. Both are set by line_caps().
  int64_t read_lines = 0, max_lines = 0;
  const char* dir = nullptr;  // folder of chains
  const char* out = nullptr;  // output file
  int nthreads = 1;
};

extern Ctx G;

// The clock serves the report and the choice of page sizes only; no output depends on it.
double wall_now();  // wall seconds since start
void stage(const char* name);  // main thread only: closes the running stage, opens `name`
void stage_items(int64_t k);  // adds to the item count of the running stage
void stage_report();  // "#stage name cpu wall items" per stage, "#mem", "#total cpu", through time_note()

// Reads the tunable setting `name`; def is the default in the code. Call it once, outside hot loops.
double P(const char* name, double def);

// Installs defaults "name=value,name=value" carried by a model file: they override the defaults in the code (with over:
// also those installed before). Call from one thread only.
void P_defaults(const char* text, bool over = false);

// A model file: n bytes at p, 64-byte aligned. The files of weights/ are built into the binary.
struct Blob {
  const uint8_t* p;
  size_t n;
};

Blob model_file(const char* name);  // p == nullptr if there is no such file
void model_fits(bool ok, const char* name);  // if !ok the run fails

void pick_threads();  // call once the folder is listed
// parallel() calls fn(lo, hi, tid) over [0, n) in chunks, handed out in rising order; tid < G.nthreads. Chunks are
// multiples of `least` items, at most `most`, and shrink towards the end, so that the threads finish together.
typedef std::function<void(int64_t, int64_t, int)> RangeFn;
void parallel(int64_t n, int64_t least, int64_t most, const RangeFn& fn);

inline void parallel(int64_t n, int64_t chunk, const RangeFn& fn) { parallel(n, chunk, chunk, fn); }

// The same for work of which no chunk may be dropped: a fault ends the run.
void parallel_all(int64_t n, int64_t least, int64_t most, const RangeFn& fn);

// A pass over [from, to) on all threads whose results keep their order. fn(lo, hi, at, tid) writes the results of a
// piece from place `at` on, touching no place from at + piece on, and returns their end; move(to, at, n) closes up;
// room(n) is told how many places may be filled. The first result goes to place m; returns the end of the last.
template <class Room, class Fn, class Move>
size_t in_order(int64_t from, int64_t to, int64_t piece, size_t m, Room room, Fn fn, Move move) {
  enum { MANY = 128 };  // pieces a job

  for (int64_t e; from < to; from = e) {
    e = std::min(to, from + MANY * piece);
    size_t end[MANY];
    const int64_t n = (e - from + piece - 1) / piece;
    const size_t base = m;
    room(base + (e - from));
    if (G.nthreads == 1) {
      m = fn(from, e, m, 0);
      continue;
    }
    parallel_all(n, 1, 1, [&](int64_t k, int64_t, int tid) {
      end[k] = fn(from + k * piece, std::min(e, from + (k + 1) * piece), base + k * piece, tid);
    });
    for (int64_t k = 0; k < n; k++) move(m, base + k * piece, end[k] - base - k * piece), m += end[k] - base - k * piece;
  }
  return m;
}

void pool_start();  // starts the G.nthreads - 1 workers ahead of the first job

// Calls fn now, and in every other thread of the pool before it takes its next chunk: to release scratch.
void each_thread(void (*fn)());

// The same over a list of pairs v, first put in the order of chain(pair), so that pairs sharing a chain follow each
// other and find it in the cache.
void parallel_pairs(Cand** v, int64_t n, int64_t least, int64_t most, int (*chain)(const Cand&), const RangeFn& fn);

// Prefetches the cache line at p.
#ifdef __x86_64__
inline void line_ahead(const void* p) { asm volatile("prefetcht0 %0" ::"m"(*(const char*)p)); }
#else
inline void line_ahead(const void* p) { asm volatile("prfm pldl1keep, [%0]" ::"r"(p)); }
#endif

// One turn of a loop that waits for another thread.
#ifdef __x86_64__
inline void spin_hint() { asm volatile("pause"); }
#else
inline void spin_hint() { asm volatile("yield"); }
#endif

// guard.cpp handles faults and limits that are met. GuardJump is the jump target of a thread; a fault drops the chunk
// of work at hand.
struct GuardJump {
  sigjmp_buf jb;
};

enum { MAXFAULTS = 2000 };  // beyond this many faults the run is taken as lost

// The chunks [lost_at, lost_to) of the last parallel() that a fault has dropped: lost_n entries.
extern int64_t lost_at[MAXFAULTS], lost_to[MAXFAULTS];
extern std::atomic<int> lost_n;
extern thread_local GuardJump* t_guard_jump;
// If set, the thread works outside a run: its limits and failures are only counted here, and run_fail() jumps back.
extern thread_local int* t_held;
void guard_init();
void guard_thread();
void guard_memory();  // called by mem.cpp: the memory is full

// Records for the status file that a limit on work, candidates or lines has cut work or output. name,
// what, who must persist. Each `what` gives one line at the end of the run: its first % prints the sum of a over the
// calls, the second % that of b, $ the first who. Safe in signal handlers.
__attribute__((cold)) void limit_note(const char* name, const char* what, int64_t a = 1, int64_t b = 0,
                                      const char* who = nullptr);
// The same for a code path chosen by what the machine offers; it changes no output line.
__attribute__((cold)) void path_note(const char* name, const char* what, int64_t a = 1, int64_t b = 0);

__attribute__((cold)) void time_note(const char* lines, size_t bytes);  // lines on the time that the run took

// The same as limit_note() for something a reader should know; nothing was cut.
__attribute__((cold)) void info_note(const char* name, const char* what, int64_t a = 1, int64_t b = 0,
                                     const char* who = nullptr);

// Notes that a line was too long or too fragmented for `step` (a string literal) and was left unchanged; the value is
// 0.
#define NO_ROOM(step) \
  (limit_note("room", "% times a line was too long or too broken for " step ", which left it as it came"), 0)

// Exit status. EXIT_START: nothing could be read or written; EXIT_FAILED: the run failed on its way.
enum { EXIT_START = 2, EXIT_FAILED = 3 };

// As limit_note(), for a failure: the run goes on and ends with EXIT_FAILED.
void fail_note(const char* name, const char* what, int64_t a = 1, int64_t b = 0, const char* who = nullptr);
void status_carry(const char* path, const char* form, int of, bool masks);  // of: how many forms there are
void status_open();
[[noreturn]] void run_end(int how = 0, bool ended = true);  // every run ends here; ended: after its last stage

enum { MASK_OFF, MASK_ON };  // values of Settings::mask (SS_MASK)

// The user's settings, filled by settings_read().
struct Settings {
  bool cap = true;  // limits on the length of the list apply (SS_CAP)
  int mask = MASK_ON;  // MASK_*: masking of disordered stretches (SS_MASK)
  double from = -HUGE_VAL;  // least score (SS_FROM_SCORE)
  const char *queries = nullptr, *known = nullptr;  // file of the ids of the queries (db_parts.h); SS_KNOWN
};

extern Settings SET;
void settings_read();

inline bool cap_on() { return SET.cap; }

// record the chains cut by the mask, for the status file
void mask_room(int64_t chains), mask_note(const Chain& c, int cut);

// What a limit has left out, per chain: lines left<TAB>id<TAB>what<TAB>count at the end of the status file. left_of():
// the counters of one kind, indexed by Chain::parent (left_moved(): these indices have changed); left_note(): counts by
// the text of an id; left_now(): written at once.
uint32_t* left_of(const char* what);
void left_note(const char* what, std::string_view id, int64_t n = 1),
    left_now(const char* what, std::string_view id, int64_t n), left_moved(const int32_t* to, int n);

// Counter of one kind `what` that fetches its array from left_of() at first use. operator() counts both chains of a
// pair, one() a single chain.
struct Left {
  const char* what;
  uint32_t* n = nullptr;

  void operator()(int a, int b) {
    (n = n ?: left_of(what))[a]++;
    n[b]++;
  }

  void one(int a, uint32_t k = 1) { (n = n ?: left_of(what))[a] += k; }
};

// work_left: the running stage, or the one named ("*": this one and all that follow), leaves this share (0 to 1) of its
// planned work undone.
void work_began(const char* stage), work_left(double share, const char* stage = nullptr);

// Notes the failure and ends the run with exit status `how`.
[[noreturn]] void run_fail(const char* name, const char* what, const char* who = nullptr, int how = EXIT_FAILED);
const char* stage_name();  // name of the running stage
// out_whole() (out.cpp): all lines so far go to the file. forms_gone() (sieve.cpp): nothing remains of the parts of
// a database that were asked, nor of a half-joined list.
void out_whole(), forms_gone();
extern const char* part_file;
void line_caps(int64_t share);  // sets G.read_lines, G.max_lines from the share of pairs read
size_t out_bytes(), out_left();  // most bytes the list may take; what is left of them

double mem_real();  // bytes the run may hold

// Lays out the per-residue arrays that parse() fills; they belong to the thread and serve its next chain too.
void chain_alloc(Chain& c, int L);
void chain_keep(Chain& c);  // moves the letters to lasting memory

// Bits of `what` below: 1 << atom slot for the coordinates of that atom, K_AA the letters, K_PLDDT plddt.
enum { K_AA = 1 << NATOM, K_PLDDT = 2 << NATOM, K_ALL = (4 << NATOM) - 1 };

void chain_pad(Chain& c, unsigned what = K_ALL);  // pads the arrays behind c.L
void sort_by_length();  // fills G.bylen, G.rank from G.ch[].L
float aln_lddt(const Chain& A, const Chain& B, const Aln& al);  // lean.cpp; positions as in the files

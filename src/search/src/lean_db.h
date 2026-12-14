// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_db.h: part of lean.cpp; a database that is built once from a set of chains and then searched with query chains.
// The parts DB_CHAINS and DB_RECORDS of its file (db.h) hold what the front stages (read, encode, domains) leave of every
// chain, laid out as the later steps read it; a query reads the data in place. DB_LINKS holds the bit-packed lines of
// the set against itself, DB_TREES the families.
// A query loads only the chains that it meets: queries come first in G.ch, database chains follow in the order in which
// they are first needed.

#pragma once
#include "lean_close.h"
#include "db_code.h"
#include <unordered_map>

namespace {
// Directory record of one chain, exactly DB_LINE bytes. The small parts of all chains follow the directory; the large
// parts of a chain lie together in DB_RECORDS, so that a chain that is only named touches no page of these.
struct DbChain {
  uint64_t at[2];  // offsets: [0] small parts in DB_CHAINS, [1] large parts in DB_RECORDS
  // full: length as in the file (L: after the mask); cut: 1 if the mask removed residues; pieces, inserts: Chain::npc,
  // nins; units: entries of Chain::unit; zld: plane stride in the file; sh: field sh of cpl::Pts; wide: bytes of the
  // wide look rows.
  int32_t idlen, L, full, predicted, cut, pieces, inserts, units, zld, sh, bare, wide;
};

static_assert(sizeof(DbChain) == DB_LINE, "whole lines");

// Per-residue rows that a chain of L residues (file numbering) occupies: L plus at least 8 spare rows, a multiple of 8.
inline size_t fit_room(int L) { return L + 15 & ~7; }

// The parts of a chain, in file order; from R_SPARE on they are large.
enum { R_ID, R_UNITS, R_INSERTS, R_PIECES, R_AA, R_ORIG, R_FULL, R_SPARE, R_FIT, R_POINTS, R_HEAD, R_PLANES, R_WIDE, PARTS };

inline bool large_part(int k) { return k >= R_SPARE; }

// Calls each(part, bytes it takes in the file before rounding up to whole lines, bytes that hold data) for all parts.
// head: bytes of a row of head2.h.
template <class Fn> void db_parts(const DbChain& x, int head, Fn each) {
  const int W = (x.full + 31) & ~15;  // padded residue count, as in cpl::pack()
  auto all = [&](int k, size_t n) { each(k, n, n); };
  each(R_ID, x.idlen + 8, x.idlen);  // id, with spare bytes behind it
  all(R_UNITS, sizeof(Dun) * x.units);  // likely domains (Chain::unit)
  all(R_INSERTS, sizeof(Skip) * x.inserts);  // likely inserts (Chain::ins)
  all(R_PIECES, sizeof(Dom) * x.pieces);  // pieces of a long chain (Chain::piece)
  all(R_AA, x.L + PADL);  // residue letters of the masked chain
  all(R_ORIG, x.cut ? 2 * (x.L + PADL) : 0);  // Chain::orig, 16 bits a residue, if the mask cut
  all(R_FULL, x.cut ? x.full + PADL : 0);  // letters of the chain as in the file, if the mask cut
  each(R_SPARE, DB_LINE, 0);  // eight spare rows before those of the rigid fit
  each(R_FIT, 8 * fit_room(x.full), 8 * x.full);  // rows of the rigid fit, 8 bytes each
  all(R_POINTS, 4 * (2 * W + 2 * cpl::mids(x.full)));  // packed points of cpl::Pts, 32-bit words
  each(R_HEAD, head * fit_room(x.full), head * x.full);  // rows of head2.h
  all(R_PLANES, (ZG + 1) * x.zld);  // encoder planes
  all(R_WIDE, x.wide);  // wide look rows of the units, with padding before, between and behind them
}

// Bytes of a row of head2.h, from the head of the model.
int head_bytes() {
  const Blob b = model_file("h2.bin");
  model_fits(b.n >= sizeof h2::M.h, "h2.bin");
  return ((const decltype(h2::M.h)*)b.p)->D;
}

std::vector<uint64_t> HEADS;  // build: by chain, the offset of its rows of head2.h in DB_RECORDS
}

std::vector<uint64_t> DB_WIDE;

// Writes DB_CHAINS (counts, directory, small parts) and DB_RECORDS from G.ch, but for the rows of head2.h (db_heads). The
// planes and the wide look rows must stay until db_wait(). Fails if the rows of the rigid fit reach 2^30.
void db_save() {
  const int n = G.n, head = head_bytes();
  const Wide w = wide_form();

  struct Unit {
    const uint8_t* rows;
    int L;
  };

  // What the job reads of a chain: its parts, its plane stride, its first unit.
  struct From {
    const void* p[PARTS];
    int zld, unit;
  };

  std::vector<DbChain> X(n);
  std::vector<From> from(n + 1);
  std::vector<Unit> units;
  uint64_t at[2] = {DB_LINE + sizeof(DbChain) * n, DB_LINE}, fit = 0;
  HEADS.resize(n);
  for (int i = 0; i < n; i++) {
    const Chain& c = G.ch[i];
    const cpl::Pts& q = *(const cpl::Pts*)c.ext[EXT_POL];
    DbChain& x = X[i];
    // Chain::unit is stored in groups of four entries; the list ends with the group whose last entry has n == 0.
    int u = 0, wide = w.pad;
    if (c.unit) do
        u += 4;
      while (c.unit[u - 1].n);
    from[i] = {{c.id, c.unit, c.ins, c.piece, c.aa, c.orig, c.full->aa, nullptr, c.ext[EXT_EXACT], q.xy, nullptr, c.zp},
               c.zld,
               (int)units.size()};
    for (int k = 0, a, e; k < std::max(c.npc, 1); k++) {
      piece_span(c, k, a, e);
      units.push_back({wide_rows(c, k), e - a});
      DB_WIDE.push_back(wide);
      wide += whole_lines(w.row * (e - a)) + w.pad;
    }
    x = {{at[0], at[1]}, c.idlen, c.L,    c.full->L, c.predicted, c.orig != nullptr, c.npc, c.nins, u,
         (int32_t)whole_lines(4 * c.L),  // plane stride in the file: a 4-byte word a residue
         q.sh,           c.bare,  wide};
    if ((fit += fit_room(x.full)) >> 30)
      run_fail("size", "more residues than a database can number: build it in parts");
    db_parts(x, head, [&](int k, size_t room, size_t) {
      if (k == R_HEAD) HEADS[i] = at[1];
      for (size_t j = from[i].unit; k == R_WIDE && j < units.size(); j++) DB_WIDE[j] += at[1];
      at[large_part(k)] += whole_lines(room);
    });
  }
  from[n].unit = units.size();
  const std::array<int64_t, 7> h = {n, (int64_t)at[0], G.maxL, ZG, SET.mask, head, (int64_t)fit};
  db_later([=, X = std::move(X), from = std::move(from), units = std::move(units), all = (int64_t)at[1]] {
    for (bool large : {false, true}) {
      DbOut o(large ? DB_RECORDS : DB_CHAINS);
      if (large) o.put(&all, 8);
      else o.put(h.data(), sizeof h), o.put(X);
      for (int i = 0; i < n; i++)
        db_parts(X[i], head, [&](int k, size_t room, size_t has) {
          const From& f = from[i];
          if (large_part(k) != large) return;
          if (k == R_PLANES)  // from the stride in memory to the stride in the file
            for (int g = 0; g <= ZG; g++) o.put((const char*)f.p[k] + g * f.zld, 4 * X[i].L);
          else if (k == R_WIDE) {
            o.raw(w.fill, w.pad);
            for (int u = f.unit; u < (&f)[1].unit; u++) {
              const size_t rows = w.row * units[u].L;
              o.raw(units[u].rows, rows);
              o.raw(w.fill, whole_lines(rows) - rows + w.pad);
            }
          } else o.put(f.p[k], k == R_HEAD ? 0 : has, room);
        });
    }
  });
}

// Open-addressing hash map from a 64-bit key to an int32 value. Keys are stored plus one, so that 0 marks an empty
// slot; the table size is a power of two and it is kept at most half full.
struct Seen {
  struct __attribute__((packed, aligned(4))) At {
    uint64_t k;
    int32_t v;
  };

  std::vector<At> x = std::vector<At>(1 << 12);
  size_t n = 0;  // keys stored

  // The slot that holds key k, or the empty slot where it would be stored.
  At& at(uint64_t k) {
    size_t i = ++k * agg::Tree::MUL >> 32 & x.size() - 1;
    while (x[i].k && x[i].k != k) i = i + 1 & x.size() - 1;
    return x[i];
  }

  // Stores (k, v) if k is absent and returns true; returns false and changes nothing if k is present.
  bool add(uint64_t k, int32_t v) {
    if (2 * n >= x.size()) {
      std::vector<At> y(2 * x.size());
      x.swap(y);
      for (At z : y)
        if (z.k) at(z.k - 1) = z;
    }
    At& p = at(k);
    return !p.k && (p = {k + 1, v}, ++n);
  }
};

// DB_OF[i]: database number of chain i of this run, -1 for queries. The queries come first, then the chains of the
// database in the order in which they are first needed; a database chain with the id of a query is left out.
std::vector<int32_t> DB_OF;

// HERE[j]: number in this run of database chain j; 0 = not needed yet (index 0 is always a query), -1 = left out. Its
// pages are allocated on first touch.
static int32_t* HERE;
static Grow g_ch;  // backs G.ch, so that it can grow in place

// Number in this run of a database chain, or -1 if it is not loaded or is left out.
int db_here(uint32_t chain) { return HERE[chain] ?: -1; }

// Registers a database chain as needed on first call and returns its number in this run (-1 if it is left out).
static int db_need(uint32_t chain) {
  if (!HERE[chain]) HERE[chain] = DB_OF.size(), DB_OF.push_back(chain);
  return HERE[chain];
}

// The mapped part DB_CHAINS: counts, directory X (searched by id, so in rising order of id) and access to the records.
struct Chains {
  DbIn f{DB_CHAINS}, r{DB_RECORDS};
  const char* const base[2] = {f.p - DB_LINE, r.p - DB_LINE};  // DbChain::at counts from here

  const struct {
    int64_t chains, bytes, maxL, planes, mask, head, rows;
  }& h = (decltype(h))*f.n;

  const DbChain* X = f.take<DbChain>(h.chains);
  fit16::Res* copies = nullptr;  // if set, the rows of the rigid fit are copied here, chain after chain

  // Database number of the chain with this id, by binary search, or -1.
  int64_t find(std::string_view id) const {
    const DbChain* x = std::partition_point(
        X, X + h.chains, [&](auto& x) { return id.compare({*base + *x.at, (size_t)x.idlen}) > 0; });
    return x < X + h.chains && id == std::string_view(*base + *x->at, x->idlen) ? x - X : -1;
  }

  // The places of the parts of database chain j.
  std::array<char*, PARTS> parts(uint32_t j) const {
    std::array<char*, PARTS> p;
    const char* at[2] = {base[0] + X[j].at[0], base[1] + X[j].at[1]};
    db_parts(X[j], h.head, [&](int k, size_t room, size_t) {
      p[k] = (char*)at[large_part(k)];
      at[large_part(k)] += whole_lines(room);
    });
    return p;
  }

  // Names the large parts of database chain j for db_fetch().
  void want(uint32_t j) const {
    const char* from = base[1] + X[j].at[1];
    db_want(from, (j + 1 < h.chains ? base[1] + X[j + 1].at[1] : r.end) - from);
  }

  // Fills c with database chain j as the front stages left it. All arrays point into the mapped file; only the small
  // cpl::Pts record and, for a masked chain, the Chain of the uncut form come from tl_alloc.
  void get(uint32_t j, Chain& c) {
    const DbChain& x = X[j];
    const auto p = parts(j);
    cpl::Pts* q = tl_new<cpl::Pts>(1);
    c = {};
    c.id = p[R_ID];
    c.idlen = x.idlen;
    c.L = x.L;
    c.predicted = x.predicted;
    c.bare = x.bare;
    c.unit = x.units ? (Dun*)p[R_UNITS] : nullptr;
    c.ins = (Skip*)p[R_INSERTS];
    c.nins = x.inserts;
    c.piece = x.pieces ? (Dom*)p[R_PIECES] : nullptr;
    c.npc = x.pieces;
    c.aa = (uint8_t*)p[R_AA];
    c.zp = (uint8_t*)p[R_PLANES];
    c.zld = x.zld;
    c.full = &c;
    *q = {(const int32_t*)p[R_POINTS], (const int32_t*)p[R_POINTS] + ((x.full + 31) & ~15), x.sh};
    c.ext[EXT_POL] = q;
    c.ext[EXT_EXACT] = p[R_FIT];
    if (copies) c.ext[EXT_EXACT] = memcpy(copies, p[R_FIT], 8 * x.full), copies += fit_room(x.full);
    // The mask cut this chain: a second Chain stands for the chain as in the file (its length and letters).
    if (x.cut) {
      Chain& f = *tl_new<Chain>(1) = c;
      f.L = x.full, f.aa = (uint8_t*)p[R_FULL], f.full = &f, c.full = &f, c.orig = (const uint16_t*)p[R_ORIG];
    }
  }
};

static Chains& chains() {
  static Chains x;
  return x;
}

// Reserves room for n chains plus all chains of the database, so that G.ch can grow without moving; the first n are
// ready.
Chain* db_room(size_t n) {
  g_ch = {};
  Chain* p = (Chain*)g_ch.lazy(sizeof(Chain) * (n + chains().h.chains), true);
  g_ch.upto(p + n);
  return p;
}

// Start of a query: maps the database, checks that it matches this run, and rebuilds G.ch as the queries followed by the
// database chains with which they share seeds. Sets G.n0, G.only and the totals.
void db_load() {
  const int nq = G.n;
  size_t rows = 8;  // fit rows of the queries, plus 8 rows before the first
  int same = 0;  // database chains that bear the id of a query
  auto id = [](const Chain& c) { return std::string_view(c.id, c.idlen); };
  for (int i = 0; i < nq; i++) rows += fit_room(G.ch[i].full->L);
  if (rows >> 30) run_fail("room", "more residues than the last test can count");
  // lean_rigid.h counts the place of a fit row in 31 bits from the first row of the first query on. So the rows of the
  // queries lie directly before the mapped file. If that is too long, the rows of its chains are copied behind them.
  fit16::Res* o = (fit16::Res*)db_map(8 * rows) - rows;
  Chains& K = chains();
  if (K.h.planes != ZG || K.h.head != head_bytes())
    run_fail("read", "the database $ was made with other weights: build it anew", G.db, EXIT_START);
  if (K.h.mask != SET.mask)
    run_fail("setting", "the database $ was built under another SS_MASK", G.db, EXIT_START);
  if (K.f.end - K.base[0] < K.h.bytes || K.r.end - K.base[1] < *K.r.n)
    run_fail("read", "the database $ is not whole: build it anew", G.db, EXIT_START);
  if ((const fit16::Res*)K.r.end + 64 - o >> 31) {
    static const std::shared_ptr<char> room = db_pages(8 * (rows + K.h.rows + 64));
    K.copies = (o = (fit16::Res*)room.get()) + rows;
  }
  // One thread and few queries (mem.try): memory is fetched ahead; db.ahead caps the bytes, mem.first plus 1000 a
  // chain.
  if (G.nthreads < 2 && nq < P("mem.try", 200))
    mem_try(std::min(P("db.ahead", 32e6), P("mem.first", 14e6) + 1e3 * K.h.chains));
  DB_OF.assign(nq, -1);
  HERE = (int32_t*)big_alloc(4 * K.h.chains + 4);
  // Database chains with the id of a query are marked as left out.
  for (int i = 0; i < nq; i++)
    if (const int64_t j = K.find(id(G.ch[i])); j >= 0) same += !std::exchange(HERE[j], -1);
  if (same)
    limit_note("files", "% ids of queries lie in the database too: these chains of the database were left out", same);
  std::vector<uint32_t> named;
  seeds_ask(named);
  for (uint32_t j : named) db_need(j);
  const int n = DB_OF.size();
  if (db_ahead) {
    for (int i = nq; i < n; i++) K.want(DB_OF[i]);
    db_fetch();
  }
  Chain* ch = db_room(n);
  for (int i = 0; i < nq; i++) {
    Chain& c = ch[i] = G.ch[i];
    c.query = true;
    // Each query moves its fit rows into the room before those of the database, in steps of fit_room().
    c.ext[EXT_EXACT] = memcpy(o += 8, c.ext[EXT_EXACT], 8 * c.full->L);
    o += fit_room(c.full->L) - 8;
    if (c.full == G.ch + i) c.full = &c;
  }
  for (int i = nq; i < n; i++) K.get(DB_OF[i], ch[i]), G.residues += ch[i].full->L;
  G.ch = ch;
  G.n = n;
  G.n_folder = nq + K.h.chains - same;
  G.n0 = nq;
  G.maxL = std::max<int>(G.maxL, K.h.maxL);
  G.max_lines = INT64_MAX / 2;  // no limit on the number of lines
  G.only = true;
  sort_by_length();
}

static void chains_init();

// Appends to G.ch the database chains that were registered (db_need) since the last call, each as one unit without
// pieces, and lets every step that keeps per-chain tables extend them.
static void db_grow() {
  const int was = G.nall;
  if (G.nchain == (int)DB_OF.size()) return;
  for (; G.nchain < (int)DB_OF.size(); G.nchain++) {
    g_ch.upto(G.ch + G.nall + 1);
    Chain& c = G.ch[G.nall];
    chains().get(DB_OF[G.nchain], c);
    c.npc = 0;
    c.piece = nullptr;
    c.parent = G.nchain;
    c.top = G.nall++;
  }
  if (int8_t** had = HR) HR = tl_new<int8_t*>(G.nchain), std::fill(std::copy_n(had, NC, HR), HR + G.nchain, nullptr);
  chains_init();
  dense_init();
  worth_init();
  fit_chains();
  pol_chains();
  units_init();
  align_more(was);
  out_more(was);
}

// DB_LINKS: the lines of the database against itself, bit-packed (db_code.h). For each chain the ends of its
// lines, best first, then the bodies of the lines whose chain a it is, in the same order. An end holds the own score,
// the other chain, the stretch covered and where the body lies; a body holds the blocks, what the steps recorded of the
// line (Known), and its nodes and evidence bytes as numbers among those of the chain. C_*: the kinds of number that are
// packed, each with a code of its own (FORMS).
enum {
  C_OWN,
  C_LEN,
  C_AT,
  C_SIZE,
  C_DIAG,
  C_NO,
  C_GOT,
  C_ID,
  C_SAID,
  C_FIT,
  C_MARK,
  C_GAP,
  C_N,
  C_MORE,
  CODES,  // number of codes
  NEARS = 5,  // bits of a stored place (End::near)
  SOME = 3,  // largest value of two bits
  GAPS = 15  // largest value of four bits
};

// Parameters of the code for each kind C_* (dbc::Form). They affect the size of the file only, not the lines.
constexpr dbc::Form FORMS[CODES] = {{11, 4, 2, 3}, {9, 5, 2}, {8, 2, 2}, {8, 6, 1},  {9, 4, 2},
                                    {8, 5, 1},     {10, 8},   {10, 8},   {11, 6, 4}, {10, 6, 2, 1},
                                    {10, 8},       {11, 8},   {9, 6, 2}, {8, 4, 2}};
typedef dbc::Codes<FORMS, CODES> Codes;

// Directory entry of one chain in DB_LINKS.
struct Lot {
  uint64_t ends : 40, ties : 24, bodies;  // where its ends lie; ends up to the last tie; where bodies lie
  uint32_t n, node, side;  // number of ends; first node; first evidence bytes
  int16_t own;  // best own score, fixed point as fixed()
  uint16_t wide;  // bits needed for a position in this chain
};

// One line of the database as seen from one of its two chains, unpacked.
struct End {
  uint32_t to, at;  // the other chain; index of the body among those of chain a
  uint16_t sp[2];  // the stretch of this chain that the line covers

  struct {
    int16_t own;  // own score, fixed point as fixed()
  } k;

  uint8_t near;  // rank among lines of that part of the other chain; 255: 32+
  bool b : 1, tie : 1;  // b: this chain is b of the line; tie: line tells a relative
  mutable bool met : 1;  // this run has already met the line

  int from() const { return sp[0]; }

  int upto() const { return sp[1]; }
};

static_assert(sizeof(Known) == sizeof(sup::Kept), "no gaps");
static std::vector<Known> MARKS;  // by row: what a body keeps of the earlier steps
static std::vector<uint32_t> NODE0;  // by chain: its first node (db_trees())

// A score as 16-bit fixed point: clamped to -120 .. 120, in steps of 1 / KNOWN.
static int16_t fixed(float s) { return lrintf(std::clamp(s, -120.f, 120.f) * KNOWN); }

// Extends MARKS to all NL rows; new rows get an entry that says no step has recorded anything.
static void marks_upto() { MARKS.resize(NL, Known{0, 0, 0, {{UNHEARD}}, {-1, -1}}); }

// Own score of row i: the float whose four bytes are stored at OWN[i].
inline float own_of(int64_t i) {
  float s;
  memcpy(&s, &OWN[i], 4);
  return s;
}

// Writes DB_LINKS: the lines of the chains against themselves, entropy-coded (db_code.h). Each kept line has two
// ends, one per chain, sorted per chain by falling own score, and one body stored with its chain a. Code tables are
// built from counts in a first pass; bodies are coded before ends, because ends hold body offsets and sizes (in the
// file the ends of a chain come first).
static void db_links() {
  using dbc::folded;
  const int low = fixed(P("db.low", -4.5));  // least own score (fixed point) of a line that is kept
  std::vector<uint64_t> at(NC + 2);
  std::vector<int32_t> rows;
  int64_t wide = 0;  // lines dropped for having more than 4,095 blocks
  marks_upto();
  NODE0.resize(NC + 1);
  // Select the rows to keep, record their scores in MARKS, make the written blocks the working ones, and count the ends
  // of each chain.
  for (int64_t i = 0; i < NL; i++)
    if (Ln& l = LN[i]; l.no && fixed(own_of(i)) >= low) {
      if (l.no >> 12) {
        wide++;
        continue;
      }
      Known& m = MARKS[i];
      m.fit = fit_of(l);
      m.own = fixed(own_of(i));
      m.said = fixed(l.s);
      l.got = l.got ? l.got : std::min(255.f, 1.5f + GOT * got_of(l));
      l.w = l.o;
      l.nw = l.no;
      spans(l);
      rows.push_back(i);
      at[l.a + 2]++;
      at[l.b + 2]++;
    }
  if (wide) limit_note("room", "% lines of more than 4,095 blocks are not kept in the database", wide);
  for (int c = 0; c < NC; c++) at[c + 2] += at[c + 1];
  std::vector<uint32_t> E(2 * rows.size()), body(rows.size()), size(rows.size());
  // E: the ends grouped by chain, each as 2 * (index in rows) + 1 if the chain is the line's b. body, size: byte offset
  // and length of each coded body; place: rank of each end, filled below.
  std::vector<uint16_t> place(E.size());
  for (size_t k = 0; k < rows.size(); k++)
    for (int b : {0, 1}) E[at[(&LN[rows[k]].a)[b] + 1]++] = 2 * k + b;
  // Runs each(chain, thread) over all chains in parallel, 16 chains a chunk.
  auto chains = [](auto each) {
    parallel(NC, 16, [&](int64_t lo, int64_t hi, int t) {
      for (int c = lo; c < hi; c++) each(c, t);
    });
  };
  auto mark = [&](uint32_t e) -> Known& { return MARKS[rows[e / 2]]; };
  // An end is a tie (the line indicates a relative) if the row's score (Ln::s at the build) reaches db.tie and its own
  // score db.tied.
  auto tie = [&, said = fixed(P("db.tie", 2.9)), own = fixed(P("db.tied", -3))](uint32_t e) {
    return mark(e).said >= said && mark(e).own >= own;
  };
  // Sort the ends of each chain by falling own score. place[end] = rank of the line among those whose stretch has its
  // midpoint in the same part of the chain (parts of 2^NODE residues), saturating at 65535.
  chains([&](int c, int) {
    uint16_t had[(1 << 16 - NODE) + 1] = {};  // ends seen so far in each part of the chain
    std::sort(&E[at[c]], &E[at[c + 1]],
              [&](uint32_t x, uint32_t y) { return std::pair(-mark(x).own, x) < std::pair(-mark(y).own, y); });
    for (uint64_t i = at[c]; i < at[c + 1]; i++) {
      const uint16_t* s = &LN[rows[E[i] / 2]].a0 + 2 * (E[i] & 1);
      uint16_t& h = had[s[0] + s[1] >> NODE + 1];
      place[E[i]] = h;
      h += h < 65535;
    }
  });
  // db.lines: mean number of lines kept per chain. If there are more, lines whose rank is `far` or more at both ends
  // are dropped; `far` is lowered until the total fits.
  int far = 1 << 16;
  int64_t kept = rows.size();
  if (const double most = P("db.lines", 600) * NC; kept > most) {
    std::vector<int64_t> h(far);
    for (size_t k = 0; k < rows.size(); k++) h[std::min(place[2 * k], place[2 * k + 1])]++;
    while (kept > most) kept -= h[--far];
    limit_note("lines",
               "% lines are not kept in the database: they come after the best % of their part at both ends (db.lines)",
               rows.size() - kept, far);
  }
  std::vector<Lot> X(NC);
  std::vector<std::vector<uint16_t>> sides(NC);
  std::vector<uint16_t> said(E.size());  // per end: 1-based index of its evidence bytes in sides[chain], 0: none
  // Per chain: remove the dropped ends, fill its header (Lot), note the position after the last tie, and build the
  // table of distinct two-byte evidence values, most frequent first.
  chains([&](int c, int) {
    uint32_t *e = &E[at[c]],
             *z = std::remove_if(e, &E[at[c + 1]], [&](uint32_t x) { return std::min(place[x], place[x ^ 1]) >= far; });
    X[c] = {0, 0, 0, uint32_t(z - e), NODE0[c], 0, z > e ? mark(*e).own : int16_t(), (uint16_t)dbc::bits_of(C[c].L)};
    for (uint32_t* x = e; x < z; x++)
      if (tie(*x)) X[c].ties = x - e + 1;
    std::vector<std::pair<int64_t, uint16_t>> v;
    // The two evidence bytes of the line at this end, as one word.
    auto two = [&](uint32_t x) {
      uint16_t y;
      memcpy(&y, mark(x).side[x & 1], 2);
      return y;
    };
    auto find = [&](uint16_t y) { return std::find_if(v.begin(), v.end(), [&](auto& p) { return p.second == y; }); };
    for (uint32_t* x = e; x < z; x++)
      if (mark(*x).side[0][0] != UNHEARD) {
        if (auto p = find(two(*x)); p < v.end()) p->first--;
        else v.push_back({0, two(*x)});
      }
    std::sort(v.begin(), v.end());
    for (uint32_t* x = e; x < z; x++)
      if (mark(*x).side[0][0] != UNHEARD) said[*x] = find(two(*x)) - v.begin() + 1;
    for (auto& p : v) sides[c].push_back(p.second);
  });
  // Emits the body of line k to o (a counter or a writer): first diagonal, number of blocks, got and identity bytes,
  // the row's score relative to the own score, Known::fit relative to the length of the line, nodes and evidence
  // indices, then the length and gaps of all blocks but the last.
  auto put_body = [&](auto& o, uint32_t k) {
    const Ln& l = LN[rows[k]];
    const Known& m = MARKS[rows[k]];
    const Blk* b = l.o;
    // Node numbers relative to the first node of each chain (0: none) and the two evidence indices. Each takes two bits
    // of C_MARK; values from SOME on continue in C_MORE.
    const int x[4] = {*m.node < 0 ? 0 : int(m.node[0] - NODE0[l.a] + 1),
                      *m.node < 0 ? 0 : int(m.node[1] - NODE0[l.b] + 1), said[2 * k], said[2 * k + 1]};
    int s = 0;
    o.code(C_DIAG, folded(b->b - b->a));
    o.code(C_NO, l.no - 1);
    o.code(C_GOT, l.got);
    o.code(C_ID, l.o.q() & 255);
    o.code(C_SAID, folded(m.said - m.own + KNOWN));
    o.code(C_FIT, folded(l.len - (m.fit & GUESS - 1)), m.fit / GUESS);
    for (int j = 0; j < 4; j++) s |= std::min<int>(x[j], SOME) << 2 * j;
    o.code(C_MARK, s);
    for (int y : x)
      if (y >= SOME) o.code(C_MORE, y - SOME);
    // The length of the last block is not stored: it ends where the stretch of the line ends.
    for (int j = 1; j < l.no; j++, b++) {
      const int g[2] = {b[1].a - b->a - b->n, b[1].b - b->b - b->n};
      o.code(C_N, b->n);
      // four bits per gap; from GAPS on, the rest follows in C_MORE
      o.code(C_GAP, std::min<unsigned>(g[0], GAPS) | std::min<unsigned>(g[1], GAPS) << 4);
      for (int y : g)
        if (unsigned(y) >= GAPS) o.code(C_MORE, folded(y - GAPS));
    }
  };
  const int named = dbc::bits_of(NC);  // bits that hold a chain number
  // Emits the ends of chain c: drop in own score from the previous end with flags (bit 0: c is b, 1: rank follows, 2:
  // tie), rank at the other chain, other chain and start of the stretch, its length, body offset (b) or size (a).
  auto put_ends = [&](auto& o, int c) {
    int own = X[c].own;
    for (const uint32_t *e = &E[at[c]], *z = e + X[c].n; e < z; e++) {
      const Ln& l = LN[rows[*e / 2]];
      const int b = *e & 1, near = place[*e ^ 1], told = near < 1 << NEARS;
      const uint16_t* s = &l.a0 + 2 * b;
      o.code(C_OWN, own - mark(*e).own, b | told << 1 | tie(*e) << 2);
      own = mark(*e).own;
      if (told) o.raw(near, NEARS);
      o.raw((&l.a)[!b] | uint64_t(s[0]) << named, named + X[c].wide);
      o.code(C_LEN, uint16_t(s[1] - s[0]));
      if (b) o.code(C_AT, body[*e / 2]);
      else o.code(C_SIZE, size[*e / 2]);
    }
  };
  Codes K;
  std::vector<Codes::Count> had(G.nthreads);
  std::vector<std::vector<uint8_t>> bytes[2];  // per chain: [0] coded ends, [1] coded bodies
  bytes[0].resize(NC);
  bytes[1].resize(NC);
  // Sums the counts of all threads and builds the code tables numbered from .. to - 1.
  auto make = [&](int from, int to) {
    for (size_t t = 1; t < had.size(); t++) had[0].add(had[t]), had[t] = {};
    K.make(had[0], from, to);
  };
  // Calls each(line) for the kept lines whose a is chain c, in the order of its ends.
  auto mine = [&](int c, auto each) {
    for (const uint32_t *e = &E[at[c]], *z = e + X[c].n; e < z; e++)
      if (~*e & 1) each(*e / 2);
  };
  chains([&](int c, int t) { mine(c, [&](uint32_t k) { put_body(had[t], k); }); });
  make(C_DIAG, CODES);
  chains([&](int c, int) {
    Codes::Write o{K, bytes[1][c]};
    mine(c, [&](uint32_t k) {
      body[k] = o.v.size();
      put_body(o, k);
      o.whole();
      size[k] = o.v.size() - body[k];
    });
  });
  chains([&](int c, int t) { put_ends(had[t], c); });
  make(0, C_DIAG);
  chains([&](int c, int) {
    Codes::Write o{K, bytes[0][c]};
    put_ends(o, c);
    o.whole();
  });
  // File layout: header, code tables, chain headers, evidence tables, then per chain its ends followed by its bodies.
  uint64_t all = 0;
  std::vector<uint16_t> side;
  for (int c = 0; c < NC; c++)
    X[c].ends = all, X[c].bodies = all += bytes[0][c].size(), all += bytes[1][c].size(), X[c].side = side.size(),
    side.insert(side.end(), sides[c].begin(), sides[c].end());
  db_wait();
  DbOut o(DB_LINKS);
  const int64_t h[] = {NC, kept, (int64_t)all, (int64_t)side.size()};
  o.put(h, sizeof h);
  o.put(K.table);
  o.put(X);
  o.put(side);
  for (int c = 0; c < NC; c++)
    for (auto& v : bytes) o.raw(v[c].data(), v[c].size());
  stage_items(kept);
}

// Writes the rows of head2.h of every chain into its record.
static void db_heads() {
  std::vector<std::pair<const int8_t*, size_t>> rows(NC);
  for (int c = 0; c < NC; c++) rows[c] = {HR[c], h2::M.h.D * C[c].L};
  db_later([rows = std::move(rows)] {
    for (size_t c = 0; c < rows.size(); c++) db_write(DB_RECORDS, HEADS[c], rows[c].first, rows[c].second);
  });
}

namespace {
// The rows of head2.h for chain c of this run, read in place from the mapped file.
int8_t* db_head(int c) { return (int8_t*)chains().parts(DB_OF[c])[R_HEAD]; }
}

// Read access to DB_LINKS as written by db_links().
struct Links {
  DbIn f{DB_LINKS};
  const uint32_t* T = f.take<uint32_t>(Codes::at(CODES));  // code tables
  const Lot* X = f.take<Lot>(f.n[0]);  // chain headers
  const uint16_t* side = f.take<uint16_t>(f.n[3]);  // evidence tables of all chains
  const uint8_t* p = f.take<uint8_t>(f.n[2]);  // coded ends and bodies
  const int named = dbc::bits_of(f.n[0]);  // bits that hold a chain number

  // The ends of a chain decoded so far. They are decoded once, only as far as they are asked for.
  struct Some {
    End* e;  // decoded ends, best own score first
    uint64_t bit;  // read position in the coded ends where decoding resumes
    uint32_t n, at;  // n: ends decoded; at: body offset of the next end with b = 0
  };

  Some* had = (Some*)big_alloc(sizeof(Some) * (f.n[0] + 1));  // by chain of the database, zero at first

  Links() {
    if (db_ahead) db_want(T, (const char*)p - (const char*)T), db_fetch();
  }

  // Names the first coded ends of chain c for db_fetch(), unless some were decoded.
  void want(uint32_t c) const {
    if (!had[c].n) db_want(p + X[c].ends, std::min<uint64_t>(X[c].bodies - X[c].ends, 4 * DB_PAGE));
  }

  // Decodes more ends of a chain: to twice as many as before, at least 24, at most all. The decoded ends are copied
  // into a new array from tl_alloc.
  void further(const Lot& x, Some& h) const {
    const uint32_t n = std::min(x.n, std::max(2 * h.n, 24u));
    End* e = std::copy_n(h.e, h.n, tl_new<End>(n));
    Codes::Read r{T, p + x.ends, h.bit};
    int own = h.n ? e[-1].k.own : x.own;
    for (h.e = e - h.n; e < h.e + n; e++) {
      e->k.own = own -= r.fill().code<C_OWN>();
      e->b = r.flags & 1;
      e->tie = r.flags >> 2;
      e->met = false;
      e->near = r.flags & 2 ? r.raw(NEARS) : 255;
      e->to = r.fill().raw(named);
      e->sp[0] = r.raw(x.wide);
      e->sp[1] = e->sp[0] + r.fill().code<C_LEN>();
      if (e->b) e->at = r.fill().code<C_AT>();
      else e->at = h.at, h.at += r.code<C_SIZE>();
    }
    h.n = n;
    h.bit = r.at;
  }

  // Calls more(end) for the ends of chain c in falling own score, until the score is under `low` (fixed point) or
  // more() returns false.
  template <class Fn> void from(int64_t c, int low, Fn more) const {
    Some& h = had[c];
    for (uint32_t k = 0; k < X[c].n; k++) {
      if (k == h.n) further(X[c], h);
      if (h.e[k].k.own < low || !more(h.e + k)) return;
    }
  }

  // Calls each(end) for every end of chain c that is marked as a tie.
  template <class Fn> void ties(int64_t c, Fn each) const {
    uint32_t left = X[c].ties;
    if (left)
      from(c, INT16_MIN, [&](const End* e) {
        if (e->tie) each(e);
        return --left;
      });
  }

  // The coded body of the line with end e at chain c; it lies among the bodies of the line's chain a.
  const uint8_t* body(uint32_t c, const End& e) const { return p + X[e.b ? e.to : c].bodies + e.at; }

  // A key unique to the line, the same from both ends: chain a in the high half, body offset in the low half.
  uint64_t key(uint32_t c, const End& e) const { return uint64_t(e.b ? e.to : c) << 32 | e.at; }

  // Decodes the line with end e at chain c into row l and its Known record: everything but the chain numbers. The
  // blocks are placed in memory from room(). Mirrors put_body() in db_links().
  void line(uint32_t c, const End& e, Ln& l) const {
    using dbc::unfolded;
    const Lot* x[2] = {X + (e.b ? e.to : c), X + (e.b ? c : e.to)};  // headers of the line's chains a and b
    Codes::Read r{T, body(c, e)};
    Known& m = known(l);
    const int d = unfolded(r.fill().code<C_DIAG>()), no = r.code<C_NO>() + 1;
    // The end gives the start of the stretch in chain c; the first diagonal d gives the start in the other chain.
    int a = e.from() - d * e.b, b = a + d, len = 0;
    Blk* o = room(no);
    put(&l, vi(0));
    l.got = r.fill().code<C_GOT>();
    l.w = l.o = o;
    l.o.x |= (uint64_t)r.code<C_ID>() << 48;
    l.nw = l.no = no;
    l.a0 = a;
    l.b0 = b;
    l.src = l.path = 1;
    m.own = e.k.own;
    m.said = m.own - KNOWN + unfolded(r.code<C_SAID>());
    l.s = m.own * (1.f / KNOWN);
    const int less = unfolded(r.fill().code<C_FIT>()), guess = r.flags * GUESS, s = r.code<C_MARK>();
    // Two node numbers, then two evidence indices, two bits each with overflow in C_MORE; 0 means none.
    for (int j = 0; j < 4; j++) {
      int y = s >> 2 * j & SOME;
      if (y == SOME) y += r.fill().code<C_MORE>();
      if (j < 2) m.node[j] = y ? x[j]->node + y - 1 : -1;
      else if (y) memcpy(m.side[j - 2], side + x[j - 2]->side + y - 1, 2);
      else **m.side = UNHEARD;
    }
    for (int j = 1; j < no; j++) {
      const int n = r.fill().code<C_N>(), g = r.code<C_GAP>();
      *o++ = {uint16_t(a), uint16_t(b), uint16_t(n)};
      len += n;
      a += n + (g & GAPS);
      if ((g & GAPS) == GAPS) a += unfolded(r.fill().code<C_MORE>());
      b += n + (g >> 4);
      if (g >> 4 == GAPS) b += unfolded(r.fill().code<C_MORE>());
    }
    // The last block runs to the end of the stretch.
    const int n = e.upto() - (e.b ? b : a);
    *o = {uint16_t(a), uint16_t(b), uint16_t(n)};
    l.a1 = a + n;
    l.b1 = b + n;
    l.len = len += n;
    m.fit = len - less | guess;
  }
};

static const Links& links() {
  static const Links x;
  return x;
}

// Records of DB_TREES: the state of the family clustering of link.h at its fork. Home, one per node (the nodes
// of a chain are consecutive, the one with most links first): its cluster, and its way to the top of it.
struct Home {
  uint32_t of, way;
};

// A cluster: number of member nodes; first .. last: the range of clusters that the forks have joined with it; at: index
// in the Bond array where its bonds to later clusters begin (they end at the next cluster's at).
struct Cluster {
  uint32_t size, first, last, at;
};

// A tie from a cluster to a later one: sum of the odds of the links between them, and the highest step among them.
struct __attribute__((packed, aligned(2))) Bond {
  uint32_t to;
  float sum;
  uint16_t best;
};

// One link between two clusters: clusters x <= y, its nodes u <= v, its score step q. Sorted so that the best link of a
// pair of nodes comes first.
struct Pull {
  uint32_t x, y, u, v, q;

  bool operator<(const Pull& o) const { return std::tie(x, y, u, v, o.q) < std::tie(o.x, o.y, o.u, o.v, q); }
};

// Score s as a step of the tree's scale, counted from p.low in units of 1 / agg::Tree::STEP and capped at top.
inline uint32_t tree_step(float s, const agg::Par& p, int top) {
  return std::min<int>((s - p.low) * (float)agg::Tree::STEP, top);
}

// Sorts the links and calls each(x, y, sum of odds, best step) once per pair of clusters. Of several links between the
// same two nodes only the best counts. odds: table indexed by step.
template <class Fn> void bonds(std::vector<Pull>& v, const float* odds, Fn each) {
  std::sort(v.begin(), v.end());
  for (size_t i = 0, j; i < v.size(); i = j) {
    float sum = 0;
    uint32_t best = 0;
    for (j = i; j < v.size() && v[j].x == v[i].x && v[j].y == v[i].y; j++)
      if (j == i || v[j].u != v[j - 1].u || v[j].v != v[j - 1].v) sum += odds[v[j].q], best = std::max(best, v[j].q);
    each(v[i].x, v[i].y, sum, best);
  }
}

namespace {
// Writes DB_TREES from the graph of links g and the tree t. Renumbers the nodes by chain (filling NODE0 and the
// node fields of MARKS), groups the clusters that the forks have joined, and collects the ties between clusters.
void db_trees(const evid::Graph& g, const agg::Tree& t, const agg::Par& p) {
  const int N = g.N, n = t.forks ? t.F.n : N;  // N: nodes; n: clusters (every node alone if there are no forks)
  const float* s = (float*)g.q;
  marks_upto();
  std::vector<std::array<int32_t, 3>> row(N);  // per node: chain, minus its number of links, old node number
  std::vector<int32_t> now(N);  // new number of each node
  NODE0.assign(NC + 1, 0);
  for (int u = 0; u < N; u++) row[u] = {NC, 0, u};
  for (int64_t k = 0; k < g.m; k++)
    for (int b : {0, 1}) {
      auto& x = row[(&g.uv[k].u)[b]];
      x[0] = (&LN[g.row[k]].a)[b];
      x[1]--;
    }
  std::sort(row.begin(), row.end());
  for (int u = N; u--;) now[row[u][2]] = NODE0[row[u][0]] = u;
  for (int64_t k = 0; k < g.m; k++)
    for (int b : {0, 1}) MARKS[g.row[k]].node[b] = now[(&g.uv[k].u)[b]];
  std::vector<uint32_t> up(n), by(n), to(n), many(n + 1);
  std::iota(up.begin(), up.end(), 0);
  // of: the cluster of a node; top: root of a cluster in the union-find forest `up`, with path halving.
  auto of = [&](int u) { return t.forks ? t.S[u].pos[0] : u; };
  auto top = [&](uint32_t x) {
    while (up[x] != x) x = up[x] = up[up[x]];
    return x;
  };
  // db.cut: the level from which clusters that a fork has joined are grouped; far is that level as a length of way.
  const double far = t.WHOLE * dm::exp((p.low - P("db.cut", 0)) / p.soft);
  std::vector<uint32_t> way(n);
  std::vector<std::array<uint32_t, 3>> joins;  // way of the join, and the two clusters
  for (int q = 0; q < t.forks; q++) {
    for (int u = 0; u < N; u++) by[t.S[u].pos[q]] = of(u), way[t.S[u].pos[q]] = t.S[u].way[q] - t.R.way[u];
    for (int i = 0; i + 1 < n; i++)
      if (const uint32_t a = t.F.least[t.F.base[q] + i]; a && way[i] + way[i + 1] + 1 - a <= far)
        joins.push_back({way[i] + way[i + 1] + 1 - a, by[i], by[i + 1]});
  }
  // Joins are taken by rising way, and no group may exceed db.wide clusters, the most that a query clusters anew.
  // Groups that were refused a join are marked in cut.
  const uint32_t wide = P("db.wide", 400);
  std::vector<uint32_t> has(n, 1);
  std::vector<uint8_t> cut(n), part(n);
  int64_t left = 0;
  std::sort(joins.begin(), joins.end());
  for (auto [_, a, b] : joins)
    if (const auto [x, y] = std::minmax({top(a), top(b)}); x != y) {
      if (has[x] + has[y] > wide) left++, cut[x] = cut[y] = 1;
      else up[y] = x, has[x] += has[y], cut[x] |= cut[y];
    }
  if (left)
    limit_note("families", "% joins of families are not kept: a group that a query grows anew had its most (db.wide)",
               left);
  // Renumber the clusters (to) so that those of a group are consecutive, then fill the cluster and node records.
  for (int c = 0; c < n; c++) many[top(c) + 1]++;
  std::partial_sum(many.begin(), many.end(), many.begin());
  std::vector<Cluster> K(n + 1);
  std::vector<Home> H(N);
  for (int c = 0; c < n; c++) to[c] = many[up[c]]++;
  for (int c = 0; c < n; c++) K[to[c]] = {0, to[up[c]], many[up[c]], 0}, part[to[c]] = cut[up[c]];
  for (int u = 0; u < N; u++) H[u] = {to[of(u)], t.forks ? t.R.way[u] : 0}, K[H[u].of].size++;
  agg::Tree z;
  float odds[z.NB];
  const int most = z.start(p, odds);
  std::vector<Pull> v;
  std::vector<Bond> B;
  // Links from p.low on between different clusters become the stored ties.
  for (int64_t k = 0; k < g.m; k++)
    if (const auto [a, b] = g.uv[k]; s[k] >= p.low && H[a].of != H[b].of)
      v.push_back({std::min(H[a].of, H[b].of), std::max(H[a].of, H[b].of), (uint32_t)std::min(a, b),
                   (uint32_t)std::max(a, b), tree_step(s[k], p, most)});
  bonds(v, odds, [&](uint32_t x, uint32_t y, float sum, uint32_t best) {
    B.push_back({y, sum, (uint16_t)best});
    K[x + 1].at = B.size();
  });
  for (int c = 0; c < n; c++) K[c + 1].at = std::max(K[c + 1].at, K[c].at);
  std::vector<Home> in(N);
  for (int u = 0; u < N; u++) in[now[u]] = H[u];
  db_later([=, in = std::move(in), K = std::move(K), B = std::move(B), part = std::move(part)] {
    DbOut o(DB_TREES);
    const int64_t h[] = {N, n, (int64_t)B.size()};
    o.put(h, sizeof h);
    o.put(in);
    o.put(K);
    o.put(B);
    o.put(part);
  });
}

// Printed scores of the links of queries: the nodes of the queries join the clusters of the database as in the forks of
// link.h. Only clusters take part that a link of a query reaches, and those grouped with them at the build.
void db_levels(evid::Graph& g, const Kinship& K, const float* floor) {
  DbIn f(DB_TREES);
  const Home* H = f.take<Home>(f.n[0]);
  const Cluster* Q = f.take<Cluster>(f.n[1] + 1);
  const Bond* B = f.take<Bond>(f.n[2]);
  const uint8_t* part = f.take<uint8_t>(f.n[1]);
  const agg::Par& p = K.p;
  float* s = (float*)g.q;
  static agg::Tree t;
  float odds[t.NB];
  const int most = t.start(p, odds);
  auto take = [&](size_t n) { return g.zeros<char>(n); };

  // Per node of the graph: the database node of its best known row, that row's own score, its cluster in this run.
  struct Was {
    int32_t node = -1, own = INT32_MIN, here = -1;
  };

  std::vector<Was> was(g.N);
  std::vector<int32_t> mine;  // links that involve a query
  // Links within the database take the score that was stored with them; the others are collected in mine.
  for (int64_t k = 0; k < g.m; k++) {
    const Ln& l = LN[g.row[k]];
    if (!G.within(l.a, l.b)) {
      mine.push_back(k);
      continue;
    }
    const Known& x = known(l);
    s[k] = x.said * (1.f / KNOWN);
    for (int b : {0, 1})
      if (Was& w = was[(&g.uv[k].u)[b]]; x.own > w.own && x.node[b] >= 0) w.node = x.node[b], w.own = x.own;
  }

  // A range first .. last of database clusters that the database's forks have joined; here: local number of its first
  // cluster.
  struct Run {
    uint32_t first, last, here;
  };

  std::vector<Run> runs;
  uint32_t n = 0;
  const float reach = P("db.reach", -1);  // least score at which a query's link brings in the clusters at its ends
  for (int k : mine)
    if (s[k] >= reach)
      for (int u : {g.uv[k].u, g.uv[k].v})
        if (was[u].node >= 0) {
          const Cluster& c = Q[H[was[u].node].of];
          runs.push_back({c.first, c.last});
        }
  // Each range once, sorted by its first cluster, then numbered consecutively in the local tree.
  std::sort(runs.begin(), runs.end(), [](auto& a, auto& b) { return a.first < b.first; });
  runs.erase(std::unique(runs.begin(), runs.end(), [](auto& a, auto& b) { return a.first == b.first; }), runs.end());
  if (const int cut = std::count_if(runs.begin(), runs.end(), [&](auto& r) { return part[r.first]; }))
    limit_note(
        "families",
        "% groups of families were grown anew without those that join them at lower levels: the database keeps wide groups in parts (db.wide)",
        cut);
  for (Run& r : runs) r.here = n, n += r.last - r.first;
  // Local number of database cluster c, or -1 if no range holds it.
  auto here = [&](uint32_t c) {
    auto r = std::upper_bound(runs.begin(), runs.end(), c, [](uint32_t c, const Run& r) { return c < r.first; });
    return r == runs.begin() || c >= (--r)->last ? -1 : int(r->here + c - r->first);
  };
  std::vector<Pull> v;
  std::vector<agg::Tree::Tie> T;
  // Every node at an end of a query's link gets a local cluster: that of its database node (-1 if not brought in), or a
  // new one of its own.
  for (int k : mine)
    for (int u : {g.uv[k].u, g.uv[k].v})
      if (Was& w = was[u]; w.here < 0) w.here = w.node >= 0 ? here(H[w.node].of) : n++;
  // Ties of the local tree: first the queries' links from p.low on (only the best between two nodes counts), then the
  // ties that the database keeps between the clusters brought in.
  for (int k : mine)
    if (const auto [a, b] = g.uv[k]; s[k] >= p.low && (was[a].here | was[b].here) >= 0)
      v.push_back({(uint32_t)std::min(was[a].here, was[b].here), (uint32_t)std::max(was[a].here, was[b].here),
                   (uint32_t)std::min(a, b), (uint32_t)std::max(a, b), tree_step(s[k], p, most)});
  bonds(v, odds,
        [&](uint32_t x, uint32_t y, float sum, uint32_t best) { T.push_back({(int)x, (int)y, sum, (uint16_t)best}); });
  for (const Run& r : runs)
    for (uint32_t c = r.first; c < r.last; c++)
      for (const Bond *b = B + Q[c].at, *z = B + Q[c + 1].at; b < z; b++)
        if (const int y = b->to < r.last ? r.here + b->to - r.first : here(b->to); y >= 0)
          T.push_back({int(r.here + c - r.first), y, b->sum, b->best});
  t.open = p.low;
  // Set up the tree with every local cluster on its own, database clusters at their stored sizes, and run the forks.
  if ((t.e = T.size())) {
    t.rooms(n, take);
    int32_t* same = g.take<int32_t>(n);
    std::copy(T.begin(), T.end(), t.T + 1);
    *t.gone = 1;
    for (uint32_t c = 0; c < n; c++) same[c] = c, t.D[c].size = 1;
    for (const Run& r : runs)
      for (uint32_t c = r.first; c < r.last; c++)
        t.lsize[r.here + c - r.first] = t.ln(t.D[r.here + c - r.first].size = Q[c].size);
    t.fork(p, same, take);
  }
  // Levels and printed scores of the queries' links, t.LOT at a time. The seats of the two ends are copied into
  // scratch, and a database node adds its stored way to the top of its cluster.
  const agg::Tree::Seat* S = t.S;
  t.S = g.take<agg::Tree::Seat>(2 * t.LOT);
  alignas(64) agg::Link uv[t.LOT + 16];
  alignas(64) float y[t.LOT + 16] = {}, low[t.LOT + 16] = {}, lev[t.LOT + 16];
  for (size_t at = 0; at < mine.size(); at += t.LOT) {
    const int m = std::min<size_t>(t.LOT, mine.size() - at);
    int some = 0, which[t.LOT];
    for (int i = 0; i < m; i++)
      if (const int k = mine[at + i], a = g.uv[k].u, b = g.uv[k].v; t.e && (was[a].here | was[b].here) >= 0) {
        for (int j : {0, 1}) {
          const Was& w = was[j ? b : a];
          agg::Tree::Seat& z = t.S[2 * some + j] = S[w.here];
          for (uint32_t& x : z.way) x += w.node >= 0 ? H[w.node].way : 0;
        }
        uv[some] = {2 * some, 2 * some + 1};
        y[some] = s[k];
        which[some++] = i;
      }
    if (some) t.levels(uv, y, some, lev);
    // Spread the levels back over the batch, from the last link down so that lev[] can be rewritten in place; a link
    // without a level gets min(score, p.low).
    for (int i = m, j = some; i--;) {
      const int k = mine[at + i];
      y[i] = s[k];
      low[i] = floor[k];
      lev[i] = j && which[j - 1] == i ? lev[--j] : std::min(s[k], p.low);
    }
    // 16 float lanes a step
    for (int i = 0; i < m; i += 16) put(y + i, K.printed(vf(low + i), vf(y + i), vf(lev + i), t.open));
    for (int i = 0; i < m; i++) s[mine[at + i]] = y[i];
  }
}

// Two bytes of evidence per node (size of the family, chance rows). A build stores them with each row, for both ends. A
// query takes them for each node from the database line with the best own score, as far as db.side says.
void db_sides(const evid::Graph& g, uint8_t (*nd)[2]) {
  if (db_building()) {
    marks_upto();
    for (int64_t k = 0; k < g.m; k++)
      for (int b : {0, 1}) memcpy(MARKS[g.row[k]].side[b], nd[(&g.uv[k].u)[b]], 2);
    return;
  }
  static const int how = P("db.side", 2);  // bit 0: take family size from the database, bit 1: chance rows
  std::vector<int32_t> best(g.N, INT32_MIN);
  for (int64_t k = 0; k < g.m; k++)
    if (const Ln& l = LN[g.row[k]]; G.within(l.a, l.b) && known(l).side[0][0] != UNHEARD)
      for (int b : {0, 1})
        if (const int u = (&g.uv[k].u)[b]; known(l).own > best[u]) {
          best[u] = known(l).own;
          for (int j : {0, 1})
            if (how >> j & 1) nd[u][j] = known(l).side[b][j];
        }
}
}

// Room in rows (address space) for the lines of the database: all of them plus four per pair of a query and a chain, at
// most db.rows, plus 64 rows of vector padding; 0 if no database is queried.
static int64_t known_count() {
  return G.known ? std::min(links().f.n[1] + 4. * G.n0 * G.n_folder, P("db.rows", 1 << 24)) + 64 : 0;
}

// Values of `step` in known_rows() beyond the rounds of the walk: before the evidence step, before the link step.
enum { AT_EVID = 8, AT_LINK };

// Query of a database: adds to the rows those lines of the database that the coming step will read, namely the lines
// around the partners of the queries. step < AT_EVID: a round of the walk; AT_EVID: evidence of neighbours; otherwise:
// close, trees and kin. New chains named by these lines join G.ch at the end (db_grow).
static void known_rows(int step) {
  if (!G.known) return;
  static Seen seen;  // lines of the database that are rows already, with their row
  const Links& K = links();
  const int64_t had = NL;
  static int64_t walked;  // rows before this one have lent their steps to the walk

  // A line that has been given a row but is not unpacked yet: chain c of this run, the other chain y, its end e.
  struct Wait {
    int c, y;
    End e;
  };

  std::vector<Wait> wait;
  // Reserves a row for the line with end e of chain c unless it is a row already or its other chain stays out. The
  // database's lines may fill half of the room for rows; the rest stays for the rows of the queries.
  auto join = [&](int c, const End& e) {
    if (2 * NL >= CAPL)
      return limit_note("rows", "% lines of the database were not read: the room for rows was full (db.rows)");
    if (e.met) return;
    const int y = db_need(e.to);
    e.met = true;
    if (y < 0 || !seen.add(K.key(DB_OF[c], e), NL)) return;
    NL++;
    wait.push_back({c, y, e});
  };
  // Unpacks the waiting lines into their reserved rows, prefetching the record of the other chain and the body of the
  // line some rows ahead.
  auto unpack = [&] {
    enum { AHEAD = 8 };  // rows of prefetch distance
    Ln* l = LN + NL - wait.size();
    g_ln.upto(LN + NL + 64);
    if (db_ahead) {
      for (const Wait& x : wait) db_want(K.body(DB_OF[x.c], x.e), DB_LINE);
      db_fetch();
    }
    for (size_t i = 0, n = wait.size(); i < n; i++, l++) {
      if (const Wait& x = wait[std::min(i + 2 * AHEAD, n - 1)]; true) line_ahead(K.X + x.e.to);
      if (const Wait& x = wait[std::min(i + AHEAD, n - 1)]; true) line_ahead(K.body(DB_OF[x.c], x.e));
      const auto& [c, y, e] = wait[i];
      K.line(DB_OF[c], e, *l);
      took(l->no);
      l->a = e.b ? y : c;
      l->b = e.b ? c : y;
    }
    wait.clear();
  };

  // A request: chain c of this run, its stretch from .. to (residues), and the score s of the row that asks.
  struct Ask {
    int c, from, to;
    float s;
  };

  int64_t unheard = 0, behind = 0;  // counts for the two limit notes at the end
  // Joins the best `most` lines of chain a.c with own score from `bar` on that overlap its stretch in at least `least`
  // residues and in `share` of the shorter stretch. near: only ends whose End::near is below it (256: all); there: only
  // lines to chains that are already in this run, though others also use up `most`.
  auto want = [&](const Ask& a, float bar, int most, int least, float share, int near = 256, bool there = false) {
    if (most)
      K.from(DB_OF[a.c], fixed(bar), [&](const End* e) {
        if (!most) return unheard++, false;
        const int both = std::min(a.to, e->upto()) - std::max(a.from, e->from());
        if (both < least || both < share * std::min(a.to - a.from, e->upto() - e->from()) || e->near >= near)
          return true;
        if (!there || db_here(e->to) >= 0) join(a.c, *e);
        return most--, true;
      });
  };

  // A row between a query and a chain of the database. The Ask part describes the database chain and its stretch.
  struct Mine : Ask {
    int place, part, q;  // rank within the part; part of the query; the query chain
    int64_t row;  // index in LN

    // key: query in the high half, chain in the low
    uint64_t pair(uint32_t chain) const { return (uint64_t)q << 32 | chain; }
  };

  // The rows `since` .. had between a query and a database chain with score from `low` on, best first; place counts
  // them within each part of the query (the part is found from the middle of the row's stretch on the query).
  auto mine = [&](int64_t since, float low) {
    std::vector<Mine> v;
    std::vector<int> n(D.of[G.n0].at);
    for (int64_t i = since; i < had; i++)
      if (const Ln& l = LN[i]; l.no && l.s >= low && std::min(l.a, l.b) < G.n0 && std::max(l.a, l.b) >= G.n0) {
        const bool b = l.b > l.a;
        const uint16_t *x = &l.a0 + 2 * b, *y = &l.a0 + 2 * !b;
        v.push_back(
            {{(&l.a)[b], x[0], x[1], l.s}, 0, int(D.of[(&l.a)[!b]].at + (y[0] + y[1] >> NODE + 1)), (&l.a)[!b], i});
      }
    if (db_ahead) {
      for (const Mine& a : v) K.want(DB_OF[a.c]);
      db_fetch();
    }
    std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.s > b.s; });
    for (Mine& a : v) a.place = n[a.part]++;
    return v;
  };
  // Kin of a part of a query: likely rows; rows to database relatives (on the stretch that is met) of chains with such
  // rows; relatives of likely partners without a row. From db.crowd kin on (a crowd), rows to kin escape the caps below
  // (stays, by row) and kin without a row is called (called: ways per query and database chain).
  static std::vector<uint8_t> stays;
  static std::unordered_map<uint64_t, int> called;
  // Updates stays and called from all rows of the queries; lead: the lines to called chains also join the rows, so that
  // the walk can reach them.
  auto crowd = [&](bool lead) {
    // db.likely: score from which a row is likely; db.holds: share of its stretch that a line must meet; db.pass: score
    // from which a row passes kinship on; db.ways: lines kept to one called chain; db.crowd: kin that make a crowd.
    const float likely = P("db.likely", 3), share = P("db.holds", .6), pass = P("db.pass", -3);
    const int ways = P("db.ways", 3), crowded = P("db.crowd", 400);
    std::vector<int32_t> at(DB_OF.size(), -1);  // by chain of this run: its best row in v, for the current query
    // True if from .. to covers at least `share` of the stretch of a.
    auto shares = [&](const Ask& a, int from, int to) {
      const int both = std::min(a.to, to) - std::max(a.from, from);
      return both > 0 && both >= share * (a.to - a.from);
    };
    // All rows of the queries, grouped by query and best first within each.
    auto v = mine(0, -1e8f);
    std::stable_sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.q < b.q; });
    stays.resize(had);
    std::vector<int> todo, many(D.of[G.n0].at);  // todo: kin still to expand; many: kin by part of a query
    std::vector<uint8_t> in(v.size());
    std::vector<std::pair<int, const End*>> calls;
    std::unordered_map<uint64_t, int> call;
    // One query at a time: start from its likely or called rows, then spread along the database's ties between
    // relatives.
    for (size_t i = 0, j; i < v.size(); i = j) {
      for (j = i; j < v.size() && v[j].q == v[i].q; j++) {
        if (int32_t& x = at[v[j].c]; x < 0) x = j;
        if (stays[v[j].row]) many[v[j].part]++;
        else if (v[j].s >= likely || called.count(v[j].pair(DB_OF[v[j].c]))) in[j] = 1, todo.push_back(j);
      }
      for (size_t k = 0; k < todo.size(); k++)
        if (const Mine& a = v[todo[k]]; many[a.part]++, a.s >= pass)
          K.ties(DB_OF[a.c], [&](const End* e) {
            const size_t y = db_here(e->to);
            const int x = y < at.size() ? at[y] : -1;
            if (!shares(a, e->from(), e->upto())) return;
            if (x < 0) {
              if (a.s >= likely) {
                const int n = call[a.pair(e->to)]++;
                many[a.part] += !n;
                if (n < ways) calls.push_back({todo[k], e});
              }
              // The relative has a row: it becomes kin if the tie's stretch on that chain covers enough of the row's
              // stretch.
            } else if (Ln l; !in[x] && !stays[v[x].row] &&
                             (K.line(DB_OF[a.c], *e, l), shares(v[x], (&l.a0)[2 * !e->b], (&l.a0)[2 * !e->b + 1])))
              in[x] = 1, todo.push_back(x);
          });
      todo.clear();
      for (size_t k = i; k < j; k++) at[v[k].c] = -1;
    }
    for (size_t k = 0; k < v.size(); k++)
      if (in[k] && many[v[k].part] >= crowded) stays[v[k].row] = 1;
    for (auto [k, e] : calls)
      if (const Mine& a = v[k]; many[a.part] >= crowded && called[a.pair(e->to)]++ < ways && lead) join(a.c, *e);
  };
  const int whole = P("db.whole", 4);  // best lines of a partner taken wherever they lie
  const float meet = P("db.meet", .35);  // share of the shorter stretch that a line must overlap
  // The family of a partner: its `whole` best lines anywhere, and its `most` best lines that meet the stretch of a.
  auto family = [&](const Ask& a, float bar, int most) {
    want({a.c, 0, 1 << 16}, bar, whole, 0, 0);
    want(a, bar, most, 1, meet);
  };
  // A round of the walk: the lines that can serve as second steps of a path. Partners that rank before `near` in their
  // part of the query take all such lines, the others only those to chains to which they are near (End::near < back).
  if (step < AT_EVID) {
    const float tau = P("wk.tau", 0), sum = P(step ? "wk.sum1" : "wk.sum", 0);
    const int near = P(step ? "db.near1" : "db.near", step ? 8 : 14), back = P(step ? "db.back1" : "db.back", 11),
              top = P("db.top", 160);  // most lines taken from one partner
    std::vector<int64_t> has(D.of[G.n0].at);  // lines joined so far, by part of a query
    // most steps per part of a query, best partners first
    const int most = P(step ? "db.steps1" : "db.steps", step ? 1000 : 2000);
    int64_t left = 0;
    Left less{"steps"};
    crowd(true);
    for (const Mine& a : mine(walked, step ? P("wk.tau1", 0) : tau)) {
      if (const int64_t was = NL; has[a.part] < most || stays[a.row])
        want(a, std::max(tau, sum - a.s), top, P("wk.least", 20), P("wk.share", .3), a.place < near ? 256 : back),
            has[a.part] += NL - was, behind += a.place >= near;
      else left++, less.one(a.q);
    }
    if (left)
      limit_note("steps", "% weak partners lent no steps: their part of the query had its most (db.steps)", left);
    walked = NL;
    // Evidence: first each part of a query keeps its best db.keep rows and its crowd kin, the others are marked as not
    // written. Then come the families of the partners and the lines among them.
  } else if (step == AT_EVID) {
    const int keep = P("db.keep", 400);
    int64_t lost = 0;
    const auto all = mine(0, -1e8f);
    {
      Left less{"rows"};
      crowd(false);
      for (const Mine& a : all)
        // -1e9: the row is not written
        if (a.place >= keep && !stays[a.row]) LN[a.row].s = -1e9f, lost++, less.one(a.q);
    }
    if (lost)
      limit_note(
          "rows",
          "% of % rows of queries went early, weak ones without a likely relative: their part of the query had its most (db.keep)",
          lost, all.size()),
          work_left((double)lost / all.size());
    const float low = P("ev.low", -4.5), from = P("ev.from", 1.5);
    const int few = P("db.few", 16);  // best partners per part heard fully; also lines per family
    const auto v = mine(0, low);
    for (const Mine& a : v)
      family(a, a.s >= from && a.place < few ? low : from, few), behind += a.s >= from && a.place >= few;
    // All lines of the best sure partners to chains that are already here.
    for (const Mine& a : v)
      if (a.s >= from && a.place < few) want(a, low, 1 << 30, 1, meet, 256, true);
    // The same for close, the trees and the kin.
  } else {
    const float faint = P("db.faint", -3.5), zero = P("cl.zero", -4.2), from = P("cl.from", -4.2);
    const int fam = P("db.fam", 32), fam2 = P("db.fam2", 32), few = P("db.members", 16);
    const auto v = mine(0, P("db.deaf", -12));
    for (const Mine& a : v) family(a, faint, fam);
    std::vector<Ask> met;

    // A line e from partner c to a member of its family. to: part of the query << 32 | database chain, or all ones if
    // the member has a row or was called; says: weight of the partner times the own score above cl.zero; both: overlap.
    struct Way {
      uint64_t to;
      int64_t says;
      const End* e;
      int c, both;
    };

    std::vector<Way> ways;
    std::vector<uint8_t> has(DB_OF.size());  // by chain of this run: a query has a row to it
    const float full = P("cl.full", 1);
    const int top = KNOWN * P("cl.top", 5);  // limit on the own score above cl.zero, in fixed() units
    for (const Mine& a : v) has[a.c] = 1, behind += a.s >= from && a.place >= few;
    for (const Mine& a : v)
      if (a.s >= from && a.place < few) {
        // by: weight of the partner, 0..255
        const int low = fixed(zero), by = lrintf(std::min((a.s - from) / (full - from), 1.f) * 255);
        K.from(DB_OF[a.c], low, [&](const End* e) {
          const int both = std::min(a.to, e->upto()) - std::max(a.from, e->from()), y = db_here(e->to);
          if (both >= meet * std::min(a.to - a.from, e->upto() - e->from()) && both >= 1)
            ways.push_back({(y >= 0 && y < (int)has.size() && has[y]) || called.count(a.pair(e->to))
                                ? ~0ull
                                : (uint64_t)a.part << 32 | e->to,
                            by * std::min(e->k.own - low, top), e, a.c, both});
          return true;
        });
      }
    // Members without a row: sum what the partners say of each, and per part of a query keep the db.met best; the
    // others go to `out`.
    std::vector<std::pair<uint64_t, int64_t>> sums;
    std::vector<uint64_t> out;
    const size_t most = P("db.met", 400);
    for (const Way& w : ways)
      if (~w.to) sums.push_back({w.to, w.says});
    Left less{"members"};
    int q = 0;
    std::sort(sums.begin(), sums.end());
    size_t n = 0;
    for (auto x : sums)
      if (n && sums[n - 1].first == x.first) sums[n - 1].second += x.second;
      else sums[n++] = x;
    for (size_t i = 0, j; i < n; i = j) {
      for (j = i; j < n && sums[j].first >> 32 == sums[i].first >> 32;) j++;
      if (j - i <= most) continue;
      std::stable_sort(&sums[i], &sums[j], [](auto& a, auto& b) { return a.second > b.second; });
      for (size_t k = i + most; k < j; k++) out.push_back(sums[k].first);
      while (D.of[q + 1].at <= out.back() >> 32) q++;  // q: the query that owns this part
      less.one(q, j - i - most);
    }
    std::sort(out.begin(), out.end());
    if (out.size())
      limit_note(
          "candidates",
          "% of % members of the families of weak partners were not read: their part of the query met more than its most (db.met)",
          out.size(), n);
    // Join the lines to the members that stay. Where the overlap is 16 residues or more, note the member in `met`, for
    // now with the row in `from` and the side in `to`.
    for (const Way& w : ways)
      if (const End* e = w.e; !std::binary_search(out.begin(), out.end(), w.to) && db_need(e->to) >= 0) {
        join(w.c, *e);
        if (const Seen::At& x = seen.at(K.key(DB_OF[w.c], *e)); w.both >= 16 && x.k)
          met.push_back({db_here(e->to), x.v, e->b});
      }
    unpack();
    // Now that the rows are unpacked, replace these by the member's stretch from .. to.
    for (Ask& a : met) {
      const uint16_t* s = &LN[a.from].a0 + 2 * !a.to;
      a.from = s[0];
      a.to = s[1];
    }
    for (const Ask& a : met) family(a, faint, fam2);
    // For the kin: all lines of the best db.kins partners per part, from score db.kin on, to chains that are already
    // here.
    for (const Mine& a : v)
      if (a.s >= P("db.kin", -2.2)) {
        if (a.place < P("db.kins", 40)) want(a, P("kin.zero", -3.5), 1 << 30, 1, meet, 256, true);
        else behind++;
      }
  }
  if (unheard)
    limit_note(
        "families",
        "% times a chain had more lines in the database than are heard (db.top, db.whole, db.few, db.fam, db.fam2)",
        unheard);
  if (behind)
    limit_note(
        "families",
        "% times a partner stood behind the best of its part of the query and was heard less (db.near, db.few, db.members, db.kins)",
        behind);
  unpack();
  RING = NL;
  db_grow();
}

// Only the lines of queries are written: other rows are emptied and marked as not written, short lines without a query
// are dropped, and TESTED is counted anew.
static void only_queries() {
  std::vector<uint8_t> is(NC);
  int64_t to = 0;
  TESTED = 0;
  for (int c = 0; c < NC; c++) is[c] = G.ch[C[c].u0].query;
  for (int64_t i = 0; i < NL; i++)
    if (Ln& l = LN[i]; is[l.a] | is[l.b]) TESTED += l.no > 0;
    else l.no = 0, l.s = -1e9f;
  for (int64_t k = 0; k < SHORT.n; k++) SHORT[to] = SHORT[k], to += is[SHORT[k].x] | is[SHORT[k].y];
  SHORT.n = to;
}

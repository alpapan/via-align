// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean.cpp: the back end of the search, everything that follows the list of candidates. lean_back() runs the stages in
// order: alignment, rigid fit and scores, polish, rows made by transitive alignment through third chains (walk),
// evidence of neighbours, the coordinate test of every line, family scores, further refinement, and output. This file
// holds the flow; the lean_*.h headers hold the stages.
// The working data are global arrays: LN (rows, struct Ln, NL of them, room for CAPL), FN (their columns) and C (one
// record per chain as loaded, NC of them, indexed by Chain::parent). The link_* functions give other files access to
// the parameters and formulas of the link step.

#include "lean_aln.h"
#include "lean_walk.h"
#include "lean_evid.h"
#include "lean_final.h"
#include "lean_link.h"
#include "lean_own.h"
#include <numeric>
#include "lean_more.h"
#include "lean_redo.h"
#include "lean_mend.h"
#include "lean_mile.h"
#include "lean_out.h"
#include "tail.h"
#include "lean_db.h"
#include "lean_told.h"
#include "lean_links.h"
#include "join.h"
#include <unistd.h>

// The one Kinship object (parameters and formulas of the link step) of the process, built at first use.
static const Kinship& kinship() {
  static const Kinship* K = new Kinship;
  return *K;
}

// The score that a list prints for a pair with this own score and no evidence from third chains.
float score_alone(float own) { return kinship().alone(own); }

// Packs the parameters of the link step into a Joining (join.h).
Joining link_par() {
  const Kinship& K = kinship();
  return {K.p, K.kp, K.node, K.join, K.near, LOWEST, evid::STEP, evid::INSERT, PAIR, PAIRS};
}

// Vector wrapper for Kinship::told: reads one vector of floats from own and from e, writes one to y.
void link_told(const float* own, const float* e, float* y) { put(y, kinship().told(vf(own), vf(e))); }

// Vector wrapper for Kinship::printed: the printed scores s of one vector of lines, from their own scores, the values y
// and the levels at which their ends join one family.
void link_printed(const float* own, const float* y, const float* level, float* s) {
  const Kinship& K = kinship();
  put(s, K.printed(K.floor(vf(own)), vf(y), vf(level), K.p.low));
}

// Linear map of the own score alone, Kinship::own * own + Kinship::off (lane 0 of the vector form).
float link_none(float own) { return _mm512_fmadd_ps(vf(kinship().own), vf(own), vf(kinship().off))[0]; }

// Called before mask(): keeps what later steps read of the chain as in its file. ext[EXT_POL]: a cpl::Pts header in the
// first 64 bytes, then the packed C-alpha points; ext[EXT_EXACT]: the residues as the rigid fit reads them.
void lean_chain(Chain& c) {
  // 192 bytes (three vectors) behind it may be read (anch.h)
  char* m = (char*)tl_alloc(64 + cpl::pts_bytes(c.L), 64, 192);
  *(cpl::Pts*)m = cpl::pack(c.x[A_CA], c.y[A_CA], c.z[A_CA], c.L, m + 64);
  c.ext[EXT_POL] = m;
  c.ext[EXT_EXACT] = fit_chain(c);
}

// Called after encode_chain(): forwards to say(), which stores a number derived from the encoded rows of c.
void lean_say(const Chain& c) { say(c); }

// lDDT of the alignment on the C-alpha points that lean_chain() packed, so positions are numbered as in the files.
// Returns 0 if the aligned pairs cannot be gathered.
float aln_lddt(const Chain& A, const Chain& B, const Aln& al) {
  static thread_local cnt::Work* w = new cnt::Work();
  static thread_local gath::Work* g = new gath::Work();
  if (!gath::gather(*(cpl::Pts*)A.ext[EXT_POL], *(cpl::Pts*)B.ext[EXT_POL], al.blk, al.nb, *w, *g)) return 0;
  cnt::count(*w);
  return w->all.lddt();
}

// For very large folders, where the file cannot hold all lines: may the rows with a score of at least low take more
// than room bytes as text. Estimated from a sample of rows without reading their blocks: a chain adds its id to a line
// and the digits of its positions to every block.
static bool overfull(float low, double room) {
  if (NL <= room / LONG_LINE) return false;

  enum { BY = 61, AHEAD = 16 };  // one row in BY is read; AHEAD sampled rows are prefetched at once

  std::vector<uint16_t> of(NC);
  double most = 0;
  // of[chain] = length of the id (at most 4000) << 3 | decimal digits of the chain length.
  for (int i = 0; i < NC; i++) of[i] = std::min(G.ch[C[i].u0].idlen, 4000) << 3 | digits(C[i].L);
  for (int64_t i = 0; i < NL; i += BY) {
    if (i % (BY * AHEAD) == 0)
      for (int k = AHEAD; k < 2 * AHEAD; k++) line_ahead(LN + std::min(i + BY * k, NL));
    if (const Ln& z = LN[i]; z.s >= low)
      // Fixed fields, both ids, and per block five characters (separators and two digits of length) plus the digits of
      // both positions; len / 50 stands for further digits of block lengths.
      most += 11 + FIFTH + (of[z.a] >> 3) + (of[z.b] >> 3) + z.no * (5 + (of[z.a] & 7) + (of[z.b] & 7)) + z.len / 50;
  }
  return 1.05 * BY * most > room;  // scaled up from the sample, with a margin of a twentieth
}

// Adds by * clamp(score of the row, low, top) to SAID[i] for every row that SAID covers; no effect while SAID is empty.
// SAID sums weighted scores of earlier stages per row (see lean_out.h).
static void said(float by, float low, float top) {
  for (size_t i = 0; i < SAID.size(); i++) SAID[i] += by * std::clamp(LN[i].s, low, top);
}

// The writer takes the lines with the best scores, so rows that will hardly be among them are dropped before the last
// polish, sooner in large families. Acts only where the rows scoring at least low may take more than out.pre times the
// bytes of the file: rows are binned by a key, best first, and the bins beyond that room are dropped.
static void fit_file(float low) {
  // Where the lines may pass half of the file, SAID is started; out.work is the weight of the present score in it.
  if (overfull(low, out_bytes() / 2.)) SAID.resize(NL), said(P("out.work", .4), -8, 6);
  double room = P("out.pre", 2) * out_bytes();  // out.pre: multiple of the file size that is kept for now
  if (!overfull(low, room)) return;

  enum { FINE = 64, N = 64 * FINE };  // FINE bins per unit of the key, 64 units

  std::vector<double> bytes(N);
  std::vector<uint16_t> at(NL);
  int cut = 0;
  crowds();
  sheets(0, NL, [&](Ln* l, int n, const VI* h) {
    alignas(64) float x[16], y[16];
    const VF many = look(h).family;
    // x: the key, 32 minus the score adjusted for the family size, not under 0, so the best rows fall in the first
    // bins. y: share of the bytes beyond a short line that is counted, under 1 in large families, where most lines may
    // be written as cores (lean_out.h).
    put(x, greater(vf(0), vf(32) - marked(as_f(h[HEAD_AT(s)]), many)));
    put(y, lesser(vf(1), exq(vf(4) - many)));
    for (int k = 0; k < n; k++)
      if (const Ln& z = l[k]; z.s >= low && written(z.a, z.b)) {
        bytes[at[&z - LN] = std::min(N - 1.f, FINE * x[k])] += SHORT_LINE + y[k] * (text_of(z) - SHORT_LINE);
      }
  });
  // cut: the first bin for which the room does not suffice.
  while (cut < N && (room -= bytes[cut]) > 0) cut++;
  int64_t lost = 0;
  Lost left("bytes");
  for (int64_t i = 0; i < NL; i++)
    if (Ln& l = LN[i]; at[i] >= cut) {
      lost++;
      if (l.s >= low) left(l.a, l.b);
      l.s = -1e9f;  // marks the row as not written
    }
  if (lost)
    limit_note("bytes", "% rows went early: the file (% bytes) holds far fewer", lost, out_bytes()),
        work_left((double)lost / NL, "final");
}

// Renumbers the chains (Chain::parent) so that chains with strong seeds get numbers near each other and the data of one
// family stay in the caches. Single linkage over the candidates, strongest first: each cluster is a linked list, and
// the smaller list is spliced in behind the chain that it links to. The left_of() counts follow. The two sides (see
// side) are numbered apart, side 0 first.
static void renumber(const std::vector<Cand*>& v) {
  const int n = G.nchain;
  // union-find parent; list links and tail, size per cluster
  std::vector<int32_t> root(n), next(n, -1), last(n), size(n, 1);
  std::vector<uint64_t> by(v.size());
  size_t at[257] = {};
  int to[2] = {};  // next free number of each side
  std::vector<bool> side(n);  // true: second folder
  auto each = [&](auto f) {
    for (size_t i = 0, m = v.size(); i < m; i++) line_ahead(v[std::min(i + 32, m - 1)]), f(v[i]);
  };
  std::vector<uint32_t> of(std::max(G.n, G.nall));  // Chain::parent of every unit
  for (size_t i = 0; i < of.size(); i++)
    of[i] = G.ch[i].parent, side[of[i]] = (int)of[i] >= G.n0;
  to[1] = std::count(side.begin(), side.end(), false);
  // Counting sort of the candidates by falling integer part of pre, which must lie in 0..255; by[] holds the two chain
  // numbers, one in each half of the word.
  each([&](const Cand* c) { at[256 - (int)c->pre]++; });
  for (int k = 0; k < 256; k++) at[k + 1] += at[k];
  each([&](const Cand* c) { by[at[255 - (int)c->pre]++] = (uint64_t)of[c->a] << 32 | of[c->b]; });
  for (int i = 0; i < n; i++) root[i] = last[i] = i;
  auto find = [&](int x) {
    while (root[x] != x) x = root[x] = root[root[x]];
    return x;
  };
  for (uint64_t k : by) {
    int x = k >> 32, y = (uint32_t)k, p = find(x), q = find(y);
    if (p == q) continue;
    // q becomes the smaller cluster; its whole list goes in right behind chain x of the larger one.
    if (size[p] < size[q]) std::swap(x, y), std::swap(p, q);
    next[last[q]] = next[x];
    next[x] = q;
    root[q] = p;
    size[p] += size[q];
    if (last[p] == x) last[p] = last[q];
  }
  // The resulting order is cut into pieces of pu.piece chains, and the pieces are dealt out in a scattered order, so
  // that a step that looks back at what it has seen so far (Bar) sees a fair sample.
  const int piece = P("pu.piece", 256), m = (n + piece - 1) / piece;
  int k = 0;
  std::vector<std::pair<float, int>> turn(m);
  // last[] is used again for the chains in list order, and below size[] for the new number of each chain.
  for (int i = 0; i < n; i++)
    if (root[i] == i)
      for (int x = i; x >= 0; x = next[x]) last[k++] = x;
  for (int i = 0; i < m; i++) turn[i] = {fmod(i * M_SQRT2, 1), i};  // multiples of an irrational number spread evenly
  std::sort(turn.begin(), turn.end());
  for (auto [_, i] : turn)
    for (int j = i * piece; j < std::min(n, i * piece + piece); j++) size[last[j]] = to[side[last[j]]]++;
  for (int u = 0; u < G.nall; u++) G.ch[u].parent = size[G.ch[u].parent];
  left_moved(size.data(), n);
}

// Builds C (a record per chain as loaded, at index Chain::parent), QUERY where only queries are written, and U4, the
// table of likely domains.
static void chains_init() {
  int n = G.nchain, had = 0;
  NC = n;
  C = (Ch*)big_alloc(sizeof(Ch) * NC);
  // Fills the record of the chain whose first unit is u: packed points and fit data of lean_chain(), length in the
  // file, terms of the masked and the file length, first unit, number of pieces, likely domains.
  auto one = [&](int u) {
    const Chain &c = G.ch[G.ch[u].top], &f = *c.full;
    had++;
    C[c.parent] = {*(cpl::Pts*)c.ext[EXT_POL],
                   (const fit16::Res*)c.ext[EXT_EXACT],
                   f.L,
                   ln(c.L),
                   (float)c.L,
                   std::max(0.f, ln(f.L / 300.f)),
                   std::max(0.f, ln(f.L / 800.f)),
                   u,
                   std::max(G.ch[u].npc, 1),
                   c.unit};
  };
  for (int u = 0; u < G.n; u += std::max(G.ch[u].npc, 1)) {
    // prefetch 24 and 12 units ahead
    const Chain &x = G.ch[std::min(u + 24, G.n - 1)], &y = G.ch[std::min(u + 12, G.n - 1)];
    line_ahead(&x.L);
    line_ahead(&x.full);
    line_ahead(&x.npc);
    line_ahead(x.ext);
    line_ahead(y.ext[EXT_POL]);
    line_ahead(&y.full->L);
    one(u);
  }
  for (int u = G.nall - (n - had); u < G.nall; u++) one(u);  // chains that a database has added, at the end of G.ch
  if (G.only) {
    QUERY.resize(n);
    for (int i = 0; i < n; i++) QUERY[i] = G.ch[C[i].u0].query;
  }
  // Layout of U4: four Dun (one 64-byte vector) per chain, by chain number; lists longer than four follow whole behind
  // these. Lists come in multiples of four, and an entry with n = 0 ends and fills the last four.
  size_t m = 4l * n;
  auto len = [](const Dun* u) {  // entries of a list, a multiple of four
    int k = 4;
    while (u[k - 1].n) k += 4;
    return k;
  };
  for (int i = 0; i < n; i++) m += C[i].un && C[i].un[3].n ? len(C[i].un) : 0;
  Dun* o = (Dun*)big_alloc(sizeof(Dun) * m + 64);
  U4 = o;
  o += 4l * n;
  for (int i = 0; i < n; i++) {
    const Dun* u = C[i].un;
    // C[i].un points to the four entries in the table, or to the whole copy behind it if the list is longer.
    put(U4 + 4l * i, u ? vi(u) : vi(0));
    C[i].un = U4 + 4l * i;
    if (u && u[3].n) {
      const int k = len(u);
      C[i].un = (Dun*)memcpy(o, u, sizeof(Dun) * k);
      o += k;
    }
  }
}

// The back end: takes the selected candidates v (best first), runs all stages from alignment to output and
// ends the run.
void lean_back(std::vector<Cand*>& v) {
  stage("aln");
  const int n = G.nchain;
  // untold() returns how many candidates stay (pairs with a line from SS_KNOWN lose theirs); the others are cut off
  // below, after renumber() has read them.
  const size_t stay = untold(v);
  if (!G.db) renumber(v);
  v.resize(stay);
  const double all = 8. * n;  // SS_CAP=off: rows per chain, address space only
  // The bound on rows follows from what the list may hold. steps: ln.most rows per chain; list: with SS_CAP=on ln.read
  // rows per line that is read, at least steps and at most ln.more above it. The pairs of queries get room of
  // their own (ASKED).
  const double steps = P("ln.most", 400) * n,
               list = std::min(
                   cap_on() ? std::clamp(P("ln.read", 1.5) * G.read_lines, steps, steps + P("ln.more", 4e6)) : all * n,
                   INT32_MAX / 4.),
               most = picked() ? std::min(steps, INT32_MAX / 8.) : list;
  if (picked()) {
    double k = 0;
    for (int u = 0; u < G.n; u += std::max(G.ch[u].npc, 1)) k += G.ch[u].query;
    // 2 * k * n: a pair with a query may take a second row
    ASKED = std::min({2 * k * n, list, INT32_MAX / 4. - most});
  }
  // CAPL: the rows for which LN and FN have room.
  CAPL = std::max<double>(v.size(), most) + v.size() + known_count() + G.told.size() + ASKED;
  // table LG[i] = ln(max(1, i))
  for (int i = 0; i < NLN; i += 16) _mm512_storeu_ps(LG + i, vln(greater(vf(1), vf(i) + vf(LANE))));
  chains_init();
  // Chains that span over 3,400 A (shift over 13): the words of the packed points cannot hold them, so no coordinate
  // test would be valid. They get no lines, and their candidates are removed.
  const int vast = std::count_if(C, C + n, [](const Ch& c) { return c.p.sh > 13; });
  if (vast) {
    limit_note("room", "% chains are too wide (over 3,400 A) for the last test: they get no lines", vast);
    for (int i = 0; i < n; i++)
      if (C[i].p.sh > 13) left_note("wide", G.ch[C[i].u0].id);
    v.erase(std::remove_if(
                v.begin(), v.end(),
                [](const Cand* c) { return std::max(C[G.ch[c->a].parent].p.sh, C[G.ch[c->b].parent].p.sh) > 13; }),
            v.end());
  }
  read_models();
  dense_init();
  fit_init();
  worth_init();
  TIDY = mem_vast();  // tidy() acts only with huge pages in use
  {
    std::vector<Cand*> none;
    align_all(none);
  }
  // Rows and their columns, with spare entries for trial rows; pages come ahead of use and need not be zero (any).
  LN = (Ln*)g_ln.make(sizeof(Ln) * (CAPL + TRIAL + 2 * RUN + MEND));
  FN = (Cols*)g_fn.make(sizeof(Cols) * (CAPL + TRIAL + 1));
  g_ln.any = g_fn.any = true;
  align_all(v);
  align_done();
  told_rows();
  stage("rows");
  // Candidates and the scratch of this thread are no longer needed.
  G.cand = decltype(G.cand)();
  v = std::vector<Cand*>();
  each_thread(Buf::drop);
  pol_init();
  const float weak = least();
  final_models();
  stage_items(NL);
  stage("fit");
  fit_rows(0, NL, M_FIT);
  told_scores();
  stage("pol");
  ND = NL;  // rows so far, before the walk
  spare_twins();
  lent_rows();
  polish_first();
  each_thread(Buf::drop);
  out_open();
  int64_t since = 0;
  ring_init();
  // wk.rounds rounds of transitive alignment through third chains; since: the first row that the previous round added.
  for (int r = 0, R = P("wk.rounds", 2); r < R; r++) {
    stage(r ? "walk+" : "walk");
    known_rows(r);
    const int64_t was = NL;
    walk(r, since, r == R - 1);
    since = was;
  }
  stage("evid");
  known_rows(AT_EVID);
  evidence();
  stage("fin");
  part_twins();
  fit_file(weak);
  float low = polish_last();
  stage("final");
  join_twins();
  KEY = decltype(KEY)();
  AGAIN = decltype(AGAIN)();
  low = fill_rows(low);
  each_thread(Buf::drop);
  head_rows();
  if (db_building()) db_heads();
  final_rows(low, 0, NL);
  // The columns are no longer read: their memory serves again.
  g_fn.done(FN);
  g_kc.done(PKD);
  each_thread(Buf::drop);
  tidy();
  stage("link");
  known_rows(AT_LINK);
  said(P("out.pair", .2), -9, 3);  // out.pair: weight of the tested score in SAID
  Lazy<int32_t> live;  // live[0..many): rows that the next steps work on
  int64_t many;
  const double whole = std::max(1., out_bytes() - 1e6);  // bytes for lines, less the buffers of out.cpp
  // Lines are weighed against their bytes where less than the share pu.file of the file is left for short lines.
  const double file = whole - P("pu.file", .1) * out_bytes();
  {
    evid::Graph g;
    many = families(more_from(), live, g);
    // If SAID is in use, rows added since it was filled (lean_close.h) get out.close, which stands for the weights of
    // both earlier scores, times the score stored in Ln::pair (steps of 1 / PAIR above LOWEST), clamped.
    const float both = P("out.close", .6);
    for (size_t i = SAID.size(); i && i < NL; i++)
      SAID.push_back(both * std::clamp(LOWEST + (float)LN[i].pair / PAIR, -8.f, 3.f));
    stage("redo");
    redo(g);
  }
  stage("mend");
  mend(live, many);
  stage("more");
  more_parts(live, many);
  stage("widen");
  widen();
  if (!db_building()) tail::mend();
  stage("mile");
  mile();
  stage("hone");
  hone();
  each_thread(Buf::drop);
  // Every line gets the pair's own score from its final blocks, and the family scores are made again on these.
  own::last();
  stage("write");
  // A database build stores its rows and ends here without writing a list.
  if (db_building()) db_links(), db_close(), stage_report(), run_end();
  if (IN->links) hand_links(IN->links, IN->listed, IN->listed_from);
  if (G.only) only_queries();
  Last last;
  // Choice of the lines that the file may hold: by the printed score, weighed against bytes where the file is short;
  // dropped rows (-1e9) lie under the -1e8 given here.
  last.most(G.read_lines, overfull(-1e8f, file) ? whole : 0, SHORT.n,
            [](auto& rows, auto took) { tail::cut(rows, took); });
  last.write();
  stage_items(last.lines);
  tail::write(last);  // the short lines of the pairs that waited
  out_close();
  stage_report();
  run_end();
}

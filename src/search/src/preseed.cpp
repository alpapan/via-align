// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// preseed.cpp: the prefilter stage as a seed search, which finds candidate pairs of units and fills G.pl.
// Each chain or piece is reduced to keypoint tokens (Keys) from its encoder planes, in small batches per thread.
// prefilter_seed() then runs the index search and chaining of hits (seedrun.h, seedk.h).
// The model comes from the files <encoder>.seed and, optionally, <encoder>.look (bytes per residue for a second,
// weighted look at each hit). Both must carry the checksum of the encoder weights.
// This file supplies the memory pools, the settings and the status notes.

#include "stages.h"
#include "db.h"
#include "seedrun.h"
#include <numeric>
using namespace seedk;

Pool pre_room;  // scratch of the selection stage; also holds the Facts table

namespace {
// Memory of the search: index cells, working scratch, and the five growing arrays of the pair list.
std::vector<std::pair<void*, size_t>> cell_room;
Pool work_room, pair_room[5];
Model model;
Front fr;
Look look;
bool have;  // seed model usable

// Per-thread state. A thread lets a few chains wait in a batch before their keys are made. Pool 0 holds the keys, pools
// 1 and 2 the look bytes and the wide look rows; each pool is released once the search is done with it.
struct Mine {
  Mine* next;  // next entry of the global list `all`
  Pool pool[3];
  uint32_t count[FAN + 1];  // counts filled by Batch::done(), summed in Env::counts()
  Batch* b = (Batch*)big_alloc(sizeof(Batch));  // the chains that wait

  // Returns n bytes from pool u. When a look pool starts a new stretch, Look::WIDE bytes at its start are filled by
  // look.spare() and skipped.
  char* take(size_t n, int u) {
    const size_t more = 1024 + 2 * Look::WIDE;  // readable slack behind a block, as seedrun.h expects
    Pool& p = pool[u];
    const char* was = p.base;
    char* q = (char*)p.get(n, more);
    if (u && p.base != was) look.spare((uint8_t*)q, Look::WIDE, u - 1), q += Look::WIDE, p.get(Look::WIDE, more);
    return q;
  }

  // Makes the keys and look bytes of all chains waiting in the batch.
  void work() {
    b->done(model, fr, [&](size_t n) { return take(n, 0); }, count, &look);
  }
};

std::atomic<Mine*> all;  // lock-free list of the Mine records of all threads

// The environment that Search<Env> (seedrun.h) is given: facts about each unit by rank of length (G.bylen), memory
// services and limits.
struct Env {
  enum { APART = 832 };  // bytes (13 cache lines): staggers grow() arrays within a page

  int n = G.n;
  Facts* of = (Facts*)pre_room.get(sizeof(Facts) * n, 64);  // facts per unit, indexed by rank; later G.pl.of

  // Fills of[] in order of rising length, prefetching the records of the chains 32 and 16 ranks ahead.
  Env() {
    auto at = [&](int r) -> const Chain& { return G.ch[G.bylen[std::min(r, n - 1)]]; };
    for (int r = 0; r < n; r++) {
      const Chain &c = at(r), &x = at(r + 32), &y = at(r + 16);
      line_ahead(&x.L);
      line_ahead(&x.nins);
      line_ahead(x.ext + EXT_SEED);
      line_ahead(y.ins);
      line_ahead(&G.ch[y.top].nins);
      line_ahead(&G.ch[y.top].L);
      of[r] = {(const Keys*)c.ext[EXT_SEED] + (c.piece - G.ch[c.top].piece),
               c.L,
               c.parent,
               G.ch[c.top].L,
               c.npc ? c.off : 0,
               likely_hole(c),
               (uint16_t)c.npc};
    }
  }

  const Keys* keys(int r) { return (const Keys*)of[r].keys; }

  // Sums the FAN counts over all threads into c.
  void counts(uint32_t* c) {
    memset(c, 0, 4 * FAN);
    for (Mine* m = all; m; m = m->next)
      for (int b = 0; b < FAN; b++) c[b] += m->count[b];
  }

  // Releases memory that the search has finished with: k = 0..2 that pool of every thread, k > 2 the index cells.
  static void spent(int k) {
    if (k > 2) {
      for (auto [p, b] : cell_room) mem_give(p, b);
      return cell_room.clear();
    }
    for (Mine* m = all; m; m = m->next) m->pool[k].drop();
  }

  int len(int r) { return of[r].len; }

  int kin(int r) { return of[r].kin; }  // number of the chain as loaded (Chain::parent)

  const int by = (int)P("seed.by", 8);  // residues at the end of a likely insert that may be matched

  // The likely insert of unit r, repacked from likely_hole(): low 16 bits less `by`, high 16 bits moved up to bit 18
  // (times four: four steps per diagonal). 0 if there is none.
  uint32_t hole(int r) {
    const uint32_t h = of[r].hole;
    return h ? (h & 0xffff) - by | h >> 16 << 18 : 0;
  }

  void* take(size_t b) { return work_room.get(b, 64); }

  void* cells(size_t b) { return cell_room.emplace_back(full_alloc(b + 64, false), b + 64).first; }

  // Array k of the pair list: reserves `most` bytes on first use, makes the first b bytes usable and returns its start,
  // which stays in place.
  void* grow(int k, size_t most, size_t b) {
    Pool& p = pair_room[k];
    if (!p.base) p.span(most + APART * k);
    p.upto(p.base + APART * k + b);
    return p.base + APART * k;
  }

  // Array k keeps its first b bytes and grows no more.
  static void grown(int k, size_t b) { pair_room[k].cut(APART * k + b); }

  static int threads() { return G.nthreads; }

  // A fault in one of these steps ends the run.
  template <class F> static void each(int n, int chunk, F fn) {
    parallel(n, chunk, [&](int64_t lo, int64_t hi, int tid) { t_guard_jump = nullptr, fn(lo, hi, tid); });
  }

  void* lend(size_t b) { return full_alloc(b, false); }

  void back(void* p, size_t b) { mem_give(p, b); }

  // Bytes allowed for the pair list: 20 bytes a pair times seed.pairs (pairs with seeds per residue searched).
  double left() { return 20 * P("seed.pairs", 4) * PL.res; }
};
}

// Opens <name>.seed and <name>.look for the encoder whose weights are net[0..bytes), and reads the
// settings of the keypoints. Returns true if a seed model with the checksum of these weights is usable.
bool seed_model(const char* name, const uint8_t* net, size_t bytes) {
  const Blob f = model_file((std::string(name) + ".seed").c_str());
  if (!f.p) return false;
  have = model.open(f.p, f.n) && model.h->sum == net_sum(net, bytes);
  if (have && !fr.open(model))
    run_fail("model", "the weights of the .seed file are too large for the sums of this build (seedk2.h)");
  if (have) fr.weak = std::max(-2e9, P("seed.weak", *model.weak) * model.h->sc);
  // The keypoint window moves by key.slope * log2(residues / key.mid), by at most key.most.
  fr.knee = P("key.mid", 200);
  fr.slope = P("key.slope", 3);
  fr.by = P("key.most", 2);
  fr.few = P("seed.few", 4);  // strong tokens under which a chain keeps its weak ones
  const Blob g = model_file((std::string(name) + ".look").c_str());
  if (have && !(look.open(g.p, g.n) && look.h->D == model.h->D && look.h->sum == model.h->sum))
    run_fail("model", "the .look file is not for this encoder");
  return have;
}

// Queues the chain, or each of its pieces, for key making and stores the Keys array in c.ext[EXT_SEED], one entry per
// piece. Called chain by chain, from any thread, after the planes c.zp are made.
void seed_chain(Chain& c) {
  static thread_local Mine* me;
  static const int most = (int)P("seed.batch", 2000);  // residues that may wait in a batch
  if (!have) return;
  if (!me)
    // First call on this thread: push its record onto the global list.
    for (me = new Mine(), me->next = all; !all.compare_exchange_weak(me->next, me);) {}
  const int n = std::max(c.npc, 1);
  Keys* to = (Keys*)(c.ext[EXT_SEED] = me->take(n * sizeof(Keys), 0));
  for (int k = 0, a, e; k < n; k++) {
    piece_span(c, k, a, e);
    uint8_t *lk, *wd;
    lk = (uint8_t*)me->take(LB * (e - a) + Look::SPARE, 1), wd = (uint8_t*)me->take(LN * (e - a) + Look::WIDE, 2);
    // A span longer than 1 << POSB residues is split into a linked list of Keys (x->more), each with its own part of
    // the look bytes. A plane holds 4 bytes per residue.
    for (Keys* x = to + k; x; x = x->more, a += 1 << POSB, lk += LB << POSB, wd += LN << POSB) {
      const int L = std::min(e - a, 1 << POSB);
      x->look = lk;
      x->wide = wd;
      x->more = e - a > L ? (Keys*)me->take(sizeof(Keys), 0) : nullptr;
      if (!me->b->fits(L)) me->work();
      me->b->add(c.zp + 4 * a, c.zld, L, x);
      if (me->b->at >= most) me->work();
    }
  }
}

// Makes the keys of the chains that still wait in any thread's batch. Call from one thread, when no more chains come.
void seed_rest() {
  for (Mine* m = all; m; m = m->next)
    if (m->b->n) m->work();
}

// After records were dropped from G.pl: trims the five pair arrays to G.pl.n + 64 words of 4 bytes.
void seed_fewer() {
  for (int k = 0; k < 5; k++)
    if (pair_room[k].base) Env::grown(k, 4 * (G.pl.n + 64));
}

// After the selection: releases the wide look rows, the index cells and the pair arrays. G.pl is no longer valid.
void seed_done() {
  if (db_building()) db_wait();
  Env::spent(2);
  Env::spent(3);
  for (Pool& p : pair_room) p.drop();
  G.pl.row = nullptr;
}

// Collects the settings of the search into a Par. Scores are in nats; defaults that depend on the model come from the
// heads of the .seed and .look files.
static Par seed_par() {
  const Head& h = *model.h;
  const float deep = P("seed.deep", 20);  // most hits of a token among 32 visitors
  // th0: nats from which a hit counts. phi, fewest: share and number of all tokens that a token looks at freely. rise:
  // nats by which the threshold of a visit rises for as many tokens again.
  Par p{(float)P("seed.th0", -6),        (float)P("seed.phi", 0.003),
        (float)P("seed.fewest", 1400),   deep,
        // w0, go, ge, skip, least: nats added to a hit, for a gap, per residue of a gap, per residue between hits, and
        // the least score of a pair.
        (float)P("seed.rise", 0.6),      (float)P("seed.w0", 2),
        (float)P("seed.go", 1),          (float)P("seed.ge", 0.07),
        (float)P("seed.skip", 0.02),     (float)P("seed.least", 0),
        (float)P("seed.sa", h.sa),       (float)P("seed.sb", h.sb),
        // ds: nats added to the file's s0; sn: nats per unit of ln(tokens)
        h.s0 + (float)P("seed.ds", 0),   (float)P("seed.sn", 0.7),
        // top: most nats of the rise by sn; look: hits looked back at
        (int)P("seed.top", 2),           (int)P("seed.look", 12),
        // A cell is visited if score + vw * norm * spread >= va * best - vb * bias - vn * norm + min(v2, v0 + v1 *
        // ln(tokens / 1e5)) nats.
        (float)P("seed.vw", 0.6),        (float)P("seed.va", 0.8),
        (float)P("seed.vb", 0.6),        (float)P("seed.vn", 0.15),
        h.dv + (float)P("seed.v0", 0.3), (float)P("seed.v1", 1),
        h.dv + (float)P("seed.v2", 1)};
  // The chaining costs take their defaults from the head of the look model.
  const LookHead* l = look.h;
  p.w0 = P("look.w0", l->w0), p.go = P("look.go", l->go), p.ge = P("look.ge", l->ge),
  p.skip = P("look.skip", l->skip), p.low = P("look.least", l->least);
  p.cap = P("seed.cap", 2);  // most nats charged for the length of a gap
  p.most = P("seed.most", 3500) * PL.more;  // upper limit on the tokens looked at freely
  p.over = P("seed.over", 0.3);  // nats for the step over a likely insert
  return p;
}

#include "seed_db.h"

// Runs the seed search over all units and fills G.pl (pairs, scores, first and last hit, unit facts). Reports every
// limit that cut work to the status file. Returns false if there is no seed model. Main thread only.
bool prefilter_seed() {
  if (!have) return false;
  const Head& h = *model.h;
  Par p = seed_par();
  seed_rest();
  Env e;
  // A database query takes its seeds from the index on disk; a database build saves the index (seed_db.h).
  if (G.known) return seeds_given(e), stage_items(G.pl.n), true;
  if (db_building()) seeds_save(p, e);
  p.room = P("seed.room", 20) * PL.res;  // room for hits: seed.room a residue searched
  p.fair = P("seed.fair", .5);  // share of a token's part of the room; beyond it, hits go by lot
  p.times = P("seed.times", 1);  // most hits that go by lot (seed.fair) per one of the other hits
  // A unit number and a position of POSB bits must fit one 32-bit word; long units count once per 1 << POSB residues.
  if (G.n + G.residues / (1 << POSB) >> 32 - POSB)
    run_fail("size", "more units than the seeds can number: split the folder into smaller ones");
  Search<Env> s(model, p, e);
  s.look = look;
  // Wide look rows by rank, for the gapless extension of records (G.pl.row).
  const int8_t** row = tl_new<const int8_t*>(G.n);
  for (int r = 0; r < G.n; r++) row[r] = (const int8_t*)e.keys(r)->wide;
  const Found f = s.run();
  work_room.drop();
  if (s.tally.full)
    limit_note("work", "% of % cells of seeds were left out: more visitors than their numbers hold", s.tally.full, h.K),
        work_left((double)s.tally.full / h.K);
  if (s.tally.rise)
    limit_note("work",
               "the bar of the seeds was raised by up to % thousandths of a nat: room for % hits (seed.room a residue)",
               1e3 * s.tally.rise, p.room);
  if (s.tally.lost)
    limit_note("work", "% pairs with seeds went by lot, of chains that have very many (seed.pairs a residue)",
               s.tally.lost),
        work_left(s.tally.lost / (s.tally.lost + f.n + 0.));
  if (s.tally.rise || s.tally.drawn > 1) work_left(1 - 1 / s.tally.over);
  if (s.tally.drawn > 1)
    limit_note(
        "work",
        "of the pairs within crowds of near copies as few as one in % kept their seeds (seed.fair): room for % hits",
        s.tally.drawn, p.room);
  // Per chain, for the status file: the hits (k = 0) and candidates (k = 1) that limits left out.
  for (int k : {0, 1})
    for (size_t i = 0; i < s.gone[k].size(); i++)
      if (const Chain& c = G.ch[G.ch[G.bylen[s.part[i].chain]].top]; s.gone[k][i] && (!G.only || c.query))
        left_of(k ? "candidates" : "hits")[c.parent] += s.gone[k][i];
  limit_note(
      "seeds",
      "the bars of hits and visits follow ln of the % tokens, as chance hits do (seed.sn, seed.v1): a token meets no fewer in a larger folder",
      s.tally.tokens);
  if (s.tally.most)
    limit_note("seeds", "a token looked freely at % of % tokens (seed.most), at further ones from a higher bar on",
               p.most, s.tally.tokens);
  if (s.tally.many) limit_note("seeds", "% pairs had more seeds than are chained", s.tally.many);
  if (s.tally.deep)
    limit_note("seeds", "% times a token had more hits among 32 visitors than are taken (seed.deep)", s.tally.deep);
  G.pl = {f.n, f.a, f.b, f.s, f.first, f.last, model.unit(), look.h->fine, row, e.of};
  stage_items(f.n);
  return true;
}

// Checksum of an encoder file: the sum of its 32-bit words from the first 64-byte boundary after the header, which is 8
// bytes plus a text whose length is the word at offset 4. Returns 0 for a file under 8 bytes.
uint32_t net_sum(const uint8_t* net, size_t bytes) {
  uint32_t tl, sum = 0;
  if (bytes < 8) return 0;
  memcpy(&tl, net + 4, 4);
  for (size_t i = ((size_t)8 + tl + 63) / 64 * 64; i + 4 <= bytes; i += 4) {
    uint32_t u;
    memcpy(&u, net + i, 4);
    sum += u;
  }
  return sum;
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// seed_db.h: the seed index of a database on disk, included as a part of preseed.cpp.
// At build time every keypoint token of every unit is stored in the cell of the index that it falls in, together with
// its half of the hit threshold (called the bar). A query reads only the cells that its own tokens visit, and of the
// database chains only the units that its hits name.
// Cells, thresholds, the second look at a hit and the chaining of hits follow seedk.h, lookk.h and seedrun.h hit by
// hit.

#pragma once
#include "db.h"

namespace {
// Sixteen stored tokens. z holds their bytes, each + 128 (unsigned), in groups of four: z[group][token][byte]. half
// holds for each token its share of the hit threshold (Probe::half).
struct alignas(64) Tile16 {
  uint8_t z[NG][16][4];
  int32_t half[16];
};

// Where a stored token comes from: the unit of the database and the residue within that unit.
struct Spot {
  uint32_t unit, at;
};

// A unit of the database as the file keeps it.
struct Unit {
  uint32_t chain, piece, len, hole;  // parent chain, piece number, residues, likely insert (Env::hole())
  uint64_t look, wide;  // index of its first row among all look rows; offset of its wide rows in DB_RECORDS
};

// What probed() finds for one token.
struct Probe {
  int cell, half, norm;  // its cell; bias less half its bar; squared norm
  int16_t s[NC];  // scores of the NC cells that are listed for its own cell
};

// Dot product of two token rows of TD bytes; `add` is added to every byte of a first.
inline int dot(const int8_t* a, const int8_t* b, int add = 0) {
  int s = 0;
  for (int k = 0; k < TD; k++) s += (a[k] + add) * b[k];
  return s;
}

inline int word(int x) { return std::clamp(x, -32768, 32767); }  // saturates to 16 signed bits

// Places token t (bias `bias`, branch br) in its cell, scores the neighbouring cells and sets its half of the hit
// threshold for an index of `tokens` tokens. Follows nearest(), probe() and find_hits().
inline Probe probed(const Par& P, double tokens, const int8_t* t, int bias, int br) {
  const Model& m = model;
  Probe p;
  int best = INT32_MIN, top = INT32_MIN;
  for (int k = 0, d = br * FAN; k < FAN; k++, d++)
    // The low bits of each score are replaced by k, so that the maximum also carries the number of the best cell.
    best = std::max(best, (m.b2[d] + dot(t, m.c2 + d * TD, 128)) & ~(FAN - 1) | k);
  p.cell = br * FAN + (best & FAN - 1);
  p.norm = dot(t, t);
  for (int k = 0; k < NC; k++) {
    const int d = m.cand[p.cell * NC + k];
    top = std::max<int>(top, p.s[k] = word(m.cb[d] + dot(t, m.c2 + d * TD, 128) >> 2));
  }
  // The constant term th0 of the threshold is left out here; the query adds it.
  p.half = bias - lrint(P.sa / 2. * bias +
                        (2. * P.sb * top + (P.s0 + P.sn * dm::log(std::max(tokens, 1.) * 1e-5)) * m.h->sc / 2));
  return p;
}

// Calls each(token row, bias, residue, branch) for every token of a unit whose branch is valid (under FAN). Keys
// records are linked by `more`; each further one covers the next 1 << POSB residues.
template <class Fn> void tokens_of(const Keys* x, Fn each) {
  for (int o = 0; x; x = x->more, o += 1 << POSB)
    for (int i = 0; i < x->n; i++)
      if (x->br[i] < FAN) each(x->tok + i * TD, x->lin[i], o + x->key[i], x->br[i]);
}

// Writes DB_SEEDS: counts, start and size of each cell, token tiles, their Spots, the units, then the look rows of all
// units with spare bytes before, between and behind them.
void seeds_save(const Par& P, Env& e) {
  const int K = model.h->K, n = G.n;
  std::vector<uint64_t> from(n + 1), at(K + 2);  // from[u]: tokens before unit u; at: cell starts, built below
  std::vector<Unit> U(n);
  uint64_t rows = Look::SPARE / LB;  // running count of look rows, behind the leading spare rows
  for (int u = 0; u < n; u++) {
    const int r = G.rank[u];
    const Chain& c = G.ch[u];
    from[u + 1] = from[u];
    tokens_of(e.keys(r), [&](auto...) { from[u + 1]++; });
    U[u] = {(uint32_t)c.parent, uint32_t(c.piece - G.ch[c.top].piece), (uint32_t)c.L, e.hole(r), rows, DB_WIDE[u]};
    rows += c.L + Look::SPARE / LB;
  }

  // A token with its cell (later: its slot among all slots), its half of the threshold and its origin.
  struct Got {
    const int8_t* t;
    uint32_t cell;
    int32_t half;
    Spot s;
  };

  std::vector<Got, Raw<Got>> got(from[n]);
  parallel(n, 16, [&](int64_t lo, int64_t hi, int) {
    for (int64_t u = lo; u < hi; u++) {
      Got* g = &got[from[u]];
      tokens_of(e.keys(G.rank[u]), [&](const int8_t* t, int b, int at, int br) {
        const Probe p = probed(P, from[n], t, b, br);
        *g++ = {t, (uint32_t)p.cell, p.half, {(uint32_t)u, (uint32_t)at}};
      });
    }
  });
  for (const Got& g : got) at[g.cell + 2]++;
  // Every cell takes whole tiles: its slots run from at[c + 1] to at[c + 2], a multiple of 16.
  for (int c = 0; c < K; c++) at[c + 2] = at[c + 1] + (at[c + 2] + 15 & ~15);
  const uint64_t slots = at[K + 1];
  std::vector<uint32_t> size(K);
  for (Got& g : got) g.cell = at[g.cell + 1] + size[g.cell]++;
  // The part is laid out in memory as it will lie in the file.
  const int64_t h[] = {(int64_t)from[n], (int64_t)slots, n, (int64_t)rows, model.h->sum};
  const size_t all = DB_LINE + whole_lines(8 * (K + 1)) + whole_lines(4 * K) + sizeof(Tile16) * (slots / 16) +
                     sizeof(Spot) * slots + whole_lines(sizeof(Unit) * n) + whole_lines(LB * rows);
  const std::shared_ptr<char> part = db_pages(all + 64);
  char* p = part.get();
  auto take = [&](size_t bytes, const void* x = nullptr) {
    if (x) memcpy(p, x, bytes);
    return std::exchange(p, p + whole_lines(bytes));
  };
  take(sizeof h, h);
  take(8 * (K + 1), &at[1]);
  take(4 * K, size.data());
  Tile16* T = (Tile16*)take(sizeof(Tile16) * (slots / 16));
  Spot* S = (Spot*)take(sizeof(Spot) * slots);
  take(sizeof(Unit) * n, U.data());
  uint8_t* R = (uint8_t*)take(LB * rows);
  parallel(got.size(), 2048, [&](int64_t lo, int64_t hi, int) {
    for (const Got *g = &got[lo], *z = g + (hi - lo); g < z; g++) {
      Tile16& t = T[g->cell / 16];
      for (int k = 0; k < NG; k++) {
        uint32_t x;
        memcpy(&x, g->t + 4 * k, 4);
        memcpy(t.z[k][g->cell % 16], &(x ^= 0x80808080), 4);
      }
      t.half[g->cell % 16] = g->half;
      S[g->cell] = g->s;
    }
  });
  // An empty slot holds zero bytes (128) and a half so low that it stays under every threshold.
  for (int c = 0; c < K; c++)
    for (uint64_t i = at[c + 1] + size[c]; i < at[c + 2]; i++) {
      for (int k = 0; k < NG; k++) memset(T[i / 16].z[k][i % 16], 128, 4);
      T[i / 16].half[i % 16] = -(1 << 29);
    }
  alignas(64) uint8_t pad[64 + Look::SPARE];
  look.spare(pad);
  memcpy(R, pad, Look::SPARE);
  parallel(n, 64, [&](int64_t lo, int64_t hi, int) {
    for (int64_t u = lo; u < hi; u++)
      memcpy(R + LB * U[u].look, e.keys(G.rank[u])->look, LB * U[u].len),
          memcpy(R + LB * (U[u].look + U[u].len), pad, Look::SPARE);
  });
  db_later([part, all] { DbOut(DB_SEEDS).raw(part.get(), all); });
}

// The mapped part DB_SEEDS, taken in the order in which seeds_save() wrote it. The counts f.n[] come from its first line.
struct Index {
  DbIn f{DB_SEEDS};
  const int K = model.h->K;
  const uint64_t* at = f.take<uint64_t>(K + 1);
  const uint32_t* size = f.take<uint32_t>(K);
  const Tile16* T = f.take<Tile16>(f.n[1] / 16);
  const Spot* S = f.take<Spot>(f.n[1]);
  const Unit* U = f.take<Unit>(f.n[2]);
  const uint8_t* rows = f.take<uint8_t>(LB * f.n[3]);
  const char* records = DbIn(DB_RECORDS).p - DB_LINE;
};

// The index, opened at the first call.
const Index& index_() {
  static const Index x;
  return x;
}

// Second look at a hit: the weight of the LW residue pairs around it, as Look::again(). It is built from the look rows
// around the query token; operator() takes those around a database token. A look byte holds two 4-bit halves.
struct Window {
  V q[2][2];  // [64-byte half][0: times low nibbles, 1: times whole bytes]
  int own;  // constant term of the product

  Window(const uint8_t* x) {
    alignas(64) int8_t a[2][LB * LW];
    own = 0;
    for (int k = 0; k < LB * LW; k++) {
      const int l = x[k] & 15, h = (x[k] >> 4) - 8;
      const bool last = k % LB == LB - 1;
      // operator() multiplies a[0] by the low nibble and a[1] by the whole byte of the other side. The last byte of a
      // row has look.h->bias in place of its low nibble.
      a[0][k] = (last ? look.h->bias : 16 * (l - 8)) - h;
      a[1][k] = h;
      own += last ? look.h->bias * l - 128 * (h + 8) : -128 * (l + h + 8);
    }
    SK_ALL (u, 2)
      SK_ALL (v, 2) q[u][v] = ld(a[v] + 64 * u);
  }

  int operator()(const uint8_t* x) const {
    V s = _mm512_setzero_si512();
    SK_ALL (u, 2) {
      const V y = ldu(x + 64 * u);
      dpbusd(s, _mm512_and_si512(y, _mm512_set1_epi8(15)), q[u][0]);
      dpbusd(s, y, q[u][1]);
    }
    return own + _mm512_reduce_add_epi32(s);
  }
};

// A hit of a query token on a token of database unit `unit`, weight v; sorted by unit, then by place.
struct Hit {
  uint32_t unit;
  uint16_t a, b;  // residue in the longer unit, in the other one
  uint32_t v;

  bool operator<(const Hit& o) const { return std::tie(unit, a, b, v) < std::tie(o.unit, o.a, o.b, o.v); }
};

// A pair of units with a chain of hits: piece `piece` of query `chain` and database unit `unit`. s, first and last are
// packed as in PreList.
struct Rec {
  int32_t chain, piece;
  uint32_t unit, s, first, last;
  bool up;  // the query unit is the longer one
};

std::vector<Rec> RECS;  // filled by seeds_ask(), consumed by seeds_given()

// Chains the m sorted hits of one pair of units, in the fixed point of chains(). ha, hb: likely inserts of the longer
// and the other unit (low 12 bits: residue, high 16: length in quarter residues). Fills r.s (best score | m << 16),
// r.first and r.last; returns whether the best chain reaches c.least. Not thread safe (static scratch).
bool chained(const Hit* h, int m, const Costs& c, uint32_t ha, uint32_t hb, Rec& r) {
  struct Was {
    int a, b, dg, d2, val, sa, sb;
  };

  static std::vector<Was> w;
  w.resize(m);
  int best = -1;
  for (int y = 0; y < m; y++) {
    // dg: diagonal in quarter residues; d2: the same with the likely inserts before the hit taken out.
    const int a = h[y].a, b = h[y].b, v = h[y].v + c.w0, dg = 4 * (a - b),
              d2 = dg - (a >= int(ha & 4095) ? ha >> 16 : 0) + (b >= int(hb & 4095) ? hb >> 16 : 0);
    Was x{a, b, dg, d2, v, a, b};
    int top = v + 1;
    for (int l = std::max(0, y - c.look); l < y; l++) {
      const Was& p = w[l];
      const int mn = std::min(a - p.a, b - p.b),
                // Shift of diagonal against the earlier hit: plain, or with the inserts stepped over at the extra cost
                // c.over.
                dd = std::min({std::abs(dg - p.dg), std::abs(d2 - p.d2) + c.over, 65535});
      if (mn <= 0) continue;
      const int z = std::min(32767, p.val + (v * std::min(mn, c.wide) >> c.shift) -
                                        std::min(c.cap, int(int64_t(dd) * c.ge >> 16)) -
                                        (std::max(mn - c.wide, 0) * c.skip >> 16) - (dd ? c.go : 0));
      if (z >= top) x.sa = p.sa, x.sb = p.sb, top = z;
      x.val = std::max(x.val, z);
    }
    if (w[y] = x; x.val > best) best = x.val, r.first = x.sa << 16 | x.sb, r.last = a << 16 | b;
  }
  r.s = best | m << 16;
  return best >= c.least;
}
}

Wide wide_form() {
  alignas(64) static uint8_t fill[Look::WIDE + 64];
  look.spare(fill, sizeof fill, 1);
  return {LN, Look::WIDE, fill};
}

const uint8_t* wide_rows(const Chain& c, int k) { return ((const Keys*)c.ext[EXT_SEED])[k].wide; }

// Seed search of the queries (G.ch before make_units()) in the index of the database. Leaves the pairs of units in RECS
// and returns in `chains` the numbers of the database chains that they name, sorted, each once.
void seeds_ask(std::vector<uint32_t>& chains) {
  if (!have) run_fail("model", "no seeds for this encoder or build");
  seed_rest();
  const Par P = seed_par();
  const Index& X = index_();
  const Model& m = model;
  const float sc = m.h->sc, un = m.unit();
  const double nt = X.f.n[0];
  if (X.f.n[4] != m.h->sum)
    run_fail("read", "the database $ was made with other weights: build it anew", G.db, EXIT_START);
  // db.hit: nats by which a query goes under the hit threshold. db.visit: the same for the threshold on visited cells.
  // db.many: factor on the number of tokens it may meet. The last two stand in for the visits that database tokens
  // would pay the query. seed.by: as in Env.
  const float hit = ::P("db.hit", 2), wider = ::P("db.visit", 2), more = ::P("db.many", 4);
  const int by = ::P("seed.by", 8);
  // the query's constant term; least weight of a hit
  const int th = lrintf((1 - P.sa) * (P.th0 - hit) * sc), least = lrintf(P.low / un);
  const double visit = (std::min<double>(P.v2, P.v0 + P.v1 * dm::log(std::max(nt, 1.) * 1e-5)) - wider) * sc / 4,
               many = std::max<double>(P.fewest, P.phi * nt) * more;
  // scale and offset from a Window product to score steps
  const double a = look.h->nat / un, c0 = (look.h->add + P.w0) / un;
  // Costs of chaining in fixed point, as in chain_hits().
  const Costs C{0,
                (int)lrintf(P.go / un),
                (int)lrintf(P.ge / un * 16384),
                (int)lrintf(P.skip / un * 65536),
                LW,
                4,
                P.look,
                std::max(0, (int)lrintf(P.least / un)),
                (int)std::min(32767.f, P.cap / un),
                (int)lrintf(4 * P.over / P.ge)};
  std::vector<Hit> hits;
  std::vector<uint64_t> raw;
  int64_t cut = 0, over = 0;  // pairs over MOST, records dropped
  const size_t most = ::P("db.seeded", 2000);  // records that a unit of a query may keep
  // db.firm: nats from which a record counts as firm. db.firms: records kept for each firm one where that exceeds
  // db.seeded.
  const uint32_t firm = ::P("db.firm", 10) / un;
  const size_t times = ::P("db.firms", 3);
  for (int i = 0; i < G.n; i++)
    for (int k = 0; k < std::max(G.ch[i].npc, 1); k++) {
      // A local copy of the chain is narrowed to piece k with its margin.
      Chain c = G.ch[i];
      int from, to;
      piece_span(c, k, from, to);
      c.top = i;
      c.off = from;
      c.L = to - from;
      hits.clear();
      const Keys* keys = (const Keys*)c.ext[EXT_SEED] + k;
      const uint32_t h = likely_hole(c), hole = h ? (h & 0xffff) - by | h >> 16 << 18 : 0;  // packed as Env::hole()
      // For each token of the query unit: choose the cells to visit, scan their tiles, weigh the raw hits. Follows
      // probe() and scan().
      tokens_of(keys, [&](const int8_t* t, int bias, int at, int br) {
        const Probe p = probed(P, nt, t, bias, br);
        const uint16_t* cand = m.cand + p.cell * NC;
        double s[NC], best = -1e9, held = 0;
        int sum = 0;
        raw.clear();
        // A listed cell is visited if its score reaches lo; lo rises where the cells above it hold more than `many`
        // tokens.
        for (int j = 0; j < NC; j++) best = std::max(best, s[j] = p.s[j] + p.norm / 4. * (m.wide[cand[j]] * P.vw));
        double lo = P.va * best + visit - P.vb / 4. * bias - P.vn / 4. * p.norm;
        for (int j = 0; j < NC; j++) held += s[j] >= lo ? X.size[cand[j]] : 0;
        lo += std::min<double>(P.top, P.rise * std::max(held / many - 1, 0.)) * sc / 4;
        for (int g = 0; g < TD; g++) sum += t[g];
        V w[NG];
        SK_ALL (g, NG) w[g] = bc(t + 4 * g);
        // The stored bytes carry + 128, so 128 times the sum of the query bytes is taken off. A slot is a hit if the
        // dot product plus both halves, less the constant term, is not negative.
        const V add = _mm512_set1_epi32(p.half - th - 128 * sum);
        for (int j = 0; j < NC; j++)
          if (const int d = cand[j]; s[j] >= lo || d == p.cell)  // the token's own cell is always visited
            for (uint64_t o = X.at[d], e = X.at[d + 1]; o < e; o += 16) {
              const Tile16& z = X.T[o / 16];
              V x[2] = {add, ld(z.half)};
              SK_ALL (g, NG) dpbusd(x[g % 2], ld(z.z[g]), w[g]);
              for (uint32_t on =
                       mask_bits(_mm512_cmpge_epi32_mask(_mm512_add_epi32(x[0], x[1]), _mm512_setzero_si512()));
                   on; on &= on - 1)
                raw.push_back(o + __builtin_ctz(on)), __builtin_prefetch(X.S + raw.back());
            }
        const Window win(keys->look + LB * at - Look::SPARE);
        // Prefetch the units, then the look rows of all raw hits, before they are weighed.
        for (uint64_t o : raw) __builtin_prefetch(X.U + X.S[o].unit);
        for (uint64_t o : raw) {
          const uint8_t* x = X.rows + LB * (X.U[X.S[o].unit].look + X.S[o].at) - Look::SPARE;
          Look::ask(x);
        }
        for (uint64_t o : raw) {
          const Spot& y = X.S[o];
          const Unit& u = X.U[y.unit];
          const long v = lrint(a * win(X.rows + LB * (u.look + y.at) - Look::SPARE) + c0);
          const bool up = c.L > (int)u.len;
          if (v >= least)
            hits.push_back(
                {y.unit, uint16_t(up ? at : y.at), uint16_t(up ? y.at : at), (uint32_t)std::clamp(v, 0l, 254l)});
        }
      });
      std::sort(hits.begin(), hits.end());
      const size_t was = RECS.size();
      // The hits of each database unit are chained, at most MOST of them; chains that reach the least score become
      // records.
      for (size_t x = 0, y; x < hits.size(); x = y) {
        for (y = x; y < hits.size() && hits[y].unit == hits[x].unit;) y++;
        const Unit& u = X.U[hits[x].unit];
        Rec r{i, k, hits[x].unit};
        r.up = c.L > (int)u.len;
        cut += y - x > MOST;
        if (chained(&hits[x], std::min<size_t>(y - x, MOST), C, r.up ? hole : u.hole, r.up ? u.hole : hole, r))
          RECS.push_back(r);
      }
      // Where the unit has more records than it may keep, those with the best chain scores (low 16 bits of s) stay, put
      // back in the order of their units.
      if (const size_t may = std::max<size_t>(
              most,
              times * std::count_if(RECS.begin() + was, RECS.end(), [&](auto& r) { return (r.s & 0xffff) >= firm; }));
          RECS.size() - was > may) {
        std::stable_sort(RECS.begin() + was, RECS.end(),
                         [](auto& a, auto& b) { return (a.s & 0xffff) > (b.s & 0xffff); });
        over += RECS.size() - was - may;
        left_note("seeded", c.id, RECS.size() - was - may);
        RECS.resize(was + may);
        std::sort(RECS.begin() + was, RECS.end(), [](auto& a, auto& b) { return a.unit < b.unit; });
      }
    }
  for (const Rec& r : RECS) chains.push_back(X.U[r.unit].chain);
  if (over)
    limit_note("candidates", "% pairs with weak seeds were not extended: their query had its most of such (db.seeded)",
               over);
  std::sort(chains.begin(), chains.end());
  chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
  limit_note(
      "seeds",
      "the bars of hits and visits follow ln of the % tokens, as chance hits do (seed.sn, seed.v1): a token meets no fewer in a larger folder",
      nt);
  if (cut) limit_note("seeds", "% pairs had more seeds than are chained", cut);
}

// After make_units(): turns RECS into G.pl, as prefilter_seed() leaves it. Records whose database chain is not loaded
// (db_here() < 0) are skipped. The wide rows of database units point into the mapped index.
static void seeds_given(Env& e) {
  const Index& X = index_();
  std::vector<int> first(G.nchain);  // first unit in G.ch of each loaded chain
  const int8_t** row = tl_new<const int8_t*>(G.n);
  uint32_t* v[5];
  size_t n = 0;
  for (int u = G.n; u--;) first[G.ch[u].parent] = u;
  // the five arrays of PreList, with spare entries
  for (auto& p : v) p = (uint32_t*)pre_room.get(4 * (RECS.size() + 64), 64);
  for (int r = 0; r < G.n; r++) row[r] = e.kin(r) < G.n0 ? (const int8_t*)e.keys(r)->wide : nullptr;
  for (const Rec& r : RECS)
    if (const Unit& u = X.U[r.unit]; db_here(u.chain) >= 0) {
      const int q = G.rank[first[r.chain] + r.piece], t = G.rank[first[db_here(u.chain)] + u.piece];
      row[t] = (const int8_t*)X.records + u.wide;
      v[0][n] = r.up ? q : t;
      v[1][n] = r.up ? t : q;
      v[2][n] = r.s;
      v[3][n] = r.first;
      v[4][n++] = r.last;
    }
  G.pl = {n, v[0], v[1], v[2], v[3], v[4], model.unit(), look.h->fine, row, e.of};
  RECS = {};
}

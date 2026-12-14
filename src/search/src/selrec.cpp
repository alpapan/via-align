// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// selrec.cpp: turns the records of the seed search (G.pl) into the list of candidates for the alignment stage, best
// first.
// What counts is the rank of a pair among the records of each of its two units. By the ranks of the seed scores a few
// times the final list is chosen (narrow) and extended without gaps. These records are ranked again, also within the
// region of the chain where they lie, so that a large family on one domain does not hide the others.
// Scores, ranks and sizes give the log odds that the pair is related, and the records are ranked once more on these
// odds. The sort key is ln of what the pair is expected to add, less a charge for what it will cost.
// Ranks are kept as 8 * log2(rank) in 16 bits, from counts over NB score classes per unit. Units are numbered by G.rank
// (rising length).

#include "stages.h"
#include "db.h"

namespace {
// NB: score classes per unit. LB: bits of a length stored beside the number of a region. NK: steps of the key. KU: key
// steps per unit of the key. K0: the lowest key is -K0. LOT: records counted per batch.
enum { NB = 32, LB = 12, NK = 1024, KU = 32, K0 = 24, LOT = 256 };

typedef __m512i V;
typedef __m512 F;

// Short names for operations on vectors of 16 lanes of 32 bits.
inline V all(int x) { return _mm512_set1_epi32(x); }

inline F all(float x) { return _mm512_set1_ps(x); }

inline V row(const void* p) { return _mm512_loadu_si512(p); }

inline void put(void* p, V x) { _mm512_storeu_si512(p, x); }

inline F real(V x) { return _mm512_cvtepi32_ps(x); }

// the lowest `bits` bits of each lane
inline V low(V x, int bits) { return _mm512_and_si512(x, all((1 << bits) - 1)); }

inline V high(V x) { return _mm512_srli_epi32(x, 16); }  // the upper 16 bits of each lane

inline V add(V x, V y) { return _mm512_add_epi32(x, y); }

inline V pick(V i, const void* p) { return _mm512_i32gather_epi32(i, p, 4); }  // gathers 32-bit entries p[i]

// Gathers from an array of 16-bit entries: 32 bits are read at entry i, the entry is the low half of the lane.
inline V pick2(V i, const void* p) { return _mm512_i32gather_epi32(i, p, 2); }

// mask of the first k lanes, all 16 if k >= 16
inline __mmask16 first(int64_t k) { return k < 16 ? (1 << k) - 1 : 0xffff; }

// Approximate log2 of a positive float from its bit pattern, linear between the powers of two (Mitchell, IRE Trans
// Electron Comput EC-11:512, 1962).
inline F lg(F x) { return _mm512_fmadd_ps(real(_mm512_castps_si512(x)), all(1.f / (1 << 23)), all(-127.f)); }

// Scratch array of k entries from pre_room, with spare bytes so that whole vectors may run past its end.
template <class T> T* take(size_t k) { return (T*)pre_room.get(sizeof(T) * k + 128, 64); }

// c holds the 32 class counts of one unit (16 bits each, the highest class is the best). On return each lane holds 8 *
// log2 of the middle rank of its class, ranks counted from the best class down. Returns the sum of the counts
// (saturating at 65535).
inline int ranks(V& c) {
  alignas(64) static const uint16_t up[32] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16,
                                              17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0};
  const V none = _mm512_setzero_si512();
  // Saturating suffix sums: s[k] = records in class k and all higher classes.
  V s = _mm512_adds_epu16(c, _mm512_maskz_permutexvar_epi16(0x7fffffff, row(up), c));
  s = _mm512_adds_epu16(s, _mm512_alignr_epi32(none, s, 1));
  s = _mm512_adds_epu16(s, _mm512_alignr_epi32(none, s, 2));
  s = _mm512_adds_epu16(s, _mm512_alignr_epi32(none, s, 4));
  s = _mm512_adds_epu16(s, _mm512_alignr_epi32(none, s, 8));
  // t = twice the middle rank of the class = (s - c + 1) + s, at least 2. As a float, its exponent and top three
  // mantissa bits are 8 * (127 + log2 t) in steps of 1/8; subtracting 8 * 128 also halves t. p: even lanes, q: odd.
  const V t = _mm512_max_epu16(_mm512_adds_epu16(_mm512_adds_epu16(s, _mm512_set1_epi16(1)), _mm512_subs_epu16(s, c)),
                               _mm512_set1_epi16(2));
  const V p = _mm512_srli_epi32(_mm512_castps_si512(real(low(t, 16))), 20),
          q = _mm512_srli_epi32(_mm512_castps_si512(real(high(t))), 4);
  c = _mm512_sub_epi16(_mm512_mask_blend_epi16(0xaaaaaaaa, p, q), _mm512_set1_epi16(128 << 3));
  return _mm_extract_epi16(_mm512_castsi512_si128(s), 0);
}

// Maps a record's score (low 16 bits of PreList::s) to its class 0 .. NB - 1: `per` classes for each doubling of 1 +
// score * width.
struct Law {
  F per, width;  // width: factor on the score, the reciprocal of a width

  V operator()(V s) const {
    return _mm512_min_epi32(
        all(NB - 1), _mm512_cvttps_epi32(_mm512_mul_ps(per, lg(_mm512_fmadd_ps(real(low(s, 16)), width, all(1.f))))));
  }
};

const float LN2 = 0.6931472f, UN = LN2 / 8;  // UN: one step of a log rank (1/8 of a doubling), in nats

// Adds one to H[a[i]] and H[b[i]] for k records. The counts stop at 0xffff; with fewer than 0x8000 units they cannot
// get there, so the check is left out.
inline void tally(uint16_t* H, const uint32_t* a, const uint32_t* b, size_t k) {
  if (G.n < 0x8000)
    for (size_t i = 0; i < k; i++) H[a[i]]++, H[b[i]]++;
  else
    for (size_t i = 0; i < k; i++) H[a[i]] += H[a[i]] < 0xffff, H[b[i]] += H[b[i]] < 0xffff;
}

// Keeps about `want` of the records of R, those with the best ranks in both of their units, and packs the arrays of R
// in place. Returns the number kept (R.n is not changed). The number of records of every unit is added to sum[] at the
// number of its chain (Facts::kin).
size_t narrow(PreList& R, size_t want, float* sum) {
  const int n = G.n;
  const size_t m = R.n;
  // ext.per: score classes per doubling; ext.width: the score, in nats, at which 1 + score / width is 2.
  const Law law{all((float)P("ext.per", 5)), all(R.unit / (float)P("ext.width", 2))};
  uint16_t* H = take<uint16_t>((size_t)n * NB);  // NB counts per unit, later its log ranks
  memset(H, 0, 2ull * NB * n);
  // index in H of class k of unit c (c * NB + k)
  auto at = [](V c, V k) { return _mm512_or_si512(_mm512_slli_epi32(c, 5), k); };
  // Count the records by unit and class: the indices of a batch are made in vectors, then counted one by one.
  for (size_t o = 0; o < m; o += LOT) {
    alignas(64) uint32_t u[2][LOT];
    const int k = std::min<size_t>(LOT, m - o);
    for (int i = 0; i < k; i += 16) {
      for (uint32_t* p : {R.s, R.a, R.b}) line_ahead(p + o + i + LOT);
      const V c = law(row(R.s + o + i));
      put(u[0] + i, at(row(R.a + o + i), c));
      put(u[1] + i, at(row(R.b + o + i), c));
    }
    tally(H, u[0], u[1], k);
  }
  // Charges added to the log rank of a unit, per ln(length) and per ln(number of pieces of its chain), in steps of UN.
  const float len = P("ext.len", 0.25) / UN, npc = P("ext.npc", 1.2) / UN;
  float ln = 0;
  // Counts become log ranks plus the charges of the unit. Units come by rising length, so ln(length) is reused.
  for (int r = 0, L = 0; r < n; r++) {
    const Facts& c = R.of[r];
    V x = row(H + r * NB);
    sum[c.kin] += ranks(x);
    if (c.len != L) ln = dm::logf(L = c.len);
    put(H + r * NB, _mm512_add_epi16(x, _mm512_set1_epi16(len * ln + (c.npc ? npc * dm::logf(c.npc) : 0))));
  }
  // Key of the 16 records from i on: the sum of the entries of H for both units, smaller is better. Lanes past the end
  // of the list read H[0].
  auto key = [&](size_t i) {
    const V c = law(row(R.s + i)), in = _mm512_maskz_mov_epi32(first(m - i), all(-1));
    return add(low(pick2(_mm512_and_si512(in, at(row(R.a + i), c)), H), 16),
               low(pick2(_mm512_and_si512(in, at(row(R.b + i), c)), H), 16));
  };
  uint32_t h[NK] = {};
  // The cut is set on a sample: groups of 16 records at equal steps, about ext.sample records at most.
  const size_t step = 16 * (m / (size_t)P("ext.sample", 16384) + 1);
  size_t seen = 0;
  int cut = 0;
  for (size_t i = 0; i + 16 <= m; i += step, seen += 16) {
    alignas(64) uint32_t k[16];
    put(k, _mm512_min_epi32(key(i), all(NK - 1)));
    for (uint32_t x : k) h[x]++;
  }
  // cut = the first key at which the share of sampled records up to it reaches want / m.
  for (double c = 0; cut < NK && (c += h[cut]) * m < (double)want * seen;) cut++;
  size_t to = 0;
  // Records with a key up to the cut move to the front of all five arrays.
  for (size_t i = 0; i < m; i += 16) {
    const __mmask16 k = _mm512_mask_cmple_epi32_mask(first(m - i), key(i), all(cut));
    for (uint32_t* p : {R.s, R.a, R.b, R.first, R.last})
      line_ahead(p + i + LOT), put(p + to, _mm512_maskz_compress_epi32(k, row(p + i)));
    to += __builtin_popcount(mask_bits(k));
  }
  return to;
}

// The part DB_RANKS of a database: the class counts of both rankings, chain by chain. The records of a query are added to
// them.
struct Counts {
  DbIn f{DB_RANKS};
  const uint32_t* base = f.take<uint32_t>(f.n[0] + 1);
  const float* sum = f.take<float>(f.n[0]);
  const uint16_t* H = f.take<uint16_t>(2 * NB * f.n[1]);
};

// Writes DB_RANKS: counts (chains, base[nc], reg, units, records), then base (nc + 1 entries), sum (one per chain) and the
// counts H.
void keep_counts(int nc, const uint32_t* base, int reg, const float* sum, std::vector<uint16_t>& H) {
  const std::array<int64_t, 5> h = {nc, base[nc], reg, G.n, (int64_t)G.pl.n};
  db_later([h, b = std::vector(base, base + nc + 1), s = std::vector(sum, sum + nc), H = std::move(H)] {
    DbOut o(DB_RANKS);
    o.put(h.data(), sizeof h);
    o.put(b);
    o.put(s);
    o.put(H);
  });
}

// Indices of the features of a record that select_records() uses; XN holds their names.
enum { X_E, X_S, X_S2, X_HITS, X_SPAN, X_CA, X_CB, X_LA, X_LB, X_R, X_H, X_MR, X_MH, X_CU, X_HOLE, X_ONE, NX };

const char* const XN[NX] = {"e",  "s", "s2", "hits", "span", "ca", "cb",   "la",
                            "lb", "r", "h",  "mr",   "mh",   "cu", "hole", "one"};
}

// By unit (by rank), the records of pairs that may be written and are neither aligned nor left to the walk (transitive
// alignment through third chains). The constructor counts all records, add() changes both units of a pair by k, the
// destructor reports the rest by chain as "candidates" in the status file.
struct Unseen {
  const PreList& R;
  std::vector<uint8_t> side;  // bit 0: first folder, 1: second, 2: its lines are written
  std::vector<uint32_t> n;  // records counted, by unit

  Unseen(const PreList& R) : R(R), side(G.n), n(G.n) {
    for (int r = 0; r < G.n; r++) {
      const Chain& c = G.ch[G.bylen[r]];
      // One folder sets both folder bits; bit 2 is set for queries, or for every unit if G.only is off.
      side[r] = (G.dir2 ? 1 + (c.parent >= G.n0) : 3) | (!G.only || c.query) << 2;
    }
    for (size_t i = 0; i < R.n; i++) add(R.a[i], R.b[i], 1);
  }

  void add(uint32_t a, uint32_t b, uint32_t k) {
    // A pair counts only if it spans both folders (where there are two) and at least one unit has bit 2.
    k *= (side[a] | side[b]) == 7;
    n[a] += k;
    n[b] += k;
  }

  ~Unseen() {
    Left left{"candidates"};
    for (int r = 0; r < G.n; r++)
      if (n[r] && side[r] & 4) left.one(R.of[r].kin, n[r]);
  }
};

// Turns the records of the seed search (G.pl) into the candidates for alignment: fills G.cand, and v with pointers to
// them, best first; at most PL.aln are made. Steps: keep a few times the list, extend those without gaps, rank each
// record in its chains and regions, compute log odds of relatedness, rank again on the odds, then sort by key =
// expected worth less cost of alignment.
void select_records(std::vector<Cand*>& v) {
  PreList& R = G.pl;
  const int n = G.n, nc = G.nchain;
  int64_t max_cand = PL.aln;
  if (!R.n && !db_building()) return;
  Unseen unseen(R);  // counts records neither aligned nor left to the walk
  if (max_cand < 1 && R.n)
    return work_left(1, "*"),
           limit_note("memory", "none of % pairs with seeds was aligned: the memory holds no candidate", R.n);
  // sel.bin is a text of name=value defaults; it carries the weights sw.* read below.
  if (const Blob b = model_file("sel.bin"); model_fits(b.p, "sel.bin"), b.p)
    P_defaults(std::string((const char*)b.p, b.n).c_str());
  F W[NX];  // weight of each feature column X_*, in all lanes
  for (int i = 0; i < NX; i++) W[i] = all((float)P((std::string("sw.") + XN[i]).c_str(), 0));
  const float ew = P("ext.w", 1.5);  // weight of the extension score beside the seed score
  const size_t want = P("ext.over", 3) * max_cand;  // records to extend: ext.over for each candidate
  float* sum = take<float>(nc);  // by chain: number of its records
  memset(sum, 0, 4 * nc);
  // Records are dropped before the extension only if there are clearly more than wanted, and never for a query of a
  // database.
  const bool cut_down = want + LOT < R.n && !G.known;
  size_t m = cut_down ? narrow(R, want, sum) : R.n;
  // One vector behind the end of each record array is filled, so that whole vectors can be read: score 1 with one hit,
  // zeros elsewhere.
  for (uint32_t* p : {R.s, R.a, R.b, R.first, R.last}) put(p + m, all(p == R.s ? 0x10001 : 0));
  // By record. ia, ib: index into H (region row * NB + class) for units R.a and R.b; len: length of R.a << 16 | of R.b;
  // was: s before the extension; rk: sums of first log ranks; part: the key without the second ranks; K: bin of the
  // key.
  uint32_t *ia = take<uint32_t>(m), *ib = take<uint32_t>(m), *len = take<uint32_t>(m), *was = take<uint32_t>(m),
           *rk = take<uint32_t>(m);
  float* part = take<float>(m);
  uint16_t* K = take<uint16_t>(m);
  memcpy(was, R.s, 4 * m + 64);
  // Adds ew times the extension score to the low 16 bits of s, saturating at 0xffff; the hit count in the upper half
  // stays (ternary logic 0xca selects by the mask). ia serves as scratch for the extension scores.
  {
    extend_records(m, ia);
    for (size_t i = 0; i < m; i += 16) {
      const V s = row(R.s + i),
              x = add(low(s, 16),
                      _mm512_cvtps_epi32(_mm512_mul_ps(real(_mm512_maskz_loadu_epi32(first(m - i), ia + i)), all(ew))));
      put(R.s + i, _mm512_ternarylogic_epi32(all(0xffff), _mm512_min_epi32(all(0xffff), x), s, 0xca));
    }
  }
  int reg = 6;  // log2 of the length of a region: 64 residues
  // base: chain c owns the regions base[c] .. base[c + 1]. word, by unit: its first region << LB | its length, capped
  // at 2^LB - 1. hole, by unit: its likely insert as end | length << 16, 0 if none.
  uint32_t *base = take<uint32_t>(nc + 1), *word = take<uint32_t>(n), *hole = take<uint32_t>(n);
  const Counts* db = G.known ? new Counts : nullptr;  // query of a database: the counts that it keeps
  if (db) reg = db->f.n[2];
  // Regions double in length until their numbers fit the 32 - LB bits that word[] has for them.
  while (reg < LB && (G.residues >> reg) + nc >> (32 - LB))
    reg++,
        limit_note("room", "the regions in which seeds are ranked were doubled % times: more than their numbers hold");
  // Index of the last region of a chain of L residues (L capped at 2^LB - 1); up to two regions count as one.
  auto last = [&](int L) {
    L = std::min(L, (1 << LB) - 1);
    return L > 2 << reg ? (L - 1) >> reg : 0;
  };
  // Regions of each chain, from the length of the whole chain, then their running sum.
  for (int r = 0; r < n; r++) base[R.of[r].kin + 1] = last(R.of[r].all) + 1;
  base[0] = 0;
  for (int c = 0; c < nc; c++) base[c + 1] += base[c];
  for (int r = 0; r < n; r++) {
    const Facts& c = R.of[r];
    hole[r] = c.hole;
    word[r] =
        std::min<uint32_t>(base[c.kin] + (c.off >> reg), base[c.kin + 1] - 1) << LB | std::min(c.len, (1 << LB) - 1);
  }
  // Rows of H: one a region, plus the regions of one capped length as spare rows if some chains were cut into pieces.
  const size_t rows = base[nc] + (G.nall > n ? 1 << (LB - reg) : 0);
  uint16_t* H = take<uint16_t>((rows + 1) * NB);  // NB counts of 16 bits a region; rank() makes them log ranks
  // Class of a score: sel.per classes for each doubling of 1 + score / sel.width (score in nats).
  const Law law{all((float)P("sel.per", 5)), all(R.unit / (float)P("sel.width", 3))};
  // For each record, the place in H on both units: the region midway between its first and last hit, and the class of
  // its score.
  for (size_t i = 0; i < m; i += 16) {
    const V wa = pick(row(R.a + i), word), wb = pick(row(R.b + i), word), f = row(R.first + i), l = row(R.last + i),
            la = low(wa, LB), lb = low(wb, LB), cls = law(row(R.s + i));
    // (first region of the unit + region of position mid, at most the unit's last region) << 5 | class; 5 bits hold NB.
    auto at = [&](V w, V L, V mid) {
      const __m128i s = _mm_cvtsi32_si128(reg);
      const V top = _mm512_maskz_srl_epi32(_mm512_cmpgt_epi32_mask(L, all(2 << reg)), _mm512_sub_epi32(L, all(1)), s);
      return _mm512_or_si512(
          _mm512_slli_epi32(add(_mm512_srli_epi32(w, LB), _mm512_min_epi32(top, _mm512_srl_epi32(mid, s))), 5), cls);
    };
    put(ia + i, at(wa, la, _mm512_srli_epi32(add(high(f), high(l)), 1)));
    put(ib + i, at(wb, lb, _mm512_srli_epi32(add(low(f, 16), low(l, 16)), 1)));
    put(len + i, _mm512_or_si512(_mm512_slli_epi32(la, 16), lb));
  }
  std::vector<uint16_t> kept(db_building() ? 2 * NB * base[nc] : 0);  // raw counts of both rankings, for keep_counts()
  // Counts the records by region and class, then replaces each count in H by log ranks in steps of 1/8 log2: low byte =
  // rank in the whole chain, high byte = rank in the region and its two neighbours. again: the second ranking, on
  // classes of the odds. For the chains of a database (from G.n0 on) its kept counts are added first.
  auto rank = [&](bool again) {
    memset(H, 0, 2 * NB * (rows + 1));
    tally(H, ia, ib, m);
    for (int c = 0; c < nc; c++) {
      const int k = base[c + 1] - base[c];
      V* h = (V*)(H + (size_t)base[c] * NB);
      if (!kept.empty()) memcpy(&kept[NB * (2 * base[c] + again * k)], h, 2 * NB * k);
      if (db && c >= G.n0)
        for (int g = 0; g < k; g++)
          h[g] = _mm512_adds_epu16(h[g], row(db->H + NB * (2ull * db->base[DB_OF[c]] + again * k + g)));
      // x: saturating sum over all regions of the chain; p: the counts of the previous region.
      V x = h[0], p = _mm512_setzero_si512();
      for (int g = 1; g < k; g++) x = _mm512_adds_epu16(x, h[g]);
      const int all = ranks(x);
      if (!cut_down && !again) sum[c] = all;  // else narrow() has filled it
      for (int g = 0; g < k; g++) {
        V s = x;
        if (k > 1) {
          s = _mm512_adds_epu16(p, h[g]);
          p = h[g];
          if (g + 1 < k) s = _mm512_adds_epu16(s, h[g + 1]);
          ranks(s);
        }
        h[g] = _mm512_or_si512(x, _mm512_slli_epi16(s, 8));
      }
    }
  };
  rank(false);
  // A record steps over a likely insert if its diagonal moves by more than the share sel.hs of the insert's length and
  // its hits reach more than sel.hby residues beyond the insert on both sides.
  const float hs = P("sel.hs", .5);
  const int hby = P("sel.hby", 8);
  const int edge = (int)P("sel.edge", 8);  // residues that a seed stands for before and after it
  const float knee = P("sel.knee", 30);  // nats from which a pair is sure; caps column X_S2
  for (int c = G.n0; db && c < nc; c++) sum[c] = db->sum[DB_OF[c]];
  // log2 of 1 + the mean number of records a chain
  const float mean = dm::log2f(1 + (db ? 2.f * db->f.n[4] / db->f.n[0] : 2.f * R.n / nc));
  float* cu = take<float>(n);  // by unit: log2(1 + records of its chain) - mean
  for (int r = 0; r < n; r++) cu[r] = dm::log2f(1 + sum[R.of[r].kin]) - mean;
  // Cost of an alignment: c1 = a row of the band against the fixed cost of a pair, c2 = rows beyond the hit, c3 = more
  // for each diagonal of shift between the hits beyond the c4 of one strip; gam = weight of ln(cost) in the key.
  const float c1 = P("sel.row", .025), c2 = P("sel.rows", 48), c3 = P("sel.shift", .01), c4 = P("sel.strip", 29),
              gam = P("sel.gamma", .7) * LN2;
  // Weights of the key: wp for ln(1 / (1 + exp(-odds - mid))), wh for the new ranks in both regions, wm for the lesser
  // new rank in the chains, kc and kh for the columns X_CA and X_HOLE once more.
  const float mid = P("sel.mid", 1.6), wp = P("sel.p", .7), wh = P("sel.h", .3), wm = P("sel.m", .8),
              kc = P("sel.ca", .4), kh = P("sel.hole", .7);
  // Pairs with odds over k0 gain ks times their cover (X_CA) beyond the share c0.
  const float ks = P("sel.cover", .8), c0 = P("sel.cover0", .7), k0 = P("sel.likely", 1);
  // Classes of the second ranking: per classes a unit of the odds, starting at odds of -sel.from2.
  const float per = P("sel.per2", 2), off = per * P("sel.from2", 8);
  // For each record: the feature columns, the log odds, the part of the key that needs no second rank, and the class of
  // the odds for the second ranking. sp: last hit - first hit in each 16-bit half; e: that span plus both edges.
  for (size_t i = 0; i < m; i += 16) {
    const V a = row(R.a + i), b = row(R.b + i), s = row(R.s + i), w = row(len + i), fi = row(R.first + i),
            li = row(R.last + i), sp = _mm512_sub_epi16(li, fi), e = _mm512_add_epi16(sp, _mm512_set1_epi16(2 * edge));
    // Lanes in which a record with first hit f, last hit l on unit c and diagonal shift d steps over the unit's insert.
    auto over = [&](V c, V f, V l, V d) {
      const V h = pick(c, hole), end = low(h, 16), len = high(h);
      return _mm512_mask_cmpgt_epi32_mask(
          _mm512_mask_cmpgt_epi32_mask(
              _mm512_mask_cmpgt_epi32_mask(_mm512_test_epi32_mask(h, h), l, add(end, all(hby))),
              _mm512_sub_epi32(end, len), add(f, all(hby))),
          d, _mm512_cvtps_epi32(_mm512_mul_ps(real(len), all(hs))));
    };
    const V shift = _mm512_sub_epi32(high(sp), low(sp, 16));  // advance in R.a less advance in R.b between the hits
    const __mmask16 oh =
        over(a, high(fi), high(li), shift) | over(b, low(fi, 16), low(li, 16), _mm512_sub_epi32(all(0), shift));
    const V ha = pick2(row(ia + i), H), hb = pick2(row(ib + i), H);
    // From here la, sa (length, span with edges) belong to the shorter unit, R.b in the low halves; lb, sb to R.a.
    const F la = real(low(w, 16)), lb = real(high(w)), sa = _mm512_min_ps(la, real(low(e, 16))),
            sb = _mm512_min_ps(lb, real(high(e))), span = _mm512_max_ps(sa, sb), un = all(UN);
    // r: sum of the two log ranks in the chains; g: sum of those in the regions (7 bits of the high byte of H).
    const V ra = low(ha, 8), rb = low(hb, 8), r = add(ra, rb), ga = low(_mm512_srli_epi32(ha, 8), 7),
            gb = low(_mm512_srli_epi32(hb, 8), 7), g = add(ga, gb);
    const F sc = _mm512_mul_ps(real(low(s, 16)), all(R.unit));
    // The columns in the order of the enum X_*; lg is the approximate log2.
    const F f[NX] = {lg(_mm512_mul_ps(real(low(row(was + i), 16)), all(R.unit))),
                     lg(sc),
                     lg(_mm512_min_ps(sc, all(knee))),
                     lg(real(high(s))),
                     lg(span),
                     _mm512_div_ps(sa, la),
                     _mm512_div_ps(sb, lb),
                     lg(la),
                     lg(lb),
                     _mm512_mul_ps(un, real(r)),
                     _mm512_mul_ps(un, real(g)),
                     _mm512_mul_ps(un, real(_mm512_min_epi32(ra, rb))),
                     _mm512_mul_ps(un, real(_mm512_min_epi32(ga, gb))),
                     _mm512_add_ps(_mm512_i32gather_ps(a, cu, 4), _mm512_i32gather_ps(b, cu, 4)),
                     _mm512_maskz_mov_ps(oh, all(1.f)),
                     all(1.f)};
    // Log odds that the pair is related: a linear model on the columns.
    F key = W[X_ONE];
    for (int x = 0; x < X_ONE; x++) key = _mm512_fmadd_ps(f[x], W[x], key);
    // wide: cost of a row, which rises with the shift beyond c4; cost = log2(1 + wide * rows of the band).
    const F wide = _mm512_fmadd_ps(_mm512_max_ps(all(0.f), _mm512_sub_ps(real(_mm512_abs_epi32(shift)), all(c4))),
                                   all(c1 * c3), all(c1));
    const F cost = lg(_mm512_fmadd_ps(wide, _mm512_min_ps(la, _mm512_add_ps(sa, all(c2))), all(1.f)));
    // y = log2(1 + 2^x) with x = -(odds + mid) / ln 2. 2^x = (1 + fraction of x) * 2^floor(x), the inverse of lg.
    const F x = _mm512_mul_ps(_mm512_add_ps(key, all(mid)), all(-1 / LN2)),
            y = lg(_mm512_add_ps(all(1.f), _mm512_scalef_ps(_mm512_add_ps(all(1.f), _mm512_reduce_ps(x, 1)), x)));
    const F z = _mm512_fmadd_ps(f[X_CA], all(kc),
                                _mm512_fmadd_ps(f[X_HOLE], all(kh),
                                                _mm512_maskz_fmsub_ps(_mm512_cmp_ps_mask(key, all(k0), _CMP_GT_OQ),
                                                                      f[X_CA], all(ks), all(ks * c0))));
    _mm512_storeu_ps(part + i, _mm512_fnmadd_ps(all(gam), cost, _mm512_fnmadd_ps(y, all(wp * LN2), z)));
    put(rk + i, _mm512_or_si512(r, _mm512_slli_epi32(g, 16)));  // first ranks, for Cand::prez
    // The class of the odds takes the place of the score class in the low 5 bits of ia and ib.
    const V cls = _mm512_max_epi32(
        all(0), _mm512_min_epi32(all(NB - 1), _mm512_cvttps_epi32(_mm512_fmadd_ps(key, all(per), all(off)))));
    for (uint32_t* p : {ia, ib}) put(p + i, _mm512_ternarylogic_epi32(all(NB - 1), cls, row(p + i), 0xca));
  }
  rank(true);
  if (db_building()) keep_counts(nc, base, reg, sum, kept);
  // Final key = part less the weighted second ranks, put into NK bins of 1/KU: bin 0 is the best, a key of -K0 or less
  // falls into the last.
  for (size_t i = 0; i < m; i += 16) {
    const V ha = pick2(row(ia + i), H), hb = pick2(row(ib + i), H),
            g = add(low(_mm512_srli_epi32(ha, 8), 7), low(_mm512_srli_epi32(hb, 8), 7));
    const F key = _mm512_fnmadd_ps(
        all(wh * UN), real(g),
        _mm512_fnmadd_ps(all(wm * UN), real(_mm512_min_epi32(low(ha, 8), low(hb, 8))), _mm512_loadu_ps(part + i)));
    const V bin = _mm512_cvttps_epi32(_mm512_fnmadd_ps(key, all((float)KU), all(NK - 1.f - K0 * KU)));
    _mm256_storeu_si256((__m256i*)(K + i),
                        _mm512_cvtepi32_epi16(_mm512_min_epi32(_mm512_max_epi32(bin, all(0)), all(NK - 1))));
  }
  // Query of a database with many firm pairs: if db.sures times the records of db.sure nats or more (seeds and
  // extension) exceeds the planned list, these records go to bin 0 and the list grows to that number.
  if (db && PL.aln < (int64_t)m) {
    const uint32_t firm = P("db.sure", 40) / R.unit;
    const double was = PL.aln, may = P("db.sures", 1.25) *
                                     std::count_if(R.s, R.s + m, [&](uint32_t s) { return (s & 0xffff) >= firm; });
    if (may > was) {
      for (size_t i = 0; i < m; i++)
        if ((R.s[i] & 0xffff) >= firm) K[i] = 0;
      PL.aln = may;
      max_cand = PL.aln;
      PL.res *= may / was;
      PL.own *= may / was;  // limits on work stay the same for each candidate
    }
  }
  uint32_t cnt[NK + 1] = {};  // cnt[k + 1]: records in bin k; later running sums
  int cut = 0;
  for (size_t i = 0; i < m; i++) cnt[K[i] + 1]++;
  // Near copies tie in one class, so that no pair of a large family may rank high. A unit without a record in the first
  // half of the list gets one sure record (sel.sure nats of seeds and extension) moved there.
  {
    int half = 0;
    uint8_t* seen = take<uint8_t>(n);
    memset(seen, 0, n);
    const V sure = all(int(P("sel.sure", 80) / R.unit));
    const int64_t bound = max_cand;
    // half: the leading bins that hold about half of the list, at least one.
    for (uint32_t c = 0; half < NK && 2 * c <= bound && c + cnt[half + 1] <= bound;) c += cnt[++half];
    half += !half;
    // First pass: marks the units of the records in those bins. Second pass: a sure record behind them whose units are
    // not both marked moves to bin half - 1, and marks them.
    for (int late = 0; late < 2; late++)
      for (size_t i = 0; i < m; i += 16) {
        const __mmask16 k = _mm512_mask_cmplt_epu32_mask(
            first(m - i), _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(K + i))), all(half));
        for (uint32_t u =
                 mask_bits(late ? _mm512_mask_cmpge_epu32_mask(first(m - i) & ~k, low(row(R.s + i), 16), sure) : k);
             u; u &= u - 1) {
          const size_t j = i + __builtin_ctz(u);
          uint8_t &a = seen[R.a[j]], &b = seen[R.b[j]];
          if (late && !(a & b)) cnt[K[j] + 1]--, cnt[half]++, K[j] = half - 1;
          a = b = 1;
        }
      }
  }
  // Running sums: cnt[k] = records in bins below k. Bins below cut are taken, the last of them as far as there is room.
  while (cut < NK && cnt[cut] < max_cand) cnt[cut + 1] += cnt[cut], cut++;
  size_t most = std::min<int64_t>(max_cand, cnt[cut]);  // candidates that will be made
  // Triangles, not with a database: a pair is left to the walk (lean_walk.h) if two sure pairs ahead of it join its
  // units through a third unit, over the pair's own stretches.
  if (!G.db) {
    const uint32_t sure = P("tri.sure", 90) / R.unit;  // score, in steps of R.unit, from which a pair is sure
    const int crowd = P("tri.crowd", 10);  // sure pairs that both units must have
    const float hold = P("tri.hold", .7);  // share of the pair's stretches that must be covered

    enum { VIA = 8 };  // third units that a unit remembers

    // Sure partners of a unit: to = the partner, own = the stretch on this unit, on = the stretch on the partner (each
    // from | to << 16).
    struct Via {
      uint32_t to[VIA], own[VIA], on[VIA];
    }* via = take<Via>(n);

    // sure: sure pairs of the unit, counted up to crowd; via: entries of its Via in use.
    struct Has {
      uint8_t sure, via;
    }* has = take<Has>(n);

    memset(has, 0, sizeof(Has) * n);
    // ord (in the memory of ib): the records of the bins below cut, best first; at: the next place of each bin.
    uint32_t *ord = ib, at[NK + 1];
    memcpy(at, cnt, sizeof at);
    const size_t firm = most;
    // Counting sort by bin; sure pairs are counted among the first `firm` places alone.
    for (size_t i = 0; i < m; i += 32)
      for (uint32_t u = _cvtmask32_u32(_mm512_cmplt_epu16_mask(row(K + i), _mm512_set1_epi16(cut))) &
                        (m - i < 32 ? (1u << (m - i)) - 1 : ~0u);
           u; u &= u - 1) {
        const size_t j = i + __builtin_ctz(u), p = at[K[j]]++;
        ord[p] = j;
        if (p < firm && (uint16_t)R.s[j] >= sure)
          for (uint32_t x : {R.a[j], R.b[j]}) has[x].sure += has[x].sure < crowd;
      }
    // True if units x and y share a sure partner on which their two stretches overlap, and the overlap, carried back to
    // x and y, covers the share `hold` of the stretches sx and sy (all widened by edge on both sides).
    auto joined = [&](uint32_t x, uint32_t y, uint32_t sx, uint32_t sy) {
      const Via &p = via[x], &q = via[y];
      const V to = row(p.to);  // reads past to[]; the mask keeps the entries in use
      for (int k = has[y].via; k--;)
        for (uint32_t u = mask_bits(_mm512_mask_cmpeq_epi32_mask(first(has[x].via), to, all((int)q.to[k]))); u;
             u &= u - 1) {
          const int j = __builtin_ctz(u), lo = std::max(p.on[j] & 0xffff, q.on[k] & 0xffff),
                    hi = std::min(p.on[j] >> 16, q.on[k] >> 16);
          auto holds = [&](uint32_t own, uint32_t on, uint32_t s) {
            const int a = s & 0xffff, b = s >> 16;
            return std::min<int>(b, (own >> 16) - (on >> 16) + hi) -
                       std::max<int>(a, (own & 0xffff) - (on & 0xffff) + lo) + 2 * edge >=
                   hold * (b - a + 2 * edge);
          };
          if (hi + 2 * edge > lo && holds(p.own[j], p.on[j], sx) && holds(q.own[k], q.on[k], sy)) return true;
        }
      return false;
    };
    // Notes y as a sure partner of x, while x has a free entry.
    auto join = [&](uint32_t x, uint32_t y, uint32_t sx, uint32_t sy) {
      if (const int k = has[x].via; k < VIA) via[x].to[k] = y, via[x].own[k] = sx, via[x].on[k] = sy, has[x].via++;
    };
    memset(at, 0, sizeof at);  // from here: the records that each bin loses
    size_t few = 0;
    // Only records whose two units both have `crowd` sure pairs stay in ord (the low byte of Has is its count).
    for (size_t j = 0; j < most; j += 16) {
      const V i = _mm512_maskz_loadu_epi32(first(most - j), ord + j);
      const __mmask16 k = _mm512_mask_cmpge_epi32_mask(
          first(most - j), _mm512_min_epi32(low(pick2(pick(i, R.a), has), 8), low(pick2(pick(i, R.b), has), 8)),
          all(crowd));
      put(ord + few, _mm512_maskz_compress_epi32(k, i));
      few += __builtin_popcount(mask_bits(k));
    }
    put(ord + few, all(0));  // valid indices for the reads ahead below
    // Best first: a record that is joined gets bin 0xffff, past all, and is left to the walk; any other sure one
    // becomes a link of both its units.
    for (size_t j = 0; j < few; j++) {
      const uint32_t i = ord[j], x = R.a[i], y = R.b[i];
      for (uint32_t* p : {R.s, R.first, R.last}) line_ahead(p + ord[j + 12]);
      for (uint32_t* p : {R.a, R.b}) line_ahead(via + p[ord[j + 6]]), line_ahead(via[p[ord[j + 6]]].on + VIA - 1);
      // sx, sy: the stretch from first to last hit on x and on y, as from | to << 16.
      const uint32_t f = R.first[i], l = R.last[i], sx = f >> 16 | (l & ~0xffff), sy = (f & 0xffff) | l << 16;
      if (joined(x, y, sx, sy)) at[K[i] + 1]++, K[i] = 0xffff, unseen.add(x, y, -1);
      else if ((uint16_t)R.s[i] >= sure) join(x, y, sx, sy), join(y, x, sy, sx);
    }
    // The running sums lose what the bins before them have lost.
    for (int k = 1; k <= cut; k++) cnt[k] -= at[k] += at[k - 1];
    most -= at[cut];
  }
  if (cut_down)
    limit_note("candidates", "% of % pairs with seeds were not extended (ext.over times the list)", R.n - m, R.n);
  if (PL.aln < (int64_t)m)
    limit_note("candidates",
               "% of % extended pairs were not aligned (k.aln, for a database db.aln: so many candidates a chain)",
               m - PL.aln, m);
  G.cand.resize(most);
  v.resize(most);
  Cand* to = G.cand.data();  // G.cand follows the order of the records, v the key
  // grow: seed.law steps of Cand::pre for each unit of ln(score); s0 scales a score to multiples of seed.low nats; top:
  // twice ln of the number of units; areg: weight of the rank in the region within Cand::prez.
  const float grow = P("seed.law", 56) * LN2, s0 = R.unit / P("seed.low", 7),
              top = 2 * dm::logf(db ? db->f.n[3] + G.n0 : n), areg = P("sel.areg", 0.6);
  // Makes the candidates: sixteen records are prepared at a time, those of bins below cut are written.
  for (size_t i = 0; i < m; i += 16) {
    const V f = row(R.first + i), l = row(R.last + i), w = row(len + i), r = row(rk + i), by = _mm512_set1_epi16(edge);
    const F x = _mm512_mul_ps(real(low(row(R.s + i), 16)), all(s0)),
            t = _mm512_sub_ps(_mm512_getmant_ps(x, _MM_MANT_NORM_1_2, _MM_MANT_SIGN_zero), all(1.f));
    // y = log2(x): the exponent plus log2(1 + t), approximated by t + 0.34383 t (1 - t) for the mantissa 1 + t.
    const F y = _mm512_add_ps(_mm512_getexp_ps(x), _mm512_fmadd_ps(_mm512_fnmadd_ps(t, t, t), all(0.34383f), t));
    alignas(64) int d[2][16];
    alignas(64) uint32_t s[16], e[16];
    alignas(64) float pre[16], z[16];
    // Diagonals of the first and last hit: place in R.a less place in R.b, which is b - a of the candidate.
    put(d[0], _mm512_sub_epi32(high(f), low(f, 16)));
    put(d[1], _mm512_sub_epi32(high(l), low(l, 16)));
    // Start and end of the hit in both halves: widened by edge, the end held to length - 1. A length at the cap of LB
    // bits is not known exactly: there the limit is 0xfffe, and the aligner bounds the end.
    put(s, _mm512_subs_epu16(f, by));
    put(e, _mm512_min_epu16(_mm512_adds_epu16(l, by),
                            _mm512_mask_sub_epi16(_mm512_set1_epi16(-2),
                                                  _mm512_cmplt_epu16_mask(w, _mm512_set1_epi16((1 << LB) - 1)), w,
                                                  _mm512_set1_epi16(1))));
    // pre: 1 + grow * log2(score / seed.low), held to 1 .. 254 so that it fits a byte.
    _mm512_store_ps(pre, _mm512_max_ps(all(1.f), _mm512_min_ps(all(254.f), _mm512_fmadd_ps(y, all(grow), all(1.f)))));
    // z = top less the weighted mean of the first rank sums in chains and regions, converted to natural logarithms.
    _mm512_store_ps(
        z, _mm512_fnmadd_ps(_mm512_fmadd_ps(real(low(r, 16)), all(1 - areg), _mm512_mul_ps(real(high(r)), all(areg))),
                            all(UN), all(top)));
    for (uint32_t u = mask_bits(_mm256_mask_cmplt_epu16_mask(first(m - i), _mm256_loadu_si256((const __m256i*)(K + i)),
                                                             _mm256_set1_epi16(cut)));
         u; u &= u - 1) {
      const int k = __builtin_ctz(u);
      const size_t at = cnt[K[i + k]]++;  // place in v: next of its bin
      if (at >= most) continue;
      unseen.add(R.a[i + k], R.b[i + k], -1);
      Cand& c = *(v[at] = new (to++) Cand);
      // The candidate's A is the shorter unit, R.b, whose places lie in the low halves.
      c.a = G.bylen[R.b[i + k]];
      c.b = G.bylen[R.a[i + k]];
      c.pre = pre[k];
      c.prez = z[k];
      c.pre_sa = s[k];
      c.pre_sb = s[k] >> 16;
      c.pre_ea = e[k];
      c.pre_eb = e[k] >> 16;
      c.pre_d[0] = d[0][k];
      c.pre_d[1] = d[1][k];
    }
  }
  G.cand.resize(to - G.cand.data());
}

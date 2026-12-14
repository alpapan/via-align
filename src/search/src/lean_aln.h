// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_aln.h: part of lean.cpp; aligns the candidates of the seed search and turns each hit into a row (Ln) with a
// first score.
// Alignments arrive in the numbering of search units (masked chains or pieces of long chains) and are stored in the
// rows in the 0-based residue numbering of the chain files, with the shorter chain as a.
// A pair of chains can have several rows, because a long chain is searched in pieces or because the walk laid another
// row. The second half of the file groups such rows (twins) and joins those that are compatible into one line per pair.

#pragma once
#include "lean.h"
#include "chain.h"

namespace {
// A search unit as the aligner sees it, with what is needed to map its positions back to the file numbering. File
// position of unit residue i = i + from + the offset of the segment that holds i.
struct alignas(32) Unit {
  const uint16_t* seg;  // kept stretches: (first residue, offset) pairs, then 0xffff
  int32_t chain;  // number of the chain as loaded (Chain::parent)
  uint32_t L;  // length of that chain in its file
  uint16_t from, segs;  // from: file residue of residue 0; segs: number of stretches
  bool many;  // the chain has more than one unit
};

Unit* UN;  // one entry per G.ch[0 .. G.nall)

// Fills UN from Chain::orig: every place where orig does not rise by one starts a new stretch.
void units_init() {
  UN = tl_new<Unit>(G.nall, sizeof(Unit));
  static const uint16_t one[4] = {0, 0, 0xffff, 0};  // default: one stretch with offset 0
  std::vector<uint16_t> t;
  for (int u = 0; u < G.nall; u++) {
    const Chain &c = G.ch[u], &x = G.ch[std::min(u + 16, G.nall - 1)];
    const uint16_t* o = c.orig;
    line_ahead(x.orig);
    line_ahead(x.orig + x.L - 1);
    UN[u] = {one, c.parent, (uint32_t)C[c.parent].L, o && c.L ? o[0] : (uint16_t)0, 1, C[c.parent].nu > 1};
    // Uncut or empty chains, chains that were cut into pieces and units whose residues are contiguous in the file keep
    // the default stretch.
    if (!o || !c.L || c.npc || o[c.L - 1] - o[0] == c.L - 1) continue;
    t.assign({0, 0});
    // 32 positions at a time: each set mask bit marks a residue j with orig[j] - orig[j-1] != 1.
    for (int i = 1; i < c.L; i += 32)
      for (uint32_t m = _mm512_mask_cmpneq_epi16_mask(_bzhi_u32(~0u, std::min(c.L - i, 32)),
                                                      _mm512_sub_epi16(vi(o + i), vi(o + i - 1)), _mm512_set1_epi16(1));
           m; m &= m - 1) {
        const int j = i + __builtin_ctz(m);
        t.push_back(j);
        t.push_back(o[j] - j - o[0]);
      }
    UN[u].segs = t.size() / 2;
    t.push_back(0xffff);
    UN[u].seg = (uint16_t*)memcpy(tl_new<uint16_t>(t.size()), t.data(), 2 * t.size());
  }
}

// Writes alignment al (unit numbering, A first) to o in file numbering, with a and b exchanged if swap is set, and
// makes it both the working and the written line of row l; also sets the four ends of the line from l.a0 on. o needs
// room for al.nb + A.segs + B.segs blocks. Returns a vector whose 32-bit lanes sum to the number of pairs.
inline VI to_file(const Unit& A, const Unit& B, bool swap, const Aln& al, Blk* o, Ln& l) {
  int no = al.nb;
  const Blk* b = al.blk;
  // Where a chain has several stretches, blocks are split at the stretch borders and get the stretch offsets.
  if (A.segs + B.segs > 2) {
    const uint16_t *p = A.seg, *q = B.seg;
    no = 0;
    for (int k = 0; k < al.nb; k++)
      for (int i = b[k].a, j = b[k].b, n = b[k].n, e; n; i += e, j += e, n -= e) {
        while (p[2] <= i) p += 2;
        while (q[2] <= j) q += 2;
        e = std::min({n, p[2] - i, q[2] - j});
        o[no++] = {(uint16_t)(i + p[1]), (uint16_t)(j + q[1]), (uint16_t)e};
      }
    b = o;
  }
  const Blk& z = b[no - 1];
  // Start of the first block and end (exclusive) of the last, in file numbering, as two 16-bit words.
  auto two = [&](uint32_t x, uint32_t y, uint32_t from) {
    return uint64_t((x + from & 0xffff) | (y + z.n + from) << 16);
  };
  // Four words: start and end on A, start and end on B; rotating by 32 bits exchanges the two chains.
  const uint64_t ends = __rolq(two(b->a, z.a, A.from) | two(b->b, z.b, B.from) << 32, 32 * swap);
  memcpy(&l.a0, &ends, 8);
  l.w = l.o = o;
  l.nw = l.no = no;
  // Ten blocks (30 words a, b, n) per vector. Mask 0x09249249 selects the a words, 0x12492492 the b words and
  // 0x24924924 the n words. add holds the unit starts; by is the identity permutation, or exchanges a and b if swap.
  const VI add = _mm512_mask_set1_epi16(_mm512_maskz_set1_epi16(0x09249249, A.from), 0x12492492, B.from),
           as = _mm512_set_epi16(31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
                                 9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
           by = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(as, 0x09249249, as, _mm512_set1_epi16(swap)), 0x12492492,
                                      as, _mm512_set1_epi16(swap));
  VI len = vi(0);
  for (int k = 0; k < no; k += 10) {
    const __mmask32 m = _bzhi_u32(~0u, 3 * std::min(no - k, 10));
    const VI x = _mm512_maskz_loadu_epi16(m, b + k);
    _mm512_mask_storeu_epi16(o + k, m, _mm512_permutexvar_epi16(by, _mm512_add_epi16(x, add)));
    dpwssd(len, x, _mm512_maskz_set1_epi16(0x24924924, 1));  // adds up the n words
  }
  return len;
}

// KEY[i] for direct row i (made by align_all): key_of its two chains if another row may have the same pair, else 0;
// HOLE where there is no row. Behind the direct rows follow the keys of the composed rows listed in AGAIN.
std::vector<uint64_t> KEY;
std::vector<int32_t> AGAIN;

enum : uint64_t { HOLE = ~0ull };

// The two chain numbers as one word, smaller number in the high half.
inline uint64_t key_of(int a, int b) { return (uint64_t)std::min(a, b) << 32 | std::max(a, b); }

// Records that rows `row` and `had` belong to the same pair of chains, so that twins() will group them. A direct row
// gets its KEY entry set; any other row is appended to AGAIN and KEY once (flag Ln::again).
inline void again(int32_t row, int32_t had) {
  const uint64_t k = key_of(LN[row].a, LN[row].b);
  for (int32_t i : {had, row})
    if (Ln& l = LN[i]; i + AGAIN.size() < KEY.size()) KEY[i] = k;
    else if (!l.again) l.again = 1, AGAIN.push_back(i), KEY.push_back(k);
}

// Removes the holes (candidates without a hit) among the rows from `from` on by moving the last rows into them, and
// lowers NL accordingly. LN, FN and KEY move together.
void close_up(int64_t from) {
  KEY.resize(NL);
  int64_t k = NL;
  for (int64_t i = from; i < k; i++)
    if (KEY[i] == HOLE) {
      while (--k > i && KEY[k] == HOLE) {}
      LN[i] = LN[k];
      FN[i] = FN[k];
      KEY[i] = KEY[k];
    }
  KEY.resize(NL = k);
}

// Aligns the candidates v in batches of 16 and appends one row per hit to LN: blocks in file numbering, the feature
// columns of the pair and its alignment, and the first score from model M_ALN. May be called again with more
// candidates.
void align_all(std::vector<Cand*>& v) {
  static bool once = (align_init(), units_init(), true);
  (void)once;
  const int64_t was_n = NL;
  rows_upto(NL + v.size());
  KEY.resize(NL + v.size(), HOLE);
  Cand** u = v.data();
  // The batch [lo, hi); `next` candidates behind it are the next batch of this thread.
  auto batch = [&](int64_t lo, int64_t hi, int next) {
    const int n = hi - lo;
    Ln* l = LN + was_n + lo;
    int m = 0;
    size_t most = 0;
    // Clear the rows of the batch and prefetch what the steps below will read.
    for (int k = 0; k < n; k++)
      line_ahead(UN + u[lo + k]->a), line_ahead(UN + u[lo + k]->b), put(l + k, vi(0)), line_ahead(&cols(l[k])),
          line_ahead((char*)t_at + 64 * k);
    align(&u[lo], n, next);
    for (int k = 0; k < n; k++) {
      const Cand& c = *u[lo + k];
      const Unit &A = UN[c.a], &B = UN[c.b];
      line_ahead(A.seg);
      line_ahead(B.seg);
      most += c.aln.nb + A.segs + B.segs;  // upper bound on the blocks after splitting
    }
    // One lane per row of the batch.
    alignas(64) int32_t a[16] = {}, b[16] = {}, nb[16] = {}, sa[16] = {}, sb[16] = {};
    alignas(64) float sw[16] = {}, pre[16] = {}, prez[16] = {}, s[16];
    Blk* o = room(most);
    VI part[16] = {}, pairs = vi(0);
    uint64_t pair[16];
    // Candidates with a hit fill the rows of the batch from its start; the unused rows at its end stay HOLE.
    for (int k = 0; k < n; k++) {
      const Cand& c = *u[lo + k];
      if (!c.nhit) continue;
      const Unit &A = UN[c.a], &B = UN[c.b];
      const Aln& al = c.aln;
      Ln& x = l[m];
      // Row order: the chain that is shorter in its file comes first as a (ties: the lower chain number).
      auto key = [](const Unit& u) { return (uint64_t)u.L << 32 | u.chain; };
      const bool swap = key(A) > key(B);
      const int by = (A.chain ^ B.chain) & -swap;  // XOR mask that exchanges the two numbers if swap
      x.a = a[m] = A.chain ^ by;
      x.b = b[m] = B.chain ^ by;
      pair[m] = key_of(A.chain, B.chain) & -uint64_t(A.many | B.many);  // 0 unless one of the chains has several units
      part[m] = to_file(A, B, swap, al, o, x);
      o += x.nw;
      const Blk &p = al.blk[0], &q = al.blk[al.nb - 1];
      nb[m] = al.nb;
      sa[m] = q.a + q.n - p.a;  // sa, sb: span of the alignment on each unit
      sb[m] = q.b + q.n - p.b;
      sw[m] = c.sw;
      pre[m] = (int)c.pre;
      prez[m++] = c.prez;
    }
    if (!m) return;
    took(o - l[0].w);
    Sheet f;
    f.clear();
    // Transpose the partial sums of to_file() so that lane k of pairs holds the number of pairs of row k.
    turn(part, [&](int, VI x) { pairs = add(pairs, x); });
    const VI A = vi(a), B = vi(b);
    // Features of 16 rows at once: pair count, seed scores, alignment score, spans, coverage of both chains, and blocks
    // per pair.
    const VF len = vf(pairs), w = vf(sw), p = pick(D.Lc, A), q = pick(D.Lc, B), z = vf(prez);
    pair_feats({A, B}, f);
    f.put(F_LN, vln(vf(1) + len));
    f.put(F_LPRE, vln(vf(1) + vf(pre)));
    f.put(F_PREZ, z);
    f.put(F_SW, w);
    f.put(F_LSW, vln(vf(1) + w));
    f.put(F_LSPMIN, vln(vf(lesser(vi(sa), vi(sb)))));
    f.put(F_LSPMAX, vln(vf(greater(vi(sa), vi(sb)))));
    f.put(F_COVS, len / lesser(p, q));
    f.put(F_COVL, len / greater(p, q));
    f.put(F_NBLK, vf(vi(nb)) / len);
    f.put(F_SWN, w / vln(vf(1) + len));
    f.put(F_SWL, w / lesser(pick(D.lnL, A), pick(D.lnL, B)));
    // The first score; it is also stored as feature F_S0.
    const VF y = f.eval(M_ALN);
    f.put(F_S0, y);
    _mm512_store_ps(s, y);
    f.give(m, [&](int k) -> Cols& { return cols(l[k]); });
    put(nb, pairs);  // nb now holds the pair counts
    for (int k = 0; k < m; k++) l[k].s = s[k], l[k].len = nb[k], KEY[was_n + lo + k] = pair[k];
  };
  parallel_pairs(u, v.size(), 16, 1024, align_column, [&](int64_t lo, int64_t hi, int) {
    for (; lo < hi; lo += 16) batch(lo, std::min(lo + 16, hi), std::clamp<int64_t>(hi - lo - 16, 0, 16));
  });
  NL += v.size();
  close_up(was_n);
}

// True if the score of the row reaches pc.join, the least score at which a row may be joined into the line of its pair.
inline bool sure(const Ln& l) {
  static const float tau = P("pc.join", -2);
  return l.s >= tau;
}

// Calls fn(rows, n) for every pair of chains that has at least two rows in KEY; rows holds row numbers, the best score
// first (ties: lower row number). These are direct rows of chains in pieces and rows noted by again().
template <class Fn> void twins(Fn fn) {
  const int64_t n = KEY.size(), nd = n - AGAIN.size();
  // Open-addressing hash table, at most half full: last[h] is the latest entry with the key of slot h, before[i] links
  // to the previous entry with the same key, and two collects the slots that have two entries or more.
  int bits = 4;
  while (1 << bits < 2 * n) bits++;
  std::vector<int32_t> last(1 << bits, -1), before(n), two, r;
  for (int64_t i = 0; i < n; i++)
    if (const uint64_t k = KEY[i]) {
      uint32_t h = k * 0xbddd422d07e9240bull >> (64 - bits);
      while (last[h] >= 0 && KEY[last[h]] != k) h = (h + 1) & ((1 << bits) - 1);
      if ((before[i] = last[h]) >= 0 && before[last[h]] < 0) two.push_back(h);
      last[h] = i;
    }
  // Lay the row numbers of each group side by side in r; two[] then holds the end of each group in r.
  for (int& h : two) {
    for (int i = last[h]; i >= 0; i = before[i]) r.push_back(i < nd ? i : AGAIN[i - nd]);
    h = r.size();
  }
  r.resize(r.size() + 32);  // padding, so that the prefetches below may run past the end
  int at = 0, on = 0, in = 0;  // at: start of the group; on, in: prefetch positions
  for (int h : two) {
    while (on < h + 24) line_ahead(LN + r[on++]);
    while (in < h + 12)
      if (const Ln& l = LN[r[in++]]; sure(l)) line_ahead(l.o), line_ahead(l.o + 10);
    auto better = [](int x, int y) { return LN[x].s != LN[y].s ? LN[x].s > LN[y].s : x < y; };
    if (h - at > 2) std::sort(&r[at], &r[h], better);
    else if (better(r[at + 1], r[at])) std::swap(r[at], r[at + 1]);
    fn(&r[at], h - at);
    at = h;
  }
}

enum { HITS = 16 };  // most rows that are joined into one line

// Groups of rows to be joined, written by part_twins() and read by join_twins(): the best row of a pair as its bitwise
// complement (negative), then the other rows of that pair.
std::vector<int32_t> TW;

// chain_hits() (chain.h) with the settings pc.share and un.near: joins the n alignments h, best first, into blocks in
// out. Returns the number of blocks; *used is the number of alignments that went in.
inline int chained(const Aln* h, int n, Blk* out, int* used) {
  static const float share = P("pc.share", .5);
  static const int near = P("un.near", 4);
  return chain_hits(h, n, share, near, out, used);
}

// Sets h to the written line of row l with chain a as the first chain; if l has it second, a copy with a and b
// exchanged.
inline void face(Aln& h, const Ln& l, int a) {
  h.blk = (Blk*)&l.o[0];
  h.nb = l.no;
  if (l.a == a) return;
  h.blk = room(l.no);
  took(l.no);
  for (int k = 0; k < l.no; k++) h.blk[k] = {l.o[k].b, l.o[k].a, l.o[k].n};
}

// True if the written lines of p and q, as they stand now, can be joined into one line. Uses a static buffer, so it
// must be called from one thread only.
inline bool joins(const Ln& p, const Ln& q) {
  static Buf b;
  Aln h[2];
  int used;
  face(h[0], p, p.a);
  face(h[1], q, p.a);
  chained(h, 2, b.get<Blk>(2 * (p.no + q.no + 2)), &used);
  return used > 1;
}

// Called before the first polish, and only if some chain was cut into pieces: a row that is not sure or cannot join the
// best row of its pair is marked SPARE; it can only serve the walk.
void spare_twins() {
  if (G.n < G.nall)
    twins([](const int32_t* r, int n) {
      for (int i = 1; i < n; i++)
        if (Ln& l = LN[r[i]]; !sure(l) || !joins(LN[r[0]], l)) l.round = SPARE;
    });
}

// Called when the scores are settled: lists in TW, for each pair with several rows, the best row and up to HITS - 1
// sure rows that can join it (rows with Ln::got set are taken without that test). All other rows of the pair get the
// score -1e9, which means they are not polished or written.
void part_twins() {
  twins([](const int32_t* r, int n) {
    int m = 1;
    TW.push_back(~r[0]);
    for (int i = 1; i < n; i++) {
      Ln& l = LN[r[i]];
      if (sure(l) && (l.got || joins(LN[r[0]], l)) && m++ < HITS) TW.push_back(r[i]);
      else l.s = -1e9f;
    }
    if (m > HITS) limit_note("hits", "% pairs had more matches than a line joins");
    if (m == 1) TW.pop_back();  // nothing joins the best row: no group
  });
}

inline float got_of(const Ln& l);

// True if a fair share of the row's own pairs fit: got_of(l) must reach ln(1 + pairs) + tw.fit, where tw.fit is the ln
// of the least share.
inline bool fits(const Ln& l) {
  static const float least = P("tw.fit", -1);
  int n = 1;
  for (int k = 0; k < l.no; k++) n += l.o[k].n;
  return got_of(l) >= least + ln_of(n);
}

// Called when the lines are final: for each group in TW the line of the best row is joined with the lines of those
// other rows that pass fits(). The other rows get the score -1e9 (not written); the best row takes the joined blocks as
// its written line if more than one row went in.
void join_twins() {
  for (size_t i = 0, e; i < TW.size(); i = e) {
    Aln h[HITS];
    int m = 0, used, room = 0;
    Ln& first = LN[~TW[i]];
    static Buf b;
    for (e = i; e < TW.size() && (e == i || TW[e] >= 0); e++) {
      auto row = [&](size_t k) {
        const int32_t x = TW[std::min(k, TW.size() - 1)];
        return LN + (x ^ x >> 31);  // undoes the complement of a negative entry
      };
      line_ahead(row(e + 16));
      line_ahead(row(e + 8)->o);
      line_ahead(row(e + 8)->o + 10);
      Ln& l = e == i ? first : LN[TW[e]];
      if (e == i || fits(l)) face(h[m++], l, first.a), room += 2 * l.no + 2;
      if (e > i) l.s = -1e9f;
    }
    Blk* o = b.get<Blk>(2 * room);
    const int k = chained(h, m, o, &used);
    if (used > 1) first.o = keep(o, k), first.no = k;
  }
}
}

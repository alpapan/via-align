// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_walk.h: part of lean.cpp; makes new rows by transitive alignment through third chains (the walk; Holm et al.,
// Bioinformatics 24:2780, 2008, section 2.3).
// A row x - middle and a row middle - y are composed on the residues of the middle chain into a line x - y, sixteen
// paths at a time.
// A path is laid as a row if its estimated odds pass a threshold. Laid rows are fitted in batches while they are still
// in the cache.
// A path that promises more than the existing row of its pair is laid as a rival; after the fit the better line stays
// in the old row.
// Stretches of a chain are packed as from | to << 16, with `to` exclusive.

#pragma once
#include "lean.h"
#include "lean_worth.h"
#include <numeric>
#if SS_NARROW
#include "v8.h"
#endif
namespace {
// A row seen as one step of the walk, from a middle chain to another chain.
struct Edge {
  uint32_t sp;  // stretch on the middle chain, from | to << 16
  float s;  // score; its last byte: ln of the share of sp that fits
  // ot: stretch on the other chain, from | to << 16. info: the byte of ID, ln of the unit that holds ot, number of
  // blocks << 16 (12 bits); bit 29: the middle is near to the other chain; bit 30: new in this round; bit 31: the
  // middle is the row's b.
  uint32_t ot, info;
  const Blk* w;  // blocks of the row
  uint32_t at, end;  // what follows this step in the list of the middle
};

// Result of compose(), one composed line a lane: k = index of its path, sa and sb = its stretches on the two chains
// (from | to << 16), len = aligned pairs, b[from .. to) = its blocks.
struct Lines {
  const Blk* b;
  VI k, sa, sb, len, from, to;
};

// RAWS: blocks that may wait in RAW for their fit; RAW1CALL: above what a single call of compose() can write.
enum { RAWS = 1 << 22, RAW1CALL = 1 << 19 };

Lazy<Blk> RAW;  // blocks of composed lines that wait for their fit
size_t raw_at;  // blocks of RAW in use
#if SS_NARROW
#include "walk2.h"
#else
// Composes n <= 16 paths: path k goes from x to the middle over T[e1[k]] and from the middle to y over T[e2[k]]. The
// blocks of all lines are appended to RAW; returns how many lines have any block, each described by a lane of l.
// Entries 16 .. 31 of e1 and e2 must be valid too: they name the steps of the next call, which are prefetched. Blocks
// are handled as from | to << 16 in words of 16 bits.
int compose(const Edge* T, const int32_t* e1, const int32_t* e2, int n, Lines& l) {
  // Permutation tables on the 16-bit words of Blk (a, b, n). in[k]: field k of sixteen blocks, twice each; one, two:
  // fields of eight blocks spread over four words a block; out: back to triples a, b, n; x, r: the even and the odd
  // dwords of two vectors.
  struct Tab {
    alignas(64) uint16_t in[3][32], out[64], one[2][32], two[2][32];
    uint32_t x[16], r[16];

    constexpr Tab() : in(), out(), one(), two(), x(), r() {
      for (int i = 0; i < 32; i++)
        for (int k = 0; k < 3; k++) in[k][i] = i / 2 * 3 + k;
      for (int i = 0; i < 32; i++)
        for (int k = 0; k < 2; k++)
          one[k][i] = i / 4 * 3 + (i % 4 < 2 ? k : !k), two[k][i] = i / 4 * 3 + (i % 4 < 2 ? 2 : k);
      for (int i = 0; i < 16; i++) x[i] = 2 * i, r[i] = 2 * i + 1;
      for (int i = 0; i < 64; i++) out[i] = i / 3 * 2 + (i % 3 < 2 ? i % 3 : 32);
    }
  };

  static constexpr Tab tab;

  // W0 .. W3: masks of word 0 .. 3 in every group of four words; PB: bits of a place in P within a job.
  enum : uint32_t { W0 = 0x11111111, W1 = W0 * 2, W2 = W0 * 4, W3 = W0 * 8, PB = 18 };

  // Of each path, index 0 is the line with fewer blocks (p), index 1 the one with more (q). at: its step in T; no: its
  // blocks; by: 1 if the middle is the row's b; tag: lane | swapped << 15; po: where p starts in P.
  alignas(64) uint32_t at[2][16], no[2][16], by[2][16], tag[16], po[16];
  const VI a = vi(e1), b = vi(e2),
           ia = _mm512_mask_i32gather_epi32(vi(0), first(n), _mm512_slli_epi32(a, 2), &T->info, 8),
           ib = _mm512_mask_i32gather_epi32(vi(0), first(n), _mm512_slli_epi32(b, 2), &T->info, 8),
           na = _mm512_and_si512(vhigh(ia), vi(0xfff)), nb = _mm512_and_si512(vhigh(ib), vi(0xfff));
  const __mmask16 swap = _mm512_cmpgt_epi32_mask(na, nb);
  put(at[0], _mm512_mask_blend_epi32(swap, a, b));
  put(at[1], _mm512_mask_blend_epi32(swap, b, a));
  put(no[0], lesser(na, nb));
  put(no[1], greater(na, nb));
  put(by[0], _mm512_srli_epi32(_mm512_mask_blend_epi32(swap, ia, ib), 31));
  put(by[1], _mm512_srli_epi32(_mm512_mask_blend_epi32(swap, ib, ia), 31));
  put(tag, _mm512_mask_or_epi32(LANE, swap, LANE, vi(1 << 15)));
  static Buf bf;
  const size_t R = 2 * _mm512_reduce_add_epi32(add(na, nb)) + 640 & ~15;
  // P: sixteen blocks on the middle, then their offsets to the other chain (in both words). Q: four words a block:
  // from, to, offset, tag. part: lane | group of eight blocks << 4. job: place in P | vector of Q << PB. got: two
  // dwords a result: from | to << 16 on the chain of p, offset to the chain of q | tag << 16.
  uint32_t *P = bf.get<uint32_t>(5 * R), *Q = P + R, *part = Q + R, *job = part + R, *got = job + R;
  const Blk* w[16];
  int np = 0, nq = 0, nj = 0, ns = 0, m = 0;
  // Prefetches the blocks of a step of the next call.
  auto ahead = [&](int e) {
    const Edge& z = T[e];
    const long to = 6 * (z.info >> 16 & 0xfff) + 48;
    long two = 127, three = 191;
    asm("" : "+r"(two), "+r"(three));
    for (long at : {63L, std::min(to, two), std::min(to, three), to}) line_ahead((char*)z.w + at);
  };
  for (int k = 16; k < 32; k++) line_ahead(T[e1[k]].w), line_ahead(T[e2[k]].w);
  // The shorter lines go into P; the groups of eight blocks of the longer lines are listed in part.
  for (int k = 0; k < n; k++) {
    const Blk* p = T[at[0][k]].w;
    w[k] = T[at[1][k]].w;
    po[k] = np;
    ahead(e1[k + 16]);
    for (int c = no[0][k], f = by[0][k];; c -= 16, p += 16) {
      const VI lo = vi(p),
               hi = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)((const char*)p + (c > 10 ? 64 : 0)))),
               u = _mm512_permutex2var_epi16(lo, vi(tab.in[f]), hi);
      put(P + np, _mm512_maskz_add_epi16(_bzhi_u32(~0u, 2 * std::min(c, 16)), u,
                                         _mm512_maskz_permutex2var_epi16(HI, lo, vi(tab.in[2]), hi)));
      put(P + np + 16, _mm512_sub_epi16(_mm512_permutex2var_epi16(lo, vi(tab.in[f ^ 1]), hi), u));
      np += 32;
      if (__builtin_expect(c <= 16, 1)) break;
    }
    for (int c = no[1][k] + 7 >> 3, t = k;; c -= 16, t += 256) {
      put(part + nq, add(vi(t), _mm512_slli_epi32(LANE, 4)));
      nq += std::min(c, 16);
      if (__builtin_expect(c <= 16, 1)) break;
    }
  }
  // Each group of eight blocks goes into Q; every block of p that overlaps the span of the group on the middle becomes
  // a job.
  for (int i = 0; i < nq; i++) {
    const int k = part[i] & 15, t = part[i] >> 4 << 3, c = std::min<int>(no[1][k] - t, 8), f = by[1][k];
    const __mmask32 in = _bzhi_u32(~0u, 4 * c);
    const VI raw = vi(w[k] + t), u = _mm512_maskz_permutexvar_epi16(in, vi(tab.one[f]), raw),
             v = _mm512_maskz_permutexvar_epi16(in, vi(tab.two[f]), raw),
             q = _mm512_mask_sub_epi16(_mm512_mask_add_epi16(u, W1, u, v), W2, u, v),
             all = _mm512_permutexvar_epi16(vi(4 * c - 3 << 16), q);
    put(Q + 16 * i, _mm512_mask_set1_epi16(q, W3, tag[k]));
    if (i < 16) ahead(e2[i + 16]);
    for (int g = po[k], e = no[0][k];; g += 32, e -= 16) {
      const VI s = common(vi(P + g), all);
      const __mmask16 on = _mm512_cmpgt_epu32_mask(s, _mm512_rol_epi32(s, 16));
      squeeze(job + nj, on, add(vi(g | i << PB), LANE));
      nj += __builtin_popcount(on);
      if (__builtin_expect(e <= 16, 1)) break;
    }
  }
  // Each job intersects one block of p with eight blocks of q on the middle; what is not empty is moved onto the other
  // chain of p and stored in got.
  for (int i = 0; i < nj; i++) {
    const uint32_t* z = P + _bzhi_u32(job[i], PB);
    const VI p = vi(z[0]), d = vi(z[16]), q = vi(Q + 16 * (job[i] >> PB)),
             t = _mm512_mask_min_epu16(_mm512_mask_max_epu16(q, W0, p, q), W1, p, q);
    const __mmask16 k = _mm512_mask_cmpgt_epu32_mask(0x5555, t, _mm512_rol_epi32(t, 16));
    squeeze(got + ns, _kor_mask16(k, _kshiftli_mask16(k, 1)),
            _mm512_mask_sub_epi16(_mm512_mask_add_epi16(t, W0 | W1, t, d), W2, t, d));
    ns += 2 * __builtin_popcount(k);
  }
  RAW.upto(raw_at + (ns /= 2) + 32);
  Blk* o = RAW.p + raw_at;
  raw_at += ns;
  got[2 * ns + 1] = -1;  // a tag that differs ends the last line
  VI sum = vi(0), end = sum, upto = sum;
  l.to = sum;
  // Sixteen results at a time become blocks (a, b, n) in RAW; bit 15 of the tag says where the chains change places.
  for (int i = 0; i < ns; i += 16) {
    const uint32_t* z = got + 2 * i;
    const VI xx = _mm512_permutex2var_epi32(vi(z), vi(tab.x), vi(z + 16)),
             r = _mm512_permutex2var_epi32(vi(z), vi(tab.r), vi(z + 16)),
             next = _mm512_permutex2var_epi32(vi(z + 2), vi(tab.r), vi(z + 18));
    const VI x = vlow(xx), y = vlow(add(x, r)), c = sub(vhigh(xx), x);
    const __mmask16 swap = _mm512_movepi32_mask(r);
    const VI ab = _mm512_or_si512(_mm512_mask_blend_epi32(swap, x, y),
                                  _mm512_slli_epi32(_mm512_mask_blend_epi32(swap, y, x), 16));
    put(o + i, _mm512_permutex2var_epi16(ab, vi(tab.out), c));
    _mm256_storeu_si256((__m256i*)((char*)(o + i) + 64),
                        _mm512_castsi512_si256(_mm512_permutex2var_epi16(ab, vi(tab.out + 32), c)));
    // The last block of each line (the tag of the next one differs) fills the next free lane: ends of the line, pairs
    // so far | k << 16, place in the output.
    const __mmask16 last = _mm512_mask_test_epi32_mask(first(std::min(ns - i, 16)), _mm512_xor_si512(r, next),
                                                       vi(~0xffff)),
                    to = ~first(m);
    const VI by = _mm512_maskz_expand_epi32(to, _mm512_maskz_compress_epi32(last, LANE)), t = add(run_sum(c), sum);
    sum = _mm512_permutexvar_epi32(vi(15), t);
    end = _mm512_mask_permutexvar_epi32(end, to, by, add(ab, _mm512_or_si512(c, _mm512_slli_epi32(c, 16))));
    upto = _mm512_mask_permutexvar_epi32(upto, to, by, _mm512_mask_blend_epi16(HI, t, r));
    l.to = _mm512_mask_add_epi32(l.to, to, by, vi(i + 1));
    m += __builtin_popcount(last);
  }
  l.b = o;
  l.from = up<1>(l.to);
  l.k = _mm512_and_si512(vhigh(upto), vi(15));
  l.len = vlow(sub(upto, up<1>(upto)));
  const VI start = _mm512_mask_i32gather_epi32(sum, first(m), _mm512_mullo_epi32(l.from, vi(3)), o, 2);
  l.sa = _mm512_mask_blend_epi16(HI, start, _mm512_slli_epi32(end, 16));
  l.sb = _mm512_mask_blend_epi16(HI, vhigh(start), end);
  return m;
}
#endif
// What stays from one round of the walk to the next.
struct Kept {
  // A row that may serve as a step. info as in Edge, except bits 30, 31: it is a step from a, from b; bits 28, 29: a is
  // near to b, b is near to a. w: the blocks, and beside them the last bytes of Edge::s for both ways.
  struct Row {
    int32_t a, b;
    uint32_t sa, sb;
    float s;
    uint32_t info;
    uint64_t w;
  };

  // A row of any round as its first chain x sees it. y: the other chain << 1 | sure | GOT * got_of() << 24; sx, sy: the
  // stretches on x and y.
  struct Had {
    uint32_t y, row, sx, sy;
  };

  std::vector<uint16_t> deg;  // steps so far from a part of a chain (worth.h)
  std::vector<Row, Raw<Row>> E;  // the rows that may be steps
  std::vector<uint64_t> io;  // by chain: steps from it | steps to it << 32
  Lazy<Had> had;  // had[0 .. nh): the rows of every round
  int64_t nh = NL;
  uint32_t steps = 0;
  std::vector<std::vector<uint32_t>> all;  // the records of had by their first chain x
  std::vector<uint32_t> by;  // places of the lists of near steps
  // GOT * got_of() by the byte of Ln::got (0 .. 255), then by the byte of QT3 (256 .. 511); padded, as a dword is read.
  uint8_t got[516];

  // had has room for all rows and as many rivals, plus spare entries for whole vectors.
  Kept() : deg(MANY.size()), io(NC), had(2 * CAPL + 48, true) {
    Ln l;
    had.upto(NL + 48);
    for (int k = 0; k < 512; k++) l.got = k < 256 ? k : 0, l.w.x = uint64_t(k & 255) << 48, got[k] = GOT * got_of(l);
  }
};

// A threshold that rises or falls as the work goes on, so that items of total weight `room` pass in all: the histogram
// of those seen so far predicts what the rest will bring.
struct Bar {
  enum { FINE = 16, N = 32 * FINE, ONE = 16 };  // bins a nat; bins (32 nats); fixed-point unit of a weight

  // at: weights by bin of the score over low; spent: weight that has passed; went, held: items passed, held back.
  int64_t at[N + 1] = {}, spent = 0, went = 0, held = 0;
  float low;  // score at which bin 0 starts
  int now = 0;  // lowest bin that passes

  explicit Bar(float low) : low(low) {}

  // Counts the lanes `on` with scores v and weights w (in units of 1 / ONE); returns the lanes that pass.
  __mmask16 pass(VF v, __mmask16 on, VI w) {
    alignas(64) int32_t x[16], y[16];
    const VI c = _mm512_cvttps_epi32(lesser(vf(N - 1), vf(FINE) * greater(v - vf(low), vf(0))));
    squeeze(x, on, c);
    squeeze(y, on, w);
    const int n = __builtin_popcount(on);
    for (int k = 0; k < n; k++) at[x[k]] += y[k], spent += x[k] >= now ? y[k] : 0;
    on = _mm512_mask_cmpge_epi32_mask(on, c, vi(now));
    went += __builtin_popcount(on);
    held += n - __builtin_popcount(on);
    return on;
  }

  // Sets the threshold anew. room: the weight that may pass in all; more: what is still to come, as a multiple of what
  // has been seen.
  void set(double room, double more) {
    room = (ONE * room - spent) / std::max(more, 1e-9);
    for (now = N; now > 0 && (room -= at[now - 1]) >= 0;) now--;
  }

  // Mean weight of the items that passed, smoothed by one item of weight 1.
  double mean() const { return (spent + ONE) / (ONE * (went + 1.)); }
};

// A path that promises more fitting pairs than the row of its pair has found challenges that row: row = the new row,
// had = the old one. After the fit the better line stays, in the old row.
struct Rival {
  int32_t row, had;
};

Rival *RV, *MET;  // RV: rivals; MET: new rows whose pair has another row
int nrv, nmet;

// Decides the rivals after their fit. Where the QT3 byte of the new row reaches that of the old one, the new line moves
// into the old row, which keeps its src, round and again and does not lose score. Every rival row is then marked as
// dead.
void settle() {
  // wk.paid: steps of the QT3 byte by which a row must be beaten whose polish is already paid (Ln::got set).
  const int paid = P("wk.paid", 6);
  for (int i = 0; i < nrv; i++) {
    Ln &w = LN[RV[i].row], &l = LN[RV[i].had];
    const Ln& z = LN[RV[std::min(i + 8, nrv - 1)].had];  // the old row eight rivals ahead, prefetched
    const Cols& g = *unfit(RV[i].row);
    line_ahead(&z);
    cols_ahead(&z - LN);
    if (g.q[F_QT3] >= (l.w.q() & 255) + paid * !!l.got) {
      const float s = std::max(w.s, l.s);
      const uint8_t src = l.src, round = l.round, again = l.again;
      Cols f = cols_of(RV[i].had);
      l = w;
      l.w = l.o = keep(w.w, w.nw);
      // Columns F_QT3 .. F_PL and F_LN come from the rival; the others stay those of the old row (for rows from NW0 on
      // only the columns of KEEP).
      put(&f,
          _mm512_mask_mov_epi8(
              vi(&g), (RV[i].had < NW0 ? ~0ull : KEEP) & ~((2ull << F_PL) - (1ull << F_QT3) | 1ull << F_LN), vi(&f)));
      l.src = src;
      l.round = round | (src ? 0 : WON);
      l.again = again;
      l.s = std::max(s, eval(src ? M_CFIT : M_FIT, f));
      put(&f, _mm512_mask_set1_epi8(vi(&f), 1ull << F_S0, to_byte(F_S0, l.s)));
      cols_put(RV[i].had, f);
    }
    w.s = -1e9f;
    w.src = 2;  // 2: not written, not fitted on
  }
  nrv = 0;
}

// Size of the batches in which the rows that the walk lays are fitted while they lie in the cache. It does not depend
// on the number of threads, since later paths read what the fit has left.
inline int64_t ring_rows() { return 4 * 4096; }

// Mask of the columns that a laid row keeps: those of the model M_LAST + 1 without the six columns from F_S1 on, which
// evidence() fills, and F_QT3 .. F_PL of the fit, which score3.h reads; less HELD.
inline uint64_t kept_late() {
  return (MD[M_LAST + 1].cols & ~(63ull << F_S1) | (2ull << F_PL) - (1ull << F_QT3)) & ~HELD;
}

// Before the first round: the next batch starts at NL; allocates RAW, RV and MET, and fixes which columns laid rows
// keep.
void ring_init() {
  RING = NL;
  RAW.start(RAWS);
  RV = (Rival*)big_alloc(2 * sizeof(Rival) * (ring_rows() + 1));
  MET = RV + ring_rows() + 1;
  // and the columns of the path, for settle()
  KEEP = kept_late() | MD[M_CFIT].cols & ((1ull << F_QT3) - (1ull << F_MN));
  NW0 = NL;
#if SS_V3
  pack_init();
#endif
  // KB: kept columns (bytes) a row; PKD: room for them for the rows that may still be laid.
  KB = __builtin_popcountll(KEEP), PKD = (uint8_t*)g_kc.lazy(KB * (CAPL - NL + TRIAL + 64), true);
}

// Fits the rows RING .. NL and settles the rivals; then the rival rows go and the others close up, with the blocks that
// the fit has left them. Precondition: the records of these rows in K.had end at K.nh.
__attribute__((noinline)) void fit_laid(Kept& K) {
  fit_rows(RING, NL, M_CFIT);
  settle();
  Kept::Had* h = &K.had[K.nh - (NL - RING)];
  int64_t to = RING;
  size_t at = 0;
  const float low = least();
  MET[nmet].row = -1;  // ends the list
  for (int64_t i = RING; i < NL; i++, h++) {
    const Ln& l = LN[i];
    h->y |= K.got[256 + (l.w.q() & 255)] << 24;  // top byte of y, from the QT3 byte (see Kept::got)
    if (l.src > 1) continue;
    const bool dead = l.s < low;  // never read again: keeps no blocks
    const VI at_ = _mm512_set1_epi64((uint64_t)keep(l.w, dead ? 0 : l.nw));
    cols_put(to, *unfit(i));
    h->row = to;
    // The row is written by one whole store, since a row that is written by fields and read whole would stall. The low
    // 48 bits of the two block addresses at w take the new place; a dead row gets zero in the two words at nw.
    put(LN + to, _mm512_maskz_mov_epi16(~(dead * 3u << 2 * HEAD_AT(nw)),
                                        _mm512_mask_mov_epi16(vi(&l), 0x77 << 2 * HEAD_AT(w), at_)));
    if (MET[at].row == i) again(to, MET[at++].had);
    to++;
  }
  RING = NL = to;
  raw_at = nmet = 0;
}

// Eight weights for the ln odds that the line of a path between two chains without a row covers what two related chains
// share: lesser and greater score of the best path, ln of the number of paths and of their weights, likeness, ln of the
// lesser family, 1, ln of the pairs that will fit over the shorter unit. Read from weights/walk.bin: one row for the
// first round, one for the later rounds.
const float* odds_of(int round) {
  static float w[16];
  static const bool once = [] {
    const Blob b = model_file("walk.bin");
    model_fits(b.p, "walk.bin");
    const std::string t((const char*)b.p, b.n);
    char* p = (char*)t.c_str();
    for (float& x : w)
      if ((&x - w) % 8 < 7 || *p == ' ') x = strtof(p, &p);  // the eighth weight of a row may be absent: 0
    return true;
  }();
  return (void)once, w + 8 * (round > 0);
}

// One round of the walk: collects the rows that may be steps, lists the paths x - middle - y, scores the pairs that
// they reach, and lays, composes and fits the lines that pass. round: 0 for the first; since: the first row that is
// scanned; last: nothing is kept for a further round.
void walk(int round, int64_t since, bool last) {
  const float* gw = odds_of(round);
  // gate: ln odds from which a line is laid, by round (the constant term of the model is moved into it); rlow: least
  // score of a path that challenges a row.
  const float gate = P(round ? "wk.gate1" : "wk.gate", 99) - gw[6], rlow = P("wk.rlow", -99);
  const float second = P("wk.second", 2);  // what a second line of a pair needs more
  const float zero = P("wk.zero", -3);  // the models of lean.bin weigh a path from this score on
  const float tau = P("wk.tau", -4), share = P("wk.share", .3), low = P("wk.low", -99);
  // bar: least score of a row that serves as a step; in later rounds wk.tau1, as a composed row must score more.
  const float bar = round ? P("wk.tau1", -2.3) : tau;
  // score of a sure row; a share of the shorter stretch
  const float block = P("wk.block", 2.5), same = P("wk.same", .5);
  const float free_ = P("wk.free", -1);  // a direct row under this score bars no path
  // thin: ln of the share of its stretch that a step must fit; sound: score from which this is not required.
  const float thin = P("wk.thin", -3), sound = P("wk.sound", 1);
  // Two folders: the bits of x.walk name the rounds that make rows within a folder, as steps for the next round.
  const bool inside = !G.some() && (int)P("x.walk", 1) >> round & 1;
  // top: steps from a node, wk.more further ones a round; least: a minimum in residues; n: chains.
  const int top = P("wk.top", 120) + round * P("wk.more", 16), least = P("wk.least", 20), n = NC;
  const float rival = P("wk.rival", -.5);  // ln of what a rival must promise beyond the row
  const float more = 400 + GOT * rival;  // the same, set against two share bytes as in Edge::s

  // YB: bits of a chain number in a list; SU: steps a unit of score, SQ: the most steps; IB: bits of a place in a list;
  // RIVAL: a flag bit above row numbers and places; MARK: the largest value of IB bits, DONE: one less.
  enum { YB = 20, SU = 64, SQ = 2047, IB = 24, RIVAL = 1 << 30, MARK = (1 << IB) - 1, DONE = MARK - 1 };

  // Chain numbers are packed into YB bits below; with more chains there is no walk.
  if (n >> YB) return limit_note("chains", "no pairs through third chains: more chains than its numbers hold");
  // Two weak steps make no path: the least sum of their scores (wk.sum in the first round, wk.sum1 later), counted from
  // tau and scaled by SU as the scores in the lists below.
  const float both = ((round ? P("wk.sum1", -3) : P("wk.sum", -6)) - tau) * SU;
  static Kept K;  // what stays from round to round
  auto& E = K.E;
  Kept::Had* const had = K.had.p;
  // Chains have joined since the last round: the arrays by chain and by node grow, and the new chains have no records.
  if (G.known) {
    K.deg.resize(MANY.size());
    K.io.resize(n);
    for (auto& a : K.all) a.back() = a[a.size() - 2], a.resize(n + 2, uint32_t(a.back()));
  }
  // Step 1: gather the new steps, that is the rows from `since` on that may serve as one half of a path, with their
  // scores and nodes (a node is a part of a chain, the index of MANY and K.deg).
  if (!round) std::fill(MANY.begin(), MANY.end(), 0);
  const size_t old = E.size(), R = (NL - since + 47) & ~15;  // R: the new rows, rounded up to vectors, with spare
  size_t m = 0;  // steps gathered so far
  // Columns of the rows that may be steps: both nodes, score, row number, four packed bytes (two). tmp, first round
  // only: for every row its lesser chain (R words) and its record for K.had (4 R words).
  Lazy<uint32_t> nodes(2 * R), scs(R), of(R), two(R), tmp(round ? 0 : 5 * R);
  uint32_t *node = nodes.p, *sc = scs.p, *own = tmp.p;
  tmp.upto(round ? 0 : 5 * R);
  // Takes sixteen rows from row i (c of them valid) with their heads transposed in h, and appends those that qualify as
  // steps to the columns above. In the first round it also writes the record of K.had of every row.
  auto steps = [&](int64_t i, int c, const VI* h) {
    nodes.upto(2 * m + 32);
    scs.upto(m + 16);
    of.upto(m + 16);
    two.upto(m + 16);
    const VI a = h[HEAD_AT(a)], b = h[HEAD_AT(b)], sa = h[HEAD_AT(a0)], sb = h[HEAD_AT(b0)], by = vi(255),
             g = _mm512_and_si512(_mm512_srli_epi32(h[HEAD_AT(got)], HEAD_BIT(got)), by),
             // got: GOT x ln of the pairs of the row that fit, as a byte, looked up in the table K.got.
             got = _mm512_and_si512(
                 _mm512_i32gather_epi32(_mm512_mask_add_epi32(g, _mm512_testn_epi32_mask(g, g),
                                                              _mm512_and_si512(vhigh(h[HEAD_AT(w) + 1]), by), vi(256)),
                                        K.got, 1),
                 by),
             high = _mm512_maskz_slli_epi32(first(c), got, IB), la = span(sa), lb = span(sb);
    const VF s = as_f(h[HEAD_AT(s)]), ga = pick(LG, _mm512_min_epu32(la, vi(NLN - 1))),
             gb = pick(LG, _mm512_min_epu32(lb, vi(NLN - 1)));
    // Records of K.had: other chain << 1 | sure (score from `block` on) | got << IB, row, both stretches with the
    // lesser chain first. Rows under free_ get the placeholder stretch `none`. After the unpack steps record k of
    // sixteen lies at k % 4 * 4 + k / 4.
    if (!round) {
      const __mmask16 bars = from_on(-1, s, free_);
      const VI none = vi(0x7fff7ffe), x = _mm512_mask_mov_epi32(none, bars, sa),
               y = _mm512_mask_mov_epi32(none, bars, sb), big = greater(a, b), row = add(vi(i), LANE),
               u = _mm512_or_si512(_mm512_mask_add_epi32(add(big, big), from_on(-1, s, block), add(big, big), vi(1)),
                                   high);
      const __mmask16 up = _mm512_cmplt_epi32_mask(a, b);
      const VI v = _mm512_mask_blend_epi32(up, y, x), w = _mm512_mask_blend_epi32(up, x, y),
               p = _mm512_unpacklo_epi32(u, row), q = _mm512_unpackhi_epi32(u, row), r = _mm512_unpacklo_epi32(v, w),
               t = _mm512_unpackhi_epi32(v, w);
      uint32_t* o = own + R + 4 * i;
      put(own + i, lesser(a, b));
      put(o, _mm512_unpacklo_epi64(p, r));
      put(o + 16, _mm512_unpackhi_epi64(p, r));
      put(o + 32, _mm512_unpacklo_epi64(q, t));
      put(o + 48, _mm512_unpackhi_epi64(q, t));
    }
    // A row is a step if it scores `bar` or more and either scores `sound` or more, or its fitting pairs make up a
    // share of exp(thin) or more of the shorter of its two stretches.
    const __mmask16 on =
        from_on(first(c), s, bar) &
        (from_on(-1, s, sound) |
         _mm512_cmp_ps_mask(vf(got), vf(GOT) * (vf(thin) + _mm512_mask_mov_ps(ga, _mm512_cmplt_epi32_mask(lb, la), gb)),
                            _CMP_GE_OQ));
    // Byte 200 + GOT x ln of the share of a stretch that fits (ln: ln of the length of the stretch), held to 0..255.
    auto fits = [&](VF ln) {
      return lesser(greater(_mm512_cvttps_epi32(_mm512_fnmadd_ps(ln, vf(GOT), vf(add(got, vi(200))))), vi(0)), by);
    };
    // The two nodes of a step are stored side by side: node[2 k], node[2 k + 1].
    const VI p = _mm512_maskz_compress_epi32(on, node_of(h, 0)), q = _mm512_maskz_compress_epi32(on, node_of(h, 1)),
             mix = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    put(node + 2 * m, _mm512_permutex2var_epi32(p, mix, q));
    put(node + 2 * m + 16, _mm512_permutex2var_epi32(p, add(mix, vi(8)), q));
    // The score keeps its upper three bytes; its lowest byte is replaced by got.
    squeeze(sc + m, on, _mm512_mask_mov_epi8(h[HEAD_AT(s)], 0x1111111111111111ull, got));
    squeeze(of.p + m, on, add(vi(i), LANE));
    // GOT x ln of the length (4000 at most) of the likely unit of chain c that holds the stretch x.
    auto unit = [&](VI c, VI x) {
      c = _mm512_maskz_mov_epi32(on, c);
      VI u[4] = {{}, _mm512_cvttps_epi32(pick(D.L, c))};
      Asked::unit(c, vlow(x), vhigh(x), u);
      return _mm512_cvttps_epi32(vf(GOT) * pick(LG, lesser(u[1], vi(4000))));
    };
    // two: unit of a | unit of b << 8 | share of a's stretch that fits << 16 | that of b's << 24.
    squeeze(two.p + m, on,
            _mm512_ternarylogic_epi32(_mm512_or_si512(unit(a, sa), _mm512_slli_epi32(unit(b, sb), 8)),
                                      _mm512_slli_epi32(fits(ga), 16), _mm512_slli_epi32(fits(gb), 24), 0xfe));
    m += __builtin_popcount(on);
  };
  {
    Crowd all;
    for (int64_t i = since; i < NL; i += 16) {
      VI h[16];
      const int c = std::min<int64_t>(NL - i, 16);
      heads(LN + i, c, h);
      steps(i, c, h);
      all.add(c, h, 0);
    }
  }
  // First round: a counting sort puts the records into K.had by their lesser chain x; afterwards those of x lie at
  // all[x] .. all[x + 1).
  if (!round) {
    auto& all = K.all.emplace_back(n + 2);
    const Kept::Had* t = (Kept::Had*)(own + R);
    for (int64_t i = 0; i < NL; i++) all[own[i] + 2]++;
    for (int i = 0; i < n; i++) all[i + 2] += all[i + 1];
    // undoes the order of the records within sixteen
    for (int64_t i = 0; i < NL; i++) had[all[own[i] + 1]++] = t[(i & ~15) | (i & 3) << 2 | (i >> 2 & 3)];
  }
  tmp.drop();
  std::vector<int32_t, Raw<int32_t>> o;
  // Step 2: the steps are handed to their nodes, best score first.
  order(o, 0, m, [&](size_t i) { return ((float*)sc)[i]; });
  // wk.near, wk.near1: so many of the best steps of a node count as near, among the direct rows (first round) and among
  // the new rows of a later round.
  const uint32_t near = round ? P("wk.near1", 6) : P("wk.near", 12);
  uint16_t* deg = K.deg.data();
  uint8_t* way = (uint8_t*)sc;  // a byte of bits for each step; reuses the memory of sc
  o.resize(m + 16);
  uint32_t sum = K.steps, twice = 0;  // places used; steps that are near (listed twice)
  size_t used = old;  // records of E after this round
  const uint32_t places_ = 4 * (DONE - 64);  // places that an entry of jj can name
  // A path is looked at only if its middle is near to one of its ends. rank: steps of this round seen so far at a node.
  std::vector<uint16_t> rank(K.deg.size());
  // A step is taken in a direction while the node that it leaves has fewer than `top` steps and places are left.
  // way: bits 2, 3 taken from a, from b; bits 0, 1 that direction is also near.
  for (size_t k = 0; k < m; k++) {
    const uint32_t i = o[k], u = node[2 * i], v = node[2 * i + 1], c = rank[u] < near, d = rank[v] < near;
    line_ahead(node + 2 * o[k + 16]);
    rank[u] += c;
    rank[v] += d;
    uint16_t &p = deg[u], &q = deg[v];
    const uint32_t in = sum < places_, a = (p < top) & in, b = (q < top) & in;
    p += a;
    q += b;
    sum += a + b + (a & d) + (b & c);
    twice += (a & d) + (b & c);
    way[i] = (a & d) | (b & c) << 1 | a << 2 | b << 3;
    used += a | b;
  }
  if (sum >= places_)
    limit_note("steps", "more sure lines than the walk has places for (%); the weakest were not walked", sum);
  const int64_t all = 2 * m, unused = all - (sum - twice - K.steps);
  if (unused && sum < places_)
    limit_note("steps", "% of % steps through third chains were not taken: their stretch had its most (wk.top)", unused,
               all);
  // Counts by chain the directions that were not taken, for the status file.
  if (Left cut{"walk"}; unused)
    for (size_t k = 0; k < m; k++)
      if (way[k] < 12)
        for (int s : {0, 1})
          if (const int32_t* c = &LN[of[k]].a; !(way[k] & 4 << s) && (!G.only || QUERY[c[s]]))
            cut.one(c[s]);
  if (const int64_t far = sum - K.steps - 2 * twice)
    limit_note("steps", "% steps through third chains led on only to chains that their middle is near to (wk.near)",
               far);
  K.steps = sum;  // never more than T has places
  o = {};
  o.shrink_to_fit();
  nodes.drop();
  E.reserve(used + 1);
  E.resize(used);
  // Step 3: the steps that were taken become records of E. A byte shuffle picks the chains, stretches, score, info and
  // six bytes of the block pointer out of the row; the bytes of `two` fill spare places. The number of blocks is held
  // to 12 bits, so that bits 28 to 31 of info are free for `way`.
  for (size_t k = 0, j = old; k < m; k++)
    if (const uint64_t w = way[k]) {
      static constexpr struct {
        alignas(64) uint8_t row[64] = {0,  1,  2,  3,  4,  5,  6,  7,  28, 29, 30, 31, 32, 33, 34,
                                       35, 36, 37, 38, 39, 22, 23, 24, 25, 8,  9,  10, 11, 12, 13};
      } tab;

      static_assert(HEAD_AT(a0) == 7 && HEAD_AT(s) == 9 && HEAD_AT(nw) == 6 && HEAD_AT(o) == 4 && HEAD_AT(w) == 2,
                    "as in the table");
      const __m256i x = _mm512_castsi512_si256(_mm512_permutexvar_epi8(vi(tab.row), vi(LN + of[k])));
      Kept::Row& e = E[j++];
      const uint64_t a = w >> 2 & 1, b = w >> 3;
      line_ahead(LN + of[std::min(k + 32, m - 1)]);
      _mm256_storeu_si256((__m256i*)&e,
                          _mm256_mask_mov_epi8(_mm256_mask_min_epu16(x, 1 << 11, x, _mm256_set1_epi16(0xfff)),
                                               3u << 30 | 1 << 21 | 1 << 16, _mm256_set1_epi32(two[k])));
      e.info |= w << 28;
      // io: steps that leave a chain in the low half, steps that lead to it in the high half.
      K.io[e.a] += a | b << 32;
      K.io[e.b] += b | a << 32;
    }
  m = used;
  scs.drop();
  of.drop();
  two.drop();

  // Step 4: T holds the steps ordered by the chain that they lead to. Each middle chain has a list of its steps (To),
  // ordered by that chain, and behind all of these a second list of the steps to chains that it is near to.
  struct To {
    // y: chain | score << YB | new << 31; sp, ot: stretch on the middle, on the other chain; id: place in T counted
    // from rv[chain] | byte of the share that fits << IB.
    uint32_t y, sp, ot, id;
  };

  // at: start of the list of a middle; rv: start in T of the steps to a chain (one entry further on while T is filled);
  // by: start of the list of near steps.
  std::vector<uint32_t> at(n + 1), rv(n + 2), &by = K.by;
  for (int i = 0; i < n; i++) at[i + 1] = at[i] + (uint32_t)K.io[i], rv[i + 2] = rv[i + 1] + (K.io[i] >> 32);
  by.assign(n + 1, 0);
  for (const Kept::Row& e : E) by[e.a + 1] += e.info >> 28 & 1, by[e.b + 1] += e.info >> 29 & 1;
  by[0] = at[n] + 16;
  std::partial_sum(by.begin(), by.end(), by.begin());
  const size_t ne = at[n];
  Lazy<To> list(by[n] + 16);
  Lazy<Edge> T(ne + 1);
  list.upto(by[n] + 16);
  T.upto(ne + 1);
  // Sixteen zero entries behind each group of lists: idle lanes may read them and then index B by what they hold.
  memset(&list[ne], 0, 16 * sizeof(To));
  memset(&list[by[n]], 0, 16 * sizeof(To));
  // Every record of E is shuffled into an Edge once for each direction; a direction that was not taken goes to the
  // spare place T[ne]. Until the next loop Edge::at holds the number of the middle chain. Info bit 29: the middle is
  // near to the other chain; 30: new in this round; 31: the middle is the row's b.
  for (size_t k = 0; k < m; k++) {
    const Kept::Row& e = E[k];
    const uint32_t a = e.info >> 30 & 1, b = e.info >> 31;
    if (k % 16 == 0)
      for (size_t j = k + 16, to = std::min(k + 32, m); j < to; j++)
        line_ahead(&T[rv[E[j].a + 1]]), line_ahead(&T[rv[E[j].b + 1]]);
    const __m256i r =
        _mm256_mask_set1_epi32(_mm256_loadu_si256((const __m256i*)&e), 32, (e.info & 0xfffffff) | (k >= old) << 30);

    static constexpr struct {
      alignas(32) uint8_t a[32] = {8,  9,  10, 11, 30, 17, 18, 19, 12, 13, 14, 15, 20, 21,
                                   22, 23, 24, 25, 26, 27, 28, 29, 0,  0,  0,  1,  2,  3},
                          b[32] = {12, 13, 14, 15, 31, 17, 18, 19, 8, 9, 10, 11, 20, 16,
                                   22, 23, 24, 25, 26, 27, 28, 29, 0, 0, 4,  5,  6,  7};
    } tab;

    _mm256_storeu_si256(
        (__m256i*)&T[a ? rv[e.b + 1] : ne],
        _mm256_or_si256(_mm256_maskz_permutexvar_epi8(~(3 << 22), _mm256_load_si256((__m256i*)tab.a), r),
                        _mm256_setr_epi32(0, 0, 0, e.info << 1 & 1 << 29, 0, 0, 0, 0)));
    rv[e.b + 1] += a;
    _mm256_storeu_si256(
        (__m256i*)&T[b ? rv[e.a + 1] : ne],
        _mm256_or_si256(_mm256_maskz_permutexvar_epi8(~(3 << 22), _mm256_load_si256((__m256i*)tab.b), r),
                        _mm256_setr_epi32(0, 0, 0, 1 << 31 | (e.info & 1 << 29), 0, 0, 0, 0)));
    rv[e.a + 1] += b;
  }
  if (last) E = decltype(K.E)();
  std::vector<std::array<uint64_t, 2>> fill(n);  // by middle, both lists: next place | end << 32
  size_t most = 0;  // most scratch entries that one chain x needs
  std::vector<double> seen_(n + 1);  // list places to look at for the chains before x
  for (int i = 0; i < n; i++) fill[i] = {at[i] | (uint64_t)at[i + 1] << 32, by[i] | (uint64_t)by[i + 1] << 32};
  // The steps enter the lists of their middles in the order of x, so every list rises in x. Edge::at, end then name
  // what follows the step there: the rest of the whole list if the middle is near to x, else the rest of the list of
  // near steps.
  for (int x = 0; x < n; x++) {
    size_t m = 32;
    for (uint32_t k = rv[x]; k < rv[x + 1]; k++) {
      Edge& e = T[k];
      uint8_t fits;
      memcpy(&fits, &e.s, 1);
      auto& g = fill[e.at];
      const uint32_t j = g[0]++, is = e.info >> 29 & 1;
      if (k % 16 == 0)
        for (size_t i = k + 32, to = std::min<size_t>(k + 48, ne); i < to; i++)
          line_ahead(&list[(uint32_t)fill[T[i].at][0]]);
      // A near step is entered in both lists; otherwise the second copy goes to the spare place at[n].
      list[is ? (uint32_t)g[1] : at[n]] =
          list[j] = {x | std::min<uint32_t>((e.s - tau) * SU, SQ) << YB | e.info >> 30 << 31, e.sp, e.ot,
                     k - rv[x] | (uint32_t)fits << IB};
      g[1] += is;
      const uint64_t f = g[!is];
      memcpy(&e.at, &f, 8);
      m += (f >> 32) - (uint32_t)f + 17;
    }
    most = std::max(most, m);
    seen_[x + 1] = seen_[x] + m - 32 - 16 * (rv[x + 1] - rv[x]);
  }

  // A chain y as the current x sees it. A weak direct row bars only paths to its own place; a sure row bars all paths
  // but those that lie before it or behind it in both chains.
  struct Per {
    uint32_t hx, hy, mark;  // hull of the rows on x, y; 2x+1 sure, 2x weak, top byte as Had::y
    int32_t row;  // the row of the pair that found most
    float sum;  // sum of the weights of all paths
    uint32_t np;  // number of paths
    uint64_t top;  // the best path
  };

  const size_t ring = (std::min<size_t>(n, most) + 96) & ~15;  // entries of the queues ask and also
  std::vector<Per, Raw<Per>> B(n, {0, 0, MARK});  // by chain y; valid where mark names the current x
  std::vector<int32_t> got(n + 1);
  std::vector<uint32_t, Raw<uint32_t>> mem(11 * (most = (most + 15) & ~15) + 8 * ring);
  // Scratch for the paths from x: chain, the other words of To, both steps, those that stay; rec: weight, chain, ~path,
  // key; jj, jk: groups of sixteen places of a list, and the step that leads there.
  uint32_t *py = mem.data(), *key = py + most, *pw = key + most, *pk = pw + most, *pj = pk + most, *pv = pj + most,
           *rec = pv + most, *jj = rec + 4 * most, *jk = jj + most / 2;

  // Queue of pairs that wait for their score. ask: chains and both steps (places in T); also: mark, row, sum, np of
  // Per.
  struct Pair {
    uint32_t x, y, k, j;
  } *ask = (Pair*)(jj + most), *also = ask + ring;

  // Index of this round's records of K.had by their first chain.
  auto& now = K.all.emplace_back(n + 2);
  now[0] = K.nh;
  size_t head = 0, tail = 0;  // read and write position in ask
  int64_t laid = 0;
  bool no_room = false;
  // Moving thresholds, each with its lowest value: on new rows, on new rows of pairs that are written (with ASKED), and
  // on rivals.
  Bar buy(-16), mine(-16), dare(-2);
  const int64_t from = K.nh;
  // rows: the room for new rows in this round, a share (wk.part, wk.part1) of the rows that are left; tries: the cap
  // on rivals (wk.dare).
  const double rows = (round ? P("wk.part1", .85) : P("wk.part", .35)) * (CAPL - ASKED - NL),
               tries = cap_of("wk.dare", 1), asked = ASKED;
  Lost left("paths"), undone("step");  // what a limit leaves out, for the status file
  // Weight of a new row against the room, in units of Bar::ONE: a constant, more by its probability, and by that for
  // each residue of the overlap.
  const float c0 = Bar::ONE * P("wk.c0", .6), c1 = Bar::ONE * P("wk.c1", 1), c2 = Bar::ONE * P("wk.c2", .004);
  // A row is worth its probability, which levels off from the ln odds pu.level on; here on the scale of `odd` below.
  const float level = P("pu.level", -1) - gate - gw[6];

  // Pairs that are worth a line wait in q, one array a field: the dwords of feature columns that a path fills (0 .. C1
  // and from C2 on), chains QX, QY, steps QK, QJ, score QS, the earlier row of the pair QH. WAIT: two vectors may wait.
  enum { C1 = F_S0 / 4 + 1, C2 = F_MN / 4, QX = C1 + F_RND / 4 + 1 - C2, QY, QK, QJ, QS, QH, NQ, WAIT = 32 };

  alignas(64) int32_t q[NQ][WAIT + 16] = {};
  int nq = 0;
  auto col = [](int g) { return g < C1 ? g : g - C1 + C2; };  // array g of q to dword of the feature columns
  // Composes the lines of the first m (16 at most) waiting pairs and appends those of eight or more aligned pairs as
  // new rows: head of Ln, feature columns, record in K.had. Each row is transposed out of sixteen dwords. Then the
  // queue moves up by sixteen, and the laid rows are fitted once enough have gathered.
  auto lines = [&](int m) {
    struct Tab {
      alignas(64) int32_t head[16] = {7, 8, 9, 10, 9, 10, 11, 14, 15, 5, 6}, f[16] = {};
      uint32_t on = 0;
      constexpr Tab() {
        for (int g = 0; g < QX; g++) f[g < C1 ? g : g - C1 + C2] = g, on |= 1 << (g < C1 ? g : g - C1 + C2);
      }
    };
    static constexpr Tab tab;
    static_assert(QX <= 5 && HEAD_AT(s) == 9 && HEAD_AT(len) == 10 && offsetof(Ln, src) == 40 && F_LN / 4 < C1,
                  "as in the table");
    Lines r;
    // fits: as many as the arrays of rows and of records still hold; the others are counted as left out.
    const int made = compose(T.p, q[QK], q[QJ], m, r), fits = std::min<int64_t>({made, CAPL - NL, 2 * CAPL - K.nh});
    no_room |= fits < made;
    if (fits < made) {
      alignas(64) int32_t k[16];
      put(k, r.k);
      for (int j = std::max(fits, 0); j < made; j++) left(q[QX][k[j]], q[QY][k[j]]);
    }
    // a line needs at least 8 aligned pairs
    const __mmask16 on = _mm512_mask_cmpge_epi32_mask(first(fits), r.len, vi(8));
    const int c = __builtin_popcount(on);
    auto in = [&](VI x) { return _mm512_maskz_compress_epi32(on, x); };
    const VI k = in(r.k), len = in(r.len), w = add(vi((uint64_t)r.b), _mm512_mullo_epi32(in(r.from), vi(sizeof(Blk)))),
             row = add(vi(NL), LANE);
    auto get = [&](int g) { return _mm512_permutexvar_epi32(k, vi(q[g])); };
    // The sixteen dwords of a new row: 0 .. QX feature columns, 5 score, 6 source | round << 8 | pairs << 16, 7, 8
    // chains, 9, 10 address of its blocks, 11 number of blocks in both halves, 12 to 15 its record in K.had.
    VI v[16] = {};
    for (int g = 0; g < QX; g++) v[g] = get(g);
    v[F_LN / 4] = _mm512_or_si512(v[F_LN / 4], _mm512_slli_epi32(to_bytes(F_LN, vln(vf(1) + vf(len))), F_LN % 4 * 8));
    v[5] = get(QS);
    v[6] = _mm512_or_si512(vi(1 | round << 8), _mm512_slli_epi32(len, 16));
    v[7] = get(QX);
    v[8] = get(QY);
    v[9] = w;
    // Upper half of the address, with the carry of the lower.
    v[10] = _mm512_mask_add_epi32(vi((uint64_t)r.b >> 32), _mm512_cmplt_epu32_mask(w, vi((uint64_t)r.b)),
                                  vi((uint64_t)r.b >> 32), vi(1));
    v[11] = _mm512_mullo_epi32(in(sub(r.to, r.from)), vi(0x10001));
    v[12] = add(add(v[8], v[8]), vi(1));  // entered in had as a sure row
    v[13] = row;
    v[14] = in(r.sa);
    v[15] = in(r.sb);
    rows_upto(NL + 48);
    K.had.upto(K.nh + 48);
    const int64_t nh = K.nh;
    Cols* const fn = unfit(NL);
    for (int j = 32; j < 48; j++) __builtin_prefetch(LN + NL + j, 1), __builtin_prefetch(fn + j, 1);
    turn(v, [&](int j, VI x) {
      _mm512_store_si512(LN + NL + j, _mm512_maskz_permutexvar_epi32(0x7ff, vi(tab.head), x));
      _mm512_store_si512(fn + j, _mm512_maskz_permutexvar_epi32(tab.on, vi(tab.f), x));
      _mm_storeu_si128((__m128i*)&had[nh + j], _mm512_extracti32x4_epi32(x, 3));
    });
    alignas(64) int32_t t[16];
    const VI x = _mm512_mask_mov_epi32(vi(n), first(c), v[7]);
    put(t, x);
    // Where the first chain changes from one lane to the next, now[] gets the end of that chain's records.
    for (uint32_t g = _mm512_cmpneq_epi32_mask(x, _mm512_alignr_epi32(vi(n), x, 1)); g; g &= g - 1) {
      const int j = __builtin_ctz(g);
      now[t[j] + 1] = nh + j + 1;
    }
    put(t, get(QH));
    // A pair that has a row already (QH not negative): with the bit RIVAL the new row challenges it, and the record in
    // had names the old row; otherwise the new row is noted in MET.
    for (uint32_t g = first(c) & ~_mm512_movepi32_mask(vi(t)); g; g &= g - 1)
      if (const int j = __builtin_ctz(g); t[j] & RIVAL)
        RV[nrv++] = {(int32_t)NL + j, (int32_t)(had[nh + j].row = t[j] ^ RIVAL)};
      else MET[nmet++] = {(int32_t)NL + j, t[j]};
    NL += c;
    K.nh += c;
    laid += c;
    nq -= m;
    for (int g = 0; g < NQ; g++) put(q[g], vi(q[g] + 16)), put(q[g] + 16, vi(q[g] + 32));
    // The laid rows are fitted when enough wait or the buffer of raw blocks is nearly full. In the last round their
    // records in had are not kept.
    if (NL + 16 - RING > ring_rows() || raw_at + RAW1CALL > RAWS) fit_laid(K), K.nh = last ? from : K.nh;
  };
  // Crowded families: took counts by node the likely rows that it has been given, each as probability x overlap, PU for
  // 100 residues. Where both ends are well fed a further row is worth less and a rival is not laid.
  static std::vector<uint32_t> took;
  if (!round) took = MANY;
  took.resize(MANY.size());
  // pu.fed: ln of the rows from which a node is well fed; pu.mob: worth lost for each further unit of that ln.
  const float fed = P("pu.fed", 5.4), mob = P("pu.mob", 16), unit_ = PU / 100.f;
  // Scores the pairs head .. head + m of ask (m <= 16): features and first score of the best path, the ln odds that its
  // line is worth laying, then the moving thresholds; pairs that pass go to q.
  auto score = [&](int m) {
    const __mmask16 in = first(m);
    VI p[4], z[4];
    rows4(ask + head, p);
    rows4(also + head, z);
    head += m;
    for (int g = 0; g < 16; g++) line_ahead(&T[ask[head + g].j]);
    // The chains are ordered x < y and the steps with them. met: the row that the pair has, with the bit RIVAL if the
    // path challenges it, or -1 if the mark in Per does not name this x.
    const __mmask16 up = _mm512_cmpgt_epi32_mask(p[1], p[0]);
    const VI to = _mm512_and_si512(p[2], vi(RIVAL - 1)), x = lesser(p[0], p[1]), y = greater(p[0], p[1]),
             k = _mm512_mask_blend_epi32(up, p[3], to), j = _mm512_mask_blend_epi32(up, to, p[3]),
             met = _mm512_mask_ternarylogic_epi32(
                 vi(-1), _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(_mm512_and_si512(z[0], vi(MARK)), 1), p[0]), z[1],
                 _mm512_and_si512(p[2], vi(RIVAL)), 0xee);
    const Edge* e = T.p;
    VI c[4], d[4];
    four(e, k, c);
    four(e, j, d);
    // ov: the overlap of the two stretches on the middle chain.
    const VI su = c[0], sv = d[0], lo = greater(vlow(su), vlow(sv)), hi = lesser(vhigh(su), vhigh(sv)),
             ov = sub(hi, lo);
    const VF u = as_f(c[1]), v = as_f(d[1]);
    Sheet f;
    f.clear();
    const Ends ends(x, y);
    pair_feats(ends, f);
    const VF lov = vln(vf(ov));
    const VI by = vi(255), both_ = _mm512_min_epu8(c[3], d[3]);
    f.put(F_MN, lesser(u, v));
    f.put(F_MX, greater(u, v));
    f.put(F_LOV, lov);
    f.put(F_OVS, vf(ov) / vf(greater(sub(vhigh(su), vlow(su)), sub(vhigh(sv), vlow(sv)))));
    const VF lnp = vln(vf(z[3])), lsum = vln(as_f(z[2]));
    f.put(F_LNP, lnp);
    // weights moved from tau to zero; at least .3
    f.put(F_LSUM, vln(greater(_mm512_fmadd_ps(vf(z[3]), vf(tau - zero), as_f(z[2])), vf(.3f))));
    f.put(F_RND, vf(round > 0));
    f.put(F_SRC, vf(1));
    const VF s = f.eval(M_PATH);  // the first score of the new row
    f.put(F_S0, s);
    // Inputs of the odds (odds_of): lesser and greater score of the best path (up to 3 and 4), ln of the number of
    // paths and of their weights, likeness, ln of the lesser family, the constant (added elsewhere), ln of the pairs
    // that will fit over the shorter unit.
    const VF fa = family(node_of(ends.a[3], c[2])), fb = family(node_of(ends.b[3], d[2])),
             by6[8] = {lesser(lesser(u, v), vf(3)),
                       lesser(greater(u, v), vf(4)),
                       lnp,
                       lsum,
                       of_bytes(F_ID, _mm512_and_si512(both_, by)),
                       lesser(fa, fb),
                       vf(0),
                       lov + vf(sub(add(_mm512_and_si512(c[1], by), _mm512_and_si512(d[1], by)),
                                    add(_mm512_and_si512(_mm512_srli_epi32(both_, 8), by), vi(400)))) *
                                 vf(1.f / GOT)};
    VF odd = vf(-gate);  // ln odds without the constant gw[6], less gate
    for (int g : {0, 1, 2, 3, 4, 5, 7}) odd = _mm512_fmadd_ps(vf(gw[g]), by6[g], odd);
    const __mmask16 old = _mm512_cmpge_epi32_mask(met, vi(0)), rivals = _mm512_cmpge_epi32_mask(met, vi(RIVAL));
    odd = _mm512_mask_sub_ps(odd, old, odd, vf(second));  // a pair that has a row must pass `second` more
    // A path goes on if odd is 0 or more, a rival if its score is rlow or more; both need a score of `low` or more.
    __mmask16 go = from_on(from_on(in & ~rivals, odd, 0) | from_on(in & rivals, s, rlow), s, low);
    {
      const VI na = node_of(ends.a[3], c[2]), nb = node_of(ends.b[3], d[2]);
      // ln(1 + rows given) of the less fed end
      const VF has_ = lnq(vf(lesser(pick(took.data(), na), pick(took.data(), nb))) * vf(1.f / PU) + vf(1));
      // worth: a soft minimum of odd and level, adjusted by marked() with the larger family, less what well fed ends
      // cost.
      const VF t = vf(level) - odd,
               worth = marked(lesser(odd, vf(level)) - vln(vf(1) + exq(lesser(t, -t))), greater(fa, fb)) -
                       vf(mob) * greater(has_ - vf(fed), vf(0));
      // gain: ln of the fitting pairs that a rival promises over those that the row of its pair has.
      const VF gain = lov + vf(sub(add(_mm512_and_si512(c[1], by), _mm512_and_si512(d[1], by)),
                                   add(_mm512_srli_epi32(z[0], IB), vi(400)))) *
                                vf(1.f / GOT);
      // p: probability from the full odds; dear: weight of the row
      const VF p = vsigm(odd + vf(gate + gw[6])), dear = vf(c0) + p * (vf(c1) + vf(c2) * vf(ov));
      // own: pairs that are written, with room of their own
      const __mmask16 all = go & ~rivals, own = ASKED ? all & written(x, y) : 0;
      go = buy.pass(worth, all & ~own, _mm512_cvtps_epi32(dear)) | (own ? mine.pass(worth, own, vi(Bar::ONE)) : 0) |
           // A rival between well fed ends gets the lowest value, so it does not pass.
           dare.pass(_mm512_mask_mov_ps(gain, from_on(rivals, has_, fed), vf(dare.low)), go & rivals, vi(Bar::ONE));
      // Pairs without a row that a threshold has stopped are counted as left out.
      if (uint32_t g = all & ~go & ~old) {
        alignas(64) int32_t a[16], b[16];
        put(a, x);
        put(b, y);
        for (; g; g &= g - 1) left(a[__builtin_ctz(g)], b[__builtin_ctz(g)]);
      }
      alignas(64) uint32_t u3[3][16];
      put(u3[0], na);
      put(u3[1], nb);
      put(u3[2], _mm512_cvtps_epi32(p * vf(ov) * vf(unit_)));
      // The new rows count at once for both of their nodes.
      for (uint32_t g = go & ~old; g; g &= g - 1) {
        const int j = __builtin_ctz(g);
        took[u3[0][j]] += u3[2][j];
        took[u3[1][j]] += u3[2][j];
      }
    }
    for (int g = 0; g < QX; g++) squeeze(q[g] + nq, go, f.x[col(g)]);
    squeeze(q[QX] + nq, go, x);
    squeeze(q[QY] + nq, go, y);
    squeeze(q[QK] + nq, go, k);
    squeeze(q[QJ] + nq, go, j);
    squeeze(q[QS] + nq, go, s);
    squeeze(q[QH] + nq, go, met);
    nq += __builtin_popcount(go);
    if (nq >= WAIT) lines(16);
  };
  // part: `share` in 16-bit fixed point; few: least - 1; sp_at: order that gathers dwords of To.
  const VI part = vi((int)(share * 65536)), few = vi(least - 1),
           sp_at = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
  // Second buffer for jj and jk: the places of the next chain are prepared while the current one is worked on.
  std::vector<uint32_t, Raw<uint32_t>> mem2(most + 32);
  uint32_t *jj2 = mem2.data(), *jk2 = jj2 + most / 2;
  int nj2 = 0, x2 = 0;
  // For the first chain from x on that has steps (left in x2): fills jj2, jk2 with the groups of sixteen list places
  // that its steps lead on to (nj2 groups; layout at the main loop), and prefetches the records of had of that chain.
  auto places = [&](int x) {
    uint32_t *jj = jj2, *jk = jk2;
    int nj = 0;
    while (x < n && rv[x] == rv[x + 1]) x++;
    if (x < n)
#if SS_NARROW
      for (uint32_t k = rv[x]; k < rv[x + 1]; k++)
        // lo: a list is read from the start of its cache line (four entries), so the first group may skip up to three
        // lanes.
        for (uint32_t lo = T[k].at & 3 * (T[k].at < T[k].end), j = T[k].at - lo, c;; j += 128, lo = 0) {
          const v8::Y by = _mm256_slli_epi32(v8::iota(), 4);
          c = T[k].end - j;
          v8::st(jj + nj, v8::any(v8::add(v8::all(j >> 2 | (~T[k].info >> 30 << 31)), _mm256_slli_epi32(v8::iota(), 2)),
                                  _mm256_slli_epi32(v8::least(v8::sub(v8::all(c), by), v8::all(16)), IB + 2)));
          jj[nj] |= lo << IB;
          v8::st(jk + nj, v8::all(k));
          c = (c + 15) >> 4;
          nj += std::min(c, 8u);
          if (__builtin_expect(c <= 8, 1)) break;
        }
#else
      for (uint32_t k = rv[x]; k < rv[x + 1]; k++)
        // lo: a list is read from the start of its cache line (four entries), so the first group may skip up to three
        // lanes.
        for (uint32_t lo = T[k].at & 3 * (T[k].at < T[k].end), j = T[k].at - lo, c;; j += 256, lo = 0) {
          const VI by = _mm512_slli_epi32(LANE, 4);
          c = T[k].end - j;
          put(jj + nj, _mm512_ternarylogic_epi32(add(vi(j >> 2 | (~T[k].info >> 30 << 31)), _mm512_slli_epi32(LANE, 2)),
                                                 _mm512_slli_epi32(lesser(sub(vi(c), by), vi(16)), IB + 2),
                                                 _mm512_zextsi128_si512(_mm_cvtsi32_si128(lo << IB)), 0xfe));
          put(jk + nj, vi(k));
          c = (c + 15) >> 4;
          nj += std::min(c, 16u);
          if (__builtin_expect(c <= 16, 1)) break;
        }
#endif
    put(jj + nj, vi(0));
    nj2 = nj;
    x2 = x;
    for (int g = 0; g <= round; g++) {
      const Kept::Had* h = had + K.all[g][x];
      for (int t : {0, 4, 8, 12, 16, 20}) line_ahead(h + t);
    }
  };
  places(0);
  const int burst = n > P("wk.burst", 12000) ? 7 : -1;  // mask: prefetch every eighth list, above wk.burst chains
  // Length of a stretch from | to << 16 by a signed 16-bit product: as span(), but wrong for stretches beyond residue
  // 32,768, which lose their paths.
  auto len = [](VI x) { return _mm512_madd_epi16(x, vi(0x1ffff)); };
  // Step 5, the main loop: all paths from chain x over its steps. Where G.some() holds, only the
  // chains before G.n0 start paths.
  for (int x = 0, nx = G.some() ? G.n0 : n; x < nx; x++) {
    // Every 64 chains the thresholds are set anew, from what has passed so far and the share of list places still to
    // come.
    if (x % 64 == 63) {
      const double by = (buy.went + dare.went + 1.) / (laid + nq + 1.), rest = (seen_[nx] - seen_[x]) / (seen_[x] + 1);
      buy.set(rows * buy.mean() * by, rest);
      dare.set(tries * by, rest);
      if (const double had = mine.went + mine.held; ASKED)
        mine.set(asked * std::max(by, 1.), std::min(rest, (asked - had) / (had + 1)));
    }
    if (rv[x] == rv[x + 1]) continue;
    if (NL >= CAPL) {
      undone.from(x, nx);
      break;
    }
    B[x].mark = DONE;
    // The rows that x has from all rounds are entered in B: a first or weak entry is overwritten; sure rows are merged
    // into a hull of their stretches, and the row with the greater mark is kept.
    for (int g = 0; g <= round; g++)
      for (uint32_t k = K.all[g][x], e = K.all[g][x + 1]; k < e; k++) {
        const Kept::Had& h = had[k];
        Per& b = B[(h.y & MARK) >> 1];
        // was == 1: a sure row of this x is entered already
        const uint32_t sure = h.y & 1, was = (b.mark & MARK) - 2 * x, mark = (h.y & ~MARK) | (2 * x + sure);
        // Widens the stretch a (from | to << 16) to hold z too.
        auto hull = [](uint32_t& a, uint32_t z) {
          a = std::min(a & 0xffff, z & 0xffff) | std::max(a >> 16, z >> 16) << 16;
        };
        if (__builtin_expect(was != 1, 1)) b.mark = mark, b.row = h.row, b.hx = h.sx, b.hy = h.sy;
        else if (sure) {
          hull(b.hx, h.sx);
          hull(b.hy, h.sy);
          if (mark > b.mark) b.mark = mark, b.row = h.row;
        }
      }
    // jj: sixteen places of a list from the start of a cache line: number of that line | first lane << IB | lanes << IB
    // + 2 | only new steps count << 31 (set where the step that leads there is not new). jk: that step.
    int np = 0, ng = 0, nk = 0, nj = 0, ns = 0;
    nj = nj2;
    std::swap(jj, jj2);
    std::swap(jk, jk2);
    const To* to = list.p;
    const Edge* step = T.p;
    // Prefetches the four cache lines of group i.
    auto ahead = [&](int i) {
      for (int g : {0, 4, 8, 12}) line_ahead(to + 4 * (jj[i] & MARK) + g);
    };
    for (int i = 0; i < 6; i++) ahead(i);
// The same on 256 bits: eight places come in the order 0 2 4 6 1 3 5 7; record k of eight lies at k % 4 * 2 + k / 4.
#if SS_NARROW
    static constexpr struct Tab {
      uint16_t in[256];

      // in[k], k = jj[i] >> IB: mask of the lanes k % 4 .. min(k % 128 / 4, 16) - 1, the places of a group of sixteen
      // that count.
      constexpr Tab() : in() {
        for (int k = 0; k < 256; k++) in[k] = (1 << std::min(k % 128 / 4, 16)) - 1 >> k % 4 << k % 4;
      }
    } tab;

    {
      // Thresholds as vectors: few = least - 1 residues; alike = `same` with 15 fractional bits; part = `share` with
      // 16.
      const v8::Y few = v8::all(least - 1), alike = v8::all(int(same * 32768)), part = v8::all((int)(share * 65536));
      const __m256 two = _mm256_set1_ps(both);
      {
        using v8::Y, v8::ld, v8::st, v8::all, v8::bc, v8::nil, v8::iota, v8::add, v8::sub, v8::most, v8::least,
            v8::both, v8::any, v8::but, v8::over, v8::same, v8::bits, v8::real, v8::close, v8::by;
        // Length to - from of a stretch held as from | to << 16 (signed words).
        auto len = [](Y x) { return _mm256_madd_epi16(x, all(0x1ffff)); };
        // Intersection of two stretches: the greater start in the low word, the lesser end in the high word.
        auto common = [](Y a, Y b) { return _mm256_blend_epi16(_mm256_max_epu16(a, b), _mm256_min_epu16(a, b), 0xaa); };
        auto f = [](float x) { return _mm256_set1_ps(x); };
        // First pass. Entry i joins a step x - middle (step[jk[i]]) with sixteen places of the middle's list. A place
        // passes if it is new where bit 31 of jj[i] asks for that, if its score makes up what e.s lacks to `both`, and
        // if the two stretches share at least `least` residues of the middle and more than `share` of the shorter
        // stretch.
        for (int i = 0; i < nj; i++) {
          // The first cache lines of the groups 6 to 13 entries ahead are prefetched in bursts.
          if (!(i & burst))
            for (int g = i + 6; g < i + 14; g++) line_ahead(to + 4 * (jj[g] & MARK));
          const Edge& e = step[jk[i]];
          const char* p = (const char*)(to + 4 * (jj[i] & MARK));
          ahead(i + 6);
          // old: the sign bit where places that are not new may pass too; at: index in `to` of the first of the sixteen
          // places; need: the least score of a place in steps of 1/SU, held to 0 .. SQ + 1, at bit YB, with the sign
          // bit set.
          const Y j = bc(jj + i), k = bc(jk + i), u = bc(&e.sp), lu = len(u), old = but(all(INT32_MIN), j),
                  at = _mm256_srli_epi32(_mm256_slli_epi32(j, 8), 6),
                  need = add(
                      _mm256_slli_epi32(
                          least(
                              most(_mm256_cvttps_epi32(_mm256_fnmadd_ps(_mm256_broadcast_ss(&e.s), f(SU), two)), nil()),
                              all(SQ + 1)),
                          YB),
                      all(INT32_MIN));
          // Tests eight places (128 bytes at p). The answer is the sign bit of each lane; the lanes hold the places in
          // the order 0 2 4 6 1 3 5 7.
          auto eight = [&](const char* p) {
            const Y a = _mm256_unpacklo_epi32(ld(p), ld(p + 32)), b = _mm256_unpacklo_epi32(ld(p + 64), ld(p + 96)),
                    w = any(_mm256_unpacklo_epi64(a, b), old), v = _mm256_unpackhi_epi64(a, b);
            return both(but(w, over(need, w)),
                        over(len(common(u, v)), most(few, _mm256_mulhi_epu16(least(lu, len(v)), part))));
          };
          // The sixteen sign bits, put back into the order of the places and limited to the lanes that count.
          const uint32_t z = _mm256_movemask_epi8(_mm256_packs_epi32(eight(p), eight(p + 128))),
                         m = (z >> 1 & 0x5555 | z >> 16 & 0xaaaa) & tab.in[jj[i] >> IB];
          // The places that passed (index in `to`) and their step are appended to pj and pk, eight lanes at a time.
          st(pj + np, add(close(m & 255), at));
          st(pk + np, k);
          np += __builtin_popcount(m & 255);
          st(pj + np, add(close(m >> 8), add(at, all(8))));
          st(pk + np, k);
          np += __builtin_popcount(m >> 8);
        }
        st(pj + np, nil());  // zeros behind the end, for the last vector of eight
        st(pk + np, nil());
        places(x + 1);
        int pf = 0;
        // The four dwords of every place that passed, transposed: py the chain y, key the first dword, pw the stretch
        // on the middle, pv the stretch on y, pj the place in T | share << IB.
        for (int i = 0; i < np; i += 8) {
          Y v[4];
          four8([&](int k) { return to + pj[i + k]; }, v);
          st(py + i, both(v[0], all((1 << YB) - 1)));
          st(key + i, v[0]);
          st(pw + i, v[1]);
          st(pv + i, v[2]);
          st(pj + i, v[3]);
        }
        // Second pass, eight paths x - middle - y at a time: u = the first four dwords of the step from x (Edge), v =
        // the place, h = the first four dwords of what is known of y (Per). It decides which paths stay and writes a
        // record of four dwords for each.
        for (int i = 0; i < np; i += 8) {
          const Y y = ld(py + i), v[4] = {ld(key + i), ld(pw + i), ld(pv + i), ld(pj + i)};
          Y u[4], h[4];
          four8([&](int k) { return step + pk[i + k]; }, u);
          four8([&](int k) { return B.data() + py[i + k]; }, h);
          {
            // One group of jj2 (the lists that the next chain will scan) is prefetched in each turn: four cache lines.
            const To* z = to + 4 * (jj2[pf] & MARK);
            pf += pf < nj2;
            for (int t : {0, 4, 8, 12}) __builtin_prefetch(z + t, 0, 1);
          }
          // t: the residues of the middle that both steps cover, ov their number; p, r: t carried over to the numbering
          // of x and of y by the offsets between the ends of the stretches.
          const Y t = common(u[0], v[1]), ov = len(t), p = _mm256_add_epi16(t, _mm256_sub_epi16(u[2], u[0])),
                  r = _mm256_add_epi16(t, _mm256_sub_epi16(v[2], v[1]));
          // Swaps the two words of every dword.
          auto turn = [](Y b) {
            return _mm256_shuffle_epi8(b, _mm256_setr_epi32(0x01000302, 0x05040706, 0x09080b0a, 0x0d0c0f0e, 0x01000302,
                                                            0x05040706, 0x09080b0a, 0x0d0c0f0e));
          };
          // Low word: residues that stretch a lacks to lie wholly behind b; high word: to lie wholly before b.
          auto into = [&](Y a, Y b) {
            b = turn(b);
            return _mm256_blend_epi16(_mm256_subs_epu16(b, a), _mm256_subs_epu16(a, b), 0xaa);
          };
          // True where a and b share less than `same` of the shorter of the two.
          auto under = [&](Y a, Y b) {
            return over(_mm256_madd_epi16(least(len(a), len(b)), alike), _mm256_slli_epi32(len(common(a, b)), 15));
          };
          // lack: the greater lack of the two chains; mark: what B holds on y as seen from x (2 x + 1, 2 x, DONE).
          const Y lack = _mm256_max_epu16(into(p, h[0]), into(r, h[1])), mark = both(h[2], all(MARK));
          // ln(ov) with the arithmetic of vln(): polynomial LOG2_T5 on the mantissa, plus the exponent, times LN2.
          __m256 man, ex;
          ss_split8(real(ov), man, ex);
          man = man - f(1);
          __m256 lg = f(LOG2_T5[5]);
          V8_ALL (g, 5) lg = _mm256_fmadd_ps(lg, man, f(LOG2_T5[4 - g]));
          // fit: GOT x ln of the pairs that are expected to fit = shared residues x the fitting shares of both steps
          // (last byte of the step's s, top byte of the place's last dword).
          const __m256 fit = _mm256_fmadd_ps(f(GOT), _mm256_fmadd_ps(lg, man, ex) * f(LN2),
                                             real(add(both(u[1], all(255)), _mm256_srli_epi32(v[3], IB))));
          // A sure row (mark 2 x + 1) bars a path unless that lies before or behind its hull in both chains, up to an
          // overlap of a quarter of ov; a weak row (mark 2 x) bars a path whose stretches on x and on y both share at
          // least `same` with those of the row.
          const Y barred =
              any(both(same(mark, all(2 * x + 1)),
                       over(_mm256_srli_epi32(_mm256_min_epu16(lack, turn(lack)), 16), _mm256_srli_epi32(ov, 2))),
                  but(same(mark, all(2 * x)), any(under(h[0], u[2]), under(h[1], v[2]))));
          // Paths to chains marked DONE go; a barred path stays only if its fit reaches that of the row plus `more`.
          unsigned m = first(std::min(np - i, 8)) &
                       ~bits(any(same(mark, all(DONE)),
                                 both(barred, _mm256_castps_si256(_mm256_cmp_ps(
                                                  fit, real(_mm256_srli_epi32(h[2], IB)) + f(more), _CMP_LT_OQ)))));
          if (!inside) m &= mask_bits(across(vi(x), _mm512_inserti64x4(_mm512_castsi256_si512(y), y, 1)));
          // mn: the lesser score of the two steps (that of the place is q / SU + tau); e: the weight of the path,
          // min(mn, 6) - tau + 1; me: the complement of the path's index, so that of equal fits the earlier path wins.
          const __m256 mn = _mm256_min_ps(_mm256_castsi256_ps(u[1]),
                                          real(both(_mm256_srli_epi32(v[0], YB), all(SQ))) * f(1.f / SU) + f(tau));
          const Y e = _mm256_castps_si256(_mm256_min_ps(mn, f(6)) - f(tau) + f(1)), me = sub(all(~i), iota()),
                  g = _mm256_castps_si256(fit), a = _mm256_unpacklo_epi32(e, y), b = _mm256_unpackhi_epi32(e, y),
                  c = _mm256_unpacklo_epi32(me, g), d = _mm256_unpackhi_epi32(me, g);
          // Records (weight, y, ~index, fit) go to rec; record k of eight lies at slot k % 4 * 2 + k / 4.
          uint32_t* o = rec + 4 * i;
          st(o, _mm256_unpacklo_epi64(a, c));
          st(o + 8, _mm256_unpackhi_epi64(a, c));
          st(o + 16, _mm256_unpacklo_epi64(b, d));
          st(o + 24, _mm256_unpackhi_epi64(b, d));
          st(pk + i, any(ld(pk + i), both(barred, all(RIVAL))));  // barred paths carry the flag RIVAL
          // pv collects the offsets in rec of the records that stay (nk never passes i, so nothing unread is
          // overwritten).
          st(pv + nk, by(add(all(4 * i), _mm256_setr_epi32(0, 8, 16, 24, 4, 12, 20, 28)), close(m)));
          nk += __builtin_popcount(m);
        }
      }
    }
#else
    // all: the bytes 0 .. 255, source of the path codes below. in[k], k = jj[i] >> IB: mask of the lanes k % 4 .. min(k
    // % 128 / 4, 16) - 1, the places of a group of sixteen that count.
    static constexpr struct Tab {
      alignas(64) uint8_t all[256];
      uint16_t in[256];

      constexpr Tab() : all(), in() {
        for (int k = 0; k < 256; k++) all[k] = k, in[k] = (1 << std::min(k % 128 / 4, 16)) - 1 >> k % 4 << k % 4;
      }
    } tab;

    uint8_t* cd = (uint8_t*)pv;  // a byte a path: lane | (entry with hits, modulo 16) << 4
    uint16_t* hit = (uint16_t*)pw;  // a mask of passing lanes for every entry
    // First pass. Entry i joins a step x - middle (step[jk[i]]) with sixteen places of the middle's list. A place
    // passes if it is new where bit 31 of jj[i] asks for that, if its score makes up what the step's s lacks to `both`,
    // and if the stretches on the middle share more than `few` residues and more than `part` of the shorter one.
    for (int i = 0; i < nj; i++) {
      const To* p = to + 4 * (jj[i] & MARK);  // four places a cache line
      // The first cache lines of the groups 6 to 13 entries ahead are prefetched in bursts.
      if (!(i & burst))
        for (int g = i + 6; g < i + 14; g++) line_ahead(to + 4 * (jj[g] & MARK));
      const uint32_t k = jk[i];
      const VI u = spread(step[k].sp), only = _mm512_and_si512(spread(jj[i]), vi(INT32_MIN));
      const __mmask16 in = tab.in[jj[i] >> IB];
      ahead(i + 6);
      // Of the sixteen places: w = the first dwords (chain, score, new), v = the stretches on the middle.
      const VI a = _mm512_permutex2var_epi32(vi(p), sp_at, vi(p + 4)),
               b = _mm512_permutex2var_epi32(vi(p + 8), sp_at, vi(p + 12)), v = _mm512_shuffle_i32x4(a, b, 0xee);
      const VI w = _mm512_shuffle_i32x4(a, b, 0x44),
               // least score of a place, in steps of 1/SU
               need = _mm512_cvttps_epi32(_mm512_fnmadd_ps(vf(step[k].s), vf(SU), vf(both)));
      const __mmask16 m = _mm512_mask_cmpgt_epi32_mask(
          _mm512_mask_cmpge_epi32_mask(_mm512_mask_cmpge_epu32_mask(in, w, only), _mm512_srli_epi32(add(w, w), YB + 1),
                                       need),
          len(common(u, v)), greater(few, _mm512_mulhi_epu16(lesser(len(u), len(v)), part)));
      hit[i] = m;
    }
    // Entries without a hit are dropped: hit, jj and jk close up; jj now holds the index in `to` of the first place.
    for (int i = 0; i < nj; i += 16) {
      const __m256i h = _mm256_loadu_si256((__m256i*)(hit + i));
      const __mmask16 m = _mm256_mask_test_epi16_mask(first(std::min(nj - i, 16)), h, h);
      _mm256_storeu_si256((__m256i*)(hit + ns), _mm256_maskz_compress_epi16(m, h));
      squeeze(jj + ns, m, _mm512_slli_epi32(_mm512_and_si512(vi(jj + i), vi(MARK)), 2));
      squeeze(jk + ns, m, vi(jk + i));
      ns += __builtin_popcount(m);
    }
    put(jj + ns, vi(0));
    put(jk + ns, vi(0));
    memset(hit + ns, 0, 8);
    // The masks of four entries at a time are expanded to one code byte for each path.
    for (int i = 0; i < ns; i += 4) {
      uint64_t m;
      memcpy(&m, hit + i, 8);
      put(cd + np, _mm512_maskz_compress_epi8(m, vi(tab.all + uint8_t(i << 4))));
      np += __builtin_popcountll(m);
    }
    memset(cd + np, 0, 32);
    // The codes are turned into place (pj) and step (pk). Every entry left has a hit, so sixteen paths span at most
    // sixteen entries from s on and four bits name the entry; s then moves to the entry of the next vector's first
    // path.
    for (int i = 0, s = 0; i < np; i += 16) {
      const VI c = _mm512_cvtepu8_epi32(_mm_loadu_si128((__m128i*)(cd + i))), at = sub(_mm512_srli_epi32(c, 4), vi(s));
      put(pj + i, add(_mm512_permutexvar_epi32(at, vi(jj + s)), _mm512_and_si512(c, vi(15))));
      put(pk + i, _mm512_permutexvar_epi32(at, vi(jk + s)));
      s += ((cd[i + 16] >> 4) - s - 1 & 15) + 1;
    }
    places(x + 1);
    int pf = 0;
    // The four dwords of every place that passed, transposed: py the chain y, key the first dword, pw the stretch on
    // the middle, pv the stretch on y, pj the place in T | share << IB.
    for (int i = 0; i < np; i += 16) {
      VI v[4];
      four(list.p, pj + i, v);
      put(py + i, _mm512_and_si512(v[0], vi((1 << YB) - 1)));
      put(key + i, v[0]);
      put(pw + i, v[1]);
      put(pv + i, v[2]);
      put(pj + i, v[3]);
    }
    // Second pass, sixteen paths x - middle - y at a time: u = the first four dwords of the step from x (Edge), v = the
    // place, h = the first four dwords of what is known of y (Per). It decides which paths stay and writes a record of
    // four dwords for each.
    for (int i = 0; i < np; i += 16) {
      __mmask16 m = first(std::min(np - i, 16));
      const VI k = vi(pk + i), y = vi(py + i), v[4] = {vi(key + i), vi(pw + i), vi(pv + i), vi(pj + i)};
      VI u[4], h[4];
      four(T.p, pk + i, u);
      four(B.data(), py + i, h);
      // Two groups of jj2 (the lists that the next chain will scan) are prefetched in each turn, four cache lines each.
      for (int g = 0; g < 2; g++) {
        const To* z = to + 4 * (jj2[pf] & MARK);
        pf += pf < nj2;
        for (int t : {0, 4, 8, 12}) __builtin_prefetch(z + t, 0, 1);
      }
      // t: the residues of the middle that both steps cover, ov their number; p, r: t carried over to the numbering of
      // x and of y by the offsets between the ends of the stretches.
      const VI t = common(u[0], v[1]), ov = len(t), p = _mm512_add_epi16(t, _mm512_sub_epi16(u[2], u[0])),
               r = _mm512_add_epi16(t, _mm512_sub_epi16(v[2], v[1]));
      // Low word: residues that stretch a lacks to lie wholly behind b; high word: to lie wholly before b.
      auto into = [&](VI a, VI b) {
        b = _mm512_rol_epi32(b, 16);
        return _mm512_mask_subs_epu16(_mm512_subs_epu16(b, a), HI, a, b);
      };
      // Lanes of m where a and b share at least `same` of the shorter of the two (a share with 15 fractional bits).
      auto over = [&](__mmask16 m, VI a, VI b) {
        return _mm512_mask_cmpge_epi32_mask(m, _mm512_slli_epi32(len(common(a, b)), 15),
                                            _mm512_madd_epi16(lesser(len(a), len(b)), vi(int(same * 32768))));
      };
      const VI lack = _mm512_max_epu16(into(p, h[0]), into(r, h[1]));  // the greater lack of the two chains
      // fit: GOT x ln of the pairs that are expected to fit = shared residues x the fitting shares of both steps (last
      // byte of the step's s, top byte of the place's last dword). The best path of a pair is the one with most.
      const VF fit =
          _mm512_fmadd_ps(vf(GOT), vln(vf(ov)), vf(add(_mm512_and_si512(u[1], vi(255)), _mm512_srli_epi32(v[3], IB))));
      const VI mark = _mm512_and_si512(h[2], vi(MARK));  // what B holds on y as seen from x: 2 x + 1, 2 x, DONE
      m = _mm512_mask_cmpneq_epi32_mask(m, mark, vi(DONE));
      if (!inside) m &= across(vi(x), y);
      // A sure row (mark 2 x + 1) bars a path unless that lies before or behind its hull in both chains, up to an
      // overlap of a quarter of ov; a weak row (mark 2 x) bars a path whose stretches on x and on y both share at least
      // `same` with those of the row.
      const __mmask16 barred = _mm512_mask_cmpgt_epi32_mask(_mm512_cmpeq_epi32_mask(mark, vi(2 * x + 1)),
                                                            lesser(vlow(lack), vhigh(lack)), _mm512_srli_epi32(ov, 2)) |
                               over(over(_mm512_cmpeq_epi32_mask(mark, vi(2 * x)), h[0], u[2]), h[1], v[2]);
      // A barred path stays only if its fit reaches that of the row plus `more`.
      m &= ~_mm512_mask_cmp_ps_mask(barred, fit, vf(_mm512_srli_epi32(h[2], IB)) + vf(more), _CMP_LT_OQ);
      // mn: the lesser score of the two steps (that of the place is q / SU + tau); e: the weight of the path, min(mn,
      // 6) - tau + 1; me: the complement of the path's index, so that of equal fits the earlier path wins.
      const VF mn =
          lesser(as_f(u[1]), vf(_mm512_and_si512(_mm512_srli_epi32(v[0], YB), vi(SQ))) * vf(1.f / SU) + vf(tau));
      const VI e = as_i(lesser(mn, vf(6)) - vf(tau) + vf(1)), me = sub(vi(~i), LANE);
      const VI a = _mm512_unpacklo_epi32(e, y), b = _mm512_unpackhi_epi32(e, y),
               c = _mm512_unpacklo_epi32(me, as_i(fit)), d = _mm512_unpackhi_epi32(me, as_i(fit));
      // Records (weight, y, ~index, fit) go to rec; record k of sixteen lies at slot k % 4 * 4 + k / 4.
      uint32_t* o = rec + 4 * i;
      put(o, _mm512_unpacklo_epi64(a, c));
      put(o + 16, _mm512_unpackhi_epi64(a, c));
      put(o + 32, _mm512_unpacklo_epi64(b, d));
      put(o + 48, _mm512_unpackhi_epi64(b, d));
      put(pk + i, _mm512_mask_or_epi32(k, barred, k, vi(RIVAL)));  // barred paths carry the flag RIVAL
      // pv collects the offsets in rec of the records that stay.
      squeeze(pv + nk, m,
              add(vi(4 * i), _mm512_setr_epi32(0, 16, 32, 48, 4, 20, 36, 52, 8, 24, 40, 56, 12, 28, 44, 60)));
      nk += __builtin_popcount(m);
    }
#endif
    np = nk;
    // The records B of the chains with which x2 already has rows are fetched ahead.
    for (int g = 0; g <= round && x2 < n; g++)
      for (uint32_t k = K.all[g][x2], e = K.all[g][x2 + 1]; k < e; k++) line_ahead(&B[(had[k].y & MARK) >> 1]);
    // Every path that stays is added to the record of its y: sum of the weights, number of paths, and the best path as
    // the greatest 64-bit key ~index | fit << 32. got lists the chains y that are met for the first time.
    for (int g = 0; g < np; g++) {
      const uint32_t* o = rec + pv[g];
      Per& b = B[o[1]];
      const __m128i r = _mm_loadu_si128((__m128i*)o), s = _mm_loadu_si128((__m128i*)&b.sum);
      got[ng] = o[1];
      ng += !b.np;
// The key has the bit pattern of a positive double, so a floating-point maximum orders it as the integer one does.
#if SS_NARROW
      _mm_storeu_ps(&b.sum, _mm_blend_ps(_mm_add_ss(_mm_castsi128_ps(_mm_add_epi32(s, _mm_setr_epi32(0, 1, 0, 0))),
                                                    _mm_castsi128_ps(r)),
                                         _mm_castpd_ps(_mm_max_pd(_mm_castsi128_pd(s), _mm_castsi128_pd(r))), 12));
#else
      _mm_storeu_si128(
          (__m128i*)&b.sum,
          _mm_mask_max_epu64(_mm_castps_si128(_mm_add_ss(_mm_castsi128_ps(_mm_add_epi32(s, _mm_setr_epi32(0, 1, 0, 0))),
                                                         _mm_castsi128_ps(r))),
                             2, s, r));
#endif
    }
    // Every chain y that was reached becomes a waiting pair: the chains and the two steps of its best path in ask; mark
    // (8 bytes), sum and number of paths in also. The sums in B are cleared for the next x.
    for (int g = 0; g < ng; g++) {
      const uint32_t y = got[g];
      Per& b = B[y];
      const uint32_t i = ~(uint32_t)b.top;
      Pair& a = ask[tail + g];
      a.x = x;
      a.y = y;
      a.k = pk[i];
      a.j = rv[y] + (pj[i] & MARK);
      _mm_storeu_ps((float*)(also + tail + g),
                    _mm_loadh_pi(_mm_castsi128_ps(_mm_loadl_epi64((__m128i*)&b.mark)), (__m64*)&b.sum));
      memset(&b.sum, 0, 16);
    }
    // Once WAIT pairs wait they are scored sixteen at a time; the rest (fewer than WAIT) moves to the start of the
    // queues.
    if ((tail += ng) < WAIT) continue;
    while (tail - head >= WAIT) score(16);
    for (Pair* a : {ask, also})
      for (int k = 0; k < WAIT; k += 4) put(a + k, vi(a + head + k));
    tail -= head;
    head = 0;
  }
  // After the last x: the pairs that still wait are scored, and the lines that still wait are laid.
  memset(ask + tail, 0, WAIT * sizeof(Pair));
  while (head < tail) score(std::min<size_t>(tail - head, 16));
  while (nq) lines(std::min(nq, 16));
  ASKED -= std::min(ASKED, mine.went);
  buy.held += mine.held;
  buy.went += mine.went;
  if (buy.held)
    limit_note(
        "rows",
        "% of % pairs through third chains got no row: the likeliest, of large families fewer, filled the room for rows (ln.most: more than the list may hold)",
        buy.held, buy.held + buy.went),
        work_left(buy.held / (buy.held + buy.went + 0.));
  if (dare.held)
    limit_note("work",
               "% of % paths did not challenge the row of their pair: those that promise most filled the cap (wk.dare)",
               dare.held, dare.held + dare.went);
  if (NL >= CAPL || no_room)
    limit_note("rows", "the room for rows was full (ln.most a chain): pairs through third chains were lost");
  for (int i = 0; i < n; i++) now[i + 1] = std::max(now[i + 1], now[i]);
  fit_laid(K);
  if (last) K.had.drop(), K.all = {}, RAW.drop();
}

}  // namespace

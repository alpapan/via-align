// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// seedrun.h: the control flow of the seed search, built on the kernels of seedk.h. The result does not depend on the
// number of threads.
// Steps: keypoints of each chain and their tokens (one int8 row per keypoint); tokens sorted into cells of an index;
// every token looks for its best matches in the cells that suit it; the hits of a pair of chains are chained.
// The environment E supplies: n (chains), keys(c), counts(tokens by branch, or more), len(c), kin(c) (chains of one kin
// are not paired), hole(c) (see Costs), spent(kind) (what the keys took is no longer needed), threads(), each(n, chunk,
// fn) (calls fn(from, to, thread) over [0, n) on these), and memory: take(bytes) (64-byte aligned, valid until run()
// ends), cells(bytes) (the same, until spent(3)), grow(k, most, bytes) (the first bytes of array k; grown(k, bytes): it
// grows no more), lend(bytes) (until back(p, bytes); these two serve any thread).

#pragma once
#include "lookk.h"
#include <atomic>
#include <cmath>
#include <mutex>
#include <vector>

namespace seedk {
// Numeric settings of the seed search, supplied by the caller.
struct Par {
  float th0, phi, fewest, deep, rise, w0, go, ge, skip, least, sa, sb, s0, sn;
  int32_t top, look;
  float vw, va, vb, vn, v0, v1, v2, low = 0, cap = 1e9, over = 0, fair = 1, times = 0, most = 1e9;
  double room = 1e18;  // hits that may be kept
};

// What is kept of one part of a chain after its tokens are made. The arrays have one entry per token.
struct Keys {
  int32_t n;  // number of tokens
  const int8_t* tok;  // token rows, TD bytes each
  const int32_t* lin;  // bias of each token
  const uint16_t* key;  // place of each token: residue within the part, 0-based
  const uint8_t* br;  // first branch of each token; FAN: the token is dropped
  uint8_t *look, *wide;  // per-residue bytes of lookk.h
  Keys* more;  // the next part of the same chain, or null
};

// Makes the tokens of several parts at a time, so that weights and code are fetched once. Parts are queued with add()
// while fits() holds and laid one behind the other in the arrays by done().
struct Batch {
  struct Job {
    const uint8_t* z;  // planes of the part
    long ld;  // bytes from one plane to the next
    int L, at;  // residues; first place of the part in the batch arrays
    Keys* to;  // where the result goes
  } job[HELD / 16];

  int n, at;  // jobs queued; places of the arrays taken so far
  alignas(64) int32_t s[HELD], t[HELD], u[HELD], p[HELD], lin[48];
  alignas(64) uint16_t key[HELD], is[HELD / 16];  // key: places of keypoints; is: one bit per place, set there
  alignas(64) uint8_t x[ZG * LD], aa[HELD];
  alignas(64) char y[4 * LD];

  // Places that a part of L residues takes in the arrays: L + GAP, rounded up to a multiple of 16.
  static int span(int L) { return L + GAP + 15 & ~15; }

  bool fits(int L) const { return at + span(L) + 64 <= HELD; }  // 64 places stay spare

  // Queues a part. z: planes as enc.cpp lays them, ld bytes apart; they are read only in done() and must last until
  // then.
  void add(const uint8_t* z, long ld, int L, Keys* o) {
    job[n++] = {z, ld, L, at + 16, o};
    at += span(L);
  }
#if SS_V3
  // 256-bit build. Processes all queued jobs, see the form under #else. The model reads all ZG planes.
  template <class F> void done(const Model& m, const Front& f, F take, uint32_t* count, const Look* look) {
    done<ZG>(m, f, take, count, look);
  }

  // The same steps as the 512-bit form below, on 256-bit vectors; the look bytes are written while the planes are laid.
  template <int G, class F> void done(const Model& m, const Front& f, F take, uint32_t* count, const Look* look) {
    int k = 0;
    const Rows o{x, aa, is, s, t, u, p};
    uint8_t *lk = nullptr, *wd = nullptr;
    const uint8_t* let;
    // Called by lay() for the places from i on: writes their look bytes (LB per residue) and wide bytes (LN per
    // residue), unless lk is null.
    auto see = [&](long i, const Y* z) __attribute__((always_inline)) {
      if (lk)
        __builtin_prefetch(lk + LB * i + 256, 1),
            look->eight<G>(z, let + i, lk + LB * i, (__builtin_prefetch(wd + LN * i + 512, 1),
                           __builtin_prefetch(wd + LN * i + 576, 1), wd + LN * i));
    };
    if (!*aa) lay<G>(m, f, o, x, 0, 0, 16, see);
    for (int j = 0; j < n; j++) {
      const Job& c = job[j];
      const Rows r{x + 4 * c.at, aa + c.at, is + c.at / 16, s, t, u, p};
      lk = c.to->look, wd = c.to->wide, let = r.aa;
      lay<G>(m, f, r, c.z, c.ld, c.L, span(c.L), see);
      k += c.to->n = keypoints(m, f, r, c.L);
      look->ends(c.L, lk, wd);
    }
    int8_t* tok = (int8_t*)take((k + TT) * TD + 7 * k);
    int32_t* bias = (int32_t*)(tok + (k + TT) * TD);
    uint16_t* place = (uint16_t*)(bias + k);
    uint8_t *br = (uint8_t*)(place + k), *b = (uint8_t*)s;
    memset(is + at / 16 + 1, 0, 8);
    // The bit mask of keypoints becomes the list key[] of their places, 64 places per round.
    for (int i = 0, j = 0; j < k; i += 4) {
      uint64_t w;
      memcpy(&w, is + i, 8);
      for (; w; w &= w - 1) key[j++] = 16 * i + __builtin_ctzll(w);
    }
    yst(key + k, _mm256_set1_epi16(16));
    for (int i = 0; i < k; i += TT) {
      SK_ALL (v, 4) __builtin_prefetch(tok + (i + 16) * TD + 64 * v, 1);
      __builtin_prefetch(bias + i + 16, 1);
      __builtin_prefetch(place + i, 1);
      __builtin_prefetch(br + i, 1);
      tokens<G>(m, f, o, key + i, tok + i * TD, lin);
      branch(m, f, tok + i * TD, lin, bias + i, b + i);
    }
    for (int j = 0, i = 0; j < n; i += job[j++].to->n) {
      Keys& c = *job[j].to;
      c.tok = tok + i * TD;
      c.lin = bias + i;
      c.key = place + i;
      c.br = br + i;
      for (int v = i; v < i + c.n; v += 16)
        yst(place + v, _mm256_sub_epi16(ylu(key + v), _mm256_set1_epi16(job[j].at)));
      int strong = 0;
      // b < FAN marks a strong token. A part with fewer than f.few strong tokens keeps its weak ones.
      for (int v = i; v < i + c.n && strong < f.few; v++) strong += b[v] < FAN;
      if (strong < f.few)
        for (int v = i; v < i + c.n; v++) b[v] &= FAN - 1;
    }
    yst(b + k, _mm256_set1_epi8(FAN));
    // The weak tokens that remain get branch FAN, which make_tokens() drops.
    for (int i = 0; i < k; i += 32) yst(br + i, _mm256_min_epu8(ylu(b + i), _mm256_set1_epi8(FAN)));
    for (int i = 0; i < k; i += 8) {
      uint64_t w;
      memcpy(&w, br + i, 8);
      SK_ALL (v, 8) count[w >> 8 * v & 63]++;
    }
    n = at = 0;
  }
#else
  // Processes all queued jobs: lays their planes, picks keypoints, makes tokens and first branches, fills each job's
  // Keys and empties the queue. take(bytes) returns memory that stays, with 1024 bytes behind it to work in; count[b]
  // is raised by the tokens of branch b (b = FAN: dropped ones); look also writes the look bytes.
  template <class F> void done(const Model& m, const Front& f, F take, uint32_t* count, const Look* look) {
    int k = 0;
    const Rows o{x, aa, is, s, t, u, p};
    const auto put = lay<ZG>;
    const auto make = tokens<ZG>;  // the model reads all ZG planes
    if (!*aa) put(m, f, o, x, 0, 0, 16);  // the 16 spare places in front are filled once and stay
    for (int j = 0; j < n; j++) {
      const Job& c = job[j];
      const Rows r{x + 4 * c.at, aa + c.at, is + c.at / 16, s, t, u, o.p + c.at};
      put(m, f, r, c.z, c.ld, c.L, span(c.L));
      k += c.to->n = keypoints(m, f, r, c.L);
      look->chain(r, c.z + ZG * c.ld, c.L, y, c.to->look, c.to->wide);
    }
    // One block for all tokens of the batch: k + TT rows of TD bytes, then per token a 4-byte bias, a 2-byte place and
    // a 1-byte branch. Branches are first worked out in b, which reuses s.
    int8_t* tok = (int8_t*)take((k + TT) * TD + 7 * k);
    int32_t* bias = (int32_t*)(tok + (k + TT) * TD);
    uint16_t* place = (uint16_t*)(bias + k);
    uint8_t *br = (uint8_t*)(place + k), *b = (uint8_t*)s;
    SK_ALL (v, 16) __builtin_prefetch(tok + 64 * v, 1);
    memset(is + at / 16 + 1, 0, 8);
    V now = count32();
    // The bit mask of keypoints becomes the list key[] of their places, 64 places per round.
    for (int i = 0, j = 0; j < k; i += 4) {
      uint64_t w;
      memcpy(&w, is + i, 8);
      SK_ALL (v, 2) {
        _mm512_storeu_si512(key + j, _mm512_maskz_compress_epi16(w >> 32 * v, now));
        j += __builtin_popcount(w >> 32 * v);
        now = _mm512_add_epi16(now, _mm512_set1_epi16(32));
      }
    }
    // The entries behind the last key name a valid place, since tokens are made in whole rounds.
    _mm512_storeu_si512(key + k, _mm512_set1_epi16(16));
    for (int i = 0, j = 0; j < k; j += 32) {
      SK_ALL (v, 16) __builtin_prefetch(tok + (j + 32) * TD + 64 * v, 1);
      SK_ALL (v, 2) __builtin_prefetch(bias + j + 16 * v, 1);
      __builtin_prefetch(place + j, 1);
      __builtin_prefetch(br + j, 1);
      for (; i < std::min(k, j + 32); i += TT) make(m, f, o, key + i, tok + i * TD, lin + 16 + i - j);
      branch(m, f.weak, tok + j * TD, lin + 16, bias + j, b + j);
    }
    const V fan = _mm512_set1_epi8(FAN);
    // Each job gets its slices of the four arrays; places become relative to the start of its part.
    for (int j = 0, i = 0; j < n; i += job[j++].to->n) {
      Keys& c = *job[j].to;
      c.tok = tok + i * TD;
      c.lin = bias + i;
      c.key = place + i;
      c.br = br + i;
      for (int v = i; v < i + c.n; v += 32)
        _mm512_storeu_si512(place + v, _mm512_sub_epi16(ldu(key + v), _mm512_set1_epi16(job[j].at)));
      // b < FAN marks a strong token. A part with fewer than f.few strong tokens keeps its weak ones.
      int strong = 0;
      for (int v = 0; v < c.n && strong < f.few; v += 64)
        strong += __builtin_popcountll(
            _cvtmask64_u64(_mm512_mask_cmplt_epu8_mask(_bzhi_u64(~0ull, std::min(c.n - v, 64)), ldu(b + i + v), fan)));
      if (strong < f.few)
        for (int v = i; v < i + c.n; v++) b[v] &= FAN - 1;
    }
    // The weak tokens that remain get branch FAN, which make_tokens() drops.
    for (int i = 0; i < k; i += 64)
      _mm512_storeu_si512(br + i, _mm512_mask_min_epu8(fan, _bzhi_u64(~0ull, std::min(k - i, 64)), ldu(b + i), fan));
    for (int i = 0; i < k; i += 8) {
      uint64_t w;
      memcpy(&w, br + i, 8);
      SK_ALL (v, 8) count[w >> 8 * v & 63]++;
    }
    n = at = 0;
  }
#endif
};

// Counts that a search reports to its caller.
struct Tally {
  double tokens;
  // full: cells left unsearched for want of numbers; deep: words of hits that held more than were taken; many: pairs
  // with over MOST hits; lost: pairs that thin() let go.
  int64_t full, deep, many, lost;
  // rise: the most nats that ration() added to a threshold; drawn: draw() left one pair in so many; over: hits in sight
  // over the room for them, as a ratio, at the first look that found too many.
  float rise, drawn, over;
  bool most;
};

// One seed search over the chains of the environment E (see the head of the file). run() performs all steps in order.
template <class E> struct Search {
  const Model& m;
  const Par& P;
  E& e;
  Tally tally{};
  Look look;  // gives the weights of hits (P.w0 is added there)

  // A stretch of a chain, from residue off on, of at most 2^POSB residues, so that a place fits POSB bits.
  struct Part {
    int32_t chain, off;
  };

  std::vector<Part> part;

  // Bump allocator over one stretch of memory, without a bounds check. take() rounds up to whole cache lines and leaves
  // one more line spare.
  struct Pool {
    char *p, *at, *end;

    template <class T> T* take(size_t n) {
      T* q = (T*)at;
      at += (n * sizeof(T) + 127) & ~(size_t)63;
      return q;
    }
  } B, S;  // B: cell arrays; S: tables

  // A Pool of b bytes: from e.take() (lasts until run() ends), or lent from e.lend().
  Pool pool(size_t b, bool lent = false) {
    char* p = (char*)(lent ? e.lend(b) : e.take(b));
    return {p, p, p + b};
  }

  // Gives a lent Pool back.
  void give(Pool& x) {
    if (x.p) e.back(x.p, x.end - x.p);
    x = {};
  }

  int nt = 0, np = 0, threads = 1;  // tokens kept in the cells; parts; threads that share the work
  size_t bound;  // see make_tokens()
  uint64_t* note;  // per slot: bias | (part << POSB | place) << 32
  uint32_t *see, *spot, *at, *size;
  V* cell;  // token rows, 32 bytes per slot
  int bits = 32;  // a waiting record holds the lower part in so many bits, see wait()
#if SS_V3
  s2::Mids mids;
#endif
  Search(const Model& m, const Par& P, E& e) : m(m), P(P), e(e) {}

  // The n tokens whose first branch is b, in the order of the parts: rows, notes, and for each its sub-branch and its
  // number there. `room` is lent.
  struct Branch {
    Pool room;
    V* tok;
    uint64_t* note;
    uint32_t *br, *rank, n;
  } branch[FAN];

  // Who visits a cell. m.cand lists the NC cells that a cell may visit. near: the visiting cells, ordered by the cell
  // that they visit (visits to the own cell last), whence: their places in m.cand. start[d] = visiting cells << 32 |
  // their pairs of tiles, summed over the cells before d; home[c] = pairs of tiles << 32 | first slot of cell c.
  uint64_t *home, *start;
  uint16_t *near, *whence;
  uint32_t most;  // the most pairs of tiles that a list of visitors reads

  // Splits the chains into parts and sorts the tokens into the cells of the index: every token goes from its first
  // branch b to the nearest of the FAN sub-branches. Fills size[c] (tokens of cell c = b * FAN + sub-branch).
  __attribute__((noinline)) void make_tokens() {
    for (int c = 0; c < e.n; c++) {
      // an empty chain still gets one part
      for (int o = 0; o < std::max(e.len(c), 1); o += 1 << POSB) part.push_back({c, o});
    }
    np = part.size();
    const int K = m.h->K;
    S = pool(8 * (K + 64));
    at = S.template take<uint32_t>(K + 1);
    size = S.template take<uint32_t>(K);
#if SS_V3
    mids.open(m, e.take(mids.bytes(K)));
#endif
    uint32_t count[FAN];
    size_t all = 0, slots = 64;
    e.counts(count);
    // Cells take whole tiles. bound: the most bytes that they may need.
    for (int b = 0; b < FAN; b++) all += count[b], slots += (count[b] + TILE * (FAN + 1) - 1) & -TILE;
    bound = slots * (TD + 8 + NC / 8) + 4 * NC * K + 1024;
    threads = std::clamp<size_t>(all / 256, 1, e.threads());  // a thread is worth waking for 256 tokens
    // Groups of `wide` branches, two or more a thread; meanwhile one thread makes the tables.
    int wide = FAN;
    while (threads > 1 && wide > 1 && FAN / wide < 2 * threads) wide /= 2;
    e.each(FAN / wide + 1, threads > 1 ? 1 : 2, [&](int lo, int hi, int) {
      for (int g = lo; g < hi; g++)
        if (g) sort_tokens(count, (g - 1) * wide, g * wide);
        else make_tables();
    });
    e.spent(0);  // the arrays of the keys are no longer needed
    for (const Branch& x : branch) nt += x.n;
    tally.tokens = nt;
  }

  // Opens the look and fills the tables that depend on the model alone.
  void make_tables() {
    const int K = m.h->K;
    looks();
    S = pool(K * (8 * NC + 24) + 4096);  // with size2 and wide2 of find_hits()
    spot = S.template take<uint32_t>(K * NC + NC);
    home = S.template take<uint64_t>(K);
    start = S.template take<uint64_t>(K + 3);
    near = S.template take<uint16_t>(K * NC + 64);
    whence = S.template take<uint16_t>(K * NC);
    // Counting sort of the visits by the cell that is visited.
    static_assert(FAN * FAN * NC <= 1 << 16);
    auto to = [&](int i) { return m.cand[i] == i / NC ? K : m.cand[i]; };
    memset(start, 0, 8 * (K + 3));
    memset(near + K * NC, 0, 128);
    memset(spot + K * NC, 0, 4 * NC);
    for (int i = 0; i < K * NC; i++) start[to(i) + 2]++;
    for (int d = 0; d < K; d++) start[d + 2] += start[d + 1];
    for (int i = 0; i < K * NC; i++) {
      const uint64_t x = start[to(i) + 1]++;
      near[x] = i / NC;
      whence[x] = i;
    }
  }

  // Collects the tokens of the first branches lo to hi - 1 (count[b] or fewer) and finds their cells.
  void sort_tokens(const uint32_t* count, int lo, int hi) {
    for (int b = lo; b < hi; b++) {
      Branch& x = branch[b];
      const size_t k = count[b] + TILE;
      x.room = pool(k * (TD + 16) + 1024, true);
      x.tok = x.room.template take<V>(k / 2);
      x.note = x.room.template take<uint64_t>(k);
      x.br = x.room.template take<uint32_t>(k);
      x.rank = x.room.template take<uint32_t>(k);
      x.n = 0;
    }
    const __m256i under = _mm256_set1_epi8(lo - 1), over = _mm256_set1_epi8(hi);
    for (int c = 0, p = 0; c < e.n; c++) {
      // Prefetch: the Keys record of the chain 8 ahead, the branches of the chain 4 ahead.
      if (c + 8 < e.n) __builtin_prefetch(e.keys(c + 8));
      if (c + 4 < e.n) __builtin_prefetch(e.keys(c + 4)->br);
      // One Keys record per part, in the order of part[]; p is the number of the part.
      for (const Keys* x = e.keys(c); x; x = x->more) {
        const uint32_t p0 = (uint32_t)p++ << POSB;
        for (int o = 0; o < x->n; o += 32) {
          const __m256i y = _mm256_loadu_si256((const __m256i*)(x->br + o));
          for (uint32_t in = _bzhi_u32(_mm256_movemask_epi8(_mm256_and_si256(_mm256_cmpgt_epi8(y, under),
                                                                            _mm256_cmpgt_epi8(over, y))),
                                       std::min(x->n - o, 32));
               in; in &= in - 1) {
            const int i = o + __builtin_ctz(in);
            Branch& to = branch[x->br[i]];
            _mm256_store_si256((__m256i*)to.tok + to.n, _mm256_load_si256((const __m256i*)x->tok + i));
            to.note[to.n++] = (uint32_t)x->lin[i] | uint64_t(p0 + x->key[i]) << 32;
          }
        }
      }
    }
    for (int b = lo; b < hi; b++) {
      const Branch& x = branch[b];
      const int nb = x.n;
#if SS_V3
      mids.fill(m, b);
#endif
      for (int i = 0; i < nb; i += 32) {
#if SS_V3
        (nb - i > 16 ? s2::nearest<2> : s2::nearest<1>)(m, mids, b, (char*)x.tok + TD * size_t(i), nb - i, x.br + i);
#else
        V z[2][NG], n[2];
        SK_ALL (u, 2) {
          V a[8];
          SK_ALL (k, 8) a[k] = x.tok[i / 2 + 8 * u + k];
          turn(a, z[u]);
          SK_ALL (g, NG) z[u][g] = flip(z[u][g]);
        }
        nearest<2>(z, m.c2 + b * FAN * TD, m.b2 + b * FAN, n);
        SK_ALL (u, 2) _mm512_store_si512(x.br + i + 16 * u, n[u]);
#endif
      }
      // Count the tokens of each sub-branch and number each token within its own.
      memset(size + b * FAN, 0, 4 * FAN);
      number(x.br, nb, size + b * FAN, x.rank);
    }
  }

  // Opens the look: base[p] is the offset of the look bytes of part p (less Look::SPARE) from the lowest address lo, in
  // units of 8 bytes. Each chain has LB bytes per residue, with Look::SPARE bytes in front of them.
  void looks() {
    uintptr_t lo = -1, hi = 0;
    size_t all = Look::SPARE;
    uint32_t* base = (uint32_t*)e.take(4 * (size_t)np);
    uint8_t* to = nullptr;
    for (int c = 0; c < e.n; c++) {
      const uintptr_t p = (uintptr_t)e.keys(c)->look;
      lo = std::min(lo, p - Look::SPARE);
      hi = std::max(hi, p + LB * e.len(c));
      all += LB * e.len(c) + Look::SPARE;
    }
    // If the chains' arrays lie 2^35 bytes or more apart, the offsets would not fit: all are copied side by side.
    if (hi - lo >> 35) {
      look.spare(to = (uint8_t*)e.take(all));
      lo = (uintptr_t)to;
      to += Look::SPARE;
    }
    for (int c = 0, p = 0; c < e.n; c++) {
      const uint8_t* x = e.keys(c)->look;
      const int L = e.len(c);
      if (to) {
        memcpy(to, x, LB * L + Look::SPARE);
        x = to;
        to += LB * L + Look::SPARE;
      }
      for (int o = 0; o < std::max(L, 1); o += 1 << POSB) base[p++] = ((uintptr_t)x + LB * o - Look::SPARE - lo) / 8;
    }
    look.begin((void*)lo, base, m.unit(), P.w0, P.low);
  }

  // Copies the tokens of branch b to their cells: cell c begins at slot at[c], a multiple of TILE.
  void fill_cells(int b) {
    Branch& x = branch[b];
    const int nb = x.n;
    const V* tok = x.tok;
    const uint64_t* old = x.note;
    const uint32_t *br = x.br, *first = at + b * FAN, lost = at[m.h->K] + b;  // lost: a slot that no cell takes
    uint32_t* rank = x.rank;
    // The notes of the last tile of a cell are zeroed before it is filled.
    for (int l = 0; l < FAN; l++)
      if (first[l + 1] > first[l]) memset(note + first[l + 1] - TILE, 0, 8 * TILE);
// rank becomes the target slot; entries just behind the last token point to slot `lost`.
#if SS_V3
    for (int i = 0; i < nb; i++) rank[i] += first[br[i]];
    rank[nb] = lost;
#else
    for (int i = 0; i < nb; i += 16)
      _mm512_store_si512(rank + i,
                         _mm512_mask_add_epi32(_mm512_set1_epi32(lost), upto(nb - i), ld(rank + i),
                                               _mm512_permutex2var_epi32(ldu(first), ld(br + i), ldu(first + 16))));
#endif
    // Scatter, two tokens a step: 32 bytes of token and 8 bytes of note each.
    for (int i = 0; i < nb; i += 2) {
      const uint64_t two = both(rank + i), s = (uint32_t)two, t = two >> 32;
      const V y = once(tok[i / 2]);
      __m128 w = _mm_load_ps((const float*)(old + i));
      SS_HOLD(w);
      __builtin_prefetch((__m256i*)cell + s + 2, 1);
      __builtin_prefetch((__m256i*)cell + t + 2, 1);
      __builtin_prefetch(note + s + 8, 1);  // prefetch the next lines of the target cells
      _mm256_store_si256((__m256i*)cell + s, _mm512_castsi512_si256(y));
      _mm256_store_si256((__m256i*)cell + t, _mm512_extracti64x4_epi64(y, 1));
      _mm_storel_pi((__m64*)(note + s), w);
      _mm_storeh_pi((__m64*)(note + t), w);
    }
    give(x.room);
  }

  // Memory that a thread fills from front to back, in lent blocks; it can be set back to an earlier mark.
  struct Store {
    enum { FIRST = 1 << 15, LAST = 1 << 22 };  // bytes of a block; it grows with those before

    struct Mark {
      size_t now;
      char* at;
    };

    std::vector<Pool> block;
    size_t now = 0, all = 0;  // blocks in use; bytes of all blocks
    char *at = nullptr, *end = nullptr;

    // Makes at least b bytes free from `at` on, 64-byte aligned.
    char* room(Search& s, size_t b) {
      at = (char*)((uintptr_t)at + 63 & -64);
      while (size_t(end - at) < b) {
        if (now == block.size()) {
          const size_t n = std::max(b + 63 & -64, std::clamp<size_t>(all / 2 & -64, FIRST, LAST));
          block.push_back(s.pool(n, true));
          all += n;
        }
        at = block[now].p;
        end = block[now++].end;
      }
      return at;
    }

    void back_to(Mark x) {
      now = x.now;
      at = x.at;
      end = now ? block[now - 1].end : nullptr;
    }
  };

  // Hit records are kept by their higher part, on shelves of neighbouring parts: shelf[part] = number of the shelf |
  // place on it << 20; edge[r]: first part of shelf r. A Box holds records that were found in a row, shelf by shelf and
  // else in their order: those of shelf r are at[r] to at[r + 1], from `head` bytes on. A record is lower part | place
  // of the higher part on its shelf << 20 | hit << 32.
  struct Box {
    Box* next;
    uint16_t at[1];
  };

  uint32_t* shelf;
  std::vector<uint32_t> edge;
  int shelves, head, heap;  // heap: records that wait before they are boxed
  Box *boxes = nullptr, **last = &boxes;  // all records that count, in the order of the search
  size_t nr = 0;  // their number

  // Cuts the parts into shelves that get about as many records each: a part meets those before it, so the records up to
  // a part grow with the square of the residues up to it.
  void make_shelves() {
    const int want = std::clamp(np / 16, 1, 1024);
    double all = 1, sum = 0;
    auto len = [&](int c) { return std::min(e.len(part[c].chain) - part[c].off, 1 << POSB); };
    for (int c = 0; c < np; c++) all += len(c);
    shelf = (uint32_t*)e.take(4 * (size_t)np);
    for (int c = 0, mark = -1; c < np; sum += len(c++)) {
      const int r = want * (sum / all) * (sum / all);
      if (r > mark || c - edge.back() >> 12) mark = r, edge.push_back(c);
      shelf[c] = edge.size() - 1 | c - edge.back() << 20;
    }
    shelves = edge.size();
    edge.push_back(np);
    head = offsetof(Box, at) + 2 * (shelves + 1) + 7 & -8;
    heap = std::clamp(32 * shelves, 4096, 32768);
  }

  // The thresholds in force: th on plain scores, least on the weights of the look; lot, fair: see draw().
  struct Bar {
    int th, least;
    uint32_t lot, fair;

    bool operator!=(const Bar& x) const { return th != x.th || least != x.least || lot != x.lot || fair != x.fair; }
  } bar;

  // The search goes in steps: up to SUB tokens of a cell, from token q0 on, against the visitors of the cell. What a
  // step brought: records (got; NONE if the cell has too many visitors), masks that were cut short (deep), and hits
  // that passed the draw, at most P.deep a mask (dense).
  struct Step {
    uint32_t cell, q0, got, deep;
    double dense;
  };

  // Steps in a row that one thread makes: its store stood at `mark` before; first, last: their boxes; lost: part << 32
  // | hits that the draw dropped.
  struct Turn {
    uint32_t from, to;
    int thread = -1;
    bool done = false;
    typename Store::Mark mark;
    Box *first = nullptr, **last;
    std::vector<uint64_t> lost;
  };

  std::vector<Step> step;
  std::vector<uint32_t> gone[2];  // by part: hits, pairs that the draw dropped

#if SS_V3
  std::vector<s2::Span> span;
#endif

  // The visitors of one cell, and the stretches (from, to) of those visitors whose own cell this cell may visit
  // itself.
  struct List {
    uint32_t cell, *slot, n, away, nt, from[NC + 1], to[NC], see[NC];
    Pool room;
#if SS_V3
    s2::Span span;
#endif
  };

  // The results of chains() for one block.
  struct Run {
    Run* next;
    uint32_t x[5 * LANES];
  };

  // What the chaining found for part c: nf pairs, of which ns with one hit are finished (lower part, score and place:
  // three arrays of ns words follow); add[y] took seats of class y, for the classes in the mask `used`.
  struct Got {
    Got* next;
    uint32_t c, nf, ns, used, add[NCLS];
  };

  // The scratch of one thread.
  struct Hand {
    Search& s;
    Look look;
    Tile t;
    Store store;
    Pool fixed{}, room{};  // the arrays of fixed size; those of g
    // met: two arrays of MET words (masks, codes) for each half of a block, then three for spell() (two). up, rec: the
    // higher parts and the records that wait, nw of them; made: records boxed so far.
    uint32_t *met, *two, *up, *count, *tag, *end, *first, *place, twin[NC + 16];
    uint64_t* rec;
    int nw = 0;
    size_t made = 0;
    Turn* turn;
    // The cell at hand: its visitors are list[now], gathered in g; own: place of its first own token among them.
    List list[2] = {{NONE}, {NONE}};
    std::vector<Item> item;
    Guests g{};
    Ahead next;
    uint32_t cell = NONE, now = 0, own, ni;
    V* marked;  // where in g.gone the tile made last has marked the tokens behind its own
    int mid;
    bool quick;
    // Of the step at hand; had, missed: hits of each token so far, and those that the draw dropped.
    uint32_t deep, had[SUB], missed[SUB];
    double dense;
    // Pairs with several hits take seats in blocks of their class: the pairs of LANES lanes (higher part << 32 | lower
    // part), then the rows of hits. A block is named by the place of its first row in buf, of which `top` words are in
    // use. By class: the block that is being filled, the first of those that are free again, the seats taken. whole:
    // class << 32 | block, for the blocks that wait for chains().
    uint32_t *buf, top, filling[NCLS], idle[NCLS] = {}, taken[NCLS] = {};
    std::vector<uint64_t> whole;
    // Results of the chaining by class, in the order of the seats; `read` entries of the first run are used up.
    Run *run[NCLS] = {}, **tail[NCLS];
    size_t read[NCLS] = {}, pairs = 0, many = 0;

    Hand(Search& s) : s(s), look(s.look) {
      const size_t K = s.m.h->K, waits = s.heap + 3 * MET + 128;
      fixed = s.pool(36 * MET + Look::ROOM + 12 * waits + 4 * s.shelves + 8 * s.most + 8 * K + 2048, true);
      // met is aligned to 4 * MET bytes
      met = (uint32_t*)((uintptr_t)fixed.template take<uint32_t>(9 * MET) + 4 * MET - 1 & -(uintptr_t)(4 * MET));
      two = met + 4 * MET;
      look.win = fixed.template take<V>(Look::ROOM / 64);
      rec = fixed.template take<uint64_t>(waits);
      up = fixed.template take<uint32_t>(waits);
      count = fixed.template take<uint32_t>(s.shelves);
      tag = fixed.template take<uint32_t>(s.most + 16);
      end = fixed.template take<uint32_t>(s.most);
      first = fixed.template take<uint32_t>(K + 4);
      place = fixed.template take<uint32_t>(K);
      memset(place, -1, 4 * K);
      for (int y = 0; y < NCLS; y++) tail[y] = run + y;
    }

    // Gives back the scratch of the search for hits.
    void rest() {
      for (Pool* x : {&fixed, &room, &list[0].room, &list[1].room}) s.give(*x);
    }

    // Puts the waiting records into boxes of the turn at hand.
    __attribute__((noinline)) void file() {
      const int R = s.shelves;
      for (int i = 0, n; i < nw; i += n) {
        char* p = store.room(s, s.head + 8 * std::min(nw - i, 512));
        n = std::min<size_t>(nw - i, (store.end - p - s.head) / 8);
        Box* b = (Box*)p;
        uint64_t* to = (uint64_t*)(p + s.head);
        memset(count, 0, 4 * R);
        for (int j = i; j < i + n; j++) count[(up[j] = s.shelf[up[j]]) & 0xfffff]++;
        for (int r = 0, o = 0; r < R; r++) b->at[r] = o, o += count[r], count[r] = b->at[r];
        b->at[R] = n;
        for (int j = i; j < i + n; j++) to[count[up[j] & 0xfffff]++] = rec[j] | up[j] & ~0xfffffu;
        b->next = nullptr;
        *turn->last = b;
        turn->last = &b->next;
        store.at = (char*)(to + n);
      }
      made += nw;
      nw = 0;
    }

    // Limit on crowds of near copies. Once the room for hits is short (lot != 0), a token that has had `fair` hits goes
    // on only with the pairs of parts whose pseudo-random draw is at most `lot`. The draw depends on the pair alone, so
    // the same pairs stay in every cell and keep their hits.
    // Applies the draw to n entries: met[i] is a mask of hits, met[MET + i] its code (see spell); the tokens are those
    // of the step from o on. Clears the bits of pairs that fail, drops empty masks, and returns how many entries stay.
    __attribute__((noinline)) int draw(uint32_t* met, int n, const uint64_t* who, int first, int o) {
// Draw of a pair: (part a xor part b) times the odd constant (sqrt(2) - 1) * 2^32, modulo 2^32; multiples of an
// irrational number spread evenly.
#if SS_V3
      const Y by = v8::all(uint32_t((M_SQRT2 - 1) * 0x1p32) | 1), bar = v8::all(s.bar.lot);
      int k = 0;  // in this form the first token of a mask has the lowest bit
#else
      const V back = _mm512_sub_epi32(_mm512_set1_epi32(31), _mm512_slli_epi32(iota(), 1)),
              by = _mm512_set1_epi32(uint32_t((M_SQRT2 - 1) * 0x1p32) | 1), bar = _mm512_set1_epi32(s.bar.lot);
      int k = 0;  // in this form the first token of a mask has the highest bit
#endif
      for (int i = 0; i < n; i++) {
        uint32_t y = met[i];
        const uint32_t x = met[MET + i];
        // A token past its free hits keeps only the bits whose pair of parts passes the draw (in).
        if ((had[o + (x >> QB)] += __builtin_popcount(y)) > s.bar.fair) {
#if SS_V3
          const Y a = v8::all(who[first + (x >> QB)] >> 32);
          const uint64_t* w = who + ((x & ~(~0u << QB)) >> VB);
          uint32_t in = 0;
          SK_ALL (u, 4) {
            const Y z = _mm256_mullo_epi32(
                _mm256_srli_epi32(_mm256_xor_si256(a, s2::twixt<0xdd>(v8::halves(w + 8 * u, w + 8 * u + 4),
                                                                      v8::halves(w + 8 * u + 2, w + 8 * u + 6))),
                                  POSB),
                by);
            in |= v8::bits(v8::same(_mm256_min_epu32(z, bar), z)) << 8 * u;
          }
#else
          const V a = _mm512_set1_epi32(who[first + (x >> QB)] >> 32);
          const uint64_t* w = who + ((x & ~(~0u << QB)) >> VB);
          uint32_t in = 0;
          SK_ALL (u, 2)
            in = in << 16 |
                 mask_bits(_mm512_cmple_epu32_mask(
                     _mm512_mullo_epi32(
                         _mm512_srli_epi32(
                             _mm512_xor_si512(a, _mm512_permutex2var_epi32(ldu(w + 16 * u), back, ldu(w + 16 * u + 8))),
                             POSB),
                         by),
                     bar));
#endif
          missed[o + (x >> QB)] += __builtin_popcount(y & ~in);
          dense += std::min<float>(__builtin_popcount(y &= in), s.P.deep);
        }
        // Compact the list: an entry whose mask is empty is overwritten by the next.
        met[k] = y;
        met[MET + k] = x;
        k += !!y;
      }
      return k;
    }

    // Turns masks of hits into records. met[i]: hits of one token of the block against WORD consecutive tokens of who;
    // met[MET + i]: number of that token << QB | index << VB of the first of the others. first, nq: the tokens of the
    // block in who; h: the half of the block. Each round takes the two highest bits of every mask (two hits of a token
    // are scored together); after P.deep bits the rest of a mask is dropped, which bounds the cost of crowds of near
    // copies.
    void spell(uint32_t* met, int n, const uint64_t* who, int first, int nq, int h) {
      [[maybe_unused]] const V sign = _mm512_set1_epi32(INT32_MIN);
      uint32_t *const two = this->two, *const one = two + 2 * MET;
      int k1 = 0, k2 = 0;
      const float deep = s.P.deep;
      // Passes the collected codes on: couples in groups of eight (two, two + MET), the remaining couples as singles
      // (one). They are scored again; a heap of waiting records is filed.
      auto weigh = [&] {
        const int k = k2 & -8;
        SK_ALL (u, 2)
          _mm256_storeu_si256((__m256i*)(one + k1), _mm256_load_si256((const __m256i*)(two + u * MET + k))),
              k1 += k2 - k;
        look.lay(first, nq), nw += look.again(two, k, one, k1, s.bits, up + nw, rec + nw);
        if (nw >= s.heap) file();
        k1 = k2 = 0;
      };
      if (s.bar.lot) n = draw(met, n, who, first, FEW * h);
      if (!n) return;
      for (int r = 0; r < deep && n; r += 2) {
#if SS_V3
        if (k2 + n > MET - 16) weigh();
        n = r ? s2::spell<false>(met, n, r + 1 < deep, one, k1, two, k2)
              : s2::spell<true>(met, n, 1 < deep, one, k1, two, k2);
#else
        int left = 0;
        V x1 = ld(met + MET), s1 = ld(met);
        if (k2 + n > MET - 16) weigh();
        for (int i = 0; i < n; i += 16) {
          const __mmask16 in = upto(n - i);
          const V x = x1, q = _mm512_srli_epi32(x, QB);
          V s = r ? s1 : _mm512_rolv_epi32(s1, q);  // first round: masks are rotated by the token number
          x1 = ld(met + MET + i + 16);
          s1 = ld(met + i + 16);
          // Clears the highest set bit of s and returns its code: x plus, shifted by VB, the place of the bit before
          // the rotation.
          auto take = [&] {
            const V z = _mm512_lzcnt_epi32(s);
            s = _mm512_andnot_si512(_mm512_srlv_epi32(sign, z), s);
            return _mm512_add_epi32(
                x, _mm512_slli_epi32(_mm512_and_si512(_mm512_add_epi32(z, q), _mm512_set1_epi32(WORD - 1)), VB));
          };
          const V a = take();
          // both: masks that give a second bit in this round; only: those that give one; more: those with bits left.
          const __mmask16 both = _mm512_mask_test_epi32_mask(r + 1 < deep ? in : 0, s, s), only = in ^ both;
          const V b = take();
          const __mmask16 more = _mm512_mask_test_epi32_mask(both, s, s);
          _mm512_storeu_si512(one + k1, _mm512_maskz_compress_epi32(only, a));
          _mm512_storeu_si512(two + k2, _mm512_maskz_compress_epi32(both, a));
          _mm512_storeu_si512(two + MET + k2, _mm512_maskz_compress_epi32(both, b));
          _mm512_storeu_si512(met + left, _mm512_maskz_compress_epi32(more, s));
          _mm512_storeu_si512(met + MET + left, _mm512_maskz_compress_epi32(more, x));
          k1 += __builtin_popcount(mask_bits(only));
          k2 += __builtin_popcount(mask_bits(both));
          left += __builtin_popcount(mask_bits(more));
        }
        n = left;
#endif
      }
      this->deep += n;  // masks whose remaining bits are dropped
      weigh();
    }

    // Fills l with the token slots that cell d is scanned against: first the visiting tokens of other cells (l.away of
    // them), filled up to a multiple of four, then the cell's own tokens; none if d is NONE. Prefetches the inputs of
    // cell d + 1.
    void invite(List& l, uint32_t d) {
      const V zero = _mm512_setzero_si512();
      const uint64_t *start = s.start, *see = (uint64_t*)s.see;
      const uint32_t x = d == NONE ? 0 : start[d] >> 32, n = d == NONE ? 0 : (start[d + 1] >> 32) - x,
                     o = d == NONE ? 0 : start[d], z = d == NONE ? 0 : uint32_t(start[d + 1]) - o,
                     mine = d == NONE ? 0 : s.at[d + 1] - s.at[d];
      size_t need = mine + 320;  // the kernels write up to three masks and some vectors further
      for (uint32_t i = 0; i < z; i++) need += __builtin_popcountll(see[o + i]);
      if (4 * need > size_t(l.room.end - l.room.p)) s.give(l.room), l.room = s.pool(8 * need + 4096, true);
      l.slot = (uint32_t*)l.room.p;
      l.cell = d;
      l.n = l.nt = 0;
      if (mine) {
        const uint16_t *near = s.near + x, *cand = s.m.cand + d * NC;
        tags(near, n + 1, s.home, tag, first);
#if SS_V3
        const uint32_t nt = s2::twins(near, n, d, cand, place, twin);
        s2::guests(see + o, tag, z, l.slot, end);
        v8::st(l.slot + end[z], v8::nil());
        l.away = end[z];
        l.n = (end[z] + 3 & ~3) + mine;
        for (uint32_t i = 0; i < mine; i += 8)
          v8::st(l.slot + l.n - mine + i, _mm256_slli_epi32(v8::add(v8::iota(), v8::all(s.at[d] + i)), 2));
        l.span = s.span[d];
        for (uint32_t i = 0; i < n; i++) l.span.with(s.span[near[i]]);
        _mm512_storeu_si512(l.slot + l.n + 16, zero);
#else
        const V word = _mm512_packs_epi32(twos(), _mm512_add_epi32(twos(), _mm512_set1_epi32(16))),
                byte = _mm512_add_epi8(_mm512_broadcast_i64x4(_mm512_cvtepi16_epi8(word)),
                                       _mm512_maskz_set1_epi8(~0ull << TILE, TILE));
        const uint32_t nt = twins(near, n, d, cand, twin);
        guests(see + o, tag, z, byte, l.slot, end);
        _mm512_storeu_si512(l.slot + end[z], zero);
        l.away = end[z];
        l.n = (end[z] + 3 & ~3) + mine;
        for (uint32_t i = 0; i < mine; i += 16)
          _mm512_storeu_si512(l.slot + l.n - mine + i, _mm512_add_epi32(iota(), _mm512_set1_epi32(s.at[d] + i)));
#endif
        // For each entry of twin: its range of slots [from, to) and its place in see; strike() reads them later.
        for (uint32_t i = 0; i < nt; i++) {
          const uint32_t w = twin[i];
          l.from[i] = end[first[w >> 16]];
          l.to[i] = end[first[(w >> 16) + 1]];
          __builtin_prefetch(s.see + (l.see[i] = s.spot[d * NC + (w & 0xffff)]));
        }
        l.nt = nt;
      }
      _mm512_storeu_si512(l.slot + l.n, zero);
      // Prefetches the cache lines of [a, e), which the next call of invite() is likely to read.
      auto ask = [](const void* a, const void* e) {
        for (const char* p = (const char*)a; p < (const char*)e + 63; p += 64) __builtin_prefetch(p, 0, 2);
      };
      if (d != NONE && ++d < (uint32_t)s.m.h->K)
        ask(s.near + x + n, s.near + (start[d + 1] >> 32)), ask(s.m.cand + d * NC, s.m.cand + (d + 1) * NC),
            ask(s.spot + d * NC, s.spot + (d + 1) * NC), ask(see + uint32_t(start[d]), see + uint32_t(start[d + 1]));
    }

    // True if the list of the cell at hand is too long for the bit field that numbers its slots.
    bool full() const { return list[now].n >> QB - 2 * VB; }

    // Makes d the cell at hand; `then` is the cell that is likely to follow, or NONE.
    void open(uint32_t d, uint32_t then) {
      const V zero = _mm512_setzero_si512();
      if (list[now ^= 1].cell != d) invite(list[now], d);
      invite(list[now ^ 1], then);
      cell = d;
      if (full()) return;
      const List &l = list[now], &nl = list[now ^ 1];
      const uint32_t n = l.n;
      own = n - (s.at[d + 1] - s.at[d]);
      ni = 0;
      marked = nullptr;
      // The gathered arrays are laid out anew, with half as many slots again, when the list outgrows them.
      if (n + 64 > g.room) {
        s.give(room);
        const size_t r = g.room = n + n / 2 + 256 & -(size_t)TILE;
        room = s.pool(r * (TD + 16 + LB * LW) + 2048, true);
        item.resize(NC + 1 + r / WORD);
        g.row = room.template take<char>(r * TD);
        g.bias = room.template take<int32_t>(r);
        g.who = room.template take<uint64_t>(r);
        g.gone = room.template take<V>(r / 16);
        g.win = room.template take<V>(2 * r + 5);
      }
      // The slot ranges of the twins become items, one per word of WORD slots: word index, bit mask of the range, place
      // in see, and a flag that the word is that of the item before. Bits count from the low end under SS_V3, else from
      // the top.
      for (uint32_t i = 0, a = l.from[0], was = -1; i < l.nt;) {
        const uint32_t stop = l.to[i], z = std::min(stop, (a | WORD - 1) + 1), w = a / WORD * 2;
        item[ni] = {w, SS_V3 ? ~0u << a % WORD & ~0u >> (-z & WORD - 1) : ~0u >> a % WORD & ~0u << (-z & WORD - 1),
                    l.see[i], -(w == was)};
        ni += a < stop;
        was = a < stop ? w : was;
        i += z == stop;
        a = z == stop ? l.from[i] : z;
      }
      for (uint32_t w = 0; w < n + WORD; w += WORD) g.gone[w / 16] = g.gone[w / 16 + 1] = zero;
      // Copy the rows, biases and identities of all listed tokens into the contiguous arrays of g.
      const uint32_t* base = look.base;
#if SS_V3
      quick = l.span.holds(s.span[d], mid);
      s2::gather(l.slot, n, own + s.size[d], (char*)s.cell, (char*)s.note, base, (char*)look.rows, mid, g);
#else
      gather(l.slot, own, s.at[d], s.at[d + 1], (const __m256i*)s.cell, s.note, base, (char*)look.rows, g);
#endif
      SK_ALL (u, LAG / 8 + 2) _mm512_storeu_si512(g.who + n + 8 * u, zero);
      // next: the slot list of the next cell and the arrays it points into, fetched ahead inside scan(). The second
      // half of g.win starts 64 * (g.room + 5) bytes in, so that the halves begin at different offsets within a page.
      next = {nl.slot,           nl.slot + nl.n, g.who,         g.who + n, g.win,
              64 * (g.room + 5), (char*)s.cell,  (char*)s.note, (char*)look.rows};
#if !SS_V3
      // The filler slots between the visitors and the own tokens get a bias that scores under every bar.
      _mm512_mask_storeu_epi32(g.bias + l.away, upto(own - l.away), _mm512_set1_epi32(-(1 << 29)));
#endif
      look.block(g.who, g.win, &next);
    }

    // One step in the cell at hand: its own tokens are the queries, scanned in tiles of TILE tokens.
    void make(Step& x) {
      if (full()) return void(x.got = NONE);
      const V zero = _mm512_setzero_si512();
      const uint32_t d = cell, size = s.size[d], q0 = x.q0, nq = std::min<uint32_t>(SUB, size - q0), own = this->own;
      const size_t before = made + nw;
      const int th = s.bar.th;
      [[maybe_unused]] const List& l = list[now];
      uint32_t* tail[2] = {met, met + 2 * MET};  // write ends of the two halves of met, one per FEW tokens
      // Turns the hit bits collected in half h of met into records (spell) and empties that half.
      auto out = [&](int h) {
        spell(met + 2 * MET * h, tail[h] - met - 2 * MET * h, g.who, own + q0 + FEW * h,
              std::min<int>(FEW, nq - FEW * h), h);
        tail[h] = met + 2 * MET * h;
      };
      deep = dense = 0;
      look.least = s.bar.least;
      if (s.bar.lot) memset(had, 0, sizeof had), memset(missed, 0, sizeof missed);
      for (uint32_t j = q0; j < q0 + nq; j += TILE) {
        // o: slot of the tile's first token. The scan ends with the tile's own slots.
        const uint32_t o = own + j, stop = own + std::min(j + TILE, size + 3 & ~3);
        V* last = g.gone + o / WORD * 2;
        if (marked) marked[0] = marked[1] = marked[2] = marked[3] = zero;
        marked = last;
#if SS_V3
        const int nv = std::min<int>(TILE, size - j), h = j / FEW % 2;
        s2::strike(item.data(), ni, s.see + j / TILE, nv, (uint32_t*)g.gone);
        // The filler slots between the visitors and the own tokens are marked as gone.
        if (own > l.away)
          SK_ALL (u, 2) {
            V& y = g.gone[l.away / WORD * 2 + u];
            y = _mm512_or_si512(y, _mm512_set1_epi32((1 << own - l.away) - 1 << l.away % WORD));
          }
        s2::tile(t, (char*)s.cell + TD * size_t(s.at[d] + j), s.note + s.at[d] + j, nv, j % FEW, th + mid - 1, o % WORD,
                 (uint32_t*)last);
        // scan() returns early when its half of met is full; out() empties it and the scan goes on from i.
        for (size_t i = 0; (i = (!quick                 ? s2::scan<false, true>
                                 : next.spot < next.end ? s2::scan<true>
                                                        : s2::scan<false>)(t, g, next, i, stop, tail[h],
                                                                           met + (2 * h + 1) * MET - 3 * TILE, l.slot,
                                                                           mid)) < stop;)
          out(h);
#else
        const V lane[2] = {twos(), _mm512_add_epi32(twos(), _mm512_set1_epi32(16))};
        strike(item.data(), ni, s.see + j / TILE, g.gone);
        SK_ALL (u, 2) {
          t.bias[u] = _mm512_add_epi32(
              lift((const V*)g.row + o / 2 + 8 * u, t.z[u]),
              _mm512_sub_epi32(_mm512_permutexvar_epi32(lane[0], ldu(g.bias + o + 16 * u)), _mm512_set1_epi32(th)));
          const V p = _mm512_add_epi32(lane[u], _mm512_set1_epi32(o % WORD)), all = _mm512_set1_epi32(-1);
          t.number[u] = _mm512_slli_epi32(_mm512_add_epi32(lane[u], _mm512_set1_epi32(j % FEW)), QB);
          last[u] = _mm512_or_si512(last[u], _mm512_srlv_epi32(all, p));
          last[2 + u] = _mm512_srlv_epi32(all, _mm512_subs_epu16(p, _mm512_set1_epi32(WORD)));
        }
        const int h = j / FEW % 2;
        // scan() returns early when its half of met is full; out() empties it and the scan goes on from i.
        for (size_t i = 0; (i = (next.spot < next.end ? size - j > 16 ? scan<2, 1> : scan<1, 1>
                                 : size - j > 16      ? scan<2, 0>
                                                      : scan<1, 0>)(t, g, next, i, stop, tail[h],
                                                                    met + (2 * h + 1) * MET - 3 * TILE)) < stop;)
          out(h);
#endif
      }
      out(0);
      out(1);
      if (s.bar.lot)
        for (uint32_t i = 0; i < nq; i++)
          if (missed[i]) turn->lost.push_back(g.who[own + q0 + i] >> 32 + POSB << 32 | missed[i]);
      x.got = made + nw - before;
      x.deep = deep;
      x.dense = dense;
    }

    // An empty block of class y.
    __attribute__((noinline)) uint32_t block(int y) {
      const uint32_t words = LANES * rows_of(y);
      uint32_t x = idle[y];
      if (x) idle[y] = buf[x];
      else {
        x = top + 2 * LANES;
        if (4 * size_t(x + words) > size_t(room.end - room.p)) {
          const Pool wider = s.pool(8 * size_t(x + words), true);
          memcpy(wider.p, buf, 4 * size_t(top));
          s.give(room);
          buf = (uint32_t*)(room = wider).p;
        }
        top = x + words;
      }
      memset(buf + x, -1, 4 * words);  // NONE
      return x;
    }

    // Seats the n pairs (a, more[i]) with many[i] hits: at[b] becomes the place of the lane's first row.
    void seat(uint32_t a, const uint32_t* more, const uint32_t* many, int n, uint32_t* at) {
      for (int i = 0; i < n; i++) {
        const uint32_t y = SIZES.of[std::min<uint32_t>(many[i] - 1, MOST - 1)], b = more[i], l = taken[y]++ % LANES;
        if (!l) filling[y] = block(y);
        at[b] = filling[y] + l;
        ((uint64_t*)(buf + filling[y]) - LANES)[l] = (uint64_t)a << 32 | b;
        if (l == LANES - 1) whole.push_back((uint64_t)y << 32 | filling[y]);
      }
    }

    void begin(Turn& x, int thread) {
      turn = &x;
      x.thread = thread;
      x.mark = {store.now, store.at};
      x.last = &x.first;
    }
  };

  std::vector<Hand*> hand;  // by thread; made when the thread first needs it

  Hand& hand_of(int thread) {
    if (!hand[thread]) hand[thread] = new (e.lend(sizeof(Hand))) Hand(*this);
    return *hand[thread];
  }

  // Finds the hits between tokens. A pair of tokens is a hit if its match score reaches the mean of the thresholds
  // (bars) of its two tokens. The test is symmetric, so each pair is looked for once: within a cell by the token that
  // comes last, between cells in the cell that is visited, and in the higher cell if each visits the other.
  void find_hits() {
    const int K = m.h->K;
    const float sc = m.h->sc;
    uint32_t *size2 = S.template take<uint32_t>(K), *wide2 = S.template take<uint32_t>(K), wide = 0;
    at[0] = 0;
    for (int c = 0; c < K; c++) {
      at[c + 1] = at[c] + (size[c] + TILE - 1 & -TILE);
      const uint64_t z = (at[c + 1] - at[c] + TILE) / (2 * TILE);  // pairs of tiles of cell c, rounded up
      home[c] = z << 32 | at[c];
      wide = std::max<uint32_t>(wide, z);
      for (uint32_t q0 = 0; q0 < size[c]; q0 += SUB) step.push_back({(uint32_t)c, q0});
    }
    // spot: the tile in see at which a cell writes the visits to a cell of its list. most: the most pairs of tiles that
    // visit one cell.
    most = 0;
    for (uint32_t d = 0, i = 0, sum = 0; d <= (uint32_t)K; d++) {
      const uint32_t was = sum;
      for (const uint32_t end = start[d + 1]; i < end; i++) spot[whence[i]] = 2 * sum, sum += home[near[i]] >> 32;
      start[d + 1] = (uint64_t)i << 32 | sum;
      if (d < (uint32_t)K) most = std::max(most, sum - was);
    }
    most += 5 * wide + 16;  // plus four cells read beyond the end
    // One allocation holds the rows (TD bytes per slot), the notes (8 bytes per slot) and see.
    const size_t slots = at[K] + 64, masks = 2 * (uint32_t(start[K + 1]) + (size_t)most),
                 bytes = slots * (TD + 8) + 4 * masks + 1024;
    B.p = B.at = (char*)e.cells(bytes);
    B.end = B.p + bytes;
    cell = B.template take<V>(slots / 2);
    note = B.template take<uint64_t>(slots);
    see = B.template take<uint32_t>(masks);
    const int th = lrintf(P.th0 * sc);  // settings times sc: integer steps of the score
    bar = {th, look.least, 0, 0};
    // Thresholds follow lg = ln(tokens / 1e5): s0 is the constant of a token's bar, visit that of its threshold for
    // visiting a cell (the setting is at most P.v2; stored in units of four steps).
    const float lg = dm::logf(std::max(nt, 1) * 1e-5f), s0 = (P.s0 + P.sn * lg) * sc,
                visit = std::min(P.v2, P.v0 + P.v1 * lg) * sc / 4;
    // many: the tokens at which a token may look freely, the share P.phi of all, within P.fewest and P.most.
    float many = std::clamp(P.phi * nt, P.fewest, std::max(P.fewest, P.most));
    int by = 0;
    tally.most = P.phi * nt > many;  // P.most has cut the share
    // Tokens are counted in steps of 2^by, so that the whole rise fits 16 bits.
    for (; many * (1 + P.top / std::max(P.rise, .1f)) > 65535; many /= 2) by++;
    // Settings of the choice of cells, in 16-bit fixed point.
    const Visit vis{size2,
                    wide2,
                    int(P.va * 32767),
                    (int)many,
                    (int)std::min(65535.f, P.rise * sc * 16384 / many),
                    int(P.top * sc / 4)};
    // Size and width of each cell as 16-bit values, repeated in both halves of a word.
    for (int c = 0; c < K; c++)
      size2[c] = std::min(65535u, size[c] >> by) * 65537u,
      wide2[c] = std::min(32767l, lrintf(m.wide[c] * P.vw * 65536)) * 65537u;
// Branch by branch the cells are filled and probed, tile by tile: the tokens of a cell choose which of its candidate
// cells they visit (written to see at spot), and each token gets its bar. The 256-bit form does in s2::probe what the
// 512-bit form below spells out.
#if SS_V3
    span.resize(K);
    mids.room[FAN] = *std::min_element(mids.far, mids.far + FAN);
    const s2::Bars bars{P.vn / 4, P.vb / 4, visit, P.sa / 2, 2 * P.sb, s0 / 2, th};
    for (int c = 0; c < K; c++) mids.of[c].wide = wide2[c], mids.of[c].size = size2[c];
#endif
    e.each(FAN, threads > 1 ? 1 : FAN, [&](int lo, int hi, int) {
      V cs[NC];
      for (int b = lo; b < hi; b++) fill_cells(b);
      lo *= FAN;
      hi *= FAN;
#if SS_V3
      for (int c = lo; c < hi; c++) {
        Y in[3] = {v8::nil(), v8::all(INT32_MAX), v8::all(INT32_MIN)};
        for (uint32_t o = at[c]; o < at[c] + size[c]; o += TILE) {
          const int left = std::min<int>(TILE, at[c] + size[c] - o);
          (left > 16 ? s2::probe<2> : s2::probe<1>)(m, mids, (char*)cell + TD * size_t(o), note + o, left,
                                                    m.cand + c * NC, vis, bars, (Y(*)[2])cs, see + (o - at[c]) / TILE,
                                                    spot + c * NC, o - at[c] & TILE, in);
        }
        // in[] reduced over its lanes, for cell c
        span[c] = {s2::ends(in[0], true), s2::ends(in[1], false), s2::ends(in[2], true)};
      }
#else
      // none: the value of an empty slot, which scores under every bar.
      const V zero = _mm512_setzero_si512(), none = _mm512_set1_epi32(-(1 << 29)),
              lane[2] = {twos(), _mm512_add_epi32(twos(), _mm512_set1_epi32(16))},
              word = _mm512_packs_epi32(lane[0], lane[1]);
      for (int c = lo; c < hi; c++)
        for (uint32_t o = at[c]; o < at[c] + size[c]; o += TILE) {
          V z[2][NG], nv[2], own[2], b[2], sum[2];
          const int left = at[c] + size[c] - o;
          SK_ALL (v, 2) {
            V x = zero;
            sum[v] = lift(cell + o / 2 + 8 * v, z[v], &x);
            // b: the biases of the tokens, from the low halves of their notes.
            b[v] = _mm512_permutex2var_epi32(ld(note + o + 16 * v), _mm512_add_epi32(lane[0], lane[0]),
                                             ld(note + o + 16 * v + 8));
            nv[v] = _mm512_srai_epi32(x, 2);
            // own: the token's threshold for a visit, the constant less P.vn / 4 times x and P.vb / 4 times the bias.
            own[v] = _mm512_cvtps_epi32(_mm512_fnmadd_ps(
                _mm512_cvtepi32_ps(x), _mm512_set1_ps(P.vn / 4),
                _mm512_fnmadd_ps(_mm512_cvtepi32_ps(b[v]), _mm512_set1_ps(P.vb / 4), _mm512_set1_ps(visit))));
          }
          const V best = probe(m, z, m.cand + c * NC, vis, _mm512_packs_epi32(nv[0], nv[1]),
                               _mm512_packs_epi32(own[0], own[1]), cs,
                               _mm512_cmplt_epi16_mask(word, _mm512_set1_epi16(std::min<int>(left, TILE))),
                               see + (o - at[c]) / TILE, spot + c * NC, o - at[c] & TILE);
          SK_ALL (v, 2) {  // st: half the bar of a token, from its bias and best cell
            const V top = _mm512_srai_epi32(
                        v ? _mm512_unpackhi_epi16(best, best) : _mm512_unpacklo_epi16(best, best), 16),
                    base = _mm512_sub_epi32(b[v], _mm512_set1_epi32(th));
            const V st = _mm512_cvtps_epi32(_mm512_fmadd_ps(
                _mm512_cvtepi32_ps(base), _mm512_set1_ps(P.sa / 2),
                _mm512_fmadd_ps(_mm512_cvtepi32_ps(top), _mm512_set1_ps(2 * P.sb), _mm512_set1_ps(s0 / 2))));
            // The low half of the note becomes bias - sum - half the bar; slots behind the last token get none.
            const V y = _mm512_mask_mov_epi32(none, upto(left - 16 * v),
                                              back(_mm512_sub_epi32(_mm512_sub_epi32(b[v], sum[v]), st)));
            SK_ALL (k, 2)
              _mm512_mask_store_epi32(
                  note + o + 16 * v + 8 * k, 0x5555,
                  _mm512_cvtepu32_epi64(k ? _mm512_extracti64x4_epi64(y, 1) : _mm512_castsi512_si256(y)));
          }
        }
#endif
    });
    make_shelves();
    hand.resize(threads);
    for (uint32_t i = 0; i < step.size();) i = make_steps(i);
    e.spent(1);
  }

  // ration(more) keeps the number of hits within P.room after `more` further tokens: the hits since the last check
  // predict what the remaining tokens would bring, and the thresholds in b follow. rise is in nats.
  double seen = 0, since = 0, had = 0, dense = 0;
  float rise = 0;

  void ration(uint32_t more, Bar& b) {
    const double got = nr;
    seen += more;
    since += more;
    // A check is made once the new hits reach 1/32 of the room left at the last check, or 1/64 of all tokens passed.
    if (32 * (got - had) < P.room - had && 64 * since < nt) return;
    // over: the hits still expected, divided by the room that is left.
    double over = ((got - had) / since * (nt - seen) + 1) / std::max(1.0, P.room - got);
    if (over > 1 && !tally.over) tally.over = over;
    // lot: share of the hits beyond a fair share that is kept, as a 32-bit fraction. These hits get what the others
    // leave of the room, at least half of it, and at most P.times the others; the thresholds take up the rest.
    if (b.lot) {
      const double s = std::clamp(dense / (got - had + 1), 1e-9, .99), was = b.lot * 0x1p-32,
                   to = std::clamp(
                       was * std::clamp(std::min(P.times * (1 - s), std::max(1 / over - 1 + s, .5 / over)) / s, .1,
                                        1.6),
                       1 / 256., 1.);
      over *= 1 - s + s * to / was;
      b.lot = to * UINT32_MAX;
      tally.drawn = std::max<float>(tally.drawn, 1 / to);
      // First check that expects too many hits: the random draw is switched on, keeps everything and only counts.
    } else if (over > 1) b.lot = -1, over = 1, b.fair = P.fair * P.room / nt, gone[0].resize(np);
    dense = 0;
    // The rise moves by -0.5 to +2 nats at a check and never falls below zero.
    rise = std::max(0.0, rise + std::clamp(dm::log(over), -.5, 2.0));
    b.least = lrintf((P.low + rise) / m.unit());
    // The threshold of the look rises first; the threshold on plain scores follows 3 nats behind.
    b.th = lrintf((P.th0 + std::max(0.f, rise - 3)) * m.h->sc);
    tally.rise = std::max(tally.rise, rise);
    had = got;
    since = 0;
  }

  // Makes steps from `from` on with the thresholds as they stand, on all threads, and returns the first step that is
  // left. The steps are counted in their order, as soon as all before them are made; if ration() then moves a
  // threshold, the steps behind are dropped.
  uint32_t make_steps(uint32_t from) {
    const bool calm = !tally.over;
    auto tokens = [&](uint32_t i) { return std::min<uint32_t>(SUB, size[step[i].cell] - step[i].q0); };
    // Once hits are rationed, the thresholds move at nearly every check: the steps go up to the next one.
    uint32_t to = from;
    double left = 0;
    while (to < step.size() && (calm || to == from || 64 * (since + left) < nt)) left += tokens(to++);
    // Turns: about eight a thread, smaller towards the end (rationed: two a thread). A cell is cut only into turns of 4
    // SUB tokens or more, as each has to gather its visitors.
    std::vector<Turn> turn;
    const double share = left / (calm ? 6 * threads : 2 * threads);
    for (uint32_t i = from; i < to;) {
      const double want = threads < 2 ? left : calm ? std::clamp(left / (3 * threads), share / 2, share) : share;
      double sum = 0;
      turn.push_back({i});
      do sum += tokens(i++);
      while (i < to && sum < (step[i].q0 ? std::max(want, 4. * SUB) : want));
      turn.back().to = i;
      left -= sum;
    }
    std::mutex lock;
    std::atomic<uint32_t> given{0}, front{0};  // turns handed out; turns that count
    std::atomic<bool> moved{false};
    uint32_t counted = from;
    Bar then = bar;
    // Counts the steps up to `end`, or until a threshold moves.
    auto count = [&](uint32_t end) {
      for (; counted < end && !moved; counted++)
        if (const Step& x = step[counted]; x.got == NONE) tally.full += !x.q0;
        else nr += x.got, tally.deep += x.deep, dense += x.dense, ration(tokens(counted), then), moved = then != bar;
    };
    auto keep = [&](Turn& x) {
      if (x.first) *last = x.first, last = x.last;
      for (uint64_t y : x.lost) gone[0][y >> 32] += y;
      x.lost = {};
    };
    e.each(threads, 1, [&](int, int, int thread) {
      for (uint32_t k = given++, after; k < turn.size(); k = after) {
        Hand& h = hand_of(thread);
        Turn& x = turn[k];
        h.begin(x, thread);
        after = NONE;
        for (uint32_t i = x.from; i < x.to; i++) {
          if (moved) return;
          if (const uint32_t d = step[i].cell; d != h.cell) {
            uint32_t j = i + (size[d] - step[i].q0 + SUB - 1) / SUB;  // the first step in the next cell
            if (j >= x.to) after = given++, j = after < turn.size() ? turn[after].from : step.size();
            h.open(d, j < step.size() && step[j].cell != d ? step[j].cell : NONE);
          }
          h.make(step[i]);
          // The first turn that is still open counts its steps at once, and ends where a threshold moves.
          if (front == k) {
            std::lock_guard<std::mutex> hold(lock);
            count(i + 1);
            if (counted <= i) return;
            if (moved) x.to = counted;
          }
        }
        h.file();
        if (after == NONE) after = given++;
        std::lock_guard<std::mutex> hold(lock);
        x.done = true;
        for (uint32_t f; (f = front) < turn.size() && turn[f].done && (count(turn[f].to), counted == turn[f].to); front++)
          keep(turn[f]);
      }
    });
    // The turns that do not count give their memory back; the steps of the first that were counted are made again.
    for (uint32_t k = turn.size(); k-- > front;)
      if (const Turn& x = turn[k]; x.thread >= 0) hand[x.thread]->store.back_to(x.mark), hand[x.thread]->nw = 0;
    if (front < turn.size() && counted > turn[front].from) {
      Hand& h = hand_of(0);
      Turn x{turn[front].from};
      h.begin(x, 0);
      for (uint32_t i = x.from; i < counted; i++) {
        if (step[i].cell != h.cell) h.open(step[i].cell, NONE);
        h.make(step[i]);
      }
      h.file();
      keep(x);
    }
    bar = then;
    return counted;
  }

  // Calls fn(record) for the records of shelf r, in their order.
  template <class F> SK_MY void records(const std::vector<const Box*>& box, int r, F fn) const {
    auto of = [&](const Box* b) { return (const uint64_t*)((const char*)b + head); };
    for (size_t i = 0, n = box.size() - 8; i < n; i++) {
      __builtin_prefetch(box[i + 8]->at + r);
      SK_ALL (u, 2) __builtin_prefetch(of(box[i + 4]) + box[i + 4]->at[r] + 8 * u);
      for (const uint64_t *p = of(box[i]) + box[i]->at[r], *z = of(box[i]) + box[i]->at[r + 1]; p < z; p++) fn(*p);
    }
  }

  // Groups the hit records by pair of parts and chains the hits of each pair. Pairs are chained LANES at a time, in
  // classes by their number of hits. Returns the pairs found: parts, score, first and last hit of the best chain. Their
  // order: part by part the pairs with one hit, then, class by class, the blocks of LANES pairs that the part filled.
  __attribute__((noinline)) Found chain_hits() {
    S = pool(16 * (size_t)np + 20 * shelves + 32 * 4 * MOST + 128 * (NCLS + 8) + 1024);
    uint32_t *has = S.template take<uint32_t>(np), *kin = S.template take<uint32_t>(np),
             *before = S.template take<uint32_t>(np), *hole = S.template take<uint32_t>(np),
             *whose = S.template take<uint32_t>(shelves);
    Got** found = S.template take<Got*>(shelves);
    size_t* depth = S.template take<size_t>(shelves);
    std::vector<const Box*> box;
    for (const Box* b = boxes; b; b = b->next) box.push_back(b);
    if (boxes) box.resize(box.size() + 8, boxes);  // spare entries for the prefetch ahead
    // has[c]: records of part c.
    memset(has, 0, np * 4ull);
    if (boxes)
      e.each(shelves, threads > 1 ? 1 : shelves, [&](int lo, int hi, int) {
        for (int r = lo; r < hi; r++) {
          uint32_t* n = has + edge[r];
          records(box, r, [&](uint64_t x) { n[(uint32_t)x >> 20]++; });
        }
      });
    // before[c]: the previous part of the same kin, NONE if there is none. kmax: the most records of a part, in whole
    // pieces of `per`; depth[r]: the words that the records of shelf r take, each part from a multiple of 16 on.
    const uint32_t per = np <= 1 << 16 ? 80 : 64;
    uint32_t kmax = 0;
    memset(kin, -1, np * 4ull);
    for (int r = 0; r < shelves; r++) {
      depth[r] = 64;
      for (uint32_t c = edge[r]; c < edge[r + 1]; c++) {
        hole[c] = e.hole(part[c].chain);
        uint32_t& k = kin[e.kin(part[c].chain)];
        before[c] = k;
        k = c;
        kmax = std::max(kmax, (has[c] + per - 1) / per * per);
        depth[r] += has[c] + 15 & ~15;
      }
    }
    uint8_t* net[NCLS];
    int nn[NCLS];
    size_t crowd = (MOST + 1) * LANES + 7 * (kmax + 64);  // words for a part of kmax records with all classes filled
    for (int y = 0; y < NCLS; y++) {
      const int R = rows_of(y);
      net[y] = S.template take<uint8_t>(32 * R);
      nn[y] = network(R, net[y]);  // steps of network() for R rows, two bytes a step
      crowd += ((kmax / (y ? rows_of(y - 1) + 1 : 2) + 2 * LANES) & ~(LANES - 1)) * (R + 2);
    }
    // wide: that and the results (20 bytes a pair, allowing 0.45 pairs a hit) pass the bound on the cells. These are
    // released, the results go to arrays that grow, and pairs beyond e.left() are thinned.
    const bool wide = 4 * crowd + 9 * nr + 65536 > bound;
    if (wide) e.spent(3);
    const float un = m.unit();
    // Costs of chaining, from nats to steps of m.unit(); fixed point: gap extension times 2^14, skip times 2^16.
    const Costs C{0,
                  (int)lrintf(P.go / un),
                  (int)lrintf(P.ge / un * 16384),
                  (int)lrintf(P.skip / un * 65536),
                  LW,
                  4,
                  P.look,
                  std::max(0, (int)lrintf(P.least / un)),
                  (int)std::min(32767.f, P.cap / un),
                  (int)lrintf(4 * P.over / P.ge),
                  hole};
    std::atomic<int> given{0};
    if (boxes)
      e.each(threads, 1, [&](int, int, int thread) {
        int r = given++;
        if (r >= shelves) return;
        Hand& h = hand_of(thread);
        h.rest();
        // The front of buf is the scratch of chains(), and takes the hits that are not chained.
        h.top = std::max<int>((MOST + 1) * LANES, 7 * MOST * (SS_V3 ? 8 : 16));
        h.room = pool(4 * h.top + (64 << 10), true);
        h.buf = (uint32_t*)h.room.p;
        const size_t each = std::min<size_t>(kmax, np) + 64;
        h.fixed = pool(4 * (np + 4096 + 5 * each) + 1024, true);
        Pool &W = h.fixed, &R = h.list[0].room;
        uint32_t *at = W.template take<uint32_t>(np), *put = W.template take<uint32_t>(4096),
                 *fb = W.template take<uint32_t>(each), *fh = W.template take<uint32_t>(each),
                 *more = W.template take<uint32_t>(each), *many = W.template take<uint32_t>(each),
                 *idle = W.template take<uint32_t>(each);
        memset(at, 0, np * 4ull);
        // Chains the pairs of a block of class y and appends the results to the runs of that class.
        auto flush = [&](int y, uint32_t block) {
          Run* x = (Run*)h.store.room(*this, sizeof(Run));
          uint32_t* rows = h.buf + block;
          h.store.at = (char*)(x + 1);
#if SS_V3
          s2::chains(rows, rows_of(y), net[y], nn[y], (uint64_t*)rows - LANES, C, (Y*)h.buf, x->x);
#else
          chains((V*)rows, rows_of(y), net[y], nn[y], (V*)rows - 4, C, (V*)h.buf, x->x);
#endif
          x->next = nullptr;
          *h.tail[y] = x;
          h.tail[y] = &x->next;
          *rows = h.idle[y];
          h.idle[y] = block;
        };
        for (; r < shelves; r = given++) {
          Got** tail = found + r;
          whose[r] = thread;
          if (12 * depth[r] > size_t(R.end - R.p)) give(R), R = pool(15 * depth[r], true);
          uint32_t *lows = (uint32_t*)R.p, *hits = lows + depth[r], *row = hits + depth[r];
          // The records of the shelf, split into lower part and hit, part by part.
          for (uint32_t c = edge[r], o = 0; c < edge[r + 1]; o += has[c++] + 15 & ~15) put[c - edge[r]] = o;
          records(box, r, [&](uint64_t x) {
            const uint32_t i = put[(uint32_t)x >> 20]++;
            lows[i] = x & 0xfffff;
            hits[i] = x >> 32;
          });
          // One higher part c at a time: its records are grouped by the lower part; singles() finishes some pairs at
          // once, the others get seats in the class of their number of hits and spread() writes their hits there.
          for (uint32_t c = edge[r]; c < edge[r + 1]; c++) {
            const int k = has[c];
            if (!k) continue;
            const uint32_t *low = lows + put[c - edge[r]] - k, *hit = hits + put[c - edge[r]] - k;
            number(low, k, at, row);
            for (uint32_t b = before[c]; b != NONE; b = before[b]) at[b] = 0;  // parts of one kin are not paired
            const int nf = firsts(low, hit, row, k, fb, fh);
            Got* x = (Got*)h.store.room(*this, sizeof(Got) + 12 * (nf + 16));
            uint32_t* p = (uint32_t*)(x + 1);
            Found o{idle, p, p + nf + 16, p + 2 * (nf + 16), idle, 0};
            const int nm = singles(c, fb, fh, nf, at, C, more, many, o);
            memmove(p + o.n, o.s, 4 * o.n);
            memmove(p + 2 * o.n, o.first, 4 * o.n);
            h.store.at = (char*)(p + 3 * o.n);
            h.pairs += o.n + nm;
            *x = {nullptr, c, (uint32_t)nf, (uint32_t)o.n};
            *tail = x;
            tail = &x->next;
            for (int i = 0; i < nm && k > MOST; i++) h.many += many[i] > MOST;
            memcpy(x->add, h.taken, sizeof h.taken);
            h.seat(c, more, many, nm, at);
            for (int y = 0; y < NCLS; y++) x->used |= !!(x->add[y] = h.taken[y] - x->add[y]) << y;
            spread(low, row, hit, k, at, h.buf);
            fb[nf] = c;
            wipe(fb, nf, at);
            for (uint64_t z : h.whole) flush(z >> 32, z);
            h.whole.clear();
          }
          *tail = nullptr;
        }
        // The partly filled blocks that remain.
        for (int y = 0; y < NCLS; y++)
          if (h.taken[y] % LANES) flush(y, h.filling[y]);
        h.rest();
      });
    size_t cap = 0, pairs = 0;
    for (Hand* h : hand)
      if (h) h->rest(), pairs += h->pairs, tally.many += h->many;
    Found F{};
    uint32_t** const to[5] = {&F.a, &F.b, &F.s, &F.first, &F.last};
    const size_t most = e.left() / 20;  // pairs that memory holds (20 bytes each)
    // Makes room for k more pairs in the arrays that grow, by 16384 entries; beyond what memory holds the pairs are
    // thinned first.
    auto need = [&](size_t k) {
      if (!wide || F.n + k <= cap) return;
      if (F.n + k > most && (thin(F), F.n + k <= cap)) return;
      cap = F.n + k + 16384;
      for (int u = 0; u < 5; u++) *to[u] = (uint32_t*)e.grow(u, 4 * (nr + 16448), 4 * (cap + 16));
    };
    if (wide) need(1);
    else {
      const size_t each = pairs + 79 & ~15;  // 64 spare entries
      uint32_t* p = (uint32_t*)(20 * each > size_t(B.end - B.p) ? e.cells(20 * each) : B.p);
      for (int u = 0; u < 5; u++) *to[u] = p + u * each;
    }
    // Appends n results, entry i of five arrays that lie LANES words apart from p on.
    auto add = [&](const uint32_t* p, size_t n) {
      for (int u = 0; u < 5; u++) memcpy(*to[u] + F.n, p + u * LANES, 4 * n);
      F.n += n;
    };
    // The results in their order. Those of a block that is not full wait in `open`.
    uint32_t open[NCLS][5 * LANES], used[NCLS] = {};
    for (int r = 0; r < shelves && boxes; r++) {
      Hand& h = *hand[whose[r]];
      for (const Got* x = found[r]; x; x = x->next) {
        const uint32_t *p = (const uint32_t*)(x + 1), n = x->ns;
        __builtin_prefetch(x->next);
        need(x->nf);
        std::fill_n(F.a + F.n, n, x->c);
        for (int u = 1; u < 5; u++) memcpy(*to[u] + F.n, p + std::min(u - 1, 2) * n, 4 * n);
        F.n += n;
        for (unsigned z = x->used; z; z &= z - 1) {
          const int y = __builtin_ctz(z);
          const size_t whole = used[y] + x->add[y] & -LANES;
          if (whole) need(whole), add(open[y], used[y]);
          // The next results of class y: `now` of them fill blocks, the others wait.
          size_t now = whole ? whole - used[y] : 0, left = x->add[y];
          if (whole) used[y] = 0;
          for (size_t k; left; left -= k) {
            const Run* run = h.run[y];
            const uint32_t* q = run->x + h.read[y];
            k = std::min(now ? now : left, LANES - h.read[y]);
            if (now) add(q, k), now -= k;
            else {
              for (int u = 0; u < 5; u++) memcpy(open[y] + u * LANES + used[y], q + u * LANES, 4 * k);
              used[y] += k;
            }
            if ((h.read[y] += k) == LANES) h.run[y] = run->next, h.read[y] = 0;
          }
        }
      }
    }
    for (int y = 0; y < NCLS; y++)
      if (used[y]) need(LANES), add(open[y], used[y]);
    for (Hand* h : hand)
      if (h) {
        for (Pool& x : h->store.block) give(x);
        h->~Hand();
        e.back(h, sizeof(Hand));
      }
    if (np > e.n) whole_chains(F);
    if (wide)
      for (int u = 0; u < 5; u++) e.grown(u, 4 * (F.n + 64));
    return F;
  }

  // More pairs than memory holds: at most two thirds stay. A pair is kept for certain while one of its parts has few
  // pairs (count x under 2^j); otherwise a pseudo-random draw, new at every call, keeps it with a chance that falls as
  // 1/x. gone[1] counts the dropped pairs by part.
  __attribute__((noinline)) void thin(Found& F) {
    std::vector<uint32_t> has(np);
    // n[c], one[c]: number of pairs, and sum of 1/x, over the pairs whose x has c bits.
    double n[33] = {}, one[33] = {}, stay = F.n * (2 / 3.), over = 0;
    int j = 0;
    size_t k = 0;
    auto less = [&](size_t i) { return std::min(has[F.a[i]], has[F.b[i]]); };  // x: pairs of the part that has fewer
    for (size_t i = 0; i < F.n; i++) has[F.a[i]]++, has[F.b[i]]++;
    for (size_t i = 0; i < F.n; i++) {
      const uint32_t x = less(i), c = 32 - __builtin_clz(x);
      n[c]++;
      one[c] += 1. / x;
      over += 1. / x;
    }
    for (; j < 31 && n[j + 1] + (over - one[j + 1]) * (2ull << j) <= stay; j++) stay -= n[j + 1], over -= one[j + 1];
    const double few = stay / over * (1 << 24);  // chance times x of the draw, scaled by 2^24
    // The draw: top 24 bits of a multiplicative hash of the pair; tally.lost changes it from call to call.
    for (size_t i = 0; i < F.n; i++)
      if (const uint32_t x = less(i);
          x >> j == 0 ||
          ((((uint64_t)F.a[i] << 32 | F.b[i]) + tally.lost) * 0xbddd422d07e9240bull >> 40) * (double)x < few)
        F.a[k] = F.a[i], F.b[k] = F.b[i], F.s[k] = F.s[i], F.first[k] = F.first[i], F.last[k] = F.last[i], k++;
      else gone[1].resize(np), gone[1][F.a[i]]++, gone[1][F.b[i]]++;
    tally.lost += F.n - k;
    F.n = k;
  }

  // Renumbers the pairs from parts to chains and shifts the places by the offsets of the parts; of several pairs of
  // parts of the same two chains the one with the best score stays.
  void whole_chains(Found& F) {
    std::vector<uint32_t> v;
    size_t k = 0;
    auto split = [&](int c) { return e.len(c) > 1 << POSB; };  // chains this long were searched in parts
    for (size_t i = 0; i < F.n; i++) {
      const Part a = part[F.a[i]], b = part[F.b[i]];
      const uint32_t o = (uint32_t)a.off << 16 | b.off;
      F.a[i] = a.chain;
      F.b[i] = b.chain;
      F.first[i] += o;
      F.last[i] += o;
      if (split(a.chain) || split(b.chain)) v.push_back(i);
    }
    std::sort(v.begin(), v.end(), [&](uint32_t x, uint32_t y) {
      return F.a[x] != F.a[y]                         ? F.a[x] < F.a[y]
             : F.b[x] != F.b[y]                       ? F.b[x] < F.b[y]
             : (F.s[x] & 0xffff) != (F.s[y] & 0xffff) ? (F.s[x] & 0xffff) > (F.s[y] & 0xffff)
                                                      : x < y;
    });
    // Within a run of equal chains all entries but the first (best) are marked NONE; then F is compacted.
    for (size_t i = v.size(); i-- > 1;)
      if (F.a[v[i]] == F.a[v[i - 1]] && F.b[v[i]] == F.b[v[i - 1]]) F.s[v[i]] = NONE;
    for (size_t i = 0; i < F.n; i++)
      if (F.s[i] != NONE)
        F.a[k] = F.a[i], F.b[k] = F.b[i], F.s[k] = F.s[i], F.first[k] = F.first[i], F.last[k] = F.last[i], k++;
    F.n = k;
  }

  // The whole seed search: tokens, cells, hits, chains. Returns the pairs found.
  Found run() {
    make_tokens();
    find_hits();
    return chain_hits();
  }
};
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tri2.h: part of tri.h, count() on vectors of 256 bits; the same numbers as the wide form, sums in 16-bit words.
// Column: a place on the diagonal of a block or in the margins beyond its ends. Group: four aligned pairs in a row.
// Tile: 16 columns; tiles start 15 apart. A vector of bytes holds 2 pairs x 16 columns (root2.h).
// For every column, count() sums over the pairs how well the distances from column to pair agree in the two chains,
// also with the column moved by one residue in either chain.
// In the assembly under SS_AVX2 the instruction order affects speed only.

using cnt::Y;
using cnt::ld;
using cnt::ldu;
using cnt::st;
using cnt::stu;
using cnt::twice;
using cnt::b8;
using cnt::w16;
using cnt::d32;
using cnt::mix;

// FILL: most groups that are summed in byte counters before these are widened to words. NW: 64-bit words of a bit set
// over the groups. LIFT: added to an absolute difference of distances, so that one that passes no threshold
// (cnt::WIDEST or more) has its top bit set.
enum { FILL = 31, NW = ST / 256 + 1, LIFT = 128 - cnt::WIDEST };

// Scratch of count(). col: the tile at hand (0..15 coordinates of its columns, 16 their positions along the line,
// 17..19 constants set in count()). got: for each group of a batch, 8 vectors of distances and masks. row: for each
// group, 3 vectors for chain A, 3 for chain B, and at 6 the positions of its pairs. far: for each tile, the least
// position and the span of each run of four columns. hit: for each tile, the bit set of the groups that tile() must
// visit.
struct alignas(64) Room {
#ifdef S128_SSE2
  enum { KEPT = 63 };  // most pairs summed in bytes: each passes four thresholds at most
  s2::Q col[20], got[6 * KEPT + 2], row[ST / 4][8];  // see tri_sse2.h
  Y far[NU][2];
#else
  Y col[20], got[8 * FILL + 2], row[ST / 4][8], far[NU][2];
#endif
  uint64_t hit[NU][NW];
};

// Constant vectors. four, head: shuffle indices (first byte of each run of four; bytes 0, 4, 8, 12). kept: low three
// bits of cnt::TB.kept, indexed by the low four bits of a lifted difference. lift, most: LIFT and LIFT + 14 in every
// byte. one: multipliers for put() in tile(). at: first pair of each of eight groups.
static const struct alignas(32) Tabs2 {
  uint8_t four[32], head[32], kept[32], lift[32], most[32], one[2][32], end[2][16][96];
  int32_t at[8];

  Tabs2() {
    for (int i = 0; i < 32; i++)
      four[i] = i & 12, head[i] = 4 * (i & 3), kept[i] = cnt::TB.kept[std::min((i - LIFT) & 15, 14)] & 7,
      lift[i] = LIFT, most[i] = LIFT + 14, one[0][i] = 1, one[1][i] = i < 30, at[i & 7] = 4 * (i & 7);
    // The lookup clamps differences at 14: that holds only if entries 14 .. WIDEST - 1 agree and entry WIDEST is 0.
    if ((cnt::TB.kept[14] ^ cnt::TB.kept[cnt::WIDEST - 1] | cnt::TB.kept[cnt::WIDEST]) & 7) abort();
    // end[last][r]: column flags at the end of a block with right margin r (last = 1: the last block of the line).
    // Index 63 is the spare column that closes the block, the r entries before it are the margin, ON stands before.
    for (int r = 0; r < 32; r++)
      for (int i = 0; i < 96; i++)
        end[r >> 4][r & 15][i] = i < 63 - (r & 15) ? ON : i == 63 ? NOP | NOM : i < 63 && r > 15 ? OUT : 0;
  }
} T2;

// Lays the blocks of a line out into the arrays of Work, as Lay of tri.h does: plan() fixes the columns of each block,
// close() copies coordinates, flags and positions.
struct Lay {
  Work* to;
  Pts A, B;
  const Blk* blk;
  size_t k = 0, t = 0, n = 0;
  int LB;

  // Fixes the columns and margins of every block. R: widest margin between blocks; E: widest margin at the two ends of
  // the line; T: floor of a margin between blocks. Returns false if the line has too many blocks or columns, or fewer
  // than 2 * MINB pairs in blocks of at least MINB.
  bool plan(Work& w, const Pts A_, int LA, const Pts B_, int LB, const Blk* blk, int nb, int R, int E, int T) {
    to = &w;
    A = A_;
    B = B_;
    this->LB = LB;
    k = t = n = 0;
    if (nb > NK - 32) return NO_ROOM("tri.h");
    // Blocks under MINB pairs are left out; only then are the others copied to w.big.
    unsigned odd = 0;
    for (int i = 0; i < nb; i++) odd |= blk[i].n - MINB;
    if (__builtin_expect(odd >> 31, 0)) {
      int c = 0;
      for (int i = 0; i < nb; i++) w.big[c] = blk[i], c += blk[i].n >= MINB;
      blk = w.big;
      nb = c;
    }
    if (!nb) return false;
    // l: left margin of the block at hand; x: sum of the gaps so far, each counted as R + SEP at most; m, M: pairs and
    // columns laid so far.
    int l = std::min<int>({blk->a, blk->b, E}), x = std::min<int>({blk->a, blk->b, R + SEP}), m = 0, M = 0;
    for (int i = 0; i < nb; i++) {
      const Blk &b = blk[i], &z = blk[i + 1];
      const bool last = i + 1 == nb;
      // ga, gb: residues of A and B up to the next block or the end of the chain; r: right margin; c: columns of the
      // block, that is its pairs, both margins and one spare column.
      const int ga = (last ? LA : z.a) - b.a - b.n, gb = (last ? LB : z.b) - b.b - b.n, least = std::min(ga, gb),
                r = last ? std::min(least, E)
                         : std::min({std::max(least + std::min<int>(abs(ga - gb), STEP), T), least + z.n - 1, R}),
                c = b.n + l + r + 1;
      // ij holds the residue of A in its low and that of B in its high 16 bits; both step back by the left margin.
      uint32_t ij;
      memcpy(&ij, &b, 4);
      ij -= l * 0x10001;
      memcpy(w.ij[i], &ij, 4);
      w.base[i] = ij - M * 0x10001;  // a column number times 0x10001, plus base, gives its residues
      w.xc[i][0] = M;  // xc: first column, number of columns
      w.xc[i][1] = c;
      w.mu[i][0] = m;  // mu: first pair; position along the line of the first column
      w.mu[i][1] = m - l + x;
      w.fe[i][0] = l;  // fe: left and right margin
      w.fe[i][1] = r;
      m += b.n;
      M += c;
      x += std::min<int>(least, R + SEP);
      l = r;  // the next block's left margin is as wide as this right one
    }
    if (M > CAP) return NO_ROOM("tri.h");
    if (m < 2 * MINB) return false;
    w.m = m;
    w.M = M;
    w.nk = n = nb;
    this->blk = blk;
    return true;
  }

  // After plan() returned true: fills w.q (coordinates of the columns: xy and zw of A, then of B), w.p (the same for
  // the pairs), w.f (flags of the columns), w.u and w.v (positions along the line of columns and pairs, as bytes) and
  // the padding behind them.
  void close() {
    Work& w = *to;
    const int m = w.m, M = w.M, nb = n;
    const int32_t* const s[4] = {A.xy, A.zw, B.xy, B.zw};
    Y out = b8(OUT);
    // Whole vectors are stored, so a block writes past its end; the next block overwrites that. The left margin of the
    // first block is flagged OUT, that of the others 0.
    for (int k = 0; k < nb; k++, out = _mm256_setzero_si256()) {
      const size_t x = w.xc[k][0], c = w.xc[k][1], at = w.mu[k][0], l = w.fe[k][0], n = blk[k].n,
                   ij[2] = {w.ij[k][0], w.ij[k][1]};
      const uint8_t *end = T2.end[k + 1 == nb][w.fe[k][1]] + 64, from = w.mu[k][1];
      for (size_t t = 0; t < c; t += 16)
        for (int h = 0; h < 4; h++)
          stu(w.q[h] + x + t, ldu(s[h] + ij[h >> 1] + t)), stu(w.q[h] + x + t + 8, ldu(s[h] + ij[h >> 1] + t + 8));
      for (size_t t = 0; t < n; t += 8)
        for (int h = 0; h < 4; h++) stu(w.p[h] + at + t, ldu(s[h] + ij[h >> 1] + l + t));
      // Flags: `in` masks the columns behind the left margin, which take the table of block ends. A pair holds SEP - 1
      // less its position, so that one addition in tile() compares it with a column.
      for (size_t t = 0; t < c; t += 32) {
        const Y in = ldu(TB.from + 16 - l + t);
        stu(w.f + x + t, _mm256_or_si256(_mm256_and_si256(in, ldu(end - std::min<size_t>(c - t, 64))),
                                         _mm256_andnot_si256(in, out)));
        stu(w.u + x + t, ldu(TB.down + uint8_t(from + t)));
        stu(w.v + at + t, _mm256_sub_epi8(b8(SEP - 1), ldu(TB.down + uint8_t(from + l + t))));
      }
    }
    // Spare pairs and columns behind the last ones: points that lie far from all others.
    for (int k = 0; k < 4; k++) {
      const Y far = d32((unsigned)k << 31);
      stu(w.p[k] + m, far);
      stu(w.p[k] + m + 8, far);
      stu(w.q[k] + M, far);
      stu(w.q[k] + M + 8, far);
    }
    const Blk& z = blk[nb - 1];
    const int r = w.fe[nb - 1][1];
    const uint8_t end = w.mu[nb - 1][1] + w.xc[nb - 1][1];
    stu(w.f + M, b8(NOP | NOM));
    stu(w.u + M, ldu(TB.down + end));
    stu(w.v + m, b8(end - 2 - r));
    // The last real column; it cannot step on in B (NOP) if it holds the last residue of B.
    w.f[M - 2] = (r ? OUT : ON) | (z.b + z.n + r == LB) * NOP;
    w.sha = A.sh;
    w.shb = B.sh;
    w.unit[0] = 1 << (16 + A.sh);
    w.unit[1] = 1 << (16 + B.sh);
    w.unit[2] = cpl::below(A.sh);
    w.unit[3] = cpl::below(B.sh);
  }
};

// Fills r.hit as lists() of tri.h does: for each of the U tiles, the groups whose middle lies within REACH, in at least
// one chain, of one of four columns of the tile, and which are far enough from these along the line. by: a functor of
// the caller, called once per tile; its state is copied back.
template <class Also> static inline void lists(Work& w, int U, Also& by) {
  Also also = by;
  Room& r = *w.room;
  const int G = (w.m + 3) >> 2;
  const Y zero = _mm256_setzero_si256();
  // Least position and span of each run of four columns of a tile.
  for (int u = 0; u < U; u++) {
    also();
    const Y x = twice(w.u + 15 * u), a = _mm256_shuffle_epi8(x, ld(T2.four)),
            e = _mm256_sub_epi8(_mm256_shuffle_epi8(x, _mm256_add_epi8(ld(T2.four), b8(3))), a);
    st(r.far[u], _mm256_add_epi8(a, _mm256_min_epi8(e, zero)));
    st(r.far[u] + 1, _mm256_abs_epi8(e));
  }
  by = also;
  // Eight groups at a time, one 32-bit lane each, against all tiles.
  for (int g = 0; g < G; g += 8) {
    const int j = 4 * g;
    Y xy[2], zc[2], n[2];
    // in: lanes that hold a group; cut: groups that run past the last pair.
    const Y in = _mm256_cmpgt_epi32(d32(G - g), _mm256_srli_epi32(ld(T2.at), 2)),
            cut = _mm256_cmpgt_epi32(_mm256_add_epi32(ld(T2.at), d32(j + 4)), d32(w.m));
    auto mid = [&](const int32_t* p) { return _mm256_and_si256(in, cnt::middles(p, j, w.m, cut)); };
    for (int h = 0; h < 2; h++) {
      xy[h] = mid(w.p[2 * h]);
      const Y z = _mm256_and_si256(mid(w.p[2 * h + 1]), d32(0xffff)),
              s = _mm256_add_epi32(_mm256_madd_epi16(xy[h], xy[h]), _mm256_madd_epi16(z, z));
      // n is chosen so that the sum in the loop below is negative where column and middle are farther apart than REACH;
      // lanes without a group get -1.
      n[h] = _mm256_or_si256(_mm256_srai_epi32(_mm256_sub_epi32(d32(REACH * REACH * cpl::UNIT2 - 2), s), 1),
                             _mm256_xor_si256(in, d32(-1)));
      zc[h] = _mm256_and_si256(in, _mm256_or_si256(z, d32(w.unit[h])));
    }
    // row, room: position of the first pair of each group and a bound that shrinks with the span of the group, for the
    // test of separation along the line.
    const Y v = ldu(w.v + j), v0 = _mm256_shuffle_epi8(v, ld(T2.head)), row = _mm256_add_epi8(v0, b8(PAST)),
            room = _mm256_subs_epu8(b8(2 * (SEP + PAST) - 1),
                                    _mm256_sub_epi8(_mm256_shuffle_epi8(v, _mm256_add_epi8(ld(T2.head), b8(3))), v0));
    const int32_t* x = w.q[0] + 1;
    uint8_t* o = (uint8_t*)r.hit + (g >> 3);
// The loop of the #else branch in assembly; the instruction order affects speed only.
#if SS_AVX2
    register Y y0 __asm__("ymm0") = xy[0], y1 __asm__("ymm1") = zc[0], y2 __asm__("ymm2") = n[0],
                  y3 __asm__("ymm3") = xy[1], y4 __asm__("ymm4") = zc[1], y5 __asm__("ymm5") = n[1],
                  y6 __asm__("ymm6") = row, y7 __asm__("ymm7") = room;
    const Y* far = r.far[0];
    size_t k, t;
    __asm__ volatile(
        ".p2align 6\n 1:\n"
        "vpbroadcastd 16+%c[ST]*3(%[x]),%%ymm8\n vpmaddwd %%ymm8,%%ymm4,%%ymm9\n vpbroadcastd 0+%c[ST]*0(%[x]),%%ymm10\n vpbroadcastd 0+%c[ST]*1(%[x]),%%ymm11\n vpmaddwd %%ymm10,%%ymm0,%%ymm12\n vpbroadcastd 0+%c[ST]*2(%[x]),%%ymm13\n "
        "vpbroadcastd 32+%c[ST]*0(%[x]),%%ymm14\n vpbroadcastd 16+%c[ST]*1(%[x]),%%ymm15\n vpmaddwd %%ymm11,%%ymm1,%%ymm8\n vpmaddwd %%ymm13,%%ymm3,%%ymm10\n vpaddd %%ymm5,%%ymm10,%%ymm11\n vpbroadcastd 0+%c[ST]*3(%[x]),%%ymm13\n "
        "vpmaddwd %%ymm13,%%ymm4,%%ymm10\n vpaddd %%ymm2,%%ymm12,%%ymm13\n vpaddd %%ymm10,%%ymm11,%%ymm12\n vpbroadcastd 16+%c[ST]*2(%[x]),%%ymm11\n vpmaddwd %%ymm11,%%ymm3,%%ymm10\n vpbroadcastd 16+%c[ST]*0(%[x]),%%ymm11\n "
        "vpaddd %%ymm8,%%ymm13,%%ymm8\n vpbroadcastd 32+%c[ST]*3(%[x]),%%ymm13\n vpand %%ymm8,%%ymm12,%%ymm8\n vpmaddwd %%ymm11,%%ymm0,%%ymm12\n vpaddd %%ymm2,%%ymm12,%%ymm11\n vpmaddwd %%ymm14,%%ymm0,%%ymm12\n "
        "vpaddd %%ymm2,%%ymm12,%%ymm14\n vpmaddwd %%ymm15,%%ymm1,%%ymm12\n vpaddd %%ymm12,%%ymm11,%%ymm15\n vpbroadcastd 32+%c[ST]*2(%[x]),%%ymm12\n vpbroadcastd 48+%c[ST]*1(%[x]),%%ymm11\n vpaddd %%ymm5,%%ymm10,%%ymm10\n "
        "vpaddd %%ymm9,%%ymm10,%%ymm9\n vpmaddwd %%ymm13,%%ymm4,%%ymm10\n vpbroadcastd 32+%c[ST]*1(%[x]),%%ymm13\n vpmaddwd %%ymm12,%%ymm3,%%ymm12\n vpaddd %%ymm5,%%ymm12,%%ymm12\n vpmaddwd %%ymm13,%%ymm1,%%ymm13\n "
        "vpand %%ymm15,%%ymm9,%%ymm15\n vpaddd %%ymm10,%%ymm12,%%ymm9\n vpbroadcastd 48+%c[ST]*0(%[x]),%%ymm10\n vpbroadcastd 48+%c[ST]*3(%[x]),%%ymm12\n vpaddd %%ymm13,%%ymm14,%%ymm13\n vpmaddwd %%ymm10,%%ymm0,%%ymm14\n "
        "vpbroadcastd 48+%c[ST]*2(%[x]),%%ymm10\n vpmaddwd %%ymm10,%%ymm3,%%ymm10\n vpaddd %%ymm5,%%ymm10,%%ymm10\n vpmaddwd %%ymm12,%%ymm4,%%ymm12\n vpackssdw %%ymm15,%%ymm8,%%ymm8\n vpaddb (%[far]),%%ymm6,%%ymm15\n "
        "vpaddusb 32(%[far]),%%ymm15,%%ymm15\n vpaddd %%ymm12,%%ymm10,%%ymm10\n vpand %%ymm13,%%ymm9,%%ymm12\n vpaddd %%ymm2,%%ymm14,%%ymm9\n vpmaddwd %%ymm11,%%ymm1,%%ymm13\n vpaddd %%ymm13,%%ymm9,%%ymm14\n "
        "vpmaxub %%ymm15,%%ymm7,%%ymm11\n vpand %%ymm14,%%ymm10,%%ymm9\n vpackssdw %%ymm9,%%ymm12,%%ymm13\n vpcmpeqb %%ymm15,%%ymm11,%%ymm10\n vpacksswb %%ymm13,%%ymm8,%%ymm14\n vpandn %%ymm10,%%ymm14,%%ymm9\n vpmovmskb %%ymm9,%k[k]\n "
        "rorx $8,%k[k],%k[j]\n or %[j],%[k]\n rorx $4,%k[k],%k[j]\n or %[j],%[k]\n pext %k[by],%k[k],%k[k]\n mov %b[k],(%[o])\n "
        "add $64,%[far]\n add $60,%[x]\n add %[hit],%[o]\n cmp %[end],%[far]\n jne 1b"
        : [x] "+&r"(x), [far] "+&r"(far), [o] "+&r"(o), [k] "=&r"(k), [j] "=&r"(t)
        : "x"(y0), "x"(y1), "x"(y2), "x"(y3), "x"(y4), "x"(y5), "x"(y6),
          "x"(y7), [by] "r"(0xf000f), [end] "r"(r.far[U]), [hit] "i"(sizeof *r.hit), [ST] "i"(4 * ST)
        : "cc", "memory", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
#else
    for (int u = 0; u < U; u++, x += 15, o += sizeof *r.hit) {
      // Sign bit set: column i + 1 of the tile is far from the middle of the group in both chains.
      auto far = [&](int i) __attribute__((always_inline)) {
        auto d = [&](int h) __attribute__((always_inline)) {
          return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(xy[h], d32(x[2 * h * ST + i])), n[h]),
                                  _mm256_madd_epi16(zc[h], d32(x[(2 * h + 1) * ST + i])));
        };
        return _mm256_and_si256(d(0), d(1));
      };
      const Y t = _mm256_packs_epi16(_mm256_packs_epi32(far(0), far(4)), _mm256_packs_epi32(far(8), far(12))),
              s = _mm256_adds_epu8(_mm256_add_epi8(row, r.far[u][0]), r.far[u][1]);
      // Bytes lie as 4 columns x 4 groups in each half of the vector: OR over the columns, one bit per group remains.
      uint32_t k = _mm256_movemask_epi8(_mm256_andnot_si256(t, _mm256_cmpeq_epi8(_mm256_max_epu8(s, room), s)));
      k |= k >> 8;
      k |= k >> 4;
      *o = (k & 15) | (k >> 12 & 240);
    }
#endif
  }
}

#ifdef S128_SSE2
#include "tri_sse2.h"
#else
// Sums tile u of the columns against the groups named in r.hit[u] and writes w.out[u]: eight sums (N1 .. M2) of 16
// words each. count() must have filled r.row and r.col[17..19].
static __attribute__((noinline)) void tile(Work& w, int u) {
  Room& r = *w.room;
  const int G = (w.m + 3) >> 2;
  Y* const c = r.col;
  uint16_t(*out)[16] = w.out[u];
  bool more = false;
#ifdef S128_MAC
  for (int h = 0; h < 2; h++) cnt::columns(c + 8 * h, w.q[2 * h] + 15 * u, w.q[2 * h + 1] + 15 * u, w.unit + h);
#else
  for (int k = 0; k < 4; k++) cnt::columns(c + 4 * k, w.q[k] + 15 * u);
#endif
  st(c + 16, _mm256_xor_si256(twice(w.u + 15 * u), b8(-128)));  // positions, top bit flipped for the signed compare
  for (int k = 0; 64 * k < G; k++)
    // Batches of at most FILL groups. The second condition runs one empty batch if no group was hit, so that out is
    // always written.
    for (uint64_t all = _bzhi_u64(r.hit[u][k], std::min(G - 64 * k, 64)); all || !more && 64 * k + 64 >= G;) {
      uint64_t on = all & _pdep_u64(1ull << FILL, all) - 1;  // the lowest FILL set bits of all
      all ^= on;
      Y* g = r.got;
      if (on) {
        const cnt::Roots root;
        // The loop is staggered: the roots of one group are taken while the squared distances of the next are formed.
        const Y(*const row)[8] = r.row + 64 * k, *x = row[_tzcnt_u64(on)];
        // Squared distances of two pairs of the group to the columns; bit 0 of k: chain A or B, bit 1: which two pairs.
        auto step = [&](int k) __attribute__((always_inline)) {
          return root.step<true>(c + 8 * (k & 1), x + 3 * (k & 1), k >> 1);
        };
        // Stores the distances in A and in B, and for each the mask of the couples that count, from the separation of
        // column and pair along the line (at least SEP) and the threshold cnt::OUTSIDE.
        auto rest = [&](Y i, Y j, int h) __attribute__((always_inline)) {
          const Y a = root.of(i), b = root.of(j),
                  in = _mm256_and_si256(_mm256_cmpgt_epi8(_mm256_add_epi8(c[16], cnt::row(x + 6, h)), c[17]), c[19]);
          st(g, a);
          st(g + 1, b);
          st(g + 2, _mm256_cmpgt_epi8(a, in));
          st(g + 3, _mm256_cmpgt_epi8(b, in));
          g += 4;
        };
// The loop of the #else branch in assembly; the instruction order affects speed only.
#if SS_AVX2
        register Y a __asm__("ymm12") = step(0), b __asm__("ymm13") = step(1), d __asm__("ymm14") = step(2),
                     e __asm__("ymm15") = step(3);
        if (on &= on - 1) {
          const Y* y;
          register Y far __asm__("ymm8") = root.far, near __asm__("ymm3") = root.near, odd __asm__("ymm4") = root.odd;
          __asm__(
              ".p2align 6\n 1:\n"
              "vpaddb %%ymm12,%%ymm12,%%ymm0\n vpsrlw $2,%%ymm12,%%ymm1\n mov %[x],%[y]\n vmovsldup 192(%[y]),%%ymm2\n vpsrlw $2,%%ymm13,%%ymm5\n vpand 576(%[c]),%%ymm1,%%ymm6\n tzcnt %[on],%[x]\n vpaddb 512(%[c]),%%ymm2,%%ymm7\n "
              "vpshufb %%ymm6,%%ymm3,%%ymm9\n vpshufb %%ymm6,%%ymm8,%%ymm10\n vpblendvb %%ymm0,%%ymm9,%%ymm10,%%ymm11\n shl $8,%[x]\n vpavgb %%ymm11,%%ymm12,%%ymm1\n vpand 576(%[c]),%%ymm5,%%ymm2\n vpcmpgtb 544(%[c]),%%ymm7,%%ymm6\n "
              "vpaddb %%ymm13,%%ymm13,%%ymm10\n add %[row],%[x]\n vpshufb %%ymm2,%%ymm8,%%ymm0\n vpshufb %%ymm2,%%ymm3,%%ymm9\n vpblendvb %%ymm10,%%ymm9,%%ymm0,%%ymm11\n vmovshdup 192(%[y]),%%ymm5\n vpsrlw $2,%%ymm14,%%ymm7\n "
              "vpsrlw $2,%%ymm15,%%ymm2\n vpavgb %%ymm1,%%ymm12,%%ymm0\n vpand 576(%[c]),%%ymm7,%%ymm10\n vpand 576(%[c]),%%ymm2,%%ymm9\n vmovdqa %%ymm0,0(%[g])\n vpavgb %%ymm11,%%ymm13,%%ymm1\n vpand 608(%[c]),%%ymm6,%%ymm7\n "
              "vmovsldup 0(%[x]),%%ymm2\n vmovsldup 64(%[x]),%%ymm11\n vpcmpgtb %%ymm7,%%ymm0,%%ymm6\n vmovdqa %%ymm6,64(%[g])\n vpshufb %%ymm10,%%ymm3,%%ymm0\n vpaddb %%ymm14,%%ymm14,%%ymm6\n vpavgb %%ymm1,%%ymm13,%%ymm1\n "
              "vpshufb %%ymm10,%%ymm8,%%ymm10\n vpmaddwd 0(%[c]),%%ymm2,%%ymm12\n vpmaddwd 32(%[c]),%%ymm2,%%ymm13\n vpblendvb %%ymm6,%%ymm0,%%ymm10,%%ymm10\n vmovdqa %%ymm1,32(%[g])\n vpshufb %%ymm9,%%ymm8,%%ymm0\n "
              "vpcmpgtb %%ymm7,%%ymm1,%%ymm6\n vpshufb %%ymm9,%%ymm3,%%ymm1\n vpaddb %%ymm15,%%ymm15,%%ymm7\n vpaddb 512(%[c]),%%ymm5,%%ymm9\n vmovdqa %%ymm6,96(%[g])\n vpmaddwd 96(%[c]),%%ymm2,%%ymm5\n vpmaddwd 64(%[c]),%%ymm2,%%ymm6\n "
              "vpblendvb %%ymm7,%%ymm1,%%ymm0,%%ymm2\n vpcmpgtb 544(%[c]),%%ymm9,%%ymm0\n vpavgb %%ymm10,%%ymm14,%%ymm7\n vmovsldup 32(%[x]),%%ymm1\n vpavgb %%ymm7,%%ymm14,%%ymm9\n vpmaddwd 160(%[c]),%%ymm1,%%ymm10\n "
              "vpmaddwd 128(%[c]),%%ymm1,%%ymm7\n vpmaddwd 192(%[c]),%%ymm1,%%ymm14\n vpavgb %%ymm2,%%ymm15,%%ymm2\n vmovdqa %%ymm9,128(%[g])\n vpand 608(%[c]),%%ymm0,%%ymm0\n vpmaddwd 224(%[c]),%%ymm1,%%ymm1\n vpavgb %%ymm2,%%ymm15,%%ymm2\n "
              "vmovdqa %%ymm2,160(%[g])\n vpaddd %%ymm11,%%ymm6,%%ymm6\n vmovsldup 128(%[x]),%%ymm15\n vpcmpgtb %%ymm0,%%ymm9,%%ymm9\n vmovdqa %%ymm9,192(%[g])\n vpaddd %%ymm6,%%ymm14,%%ymm9\n vpaddd %%ymm11,%%ymm5,%%ymm6\n "
              "vmovsldup 96(%[x]),%%ymm5\n vpmaddwd 288(%[c]),%%ymm5,%%ymm14\n vpaddd %%ymm11,%%ymm13,%%ymm13\n vpaddd %%ymm11,%%ymm12,%%ymm11\n vpaddd %%ymm11,%%ymm7,%%ymm7\n vpmaddwd 320(%[c]),%%ymm5,%%ymm11\n vpaddd %%ymm6,%%ymm1,%%ymm1\n "
              "vpaddd %%ymm13,%%ymm10,%%ymm6\n vpackssdw %%ymm6,%%ymm7,%%ymm10\n vpsrlw $8,%%ymm10,%%ymm7\n vpmaddwd 416(%[c]),%%ymm15,%%ymm6\n vmovsldup 160(%[x]),%%ymm10\n vpmaddwd 256(%[c]),%%ymm5,%%ymm12\n vpmaddwd 352(%[c]),%%ymm5,%%ymm5\n "
              "vpackssdw %%ymm1,%%ymm9,%%ymm9\n vpaddd %%ymm10,%%ymm12,%%ymm1\n vpcmpgtb %%ymm0,%%ymm2,%%ymm2\n vmovdqa %%ymm2,224(%[g])\n add $256,%[g]\n vpmaddwd 384(%[c]),%%ymm15,%%ymm0\n vmovshdup 32(%[x]),%%ymm2\n blsr %[on],%[on]\n "
              "vpblendvb %%ymm4,%%ymm9,%%ymm7,%%ymm12\n vmovshdup 0(%[x]),%%ymm7\n vpaddd %%ymm1,%%ymm0,%%ymm9\n vpaddd %%ymm10,%%ymm14,%%ymm0\n vpmaddwd 480(%[c]),%%ymm15,%%ymm1\n vpmaddwd 160(%[c]),%%ymm2,%%ymm14\n "
              "vpmaddwd 0(%[c]),%%ymm7,%%ymm13\n vpmaddwd 448(%[c]),%%ymm15,%%ymm15\n vpaddd %%ymm0,%%ymm6,%%ymm6\n vpackssdw %%ymm6,%%ymm9,%%ymm0\n vmovshdup 64(%[x]),%%ymm9\n vpmaddwd 32(%[c]),%%ymm7,%%ymm6\n vpaddd %%ymm10,%%ymm11,%%ymm11\n "
              "vpaddd %%ymm11,%%ymm15,%%ymm11\n vpaddd %%ymm10,%%ymm5,%%ymm5\n vpmaddwd 128(%[c]),%%ymm2,%%ymm10\n vpmaddwd 64(%[c]),%%ymm7,%%ymm15\n vpaddd %%ymm9,%%ymm13,%%ymm13\n vpmaddwd 96(%[c]),%%ymm7,%%ymm7\n "
              "vpaddd %%ymm5,%%ymm1,%%ymm1\n vpmaddwd 224(%[c]),%%ymm2,%%ymm5\n vpaddd %%ymm13,%%ymm10,%%ymm10\n vpackssdw %%ymm1,%%ymm11,%%ymm1\n vpsrlw $8,%%ymm0,%%ymm11\n vpblendvb %%ymm4,%%ymm1,%%ymm11,%%ymm13\n "
              "vpaddd %%ymm9,%%ymm15,%%ymm0\n vmovshdup 96(%[x]),%%ymm11\n vpmaddwd 320(%[c]),%%ymm11,%%ymm1\n vpaddd %%ymm9,%%ymm6,%%ymm6\n vpaddd %%ymm9,%%ymm7,%%ymm7\n vmovshdup 128(%[x]),%%ymm9\n vpaddd %%ymm6,%%ymm14,%%ymm6\n "
              "vpmaddwd 256(%[c]),%%ymm11,%%ymm14\n vpmaddwd 192(%[c]),%%ymm2,%%ymm2\n vpmaddwd 288(%[c]),%%ymm11,%%ymm15\n vpaddd %%ymm7,%%ymm5,%%ymm5\n vmovshdup 160(%[x]),%%ymm7\n vpmaddwd 352(%[c]),%%ymm11,%%ymm11\n "
              "vpaddd %%ymm0,%%ymm2,%%ymm2\n vpackssdw %%ymm5,%%ymm2,%%ymm0\n vpaddd %%ymm7,%%ymm14,%%ymm2\n vpackssdw %%ymm6,%%ymm10,%%ymm5\n vpaddd %%ymm7,%%ymm11,%%ymm6\n vpmaddwd 416(%[c]),%%ymm9,%%ymm10\n vpsrlw $8,%%ymm5,%%ymm11\n "
              "vpaddd %%ymm7,%%ymm1,%%ymm5\n vpmaddwd 384(%[c]),%%ymm9,%%ymm1\n vpaddd %%ymm7,%%ymm15,%%ymm7\n vpmaddwd 480(%[c]),%%ymm9,%%ymm14\n vpaddd %%ymm6,%%ymm14,%%ymm6\n vpmaddwd 448(%[c]),%%ymm9,%%ymm9\n vpaddd %%ymm7,%%ymm10,%%ymm10\n "
              "vpaddd %%ymm5,%%ymm9,%%ymm7\n vpaddd %%ymm2,%%ymm1,%%ymm5\n vpblendvb %%ymm4,%%ymm0,%%ymm11,%%ymm14\n vpackssdw %%ymm10,%%ymm5,%%ymm9\n vpackssdw %%ymm6,%%ymm7,%%ymm2\n vpsrlw $8,%%ymm9,%%ymm1\n "
              "vpblendvb %%ymm4,%%ymm2,%%ymm1,%%ymm15\n "
              "jnz 1b"
              : "+x"(a), "+x"(b), "+x"(d), "+x"(e), [x] "+&r"(x), [y] "=&r"(y), [g] "+&r"(g), [on] "+&r"(on)
              : "x"(far), "x"(near), "x"(odd), [c] "r"(c), [row] "r"(row)
              : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm5", "ymm6", "ymm7", "ymm9", "ymm10", "ymm11");
        }
#else
        Y a = step(0), b = step(1), d = step(2), e = step(3);
        while (on &= on - 1) {
          rest(a, b, 0);
          rest(d, e, 1);
          x = row[_tzcnt_u64(on)];
          a = step(0);
          b = step(1);
          d = step(2);
          e = step(3);
        }
#endif
        rest(a, b, 0);
        rest(d, e, 1);
      }
// In assembly, two sets of four vectors per turn; the order affects speed only.
#if SS_AVX2
      register Y n1 __asm__("ymm8") = _mm256_setzero_si256(), n2 __asm__("ymm9") = n1, c1 __asm__("ymm10") = n1,
                    c2 __asm__("ymm11") = n1, p1 __asm__("ymm12") = n1, p2 __asm__("ymm13") = n1,
                    m1 __asm__("ymm14") = n1, m2 __asm__("ymm15") = n1;
      if (const Y* x = r.got; x != g) {
        register Y tab __asm__("ymm0") = ld(T2.kept), lift __asm__("ymm1") = ld(T2.lift),
                       most __asm__("ymm2") = ld(T2.most);
        __asm__(
            ".p2align 6\n 1:\n"
            "add $256,%[x]\n vmovdqa -256(%[x]),%%ymm3\n vmovdqa -224(%[x]),%%ymm4\n vpsubb -223(%[x]),%%ymm3,%%ymm5\n vpsubb %%ymm4,%%ymm3,%%ymm6\n vpabsb %%ymm6,%%ymm7\n vpsubb -255(%[x]),%%ymm4,%%ymm3\n vpabsb %%ymm5,%%ymm6\n "
            "vmovdqa -192(%[x]),%%ymm4\n vpabsb %%ymm3,%%ymm5\n vpaddb %%ymm1,%%ymm7,%%ymm3\n vpminsb %%ymm2,%%ymm3,%%ymm7\n vpshufb %%ymm7,%%ymm0,%%ymm3\n vpaddb %%ymm1,%%ymm6,%%ymm7\n vpsubb %%ymm4,%%ymm8,%%ymm8\n "
            "vpminsb %%ymm2,%%ymm7,%%ymm6\n vpaddb %%ymm1,%%ymm5,%%ymm7\n vpminsb %%ymm2,%%ymm7,%%ymm5\n vpshufb %%ymm6,%%ymm0,%%ymm7\n vpand %%ymm4,%%ymm7,%%ymm6\n vpshufb %%ymm5,%%ymm0,%%ymm5\n vpaddb %%ymm6,%%ymm12,%%ymm12\n "
            "vpand -191(%[x]),%%ymm5,%%ymm6\n vpand %%ymm4,%%ymm3,%%ymm4\n vpaddb %%ymm4,%%ymm10,%%ymm10\n vmovdqa -160(%[x]),%%ymm4\n vpand %%ymm4,%%ymm3,%%ymm3\n vpsubb %%ymm4,%%ymm9,%%ymm9\n vpaddb %%ymm6,%%ymm14,%%ymm14\n "
            "vpand %%ymm4,%%ymm5,%%ymm6\n vpaddb %%ymm3,%%ymm11,%%ymm11\n vmovdqa -96(%[x]),%%ymm4\n vmovdqa -128(%[x]),%%ymm5\n vpsubb %%ymm4,%%ymm5,%%ymm3\n vpsubb -127(%[x]),%%ymm4,%%ymm4\n vpabsb %%ymm3,%%ymm3\n "
            "vpaddb %%ymm1,%%ymm3,%%ymm3\n vpsubb -95(%[x]),%%ymm5,%%ymm5\n vpminsb %%ymm2,%%ymm3,%%ymm3\n vpshufb %%ymm3,%%ymm0,%%ymm3\n vpabsb %%ymm5,%%ymm5\n vpabsb %%ymm4,%%ymm4\n vpaddb %%ymm1,%%ymm5,%%ymm5\n "
            "vpaddb %%ymm6,%%ymm15,%%ymm15\n vpand -159(%[x]),%%ymm7,%%ymm6\n vpaddb %%ymm6,%%ymm13,%%ymm13\n vmovdqa -64(%[x]),%%ymm7\n vpand %%ymm7,%%ymm3,%%ymm6\n vpminsb %%ymm2,%%ymm5,%%ymm5\n vpshufb %%ymm5,%%ymm0,%%ymm5\n "
            "vpaddb %%ymm6,%%ymm10,%%ymm10\n vmovdqa -32(%[x]),%%ymm6\n vpsubb %%ymm7,%%ymm8,%%ymm8\n vpsubb %%ymm6,%%ymm9,%%ymm9\n vpaddb %%ymm1,%%ymm4,%%ymm4\n vpminsb %%ymm2,%%ymm4,%%ymm4\n vpand %%ymm7,%%ymm5,%%ymm7\n "
            "vpshufb %%ymm4,%%ymm0,%%ymm4\n vpand %%ymm6,%%ymm3,%%ymm3\n vpaddb %%ymm3,%%ymm11,%%ymm11\n vpand %%ymm6,%%ymm4,%%ymm3\n vpand -63(%[x]),%%ymm4,%%ymm6\n vpaddb %%ymm6,%%ymm14,%%ymm14\n cmp %[x],%[g]\n "
            "vpaddb %%ymm3,%%ymm15,%%ymm15\n vpand -31(%[x]),%%ymm5,%%ymm4\n vpaddb %%ymm4,%%ymm13,%%ymm13\n vpaddb %%ymm7,%%ymm12,%%ymm12\n"
            "jnz 1b"
            : "+x"(n1), "+x"(n2), "+x"(c1), "+x"(c2), "+x"(p1), "+x"(p2), "+x"(m1), "+x"(m2), [x] "+&r"(x)
            : "x"(tab), "x"(lift), "x"(most), [g] "r"(g)
            : "cc", "memory", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7");
      }
// NEON form of the same sums, on halves of 16 bytes; the difference indexes the table directly.
#elif defined S128_MAC
      uint8x16_t z[2][8] = {};
      const auto tab = ne_t2(_mm256_and_si256(ld(cnt::TB.kept), b8(7)));
      for (const char* x = (const char*)r.got; x != (const char*)g; x += 128)
        for (int h = 0; h < 2; h++) {
          auto at = [&](int k) { return NE_u8(cnt::lq(x + 16 * h + k)); };
          uint8x16_t* s = z[h];
          const uint8x16_t a = at(0), b = at(32), i = at(64), j = at(96), o = vqtbl2q_u8(tab, vabdq_u8(a, b)),
                           p = vqtbl2q_u8(tab, vabdq_u8(a, at(33))), m = vqtbl2q_u8(tab, vabdq_u8(at(1), b));
          s[0] -= i;
          s[1] -= j;
          s[2] += o & i;
          s[3] += o & j;
          s[4] += p & i;
          s[5] += p & at(97);
          s[6] += m & at(65);
          s[7] += m & j;
        }
      auto of = [&](int k) { return s128_mki(NE_I(z[0][k]), NE_I(z[1][k])); };
      const Y n1 = of(0), n2 = of(1), c1 = of(2), c2 = of(3), p1 = of(4), p2 = of(5), m1 = of(6), m2 = of(7);
#endif
      // Widens a byte sum to 16 words and stores it, or adds it to earlier batches. The sums from P1 on leave out the
      // last column, which has no neighbour in the vector.
      auto put = [&](int i, Y s) __attribute__((always_inline)) {
        s = cnt::both(s, ld(T2.one[i >= P1]));
        st(out[i], more ? _mm256_add_epi16(s, ld(out[i])) : s);
      };
      put(N1, n1);
      put(N2, n2);
      put(C1, c1);
      put(C2, c2);
      put(P1, p1);
      put(P2, p2);
      put(M1, m1);
      put(M2, m2);
      more = true;
    }
}

// Fills w.out for a line laid out by Lay and returns the number of tiles. also: passed on to lists().
template <class Also> static inline int count(Work& w, Also& also) {
  const int U = (w.M + 13) / 15, G = (w.m + 3) >> 2;
  Room& r = *w.room;
  const Y two = ld(cnt::T2.two);
  lists(w, U, also);
  // The vectors of every group of four pairs: coordinates in both chains, then the positions.
  for (int i = 0; i < G; i++) {
    int v;
    memcpy(&v, w.v + 4 * i, 4);
    for (int h = 0; h < 2; h++) cnt::rows(r.row[i] + 3 * h, w.p[2 * h] + 4 * i, w.p[2 * h + 1] + 4 * i, w.unit + h);
    st(r.row[i] + 6, _mm256_shuffle_epi8(d32(v), two));
  }
  // Constants that tile() reads beside the columns: the bound of the separation test, a byte mask, cnt::OUTSIDE.
  st(r.col + 17, b8(2 * SEP - 2 - 128));
  st(r.col + 18, ld(cnt::T2.four));
  st(r.col + 19, b8(cnt::OUTSIDE));
  for (int u = 0; u < U; u++) tile(w, u);
  return U;
}
#endif

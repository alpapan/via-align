// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tail2.h: part of tail_src.h, the 256-bit form of meet() and longest(); it gives the same positions.
// Two alignments p and q share one chain. A run is the overlap, in that chain, of a block of p with a block of q.
// A vector of sixteen 16-bit lanes holds eight blocks of p, once in each 128-bit half. The blocks of q lie with the
// even-numbered ones in the low half and the odd-numbered ones in the high half.
// A binary search over the odd blocks and one test of an even block find the last two blocks of q that begin before the
// end of a block of p. Each half of the vector then handles one of these two runs.
// Runs are numbered 2 * (block of p) + (0 for the earlier, 1 for the later block of q), 0 to 31. The tables allow up to
// 16 blocks of p and 15 of q.

namespace y {
V3_NAMES

// Constant shuffle patterns and lane masks of this file, built at compile time.
struct alignas(32) Tab {
  // p[f], q[f]: byte shuffles (per 128-bit half) that put field f (a, b, n) of eight blocks into lanes: p in block
  // order, q with blocks 0, 2, 4, 6 before 1, 3, 5, 7. at[r]: index in Met::at of run number r.
  uint8_t p[3][32], q[3][32], at[32];
  // from[n]: all ones in the lanes of blocks n and up of q; upto[n]: all ones in the lanes of the first n blocks of p.
  // lane[H]: 31 - run number of each lane, for the first (H = 0) or second eight blocks of p. by[h]: 1 or -1 in all
  // lanes, for side h.
  uint16_t from[16][16], upto[17][16], lane[2][16], by[2][16];
  uint32_t under[33];  // under[i]: 31 - i in both 16-bit halves

  constexpr Tab() : p(), q(), at(), from(), upto(), lane(), by(), under() {
    for (int i = 0; i < 32; i++) {
      const int j = i / 2 % 8;
      at[i] = (i & 16) | (i & 1) << 3 | (i >> 1 & 7);
      for (int f = 0; f < 3; f++)
        p[f][i] = (3 * j + f) % 8 * 2 + i % 2, q[f][i] = (3 * (j % 4 * 2 + j / 4) + f) % 8 * 2 + i % 2;
    }
    for (int j = 0; j < 16; j++) {
      lane[0][j] = 31 - (j % 8 * 2 + j / 8), lane[1][j] = lane[0][j] - 16, by[0][j] = 1, by[1][j] = -1;
      for (int n = 0; n < 17; n++) {
        upto[n][j] = -(j % 8 < n);
        if (n < 16) from[n][j] = -(j % 8 * 2 + j / 8 >= n);
      }
    }
    for (int i = 0; i < 33; i++) under[i] = uint16_t(31 - i) * 0x10001u;
  }
};

inline constexpr Tab T;

// The runs of one pair of alignments: filled by meet() and more(), read by longest(). odd, even: starts of the odd or
// even blocks of q in both halves, sign bit flipped for signed compares. s, end, d: start, end and offset to the other
// chain of the blocks of q, even ones low, odd ones high.
struct alignas(32) Met {
  Y odd, even, s, end, d, key[2];  // key[H]: per run, length (at most 2047) << 5 | 31 - run number
  uint16_t at[2][32];  // start of each run in the other chain of p [0], of q [1]
  const Blk* p;
  // p, np, h: blocks, block count and side of p, kept for more().
  int np, h;
  uint32_t runs;  // bit r: run r has at least cpl::MINB residues
};

// Splits eight blocks per 128-bit half, given as three consecutive vectors w (a, b, n interleaved), into lanes ordered
// by the shuffles `to`. c: start in the shared chain (h = 0: field a, h = 1: field b); n: length; d: what is added to a
// position in that chain to reach the other chain.
V3_IN void fields(const Y* w, const uint8_t (*to)[32], int h, Y& c, Y& n, Y& d) {
  const Y a = look(_mm256_blend_epi16(_mm256_blend_epi16(w[0], w[1], 0x92), w[2], 0x24), ld(to[0])),
          b = look(_mm256_blend_epi16(_mm256_blend_epi16(w[0], w[1], 0x24), w[2], 0x49), ld(to[1])), by = ld(T.by[h]);
  n = look(_mm256_blend_epi16(_mm256_blend_epi16(w[0], w[1], 0x49), w[2], 0x92), ld(to[2]));
  c = pick(a, b, by);
  d = _mm256_sign_epi16(_mm256_sub_epi16(b, a), by);
}

// Computes the two runs of each of up to eight blocks P[0..np) against the blocks of q (odd .. dq as in Met) and stores
// keys and start positions in half H of m. Returns a 16-bit mask, by run number within this half, of the runs with at
// least cpl::MINB residues. Reads 48 bytes at P whatever np is.
template <int H> V3_IN uint32_t half(Met& m, const Blk* P, int np, int h, Y odd, Y even, Y s, Y end, Y dq) {
  const Y w[3] = {bq(P), bq((const char*)P + 16), bq((const char*)P + 32)};
  Y p0, n, dp;
  fields(w, T.p, h, p0, n, dp);
  // p1: end of each block, 0 in unused lanes, so that their runs are empty; x: the same with the sign bit flipped.
  const Y p1 = both(_mm256_add_epi16(p0, n), ld(T.upto[np])), x = other(p1, w16(-32768));
  auto under = [&](Y t, Y i) __attribute__((always_inline)) { return _mm256_cmpgt_epi16(x, look(t, i)); };
  // Binary search in three steps. e holds in each lane the byte pair that selects a 16-bit lane for the shuffle (0x100
  // = lane 0, 0x202 a lane); it ends as the number of odd blocks of q, among the first seven, that begin before p1.
  Y e = either(both(under(odd, w16(0x706)), w16(0x808)), w16(0x100));
  e = _mm256_add_epi16(e, both(under(odd, _mm256_add_epi16(e, w16(0x202))), w16(0x404)));
  e = _mm256_add_epi16(e, both(under(odd, e), w16(0x202)));
  // last: even block e also begins before p1. The high half takes odd block e - 1, the low half even block e if `last`,
  // else e - 1. An index below 0 makes the shuffle return 0.
  const Y last = under(even, e),
          i = _mm256_add_epi16(_mm256_sub_epi16(e, w16(0x202)),
                               both(last, _mm256_setr_epi64x(0x202020202020202, 0x202020202020202, 0, 0))),
          from = _mm256_max_epu16(p0, look(s, i));
  // Swaps the halves where `last` is set, so that the low half always holds the earlier of the two runs.
  auto turn = [&](Y v) __attribute__((always_inline)) { return pick(v, _mm256_permute2x128_si256(v, v, 1), last); };
  const Y len = _mm256_min_epu16(turn(_mm256_subs_epu16(_mm256_min_epu16(p1, look(end, i)), from)), w16(2047));
  st(m.key + H, either(_mm256_slli_epi16(len, 5), ld(T.lane[H])));
  st(m.at[0] + 16 * H, turn(_mm256_add_epi16(from, dp)));
  st(m.at[1] + 16 * H, turn(_mm256_add_epi16(from, look(dq, i))));
  // Two mask bits per lane: even bits are taken from the low half and odd bits from the high half, giving run order.
  const uint32_t k = _mm256_movemask_epi8(_mm256_cmpgt_epi16(len, w16(cpl::MINB - 1)));
  return (k & 0x5555) | (k >> 16 & 0xaaaa);
}

// Lays out the blocks of q, stores them in m and computes the runs of the first eight blocks of p. Returns true if p
// has more than eight blocks, in which case more() must follow. Reads 48 bytes at q.b whatever q.nb is.
V3_IN bool meet(Way p, Way q, Met& m) {
  narrow(p, q);
  // R: blocks 8 and up of q, or the first eight again if there are none (masked out below by T.from).
  const char *Q = (const char*)q.b, *R = Q + (q.nb > 8) * 48;
  const Y w[3] = {two(Q, R), two(Q + 16, R + 16), two(Q + 32, R + 32)};
  Y s, n, d;
  fields(w, T.q, q.h, s, n, d);
  // Moves the even blocks of both groups of eight into the low half and the odd ones into the high half.
  auto sides = [](Y v) __attribute__((always_inline)) { return _mm256_permute4x64_epi64(v, 0xd8); };
  const Y end = sides(_mm256_add_epi16(s, n));
  s = sides(s);
  d = sides(d);
  // Unused blocks get the start 0xffff, so that the search never passes them.
  const Y x = other(either(s, ld(T.from[q.nb])), w16(-32768)), odd = _mm256_permute2x128_si256(x, x, 0x11),
          even = _mm256_permute2x128_si256(x, x, 0);
  st(&m.odd, odd);
  st(&m.even, even);
  st(&m.s, s);
  st(&m.end, end);
  st(&m.d, d);
  st(m.key + 1, zero());
  m.p = p.b;
  m.np = p.nb;
  m.h = p.h;
  m.runs = half<0>(m, p.b, p.nb, p.h, odd, even, s, end, d);
  return p.nb > 8;
}

// The runs of blocks 8 and up of p; call only after meet() has returned true.
V3_IN void more(Met& m) { m.runs |= half<1>(m, m.p + 8, m.np - 8, m.h, m.odd, m.even, m.s, m.end, m.d) << 16; }

// Splits the runs of m.runs by count into a first half (the larger if the count is odd) and the rest, and finds the
// longest run at run numbers before the split and the longest from it on; ties go to the lower run number. The low 16
// bits of each result belong to the first, the high 16 to the second. key: the bitwise complements of their keys; x, y:
// their starts in the other chain of p and of q.
V3_IN void longest(const Met& m, uint32_t* key, uint32_t* x, uint32_t* y) {
  // bar: 31 - number of the first run of the second part (-1 if there is none); lanes whose low five bits exceed it
  // belong to the first part.
  const Y bar = bd(T.under + _tzcnt_u32(_pdep_u32(1u << (__builtin_popcount(m.runs) + 1 >> 1), m.runs))), k0 = m.key[0],
          k1 = m.key[1], e0 = _mm256_cmpgt_epi16(both(k0, w16(31)), bar),
          e1 = _mm256_cmpgt_epi16(both(k1, w16(31)), bar), a = _mm256_max_epu16(both(k0, e0), both(k1, e1)),
          b = _mm256_max_epu16(but(k0, e0), but(k1, e1)),
          v = other(_mm256_max_epu16(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)),
                    d32(-1));
  // The minimum of the complemented keys is the maximum key; its low five bits, complemented, are the run number.
  const uint32_t k = _mm_cvtsi128_si32(_mm_unpacklo_epi16(_mm_minpos_epu16(_mm256_castsi256_si128(v)),
                                                          _mm_minpos_epu16(_mm256_extracti128_si256(v, 1)))),
                 i = T.at[k & 31], j = T.at[k >> 16 & 31];
  *key = k;
  *x = m.at[0][i] | m.at[0][j] << 16;
  *y = m.at[1][i] | m.at[1][j] << 16;
}
}

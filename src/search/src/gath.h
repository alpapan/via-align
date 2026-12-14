// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gath.h: lays the aligned pairs of an alignment side by side, as contiguous arrays, for the counting kernels of cnt.h.
// The place of a pair is its index in this order, 0 to m - 1; blocks shorter than MINB are left out and at most CAP
// pairs are taken.
// A mark is set at the place where each block starts, and the number of marks up to a place names the block of that
// pair.
// The points of 16 successive pairs are picked from two vector loads per chain: the 16 residues from the first pair on
// and the 16 that end at the last pair.
// Builds with SS_NARROW take the functions from gath2.h instead of those below.

#pragma once
#include "common.h"
#include "cnt.h"
#include "v8.h"

namespace gath {
typedef __m512i I;

// SEP, MINB (shortest block that is read) and CAP (most pairs) are those of cpl. NB: room for per-block arrays, the
// most blocks that CAP pairs can form plus spare entries for vector loads and stores.
enum { SEP = cpl::SEP, MINB = cpl::MINB, CAP = cpl::CAP, NB = CAP / MINB + 64 };

// Scratch of one gather() call; the caller owns it and uses it again. mark must be all zero on entry and is left so.
struct alignas(64) Work {
  uint32_t ab[CAP + 64];  // by place: residues of the pair, a | b << 16
  uint8_t mark[CAP + 64];  // by place: 1 where a block starts; zero between calls
  uint32_t pad[16 + NB];  // from entry 16 on, by block: a | b << 16 less place * 0x10001
  uint16_t s[NB];  // by block: place of its first pair
  uint8_t e[3][NB];  // by block + 1: least gap of A and B up to 1, 2, 3 blocks on
#if SS_NARROW
  uint32_t to[NB + 16], by[2][NB];  // per-block tables used by gath2.h only
#endif
  // Bit sets by place. first: a block starts here (the bit of place m is set too). run: places p-3 to p lie in one
  // block.
  uint64_t pad0[8], first[CAP / 64 + 8], run[CAP / 64 + 8];
};

// Constant index vectors and broadcast words for the byte, word and lane permutations below; the one instance is TB.
struct alignas(64) Tabs {
  uint8_t reach[64], last[64], low[64], four[4][64], len[64], both[64], sides[64], quad[64], io[64];
  uint16_t ab[32];
  uint32_t at[16], step, ones, twos, top, span, wide, past, far;

  Tabs() {
    for (int i = 0; i < 64; i++) {
      reach[i] = i + SEP;  // place within a group of 64, plus SEP
      last[i] = 8 * (i & 7) + 7;  // index of the last byte of 64-bit word i & 7
      low[i] = i & 8;  // low byte of the own 64-bit word, within a 128-bit lane
      for (int u = 0; u < 4; u++) four[u][i] = 16 * u + (i >> 2);  // byte 16u + l into all bytes of 32-bit lane l
      len[i] = 6 * (i & 15) + 4;  // low byte of Blk::n of block i & 15 (a Blk has 6 bytes)
      both[i] = i & 1 ? 128 : i >> 2;  // byte l into both 16-bit halves of 32-bit lane l
      sides[i] = 4 * (i & 15) + (i >> 3 & 2);  // low bytes of 16 a halves, then of 16 b halves, twice
      quad[i] = i & 7 ? 128 : i >> 3;  // byte q into 64-bit word q, zero-extended
      io[i] = i;  // identity
      ab[i >> 1] = 3 * (i >> 2) + (i >> 1 & 1);  // 16-bit words Blk::a, Blk::b of block i >> 2
    }
    for (int i = 0; i < 16; i++) at[i] = i * 0x10001;  // lane number in both halves
    step = 0x100010;  // 16 in both halves: one vector of pairs further
    ones = 0x01010101;
    twos = 0x02020202;
    top = 0x7f007f;  // 127 in both halves
    span = 0x100010;  // 16 in both halves
    wide = 0x1f001f;  // 31 in both halves
    past = 0xfff0fff0;  // the bits from 16 up, in both halves
    far = 0x80000000;  // word stored for the spare pairs behind the last
  }
};

static const Tabs TB;
#if SS_NARROW
#include "gath2.h"
#else
// Inclusive prefix sum over the 64 bytes of z (modulo 256). The multiplication sums within each 64-bit word; the totals
// of the words before it (their last bytes, summed by sad) are then added to every byte of the word.
static inline I upto(I z) {
  const I k = _mm512_mullo_epi64(z, _mm512_set1_epi32(TB.ones));
  return _mm512_add_epi8(k, _mm512_shuffle_epi8(_mm512_sad_epu8(_mm512_maskz_permutexvar_epi8(
                                                                    0x7f3f1f0f07030100, _mm512_load_si512(TB.last), k),
                                                                _mm512_setzero_si512()),
                                                _mm512_load_si512(TB.low)));
}

// Writes g.pad, g.s and g.mark for the blocks of at least MINB pairs, j counting them, and returns the number of pairs.
// m holds the running place in both 16-bit halves. With CLIP a block that would pass CAP pairs is cut there and noted.
template <bool CLIP> static inline uint32_t blocks(const Blk* blk, const Blk* end, Work& g, size_t& j) {
  uint32_t m = 0;
  for (; blk != end; blk++) {
    uint32_t ab, n = blk->n;
    memcpy(&ab, blk, 4);
    if (CLIP && n > CAP - (m & 0xffff))
      n = CAP - (m & 0xffff), limit_note("room", "% blocks lay beyond the pairs that gath.h counts");
    g.pad[16 + j] = ab - m;
    g.s[j] = m;
    g.mark[m & 0xffff] = 1;
    // Branch-free skip: on is all ones for a block that is kept; else j and m stay, and the next block overwrites the
    // slot.
    const uint32_t on = -(n >= MINB);
    j -= (int)on;
    m += n * 0x10001 & on;
  }
  return m & 0xffff;
}

// General form, for any alignment: fills g.ab, g.first, g.run and w.back through the per-block arrays in memory, clears
// g.mark again and returns the number of pairs m. w.back[p] is the largest, over the next three blocks, of min(p + SEP
// - first place of that block, least gap of the two chains up to it), in saturated bytes.
static __attribute__((noinline)) uint32_t places(const Blk* blk, int nb, cnt::Work& w, Work& g) {
  uint32_t* const d = g.pad + 16;
  size_t j = 0;
  // Blocks rise in A, so the pairs cannot pass CAP unless the last block ends beyond residue CAP of A.
  const uint32_t m = __builtin_expect(nb && blk[nb - 1].a + blk[nb - 1].n > CAP, 0)
                         ? blocks<true>(blk, blk + nb, g, j)
                         : blocks<false>(blk, blk + nb, g, j);
  // Sentinels behind the last block: no gap, a mark at place m, and m as the start of the next four blocks.
  d[j] = *(d + j - 1);
  g.mark[m] = 1;
  const uint64_t m4 = m * 0x0001000100010001ull;
  memcpy(g.s + j, &m4, 8);
  // Gaps: the difference of residue less place between block u and block u + i + 1, the lesser of A and B, as a byte.
  for (size_t u = 0; u < j; u += 16)
    for (int i = 0; i < 3; i++) {
      const I x = _mm512_sub_epi16(_mm512_loadu_si512(d + u + i + 1), _mm512_load_si512(d + u));
      _mm_storeu_si128((__m128i*)(g.e[i] + u + 1),
                       _mm512_cvtusepi32_epi8(_mm512_min_epu16(x, _mm512_srli_epi32(x, 16))));
    }
  auto tb = [](const void* p) { return _mm512_load_si512(p); };
  auto all = [](uint32_t v) { return _mm512_set1_epi32(v); };
  const I zero = _mm512_setzero_si512();
  I at = tb(TB.at);
  j = 0;
  uint64_t was = 0;
  // 64 places a round; j counts the blocks that started in earlier rounds, so k indexes the arrays from j - 1 on.
  for (uint32_t p = 0; p <= m; p += 64) {
    const I z = _mm512_load_si512(g.mark + p);
    _mm512_store_si512(g.mark + p, zero);
    const uint64_t f = g.first[p >> 6] = _cvtmask64_u64(_mm512_test_epi8_mask(z, z));
    const I k = upto(z), d0 = _mm512_loadu_si512(d + j - 1), d1 = _mm512_loadu_si512(d + j + 15);
    for (int i = 0; i < 4; i++, at = _mm512_add_epi32(at, all(TB.step)))
      _mm512_store_si512(
          g.ab + p + 16 * i,
          _mm512_add_epi32(at, _mm512_permutex2var_epi32(d0, _mm512_permutexvar_epi8(tb(TB.four[i]), k), d1)));
    // Starts of the following blocks relative to p, limited to 127 so that their low bytes can be picked by 2k, 2k + 2,
    // 2k + 4.
    const I s = _mm512_min_epu16(_mm512_subs_epu16(_mm512_loadu_si512(g.s + j), _mm512_set1_epi16(p)), all(TB.top));
    I x = _mm512_add_epi8(k, k), back = zero;
    for (int i = 0; i < 3; i++, x = _mm512_add_epi8(x, all(TB.twos))) {
      const I v = _mm512_min_epu8(
          _mm512_subs_epu8(tb(TB.reach), _mm512_permutexvar_epi8(x, s)),
          _mm512_permutexvar_epi8(k, _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(g.e[i] + j)))));
      back = i ? _mm512_max_epu8(back, v) : v;
    }
    _mm512_store_si512(w.back + p, back);
    j += __builtin_popcountll(f);
    // A place ends a run of four unless a block starts at it or one or two places before; was carries the last round's
    // bits.
    g.run[p >> 6] = ~(f | f << 1 | f << 2 | was >> 63 | was >> 62);
    was = f;
  }
  return m;
}

// The same as places() for at most 16 blocks and 245 pairs, so that places fit a byte. It works in registers, because a
// vector load that follows narrow stores has to wait for the stores before it. g.mark, g.pad, g.s and g.e are not used.
static inline uint32_t places16(const Blk* blk, int nb, cnt::Work& w, Work& g) {
  auto tb = [](const void* p) { return _mm512_load_si512(p); };
  auto all = [](uint32_t v) { return _mm512_set1_epi32(v); };
  // A Blk is three 16-bit words: u holds the first 32 words of the blocks, v the rest (none for up to 10 blocks).
  const uint64_t in = _bzhi_u64(~0ull, 3 * nb);
  const I u = _mm512_maskz_loadu_epi16(in, blk),
          v = _mm512_maskz_loadu_epi16(in >> 32, (const uint16_t*)blk + (nb > 10) * 32);
  const __m128i n0 = _mm512_castsi512_si128(_mm512_permutex2var_epi8(u, tb(TB.len), v));
  const __mmask16 on = _mm_cmpge_epu8_mask(n0, _mm_set1_epi8(MINB));
  // n: lengths of the blocks that are kept, packed to the front; e, s: the places where they end and start (prefix
  // sums).
  const __m128i n = _mm_maskz_compress_epi8(on, n0), e0 = _mm_mullo_epi64(n, _mm_set1_epi8(1)),
                e = _mm_add_epi8(e0, _mm_shuffle_epi8(e0, _mm_set_epi64x(0x0707070707070707, -1))),
                s = _mm_sub_epi8(e, n);
  const uint32_t m = _mm_extract_epi8(e, 15);
  // d: residues less place by block, as g.pad in places(). g1, g2, g3: gaps up to 1, 2, 3 blocks on, each step limited
  // to 31, with A and B in neighbouring 128-bit lanes; least() takes the lesser of the two.
  const I s4 = _mm512_broadcast_i32x4(s), end = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(e), all(0x0f0f0f0f)),
          d = _mm512_sub_epi16(_mm512_maskz_compress_epi32(on, _mm512_permutex2var_epi16(u, tb(TB.ab), v)),
                               _mm512_shuffle_epi8(s4, tb(TB.both))),
          g1 = _mm512_permutexvar_epi8(
              tb(TB.sides), _mm512_min_epu16(_mm512_sub_epi16(_mm512_alignr_epi32(d, d, 1), d), all(TB.wide))),
          g2 = _mm512_add_epi8(g1, _mm512_bsrli_epi128(g1, 1)), g3 = _mm512_add_epi8(g2, _mm512_bsrli_epi128(g1, 2));
  auto least = [](I x) { return _mm512_min_epu8(x, _mm512_shuffle_i32x4(x, x, 0xb1)); };
  const I gap[3] = {least(g1), least(g2), least(g3)},
          next[3] = {_mm512_alignr_epi8(end, s4, 1), _mm512_alignr_epi8(end, s4, 2), _mm512_alignr_epi8(end, s4, 3)};
  // lo, hi: starts of blocks 0-7 and 8-15 in 64-bit words, relative to the current 64 places. j: block of the place
  // before.
  I lo = _mm512_shuffle_epi8(s4, tb(TB.quad)),
    hi = _mm512_shuffle_epi8(s4, _mm512_add_epi8(tb(TB.quad), all(0x08080808))), at = tb(TB.at), reach = tb(TB.reach),
    j = all(-1);
  const I top = _mm512_set1_epi8(__builtin_popcount(mask_bits(on)) - 1), one = _mm512_set1_epi64(1);
  uint64_t was = 0;
  for (uint32_t p = 0;;) {
    // A shift count outside 0 to 63 gives zero, so only starts within this round set a bit; b is then ORed over all
    // words.
    I b = _mm512_or_si512(_mm512_sllv_epi64(one, lo), _mm512_sllv_epi64(one, hi));
    b = _mm512_or_si512(b, _mm512_shuffle_i64x2(b, b, 0x4e));
    b = _mm512_or_si512(b, _mm512_shuffle_i64x2(b, b, 0xb1));
    b = _mm512_or_si512(b, _mm512_shuffle_epi32(b, (_MM_PERM_ENUM)0x4e));
    const uint64_t f = g.first[p >> 6] = _mm_cvtsi128_si64(_mm512_castsi512_si128(b)) | (uint64_t)(m - p < 64)
                                                                                            << (m & 63);
    // k: block of each place, from the count of starts up to it, held at the last block for places behind m.
    const I k = _mm512_min_epu8(
        _mm512_add_epi8(upto(_mm512_maskz_mov_epi8(_mm512_bitshuffle_epi64_mask(b, tb(TB.io)), all(TB.ones))), j), top);
    for (int i = 0; i < 4; i++, at = _mm512_add_epi32(at, all(TB.step)))
      _mm512_store_si512(g.ab + p + 16 * i,
                         _mm512_add_epi32(at, _mm512_permutexvar_epi32(_mm512_permutexvar_epi8(tb(TB.four[i]), k), d)));
    auto by = [&](int i) {
      return _mm512_min_epu8(_mm512_subs_epu8(reach, _mm512_shuffle_epi8(next[i], k)), _mm512_shuffle_epi8(gap[i], k));
    };
    _mm512_store_si512(w.back + p, _mm512_max_epu8(_mm512_max_epu8(by(0), by(1)), by(2)));
    g.run[p >> 6] = ~(f | f << 1 | f << 2 | was >> 63 | was >> 62);
    was = f;
    if ((p += 64) > m) return m;
    j = _mm512_permutexvar_epi8(all(0x3f3f3f3f), k);
    reach = _mm512_add_epi8(reach, all(0x40404040));
    lo = _mm512_sub_epi64(lo, _mm512_set1_epi64(64));
    hi = _mm512_sub_epi64(hi, _mm512_set1_epi64(64));
  }
}

// Fills w for cnt.h from the blocks of an alignment of A and B: w.p[0..3][p] = A.xy, A.zw, B.xy, B.zw of the pair at
// place p, w.back, the number of pairs w.m and the fixed-point shifts of both chains with the constants that follow
// from them. g keeps ab, first and run. Returns the number of pairs, 0 for an empty alignment.
static inline int gather(const cpl::Pts& A, const cpl::Pts& B, const Blk* blk, int nb, cnt::Work& w, Work& g) {
  if (!nb) return w.m = 0;
  const Blk &y = blk[0], &z = blk[nb - 1];
  const uint32_t m =
      nb <= 16 && std::min(z.a - y.a, z.b - y.b) + z.n <= 245 ? places16(blk, nb, w, g) : places(blk, nb, w, g);
  auto all = [](uint32_t v) { return _mm512_set1_epi32(v); };
  const I zero = _mm512_setzero_si512();
  g.first[(m >> 6) + 1] = 0;
  const int32_t *ax = A.xy, *az = A.zw, *bx = B.xy, *bz = B.zw;
  for (size_t p = 0; p < m; p += 16) {
    const uint16_t* h = (const uint16_t*)(g.ab + p);
    const size_t a0 = h[0], b0 = h[1], a1 = h[30], b1 = h[31];
    // u: residues past the first of the 16 pairs, v: residues before the last, each for A and B in the two 16-bit
    // halves.
    const I x = _mm512_load_si512(h), u = _mm512_sub_epi32(x, _mm512_set1_epi32(g.ab[p])),
            v = _mm512_sub_epi32(_mm512_set1_epi32(g.ab[p + 15]), x);
    // Index into the two loaded vectors: 31 - v (second vector) where v is under 16, else u (first vector).
    const I ia = _mm512_mask_sub_epi16(u, _mm512_cmplt_epu16_mask(v, all(TB.span)), all(TB.wide), v),
            ib = _mm512_srli_epi32(ia, 16);
    auto two = [](const int32_t* q, size_t lo, I ix, size_t hi) {
      return _mm512_permutex2var_epi32(_mm512_loadu_si512(q + lo), ix, _mm512_loadu_si512(q + hi - 15));
    };
    _mm512_store_si512(w.p[0] + p, two(ax, a0, ia, a1));
    _mm512_store_si512(w.p[1] + p, two(az, a0, ia, a1));
    _mm512_store_si512(w.p[2] + p, two(bx, b0, ib, b1));
    _mm512_store_si512(w.p[3] + p, two(bz, b0, ib, b1));
    const __mmask32 out = _mm512_test_epi16_mask(_mm512_min_epu16(u, v), all(TB.past));
    // pairs between two wide gaps, out of reach of both loads
    if (__builtin_expect(!_kortestz_mask32_u8(out, out), 0)) {
      uint32_t o = _cvtmask32_u32(out);
      // Load 16 residues from the first such pair on, store all lanes that lie within them in both chains, go on with
      // the rest.
      do {
        const int i = _tzcnt_u32(o) >> 1;
        const size_t a = h[2 * i], b = h[2 * i + 1];
        const I y = _mm512_sub_epi32(x, _mm512_set1_epi32(g.ab[p + i])), z = _mm512_srli_epi32(y, 16);
        const __mmask16 in = _mm512_testn_epi32_mask(y, all(TB.past));
        _mm512_mask_store_epi32(w.p[0] + p, in, _mm512_permutexvar_epi32(y, _mm512_loadu_si512(ax + a)));
        _mm512_mask_store_epi32(w.p[1] + p, in, _mm512_permutexvar_epi32(y, _mm512_loadu_si512(az + a)));
        _mm512_mask_store_epi32(w.p[2] + p, in, _mm512_permutexvar_epi32(z, _mm512_loadu_si512(bx + b)));
        _mm512_mask_store_epi32(w.p[3] + p, in, _mm512_permutexvar_epi32(z, _mm512_loadu_si512(bz + b)));
        o &= ~(3 * _pdep_u32(mask_bits(in), 0x55555555));
      } while (o);
    }
  }
  // 16 spare pairs, far from all others
  for (int k = 0; k < 4; k++) _mm512_storeu_si512(w.p[k] + m, k & 1 ? all(TB.far) : zero);
  w.m = m;
  w.sha = A.sh;
  w.shb = B.sh;
  w.unit[0] = 1 << (16 + A.sh);
  w.unit[1] = 1 << (16 + B.sh);
  w.unit[2] = cpl::below(A.sh);
  w.unit[3] = cpl::below(B.sh);
  return m;
}
#endif
}

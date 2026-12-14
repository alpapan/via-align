// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// swp4.h: part of swp.h, the functions codes() and gains() of the sweep for the build wide (512-bit vectors).
// Both must give exactly the same bytes as the general forms in swp.h, and all numbers are those of swp.h.
// Anchors are handled in groups of four, one byte each in a dword. Positions in the table of agreements are those of
// swp2.h. codes() stores byte codes for the rows and columns of a tile. gains() combines them with the diagonals in the
// vector lanes.
// A tile that does not fit these byte and word ranges falls back to the general form (plain()).

namespace z4 {
// LIFT: offset in the column code table col4. FOURS: most groups of four anchors whose sums stay in a 16-bit word.
// MOST: highest agreement for which that holds. VAST: scale of points up to which column codes fit in three 16-byte
// tables.
enum { LIFT = 16, FOURS = 22, MOST = 23, VAST = 10 };
}

// Fills the tables of Par that the z4 kernels read. Sets lanes, which stays true only if the parameters meet the
// conditions checked here (first weight, separation, size and shape of the agreement tables).
inline void Par::prep4() {
  using namespace z4;
  lanes = fa[0] == ONE && sep < 16;
  for (int i = 0; i < 64; i++) {
    // row4: by the high byte of a packed sum, the row code (low byte) and the weight (high byte); entry 0 repeats entry
    // 1.
    row4[i] = uint8_t(ra[std::max(i, 1)] - (HALF + 2 * CODES)) | fa[std::max(i, 1)] << 8;
    // col4: the column code by the same index, 0 to 47, as three tables of 16 bytes for byte shuffles.
    if (i < 48) col4[i >> 4][i & 15] = HALF - LIFT + (i ? LIFT + 2 * CODES - 1 - rb[i] : 0);
    // from4: byte values that codes() subtracts from an anchor's position byte; [1] is for the second 16 columns.
    from4[0][i] = (i >> 3) * 2 + 1;
    from4[1][i] = from4[0][i] + W;
    // low4: shuffle control for zip(); it picks the low bytes of words 0 and 4, 1 and 5, and so on, of each 128-bit
    // lane.
    low4[i] = (i & 1) * 8 + (i >> 1 & 6);
    // same4: constant byte vectors kept in memory.
    same4[0][i] = ONE;
    same4[1][i] = 127;
    same4[2][i] = 2 * HALF;
    same4[3][i] = 16;
    same4[4][i] = -1;
    static_assert(ONE == 32, "a weight, a bit");  // same4[0] serves as the weight ONE and as the bit mask 32
  }
  for (int l = 0; l < NL; l++) {
    const uint8_t* t = kept[l];
    // bump[l]: the 16 agreements of level l that the byte lookup of gains() reads; each must be at most MOST.
    for (int j = 0; j < 16; j++)
      bump[l][j] = t[j <= HALF ? 2 * HALF + 1 - j : 2 * CODES + j], lanes &= (uint8_t)bump[l][j] <= z4::MOST;
    // Equalities within kept[l] that the 16-entry table relies on.
    for (int j = 0; j < CODES; j++)
      lanes &= (j < 3 || t[HALF + 2 * CODES + 1 + j] == t[HALF + CODES + 1]) &&
               (j > HALF || t[HALF + 1 + j] == t[HALF + 1 - j]);
  }
  // on4[c]: start values of the W diagonals of a row whose current diagonal is c (c = W: none). The low word is W; the
  // high word of wstay is set on diagonal c only.
  for (int c = 0; c <= W; c++)
    for (int d = 0; d < W; d++) on4[c][d] = W + (c == d ? wstay & -65536 : 0);
  for (int i = 0; i < STEPS; i++) first4[i] = (uint32_t)first[i] >> 16;
}

namespace z4 {
// Codes of one group of four anchors, a byte per anchor and a dword per row or column. By row: a, c and the weight w.
// By column (2 x 16 columns): b, d. The sums compared are a + b and c - d. gains() addresses the fields by fixed byte
// offsets (a 0, c 64, w 128, b 256, d 384); none only fills the space before b.
struct Four {
  I a, c, w, none, b[2], d[2];
};

// Broadcasts a byte value to all 64 bytes.
static SWP_IN I b8(int x) { return _mm512_set1_epi8(x); }

// Broadcasts the dword at p to all 16 lanes.
static SWP_IN I bd(const void* p) {
  I r;
  __asm__("vpbroadcastd %1, %0" : "=v"(r) : "m"(*(const int32_t*)p));
  return r;
}

// Broadcasts the 16 bytes at p to all four 128-bit lanes (a table for byte shuffles).
static SWP_IN I quad(const void* p) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)p)); }

// For 16 residues c and two anchors (x, z) and (u, v): the 32-bit sums xy*x + zc*z + n, packed to 16-bit words with
// unsigned saturation. In each 128-bit lane words 0 to 3 belong to the first anchor, words 4 to 7 to the second.
static SWP_IN I far2(const Col& c, I x, I z, I u, I v) {
  auto d = [&](I x, I z) __attribute__((always_inline)) {
    return _mm512_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(c.xy, x), c.n), _mm512_madd_epi16(c.zc, z));
  };
  return _mm512_packus_epi32(d(x, z), d(u, v));
}

// Gathers bytes of x and y by the control `by`: bytes 0 and 1 of each dword come from x, bytes 2 and 3 from y. With
// low4 (or low4 + 1) this puts the low (or high) bytes of four anchors into one dword per residue.
static SWP_IN I zip(I x, I y, I by) {
  return _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(x, by), 0xccccccccccccccccull, y, by);
}

// Fallback for a tile that the lane form cannot hold: runs the general codes() and gains() of swp.h, rearranges the
// result k.D into the layout of k.D4 and sets nq = -1, so that z4::gains() returns at once.
__attribute__((noinline, cold)) static void plain(Line& k, const Par& P) {
  swp::codes(k, P);
  swp::gains(k, P);
  k.nq = -1;
  for (int r = 0; r < W; r++)
    k.D4[r] = _mm512_mask2_permutex2var_epi16(k.D[r & 3], ld(P.turn[r >> 2]), 0xaaaaaaaa, k.D[(r & 3) + 4]);
}

// Computes the codes of one tile: for each group of four anchors in k.now, a Four in k.q with the codes of 16 rows and
// 32 columns. It also sums per row the weights, and per column the counts, of the anchors that take part. Falls back to
// plain() if there are more than FOURS groups, if k.vast is set, or if a row sum is out of range.
static SWP_IN void codes(Line& k, const Par& P) {
  const int32_t* t = k.t;
  const Cols& c = *k.c;
  const __mmask16 live = SWP_T(LIVE);
  const long x = SWP_T(X), o = SWP_T(COL);
  if (__builtin_expect(k.nq > FOURS || k.vast, 0)) return plain(k, P);
  const I one = b8(1), low = ld(P.low4), high = _mm512_add_epi8(low, one), wide = b8(2 * P.sep), r0 = ld(P.row4),
          r1 = ld(P.row4 + 32), t0 = quad(P.col4[0]), t1 = quad(P.col4[1]), t2 = quad(P.col4[2]);
  I n0 = _mm512_setzero_si512(), n1 = n0, n2 = n0, big = n0;
  Col A;
  A.xy = _mm512_maskz_loadu_epi32(live, k.xy + x);
  lanes(_mm512_maskz_loadu_epi32(live, k.zw + x), d32(P.low), d32(k.one), k.by, A.zc, A.n);
  const Col U = {ldu(c.bx + o), ldu(c.bc + o), ldu(c.bn + o)},
            V = {ldu(c.bx + o + 16), ldu(c.bc + o + 16), ldu(c.bn + o + 16)};
  Four* q = (Four*)k.q;
  for (const int32_t *p = k.now, *end = p + 4 * k.nq; p != end; p += 4, q++) {
    const uint16_t* e = (const uint16_t*)p;
    // Mask of the bytes whose anchor passes an unsigned byte test of position minus from4 against 2 * sep (h: 0 rows, 1
    // columns).
    auto apart = [&](int h, int g) __attribute__((always_inline)) {
      return _mm512_cmpgt_epu8_mask(_mm512_sub_epi8(bd(p + SLOTS + h), ld(P.from4[g])), wide);
    };
    // Rows: sums against the four anchors, then code and weight from row4 by the high byte of each sum. Anchors that
    // fail apart() get constants in place of their codes and add nothing to n0.
    {
      auto two = [&](long i, long j) __attribute__((always_inline)) {
        const char *u = (const char*)k.ax + i, *v = (const char*)k.ax + j;
        return far2(A, bd(u), bd(u + sizeof k.ax), bd(v), bd(v + sizeof k.ax));
      };
      const I u = two(e[0], e[2]), v = two(e[4], e[6]), y = _mm512_permutex2var_epi16(r0, _mm512_srli_epi16(u, 8), r1),
              z = _mm512_permutex2var_epi16(r0, _mm512_srli_epi16(v, 8), r1), a = zip(y, z, low), w = zip(y, z, high);
      const __mmask64 ok = apart(0, 0);
      big = _mm512_ternarylogic_epi32(big, u, v, 0xfe);  // OR of all row sums, for the range check below
      __asm__("vpaddusb %2, %0, %0%{%1%}" : "+v"(n0) : "Yk"(ok), "v"(w));
      q->a = _mm512_mask_blend_epi8(ok, one, a);
      q->w = _mm512_mask_blend_epi8(ok, ld(P.same4[0]), w);
      q->c = _mm512_mask_sub_epi8(ld(P.same4[1]), ok, ld(P.same4[2]), a);
    }
    // Columns: the same sums for two anchors against the first (x) and the second (y) 16 columns.
    auto two = [&](long i, long j, I& x, I& y) __attribute__((always_inline)) {
      const I p = bd(c.cx + i), z = bd(c.cz + i), t = bd(c.cx + j), v = bd(c.cz + j);
      x = far2(U, p, z, t, v);
      y = far2(V, p, z, t, v);
    };
    I x0, y0, x1, y1;
    two(e[1], e[3], x0, y0);
    two(e[5], e[7], x1, y1);
    // Column codes of half h from the index bytes v: lookup in col4[0], replaced by col4[1] where bit 16 of the index
    // is set and by col4[2] where bit 32 is set. n counts the anchors that pass apart() and have a nonzero index.
    auto side = [&](int h, I v, I& n) __attribute__((always_inline)) {
      const __mmask64 ok = apart(1, h);
      const I b = _mm512_mask_shuffle_epi8(
          _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(t0, v), _mm512_test_epi8_mask(v, ld(P.same4[3])), t1, v),
          _mm512_test_epi8_mask(v, ld(P.same4[0])), t2, v);
      __asm__("vpaddb %2, %0, %0%{%1%}" : "+v"(n) : "Yk"(ok), "v"(_mm512_min_epu8(v, one)));
      q->b[h] = _mm512_mask_blend_epi8(ok, ld(P.same4[1]), b);
      q->d[h] = _mm512_mask_blend_epi8(ok, ld(P.same4[4]), b);
    };
    side(0, zip(x0, x1, high), n1);
    side(1, zip(y0, y1, high), n2);
  }
  // A row sum of 0x4000 or more would index beyond the 64 entries of row4.
  if (__builtin_expect(_mm512_test_epi16_mask(big, _mm512_set1_epi16(0xc000)) != 0, 0)) return plain(k, P);
  // Adds the four bytes of each dword, each multiplied by the byte in `by`.
  auto sum = [](I n, I by) __attribute__((always_inline)) {
    return _mm512_madd_epi16(_mm512_maddubs_epi16(n, by), _mm512_set1_epi16(1));
  };
  n0 = sum(n0, one);
  n1 = sum(n1, b8(ONE));
  n2 = sum(n2, b8(ONE));
  {
// The following code works on n0, n1 and n2.
#include "swp_sums.h"
  }
}

// Computes the gains of one tile from the codes in k.q: k.D4[r] holds, for row r, one dword for each of the W diagonals
// (lane i pairs row r with column r + i). Does nothing if plain() has already filled k.D4.
static SWP_IN void gains(Line& k, const Par& P) {
  if (k.nq < 0) return;
  const int32_t* t = k.t;
  const I bump = quad(P.bump[k.lev]), top = b8(15);
  alignas(32) uint16_t cur[W];
  I c[W];
  // cur[r]: byte offset into on4 of the row's current diagonal. The entries of k.dia less CUR are odd on the path; half
  // of an odd entry, at most W, is the diagonal, and an even entry gives W (none). A row of on4 has 64 bytes.
  {
    const __m256i x =
        _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(k.dia + 32 + SWP_T(ROW))), _mm256_set1_epi32(SWP_T(CUR)));
    _mm256_store_si256(
        (__m256i*)cur,
        _mm256_slli_epi16(_mm256_mask_min_epu16(_mm256_set1_epi16(+W), _mm256_test_epi16_mask(x, _mm256_set1_epi16(1)),
                                                _mm256_srli_epi16(x, 1), _mm256_set1_epi16(+W)),
                          6));
  }
  v3::each<W>([&](auto r) __attribute__((always_inline)) { c[r] = _mm512_setzero_si512(); });
  for (const Four *q = (const Four*)k.q, *end = q + k.nq; q != end; q++)
    v3::each<W>([&](auto r) __attribute__((always_inline)) {
      I x, y;
      // Per anchor byte: index = signed min(a + b, c - d, 15), agreement = bump[index] (0 for a negative index), times
      // the weight w, added in pairs into the 16-bit sums c[r]. The loads of b and d at offset 4 * r shift the columns
      // by r. All W sums stay in registers.
      __asm__(
          "vpbroadcastd %c6(%3),%1\n vpbroadcastd 64+%c6(%3),%2\n vpaddb 256+%c6(%3),%1,%1\n vpsubb 384+%c6(%3),%2,%2\n vpminsb %4,%1,%1\n vpminsb %2,%1,%1\n vpbroadcastd 128+%c6(%3),%2\n vpshufb %1,%5,%1\n vpmaddubsw %2,%1,%1\n vpaddw %1,%0,%0"
          : "+v"(c[r]), "=&v"(x), "=&v"(y)
          : "r"(q), "v"(top), "v"(bump), "i"(4 * r), "m"(*q));
    });
  const I ones = _mm512_set1_epi16(1), part = d32(P.part);
  const int32_t* const rs = (const int32_t*)k.r;
  // Per dword: (sum over the anchors + part) is multiplied with values of row r and of columns r to r + W - 1 from k.r.
  // The high word of the product is added to that of on4; the low word is that of on4, W.
  v3::each<W>([&](auto r) __attribute__((always_inline)) {
    const I on = ld((const char*)P.on4 + cur[r]);
    k.D4[r] = _mm512_mask_add_epi16(on, 0xaaaaaaaa,
                                    _mm512_madd_epi16(_mm512_add_epi32(_mm512_madd_epi16(c[r], ones), part),
                                                      _mm512_add_epi16(bd(rs + r), ldu(rs + W + r))),
                                    on);
  });
}
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// cnt.h: for every aligned pair of a line, counts its couples (two aligned pairs whose C-alpha distances are compared)
// and the lDDT thresholds they pass. lDDT and the own lDDT of a pair follow Mariani et al., Bioinformatics 29:2722,
// 2013. The file builds on cpl.h and uses the same fixed-point points, quantised roots and bytes.
// Work is done in tiles of 4 rows (later pairs) x 16 columns (earlier pairs). Byte 16 r + c of a tile holds 32 + the
// number of thresholds passed (steps) where the couple is near, else 0.
// Pairs are taken in groups of four. On long lines, tiles whose groups all lie far apart in both chains are left out.

#pragma once
#include "cpl.h"
#include "v8.h"
#ifdef S128_SSE2
#include "s2_more.h"
#include "v3.h"
#endif
#include <cstddef>

namespace cnt {
typedef __m512i I;
using cpl::Pts;
using cpl::Sums;

// SEP, MINB, CAP as in cpl.h. ST: stride of the arrays with one entry a pair; SG: size of those with one entry a group
// of four pairs. FILL: tiles that may be summed in one byte (a tile adds at most 36).
enum { SEP = cpl::SEP, MINB = cpl::MINB, CAP = cpl::CAP, PAD = 64, ST = CAP + PAD, SG = ST / 4 + 48, FILL = 7 };

// Steps of a quantised distance per Angstrom: 19 A fit seven bits, and none of the four lDDT thresholds falls on a
// whole number of steps.
constexpr float DQ = 6.7f;

// Smallest quantised distance in the table: with it, a seven-bit difference that wraps round never looks like one under
// 4 A.
enum { LEAST = 26 };

// Offset in the approximation of the root (got() in Tabs), such that every knot fits a byte.
enum { TOP = 270 };

// Number of groups of four pairs up to which all tiles are done; longer lines leave out far tiles (near()).
enum { FEW = 32 };

// Distance in Angstrom between the middles of two groups beyond which they count as far. A small share of the near
// couples lies beyond it and is not counted.
constexpr float REACH = 18.f;

// Constant tables of the kernels. The assembly in tiles() addresses root, kept, pick, skew and from by their byte
// offsets 0, 128, 256, 320 and 384, so the order of these fields must stay.
struct alignas(64) Tabs {
  // root: quantised distance by the index of a squared distance, top bit set = not near. kept: by the seven-bit
  // difference of two roots, 32 + the number of lDDT thresholds passed. pick: byte shuffle into tile order.
  uint8_t root[128], kept[128], pick[64];
  int8_t skew[64];  // r - c - SEP + 64 for byte 16 r + c of a tile
  // from: by the distance in groups from column to row, the same in all four bytes; Work::back + skew + from has its
  // top bit set where row and column are SEP apart. bits: byte masks 7 (count) and 31 (steps).
  int32_t from[SG], bits[2];
  // on: lane masks of near(), entry i opens the lanes from i - 3 on. at[i]: first pair of group i - 16.
  uint16_t on[32], at[SG];
  uint8_t knot[32];  // parameter t of got(), one for four indices of root

  Tabs() {
    // Piecewise linear approximation of the root: four successive indices share a knot t, chosen by least squares
    // against their exact roots, and fall from it by 3/4 a step (root2.h looks up 16 bytes at once).
    auto got = [](int t, int i) { return TOP - (129 + i + (129 + i + t >> 1) >> 1); };
    for (int y = 0; y < 32; y++) {
      float least = 1e9f, x[4];
      for (int i = 0; i < 4; i++)
        // Exact root at the middle of index 4 y + i, which stands for a squared distance of (126.5 - index) * 512 /
        // UNIT2 A^2.
        x[i] = std::max<float>(sqrtf(std::max(126.5f - 4 * y - i, 0.f) * 512 / cpl::UNIT2) * DQ, LEAST);
      for (int t = 0; t < 256 && got(t, 4 * y + 3) >= LEAST; t++) {
        float s = 0;
        for (int i = 0; i < 4; i++) {
          const float e = got(t, 4 * y + i) - x[i];
          s += e * e;
        }
        if (s < least) least = s, knot[y] = t;
      }
    }
    // root with its flag in the top bit (set: not near); kept by the difference modulo 128, the upper half read as
    // negative.
    for (int i = 0; i < 128; i++) {
      root[i] = got(knot[i >> 2], i) | (i < 127 - cpl::NEAR) << 7;
      const float e = (i < 64 ? i : 128 - i) / DQ;
      kept[i] = 32 + (e < 0.5f) + (e < 1.f) + (e < 2.f) + (e < 4.f);  // the four thresholds of lDDT, in Angstrom
    }
    for (int r = 0; r < 4; r++)
      // pick takes the high bytes of the distances, as they lie after two packs of dwords to words, into tile order.
      for (int c = 0; c < 16; c++) {
        pick[16 * r + c] = 64 * (r >> 1) + 16 * (c >> 2) + 8 * (r & 1) + 2 * (c & 3) + 1;
        skew[16 * r + c] = r - c - SEP + 64;
      }
    for (int i = 0; i < SG; i++) from[i] = (std::min(4 * i, 36) + 64) * 0x01010101, at[i] = 4 * (i - 16);
    bits[0] = 0x07070707;
    bits[1] = 0x1f1f1f1f;
    for (int i = 0; i < 32; i++) on[i] = 0xffffu << std::max(i - 3, 0);
  }
};

static const Tabs TB;
#if SS_V3
#include "root2.h"
#endif
#if SS_WIDE
#include "root4.h"
#endif
// Working memory of one count. The caller fills p, back, unit, m, sha and shb; count() fills nc and all. row must be
// zero on entry and is zero again on return.
struct alignas(64) Work {
  // p: the points of the pairs in 16-bit words, one dword a pair: xy and zw of A, then xy and zw of B. pad: near() may
  // read before p[0].
  int32_t pad[PAD], p[4][ST];
  int8_t back[ST];  // rows from q + SEP - back[q] on are SEP apart from q
  // nc[0]: for each 16 pairs, 16 words with their couples under 15 A in A, then 16 words with the thresholds passed
  // among those; nc[1]: the same with the couples under 15 A in B.
  uint16_t nc[2][2 * ST];
  // mid: middles of the groups (xy, zw of A, of B). todo: for each column to do, its number of tiles and its first
  // pair; a zero count ends it. unit: constants of the distance products.
  int32_t mid[4][SG], todo[2 * FILL + 16], unit[4];
  // list: first pairs of the groups of rows to do, column after column. hit: bit masks of the near groups, by column
  // and block of 16 groups.
  uint16_t list[FILL * SG + 32], hit[ST / 16 * (ST / 64 + 3)];
  I row[ST / 2];  // two per group of rows (A, B); zero between calls
  int m, sha, shb;  // m: aligned pairs; sha, shb: fixed-point shifts of A, B
  Sums all;  // totals over the line, each couple once
};

// cnt2.h holds the same functions on 256-bit vectors.
#if SS_V3
#include "cnt2.h"
#else
// Fills w.mid and w.hit: which groups of rows come near one of the four groups of a column, in either chain. A group
// stands for the middle between its first and last pair; groups that touch are not compared. nb: blocks of 16 groups;
// first: first group of block 0 (0 or less), so that the last block ends with the last group.
static inline void near(Work& w, int nb, int first) {
  const I at = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 3, 7, 11, 15, 19, 23, 27, 31),
          low = _mm512_set1_epi32(0xffff), reach = _mm512_set1_epi32(-0.5f * REACH * REACH * cpl::UNIT2);
  const I unit[2] = {_mm512_set1_epi32(w.unit[0]), _mm512_set1_epi32(w.unit[1])};
  const __m128i up[2] = {_mm_cvtsi32_si128(16 - w.sha), _mm_cvtsi32_si128(16 - w.shb)};
  for (int b = 0; b < nb; b++) {
    const int j = first + 16 * b;
    I xy[2], zc[2], n[2];
    // The last group of the line may be short: its last pair is pair m - 1.
    const I end = _mm512_mask_set1_epi32(at, (b + 1 == nb) << 15, 28 + ((w.m - 1) & 3));
    for (int h = 0; h < 2; h++) {
      // Picks the first and the last pair of 16 groups out of 64 pairs and averages their 16-bit words.
      auto mid = [&](const int32_t* p) {
        const I u = _mm512_permutex2var_epi32(_mm512_loadu_si512(p), at, _mm512_loadu_si512(p + 16)),
                v = _mm512_permutex2var_epi32(_mm512_loadu_si512(p + 32), end, _mm512_loadu_si512(p + 48));
        return _mm512_srai_epi16(_mm512_adds_epi16(_mm512_shuffle_i64x2(u, v, 0x44), _mm512_shuffle_i64x2(u, v, 0xee)),
                                 1);
      };
      xy[h] = mid(w.p[2 * h] + 4 * j);
      const I z = _mm512_and_si512(mid(w.p[2 * h + 1] + 4 * j), low);
      // n = -|middle|^2 / 2. The middles are stored as xy, and z with the shifted n in the high word.
      n[h] = _mm512_madd_epi16(xy[h], xy[h]);
      dpwssd(n[h], z, z);
      n[h] = _mm512_srai_epi32(_mm512_sub_epi32(_mm512_setzero_si512(), n[h]), 1);
      zc[h] = _mm512_or_si512(z, unit[h]);
      _mm512_store_si512(w.mid[2 * h] + 16 * b, xy[h]);
      _mm512_store_si512(w.mid[2 * h + 1] + 16 * b,
                         _mm512_ternarylogic_epi32(low, z, _mm512_sll_epi32(n[h], up[h]), 0xca));
    }
    const int32_t* h = w.mid[0] - first;
    uint16_t* o = w.hit + b;
    // One column of four groups a turn, over all columns that have rows in this block, also those that start within it.
    // A lane counts for column group i only if its group lies at least two groups behind it (TB.on).
    for (int s = 5 - j; s < 19; s += 4, h += 4, o += nb + 1) {
      // -d^2 / 2 from the 16 groups to column group i, of the chain in which they lie nearer.
      auto far = [&](int i) {
        return _mm512_max_epi32(cpl::dist1(n[0], xy[0], zc[0], h + i, h + SG + i),
                                cpl::dist1(n[1], xy[1], zc[1], h + 2 * SG + i, h + 3 * SG + i));
      };
      const uint16_t* on = TB.on + std::max(s, 0);
      auto k = [&](int i) { return _load_mask16((__mmask16*)on + i); };
      I x = far(0), y = far(2);
      x = _mm512_mask_max_epi32(x, k(1), x, far(1));
      y = _mm512_mask_max_epi32(y, k(3), y, far(3));
      const uint32_t in = mask_bits(_mm512_mask_cmpgt_epi32_mask(k(0), _mm512_mask_max_epi32(x, k(2), x, y), reach));
      memcpy(o, &in, 4);  // also zeroes the next word; the next block overwrites it
    }
  }
}

// Writes w.list and w.todo for columns t0 to t1 - 1: the groups of rows marked in w.hit, or with ALL every group from
// the third of the column on. nb, first as in near().
template <bool ALL> static inline void lists(Work& w, int nb, int first, int t0, int t1) {
  const int spare = (w.m + 3) & ~3;
  uint16_t* l = w.list + 2;
  int32_t* d = w.todo;
  const __mmask16 clear = t0 ? 0 : 0xffff;
  for (int t = t0; t < t1; t++) {
    int b = (4 * t + 2 - first) >> 4, n = 0;
    const uint16_t* x = w.hit + t * (nb + 1);
    if (ALL) _mm512_storeu_si512(l, _mm512_loadu_si512(TB.at + 18 + 4 * t)), n = (spare >> 2) - 4 * t - 2;
    else do {
        const uint32_t k = x[b] | x[b + 1] << 16;
        _mm512_storeu_si512(l + n, _mm512_maskz_compress_epi16(k, _mm512_loadu_si512(TB.at + 16 + first + 16 * b)));
        n += __builtin_popcount(k);
      } while ((b += 2) < nb);
    // A visit takes two tiles or more: a lone tile is followed by the spare group behind the last pair.
    l[n] = spare;
    d[1] = 16 * t;
    d[0] = n += n == 1;
    d += 2 * (n > 0);
    l += n;
    // In the first call (t0 = 0) the counts of these columns are cleared; later ones hold what rows_out() has put
    // there.
    for (int h = 0; h < 2; h++) _mm512_mask_store_epi32((I*)w.nc[h] + t, clear, _mm512_setzero_si512());
  }
  // The list ends with spare groups, todo with a zero count.
  _mm_storeu_si128((__m128i*)l, _mm_set1_epi16(spare));
  _mm_storeu_si128((__m128i*)d, _mm_setzero_si128());
}

// Does the listed tiles, up to FILL of a column at a visit. Each tile is added to the byte sums of its rows (w.row);
// after a visit the sums of the columns are added to w.nc.
static __attribute__((noinline)) void tiles(Work& w) {
  // Three tiles are under way at once (distances, roots, counts), also from one visit to the next; the order of the
  // instructions affects speed only.
  __asm__ volatile(
      ".macro CP a d\nvmovdqa64 %%zmm\\a, %%zmm\\d\n.endm\n.macro OP o a b d\n\\o %%zmm\\a, %%zmm\\b, %%zmm\\d\n.endm\n"
      ".macro DP k o x d\nvpdpwssd %c[p]+\\k*%c[st]+\\o(%[w],%%rax,4)%{1to16%}, %%zmm\\x, %%zmm\\d\n.endm\n"
      ".macro SEP d\nvpaddd (%%r14,%%rcx)%{1to16%}, %%zmm15, %%zmm\\d\n.endm\n.macro FLAG f a d\nvpternlogd $\\f, %%zmm29, %%zmm\\a, %%zmm\\d\n.endm\n"
      ".macro ROW o k d\n\\o %c[row]+\\k(%[w],%%r15,8), %%zmm\\d, %%zmm\\d\nvmovdqa64 %%zmm\\d, %c[row]+\\k(%[w],%%r15,8)\n.endm\n"
      ".macro COL k n x z\nvmovdqa64 %c[p]+2*\\k*%c[st](%[w],%%r13,4), %%zmm\\x\nvmovdqa64 %c[p]+(2*\\k+1)*%c[st](%[w],%%r13,4), %%zmm\\z\nvpbroadcastd %c[unit]+8+4*\\k(%[w]), %%zmm\\n\n"
      "vpdpwssd %c[unit]+4*\\k(%[w])%{1to16%}, %%zmm\\z, %%zmm\\n\nvpbroadcastw %c[unit]+4*\\k+2(%[w]), %%zmm\\z%{%%k1%}\n.endm\n"
      ".macro HALF a b\nvshufi64x2 $0x88, %%zmm\\b, %%zmm\\a, %%zmm14\nvshufi64x2 $0xdd, %%zmm\\b, %%zmm\\a, %%zmm\\a\nvpaddb %%zmm14, %%zmm\\a, %%zmm\\a\n.endm\n"
      ".macro SPLIT a n\nvpsrlw $5, %%zmm\\a, %%zmm\\n\nvpandd %c[bits](%[tb])%{1to16%}, %%zmm\\n, %%zmm\\n\nvpandd %c[bits]+4(%[tb])%{1to16%}, %%zmm\\a, %%zmm\\a\nHALF \\n \\a\n.endm\n"
      ".macro MORE a k\nvpmovzxbw %%ymm\\a, %%zmm\\a\nvpaddw %c[nc]+\\k*%c[st](%[w],%%rdx,4), %%zmm\\a, %%zmm\\a\nvmovdqa64 %%zmm\\a, %c[nc]+\\k*%c[st](%[w],%%rdx,4)\n.endm\n"
      ".macro STEP\n"
      "CP 0 6\nOP vpackssdw 11 7 0\nCP 1 3\nOP vpackssdw 9 8 1\nOP vpackssdw 10 2 12\nCP 21 2\nDP 2 8 22 2\nCP 21 7\nDP 2 0 22 7\nCP 18 8\n"
      "DP 0 0 19 8\nCP 18 9\nDP 0 4 19 9\nOP vpackssdw 4 5 30\nCP 21 11\nDP 2 4 22 11\nCP 18 4\nDP 0 12 19 4\nCP 18 5\nDP 0 8 19 5\nCP 21 10\n"
      "DP 2 12 22 10\nDP 1 0 20 8\nSEP 14\nDP 1 8 20 5\nOP vpsubb 6 3 13\nOP vpermi2b 28 27 13\nDP 3 0 23 7\nFLAG 0xa2 14 6\nDP 1 4 20 9\n"
      "DP 3 12 23 10\nOP vpsubusb 6 13 6\nOP vpermt2b 30 24 1\nDP 1 12 20 4\nOP vpaddusb 6 17 17\nDP 3 8 23 2\nDP 3 4 23 11\nFLAG 0xa2 14 3\n"
      "OP vpermt2b 12 24 0\nOP vpsubusb 3 13 3\nROW vpaddusb 64 6\nOP vpermi2b 26 25 0\nOP vpaddusb 3 16 16\nOP vpermi2b 26 25 1\n"
      "ROW vpaddusb 0 3\n"
      "mov %%ebx, %%ecx\nlea (,%%rbx,4), %%r15d\nmov %%eax, %%ebx\nmovzwl 6(%%r9), %%eax\nadd $2, %%r9\n.endm\n"
      "vmovdqa64 (%[tb]), %%zmm25\nvmovdqa64 64(%[tb]), %%zmm26\nvmovdqa64 128(%[tb]), %%zmm27\nvmovdqa64 192(%[tb]), %%zmm28\nvmovdqa64 256(%[tb]), %%zmm24\n"
      "mov $0x80808080, %%eax\nvpbroadcastd %%eax, %%zmm29\nmov $0xaaaaaaaa, %%eax\nkmovd %%eax, %%k1\n"
      "lea %c[list](%[w]), %%r9\nmovzwl 4(%%r9), %%eax\nmov %[spare], %%ebx\nmov %%ebx, %%ecx\nlea -12(%%rbx), %%edx\nlea (,%%rbx,4), %%r15d\nlea 384(%[tb]), %%r14\nlea %c[todo](%[w]), %%r8\nmov (%%r8), %%r10d\n"
      "jmp 1f\n.p2align 5\n1:\nmovslq 4(%%r8), %%r13\nCOL 0 18 19 20\nCOL 1 21 22 23\nSTEP\nSTEP\n"
      "SPLIT 16 31\nSPLIT 17 13\nHALF 31 13\nvextracti64x4 $1, %%zmm31, %%ymm13\nMORE 31 0\nMORE 13 1\nvpxord %%xmm16, %%xmm16, %%xmm16\nvpxord %%xmm17, %%xmm17, %%xmm17\n"
      "vbroadcasti32x4 %c[back](%[w],%%r13), %%zmm15\nvpaddb 320(%[tb]), %%zmm15, %%zmm15\nmov %%r13, %%rdx\nlea 384(%[tb]), %%r14\nsub %%r13, %%r14\n"
      "mov $7, %%r12d\nmov $6, %%r11d\ncmp $8, %%r10d\ncmovl %%r10d, %%r12d\ncmovz %%r11d, %%r12d\nlea 8(%%r8), %%r13\nsub %%r12d, %%r10d\ncmovz %%r13, %%r8\ncmovz (%%r13), %%r10d\n"
      "sub $2, %%r12d\njg 2f\njmp 3f\n.p2align 5\n2:\nSTEP\ndec %%r12d\njnz 2b\n3:\njns 1b\n"
      ".purgem CP\n.purgem OP\n.purgem DP\n.purgem SEP\n.purgem FLAG\n.purgem ROW\n.purgem COL\n.purgem HALF\n.purgem SPLIT\n.purgem MORE\n.purgem STEP\n" ::
          [w] "D"(&w),
      [tb] "S"(&TB), [st] "i"(4 * ST), [row] "i"(offsetof(Work, row)), [unit] "i"(offsetof(Work, unit)),
      [list] "i"(offsetof(Work, list)), [todo] "i"(offsetof(Work, todo)), [back] "i"(offsetof(Work, back)),
      [spare] "i"(ST - 4), [p] "i"(offsetof(Work, p)), [nc] "i"(offsetof(Work, nc)), [bits] "i"(offsetof(Tabs, bits))
      : "memory", "cc", "rax", "rbx", "rcx", "rdx", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15", "k1", "xmm0",
        "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",
        "xmm14", "xmm15", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25",
        "xmm26", "xmm27", "xmm28", "xmm29", "xmm30", "xmm31");
}

// Adds what the rows of the blocks of 16 pairs u to T - 1 have gathered in w.row to w.nc (from block `set` on it sets
// w.nc instead) and clears w.row. t[0], t[1] gather the sums of w.nc over blocks u to end - 1, for A and B.
static inline void rows_out(Work& w, int u, int set, int end, int T, I* t) {
  const I zero = _mm512_setzero_si512(), low = _mm512_set1_epi8(31);
  const I oa = _mm512_set_epi16(61, 57, 53, 49, 45, 41, 37, 33, 29, 25, 21, 17, 13, 9, 5, 1, 60, 56, 52, 48, 44, 40, 36,
                                32, 28, 24, 20, 16, 12, 8, 4, 0),
          ob = _mm512_add_epi16(oa, _mm512_set1_epi16(2));
  for (; u < T; u++) {
    I* e = w.row + 8 * u;
    I s[4];
    // Sums over 8 columns each; the words of a qword: all bytes and steps alone in A, all bytes and steps alone in B.
    for (int g = 0; g < 4; g++) {
      const I a = e[2 * g], b = e[2 * g + 1];
      e[2 * g] = e[2 * g + 1] = zero;
      s[g] = _mm512_or_si512(
          _mm512_ternarylogic_epi64(_mm512_sad_epu8(a, zero),
                                    _mm512_slli_epi64(_mm512_sad_epu8(_mm512_and_si512(a, low), zero), 16),
                                    _mm512_slli_epi64(_mm512_sad_epu8(b, zero), 32), 0xfe),
          _mm512_slli_epi64(_mm512_sad_epu8(_mm512_and_si512(b, low), zero), 48));
    }
    // Adds the two halves of a row: qword 2 r + h of s[g] goes to qword 4 (g & 1) + r of x[g >> 1].
    const I lo = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14), hi = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
    I x[2];
    for (int h = 0; h < 2; h++) {
      x[h] = _mm512_add_epi16(_mm512_permutex2var_epi64(s[2 * h], lo, s[2 * h + 1]),
                              _mm512_permutex2var_epi64(s[2 * h], hi, s[2 * h + 1]));
      // Even words: (all - steps) / 32 = the number of near couples.
      x[h] = _mm512_mask_srli_epi16(x[h], 0x55555555, _mm512_sub_epi16(x[h], _mm512_srli_epi32(x[h], 16)), 5);
    }
    I *na = (I*)w.nc[0] + u, *nb = (I*)w.nc[1] + u;
    const __mmask16 old = u < set ? 0xffff : 0;
    const I one = _mm512_maskz_set1_epi16(u < end ? ~0u : 0, 1);
    // oa, ob bring the words into the layout of w.nc: 16 counts, then 16 sums of steps.
    dpwssd(t[0], *na = _mm512_add_epi16(_mm512_maskz_load_epi32(old, na), _mm512_permutex2var_epi16(x[0], oa, x[1])),
           one);
    dpwssd(t[1], *nb = _mm512_add_epi16(_mm512_maskz_load_epi32(old, nb), _mm512_permutex2var_epi16(x[0], ob, x[1])),
           one);
  }
}

// Fills w.nc and w.all from the points of the line. Columns are done FILL at a time, so that a byte of w.row gathers no
// more than FILL tiles before rows_out() empties it.
static __attribute__((noinline)) void count(Work& w) {
  // T: blocks of 16 pairs; G: groups of four pairs; nb: blocks of 16 groups, the first starting at group `first` (0 or
  // less); C: columns that have rows to meet.
  const int T = (w.m + 15) >> 4, G = (w.m + 3) >> 2, nb = (G + 15) >> 4, first = G - 16 * nb, C = (G + 1) >> 2;
  I s[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
  if (G > FEW) near(w, nb, first);
  for (int t = 0;; t += FILL) {
    const int e = std::min(C, t + FILL);
    if (G > FEW) lists<false>(w, nb, first, t, e);
    else lists<true>(w, nb, first, t, e);
    tiles(w);
    // The blocks up to e are final now and enter the totals; after the last columns all that remain do.
    rows_out(w, t, t ? T : e, e < C ? e : T, T, s);
    if (e == C) break;
  }
  // Every couple was counted at both of its pairs, so the totals are halved.
  const Sums x = cpl::totals(s);
  w.all = Sums{x.n1 >> 1, x.c1 >> 1, x.n2 >> 1, x.c2 >> 1};
}
#endif
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gx2.h: part of gx.h, holding its steps on 256-bit vectors; the results are the same numbers as in the wide form.
// For each alignment (a Line), gains() turns the counts of tri:: into one record of four 32-bit words per column.
// notes() lays out control words for the records, walk() finds the best path over them, and Back and land() trace it
// back into blocks.
// Up to four lines are handled as a group. walk() takes two at a time, one in each 128-bit half of a vector.
// A word of the walk holds a score in its high bits (~LOW) and a place (cell number) in its low bits (LOW).

using cnt::Y;
using cnt::ld;
using cnt::ldu;
using cnt::st;
using cnt::stu;
using cnt::b8;
using cnt::w16;
using cnt::mix;
typedef __m256 F8;  // eight floats

// Control words and traceback of walk(), for up to four lines. of, in and four hold one entry per line and group of
// four records. The assembly in walk() addresses in relative to four, and an offset of -128 into K reaches none, so the
// order of these members must stay.
struct alignas(64) Notes {
  uint64_t of[4][NR / 4 + 40];  // low: byte offset of the gains in Work; high: residues a | b << 16
  int32_t in[4][NR / 4 + 40];  // byte offset in K that is read; -128: the zero rows of none
  uint32_t four[4][NR / 4 + 40];  // kind << 24 | three bytes of Places::pick (source of K)
  // none: zero rows directly before K. K: ring of the last RING records, each written twice, RING rows apart, so that
  // four rows in a row can be read without wrapping.
  int32_t none[4][8], K[2 * RING + 4][8];
  // Traceback per two lines and record: for each lane the low 16 bits of X (even words) and of H (odd words) of walk().
  // Places are counted from row 2 on.
  uint16_t E[2][NR + 2][16];
  uint32_t was[4][NR / 4 + 32];  // pieces traced back: end place | start place << 16
  uint64_t by_piece[4][NR / 4 + 32];  // the entry of `of` that belongs to each such piece

  Notes() {
    memset(none, 0, sizeof none);
    for (auto& e : E) memset(e, 0, 6 * sizeof *e);  // walk() writes from row 6 on; the rows before are zero
  }
};

// Scratch of one thread for run(): the counting state of one job and the records of a group of up to four lines.
struct alignas(64) Work {
  tri::Work one;  // state of tri:: for the job at hand
  uint16_t out[tri::NU + 1][8][16];  // its counts: tile, row, column; gains() reads a tile ahead
  tri::Room tiles;
  Line line[4];  // the lines of the group
  Notes notes;
  // Memory from which Line::take() cuts the arrays of the four lines.
  alignas(64) char room[4 * (16 * tri::ST + 5 * tri::CAP + 3 * 2048 + 24 * tri::NK + 4096) + 16 * NR];
};

// Constant tables of walk() and notes(). c: the vectors that walk() compares, shifts and shuffles by (rows 6 and 7 turn
// a byte of pick into the byte indices of a lane; the fourth lane of each half gets zero). low[i] = LOW - i: the code
// of place i. pick: per byte, the first byte of the source lane, plus 64 if it is taken from H, not K.
static const struct alignas(32) Places {
  int32_t c[11][8], low[4 * NR], pick[8];

  Places() {
    for (int i = 0; i < 4 * NR; i++) low[i] = LOW - i, pick[i & 7] = (TB.pick[i & 7] >> 6 & 0x4c4c4c);
    for (int i = 0; i < 8; i++) {
      const bool last = (i & 3) == 3;
      for (int k = 1; k < 6; k++) c[k][i] = k;
      c[0][i] = INT32_MIN;
      c[6][i] = last ? -1 : (i & 3) * 0x01010101;
      c[7][i] = last ? 0x80808080 : 0x03020100;
      c[8][i] = last ? 32 : 24;
      c[9][i] = 6;
      c[10][i] = ~LOW;
    }
  }
} PL;

#ifdef S128_SSE2
#include "gx_sse2.h"
#endif
// Fills w.g with the gains of the line, one record of four words per column, from the counts t.out of its U tiles of 15
// columns. Also sets w.sum (sums over the pairs of the line) and w.fit. With MINE it writes w.own as well: the value x
// of each of the three cells of a column, as a saturated byte.
template <bool MINE> static inline void gains(Line& w, const tri::Work& t, const Par& P, int U) {
  const auto* out = t.out;
  Y s[4] = {};
  auto all = [](float x) { return _mm256_set1_ps(x); };
  auto four = [](float x) { return _mm_set1_ps(x); };

  // c: constants that the loop reads from memory. on[15 * u]: bit mask of the aligned pairs of tile u (the assembly
  // reads it at 256 bytes behind c). nr: two buffers that swap. Each holds a tile's couples in A (0..15) and in B
  // (16..31), and P.up divided by each of these counts (32..63), filled one tile ahead.
  struct {
    F8 c[8];
    uint16_t on[15 * tri::NU + 2];
    alignas(32) float nr[2][72];
  } r;

  // Sum the first four rows of counts over the pairs of the line, and note which columns of each tile are pairs.
  for (int u = 0; u < U; u++) {
    const Q f = _mm_loadu_si128((const Q*)(t.f + 15 * u));
    const Y o = _mm256_and_si256(_mm256_cvtepu8_epi16(f),
                                 _mm256_setr_epi16(ON, ON, ON, ON, ON, ON, ON, ON, ON, ON, ON, ON, ON, ON, ON, 0));
    r.on[15 * u] = _mm_movemask_epi8(_mm_slli_epi16(f, 7)) & 0x7fff;
    for (int k = 0; k < 4; k++) s[k] = _mm256_add_epi32(s[k], _mm256_madd_epi16(o, ld(out[u][k])));
  }
  const Y b = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
  const Q a = _mm_add_epi32(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1));
  _mm_store_si128((Q*)w.sum, a);
  // Weights for the whole line. l12: counts per couple in A and in B; L: an eighth of their sum, at least .05. k12
  // weighs a cell's counts, j12 its couples.
  const __m128 z = _mm_cvtepi32_ps(a), in = _mm_div_ps(four(1), _mm_max_ps(z, four(1))),
               l12 = _mm_mul_ps(_mm_permute_ps(z, 0xee), in),
               L = _mm_max_ps(_mm_mul_ps(_mm_add_ps(_mm_permute_ps(l12, 0), _mm_permute_ps(l12, 0x55)), four(.125f)),
                              four(.05f)),
               il = _mm_div_ps(four(1), L), fit = _mm_min_ps(_mm_fmadd_ps(L, four(P.fb), four(P.fa)), four(1)),
               k12 = _mm_min_ps(_mm_mul_ps(_mm_mul_ps(fit, four(.25f * SC * P.mu * t.m)), _mm_mul_ps(in, il)),
                                four(P.cap * SC)),
               j12 = _mm_mul_ps(k12, l12);
#ifdef S128_SSE2
  if ((w.small = q::exact(P, k12, j12))) {
    **w.g = BAR * (1 << SH) - 4;
    w.fit = (int)q::tiles<MINE>(w, t, P, U, k12, j12, r.on) * _mm_cvtss_f32(L);
    return;
  }
#endif
  const F8 k1 = _mm256_broadcastss_ps(k12), k2 = _mm256_broadcastss_ps(_mm_permute_ps(k12, 0x55)),
           j1 = _mm256_broadcastss_ps(j12), j2 = _mm256_broadcastss_ps(_mm_permute_ps(j12, 0x55)), at = all(P.at),
           up = all(P.up);
  F8* const c = r.c;
  c[0] = up;
  c[1] = all(1);
  c[2] = _mm256_broadcast_ps((const __m128*)P.tab[0]);
  c[3] = _mm256_broadcast_ps((const __m128*)P.tab[1]);
  c[4] = all(BAR);
  c[5] = all(-BAR / 8);
  c[6] = all(P.bar);
  st(c + 7, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));  // lane order that puts the packed bytes of own in column order
  size_t fits = 0;
  char* g = (char*)w.g + 4;
  **w.g = BAR * (1 << SH) - 4;
  int8_t* const own[3] = {w.own[0], w.own[1], w.own[2]};
  float *from = r.nr[0], *to = r.nr[1];
  from[64] = to[64] = 0;
  auto si = [](F8 x) { return _mm256_castps_si256(x); };
  // float max by integer compare: valid as y is never negative
  auto most = [&](F8 x, F8 y) { return _mm256_castsi256_ps(_mm256_max_epi32(si(x), si(y))); };
  // Eight counts of tile u, row k, from column i on, as floats; i >= 16 reaches into row k + 1.
  auto get = [&](int u, int k, int i) __attribute__((always_inline)) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_load_si128((const Q*)(out[u][k] + i))));
  };
  auto ahead = [&](int u, float* to) __attribute__((always_inline)) {
    for (int i = 0; i < 32; i += 8) {
      const F8 n = get(u, tri::N1, i);
      _mm256_store_ps(to + i, n);
      _mm256_store_ps(to + 32 + i, _mm256_div_ps(up, most(n, all(1))));
    }
  };
  ahead(0, from);
// The loop under #else in assembly; it mirrors the C++ form, and the instruction order affects speed
// only.
#if SS_AVX2
  // Constants that the assembly expects in ymm0 to ymm6.
  register F8 y0 __asm__("ymm0") = k1, y1 __asm__("ymm1") = k2, y2 __asm__("ymm2") = j1, y3 __asm__("ymm3") = j2,
                 y4 __asm__("ymm4") = at, y5 __asm__("ymm5") = all(SC);
  register Y y6 __asm__("ymm6") = cnt::d32(LOW - 3);
  size_t i = 0, x, y;
  const size_t end = 15 * U;
// Common tail of both assembly loops: swap the buffers, step to the next tile; then the operands that they share.
#define GX_END                                                                                     \
  "xchg %[to],%[from]\n add $15,%[i]\n add $256,%[out]\n add $240,%[g]\n cmp %[end],%[i]\n jne 1b" \
      : [out] "+&r"(out),                                                                          \
        [to] "+&r"(to),                                                                            \
        [from] "+&r"(from),                                                                        \
        [g] "+&r"(g),                                                                              \
        [i] "+&r"(i),                                                                              \
        [fits] "+&r"(fits),                                                                        \
        [x] "=&r"(x),                                                                              \
        [y] "=&r"(y)                                                                               \
      : "x"(y0), "x"(y1), "x"(y2), "x"(y3), "x"(y4), "x"(y5), "x"(y6), [c] "r"(c), [f] "r"(t.f), [end] "m"(end)
// The clobber list of both loops.
#define GX_USED : "cc", "memory", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15"
  if (MINE)
    __asm__ volatile(
        ".p2align 6\n 1:\n"
        "vpmovzxwd 272(%[out]),%%ymm7\n vmovaps 0(%[c]),%%ymm8\n vpmovzxwd 288(%[out]),%%ymm9\n vpmovzxwd 256(%[out]),%%ymm10\n vcvtdq2ps %%ymm10,%%ymm11\n vpmovzxwd 224(%[out]),%%ymm12\n vmovaps 96(%[c]),%%ymm13\n "
        "vcvtdq2ps %%ymm7,%%ymm14\n vpmaxsd 32(%[c]),%%ymm11,%%ymm15\n vdivps %%ymm15,%%ymm8,%%ymm10\n vmovaps %%ymm10,128(%[to])\n vpmovzxbd 0(%[f],%[i]),%%ymm7\n vcvtdq2ps %%ymm12,%%ymm15\n vmovaps 64(%[c]),%%ymm10\n "
        "vmovaps %%ymm11,0(%[to])\n vcvtdq2ps %%ymm9,%%ymm12\n vpmaxsd 32(%[c]),%%ymm14,%%ymm11\n vpmovzxwd 304(%[out]),%%ymm9\n vdivps %%ymm11,%%ymm8,%%ymm11\n vmovaps %%ymm14,32(%[to])\n vpmaxsd 32(%[c]),%%ymm12,%%ymm14\n "
        "vcvtdq2ps %%ymm9,%%ymm9\n vmovaps %%ymm9,96(%[to])\n vmovaps %%ymm11,160(%[to])\n vpmaxsd 32(%[c]),%%ymm9,%%ymm11\n vdivps %%ymm11,%%ymm8,%%ymm9\n vdivps %%ymm14,%%ymm8,%%ymm11\n vpermilps %%ymm7,%%ymm10,%%ymm8\n "
        "vmovaps %%ymm11,192(%[to])\n vpslld $28,%%ymm7,%%ymm14\n vblendvps %%ymm14,128(%[c]),%%ymm8,%%ymm10\n vpmovzxwd 96(%[out]),%%ymm11\n vmovaps %%ymm9,224(%[to])\n vpslld $29,%%ymm7,%%ymm9\n vandps %%ymm9,%%ymm14,%%ymm14\n "
        "vcvtdq2ps %%ymm11,%%ymm11\n vpermilps %%ymm7,%%ymm13,%%ymm7\n vpmovzxwd 192(%[out]),%%ymm13\n vblendvps %%ymm9,128(%[c]),%%ymm8,%%ymm9\n vblendvps %%ymm14,128(%[c]),%%ymm7,%%ymm8\n vcvtdq2ps %%ymm13,%%ymm14\n "
        "vaddps 160(%[c]),%%ymm10,%%ymm7\n vmovups 192(%[from]),%%ymm13\n vmovaps %%ymm12,64(%[to])\n vfnmadd231ps 64(%[from]),%%ymm3,%%ymm10\n vfmadd132ps %%ymm15,%%ymm4,%%ymm13\n vfnmadd231ps 4(%[from]),%%ymm2,%%ymm10\n "
        "vaddps 160(%[c]),%%ymm9,%%ymm12\n vfmadd231ps %%ymm15,%%ymm1,%%ymm10\n vfmadd231ps 132(%[from]),%%ymm14,%%ymm13\n vfmadd231ps %%ymm14,%%ymm0,%%ymm10\n vpxor %%ymm15,%%ymm15,%%ymm15\n vpmaxsd %%ymm15,%%ymm13,%%ymm14\n "
        "vpmovzxwd 64(%[out]),%%ymm15\n vpminsd %%ymm5,%%ymm14,%%ymm14\n vaddps %%ymm14,%%ymm10,%%ymm14\n vminps %%ymm7,%%ymm14,%%ymm10\n vcvtps2dq %%ymm10,%%ymm14\n vmovups 192(%[from]),%%ymm7\n vfmadd132ps %%ymm11,%%ymm4,%%ymm7\n "
        "vaddps 160(%[c]),%%ymm8,%%ymm10\n vcvtdq2ps %%ymm15,%%ymm15\n vfnmadd231ps 64(%[from]),%%ymm3,%%ymm8\n vfnmadd231ps 0(%[from]),%%ymm2,%%ymm8\n vfmadd231ps 128(%[from]),%%ymm15,%%ymm7\n vfmadd231ps %%ymm11,%%ymm1,%%ymm8\n "
        "vpxor %%ymm11,%%ymm11,%%ymm11\n vpslld $14,%%ymm14,%%ymm14\n vfmadd231ps %%ymm15,%%ymm0,%%ymm8\n vpmaxsd %%ymm11,%%ymm7,%%ymm15\n vpminsd %%ymm5,%%ymm15,%%ymm11\n vcvtps2dq %%ymm7,%%ymm15\n vcmpge_oqps 192(%[c]),%%ymm7,%%ymm7\n "
        "vmovmskps %%ymm7,%k[x]\n vaddps %%ymm11,%%ymm8,%%ymm7\n vpmovzxwd 160(%[out]),%%ymm11\n vcvtdq2ps %%ymm11,%%ymm8\n vpmovzxwd 128(%[out]),%%ymm11\n vminps %%ymm10,%%ymm7,%%ymm7\n vcvtdq2ps %%ymm11,%%ymm10\n "
        "vmovups 196(%[from]),%%ymm11\n vfmadd132ps %%ymm8,%%ymm4,%%ymm11\n vfnmadd231ps 68(%[from]),%%ymm3,%%ymm9\n vcvtps2dq %%ymm7,%%ymm7\n vfnmadd231ps 0(%[from]),%%ymm2,%%ymm9\n vfmadd231ps %%ymm8,%%ymm1,%%ymm9\n "
        "vpxor %%ymm8,%%ymm8,%%ymm8\n vfmadd231ps 128(%[from]),%%ymm10,%%ymm11\n vpmaxsd %%ymm8,%%ymm11,%%ymm8\n vcvtps2dq %%ymm11,%%ymm11\n vpminsd %%ymm5,%%ymm8,%%ymm8\n vfmadd231ps %%ymm10,%%ymm0,%%ymm9\n vaddps %%ymm8,%%ymm9,%%ymm10\n "
        "vpslld $14,%%ymm7,%%ymm9\n vminps %%ymm12,%%ymm10,%%ymm8\n vcvtps2dq %%ymm8,%%ymm7\n vpor %%ymm6,%%ymm14,%%ymm12\n vpor %%ymm6,%%ymm9,%%ymm10\n vpslld $14,%%ymm7,%%ymm8\n vpor %%ymm6,%%ymm8,%%ymm14\n vcvtps2dq %%ymm13,%%ymm9\n "
        "vpunpckhdq %%ymm14,%%ymm10,%%ymm7\n vpunpckldq %%ymm14,%%ymm10,%%ymm8\n vshufps $164,%%ymm12,%%ymm7,%%ymm13\n vshufps $4,%%ymm12,%%ymm8,%%ymm14\n vshufps $254,%%ymm12,%%ymm7,%%ymm10\n vshufps $94,%%ymm12,%%ymm8,%%ymm7\n "
        "vinserti128 $1,%%xmm10,%%ymm13,%%ymm8\n vmovdqu %%ymm8,32(%[g])\n vinserti128 $1,%%xmm7,%%ymm14,%%ymm12\n vmovdqu %%ymm12,0(%[g])\n vperm2i128 $49,%%ymm7,%%ymm14,%%ymm8\n vmovdqu %%ymm8,64(%[g])\n vmovdqa 224(%[c]),%%ymm12\n "
        "vpackssdw %%ymm15,%%ymm9,%%ymm14\n vpmovzxbd 8(%[f],%[i]),%%ymm7\n vperm2i128 $49,%%ymm10,%%ymm13,%%ymm8\n vpackssdw %%ymm11,%%ymm11,%%ymm9\n vpacksswb %%ymm9,%%ymm14,%%ymm15\n vpermd %%ymm15,%%ymm12,%%ymm10\n "
        "vpslld $28,%%ymm7,%%ymm13\n vmovq %%xmm10,1(%[own0],%[i])\n vpslld $29,%%ymm7,%%ymm11\n vmovdqu %%ymm8,96(%[g])\n vpmovzxwd 240(%[out]),%%ymm9\n vpmovzxwd 176(%[out]),%%ymm14\n vmovhpd %%xmm10,0(%[own1],%[i])\n "
        "vextracti128 $1,%%ymm10,%%xmm12\n vmovq %%xmm12,0(%[own2],%[i])\n vmovups 224(%[from]),%%ymm15\n vmovaps 64(%[c]),%%ymm8\n vpermilps %%ymm7,%%ymm8,%%ymm10\n vmovaps 96(%[c]),%%ymm12\n vblendvps %%ymm13,128(%[c]),%%ymm10,%%ymm8\n "
        "vpermilps %%ymm7,%%ymm12,%%ymm12\n vcvtdq2ps %%ymm14,%%ymm7\n vpmovzxwd 208(%[out]),%%ymm14\n vblendvps %%ymm11,128(%[c]),%%ymm10,%%ymm10\n vandps %%ymm11,%%ymm13,%%ymm11\n vcvtdq2ps %%ymm9,%%ymm13\n "
        "vblendvps %%ymm11,128(%[c]),%%ymm12,%%ymm9\n vpmovzxwd 112(%[out]),%%ymm12\n vaddps 160(%[c]),%%ymm8,%%ymm11\n vfmadd132ps %%ymm13,%%ymm4,%%ymm15\n vcvtdq2ps %%ymm14,%%ymm14\n vfnmadd231ps 96(%[from]),%%ymm3,%%ymm8\n "
        "vfnmadd231ps 36(%[from]),%%ymm2,%%ymm8\n vfmadd231ps %%ymm13,%%ymm1,%%ymm8\n vpxor %%ymm13,%%ymm13,%%ymm13\n vfmadd231ps %%ymm14,%%ymm0,%%ymm8\n vfmadd231ps 164(%[from]),%%ymm14,%%ymm15\n vcvtdq2ps %%ymm12,%%ymm14\n "
        "vpmaxsd %%ymm13,%%ymm15,%%ymm12\n vpminsd %%ymm5,%%ymm12,%%ymm13\n vaddps %%ymm13,%%ymm8,%%ymm12\n vpmovzxwd 80(%[out]),%%ymm8\n vcvtdq2ps %%ymm8,%%ymm13\n vminps %%ymm11,%%ymm12,%%ymm8\n vaddps 160(%[c]),%%ymm9,%%ymm11\n "
        "vmovups 224(%[from]),%%ymm12\n vfnmadd231ps 96(%[from]),%%ymm3,%%ymm9\n vfmadd132ps %%ymm14,%%ymm4,%%ymm12\n vfnmadd231ps 32(%[from]),%%ymm2,%%ymm9\n vcvtps2dq %%ymm8,%%ymm8\n vpslld $14,%%ymm8,%%ymm8\n "
        "vcvtps2dq %%ymm15,%%ymm15\n vfmadd231ps %%ymm14,%%ymm1,%%ymm9\n vpor %%ymm6,%%ymm8,%%ymm14\n vfmadd231ps 160(%[from]),%%ymm13,%%ymm12\n vcmpge_oqps 192(%[c]),%%ymm12,%%ymm8\n vfmadd231ps %%ymm13,%%ymm0,%%ymm9\n "
        "vpxor %%ymm13,%%ymm13,%%ymm13\n vpmaxsd %%ymm13,%%ymm12,%%ymm13\n vpminsd %%ymm5,%%ymm13,%%ymm13\n vmovmskps %%ymm8,%k[y]\n vaddps %%ymm13,%%ymm9,%%ymm8\n vmovups 228(%[from]),%%ymm13\n vminps %%ymm11,%%ymm8,%%ymm9\n "
        "vpmovzxwd 144(%[out]),%%ymm11\n vcvtps2dq %%ymm9,%%ymm8\n vfmadd132ps %%ymm7,%%ymm4,%%ymm13\n vcvtdq2ps %%ymm11,%%ymm9\n vcvtps2dq %%ymm12,%%ymm11\n vaddps 160(%[c]),%%ymm10,%%ymm12\n vfnmadd231ps 100(%[from]),%%ymm3,%%ymm10\n "
        "vfnmadd231ps 32(%[from]),%%ymm2,%%ymm10\n vpslld $14,%%ymm8,%%ymm8\n vfmadd231ps %%ymm7,%%ymm1,%%ymm10\n vfmadd231ps %%ymm9,%%ymm0,%%ymm10\n vpxor %%ymm7,%%ymm7,%%ymm7\n vfmadd231ps 160(%[from]),%%ymm9,%%ymm13\n "
        "vpmaxsd %%ymm7,%%ymm13,%%ymm9\n vcvtps2dq %%ymm13,%%ymm7\n vpminsd %%ymm5,%%ymm9,%%ymm13\n vaddps %%ymm13,%%ymm10,%%ymm9\n vminps %%ymm12,%%ymm9,%%ymm13\n vcvtps2dq %%ymm13,%%ymm10\n vpackssdw %%ymm11,%%ymm15,%%ymm12\n "
        "vpslld $14,%%ymm10,%%ymm9\n vpor %%ymm6,%%ymm8,%%ymm13\n vpor %%ymm6,%%ymm9,%%ymm11\n vpunpckldq %%ymm11,%%ymm13,%%ymm15\n vpunpckhdq %%ymm11,%%ymm13,%%ymm10\n vshufps $94,%%ymm14,%%ymm15,%%ymm8\n "
        "vshufps $4,%%ymm14,%%ymm15,%%ymm9\n vshufps $164,%%ymm14,%%ymm10,%%ymm13\n vshufps $254,%%ymm14,%%ymm10,%%ymm11\n vinserti128 $1,%%xmm8,%%ymm9,%%ymm15\n vmovdqu %%ymm15,128(%[g])\n vpackssdw %%ymm7,%%ymm7,%%ymm14\n "
        "vmovdqa 224(%[c]),%%ymm10\n shl $8,%[y]\n vpacksswb %%ymm14,%%ymm12,%%ymm15\n vpermd %%ymm15,%%ymm10,%%ymm7\n vextracti128 $1,%%ymm7,%%xmm14\n vinserti128 $1,%%xmm11,%%ymm13,%%ymm12\n vmovhpd %%xmm7,8(%[own1],%[i])\n "
        "vmovdqu %%ymm12,160(%[g])\n vperm2i128 $49,%%ymm11,%%ymm13,%%ymm15\n vmovq %%xmm14,8(%[own2],%[i])\n vmovq %%xmm7,9(%[own0],%[i])\n vperm2i128 $49,%%ymm8,%%ymm9,%%ymm10\n vmovdqu %%ymm15,224(%[g])\n or %[y],%[x]\n "
        "vmovdqu %%ymm10,192(%[g])\n and 256(%[c],%[i],2),%k[x]\n popcnt %[x],%[x]\n add %[x],%[fits]\n " GX_END,
        [own0] "r"(own[0]), [own1] "r"(own[1]), [own2] "r"(own[2])GX_USED);
  else
    __asm__ volatile(
        ".p2align 6\n 1:\n"
        "vpmovzxwd 256(%[out]),%%ymm7\n vpmovzxwd 272(%[out]),%%ymm8\n vpmovzxwd 288(%[out]),%%ymm9\n vmovaps 96(%[c]),%%ymm10\n vcvtdq2ps %%ymm9,%%ymm11\n vpmaxsd 32(%[c]),%%ymm11,%%ymm12\n vcvtdq2ps %%ymm7,%%ymm13\n "
        "vmovaps %%ymm13,0(%[to])\n vpmovzxbd 0(%[f],%[i]),%%ymm14\n vpmovzxwd 224(%[out]),%%ymm15\n vmovaps 0(%[c]),%%ymm9\n vcvtdq2ps %%ymm8,%%ymm7\n vpmaxsd 32(%[c]),%%ymm7,%%ymm8\n vdivps %%ymm8,%%ymm9,%%ymm8\n "
        "vpmaxsd 32(%[c]),%%ymm13,%%ymm13\n vdivps %%ymm13,%%ymm9,%%ymm13\n vmovaps %%ymm13,128(%[to])\n vmovaps %%ymm11,64(%[to])\n vdivps %%ymm12,%%ymm9,%%ymm13\n vmovaps %%ymm8,160(%[to])\n vmovaps %%ymm7,32(%[to])\n "
        "vpmovzxwd 160(%[out]),%%ymm11\n vpmovzxwd 304(%[out]),%%ymm12\n vmovups 192(%[from]),%%ymm8\n vmovaps 64(%[c]),%%ymm7\n vcvtdq2ps %%ymm12,%%ymm12\n vmovaps %%ymm13,192(%[to])\n vpermilps %%ymm14,%%ymm7,%%ymm13\n "
        "vpmaxsd 32(%[c]),%%ymm12,%%ymm7\n vpermilps %%ymm14,%%ymm10,%%ymm10\n vcvtdq2ps %%ymm15,%%ymm15\n vdivps %%ymm7,%%ymm9,%%ymm9\n vmovaps %%ymm9,224(%[to])\n vpslld $29,%%ymm14,%%ymm7\n vpslld $28,%%ymm14,%%ymm9\n "
        "vmovaps %%ymm12,96(%[to])\n vblendvps %%ymm7,128(%[c]),%%ymm13,%%ymm14\n vpmovzxwd 192(%[out]),%%ymm12\n vandps %%ymm7,%%ymm9,%%ymm7\n vblendvps %%ymm9,128(%[c]),%%ymm13,%%ymm9\n vaddps 160(%[c]),%%ymm9,%%ymm13\n "
        "vfnmadd231ps 64(%[from]),%%ymm3,%%ymm9\n vfmadd132ps %%ymm15,%%ymm4,%%ymm8\n vblendvps %%ymm7,128(%[c]),%%ymm10,%%ymm7\n vfnmadd231ps 4(%[from]),%%ymm2,%%ymm9\n vpxor %%ymm10,%%ymm10,%%ymm10\n vcvtdq2ps %%ymm12,%%ymm12\n "
        "vfmadd231ps %%ymm15,%%ymm1,%%ymm9\n vfmadd231ps %%ymm12,%%ymm0,%%ymm9\n vfmadd231ps 132(%[from]),%%ymm12,%%ymm8\n vpmaxsd %%ymm10,%%ymm8,%%ymm15\n vpmovzxwd 96(%[out]),%%ymm12\n vpmovzxwd 64(%[out]),%%ymm8\n "
        "vpminsd %%ymm5,%%ymm15,%%ymm10\n vaddps %%ymm10,%%ymm9,%%ymm15\n vminps %%ymm13,%%ymm15,%%ymm10\n vcvtps2dq %%ymm10,%%ymm9\n vaddps 160(%[c]),%%ymm7,%%ymm15\n vmovups 192(%[from]),%%ymm13\n "
        "vfnmadd231ps 64(%[from]),%%ymm3,%%ymm7\n vpslld $14,%%ymm9,%%ymm10\n vcvtdq2ps %%ymm12,%%ymm9\n vcvtdq2ps %%ymm8,%%ymm12\n vfmadd132ps %%ymm9,%%ymm4,%%ymm13\n vfmadd231ps 128(%[from]),%%ymm12,%%ymm13\n "
        "vcmpge_oqps 192(%[c]),%%ymm13,%%ymm8\n vmovmskps %%ymm8,%k[x]\n vpxor %%ymm8,%%ymm8,%%ymm8\n vpmaxsd %%ymm8,%%ymm13,%%ymm8\n vpor %%ymm6,%%ymm10,%%ymm13\n vpmovzxwd 128(%[out]),%%ymm10\n vpminsd %%ymm5,%%ymm8,%%ymm8\n "
        "vfnmadd231ps 0(%[from]),%%ymm2,%%ymm7\n vfmadd231ps %%ymm9,%%ymm1,%%ymm7\n vfmadd231ps %%ymm12,%%ymm0,%%ymm7\n vcvtdq2ps %%ymm10,%%ymm9\n vaddps %%ymm8,%%ymm7,%%ymm12\n vpmovzxbd 8(%[f],%[i]),%%ymm10\n "
        "vmovups 196(%[from]),%%ymm7\n vminps %%ymm15,%%ymm12,%%ymm8\n vpxor %%ymm15,%%ymm15,%%ymm15\n vaddps 160(%[c]),%%ymm14,%%ymm12\n vcvtdq2ps %%ymm11,%%ymm11\n vfnmadd231ps 68(%[from]),%%ymm3,%%ymm14\n "
        "vfmadd132ps %%ymm11,%%ymm4,%%ymm7\n vfmadd231ps 128(%[from]),%%ymm9,%%ymm7\n vfnmadd231ps 0(%[from]),%%ymm2,%%ymm14\n vfmadd231ps %%ymm11,%%ymm1,%%ymm14\n vmovaps 64(%[c]),%%ymm11\n vpmaxsd %%ymm15,%%ymm7,%%ymm15\n "
        "vpminsd %%ymm5,%%ymm15,%%ymm7\n vfmadd231ps %%ymm9,%%ymm0,%%ymm14\n vaddps %%ymm7,%%ymm14,%%ymm15\n vcvtps2dq %%ymm8,%%ymm9\n vminps %%ymm12,%%ymm15,%%ymm7\n vcvtps2dq %%ymm7,%%ymm14\n vpslld $14,%%ymm14,%%ymm8\n "
        "vpor %%ymm6,%%ymm8,%%ymm15\n vpslld $14,%%ymm9,%%ymm12\n vpor %%ymm6,%%ymm12,%%ymm7\n vpslld $28,%%ymm10,%%ymm14\n vpunpckhdq %%ymm15,%%ymm7,%%ymm8\n vpunpckldq %%ymm15,%%ymm7,%%ymm9\n vshufps $4,%%ymm13,%%ymm9,%%ymm12\n "
        "vshufps $94,%%ymm13,%%ymm9,%%ymm7\n vpslld $29,%%ymm10,%%ymm15\n vshufps $254,%%ymm13,%%ymm8,%%ymm9\n vshufps $164,%%ymm13,%%ymm8,%%ymm8\n vinserti128 $1,%%xmm7,%%ymm12,%%ymm13\n vpermilps %%ymm10,%%ymm11,%%ymm11\n "
        "vmovdqu %%ymm13,0(%[g])\n vmovaps 96(%[c]),%%ymm13\n vpermilps %%ymm10,%%ymm13,%%ymm10\n vperm2i128 $49,%%ymm7,%%ymm12,%%ymm13\n vinserti128 $1,%%xmm9,%%ymm8,%%ymm12\n vmovdqu %%ymm12,32(%[g])\n vmovdqu %%ymm13,64(%[g])\n "
        "vpxor %%ymm7,%%ymm7,%%ymm7\n vmovups 224(%[from]),%%ymm12\n vpmovzxwd 208(%[out]),%%ymm13\n vperm2i128 $49,%%ymm9,%%ymm8,%%ymm8\n vblendvps %%ymm15,128(%[c]),%%ymm11,%%ymm9\n vmovdqu %%ymm8,96(%[g])\n "
        "vpmovzxwd 240(%[out]),%%ymm8\n vandps %%ymm15,%%ymm14,%%ymm15\n vblendvps %%ymm14,128(%[c]),%%ymm11,%%ymm14\n vaddps 160(%[c]),%%ymm14,%%ymm11\n vfnmadd231ps 96(%[from]),%%ymm3,%%ymm14\n "
        "vblendvps %%ymm15,128(%[c]),%%ymm10,%%ymm10\n vfnmadd231ps 36(%[from]),%%ymm2,%%ymm14\n vcvtdq2ps %%ymm8,%%ymm15\n vfmadd231ps %%ymm15,%%ymm1,%%ymm14\n vcvtdq2ps %%ymm13,%%ymm8\n vpmovzxwd 80(%[out]),%%ymm13\n "
        "vfmadd231ps %%ymm8,%%ymm0,%%ymm14\n vfmadd132ps %%ymm15,%%ymm4,%%ymm12\n vfmadd231ps 164(%[from]),%%ymm8,%%ymm12\n vmovups 224(%[from]),%%ymm15\n vpmaxsd %%ymm7,%%ymm12,%%ymm8\n vcvtdq2ps %%ymm13,%%ymm7\n "
        "vpmovzxwd 112(%[out]),%%ymm12\n vpminsd %%ymm5,%%ymm8,%%ymm13\n vaddps %%ymm13,%%ymm14,%%ymm8\n vminps %%ymm11,%%ymm8,%%ymm14\n vcvtdq2ps %%ymm12,%%ymm13\n vcvtps2dq %%ymm14,%%ymm8\n vaddps 160(%[c]),%%ymm10,%%ymm11\n "
        "vpslld $14,%%ymm8,%%ymm12\n vpmovzxwd 176(%[out]),%%ymm14\n vfnmadd231ps 96(%[from]),%%ymm3,%%ymm10\n vfmadd132ps %%ymm13,%%ymm4,%%ymm15\n vfnmadd231ps 32(%[from]),%%ymm2,%%ymm10\n vfmadd231ps %%ymm13,%%ymm1,%%ymm10\n "
        "vfmadd231ps 160(%[from]),%%ymm7,%%ymm15\n vpxor %%ymm8,%%ymm8,%%ymm8\n vcvtdq2ps %%ymm14,%%ymm13\n vmovups 228(%[from]),%%ymm14\n vpor %%ymm6,%%ymm12,%%ymm12\n vpmaxsd %%ymm8,%%ymm15,%%ymm8\n vfmadd231ps %%ymm7,%%ymm0,%%ymm10\n "
        "vpminsd %%ymm5,%%ymm8,%%ymm7\n vpmovzxwd 144(%[out]),%%ymm8\n vaddps %%ymm7,%%ymm10,%%ymm7\n vcmpge_oqps 192(%[c]),%%ymm15,%%ymm10\n vcvtdq2ps %%ymm8,%%ymm15\n vfmadd132ps %%ymm13,%%ymm4,%%ymm14\n vminps %%ymm11,%%ymm7,%%ymm8\n "
        "vfmadd231ps 160(%[from]),%%ymm15,%%ymm14\n vcvtps2dq %%ymm8,%%ymm11\n vpslld $14,%%ymm11,%%ymm7\n vpor %%ymm6,%%ymm7,%%ymm8\n vmovmskps %%ymm10,%k[y]\n vaddps 160(%[c]),%%ymm9,%%ymm11\n vfnmadd231ps 100(%[from]),%%ymm3,%%ymm9\n "
        "vfnmadd231ps 32(%[from]),%%ymm2,%%ymm9\n vfmadd231ps %%ymm13,%%ymm1,%%ymm9\n vfmadd231ps %%ymm15,%%ymm0,%%ymm9\n vpxor %%ymm7,%%ymm7,%%ymm7\n vpmaxsd %%ymm7,%%ymm14,%%ymm10\n vpminsd %%ymm5,%%ymm10,%%ymm13\n "
        "vaddps %%ymm13,%%ymm9,%%ymm15\n vminps %%ymm11,%%ymm15,%%ymm7\n vcvtps2dq %%ymm7,%%ymm14\n vpslld $14,%%ymm14,%%ymm10\n vpor %%ymm6,%%ymm10,%%ymm9\n vpunpckldq %%ymm9,%%ymm8,%%ymm13\n vpunpckhdq %%ymm9,%%ymm8,%%ymm11\n "
        "vshufps $4,%%ymm12,%%ymm13,%%ymm15\n shl $8,%[y]\n vshufps $254,%%ymm12,%%ymm11,%%ymm7\n or %[y],%[x]\n vshufps $164,%%ymm12,%%ymm11,%%ymm14\n vshufps $94,%%ymm12,%%ymm13,%%ymm10\n vperm2i128 $49,%%ymm10,%%ymm15,%%ymm9\n "
        "vinserti128 $1,%%xmm10,%%ymm15,%%ymm8\n and 256(%[c],%[i],2),%k[x]\n popcnt %[x],%[x]\n vmovdqu %%ymm8,128(%[g])\n add %[x],%[fits]\n vinserti128 $1,%%xmm7,%%ymm14,%%ymm11\n vperm2i128 $49,%%ymm7,%%ymm14,%%ymm12\n "
        "vmovdqu %%ymm9,192(%[g])\n vmovdqu %%ymm12,224(%[g])\n vmovdqu %%ymm11,160(%[g])\n " GX_END GX_USED);
#undef GX_END
#undef GX_USED
#else
  // A tile has 15 columns, but 16 records are written; the next tile overwrites the sixteenth.
  for (int u = 0; u < U; u++, g -= 16, std::swap(from, to)) {
    ahead(u + 1, to);
    const float* const x0 = from;
#pragma GCC unroll 2
    for (int h = 0; h < 2; h++, g += 128) {
      const int i = 8 * h;
      const Y f = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const Q*)(t.f + 15 * u + i)));
      // nop, nom: sign bit set where bit 2 or bit 3 of the flag excludes the cell P1 or M1; such a cell gets BAR as its
      // base. Other cells get their base from P.tab by the two low bits of the flag.
      const F8 nop = _mm256_castsi256_ps(_mm256_slli_epi32(f, 29)), nom = _mm256_castsi256_ps(_mm256_slli_epi32(f, 28)),
               v = _mm256_permutevar_ps(c[2], f);
      Y q[3];
      auto of = [&](int k) __attribute__((always_inline)) { return _mm256_loadu_ps(x0 + i + k); };
      // One cell in eight columns. x: its counts over its couples in both chains, scaled by P.up and shifted by P.at;
      // on the diagonal (d == 1), pairs of the line with x >= P.bar are counted in fits. The gain is the base `by`, the
      // weighted counts less the weighted couples, and x clamped to 0..SC, at most by - BAR / 8. Result: gain << SH |
      // LOW - 3.
      auto cell = [&](int d, int k, F8 na, F8 ra, F8 nb, F8 rb, F8 by) __attribute__((always_inline)) {
        const F8 c1 = get(u, k, i), c2 = get(u, k + 1, i), x = _mm256_fmadd_ps(c1, ra, _mm256_fmadd_ps(c2, rb, at));
        if (d == 1)
          fits += __builtin_popcount(r.on[15 * u] >> i & _mm256_movemask_ps(_mm256_cmp_ps(x, c[6], _CMP_GE_OQ)));
        if (MINE) q[d] = _mm256_cvtps_epi32(x);
        const F8 y = _mm256_add_ps(
            _mm256_fmadd_ps(c1, k1, _mm256_fmadd_ps(c2, k2, _mm256_fnmadd_ps(na, j1, _mm256_fnmadd_ps(nb, j2, by)))),
            _mm256_castsi256_ps(_mm256_min_epi32(si(most(x, _mm256_setzero_ps())), si(all(SC)))));
        return _mm256_or_si256(_mm256_slli_epi32(_mm256_cvtps_epi32(_mm256_min_ps(y, _mm256_add_ps(by, c[5]))), SH),
                               cnt::d32(LOW - 3));
      };
      const Y m = cell(0, tri::M1, of(1), of(33), of(16), of(48), _mm256_blendv_ps(v, c[4], nom)),
              p = cell(2, tri::P1, of(0), of(32), of(17), of(49), _mm256_blendv_ps(v, c[4], nop)),
              o = cell(1, tri::C1, of(0), of(32), of(16), of(48),
                       _mm256_blendv_ps(_mm256_permutevar_ps(c[3], f), c[4], _mm256_and_ps(nop, nom))),
              // Interleave the three cells of each column into records; the cell left of the diagonal goes into the
              // next record.
              lo = _mm256_unpacklo_epi32(o, p), hi = _mm256_unpackhi_epi32(o, p), r0 = mix<0x04>(lo, m),
              r1 = mix<0x5e>(lo, m), r2 = mix<0xa4>(hi, m), r3 = mix<0xfe>(hi, m);
      if (MINE) {
        const Y e = _mm256_permutevar8x32_epi32(
            _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[2])), ld(c + 7));
        const int at = 15 * u + i;
        _mm_storel_epi64((Q*)(own[0] + at + 1), _mm256_castsi256_si128(e));
        _mm_storeh_pd((double*)(own[1] + at), _mm_castsi128_pd(_mm256_castsi256_si128(e)));
        _mm_storel_epi64((Q*)(own[2] + at), _mm256_extracti128_si256(e, 1));
      }
      stu(g, _mm256_inserti128_si256(r0, _mm256_castsi256_si128(r1), 1));
      stu(g + 32, _mm256_inserti128_si256(r2, _mm256_castsi256_si128(r3), 1));
      stu(g + 64, _mm256_permute2x128_si256(r0, r1, 0x31));
      stu(g + 96, _mm256_permute2x128_si256(r2, r3, 0x31));
    }
  }
#endif
  w.fit = (int)fits * _mm_cvtss_f32(L);
}

// Writes the control words (four, in, of) of line s from the pieces of t, giving the same records as notes() and walk()
// of gx.h, and sets l.records. Records start at 4; every piece takes a whole number of groups of four.
static inline void notes(Work& w, Line& l, const tri::Work& t, int s) {
  Notes& o = w.notes;
  const int g = (char*)l.g - (char*)&w - 16;  // byte offset of the gains within Work, as walk() adds it
  int r = 4, back = 4, reach = 3;
  const Y four = ld(tri::T2.at);
  for (int k = 0; k < t.nk; k++) {
    const int c = t.xc[k][1], d = t.ij[k + 1][0] - t.ij[k][0], up = d - (t.ij[k + 1][1] - t.ij[k][1]),
              at = d - std::max(up - 2, 0), in = std::min(at, c - 1), how = std::max(std::min(up, 2) + 2 + in - at, 0),
              n = c + 5 & ~3, z = r - t.xc[k][0];
    const Y of = _mm256_set1_epi64x(uint32_t(g - 16 * z) | uint64_t(t.base[k] - z * 0x10001) << 32),
            pick = cnt::d32(PL.pick[how]), most = cnt::d32(reach), to = cnt::d32(c + 2),
            from = cnt::d32(32 * (r - back));
    Y x = four, head = _mm256_setr_epi32(HEAD, 0, 0, 0, 0, 0, 0, 0);
    size_t q = r >> 2;
    for (int i = 0; i < n; i += 32, q += 8, x = _mm256_add_epi32(x, cnt::d32(32)), head = _mm256_setzero_si256()) {
      // The kind counts down the records left in the piece, at most 6; the first group of a piece has HEAD.
      stu(o.four[s] + q,
          _mm256_or_si256(
              _mm256_slli_epi32(_mm256_max_epi32(_mm256_min_epi32(_mm256_sub_epi32(to, x), cnt::d32(6)), head), 24),
              pick));
      // Where the records of the piece before lie in the ring K; beyond its reach, the zero rows are read.
      stu(o.in[s] + q,
          cnt::pick(_mm256_and_si256(_mm256_add_epi32(_mm256_slli_epi32(x, 5), from), cnt::d32(32 * RING - 1)),
                    cnt::d32(-128), _mm256_cmpgt_epi32(x, most)));
      stu(o.of[s] + 1 + q, of);
      stu(o.of[s] + 5 + q, of);
    }
    r += n;
    back = n - in;
    reach = c + 1 - in;
  }
  l.records = r;
}

// Turns the l.parts pieces of a traced path (was, of; last piece first) into l.got blocks that end just before l.end.
// It also fills l.cell (cells where the blocks end and start) and l.was[1] (cell, lane and length of each piece).
static inline void land(const Work& z, Line& l, const uint32_t* was, const uint64_t* of) {
  const size_t n = l.parts;
  const uint32_t g = (char*)l.g - (char*)&z - 16, sh = l.sh;
  uint32_t last = 0, lastc = 0, end = 0;
  size_t e = 0;
  int32_t *ends = l.cell[0] + 1, *starts = l.cell[1] + 1;
  uint32_t* const own = l.was[1];
  Blk* const o = l.end;
  // Writes the block at hand: residues a and b as one 32-bit word, its length, and the cell where it starts.
  auto shut = [&] {
    memcpy((char*)(o - e), &last, 4);
    o[-e].n = end - last;
    starts[e] = lastc;
  };
  for (size_t i = 0; i < n; i++) {  // pieces that continue each other become one block
    const uint32_t a = (was[i] & LOW) - 1, from = (was[i] >> 16 & LOW) - 1,
                   ab = (of[i] >> 32) + (from >> 2) * 0x10001 + ((a & 3) - 1 << 16), len = a - from >> 2,
                   to = ab + len * 0x10001, z4 = g - (uint32_t)of[i] >> 2, c = from - z4;
    const bool off = to != last;
    shut();
    ends[e] = a - z4 - 4;
    e += off;
    end = off ? to : end;
    own[i] = c >> 2 | (c & 3) << sh | len << 16;
    last = ab;
    lastc = c;
  }
  shut();
  *starts = lastc;
  *l.cell[0] = *l.cell[1] = 0;
  l.got = e;
}

// Traceback of the four lines of a group; each call takes one piece of each. Places count from 1 here; 0 is the end of
// a path and leads to itself. at: the place reached; m: pieces found so far.
struct Back {
  Notes* w;
  size_t at[4], m[4];

  __attribute__((always_inline)) void operator()() {
#pragma GCC unroll 4
    for (int s = 0; s < 4; s++) {
      // Word h (0: X, 1: H) of place p in E: record p >> 2 (from row 2 on), lane (p & 3) - 1 of the half that belongs
      // to line s.
      auto E = [&](size_t p, int h) { return (w->E[s >> 1][2] + 8 * (s & 1) - 2 + h)[2 * (p + (p & ~3ul))]; };
      const size_t from = E(at[s], 0);
      w->was[s][m[s]] = at[s] | from << 16;
      w->by_piece[s][m[s]] = w->of[s][at[s] + 15 >> 4];
      m[s] += at[s] != 0;
      at[s] = -E(from & LOW, 1) & LOW;
    }
  }

  // Finishes all four tracebacks and turns the paths of the first n lines into blocks.
  void end(Work& z, int n) {
    Back b = *this;
    while (b.at[0] | b.at[1] | b.at[2] | b.at[3]) b();
    for (int s = 0; s < n; s++) z.line[s].parts = b.m[s], land(z, z.line[s], w->was[s], w->by_piece[s]);
  }
};

// Finds the best paths of lines s and s + 1 (of n), one in each half of the vectors, with the same results as gx.h. It
// fills the traceback rows E and returns the last one, whose words 1 and 9 hold the places where the two paths end.
static __attribute__((noinline)) const uint16_t* walk(Work& z, int s, int n) {
  Notes& w = z.notes;
  const size_t N = std::max(z.line[s].records, s + 1 < n ? z.line[s + 1].records : 0);
  using cnt::d32;
  // Pad the shorter line (or a missing one) with empty control words up to the length of the longer.
  for (int j = s; j < s + 2; j++)
    for (size_t q = j < n ? z.line[j].records >> 2 : 1; 4 * q < N; q += 8)
      stu(w.four[j] + q, d32(0)), stu(w.in[j] + q, d32(-128)), stu(w.of[j] + 1 + q, d32(0)),
          stu(w.of[j] + 5 + q, d32(0));
  const Y zz = _mm256_setzero_si256();
  for (int i = 0; i < 4; i++) st(w.K[i], zz), st(w.K[2 * RING + i], zz);
  uint16_t(*E)[16] = w.E[s >> 1] + 6;
  const char* g = (const char*)&z + 64;
  const int32_t* place = PL.low + 16;
// The loop under #else in assembly; it mirrors the C++ form, and the instruction order affects speed
// only.
#if SS_AVX2
  size_t q = 1, g0, g1, k0, k1;
  const size_t end = N + 3 >> 2;
  int32_t(*to)[8] = w.K + 4;
  if (q < end)
    __asm__ volatile(
        ".irp r,0,1,2,3,5,6,7,8\n vpxor %%xmm\\r,%%xmm\\r,%%xmm\\r\n .endr\n vmovdqa 320(%[c]),%%ymm4\n .p2align 6\n 1:\n"
        "movslq (%[of],%[q],8),%[g0]\n vpbroadcastd %c[FOUR](%[four],%[q],4),%%ymm9\n movslq %c[OF](%[of],%[q],8),%[g1]\n movslq %c[IN]+%c[FOUR](%[four],%[q],4),%[k1]\n vpbroadcastd (%[four],%[q],4),%%ymm10\n "
        "vpblendd $240,%%ymm9,%%ymm10,%%ymm11\n vpsrlvd 256(%[c]),%%ymm11,%%ymm12\n vpcmpgtd 288(%[c]),%%ymm12,%%ymm13\n vmovdqu 0(%[g],%[g0]),%%xmm14\n vinserti128 $1,0(%[g],%[g1]),%%ymm14,%%ymm15\n vpmaxud %%ymm5,%%ymm2,%%ymm9\n "
        "vpshufb 192(%[c]),%%ymm11,%%ymm10\n movslq %c[IN](%[four],%[q],4),%[k0]\n vpandn %%ymm12,%%ymm13,%%ymm14\n vpcmpgtd 64(%[c]),%%ymm14,%%ymm11\n vbroadcasti128 0(%[place]),%%ymm2\n vpaddd %%ymm15,%%ymm3,%%ymm3\n "
        "vpor 0(%[c]),%%ymm2,%%ymm15\n vpcmpgtd 64(%[c]),%%ymm12,%%ymm5\n vpand %%ymm11,%%ymm9,%%ymm2\n vpblendvb %%ymm13,%%ymm15,%%ymm3,%%ymm3\n vpaddb 224(%[c]),%%ymm10,%%ymm9\n vbroadcasti128 0(%[place]),%%ymm15\n "
        "vpandn %%ymm0,%%ymm13,%%ymm0\n vpaddd %%ymm3,%%ymm2,%%ymm10\n vpshufb %%ymm9,%%ymm1,%%ymm13\n vpand %%ymm4,%%ymm10,%%ymm10\n vpor %%ymm10,%%ymm15,%%ymm10\n vpand %%ymm11,%%ymm10,%%ymm15\n vmovdqa 0(%[K],%[k0]),%%ymm11\n "
        "vpaddb %%ymm9,%%ymm9,%%ymm10\n vpblendd $240,0(%[K],%[k1]),%%ymm11,%%ymm11\n vpand %%ymm5,%%ymm11,%%ymm11\n vpmaxsd %%ymm11,%%ymm0,%%ymm11\n vpshufd $208,%%ymm15,%%ymm1\n vpmaxsd %%ymm1,%%ymm15,%%ymm1\n "
        "vshufps $201,%%ymm15,%%ymm0,%%ymm15\n vpmaxsd %%ymm11,%%ymm1,%%ymm11\n vpmaxsd %%ymm15,%%ymm11,%%ymm0\n vmovdqu 16(%[g],%[g0]),%%xmm11\n vpslld $16,%%ymm0,%%ymm15\n vinserti128 $1,16(%[g],%[g1]),%%ymm11,%%ymm11\n "
        "vpshufb %%ymm9,%%ymm0,%%ymm1\n vpblendw $170,%%ymm15,%%ymm2,%%ymm15\n vpand %%ymm4,%%ymm0,%%ymm5\n vpblendvb %%ymm10,%%ymm1,%%ymm13,%%ymm1\n vpsubd %%ymm3,%%ymm5,%%ymm5\n vmovdqa %%ymm15,0(%[E])\n vmovdqa %%ymm1,1024(%[to])\n "
        "vpcmpgtd 96(%[c]),%%ymm14,%%ymm13\n vpmaxud %%ymm6,%%ymm2,%%ymm15\n vbroadcasti128 16(%[place]),%%ymm6\n vpand %%ymm13,%%ymm15,%%ymm2\n vpaddd %%ymm11,%%ymm3,%%ymm3\n vpaddd %%ymm3,%%ymm2,%%ymm15\n "
        "vpcmpgtd 96(%[c]),%%ymm12,%%ymm11\n vmovdqa %%ymm1,0(%[to])\n vpand %%ymm4,%%ymm15,%%ymm15\n vpor %%ymm15,%%ymm6,%%ymm15\n vpand %%ymm13,%%ymm15,%%ymm15\n vpshufd $208,%%ymm15,%%ymm13\n vmovdqa 32(%[K],%[k0]),%%ymm6\n "
        "vpblendd $240,32(%[K],%[k1]),%%ymm6,%%ymm6\n vpand %%ymm11,%%ymm6,%%ymm11\n vpmaxsd %%ymm11,%%ymm0,%%ymm11\n vshufps $201,%%ymm15,%%ymm0,%%ymm0\n vpmaxsd %%ymm13,%%ymm15,%%ymm13\n vpmaxsd %%ymm11,%%ymm13,%%ymm15\n "
        "vpmaxsd %%ymm0,%%ymm15,%%ymm0\n vpand %%ymm4,%%ymm0,%%ymm13\n vpshufb %%ymm9,%%ymm0,%%ymm11\n vpcmpgtd 32(%[c]),%%ymm12,%%ymm15\n vpmaxud %%ymm7,%%ymm2,%%ymm7\n vpshufb %%ymm9,%%ymm1,%%ymm6\n "
        "vpblendvb %%ymm10,%%ymm11,%%ymm6,%%ymm11\n vpblendvb %%ymm15,%%ymm11,%%ymm1,%%ymm1\n vpslld $16,%%ymm0,%%ymm11\n vpblendw $170,%%ymm11,%%ymm2,%%ymm15\n vpcmpgtd 128(%[c]),%%ymm14,%%ymm11\n vmovdqu 32(%[g],%[g0]),%%xmm2\n "
        "vmovdqa %%ymm15,32(%[E])\n vpsubd %%ymm3,%%ymm13,%%ymm6\n vinserti128 $1,32(%[g],%[g1]),%%ymm2,%%ymm15\n vpand %%ymm11,%%ymm7,%%ymm2\n vbroadcasti128 32(%[place]),%%ymm13\n vpaddd %%ymm15,%%ymm3,%%ymm3\n "
        "vpaddd %%ymm3,%%ymm2,%%ymm15\n vpand %%ymm4,%%ymm15,%%ymm15\n vpor %%ymm15,%%ymm13,%%ymm15\n vpand %%ymm11,%%ymm15,%%ymm13\n vpmaxud %%ymm8,%%ymm2,%%ymm15\n vpcmpgtd 128(%[c]),%%ymm12,%%ymm11\n vmovdqa 64(%[K],%[k0]),%%ymm7\n "
        "vmovdqa %%ymm1,1056(%[to])\n vpblendd $240,64(%[K],%[k1]),%%ymm7,%%ymm7\n vpand %%ymm11,%%ymm7,%%ymm11\n vpmaxsd %%ymm11,%%ymm0,%%ymm11\n vpshufd $208,%%ymm13,%%ymm7\n vpcmpgtd 64(%[c]),%%ymm12,%%ymm8\n vmovdqa %%ymm1,32(%[to])\n "
        "vpmaxsd %%ymm7,%%ymm13,%%ymm7\n vpmaxsd %%ymm11,%%ymm7,%%ymm11\n vpshufb %%ymm9,%%ymm1,%%ymm7\n vshufps $201,%%ymm13,%%ymm0,%%ymm13\n vpmaxsd %%ymm13,%%ymm11,%%ymm0\n vpshufb %%ymm9,%%ymm0,%%ymm11\n vpand %%ymm4,%%ymm0,%%ymm13\n "
        "vpblendvb %%ymm10,%%ymm11,%%ymm7,%%ymm11\n vpsubd %%ymm3,%%ymm13,%%ymm7\n vpblendvb %%ymm8,%%ymm11,%%ymm1,%%ymm1\n vmovdqu 48(%[g],%[g0]),%%xmm13\n vinserti128 $1,48(%[g],%[g1]),%%ymm13,%%ymm11\n vpaddd %%ymm11,%%ymm3,%%ymm3\n "
        "vbroadcasti128 48(%[place]),%%ymm13\n vpslld $16,%%ymm0,%%ymm11\n vmovdqa 96(%[K],%[k0]),%%ymm8\n vpcmpgtd 160(%[c]),%%ymm14,%%ymm14\n vpblendw $170,%%ymm11,%%ymm2,%%ymm11\n vpand %%ymm14,%%ymm15,%%ymm2\n "
        "vmovdqa %%ymm1,64(%[to])\n vpaddd %%ymm3,%%ymm2,%%ymm15\n vpand %%ymm4,%%ymm15,%%ymm15\n vpor %%ymm15,%%ymm13,%%ymm15\n vpcmpgtd 160(%[c]),%%ymm12,%%ymm13\n vpand %%ymm14,%%ymm15,%%ymm14\n vmovdqa %%ymm1,1088(%[to])\n "
        "vpcmpgtd 96(%[c]),%%ymm12,%%ymm15\n vpblendd $240,96(%[K],%[k1]),%%ymm8,%%ymm12\n vpand %%ymm13,%%ymm12,%%ymm13\n vmovdqa %%ymm11,64(%[E])\n vpmaxsd %%ymm13,%%ymm0,%%ymm12\n vpshufd $208,%%ymm14,%%ymm11\n "
        "vpmaxsd %%ymm11,%%ymm14,%%ymm13\n vpmaxsd %%ymm12,%%ymm13,%%ymm11\n vpshufb %%ymm9,%%ymm1,%%ymm12\n vshufps $201,%%ymm14,%%ymm0,%%ymm13\n vpmaxsd %%ymm13,%%ymm11,%%ymm0\n vpslld $16,%%ymm0,%%ymm14\n vpand %%ymm4,%%ymm0,%%ymm11\n "
        "vpshufb %%ymm9,%%ymm0,%%ymm13\n vpsubd %%ymm3,%%ymm11,%%ymm8\n vpblendw $170,%%ymm14,%%ymm2,%%ymm9\n vpblendvb %%ymm10,%%ymm13,%%ymm12,%%ymm11\n vpblendvb %%ymm15,%%ymm11,%%ymm1,%%ymm1\n vmovdqa %%ymm9,96(%[E])\n "
        "vmovdqa %%ymm1,96(%[to])\n vmovdqa %%ymm1,1120(%[to])\n "
        "inc %[q]\n add $64,%[g]\n add $64,%[place]\n sub $-128,%[E]\n mov %k[q],%k[to]\n shl $7,%k[to]\n and %[ring],%k[to]\n add %[K],%[to]\n cmp %[end],%[q]\n jne 1b"
        : [q] "+&r"(q), [g] "+&r"(g), [place] "+&r"(place), [E] "+&r"(E), [to] "+&r"(to), [g0] "=&r"(g0),
          [g1] "=&r"(g1), [k0] "=&r"(k0), [k1] "=&r"(k1)
        : [c] "r"(PL.c), [K] "r"(w.K), [four] "r"(w.four[s]), [of] "r"(w.of[s] + 1), [end] "m"(end),
          [ring] "i"(32 * RING - 1), [OF] "i"(sizeof *w.of), [FOUR] "i"(sizeof *w.four), [IN] "i"(-(int)sizeof w.in)
        : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10",
          "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
#else
  auto mx = [](Y a, Y b) { return _mm256_max_epi32(a, b); };
  auto c = [](int k) { return ld(PL.c[k]); };
  const Y hi = c(10);
  // C: running sum of the gains per lane. H: the best path so far. T[i]: H less C as of four records earlier, where a
  // piece may begin. X: the best such beginning. K: what later pieces read from the ring.
  Y H = zz, K = zz, X = zz, C = zz, T[4] = {zz, zz, zz, zz};
  for (size_t q = 1; 4 * q < N; q++, g += 64, place += 16, E += 4) {
    // Control words of this group of four records: how and late select the lanes of K or H that go into K. head marks
    // the first group of a piece, which starts C and H anew.
    const Y four = _mm256_blend_epi32(d32(w.four[s][q]), d32(w.four[s + 1][q]), 0xf0),
            how = _mm256_add_epi8(_mm256_shuffle_epi8(four, c(6)), c(7)), late = _mm256_add_epi8(how, how),
            kind = _mm256_srlv_epi32(four, c(8)), head = _mm256_cmpgt_epi32(kind, c(9)),
            open = _mm256_andnot_si256(head, kind);
    const char *g0 = g + (int32_t)w.of[s][1 + q], *g1 = g + (int32_t)w.of[s + 1][1 + q],
               *k0 = (const char*)w.K + w.in[s][q], *k1 = (const char*)w.K + w.in[s + 1][q];
    int32_t(*to)[8] = w.K + (4 * q & RING - 1);
#pragma GCC unroll 4
    for (int i = 0; i < 4; i++) {
      const Y at = cnt::twice(place + 4 * i), shut = _mm256_cmpgt_epi32(open, c(i + 2)),
              two = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const Q*)g0 + i)),
                                            _mm_loadu_si128((const Q*)g1 + i), 1);
      C = _mm256_add_epi32(C, two);
      if (!i) C = cnt::pick(C, _mm256_or_si256(at, c(0)), head), H = _mm256_andnot_si256(head, H);
      X = _mm256_and_si256(_mm256_max_epu32(T[i], X), shut);
      // e: the best path whose last piece ends in this cell, with the place in its low bits. u: that, or what an
      // earlier piece left in the ring.
      const Y e = _mm256_and_si256(_mm256_or_si256(_mm256_and_si256(_mm256_add_epi32(X, C), hi), at), shut),
              u = mx(mx(e, _mm256_and_si256(_mm256_blend_epi32(ld(k0 + 32 * i), ld(k1 + 32 * i), 0xf0),
                                            _mm256_cmpgt_epi32(kind, c(i + 2)))),
                     _mm256_shuffle_epi32(e, 0xd0));
      H = mx(mx(u, H), mix<0xc9>(H, e));
      T[i] = _mm256_sub_epi32(_mm256_and_si256(H, hi), C);
      const Y k = cnt::pick(_mm256_shuffle_epi8(K, how), _mm256_shuffle_epi8(H, how), late);
      K = i ? cnt::pick(K, k, _mm256_cmpgt_epi32(kind, c(i))) : k;  // K is always taken at the first record of a group
      st(to[i], K);
      st(to[i + RING], K);
      st(E[i], _mm256_blend_epi16(X, _mm256_slli_epi32(H, 16), 0xaa));
    }
  }
#endif
  return E[-1];
}

// Same results as run() of gx.h. Handles jobs 0..n-1 (job(i) gives chains, blocks and parameters) in groups of up to
// four lines: count, gains, notes, then walk() for each two lines. The traceback of a group is passed to tri::count()
// of the next job and finished by Back::end(). own(i): fill Line::own too. out: block memory, advanced by the room of
// each line. then(k, due) is called once the k lines of a group have their blocks; due holds their job numbers.
template <class Of, class Own, class Then>
static inline void run(Work& w, int n, Of job, Blk*& out, Own own, Then then) {
  tri::Lay x;
  Back back;

  struct {
    void operator()() {}
  } none;

  int due[4], s = 0, wait = 0;  // s: lines gathered; wait: lines whose traceback is open
  char* p = w.room;
  tri::Work& t = w.one;
  t.out = w.out;
  t.room = &w.tiles;
  for (int i = 0;; i++) {
    int U = 0, LA = 0;
    const Par* P = nullptr;
    if (i < n)
      if (const Job j = job(i); x.plan(t, j.A, j.LA, j.B, j.LB, j.blk, j.nb, j.P.R, j.P.E, j.P.T))
        x.close(), LA = j.LA, P = &j.P, U = wait ? tri::count(t, back) : tri::count(t, none);
    if (wait) back.end(w, wait), then(wait, due), wait = 0;
    if (i == n) break;
    if (Line& l = w.line[s]; U)
      p = l.take(p, t), own(i) ? gains<true>(l, t, *P, U) : gains<false>(l, t, *P, U),
      // Reserve room for the most blocks that the path can have; land() fills it backwards from l.end.
      l.end = out += (std::min(LA, t.M) >> 2) + 1, notes(w, l, t, s), due[s++] = i;
    if (s == 4 || s && i + 1 == n) {
      back = {&w.notes};
      for (int j = 0; j < s; j += 2) {
#ifdef S128_SSE2
        if (w.line[j].small && (j + 1 == s || w.line[j + 1].small)) {
          back.at[j] = -q::walk(w, j) & LOW;
          if (j + 1 < s) back.at[j + 1] = -q::walk(w, j + 1) & LOW;
          continue;
        }
#endif
        const uint16_t* e = walk(w, j, s);
        back.at[j] = -e[1] & LOW;
        back.at[j + 1] = -e[9] & LOW;
      }
      wait = s;
      s = 0;
      p = w.room;
    }
  }
}

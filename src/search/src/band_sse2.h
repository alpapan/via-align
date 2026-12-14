// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// band_sse2.h: the kernel of band2.h for plain SSE2, with the same result. Included by band2.h only.
// The sums of products are exact, in 32 bits. Four cells in a row take five products in place of eight (Toom-Cook at 0,
// 1, -1, 2 and infinity; Winograd 1980), which gives six times each sum.
// Diagonal d = 2 x lane + h lies in word d / 8 of vector d % 8. Cells are stored less 32,768, for the signed maximum.

#pragma once
S2_NAMES

// A block holds a unit of UNIT2 columns. Each of its arrays has an entry for every eighth column, of this unit and then
// of the next, so that no load crosses a cache line.
enum {
  CAP2 = 1024,  // columns held at once
  UNIT2 = 64,
  STEP1 = 128,  // bytes for two planes of bytes: the tiles that begin at columns 0 and 4 of every eight
  PASS1 = 16 * STEP1,  // bytes of one of the five products
  OL = 5 * PASS1,  // offset of the letter scores: eight arrays of 32 bytes a letter
  ALL2 = OL + 256 * (NAA + 1),
  PADV = -1536,  // letter score in padding, as in band2.h
  LOW = -32768  // zero, as cells are stored
};

// FL2: floors of the odd diagonals. TAB1[x][a]: score of the letters x (column) and a (row). g_add: what even and odd
// columns add to it.
alignas(64) static uint16_t FL2[NF][LN];
alignas(16) static int16_t TAB1[LN][24];
static int g_add[2];

// Place of lane a among the 32 words for one h.
INL int spot(long a) { return (a & 3) * 8 + (a >> 2); }

static __attribute__((noinline, cold)) void floors1(int n) {
  for (int& u = g_made<true>; u < std::min<int>(n + 64, NF); u++)
    for (int a = 0; a < LN; a++) FL2[u][spot(a)] = LOW + BASE + g_ge * (4 * u + 2 * a + 1);
}

// even, odd: what band2.h adds to the letter scores of even and odd columns. The scores here are stored less g_go, and
// the sums come 256 too high.
static void init1(int even, int odd) {
  for (int x = 0; x < NAA; x++)
    for (int a = 0; a < NAA; a++) TAB1[x][a] = TAB[a][x ^ PADX] - PADS;
  g_add[0] = even - 128;
  g_add[1] = odd - 128 - g_go;
  g_made<true> = 0;
  if (G.nthreads > 1) floors1(NF);
}

// Letter score of a padded row or column, by the parity of the column.
INL int padded(int k) { return PADV - 128 - (k & 1) * g_go; }

INL X add16(X a, X b) { return _mm_add_epi16(a, b); }

INL X sub16(X a, X b) { return _mm_sub_epi16(a, b); }

INL X max16(X a, X b) { return _mm_max_epi16(a, b); }

// Transposes four vectors of four 32-bit lanes.
INL void turn4(X& a, X& b, X& c, X& d) {
  const X p = _mm_unpacklo_epi32(a, b), q = _mm_unpackhi_epi32(a, b), r = _mm_unpacklo_epi32(c, d),
          s = _mm_unpackhi_epi32(c, d);
  a = _mm_unpacklo_epi64(p, r);
  b = _mm_unpackhi_epi64(p, r);
  c = _mm_unpacklo_epi64(q, s);
  d = _mm_unpackhi_epi64(q, s);
}

// Copies the words of residues from .. from + n - 1 of p to o; those outside c.lo .. c.hi - 1 become `fill`.
static void inside(const ChCache& c, const void* p, int from, int n, int32_t fill, int32_t* o) {
  for (int i = 0; i < n; i++) o[i] = from + i >= c.lo && from + i < c.hi ? ((const int32_t*)p)[from + i] : fill;
}

struct Cols2 {
  alignas(64) char before[ALL2], z[CAP2 / UNIT2 + 1][ALL2];
  const ChCache* of;
  int c0;
  uint32_t have, pads;
};

// Fills the blocks at `to` for the units named by the bits of todo (bit u: columns c0 + UNIT2 * u on) of chain c.
// Columns outside the chain count as rows of 64 with the letter PADX.
static __attribute__((noinline)) void planes2(const ChCache& c, int c0, uint32_t todo, char* to) {
  enum { N = UNIT2 + 4 };

  alignas(16) int32_t edge[NG + 1][N];
  for (; todo; todo &= todo - 1) {
    const int j = c0 + UNIT2 * __builtin_ctz(todo);
    char* const o = to + (j - c0) / UNIT2 * ALL2;
    cp z = c.z + 4 * j;
    const int32_t* side = c.side + j;
    long ld = c.ld;
    if (j < c.lo || j + N > c.hi) {
      for (int g = 0; g < NG; g++) inside(c, c.z + g * ld, j, N, 0x40404040, edge[g]);
      inside(c, c.side, j, N, PADX, edge[NG]);
      z = (cp)edge, side = edge[NG], ld = 4 * N;
    }
    // Where the sums start travels in the spare byte, in units of 32: t for each column, and from these the five values
    // that the words t, 64, -32, 32 and -32 of the rows (rows1) turn into six times t + t of each cell.
    alignas(16) int32_t t[N], start[5][2][8];
    for (int i = 0; i < N; i += 4) {
      X x = lu(z + 4 * i);
      for (int g = 1; g < NG; g++) x ^= lu(z + g * ld + 4 * i);
      x ^= _mm_srli_epi32(x, 16);
      x ^= _mm_srli_epi32(x, 8);
      st(t + i, add(add(_mm_srli_epi32(lu(side + i), 5), add(x, x)) & d32(3), d32((64 - MID2 - LOW) / 64)));
    }
    for (int i = 0; i < 16; i++) {
      const int* u = t + 4 * i;
      const int s0 = u[0] + u[1], s1 = u[1] + u[2], s2 = u[2] + u[3], s3 = u[3] + u[4],
                v[5] = {-768, s2 - 2 * s1, -s1 - s2, 6 * s0 + 3 * s1 - 3 * s2, 12 * s1 + 6 * s2 - 6 * s3};
      for (int p = 0; p < 5; p++) start[p][i & 1][i >> 1] = v[p] & 0xffff;
    }
    for (int g = 0; g < NG; g++, z += ld)
      for (int h = 0; h < 2; h++) {
        // d[s][k]: bytes 2 s and 2 s + 1 less 64, as words, of columns k, k + 8, k + 16 and k + 24 of this half.
        X d[2][9];
        for (int k = 0; k <= 8; k += 2) {
          X v[4];
          for (int l = 0; l < 4; l++)
            v[l] = sub16(_mm_unpacklo_epi8(_mm_loadl_epi64((const X*)(z + 4 * (32 * h + 8 * l + k))), zero()), w16(64));
          turn4(v[0], v[1], v[2], v[3]);
          d[0][k] = v[0], d[1][k] = v[1];
          if (k < 8) d[0][k + 1] = v[2], d[1][k + 1] = v[3];
        }
        for (int s = 0; s < 2; s++)
          for (int e = 0; e < 2; e++) {
            const X *x = d[s] + 4 * e, two = add16(x[1], x[1]), a = sub16(x[3], x[1]), b = sub16(x[0], x[2]),
                    f = sub16(sub16(x[4], x[2]), add16(a, a)), m = sub16(add16(two, x[2]), x[3]);
            auto times = [](X v, int k) S128_M { return _mm_mullo_epi16(v, w16(k)); };
            const X v[5] = {times(m, 3), sub16(sub16(times(x[2], 3), two), x[3]), a, times(add16(add16(b, b), a), 3),
                            times(f, 6)};
            char* p = o + (2 * g + s) * STEP1 + 64 * e + 16 * h;
            for (int k = 0; k < 5; k++, p += PASS1) {
              const X y = g + s ? v[k] : v[k] | s2::ld(start[k][e] + 4 * h);
              st(p, y);
              st(p + 32 - ALL2, y);
            }
          }
      }
    // Letter scores, for the eight columns k, k + 8, ... at a time.
    for (int k = 0; k < 8; k++) {
      alignas(16) int16_t more[8];
      for (int l = 0; l < 8; l++) {
        const int w = side[8 * l + k];
        more[l] = (w & PADX) == PADX ? padded(k) : (int8_t)(w >> 16) + g_add[k & 1];
      }
      for (int a = 0; a < 24; a += 8) {
        X v[8];
        for (int l = 0; l < 8; l += 2) {
          const X x = s2::ld(TAB1[side[8 * l + k] & PADX] + a), y = s2::ld(TAB1[side[8 * l + 8 + k] & PADX] + a);
          v[l / 2] = _mm_unpacklo_epi16(x, y);
          v[l / 2 + 4] = _mm_unpackhi_epi16(x, y);
        }
        turn4(v[0], v[1], v[2], v[3]);
        turn4(v[4], v[5], v[6], v[7]);
        for (int i = 0; i < 8 && a + i < NAA; i++) {
          char* p = o + OL + 256 * (a + i) + 32 * k;
          const X y = add16(v[i], s2::ld(more));
          st(p, y);
          st(p + 16 - ALL2, y);
        }
      }
    }
  }
}

// State of one run of the kernel. g: the words of four rows of cells for the five products; P: the last P of cells1() +
// g_go; sc: the scores of two rows, 32 bytes a vector.
struct alignas(64) Job2 {
  X P[8], go, low, third, none, sc[2][16], g[4][20];
  const ChCache* of;  // the chain of the rows
  cp col, in, ahead;
  const int32_t* let;  // offset of a row's letter scores | what is taken from the row of cells << 16
  char *cells, *mk;
  long ald;
  int r0, x, n, turn;  // x: column of diagonal 0 in row 0, counted from col
};

// The words for the two rows of cells that begin at residue r: u + v, u - v, u + 2 v, u and v, for residues u and v less
// 64.
INL void rows1(const ChCache& A, const int32_t* let, int r, X* g) {
  alignas(16) int32_t edge[NG][4];
  cp z = A.z + 4 * r;
  long ld = A.ld;
  if (__builtin_expect(r < A.lo || r + 4 > A.hi, 0)) {
    for (int k = 0; k < NG; k++) inside(A, A.z + k * ld, r, 4, 0x40404040, edge[k]);
    z = (cp)edge, ld = 16;
  }
  v3::each<4>([&](auto m) S128_M {
    const X a = lu(z), b = lu(z + ld), two[2] = {_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b)};
    z += 2 * ld;
    v3::each<2>([&](auto k) S128_M {
      X u = sub16(_mm_unpacklo_epi8(two[k], zero()), m ? w16(64) : _mm_setr_epi16(32, 64, 64, 64, 64, 64, 64, 64)),
        v = sub16(_mm_unpackhi_epi8(two[k], zero()), m ? w16(64) : _mm_setr_epi16(96, 64, 64, 64, 64, 64, 64, 64));
      asm("" : "+x"(u), "+x"(v));
      const X s = add16(u, v);
      X* o = g + 20 * k + m;
      o[0] = m ? s : _mm_insert_epi16(s, s128_get<uint16_t>((cp)(let + r + 2 * k) + 2), 0);
      o[4] = sub16(u, v);
      o[8] = add16(s, v);
      o[12] = u;
      o[16] = v;
    });
  });
}

// The two kernels are in assembly: they need nearly all vector registers, and the code of a row must stay short.
#define B1_ALL                                                                                                       \
  "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", \
      "xmm14", "xmm15", "cc", "memory"
#define B1_2(op, a, b) #op " %%xmm" #a ",%%xmm" #b "\n\t"
#define B1_M(op, at, b) #op " " at ",%%xmm" #b "\n\t"
#define B1_ST(op, a, at) #op " %%xmm" #a "," at "\n\t"

// The scores of a row of cells. col: its 64 columns; g: its words; u, v: the letter scores of its residues; the scores
// of the cells that begin at columns 2 k and 2 k + 1 of every eight go to to[k].
INL void scores1(const Job2& J, cp col, const X* g, cp u, cp v, char* const* to) {
// One product over all planes into four registers: the first two for the tiles at column 0 of every eight.
#define B1_NEW(at, s) B1_M(movdqu, #at "(%[c])", s) B1_2(pmaddwd, 1, s)
#define B1_ADD(at, s) B1_NEW(at, 0) B1_2(paddd, 0, s)
#define B1_STEP(how, i, at, a, b, c, d) \
  "pshufd $" #i ",%%xmm2,%%xmm1\n\t" how(at, a) how(at + 16, b) how(at + 64, c) how(at + 80, d)
#define B1_LOOP(a, b, c, d)                                                                             \
  "1:\n\tmovdqa (%[g]),%%xmm2\n\t" B1_STEP(B1_ADD, 0, -128, a, b, c, d) "2:\n\t"                        \
  B1_STEP(B1_ADD, 0x55, 0, a, b, c, d) B1_STEP(B1_ADD, 0xaa, 128, a, b, c, d)                           \
  B1_STEP(B1_ADD, 0xff, 256, a, b, c, d) "add $512,%[c]\n\tadd $16,%[g]\n\ttest $48,%[g]\n\tjnz 1b\n\t"
#define B1_FRESH(a, b, c, d) \
  "movdqa (%[g]),%%xmm2\n\t" B1_STEP(B1_NEW, 0, -128, a, b, c, d) "jmp 2f\n\t" B1_LOOP(a, b, c, d)
// From six times the sums in a and b to the scores of the cells at column k.
#define B1_DONE(a, b, k, next, to)                                                                              \
  "psrad $8,%%xmm" #a "\n\tpsrad $8,%%xmm" #b "\n\t" B1_2(packssdw, b, a) B1_M(pmulhuw, "160(%[J])", a)         \
  B1_M(movdqu, #k "*32(%[u])", b) B1_2(paddw, b, a) B1_M(movdqu, #next "(%[v])", b) B1_2(paddw, b, a)           \
  B1_ST(movdqu, a, #k "*32(%[" #to "])")
#define B1_CROSS(t, s) B1_2(movdqa, t, 0) B1_2(psubd, s, t) B1_2(paddd, 0, s)
#define B1_MORE(by, e, s, x) B1_2(movdqa, e, x) "pslld $" #by ",%%xmm" #x "\n\t" B1_2(paddd, s, x)
#define B1_LAST(e, s, t) B1_2(paddd, e, s) "pslld $3,%%xmm" #e "\n\t" B1_2(paddd, e, t)
  static_assert(offsetof(Job2, third) == 160 && offsetof(Job2, g) % 64 == 0);
  col += 128;
  asm volatile(
      B1_FRESH(4, 5, 6, 7) B1_FRESH(8, 9, 10, 11) B1_CROSS(4, 8) B1_CROSS(5, 9) B1_CROSS(6, 10) B1_CROSS(7, 11)
      B1_FRESH(12, 13, 14, 15)
      B1_MORE(1, 12, 4, 0) B1_MORE(1, 13, 5, 1) B1_DONE(0, 1, 1, 64, t0)
      B1_MORE(1, 14, 6, 2) B1_MORE(1, 15, 7, 3) B1_DONE(2, 3, 5, 192, t2)
      B1_MORE(2, 12, 8, 0) B1_MORE(2, 13, 9, 1) B1_DONE(0, 1, 2, 96, t1)
      B1_MORE(2, 14, 10, 2) B1_MORE(2, 15, 11, 3) B1_DONE(2, 3, 6, 224, t3)
      B1_LAST(12, 8, 4) B1_LAST(13, 9, 5) B1_LAST(14, 10, 6) B1_LAST(15, 11, 7)
      B1_LOOP(8, 9, 10, 11) B1_DONE(8, 9, 0, 32, t0) B1_DONE(10, 11, 4, 160, t2)
      B1_LOOP(4, 5, 6, 7) B1_DONE(4, 5, 3, 128, t1) B1_DONE(6, 7, 7, 2, t3)
      : [c] "+r"(col), [g] "+r"(g)
      : [J] "r"(&J), [u] "r"(u), [v] "r"(v), [t0] "r"(to[0]), [t1] "r"(to[1]), [t2] "r"(to[2]), [t3] "r"(to[3])
      : B1_ALL);
#undef B1_NEW
#undef B1_ADD
#undef B1_STEP
#undef B1_LOOP
#undef B1_FRESH
#undef B1_DONE
#undef B1_CROSS
#undef B1_MORE
#undef B1_LAST
}

// One row of cells at c, as row2() of band2.h; vector j lies at byte 64 (j % 2) + 16 (j / 2). Lane LASTL keeps its own
// gap: the cells that it reads in the row before are set to its value.
INL void cells1(Job2& J, const X* sc, char* c, char* mk, cp in) {
// Vector j: whether the run goes on into eq, M into m, the new P to memory.
#define B1_RUN(j, at, eq, m)                                                                                   \
  B1_M(movdqa, #j "*32(%[sc])", m) B1_M(movdqa, #at "-128(%[c])", 0) B1_M(pmaxsw, #j "*16(%[J])", 0)           \
  B1_M(movdqa, #j "*16(%[J])", eq) B1_2(pcmpeqw, 0, eq) B1_2(paddw, m, 0) B1_2(paddw, 15, 0)                   \
  B1_M(paddw, #j "*16(%[J])", m) B1_ST(movdqa, 0, #j "*16(%[J])")
#define B1_UP(at, m) B1_M(pmaxsw, #at "-112(%[c])", m)
#define B1_WRAP(at, m) B1_M(movdqu, #at "-126(%[c])", 0) B1_2(pmaxsw, 0, m)
#define B1_IN(k, w, u) B1_2(pmaxsw, w, u) B1_M(pmaxsw, #k "*16(%[in])", u)
#define B1_MASK(a, b, at) B1_2(packsswb, b, a) "pmovmskb %%xmm" #a ",%%eax\n\tmov %%ax," at "(%[mk])\n\t"
#define B1_PAIR(u, at, w, to) \
  B1_2(pmaxsw, 0, u) B1_ST(movdqa, u, #at "(%[c])") B1_2(pmaxsw, u, w) B1_ST(movdqa, w, #to "(%[c])")
  static_assert(offsetof(Job2, go) == 128 && offsetof(Job2, low) == 144 && MB == 52736);
  // xmm5 to 8: the even vectors, xmm9 to 12: the odd ones, each with all that lies before it in its word.
  asm volatile(
      B1_M(movdqa, "128(%[J])", 15)
      B1_RUN(0, 0, 1, 5) B1_UP(0, 5) B1_RUN(1, 64, 2, 9) B1_UP(64, 9) B1_IN(0, 5, 9)
      B1_RUN(2, 16, 3, 6) B1_UP(16, 6) B1_RUN(3, 80, 4, 10) B1_UP(80, 10) B1_IN(1, 6, 10) B1_2(pmaxsw, 9, 10)
      B1_MASK(1, 3, "") B1_MASK(2, 4, "52736")
      B1_RUN(4, 32, 1, 7) B1_UP(32, 7) B1_RUN(5, 96, 2, 11) B1_UP(96, 11) B1_IN(2, 7, 11) B1_2(pmaxsw, 10, 11)
      B1_RUN(6, 48, 3, 8) B1_WRAP(0, 8) B1_RUN(7, 112, 4, 12) B1_WRAP(64, 12) B1_IN(3, 8, 12) B1_2(pmaxsw, 11, 12)
      B1_MASK(1, 3, "2") B1_MASK(2, 4, "52738")
      // Running maximum over the eight words, then that of the lower words alone.
      "pshuflw $0x90,%%xmm12,%%xmm0\n\tpshufhw $0x90,%%xmm0,%%xmm0\n\t" B1_2(pmaxsw, 0, 12)
      "pshufd $0xa0,%%xmm12,%%xmm0\n\t" B1_2(pmaxsw, 0, 12)
      "pshuflw $0xff,%%xmm12,%%xmm0\n\t" B1_2(movdqa, 12, 1) B1_2(punpcklqdq, 0, 1) B1_2(pmaxsw, 1, 12)
      B1_ST(movdqa, 12, "112(%[c])") B1_2(movdqa, 12, 0) "pslldq $2,%%xmm0\n\t" B1_M(por, "144(%[J])", 0)
      B1_2(pmaxsw, 0, 5) B1_ST(movdqa, 5, "(%[c])")
      B1_PAIR(9, 64, 6, 16) B1_PAIR(10, 80, 7, 32) B1_PAIR(11, 96, 8, 48)
      "pextrw $7,%%xmm9,%%eax\n\tmov %%ax,30(%[c])\n\tmov %%ax,94(%[c])"
      :
      : [J] "r"(&J), [sc] "r"(sc), [c] "r"(c), [mk] "r"(mk), [in] "r"(in)
      : "rax", B1_ALL);
#undef B1_RUN
#undef B1_UP
#undef B1_WRAP
#undef B1_IN
#undef B1_MASK
#undef B1_PAIR
}
#undef B1_ALL
#undef B1_2
#undef B1_M
#undef B1_ST

// Fills the cells and masks of the strip that J describes. The cells of a row are made two turns after its scores were
// begun, when these have long been stored.
static __attribute__((noinline)) void run2(Job2& J) {
  const ChCache& A = *J.of;
  char *c = J.cells, *mk = J.mk;
  cp in = J.in, ahead = J.ahead;
  const int32_t* let = J.let + J.r0;
  const long n = J.n, ald = J.ald;
  rows1(A, J.let, J.r0, J.g[0]);
  for (long y = 0, x = J.x; y < n + 2; y++, x += 2, let += 2) {
    X* const sc = J.sc[y & 1];
    if (y > 1) cells1(J, sc, c, mk, in), c += ROW, mk += 4, in += 64;
    if (y >= n) continue;
    // The row reads 64 columns from a multiple of eight on; its diagonal 0 lies `skew` columns further.
    const long skew = x & 7;
    cp block = J.col + (x >> 6) * ALL2, at = block + OL + (x >> 2 & 14);
    char *const to = (char*)sc - 32 * skew, *const wrap = to + 254,
                *const low[4] = {skew ? wrap : to, skew > 2 ? wrap : to, skew > 4 ? wrap : to, to};
    scores1(J, block + (x >> 1 & 28), J.g[y & 3], at + (uint16_t)let[0], at + (uint16_t)let[1], low);
    if (!(y & 1) && y + 2 < n) rows1(A, J.let, J.r0 + 2 * y + 4, J.g[y + 2 & 3]);
    // A cache line of the next pair's planes with every row.
    line_ahead(ahead);
    ahead += ++J.turn & 7 ? ald : 64 - 7 * ald;
  }
  J.ahead = ahead;
}

// Traceback as in band2.h, on the layouts of this file; the tilts hold LOW.
static __attribute__((noinline)) int back2(const Strip* S, const Strip* s, int best, long a, bool down, Blk* blk, int nb,
                                           int& sw, Blk**& at) {
  const int ge = g_ge;
  auto row_of = [](const Strip* s, long y) { return (const int16_t*)s->row(y); };
  // The first row in which the best value stands, and which of the two diagonals of the lane holds it.
  long y = 0;
  int v = best + s->tilt + ge * (2 * a + 1);
  for (const int16_t* p = row_of(s, 0) + LN + spot(a); *p != v; p += RW) y++, v += 4 * ge;
  long h = row_of(s, y)[spot(a)] != v;
  sw = best + g_go + ge * !h;
  for (;;) {
    const long y1 = y;
    const X bit = d32(1u << spot(a));
    for (cp c = s->mk + MB * h + 4 * y - 64;; c -= 64, y -= 16) {
      auto t = [&](int k) S128_M { return _mm_cmpeq_epi32(lu(c + 16 * k) & bit, zero()); };
      if (const uint32_t m = _mm_movemask_epi8(_mm_packs_epi16(_mm_packs_epi32(t(0), t(1)), _mm_packs_epi32(t(2), t(3))));
          __builtin_expect(m != 0, 1)) {
        y -= __builtin_clz(m) - 15;
        break;
      }
    }
    if (y < 0 || !nb) return -1;  // should not happen
    const long r = s->r0 + 2 * y, c = r + s->d0 + 2 * a + h, n = 2 * (y1 - y + 1);
    *at = blk + nb - 1;
    at += (blk[nb].a > r + n) & (blk[nb].b > c + n);
    blk[--nb] = Blk{(uint16_t)r, (uint16_t)c, (uint16_t)n};
    const int16_t* row = row_of(s, --y);
    const int g = row[spot(a) + LN * h];
    if (const int z = g - s->tilt - ge * (4 * y + 2 * a + h); z <= 0) {
      sw -= z;
      return nb;
    }
    for (;;) {
      if (__builtin_expect(a < LASTL - 3, 1)) {
        auto on = [&](int k) S128_M { return row[spot(a + k) + LN * h - k * RW] >= g; };
        const long b = on(1) + on(2) + on(3) + on(4);
        a += b;
        y -= b;
        row -= b * RW;
        if (__builtin_expect(b == 4, 0)) continue;
      } else if (const long v = a < LASTL, k = h | !v; row[spot(a + v) + LN * k - RW] == g) {
        y--;
        row -= RW;
        a += v;
        h = k;
        continue;
      }
      if (s != S) {
        const Strip* e = s - 1;
        const long z = y + ((s->r0 - e->r0) >> 1) - s->lag,
                   in = (2 * a + h > (down ? STRIP : 0)) & (z >= 0) & (z < e->n);
        if (in & (row_of(e, z & -in)[LN + spot(s->from - LN)] == g)) {
          a = s->from - LN;
          h = 1;
          s = e;
          row = row_of(s, y = z);
          continue;
        }
      }
      // The lowest lane that holds g: byte l has bit k set for lane 4 l + k.
      X m = _mm_setr_epi16(0, 0, 0, 0, 0, 0, 0, 128);
      for (int k = 0; k < 4; k++) m |= _mm_cmpeq_epi16(ld(row + LN + 8 * k), w16(g)) & w16(1 << k);
      const int first = __builtin_ctzll(_mm_cvtsi128_si64(_mm_packus_epi16(m, m)));
      a = std::min<long>(a, (first >> 3) * 4 + (first & 7));
      h = row[spot(a)] != g;
      break;
    }
  }
}

static int mend2(const ChCache& A, const ChCache& B, Blk** at, Blk** end);

// The second half of align(), as in band2.h.
static int align2(const ChCache& A, const ChCache& B, Strip* S, int m, int c0, int c1, int i0, int i1, int by,
                  bool down, int f0, int lift, int left, size_t room, const ChCache& N, int from, AlnHit& out) {
  struct Own {
    Job2 J;
    Cols2 col[2];
  };

  Own* own = (Own*)OWN[1];
  static thread_local Buf bc_, bi, bb, bm, bl;
  const int ge = g_ge;
  if (!own) {
    OWN[1] = own = (Own*)page_of(sizeof(Own));
    for (Cols2& c : own->col) {
      c.of = nullptr;
      c.pads = 0;
      for (char* z : c.z)
        for (int k = 0; k < 16; k++) st(z + ALL2 - 256 + 16 * k, w16(padded(k / 2)));
    }
    own->J.go = w16(g_go);
    own->J.low = _mm_cvtsi32_si128(0x8000);
    own->J.third = w16(21846);
  }
  if (f0 + S->n + 12 > g_made<true>) floors1(f0 + S->n + 12);
  Job2& J = own->J;
  Cols2& C = own->col[B.top < 0];
  if (C.of != &B || c0 < C.c0 || c1 > C.c0 + CAP2)
    C.of = B.top < 0 ? nullptr : &B, C.c0 = (B.hi - B.lo + 256 <= CAP2 ? B.lo - 64 : c0) & -UNIT2, C.have = 0;
  auto units = [&](int x, int y) {
    return _bzhi_u32(~0u << std::clamp((x - C.c0) >> 6, 0, 16), std::clamp((y - C.c0 + 63) >> 6, 0, 16));
  };
  uint32_t need = 0;
  // The last tile of a unit reads the first column of the next.
  const uint32_t real = units(B.lo - 1, B.hi);
  for (int b = 0; b < m; b++) need |= units(S[b].r0 + S[b].d0, S[b].r0 + S[b].d0 + 2 * S[b].n + STRIP + 1);
  if (const uint32_t todo = need & ~C.have & (real | ~C.pads))
    planes2(B, C.c0, todo, *C.z), C.pads = (C.pads | todo) & ~(todo & real);
  C.have |= need;
  int32_t* const let = bl.get<int32_t>(i1 - i0 + 40) + 8 - i0;
  for (int i = i0; i < i1 + 8; i += 4) {
    const X x = lu(A.side + i);
    su(let + i, _mm_slli_epi32(x & d32(PADX), 8) | _mm_srli_epi32(x, 8) & d32(127 << 16));
  }
  for (int k = 0; k < 8; k += 4)
    su(let + std::max<int>(A.lo, i0) - 8 + k, d32(NAA * 256)), su(let + std::min<int>(A.hi, i1) + k, d32(NAA * 256));
  char* cells = bc_.get<char>(room);
  char* mk = bm.get<char>(2 * MB) + 256;
  int best = 0, bs = 0, a0 = 0;
  J.ahead = N.z + (4 * from & ~63);
  J.ald = N.ld;
  J.turn = 0;
  J.of = &A;
  J.col = *C.z;
  J.let = let;
  // ramp: how the floors rise from word to word; rise: from row to row.
  const X ramp = _mm_mullo_epi16(_mm_setr_epi16(0, 8, 16, 24, 32, 40, 48, 56), w16(ge)), rise = w16(4 * ge);
  for (int b = 0; b < m; b++) {
    Strip& s = S[b];
    s.tilt += lift + LOW;
    J.cells = s.cells = cells + 4 * ROW;
    cells += (size_t)(s.n + 4) * ROW;
    J.mk = s.mk = mk + 16;
    mk += 4 * s.n + 16;
    J.n = s.n;
    J.r0 = s.r0;
    J.x = s.r0 + s.d0 - C.c0;
    J.in = (cp)FL2[f0 + 8];
    X z[4];  // the floors of the odd diagonals in row 0
    for (int k = 0; k < 4; k++) z[k] = add16(ramp, w16(s.tilt + ge * (2 * k + 1)));
    if (b) {
      const Strip& p = S[b - 1];
      s.from = LN + (down ? std::max(LASTL - by / 2, 0) : std::min<int>(by / 2, LASTL));
      const int r0 = ((p.r0 - s.r0) >> 1) + (s.lag = down ? std::max(0, by / 2 - LASTL) : 0),
                at = LN + spot(s.from - LN);
      const X fed = down ? _mm_setr_epi16(0, 0, 0, 0, 0, 0, 0, -1) : w16(-1);
      char* in = bi.get<char>(64 * s.n);
      J.in = in;
      X u = zero();
      for (int y = 0; y < s.n; y++, in += 64, u = add16(u, rise)) {
        const bool on = y >= r0 && y < r0 + p.n;
        const X v = fed & w16((p.row(on ? y - r0 : 0)[at] ^ LOW) & -on) ^ w16(LOW);
        for (int k = 0; k < 4; k++) st(in + 16 * k, max16(add16(z[k], u), v));
      }
    }
    // Before the first row: a row of floors and three of zeros, low values for blocks that run on, and a zero mask.
    int16_t* c = (int16_t*)(s.cells - ROW);
    for (int k = 0; k < 4; k++) st(c + 8 * k, sub16(z[k], w16(6 * ge))), st(c + LN + 8 * k, sub16(z[k], rise));
    c[0] = s.tilt - 7 * ge;
    c[spot(LASTL + 1)] = c[LN + spot(LASTL + 1)] = c[LN + spot(LASTL)];
    for (int k = 1; k <= 24; k++) st(c - 8 * k, w16(LOW));
    for (X& p : J.P) p = w16(LOW + BASE / 2 + g_go);
    memset(s.mk - 4, 0, 4);
    memset(s.mk + MB - 4, 0, 4);
    run2(J);
    // The best of each lane above its floor: v rises with the floors.
    X v[4];
    for (int k = 0; k < 4; k++) v[k] = sub16(z[k], rise);
    for (cp c = s.cells + 64, e = c + s.n * ROW; c != e; c += 2 * ROW)
      for (int k = 0; k < 4; k++)
        v[k] = max16(_mm_adds_epi16(max16(_mm_adds_epi16(v[k], rise), ld(c + 16 * k)), rise), ld(c + ROW + 16 * k));
    for (int k = 0; k < 4; k++) {
      v[k] = sub16(v[k], add16(z[k], w16(4 * ge * (s.n - 1) + LOW)));
      if (k) v[k] = _mm_insert_epi16(v[k], LOW, 7);  // lanes 29 to 31 are left out
    }
    X t = max16(max16(v[0], v[1]), max16(v[2], v[3]));
    t = max16(t, _mm_shuffle_epi32(t, 0x4e));
    t = max16(t, _mm_shuffle_epi32(t, 0xb1));
    t = max16(t, _mm_shufflelo_epi16(t, 0xb1));
    if (const int top = _mm_extract_epi16(t, 0) ^ 0x8000; top > best) {
      X m = zero();
      for (int k = 0; k < 4; k++) m |= _mm_cmpeq_epi16(v[k], w16(top + LOW)) & w16(1 << k);
      const int first = __builtin_ctzll(_mm_cvtsi128_si64(_mm_packus_epi16(m, m)));
      best = top;
      bs = b;
      a0 = (first >> 3) * 4 + (first & 7);
    }
  }
  if (!best) return 0;
  if (best > left) return -1;
  int sw, nb = (i1 - (i0 & ~15) + 32) / 3;
  Blk **const at = bb.get<Blk*>(2 * nb + 1), **to = at, *blk = (Blk*)(at + nb);
  const int end = nb;
  blk[nb] = Blk{};
  if ((nb = back2(S, S + bs, best, a0, down, blk, end, sw, to)) < 0) return -1;
  blk += nb;
  nb = end - nb;
  const Blk& e = blk[nb - 1];
  if (blk->a < A.lo || blk->b < B.lo || blk->b >= B.hi || e.a + e.n > A.hi || e.b + e.n > B.hi) return -1;
  sw += mend2(A, B, at, to);
  out = AlnHit{sw * g_unit, blk, nb, 0};
  return 1;
}

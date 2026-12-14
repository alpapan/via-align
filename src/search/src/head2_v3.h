// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// head2_v3.h: computes the rows of head2.h on 256-bit vectors, byte for byte the same as the wide form; included by
// head2.h.
// A byte multiply-add puts the sum of two products into a 16-bit word. Words are summed modulo 2^16 over as many planes
// as the weights prove to stay within a window of 2^16, and are then widened to 32 bits.
// Five taps over two residues take eight products instead of ten (Mou and Duhamel, IEEE Trans Signal Process 39:1322,
// 1991, transposed: a shared part, then taps on the differences of neighbours).
// The first byte of plane 0 always holds the middle value (enc.cpp), so the one number of the last plane is stored
// there.

namespace v3 {
typedef __m256i J;
// Residues worked on in one batch.
#define H3_MOST (SS_AVX2 ? 144 : 192)
enum {
  R = 6,  // residues a step, as many as the registers hold
  MOST = H3_MOST,  // residues a batch: their planes stay in the first-level cache
  PL = 4 * (MOST + 16),  // bytes of a plane: 4 a residue, 16 residues of padding
  HB = 16 * MOST + 64,  // bytes of sixteen hidden columns of a batch
  LISTED = 16 * MOST + 8,  // entries of Work::list (head2_fast.h)
  NB = 5,  // blocks of sixteen columns
  WIN = 65535,  // width of the window of a 16-bit sum
  TOP = 127,  // largest input byte (seven bits)
  HTOP = 255  // largest hidden byte (eight bits)
};

#ifndef S128_SSE2
// A run of inputs whose 16-bit sums stay within one window and are widened together. The assembly reads the fields at
// fixed byte offsets (see the static_assert below).
struct alignas(32) Group {
  int16_t k[2][32];  // [0]: start of the two vectors of sums; [1]: added for odd residues
  int n, both;  // n: entries of at; both: the second vector is widened here too
  uint16_t at[16];  // byte offsets of the input words of the group
};

// Weights and tables of sixteen columns, in the order in which taps() and shown() read them.
struct alignas(32) Block {
  int8_t w[ZG * 14 + 32][32];  // weights, a vector a row, in reading order
  int32_t c[2][2][8];  // [0]: start of the 32-bit sums; [1]: right shifts; two vectors each
  int16_t e[5][OUTSIDE + 1][16];  // what the letter under each of the five taps adds to the columns
  Group g[ZG + 16];  // first ng groups over planes, then nh over hidden columns
  int ng, nh;
};

// Weights and tables of the last eight columns of a row, see eight().
struct alignas(32) Last {
  int8_t w[ZG][32];
  int32_t e[OUTSIDE + 1][8], by[8];  // e: start of the sums by letter; by: right shifts
  Group g[ZG];
  int ng;
};

// Scratch of one batch of residues. Eight entries of padding lie before the first residue in the planes and in e.
struct alignas(64) Work {
  // x: planes, 4 bytes a residue; hid: hidden columns, 16 a residue
  uint8_t x[(2 << SS_AVX2) * ZG][PL], hid[NB - 1][HB];
  uint16_t e[MOST + 32];  // 32 x letter: byte offset into the letter tables
  J s[3 * R];  // 32-bit sums, two vectors a residue
#if SS_AVX2
  J sum[2][MOST + 1];
  uint32_t sq[2][MOST + 32];
  uint16_t list[LISTED];  // these three are used by head2_fast.h
#endif
};

static Block* B;  // the NB blocks, filled by init()
static Last* Z;  // the last eight columns, filled by init()
static_assert(offsetof(Group, n) == 128 && offsetof(Group, both) == 132 && offsetof(Group, at) == 136,
              "as the assembly reads it");
#endif
#define H3 static inline __attribute__((always_inline))

H3 J ld(const void* p) { return _mm256_load_si256((const J*)p); }

H3 J ldu(const void* p) { return _mm256_loadu_si256((const J*)p); }

H3 void st(void* p, J x) { _mm256_store_si256((J*)p, x); }

H3 void stu(void* p, J x) { _mm256_storeu_si256((J*)p, x); }

// The four bytes at p (one residue of one plane) repeated in all lanes.
H3 J all(const uint8_t* p) {
  int32_t x;
  memcpy(&x, p, 4);
  return _mm256_set1_epi32(x);
}

// Adds to each 16-bit word of s the two products of unsigned bytes of x with signed bytes of w; the sum wraps modulo
// 2^16.
H3 void mac(J& s, J x, J w) { s = _mm256_add_epi16(s, _mm256_maddubs_epi16(x, w)); }

// Factors for a multiply-add of words: the first sixteen add both words of a pair, the last sixteen keep the low word
// alone.
alignas(32) static const int16_t ONES[32] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                             1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0};

// Adds each pair of neighbouring 16-bit words of x to the 32-bit sums s.
H3 void wide(J& s, J x) { s = _mm256_add_epi32(_mm256_madd_epi16(x, ld(ONES)), s); }

#ifdef S128_SSE2
#include "head2_sse2.h"
#else
#ifdef S128_MAC
#include "head2_neon.h"
#endif
#define H3_SIX(X) X(0) X(1) X(2) X(3) X(4) X(5)

// Building blocks of the loops in assembly; the compiler would spill the twelve sums. ymm0 to 5 and ymm6 to 11 hold
// the two vectors of sums of the six residues, ymm12 and 13 the weights.
#define H3_Y(n) "%%ymm" #n
#define H3_MAC(t, w, s, a) \
  "vpmaddubsw " H3_Y(w) "," H3_Y(t) "," H3_Y(s) "\n vpaddw " H3_Y(s) "," H3_Y(a) "," H3_Y(a) "\n"
#define H3_ALL(o, t) "vpbroadcastd " o "(%[x],%[j])," H3_Y(t) "\n"
#define H3_GET(o, b, t) "vmovdqa " #o "(%[" #b "])," H3_Y(t) "\n"
#define H3_BOTH(o, a, b)                                                                                        \
  H3_ALL(o, 14)                                                                                                 \
  "vpmaddubsw %%ymm12,%%ymm14,%%ymm15\n vpmaddubsw %%ymm13,%%ymm14,%%ymm14\n vpaddw %%ymm15," H3_Y(a) "," H3_Y( \
      a) "\n vpaddw %%ymm14," H3_Y(b) "," H3_Y(b) "\n"
#define H3_ODD(p, q, r) H3_BOTH(p, 1, 7) H3_BOTH(q, 3, 9) H3_BOTH(r, 5, 11)
#define H3_OUT(o, a)                                     \
  "vpmaddwd %[one]," H3_Y(a) "," H3_Y(a) "\n vpaddd " #o \
                                         "(%[s])," H3_Y(a) "," H3_Y(a) "\n vmovdqa " H3_Y(a) "," #o "(%[s])\n"
#define H3_OUTA H3_OUT(0, 0) H3_OUT(64, 1) H3_OUT(128, 2) H3_OUT(192, 3) H3_OUT(256, 4) H3_OUT(320, 5)
#define H3_OUTB H3_OUT(32, 6) H3_OUT(96, 7) H3_OUT(160, 8) H3_OUT(224, 9) H3_OUT(288, 10) H3_OUT(352, 11)
#define H3_COPY(a, b) "vmovdqa " H3_Y(a) "," H3_Y(b) "\n"
#define H3_PLUS(o, a, b) "vpaddw " #o "(%[z])," H3_Y(a) "," H3_Y(b) "\n"
#define H3_NEXT(i, e, to) "add $2,%[" #i "]\n cmp %[" #e "],%[" #i "]\n jne " to "\n"
#define H3_USED                                                                                                       \
  "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", \
      "xmm14", "xmm15", "memory", "cc"

// Sums of sixteen columns for six residues over the letters and the planes, left in s as 32-bit numbers (s[2r], s[2r+1]
// for residue r). x: plane 0 at the first residue; e: the letter entry of that residue. Returns the weights that follow
// those read.
H3 const int8_t* taps(const Block& y, const uint8_t* x, const uint16_t* e, J* s) {
  const int8_t* w = y.w[0];
#if SS_AVX2
// E0: fetch the letter at byte o of e and start sum a with its tap 0; ET: add tap n of the letter last fetched; EN:
// fetch a letter only; ES: split a sum into its even and odd words, add the start values and store both in s.
#define H3_E0(o, a) "movzwl " #o "(%[e]),%k[j]\n vmovdqa %c[t](%[z],%[j])," H3_Y(a) "\n"
#define H3_ET(n, a) "vpaddw %c[t]+" #n "*704(%[z],%[j])," H3_Y(a) "," H3_Y(a) "\n"
#define H3_EN(o) "movzwl " #o "(%[e]),%k[j]\n"
#define H3_ES(a, b, o, p)                                                                                             \
  "vpsrad $16," H3_Y(a) "," H3_Y(b) "\n vpmaddwd %%ymm12," H3_Y(a) "," H3_Y(a) "\n vpaddd %%ymm14," H3_Y(b) "," H3_Y( \
      b) "\n vpaddd %%ymm13," H3_Y(a) "," H3_Y(a) "\n vmovdqa " H3_Y(b) "," #p "(%[s])\n vmovdqa " H3_Y(a) "," #o     \
                                                                                                           "(%[s])\n"
  long j;
  static_assert(sizeof *y.e == 704, "bytes a tap");
  __asm__ volatile(
      "vmovdqa %[low],%%ymm12\n vmovdqa %c[c](%[z]),%%ymm13\n vmovdqa %c[c]+32(%[z]),%%ymm14\n" H3_E0(-4, 0)
          H3_E0(-2, 1) H3_ET(1, 0) H3_E0(0, 2) H3_ET(1, 1) H3_ET(2, 0) H3_E0(2, 3) H3_ET(1, 2) H3_ET(2, 1) H3_ET(3, 0)
              H3_E0(4, 4) H3_ET(1, 3) H3_ET(2, 2) H3_ET(3, 1) H3_ET(4, 0) H3_E0(6, 5) H3_ET(1, 4) H3_ET(2, 3)
                  H3_ET(3, 2) H3_ET(4, 1) H3_ES(0, 6, 0, 32) H3_EN(8) H3_ET(1, 5) H3_ET(2, 4) H3_ET(3, 3) H3_ET(4, 2)
                      H3_ES(1, 7, 64, 96) H3_EN(10) H3_ET(2, 5) H3_ET(3, 4) H3_ET(4, 3) H3_ES(2, 8, 128, 160) H3_EN(12)
                          H3_ET(3, 5) H3_ET(4, 4) H3_ES(3, 9, 192, 224) H3_EN(14) H3_ET(4, 5) H3_ES(4, 10, 256, 288)
                              H3_ES(5, 11, 320, 352)
      : [j] "=&r"(j)
      :
      [z] "r"(&y), [e] "r"(e), [s] "r"(s), [t] "i"(offsetof(Block, e)), [c] "i"(offsetof(Block, c)), [low] "m"(ONES[16])
      : H3_USED);
#else
  // Start of the sums: the letters of residues r - 2 to r + 2 under the five taps, plus c[0]. The even words of the
  // table go to s[2r], the odd ones to s[2r + 1].
  for (int r = 0; r < R; r++) {
    auto of = [&](int t) { return ld((const char*)y.e[t] + e[r + t - 2]); };
    const J t =
        _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(of(0), of(1)), _mm256_add_epi16(of(2), of(3))), of(4));
    s[2 * r] = _mm256_add_epi32(_mm256_madd_epi16(t, ld(ONES + 16)), ld(y.c[0][0]));
    s[2 * r + 1] = _mm256_add_epi32(_mm256_srai_epi32(t, 16), ld(y.c[0][1]));
  }
#endif
  // Each group is summed in 16-bit words and then widened into s.
  for (const Group *z = y.g, *end = z + y.ng; z < end; z++) {
#if SS_AVX2
    const uint16_t *i = z->at, *last = i + z->n;
    __asm__ volatile(
        // In the first loop the registers of the odd residues are still free and serve as scratch.
        H3_GET(0, z, 0) H3_GET(32, z, 6) H3_COPY(0, 2) H3_COPY(6, 8) H3_COPY(0, 4)
            H3_COPY(6, 10) ".p2align 4\n1: movzwl (%[i]),%k[j]\n" H3_GET(0, w, 12) H3_GET(32, w, 13) H3_ALL("-4", 1)
                H3_ALL("4", 3) H3_MAC(1, 12, 14, 0) H3_MAC(1, 13, 15, 6) H3_ALL("12", 5) H3_MAC(3, 12, 14, 2) H3_MAC(
                    3, 13, 15, 8) H3_GET(64, w, 9) H3_GET(96, w, 11) H3_MAC(5, 12, 14, 4) H3_MAC(5, 13, 15, 10)
                    H3_ALL("20", 7) H3_MAC(3, 9, 14, 0) H3_MAC(3, 11, 15, 6) "sub $-128,%[w]\n" H3_MAC(5, 9, 14, 2)
                        H3_MAC(5, 11, 15, 8) H3_MAC(7, 9, 14, 4) H3_MAC(7, 11, 15, 10) H3_NEXT(
                            i, e, "1b") "lea 136(%[z]),%[i]\n" H3_PLUS(64, 0, 1) H3_PLUS(96, 6, 7) H3_PLUS(64, 2, 3)
                            H3_PLUS(96, 8, 9) H3_PLUS(64, 4, 5)
                                H3_PLUS(96, 10, 11) ".p2align 4\n2: movzwl (%[i]),%k[j]\n" H3_GET(0, w, 12) H3_GET(
                                    32, w, 13) H3_BOTH("%c[d]-8", 0, 6) H3_BOTH("%c[d]", 2, 8) H3_BOTH("%c[d]+8", 4, 10)
                                    H3_GET(128, w, 12) H3_GET(160, w, 13) H3_ODD("%c[d]-4", "%c[d]+4", "%c[d]+12")
                                        H3_GET(64, w, 12) H3_GET(96, w, 13) H3_BOTH("%c[d]", 0, 6)
                                            H3_BOTH("%c[d]+8", 2, 8) H3_BOTH("%c[d]+16", 4, 10) H3_GET(192, w, 12)
                                                H3_GET(224, w, 13) H3_ODD("%c[d]+4", "%c[d]+12", "%c[d]+20")
                                                    H3_GET(256, w, 12) H3_GET(288, w, 13) H3_BOTH("8", 0, 6)
                                                        H3_BOTH("12", 1, 7) H3_BOTH("16", 2, 8) H3_BOTH("20", 3, 9)
                                                            H3_BOTH("24", 4, 10) H3_BOTH(
                                                                "28", 5, 11) "add $320,%[w]\n" H3_NEXT(i, e, "2b")
                                                                H3_OUTA H3_OUTB
        : [w] "+r"(w), [i] "+r"(i), [j] "=&r"(j)
        : [z] "r"(z), [e] "r"(last), [x] "r"(x), [s] "r"(s), [d] "i"(ZG * PL), [one] "m"(ONES[0])
        : H3_USED);
#elif defined S128_MAC
    w = group(*z, w, x, s);
#endif
  }
  return w;
}

// The two vectors of sums of one residue, shifted right by c[1] and packed with saturation to sixteen words.
H3 J words(const Block& y, const J* s) {
  return _mm256_packs_epi32(_mm256_srav_epi32(s[0], ld(y.c[1][0])), _mm256_srav_epi32(s[1], ld(y.c[1][1])));
}

// Hidden columns of block b for the first n residues of the batch (rounded up to steps of R), saturated to unsigned
// bytes in k.hid[b]. Two residues share 32 bytes in alternating runs of eight. Each step prefetches a cache line of
// [ask, end).
__attribute__((noinline)) static void hidden(Work& k, int b, int n, const char*& ask, const char* end) {
  for (int i = 0; i < n; i += R) {
    if (ask < end) line_ahead(ask), ask += 64;
    taps(B[b], k.x[0] + 32 + 4 * i, k.e + 8 + i, k.s);
#ifdef S128_MAC
    for (int r = 0; r < R; r += 2)
      st(k.hid[b] + 16 * (i + r),
         // This build stores the bytes with the top bit flipped, for the inner loops of head2_neon.h.
         _mm256_xor_si256(_mm256_packus_epi16(words(B[b], k.s + 2 * r), words(B[b], k.s + 2 * r + 2)),
                          _mm256_set1_epi8(-128)));
#else
    for (int r = 0; r < R; r += 2)
      st(k.hid[b] + 16 * (i + r), _mm256_packus_epi16(words(B[b], k.s + 2 * r), words(B[b], k.s + 2 * r + 2)));
#endif
  }
}

// The last eight columns of the six residues from i on: bytes 16 to 23 of each row of 24 bytes at out.
H3 void eight(const Last& z, const Work& k, int i, int8_t* out) {
  const uint8_t* x = k.x[0] + 32 + 4 * i;
// The 32-bit sums start from the table entry of each residue's letter.
#define H3_E(r) J b##r##_ = ld((const char*)z.e + k.e[8 + i + r]);
  H3_SIX(H3_E)
  const int8_t* w = z.w[0];
#ifdef S128_MAC
  for (const Group *g = z.g, *end = g + z.ng; g < end; g++) {
    s128_four a[R] = {};
    for (int j = 0, m = g->n; j < m; j++, w += 32) {
      const uint8_t* p = x + g->at[j];
      const J u = ld(w);
      H3_EACH (r, R) a[r].add(u, all(p + 4 * r).lo);
    }
#define H3_M(r) b##r##_ = s128_wide(b##r##_, _mm256_add_epi16(a[r].sum(), ld(g->k[0])));
    H3_SIX(H3_M)
  }
#else
  for (const Group *g = z.g, *end = g + z.ng; g < end; g++) {
    J a0 = ld(g->k[0]), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0;
#define H3_L(r) mac(a##r, all(p + 4 * r), u);
    for (int j = 0, m = g->n; j < m; j++, w += 32) {
      const uint8_t* p = x + g->at[j];
      const J u = ld(w);
      H3_SIX(H3_L)
    }
#define H3_M(r) wide(b##r##_, a##r);
    H3_SIX(H3_M)
  }
#endif
  // Shift, saturate to bytes, and reorder so that the eight bytes of a residue lie together.
  const J by = ld(z.by);
  auto two = [&](J a, J b) { return _mm256_packs_epi32(_mm256_srav_epi32(a, by), _mm256_srav_epi32(b, by)); };
  const J mix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7), c = two(b4_, b5_),
          p = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(two(b0_, b1_), two(b2_, b3_)), mix),
          q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(c, c), mix);
  // Stores the columns of residues r (low half of v) and r + 1 (high half).
  auto put = [&](int r, __m128i v) {
    _mm_storel_epi64((__m128i*)(out + 24 * r + 16), v);
    _mm_storeh_pi((__m64*)(out + 24 * r + 40), _mm_castsi128_ps(v));
  };
  put(0, _mm256_castsi256_si128(p));
  put(2, _mm256_extracti128_si256(p, 1));
  put(4, _mm256_castsi256_si128(q));
}

// The finished rows of the first n residues of the batch (rounded up to steps of R), 24 bytes a residue at out: sixteen
// columns from the last block, which sums over planes and hidden columns, then the eight of eight().
__attribute__((noinline)) static void shown(Work& k, int n, int8_t* out) {
  const Block& y = B[NB - 1];
  J* const s = k.s;
  for (int i = 0; i < n; i += R, out += 24 * R) {
    const uint8_t* x = k.x[0] + 32 + 4 * i;
    const int8_t* w = taps(y, x, k.e + 8 + i, s);
    // The groups behind the first ng read the hidden columns. The first vector of sums is widened after every group,
    // the second only where Group::both is set.
    const Group* z = y.g + y.ng;
#if SS_AVX2
    const Group* end = z + y.nh;
    const uint16_t *at, *last;
    long j;
    __asm__ volatile(
        "3:" H3_GET(32, z, 6) H3_COPY(6, 7) H3_COPY(6, 8) H3_COPY(6, 9) H3_COPY(6, 10) H3_COPY(6, 11) "4:" H3_GET(
            0, z, 0) "movl 128(%[z]),%k[j]\n lea 136(%[z]),%[i]\n lea (%[i],%[j],2),%[e]\n" H3_COPY(0, 1) H3_COPY(0, 2)
            H3_COPY(0, 3) H3_COPY(0, 4) H3_COPY(0, 5) ".p2align 4\n1: movzwl (%[i]),%k[j]\n" H3_GET(0, w, 12)
                H3_GET(32, w, 13) H3_BOTH("0", 0, 6) H3_BOTH("8", 1, 7) H3_BOTH("32", 2, 8) H3_BOTH("40", 3, 9)
                    H3_BOTH("64", 4, 10) H3_BOTH("72", 5, 11) "add $64,%[w]\n" H3_NEXT(i, e, "1b") H3_OUTA
        "add %[by],%[z]\n cmpl $0,132-%c[by](%[z])\n je 4b\n" H3_OUTB "cmp %[end],%[z]\n jb 3b\n"
        : [w] "+r"(w), [z] "+r"(z), [i] "=&r"(at), [e] "=&r"(last), [j] "=&r"(j)
        : [end] "r"(end), [x] "r"(k.hid[0] + 16 * i), [s] "r"(s), [by] "i"(sizeof *z), [one] "m"(ONES[0])
        : H3_USED);
#elif defined S128_MAC
    for (int h = 0; h < 2; h++) lists(z, z + y.nh, w, k.hid[0] + 16 * i, s, h);
#endif
    // Shift, saturate to signed bytes and store sixteen columns of two residues at a time.
    for (int r = 0; r < R; r += 2) {
      const J t = _mm256_permute4x64_epi64(_mm256_packs_epi16(words(y, s + 2 * r), words(y, s + 2 * r + 2)), 0xd8);
      _mm_storeu_si128((__m128i*)(out + 24 * r), _mm256_castsi256_si128(t));
      _mm_storeu_si128((__m128i*)(out + 24 * r + 24), _mm256_extracti128_si256(t, 1));
    }
    eight(*Z, k, i, out);
  }
}
#if SS_AVX2
#include "head2_fast.h"
#endif
// Finds the fewest groups of planes that each fit a window. Sets of planes are bit masks; fits(mask) is the test.
template <class F> static inline int parts(F fits, int* set) {
  enum { N = 1 << ZG };

  static uint8_t ok[N], n[N];  // ok: the set fits one window; n: fewest groups that cover it
  static uint16_t by[N];  // by[m]: one group of the best partition of set m
  // Dynamic programme over sets of planes as bit masks. The group tried always holds the lowest plane of m, and only
  // sets without plane 0, or the full set, are solved: so the group that holds plane 0 comes first in set[].
  for (int m = 1; m < N; m++) {
    const int rest = m & (m - 1);
    ok[m] = (!rest || ok[rest]) && fits(m);
    n[m] = 99;
    if (~m & 1 || m == N - 1)
      for (int t = rest, s; s = t | (m ^ rest), ok[s] && n[m ^ s] + 1 < n[m] ? n[m] = n[m ^ s] + 1, by[m] = s : 0, t;
           t = (t - 1) & rest) {}
  }
  int k = 0;
  // Reads the groups off, starting from the full set; the result is 0 if no partition fits.
  for (int m = N - 1; n[N - 1] < 99 && m; m ^= by[m]) set[k++] = by[m];
  return k;
}
#endif

// Builds the tables B (five blocks of sixteen columns) and Z (the last eight columns) from the two layers of the model
// as they lie in its file. Returns false if the model does not have the shape that this file is written for, or if some
// sum of products could leave the range of a 16-bit word.
static inline bool init() {
  const Head& h = M.h;

  enum { H = 64, W = H + 24 };  // H: columns of the first layer; W: all columns, 24 of them output

  if (h.D != 24 || h.H != H || !h.thin || h.planes != ZG + 1) return false;
  for (int k = 0; k < h.D; k++)
    if (h.flip[k] != TOP && h.flip[k] != TOP + 1) return false;
  // w[column][tap][plane][byte]: weights on the planes; u[output column][first-layer column]: weights of the first
  // sixteen output columns on the results of the first layer.
  static int8_t w[W][5][ZG][4], u[16][H];
  static int32_t c[W], e[W][5][OUTSIDE + 1];  // c: bias of a column; e: what the letter at each tap adds
  int by[W];  // right shift of a column
  // Step 1: unpack both layers into these plain arrays, one entry per column.
  for (int k = 0; k < W; k++) {
    const bool out = k >= H;
    const Layer& y = M.y[out];
    // j: column within its layer; G: its groups of sixteen columns
    const int j = k - out * H, n = out ? 32 : 64, G = n / 16;
    c[k] = y.c[j];
    by[k] = y.c[2 * n + j];
    if (y.c[n + j] != 1 << (j & 16)) return false;
    for (int t = 0; t < 5; t++)
      for (int a = 0; a <= OUTSIDE; a++)
        e[k][t][a] =
            ((const int16_t*)(y.e + j / 32 * HALF + 64 * (t * (OUTSIDE + 1) + a)))[2 * (j & 15) + (j >> 4 & 1)];
    for (int i = 0; i < y.n + (j < 16) * y.thin; i++) {
      const int8_t* v = y.w + 64 * (i < y.n ? G * i + j / 16 : G * y.n + i - y.n) + 4 * (j & 15);
      // plane and tap (2 = the residue itself) of this input
      const int g = (y.in[i] + 64) / M.l, t = (y.in[i] - g * M.l) / 4 + 2;
      if ((unsigned)t > 4 || g > ZG || (g == ZG && t != 2)) return false;
      // The single number of the last plane is kept in byte 0 of plane 0 (see rows()), so its weight goes there.
      // Weights on the original byte 0 of plane 0, which is always MID, are folded into the bias.
      if (g == ZG) w[k][2][0][0] += *v;
      else
        for (int b = 0; b < 4; b++)
          if (g | b) w[k][t][g][b] += v[b];
          else c[k] += MID * *v;
    }
    // u is indexed by the number of the first-layer column; the file holds these weights in another order.
    if (out && j < 16)
      for (int i = 0; i < H; i++)
        u[j][(i >> 2 & 3) * 16 + (i >> 4) * 4 + (i & 3)] = y.w[64 * (G * y.n + y.thin + i / 4) + 4 * j + (i & 3)];
    // The letter terms of the five taps are summed in a 16-bit word and must fit it.
    int lo = 0, hi = 0;
    for (auto& t : e[k]) lo += *std::min_element(t, t + OUTSIDE + 1), hi += *std::max_element(t, t + OUTSIDE + 1);
    if (lo < -32768 || hi > 32767) return false;
  }
#ifdef S128_SSE2
  return q::lay(w, u, c, e, by);
#else
  // True if two products of the weights a, b with inputs in 0 .. top, added in one 16-bit word, cannot overflow.
  auto pair = [](int a, int b, int top) {
    return top * (std::max(a, 0) + std::max(b, 0)) <= 32767 && top * (std::min(a, 0) + std::min(b, 0)) >= -32768;
  };
  int col[NB][16];  // col[b][k]: the column that stands at place k of block b
  long key[H];
// Step 2: the columns of the first layer are sorted by the size of their weights and dealt out to four blocks.
#if SS_AVX2
  for (int k = 0; k < H; k++) key[k] = heavy2(w, k) << 8 | k;
#else
  // The larger of the sums of absolute weights on the two byte pairs of a word.
  auto heavy = [&](int k) {
    int s[2] = {};
    for (auto& t : w[k])
      for (auto& g : t)
        for (int b = 0; b < 4; b++) s[b >> 1] += abs(g[b]);
    return std::max(s[0], s[1]);
  };
  for (int k = 0; k < H; k++) key[k] = heavy(k) << 8 | k;
#endif
  std::sort(key, key + H);
  for (int k = 0; k < H; k++) col[k / 16][k % 16] = key[k] & 255;
  // The last block holds the first sixteen output columns, with the two middle groups of four exchanged.
  for (int k = 0; k < 16; k++) col[NB - 1][k] = H + (k & 3) + (k & 4) * 2 + (k & 8) / 2;
  for (int b = 0; b < NB - 1; b++)
    // Columns are exchanged within a block until, for each pair of neighbours and every output column, the two products
    // with first-layer results (0 .. HTOP) fit one word.
    for (int k = 0; k < 16; k += 2) {
      auto fits = [&](int x, int y) {
        for (auto& v : u)
          if (!pair(v[col[b][x]], v[col[b][y]], HTOP)) return false;
        return true;
      };
      for (int j = 0; j < 16 && !fits(k, k + 1); j++) {
        std::swap(col[b][k + 1], col[b][j]);
        if (j >> 1 == k >> 1 || !fits(k, k + 1) || (j < k && !fits(j, j ^ 1))) std::swap(col[b][k + 1], col[b][j]);
      }
      if (!fits(k, k + 1)) return false;
    }
#if SS_AVX2
  if (!fast_init(w, u, c, e, by, col)) F = nullptr;  // F null: rows() takes the general path only
#endif
  // B and Z lie in one zeroed allocation that is never freed.
  B = (Block*)memset(aligned_alloc(64, sizeof(Block) * NB + sizeof(Last) + 127 & ~63), 0,
                     sizeof(Block) * NB + sizeof(Last));
  Z = (Last*)(B + NB);
  // Least and greatest sum that byte pair `half` of column k can reach over the planes in `set` and all five taps, with
  // inputs in 0 .. TOP.
  auto range = [&](int k, int half, int set, int& lo, int& hi) {
    lo = hi = 0;
    for (int g = 0; g < ZG; g++)
      if (set >> g & 1)
        for (auto& t : w[k])
          for (int b = 2 * half; b < 2 * half + 2; b++) (t[g][b] < 0 ? lo : hi) += TOP * t[g][b];
  };
  // Splits the planes into the fewest groups within which each of the 2n words of the n columns spans at most WIN;
  // returns the number of groups, 0 if there is no such split.
  auto windows = [&](const int* col, int n, int* set) {
    int size[ZG][32] = {};
    for (int l = 0, lo, hi; l < 2 * n; l++)
      for (int g = 0; g < ZG; g++) range(col[l / 2], l & 1, 1 << g, lo, hi), size[g][l] = hi - lo;
    return parts(
        [&](int m) {
          int s[32] = {}, most = 0;
          for (; m; m &= m - 1)
            for (int l = 0; l < 32; l++) s[l] += size[__builtin_ctz(m)][l];
          for (int x : s) most = std::max(most, x);
          return most <= WIN;
        },
        set);
  };
  int set[ZG], lo, hi;
  // Step 3: the tables of each block, weights in the order in which the kernels read them.
  for (int b = 0; b < NB; b++) {
    Block& y = B[b];
    int8_t(*o)[32] = y.w;
    if (!(y.ng = windows(col[b], 16, set))) return false;
    for (int q = 0; q < y.ng; q++) {
      Group& z = y.g[q];
      for (int g = 0; g < ZG; g++)
        if (set[q] >> g & 1) z.at[z.n++] = g * PL;  // byte offset of the plane in Work::x
      // Forms f of the five taps t0 .. t4 for two residues at once. Part 0: the shared sums t0+t1, t2+t3. Part 1: t0,
      // t2 (even residue) and -t1, -t3 (odd residue) on the differences of neighbours, then the last tap t4.
      for (int part = 0; part < 2; part++)
        for (int i = 0; i < z.n; i++)
          for (int f = 2 * part; f < 2 + 5 * part; f++, o += 2)
            for (int k = 0; k < 16; k++) {
              int v[4];
              for (int j = 0; j < 4; j++) {
                auto t = [&](int t) { return (int)w[col[b][k]][t][z.at[i] / PL][j]; };
                v[j] = f < 2 ? t(2 * f) + t(2 * f + 1) : f < 4 ? t(2 * f - 4) : f < 6 ? -t(2 * f - 7) : t(4);
                o[k >> 3][4 * (k & 7) + j] = v[j];
                if (v[j] != (int8_t)v[j]) return false;
#ifndef S128_MAC
                // The differences are stored with 128 added; the start of the sums takes that back.
                if (f > 1 && f < 6) z.k[f > 3][2 * k + j / 2] -= 128 * v[j];
#endif
              }
              const int top = f > 1 && f < 6 ? HTOP : TOP;  // differences take eight bits, plane bytes seven
              if (!pair(v[0], v[1], top) || !pair(v[2], v[3], top)) return false;
            }
      // k[1] becomes what the odd residue adds to k[0]. k[0] moves the least possible sum to -32768, so that the window
      // fits a word; the bias gets the same amount back.
      for (int l = 0; l < 32; l++)
        range(col[b][l / 2], l & 1, set[q], lo, hi), z.k[1][l] -= z.k[0][l], z.k[0][l] -= lo + 32768,
            c[col[b][l / 2]] += lo + 32768;
    }
    // The output block also reads the first-layer results, sixteen words of four columns each. They are grouped
    // greedily: the word that fills the window most and still fits is taken first.
    if (b == NB - 1) {
      // size, low: span and least sum of word j in lane l; has, from: the same for the window that is open in lane l.
      int size[16][32], low[16][32], has[32] = {}, from[32] = {};
      uint32_t left = 0xffff;  // bit j: word j is not placed yet
      // first-layer column at byte i of word j
      auto of = [&](int j, int i) { return col[j >> 2][(j & 1) * 8 + (j & 2) * 2 + i]; };
      for (int j = 0; j < 16; j++)
        for (int l = 0; l < 32; l++) {
          const int8_t* v = u[col[b][l / 2] - H];
          const int p = v[of(j, l % 2 * 2)], q = v[of(j, l % 2 * 2 + 1)];
          size[j][l] = HTOP * (abs(p) + abs(q));
          low[j][l] = HTOP * (std::min(p, 0) + std::min(q, 0));
        }
      // Closes the window of vector v (lanes 16v .. 16v+15): its start goes to group z, the offset to the bias.
      auto shut = [&](Group& z, int v) {
        for (int l = 16 * v; l < 16 * v + 16; l++)
          z.k[0][l] = -from[l] - 32768, c[col[b][l / 2]] += from[l] + 32768, has[l] = from[l] = 0;
      };
      // A group ends when no further word fits the first vector. The window of the second vector may run on over
      // several groups; `open` is the group in which it began, which holds its start.
      for (Group *z = y.g + y.ng, *open = z; left; z++, y.nh++) {
        for (;;) {
          int best = -1, most = -1;
          for (int j = 0; j < 16; j++)
            if (left >> j & 1) {
              int top = 0;
              for (int l = 0; l < 32; l++)
                // Lanes of the second vector count only where they would overflow, which rules the word out.
                top = std::max(top, (has[l] + size[j][l]) * (l < 16 || has[l] + size[j][l] > WIN));
              if (top <= WIN && top > most) most = top, best = j;
            }
          if (best < 0) break;
          left ^= 1 << best;
          z->at[z->n++] = (best >> 2) * HB + (best & 1) * 4 + (best & 2) * 8;  // byte offset of the word in Work::hid
          for (int l = 0; l < 32; l++) has[l] += size[best][l], from[l] += low[best][l];
          for (int k = 0; k < 16; k++)
            for (int i = 0; i < 4; i++) o[k >> 3][4 * (k & 7) + i] = u[col[b][k] - H][of(best, i)];
#ifdef S128_MAC
          // In this build the first-layer results are stored 128 lower; k[1] gathers the correction.
          for (int i = 0; i < 64; i++) (i < 32 ? z : open)->k[1][i / 2] += 128 * o[i >> 5][i & 31];
#endif
          o += 2;
        }
        if (!z->n) return false;
        shut(*z, 0);
        z->both = !left;
        // The second vector ends here too once over two thirds of its window are used, or no word is left.
        for (int l = 16; l < 32; l++) z->both |= 3 * has[l] > 2 * WIN;
        if (z->both) shut(*open, 1), open = z + 1;
      }
    }
    // Bias, shift and letter tables in the lane order of the block.
    for (int k = 0; k < 16; k++) {
      y.c[0][k >> 3][k & 7] = c[col[b][k]];
      y.c[1][k >> 3][k & 7] = by[col[b][k]];
      for (int t = 0; t < 5; t++)
        for (int a = 0; a <= OUTSIDE; a++) y.e[t][a][2 * (k & 7) + (k >> 3)] = e[col[b][k]][t][a];
    }
  }
  // Step 4: the last eight output columns. They may read the middle tap only.
  int last[8];
  for (int k = 0; k < 8; k++) {
    last[k] = H + 16 + k;
    for (int t : {0, 1, 3, 4}) {
      for (int x : e[last[k]][t])
        if (x) return false;
      for (auto& g : w[last[k]][t])
        for (int x : g)
          if (x) return false;
    }
  }
  if (!(Z->ng = windows(last, 8, set))) return false;
  for (int q = 0, o = 0; q < Z->ng; q++) {
    Group& z = Z->g[q];
    for (int g = 0; g < ZG; g++)
      if (set[q] >> g & 1) {
        z.at[z.n++] = g * PL;
        for (int k = 0; k < 8; k++) memcpy(Z->w[o] + 4 * k, w[last[k]][2][g], 4);
        o++;
      }
    for (int l = 0; l < 16; l++)
      range(last[l / 2], l & 1, set[q], lo, hi), z.k[0][l] = -lo - 32768, c[last[l / 2]] += lo + 32768;
  }
  for (int k = 0; k < 8; k++) {
    Z->by[k] = by[last[k]];
    // the bias is folded into the letter table
    for (int a = 0; a <= OUTSIDE; a++) Z->e[a][k] = c[last[k]] + e[last[k]][2][a];
  }
  return true;
#endif
}

#ifdef S128_SSE2
using q::rows;
#else
// Computes the rows of a chain of L residues, 24 bytes each, side by side from out on. zp: its planes, a 4-byte word
// per residue, zld bytes apart; the last plane holds the letter in its low five bits. ask, end are handed on to the
// kernels of the first layer. The run fails if byte 0 of some word of plane 0 is not MID.
static inline void rows(const uint8_t* zp, long zld, int L, int8_t* out, const char* ask, const char* end) {
  static thread_local Buf b;
  Work& k = *b.get<Work>(1);
  // The chain is worked through in `turns` stretches of about equal length `each`, a multiple of R.
  const int turns = (L + MOST - 1) / MOST, each = ((L + turns - 1) / std::max(turns, 1) + R - 1) / R * R;
  const J mid = _mm256_set1_epi8(MID), lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), low = _mm256_set1_epi32(31),
          one = _mm256_set1_epi8(1);
  J odd = _mm256_setzero_si256();  // bits in which plane 0 has differed from MID, checked at the end
  for (int from = 0; from < L; from += each) {
    const int n = std::min(each, L - from);
    // Copy the planes of the stretch into k.x with a margin of eight residues on either side, eight residues a step.
    // Places outside the chain get MID in every byte and the letter OUTSIDE.
    for (int i = -8; i < n + 8; i += 8) {
      const J at = _mm256_add_epi32(lane, _mm256_set1_epi32(from + i)),
              // in: all ones where 0 <= at < L
              on = _mm256_andnot_si256(at, _mm256_sub_epi32(at, _mm256_set1_epi32(L))), in = _mm256_srai_epi32(on, 31);
      const uint8_t* z = zp + 4 * (from + i);
      // clamped only where all eight lanes lie before the chain
      const J u = _mm256_blendv_epi8(mid, ldu(std::max(z, zp)), in);
      J s[2] = {}, q[2] = {};  // sums of bytes and of their squares, per half of the planes
      odd = _mm256_or_si256(odd, _mm256_xor_si256(u, mid));
      for (int g = 1; g < ZG; g++) {
        const J v = _mm256_blendv_epi8(mid, ldu(z + g * zld), in);
        st(k.x[g] + 32 + 4 * i, v);
        mac(s[2 * g / ZG], v, one);
        if (SS_AVX2) mac(q[2 * g / ZG], v, v);
      }
      // t: the sum of all bytes of a residue over planes 0 .. ZG - 1.
      const J t = _mm256_madd_epi16(_mm256_add_epi16(_mm256_add_epi16(s[0], s[1]), _mm256_maddubs_epi16(u, one)),
                                    _mm256_set1_epi16(1));
      // a: the single number of the last plane, rebuilt from the upper bits of its word r and from t, scaled by M.back
      // and limited to 0 .. TOP. x: the word of plane 0 with a in place of its byte 0.
      const J r = ldu(z + ZG * zld),
              ca = _mm256_add_epi32(
                  _mm256_slli_epi32(_mm256_or_si256(_mm256_andnot_si256(low, r), _mm256_set1_epi32(16)), 2),
                  _mm256_sub_epi32(_mm256_slli_epi32(t, 8), _mm256_add_epi32(t, _mm256_set1_epi32(ZREST)))),
              a = _mm256_cvtps_epi32(
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(ca), _mm256_set1_ps(M.back), _mm256_set1_ps(MID))),
              x = _mm256_blendv_epi8(mid,
                                     _mm256_or_si256(_mm256_andnot_si256(_mm256_set1_epi32(255), u),
                                                     _mm256_min_epi32(_mm256_max_epi32(a, _mm256_setzero_si256()),
                                                                      _mm256_set1_epi32(TOP))),
                                     in);
      st(k.x[0] + 32 + 4 * i, x);
#if SS_AVX2
      mac(s[0], x, one);
      // k.sq: per half of the planes, sums of the squared distances of the bytes from MID, in 16-bit words.
      mac(q[0], x, x);
      for (int h : {0, 1})
        st(k.sq[h] + 8 + i, _mm256_add_epi16(_mm256_sub_epi16(q[h], _mm256_slli_epi16(s[h], 7)),
                                             _mm256_set1_epi16(short(ZG * MID * MID)))),
            st(k.sq[h] + 16 + i, _mm256_setzero_si256());
#endif
      // k.e: 32 times the letter, a byte offset into the letter tables.
      const J e =
          _mm256_blendv_epi8(_mm256_set1_epi32(32 * OUTSIDE), _mm256_slli_epi32(_mm256_and_si256(r, low), 5), in);
      _mm_store_si128((__m128i*)(k.e + 8 + i),
                      _mm_packs_epi32(_mm256_castsi256_si128(e), _mm256_extracti128_si256(e, 1)));
    }
#if SS_AVX2
    // The faster kernels of head2_fast.h, where they are set up and passes() accepts the stretch.
    if (F && passes(k, n)) {
      uint16_t* p = k.list + LISTED;
      for (int h = 0; h < NB - 1; h++) p = hidden2(k, h, n, p, ask, end);
      shown2(k, n, p, out + 24 * from);
      continue;
    }
#endif
// The second set of planes: byte differences between a residue and the next one. Outside S128_MAC 128 is added (the top
// bit is flipped), so that they are unsigned bytes.
#ifdef S128_MAC
    for (int g = 0; g < ZG; g++)
      for (int i = 0; i < 4 * n + 64; i += 32)
        st(k.x[ZG + g] + i, _mm256_sub_epi8(ld(k.x[g] + i), ldu(k.x[g] + i + 4)));
#else
    for (int g = 0; g < ZG; g++)
      for (int i = 0; i < 4 * n + 64; i += 32)
        st(k.x[ZG + g] + i,
           _mm256_xor_si256(_mm256_sub_epi8(ld(k.x[g] + i), ldu(k.x[g] + i + 4)), _mm256_set1_epi8(-128)));
#endif
    // General path: the four blocks of first-layer columns, then the 24 output columns.
    for (int h = 0; h < NB - 1; h++) hidden(k, h, n, ask, end);
    shown(k, n, out + 24 * from);
  }
  if (!_mm256_testz_si256(odd, _mm256_set1_epi32(255)))
    run_fail("model", "the first column of z is not zero (head2_v3.h)");
}
#endif
}  // namespace v3

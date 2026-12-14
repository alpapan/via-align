// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// head2_fast.h: part of head2_v3.h; computes the same rows with fewer products wherever a test of the planes (passes)
// allows it.
// Two neighbouring residues take seven products in place of ten. Three of the five taps go by F(2, 3) (Winograd,
// Arithmetic Complexity of Computations, SIAM 1980, ch. 5), whose halvings are done by an average of 16-bit words; the
// other two taps go as in head2_v3.h.
// Sums are kept in 16-bit words. A sum stays in range if the norms of the planes and of the weights say so
// (Cauchy-Schwarz inequality).
// Most hidden values are zero: the 4-byte words that are not are listed, and the output layer adds them one by one.

// Assumed limits on the norm of the planes over five and over two residues. They only decide whether a block sums its
// planes in one group or in two (heavy2, fast_init); they do not change the results.
enum { FIVE = 205, TWO = 140 };

// Constants of one block of sixteen columns: F[0 .. NB-2] are the hidden blocks, F[NB-1] is the output layer. The
// assembly reads groups eight bytes behind span.
struct alignas(32) Fast {
  int8_t w[ZG * 14 + 16][32];  // per group, per loop of H4_CORE: start words, then weights
  int16_t e[5][OUTSIDE + 1][16], by[16];  // e: term by tap and residue code; by: 1 << (16 - shift)
  long span;  // minus the bytes of the planes of a group: loop counter start
  int groups;  // 1 or 2 groups of planes, each summed in words by itself
};

// What passes() tests, and the tables of the sparse output layer.
struct alignas(32) Test {
  // most[0]: limits on the sum of squares over two residues, most[1]: over five; then first half of the planes, second
  // half, all; even and odd lanes: the low and the high byte pair of a plane word. list[m]: byte offsets of the dwords
  // whose bit in m is clear, packed at the end of the eight entries. at[i] = 32 * i.
  uint16_t most[2][3][16], list[256][8], at[2 * MOST + 32];
  uint8_t top[2 * ZG][32];  // upper limits on bytes of rows d and m; only those that bind
  int8_t u[2][32][32];  // output weights by half of the columns and hidden dword
  int of[2 * ZG], n;  // of[i]: byte offset of the row of top[i] from k.x[0]; n: count
  Last z;  // the last eight output columns, for eight()
};

static Fast* F;  // NB blocks, made by fast_init()
static Test* T;

// Sum of squared weights of column k over planes g0 .. g1-1 and byte pair h of a plane word, at least 1. kind 0: all
// five taps; kind 1: twice the square of t2 + t4 + t3 or t2 + t4 - t3, whichever total is larger.
template <class W> static inline long square(W w, int k, int h, int g0, int g1, int kind) {
  long s[2] = {};
  for (int g = g0; g < g1; g++)
    for (int b = 2 * h; b < 2 * h + 2; b++) {
      auto t = [&](int t) { return (long)w[k][t][g][b]; };
      if (kind)
        for (int o : {0, 1}) {
          const long x = t(2) + t(4) + (o ? t(3) : -t(3));
          s[o] += 2 * x * x;
        }
      else
        for (int o = 0; o < 5; o++) *s += t(o) * t(o);
    }
  return std::max({s[0], s[1], 1l});
}

// Cauchy-Schwarz bound on the squared word sum of column k over all planes, for planes whose norms reach FIVE and TWO.
template <class W> static inline long heavy2(W w, int k) {
  long s = 0;
  for (int h : {0, 1})
    s = std::max({s, FIVE * FIVE * square(w, k, h, 0, ZG, 0), TWO * TWO * square(w, k, h, 0, ZG, 1)});
  return s;
}

// Builds F and T. w[column][tap][plane][byte]: first-layer weights; u: weights from hidden to output columns; c:
// biases; e[column][tap][code]: table terms; by: right shifts; col[b]: the sixteen columns of block b. Returns false if
// a combined weight does not fit a signed byte or a range cannot be guaranteed: the fast form is then not usable. The
// memory is never freed.
template <class W, class U, class E>
static inline bool fast_init(W w, U u, const int32_t* c, E e, const int* by, const int (*col)[16]) {
  enum { H = 64, EDGE = 32767 };  // H: hidden columns; EDGE: largest signed 16-bit value

  static_assert(ZG % 2 == 0, "two groups");
  F = (Fast*)memset(aligned_alloc(64, sizeof(Fast) * NB + sizeof(Test) + 127 & ~63), 0,
                    sizeof(Fast) * NB + sizeof(Test));
  T = (Test*)(F + NB);
  memset(T->most, 255, sizeof T->most);
  memset(T->top, 255, sizeof T->top);
  // Lowers the limit on the planes' sum of squares so that limit * sq (squared norm of the weights) stays within EDGE *
  // EDGE.
  auto bar = [&](int five, int set, int h, long sq) {
    for (int l = h; l < 16; l += 2)
      T->most[five][set][l] = std::min<long>({T->most[five][set][l], (long)EDGE * EDGE / sq, 65534});
  };
  // Bias of column k plus MID times the sum of all its weights; it is added through the table e, outside the word sums.
  auto mid = [&](int k) {
    int s = c[k];
    for (auto& t : w[k])
      for (auto& g : t)
        for (int x : g) s += MID * x;
    return s;
  };
  for (int b = 0; b < NB; b++) {
    Fast& y = F[b];
    int8_t(*o)[32] = y.w;
    y.groups = 1;
    // Two groups if the word sum of some column over all planes could leave a word at the assumed norms.
    for (int k : col[b])
      if (heavy2(w, k) > (long)EDGE * EDGE) y.groups = 2;
    const int n = ZG / y.groups;
    y.span = -(long)n * PL;
    for (int g0 = 0; g0 < ZG; g0 += n) {
      int16_t(*start[3])[16];
      for (int k : col[b])
        for (int h : {0, 1})
          for (int five : {0, 1}) bar(five, n == ZG ? 2 : g0 > 0, h, square(w, k, h, g0, g0 + n, !five));
      // Three parts, one per loop of H4_CORE: 0, the product that both residues share; 1, the sums P and Q of F(2, 3);
      // 2, the products that each residue has alone. Each part: start words, then weights plane by plane.
      for (int part = 0; part < 3; part++) {
        start[part] = (int16_t(*)[16])o;
        o += part == 1 ? 4 : 2;
        for (int g = g0; g < g0 + n; g++)
          for (int f = (1 << part) - 1; f < (2 << part) - 1; f++, o += 2)
            for (int k = 0; k < 16; k++)
              for (int j = 0; j < 4; j++) {
                // The seven combinations of the five taps that serve as weights.
                static const int8_t of[7][5] = {{1, 1}, {0, 0, 1, 1, 1}, {0, 0, -1, 1, -1}, {0, 0, 1}, {0, 0, 0, 0, -1},
                                                {1},    {0, -1}};
                int v = 0, x = 0;
                for (int t = 0; t < 5; t++)
                  v += of[f][t] * w[col[b][k]][t][g][j], x += of[f][t] * w[col[b][k]][t][g][j ^ 1];
                // v and x are the two weights of a byte pair; up and down are its largest positive and negative sum per
                // unit of input. fits(top): the sum of the two products stays in a signed word for input bytes up to
                // top.
                const int l = 2 * (k & 7) + j / 2, up = std::max(v, 0) + std::max(x, 0),
                          down = -std::min(v, 0) - std::min(x, 0);
                auto fits = [&](int top) { return top * up <= EDGE && top * down <= EDGE + 1; };
                if (v != (int8_t)v || ((f < 1 || f > 2) && !fits(f ? HTOP : TOP))) return false;
                o[k >> 3][4 * (k & 7) + j] = v;
                // The start words take off the constant offsets of the input rows (128 or MID times the weight). For P
                // and Q the byte limit of the row is lowered until the pair of products fits.
                if (f == 1 || f == 2) {
                  start[1][2 * f - 2 + (k >> 3)][l] -= 128 * v;
                  for (uint8_t* t = T->top[(2 - f) * ZG + g] + 4 + j; !fits(*t);)
                    for (int i = 0; i < 32; i += 8) t[i]--;
                } else if (!f) start[0][k >> 3][l] -= MID * v;
                else if (f & 1) start[0][k >> 3][l] -= 128 * v, start[2][k >> 3][l] += 128 * v;
                else start[2][k >> 3][l] -= 128 * v;
              }
      }
      // The starts carry an offset of 0x8000, so that the unsigned average vpavgw halves signed sums; the offsets
      // cancel in H4_JOIN.
      for (int part = 0; part < 3; part++)
        for (int l = 0; l < (part == 1 ? 64 : 32); l++) start[part][0][l] ^= 0x8000;
    }
    for (int k = 0; k < 16; k++) {
      // at: the word lane of column k after vpackssdw in hidden2 (hidden blocks), or as H4_SPLIT takes words apart
      // (last block).
      const int q = col[b][k], at = b < NB - 1 ? (k & 3) + (k & 4) * 2 + (k & 8) / 2 : 2 * (k & 7) + (k >> 3);
      const int m = mid(q);
      int lo = m, hi = lo;
      for (int t = 0; t < 5; t++) {
        lo += *std::min_element(e[q][t], e[q][t] + OUTSIDE + 1);
        hi += *std::max_element(e[q][t], e[q][t] + OUTSIDE + 1);
        for (int a = 0; a <= OUTSIDE; a++) y.e[t][a][at] = e[q][t][a] + (t == 2) * m;
      }
      // Rejected: table sums that leave a word, shifts outside 2 .. 7, and ranges in which a word sum that saturates
      // could change the clipped hidden byte.
      if (lo < -EDGE - 1 || hi > EDGE || (b < NB - 1 && (by[q] < 2 || by[q] > 7 || (EDGE + lo >> by[q]) < HTOP)))
        return false;
      if (b < NB - 1) y.by[at] = 1 << (16 - by[q]);  // vpmulhw by this is a right shift by by[q]
    }
  }
  // Row i of u: the weights of the four hidden columns in dword i of a stored pair of residues. Bit 1 of i names the
  // residue and is ignored.
  for (int i = 0; i < 32; i++)
    for (int k = 0; k < 16; k++)
      for (int j = 0; j < 4; j++)
        T->u[k >> 3][i][4 * (k & 7) + j] = u[col[NB - 1][k] - H][col[i >> 3][(i & 1) * 8 + (i & 4) + j]];
  for (int m = 0; m < 256; m++)
    for (int i = 8, n = 8; i--;)
      if (!(m >> i & 1)) T->list[m][--n] = 4 * i;
  for (int i = 0; i < 2 * MOST + 32; i++) T->at[i] = 32 * i;
  // Only those byte limits are kept that lie under what the row can reach.
  for (int g = 0; g < 2 * ZG; g++)
    if (*std::min_element(T->top[g], T->top[g] + 32) < HTOP - (g >= ZG))
      memmove(T->top[T->n], T->top[g], 32), T->of[T->n++] = (ZG + g) * PL;
  // The eight columns from H + 16 on read the middle tap alone, over all planes in one group; their norms enter the
  // limit on two residues.
  Last& z = T->z;
  z.ng = 1;
  z.g->n = ZG;
  for (int g = 0; g < ZG; g++) z.g->at[g] = g * PL;
  for (int k = 0, q = H + 16; k < 8; k++, q++) {
    z.by[k] = by[q];
    for (int a = 0, m = mid(q); a <= OUTSIDE; a++) z.e[a][k] = m + e[q][2][a];
    for (int g = 0; g < ZG; g++)
      for (int j = 0; j < 4; j++) z.g->k[0][2 * k + j / 2] -= MID * (z.w[g][4 * k + j] = w[q][2][g][j]);
    for (int h : {0, 1}) bar(0, 2, h, square(w, q, h, 0, ZG, 0));
  }
  return true;
}

// Assembly on AVX2. ymm0 .. 5 and ymm6 .. 11 are used as in head2_v3.h. The input k.x holds four rows of ZG planes, [d]
// = ZG * PL bytes apart: the planes, differences to the next residue (d), the next residue or the sum with it (m),
// differences to the residue after the next (k); see passes(). H4_PUT stores register a at o(b).
#define H4_PUT(a, o, b) "vmovdqa " H3_Y(a) "," o "(%[" #b "])\n"

// Loads two vectors of weights into ymm12 and ymm13.
#define H4_W(o, p) H3_GET(o, w, 12) H3_GET(p, w, 13)
#define H4_EVEN(p, q, r) H3_BOTH(p, 0, 6) H3_BOTH(q, 2, 8) H3_BOTH(r, 4, 10)

// Steps over n bytes of start words and sets the plane counter j to Fast::span.
#define H4_FROM(n) "add $" #n ",%[w]\n mov %c[span](%[z]),%[j]\n"

// Next plane: n bytes of weights on, j up by PL, back to the label until j is zero.
#define H4_TURN(n, to) "add $" #n ",%[w]\n add %[pl],%[j]\n jnz " to "\n"

// From P in p and Q in q: p = (P + Q) / 2 + the shared sum at o(s), for the even residue; q = p - Q + k, that is (P -
// Q) / 2 + the shared sum + the start words k, for the odd one.
#define H4_JOIN(p, q, o, k)                                                                                  \
  "vpavgw " H3_Y(q) "," H3_Y(p) "," H3_Y(p) "\n vpaddw " #o "(%[s])," H3_Y(p) "," H3_Y(p) "\n vpsubw " H3_Y( \
      q) "," H3_Y(p) "," H3_Y(q) "\n vpaddw " H3_Y(k) "," H3_Y(q) "," H3_Y(q) "\n"
// The three loops over the planes of one group, for R residues; label 5 starts a group and g holds the groups still to
// do. Loop 1 leaves the shared sums at s + 384, loop 2 makes P and Q, loop 3 adds what each residue has alone. Leaves
// word sums in ymm0 .. 11, ONES in ymm12, and x at the planes of the next group.
#define H4_CORE \
  "movl %c[span]+8(%[z]),%k[g]\n5:" H3_GET(0, w, 0) H3_GET(32, w, 6) H3_COPY(0, 2) H3_COPY(6, 8) H3_COPY(0, 4) H3_COPY(6, 10) H4_FROM(64) "sub %[j],%[x]\n" \
  ".p2align 4\n1:" H4_W(0, 32) H4_EVEN("%c[d]*2-8", "%c[d]*2", "%c[d]*2+8") H4_TURN(64, "1b") \
  H4_PUT(0, "384", s) H4_PUT(6, "416", s) H4_PUT(2, "448", s) H4_PUT(8, "480", s) H4_PUT(4, "512", s) H4_PUT(10, "544", s) \
  H3_GET(0, w, 0) H3_GET(32, w, 6) H3_GET(64, w, 1) H3_GET(96, w, 7) H3_COPY(0, 2) H3_COPY(6, 8) H3_COPY(1, 3) H3_COPY(7, 9) H3_COPY(0, 4) H3_COPY(6, 10) H3_COPY(1, 5) H3_COPY(7, 11) H4_FROM(128) \
  ".p2align 4\n2:" H4_W(0, 32) H4_EVEN("%c[d]*2+4", "%c[d]*2+12", "%c[d]*2+20") H4_W(64, 96) H3_ODD("%c[d]+4", "%c[d]+12", "%c[d]+20") H4_TURN(128, "2b") \
  H4_W(0, 32) H4_JOIN(0, 1, 384, 12) H4_JOIN(6, 7, 416, 13) H4_JOIN(2, 3, 448, 12) H4_JOIN(8, 9, 480, 13) H4_JOIN(4, 5, 512, 12) H4_JOIN(10, 11, 544, 13) H4_FROM(64) \
  ".p2align 4\n3:" H4_W(0, 32) H4_EVEN("%c[d]*3", "%c[d]*3+8", "%c[d]*3+16") H4_W(64, 96) H3_ODD("%c[d]*3+4", "%c[d]*3+12", "%c[d]*3+20") \
  H4_W(128, 160) H4_EVEN("%c[d]-8", "%c[d]", "%c[d]+8") H4_W(192, 224) H3_ODD("%c[d]-4", "%c[d]+4", "%c[d]+12") H4_TURN(256, "3b") "vmovdqa %[one],%%ymm12\n"
#define H4_ALL(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11)

// Multiplies words by ymm12 and adds neighbours: with ONES, the two byte pairs of a column become one 32-bit sum.
#define H4_WIDE(a) "vpmaddwd %%ymm12," H3_Y(a) "," H3_Y(a) "\n"

// H4_KEEP saves the 32-bit sums of the first group in the scratch s; H4_MORE adds them to those of the second.
#define H4_KEEP(a) H4_PUT(a, #a "*32", s)
#define H4_MORE(a) "vpaddd " #a "*32(%[s])," H3_Y(a) "," H3_Y(a) "\n"

// Sums into registers a .. f, one per residue, the terms of Fast::e for the five taps, looked up by the codes of the
// residues two before to two behind.
#define H4_LETTERS(a, b, c, d, e, f)                                                                              \
  H3_E0(-4, a)                                                                                                    \
  H3_E0(-2, b)                                                                                                    \
  H3_ET(1, a) H3_E0(0, c) H3_ET(1, b) H3_ET(2, a) H3_E0(2, d) H3_ET(1, c) H3_ET(2, b) H3_ET(3, a) H3_E0(4, e)     \
      H3_ET(1, d) H3_ET(2, c) H3_ET(3, b) H3_ET(4, a) H3_E0(6, f) H3_ET(1, e) H3_ET(2, d) H3_ET(3, c) H3_ET(4, b) \
          H3_EN(8) H3_ET(1, f) H3_ET(2, e) H3_ET(3, d) H3_ET(4, c) H3_EN(10) H3_ET(2, f) H3_ET(3, e) H3_ET(4, d)  \
              H3_EN(12) H3_ET(3, f) H3_ET(4, e) H3_EN(14) H3_ET(4, f)
#define H4_OP(op, a, b, c) op " " H3_Y(a) "," H3_Y(b) "," H3_Y(c) "\n"

// Adds the table terms with saturation, then shifts right through vpmulhw by Fast::by (ymm12).
#define H4_CUT(a, b) H4_OP("vpaddsw", b, a, a) H4_OP("vpmulhw", 12, a, a)

// Packs two residues to unsigned bytes, stores them at o(h), and writes the offsets in k.hid of their nonzero dwords
// below p: the list grows downwards, p moves down by one entry per nonzero dword.
#define H4_LIST(a, b, o, t)                                                        \
  H4_OP("vpackuswb", b, a, a)                                                      \
  H4_PUT(a, #o, h)                                                                 \
  H4_OP("vpcmpeqd", 13, a, 14)                                                     \
  "vmovmskps %%ymm14,%k[j]\n popcnt %k[j],%k[g]\n shl $4,%k[j]\n vpbroadcastw " #t \
  "(%[at]),%%xmm15\n vpaddw (%[list],%[j]),%%xmm15,%%xmm15\n"                      \
  "vmovdqu %%xmm15,-16(%[p])\n lea -16(%[p],%[g],2),%[p]\n"
#define H4_IN [z] "r"(&y), [pl] "i"(+PL), [d] "i"(ZG * PL), [span] "i"(offsetof(Fast, span)), [one] "m"(ONES[0])

// Hidden block b for n residues, R per turn: the bytes go to k.hid, the offsets of nonzero dwords below p. Returns the
// new start of the list. Each turn prefetches one cache line of [ask, end).
__attribute__((noinline)) static uint16_t* hidden2(Work& k, int b, int n, uint16_t* p, const char*& ask,
                                                   const char* end) {
  const Fast& y = F[b];
  static_assert(offsetof(Fast, groups) == offsetof(Fast, span) + 8, "as the assembly reads it");
  for (int i = 0; i < n; i += R) {
    if (ask < end) line_ahead(ask), ask += 64;
    const uint8_t* x = k.x[0] + 32 + 4 * i;
    const int8_t* w = y.w[0];
    long j, g;
    __asm__ volatile(
        H4_CORE H4_ALL(H4_WIDE) "dec %k[g]\n jz 6f\n" H4_ALL(
            H4_KEEP) "jmp 5b\n6: cmpl $1,%c[span]+8(%[z])\n je 7f\n" H4_ALL(H4_MORE) "7:" H4_OP("vpackssdw", 6, 0, 0)
            H4_OP("vpackssdw", 7, 1, 1) H4_OP("vpackssdw", 8, 2, 2) H4_OP("vpackssdw", 9, 3, 3)
                H4_OP("vpackssdw", 10, 4, 4) H4_OP("vpackssdw", 11, 5, 5) H4_LETTERS(
                    6, 7, 8, 9, 10, 11) "vmovdqa %c[by](%[z]),%%ymm12\n vpxor %%xmm13,%%xmm13,%%xmm13\n" H4_CUT(0, 6)
                    H4_CUT(1, 7) H4_LIST(0, 1, 0, 0) H4_CUT(2, 8) H4_CUT(3, 9) H4_LIST(2, 3, 128, 8) H4_CUT(4, 10)
                        H4_CUT(5, 11) H4_LIST(4, 5, 256, 16)
        : [x] "+&r"(x), [w] "+&r"(w), [p] "+&r"(p), [j] "=&r"(j), [g] "=&r"(g)
        : H4_IN, [s] "r"(k.s), [e] "r"(k.e + 8 + i), [h] "r"(k.hid[0] + 64 * i + 32 * b), [at] "r"(T->at + 2 * i + b),
          [list] "r"(T->list), [t] "i"(offsetof(Fast, e)), [by] "i"(offsetof(Fast, by))
        : H3_USED);
  }
  return p;
}

// H4_SUMS adds the two halves of k.sum (o bytes apart) to ymm0 .. 5 and ymm6 .. 11; H4_BACKS stores these registers
// there.
#define H4_SUM(a, b, op) \
  op " " #a "*32(%[a])," H3_Y(a) "," H3_Y(a) "\n" op " %c[o]+" #a "*32(%[a])," H3_Y(b) "," H3_Y(b) "\n"
#define H4_SUMS          \
  H4_SUM(0, 6, "vpaddd") \
  H4_SUM(1, 7, "vpaddd") H4_SUM(2, 8, "vpaddd") H4_SUM(3, 9, "vpaddd") H4_SUM(4, 10, "vpaddd") H4_SUM(5, 11, "vpaddd")
#define H4_BACK(r, b) H4_PUT(r, #r "*32", a) H4_PUT(b, "%c[o]+" #r "*32", a)
#define H4_BACKS H4_BACK(0, 6) H4_BACK(1, 7) H4_BACK(2, 8) H4_BACK(3, 9) H4_BACK(4, 10) H4_BACK(5, 11)

// Takes the words of a apart as 32-bit numbers: the odd words go to b, the even ones stay in a (ymm12 holds ONES[16]).
#define H4_SPLIT(a, b) "vpsrad $16," H3_Y(a) "," H3_Y(b) "\n" H4_WIDE(a)

// Shifts both halves right, lane by lane, by ymm12 and ymm13, and packs them to words.
#define H4_DOWN(a, b) H4_OP("vpsravd", 12, a, a) H4_OP("vpsravd", 13, b, b) H4_OP("vpackssdw", b, a, a)

// Packs two residues to signed bytes and writes sixteen bytes of each, at o and at o + 24 of out.
#define H4_ROWS(a, b, o)                                           \
  H4_OP("vpacksswb", b, a, a)                                      \
  "vpermq $0xd8," H3_Y(a) "," H3_Y(a) "\n vmovdqu %%xmm" #a "," #o \
                                      "(%[out])\n vextracti128 $1," H3_Y(a) "," #o "+24(%[out])\n"

// The output layer for n residues, in rows of 24 bytes at out. p: start of the list left by hidden2, which ends at
// k.list + LISTED.
__attribute__((noinline)) static void shown2(Work& k, int n, const uint16_t* p, int8_t* out) {
  const Fast& y = F[NB - 1];
  long j, g;
  // Step 1: k.sum starts with the table terms.
  for (int i = 0; i < n; i += R)
    __asm__ volatile("vmovdqa %[low],%%ymm12\n" H4_LETTERS(0, 1, 2, 3, 4, 5) H4_SPLIT(0, 6) H4_SPLIT(1, 7)
                         H4_SPLIT(2, 8) H4_SPLIT(3, 9) H4_SPLIT(4, 10) H4_SPLIT(5, 11) H4_BACKS
                     : [j] "=&r"(j)
                     : [z] "r"(&y), [e] "r"(k.e + 8 + i), [a] "r"(k.sum[0] + i), [o] "i"(sizeof *k.sum),
                       [t] "i"(offsetof(Fast, e)), [low] "m"(ONES[16])
                     : H3_USED);
  // Step 2: each listed dword of four hidden bytes adds its products with the weights T->u to the sums of its residue.
  for (const J one = ld(ONES); p < k.list + LISTED; p++) {
    const size_t at = *p;
    const J h = all(k.hid[0] + at);
    const int8_t* u = T->u[0][0] + 8 * (at & 127);
    // Bits 2 and 4 to 6 of the offset name hidden columns; without them the number of the residue remains.
    char* s = (char*)k.sum + 8 * _pext_u64(at, ~0x74);
    st(s, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h, ld(u)), one), ld(s)));
    s += sizeof *k.sum;
    st(s, _mm256_add_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(h, ld(u + sizeof *T->u)), one), ld(s)));
  }
  // Step 3: the products of the planes are added, group by group, then shifted and packed to sixteen bytes per residue;
  // eight() writes the other eight columns.
  for (int i = 0; i < n; i += R, out += 24 * R) {
    const uint8_t* x = k.x[0] + 32 + 4 * i;
    const int8_t* w = y.w[0];
    __asm__ volatile(
        H4_CORE H4_ALL(H4_WIDE) H4_SUMS
        "dec %k[g]\n jz 6f\n" H4_BACKS "jmp 5b\n6: vmovdqa (%[c]),%%ymm12\n vmovdqa 32(%[c]),%%ymm13\n" H4_DOWN(0, 6)
            H4_DOWN(1, 7) H4_ROWS(0, 1, 0) H4_DOWN(2, 8) H4_DOWN(3, 9) H4_ROWS(2, 3, 48) H4_DOWN(4, 10) H4_DOWN(5, 11)
                H4_ROWS(4, 5, 96)
        : [x] "+&r"(x), [w] "+&r"(w), [j] "=&r"(j), [g] "=&r"(g)
        : H4_IN, [s] "r"(k.s), [a] "r"(k.sum[0] + i), [o] "i"(sizeof *k.sum), [c] "r"(B[NB - 1].c[1]), [out] "r"(out)
        : H3_USED);
    eight(T->z, k, i, out);
  }
}

// Fills the rows d, m and k of k.x from the planes, then tests the planes; k.sq must hold their sums of squares per
// residue and half of the planes. True: all word sums of the fast form stay in range for these n residues.
H3 bool passes(Work& k, int n) {
  J bad = _mm256_setzero_si256();
  auto over = [&](J x, const void* most) { bad = _mm256_or_si256(bad, _mm256_subs_epu16(x, ld(most))); };
  for (int g = 0; g < ZG; g++)
    for (int i = 0; i < 4 * n + 64; i += 32) {
      const uint8_t* p = k.x[g] + i;
      // d = x - next + 128, k = x - the one after + 128; m holds the next residue in even dwords and x + next in odd
      // ones.
      const J x = ld(p), y = ldu(p + 4), u = _mm256_xor_si256(x, _mm256_set1_epi8(-128));
      st(k.x[ZG + g] + i, _mm256_sub_epi8(u, y));
      st(k.x[2 * ZG + g] + i, _mm256_blend_epi32(y, _mm256_add_epi8(x, y), 0xaa));
      st(k.x[3 * ZG + g] + i, _mm256_sub_epi8(u, ldu(p + 8)));
    }
  // Sums of squares over two and over five residues, by half of the planes and over all, against T->most.
  for (int i = 0; i < n + R; i += 8) {
    J two[2], five[2];
    for (int h = 0; h < 2; h++) {
      const uint32_t* p = k.sq[h] + 8 + i;
      auto add = [](J a, J b) { return _mm256_adds_epu16(a, b); };
      two[h] = add(ld(p), ldu(p + 1));
      five[h] = add(add(two[h], ldu(p + 2)), add(ldu(p - 2), ldu(p - 1)));
      over(two[h], T->most[0][h]);
      over(five[h], T->most[1][h]);
    }
    over(_mm256_adds_epu16(two[0], two[1]), T->most[0][2]);
    over(_mm256_adds_epu16(five[0], five[1]), T->most[1][2]);
  }
  // Bytes of the rows d and m against the limits that bind.
  for (int g = 0; g < T->n; g++) {
    const J top = ld(T->top[g]);
    for (int i = 32; i < 4 * n + 64; i += 32)
      bad = _mm256_or_si256(bad, _mm256_subs_epu8(ld(k.x[0] + T->of[g] + i), top));
  }
  return _mm256_testz_si256(bad, bad);
}

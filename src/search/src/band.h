// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// band.h: gapped local alignment of a pair in a band of diagonals round the first and last hit of the seed search.
// Included by aln.cpp only. Local alignment (Smith & Waterman 1981, J Mol Biol 147:195) within a band (Chao, Pearson &
// Miller 1992, CABIOS 8:481), with one gap state for both chains.
// A cell is two pairs on a diagonal: rows 2k, 2k + 1 with columns 2c, 2c + 1 (A) or 2c + 1, 2c + 2 (B); A and B of one
// k are a row of cells; vector lanes are c - k (29 of 32 are valid). Blocks have at least two cells.
// A cell is stored with ge (gap extension) times the residues of both chains before it added, so that a gap costs the
// same at any length; what moves along a row is then a prefix maximum over the lanes (by fours: Hillis & Steele 1986,
// Commun ACM 29:1170; then Sklansky 1960, IRE Trans Electron Comput EC-9:226).

#pragma once

// Recurrence (' = the row of cells before, s = score of the cell): M = P' + s, N = G' + s, P = max(M, N); GB = max(M -
// open of the lanes up to it, GB' one lane up, floor); GA = max(MA - open, GA' one lane up, GB one lane down).
namespace band {
enum {
  LASTL = 28,  // last valid lane
  STRIP = 2 * LASTL,  // diagonal of the last valid lane
  BASE = 10240,  // lowest floor of a cell
  ROW = 128,  // bytes of a row of cells
  PL = 4160,  // bytes of a plane of columns
  QL = 8512,  // bytes of a plane of rows
  CAP = 2048,  // columns held at a time
  JUMP = 300 * NG,  // most that two cells add to a score
  PADS = -768,  // score of padding
  ZERO = (ZREST - 255 * 256 * NG) / 2  // twice the column term that holds the middle bytes (enc.cpp)
};

// A wider band is covered by overlapping strips, from the first hit towards the last; each hands its gaps on to the
// next. Hits far apart get a strip each, and the gap goes from one to the other. BY: diagonals from strip to strip (two
// under the width); MOST: most strips; NEAR: how far two far-apart strips move towards each other.
enum { BY = 56, MOST = 6, NEAR = 40 };

enum { MB = MOST * 2176 * 4 + 512 };  // bytes of the N > M masks of A; those of B lie MB further on

// UP to PACK: rows of the table K of constant vectors (PACK takes 16; row P3 is a spare; NK in all). NF: rows of the
// table of floors FL. MID: how far the term of a row lies under zero. RAW: offset within the scores (Job::sc) of the
// scores of A without letters.
enum { UP, P4, P5, OPEN, DOWN, PACK, P3 = PACK + 16, NK, NF = 3328, MID = 512, RAW = 1024 };

// Arguments and score buffer of run().
struct Job {
  // col, le: the first column and its letter; in: the floors, together with what the strip before feeds in.
  const char *q, *col, *le, *in, *ahead;
  char *out, *mk, *end;
  long ald;
  alignas(64) char sc[64 + RAW + 256];
};

alignas(64) static uint16_t K[NK][LN], FL[NF][LN];  // K: constant vectors; FL: rows of floors, made on first use
alignas(64) static int16_t TAB[LN][LN];
static int g_trim, g_tf, g_w, g_cut, g_go, g_ge, g_b, g_by, g_top;
static float g_unit;

// Per-thread memory that only the band reads; it is released by align_done().
static thread_local Pool spent;
static thread_local void* OWN[2];

// Returns a block from `spent` that starts at a page boundary (4096 bytes).
static void* page_of(size_t bytes) { return (void*)((uintptr_t)spent.get(bytes + 4096) + 4095 & -4096); }

// The kernel is written as named vector operations on numbered registers given as template arguments. Under SS_NATIVE
// each is one AVX-512 instruction in inline assembly, and BD_T keeps the compiler to the general registers; otherwise
// the same operation runs in intrinsics on the arrays R and KM.
#if SS_NATIVE
#define BD_T target("general-regs-only")

// BD_3: D = op(A, B) on registers. BD_M: D = op(A, 64 bytes at p + O). BD_L: D is loaded from p + O.
#define BD_3(name, ins, f)                                                    \
  template <int D, int A, int B> BD_I void name() {                           \
    asm volatile(ins " %%zmm%c0,%%zmm%c1,%%zmm%c2" ::"i"(B), "i"(A), "i"(D)); \
  }
#define BD_M(name, ins, f)                                                           \
  template <int D, int A, int O> BD_I void name(cp p) {                              \
    asm volatile(ins " %c1(%0),%%zmm%c2,%%zmm%c3" ::"r"(p), "i"(O), "i"(A), "i"(D)); \
  }
#define BD_L(name, ins, k, f) \
  template <int D, int O> BD_I void name(cp p) { asm volatile(ins " %c1(%0),%%zmm%c2" k ::"r"(p), "i"(O), "i"(D)); }
#else
#define BD_T
static thread_local __m512i R[32];  // stands for zmm0 .. zmm31
static thread_local uint64_t KM[8];  // stands for the mask registers k0 .. k7
#define BD_3(name, ins, f)                          \
  template <int D, int A, int B> BD_I void name() { \
    const __m512i a = R[A], b = R[B], d = R[D];     \
    (void)d;                                        \
    R[D] = f;                                       \
  }
#define BD_M(name, ins, f)                                 \
  template <int D, int A, int O> BD_I void name(cp p) {    \
    const __m512i a = R[A], b = _mm512_loadu_si512(p + O); \
    R[D] = f;                                              \
  }
#define BD_L(name, ins, k, f)                    \
  template <int D, int O> BD_I void name(cp p) { \
    p += O;                                      \
    R[D] = f;                                    \
  }
#endif
// BD_I: a helper that is always inlined. BD_F(x): an always-inlined generic lambda whose argument is a Num<> constant.
#define BD_I static inline __attribute__((always_inline, BD_T))
#define BD_F(x) [&](auto x) __attribute__((always_inline, BD_T))
template <int N> using Num = std::integral_constant<int, N>;

// Calls f(Num<0>()) .. f(Num<N - 1>()) in order, unrolled at compile time.
template <int N, class F> BD_I void rep(F&& f) {
  if constexpr (N > 0) {
    rep<N - 1>(f);
    f(Num<N - 1>());
  }
}

// Words are 16 bits and max is unsigned. dp adds dot products of unsigned bytes of A with signed bytes of B to the
// 32-bit sums in D; perm picks words of B by the indices in A.
BD_3(add, "vpaddw", _mm512_add_epi16(a, b))
BD_3(max, "vpmaxuw", _mm512_max_epu16(a, b))
BD_3(dp, "vpdpbusd", _mm512_dpbusd_epi32(d, a, b))
BD_3(perm, "vpermw", _mm512_permutexvar_epi16(a, b))
BD_3(add32, "vpaddd", _mm512_add_epi32(a, b))
BD_3(sub, "vpsubw", _mm512_sub_epi16(a, b))
BD_M(addm, "vpaddw", _mm512_add_epi16(a, b))
BD_M(maxm, "vpmaxuw", _mm512_max_epu16(a, b))
BD_L(ld, "vmovdqu64", "", _mm512_loadu_si512(p))
BD_L(bc, "vpbroadcastd", "", _mm512_set1_epi32(*(const int32_t*)p))

// Masked loads: ld5 and ld2 keep the 32-bit lanes of D outside k5 and k2.
BD_L(ld5, "vmovdqa32", "%{%%k5%}", _mm512_mask_load_epi32(R[D], KM[5], p))
BD_L(ld2, "vmovdqa32", "%{%%k2%}", _mm512_mask_load_epi32(R[D], KM[2], p))
#if SS_NATIVE
// BD_N: D = op(A, immediate N).
#define BD_N(name, ins, f)                                              \
  template <int D, int A, int N> BD_I void name() {                     \
    asm volatile(ins " %0,%%zmm%c1,%%zmm%c2" ::"i"(N), "i"(A), "i"(D)); \
  }

template <int D, int A> BD_I void mov() { asm volatile("vmovdqa64 %%zmm%c0,%%zmm%c1" ::"i"(A), "i"(D)); }

// aligned load of a constant vector
template <int D> BD_I void fixed(cp p) { asm volatile("vmovdqa64 %0,%%zmm%c1" ::"m"(*(const char(*)[64])p), "i"(D)); }

template <int S, int O> BD_I void st(char* p) {  // stores register S at p + O
  asm volatile("vmovdqu64 %%zmm%c2,%c1(%0)" ::"r"(p), "i"(O), "i"(S) : "memory");
}

template <int D, int A> BD_I void pack() {  // D = bytes of D and D + 1 picked by the indices in A
  asm volatile("vpermt2b %%zmm%c0,%%zmm%c1,%%zmm%c2" ::"i"(D + 1), "i"(A), "i"(D));
}

template <int D, int A, int B> BD_I void maxz() {  // max in the lanes of k1, zero elsewhere
  asm volatile("vpmaxuw %%zmm%c0,%%zmm%c1,%%zmm%c2%{%%k1%}%{z%}" ::"i"(B), "i"(A), "i"(D));
}

template <int D, int B> BD_I void max1() {  // D = max(D, B) in the lanes of k1 only
  asm volatile("vpmaxuw %%zmm%c0,%%zmm%c1,%%zmm%c1%{%%k1%}" ::"i"(B), "i"(D));
}

// low words of A spread over the lanes of k4, zero elsewhere
template <int D, int A> BD_I void down() { asm volatile("vpexpandw %%zmm%c0,%%zmm%c1%{%%k4%}%{z%}" ::"i"(A), "i"(D)); }

// sets mask register Q
template <int Q> BD_I void mask(uint32_t m) { asm volatile("kmovd %0,%%k%c1" ::"r"(m), "i"(Q)); }

BD_I void next() { asm volatile("kmovd %k2,%k5"); }  // k5 = k2

template <int Q, int A, int B> BD_I void more() {  // mask Q = lanes where A > B (unsigned words)
  asm volatile("vpcmpnleuw %%zmm%c0,%%zmm%c1,%%k%c2" ::"i"(B), "i"(A), "i"(Q));
}

template <int Q, int O> BD_I void stk(char* p) {  // stores the 32 bits of mask Q at p + O
  asm volatile("kmovd %%k%c2,%c1(%0)" ::"r"(p), "i"(O), "i"(Q) : "memory");
}
#else
// The same operations in intrinsics on R and KM; down() uses the permutation K[DOWN] in place of the expand.
#define BD_N(name, ins, f)                          \
  template <int D, int A, int N> BD_I void name() { \
    const __m512i a = R[A];                         \
    R[D] = f;                                       \
  }

template <int D, int A> BD_I void mov() { R[D] = R[A]; }

template <int D> BD_I void fixed(cp p) { R[D] = _mm512_load_si512(p); }

template <int S, int O> BD_I void st(char* p) { _mm512_storeu_si512(p + O, R[S]); }

template <int D, int A> BD_I void pack() { R[D] = _mm512_permutex2var_epi8(R[D], R[A], R[D + 1]); }

template <int D, int A, int B> BD_I void maxz() { R[D] = _mm512_maskz_max_epu16(KM[1], R[A], R[B]); }

template <int D, int B> BD_I void max1() { R[D] = _mm512_mask_max_epu16(R[D], KM[1], R[D], R[B]); }

template <int D, int A> BD_I void down() {
  R[D] = _mm512_maskz_permutexvar_epi16(KM[4], _mm512_load_si512(K[DOWN]), R[A]);
}

template <int Q> BD_I void mask(uint32_t m) { KM[Q] = m; }

BD_I void next() { KM[5] = KM[2]; }

template <int Q, int A, int B> BD_I void more() { KM[Q] = mask_bits32(_mm512_cmpgt_epu16_mask(R[A], R[B])); }

template <int Q, int O> BD_I void stk(char* p) { memcpy(p + O, KM + Q, 4); }
#endif
// Shift left in 64-bit lanes, shift right in words, shuffle of 32-bit lanes, shuffle of the high words.
BD_N(shl, "vpsllq", _mm512_slli_epi64(a, N))
BD_N(shr, "vpsrlw", _mm512_srli_epi16(a, N))
BD_N(word, "vpshufd", _mm512_shuffle_epi32(a, (_MM_PERM_ENUM)N))
BD_N(half, "vpshufhw", _mm512_shufflehi_epi16(a, N))

// Registers: sums of row k in 4k, 4k + 1 (A, M) and 4k + 2, 4k + 3 (B); C0, C0 + 1: columns; CO: a broadcast word; GO,
// U1 and HELD more under them (I4) hold constants of K. NP: units a turn; TURN: dot products a turn; NS: room for steps
// in Plan.
enum { C0 = 16, CO = 20, HELD = 1, I4 = 29, U1, GO, NP = 3 * NG, TURN = 8 * NP, NS = 256 };

// Scores of four rows of cells (a panel) are made by byte dot products placed between the steps that align the four
// rows before. With eight planes a turn of the loop has 24 units of 8 dot products, a plane each, in this order: A and
// B of a panel, M (what they share) of the next, in the sums of A once those are packed.
constexpr char UNIT8[] = "ABAABAABAABABMBMBMBMMMMM";

// Order of the units for NG planes, derived from UNIT8.
struct Units {
  char s[NP] = {};  // the units of a turn: 'A', 'B' or 'M'
  int at[25] = {};  // at[u]: where unit u of UNIT8 begins in s

  constexpr Units() {
    int had[128] = {};
    for (int u = 0, n = 0; u < 24; u++) {
      if (const int p = had[(int)UNIT8[u]]++; (p + 1) * NG / 8 > p * NG / 8) s[n++] = UNIT8[u];
      at[u + 1] = n;
    }
  }

  // Maps a position t stated for eight planes (192 dot products a turn) to the position for NG planes.
  constexpr int place(int t) const {
    const int u = t % 192 / 8;
    return t / 192 * TURN + 8 * at[u] + t % 8 * (at[u + 1] - at[u]);
  }
};

constexpr Units UN;
constexpr const char* UNIT = UN.s;  // the order of units in use
// Positions of the steps among the dot products, in the order in which Plan lists them: ONCE one position a step, PLACE
// one for each of the four rows of cells. They affect speed only; the cells do not depend on them.
constexpr int ONCE[] = {85, 147, 115, 144, 134},
              PLACE[][4] = {{10, 63, 95, 155},    {25, 80, 120, 159},   {28, 83, 123, 175},   {40, 89, 140, 193},
                            {69, 118, 147, 213},  {16, 64, 108, 157},   {34, 64, 128, 157},   {46, 73, 137, 173},
                            {48, 84, 142, 173},   {61, 87, 155, 186},   {25, 66, 120, 157},   {40, 78, 123, 167},
                            {43, 81, 128, 167},   {54, 82, 137, 180},   {2, 91, 135, 178},    {60, 94, 136, 186},
                            {24, 89, 135, 186},   {57, 119, 140, 188},  {58, 83, 139, 180},   {60, 83, 142, 191},
                            {65, 98, 142, 191},   {60, 94, 142, 191},   {68, 111, 145, 191},  {73, 119, 166, 201},
                            {73, 123, 166, 205},  {94, 105, 98, 97},    {98, 106, 101, 107},  {144, 158, 161, 172},
                            {150, 158, 168, 177}, {154, 160, 169, 175}, {154, 160, 179, 178}, {154, 160, 180, 179},
                            {157, 165, 180, 191}, {150, 154, 157, 156}, {152, 159, 163, 174}, {153, 159, 169, 177},
                            {153, 159, 178, 182}, {154, 169, 188, 182}};

// The plane that unit u takes: the number of earlier units of its kind.
constexpr int plane(int u) {
  int g = 0;
  for (int v = 0; v < u; v++) g += UNIT[v] == UNIT[u];
  return g;
}

// The operation of a step.
enum Do {
  LD,
  ST,
  ADD,
  MAX,
  PERM,
  ADDM,
  MAXM,
  BACK,
  SHL,
  SHR,
  WORD,
  HALF,
  MORE,
  STK,
  JOIN,
  MOV,
  START,
  TABLE,
  LESS,
  MAXZ,
  MAX1
};

// Kind of operand of a step: a register, an immediate number, or the memory it addresses (cells, masks, scores,
// constants of K, feed of the strip before, indices, letters).
enum In { REG, NUM, CELL, MASK, SCORE, KV, FEED, INDEX, LETTER };

// The panel that a step works on: NOW the panel before, OLD the one before that, THIS this one, NEXT the next.
enum Of { NOW, OLD, THIS, NEXT };

// One scheduled operation: when = the dot product before which it stands, what = a Do, to, a, b = result and operands,
// in = an In, of = an Of.
struct Step {
  int when, what, to, a, b, in, of, key;
};

// The schedule of a turn of run(), built at compile time. A row of cells holds GA, then GB; the masks take 32 bits a
// row: N > M of A and, MB bytes further on, of B. A step stands where its values have arrived: its position is the dot
// product before which it stands, one for each of the four rows of cells, so the last rows of a panel end in the next
// turn. Row k of the scores is stored k lanes back.
struct Plan {
  // Numbers of the values that one row of cells makes, starting behind the 32 register numbers; M to G come in twos,
  // for A and (+ 1) for B.
  enum {
    M = 32,  // M, N, P of the recurrence, kept one gap opening lower
    N = M + 2,
    P = N + 2,
    S = P + 2,  // score s of the cell
    R = S + 2,  // s - open
    G = R + 2,  // gap state G
    L = G + 2,  // MA - open
    U,  // GB' one lane up
    V,  // GA' one lane up
    F,  // with the floor
    Z,  // with MA
    T,  // GB one lane down
    X = T + 7,  // the prefix maximum
    W = X + 9,  // GA on its way
    TA = W + 5,  // TA, TB: tables of the residues of the row
    TB,
    Y,  // letters
    IA = Y + 4,  // IA, IB: where the sums start
    IB,
    E,
    O,
    EN,
    C,
    D,
    NV = D + 1 - M,  // values a row
    ALL = M + 4 * NV,  // end of the numbers of four rows
    ME = M
  };

  Step s[NS] = {};  // the steps; n of them are in use
  // pool: registers that the values share
  int n = 0, first[TURN + 1] = {}, mv[12][2] = {}, nm = 0, pool[11] = {18, 19, 21, 22, 23, 24, 25, 26, 27, 28, 29};
  bool fits = true;

  // Builds the schedule at compile time: lists the steps of the four rows of cells of a panel with their places (the
  // dot product before which a step stands), sorts them by place and assigns registers. The places affect speed only;
  // the cells do not depend on them.
  constexpr Plan() {
    for (int h = 0; h < 4; h++) {
      int t = 0, t8 = 0, of = NOW, row = 0;
      // + was: value of the row before; + z: of row 0; a: first sum
      const int was = 3 * NV, a = 4 * h, z = (4 - h) * NV;
      // Takes the next place from the table, for row h.
      auto at = [&] {
        t8 = PLACE[row++][h];
        t = UN.place(t8);
      };
      // Appends a step at the current place. Values from M on exist once a row of cells (four sets of NV, rotated by
      // h). A place beyond the turn falls into the next turn: the step is marked OLD (one panel further back) and its
      // offsets into cells, masks and feed go back by one panel.
      auto go = [&](int what, int to, int x, int y = 0, int in = REG) {
        const int late = t >= TURN;
        auto v = [&](int x) { return x < M ? x : M + (x - M + NV * h) % (4 * NV); };
        if (late) y -= in == CELL ? 4 * ROW : in == MASK ? 16 : in == FEED ? 256 : 0;
        s[n++] = {t % TURN,      what, v(to),           v(x),
                  in ? y : v(y), in,   late ? OLD : of, t8 % 192 * 2 + (of != NOW)};
      };
      // For A (b = 0) and B (b = 1), ' = the row of cells before: M = P' + s, N = G' + (s - open), P = max(M, N); the
      // mask N > M is stored for the traceback.
      for (int b = 0; b < 2; b++) {
        at();
        go(LD, S + b, 0, 256 * h + 128 * b, SCORE);
        go(ADD, M + b, P + b + was, S + b);
        at();
        go(LESS, R + b, S + b, GO);
        at();
        go(ADD, N + b, G + b + was, R + b);
        at();
        go(MORE, 6 + b, N + b, M + b);
        go(MAX, P + b, N + b, M + b);
        at();
        go(STK, 0, 6 + b, 4 * h + MB * b, MASK);
      }
      // Prefix maximum of max(MA, MB) over the lanes 0 .. LASTL: within fours by two shifts, then within eights.
      at();
      go(MAXZ, T + 1, M, M + 1);
      at();
      go(SHL, X, T + 1, 16, NUM);
      go(MAX, T + 2, T + 1, X);
      at();
      go(SHL, X + 1, T + 2, 32, NUM);
      go(MAX, T + 3, T + 2, X + 1);
      at();
      go(WORD, X + 2, T + 3, 0x54, NUM), go(HALF, X + 3, X + 2, 0xff, NUM);
      go(MAX, T + 4, T + 3, X + 3);
      // GB' and GA' of the row before, moved one lane up; F = GB' with the floor and what the strip before feeds.
      at();
      go(PERM, U, U1, G + 1 + was);
      at();
      go(MAXM, F, U, 64 * h, FEED);
      at();
      go(PERM, V, U1, G + was);
      {
        // Two more steps of the prefix maximum (P4, P5) give GB; GA then takes GB one lane down.
        at();
        go(MAX1, W, V, M);
        at();
        go(PERM, X + 4, I4, T + 4);
        at();
        go(MAX, T + 5, T + 4, X + 4);
        at();
        go(LD, X + 7, 0, 64 * P5, KV);
        go(PERM, X + 5, X + 7, T + 5);
        at();
        go(MAX, L, F, T + 5);
        at();
        go(MAX, G + 1, L, X + 5);
        go(ST, 0, G + 1, ROW * h + 64, CELL);
        at();
        go(BACK, Z, G + 1);
        at();
        go(MAX, G, W, Z);
        go(ST, 0, G, ROW * h, CELL);
      }
      // From here on: the scores of this panel, made from its sums.
      of = THIS;
      auto once = [&](int k) {
        t8 = ONCE[k];
        t = UN.place(t8);
      };
      // Once a panel: the indices that pack the sums of A and of B; the letters of the columns 2c (E), 2c + 1 (O) and
      // 2c + 2 (EN).
      if (!h) {
        once(0);
        go(LD, IA, 0, 0, INDEX);
        once(1);
        go(LD, IB, 0, 0, INDEX);
        once(2);
        go(LD, E, 0, 0, LETTER);
        once(3);
        go(SHR, O, E, 8, NUM);
        once(4);
        go(LD, EN, 0, 2, LETTER);
      }
      // The sums of A packed to 16-bit words: the scores of A without letters, kept at RAW.
      at();
      go(JOIN, a, IA + z);
      go(ST, 0, a, RAW + 64 * h, SCORE);
      // The sums of A start anew for the next panel, from the start values held with the columns.
      of = NEXT;
      at();
      if (!h) go(START, C, 0, 0, NUM), go(START, D, 0, 64, NUM);
      go(MOV, a, C + z);
      go(MOV, a + 1, D + z);
      of = THIS;
      // Letters: the tables of the two residues of the row (TA, TB) are looked up by the letters of the columns and
      // added. Row h of the scores is stored h lanes back (254 = 256 - 2 bytes).
      at();
      go(TABLE, TA, 0, 2 * h, NUM);
      at();
      go(TABLE, TB, 0, 2 * h + 1, NUM);
      at();
      go(PERM, Y, E + z, TA);
      at();
      go(PERM, Y + 1, O + z, TB);
      at();
      go(ADD, Y + 2, Y, Y + 1);
      at();
      go(ADDM, Y + 3, Y + 2, RAW + 64 * h, SCORE);
      go(ST, 0, Y + 3, 254 * h, SCORE);
      // The same for B, within its own sum registers.
      at();
      go(JOIN, a + 2, IB + z);
      at();
      go(PERM, a + 3, O + z, TA);
      at();
      go(ADD, a + 2, a + 2, a + 3);
      at();
      go(PERM, a + 3, EN + z, TB);
      at();
      go(ADD, a + 2, a + 2, a + 3);
      go(ST, 0, a + 2, 254 * h + 128, SCORE);
    }
    // Stable sort by key; first[w] .. first[w + 1] are then the steps that stand before dot product w.
    for (int i = 1; i < n; i++)
      for (int j = i; j && s[j - 1].key > s[j].key; j--) {
        const Step x = s[j];
        s[j] = s[j - 1];
        s[j - 1] = x;
      }
    for (int i = 0; i < n; i++) first[s[i].when + 1]++;
    for (int i = 0; i < TURN; i++) first[i + 1] += first[i];
    // Registers. A value holds one from the step that makes it to the last step that reads it; values that live across
    // the end of the turn are moved back to a fixed register there. The sum registers of B are free from the store of
    // their scores to the end of the turn.
    int made[ALL] = {}, last[ALL] = {}, home[ALL] = {}, reg[ALL] = {}, end[4] = {}, used = 0, next = 0;
    const int np = 11 - HELD;  // registers of the pool that may be given out
    for (int i = 0; i < n; i++) {
      made[s[i].to] = i;
      if (s[i].what == ST && s[i].a < C0) end[s[i].a / 4] = i;
    }
    // A value that is still read after the end of the turn gets a fixed register (home), where the next turn expects
    // it.
    for (int i = 0; i < n; i++)
      if (const int v = s[i].to; v >= ME) {
        for (int j = i + 1; j <= i + n; j++)
          if (const Step& x = s[j % n]; x.a == v || (!x.in && x.b == v)) last[v] = j;
        if (last[v] >= n) fits &= next < np, used |= 1 << pool[next], home[v] = reg[v] = pool[next++];
      }
    // In the order of the steps: value numbers become registers; a register is free after the last step that reads it.
    for (int i = 0; i < n; i++) {
      Step& x = s[i];
      const int a = x.a, b = x.in ? 0 : x.b, to = x.to;
      if (a >= ME) {
        x.a = reg[a];
        if (last[a] % n == i) used &= ~(1 << x.a);
      }
      if (b >= ME) {
        x.b = reg[b];
        if (last[b] % n == i) used &= ~(1 << x.b);
      }
      if (to < ME) continue;
      // own: values that never take a sum register of B.
      const int v = M + (to - M) % NV,
                own = (v == V || v == F || v == L || v == Y + 1 || v == Y + 2 || (W <= v && v < TA));
      int r = x.what == MAX1 ? x.a : home[to], far = -1;  // a masked maximum works in place
      if (!r || used >> r & 1) {
        // No home, or it is taken: a free sum register of B if the value ends within the turn, else one of the pool.
        for (int c = 15; c > 0; c--)
          if (c & 2 && !(used >> c & 1) && last[to] < n && i > end[c / 4] && !own) far = n + 1, r = c;
        for (int k = 0; k < np; k++)
          if (const int c = pool[k]; !(used >> c & 1)) {  // the free one whose home value is made last
            int when = n;
            for (int v = ME; v < ALL; v++)
              if (home[v] == c && made[v] > i) when = made[v];
            if (when > far) far = when, r = c;
          }
      }
      fits &= r && !(used >> r & 1);
      used |= 1 << r;
      x.to = reg[to] = r;
    }
    // The moves at the end of a turn that bring values back to their home registers, ordered so that none overwrites a
    // value that is still to be moved; a cycle is broken through CO.
    for (int left = 1; left;) {
      int any = left = 0;
      for (int v = ME; v < ALL; v++)
        if (home[v] && home[v] != reg[v]) {
          int held = 0;
          left = v;
          for (int u = ME; u < ALL; u++) held |= home[u] && reg[u] == home[v];
          if (!held) mv[nm][0] = home[v], mv[nm++][1] = reg[v], reg[v] = home[v], any = 1;
        }
      if (left && !any) mv[nm][0] = CO, mv[nm++][1] = reg[left], reg[left] = CO;
    }
  }
};

constexpr Plan PLAN;  // the schedule that run() unrolls

// Aligns one strip (Job): fills the cells from J.out on and the masks from J.mk on; the main loop ends when the mask
// pointer reaches J.end, and the closing turns still write behind it. A turn of the loop works on several panels (four
// rows of cells each) at once: the shared products M of the next one, the products A and B and the scores of this one,
// and the alignment steps of the panels before, placed between the dot products as PLAN says. In the native build the
// vectors lie in fixed registers and the compiler is held to general registers.
static __attribute__((noipa, BD_T)) void run(Job& J) {
  // q: planes of the rows; x, le: first column and its letter; col, cn: aligned line of the columns of this and of the
  // next panel; in: floors and feed; ahead, turn: memory that is fetched ahead.
  cp q = J.q - 16, x = J.col, le = J.le, col, cn = (cp)((long)x & -64), ahead = J.ahead, in = J.in,
     turn = ahead + (NG + 1) * J.ald;
  const long ald = J.ald;
  char *o = J.out, *mk = J.mk, *const t = J.sc + 64, *const end = J.end;
  uint64_t let;
  static_assert(PLAN.fits, "registers");
  // Mask of the 32-bit lanes of an aligned 64-byte line that lie before address x.
  auto some = [](cp x) __attribute__((always_inline, BD_T)) { return (1u << ((long)x >> 2 & 15)) - 1; };
  // One turn. how: bits 1 << Of that say which steps and dot products run (all in the main loop, fewer at both ends).
  auto panel = BD_F(how) {
    constexpr bool dots = how >> THIS & 1, on = how >> NEXT & 1;
    if constexpr (dots) {
      col = cn;
      next();
    }
    if constexpr (dots && on) {
      cn = (cp)((long)(x + 16) & -64);
      mask<2>(some(x + 16));
    }
    rep<TURN / 8>(BD_F(u) {
      // A unit: eight dot products with one plane, of kind A, B or M (shared). at, pl: offset of the plane in the rows
      // and in the columns; M takes the rows of the next panel.
      constexpr int c = UNIT[u] == 'A'   ? 0
                        : UNIT[u] == 'B' ? 1
                                         : 2,
                    g = c < 2 ? NG + 2 * plane(u) + c : plane(u), at = g * QL + (c < 2 ? 0 : 16), pl = g * PL;
      rep<8>(BD_F(i) {
        // when: place of this dot product in the turn; k: row of cells; sum: the register that gathers it.
        constexpr int when = 8 * u + i, k = i / 2, sum = 4 * k + 2 * (c == 1) + i % 2;
        // The steps that stand before this dot product.
        rep<PLAN.first[when + 1] - PLAN.first[when]>(BD_F(j) {
          constexpr Step y = PLAN.s[PLAN.first[when] + j];
          constexpr int d = y.to, a = y.a, b = y.b, what = how >> y.of & 1 ? y.what : -1;
          const cp p = y.in == SCORE ? t : in;
          if constexpr (what == LD && y.in == SCORE) ld<d, b>(p);
          if constexpr (what == LD && y.in == KV) fixed<d>((cp)K + b);
          // pack index for this offset of x in its line
          if constexpr (what == LD && y.in == INDEX) fixed<d>((cp)K[PACK] + 16 * ((long)x & 63));
          if constexpr (what == LD && y.in == LETTER) ld<d, b>(le);
          if constexpr (what == ST) st<a, b>(y.in == CELL ? o : t);
          if constexpr (what == ADD) add<d, a, b>();
          if constexpr (what == LESS) sub<d, a, b>();
          if constexpr (what == MAXZ) maxz<d, a, b>();  // the lanes over LASTL open no gap
          if constexpr (what == MAX1) max1<d, b>();
          if constexpr (what == MAX) max<d, a, b>();
          if constexpr (what == PERM) perm<d, a, b>();
          if constexpr (what == ADDM) addm<d, a, b>(p);
          if constexpr (what == MAXM) maxm<d, a, b>(p);
          if constexpr (what == BACK) down<d, a>();
          if constexpr (what == SHL) shl<d, a, b>();
          if constexpr (what == SHR) shr<d, a, b>();
          if constexpr (what == WORD) word<d, a, b>();
          if constexpr (what == HALF) half<d, a, b>();
          if constexpr (what == MORE) more<d, a, b>();
          if constexpr (what == STK) stk<a, b>(mk);
          if constexpr (what == JOIN) pack<d, a>();
          if constexpr (what == MOV) mov<d, a>();
          // Start values of the sums of A, from plane NP of the columns of the next panel.
          if constexpr (what == START) {
            ld<d, NP * PL + b>(cn);
            if constexpr (!b) ld2<d, NP * PL + 128>(cn);
          }
          // Letter table of a residue of the rows: let holds four offsets into TAB, 16 bits each.
          if constexpr (what == TABLE) {
            let = b % 4 ? let >> 16 : *(const uint64_t*)(q + (NP + 1) * QL + 2 * b);
            fixed<d>((cp)TAB + 8 * (uint8_t)let);
          }
        });
        // Fetches ahead one cache line of each of NG + 1 planes, ald bytes apart, then goes on to the next line.
        if constexpr (dots && !i && u % 4 == 1) {
          X86(asm volatile("prefetchnta (%0)" ::"r"(ahead)), line_ahead(ahead));
          ahead += ald;
          if (u % 12 == 9 && ahead == turn) turn += 64, ahead = turn - (NG + 1) * ald;
        }
        if constexpr (c < 2 ? dots : on) {
          // The columns from x on lie in three aligned lines a, b, c of a plane. Loaded are b, and a with the first
          // words of c in the lanes before x.
          auto cols = BD_F(z) {
            const cp y = c < 2 ? col : cn;
            ld<C0, z>(y);
            if constexpr (c < 2) ld5<C0, z + 128>(y);
            else ld2<C0, z + 128>(y);
            ld<C0 + 1, z + 64>(y);
          };
          // At the first dot product the sums of A hold what A and B share; those of B start from it plus plane NP + 1
          // of the columns.
          if constexpr (!when)
            cols(Num<(NP + 1) * PL>()),
                rep<8>(BD_F(r) { add32<r / 2 * 4 + r % 2 + 2, r / 2 * 4 + r % 2, C0 + r % 2>(); });
          if constexpr (!i) cols(Num<pl>());
          if constexpr (i % 2 == 0) bc<CO, at + 4 * k>(q);
          dp<sum, CO, C0 + i % 2>();
        }
      });
    });
    // End of the turn: values go back to their home registers, and the outputs and the feed move on by a panel.
    if constexpr (how >> NOW & 1) {
      rep<PLAN.nm>(BD_F(j) { mov<PLAN.mv[j][0], PLAN.mv[j][1]>(); });
      o += 4 * ROW;
      mk += 16;
      in += 256;
    }
    if constexpr (dots) x += 16, le += 8;
    q += 16;
  };
  // Masks: k1 lanes 0 .. LASTL, k4 all but lane 0, k2 the lanes of some() (next() copies it to k5).
  mask<1>((2u << LASTL) - 1);
  mask<4>(~1u);
  mask<2>(some(x));
  // Start: the shared products of the first panel.
  panel(Num<1 << NEXT>());
  // All carried values start from the vector before the first floors: before the first panel lie four rows of padding.
  ld<CO, -64>(in);
  rep<11 - HELD>(BD_F(j) { mov<PLAN.pool[j], CO>(); });
  // Constants held in registers: GO = K[OPEN], U1 = K[UP] (index one lane up), I4 = K[P4] (index of a prefix step).
  rep<2 + HELD>(BD_F(j) { fixed<GO - j>((cp)K[j ? j - 1 : OPEN]); });
  while (mk != end) {
    // The jump to the next instruction changes no result; it lets the loop body be held once in the op cache.
    X86(asm volatile("jmp 1f\n1:"), (void)0);
    panel(Num<15>());
  }
  // End: the turns that finish the panels under way.
  panel(Num<7>());
  panel(Num<3>());
  panel(Num<1 << OLD>());
}

// Three products for four (Winograd 1980, Arithmetic Complexity of Computations, SIAM: F(2, 2)): with the rows u, v and
// the columns a, b, c of a cell, A = u a + v b = (u + v) b + u (a - b) and B = u b + v c = (u + v) b + v (c - b).
// Writes the residues [i0, i1) of c in twos, a 32-bit word in each plane, planes QL bytes apart: u + v; 2u and 2v; the
// term added to their scores; the offsets of their letter tables. Residues outside c.lo .. c.hi are padding; i0 is a
// multiple of 16.
static void rows(const ChCache& c, int i0, int i1, char* q) {
  const V mid = _mm512_set1_epi8(64), low = _mm512_set1_epi32(PADX),
          pad = _mm512_set1_epi32(ZERO / 2 | PADX),
          two = vadd(lanes(), lanes()),
          even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
          odd = _mm512_add_epi32(even, _mm512_set1_epi32(1)),
          gb = _mm512_set1_epi32(2 * g_b - (1 << (SH - 2)) - ((2048 + g_top) << (SH - 1)));
  const int lo = c.lo, hi = c.hi;
  const long ld = c.ld;
  cp z0 = c.z + 4 * i0;
  for (int i = i0; i < i1; i += 32, q += 64, z0 += 128) {
    // k: which of the 32 residues from i on lie in [lo, hi); the others read as the middle byte 64 and the padding
    // term.
    const uint32_t k = _bzhi_u32(~0ull << std::clamp(lo - i, 0, 32), std::clamp(hi - i, 0, 32));
    const __mmask16 k0 = k, k1 = k >> 16;
    cp z = z0;
    V t = gb, w0;
#pragma GCC unroll 16
    for (int g = 0; g < NG; g++, z += ld) {
      const V x = _mm512_mask_load_epi32(mid, k0, z), y = _mm512_mask_load_epi32(mid, k1, z + 64),
              u = _mm512_permutex2var_epi32(x, even, y), v = _mm512_permutex2var_epi32(x, odd, y),
              w = _mm512_add_epi8(u, v);
      if (!g) w0 = w;
      else ::st(q + g * QL, w);
      ::st(q + (NG + 2 * g) * QL, _mm512_add_epi8(u, u));
      ::st(q + (NG + 2 * g + 1) * QL, _mm512_add_epi8(v, v));
      t = _mm512_dpbusd_epi32(t, w, mid);  // 64 (u + v): makes up for the 64 taken off b in planes()
    }
    // The last plane holds a word a residue: low bits (PADX) the letter, above them the term of the residue. t becomes
    // the term of the two rows together.
    const V x = _mm512_mask_load_epi32(pad, k0, z), y = _mm512_mask_load_epi32(pad, k1, z + 64),
            u = _mm512_andnot_si512(low, x), v = _mm512_andnot_si512(low, y);
    t = _mm512_srai_epi32(_mm512_add_epi32(t, _mm512_add_epi32(_mm512_permutex2var_epi32(u, even, v),
                                                               _mm512_permutex2var_epi32(u, odd, v))),
                          SH - 1);
    // The term (at least -127), negated and doubled, goes into the first byte of each word of plane 0, which is empty
    // (enc.cpp); the dot product takes it times -128.
    ::st(q, _mm512_mask_sub_epi8(w0, 0x1111111111111111, _mm512_setzero_si512(),
                                 _mm512_slli_epi32(_mm512_max_epi32(t, _mm512_set1_epi32(-127)), 1)));
    // Letters of the residues times 8, a 16-bit word each; run() reads TAB at 8 times this value.
    ::st(q + (NP + 1) * QL, _mm512_slli_epi16(_mm512_and_si512(_mm512_permutex2var_epi16(x, two, y), all16(PADX)), 3));
  }
}

// The columns of one chain in planes, PL bytes apart: 2 (b - 64); a - b and c - b; the start of the sums of A; what
// those of B add to it; the letters. A 64-byte line holds 32 columns, counted from c0 (a multiple of 32); a line is
// written when a strip first needs it.
struct Cols {
  alignas(64) char z[(NP + 3) * PL];
  const ChCache* of;  // the chain whose columns are held
  int c0;  // first column held
  uint64_t have, pads;  // bit n: line n is written; it holds padding only
};

// Writes the lines of Cols::z (at to) named by the bits of todo, line n being the columns from c0 + 32 n on, from chain
// c. Columns outside c.lo .. c.hi are padding.
static void planes(const ChCache& c, int c0, uint64_t todo, char* to) {
  const V mid = _mm512_set1_epi8(64),
          even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30),
          odd = _mm512_add_epi32(even, _mm512_set1_epi32(1)), low = _mm512_set1_epi32(PADX),
          pad = _mm512_set1_epi32(ZERO / 2 | PADX);
  const long ld = c.ld;
  for (; todo; todo &= todo - 1) {
    const int j = c0 + 32 * _tzcnt_u64(todo);
    char *o = to + 2 * (j - c0), *le = to + (NP + 2) * PL + (j - c0);
    // 33 columns are read: the last cell of the line needs the first column behind it.
    const uint64_t k = _bzhi_u64(~0ull << std::clamp(c.lo - j, 0, 33), std::clamp(c.hi - j, 0, 33));
    const __mmask16 k0 = k, k1 = k >> 16, k2 = k >> 32;
    cp z = c.z + 4 * j;
    for (int g = 0; g < NG; g++, z += ld) {
      // a: the even columns 2c, b: the odd ones 2c + 1; column 2c + 2 is a moved by one lane.
      const V x = _mm512_mask_load_epi32(mid, k0, z), y = _mm512_mask_load_epi32(mid, k1, z + 64),
              a = _mm512_permutex2var_epi32(x, even, y), b = _mm512_permutex2var_epi32(x, odd, y);
      ::st(o + g * PL,
           _mm512_xor_si512(_mm512_add_epi8(b, b), _mm512_set1_epi32(!g ? 0x80808000 : 0x80808080)));
      ::st(o + (NG + 2 * g) * PL, _mm512_sub_epi8(a, b));
      ::st(o + (NG + 2 * g + 1) * PL,
           _mm512_sub_epi8(_mm512_alignr_epi32(_mm512_mask_load_epi32(mid, k2, z + 128), a, 1), b));
    }
    const V x = _mm512_mask_load_epi32(pad, k0, z), y = _mm512_mask_load_epi32(pad, k1, z + 64),
            u = _mm512_andnot_si512(low, x), v = _mm512_andnot_si512(low, y), a = _mm512_permutex2var_epi32(u, even, v),
            n = _mm512_alignr_epi32(_mm512_andnot_si512(low, _mm512_mask_load_epi32(pad, k2, z + 128)), a, 1);
    // Start of the sums of A: twice the terms of the columns a and b, plus a constant.
    ::st(o + NP * PL, _mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(_mm512_permutex2var_epi32(u, odd, v), a), 1),
                                       _mm512_set1_epi32(((2048 + g_top - 2 * (MID + PADS)) << SH) + (1 << (SH - 1)))));
    // What B adds to that: twice the term of column 2c + 2 less that of column 2c.
    ::st(o + (NP + 1) * PL, _mm512_slli_epi32(_mm512_sub_epi32(n, a), 1));
    // Letters, a byte a column: the low bits (PADX) of the last plane, inverted.
    _mm_storeu_si128((__m128i*)le, _mm512_cvtepi32_epi8(_mm512_andnot_si512(x, low)));
    _mm_storeu_si128((__m128i*)le + 1, _mm512_cvtepi32_epi8(_mm512_andnot_si512(y, low)));
  }
}

#if SS_V3
static void init2();  // set-up of the 256-bit form (band2.h)
#endif
// Number of rows of the floor table that have been filled so far (one counter for each lane order).
template <bool TWO> static int g_made;

// Fills the floor table f up to row n + 64 (at most NF). Row u, lane i holds BASE + g_ge * (4 u + 2 i + 1), the lowest
// gap value of that cell. Rows are made when first asked for; with several threads init() makes all of them. TWO: lane
// order of band2.h, even lanes first, then odd ones.
template <bool TWO> static __attribute__((noinline, cold)) void floors(uint16_t (*f)[LN], int n) {
  for (int& u = g_made<TWO>; u < std::min<int>(n + 64, NF); u++)
    for (int i = 0; i < LN; i++) f[u][i] = BASE + g_ge * (4 * u + 2 * (TWO ? 2 * i % LN + 2 * i / LN : i) + 1);
}

// Reads the settings of the band and builds the constant vectors K, the table of letter scores TAB and the floors. Runs
// once, on one thread.
static void init() {
  g_w = (int)P("bd.w", 12);  // diagonals searched beyond those of the seeds
  g_cut = (int)P("bd.cut", 48);  // rows searched beyond the seeds
  g_by = (int)P("bd.by", 10);  // residues needed on both sides of an insert (spans)
  g_trim = (int)P("bd.in", 0);  // rows of the strips other than the first beyond the seeds
  g_tf = (int)P("bd.tf", 4);  // share of the seeds' span, in 64ths, taken off g_trim
  g_unit = G.escale * (2 << SH);  // DP units per step of the 16-bit cell scores
  // Cost of one residue of a gap between cells (at least one step), and of opening a gap, both in steps of g_unit.
  g_ge = std::max(1, (int)std::lrintf(P("bd.ge", 1) / g_unit));
  g_go = std::max(0, (int)std::lrintf(P("bd.go", 10) / g_unit) - g_ge);
  // Constant added to the dot product of a pair before the shift: the score offset, the tilt of a pair (2 g_ge), MID,
  // and half a step so that the shift rounds to nearest.
  g_b = (int)std::lrint((G.eoff + ALN.off) / (4 * G.escale)) + ((2 * g_ge + MID) << (SH - 1)) + (1 << (SH - 2));
  // The largest value that the term of a row of cells can take when it travels in the spare byte of the first plane.
  g_top = ((2 * g_b + (127 * std::abs(G.xq[G.dz + 1]) + ZREST) / 2 + 64 * NG * 4) >> (SH - 1)) - 2048;
  // One pass over the lanes. TAB[a][x ^ PADX]: what the letters a (row) and x (column) add to a pair, from the columns
  // of G.xq and G.xt that letters alone fill (dz + 2 on), shifted to score steps and offset by PADS. Column codes x >=
  // NAA get a further PADS; the row of the padding letter PADX is row 0 plus PADS.
  for (int a = 0; a < LN; a++) {
    for (int x = 0; x < LN; x++) {
      int v = 1 << SH;
      for (int k = G.dz + 2; k < G.xs && a < NAA && x < NAA; k++) v += G.xq[G.xs * a + k] * G.xt[G.xs * x + k];
      TAB[a][x ^ PADX] = a == PADX ? TAB[0][x ^ PADX] + PADS : PADS + (x < NAA ? v >> (SH + 1) : (int)PADS);
    }
    // Index vectors: UP, DOWN move values by one lane; P4, P5 are the steps of the prefix maximum over eights
    // and sixteens of lanes; OPEN is the gap opening in every lane.
    K[UP][a] = std::min(a + 1, LN - 1);
    K[DOWN][a] = std::max(a - 1, 0);
    K[P4][a] = a & 8 ? (a & 24) - 1 : a;
    K[P5][a] = a & 16 ? 15 : a;
    K[OPEN][a] = g_go;
    // PACK + u: byte indices that take the two middle bytes of each 32-bit sum, rotated by u lanes.
    for (int u = 0; u < P3 - PACK; u++) K[PACK + u][a] = (4 * ((a + u) % LN) + 1) * 0x101 + 0x100;
  }
  g_made<false> = 0;
  if (G.nthreads > 1) floors<false>(FL, NF);
#if SS_V3
  init2();
#endif
}

// One strip of the band: n rows of cells from residue r0 of A on, on the diagonals d0 .. d0 + 57.
struct Strip {
  char *cells, *mk;  // row 0 of the stored cells and of the traceback masks
  // tilt: the gap-extension term added to row 0, lane 0. from: the word of a row of the strip before that feeds this
  // strip, taken lag rows further up.
  int r0, n, d0, tilt, from, lag;

  const uint16_t* row(long y) const { return (const uint16_t*)(cells + y * ROW); }
};

enum { RW = ROW / 2 };  // 16-bit words in a row of cells

// Number of strips for a band from diagonal d1 to d2 with g_w diagonals to spare on each side; *by gets the step in
// diagonals from strip to strip. If more than MOST would be needed, two strips are used, round the two ends only.
inline int strips(int d1, int d2, int* by = nullptr) {
  const int d = std::abs(d2 - d1), n = 1 + (std::max(0, d + 2 * g_w - STRIP - 2) + BY - 1) / BY;
  if (by) *by = n > MOST ? (d - NEAR) & ~1 : BY;
  return n > MOST ? 2 : n;
}

// True if residues s .. e of a chain, d of which have no partner, step over the likely insert q: it lies more than g_by
// residues inside the stretch and is shorter than 2 d.
inline bool spans(const Skip& q, int s, int e, int d) { return s + g_by < q.c && e - g_by > q.d && 2 * d > q.d - q.c; }

// True if the hit (sa .. ea in A, sb .. eb in B) steps over a likely insert of the chain with the surplus residues: d >
// 0 means A has d more than B, otherwise B has -d more.
static bool over(const ChCache& A, const ChCache& B, int sa, int ea, int sb, int eb, int d) {
  const ChCache& h = d > 0 ? A : B;
  const int s = d > 0 ? sa : sb, e = d > 0 ? ea : eb;
  for (int x = 0; x < h.nins; x++)
    if (spans(h.ins[x], s, e, std::abs(d))) return true;
  return false;
}

// Traceback from the best cell: strip s (S is the first strip), lane a, one of the four rows from y on; down: the
// strips run towards lower diagonals. Blocks are written backwards, ending before blk[nb]; pointers to blocks with free
// residues behind them in both chains are appended at `at`. sw gets the score in steps. Returns the index of the first
// block, or -1 on failure. Each step depends on the one before, so branches on cell values are avoided: one test serves
// 4 rows of a gap or 32 rows of a block.
static __attribute__((noinline)) int back(const Strip* S, const Strip* s, int best, long y, long a, bool down, Blk* blk,
                                          int nb, int& sw, Blk**& at) {
  const int ge = g_ge;
  long h;  // half of the cell: 0 = A, 1 = B
  unsigned g;  // gap value that is being traced
  // Find which of the four rows holds the best value and in which half; sw starts with the gap opening added back.
  {
    const uint16_t* p = s->row(y) + LN + a;
    const int v = best + s->tilt + ge * (4 * y + 2 * a + 1);
    const long n0 = p[0] != v, n1 = n0 & (p[RW] != v + 4 * ge);
    y += n0 + n1 + (n1 & (p[2 * RW] != v + 8 * ge));
    h = s->row(y)[a] != best + s->tilt + ge * (4 * y + 2 * a + 1);
    sw = best + g_go + ge * !h;
  }
  // The first lane of the B half of a row of cells that holds the wanted value (32 if none).
  auto first = [](const uint16_t* c, V want) -> long {
    return _tzcnt_u32(mask_bits32(_mm512_cmpeq_epi16_mask(::ld((cp)(c + LN)), want)));
  };
  for (;;) {
    const long y1 = y;
    const V bit = _mm512_set1_epi32(1 << a);
    // Scan the masks backwards, 32 rows a test, for the nearest row whose bit of lane a is set (the block was entered
    // from a gap there). Both halves are tested and one is chosen without a branch, since h arrives late.
    for (cp c = s->mk + 4 * y - 128;; c -= 128, y -= 32) {
      auto t = [&](int x) { return _mm512_test_epi32_mask(_mm512_loadu_si512(c + x), bit); };
      uint32_t m = mask_bits32(_mm512_kunpackw(t(64), t(0))), n = mask_bits32(_mm512_kunpackw(t(MB + 64), t(MB)));
      X86(asm("test %2, %2\n cmovnz %1, %0" : "+r"(m) : "r"(n), "r"(h) : "cc"), m = h ? n : m);
      if (__builtin_expect(m != 0, 1)) {
        y -= 1 + _lzcnt_u32(m);
        break;
      }
      if (y < 32) return -1;
    }
    if (y < 0 || !nb) return -1;  // safety check, not expected to happen
    const long r = s->r0 + 2 * y;
    const uint16_t* row;
    const long c = r + s->d0 + 2 * a + h, n = 2 * (y1 - y + 1);
    // Note the new block for mend() if the block after it leaves room in both chains; the pointer advances branch-free.
    *at = blk + nb - 1;
    at += (blk[nb].a > r + n) & (blk[nb].b > c + n);
    blk[--nb] = Blk{(uint16_t)r, (uint16_t)c, (uint16_t)n};
    // The gap value from which the block started, in the row of cells before it.
    const uint16_t* p = s->row(--y) + a + LN * h;
    g = *p;
    asm("" : "+r"(p));
    const V want = all16(*p);  // read again from memory so that the load broadcasts it
    // A value at or under the floor of its cell: the local alignment starts with this block.
    if (const int z = g - s->tilt - ge * (4 * y + 2 * a + h); z <= 0) {
      sw -= z;
      return nb;
    }
    // Find the cell that opened the gap g: go up the column (one row back, one lane up) while the value is still there,
    // then take the first lane of that row which holds g.
    for (row = s->row(y);;) {
      long b = 0, t;
      const uint16_t* own = row + a + LN * h;
      // Four rows at once: b counts the cells up the column that still hold at least g; the first lane is looked up in
      // all four rows and the one for b chosen by conditional moves.
      if (__builtin_expect(a < LN - 4, 1)) {
#pragma GCC unroll 4
        for (int j = 1; j < 5; j++)
          X86(asm("cmpw %w2, %1\n sbb $-1, %0"
                  : "+r"(b)
                  : "m"(own[j - j * RW]), "r"(g)),
              b += own[j - j * RW] >= (uint16_t)g);
        long t0 = first(row, want), t1 = first(row - RW, want), t2 = first(row - 2 * RW, want),
             t3 = first(row - 3 * RW, want);
        X86(asm("test $1, %4\n cmovnz %1, %0\n cmovnz %3, %2\n test $2, %4\n cmovnz %2, %0"
                : "+&r"(t0), "+&r"(t1), "+&r"(t2)
                : "r"(t3), "r"(b)),
            t0 = b & 2   ? b & 1 ? t3 : t2
                 : b & 1 ? t1
                         : t0);
        t = t0;
        a += b;
        y -= b;
        row -= b * RW;
        if (__builtin_expect(b == 4, 0)) continue;
        // Near the last lanes: one row at a time.
      } else if (const long v = a < LN - 1; own[v - RW] == g) {
        y--;
        row -= RW;
        a += v;
        continue;
      } else t = first(row, want);
      // The gap may have been fed by the strip before: if the feeding word there holds g, go on in that strip.
      if (s != S) {
        const Strip* e = s - 1;
        const long z = y + ((s->r0 - e->r0) >> 1) - s->lag,
                   in = (2 * a + h > (down ? STRIP : 0)) & (z >= 0) & (z < e->n);
        if (in & (e->row(z & -in)[s->from] == g)) {
          a = s->from - LN;
          h = 1;
          s = e;
          row = s->row(y = z);
          continue;
        }
      }
      a = std::min(a, t);
      h = row[a] != g;
      break;
    }
  }
}

// Cells begin at even rows, so a gap often swallows a pair too many. For each listed block (at .. end) the pair just
// behind it and the pair just before the next block are scored alone and added to their blocks if the score is
// positive. Returns the gain in score steps.
static __attribute__((noinline)) int mend(const ChCache& A, const ChCache& B, Blk** at, Blk** end) {
  const long la = A.ld, lb = B.ld;
  int sw = 0;
  for (; at != end; at++) {
    Blk &u = **at, &v = (&u)[1];
    const long i0 = u.a + u.n, j0 = u.b + u.n, i1 = v.a - 1, j1 = v.b - 1;
    __m128i d0 = _mm_setzero_si128(), d1 = d0;
    cp p = A.z, q = B.z;
    // Adds the byte dot product of one plane word of residue i of A and residue j of B to d.
    auto dp = [&](__m128i& d, long i, long j) {
      const __m128i x = _mm_loadu_si32(p + 4 * i);
#if SS_NATIVE
      asm("vpdpbusd %2%{1to4%},%1,%0" : "+v"(d) : "v"(x), "m"(((const int32_t*)q)[j]));
#else
      d = _mm_dpbusd_epi32(d, x, _mm_loadu_si32(q + 4 * j));
#endif
    };
#pragma GCC unroll 16
    for (int g = 0; g < NG; g++, p += la, q += lb) {
      asm("" : "+r"(p), "+r"(q));
      dp(d0, i0, j0);
      dp(d1, i1, j1);
    }
    // The score of a single pair: dot product, the terms of both residues from the plane behind the last, g_b, shifted
    // to score steps, plus the letter score from TAB (the low bits of the terms hold the letters).
    auto score = [&](__m128i d, long i, long j) {
      const int a = ((const int32_t*)p)[i], b = ((const int32_t*)q)[j];
      return ((_mm_cvtsi128_si32(d) + (a & ~PADX) + (b & ~PADX) + g_b) >> (SH - 1)) - MID - PADS +
             TAB[a & PADX][~b & PADX];
    };
    // one = -1: room for one pair only, the better is taken
    const int s0 = score(d0, i0, j0), s1 = score(d1, i1, j1), one = -((i1 == i0) | (j1 == j0));
    const int x = s0 > std::max(0, s1 & one), y = s1 > std::max(0, (s0 - 1) & one);
    // The fields are stored one by one; the barrier keeps the compiler from merging the stores.
    auto put = [](uint16_t& w, int x) {
      w += x;
      asm("" ::: "memory");
    };
    sw += (s0 & -x) + (s1 & -y);
    put(u.n, x);
    put(v.a, -y);
    put(v.b, -y);
    put(v.n, y);
  }
  return sw;
}
#if SS_V3
#include "band2.h"
#endif
// Banded local alignment of A (rows) and B (columns). Rows alo .. ahi of A are searched; strips after the first start
// at in0, strips before the last end at in1. d1, d2: diagonals (b - a) of the first and the last seed. N, from: chain
// and first row of the next pair, fetched ahead. Returns 1 with the hit in out (blocks live in thread scratch until the
// next call), 0 if nothing scores, -1 if the pair does not fit the band and is left to the whole search.
static int align(const ChCache& A, const ChCache& B, int alo, int ahi, int in0, int in1, int d1, int d2,
                 const ChCache& N, int from, AlnHit& out) {
  // Working memory of a thread: the planes of the rows, the job of the kernel, and two sets of column planes.
  struct Own {
    alignas(64) char q[64 + (NP + 2) * QL];
    Job J;
    Cols col[2];
  };

  Own* own = (Own*)OWN[0];
  static thread_local Buf bc_, bi, bb, bm;
  int by;
  // ns strips, by diagonals apart; low: the lowest diagonal (even), so that the band is centred on d1 and d2; blo, bhi:
  // the columns of B that the band can reach.
  const int ge = g_ge, ns = strips(d1, d2, &by), low = ((d1 + d2 - (ns - 1) * by - STRIP + 1) >> 2) * 2,
            blo = std::max<int>(B.lo, alo + d1), bhi = std::min<int>(B.hi, ahi + d2);
  if (by != BY)
    limit_note("room", "% bands were too wide: only the strips round their first and last seeds were searched");
  Strip S[MOST];
  int m = 0, c0 = 1 << 30, c1 = 0, i0 = 1 << 30, i1 = 0;
  size_t room = 0;
  // Lay out the strips in the direction from the first seed to the last, and collect the ranges of columns (c0, c1) and
  // rows (i0, i1) and the bytes of cells that they need.
  for (int b = 0; b < ns; b++) {
    Strip& s = S[m];
    const int u = d2 < d1 ? ns - 1 - b : b;
    s.d0 = low + u * by;
    s.r0 = std::max(b ? in0 : alo, blo - s.d0 - STRIP - 1) & ~3;  // first row, a multiple of 4
    s.n = std::min(b < ns - 1 ? in1 : ahi, bhi - s.d0) - s.r0;
    s.tilt = ge * (2 * s.r0 + u * by);
    // A strip is fed by its neighbour: empty strips are skipped before the first real one, and end the chain after it.
    if (s.n < 4) {
      if (m) break;
      continue;
    }
    s.n = (s.n + 7) >> 3 << 2;  // residues to rows of cells, rounded up to a multiple of 4
    c0 = std::min(c0, s.r0 + s.d0);
    c1 = std::max(c1, s.r0 + s.d0 + 2 * s.n + STRIP + 1);
    i0 = std::min(i0, s.r0);
    i1 = std::max(i1, s.r0 + 2 * s.n);
    room += (size_t)(s.n + 8) * ROW;
    m++;
  }
  if (!m) return 0;
  // left: the highest score that cannot overflow 16 bits once base, tilt and the largest step are added. q0, nq: first
  // row (multiple of 16) and number of rows whose planes are made.
  const int left = 65535 - BASE - JUMP - g_go - ge * (2 * (i1 - i0) + (ns - 1) * by + STRIP + 84), q0 = i0 & ~15,
            nq = i1 - q0 + 32;
  // f0: the row of FL at which the floors of the first strip start; lift is added to every tilt so that they agree.
  const int f0 = (S->tilt / ge - 2 * i0 + 3) >> 2, lift = BASE + ge * (4 * f0 + 32) - S->tilt;
  if (left < 4096 || room > (MB / 4 - 128) * ROW || f0 + S->n + 12 > NF || 2 * nq + 64 > QL) return -1;
#if SS_V3
  // The 256-bit form takes the pair where it is enabled and the pair fits it.
  if (g_two && c1 - c0 + UNIT2 <= CAP2 && fits(A, B))
    return align2(A, B, S, m, c0, c1, i0, i1, by, d2 < d1, f0, lift, left, room, N, from, out);
#endif
  if (f0 + S->n + 12 > g_made<false>) floors<false>(FL, f0 + S->n + 12);
  if (!own) {
    OWN[0] = own = (Own*)page_of(sizeof(Own));
    for (Cols& c : own->col) c.of = nullptr, c.pads = 0;
  }
  Own& w = *own;
  Job& J = w.J;
  // Chains with top < 0 use the second set of columns, which is never reused for a later pair.
  Cols* held = w.col + (B.top < 0);
  asm("" : "+r"(held));
  Cols& C = *held;  // the barrier keeps the flag from being reloaded wider than stored
  if (c1 - c0 + 32 > CAP) return -1;  // the columns must fit the window in any case
  // Keep the column planes of the pair before if they belong to the same B and their window covers c0 .. c1; otherwise
  // start a new window (the whole chain if it fits).
  if (C.of != &B || c0 < C.c0 || c1 > C.c0 + CAP) {
    C.of = B.top < 0 ? nullptr : &B;
    C.c0 = (B.hi - B.lo + 192 <= CAP ? B.lo - 64 : c0) & ~31;
    C.have = 0;
  }
  // Bit mask of the lines of 32 columns that cover columns x .. y - 1 of the window.
  auto lines = [&](int x, int y) {
    return _bzhi_u64(~0ull << (std::max(x - C.c0, 0) >> 5), std::min((y - C.c0 + 31) >> 5, 64));
  };
  uint64_t need = 0;
  const uint64_t real = lines(B.lo - 1, B.hi);
  for (int b = 0; b < m; b++) need |= lines(S[b].r0 + S[b].d0, S[b].r0 + S[b].d0 + 2 * S[b].n + STRIP + 1);
  // Build only the lines that are needed and not held; a line outside the chain that already holds padding stays.
  if (const uint64_t todo = need & ~C.have & (real | ~C.pads))
    planes(B, C.c0, todo, C.z), C.pads = (C.pads | todo) & ~(todo & real);
  C.have |= need;
  char* const q = w.q + 64;
  rows(A, q0, i1, q);
  char* cells = bc_.get<char>(room);
  char* mk = bm.get<char>(2 * MB) + 256;
  int best = 0, bs = 0, y0 = 0, a0 = 0;
  J.ahead = N.z + (4 * from & ~63);
  J.ald = N.ld;
  // Run the strips in turn. Each has eight rows of cells and some mask words in front of its row 0.
  for (int b = 0; b < m; b++) {
    Strip& s = S[b];
    s.tilt += lift;
    J.out = cells + 4 * ROW;
    s.cells = cells + 8 * ROW;
    cells += (size_t)(s.n + 8) * ROW;
    J.mk = mk + 16;
    s.mk = mk + 32;
    J.end = mk + 4 * s.n;
    mk += 4 * s.n + 32;
    J.q = q + 2 * (s.r0 - q0);
    J.col = C.z + 2 * (s.r0 + s.d0 - C.c0);
    J.le = C.z + (NP + 2) * PL + (s.r0 + s.d0 - C.c0);
    J.in = (cp)FL[f0 + 4];
    // rise: what the floor gains from one row of cells to the next; z0: the floors of row 0, lane by lane.
    const V rise = all16(4 * ge), z0 = vadd(_mm512_mullo_epi16(lanes(), all16(2 * ge)), all16(s.tilt + ge));
    // A later strip gets floors of its own: in the fed lanes, the maximum of the plain floor and the gap value that the
    // strip before hands on at the matching row.
    if (b) {
      const Strip& p = S[b - 1];
      s.from = LN + (d2 < d1 ? std::max(LASTL - by / 2, 0) : std::min<int>(by / 2, LASTL));
      const int r0 = ((p.r0 - s.r0) >> 1) + (s.lag = d2 < d1 ? std::max(0, by / 2 - LASTL) : 0);
      const __mmask32 fed = d2 < d1 ? ~0u << LASTL : ~0u;  // towards lower diagonals only the last lanes are fed
      char* in = bi.get<char>(64 * (s.n + 8));
      J.in = in + 256;
      V z = vadd(z0, all16(-32 * ge));
      for (int y = -8; y < s.n; y++, in += 64, z = vadd(z, rise)) {
        const bool on = y >= std::max(0, r0) && y < r0 + p.n;
        ::st(in, _mm512_mask_max_epu16(z, on ? fed : 0, z, all16(p.row(on ? y - r0 : 0)[s.from])));
      }
    }
    // the scores before the first panel are padding
    for (int r = 0; r < 8; r++) ::st(J.sc + 64 + 128 * r, all16(2 * PADS));
    run(J);
    V v = all16(0), z = vadd(z0, all16(12 * ge));
    const V r2 = vadd(rise, rise), r3 = vadd(r2, rise), r4 = vadd(r2, r2);
    V y = v, at = v;
    // The best value of each lane with the tilt removed, four rows of cells at a time, and the row where it first
    // occurs.
    for (cp c = s.cells + 64, e = c + s.n * ROW; c != e; c += 4 * ROW, y = vadd(y, all16(4)), z = vadd(z, r4)) {
      const V u = _mm512_max_epu16(_mm512_max_epu16(vadd(::ld(c), r3), vadd(::ld(c + ROW), r2)),
                                   _mm512_max_epu16(vadd(::ld(c + 2 * ROW), rise), ::ld(c + 3 * ROW)));
      const V t = _mm512_sub_epi16(u, z);
      at = _mm512_mask_mov_epi16(at, _mm512_cmpgt_epu16_mask(t, v), y);
      v = _mm512_max_epu16(v, t);
    }
    // Maximum over the lanes: fold to 128 bits, then the minimum of the complement.
    const __m256i x = _mm256_max_epu16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
    const int top = (uint16_t)~_mm_cvtsi128_si32(_mm_minpos_epu16(
        _mm_xor_si128(_mm_max_epu16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)), _mm_set1_epi32(-1))));
    if (top > best) {
      alignas(64) uint16_t o[LN];
      ::st((char*)o, at);
      best = top;
      bs = b;
      // first lane with the best value, its group of four rows
      y0 = o[a0 = __builtin_ctz(_mm512_cmpeq_epi16_mask(v, all16(top)))];
    }
  }
  if (!best) return 0;
  if (best > left) return -1;  // 16 bits may have overflowed
  // Room for at most nq / 3 blocks: the pointers for mend() first, then the blocks, filled from the end backwards.
  int sw, nb = nq / 3;
  Blk **const at = bb.get<Blk*>(2 * nb + 1), **to = at, *blk = (Blk*)(at + nb);
  const int end = nb;
  blk[nb] = Blk{};  // empty sentinel: no room behind the last block
  if ((nb = back(S, S + bs, best, y0, a0, d2 < d1, blk, end, sw, to)) < 0) return -1;
  blk += nb;
  nb = end - nb;
  const Blk& e = blk[nb - 1];
  // safety check, not expected to happen
  if (blk->a < A.lo || blk->b < B.lo || blk->b >= B.hi || e.a + e.n > A.hi || e.b + e.n > B.hi) return -1;
  sw += mend(A, B, at, to);
  out = AlnHit{sw * g_unit, blk, nb, 0};  // score converted to DP units
  return 1;
}
}

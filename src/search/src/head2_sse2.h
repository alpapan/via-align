// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// head2_sse2.h: the rows of head2.h for plain SSE2, byte for byte the same; part of head2_v3.h.
// All sums are exact, in 32 bits. Five taps over four residues (a tile) take eight products in place of twenty
// (Toom-Cook at 0, 1, -1, 2, -2, 1/2, -1/2 and infinity; Winograd 1980), which gives 360 times each sum. The weights of
// a column are doubled until all columns of a layer have the same shift.

namespace q {
S2_MORE
enum {
  H = 64,  // hidden columns
  W = H + 24,  // all columns
  MOST = 128,  // residues a batch
  TIMES = 360,
  UPTO = 45 * 256 - 1,  // 45 times a byte, with the largest remainder
  OVER = 11651  // 2^19 / 45, rounded up: exact for 0 .. UPTO
};

// Tables of 4 N columns. w: weights by point and pair of inputs; c: bias; f: factor of the letters, for even and for
// odd words; e: what a letter adds under each tap, columns k and k + 4 of eight side by side.
template <int N> struct alignas(64) Cols {
  int16_t w[8][16][N][8], e[5][OUTSIDE + 1][4][8];
  int32_t c[N][4];
  int16_t f[N][8];
};

// hid: the hidden columns; out: the first sixteen columns of a row, with u for the hidden numbers; z, ze: weights and
// start by letter of the last eight, which read the residue itself alone.
static struct Tabs {
  Cols<8> hid[2];
  Cols<4> out;
  alignas(64) int16_t u[H / 2][4][8], z[16][2][8];
  int32_t ze[32][16];
}* T;

// Scratch of a batch. d: the 32 inputs of the residues from -4 on; e: 64 x their letters; x: the eight forms of the
// inputs of a tile; m: the products of a tile; y: sums of the first sixteen columns. h: 45 times the hidden numbers,
// by tile, eight columns and residue; a bit of off is set for each pair of them that is zero.
struct alignas(64) Work {
  Q d[MOST + 8][4], x[MOST / 4][8][4], m[8][8], y[MOST][4], h[MOST / 4][8][4];
  uint16_t e[MOST + 8], off[MOST / 4][8];
};

#define H4_NEW(at, s) "movdqa " #at "(%[w]),%[" #s "]\n\tpmaddwd %[b],%[" #s "]\n\t"
#define H4_ADD(at, s) H4_NEW(at, t) "paddd %[t],%[" #s "]\n\t"
#define H4_TWO(F, at, k) "pshufd $85*" #k ",%[v],%[b]\n\t" F(at, a0) F(at + 16, a1)
#define H4_FOUR(F, at, k) H4_TWO(F, at, k) F(at + 32, a2) F(at + 48, a3)
#define H4_EIGHT(F, at, k) H4_FOUR(F, at, k) F(at + 64, a4) F(at + 80, a5) F(at + 96, a6) F(at + 112, a7)
#define H4_ON(by) "add $" #by ",%[w]\n\t"
#define H4_GET "movdqa (%[x]),%[v]\n\tadd $16,%[x]\n\t"
#define H4_X2(F) \
  H4_GET H4_TWO(F, -128, 0) H4_TWO(H4_ADD, -96, 1) H4_TWO(H4_ADD, -64, 2) H4_TWO(H4_ADD, -32, 3) H4_ON(128)
#define H4_X4(F) \
  H4_GET H4_FOUR(F, -128, 0) H4_FOUR(H4_ADD, -64, 1) H4_FOUR(H4_ADD, 0, 2) H4_FOUR(H4_ADD, 64, 3) H4_ON(256)
#define H4_X8(F)                                                \
  H4_GET H4_EIGHT(F, -128, 0) H4_EIGHT(H4_ADD, 0, 1) H4_ON(256) \
  H4_EIGHT(H4_ADD, -128, 2) H4_EIGHT(H4_ADD, 0, 3) H4_ON(256)
#define H4_LOOP(X) ".p2align 4\n1:\t" X(H4_ADD) "cmp %[e],%[x]\n\tjne 1b"
#define H4_A(c, k) [a##k] c(a[k])
#define H4_A2(c) H4_A(c, 0), H4_A(c, 1)
#define H4_A4(c) H4_A2(c), H4_A(c, 2), H4_A(c, 3)
#define H4_A8(c) H4_A4(c), H4_A(c, 4), H4_A(c, 5), H4_A(c, 6), H4_A(c, 7)
#define H4_ASM(text, sums)                                                       \
  asm(text                                                                       \
      : sums, [x] "+r"(x), [w] "+r"(w), [v] "=&x"(v), [b] "=&x"(b), [t] "=&x"(t) \
      : [e] "r"(end)                                                             \
      : "cc", "memory")

// Sums of products for 4 N columns in a: the words from x to end, two at a time, with the weights from w - 128 on.
// They begin at zero, for N = 2 at a. In assembly, as the compiler would spill them.
template <int N> H3 void sums(Q* a, const Q* x, const Q* end, const char*& w) {
  Q v, b, t;
  if constexpr (N == 8) H4_ASM(H4_X8(H4_NEW) H4_LOOP(H4_X8), H4_A8("=&x"));
  else if constexpr (N == 4) H4_ASM(H4_X4(H4_NEW) H4_LOOP(H4_X4), H4_A4("=&x"));
  else H4_ASM(H4_LOOP(H4_X2), H4_A2("+x"));
}

// The eight forms of the inputs of the tile whose taps read the residues d[0 .. 7].
H3 void forms(const Q (*d)[4], Q (*x)[4]) {
  for (int i = 0; i < 4; i++) {
    auto four = [](Q a) { return _mm_slli_epi16(a, 2); };
    auto by = [](Q a, int f) { return _mm_mullo_epi16(a, w16(f)); };
    auto three = [&](int k, Q* f) S128_M {
      const Q q = d[k + 2][i], a = sub16(d[k][i], q), b = sub16(d[k + 4][i], q);
      f[0] = sub16(four(add16(a, b)), by(q, 9));
      f[1] = add16(a, four(b));
      f[2] = add16(four(a), b);
    };
    Q e[3], o[3];
    three(1, o);
    three(2, e);
    o[1] = add16(o[1], o[1]);
    e[2] = add16(e[2], e[2]);
    for (int k = 0; k < 3; k++) x[2 * k][i] = add16(e[k], o[k]), x[2 * k + 1][i] = sub16(e[k], o[k]);
    x[6][i] = add16(four(sub16(d[0][i], d[6][i])), by(sub16(d[4][i], d[2][i]), 21));
    x[7][i] = add16(four(sub16(d[7][i], d[1][i])), by(sub16(d[3][i], d[5][i]), 21));
  }
}

// 360 times the sums of tile t: done(j, a, b) gets the columns 8 j .. 8 j + 7 of its four residues.
template <int N, class F> H3 void tile(const Cols<N>& z, Work& k, int t, F done) {
  const char* w = (const char*)z.w + 128;
#pragma GCC unroll 1
  for (int p = 0; p < 8; p++) {
    Q a[N];
    sums<N>(a, k.x[t][p], k.x[t][p + 1], w);
    for (int j = 0; j < N; j++) k.m[p][j] = a[j];
  }
  const char* e[8];
  for (int r = 0; r < 8; r++) e[r] = (const char*)z.e + k.e[4 * t + 2 + r];
#pragma GCC unroll 1
  for (int j = 0; j < N / 2; j++) {
    auto four = [&](int v, Q* y) S128_M {
      auto m = [&](int p) { return k.m[p][v]; };
      auto up = [](Q a, int n) { return _mm_slli_epi32(a, n); };
      const Q one = add(m(0), ld(z.c[v])), s1 = add(one, m(1)), d1 = sub(one, m(1)), s2 = add(m(2), m(3)),
              d2 = sub(m(2), m(3)), sh = add(m(4), m(5)), dh = sub(m(4), m(5));
      y[0] = add(add(add(m(6), s1), s2), up(sh, 3));
      y[1] = add(d1, up(add(d2, up(dh, 1)), 1));
      y[2] = add(s1, up(add(up(s2, 1), sh), 1));
      y[3] = add(add(add(m(7), d1), dh), up(d2, 3));
    };
    Q a[4], b[4];
    four(2 * j, a);
    four(2 * j + 1, b);
    ::v3::each<4>([&](auto r) S128_M {
      auto of = [&](int t) { return ld(e[r + t] + sizeof *z.e * t + 16 * j); };
      const Q s = add16(add16(add16(add16(of(0), of(1)), of(2)), of(3)), of(4));
      a[r] = here(add(a[r], dot(s, ld(z.f[2 * j]))));
      b[r] = here(add(b[r], dot(s, ld(z.f[2 * j + 1]))));
    });
    done(j, a, b);
  }
}

// Eight sums shifted right, as saturated words.
template <int BY> H3 Q down(Q a, Q b) { return _mm_packs_epi32(_mm_srai_epi32(a, BY), _mm_srai_epi32(b, BY)); }

// From words of 45 times a byte, not under zero, to eight times the byte and a remainder.
H3 Q eight(Q x) { return _mm_mulhi_epu16(_mm_min_epi16(x, w16(UPTO)), w16(OVER)); }

// Half h of the hidden columns for n tiles. Each tile prefetches a cache line of [ask, end).
__attribute__((noinline)) static void hidden(Work& k, int h, int n, const char*& ask, const char* end) {
  for (int t = 0; t < n; t++) {
    if (ask < end) line_ahead(ask), ask += 64;
    tile(T->hid[h], k, t, [&](int j, const Q* a, const Q* b) S128_M {
      auto off = [&](int r) S128_M {
        return _mm_cmpeq_epi32(k.h[t][4 * h + j][r] = _mm_max_epi16(down<8>(a[r], b[r]), w16(44)), w16(44));
      };
      const Q lo = _mm_packs_epi32(off(0), off(1));
      k.off[t][4 * h + j] = _mm_movemask_epi8(_mm_packs_epi16(lo, _mm_packs_epi32(off(2), off(3))));
    });
  }
}

// The rows of n tiles, 24 bytes a residue.
__attribute__((noinline)) static void shown(Work& k, int n, int8_t* out) {
  for (int t = 0; t < n; t++)
    tile(T->out, k, t, [&](int j, const Q* a, const Q* b) S128_M {
      for (int r = 0; r < 4; r++) k.y[4 * t + r][2 * j] = a[r], k.y[4 * t + r][2 * j + 1] = b[r];
    });
  // Few hidden numbers are not zero.
  for (int g = 0; g < 2 * n; g++)
    for (uint64_t on = ~s128_get<uint64_t>(k.off[0] + 4 * g); on; on &= on - 1) {
      const unsigned i = __builtin_ctzll(on);
      const Q x = both(eight(s2::bd((const int32_t*)k.h + 64 * g + i)), w16(-8));
      const auto& u = T->u[(g & 1) * 16 + (i >> 4) * 4 + (i & 3)];
      Q* y = k.y[g / 2 * 4 + (i >> 2 & 3)];
      for (int j = 0; j < 4; j++) y[j] = add(y[j], dot(x, ld(u[j])));
    }
  for (int i = 0; i < 4 * n; i++, out += 24) {
    const char *w = (const char*)T->z + 128, *e = (const char*)T->ze + k.e[i + 4];
    Q z[2] = {ld(e), ld(e + 16)};
    sums<2>(z, k.d[i + 4], k.d[i + 5], w);
    const Q* y = k.y[i];
    auto of = [&](int j) { return _mm_srli_epi16(eight(_mm_max_epi16(down<11>(y[j], y[j + 1]), zero())), 3); };
    su(out, _mm_xor_si128(_mm_packus_epi16(of(0), of(2)), b8(-128)));
    const Q x = down<8>(z[0], z[1]);
    _mm_storel_epi64((Q*)(out + 16), _mm_packs_epi16(x, x));
  }
}

// Builds T from the arrays of init(). Returns false if a weight does not fit a word or a sum 32 bits.
static bool lay(const int8_t (*w)[5][ZG][4], const int8_t (*u)[H], const int32_t* c,
                const int32_t (*e)[5][OUTSIDE + 1], const int* by) {
  // The five taps at the points 1, -1, 2, -2, 1/2, -1/2, 0 and infinity, scaled to match forms() and tile().
  static const int FORM[8][5] = {{-20, -20, -20, -20, -20}, {-20, 20, -20, 20, -20}, {1, 2, 4, 8, 16},
                                 {1, -2, 4, -8, 16},        {16, 8, 4, 2, 1},        {16, -8, 4, -2, 1},
                                 {90, 0, 0, 0, 0},          {0, 0, 0, 0, 90}};
  if (ZG != 8) return false;
  T = (Tabs*)memset(aligned_alloc(64, sizeof *T), 0, sizeof *T);
  bool ok = true;
  auto put = [&](int16_t& to, int x) { to = x, ok &= to == x; };
  for (int k = 0; k < W; k++) {
    const int up = (k < H ? 5 : 8) - by[k], o = k - H;
    if (up < 0 || up > 5) return false;
    const int8_t* v = w[k][0][0];
    // The first sixteen columns of a row are made as unsigned bytes.
    const int f = 1 << up, from = c[k] + (o >= 0 && o < 16 ? 128 << by[k] : 0);
    int64_t most = abs(from) + 32768;
    for (int i = 0; i < 160; i++) most += 255 * abs(v[i]);
    auto cols = [&](auto& z, int j) {
      for (int p = 0; p < 8; p++)
        for (int i = 0; i < 32; i++) {
          int s = 0;
          for (int t = 0; t < 5; t++) s += FORM[p][t] * v[32 * t + i];
          put(z.w[p][i / 2][j / 4][2 * (j & 3) + (i & 1)], s * f);
        }
      for (int t = 0; t < 5; t++)
        for (int a = 0; a <= OUTSIDE; a++) z.e[t][a][j / 8][2 * (j & 3) + (j >> 2 & 1)] = e[k][t][a];
      z.c[j / 4][j & 3] = (uint32_t)from * TIMES * f;
      z.f[j / 4][2 * (j & 3) + (j >> 2 & 1)] = TIMES * f;
    };
    if (o < 0) cols(T->hid[k / 32], k & 31);
    else if (o < 16) {
      cols(T->out, o);
      for (int i = 0; i < H; i++)
        put(T->u[i / 2][o / 4][2 * (o & 3) + (i & 1)], u[o][i] * f * (TIMES / 8)), most += 255 * abs(u[o][i]);
    } else {
      for (int i = 0; i < 160; i++) ok &= i / 32 == 2 || !v[i];
      for (int t : {0, 1, 3, 4})
        for (int x : e[k][t]) ok &= !x;
      for (int i = 0; i < 32; i++) put(T->z[i / 2][o / 4 - 4][2 * (o & 3) + (i & 1)], v[64 + i] * f);
      for (int a = 0; a <= OUTSIDE; a++) T->ze[a][o - 16] = (from + e[k][2][a]) * f;
    }
    ok &= most * TIMES * f < INT32_MAX;
  }
  return ok;
}

// As rows() in head2_v3.h.
static inline void rows(const uint8_t* zp, long zld, int L, int8_t* out, const char* ask, const char* end) {
  static thread_local Buf b;
  Work& k = *b.get<Work>(1);
  const int turns = (L + MOST - 1) / MOST, each = ((L + turns - 1) / std::max(turns, 1) + 3) & ~3;
  const Q mid = b8(MID), low = d32(31);
  Q odd = zero();
  for (int from = 0; from < L; from += each) {
    const int n = (std::min(each, L - from) + 3) >> 2;
    // Four residues a step; places outside the chain get MID and the letter OUTSIDE.
    for (int i = -4; i < 4 * n + 4; i += 4) {
      const int at = from + i;
      const Q in = but(_mm_cmpgt_epi32(d32(L - at), _mm_setr_epi32(0, 1, 2, 3)), d32(at >> 31));
      const uint8_t* z = zp + 4 * std::max(at, 0);
      auto plane = [&](int g) { return pick(mid, lu(z + g * zld), in); };
      // Two planes of the four residues as words; s: the sums of their bytes, a residue in 64 bits.
      Q s[2] = {};
      auto two = [&](int g, Q u, Q v, bool sum) S128_M {
        const Q lo = _mm_unpacklo_epi32(u, v), hi = _mm_unpackhi_epi32(u, v);
        if (sum) s[0] = add(s[0], _mm_sad_epu8(lo, zero())), s[1] = add(s[1], _mm_sad_epu8(hi, zero()));
        k.d[i + 4][g] = _mm_unpacklo_epi8(lo, zero());
        k.d[i + 5][g] = _mm_unpackhi_epi8(lo, zero());
        k.d[i + 6][g] = _mm_unpacklo_epi8(hi, zero());
        k.d[i + 7][g] = _mm_unpackhi_epi8(hi, zero());
      };
      for (int g = 1; g < 4; g++) two(g, plane(2 * g), plane(2 * g + 1), true);
      const Q u = plane(0), v = plane(1), r = lu(z + ZG * zld);
      odd = either(odd, _mm_xor_si128(u, mid));
      const Q t = s2::mix<0x88>(add(s[0], _mm_sad_epu8(_mm_unpacklo_epi32(u, v), zero())),
                                add(s[1], _mm_sad_epu8(_mm_unpackhi_epi32(u, v), zero()))),
              ca = add(_mm_slli_epi32(either(but(r, low), d32(16)), 2), sub(_mm_slli_epi32(t, 8), add(t, d32(ZREST)))),
              a = _mm_cvtps_epi32(_mm_fmadd_ps(_mm_cvtepi32_ps(ca), _mm_set1_ps(M.back), _mm_set1_ps(MID))),
              c = _mm_min_epi16(_mm_max_epi16(_mm_packs_epi32(a, a), zero()), w16(TOP));
      two(0, pick(mid, either(but(u, d32(255)), _mm_unpacklo_epi16(c, zero())), in), v, false);
      const Q e = pick(d32(64 * OUTSIDE), _mm_slli_epi32(both(r, low), 6), in);
      _mm_storel_epi64((Q*)(k.e + 4 + i), _mm_packs_epi32(e, e));
    }
    for (int t = 0; t < n; t++) forms(k.d + 4 * t + 2, k.x[t]);
    hidden(k, 0, n, ask, end);
    hidden(k, 1, n, ask, end);
    shown(k, n, out + 24 * from);
  }
  if (_mm_movemask_epi8(_mm_cmpeq_epi8(odd, zero())) & 0x1111 ^ 0x1111)
    run_fail("model", "the first column of z is not zero (head2_sse2.h)");
}
}  // namespace q

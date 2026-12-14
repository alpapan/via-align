// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// root2.h: the square roots and threshold counts of cnt.h on 256-bit vectors; the numbers are the same as in the wide
// form.
// The file is part of cnt.h and uses its tables and constants (TB, TOP, SG). A root is the square root of a squared
// distance between two points, held as a byte.
// A vector of roots covers 2 rows x 16 columns, one row per 128-bit half: rows h and h + 2 of a group of four rows.
// Each byte holds TOP - root.
// Points are packed as 32-bit lanes of two 16-bit words, (x, y) and (z, w). Under S128_MAC, root2_neon.h supplies the
// inner functions instead.

typedef __m256i Y;
#define Y2 static inline __attribute__((always_inline))

// OUTSIDE: the largest stored value (TOP - root, read as a signed byte) that still counts as far. WIDEST: the smallest
// difference of two roots that passes no threshold (see steps()).
enum { OUTSIDE = -87, WIDEST = 27 };

// Constant vectors for the code below. knot: the first and the second sixteen entries of TB.knot, in both halves; four:
// the mask 15; kept[1]: TB.kept[0..15] - 1, kept[0]: its low three bits; odd: 0xff at the odd bytes; two: the row
// numbers 0 1 0 1 | 2 3 2 3, one per 32-bit lane; weave: shuffle that interleaves bytes 0..7 with 8..15; less[i]:
// -TB.from[i] as a byte, in all four bytes of the word.
struct alignas(32) Tabs2 {
  uint8_t knot[2][32], four[32], kept[2][32], odd[32], two[32], weave[32];
  int32_t less[SG];

  Tabs2() {
    // Check OUTSIDE against TB.root: bit 7 of an entry is clear exactly where TOP - root is above OUTSIDE.
    for (int i = 0; i < 128; i++)
      if ((TB.root[i] < 128) != (TOP - (TB.root[i] & 127) > 256 + OUTSIDE)) abort();
    for (int i = 0; i < 32; i++)
      kept[1][i] = TB.kept[i & 15] - 1, kept[0][i] = kept[1][i] & 7, odd[i] = -(i & 1), knot[0][i] = TB.knot[i & 15],
      knot[1][i] = TB.knot[i | 16], four[i] = 15, two[i] = (i >> 4 << 1) + (i >> 2 & 1),
      weave[i] = (i & 15) >> 1 | (i & 1) << 3;
    for (int i = 0; i < SG; i++) less[i] = uint8_t(-TB.from[i]) * 0x01010101u;
    // Check WIDEST against TB.kept: entry WIDEST - 1 still equals entry 15, entry WIDEST is one less.
    if (TB.kept[WIDEST - 1] != TB.kept[15] || TB.kept[WIDEST] != TB.kept[15] - 1) abort();
  }
};

static const Tabs2 T2;

Y2 Y ld(const void* p) { return _mm256_load_si256((const Y*)p); }

Y2 Y ldu(const void* p) { return _mm256_loadu_si256((const Y*)p); }

Y2 void st(void* p, Y x) { _mm256_store_si256((Y*)p, x); }

Y2 void stu(void* p, Y x) { _mm256_storeu_si256((Y*)p, x); }

// Loads 16 bytes (unaligned) into both halves of a vector.
Y2 Y twice(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)p)); }

Y2 Y b8(int x) { return _mm256_set1_epi8(x); }

Y2 Y w16(int x) { return _mm256_set1_epi16(x); }

Y2 Y d32(int x) { return _mm256_set1_epi32(x); }

// Within each half: two 32-bit lanes of a, then two of b, selected by M as in _mm256_shuffle_ps.
template <int M> Y2 Y mix(Y a, Y b) {
  return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), M));
}

// Byte by byte: b where the top bit of the byte of m is set, else a. The assembly form keeps the compiler from
// comparing m with zero first where m is used twice.
Y2 Y pick(Y a, Y b, Y m) {
#if SS_AVX2
  Y r;
  __asm__("vpblendvb %3, %2, %1, %0" : "=x"(r) : "x"(a), "xm"(b), "x"(m));
  return r;
#else
  return _mm256_blendv_epi8(a, b, m);
#endif
}
#ifdef S128_MAC
#include "root2_neon.h"
#else
// Prepares sixteen columns (points of a chain) for Roots::step(), each value in both halves. c[0..1]: xy of the even
// columns, c[2..3]: of the odd ones; c[4..7]: likewise z with the high word of unit[0] in place of w; c[8..11]:
// likewise -|p|^2/2 plus the offset unit[2], made as the word product of zw and unit[0].
Y2 void columns(Y* c, const int32_t* xy, const int32_t* zw, const int32_t* unit) {
  const Y u = d32(unit[0]), below = d32(unit[2]);
  auto put = [&](int k, Y z) __attribute__((always_inline)) {
    st(c + 4 + k, _mm256_blend_epi16(z, u, 0xaa));
    st(c + 8 + k, _mm256_add_epi32(_mm256_madd_epi16(z, u), below));
  };
  for (int h = 0; h < 2; h++) {
    const Y a = twice(xy + 8 * h), b = twice(xy + 8 * h + 4), y = twice(zw + 8 * h), z = twice(zw + 8 * h + 4);
    st(c + h, mix<0x88>(a, b));
    st(c + 2 + h, mix<0xdd>(a, b));
    put(h, mix<0x88>(y, z));
    put(2 + h, mix<0xdd>(y, z));
  }
}

// Stores four rows (32-bit lanes at p) as 0 1 0 1 | 2 3 2 3, from which row() makes either vector with one load.
Y2 void rows(Y* r, const int32_t* p) {
  st(r, _mm256_castpd_si256(_mm256_permute_pd(_mm256_castsi256_pd(twice(p)), 12)));
}

// Row h in all lanes of the low half and row h + 2 in all lanes of the high half; r was filled by rows().
Y2 Y row(const Y* r, int h) {
  const __m256 x = _mm256_load_ps((const float*)r);
  return _mm256_castps_si256(h ? _mm256_movehdup_ps(x) : _mm256_moveldup_ps(x));
}

// Variant that keeps the term -|p|^2/2 + offset with the rows (step<true>, used by tri2.h): sixteen columns of xy, or
// of zw, unchanged; c[0..1] hold the even columns, c[2..3] the odd ones.
Y2 void columns(Y* c, const int32_t* p) {
  for (int h = 0; h < 2; h++) {
    const Y a = twice(p + 8 * h), b = twice(p + 8 * h + 4);
    st(c + h, mix<0x88>(a, b));
    st(c + 2 + h, mix<0xdd>(a, b));
  }
}

// Rows for that variant: r[0] xy, r[1] z with the high word of unit[0] in place of w, r[2] -|p|^2/2 + unit[2].
Y2 void rows(Y* r, const int32_t* xy, const int32_t* zw, const int32_t* unit) {
  const Y u = d32(unit[0]), z = _mm256_castpd_si256(_mm256_permute_pd(_mm256_castsi256_pd(twice(zw)), 12));
  rows(r, xy);
  st(r + 1, _mm256_blend_epi16(z, u, 0xaa));
  st(r + 2, _mm256_add_epi32(_mm256_madd_epi16(z, u), d32(unit[2])));
}
#endif
// Midpoints of the first and the last point of eight consecutive groups of four points, from p + j on, in order, one
// per 32-bit lane. In the lanes marked by cut the last point is taken as p[m - 1], the end of the chain.
Y2 Y middles(const int32_t* p, int j, int m, Y cut) {
  const Y a = ld(p + j), b = ld(p + j + 8), c = ld(p + j + 16), d = ld(p + j + 24),
          s = mix<0x3c>(_mm256_permute2x128_si256(a, c, 0x20), _mm256_permute2x128_si256(a, c, 0x31)),
          // lanes of s, t in each half: first, last, last, first
          t = mix<0x3c>(_mm256_permute2x128_si256(b, d, 0x20), _mm256_permute2x128_si256(b, d, 0x31));
  return _mm256_srai_epi16(_mm256_adds_epi16(mix<0xcc>(s, t), pick(mix<0x99>(s, t), d32(p[m - 1]), cut)), 1);
}

// Adds the two rows of a byte vector s column by column, each byte times the signed weight in by (pairs of bytes: low
// row, high row); the result is sixteen 16-bit words in column order.
Y2 Y both(Y s, Y by) {
  return _mm256_maddubs_epi16(_mm256_shuffle_epi8(_mm256_permute4x64_epi64(s, 0xd8), ld(T2.weave)), by);
}
#ifndef S128_MAC
// Computes the byte roots of 2 x 16 squared distances: step() gives a byte index that falls as d^2 grows, of() maps it
// to TOP - root.
struct Roots {
  Y far, near, odd, four;  // far, near: knots for bit 6 of the index clear, set

  Roots() {
    far = ld(T2.knot[0]);
    near = ld(T2.knot[1]);
    odd = ld(T2.odd);
    four = ld(T2.four);
  }

  // Index of d^2 (values from 128 on) for rows h and h + 2 against sixteen columns. c: from columns(); r: from rows(),
  // xy at r[0], zw at r[1]. Each sum is row . column - |row|^2/2 - |column|^2/2 + offset, packed with saturation to 16
  // bits; its high byte is kept, in column order. ROWS: the constant term is read from r[2] instead of c[8..11].
  template <bool ROWS = false> inline __attribute__((always_inline)) Y step(const Y* c, const Y* r, int h) const {
    const Y xy = row(r, h), zw = row(r + 1, h), n = ROWS ? row(r + 2, h) : xy;
    auto d = [&](int k) __attribute__((always_inline)) {
      return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(xy, c[k]), ROWS ? n : c[8 + k]),
                              _mm256_madd_epi16(zw, c[4 + k]));
    };
    return pick(_mm256_srli_epi16(_mm256_packs_epi32(d(0), d(1)), 8), _mm256_packs_epi32(d(2), d(3)), odd);
  }

  // TOP - root from the index i, piecewise linear: bits 2 to 6 of i select one of 32 knots, and two rounding averages
  // give about (3 i + knot) / 4.
  inline __attribute__((always_inline)) Y of(Y i) const {
    const Y y = _mm256_and_si256(_mm256_srli_epi16(i, 2), four);
    return _mm256_avg_epu8(
        i, _mm256_avg_epu8(i, pick(_mm256_shuffle_epi8(far, y), _mm256_shuffle_epi8(near, y), _mm256_add_epi8(i, i))));
  }
};
#endif
#if SS_AVX2
// step() as assembler text for AVX2; it mirrors the C++ form, and the order of instructions and the registers affect
// speed only. R2_D: the sum d(k) for both row vectors (xy in a, e; zw in b, f) against the columns at byte offset c of
// %[c]; results in s (h = 0) and t (h = 1), u and v are scratch.
#define R2_D(c, k, s, t, u, v)                                                                          \
  "vmovdqa " c "+32*" k "(%[c]),%[p]\n vmovdqa " c "+128+32*" k "(%[c]),%[z]\n vpmaddwd %[p],%[a],%[" s \
  "]\n vpmaddwd %[p],%[e],%[" t "]\n vpmaddwd %[z],%[b],%[" u "]\n vpmaddwd %[z],%[f],%[" v             \
  "]\n"                                                                                                 \
  "vpaddd " c "+256+32*" k "(%[c]),%[" s "],%[" s "]\n vpaddd " c "+256+32*" k "(%[c]),%[" t "],%[" t   \
  "]\n vpaddd %[" u "],%[" s "],%[" s "]\n vpaddd %[" v "],%[" t "],%[" t "]\n"
// step() for both row vectors: h = 0 into x, h = 1 into y. The texts r and at, joined, form the address of the rows (xy
// there, zw 32 bytes on); c is the byte offset of the columns from %[c]. `also` is further assembler text placed before
// the last packs; it may use p and z. The caller supplies the operands %[c] and %[odd] (T2.odd).
#define R2_TWO(c, r, at, also)                                                                                       \
  "vmovsldup " r at ",%[a]\n vmovshdup " r at ",%[e]\n vmovsldup " r "+32" at ",%[b]\n vmovshdup " r "+32" at        \
  ",%[f]\n" R2_D(c, "0", "x", "y", "p", "z")                                                                         \
      R2_D(c, "1", "u", "v", "p", "z") "vpackssdw %[u],%[x],%[x]\n vpackssdw %[v],%[y],%[y]\n" R2_D(                 \
          c, "2", "u", "v", "p", "z") "vpsrlw $8,%[x],%[x]\n vpsrlw $8,%[y],%[y]\n" R2_D(c, "3", "a", "e", "b", "f") \
          also                                                                                                       \
      "vpackssdw %[a],%[u],%[u]\n vpackssdw %[e],%[v],%[v]\n vpblendvb %[odd],%[u],%[x],%[x]\n vpblendvb %[odd],%[v],%[y],%[y]\n"
// R2_WORK declares the work variables of R2_TWO, R2_REGS lists them as output operands of the asm statement.
#define R2_WORK(Y) Y a, b, e, f, x, y, u, v, p, z
#define R2_REGS                                                                                                   \
  [a] "=&x"(a), [b] "=&x"(b), [e] "=&x"(e), [f] "=&x"(f), [x] "=&x"(x), [y] "=&x"(y), [u] "=&x"(u), [v] "=&x"(v), \
      [p] "=&x"(p), [z] "=&x"(z)
#endif
#ifdef S128_SSE2
#include "root_sse2.h"
#endif
#ifndef S128_MAC
// Byte by byte, the number of thresholds that the difference of two roots a and b passes: TB.kept[|a - b|]. tab: a row
// of T2.kept (values less 1), wide: WIDEST in every byte, last: 15 in every byte. Differences over 15 read entry 15,
// and 1 is added back only below WIDEST.
Y2 Y steps(Y a, Y b, Y tab, Y wide, Y last) {
  const Y d = _mm256_abs_epi8(_mm256_sub_epi8(a, b));
  return _mm256_sub_epi8(_mm256_shuffle_epi8(tab, _mm256_min_epu8(d, last)), _mm256_cmpgt_epi8(wide, d));
}
#endif

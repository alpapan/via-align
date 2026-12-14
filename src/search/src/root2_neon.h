// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// root2_neon.h: part of root2.h, the NEON forms of its helpers columns, rows, roots and steps; they give the same
// numbers as the other forms.
// A point is packed in two dwords: xy (x in the low 16-bit word, y in the high one) and zw (z low, w high).
// The words of sixteen columns are separated into vectors of x, y and z. Widening multiply-accumulate by lane then
// combines each vector with one word of a row.
// Y is a 256-bit value made of two 128-bit halves, lo and hi.

// Unaligned load of 128 bits.
Y2 __m128i lq(const void* p) { return _mm_loadu_si128((const __m128i*)p); }

// True if any of the 32 bytes of x has its top bit set.
Y2 bool topped(Y x) { return vminvq_s8(NE_s8(x.lo | x.hi)) < 0; }

// Splits sixteen dwords into four vectors of eight 16-bit words: o[0], o[1] = low and high words of the even dwords,
// o[2], o[3] = low and high words of the odd dwords.
Y2 void apart(const int32_t* p, int16x8_t* o) {
  const uint32x4_t a = NE_u32(lq(p)), b = NE_u32(lq(p + 4)), c = NE_u32(lq(p + 8)), d = NE_u32(lq(p + 12));
  const int16x8_t e = NE_s16(vuzp1q_u32(a, b)), f = NE_s16(vuzp1q_u32(c, d)), g = NE_s16(vuzp2q_u32(a, b)),
                  h = NE_s16(vuzp2q_u32(c, d));
  o[0] = vuzp1q_s16(e, f);
  o[1] = vuzp2q_s16(e, f);
  o[2] = vuzp1q_s16(g, h);
  o[3] = vuzp2q_s16(g, h);
}

// Prepares sixteen columns. c[0] = x (lo) and y (hi) of the even columns, c[1] the same of the odd ones; c[2] = z of
// the even (lo) and odd (hi) columns; c[3], c[4] = the 32-bit term w * unit + unit[2] of the even and odd columns
// (-|p|^2/2 plus an offset); c[5].lo = the unit, the high word of unit[0], as four dwords.
Y2 void columns(Y* c, const int32_t* xy, const int32_t* zw, const int32_t* unit) {
  int16x8_t a[4], b[4];
  apart(xy, a);
  apart(zw, b);
  const int16x8_t u = vdupq_n_s16(unit[0] >> 16);
  const int32x4_t low = vdupq_n_s32(unit[2]);
  for (int k = 0; k < 2; k++)
    c[k] = s128_mki(NE_I(a[2 * k]), NE_I(a[2 * k + 1])),
    c[3 + k] = s128_mki(NE_I(vmlal_s16(low, vget_low_s16(b[2 * k + 1]), vget_low_s16(u))),
                        NE_I(vmlal_high_s16(low, b[2 * k + 1], u)));
  c[2] = s128_mki(NE_I(b[0]), NE_I(b[2]));
  c[5].lo = NE_I(vmovl_s16(vget_low_s16(u)));
}

// Four rows from four packed dwords: lo = the dwords as they are, hi = their high words, sign-extended to 32 bits.
Y2 void rows(Y* r, const int32_t* p) {
  const __m128i x = lq(p);
  *r = s128_mki(x, NE_I(vshrq_n_s32(NE_s32(x), 16)));
}

// Four rows with their term ready: r[0].lo = xy, r[1].lo = zw, r[1].hi = w times the unit (the high word of unit[0]).
// r[0].hi is not set.
Y2 void rows(Y* r, const int32_t* xy, const int32_t* zw, const int32_t* unit) {
  const __m128i z = lq(zw);
  r->lo = lq(xy);
  r[1] = s128_mki(z, NE_I(NE_u32(vshrq_n_s32(NE_s32(z), 16)) * (uint32_t)(int16_t)(unit[0] >> 16)));
}

// Loads the eight dwords at r and copies, within each pair of dwords, the odd one (h != 0) or the even one (h == 0)
// over both.
Y2 Y row(const Y* r, int h) {
  const __m256 x = _mm256_load_ps((const float*)r);
  return _mm256_castps_si256(h ? _mm256_movehdup_ps(x) : _mm256_moveldup_ps(x));
}

// Row J (0..3) against the sixteen columns of c: column term + row term (lane J of all) + x*x' + y*y' + z*z' in 32
// bits, saturated to 16 bits. Returns the high byte of each sum, sixteen bytes in column order.
template <int J> Y2 __m128i one(const Y* c, int16x8_t xy, int16x8_t zw, uint32x4_t all) {
  const uint32x4_t n = vdupq_laneq_u32(all, J);
  // The eight even (k = 0) or odd (k = 1) columns, as eight saturated 16-bit sums.
  auto half = [&](int k) __attribute__((always_inline)) {
    const int16x8_t x = NE_s16(c[k].lo), y = NE_s16(c[k].hi), z = NE_s16(k ? c[2].hi : c[2].lo);
    const int32x4_t a = vmlal_laneq_s16(
                        vmlal_laneq_s16(vmlal_laneq_s16(NE_s32(NE_u32(c[3 + k].lo) + n), vget_low_s16(x), xy, 2 * J),
                                        vget_low_s16(y), xy, 2 * J + 1),
                        vget_low_s16(z), zw, 2 * J),
                    b = vmlal_high_laneq_s16(
                        vmlal_high_laneq_s16(vmlal_high_laneq_s16(NE_s32(NE_u32(c[3 + k].hi) + n), x, xy, 2 * J), y, xy,
                                             2 * J + 1),
                        z, zw, 2 * J);
    return NE_u8(vqmovn_high_s32(vqmovn_s32(a), b));
  };
  // Takes the high bytes of both halves and interleaves them, which restores the column order.
  return NE_I(vtrn2q_u8(half(0), half(1)));
}

// Looks up 32 bytes in the 32-byte table t; an index of 32 or more gives 0.
Y2 Y look(const uint8x16x2_t& t, uint8x16_t a, uint8x16_t b) {
  return s128_mki(NE_I(vqtbl2q_u8(t, a)), NE_I(vqtbl2q_u8(t, b)));
}

// Byte by byte, the entry of the 32-byte table t at |a - b|; a difference of 32 or more gives 0.
Y2 Y passed(const uint8x16x2_t& t, Y a, Y b) {
  return look(t, vabdq_u8(NE_u8(a.lo), NE_u8(b.lo)), vabdq_u8(NE_u8(a.hi), NE_u8(b.hi)));
}

// Holds the tables for making roots (the byte values defined in root2.h) from prepared columns and rows.
struct Roots {
  uint8x16x2_t knot;  // 32-byte table TB.knot, read by of()
  Y four;  // T2.four; not used in this file

  Roots() {
    knot = ne_t2(ldu(TB.knot));
    four = ld(T2.four);
  }

  // The bytes of one() for two of the four rows in r against sixteen columns: rows 0 (lo) and 2 (hi), or 1 and 3 if h
  // is set. ROWS: r[1].hi already holds w times the unit (four-argument rows()); else it holds w and is multiplied by
  // the unit in c[5].lo here.
  template <bool ROWS = false> inline __attribute__((always_inline)) Y step(const Y* c, const Y* r, int h) const {
    const int16x8_t xy = NE_s16(r->lo), zw = NE_s16(r[1].lo);
    const uint32x4_t n = ROWS ? NE_u32(r[1].hi) : NE_u32(r[1].hi) * NE_u32(c[5].lo);
    return h ? s128_mki(one<1>(c, xy, zw, n), one<3>(c, xy, zw, n))
             : s128_mki(one<0>(c, xy, zw, n), one<2>(c, xy, zw, n));
  }

  // Maps each byte i to avg(i, avg(i, knot[(i >> 2) & 31])), both averages rounding up.
  inline __attribute__((always_inline)) Y of(Y i) const {
    return _mm256_avg_epu8(i, _mm256_avg_epu8(i, look(knot, NE_u8(i.lo) >> 2 & 31, NE_u8(i.hi) >> 2 & 31)));
  }
};

// Byte by byte, the entry of TB.kept at |a - b| (0 from a difference of 32 on), with the value 32 (bit 5) ORed into
// every byte. The last three arguments are not used in this form.
Y2 Y steps(Y a, Y b, Y, Y, Y) { return _mm256_or_si256(passed(ne_t2(ld(TB.kept)), a, b), b8(32)); }

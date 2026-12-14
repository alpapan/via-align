// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// ge2.h: short names for the 256-bit operations of the encoder, and its last two steps (ge3.h).

namespace g2 {
typedef __m256i Y;  // 256 bits of integer lanes
typedef __m256 R;  // 8 floats

// Short names for the AVX2 operations of this file. ld, st, lf: unaligned load and store; b4, b8, b16: so many
// bytes from memory, repeated through the vector.
FI Y ld(const void* p) { return _mm256_loadu_si256((const __m256i*)p); }

FI void st(void* p, Y a) { _mm256_storeu_si256((__m256i*)p, a); }

FI R lf(const float* p) { return _mm256_loadu_ps(p); }

FI Y b4(const void* p) {
  int x;
  memcpy(&x, p, 4);
  return _mm256_set1_epi32(x);
}

FI Y b8(const void* p) {
  long long x;
  memcpy(&x, p, 8);
  return _mm256_set1_epi64x(x);
}

FI Y b16(const void* p) { return _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)p)); }

// w1, c1, d1, r1: one value in all 16-bit, 8-bit, 32-bit or float lanes.
FI Y w1(int a) { return _mm256_set1_epi16(a); }

FI Y c1(int a) { return _mm256_set1_epi8(a); }

FI Y d1(int a) { return _mm256_set1_epi32(a); }

FI R r1(float a) { return _mm256_set1_ps(a); }

FI Y zero() { return _mm256_setzero_si256(); }

FI Y mr(Y a, Y b) { return _mm256_mulhrs_epi16(a, b); }  // 16-bit words: (a * b + 2^14) >> 15

// aw, sw: add and subtract 16-bit words (wrapping); ad: add on 32 bits.
FI Y aw(Y a, Y b) { return _mm256_add_epi16(a, b); }

FI Y sw(Y a, Y b) { return _mm256_sub_epi16(a, b); }

FI Y ad(Y a, Y b) { return _mm256_add_epi32(a, b); }

// pk, pb: saturating packs 32 to 16 and 16 to 8 bits, within each 128-bit lane.
FI Y pk(Y a, Y b) { return _mm256_packs_epi32(a, b); }

FI Y pb(Y a, Y b) { return _mm256_packs_epi16(a, b); }

// unsigned u x signed s bytes, pairs summed to 16 bits (saturating)
FI Y dp(Y u, Y s) { return _mm256_maddubs_epi16(u, s); }

FI Y dw(Y a, Y b) { return _mm256_madd_epi16(a, b); }  // 16-bit products, neighbours summed to 32 bits

FI Y sh(Y a, Y b) { return _mm256_shuffle_epi8(a, b); }  // byte shuffle within each 128-bit lane

FI Y cv(R a) { return _mm256_cvtps_epi32(a); }  // floats rounded to int32

// Rounds 8 floats to 16-bit words (saturating); 32-bit lane i holds the word of float i in both halves.
FI Y twice(R a) {
  Y t = cv(a);
  t = pk(t, t);
  return _mm256_unpacklo_epi16(t, t);
}

// Stores the lower 128 bits at lo and the upper 128 bits at hi.
FI void halves(char* lo, char* hi, Y a) {
  _mm_storeu_si128((__m128i*)lo, _mm256_castsi256_si128(a));
  _mm_storeu_si128((__m128i*)hi, _mm256_extracti128_si256(a, 1));
}

// A pattern of 16 bytes repeated in both 128-bit lanes, mostly as a control for sh().
FI Y lanes(char a, char b, char c, char d, char e, char f, char g, char h, char i, char j, char k, char l, char m,
           char n, char o, char p) {
  return _mm256_setr_epi8(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, a, b, c, d, e, f, g, h, i, j, k, l, m, n, o,
                          p);
}

FI Y zip() { return lanes(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15); }  // control: words 0 4 1 5 2 6 3 7

// The lower 16-bit word of every 32-bit lane, written into both halves of that lane.
FI Y low(Y a) { return sh(a, lanes(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13)); }

// Eight points or vectors in space, one register a coordinate.
struct V {
  R x, y, z;
};

// Points i .. i + 7 from three arrays of x, y and z.
FI V l3(const float* const* p, int i) { return {lf(p[0] + i), lf(p[1] + i), lf(p[2] + i)}; }

FI V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

FI V mul(V a, R s) { return {a.x * s, a.y * s, a.z * s}; }

// fm: fused a * b + c; fs: fused a * b - c.
FI R fm(R a, R b, R c) { return _mm256_fmadd_ps(a, b, c); }

FI R fs(R a, R b, R c) { return _mm256_fmsub_ps(a, b, c); }

FI R dot(V a, V b) { return fm(a.z, b.z, fm(a.y, b.y, a.x * b.x)); }

// k / |a| in every lane; the squared length is held at 1e-12 or more.
FI R over(float k, V a) { return r1(k) / _mm256_sqrt_ps(_mm256_max_ps(dot(a, a), r1(1e-12f))); }

FI R turn(R a) { return _mm256_permute2f128_ps(a, a, 1); }  // swaps the two 128-bit lanes

// Table for first(): a window that slides over zeros, ones and zeros.
alignas(64) constexpr int32_t SOME[24] = {0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1};

// Mask with all bits set in the 32-bit lanes below n (n is taken between 0 and 8).
FI Y first(int n) { return ld(SOME + 16 - std::min(std::max(n, 0), 8)); }

// Eight residue letters (bytes), widened to 32-bit lanes.
FI Y letters(const uint8_t* aa) { return _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)aa)); }

// Norm factor of eight residues, as in planes() of ge.cpp. x: 16 rows 64 bytes apart, two 16-bit words a
// residue. Returns end[34] / sqrt(half the sum of squares * end[36] + end[35]), at most 32767, rounded, in both words
// of each 32-bit lane. The first word of the first row is left out of the sum.
template <class Net> FI Y factor(const Net& n, const char* x) {
  const Y most = d1(0x7fffffff);
  Y q[2];
  UNR for (int g = 0; g < 16; g++) {
    const Y v = ld(x + 64 * g), t = dw(g ? v : _mm256_blend_epi16(zero(), v, 0xAA), v);
    // Two running sums held at 2^31 - 1. A term is under 2^31 (make() bounds the words), so the unsigned sum cannot
    // wrap.
    q[g & 1] = g < 2 ? t : _mm256_min_epu32(ad(q[g & 1], t), most);
  }
  auto f = [&](int k) { return _mm256_castsi256_ps(ld(n.end[k])); };
  const Y r = cv(_mm256_min_ps(
      f(34) / _mm256_sqrt_ps(_mm256_cvtepi32_ps(ad(_mm256_srli_epi32(q[0], 1), _mm256_srli_epi32(q[1], 1))) * f(36) +
                             f(35)),
      r1(32767.f)));
  return _mm256_or_si256(r, _mm256_slli_epi32(r, 16));
}

// Writes the planes of eight residues. x: their rows as for factor(); f: its result; aa: their letters; p: the first
// plane; l: bytes between planes; t0, t1, by, sum: constants made in last() of ge3.h. Planes 0..7 hold four values of seven bits
// a residue. Plane 8 holds the letter in bits 0..4 and, above them, a term made of the first word, the letter and the
// sum of the bytes of the planes.
template <class Net>
FI void planes(const Net& n, const char* x, Y f, const uint8_t* aa, uint8_t* p, long l, Y t0, Y t1, Y by, Y sum) {
  // A row times the norm factor, then times the scale end[k], plus the offset end[k + 1].
  auto on = [&](const char* x, int k) { return aw(mr(mr(ld(x), f), ld(n.end[k])), ld(n.end[k + 1])); };
  Y s = zero();
  UNR for (int g = 0; g < 8; g++) {
    const Y y = sh(pb(on(x + 128 * g, 4 * g), on(x + 128 * g + 64, 4 * g + 2)), zip());
    const Y u = (_mm256_srli_epi16(y, 1) & c1(127)) ^ c1(64);  // signed byte to seven bits: halved, then offset by 64
    st(p + g * l, u);
    s = aw(s, dp(u, c1(1)));
  }
  const Y c = letters(aa);
  Y a = _mm256_min_epi16(_mm256_max_epi16(on(x, 32), w1(-128)), w1(127));
  // Lookup by letter in two shuffles: t1 holds entries 16..31 xored with entries 0..15 and gives 0 for letters under
  // 16.
  a = _mm256_max_epi8(_mm256_adds_epi8(a, sh(t0, c) ^ sh(t1, _mm256_sub_epi8(c, c1(16)))), c1(-127));
  const Y t = ad(ad(ld(n.end[37]), dw(_mm256_srai_epi16(_mm256_slli_epi16(a, 8), 8), by)), dw(s, sum));
  st(p + 8 * l, (c & d1(31)) | (_mm256_srai_epi32(t, 2) & d1(~31)));
}
}  // namespace g2

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// head2_neon.h: NEON form of the byte products of head2_v3.h, of which it is a part; it gives the same numbers.
// Bytes are multiplied as signed values: differences as they are, hidden-layer values with 128 subtracted (the
// constants k[1] of a Group in lists() add back what the 128 took away).
// The products of one vector are summed in four separate registers (Four), and three residues are handled at a time.
// All offsets and strides follow the layouts of head2_v3.h.

// A short counted loop that the compiler is asked to unroll (up to 8 turns).
#define H3_EACH(i, n) _Pragma("GCC unroll 8") for (int i = 0; i < (n); i++)
typedef s128_four Four;  // accumulator of one vector, held in four registers

// Multiplies the two weight vectors at u and v (32 bytes each) by the input bytes of three residues, at p + 8 r, and
// adds the products to a[r][0] and a[r][1]. MORE = false is for the first call on accumulators that are not yet set.
template <bool MORE = true> H3 void tap(Four (*a)[2], const int8_t* u, const int8_t* v, const uint8_t* p) {
  const J f = ld(u), g = ld(v);
  H3_EACH (r, 3) {
    const __m128i t = all(p + 8 * r).lo;
    a[r][0].add<MORE>(f, t);
    a[r][1].add<MORE>(g, t);
  }
}

// Products of one Group z for three residues and two halves h: w = its weights, x = the input bytes, z.at[i] = offset
// of input i. The result goes into s[4 r + 2 h + v] (v = which of the two weight vectors). Returns the weights behind
// this group, which takes 128 + 320 bytes for each of its n inputs.
H3 const int8_t* group(const Group& z, const int8_t* w, const uint8_t* x, J* s) {
  Four a[3][2];
  J both[3][2];
  const int n = z.n;
  // The part that both halves share: 128 bytes of weights an input, on the bytes at p - 4 and p + 4.
  auto shared = [&](auto more, int i) __attribute__((always_inline)) {
    const uint8_t* p = x + z.at[i];
    tap<more>(a, w, w + 32, p - 4);
    tap(a, w + 64, w + 96, p + 4);
    w += 128;
  };
  shared(std::false_type(), 0);
  for (int i = 1; i < n; i++) shared(std::true_type(), i);
  H3_EACH (r, 3)
    // The shared sums, with the constants k[0], are kept for both halves.
    H3_EACH (v, 2) both[r][v] = _mm256_add_epi16(a[r][v].sum(), ld(z.k[0] + 16 * v));
#pragma GCC unroll 1
  for (int h = 0; h < 2; h++) {
    const int8_t* o = w;
    // The part of half h: 320 bytes of weights an input, 128 for each half (on the plane ZG * PL bytes further on) and
    // 64 that both halves use (on the bytes at p + 8).
    auto own = [&](auto more, int i) __attribute__((always_inline)) {
      const uint8_t *p = x + z.at[i] + 4 * h, *d = p + ZG * PL;
      const int8_t* q = o + 128 * h;
      tap<more>(a, q, q + 32, d - 8);
      tap(a, q + 64, q + 96, d);
      tap(a, o + 256, o + 288, p + 8);
      o += 320;
    };
    own(std::false_type(), 0);
    for (int i = 1; i < n; i++) own(std::true_type(), i);
    H3_EACH (r, 3)
      H3_EACH (v, 2) {
        J& t = s[4 * r + 2 * h + v];
        t = s128_wide(t, _mm256_add_epi16(a[r][v].sum(), both[r][v]));
        both[r][v] = _mm256_add_epi16(both[r][v], ld(z.k[1] + 16 * v));  // the second half gets k[1] as well
      }
  }
  return w + 320 * n;
}

// Products over the groups z .. end for the hidden words of residues 3 h .. 3 h + 2, 64 bytes of weights an input; the
// results go into s[6 h + 2 r + v]. k[1] holds what the subtracted 128 would have added.
H3 void lists(const Group* z, const Group* end, const int8_t* w, const uint8_t* x, J* s, int h) {
  Four a[3][2] = {};
  const Group* open = z;  // first group of the run whose vector 1 is still summed
  s += 6 * h;
  const int at[3] = {40 * h, 8 + 56 * h, 32 + 40 * h};  // byte offsets of the three residues from z->at[j]
  // Closes vector v: adds the constants of group y to the sums, folds them into s and clears the accumulators.
  auto out = [&](const Group& y, int v) __attribute__((always_inline)) {
    const J k = _mm256_add_epi16(ld(y.k[0] + 16 * v), ld(y.k[1] + 16 * v));
    H3_EACH (r, 3) s[2 * r + v] = s128_wide(s[2 * r + v], _mm256_add_epi16(a[r][v].sum(), k)), a[r][v] = Four{};
  };
  for (; z < end; z++) {
    for (int j = 0, m = z->n; j < m; j++, w += 64) {
      const uint8_t* p = x + z->at[j];
      const J f = ld(w), g = ld(w + 32);
      H3_EACH (r, 3) {
        const __m128i t = all(p + at[r]).lo;
        a[r][0].add(f, t);
        a[r][1].add(g, t);
      }
    }
    // Vector 0 is closed after every group; vector 1 runs on over several groups until one is marked `both`, and then
    // takes the constants of the first group of that run.
    out(*z, 0);
    if (z->both) out(*open, 1), open = z + 1;
  }
}

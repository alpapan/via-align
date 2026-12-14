// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// cpl.h: fixed-point C-alpha points and kernels for counting couples (two aligned pairs whose distances are compared;
// see cnt.h).
// Coordinates are centred on the chain's bounding box and stored as signed 16-bit numbers, sqrt(UNIT2) units per
// Angstrom.
// With -d^2/2 = p.q - |p|^2/2 - |q|^2/2, a squared distance takes two dot products of word pairs.
// One 512-bit vector holds the results of 64 couples, a byte each: 16 points of a chain against 4 others.

#pragma once
#include "simd.h"
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

namespace cpl {
typedef __m512i I;

enum { SEP = 10, MINB = 4 };  // least sequence separation in lDDT; shortest block

enum { NEAR = 80 };  // steps of d^2 up to RAD; 128 steps reach 15 + 4 A

constexpr float RAD = 15.f;  // lDDT inclusion radius, Angstrom
constexpr float UNIT2 = NEAR * 512 / (RAD * RAD);  // (units per Angstrom)^2; one step is 256 of d^2/2

enum { CAP = 4096 };  // most aligned pairs

// The packed points of a chain. xy[i] = x | y << 16; zw[i] = z | w << 16 with w = -|p|^2/2 >> sh (rounded). Both rows
// are (L + 31) & ~15 dwords long, zero from L on, so 16 entries after L can be read. Behind zw lie the window centres
// read by hop.h: mids(L) dwords of x | y << 16, then as many of z. Each centre is four times the mean (the sum >> 2) of
// sixteen consecutive points.
struct Pts {
  const int32_t *xy, *zw;
  int sh;  // shift that makes |p|^2/2 fit a signed word

  const int32_t* mids() const { return zw + (zw - xy); }  // start of the window centres, just behind the zw row
};

// Number of sixteen-point windows whose centres are stored for a chain of L residues; it matches the rounding of hop.h.
static inline int mids(int L) { return (L + 21) >> 4; }

// Bytes that pack() needs for L residues: two rows of dwords, the window centres, and one spare vector.
static inline size_t pts_bytes(int L) { return 8 * (size_t)(((L + 31) & ~15) + mids(L) + 8); }

// Packs L C-alpha coordinates (Angstrom) into mem, which must hold pts_bytes(L) bytes, and returns the rows. The input
// arrays are read in whole vectors, so up to 15 floats past L must be readable. Col::load reads the rows with aligned
// loads, so mem should be 64-byte aligned.
static inline Pts pack(const float* x, const float* y, const float* z, int L, void* mem) {
  const int W = (L + 31) & ~15;
  int32_t *xy = (int32_t*)mem, *zw = xy + W;
  __m512 lo[3], hi[3];
  const float* s[3] = {x, y, z};
  // Bounding box of the chain.
  for (int k = 0; k < 3; k++) lo[k] = hi[k] = _mm512_set1_ps(s[k][0]);
  for (int i = 0; i < L; i += 16) {
    const __mmask16 on = L - i >= 16 ? 0xffff : (1u << (L - i)) - 1;
    for (int k = 0; k < 3; k++) {
      const __m512 v = _mm512_loadu_ps(s[k] + i);
      lo[k] = _mm512_mask_min_ps(lo[k], on, lo[k], v);
      hi[k] = _mm512_mask_max_ps(hi[k], on, hi[k], v);
    }
  }
  const float u = sqrtf(UNIT2);
  float r2 = 0;
  __m512 c[3];
  // c moves the centre of the box to the origin; r2 bounds |p|^2 from the half extents h (in units, at most 26000).
  for (int k = 0; k < 3; k++) {
    const float a = _mm512_reduce_min_ps(lo[k]), b = _mm512_reduce_max_ps(hi[k]),
                h = std::min(0.5f * u * (b - a) + 1, 26000.f);
    c[k] = _mm512_set1_ps(-0.5f * u * (a + b));
    r2 += h * h;
  }
  // The smallest shift at which |p|^2/2 stays within 32000.
  int sh = 1;
  while (0.5f * r2 > 32000.f * (1 << sh)) sh++;
  // 1 << sh must itself be a signed word (see Col::load), so sh is at most 14. A chain that would need 15 has its
  // coordinates clamped more tightly below, at 18000 in place of 26000.
  const bool vast = sh > 14;
  sh -= vast;
  const __m512 U = _mm512_set1_ps(u), top = _mm512_set1_ps(vast ? 18000.f : 26000.f);
  const __m128i by = _mm_cvtsi32_si128(sh + 1);
  const I half = _mm512_set1_epi32(1 << sh), low = _mm512_set1_epi32(0xffff);
  // Scale, centre, clamp the magnitude to top (the sign stays) and round to integers; entries from L on become zero.
  // Then n = x^2 + y^2 + z^2 by word dot products, and w = (half - n) >> (sh + 1), which is -n/2 >> sh rounded.
  for (int i = 0; i < W; i += 16) {
    const __mmask16 on = L - i >= 16 ? 0xffff : L > i ? (1u << (L - i)) - 1 : 0;
    I v[3];
    for (int k = 0; k < 3; k++)
      v[k] = _mm512_maskz_cvtps_epi32(
          on, _mm512_range_ps(_mm512_fmadd_ps(_mm512_maskz_loadu_ps(on, s[k] + i), U, c[k]), top, 2));
    const I a = _mm512_ternarylogic_epi32(low, v[0], _mm512_slli_epi32(v[1], 16), 0xca),
            b = _mm512_and_si512(v[2], low);
    I n = _mm512_madd_epi16(a, a);
    dpwssd(n, b, b);
    n = _mm512_sra_epi32(_mm512_sub_epi32(half, n), by);
    _mm512_storeu_si512(xy + i, a);
    _mm512_storeu_si512(zw + i, _mm512_or_si512(b, _mm512_slli_epi32(n, 16)));
  }
  // Window centres: window q starts at 16 q, moved back so that it ends within the chain.
  for (int q = 0, m = mids(L); q < m; q++) {
    const int i = std::max(0, std::min(16 * q, L - 16));
    const I a = _mm512_loadu_si512(xy + i), x = _mm512_srai_epi32(_mm512_slli_epi32(a, 16), 16),
            y = _mm512_srai_epi32(a, 16), z = _mm512_srai_epi32(_mm512_slli_epi32(_mm512_loadu_si512(zw + i), 16), 16);
    // Horizontal sums over the sixteen points; every 128-bit lane ends as (sum x, sum y, sum z, sum z).
    I s = _mm512_add_epi32(_mm512_unpacklo_epi32(x, y), _mm512_unpackhi_epi32(x, y)),
      t = _mm512_add_epi32(z, _mm512_shuffle_epi32(z, _MM_PERM_CDAB));
    s = _mm512_add_epi32(_mm512_unpacklo_epi64(s, t), _mm512_unpackhi_epi64(s, t));
    s = _mm512_add_epi32(s, _mm512_shuffle_i32x4(s, s, 0x4e));
    s = _mm512_add_epi32(s, _mm512_shuffle_i32x4(s, s, 0xb1));
    // A quarter of each sum, saturated to words: dword 0 is x | y << 16, dword 1 holds z in both halves.
    const __m128i r = _mm_srai_epi32(_mm512_castsi512_si128(s), 2), p = _mm_packs_epi32(r, r);
    zw[W + q] = _mm_cvtsi128_si32(p);
    zw[W + m + q] = _mm_extract_epi32(p, 1);
  }
  return {xy, zw, sh};
}

// n + xy . (the dword at a, broadcast) + zc . (the dword at b, broadcast), as dot products of word pairs in each lane.
// The assembly form does the same as the intrinsics, with the broadcasts as memory operands.
static inline __attribute__((always_inline)) I dist1(I n, I xy, I zc, const int32_t* a, const int32_t* b) {
#if SS_NATIVE
  I c;
  __asm__("vmovdqa64 %1, %0\n\tvpdpwssd %4%{1to16%}, %2, %0\n\tvpdpwssd %5%{1to16%}, %3, %0"
          : "=&v"(c)
          : "v"(n), "v"(xy), "v"(zc), "m"(*a), "m"(*b));
  return c;
#else
  return _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(n, xy, _mm512_set1_epi32(*a)), zc, _mm512_set1_epi32(*b));
#endif
}

// Offset added to every -d^2/2: one step, or more than the rounding error of the two w terms. With it no sum is 0 or
// more.
static inline int below(int sh) { return -std::max(256, 2 << sh); }

// Sixteen consecutive points of one chain, prepared so that dist1() against a point q of the same Pts gives -d^2/2 +
// below(sh) in each lane, up to the rounding of w.
struct Col {
  I xy, zc, n;  // x | y << 16; z | (1 << sh) << 16; (w << sh) + below(sh)

  // a, b: 64-byte aligned addresses in the xy and zw rows of the sixteen points; sh: Pts::sh.
  inline __attribute__((always_inline)) void load(const int32_t* a, const int32_t* b, int sh) {
    const I zw = _mm512_load_si512(b), low = _mm512_set1_epi32(0xffff);
    xy = _mm512_load_si512(a);
    zc = _mm512_ternarylogic_epi32(low, zw, _mm512_set1_epi32(1 << (16 + sh)), 0xca);
    n = _mm512_add_epi32(_mm512_sra_epi32(_mm512_andnot_si512(low, zw), _mm_cvtsi32_si128(16 - sh)),
                         _mm512_set1_epi32(below(sh)));
  }

  // -d^2/2 from the sixteen points to the four points at a, a + st, a + 2 st, a + 3 st (b likewise in zw), saturated to
  // words. The byte permutation pick then takes the high byte of each word, that is the count of steps: 64 couples in
  // one vector.
  template <int st> inline __attribute__((always_inline)) I steps(const int32_t* a, const int32_t* b, I pick) const {
    return _mm512_permutex2var_epi8(
        _mm512_packs_epi32(dist1(n, xy, zc, a, b), dist1(n, xy, zc, a + st, b + st)), pick,
        _mm512_packs_epi32(dist1(n, xy, zc, a + 2 * st, b + 2 * st), dist1(n, xy, zc, a + 3 * st, b + 3 * st)));
  }
};

// Totals for the lDDT of a line, for each of two directions (1, 2): n = couples counted, c = sum over them of the
// tolerance thresholds met (up to four a couple).
struct Sums {
  int64_t n1, c1, n2, c2;

  // mean over four thresholds and two directions
  float lddt() const { return 0.125f * ((n1 ? (float)c1 / n1 : 0.f) + (n2 ? (float)c2 / n2 : 0.f)); }
};

// Adds up two vectors of 32-bit counters, one for each direction: lanes 0-7 of tot[k] hold n, lanes 8-15 hold c.
static inline Sums totals(const I* tot) {
  I x = _mm512_add_epi32(_mm512_unpacklo_epi32(tot[0], tot[1]), _mm512_unpackhi_epi32(tot[0], tot[1]));
  x = _mm512_add_epi32(x, _mm512_shuffle_epi32(x, (_MM_PERM_ENUM)0x4e));
  x = _mm512_add_epi32(x, _mm512_shuffle_i32x4(x, x, 0xb1));
  const __m128i n = _mm512_castsi512_si128(x), c = _mm512_extracti32x4_epi32(x, 2);
  return Sums{_mm_cvtsi128_si32(n), _mm_cvtsi128_si32(c), _mm_extract_epi32(n, 1), _mm_extract_epi32(c, 1)};
}
}  // namespace cpl

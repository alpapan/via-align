// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// root4.h: part of cnt.h (included inside namespace cnt): the distance steps and square roots of root2.h on 512-bit
// vectors.
// It must produce the same numbers as root2.h; all constants are those of cnt.h.
// Layout used throughout: a byte vector holds 16 columns x 4 rows, with the value of column c and row r at byte 4 * c +
// r.

namespace z4 {
typedef __m512i Z;

// Prefix of every helper in this namespace: static and always inlined.
#define Z4 static inline __attribute__((always_inline))

Z4 Z ld(const void* p) { return _mm512_load_si512(p); }  // aligned load of 64 bytes

Z4 Z lu(const void* p) { return _mm512_loadu_si512(p); }  // unaligned load of 64 bytes

// Loads 16 bytes (unaligned) and repeats them in all four 128-bit lanes.
Z4 Z quad(const void* p) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)p)); }

Z4 Z b8(int x) { return _mm512_set1_epi8(x); }

Z4 Z d32(int x) { return _mm512_set1_epi32(x); }

// Broadcasts the 32-bit word at p to all 16 lanes. Written in assembly so that it is a single load-broadcast
// instruction.
Z4 Z bd(const void* p) {
  Z r;
  __asm__("vpbroadcastd %1, %0" : "=v"(r) : "m"(*(const int32_t*)p));
  return r;
}

// Adds the bytes of y to s where mask k is set. Written in assembly so that s is updated in place, without a register
// copy of the sum.
Z4 void up(Z& s, __mmask64 k, Z y) { __asm__("vpaddb %2, %0, %0%{%1%}" : "+v"(s) : "Yk"(k), "vm"(y)); }

// Constant byte vectors. high: per 128-bit lane, shuffle that takes the high byte of each 16-bit word of a packed pair
// of rows and puts it at byte 4 * c + (0 or 1), repeated at 4 * c + (2 or 3). wide: byte i = i / 4 (the column). skew:
// TB.skew reordered to the byte layout 4 * c + r. turn: transpose of a 4 x 4 byte block in each lane.
static const struct alignas(64) Tabs4 {
  // one, b15, b64, out: 1, 15, 64, OUTSIDE in every byte
  uint8_t high[64], wide[64], one[64], b15[64], b64[64], out[64], skew[64], turn[64];

  Tabs4() {
    for (int i = 0; i < 64; i++)
      high[i] = (i & 1) * 8 + (i >> 1 & 6) + 1, wide[i] = i >> 2, one[i] = 1, b15[i] = 15, b64[i] = 64,
      out[i] = OUTSIDE, skew[i] = TB.skew[16 * (i & 3) + (i >> 2)], turn[i] = (i & 3) * 4 + (i >> 2 & 3);
  }
} T4;

// Sixteen columns (residues) of a chain, prepared so that their squared distances to rows (residues packed the same
// way) come from 16-bit multiply-add instructions.
struct Cols {
  Z xy, zc, n;  // x,y as 16-bit halves; z and the unit; -|p|^2/2 + below()

  // p: 16 words holding x and y; q: 16 words whose low half is z. unit[0] supplies the high half of zc and the
  // multiplier that forms n from q; unit[2] is the constant added to n.
  inline __attribute__((always_inline)) Cols(const int32_t* p, const int32_t* q, const int32_t* unit) {
    const Z z = lu(q), u = d32(unit[0]);
    xy = lu(p);
    zc = _mm512_mask_blend_epi16(0xaaaaaaaa, z, u);
    n = _mm512_add_epi32(_mm512_madd_epi16(z, u), d32(unit[2]));
  }

  // Step (quantised byte code) of the squared distance from the 16 columns to the four rows at p, q (same packing): the
  // high byte of the sum saturated to 16 bits, at byte 4 * c + r. The codes run from 128 on.
  inline __attribute__((always_inline)) Z step(const int32_t* p, const int32_t* q) const {
    auto d = [&](int r) __attribute__((always_inline)) {
      return _mm512_add_epi32(_mm512_add_epi32(_mm512_madd_epi16(xy, bd(p + r)), n), _mm512_madd_epi16(zc, bd(q + r)));
    };
    const Z high = ld(T4.high);
    return _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(_mm512_packs_epi32(d(0), d(1)), high), 0xccccccccccccccccull,
                                    _mm512_packs_epi32(d(2), d(3)), high);
  }
};

// Maps the step bytes of Cols::step to square roots, with two 16-entry tables of T2.knot (root2.h).
struct Roots {
  Z far, near;  // tables for steps with bit 6 clear / set

  inline __attribute__((always_inline)) Roots() : far(quad(T2.knot[0])), near(quad(T2.knot[1])) {}

  // Per byte: bits 2..5 of i index the table that bit 6 selects; the result is avg(i, avg(i, entry)) with the
  // rounding-up byte average.
  inline __attribute__((always_inline)) Z of(Z i) const {
    const Z y = _mm512_and_si512(_mm512_srli_epi16(i, 2), ld(T4.b15));
    return _mm512_avg_epu8(i,
                           _mm512_avg_epu8(i, _mm512_mask_shuffle_epi8(_mm512_shuffle_epi8(far, y),
                                                                       _mm512_test_epi8_mask(i, ld(T4.b64)), near, y)));
  }
};

// Per column, the sum of its four row bytes (unsigned), as 16 words of 32 bits.
Z4 Z fours(Z s) { return _mm512_madd_epi16(_mm512_maddubs_epi16(s, ld(T4.one)), _mm512_set1_epi16(1)); }

// Narrows two vectors of 32-bit words to 16 bits with unsigned saturation: the sixteen words of a in order, then those
// of b.
Z4 Z words(Z a, Z b) {
  return _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), _mm512_packus_epi32(a, b));
}
}

// Using-declarations that bring the names of cnt::z4 into the scope of a kernel.
#define Z4_NAMES        \
  using cnt::z4::Z;     \
  using cnt::z4::ld;    \
  using cnt::z4::lu;    \
  using cnt::z4::quad;  \
  using cnt::z4::b8;    \
  using cnt::z4::d32;   \
  using cnt::z4::bd;    \
  using cnt::z4::up;    \
  using cnt::z4::T4;    \
  using cnt::z4::Cols;  \
  using cnt::z4::Roots; \
  using cnt::z4::words; \
  using cnt::z4::fours;

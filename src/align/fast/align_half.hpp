// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Helpers for the banded alignment passes: a one-lane shift of a 32-word row, and a traits struct for row width. A row
// is 32 signed 16-bit lanes (type V of align_vec.hpp).

#pragma once
#include <stdint.h>
#include "align_vec.hpp"
namespace qa {
typedef __m256i U;  // half a row: 16 lanes of 16 bits

// down1_held moves every 16-bit lane one place towards lane 0 and keeps ("holds") the value of the last lane.
// The shuffle puts word 8 in the first word of the low 128-bit half and word 15 in the first word of the
// high half. The per-half alignr by 2 bytes then appends them above words 1 to 7 and 9 to 15, so the shift crosses the
// halves and the last word is repeated.
QA_INLINE U down1_held(U v) {
    return _mm256_alignr_epi8(_mm256_shuffle_epi8(_mm256_permute2x128_si256(v, v, 0x11),
                                                  _mm256_setr_epi8(0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14,
                                                                   15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
                              v, 2);
}

// Full-row form: the low register takes its top word from the high register, and the high register holds its last word.
QA_INLINE V down1_held(const V& v) {
    V r;
    r.p[0] = _mm256_alignr_epi8(_mm256_permute2x128_si256(v.p[0], v.p[1], 0x21), v.p[0], 2);
    r.p[1] = down1_held(v.p[1]);
    return r;
}

// Traits of a band row of W lanes of 16 bits, for code templated on the band width. Only W = 32 is specialised here.
template <int W>
struct Row;
template <>
struct Row<32> {
    typedef V T;     // vector type that holds one row
    typedef Move M;  // re-aligns a row when the window moves
    static constexpr int BIT = 1;
    // get and put use aligned access: p must be 64-byte aligned.
    static T get(const void* p) { return ld(p); }
    static void put(void* p, const T& v) { st(p, v); }
    static T all(int x) { return all16(x); }         // x in every lane
    static T first(const T& v) { return word0(v); }  // lane 0 copied to every lane
};
}  // namespace qa

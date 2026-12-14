// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Portable 512-bit integer vector V: 32 signed 16-bit lanes, or 8 unsigned 64-bit lanes, held in two __m256i (AVX2).
// ld and st need 64-byte aligned memory; ldu takes any address. Lane 0 is the lowest address.

#pragma once
#include <cstdint>
#include <cstring>
#include <immintrin.h>

// Forces inlining, so that vectors stay in registers across these small wrappers.
#define QA_INLINE static inline __attribute__((always_inline))
namespace qa {
typedef __m256i P;     // register that V is built from
constexpr int NP = 2;  // number of P registers in one V

// QA_OP and QA_SI spell the name of a 256-bit intrinsic.
#define QA_OP(x) _mm256_##x
#define QA_SI(x) _mm256_##x##_si256

// The 512-bit vector as NP registers; p[0] holds the lowest lanes.
struct V {
    P p[NP];
};

// Function body that evaluates expr for each part k and returns the assembled V.
#define QA_EACH(expr)                           \
    V r;                                        \
    for (int k = 0; k < NP; ++k) r.p[k] = expr; \
    return r;

// Defines a two-operand function that applies op part by part.
#define QA_TWO(name, op) \
    QA_INLINE V name(const V& a, const V& b) { QA_EACH(op(a.p[k], b.p[k])) }

// ld, ldu, st: aligned load, unaligned load and aligned store of 64 bytes. all16 fills the 32 words with x (cut to 16
// bits), all64 fills the 8 quadwords. sad: sum of absolute byte differences in each group of 8 bytes, one sum per
// 64-bit lane. subu16 is unsigned and saturates at 0. madd16: signed products, adjacent pairs summed to 32 bits.
QA_INLINE V ld(const void* p){QA_EACH(QA_SI(load)((const P*)p + k))} QA_INLINE V
    ldu(const void* p){QA_EACH(QA_SI(loadu)((const P*)p + k))} QA_INLINE void st(void* p, const V& v) {
    for (int k = 0; k < NP; ++k) QA_SI(store)((P*)p + k, v.p[k]);
}
QA_INLINE V all16(int x){QA_EACH(QA_OP(set1_epi16)((short)x))} QA_INLINE V
    all64(uint64_t x){QA_EACH(QA_OP(set1_epi64x)((long long)x))} QA_TWO(sad, QA_OP(sad_epu8))
        QA_TWO(add16, QA_OP(add_epi16)) QA_TWO(sub16, QA_OP(sub_epi16)) QA_TWO(max16, QA_OP(max_epi16))
            QA_TWO(min16, QA_OP(min_epi16)) QA_TWO(subu16, QA_OP(subs_epu16)) QA_TWO(madd16, QA_OP(madd_epi16))
    // Turns a compare result (each word 0 or -1) into one bit per lane. packs works per 128-bit half, so
    // permute4x64 puts the bytes back in lane order.
    QA_INLINE uint32_t bits16(const V& m) {
    return (uint32_t)_mm256_movemask_epi8(_mm256_permute4x64_epi64(_mm256_packs_epi16(m.p[0], m.p[1]), 0xD8));
}

// Moves the words one lane up: r[l] = v[l-1], and r[0] = fill[0].
QA_INLINE V up1(const V& v, const V& fill) {
    V r;
    // alignr works per 128-bit half, so each half is paired with the half below it; fill[0] is first moved to the top
    // word of its half.
    r.p[0] = _mm256_alignr_epi8(v.p[0], _mm256_permute2x128_si256(v.p[0], _mm256_slli_si256(fill.p[0], 14), 0x02), 14);
    r.p[1] = _mm256_alignr_epi8(v.p[1], _mm256_permute2x128_si256(v.p[1], v.p[0], 0x03), 14);
    return r;
}

// Inclusive prefix maximum over the 32 words: r[l] = max(v[0], ..., v[l]). Zeros are shifted in, so v must not be
// negative.
QA_INLINE V running_max(const V& v) {
    V r;
    const P last = _mm256_set1_epi16(0x0F0E);  // shuffle control: copy word 7 of each 128-bit half
    for (int k = 0; k < 2; ++k) {
        P x = v.p[k];
        // Prefix maximum inside each 128-bit half; the byte shifts bring in zeros.
        x = _mm256_max_epi16(x, _mm256_slli_si256(x, 2));
        x = _mm256_max_epi16(x, _mm256_slli_si256(x, 4));
        x = _mm256_max_epi16(x, _mm256_slli_si256(x, 8));
        // Carries the top word of the low half into the high half.
        r.p[k] = _mm256_max_epi16(x, _mm256_shuffle_epi8(_mm256_permute2x128_si256(x, x, 0x08), last));
    }

    // Carries the top word of the first register into the whole second register.
    r.p[1] = _mm256_max_epi16(r.p[1], _mm256_shuffle_epi8(_mm256_permute2x128_si256(r.p[0], r.p[0], 0x11), last));
    return r;
}

// Broadcasts lane 0 to all 32 words.
QA_INLINE V word0(const V& v) {
    V r;
    r.p[0] = r.p[1] = _mm256_broadcastw_epi16(_mm256_castsi256_si128(v.p[0]));
    return r;
}

// Compare of the 8 quadwords: bit e is set where a[e] < b[e].
QA_INLINE unsigned lt64(const V& a, const V& b) {
    // The 64-bit compare is signed; the sign bits of the result give four mask bits per register.
    return unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(b.p[0], a.p[0]))) |
                    _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(b.p[1], a.p[1]))) << 4);
}

// Reads 8 bytes at p (any alignment) and zero-extends each to one 64-bit lane.
QA_INLINE V bytes_to64(const uint8_t* p) {
    V r;
    const __m128i x = _mm_loadl_epi64((const __m128i*)p);
    r.p[0] = _mm256_cvtepu8_epi64(x);
    r.p[1] = _mm256_cvtepu8_epi64(_mm_srli_si128(x, 4));
    return r;
}

// Sum of the 8 quadwords, cut to int.
QA_INLINE int sum64(const V& a) {
    const P s = _mm256_add_epi64(a.p[0], a.p[1]);
    const __m128i t = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    return _mm_cvtsi128_si32(_mm_add_epi64(t, _mm_srli_si128(t, 8)));
}

// Signed compare of the 32 words. Bit l of the result is set where a[l] > b[l]; eq16 does the same for equality.
QA_INLINE uint32_t gt16(const V& a, const V& b) {
    V r;
    for (int k = 0; k < NP; ++k) r.p[k] = QA_OP(cmpgt_epi16)(a.p[k], b.p[k]);
    return bits16(r);
}
QA_INLINE uint32_t eq16(const V& a, const V& b) {
    V r;
    for (int k = 0; k < NP; ++k) r.p[k] = QA_OP(cmpeq_epi16)(a.p[k], b.p[k]);
    return bits16(r);
}

// Lane moves from a row of 32 cells to the next row, which starts d columns further right (0 <= d <= 64). "Held" means
// that lanes reading past lane 31 repeat lane 31. Each move lays the vector and its padding out in a stack buffer and
// reads it back at an offset that depends on d.
struct Move {
    int d;
    explicit Move(int d_) : d(d_) {}
    // r[l] = v[l+d-1] where that lane exists, otherwise a value from outside, which must have all lanes equal.
    V diagonal(const V& v, const V& outside) const {
        // v sits at words 32 to 63 with padding on both sides, so a[31 + d + l] is v[l+d-1] or padding.
        alignas(64) int16_t a[128];
        st(a, outside);
        st(a + 32, v);
        st(a + 64, outside);
        st(a + 96, outside);
        return ldu(a + 31 + d);
    }
    // r[l] = v[min(l+d-1, 31)]; for d = 0, lane 0 comes from left, which must have all lanes equal.
    V diagonal_held(const V& v, const V& left) const {
        alignas(64) int16_t a[128];
        st(a, left);
        st(a + 32, v);
        const V e = all16(a[63]);  // lane 31 of v, repeated above it
        st(a + 64, e);
        st(a + 96, e);
        return ldu(a + 31 + d);
    }
    // r[l] = v[min(l+d, 31)].
    V above_held(const V& v) const {
        // Only words 0 to 95 are written, and this is what limits d to 64.
        alignas(64) int16_t a[128];
        st(a, v);
        const V e = all16(a[31]);
        st(a + 32, e);
        st(a + 64, e);
        return ldu(a + d);
    }
};
}  // namespace qa

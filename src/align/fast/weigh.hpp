// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast approximate cell weights for the dynamic-programming passes: how much pairing residue i of one chain with
// residue j of the other adds to S, judged against a few anchor pairs. For distances a and b to an anchor, phi is taken
// as f(a) + f(b) - |psi(a) - psi(b)|, with w the distance envelope, f = theta * w / 2 and psi'(d) = -w(d) / d; this
// holds to first order where a is near b. psi is coded as one byte per anchor, so a weight is a per-residue part of
// each side minus a scaled sum of absolute byte differences (SAD). Weights are int16 and come 32 columns at a time
// (qa::V). Buffers that receive them must be 64-byte aligned.

#pragma once
#include <stddef.h>
#include <stdint.h>
#include "align_vec.hpp"
#include "kern.hpp"

namespace kern {
// One chain's residues as seen from the anchor points: a table of slots, one per residue of a range or list, filled by
// see, see_list or see_blocks. At least 32 slots past n are filled as empty, so a 32-wide window may start at any slot
// below n. Owns its memory and is reused between calls.
struct Seen {
    uint64_t* code = nullptr;  // code[g * pitch + slot]: 8 anchor bytes of group g
    int32_t* own2 = nullptr;   // own[slot] repeated in both 16-bit halves
    int16_t* own = nullptr;    // round(scale * share * sum of f) + bias; none if empty
    // n slots; pitch is the row stride of code in elements; G groups of 8 anchors; mul / 32768 turns a
    // sum of byte differences into weight units.
    int n = 0, pitch = 0, G = 0, mul = 0;
    float share = 1;       // factor on own (not on bias), read by the see calls
    float scale = 0;       // weight units per unit of score
    int bias = 0;          // constant added to own of every real slot
    void* room = nullptr;  // owned 64-byte aligned block behind all arrays
    size_t bytes = 0;      // size of room
    Seen() = default;
    Seen(const Seen&) = delete;
    Seen& operator=(const Seen&) = delete;
    ~Seen();
};

// Highest scale the see calls support. mul is clamped to it but own is not, so a larger scale gives inconsistent
// weights.
constexpr float SCALE_MOST = 100.0f;

// Fills out with n slots for residues from .. from + n - 1 of X, seen from the T anchor points (px, py, pz) in X's
// coordinates, T from 1 to 64. scale is weight units per unit of score, at most SCALE_MOST and the same for both chains
// of a comparison; bias is added to own of every real slot. Indices outside the chain give empty slots whose own value
// is none. Throws std::bad_alloc if the buffer cannot grow.
void see(const XYZ& X, int from, int n, const float* px, const float* py, const float* pz, int T, float scale, int bias,
         int none, Seen& out);

// As see, but slot s holds residue list[s]; entries outside 0 .. X.n - 1 give empty slots.
void see_list(const XYZ& X, const int32_t* list, int n, const float* px, const float* py, const float* pz, int T,
              float scale, int bias, int none, Seen& out);

// As see_list, for the column side b of Cells only; n must be a multiple of 32. The codes of each
// block of slots are stored in the lane order that lets Cells::at return weights in list order without a final permute.
// It does not fill own2, so the result cannot serve as the row side a.
void see_blocks(const XYZ& X, const int32_t* list, int n, const float* px, const float* py, const float* pz, int T,
                float scale, int bias, int none, Seen& out);

// Reads the q_weigh_* options and rebuilds the distance-to-byte table. Call once before any thread uses this file.
void weigh_set_up_from_options();

// Weights of the 32 cells (row slot r of a, column slots c .. c + 31 of b): a.own[r] + b.own[c + e] - round(SAD * a.mul
// / 32768). G is the group count known at compile time. Both tables need matching anchors and the same scale; the sums
// do not saturate, so scale, bias and none must keep them within int16.
template <int G>
QA_INLINE qa::V weigh(const Seen& a, int r, const Seen& b, int c) {
    const uint64_t *p = a.code + r, *q = b.code + c;
    const int Gn = G;
    qa::V out;
    const __m256i mul = _mm256_set1_epi16((short)a.mul), own = _mm256_set1_epi32(a.own2[r]),
                  order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    __m256i s[8] = {};
#pragma GCC unroll 8
    for (int g = 0; g < Gn; ++g, p += a.pitch, q += b.pitch) {
        const __m256i x = _mm256_set1_epi64x((long long)p[0]);
        for (int e = 0; e < 8; ++e) {
            const __m256i t = _mm256_sad_epu8(x, _mm256_loadu_si256((const __m256i*)(q + 4 * e)));
            s[e] = g ? _mm256_add_epi32(s[e], t) : t;
        }
    }
    for (int h = 0; h < 2; ++h) {
        // The two packs interleave column pairs across the 128-bit halves; the permute restores column order.
        const __m256i t =
            _mm256_permutevar8x32_epi32(_mm256_packs_epi32(_mm256_packs_epi32(s[4 * h], s[4 * h + 1]),
                                                           _mm256_packs_epi32(s[4 * h + 2], s[4 * h + 3])),
                                        order);
        out.p[h] = _mm256_add_epi16(
            _mm256_sub_epi16(_mm256_loadu_si256((const __m256i*)(b.own + c + 16 * h)), _mm256_mulhrs_epi16(t, mul)),
            own);
    }
    return out;
}

// Row cursor for full-matrix passes: row(r) fixes the row slot of a, at(c) returns the weights of column slots c .. c +
// 31 of b. c must be a multiple of 32 and b must come from see_blocks.
template <int G>
struct Cells {
    int r = 0;
    const uint64_t *p, *q;
    const int16_t* bo;
    const int32_t* ao;
    int Gn, pa, pb;
    __m256i mul, own, x0;
    Cells(const Seen& a_, const Seen& b_)
        : p(a_.code), q(b_.code), bo(b_.own), ao(a_.own2), Gn(G ? G : a_.G), pa(a_.pitch), pb(b_.pitch),
          mul(_mm256_set1_epi16((short)a_.mul)), own(mul), x0(mul) {}
    __attribute__((always_inline)) void row(int r_) {
        r = r_;
        own = _mm256_set1_epi32(ao[r]);
        x0 = _mm256_set1_epi64x((long long)p[r]);
    }
    __attribute__((always_inline)) qa::V at(int c) const {
        qa::V out;
        for (int h = 0; h < 2; ++h) {
            const __m256i* v = (const __m256i*)(q + c + 16 * h);
            __m256i s0 = _mm256_sad_epu8(x0, v[0]), s1 = _mm256_sad_epu8(x0, v[1]), s2 = _mm256_sad_epu8(x0, v[2]),
                    s3 = _mm256_sad_epu8(x0, v[3]);
            for (int g = 1; g < (G ? G : Gn); ++g) {
                const __m256i x = _mm256_set1_epi64x((long long)p[(size_t)g * pa + r]);
                v += pb / 4;  // pitch counted in 256-bit vectors
                s0 = _mm256_add_epi32(s0, _mm256_sad_epu8(x, v[0]));
                s1 = _mm256_add_epi32(s1, _mm256_sad_epu8(x, v[1]));
                s2 = _mm256_add_epi32(s2, _mm256_sad_epu8(x, v[2]));
                s3 = _mm256_add_epi32(s3, _mm256_sad_epu8(x, v[3]));
            }
            out.p[h] = _mm256_add_epi16(
                _mm256_sub_epi16(_mm256_load_si256((const __m256i*)(bo + c + 16 * h)),
                                 _mm256_mulhrs_epi16(
                                     _mm256_packs_epi32(_mm256_packs_epi32(s0, s1), _mm256_packs_epi32(s2, s3)), mul)),
                own);
        }
        return out;
    }
};

// Banded form of weigh: for each row slot r below rows, writes to out + 32 * r the weights of columns c0[r] .. c0[r] +
// 31. c0 holds residue numbers and c_first is the residue in slot 0 of b. out must be 64-byte aligned.
void weigh_band(const Seen& a, int rows, const Seen& b, const int* c0, int c_first, int16_t* out);

// Band weights against an alignment m of L pairs in rising order: T pairs spread evenly over m (offset varied by turn)
// serve as anchors, each standing for L / T pairs. H[32 * r + e] gets scale times the estimated gain in S of pairing
// residue i0 + r of A with j0[r] + e of B; j0 must not decrease. none, a large negative number, is added to every cell
// outside a chain rather than stored in it. T is clamped to L and to 64; H is 64-byte aligned. a and b are work space.
// Returns the scale used, which is lower than asked if the per-anchor factor hits SCALE_MOST.
float list_weights(const XYZ& A, const XYZ& B, const Pair* m, int L, int i0, int rows, const int* j0, int T, int turn,
                   float scale, int none, Seen& a, Seen& b, int16_t* H);

// Scores a sample of C pairs (1 to 64) against each other at QUICK accuracy. The pair with the most
// negative net contribution is removed (struck) and the nets are updated, until none is negative. Returns a mask with
// bit k set if m[k] survives.
uint64_t sample_net(const XYZ& A, const XYZ& B, const Pair* m, int C);
}  // namespace kern

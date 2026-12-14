// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Far field of a band of alignment cells: for each wanted cell (i, j), the sum of score terms phi against all anchor
// pairs more than h residues away from it along both chains. It uses packed integers: two anchors per 32-bit word, each
// with a fixed-point log distance and a distance envelope. It approximates phi as (0.2 - |ln a - ln b|) * e(a) * e(b)
// with e(d) = exp(-d^2 / 800).

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include "kern.hpp"
#include "kterm.hpp"
namespace kern {
namespace {
constexpr int PER = 2;  // anchors packed into one 32-bit word, 16 bits each

// Fixed-point units per natural log of a distance: log2 of the squared distance is kept with 10 fraction bits.
constexpr float LN = 1024 * 2 / 0.69314718f;

// BACK undoes LN and the 2^10 scale of chain A's envelope. FILL is clamped to the largest squared distance, where A's
// envelope truncates to zero.
constexpr float BACK = 1 / (LN * 1024), FILL = 1e9f;

// ONE adds 1 to every packed counter of a word, PART selects the lowest counter.
constexpr int32_t ONE = 0x10001, PART = 0xffff;

// RING: columns of chain B kept in a ring buffer. PB: its pitch, with 16 spare columns that mirror the start. ROWS:
// rows of the band handled together.
constexpr int RING = 64, PB = RING + 16, ROWS = 4;

// vs has one 16-bit lane per residue and anchor; vw is the same, unsigned, for wrap-around subtraction.
typedef int16_t vs __attribute__((vector_size(4 * W)));
typedef uint16_t vw __attribute__((vector_size(4 * W)));
constexpr int COUNT = 0x10000;  // adds 0 to the low counter of a word and 1 to the high one

// Upper 16 bits of the unsigned 16-bit products.
KERN_INLINE vw upper(vw a, vw b) {
    return (vw)_mm256_mulhi_epu16((__m256i)a, (__m256i)b);
}

// For W residues of X (consecutive from i and clamped to the chain, or taken from list) and K words of anchors, writes
// the packed log distances to L and the packed envelopes to E. p holds 4 coefficients per anchor; rows of L and E are
// pitch words apart. The envelope is exp(-d^2 / 800) times 2^bits_, so that the product over both chains approximates
// exp(-(d / 20)^2).
KERN_INLINE void lay_words(const XYZ& X, int i, const int32_t* list, const float* p, int K, int bits_, int32_t* L,
                           int32_t* E, int pitch) {
    vf x = {}, y = {}, z = {};
    if (!list && i >= 0 && i + W <= X.n) {
        x = load(X.x + i);
        y = load(X.y + i);
        z = load(X.z + i);
    } else
        for (int l = 0; l < W; ++l) {
            const int o = list ? list[l] : std::min(std::max(i + l, 0), X.n - 1);
            x[l] = X.x[o];
            y[l] = X.y[o];
            z[l] = X.z[o];
        }
    const vf q = fma(x, x, fma(y, y, z * z)), most = all(8000.0f), by = all(1.44269504f / 800 * 8388608.0f),
             at = all((127 + bits_ - 0.0573f) * 8388608.0f);
    for (int k = 0; k < K; ++k, p += 8, L += pitch, E += pitch) {
        // Squared distances are held to 1 to 8000 A^2. This keeps the envelope exponent valid and differences of the
        // log words, which are stored modulo 65536, within a signed 16-bit lane.
        const vf u = vmax(vmin(fma(x, all(p[0]), fma(y, all(p[1]), fma(z, all(p[2]), q + p[3]))), most), all(1.0f)),
                 v = vmax(vmin(fma(x, all(p[4]), fma(y, all(p[5]), fma(z, all(p[6]), q + p[7]))), most), all(1.0f));
        // Float bits read as a fixed-point log2 with 10 fraction bits; the f * (1 - f) term below bends the linear
        // mantissa toward the true log.
        const vw w = (vw)(((vu)u >> 13 & 0xffff) | ((vu)v << 3 & 0xffff0000u)), f = w << 6;
        *(viu*)L = (vi)(w + upper(upper(f, ~f), vw{} + uint16_t(353)));
        // Power of two made by writing a linear function into the float's exponent field, then rounded down to an
        // integer.
        *(viu*)E = __builtin_convertvector((vf) __builtin_convertvector(fnma(u, by, at), vi), vi) |
                   __builtin_convertvector((vf) __builtin_convertvector(fnma(v, by, at), vi), vi) << 16;
    }
}

// (0.2 * LN - |la - lb|) times the envelope of B (scaled 2^15, taken by mulhrs) times the envelope of A,
// summed over the two anchors.
template <bool SOME>
KERN_INLINE vi two(vi acc, int32_t la, int32_t ea, vi lb, vi eb, vs past, vs wide) {
    __m256i x =
        _mm256_mulhrs_epi16(_mm256_sub_epi16(_mm256_set1_epi16(short(THETA * LN + 0.5f)),
                                             _mm256_abs_epi16(_mm256_sub_epi16((__m256i)lb, _mm256_set1_epi32(la)))),
                            (__m256i)eb);
    if (SOME)
        x = _mm256_and_si256(x, _mm256_cmpeq_epi16(_mm256_max_epu16((__m256i)past, (__m256i)wide), (__m256i)past));
    return acc + (vi)_mm256_madd_epi16(x, _mm256_set1_epi32(ea));
}
}  // namespace

void far_field(const XYZ& A, const XYZ& B, const Pair* m, int T, int i0, int rows, const int* j0,
               const uint32_t* wanted, int h, float* F, Scratch& ws) {
    if (rows <= 0) return;
    // K is the number of anchor words. Columns are counted from c0 = j0[0]; the code relies on j0 not decreasing
    // with the row.
    const int K = (T + PER - 1) / PER, c0 = j0[0], cols = j0[rows - 1] + 32 - c0 + 2 * W;
    constexpr int pa = W, pb = PB;
    // One scratch block: anchor coefficients for A then B, words of W rows of A, the ring of B words, anchor counts
    // per column and per row, and the list of used rows.
    float* p =
        ws.need((size_t)8 * PER * K + W + (size_t)2 * K * (pa + pb) + cols + 2 * (size_t)rows + 4 * h + 4 * W);
    int32_t *LA = (int32_t*)(p + 8 * PER * K), *EA_ = LA + (size_t)K * pa, *LB = EA_ + (size_t)K * pa,
            *EB_ = LB + (size_t)K * pb, *low = EB_ + (size_t)K * pb, *rank_a = low + cols + 2 * h + 1,
            *used = rank_a + rows + 2 * h + 1;
    // Coefficients (-2x, -2y, -2z, |c|^2) per anchor, so a squared distance costs three multiply-adds. Slots past T
    // become padding anchors.
    for (int k = 0; k < PER * K; ++k)
        for (int s = 0; s < 2; ++s) {
            const XYZ& X = s ? B : A;
            float* o = p + 4 * PER * K * s + 4 * k;
            if (k >= T) {
                o[0] = o[1] = o[2] = 0;
                o[3] = FILL;
                continue;
            }
            const int i = s ? m[k].second : m[k].first;
            const float x = X.x[i], y = X.y[i], z = X.z[i];
            o[0] = -2 * x;
            o[1] = -2 * y;
            o[2] = -2 * z;
            o[3] = x * x + y * y + z * z;
        }
    // under[x] is the number of anchors whose residue lies before from + x - h, repeated in every packed counter.
    // Since anchors are in chain order, entries x and x + 2h + 1 bound the indices of the anchors within h of
    // residue from + x.
    auto ranks = [&](int32_t* under, int from, int n, bool second) {
        std::fill(under, under + n, 0);
        int before = 0;
        for (int k = 0; k < T; ++k) {
            const int x = (second ? m[k].second : m[k].first) - from + h + 1;
            if (x <= 0) before = int32_t(uint32_t(before) + uint32_t(ONE));
            else if (x < n) under[x] = ONE;
        }
        for (int x = 0; x < n; ++x) under[x] = before = int32_t(uint32_t(before) + uint32_t(under[x]));
    };
    ranks(low, c0, cols + 2 * h + 1, true);
    ranks(rank_a, i0, rows + 2 * h + 1, false);
    const int32_t* high = low + 2 * h + 1;
    int many = 0;
    // List of rows with at least one wanted cell, padded by W entries so that a full vector can be read.
    for (int r = 0; r < rows; ++r) {
        used[many] = i0 + r;
        many += wanted[r] != 0;
    }
    for (int l = 0; l < W; ++l) used[many + l] = i0;
    int held[RING / W];  // column block held in each ring slot, -1 if none
    std::fill(held, held + RING / W, -1);
    // Takes n rows per turn; the words of A are laid out anew for every W used rows.
    for (int u = 0, n; u < many; u += n) {
        if (u % W == 0)
            lay_words(A, used[u], used[u + W - 1] - used[u] == W - 1 ? nullptr : used + u, p, K, 10, LA, EA_, pa);
        const int base = j0[used[u] - i0];
        int lo_a[ROWS], hi_a[ROWS];
        uint64_t mine[ROWS] = {}, want = 0;
        n = 0;
        // A group holds up to ROWS rows from the same block of W that are close together and whose column starts
        // differ by at most 32, so their masks fit one 64-bit word.
        for (const int most = std::min({ROWS, many - u, W - u % W}); n < most; ++n) {
            const int r = used[u + n] - i0;
            if (used[u + n] - used[u] > 2 * ROWS || j0[r] - base > 32) break;
            want |= mine[n] = (uint64_t)wanted[r] << (j0[r] - base);
        }
        // Near-window bounds per row; missing rows repeat the last one so the inner loops always run ROWS wide.
        for (int e = 0; e < ROWS; ++e) {
            const int r = used[u + std::min(e, n - 1)] - i0;
            lo_a[e] = rank_a[r];
            hi_a[e] = rank_a[r + 2 * h + 1];
        }
        {
            // Handles W columns per turn, starting at the lowest wanted column of the group.
            while (want) {
                const int e0 = __builtin_ctzll(want), c = base + e0 - c0;
                const uint64_t here = want >> e0 & ((1ull << W) - 1);
                want &= ~(here << e0);
                // Lays out the B words of the column blocks touched, unless the ring already holds them.
                for (int t = c / W; t <= (c + 63 - __builtin_clzll(here)) / W; ++t)
                    if (const int at = t % (RING / W); held[at] != t) {
                        held[at] = t;
                        lay_words(B, c0 + t * W, nullptr, p + 4 * PER * K, K, 15, LB + at * W, EB_ + at * W, pb);
                        // Mirrors slot 0 past the end of the ring so that unaligned loads need not wrap. LB and EB_
                        // are adjacent, hence 2 * K rows.
                        if (at == 0)
                            for (int k = 0; k < 2 * K; ++k)
                                *(viu*)(LB + (size_t)k * pb + RING) = *(const viu*)(LB + (size_t)k * pb);
                    }
                // Only words from to till - 1 can hold a near anchor for some cell of this block; the others skip
                // the mask.
                const int from = std::min(lo_a[0] & PART, low[c] & PART) / PER,
                          till = std::min(
                              K, (std::max(hi_a[ROWS - 1] & PART, high[c + 63 - __builtin_clzll(here)] & PART) +
                                  PER - 1) /
                                     PER);
                const vs l_ = (vs) * (const viu*)(low + c), h_ = (vs) * (const viu*)(high + c);
                vs lo[ROWS], hi[ROWS];
                vi s[ROWS] = {};
                // Per cell, the window of anchor indices within h in either chain: its start lo and its width hi.
                for (int e = 0; e < ROWS; ++e) {
                    const vs a_ = (vs)(vi{} + lo_a[e]), b_ = (vs)(vi{} + hi_a[e]);
                    lo[e] = l_ < a_ ? l_ : a_;
                    hi[e] = (vs)((vw)(h_ > b_ ? h_ : b_) - (vw)lo[e]);
                }
                // Lanes past the last wanted column may read stale ring contents; their sums are never stored.
                const int32_t *a = LA + u % W, *ea = EA_ + u % W, *b = LB + c % RING, *eb = EB_ + c % RING;
                int k = 0;
                auto plain = [&](int to) __attribute__((always_inline)) {
                    for (; k < to; ++k, a += pa, ea += pa, b += pb, eb += pb) {
                        const vi x = *(const viu*)b, y = *(const viu*)eb;
                        for (int e = 0; e < ROWS; ++e) s[e] = two<false>(s[e], a[e], ea[e], x, y, vs{}, vs{});
                    }
                };
                plain(from);
                for (; k < till; ++k, a += pa, ea += pa, b += pb, eb += pb) {
                    // Index of each anchor of word k, one per lane. An unsigned compare of at - lo with the width
                    // tests both window ends at once.
                    const vs at = (vs)(vi{} + int32_t(uint32_t(PER * k) * uint32_t(ONE) + COUNT));
                    const vi x = *(const viu*)b, y = *(const viu*)eb;
                    for (int e = 0; e < ROWS; ++e)
                        s[e] = two<true>(s[e], a[e], ea[e], x, y, (vs)((vw)at - (vw)lo[e]), hi[e]);
                }
                plain(K);
                // Converts the sums to score units and stores only the cells each row asked for.
                for (int e = 0; e < n; ++e) {
                    const uint32_t put = uint32_t(mine[e] >> e0 & ((1ull << W) - 1));
                    if (!put) continue;
                    const vf f = __builtin_convertvector(s[e], vf) * BACK;
                    const int r = used[u + e] - i0, at = base + e0 - j0[r];
                    float* out = F + 32 * (size_t)r;
                    for (uint32_t y = put; y; y &= y - 1) out[at + __builtin_ctz(y)] = f[__builtin_ctz(y)];
                }
            }
        }
    }
}
}  // namespace kern

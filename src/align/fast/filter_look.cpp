// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// First stage of the filter ("look"): scores every pair of chains by a local alignment of their byte descriptors, hands
// the raw scores on as priors, and frees the data that only this stage needs. Scores are 16-bit
// integers: in look() a sum beyond 16 bits wraps round and leaves the best so far standing; the trace code stops at
// 32767. filter_trace.hpp is included at the end and uses the helpers here.
// References: the outline (a local alignment over residue descriptions) follows the Foldseek (van Kempen et al., Nat.
// Biotechnol. 2024) and Reseek (Edgar, Bioinformatics 2024) papers; SIMD lanes over many chains at once, T. Rognes,
// BMC Bioinformatics 12 (2011) 221.

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include "filter.hpp"
#include "queue.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <emmintrin.h>
#include <immintrin.h>

namespace qf {
namespace {
// Integer score units per 1.0 of the gap knobs (open, extend, trace_open, trace_extend, trace_add). Equals SCALE *
// SCALE of filter_desc.cpp, so that a product of two descriptor bytes is in the same units.
constexpr float UNIT = 36.0f;

// Used by the trace code: largest allowed row step, and number of matrix rows summarised by one tile of maxima.
constexpr int MOST_STEP = 4, TILE = 16;

// Number of matrix rows when every step-th residue of an n-residue chain is used.
inline int rows_of(int n, int step) { return (n + step - 1) / step; }

// Residue index of sampled row r: the middle of its window of step residues, clamped to the last residue.
inline int place_of(int r, int n, int step) { return std::min(n - 1, r * step + step / 2); }

// End column as handed to the caller. Above a best score of 21000 a later sum may have wrapped round 16 bits, so the
// true end is not known and 65535 is returned instead.
inline uint16_t end_of(int best, int at) { return uint16_t(best > 21000 ? 65535 : at); }

// Working memory of one thread.
struct LookScratch {
    Block cols, state;   // interleaved target columns; matrix state
    int group = -1;      // first chain of the group held in cols, -1 if none
};
// LANES: targets scored at once, one per 16-bit lane. COL: bytes per column position, 8 vectors of byte pairs and 1
// vector of 16-bit start values.
constexpr int LANES = 16, COL = 288;

// Interleaves the columns of chains first to N-1 (at most LANES) into out, two descriptor bytes per lane and vector.
// f[first] must be the longest chain of the group.
void lay_group(const std::vector<FChain>& f, int first, int N, uint8_t* out) {
    const int L = f[size_t(first)].n;
    if (L) std::memset(out, 0, size_t(L) * COL);
    for (int w = 0; w < LANES; ++w) {
        const FChain* c = first + w < N ? &f[size_t(first + w)] : nullptr;
        const int n = c ? c->n : 0;
        for (int j = 0; j < L; ++j) {
            uint8_t* b = out + size_t(j) * COL;
            // Positions past the end of a chain, and unused lanes, get a strongly negative score.
            uint16_t st = uint16_t(-8000);
            if (j < n) {
                st = uint16_t(c->start[size_t(j)]);
                for (int g = 0; g < 8; ++g) std::memcpy(b + g * 32 + w * 2, &c->col[size_t(j) * 16 + g * 2], 2);
            }
            std::memcpy(b + 256 + w * 2, &st, 2);
        }
    }
}

// Copies each pair of row bytes into both halves of a 32-bit word, ready to broadcast as the unsigned operand of
// _mm256_maddubs_epi16.
inline void doubled(const uint8_t* a, uint32_t* o) {
    for (int g = 0; g < 8; ++g) o[g] = (uint32_t(a[2 * g]) | uint32_t(a[2 * g + 1]) << 8) * 0x10001u;
}

// Best local alignment scores of the picked rows of q against the L columns of a group, one target a lane, and the
// columns where they are reached. state must hold the matrix state and, after it, 32 bytes per query row.
void look_group(const FChain& q, const uint8_t* cols, int L, int open, int ext, uint8_t* state, int16_t* out,
                int16_t* where) {
    const int m = q.rows;
    const size_t room = size_t(m + 1) * (RING + 1) * 32;
    std::memset(state, 0, room);
    // The doubled query rows are stored behind the matrix state.
    uint32_t* rows = reinterpret_cast<uint32_t*>(state + room);
    for (int i = 0; i < m; ++i) doubled(&q.picked[size_t(i) * 16], rows + i * 8);
    const __m256i vo = _mm256_set1_epi16(short(open)), ve = _mm256_set1_epi16(short(ext));
    __m256i best = _mm256_setzero_si256(), before = best, at = best;
    for (int j = 0; j < L; ++j) {
        const __m256i* b = reinterpret_cast<const __m256i*>(cols + size_t(j) * COL);
        __m256i r[8];
        for (int k = 0; k < 8; ++k) r[k] = b[k];
        const int ph = j & (RING - 1);
        const int32_t* back = &q.back[size_t(ph) * m];
        const uint32_t* a = rows;
        __m256i *G = reinterpret_cast<__m256i*>(state) + RING + 1, up = _mm256_setzero_si256();
        for (int i = 0; i < m; ++i, a += 8, G += RING + 1) {
            // q.back holds offsets for 64-byte slots; the slots here are 32 bytes, hence the shift.
            __m256i M =
                _mm256_add_epi16(b[8], _mm256_load_si256(reinterpret_cast<const __m256i*>(state + (back[i] >> 1))));
            // The additions work modulo 2^16, so partial sums may wrap; the total is right because every cell score
            // fits 16 bits.
            for (int k = 0; k < 8; ++k)
                M = _mm256_add_epi16(M, _mm256_maddubs_epi16(_mm256_set1_epi32(int(a[k])), r[k]));
            // The gap values are never negative, so the unsigned saturating subtraction also clamps at zero.
            up = _mm256_max_epi16(_mm256_subs_epu16(_mm256_max_epi16(up, G[0]), ve), M);
            best = _mm256_max_epi16(best, M);
            G[0] = up;
            G[1 + ph] = _mm256_max_epi16(M, _mm256_subs_epu16(up, vo));
        }
        at = _mm256_blendv_epi8(at, _mm256_set1_epi16(short(j)), _mm256_cmpgt_epi16(best, before));
        before = best;
    }
    _mm256_store_si256(reinterpret_cast<__m256i*>(out), best);
    _mm256_store_si256(reinterpret_cast<__m256i*>(where), at);
}
}  // namespace

// Relies on f being ordered from the longest to the shortest chain: the first chain of a group, or the
// first target that counts, sets the number of columns that are run.
void look(const std::vector<FChain>& f, unsigned threads, float* raw, uint16_t* end) {
    const int N = int(f.size()), open = int(std::lround(knobs.open * UNIT)),
              ext = int(std::lround(knobs.extend * UNIT));
    // Position of pair (i, j), i < j, in the row-major upper triangle.
    auto index = [&](size_t i, size_t j) { return i * (2 * size_t(N) - i - 1) / 2 + (j - i - 1); };
    std::vector<LookScratch> sc(threads);
    // Dynamic programming over the chain list: cuts targets 1 to N-1 into groups of at most LANES so that the total
    // of query rows times columns is least. cost[e] is the least cost for targets below e, cut[e] the start of the
    // last group.
    std::vector<double> rows(size_t(N) + 1, 0), cost(size_t(N) + 1, 0);
    std::vector<int> cut(size_t(N) + 1, 1);
    for (int q = 0; q < N; ++q) rows[size_t(q) + 1] = rows[size_t(q)] + f[size_t(q)].rows;
    for (int e = 2; e <= N; ++e) {
        double within = 0;
        cost[size_t(e)] = 1e300;
        for (int a = e - 1; a >= 1 && a >= e - LANES; --a) {
            // Group [a, e): all queries before a run over f[a].n columns; queries inside the group are counted in
            // within.
            const double c = cost[size_t(a)] + within + rows[size_t(a)] * f[size_t(a)].n;
            if (c < cost[size_t(e)]) {
                cost[size_t(e)] = c;
                cut[size_t(e)] = a;
            }
            // Query a-1, once inside the group, runs over the columns of its first target a.
            within += double(f[size_t(a) - 1].rows) * f[size_t(a)].n * (a > 1);
        }
    }
    constexpr int PIECE = 32;  // queries per job
    // Targets first to end-1 against up to PIECE queries starting at q.
    struct Job {
        int first, end, q;
    };
    std::vector<Job> jobs;
    for (int e = N; e > 1; e = cut[size_t(e)])
        for (int q = 0; q < e - 1; q += PIECE) jobs.push_back({cut[size_t(e)], e, q});
    // Groups run from the front of the list. Jobs of one group stay adjacent, so a thread can often reuse its
    // laid-out columns.
    std::reverse(jobs.begin(), jobs.end());
    share_out(jobs.size(), 1, threads, [&](unsigned me, size_t b, size_t) {
        LookScratch& s = sc[me];
        const int first = jobs[b].first, last = jobs[b].end - 1;
        if (s.group != first) {
            s.cols.need(size_t(f[size_t(first)].n) * COL);
            lay_group(f, first, last + 1, s.cols.p);
            s.group = first;
        }
        for (int q = jobs[b].q; q < std::min(last, jobs[b].q + PIECE); ++q) {
            const FChain& Q = f[size_t(q)];
            // Only targets after q count. Lanes below lo are computed but ignored, and f[lo].n columns suffice for
            // the rest.
            const int lo = std::max(first, q + 1);
            // Half of this room is the matrix state and the rest holds the doubled query rows.
            s.state.need(size_t(Q.rows + 1) * (RING + 1) * 64);
            alignas(64) int16_t out[LANES], where[LANES];
            look_group(Q, s.cols.p, f[size_t(lo)].n, open, ext, s.state.p, out, where);
            for (int t = lo; t <= last; ++t) {
                raw[index(size_t(q), size_t(t))] = out[t - first];
                if (end) end[index(size_t(q), size_t(t))] = end_of(out[t - first], where[t - first]);
            }
        }
    });
}

// The prior of a pair is its raw score: two chains give no background to correct it by.
void priors(const std::vector<FChain>& f, const float* raw, float* prior) {
    const size_t N = f.size();
    for (size_t i = 0, k = 0; i < N; ++i)
        for (size_t j = i + 1; j < N; ++j, ++k)
            prior[k] = raw[k];
}

// Frees what only look() reads and lays out each chain's columns for the trace. The trace reads the laid-out
// form only, so the plain columns are freed too.
void after_look(std::vector<FChain>& f) {
    for (FChain& c : f) {
        std::vector<uint8_t>().swap(c.picked);
        std::vector<int32_t>().swap(c.back);
    }
    for (FChain& c : f) {
        lay_columns(c);
        std::vector<int8_t>().swap(c.col);
        std::vector<int32_t>().swap(c.start);
    }
}
#include "filter_trace.hpp"
}  // namespace qf

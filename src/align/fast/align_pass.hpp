// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// SIMD helpers on groups of 16 floats or ints, the choice of residues that lie near a set of anchor points, and the
// buffers shared by the dynamic programming passes. Has no include guard: it is included inside namespace qa by
// align.cpp, polish.cpp and sweep.cpp, after align.hpp and align_half.hpp. Everything sits in an anonymous namespace,
// so each including file gets its own copy.
// Reference: the full passes in align_fast.hpp use the striped layout of M. Farrar, Bioinformatics 23 (2007) 156.

namespace {
// Groups of 16 floats or 16 ints, 64 bytes. The compiler splits them into narrower registers.
typedef float F16 __attribute__((vector_size(64)));
typedef int32_t I16 __attribute__((vector_size(64)));

// The same 16 floats for loads from any float address.
typedef float F16u __attribute__((vector_size(64), aligned(4), may_alias));
const I16 LANE16 = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
QA_INLINE F16 f16(const float* p) { return *reinterpret_cast<const F16u*>(p); }

// Halves views a group of 16 lanes as two 256-bit registers.
struct Halves {
    __m256 a, b;
    explicit Halves(F16 v) { std::memcpy(this, &v, 64); }
};

// Joins two 256-bit registers into one group of 16 lanes, a in lanes 0 to 7.
QA_INLINE F16 whole(__m256 a, __m256 b) {
    F16 v;
    std::memcpy(&v, &a, 32);
    std::memcpy(reinterpret_cast<char*>(&v) + 32, &b, 32);
    return v;
}

// Smallest of the 16 lanes.
QA_INLINE float least(F16 v) {
    const Halves h(v);
    const __m256 x = _mm256_min_ps(h.a, h.b);
    __m128 y = _mm_min_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    y = _mm_min_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_min_ss(y, _mm_shuffle_ps(y, y, 1)));
}

// Number of the first lane equal to m. At least one lane must equal m, otherwise the result is undefined.
QA_INLINE int first_of(F16 v, float m) {
    const Halves h(v);
    const __m256 x = _mm256_set1_ps(m);
    return __builtin_ctz(_mm256_movemask_ps(_mm256_cmp_ps(h.a, x, _CMP_EQ_OQ)) |
                         _mm256_movemask_ps(_mm256_cmp_ps(h.b, x, _CMP_EQ_OQ)) << 8);
}

// Bit l of the result is set where a[l] < b[l]; bits 16 and up are zero.
QA_INLINE uint32_t under(F16 a, F16 b) {
    const Halves x(a), y(b);
    return uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(x.a, y.a, _CMP_LT_OQ)) |
                    _mm256_movemask_ps(_mm256_cmp_ps(x.b, y.b, _CMP_LT_OQ)) << 8);
}

// Largest of the 16 lanes.
QA_INLINE int greatest(I16 v) {
    const Halves h((F16)v);
    const __m256i x = _mm256_max_epi32((__m256i)h.a, (__m256i)h.b);
    __m128i y = _mm_max_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    y = _mm_max_epi32(y, _mm_shuffle_epi32(y, 0x4E));
    return _mm_cvtsi128_si32(_mm_max_epi32(y, _mm_shuffle_epi32(y, 0xB1)));
}

// As first_of above, for ints.
QA_INLINE int first_of(I16 v, int m) {
    const Halves h((F16)v);
    const __m256i x = _mm256_set1_epi32(m);
    return __builtin_ctz(_mm256_movemask_ps((__m256)_mm256_cmpeq_epi32((__m256i)h.a, x)) |
                         _mm256_movemask_ps((__m256)_mm256_cmpeq_epi32((__m256i)h.b, x)) << 8);
}

// Square root of each lane.
QA_INLINE F16 root(F16 v) {
    const Halves h(v);
    return whole(_mm256_sqrt_ps(h.a), _mm256_sqrt_ps(h.b));
}

// Lane l of the result is p[at[l]].
QA_INLINE F16 gather(const float* p, I16 at) {
    F16 v;
    for (int l = 0; l < 16; ++l) v[l] = p[at[l]];
    return v;
}

// OWN is the number of 32-bit lanes in one register. Loops that compare or take maxima use this width, because GCC
// expands a comparison of vectors wider than a register lane by lane.
constexpr int OWN = 8;

// Vectors of OWN floats or ints; the types ending in u allow loads and stores at any 4-byte address.
typedef float FW __attribute__((vector_size(4 * OWN)));
typedef FW FWu __attribute__((aligned(4), may_alias));
typedef int32_t IW __attribute__((vector_size(4 * OWN)));
typedef IW IWu __attribute__((aligned(4), may_alias));
QA_INLINE FW fw(const float* p) { return *reinterpret_cast<const FWu*>(p); }
QA_INLINE IW iw(const int32_t* p) { return *reinterpret_cast<const IWu*>(p); }

// Larger of a and b in each lane.
QA_INLINE FW most(FW a, FW b) { return (FW)_mm256_max_ps((__m256)a, (__m256)b); }

// Stands for minus infinity (a state that cannot be reached) in the 16-bit dynamic programming passes.
constexpr int NONE = -16000;

// Number of bits by which cell scores and the gap cost are shifted right for a problem with this many rows. Longer
// problems get coarser scores so that the best path sum still fits in a 16-bit word.
inline int more_shift(int rows) {
    return rows <= 600 ? 0 : rows <= 1200 ? 1 : rows <= 2400 ? 2 : rows <= 4800 ? 3 : rows <= 9600 ? 4 : 6;
}

// For each residue i in [from, to) of chain c, writes to out[i - from] the mean over the T anchor points (px, py, pz)
// of max(0, 1 - d^2 / far^2), a value in 0 to 1. T is at most 64; out is written in blocks of 16, so it needs room for
// the count rounded up to 16.
inline void nearness(const AChain& c, int from, int to, const float* px, const float* py, const float* pz, int T,
                     float far, float* out) {
    const float *x = c.c->x.data() + from, *y = c.c->y.data() + from, *z = c.c->z.data() + from, k = 1 / (far * far);
    const int n = to - from;
    const float share = 1.0f / T;
    // Per anchor, the coefficients of the linear form e(X) = (1 - (|p|^2 - 2 p.X) / far^2) / T. The term |X|^2 is kept
    // apart in Q.
    alignas(64) float q[4][64];
    for (int t = 0; t < T; ++t) {
        const float a = px[t], b = py[t], d = pz[t], f = 2 * share * k;
        q[0][t] = f * a;
        q[1][t] = f * b;
        q[2][t] = f * d;
        q[3][t] = share - share * k * (a * a + b * b + d * d);
    }

    // Handles 16 residues. Since max(e, Q) - Q = max(e - Q, 0), the sum starts at -T * Q and the clamp at zero costs
    // one max per anchor.
    auto block = [&](const float* u, const float* v, const float* w, float* to) {
        constexpr int N = 16 / OWN;
        FW X[N], Y[N], Z[N], Q[N], sum[N];
        for (int h = 0; h < N; ++h) {
            X[h] = fw(u + h * OWN);
            Y[h] = fw(v + h * OWN);
            Z[h] = fw(w + h * OWN);
            Q[h] = share * k * (X[h] * X[h] + Y[h] * Y[h] + Z[h] * Z[h]);
            sum[h] = Q[h] * float(-T);
        }
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < N; ++h) {
                const FW e = X[h] * q[0][t] + (Y[h] * q[1][t] + (Z[h] * q[2][t] + q[3][t]));
                sum[h] += most(e, Q[h]);
            }
        for (int h = 0; h < N; ++h) *reinterpret_cast<FWu*>(to + h * OWN) = sum[h];
    };
    int i = 0;
    for (; i + 16 <= n; i += 16) block(x + i, y + i, z + i, out + i);
    // The last partial block is copied to a zero-filled buffer so that no coordinates past the range are read.
    if (i < n) {
        float r[3][16] = {};
        std::memcpy(r[0], x + i, size_t(n - i) * 4);
        std::memcpy(r[1], y + i, size_t(n - i) * 4);
        std::memcpy(r[2], z + i, size_t(n - i) * 4);
        block(r[0], r[1], r[2], out + i);
    }
}

// Lists in out the residue numbers whose nearness is at least bar, or that lie within 2 residues of such a residue; bar
// <= 0 takes all. Separate stretches are divided by one entry equal to pad; the return value counts these too. near
// needs 32 spare floats after its to - from values (they are overwritten), out needs 16 spare ints past the result.
inline int in_reach(float* near, int from, int to, int pad, float bar, int* out) {
    const int n = to - from;
    int count = 0;
    // Rounding can leave a computed nearness slightly below zero; the bar of -0.5 still accepts every residue and
    // rejects the -1 padding.
    const F16 least = F16{} + (bar > 0 ? bar : -0.5f);
    const IW lane = iw(reinterpret_cast<const int32_t*>(&LANE16));
    // Padding of -1 lets the loop read one block ahead without accepting anything past the end.
    for (int k = 0; k < 32; k += OWN) *reinterpret_cast<FWu*>(near + n + k) = FW{} - 1.0f;
    // Accepted residues as bits: previous block in bits 0 to 15, current block in 16 to 31, next block in 32 to 47.
    uint64_t seen = uint64_t(~under(f16(near), least) & 0xffff) << 16;
    bool open = true;
    for (int i = 0; i < n; i += 16, seen >>= 16) {
        seen |= uint64_t(~under(f16(near + i + 16), least) & 0xffff) << 32;
        // The five shifts widen each accepted residue by 2 on both sides, across block borders; the mask cuts off lanes
        // past the end.
        uint32_t in = uint32_t((seen >> 14 | seen >> 15 | seen >> 16 | seen >> 17 | seen >> 18) &
                               (n - i < 16 ? (1u << (n - i)) - 1 : 0xffffu));
        int end = 0;
        while (in) {
            // Takes the next run of set bits: first lane and length.
            const int at = __builtin_ctz(in), len = __builtin_ctz(~(in >> at));
            // The divider is kept only if the list is not empty and this run does not continue a run that reached the
            // end of the previous block.
            out[count] = pad;
            count += count && (at || !open);
            // Always writes 16 consecutive numbers; only the first len of them are counted, the rest get overwritten.
            for (int k = 0; k < 16; k += OWN) *reinterpret_cast<IWu*>(out + count + k) = lane + (from + i + at + k);
            count += len;
            end = at + len;
            in &= ~0u << end;
        }
        open = end == 16;  // the last run touches the block's end
    }
    return count;
}

// Reusable buffers of the dynamic programming passes. Not thread-safe: each thread needs its own instance.
struct PassRoom {
    Buf<int16_t> H, M, C;  // H: cell scores, overwritten by path scores
    Buf<uint32_t> bits;    // traceback flags, one bit per lane
    Buf<uint64_t> cols;
};
}  // namespace

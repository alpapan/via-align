// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// SIMD kernels for the score S: total, per-pair net values, trimming, fields of candidate cells, step weights, and Z
// over unit pairs. A list of aligned pairs is laid out in Scratch as rows of scaled coordinates, one column per pair,
// padded at the front to a multiple of W lanes. The product num * rec from term() equals phi / THETA, so sums are
// multiplied by THETA at the end. S_of, field_cells and z_of recompute in double precision when the fast result
// is NaN or huge.

#include <stddef.h>
#include <stdint.h>
#include <cstring>
#include <vector>
#include "kern.hpp"
#include "kterm.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <new>

namespace kern {

Scratch::~Scratch() { std::free(p); }

// Grows the 64-byte aligned buffer when it is too small. The contents are not kept on growth.
float* Scratch::need(size_t floats) {
    if (floats > room) {
        std::free(p);
        room = (floats + floats / 2 + 1023) / 1024 * 1024;  // request plus half, rounded up to a multiple of 1024
        p = (float*)std::aligned_alloc(64, room * sizeof(float));
        if (!p) {
            room = 0;
            throw std::bad_alloc();
        }
    }
    return p;
}

namespace {
// Row length in floats used whenever a list has at most 512 columns. A compile-time pitch lets the compiler fold the
// row offsets into addresses; the extra W keeps the rows from lying a power of two apart, where they would compete for
// the same cache sets.
constexpr int PITCH = 512 + W;

// G is the kernel variant. Bits 0-1 are the grade passed to term() (0 fine, 1 quick, 2 quick with clamp), bit 2 (4)
// means the rows use the constant PITCH, bit 3 (8) selects term_finest().
template <int G>
KERN_INLINE int pitch_of(const Scratch& ws) {
    return G & 4 ? PITCH : ws.pitch;
}
// Windowed gather with an 8-wide window. Needs X.n >= 8. The window test ignores 'todo', so lanes
// outside it must carry a negative index to stay zero.
template <bool INT, class P>
KERN_INLINE void fetch(const XYZ& X, const int32_t* w, vi at, unsigned todo, P place, vf& x, vf& y, vf& z, vi& u) {
    vf a = {}, b = {}, c = {};
    vi d = {};
    do {
        const int from = std::min(place(__builtin_ctz(todo)), X.n - 8);
        const vi rel = at - from, k = (rel & ~7) == 0;  // k: lanes whose index is inside the window
        a = k ? (vf)_mm256_permutevar8x32_ps(_mm256_loadu_ps(X.x + from), (__m256i)rel) : a;
        b = k ? (vf)_mm256_permutevar8x32_ps(_mm256_loadu_ps(X.y + from), (__m256i)rel) : b;
        c = k ? (vf)_mm256_permutevar8x32_ps(_mm256_loadu_ps(X.z + from), (__m256i)rel) : c;
        if (INT)
            d = k ? (vi)_mm256_permutevar8x32_epi32(_mm256_loadu_si256((const __m256i*)(w + from)), (__m256i)rel) : d;
        todo &= ~bits(k);
    } while (todo);
    x = a;
    y = b;
    z = c;
    u = d;
}

// Writes L pairs as 8 rows of 'pitch' floats at r: x, y, z, squared norm of chain A, then the same of chain B. EXTRA 1
// adds row 8 with the class wa[i] * nb + wb[j]; EXTRA 2 adds rows 8 and 9 with the residue indices i and j. Returns,
// per lane, the largest sum of the two squared norms of a column, in A's scale (for note()).
template <int EXTRA>
KERN_INLINE vf lay_at(const XYZ& A, const XYZ& B, const Pair* m, int L, float* r, int pitch, const int32_t* wa,
                      const int32_t* wb, int nb) {
    const int off = (W - L % W) % W, n = L + off;  // off empty columns in front, n columns in all
    vf most = {};

    // Scales one vector of columns and stores its 8 rows. A is scaled by SA and B by SB = 2 * SA, the units term()
    // expects.
    auto put = [&](float* o, vf x, vf y, vf z, vf u, vf v, vf w) {
        x *= SA;
        y *= SA;
        z *= SA;
        u *= SB;
        v *= SB;
        w *= SB;
        const vf na = fma(x, x, fma(y, y, z * z)), nb_ = fma(u, u, fma(v, v, w * w));
        store(o, x);
        store(o + pitch, y);
        store(o + 2 * pitch, z);
        store(o + 3 * pitch, na);
        store(o + 4 * pitch, u);
        store(o + 5 * pitch, v);
        store(o + 6 * pitch, w);
        store(o + 7 * pitch, nb_);
        most = vmax(most, fma(all(0.25f), nb_, na));
    };
    // It always loads 8 whole pairs, hence L >= 8.
    if (EXTRA != 2 && A.n >= 8 && B.n >= 8 && L >= 8) {
        for (int c = 0; c < n; c += W) {
            const Pair* p = m + std::max(0, c - off);
            const __m256 lo = _mm256_loadu_ps((const float*)p), hi = _mm256_loadu_ps((const float*)(p + 4));
            // Splits 8 interleaved pairs into the first members (i) and the second members (j).
            vi i = (vi)_mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0x88)), 0xd8),
               j = (vi)_mm256_permute4x64_epi64(_mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0xdd)), 0xd8);
            unsigned todo = 0xffu;
            int skip = 0;
            // First block: shift the lanes up by off and mark the vacated padding lanes with index -1.
            if (c < off) {
                const vi back = lanes() - off, none = back < 0;
                i = (vi)_mm256_permutevar8x32_epi32((__m256i)i, (__m256i)back) | none;
                j = (vi)_mm256_permutevar8x32_epi32((__m256i)j, (__m256i)back) | none;
                todo = 0xffu << off & 0xffu;
                skip = off;
            }
            vf x, y, z, u, v, w;
            vi ca, cb;
            fetch<EXTRA == 1>(A, wa, i, todo, [p, skip](int l) { return p[l - skip].first; }, x, y, z, ca);
            fetch<EXTRA == 1>(B, wb, j, todo, [p, skip](int l) { return p[l - skip].second; }, u, v, w, cb);
            put(r + c, x, y, z, u, v, w);
            if (EXTRA == 1) store(r + 8 * pitch + c, (vf)(ca * nb + cb));
        }
        return most;
    }
    // Generic path: zero the padding, copy raw coordinates one pair at a time, then scale the rows in place.
    float *ax = r + off, *ay = ax + pitch, *az = ay + pitch, *bx = az + 2 * pitch, *by = bx + pitch, *bz = by + pitch;
    int32_t* e = (int32_t*)(r + 8 * pitch) + off;
    if (off)
        for (int q = 0; q < 8 + (EXTRA == 2 ? 2 : EXTRA); ++q) store(r + q * pitch, vf{});
    for (int k = 0; k < L; ++k) {
        const int p = m[k].first, q = m[k].second;
        ax[k] = A.x[p];
        ay[k] = A.y[p];
        az[k] = A.z[p];
        bx[k] = B.x[q];
        by[k] = B.y[q];
        bz[k] = B.z[q];
        if (EXTRA == 1) {
            const int32_t v = wa[p] * nb + wb[q];
            std::memcpy(e + k, &v, 4);
        }
        if (EXTRA == 2) {
            std::memcpy(e + k, &p, 4);
            std::memcpy(e + pitch + k, &q, 4);
        }
    }
    for (int c = 0; c < n; c += W) {
        float* o = r + c;
        put(o, load(o), load(o + pitch), load(o + 2 * pitch), load(o + 4 * pitch), load(o + 5 * pitch),
            load(o + 6 * pitch));
    }
    return most;
}

// Chooses the pitch for n columns (PITCH if they fit) and reserves 8 + more rows. One spare vector per row allows loads
// past the last column.
inline float* rows_for(int n, int more, Scratch& ws) {
    ws.pitch = n + W <= PITCH ? PITCH : n + W;
    return ws.need((size_t)(8 + more) * ws.pitch);
}

// Records the coordinate range of the laid list. 'wide' (large or NaN coordinates) makes the quick grade use its
// clamped term; 'lift' is a small amount, relative to the largest squared norm, added to every squared distance so that
// rounding cannot make it zero or negative.
KERN_INLINE void note(vf most, Scratch& ws) {
    ws.wide = any(most >= 6.0f) || any(most != most);  // t <= 16 * most, so most < 6 keeps t below 100
    ws.lift = 1e-6f * -hmin(-most) + 1e-12f;
}

// Lays the list at the start of the scratch buffer with 'more' extra rows and sets ws.off, ws.n, ws.pitch, ws.wide and
// ws.lift. 'unlifted' keeps only the minimal lift.
template <int EXTRA = 0>
inline void lay(const XYZ& A, const XYZ& B, const Pair* m, int L, int more, Scratch& ws, const int32_t* wa = nullptr,
                const int32_t* wb = nullptr, int nb = 0, bool unlifted = false) {
    ws.off = (W - L % W) % W;
    ws.n = L + ws.off;
    float* r = rows_for(ws.n, more, ws);
    note(lay_at<EXTRA>(A, B, m, L, r, ws.pitch, wa, wb, nb), ws);
    // FINEST: the relative lift would cost accuracy. term_finest gives NaN when a distance is close to zero, which
    // sends the caller to the double-precision sums.
    if (unlifted) ws.lift = 1e-12f;
}

// W columns prepared for |p - q|^2 = |p|^2 + |q|^2 - 2 p.q: coordinates times -2, norms plus the lift. The lift of B is
// 4 times larger because B is scaled by 2.
struct Cols {
    vf ax, ay, az, an, bx, by, bz, bn;
    KERN_INLINE Cols at(const float* r, int pitch, float lift) {
        return Cols{load(r) * -2.0f,
                    load(r + pitch) * -2.0f,
                    load(r + 2 * pitch) * -2.0f,
                    load(r + 3 * pitch) + lift,
                    load(r + 4 * pitch) * -2.0f,
                    load(r + 5 * pitch) * -2.0f,
                    load(r + 6 * pitch) * -2.0f,
                    load(r + 7 * pitch) + 4 * lift};
    }
};

// Terms between the W columns in c and the single column at r, which is broadcast; the kernels below call that column
// the row. The product num * rec is phi / THETA.
template <int G>
KERN_INLINE void row_term(const Cols& c, const float* r, int pitch, vf& num, vf& rec) {
    const vf u = fma(c.ax, all(r[0]), fma(c.ay, all(r[pitch]), fma(c.az, all(r[2 * pitch]), c.an + all(r[3 * pitch]))));
    const vf v = fma(c.bx, all(r[4 * pitch]),
                     fma(c.by, all(r[5 * pitch]), fma(c.bz, all(r[6 * pitch]), c.bn + all(r[7 * pitch]))));
    if (G & 8) term_finest(u, v, num, rec);
    else term<G & 3>(u, v, num, rec);
}
// Mask table; an unaligned load at a shifted position gives a lane mask.
alignas(64) constexpr int32_t EDGE[24] = {-1, -1, -1, -1, -1, -1, -1, -1, 0,  0,  0,  0,
                                          0,  0,  0,  0,  -1, -1, -1, -1, -1, -1, -1, -1};
KERN_INLINE vi above(int l) { return *(const viu*)(EDGE + 15 - l); }  // all ones in lanes > l; needs 0 <= l < W

// All ones in lanes < l; l is clamped to 0..W.
KERN_INLINE vi under(int l) { return *(const viu*)(EDGE + 8 - std::max(0, std::min(l, W))); }

// acc + num * rec in lanes > l, acc elsewhere. Used on the diagonal block so that each couple is counted once; the
// masked-out lanes may hold NaN and never reach acc.
KERN_INLINE vf fma_above(vf num, vf rec, vf acc, int l) {
    return acc + (vf)((vi)(num * rec) & above(l));
}

// num * rec in lanes > l, zero elsewhere.
KERN_INLINE vf mul_above(vf num, vf rec, int l) {
    return (vf)((vi)(num * rec) & above(l));
}

// acc + v in lanes < l, acc elsewhere. l must not be negative; l >= W means all lanes.
KERN_INLINE vf add_under(vf acc, vf v, int l) {
    return acc + (vf)((vi)v & under(l));
}

// Sum of f[from, to). The last load may read up to W - 1 floats past 'to'; they are masked out.
inline float range_sum(const float* f, int from, int to) {
    vf s = {};
    int k = from;
    for (; k + W <= to; k += W) s += load(f + k);
    if (k < to) s = add_under(s, load(f + k), to - k);
    return hsum(s);
}

// Takes W vectors stored back to back (vector-aligned) and returns their horizontal sums, sum of vector l in lane l.
// Works as a transpose with additions.
KERN_INLINE vf sums_of(const float* in) {
    __m256 a[4];
    for (int l = 0; l < 4; ++l)
        a[l] = _mm256_hadd_ps(_mm256_load_ps(in + 2 * l * W), _mm256_load_ps(in + (2 * l + 1) * W));
    const __m256 b = _mm256_hadd_ps(a[0], a[1]), c = _mm256_hadd_ps(a[2], a[3]);
    return (vf)_mm256_add_ps(_mm256_permute2f128_ps(b, c, 0x20), _mm256_permute2f128_ps(b, c, 0x31));
}

// Sum of num * rec over all unordered couples of the laid list. Each block of W columns meets every row before it.
template <int G>
float half_sum(const Scratch& ws) {
    const float* r = ws.p;
    const int n = ws.n, pitch = pitch_of<G>(ws);
    float sum = 0;
    for (int c = 0; c < n; c += W) {
        const Cols col = Cols::at(r + c, pitch, ws.lift);
        vf acc = {}, num, rec;
        int k = ws.off;
        for (; k < c; ++k) {
            row_term<G>(col, r + k, pitch, num, rec);
            acc = fma(num, rec, acc);
        }
        // Diagonal block: only columns after row k count.
        for (; k < c + W - 1; ++k) {
            row_term<G>(col, r + k, pitch, num, rec);
            acc = fma_above(num, rec, acc, k - c);
        }
        sum += hsum(acc);
    }
    return sum;
}

// Fills net[c] = THETA + 2 * THETA * (sum of terms of column c with all others) and returns the sum over unordered
// couples. Each term is computed once: it is added to its column in a register and to its row in a W-wide partial sum
// rows[k * W].
template <int G>
float net_rows(const Scratch& ws, float* rows, float* net) {
    const float* r = ws.p;
    const int n = ws.n, pitch = pitch_of<G>(ws);
    if (ws.off)
        for (int k = 0; k < ws.off; ++k) store(rows + k * W, vf{});
    // Blocks go from last to first: the last block touches every row, so it stores the row sums instead of adding and
    // no clearing pass is needed.
    for (int c = n - W; c >= 0; c -= W) {
        const Cols col = Cols::at(r + c, pitch, ws.lift);
        const bool first = c == n - W;
        vf acc = {}, num, rec;
        int k = ws.off;
        if (first)
            for (; k < c; ++k) {
                row_term<G>(col, r + k, pitch, num, rec);
                const vf t = num * rec;
                acc += t;
                store(rows + k * W, t);
            }
        else
            for (; k < c; ++k) {
                row_term<G>(col, r + k, pitch, num, rec);
                const vf t = num * rec;
                acc += t;
                store(rows + k * W, load(rows + k * W) + t);
            }
        // Diagonal block: only columns after row k count.
        for (; k < c + W - 1; ++k) {
            row_term<G>(col, r + k, pitch, num, rec);
            const vf t = mul_above(num, rec, k - c);
            acc += t;
            store(rows + k * W, first ? t : load(rows + k * W) + t);
        }
        if (first) store(rows + (n - 1) * W, vf{});  // the last row has no column after it
        store(net + c, acc);
    }

    // Joins the column and row halves into the nets. Padding lanes are left out of the total.
    vf sum = {};
    for (int c = 0; c < n; c += W) {
        const vf a = load(net + c);
        sum = c == 0 && ws.off ? (vf)((vi)a & (lanes() >= ws.off)) : sum + a;
        store(net + c, fma(a + sums_of(rows + c * W), all(2 * THETA), all(THETA)));
    }
    return hsum(sum);
}

// Net value that marks a removed or padding column; also used as an addend that bars a column from a minimum search.
constexpr float GONE = 1.0e30f;

// Removes column x0: sets its net to GONE and subtracts its terms from the nets that remain. Returns the lane-wise
// minimum of the nets.
template <int G>
vf take_out(const Scratch& ws, int x0, float* net) {
    const float* r = ws.p;
    const int n = ws.n, pitch = pitch_of<G>(ws);
    vf least = all(GONE);
    // Broadcasts the column against all columns; removed columns and the column itself get a zero term.
    const float* p = r + x0;
    const Cols one{all(p[0] * -2.0f),           all(p[pitch] * -2.0f),          all(p[2 * pitch] * -2.0f),
                   all(p[3 * pitch] + ws.lift), all(p[4 * pitch] * -2.0f),      all(p[5 * pitch] * -2.0f),
                   all(p[6 * pitch] * -2.0f),   all(p[7 * pitch] + 4 * ws.lift)};
    vi at = lanes() - x0;
    for (int c = 0; c < n; c += W, at += W) {
        const float* q = r + c;
        vf num, rec;
        term<G & 3>(
            fma(one.ax, load(q),
                fma(one.ay, load(q + pitch), fma(one.az, load(q + 2 * pitch), one.an + load(q + 3 * pitch)))),
            fma(one.bx, load(q + 4 * pitch),
                fma(one.by, load(q + 5 * pitch), fma(one.bz, load(q + 6 * pitch), one.bn + load(q + 7 * pitch)))),
            num, rec);
        const vf a = load(net + c), t = (a < GONE) & (at != 0) ? num * rec : vf{},
                 v = at == 0 ? all(GONE) : fnma(t, all(2 * THETA), a);
        store(net + c, v);
        least = vmin(least, v);
    }
    return least;
}

// First index where f equals v exactly. The value must be present; the search has no end check.
inline int place_of(const float* f, float v) {
    for (int c = 0;; c += W) {
        const unsigned b = bits(load(f + c) == v);
        if (b) return c + __builtin_ctz(b);
    }
}

// The term phi of two aligned pairs in double precision from the raw coordinates. Used when a fast sum is not sound; a
// zero mean distance gives 0.2.
double plain_phi(const XYZ& A, const XYZ& B, const Pair& p, const Pair& q) {
    auto d = [](const XYZ& X, int i, int j) {
        const double x = (double)X.x[i] - X.x[j], y = (double)X.y[i] - X.y[j], z = (double)X.z[i] - X.z[j];
        return std::sqrt(x * x + y * y + z * z);
    };
    const double a = d(A, p.first, q.first), b = d(B, p.second, q.second), mean = (a + b) / 2;
    return mean == 0 ? 0.2 : (0.2 - std::fabs(a - b) / mean) * std::exp(-mean * mean / 400);
}

// True if |x| < 2^30. NaN, infinity and overflowed sums fail, which sends the caller to the plain_phi path.
inline bool sound(float x) {
    uint32_t b;
    std::memcpy(&b, &x, 4);
    return (b & 0x7fffffffu) < 0x4e800000u;
}

// Calls call<G> with G chosen at run time. G & 3 is 0 for the fine term, 1 for the quick term, 2 for the quick term
// clamped for widely spread coordinates; the flag value 4 means the row pitch is the constant PITCH. Any grade other
// than FINE takes a quick term, the unclamped one only if the pitch is PITCH and ws.wide is false.
#define KERN_BY_GRADE(g, ws, args, call)                                       \
    ((ws).pitch == PITCH && !((g) != FINE && (ws).wide)                        \
         ? ((g) == FINE ? call<4> args : call<5> args)                         \
         : ((g) == FINE ? call<0> args : call<2> args))

// As KERN_BY_GRADE, but FINEST selects term_finest (flag value 8 in G, plus 4 for the constant pitch).
#define KERN_OR_FINEST(g, ws, args, call) \
    ((g) == FINEST ? ((ws).pitch == PITCH ? call<12> args : call<8> args) : KERN_BY_GRADE(g, ws, args, call))
}  // namespace

float S_of(const XYZ& A, const XYZ& B, const Pair* m, int L, Scratch& ws, Grade g) {
    if (L < 2) return THETA * L;
    lay(A, B, m, L, 0, ws, nullptr, nullptr, 0, g == FINEST);
    const float h = KERN_OR_FINEST(g, ws, (ws), half_sum);
    if (sound(h)) return THETA * L + 2 * THETA * h;
    // The fast sum is not sound: sum all couples in double precision.
    double S = 0;
    for (int k = 0; k < L; ++k)
        for (int l = k + 1; l < L; ++l) S += plain_phi(A, B, m[k], m[l]);
    return (float)(0.2 * L + 2 * S);
}

namespace {
// Builds the nets of the laid list from nets carried over from an earlier list. known[k] is the carried net or NEW;
// gone holds 8 scaled floats (as in the laid rows) for each of the went pairs that left. Returns the half sum h with S
// = THETA * L + 2 * THETA * h.
template <int G>
float net_more(const Scratch& ws, float* net, float* old, const float* known, const float* gone, int went) {
    const float* r = ws.p;
    const int n = ws.n, off = ws.off, pitch = pitch_of<G>(ws);
    // Clears the front padding lanes of both rows.
    store(net, vf{});
    store(old, vf{});
    for (int k = off; k < n; ++k) {
        const bool o = known[k - off] < NEW;
        net[k] = o ? known[k - off] : 0.0f;
        old[k] = o ? 2 * THETA : 0.0f;  // weight row: 2 * THETA for carried pairs, 0 for new ones
    }

    // Subtract the terms of each departed pair from the carried nets. The clamped quick term is used whatever G is,
    // because the departed points are not among the laid rows that ws.wide describes.
    for (int x = 0; x < went; ++x, gone += 8) {
        const Cols one{all(gone[0] * -2.0f), all(gone[1] * -2.0f), all(gone[2] * -2.0f), all(gone[3] + ws.lift),
                       all(gone[4] * -2.0f), all(gone[5] * -2.0f), all(gone[6] * -2.0f), all(gone[7] + 4 * ws.lift)};
        for (int c = 0; c < n; c += W) {
            const float* q = r + c;
            vf num, rec;
            const vf o = load(old + c);
            term<2>(
                fma(one.ax, load(q),
                    fma(one.ay, load(q + pitch), fma(one.az, load(q + 2 * pitch), one.an + load(q + 3 * pitch)))),
                fma(one.bx, load(q + 4 * pitch),
                    fma(one.by, load(q + 5 * pitch), fma(one.bz, load(q + 6 * pitch), one.bn + load(q + 7 * pitch)))),
                num, rec);
            const vf v = load(net + c);
            store(net + c, o > 0 ? fnma(num * rec, o, v) : v);
        }
    }

    // For each new pair, compute its terms with all others: their sum gives its own net, and each term is added to the
    // carried nets (weight 0 leaves other new pairs alone).
    for (int x = off; x < n; ++x)
        if (old[x] == 0) {
            const float* p = r + x;
            const Cols one{all(p[0] * -2.0f),           all(p[pitch] * -2.0f),          all(p[2 * pitch] * -2.0f),
                           all(p[3 * pitch] + ws.lift), all(p[4 * pitch] * -2.0f),      all(p[5 * pitch] * -2.0f),
                           all(p[6 * pitch] * -2.0f),   all(p[7 * pitch] + 4 * ws.lift)};
            vf acc = {};
            vi at = lanes();
            for (int c = 0; c < n; c += W, at += W) {
                const float* q = r + c;
                vf num, rec;
                term<G & 3>(
                    fma(one.ax, load(q),
                        fma(one.ay, load(q + pitch), fma(one.az, load(q + 2 * pitch), one.an + load(q + 3 * pitch)))),
                    fma(one.bx, load(q + 4 * pitch),
                        fma(one.by, load(q + 5 * pitch),
                            fma(one.bz, load(q + 6 * pitch), one.bn + load(q + 7 * pitch)))),
                    num, rec);
                const vf t = (at != x) & (at >= off) ? num * rec : vf{};
                acc += t;
                store(net + c, fma(t, load(old + c), load(net + c)));
            }
            net[x] = THETA + 2 * THETA * hsum(acc);
        }
    vf sum = {};
    for (int c = 0; c < n; c += W) sum += load(net + c);
    // The nets add up to THETA * L + 4 * THETA * h, since each couple is counted in two nets.
    return (hsum(sum) - THETA * (n - off)) / (4 * THETA);
}

// Greedy trimming of a list already laid in ws: repeatedly removes the item whose removal raises S most, until none has
// a net below bar_. Compacts m, leaves the survivors' nets in ws.f and returns S, or an unsound value with m untouched
// if the first sums fail.
template <int G>
float trim_laid(Pairs& m, Scratch& ws, float bar_, int allow, const float* known,
                const float* gone, int went) {
    const int L = (int)m.size(), off = ws.off, n = ws.n;
    float* net = ws.p + 8 * ws.pitch;
    float* own = net + ws.pitch;
    float* rows = own + ws.pitch;
    const float h = known ? net_more<G>(ws, net, own, known, gone, went)
                          : net_rows<G>(ws, rows, net);
    if (!sound(h)) return h;
    float S = THETA * L + 2 * THETA * h;
    // A net of GONE marks a column that is padding or has been removed.
    for (int k = 0; k < off; ++k) net[k] = GONE;
    // Removes the pair with the lowest net while it is below bar_.
    vf least = load(net);
    for (int c = W; c < n; c += W) least = vmin(least, load(net + c));
    // Number of pairs whose net is below bar_; with allow > 0, trimming stops once at most allow such pairs remain.
    auto many = [&] {
        int c = 0;
        for (int x = 0; x < n; x += W) c += __builtin_popcount(bits(load(net + x) < bar_));
        return c;
    };
    for (float v; (v = hmin(least)) < bar_ && v < GONE && (allow <= 0 || many() > allow);) {
        S -= v;
        const int x = place_of(net, v);
        least = take_out<G>(ws, x, net);
    }

    // Compact m to the surviving pairs and copy their nets to ws.f.
    if ((int)ws.f.size() < L) ws.f.resize(L + W);
    {
        int o = 0;
        for (int p = 0; p < L; ++p)
            if (net[off + p] < GONE) {
                ws.f[o] = net[off + p];
                m[o++] = m[p];
            }
        m.resize(o);
    }
    return S;
}
}  // namespace

// Common body of trim and trim_from: lays the list and runs trim_laid at the requested grade.
// known, gone and went are passed on to net_more.
static float trim_any(const XYZ& A, const XYZ& B, Pairs& m, Scratch& ws, Grade g, float bar, int allow,
                      const float* known, const float* gone, int went) {
    int L = (int)m.size();
    if (L == 0) return 0;
    // Extra rows: net, own, W rows of partial sums, and one spare.
    lay(A, B, m.data(), L, 3 + W, ws);
    const float S = KERN_BY_GRADE(g, ws, (m, ws, bar, allow, known, gone, went), trim_laid);
    if (sound(S)) return S;
    // The fast sums are not sound: nothing more is trimmed, all nets are marked unknown and S_of gives the score.
    ws.f.assign(size_t(L), NEW);
    return S_of(A, B, m.data(), L, ws, g);
}
float trim(const XYZ& A, const XYZ& B, Pairs& m, Scratch& ws, Grade g, float bar, int allow,
           const float* known) {
    return trim_any(A, B, m, ws, g, bar, allow, known, nullptr, 0);
}
float trim_from(const XYZ& A, const XYZ& B, Pairs& m, const Pairs& was, const float* nets, Scratch& ws, float bar,
                int allow) {
    const int L = (int)m.size(), K = (int)was.size();
    std::vector<float>& v = ws.g;
    if ((int)v.size() < L + 8 * K) v.resize(L + 8 * K);
    // ws.g holds L carried nets followed by room for 8 floats per pair of the earlier list.
    float *known = v.data(), *gone = known + L;
    int went = 0, came = 0, y = 0;
    // Records a departed pair as 8 floats in the form of the laid rows: scaled xyz and squared norm for each chain.
    auto leave = [&](const Pair& p) {
        float* o = gone + 8 * went++;
        o[0] = A.x[p.first] * SA;
        o[1] = A.y[p.first] * SA;
        o[2] = A.z[p.first] * SA;
        o[3] = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
        o[4] = B.x[p.second] * SB;
        o[5] = B.y[p.second] * SB;
        o[6] = B.z[p.second] * SB;
        o[7] = o[4] * o[4] + o[5] * o[5] + o[6] * o[6];
    };
    bool all_known = true;
    // Merge the two sorted lists: shared pairs carry their net over, pairs only in m are new, pairs only in the earlier
    // list have left.
    for (int x = 0; x < L; ++x) {
        while (y < K && was[y] < m[x]) leave(was[y++]);
        if (y < K && was[y] == m[x]) {
            all_known = all_known && nets[y] < NEW;
            known[x] = nets[y++];
        } else {
            known[x] = NEW;
            ++came;
        }
    }
    while (y < K) leave(was[y++]);
    // The incremental path is taken only if every carried net is known and the changes are under 40 percent of L.
    return all_known && 5 * (came + went) < 2 * L ? trim_any(A, B, m, ws, QUICK, bar, allow, known, gone, went)
                                                  : trim(A, B, m, ws, QUICK, bar, allow);
}

namespace {
// For each cell in columns [0, first), sums phi over the T anchors in columns [end - T, end) and stores it in F. Rows 8
// and 9 hold the residue numbers. Skips anchors that share a residue with the cell. Relies on the anchors being in chain
// order.
template <int G>
void cell_rows(const Scratch& ws, int first, int end, int T, float* F) {
    const float* r = ws.p;
    const int pitch = pitch_of<G>(ws), from = end - T;
    const int32_t *pa = (const int32_t*)(r + 8 * pitch), *pb = pa + pitch;
    for (int c = 0; c < first; c += W) {
        const Cols col = Cols::at(r + c, pitch, ws.lift);
        vi i = *(const viu*)(pa + c), j = *(const viu*)(pb + c);
        // Give the padding lanes a real cell's residue numbers so that they do not widen the block's range.
        if (c == 0 && ws.off) {
            i = lanes() < ws.off ? vi{} + pa[W - 1] : i;
            j = lanes() < ws.off ? vi{} + pb[W - 1] : j;
        }
        const int a0 = imin(i), a1 = imax(i), b0 = imin(j), b1 = imax(j);
        // Anchors before k0 or from k1 on are clear of every cell in the block and need no mask. The count for k0
        // includes the padding anchors (number -1), which the sum skips by starting at from.
        int k0 = first, k1 = end;
        for (int x = first; x < end; x += W) {
            const vi a = *(const viu*)(pa + x), b = *(const viu*)(pb + x);
            k0 += __builtin_popcount(bits(((a < a0) & (b < b0)) | (a < 0)));
            k1 -= __builtin_popcount(bits((a > a1) & (b > b1)));
        }
        vf acc = {}, num, rec;
        int k = from;
        for (; k < k0; ++k) {
            row_term<G>(col, r + k, pitch, num, rec);
            acc = fma(num, rec, acc);
        }
        // Anchors near the block: test each lane separately.
        for (; k < k1; ++k) {
            row_term<G>(col, r + k, pitch, num, rec);
            acc += (vf)((vi)(num * rec) & ((i != pa[k]) & (j != pb[k])));
        }
        for (; k < end; ++k) {
            row_term<G>(col, r + k, pitch, num, rec);
            acc = fma(num, rec, acc);
        }
        store(F + c, acc * THETA);
    }
}
}  // namespace

void field_cells(const XYZ& A, const XYZ& B, const Pair* an, int T, const Pair* cells, int n, float* F,
                 Scratch& ws, Grade g) {
    if (n < 1) return;
    if (T < 1) {
        std::fill(F, F + n, 0.0f);
        return;
    }

    // Cells and anchors share one set of rows: cells in [off, first), anchors in [end - T, end), each group padded in
    // front to a multiple of W. Extra rows: two for residue numbers, one for the output.
    const int off = (W - n % W) % W, first = off + n, end = first + (T + W - 1) / W * W;
    float* r = rows_for(end, 3, ws);
    ws.off = off;
    ws.n = end;
    note(vmax(lay_at<2>(A, B, cells, n, r, ws.pitch, nullptr, nullptr, 0),
              lay_at<2>(A, B, an, T, r + first, ws.pitch, nullptr, nullptr, 0)),
         ws);
    // Mark the padding anchors with residue number -1.
    for (int k = first; k < end - T; ++k) {
        // Padding slots in front of the anchors carry residue number -1, which cell_rows counts as lying before every
        // cell.
        const int32_t none = -1;
        std::memcpy(r + 8 * ws.pitch + k, &none, 4);
        std::memcpy(r + 9 * ws.pitch + k, &none, 4);
    }
    float* out = r + 10 * ws.pitch;
    KERN_BY_GRADE(g, ws, (ws, first, end, T, out), cell_rows);
    // One sum of absolute values over the real lanes checks all cells at once for NaN or overflow.
    vf sum = {};
    for (int c = off ? W : 0; c < first; c += W) sum += vabs(load(out + c));
    if (off) sum += lanes() >= off ? vabs(load(out)) : vf{};
    std::memcpy(F, out + off, sizeof(float) * n);
    // Cells with an unusable fast result, as when two residues sit at the same point, are recomputed in double
    // precision.
    if (!sound(hsum(sum)))
        for (int c = 0; c < n; ++c)
            if (!sound(F[c])) {
                double s = 0;
                for (int k = 0; k < T; ++k) {
                    const int a = an[k].first - cells[c].first, b = an[k].second - cells[c].second;
                    if (a && b) s += plain_phi(A, B, cells[c], an[k]);
                }
                F[c] = (float)s;
            }
}

namespace {
// SD scales a distance so that the square of a sum of two scaled distances is 2^23 times the exponent t of kterm.hpp
// (2896.30938 = 2^11.5). D_MOST caps a scaled distance, which keeps t at or below 100.
constexpr float SD = SA * 2896.30938f, D_MOST = 5 * 2896.30938f;

// Quick score term from two distances scaled by SD; num * r approximates phi / THETA. The integer subtraction builds
// exp2(-t) / s directly in the float bit pattern.
KERN_INLINE void term_d(vf a, vf b, vf& num, vf& r) {
    const vf s = a + b;
    num = fnma(all(10.0f), vabs(a - b), s);
    r = (vf)((vu) __builtin_convertvector(fnma(s, s, all(8388608.0f * (254.0f - 0.1146f))), vi) - (vu)s);
}

// Writes to out[0, n) the scaled distances from residue i of X to the n laid points (rows x, y, z, squared norm at p).
KERN_INLINE void distances_of(const XYZ& X, int i, const float* p, int pitch, int n, float* out) {
    const float x = X.x[i] * SD, y = X.y[i] * SD, z = X.z[i] * SD;
    const vf a = all(-2 * x), b = all(-2 * y), c = all(-2 * z), q = all(x * x + y * y + z * z);
    for (int k = 0; k < n; k += W) {
        const vf u = fma(a, load(p + k),
                         fma(b, load(p + pitch + k), fma(c, load(p + 2 * pitch + k), q + load(p + 3 * pitch + k))));
        store(out + k, vmin(u * rsqrt(u), all(D_MOST)));
    }
}
}  // namespace

// Works on distances instead of coordinates: one distance row per residue of A, and cached distance rows per residue of
// B that are shared by neighbouring rows of the band.
void step_weights(const XYZ& A, const XYZ& B, const Pair* m, int L, int i0, int rows, const int* j0,
                  const uint32_t* wanted, float scale, int none, int16_t* H, Scratch& ws) {
    // Buffer layout: 8 rows of laid pairs, one distance row for A, a ring of 64 distance rows for B, then 48 vectors of
    // partial sums. Each row has room for n pairs and some to spare.
    const int n = (L + W - 1) / W * W, pitch = n + 16 + W;
    float* p = ws.need((size_t)pitch * (8 + 1 + 64) + 48 * W);
    float *a = p + 8 * pitch, *ring = a + pitch, *part = ring + 64 * (size_t)pitch;
    float most = 0;
    for (int k = 0; k < n; ++k)
        for (int s = 0; s < 2; ++s) {
            const XYZ& X = s ? B : A;
            float* o = p + 4 * s * pitch + k;
            // Padding slots get a huge squared norm, so both distances hit D_MOST and the term is negligible.
            if (k >= L) {
                o[0] = o[pitch] = o[2 * pitch] = 0;
                o[3 * pitch] = 1e14f;
                continue;
            }
            const int i = s ? m[k].second : m[k].first;
            const float x = X.x[i] * SD, y = X.y[i] * SD, z = X.z[i] * SD;
            o[0] = x;
            o[pitch] = y;
            o[2 * pitch] = z;
            o[3 * pitch] = x * x + y * y + z * z;
            most = std::max(most, o[3 * pitch]);
        }

    // Small lift on the squared norms so that a squared distance obtained by expansion stays positive despite rounding.
    for (int k = 0; k < L; ++k) {
        p[3 * pitch + k] += 4e-6f * most + 1;
        p[7 * pitch + k] += 4e-6f * most + 1;
    }
    alignas(64) int16_t blank[32];
    std::fill(blank, blank + 32, (int16_t)none);
    // Indexed by column & 63. held: column whose distances the ring slot holds; [low, high): pairs of m whose residue
    // in B is the column.
    int held[64], low[64], high[64];
    std::fill(held, held + 64, -1);
    // Forward-only cursors into m: [la, ha) and [lb, hb) are the pairs on the current row and column. last is
    // the highest column with low and high filled in.
    int la = 0, ha = 0, lb = 0, hb = 0, last = -1;
    for (int r = 0; r < rows; ++r) {
        int16_t* out = H + 32 * (size_t)r;
        std::memcpy(out, blank, 64);
        const int i = i0 + r, c0 = j0[r];
        uint32_t want = wanted[r];
        // Clear the bits of columns that fall outside chain B.
        if (c0 < 0) want &= c0 <= -32 ? 0u : ~0u << -c0;
        if (c0 + 32 > B.n) want &= c0 >= B.n ? 0u : ~0u >> (c0 + 32 - B.n);
        if (!want) continue;
        while (la < L && m[la].first < i) ++la;
        while (ha < L && m[ha].first <= i) ++ha;
        // Extend low and high up to the last wanted column of this row.
        for (const int to = c0 + 31 - __builtin_clz(want); last < to;) {
            last = std::max(last + 1, c0);
            while (lb < L && m[lb].second < last) ++lb;
            while (hb < L && m[hb].second <= last) ++hb;
            low[last & 63] = lb;
            high[last & 63] = hb;
        }
        distances_of(A, i, p, pitch, n, a);
        int cells = 0, at[32];
        for (uint32_t w = want; w; w &= w - 1) {
            const int e = __builtin_ctz(w), j = c0 + e;
            at[cells++] = e;
            // Distances of column j are computed once and reused by later rows while the ring slot still holds j.
            if (held[j & 63] != j) {
                held[j & 63] = j;
                distances_of(B, j, p + 4 * pitch, pitch, n, ring + (size_t)(j & 63) * pitch);
            }
        }
        // Vector-aligned range of pairs in which some cell of this row may need masking; outside it all pairs count.
        const int from = std::min(la, low[(c0 + at[0]) & 63]) / W * W,
                  till = std::min(n, (std::max(ha, high[(c0 + at[cells - 1]) & 63]) + W - 1) / W * W);
        // Three cells at a time share each load of the A distances; a short last group repeats the last cell.
        for (int c = 0; c < cells; c += 3) {
            const float* b[3];
            vi lo[3], hi[3];
            vf acc[3] = {}, num, rec;
            for (int e = 0; e < 3; ++e) {
                const int j = (c0 + at[std::min(c + e, cells - 1)]) & 63;
                b[e] = ring + (size_t)j * pitch;
                lo[e] = vi{} + std::min(la, low[j]);
                hi[e] = vi{} + std::max(ha, high[j]);
            }
            int k = 0;
            for (; k < from; k += W) {
                const vf x = load(a + k);
                for (int e = 0; e < 3; ++e) {
                    term_d(x, load(b[e] + k), num, rec);
                    acc[e] = fma(num, rec, acc[e]);
                }
            }
            for (; k < till; k += W) {
                const vf x = load(a + k);
                const vi q = lanes() + k;
                for (int e = 0; e < 3; ++e) {
                    term_d(x, load(b[e] + k), num, rec);
                    acc[e] = (q < lo[e]) | (q >= hi[e]) ? fma(num, rec, acc[e]) : acc[e];
                }
            }
            for (; k < n; k += W) {
                const vf x = load(a + k);
                for (int e = 0; e < 3; ++e) {
                    term_d(x, load(b[e] + k), num, rec);
                    acc[e] = fma(num, rec, acc[e]);
                }
            }
            for (int e = 0; e < 3; ++e) store(part + (c + e) * W, acc[e]);
        }
        alignas(64) int32_t s[48];
        for (int c = 0; c < cells; c += W) {
            const vf w =
                vmin(vmax(fma(sums_of(part + c * W), all(2 * THETA * scale), all(THETA * scale)), all((float)none)),
                     all(32767.0f));
            // Rounds to nearest: the offset makes the value positive so that truncation acts as floor(w + 0.5).
            *(viu*)(s + c) = __builtin_convertvector(w + 32768.5f, vi) - 32768;
        }
        for (int c = 0; c < cells; ++c) out[at[c]] = (int16_t)s[c];
    }
}

// Mean score m(L) at L = 20, 40, up to 400. Entry 20 repeats the last value so that index k + 1 is valid; the rest
// is zero padding.
alignas(64) static const
    float U[32] = {22.2f,  36.5f,  51.2f,  65.4f,  79.5f,  93.6f,  107.4f, 120.4f, 133.0f, 145.3f, 156.5f,
                   167.0f, 176.8f, 185.5f, 193.0f, 199.6f, 204.7f, 208.5f, 211.2f, 212.0f, 212.0f};

// Linear interpolation in U. Below L = 20 the first segment is extended; from L = 400 the mean grows by 1 per unit of
// L.
float mean_score(float L) {
    if (L >= 400) return U[19] + (L - 400);
    const float x = L * 0.05f - 1;
    const int k = x > 0 ? (int)x : 0;
    return U[k] + (x - k) * (U[k + 1] - U[k]);
}

// Vector form of mean_score. The index is clamped to 19, where the slope in U is zero, and the excess of L over 400 is
// added.
KERN_INLINE vf mean_scores(vf L) {
    const vf x = vmin(fma(L, all(0.05f), all(-1.0f)), all(19.0f));
    const vi k = __builtin_convertvector(vmax(x, vf{}), vi);
    const vf a = (vf)_mm256_i32gather_ps(U, (__m256i)k, 4), b = (vf)_mm256_i32gather_ps(U + 1, (__m256i)k, 4);
    return fma(x - __builtin_convertvector(k, vf), b - a, a) + vmax(L - 400.0f, vf{});
}

namespace {
// A class is a run of laid pairs with the same pair of deepest units; start[e] is its first slot. Row e of col
// receives, for each pair, the sum of its terms with the earlier pairs of class e.
template <int G>
void class_rows(const Scratch& ws, const int32_t* start, float* col) {
    const float* r = ws.p;
    const int n = ws.n, pitch = pitch_of<G>(ws);
    for (int c = 0; c < n; c += W) {
        const Cols cl = Cols::at(r + c, pitch, ws.lift);
        int k = ws.off;
        for (int e = 0; start[e] < c + W; ++e) {
            vf acc = {}, num, rec;
            for (const int to = std::min(c, (int)start[e + 1]); k < to; ++k) {
                row_term<G>(cl, r + k, pitch, num, rec);
                acc = fma(num, rec, acc);
            }
            for (const int to = std::min(c + W - 1, (int)start[e + 1]); k < to; ++k) {
                row_term<G>(cl, r + k, pitch, num, rec);
                acc = fma_above(num, rec, acc, k - c);
            }
            store(col + (size_t)e * pitch + c, acc);
        }
    }
}
}  // namespace

// Credits every term to the table cell of the lowest common ancestors of the two pairs' units, then sums the table up
// both trees, so that each cell holds S inside that pair of units.
Z z_of(const XYZ& A, const XYZ& B, const Tree& ta, const Tree& tb, const Pair* m, int L, Scratch& ws, Grade g) {
    const int na = ta.nodes, nb = tb.nodes, cells = na * nb;
    Z best;
    // Both trees are a single unit: one plain score is enough. ws.T and ws.a are filled as in the general path.
    if (cells == 1) {
        best.S = S_of(A, B, m, L, ws, g);
        if (ws.T.empty()) ws.T.resize(W);
        if (ws.a.empty()) ws.a.resize(W);
        ws.T[0] = best.S;
        ws.a[0] = L;
        if (ta.possible[0] && tb.possible[0]) {
            best.z = L ? 2 * best.S / mean_score(std::sqrt((float)ta.size[0] * (float)tb.size[0])) - 2 : -2.0f;
            best.unit_a = ta.orig[0];
            best.unit_b = tb.orig[0];
            best.S_units = best.S;
            best.pairs = L;
        }
        return best;
    }
    if ((int)ws.T.size() < 2 * cells + 2 * W) ws.T.resize(2 * cells + 2 * W);
    if ((int)ws.a.size() < cells + W) ws.a.resize(cells + W);
    // T[a * nb + b] is the score and count[a * nb + b] the number of pairs for units a and b; zs holds the Z values.
    float *T = ws.T.data(), *zs = T + cells + W;
    int32_t* count = ws.a.data();
    for (int c = 0; c < cells; c += W) {
        store(T + c, vf{});
        *(viu*)(count + c) = vi{};
    }
    if (L > 0) {
        constexpr int MOST = 24;  // class rows reserved for the unsorted pass
        if ((int)ws.b.size() < 2 * (L + 3)) ws.b.resize(2 * (L + 3));
        int32_t *start = ws.b.data(), *cls = start + L + 3;
        int C = 0;
        // The first pass keeps the given order. If that yields more than MOST classes, the pairs are sorted by class
        // and laid again.
        for (bool sorted = false;; sorted = true) {
            lay<1>(A, B, m, L, 1 + (sorted ? std::min(cells, L) : MOST), ws, ta.deepest, tb.deepest, nb, g == FINEST);
            const int32_t* row = (const int32_t*)(ws.p + 8 * ws.pitch);
            vi last = vi{} - 1;
            C = 0;
            for (int c = 0; c < ws.n; c += W) {
                vi v = *(const viu*)(row + c);
                if (c == 0) v = lanes() < ws.off ? vi{} - 1 : v;
                // The shuffle shifts the class codes by one lane, so a set bit marks a slot that differs from its
                // predecessor, the start of a class.
                for (unsigned b = bits(v != __builtin_shuffle(last, v, lanes() + (W - 1))); b; b &= b - 1) {
                    const int k = c + __builtin_ctz(b);
                    start[C] = k;
                    std::memcpy(cls + C, row + k, 4);
                    ++C;
                }
                last = v;
            }
            if (C <= MOST || sorted) break;
            // Counting sort of the pairs by class code; count serves as scratch and is cleared afterwards.
            for (int k = 0; k < L; ++k) ++count[row[ws.off + k]];
            for (int c = 0, sum = 0; c < cells; ++c) {
                const int x = count[c];
                count[c] = sum;
                sum += x;
            }
            if ((int)ws.sorted.size() < L) ws.sorted.resize(L);
            for (int k = 0; k < L; ++k) ws.sorted[count[row[ws.off + k]]++] = m[k];
            for (int c = 0; c < cells; ++c) count[c] = 0;
            m = ws.sorted.data();
        }
        // Sentinels that end the class list for class_rows.
        start[C] = ws.n;
        start[C + 1] = ws.n + W;
        bool good;
        if (C == 1) {
            const float h = KERN_OR_FINEST(g, ws, (ws), half_sum);
            good = sound(h);
            T[cls[0]] = THETA * L + 2 * THETA * h;
            count[cls[0]] = L;
        } else {
            float* col = ws.p + 9 * ws.pitch;
            float check = 0;
            KERN_OR_FINEST(g, ws, (ws, start, col), class_rows);
            for (int e = 0; e < C; ++e) {
                const int ua = cls[e] / nb, ub = cls[e] - ua * nb;
                const int16_t* la = ta.lca + (size_t)ua * na;
                const int16_t* lb = tb.lca + (size_t)ub * nb;
                T[cls[e]] += THETA * (start[e + 1] - start[e]);
                count[cls[e]] += start[e + 1] - start[e];
                cls[e] = ua << 16 | ub;
                // Terms between class e and each class f up to e go to the cell of the lowest common ancestors; cls
                // holds ua << 16 | ub here.
                for (int f = 0; f <= e; ++f) {
                    const float s = range_sum(col + (size_t)f * ws.pitch, start[e], start[e + 1]);
                    check += std::fabs(s);
                    T[la[cls[f] >> 16] * nb + lb[cls[f] & 0xffff]] += 2 * THETA * s;
                }
            }
            good = sound(check);
        }
        // The fast sums are unusable (NaN or overflow, as when two residues sit at the same point): rebuild the table
        // from terms computed in double precision.
        if (!good) {
            for (int c = 0; c < cells; ++c) T[c] = THETA * count[c];
            for (int k = 0; k < L; ++k)
                for (int l = k + 1; l < L; ++l)
                    T[ta.lca[ta.deepest[m[k].first] * na + ta.deepest[m[l].first]] * nb +
                      tb.lca[tb.deepest[m[k].second] * nb + tb.deepest[m[l].second]]] +=
                        (float)(2 * plain_phi(A, B, m[k], m[l]));
        }
        // Add each unit's cells to its parent, first along tree a, then along tree b. This relies on a parent having a
        // lower index than its children.
        for (int a = na - 1; a > 0; --a) {
            float* to = T + ta.parent[a] * nb;
            int32_t* ct = count + ta.parent[a] * nb;
            for (int b = 0; b < nb; ++b) {
                to[b] += T[a * nb + b];
                ct[b] += count[a * nb + b];
            }
        }
        for (int b = nb - 1; b > 0; --b) {
            const int up = tb.parent[b];
            for (int a = 0; a < cells; a += nb) {
                T[a + up] += T[a + b];
                count[a + up] += count[a + b];
            }
        }
    }
    best.S = T[0];
    // zs first holds the product of the two unit sizes; 0 marks a cell whose units are not both possible.
    for (int a = 0; a < na; ++a) {
        const float sa = ta.possible[a] ? (float)ta.size[a] : 0.0f;
        for (int b = 0; b < nb; ++b) zs[a * nb + b] = tb.possible[b] ? sa * (float)tb.size[b] : 0.0f;
    }
    store(zs + cells, vf{});  // padding lanes count as excluded cells
    vf top = all(-GONE);
    for (int c = 0; c < cells; c += W) {
        // 2 * S / m - 2 equals (S - m) / (0.5 * m), so a cell without aligned pairs scores -2. Excluded cells get
        // -GONE.
        const vf p = load(zs + c), z = p > 0 ? 2 * load(T + c) / mean_scores(vsqrt(p)) - 2 : all(-GONE);
        store(zs + c, z);
        top = vmax(top, z);
    }
    const float high = -hmin(-top);
    if (!(high > -GONE)) return best;  // no pair of possible units: z stays -2
    // Among cells that tie for the highest Z, a non-empty cell wins, then the higher score, then the larger number of
    // pairs.
    for (int c = 0; c < cells; c += W)
        for (unsigned x = bits(load(zs + c) == high); x; x &= x - 1) {
            const int k = c + __builtin_ctz(x), ct = count[k];
            const float S = T[k];
            if (best.unit_a < 0 ||
                (ct && (best.pairs == 0 || S > best.S_units || (S == best.S_units && ct > best.pairs)))) {
                best.z = high;
                best.unit_a = ta.orig[k / nb];
                best.unit_b = tb.orig[k % nb];
                best.S_units = S;
                best.pairs = ct;
            }
        }
    return best;
}
}  // namespace kern

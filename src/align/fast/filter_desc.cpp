// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Residue descriptors of the filter: turns each residue's surroundings into 16 bytes whose dot products give a log-odds
// score, and lays these bytes out for the SIMD kernels. The descriptor kernel is included into the anonymous namespace
// of this file and uses its constants and tables. set_up() must run before any other function.
// Reference: the outline of the filter follows the Foldseek (van Kempen et al., Nat. Biotechnol. 2024) and Reseek
// (Edgar, Bioinformatics 2024) papers.

#include <stddef.h>
#include <stdint.h>
#include <cstdlib>
#include <vector>
#include "filter.hpp"
#include "filter_table.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
namespace qf {
Knobs knobs;
namespace {
// Distance shells: edge b lies at R0 * RATIO^b Angstrom. The shell weight is exp(-(r/ALPHA)^2) * (R0/r)^FALL.
constexpr float R0 = 4.5f, RATIO = 1.35f, ALPHA = 20.0f, FALL = 1.6f;

// Weights of the eight terms per neighbour (W1 to WXX), of neighbours close along the chain (W_NEAR) and of the groups
// of local features.
constexpr float W1 = 1.2f, WT = 2.0f, WTU = 3.0f, WZX = 3.6f, WXX = 2.25f, W_NEAR = 0.6f, W_LOCAL = 0.6f,
                W_STATE = 0.6f, W_BURIED = 0.7f, W_ABOVE = 0.35f;

// Neighbours less than APART positions away along the chain are skipped; those up to NEAR positions away get the weight
// W_NEAR.
constexpr int APART = 4, NEAR = 8;

// BURIED2: squared radius (12 A) of the neighbour count. CLIP: limit of a component in units of its gain. SCALE:
// integer scores are log odds times SCALE^2.
constexpr float BURIED2 = 144.0f, CLIP = 4.0f, SCALE = 6.0f;

// ROW_ZERO: bias of byte 15 of a row, which holds the own term divided by 4. MOST2: cap on the squared length of the
// component vector.
constexpr int ROW_ZERO = 220, MOST2 = 11000;
constexpr float DENSE_FLOOR = 0.05f;  // added to the density sum before the logarithm

// shell_w: weight at each shell edge (0 at the outer one). reach2: squared outer radius. thin2: squared radius beyond
// which only even-numbered residues count, with double weight. per_log2: turns log2(d^2 / R0^2) into a shell
// coordinate.
float shell_w[SHELLS + 1], reach2, thin2, per_log2;

// Linear map from the FEATURES values to 16 components (COMPS used, the rest zero); fold0 is the offset that removes
// the mean.
alignas(64) float fold[FEATURES][16], fold0[16];

// clip: limit per component. The own term of a residue is own0 minus the sum of own[s] * component^2.
float clip[16], own[16], own0;

// REFS reference points in component space, stored component by component. ref0 holds each point's own term plus the
// log of its share, less its density correction, in score units.
alignas(64) float ref[16][REFS], ref0[REFS];

// Approximate log2 of a positive normal float: the exponent plus a cubic polynomial in the mantissa. The absolute error
// is below 2e-3.
inline float log2_quick(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const float e = float(int(u >> 23) - 127);
    u = (u & 0x7FFFFF) | 0x3F800000;
    float m;
    std::memcpy(&m, &u, 4);
    m -= 1.0f;
    return e + m * (1.4234855f + m * (-0.5877338f + m * 0.1655588f));
}

// Natural log of the summed odds of a point against all reference points: sum of exp((a . ref + ref0 + b) / SCALE^2)
// plus DENSE_FLOOR. a holds the components and b the point's own term; a high value marks a common descriptor.
float mean_odds(const float* a, float b) {
    constexpr int OWN = 8;
    // GCC vector types one register wide; N of them cover 16 reference points. With wider vectors the
    // compiler would split the comparisons below lane by lane.
    typedef float vo __attribute__((vector_size(4 * OWN)));
    typedef int32_t io __attribute__((vector_size(4 * OWN)));
    constexpr int N = 16 / OWN;
    vo sum[N] = {};
    for (int r = 0; r < REFS; r += 16) {
        vo v[N];
        for (int h = 0; h < N; ++h) v[h] = *reinterpret_cast<const vo*>(ref0 + r + h * OWN) + b;
        for (int k = 0; k < COMPS; ++k)
            for (int h = 0; h < N; ++h) v[h] += *reinterpret_cast<const vo*>(&ref[k][r + h * OWN]) * a[k];
        for (int h = 0; h < N; ++h) {
            // Exponent to base 2, clamped to +-60 so that the bit trick below stays in range.
            vo s = v[h] * (1.442695f / (SCALE * SCALE));
            s = s < -60.0f ? vo{} - 60.0f : s;
            s = s > 60.0f ? vo{} + 60.0f : s;
            // Floor by truncation: the shift by 64 makes the value positive first.
            const io e = __builtin_convertvector(s + 64.0f, io) - 64;
            const vo m = s - __builtin_convertvector(e, vo);
            // 2^e is built directly from exponent bits; a cubic polynomial gives 2^m for the fraction m (relative error
            // below 1e-3).
            sum[h] += (vo)((e + 127) << 23) * (1.0f + m * (0.6958f + m * (0.2251f + m * 0.0790f)));
        }
    }
    float t = 0;
    for (int h = 0; h < N; ++h)
        for (int l = 0; l < OWN; ++l) t += sum[h][l];
    return 0.69314718f * log2_quick(t + DENSE_FLOOR);
}

// Scales a 3-vector to unit length; the 1e-6 term avoids division by zero.
inline void unit(float* v) {
    const float s = 1.0f / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + 1e-6f);
    v[0] *= s;
    v[1] *= s;
    v[2] *= s;
}

// Local frame of each residue from C-alpha atoms only. fr holds nine planes of stride S: axis x in planes 0-2, t (chain
// direction) in 3-5, z (bend direction, made orthogonal to t) in 6-8; x = t cross z. Indices beyond the chain ends are
// clamped.
void frames(const flat::Chain& c, float* fr, size_t S) {
    const int n = c.n;
    const float* P[3] = {c.x.data(), c.y.data(), c.z.data()};
    auto in = [&](int i) { return std::min(std::max(i, 0), n - 1); };
    for (int i = 0; i < n; ++i) {
        // The first and last residue take the bend direction of their inner neighbour.
        const int m = n < 3 ? i : std::min(std::max(i, 1), n - 2);
        float t[3], z[3];
        for (int k = 0; k < 3; ++k) {
            t[k] = P[k][in(i + 2)] - P[k][in(i - 2)] + 0.5f * (P[k][in(i + 1)] - P[k][in(i - 1)]);
            z[k] = 2 * P[k][m] - P[k][in(m - 1)] - P[k][in(m + 1)];
        }
        unit(t);
        const float d = z[0] * t[0] + z[1] * t[1] + z[2] * t[2];
        for (int k = 0; k < 3; ++k) z[k] -= d * t[k];
        unit(z);
        fr[0 * S + i] = t[1] * z[2] - t[2] * z[1];
        fr[1 * S + i] = t[2] * z[0] - t[0] * z[2];
        fr[2 * S + i] = t[0] * z[1] - t[1] * z[0];
        for (int k = 0; k < 3; ++k) {
            fr[(3 + k) * S + i] = t[k];
            fr[(6 + k) * S + i] = z[k];
        }
    }
}

// Fills the LOCAL features of residue i into l. f is the frame of i; buried is the weighted count of neighbours within
// 12 A, above the part of it on the positive z side of the frame.
void local_terms(const flat::Chain& c, int i, const float* f, float buried, float above, float* l) {
    const int n = c.n;
    auto in = [&](int k) { return std::min(std::max(k, 0), n - 1); };
    auto lg = [&](int a, int b) {
        a = in(a);
        b = in(b);
        const float dx = c.x[a] - c.x[b], dy = c.y[a] - c.y[b], dz = c.z[a] - c.z[b];
        return W_LOCAL * 2 * 0.69314718f * log2_quick(std::sqrt(dx * dx + dy * dy + dz * dz) + 1.0f);
    };

    // Four log distances between chain neighbours.
    l[0] = lg(i - 2, i + 2);
    l[1] = lg(i - 4, i + 4);
    l[2] = lg(i - 3, i + 1);
    l[3] = lg(i - 1, i + 3);
    int at = 4;
    // Positions of six chain neighbours along the x and z axes of the frame.
    for (int s : {-4, -3, -2, 2, 3, 4}) {
        const int j = in(i + s);
        const float dx = c.x[j] - c.x[i], dy = c.y[j] - c.y[i], dz = c.z[j] - c.z[i];
        l[at++] = W_LOCAL * 0.3f * (f[0] * dx + f[1] * dy + f[2] * dz);
        l[at++] = W_LOCAL * 0.3f * (f[6] * dx + f[7] * dy + f[8] * dz);
    }

    // Flags for secondary-structure state 1 and state 2 in a window of seven residues.
    for (int s = -3; s <= 3; ++s) {
        const int st = c.state[in(i + s)];
        l[at++] = st == 1 ? W_STATE : 0.0f;
        l[at++] = st == 2 ? W_STATE : 0.0f;
    }
    l[30] = W_BURIED * std::sqrt(buried);
    l[31] = W_ABOVE * std::sqrt(above);
}

#include "filter_desc256.hpp"
}  // namespace

// Derives all tables above from the knobs and the constant TABLE_* arrays.
// Reference: signal-and-noise model of principal components, M. E. Tipping, C. M. Bishop, J. R. Statist. Soc. B 61
// (1999) 611.
void set_up() {
    for (int b = 0; b <= SHELLS; ++b) {
        const float r = R0 * std::pow(RATIO, float(b));
        shell_w[b] = b < SHELLS ? std::exp(-(r / ALPHA) * (r / ALPHA)) * std::pow(R0 / r, FALL) : 0.0f;
    }
    reach2 = R0 * R0 * std::pow(RATIO, 2.0f * SHELLS);
    per_log2 = 0.5f / std::log2(RATIO);
    thin2 = std::min(reach2, knobs.thin * knobs.thin);
    float c0 = 0, gain[16];
    std::memset(fold, 0, sizeof fold);
    for (int s = 0; s < 16; ++s) {
        fold0[s] = clip[s] = own[s] = 0;
        if (s >= COMPS) continue;
        // r is the assumed correlation of component s between matching residues. The log odds of two normal values with
        // correlation r split into a product of the values scaled by A and one own term (own[s], own0) per side.
        const float r = std::max(0.0f,
                                 std::min(knobs.most_like, 1 - knobs.noise * TABLE_VAR[COMPS - 1] / TABLE_VAR[s])),
                    A = std::sqrt(r / (1 - r * r)) * SCALE, g = A / std::sqrt(TABLE_VAR[s]);
        double m = 0;
        for (int k = 0; k < FEATURES; ++k) {
            fold[k][s] = g * TABLE_AXIS[k][s];
            m += double(fold[k][s]) * TABLE_MEAN[k];
        }
        fold0[s] = float(-m);
        clip[s] = std::min(63.0f, CLIP * A);  // 63 keeps the byte biased by 64 within 1..127
        own[s] = r / 2;
        gain[s] = A;
        c0 -= 0.5f * std::log(1 - r * r);
    }
    own0 = c0 / 2 * SCALE * SCALE;
    float fix[REFS];
    // Reference points are scaled, clipped and rounded like residue components.
    for (int r = 0; r < REFS; ++r) {
        float b = own0;
        for (int s = 0; s < 16; ++s) {
            ref[s][r] =
                s < COMPS ? std::nearbyint(std::min(clip[s], std::max(-clip[s], TABLE_REF[r][s] * gain[s]))) : 0.0f;
            b -= own[s] * ref[s][r] * ref[s][r];
        }
        ref0[r] = b + SCALE * SCALE * std::log(TABLE_SHARE[r]);
    }

    // Each reference point gets the density correction that residues get. All corrections are computed before any ref0
    // value changes.
    for (int r = 0; r < REFS; ++r) {
        float a[16];
        for (int s = 0; s < 16; ++s) a[s] = ref[s][r];
        fix[r] = mean_odds(a, ref0[r] - SCALE * SCALE * std::log(TABLE_SHARE[r]));
    }
    for (int r = 0; r < REFS; ++r) ref0[r] -= knobs.dense * SCALE * SCALE * fix[r];
}

void prepare(const flat::Chain& c, FChain& f, PrepScratch& s) {
    const int n = c.n;
    f.n = n;
    f.row.resize(size_t(n) * 16);
    f.col.resize(size_t(n) * 16);
    f.start.resize(size_t(n));
    const size_t S = size_t(n + 31) / 16 * 16;
    s.f.need(4 * FEATURES * 4);
    s.merit.resize(size_t(n));
    // Stores one finished residue. u: components as signed bytes, b: own term, sq: squared length of the components,
    // root: square root of the buried count.
    auto close = [&](int i, const int8_t* u, float b, float sq, float root) {
        int sum = 0;
        uint8_t* row = &f.row[size_t(i) * 16];
        int8_t* col = &f.col[size_t(i) * 16];
        for (int k = 0; k < 16; ++k) {
            col[k] = u[k];
            row[k] = uint8_t(u[k] + 64);
            sum += u[k];
        }
        // merit ranks the residues of a group when one of them is picked as a row below.
        s.merit[size_t(i)] = root + knobs.pick * (sq + 2 * b) / (SCALE * SCALE);
        // Each side carries half of the offset knob (log-odds units), which lowers every pair score.
        b -= knobs.offset / 2 * SCALE * SCALE;
        // Slot 15 carries the own term: the row byte holds b / 4 + ROW_ZERO and the column byte holds 4, so the dot
        // product adds it.
        const int r4 = std::min(255, std::max(0, int(std::lrint(b * 0.25f)) + ROW_ZERO));
        row[15] = uint8_t(r4);
        col[15] = 4;
        // Start value of a column: its own term, minus the effect of the +64 bias of the row bytes and of the ROW_ZERO
        // bias of the row.
        f.start[size_t(i)] = 4 * (r4 - ROW_ZERO) - 64 * sum - 4 * ROW_ZERO;
    };
    s.frame.assign(9 * S, 0.0f);
    frames(c, s.frame.data(), S);
    float* o = reinterpret_cast<float*>(s.f.p);
    s.a.need(3 * S * 4);
    float* P = reinterpret_cast<float*>(s.a.p);
    // Padded coordinate planes; the padding lies far away and so fails every distance test.
    for (size_t j = 0; j < S; ++j) {
        const bool in = j < size_t(n);
        P[j] = in ? c.x[j] : 1e5f;
        P[S + j] = in ? c.y[j] : 0;
        P[2 * S + j] = in ? c.z[j] : 0;
    }
    for (int i0 = 0; i0 < n; i0 += 4) {
        for (int r = 0; r < 4; ++r) {
            one_256(c, std::min(i0 + r, n - 1), P, s.frame.data(), S, o + r * FEATURES, s.near);
        }
        constexpr int AT_ONCE = 8;
        typedef float v8 __attribute__((vector_size(4 * AT_ONCE)));
        alignas(64) float folded[4][16];
        // Features times fold for four residues, with two accumulators per residue to shorten the dependency
        // chains. AT_ONCE components are handled per pass so that the eight accumulators stay in registers.
        for (int h = 0; h < 16; h += AT_ONCE) {
            v8 y[8];
            for (int r = 0; r < 4; ++r) {
                y[r] = *reinterpret_cast<const v8*>(fold0 + h);
                y[4 + r] = v8{};
            }
            for (int k = 0; k < FEATURES; k += 2) {
                const v8 w = *reinterpret_cast<const v8*>(fold[k] + h),
                         w2 = *reinterpret_cast<const v8*>(fold[k + 1] + h);
                for (int r = 0; r < 4; ++r) {
                    y[r] += w * o[r * FEATURES + k];
                    y[4 + r] += w2 * o[r * FEATURES + k + 1];
                }
            }
            for (int r = 0; r < 4; ++r) *reinterpret_cast<v8*>(folded[r] + h) = y[r] + y[4 + r];
        }
        for (int r = 0; r < 4 && i0 + r < n; ++r) {
            const float* v = folded[r];
            float a[16], sq = 0;
            int8_t u[16];
            for (int k = 0; k < 16; ++k) {
                a[k] = std::min(clip[k], std::max(-clip[k], v[k]));
                sq += a[k] * a[k];
            }
            // Shrink vectors whose squared length exceeds MOST2, so that the score of any two residues fits in 16
            // bits.
            const float g = sq > MOST2 ? std::sqrt(MOST2 / sq) : 1.0f;
            float b = own0;
            for (int k = 0; k < 16; ++k) {
                u[k] = int8_t(std::lrint(a[k] * g));
                a[k] = float(u[k]);
                b -= own[k] * a[k] * a[k];
            }
            // Density correction: common descriptors score lower.
            b -= knobs.dense * SCALE * SCALE * mean_odds(a, b);
            // The square root of the buried count is recovered from local feature 30.
            close(i0 + r, u, b, sq * g * g, o[r * FEATURES + FEATURES - 2] / W_BURIED);
        }
    }

    // Sampled rows: one residue is picked from each group of step residues. The limit RING / 2 keeps the gap between
    // picked residues below RING.
    const int step = std::min(RING / 2, std::max(1, knobs.step));
    f.rows = (n + step - 1) / step;
    f.place.resize(size_t(f.rows));
    f.picked.resize(size_t(f.rows) * 16);
    f.back.resize(size_t(f.rows) * RING);
    for (int r = 0; r < f.rows; ++r) {
        // Take the residue of highest merit.
        int w = r * step;
        for (int i = w + 1; i < std::min(n, (r + 1) * step); ++i)
            if (s.merit[size_t(i)] > s.merit[size_t(w)]) w = i;
        f.place[size_t(r)] = w;
        std::memcpy(&f.picked[size_t(r) * 16], &f.row[size_t(w) * 16], 16);
        const int d = r ? std::max(1, w - f.place[size_t(r - 1)]) : 1;
        // back, stored slot by slot: byte offset of ring slot (t - d) mod RING in group r of look()'s row state, where
        // d is the gap in residues to the previous picked row. A group is RING + 1 blocks of 64 bytes: one leading
        // block, then the RING slots.
        for (int t = 0; t < RING; ++t)
            f.back[size_t(t) * f.rows + r] = (r * (RING + 1) + 1 + ((t - d) & (RING - 1))) * 64;
    }
}

// Builds the FChain of a subset of residues by copying bytes from the whole chain. list holds n ascending residue
// indices of whole.
void slice(const FChain& whole, const int32_t* list, int n, FChain& out) {
    out.n = n;
    out.row.resize(size_t(n) * 16);
    out.col.resize(size_t(n) * 16);
    out.start.resize(size_t(n));
    for (int k = 0; k < n; ++k) {
        const uint8_t* r = &whole.row[size_t(list[k]) * 16];
        int sum = 0;
        std::memcpy(&out.row[size_t(k) * 16], r, 16);
        for (int s = 0; s < COMPS; ++s) sum += out.col[size_t(k) * 16 + s] = int8_t(r[s] - 64);
        out.col[size_t(k) * 16 + 15] = 4;
        out.start[size_t(k)] = 4 * (r[15] - ROW_ZERO) - 64 * sum - 4 * ROW_ZERO;
    }
    const int most = RING - 1;
    out.place.clear();
    size_t at = 0;
    // Keep the picked rows of the whole chain that are in the list, add a row where the gap reaches RING - 1, and make
    // sure there is at least one row.
    for (int k = 0; k < n; ++k) {
        while (at < whole.place.size() && whole.place[at] < list[k]) ++at;
        if ((at < whole.place.size() && whole.place[at] == list[k]) ||
            k - (out.place.empty() ? -1 : out.place.back()) == most || (k == n - 1 && out.place.empty()))
            out.place.push_back(k);
    }
    out.rows = int(out.place.size());
    out.picked.resize(size_t(out.rows) * 16);
    out.back.resize(size_t(out.rows) * RING);
    for (int r = 0; r < out.rows; ++r) {
        const int w = out.place[size_t(r)], d = r ? w - out.place[size_t(r - 1)] : 1;
        std::memcpy(&out.picked[size_t(r) * 16], &out.row[size_t(w) * 16], 16);
        for (int t = 0; t < RING; ++t)
            out.back[size_t(t) * out.rows + r] = (r * (RING + 1) + 1 + ((t - d) & (RING - 1))) * 64;
    }
}

// Scalar form of the score that the SIMD kernels get from rows, columns and start values, in log-odds units.
float cell_score(const FChain& A, int i, const FChain& B, int j) {
    const uint8_t *p = &A.row[size_t(i) * 16], *q = &B.row[size_t(j) * 16];
    // The two own terms. The loop below also covers slot 15, so that product is taken off here.
    int s = 4 * (p[15] + q[15] - 2 * ROW_ZERO) - (p[15] - 64) * (q[15] - 64);
    for (int k = 0; k < 16; ++k) s += (p[k] - 64) * (q[k] - 64);
    return float(s) * (1.0f / (SCALE * SCALE));
}

// Copies the column bytes and start values into f.lanes in the order the SIMD kernels of trace() load them, and decides
// whether the striped order is used. Needs col and start as filled by prepare() or slice().
// Reference: striped layout, M. Farrar, Bioinformatics 23 (2007) 156.
void lay_columns(FChain& f) {
    const int n = f.n;
    int blocks = (n + 31) / 32;
    f.stripes = 0;
    // The product of blocks and gap extension cost (score units) must be at most 8000, so that the values stay within
    // 16 bits.
    if (std::max(knobs.trace_step, blocks) * std::max(1L, std::lround(knobs.trace_extend * SCALE * SCALE)) <= 8000) {
        f.stripes = blocks = std::max(knobs.trace_step, blocks);
        f.at.resize(size_t(blocks) * 32);
        // Striped order: lane l of block x holds column l * blocks + x, so each lane walks a contiguous stripe of
        // columns.
        for (int j = 0; j < blocks * 32; ++j) f.at[size_t(j)] = j % blocks * 32 + j / blocks;
        f.next.assign(size_t(blocks), 0);
        // next[x], bit l: column l * blocks + x lies in another plain block than column l * blocks + (x & ~31).
        for (int x = 0; x < blocks; ++x)
            for (int l = 0; l < 32; ++l)
                f.next[size_t(x)] |= uint32_t((l * blocks + x) >> 5 != (l * blocks + (x & ~31)) >> 5) << l;
    }
    // 640 bytes per 32 columns are enough for the layout below.
    f.lanes.exactly(size_t(blocks) * 640);
    std::memset(f.lanes.p, 0, size_t(blocks) * 640);

    // 288 bytes per 16 columns: eight vectors of 32 bytes with two components per column, then the start values as int16.
    for (int j = 0; j < blocks * 32; ++j) {
        const int place = f.stripes ? f.at[size_t(j)] : j;
        uint8_t* b = f.lanes.p + size_t(place >> 4) * 288 + (place & 15) * 2;
        uint16_t st = uint16_t(-8000);  // padding columns start far below zero
        if (j < n) {
            st = uint16_t(f.start[size_t(j)]);
            for (int g = 0; g < 8; ++g) std::memcpy(b + g * 32, &f.col[size_t(j) * 16 + g * 2], 2);
        }
        std::memcpy(b + 256, &st, 2);
    }
}
}  // namespace qf

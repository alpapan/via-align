// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast approximate cell weights for the SIMD aligner: how much a residue pair (i, j) would add to S, judged from a
// sample of anchor pairs. Each residue's distance to each anchor becomes one byte; a weight is the two sides' own terms
// minus a scaled sum of absolute byte differences (SAD). The Seen tables are 64-byte aligned and padded past n. Also
// holds sample_net(), which scores a sample of at most 64 pairs and strikes out pairs with a negative net score.

#include <stddef.h>
#include <stdint.h>
#include <cstring>
#include "weigh.hpp"
#include "kterm.hpp"
#include "options.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <new>

namespace kern {
Seen::~Seen() { std::free(room); }
namespace {
// Clamp for the upper 16 bits of a float (exponent and 7 mantissa bits): the largest pattern below 2^11, so lifted
// squared distances saturate just under 2048 A^2.
constexpr int TOP = (138 << 7) - 1;

// Added to every squared distance (A^2) so the float is at least 2^3 and its exponent stays inside the 8 octaves
// covered by the table.
constexpr float LIFT = 8.25f;
constexpr int KNOTS = 4;  // kinks of the piecewise-linear own term

// Tables that turn a lifted squared distance into a byte code, and a byte code into the residue's own (theta) term. The
// code follows psi(d), the integral of weight(x)/x from d outwards, so a code difference stands in for |a-b|/d times
// the weight.
struct Shape {
    alignas(32) uint8_t base[32], drop[32];  // code at segment start; fall across the segment
    // unit: codes per unit of psi. The own term of one byte x is zero + sum over m of slope[m] * |x - knot[m]|, a form
    // that SAD can evaluate.
    float unit, zero, slope[KNOTS];
    int knot[KNOTS];  // byte values of the kinks, ascending
    // alpha: width of the Gaussian weight (A). from, to: range (A) of a smooth ramp that fades the weight in; to <=
    // from means no ramp. theta: the constant of phi. top: extra rise of psi between 3.8 A and 0. at_knot: distances
    // (A), descending, where the own-term polyline is fitted; the last one only sets the final slope.
    Shape(double alpha, double from, double to, double theta, double top, const double (&at_knot)[KNOTS]) {
        // Distance at the start of segment s. The 32 segments are quarter octaves of the lifted squared distance, from
        // 2^3 to 2^11.
        auto d_at = [](int s) { return std::sqrt(std::max(0.0, std::ldexp(1.0 + (s & 3) / 4.0, 3 + s / 4) - LIFT)); };
        // Smoothstep from 0 at 'from' to 1 at 'to'.
        auto ramp = [&](double x) {
            const double t = to > from ? std::min(1.0, std::max(0.0, (x - from) / (to - from))) : 1.0;
            return t * t * (3 - 2 * t);
        };
        // Minus the derivative of psi: weight(x) / x.
        auto fall = [&](double x) { return ramp(x) * std::exp(-x * x / (alpha * alpha)) / x; };
        // Integral of fall over [a, b] by the midpoint rule with 4 samples.
        auto between = [&](double a, double b) {
            double s = 0;
            for (int e = 0; e < 4; ++e) s += fall(a + (e + 0.5) * (b - a) / 4);
            return s * (b - a) / 4;
        };
        // Integrates psi inwards from the far end. Below 3.8 A, where 1/x would blow up, psi rises linearly by 'top'
        // instead.
        double psi[33], at38 = 0;
        psi[32] = 0;
        for (int s = 31; s >= 0; --s) {
            const double a = d_at(s), b = d_at(s + 1);
            if (a >= 3.8) psi[s] = psi[s + 1] + between(a, b);
            else {
                if (b >= 3.8) at38 = psi[s + 1] + between(3.8, b);
                psi[s] = at38 + top * (1 - a / 3.8);
            }
        }
        // Scales psi to about 250 codes. The offset 1.3 makes the farthest code 1.
        unit = (float)(250 / psi[0]);
        int v[33];
        for (int s = 0; s <= 32; ++s) v[s] = (int)std::lround(psi[s] * unit + 1.3);
        for (int s = 0; s < 32; ++s) {
            // Tables are indexed by bits 5..9 of the float's upper half (3 exponent bits, 2 mantissa bits). Exponent
            // 2^3 has low bits 010, so segment 0 sits at index 8.
            const int at = (s + 8) & 31;
            base[at] = (uint8_t)v[s];
            drop[at] = (uint8_t)(v[s] - v[s + 1]);
        }
        // Fits the own term theta/2 * weight(d) as a polyline over the byte code, starting from 0 at code 1. Each
        // coefficient is half the change of slope at its kink; kinks are forced to be strictly ascending.
        double x = 1, y = 0, before = 0, last = 0;
        for (int m = 0; m < KNOTS; ++m) {
            const int b = std::max((int)x + 1, byte(float(at_knot[m] * at_knot[m]) + LIFT));
            const double f = theta / 2 * ramp(at_knot[m]) * std::exp(-at_knot[m] * at_knot[m] / (alpha * alpha));
            last = (f - y) / (b - x);
            knot[m] = (int)x;
            slope[m] = (float)((last - before) / 2);
            before = last;
            x = b;
            y = f;
        }
        // Half the final slope goes to the first kink so the sum of absolute values has the right slope everywhere;
        // 'zero' then makes the value at code 1 vanish.
        slope[0] += (float)(last / 2);
        zero = 0;
        for (int m = 1; m < KNOTS; ++m) zero -= slope[m] * (knot[m] - 1);
    }

    // Scalar form of the encoding: v is a lifted squared distance. The low 5 bits of the float's upper half interpolate
    // linearly inside the segment.
    int byte(float v) const {
        uint32_t b;
        std::memcpy(&b, &v, 4);
        const unsigned w = std::min<unsigned>(b >> 16, TOP), s = w >> 5 & 31;
        return (base[s] * 32 - drop[s] * (int)((w & 31) + 1)) >> 5;
    }
};

// The shape in use. The initial value follows phi itself (20 A, theta 0.2, no ramp); weigh_set_up_from_options()
// replaces it.
Shape shape(20, 0, 0, 0.2, 0.8, {27, 16.5, 9.5, 3.8});
float list_share = 1;           // own-term factor in list_weights(): list theta / theta
constexpr float FAR = 3000.0f;  // A; distance of filler anchors, gives code 1

// Sizes o for n columns and T anchors, growing its single allocation when needed (throws std::bad_alloc). Returns the
// table of 4 floats per anchor, room for 64 anchors, that encode() reads.
float* lay_out(int n, int T, float scale, int bias, Seen& o) {
    // The pitch is an odd multiple of 32 columns (256 bytes of codes) with at least 64 spare columns after n. The odd
    // multiple keeps the rows of successive groups from mapping to the same cache set.
    const int G = (T + 7) / 8, pitch = ((n + 31) / 32 * 32 + 64) | 32;
    // Per column: 8 bytes per group of codes, 4 for own2, 2 for own. Then the anchor table.
    const size_t need = (size_t)pitch * (8 * G + 6) + 64 * 16 + 64;
    if (need > o.bytes) {
        std::free(o.room);
        o.bytes = (need + need / 2 + 4095) / 4096 * 4096;
        o.room = std::aligned_alloc(64, o.bytes);
        if (!o.room) {
            o.bytes = 0;
            throw std::bad_alloc();
        }
    }
    o.n = n;
    o.pitch = pitch;
    o.G = G;
    o.scale = scale;
    o.bias = bias;
    // Q15 factor for mulhrs: turns a sum of code differences into weight units.
    o.mul = (int)(std::min(scale, SCALE_MOST) * (32768 / shape.unit) + 0.5f);
    o.code = (uint64_t*)o.room;
    o.own2 = (int32_t*)(o.code + (size_t)pitch * G);
    o.own = (int16_t*)(o.own2 + pitch);
    float* an = (float*)(o.own + pitch);
    return an;
}

// Fills code, own and own2 of o; indices outside the chain get own = none. LIST 0: consecutive residues starting at
// 'from'. LIST 1: residues list[c]. LIST 2: as 1, but the codes are reordered within blocks of 16 columns so that the
// pack instructions in Cells::at return sums in list order; the list is read in whole blocks and own2 is left unusable.
template <int LIST>
void encode(const XYZ& X, int from, const int32_t* list, const float* an, int none, Seen& o) {
    const int G = o.G, n = o.n, pitch = o.pitch;
    const Shape& sh = shape;
    // Shape::zero is per byte, so it counts once for each of the 8*G bytes. Filler bytes have code 1 and add nothing.
    const float by = o.scale * o.share, zero = sh.zero * 8 * G * by + o.bias;
    typedef __m256i P;
    uint64_t* const code = o.code;
    int16_t* const own1 = o.own;
    int32_t* const own2 = o.own2;
    const float *const xs = X.x, *const ys = X.y, *const zs = X.z;
    const int nX = X.n;
    // order pre-shuffles the 8 residues so that the per-128-bit-lane unpack below stores the codes in column order.
    const P top = _mm256_set1_epi16(TOP), five = _mm256_set1_epi16(31), high = _mm256_set1_epi16((short)0xff00),
            e0 = _mm256_set1_epi16(0xe0), count = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            order = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    // The 32-entry byte tables as two 16-entry halves for pshufb.
    const P b0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)sh.base)),
            b1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)sh.base + 1)),
            d0 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)sh.drop)),
            d1 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)sh.drop + 1));
    // Anchor table broadcast once to all lanes, so the FMAs can read the values straight from memory. Holds at most 64
    // anchors (G <= 8).
    __m256 wide[256];
    for (int k = 0; k < 32 * G; ++k) wide[k] = _mm256_broadcast_ss(an + k);
    int c = 0;
    for (; c < n; c += 8) {
        __m256 x, y, z;
        P real;
        if (!LIST && c + 8 <= n && from + c >= 0 && from + c + 8 <= nX) {
            real = _mm256_set1_epi32(-1);
            x = _mm256_permutevar8x32_ps(_mm256_loadu_ps(xs + from + c), order);
            y = _mm256_permutevar8x32_ps(_mm256_loadu_ps(ys + from + c), order);
            z = _mm256_permutevar8x32_ps(_mm256_loadu_ps(zs + from + c), order);
        } else {
            P i;
            if (LIST == 2) {
                const int32_t* l = list + (c & ~15) + (c >> 1 & 4);
                i = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)l)),
                                            _mm_loadu_si128((const __m128i*)(l + 8)), 1);
            } else {
                const P in = _mm256_cmpgt_epi32(_mm256_set1_epi32(n - c), count);
                i = LIST ? _mm256_maskload_epi32(list + c, in) : _mm256_add_epi32(count, _mm256_set1_epi32(from + c));
                // Lanes past n get index -1, which fails the range check below.
                i = _mm256_permutevar8x32_epi32(_mm256_or_si256(i, _mm256_xor_si256(in, _mm256_set1_epi32(-1))), order);
            }
            real = _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_set1_epi32(nX), i),
                                    _mm256_cmpgt_epi32(i, _mm256_set1_epi32(-1)));
            alignas(32) int32_t t[8];
            // Invalid lanes read residue 0 so the scalar gathers stay in bounds; their coordinates are zeroed
            // afterwards.
            _mm256_store_si256((P*)t, _mm256_and_si256(i, real));
            x = _mm256_setr_ps(xs[t[0]], xs[t[1]], xs[t[2]], xs[t[3]], xs[t[4]], xs[t[5]], xs[t[6]], xs[t[7]]);
            y = _mm256_setr_ps(ys[t[0]], ys[t[1]], ys[t[2]], ys[t[3]], ys[t[4]], ys[t[5]], ys[t[6]], ys[t[7]]);
            z = _mm256_setr_ps(zs[t[0]], zs[t[1]], zs[t[2]], zs[t[3]], zs[t[4]], zs[t[5]], zs[t[6]], zs[t[7]]);
            x = _mm256_and_ps(x, _mm256_castsi256_ps(real));
            y = _mm256_and_ps(y, _mm256_castsi256_ps(real));
            z = _mm256_and_ps(z, _mm256_castsi256_ps(real));
        }
        const __m256 q = _mm256_fmadd_ps(x, x, _mm256_fmadd_ps(y, y, _mm256_mul_ps(z, z)));
        auto v = [&](const __m256* a) {
            return _mm256_castps_si256(
                _mm256_fmadd_ps(x, a[0], _mm256_fmadd_ps(y, a[1], _mm256_fmadd_ps(z, a[2], _mm256_add_ps(q, a[3])))));
        };
        // Clamped upper float halves of anchors k and k+1 in each 32-bit lane.
        auto two = [&](int k) {
            return _mm256_min_epu16(
                _mm256_blend_epi16(_mm256_srli_epi32(v(wide + 4 * k), 16), v(wide + 4 * k + 4), 0xaa), top);
        };
        // Four codes per 32-bit lane. Adding 0x70 or subtracting 16 sets the top bit of indices that belong to the
        // other table half, so pshufb returns 0 there and the two lookups can be OR-ed.
        auto four = [&](int k) {
            const P a = two(k), b = two(k + 2);
            const P s = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 5), five),
                                        _mm256_and_si256(_mm256_slli_epi16(b, 3), _mm256_set1_epi16(0x1f00))),
                    s0 = _mm256_add_epi8(s, _mm256_set1_epi8(0x70)), s1 = _mm256_sub_epi8(s, _mm256_set1_epi8(16));
            const P base = _mm256_or_si256(_mm256_shuffle_epi8(b0, s0), _mm256_shuffle_epi8(b1, s1)),
                    drop = _mm256_or_si256(_mm256_shuffle_epi8(d0, s0), _mm256_shuffle_epi8(d1, s1));
            // The signed byte (~w & 31) | 0xe0 equals -(frac + 1), so maddubs gives minus the interpolated drop times
            // 32.
            const P la = _mm256_maddubs_epi16(drop, _mm256_or_si256(_mm256_andnot_si256(a, five), e0)),
                    lb = _mm256_maddubs_epi16(drop,
                                              _mm256_slli_epi16(_mm256_or_si256(_mm256_andnot_si256(b, five), e0), 8));
            return _mm256_add_epi8(base, _mm256_blendv_epi8(_mm256_srai_epi16(la, 5), _mm256_slli_epi16(lb, 3), high));
        };
        uint64_t* to = code + c;
        for (int g = 0; g < G; ++g, to += pitch) {
            const P lo = four(8 * g), hi = four(8 * g + 4);
            _mm256_store_si256((P*)to, _mm256_unpacklo_epi32(lo, hi));
            _mm256_store_si256((P*)to + 1, _mm256_unpackhi_epi32(lo, hi));
        }
        // Parks the validity mask in own2 for the second pass, which overwrites it unless LIST == 2.
        _mm256_store_si256((P*)(own2 + c), real);
    }
    P knot[KNOTS];
    __m256 slope[KNOTS];
    for (int m = 0; m < KNOTS; ++m) {
        knot[m] = _mm256_set1_epi8((char)sh.knot[m]);
        slope[m] = _mm256_set1_ps(sh.slope[m] * by);
    }

    // Second pass: own terms from the stored codes by SAD against the kinks. It is a separate loop because both jobs
    // together need more vector registers than AVX2 has.
    for (c = 0; c < n; c += 8) {
        P sum[KNOTS] = {};
        const uint64_t* to = code + c;
        const P real = _mm256_load_si256((const P*)(own2 + c));
        for (int g = 0; g < G; ++g, to += pitch) {
            const P r0 = _mm256_load_si256((const P*)to), r1 = _mm256_load_si256((const P*)to + 1);
            for (int m = 0; m < KNOTS; ++m) {
                const P t =
                    _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(_mm256_sad_epu8(r0, knot[m])),
                                                          _mm256_castsi256_ps(_mm256_sad_epu8(r1, knot[m])), 0x88));
                sum[m] = g ? _mm256_add_epi32(sum[m], t) : t;
            }
        }
        __m256 f = _mm256_set1_ps(zero);
        for (int m = 0; m < KNOTS; ++m) f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum[m]), slope[m], f);
        P own = _mm256_blendv_epi8(_mm256_set1_epi32(none), _mm256_cvtps_epi32(f), real);
        // Block layout: writes own back at the list positions the two groups of four indices came from.
        if (LIST == 2) {
            const P w = _mm256_packs_epi32(own, own);
            int16_t* u = own1 + (c & ~15) + (c >> 1 & 4);
            _mm_storel_epi64((__m128i*)u, _mm256_castsi256_si128(w));
            _mm_storel_epi64((__m128i*)(u + 8), _mm256_extracti128_si256(w, 1));
        } else {
            own = _mm256_permutevar8x32_epi32(own, order);
            const __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(own), _mm256_extracti128_si256(own, 1));
            _mm_store_si128((__m128i*)(own1 + c), w);
            _mm_store_si128((__m128i*)(own2 + c), _mm_unpacklo_epi16(w, w));
            _mm_store_si128((__m128i*)(own2 + c) + 1, _mm_unpackhi_epi16(w, w));
        }
    }

    // Tail padding: empty slots past n.
    for (; c < n + 40; c += 8) {
        _mm_store_si128((__m128i*)(own1 + c), _mm_set1_epi16((short)none));
        _mm256_store_si256((P*)(own2 + c), _mm256_set1_epi16((short)none));
        for (int g = 0; g < G; ++g) {
            _mm256_store_si256((P*)(code + (size_t)g * pitch + c), _mm256_setzero_si256());
            _mm256_store_si256((P*)(code + (size_t)g * pitch + c) + 1, _mm256_setzero_si256());
        }
    }
}

// Common body of see, see_list and see_blocks: sizes the buffers, prepares the anchors and picks the encoder for the
// kind of column list.
void see_any(const XYZ& X, int from, const int32_t* list, int n, const float* px, const float* py, const float* pz,
             int T, float scale, int bias, int none, Seen& o, bool blocks) {
    float* an = lay_out(n, T, scale, bias, o);
    // Four coefficients per anchor p, so that |r - p|^2 + LIFT = |r|^2 + a0 x + a1 y + a2 z + a3 takes three fused
    // multiply-adds.
    for (int k = 0; k < T; ++k) {
        const float x = px[k], y = py[k], z = pz[k];
        an[4 * k] = -2 * x;
        an[4 * k + 1] = -2 * y;
        an[4 * k + 2] = -2 * z;
        an[4 * k + 3] = x * x + y * y + z * z + LIFT;
    }

    // Anchors that fill the last group of 8 get the squared distance |r|^2 + FAR^2, which is clamped to TOP. They give
    // the same byte on both sides and add nothing to the byte differences.
    for (int k = T; k < 8 * o.G; ++k) {
        an[4 * k] = an[4 * k + 1] = an[4 * k + 2] = 0;
        an[4 * k + 3] = FAR * FAR;
    }
    if (blocks) encode<2>(X, from, list, an, none, o);
    else if (list) encode<1>(X, from, list, an, none, o);
    else encode<0>(X, from, list, an, none, o);
}
}  // namespace

void see(const XYZ& X, int from, int n, const float* px, const float* py, const float* pz, int T, float scale, int bias,
         int none, Seen& o) {
    see_any(X, from, nullptr, n, px, py, pz, T, scale, bias, none, o, false);
}
void see_list(const XYZ& X, const int32_t* list, int n, const float* px, const float* py, const float* pz, int T,
              float scale, int bias, int none, Seen& o) {
    see_any(X, 0, list, n, px, py, pz, T, scale, bias, none, o, false);
}
void see_blocks(const XYZ& X, const int32_t* list, int n, const float* px, const float* py, const float* pz, int T,
                float scale, int bias, int none, Seen& o) {
    see_any(X, 0, list, n, px, py, pz, T, scale, bias, none, o, true);
}
namespace {
// Fills one row of 32 cells per residue of a, with G fixed at compile time. Row r starts at column
// c0[r] - first of b.
template <int G>
void band(const Seen& __restrict a, int rows, const Seen& __restrict b, const int* __restrict c0, int first,
          int16_t* __restrict out) {
    for (int r = 0; r < rows; ++r) qa::st(out + 32 * (size_t)r, weigh<G>(a, r, b, c0[r] - first));
}
}  // namespace

// Dispatches on the number of anchor groups so that the inner loops have a fixed length.
void weigh_band(const Seen& a, int rows, const Seen& b, const int* c0, int first, int16_t* out) {
    switch (a.G) {
    case 1: return band<1>(a, rows, b, c0, first, out);
    case 2: return band<2>(a, rows, b, c0, first, out);
    case 3: return band<3>(a, rows, b, c0, first, out);
    case 4: return band<4>(a, rows, b, c0, first, out);
    case 5: return band<5>(a, rows, b, c0, first, out);
    case 6: return band<6>(a, rows, b, c0, first, out);
    case 7: return band<7>(a, rows, b, c0, first, out);
    case 8: return band<8>(a, rows, b, c0, first, out);
    }
}
float list_weights(const XYZ& A, const XYZ& B, const Pair* m, int L, int i0, int rows, const int* j0, int T, int turn,
                   float scale, int none, Seen& a, Seen& b, int16_t* H) {
    // One Seen holds at most 64 anchors.
    T = std::max(1, std::min({T, L, 64}));
    alignas(64) float p[6][64];
    // Position of the sample inside each stride of the list. It moves by a golden-ratio step per turn, so successive
    // turns pick different pairs.
    float at = 0.5f + 0.381966f * float(turn);
    at -= float(int(at));
    // Each anchor stands for L / T list pairs, each counted twice in S. The factor is capped at SCALE_MOST and the
    // returned scale is lowered to match.
    const float by = std::min(SCALE_MOST, scale * 2 * float(L) / float(T));
    scale = by * float(T) / (2 * float(L));
    // share rescales the own terms by the q_weigh_theta_list ratio.
    a.share = b.share = list_share;
    int n = 0;
    for (int t = 0; t < T; ++t, ++n) {
        const Pair& q = m[std::min(L - 1, int((float(t) + at) * float(L) / float(T)))];
        p[0][n] = A.x[q.first];
        p[1][n] = A.y[q.first];
        p[2][n] = A.z[q.first];
        p[3][n] = B.x[q.second];
        p[4][n] = B.y[q.second];
        p[5][n] = B.z[q.second];
    }
    // The bias is the 0.2 term of the candidate pair itself.
    see(A, i0, rows, p[0], p[1], p[2], n, by, int(THETA * scale + 0.5f), none, a);
    // The columns of b span all row windows, from j0[0] to j0[rows - 1] + 31.
    see(B, j0[0], j0[rows - 1] + 32 - j0[0], p[3], p[4], p[5], n, by, 0, none, b);
    weigh_band(a, rows, b, j0, j0[0], H);
    a.share = b.share = 1;
    return scale;
}
namespace {
// Transposes a W x W tile of floats held in W registers, in place.
KERN_INLINE void turn(vf* v) {
    __m256 *r = (__m256*)v, t[8], u[8];
    for (int i = 0; i < 8; i += 2) {
        t[i] = _mm256_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        u[i] = _mm256_shuffle_ps(t[i], t[i + 2], 0x44);
        u[i + 1] = _mm256_shuffle_ps(t[i], t[i + 2], 0xee);
        u[i + 2] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0x44);
        u[i + 3] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0xee);
    }
    for (int e = 0; e < 4; ++e) {
        r[e] = _mm256_permute2f128_ps(u[e], u[e + 4], 0x20);
        r[e + 4] = _mm256_permute2f128_ps(u[e], u[e + 4], 0x31);
    }
}

// Unsigned 32-bit maximum: lane by lane with two arguments, over all lanes with one.
KERN_INLINE vi umax(vi a, vi b) { return (vi)_mm256_max_epu32((__m256i)a, (__m256i)b); }
KERN_INLINE unsigned umax(vi a) {
    __m128i s = _mm_max_epu32(_mm256_castsi256_si128((__m256i)a), _mm256_extracti128_si256((__m256i)a, 1));
    s = _mm_max_epu32(s, _mm_shuffle_epi32(s, 0x4e));
    return (unsigned)_mm_cvtsi128_si32(_mm_max_epu32(s, _mm_shuffle_epi32(s, 0xb1)));
}

// sample_net for at most 64 pairs held in N vectors. All terms between pairs are computed once and kept in a matrix, so
// striking a pair costs one row subtraction. A term is phi / THETA; a net is what its pair adds to S, divided by 2
// THETA.
template <int N>
uint64_t strike_kept(const XYZ& A, const XYZ& B, const Pair* m, int C) {
    // p: x, y, z and squared norm of the A residues (rows 0 to 3) and of the B residues (rows 4 to 7). M: the symmetric
    // matrix of terms.
    alignas(64) float p[8][64], M[64][64];
    constexpr float HUGE_ = 1e30f;  // net of a struck pair or of an unused lane
    // Zeroes the last vector of each row so that lanes past C hold defined values.
    for (int h = 0; h < 8; ++h) store(p[h] + W * (N - 1), vf{});
    for (int k = 0; k < C; ++k) {
        const int i = m[k].first, j = m[k].second;
        p[0][k] = A.x[i];
        p[1][k] = A.y[i];
        p[2][k] = A.z[i];
        p[4][k] = B.x[j];
        p[5][k] = B.y[j];
        p[6][k] = B.z[j];
    }
    const vi last = lanes() < C - W * (N - 1);  // lanes of the last vector that hold a pair
    vf most = {};

    // Scales A by SA and B by SB = 2 SA, which gives term() its arguments u and v4 directly as squared distances.
    for (int c = 0; c < N; ++c)
        for (int h = 0; h < 8; h += 4) {
            const vf s = all(h ? SB : SA), x = load(p[h] + W * c) * s, y = load(p[h + 1] + W * c) * s,
                     z = load(p[h + 2] + W * c) * s, q = fma(x, x, fma(y, y, z * z));
            store(p[h] + W * c, x);
            store(p[h + 1] + W * c, y);
            store(p[h + 2] + W * c, z);
            store(p[h + 3] + W * c, q);
            most = vmax(most, q);
        }

    // Small offset relative to the largest squared norm. It keeps squared distances positive in spite of cancellation.
    const float lift = 2e-6f * -hmin(-most) + 1e-12f;
    vf net[N];
    // Each net starts at 0.5, which is the 0.2 of the pair itself divided by 2 THETA.
    for (int c = 0; c < N; ++c) net[c] = all(0.5f);
    for (int c = 0; c < N; ++c) {
        const float* q = p[0] + W * c;
        const vi in = c == N - 1 ? last : vi{} - 1;
        // The rows of p are 64 floats apart, so q + 64 * h is row h at this block of lanes.
        const vf ax = load(q) * -2.0f, ay = load(q + 64) * -2.0f, az = load(q + 128) * -2.0f, an = load(q + 192) + lift,
                 bx = load(q + 256) * -2.0f, by = load(q + 320) * -2.0f, bz = load(q + 384) * -2.0f,
                 bn = load(q + 448) + lift;
        // Terms between pair k and the W pairs of block c; lanes outside keep give 0.
        auto row = [&](int k, vi keep) {
            vf num, rec;
            term<2>(fma(ax, all(p[0][k]), fma(ay, all(p[1][k]), fma(az, all(p[2][k]), an + all(p[3][k])))),
                    fma(bx, all(p[4][k]), fma(by, all(p[5][k]), fma(bz, all(p[6][k]), bn + all(p[7][k])))), num, rec);
            return keep ? num * rec : vf{};
        };
        vf acc = net[c];
        // Tiles off the diagonal are computed once and stored both as they are and transposed.
        for (int b = 0; b < c; ++b) {
            vf r[W];
            for (int e = 0; e < W; ++e) {
                r[e] = row(W * b + e, in);
                acc += r[e];
                store(M[W * b + e] + W * c, r[e]);
            }
            turn(r);
            vf s = {};
            for (int e = 0; e < W; ++e) {
                s += r[e];
                store(M[W * c + e] + W * b, r[e]);
            }
            net[b] += s;
        }
        // Tile on the diagonal, without the term of a pair with itself. M[k][k] = -HUGE_ makes the net of k huge when
        // row k is subtracted, which marks k as struck.
        for (int k = W * c, e = 0; k < std::min(C, W * c + W); ++k, ++e) {
            const vf t = row(k, in & (lanes() != e));
            acc += t;
            store(M[k] + W * c, t);
            M[k][k] = -HUGE_;
        }
        net[c] = acc;
    }
    net[N - 1] = last ? net[N - 1] : all(HUGE_);
    // Strikes the pair with the most negative net and takes its terms out of all nets, until no net is negative.
    for (int turn_ = 0; turn_ < C; ++turn_) {
        vi k = {};
        // Read as unsigned integers, negative floats exceed all positive ones and grow with magnitude. The low 6
        // mantissa bits are replaced by the pair index, so one maximum gives value and index.
        for (int c = 0; c < N; ++c) k = umax(k, ((vi)net[c] & ~63) | (lanes() + W * c));
        const unsigned worst = umax(k);
        if (!(worst >> 31)) break;  // sign bit clear: no negative net is left
        const float* r = M[worst & 63];
        for (int c = 0; c < N; ++c) net[c] -= load(r + W * c);
    }
    uint64_t left = 0;
    for (int c = 0; c < N; ++c) {
        const vi alive = net[c] < 1e20f;  // neither struck nor an unused lane
        left |= (uint64_t)bits(alive) << (W * c);
    }
    return left;
}
}  // namespace
uint64_t sample_net(const XYZ& A, const XYZ& B, const Pair* m, int C) {
    // Instantiated for the number of vectors needed.
    switch ((C + W - 1) / W) {
    case 1: return strike_kept<1>(A, B, m, C);
    case 2: return strike_kept<2>(A, B, m, C);
    case 3: return strike_kept<3>(A, B, m, C);
    case 4: return strike_kept<4>(A, B, m, C);
    case 5: return strike_kept<5>(A, B, m, C);
    case 6: return strike_kept<6>(A, B, m, C);
    case 7: return strike_kept<7>(A, B, m, C);
    default: return strike_kept<8>(A, B, m, C);
    }
}
void weigh_set_up_from_options() {
    // Parameters of the byte curve, passed to Shape: decay length alpha and ramp range from..to in Angstrom, theta for
    // the own terms, top for the rise below 3.8 A.
    const double alpha = options::number("q_weigh_alpha", 22), from = options::number("q_weigh_from", 3),
                 to = options::number("q_weigh_to", 12), theta = options::number("q_weigh_theta", 0.29),
                 top = options::number("q_weigh_top", 0.02);
    const double list = options::number("q_weigh_theta_list", theta);
    shape = Shape(alpha, from, to, theta, top, {26, to + 2, to - 3, 3.8});
    list_share = float(list / theta);
}
}  // namespace kern

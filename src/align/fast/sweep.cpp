// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Banded refinement ("sweep") of an existing alignment: a dynamic program in a 16-column window around the current
// list, where each path also scores against its own last 8 pairs. Passes run alternately forward and backward along the
// chains. Changes are accepted stretch by stretch, and the result is kept only if S rises.

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include "sweep.hpp"
#include "align.hpp"
#include "align_half.hpp"
#include "kterm.hpp"
#include "options.hpp"
#include "weigh.hpp"
namespace qa {
// The two headers below define file-local helpers and are meant to be included inside namespace qa. The helpers not
// used here would raise warnings.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "align_pass.hpp"
#include "align_fast.hpp"
#pragma GCC diagnostic pop
using kern::Pair;
using kern::vf;
using kern::vi;

// A part where the candidate list and the current list differ, bounded by pairs they share.
struct Stretch {
    int x0, x1, y0, y1;  // [x0,x1) in the candidate, [y0,y1) in the current list
};

// Reusable buffers behind a SweepRoom. One room must not be used by two threads at once.
struct SweepWork {
    Buf<int> j0;                             // first column of each row's 16-wide window
    Buf<uint32_t> want;                      // per row, bit l set: cell j0 + l is computed
    Buf<char> mark;                          // per residue of B, the flag byte of its unit
    Buf<float> F, H, xa, xb, TB;             // F: stretch fields; H: cell weights; rest: own_path
    Buf<int32_t> path, from;                 // path histories and predecessor cells, see Band
    kern::Pairs few, next, came, keep, out;  // few: sample of m; next: candidate; keep: input copy
    std::vector<float> nets;                 // copy of the caller's nets, for restoring
    std::vector<Stretch> st;
    kern::Scratch kern;  // scratch of the scoring kernels
};
SweepRoom::SweepRoom() : w(new SweepWork) {}
SweepRoom::~SweepRoom() = default;
SweepKnobs SweepKnobs::from_options() {
    SweepKnobs k;

// Reads option q_sweep_<field>, with the field's default as fallback.
#define QS(x) k.x = decltype(k.x)(options::number("q_sweep_" #x, k.x))
    QS(from);
    QS(passes);
    QS(price);
    QS(bar);
    QS(near);
    QS(beyond);
    QS(forward);
    QS(backward);
    QS(share);
    QS(least);
    QS(most);
    QS(brief);
#undef QS
    // A path remembers its last 8 pairs, which covers every pair at most 8 residues back; a larger reach is not
    // supported.
    k.forward = std::max(0, std::min(8, k.forward));
    k.backward = std::max(0, std::min(8, k.backward));
    k.near = std::max(0, k.near);
    k.beyond = std::max(0, k.beyond);
    k.least = std::max(1, k.least);
    k.most = std::max(1, k.most);
    k.brief = std::max(0.0f, std::min(10.0f, k.brief));
    return k;
}
namespace {
// Empty entry of a path history. An entry is row << 16 | column, and here both 16-bit halves are negative.
constexpr int32_t NOBODY = int32_t(0x80008000u);

// Scale of a near term. The term is phi / 0.2, between -9 and 1.
constexpr float STEP = 24;

// Copies the scaled x, y and z of residues from..to into three rows of the given pitch, reversed if back is set. Each
// row starts with 16 zeros, so residue number k of the range is at o[16 + k].
void lay_axis(const flat::Chain& c, int from, int to, bool back, float scale, float* o, int pitch) {
    for (int a = 0; a < 3; ++a, o += pitch) {
        const float* p = (a == 0 ? c.x : a == 1 ? c.y : c.z).data();
        std::fill(o, o + 16, 0.0f);
        if (back)
            for (int i = to; i >= from; --i) o[16 + to - i] = p[i] * scale;
        else
            for (int i = from; i <= to; ++i) o[16 + i - from] = p[i] * scale;
    }
}

// For entry r of a lay_axis buffer, writes the squared distances to the 16 entries before it; out[l] belongs to entry r
// - 16 + l. The small constant keeps the values above zero.
inline void squares(const float* p, int pitch, int r, float* out) {
    using namespace kern;
    for (int l = 0; l < 16; l += W) {
        const vf x = load(p + r + l) - p[r + 16], y = load(p + pitch + r + l) - p[pitch + r + 16],
                 z = load(p + 2 * pitch + r + l) - p[2 * pitch + r + 16];
        store(out + l, fma(x, x, fma(y, y, fma(z, z, all(1e-6f)))));
    }
}

// Inputs and work buffers of one banded run, the same for all its rows. j0, want and H are indexed by the original row
// of the band; xa, TB, path and from follow the direction of the run.
struct Band {
    // R rows; c0, c1 first and last real column of B; end last window column, which may pass the chain end; pa pitch of
    // xa; place number of low bits that hold a cell index; h how many residues back a path's own pairs are scored; by
    // 12-bit fixed-point factor from summed terms to score units; brief price per pair of a short run, in packed units.
    int R, c0, c1, end, pa, place, h, by, brief;
    const int* j0;
    const uint32_t* want;
    const int32_t* H;      // packed cell weights, pitch 32 per row, 16 used
    const float *xa, *TB;  // xa: scaled A coordinates; TB: squares() per column
    int32_t *path, *from;  // path: ring of histories; from: predecessor cell
};

// State carried from row to row. G, V and top pack the score in the high bits and, in the low `place` bits, the index
// 16 * (row + 1) + lane of the cell that ends the path, so a plain maximum also carries the argmax.
struct Walk {
    // V: paths ending in each cell of the last row, 0 for no cell. G: best path ending above and left of each cell.
    // top: best path so far. K: length of the current diagonal run, capped at 4.
    int32_t G[16] = {}, V[16] = {}, K[16] = {}, top = 0;
    int before = 0;  // first window column of the last row
    int32_t best() const { return top; }
};

// Computes row r of the band; the near terms are summed in float. With BACK the rows and columns are mirrored, so the
// run starts at the end of both chains.
template <bool BACK>
inline void row(const Band& b, Walk& k, int r) {
    using namespace kern;
    const int q = BACK ? b.R - 1 - r : r, first = BACK ? b.end - (b.j0[q] + 15) : b.j0[q] - b.c0,
              d = std::min(first - k.before, 16), places = (1 << b.place) - 1,
              shift = first - (BACK ? b.end - b.c1 : 0);
    k.before = first;
    // History of the cell packed in x, or the empty slot 0 for no cell or a cell too many rows back to matter.
    const auto kept = [&](int32_t x) {
        return b.path + ((x & places) >= 16 * std::max(1, r - 16) ? 8 * ((x & 511) + 1) : 0);
    };
    int32_t G[16], D[16], K[16];
    float ta[16], u[16], v[16], on[16], t[16];
    for (int l = 0; l < 16; ++l) {
        G[l] = l + d < 16 ? k.G[l + d] : k.top;
        const int x = l + d - 1;
        D[l] = x >= 0 && x < 16 ? k.V[x] : 0;
        K[l] = D[l] ? std::min(k.K[x] + 1, 4) : 0;
    }
    std::fill(k.V, k.V + 16, 0);
    if (b.want[q]) squares(b.xa, b.pa, r, ta);
    for (uint32_t y = b.want[q]; y; y &= y - 1) {
        const int e = __builtin_ctz(y), l = BACK ? 15 - e : e, c = shift + l;
        const float* tb = b.TB + 16 * size_t(c);
        // Entries 0..7 come from the diagonal predecessor, 8..15 from the gap predecessor. Entries that do not count
        // get harmless distances and weight 0.
        for (int x = 0; x < 16; ++x) {
            const int32_t p = kept(x < 8 ? D[l] : G[l])[x & 7];
            const int ia = (p >> 16) - (r - 16), ib = int16_t(p & 0xffff) - (c - 16);
            const bool near = ia >= 0 && ib >= 0 && std::max(ia, ib) + b.h >= 16;
            u[x] = near ? ta[ia] : 1;
            v[x] = near ? tb[ib] : 4;
            on[x] = near ? STEP : 0;
        }
        for (int x = 0; x < 16; x += W) {
            vf num, rec;
            term<2>(load(u + x), load(v + x), num, rec);
            store(t + x, num * rec * load(on + x));
        }
        float s[2] = {0, 0};
        for (int x = 0; x < 16; ++x) s[x >> 3] += t[x];
        // vd continues the diagonal, vg joins after a gap.
        const int32_t vd = D[l] + int32_t(uint32_t((int(s[0]) * b.by) >> 12) << b.place),
                      vg = G[l] + int32_t(uint32_t((int(s[1]) * b.by) >> 12) << b.place), anew = std::max(vg, 0),
                      best = K[l] && vd >= anew ? vd : anew, at = best & places, me = 16 * (r + 1) + l;
        k.V[l] = best - at + b.H[32 * size_t(q) + size_t(e)] + me;
        k.K[l] = K[l] && vd >= anew ? K[l] : 1;
        b.from[me] = at;
        kept(me)[0] = r << 16 | c;
        std::memcpy(kept(me) + 1, kept(at), 28);
    }

    // Running maximum to the left of each cell, after the price for leaving a run shorter than 4.
    int32_t m = 0;
    for (int l = 0; l < 16; ++l) {
        k.G[l] = std::max(G[l], m);
        if (k.V[l]) m = std::max(m, k.V[l] - (k.K[l] & 3) * b.brief);
    }
    k.top = std::max(k.top, m);
}

// Runs the banded dynamic program over R rows from residue i0 of A and leaves the best path in w.next, in ascending
// order. H holds the packed cell weights; scale and place describe the packing.
template <bool BACK>
void own_path(const flat::Chain& A, const flat::Chain& B, int i0, int R, const int* j0, const uint32_t* want,
              const int32_t* H, float scale, int place, int h, float brief, SweepWork& w) {
    const int i1 = i0 + R - 1, c0 = j0[0], end = j0[R - 1] + 15, c1 = std::min(B.n - 1, end), C = c1 - c0 + 1,
              pa = R + 32, pb = C + 32, places = (1 << place) - 1;
    float *xa = w.xa.need(3 * size_t(pa)), *xb = w.xb.need(3 * size_t(pb)), *TB = w.TB.need(16 * size_t(C));
    // SB is twice SA because kern::term expects four times the scaled squared distance for the second chain.
    lay_axis(A, i0, i1, BACK, kern::SA, xa, pa);
    lay_axis(B, c0, c1, BACK, kern::SB, xb, pb);
    for (int c = 0; c < C; ++c) squares(xb, pb, c, TB + 16 * size_t(c));
    const Band b{R,
                 c0,
                 c1,
                 end,
                 pa,
                 place,
                 h,
                 int(2 * kern::THETA * scale / STEP * 4096 + 0.5f),
                 int(brief * scale) << place,
                 j0,
                 want,
                 H,
                 xa,
                 TB,
                 w.path.need(8 * 513),
                 w.from.need(16 * (size_t(R) + 1))};

    // Slot 0 is the empty history.
    std::fill(b.path, b.path + 8, NOBODY);
    Walk k;
    for (int r = 0; r < R; ++r) row<BACK>(b, k, r);
    w.next.clear();
    // Follows the predecessor indices from the best end cell; index 0 ends the path.
    for (int t = k.best() & places; t; t = b.from[t]) {
        const int q = BACK ? R - (t >> 4) : (t >> 4) - 1;
        w.next.emplace_back(i0 + q, j0[q] + (BACK ? 15 - (t & 15) : t & 15));
    }
    if (!BACK) std::reverse(w.next.begin(), w.next.end());
}

// Counts the pairs that lie in diagonal runs shorter than 4 in the list made of up to 4 pairs of m before y0, the K
// pairs of x, and up to 4 pairs of m from y1 on.
int in_short_runs(const Pair* m, int L, int y0, int y1, const Pair* x, int K) {
    int sum = 0, run = 0;
    Pair last{-9, -9};
    const auto go = [&](const Pair& p) {
        if (p.first == last.first + 1 && p.second == last.second + 1) ++run;
        else {
            sum += run < 4 ? run : 0;
            run = 1;
        }
        last = p;
    };
    for (int y = std::max(0, y0 - 4); y < y0; ++y) go(m[y]);
    for (int t = 0; t < K; ++t) go(x[t]);
    for (int y = y1; y < std::min(L, y1 + 4); ++y) go(m[y]);
    return sum + (run < 4 ? run : 0);
}

// Merges the candidate w.next into m one stretch at a time: a stretch is taken only if it raises S plus price per pair,
// less brief per pair in a short run, while the rest of m stays. Leaves the merged list in w.next and returns the
// number of stretches taken.
int by_stretches(const flat::Chain& A, const flat::Chain& B, const Pairs& m, const float* net, float price, float brief,
                 SweepWork& w) {
    const Pairs& x = w.next;
    const int L = int(m.size()), N = int(x.size());
    w.st.clear();
    w.came.clear();
    // Walks both sorted lists together and cuts the differences into stretches. w.came collects the candidate's pairs
    // of all stretches.
    for (int a = 0, b = 0; a < L || b < N;) {
        if (a < L && b < N && m[a] == x[b]) {
            ++a;
            ++b;
            continue;
        }
        Stretch s{b, b, a, a};
        while ((a < L || b < N) && !(a < L && b < N && m[a] == x[b])) {
            if (b >= N || (a < L && m[a] < x[b])) ++a;
            else w.came.push_back(x[b++]);
        }
        s.x1 = b;
        s.y1 = a;
        w.st.push_back(s);
    }
    if (w.st.empty()) return 0;
    // F: score of each new pair against all of m. G: scratch for the score against the replaced stretch alone.
    float *F = w.F.need(2 * w.came.size() + 32), *G = F + w.came.size();
    kern::field_cells(A, B, m.data(), L, w.came.data(), int(w.came.size()), F, w.kern);
    int took = 0, a = 0;
    w.out.clear();
    for (const Stretch& s : w.st) {
        const int K = s.x1 - s.x0, J = s.y1 - s.y0;
        // d estimates the gain: new pairs against m and among themselves, minus the nets of the replaced pairs, minus
        // new against replaced pairs. Terms inside the replaced stretch appear in two nets, so one copy is added back.
        float d = price * float(K - J);
        for (int k = 0; k < K; ++k) d += 2 * F[k];
        for (int y = s.y0; y < s.y1; ++y) d -= net[y];
        d += K > 1 ? kern::S_of(A, B, x.data() + s.x0, K, w.kern, kern::QUICK) : kern::THETA * float(K);
        if (J > 1) d += kern::S_of(A, B, m.data() + s.y0, J, w.kern, kern::QUICK) - kern::THETA * float(J);
        if (K && J) {
            kern::field_cells(A, B, m.data() + s.y0, J, x.data() + s.x0, K, G, w.kern);
            for (int k = 0; k < K; ++k) d -= 2 * G[k];
        }
        d += brief * float(in_short_runs(m.data(), L, s.y0, s.y1, m.data() + s.y0, J) -
                           in_short_runs(m.data(), L, s.y0, s.y1, x.data() + s.x0, K));
        w.out.insert(w.out.end(), m.begin() + a, m.begin() + s.y0);
        a = s.y1;
        F += K;
        // The small margin keeps rounding noise from causing swaps.
        if (d > 0.02f) {
            w.out.insert(w.out.end(), x.begin() + s.x0, x.begin() + s.x1);
            ++took;
        } else w.out.insert(w.out.end(), m.begin() + s.y0, m.begin() + s.y1);
    }
    w.out.insert(w.out.end(), m.begin() + a, m.end());
    w.next.swap(w.out);
    return took;
}
}  // namespace

// Reference: large neighbourhood search, P. Shaw 1998.
void sweep(const flat::Chain& A, const flat::Chain& B, kern::Pairs& m, float& S, std::vector<float>& net,
           const char* ia, const char* ib, int passes, float allow, const SweepKnobs& k, SweepRoom& room) {
    SweepWork& w = *room.w;
    // Row and column must fit the signed 16-bit halves of a history entry, hence the limit on chain length.
    if (m.size() < 8 || net.size() < m.size() || !(S > 0) || A.n > 16000 || B.n > 16000) return;
    // ia and ib hold one flag byte per unit. A cell is allowed if the bytes of the two residues' deepest units share a
    // bit. Unit 0 is the whole chain, so no limit applies if the entries at index 0 share a bit.
    const bool marks = ia && ib && !(ia[0] & ib[0]);
    const float S0 = S;
    w.keep = m;
    w.nets.assign(net.begin(), net.begin() + long(m.size()));
    bool moved = false;
    // 16 spare bytes, because the mask step loads 16 bytes from any window start.
    char* mark = w.mark.need(size_t(B.n) + 16);
    if (marks) {
        for (int j = 0; j < B.n; ++j) mark[j] = ib[B.t_deepest[size_t(j)]];
        std::memset(mark + B.n, 0, 16);
    }
    for (int pass = 0; pass < passes && m.size() >= 8; ++pass) {
        const int L = int(m.size()), d = k.near, h = pass & 1 ? k.backward : k.forward,
                  i0 = std::max(0, m[0].first - k.beyond), i1 = std::min(A.n - 1, m.back().first + k.beyond),
                  R = i1 - i0 + 1;
        // Spare room at the end, because windows_of writes whole vectors.
        int* j0 = w.j0.need(size_t(A.n) + 17);
        windows_of<16>(m, i0, i1, B.n, j0);
        uint32_t* want = w.want.need(size_t(R));
        std::memset(want, 0, 4 * size_t(R));
        // Wanted cells: within `near` columns of each diagonal of m, from `beyond` rows before the diagonal's first
        // pair to `beyond` rows after its last.
        for (int t = 0; t < L;) {
            int e = t;
            const int off = m[t].second - m[t].first;
            while (e + 1 < L && m[e + 1].second - m[e + 1].first == off && m[e + 1].first - m[e].first <= 2 * k.beyond)
                ++e;
            for (int i = std::max(i0, m[t].first - k.beyond), to = std::min(i1, m[e].first + k.beyond); i <= to; ++i) {
                const int c = i + off - j0[i - i0], lo = std::max(0, c - d),
                          hi = std::min({15, c + d, B.n - 1 - j0[i - i0]});
                if (lo <= hi) want[i - i0] |= (~0u >> (31 - hi)) & (~0u << lo);
            }
            t = e + 1;
        }
        // Drops cells whose units share no flag bit, then puts the pairs of m back.
        if (marks) {
            for (int r = 0; r < R; ++r)
                want[r] &= ~uint32_t(
                    _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_and_si128(_mm_loadu_si128((const __m128i*)(mark + j0[r])),
                                                                   _mm_set1_epi8(ia[A.t_deepest[size_t(i0 + r)]])),
                                                     _mm_setzero_si128())));
            for (const Pair& p : m) {
                const int e = p.second - j0[p.first - i0];
                if (e >= 0 && e < 16) want[p.first - i0] |= 1u << e;
            }
        }
        // An evenly spaced sample of m stands for the whole list in the far field. The offset differs between forward
        // and backward passes.
        const int T = std::min({L, k.most, std::max(k.least, int(float(L) * k.share))});
        w.few.resize(size_t(T));
        for (int t = 0; t < T; ++t)
            w.few[size_t(t)] = m[size_t((float(t) + (pass & 1 ? 0.3f : 0.7f)) * float(L) / float(T))];
        float* H = w.H.need(32 * size_t(R));
        kern::far_field(A, B, w.few.data(), T, i0, R, j0, want, h, H, w.kern);
        // Bits for the largest cell index; at least 9, because the history ring is addressed by the low 9 bits.
        const int place = std::max(9, 32 - __builtin_clz(unsigned(16 * R + 16)));
        // scale makes a bound on the path score fit the bits above the index. by scales the sampled field up to all L
        // pairs, counted in both orders.
        const float scale = std::min(32.0f, float(1 << (31 - place)) / (3 * S + (std::fabs(k.price) + 8) * float(R))),
                    by = 2 * float(L) / float(T);
        // Turns the field in place into packed integer weights (gain + price) * scale, and drops cells whose gain is
        // not above bar.
        for (int r = 0; r < R; ++r) {
            uint32_t keep = 0;
            for (int l = 0; l < 16; l += kern::W) {
                float* f = H + 32 * size_t(r) + l;
                const vi in = ((vi{} + int(want[r] >> l)) >> kern::lanes() & 1) != 0;
                const vf v = kern::fma((vf)((vi)kern::load(f) & in), kern::all(by), kern::all(kern::THETA));
                keep |= kern::bits(in & (v > k.bar)) << l;
                *(kern::viu*)f =
                    (vi)((kern::vu) __builtin_convertvector(kern::vmax(v + k.price, kern::all(-64)) * scale, vi)
                         << place);
            }
            want[r] = keep;
        }
        if (pass & 1) own_path<true>(A, B, i0, R, j0, want, (const int32_t*)H, scale, place, h, k.brief, w);
        else own_path<false>(A, B, i0, R, j0, want, (const int32_t*)H, scale, place, h, k.brief, w);
        if (w.next.size() < 4 || !by_stretches(A, B, m, net.data(), k.price, k.brief, w)) break;
        // Trims and rescores the merged list, reusing the nets of m.
        const float now = kern::trim_from(A, B, w.next, m, net.data(), w.kern, -k.price);
        const float owed = k.brief * float(in_short_runs(nullptr, 0, 0, 0, w.next.data(), int(w.next.size())) -
                                           in_short_runs(nullptr, 0, 0, 0, m.data(), L));
        // The pass counts only if S plus price per pair, less the price of short runs, has risen.
        if (!(now + k.price * float(w.next.size()) - owed > S + k.price * float(L))) break;
        S = now;
        m.swap(w.next);
        // The trimming kernel leaves the nets of its result in the scratch vector f.
        net.assign(w.kern.f.begin(), w.kern.f.begin() + long(m.size()));
        moved = true;
    }
    if (!moved) return;
    // Final trim without the price per pair. The input is restored unless plain S is higher than at entry.
    S = kern::trim(A, B, m, w.kern, kern::QUICK, 0, int(allow * float(m.size()) + 0.5f), net.data());
    if (!(S > S0)) {
        m.swap(w.keep);
        net.swap(w.nets);
        S = S0;
        return;
    }
    net.assign(w.kern.f.begin(), w.kern.f.begin() + long(m.size()));
}
}  // namespace qa

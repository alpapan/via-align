// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// SIMD aligner: improves starting alignments (hints and frame matches) by repeated dynamic
// programming against a few sampled anchor pairs, then trims and scores the best ones. The align_*.hpp files included
// inside namespace qa are fragments of this translation unit only.

#include <stddef.h>
#include <stdint.h>
#include <cstring>
#include <cstdlib>
#include <utility>
#include <vector>
#include "align.hpp"
#include "align_half.hpp"
#include "align_step.hpp"
#include "weigh.hpp"
#include <algorithm>
#include <cmath>
namespace qa {
// Global tuning values of the aligner. Written during set-up, only read while aligning.
Knobs knobs;
#include "align_pass.hpp"
#include "align_fast.hpp"
#include "align_frames.hpp"
#include "align_cells.hpp"

// One candidate alignment while it is being improved, with the sample of its pairs that serves as anchors.
struct State {
    Pairs m;
    float z = -9, same = 0;                       // quick Z; share of pairs kept by the last band pass
    int keep[64], kept = 0, at[64], sampled = 0;  // indices into m: at = sampled, keep = surviving anchors
    bool still = false;                           // a band pass left the list almost unchanged
    int due = -1, due_sample = 0;                 // pending value() call: its turn (-1 none) and size
    kern::Z quick;                                // result of the last z_quick()
};

// All reusable buffers of one thread, owned by Scratch so that repeated calls do not allocate.
struct Work {
    Buf<float> na, nb;  // nearness to the anchors per residue of A and B
    CellRoom cells;
    Buf<int> rows, cols, j0;  // residue lists of full(); band window starts
    PassRoom pass;
    FrameRoom frames;
    Buf<uint32_t> wanted;  // step(): per row, bit mask of allowed band cells
    kern::Scratch kern;
    std::vector<State> st;  // candidates of align(); never shrinks
    State cur;              // the single candidate of refine()
    Pairs next, start, part;
    int order[64];  // candidate indices sorted by falling quick Z
};
Scratch::Scratch() : w(new Work) {}
Scratch::~Scratch() { delete w; }

// Clamps the knobs to the ranges that the fixed-size buffers need: sample and anchor counts lie in 4 to 64.
void set_up() {
    Knobs& k = knobs;
    k.best = std::max(1, k.best);
    k.per_b = std::min(100, k.per_b);
    k.held_end = std::max(0, k.held_end);
    k.held_least = std::max(1, k.held_least);
    auto hold = [](int& v) { v = std::max(4, std::min(64, v)); };
    k.full_step = k.full_step >= 2 ? 2 : 1;
    k.grow_step = k.grow_step >= 2 ? 2 : 1;
    hold(k.sample);
    hold(k.anchors_full);
    hold(k.anchors_grow);
    hold(k.anchors);
    hold(k.anchors_last);
    for (Plan& p : k.plan) {
        hold(p.sample);
        hold(p.anchors);
        // A held run must be longer than the two ends that are released from it.
        if (p.held) p.held = std::max(p.held, 2 * k.held_end + 1);
    }
}

void prepare(const q::Chain& c, AChain& a, bool frames) {
    a.c = &c;
    a.n = c.n;
    a.tree = kern::tree_of_chain(c);
    // Residue numbers are stored as int16_t below, so very long chains get no frames.
    if (c.n >= 32000 || !frames) return;
    // unit[u] is the size of unit u, unit[32 + u] its score normaliser. Only the first 32 units are tracked.
    a.unit.assign(64, 0.0f);
    for (int u = 0; u < c.tnodes && u < 32; ++u) {
        a.unit[u] = float(c.t_size[u]);
        a.unit[32 + u] = std::pow(kern::mean_score(a.unit[u]), -0.5f * knobs.norm2);
    }
    for (const auto& e : c.elements) {
        a.beg.push_back(int16_t(e.beg));
        a.end.push_back(int16_t(e.end));
        // Bit mask of the units that contain the middle residue of the element; bit 0 (the whole chain) is always set.
        int u = c.t_deepest[(e.beg + e.end) / 2];
        while (u >= 32) u = c.t_parent[u];
        uint32_t m = 1;
        for (; u > 0; u = c.t_parent[u]) m |= 1u << u;
        a.in.push_back(m);
    }
    a.el.assign(size_t(c.n), 0);
    for (size_t e = 0; e < a.beg.size(); ++e)
        for (int r = a.beg[e]; r <= a.end[e]; ++r) a.el[size_t(r)] = int16_t(e);
    make_frames(c, a);
}

namespace {
// The two chains and the scratch of one call, bundled to shorten argument lists.
struct Job {
    const AChain &A, &B;
    Scratch& s;
    Work& w;
};

// Fraction of the pairs of m that also occur in o. Both lists must be in rising order. The thread-local table is all -1
// between calls; only touched entries are reset.
inline float shared(const Pairs& m, const Pairs& o) {
    if (m.empty() || o.empty()) return 0.0f;
    static thread_local std::vector<int32_t> mate;
    const size_t room = size_t(std::max(m.back().first, o.back().first)) + 1;
    if (mate.size() < room) mate.resize(room, -1);
    int32_t* at = mate.data();
    size_t n = 0;
    for (const auto& p : o) at[p.first] = p.second;
    for (const auto& p : m) n += at[p.first] == p.second;
    for (const auto& p : o) at[p.first] = -1;
    return float(n) / m.size();
}

// Anchor count for a list: at least T, and one per per_anchor pairs, rounded up to a multiple of 8, at
// most 64.
inline int enough_for(const State& t, int T) {
    return std::max(T, std::min(64, (int(t.m.size()) / knobs.per_anchor + 7) & ~7));
}

// Samples evenly spaced pairs of t.m ('most' of them, more for long lists, see enough_for) and keeps as anchors those
// that pass kern::sample_net. 'turn' selects which sample; lists under 4 pairs get no anchors.
void value(Job& j, State& t, int turn, int most) {
    t.due = -1;
    const int L = int(t.m.size());
    if (L < 4) {
        t.kept = 0;
        return;
    }
    const int C = std::min(enough_for(t, most), L);
    // count[10] accumulates a deterministic estimate of the work done.
    j.s.count[10] += C * C + 1000;
    // Golden-ratio phase shift, so that each turn samples different positions of the list.
    float ph = turn * 0.381966f + 0.5f;
    ph -= int(ph);
    int* at = t.at;
    t.sampled = C;
    for (int x = 0; x < C; ++x) at[x] = std::min(L - 1, int((x + ph) * L / C));
    struck(j.A, j.B, t.m, at, C, j.w.cells, t.keep, t.kept);
}

// Runs a postponed value() if one is due. True if at least 4 anchors are left.
inline bool ready(Job& j, State& t) {
    if (t.due >= 0) value(j, t, t.due, t.due_sample);
    return t.kept >= 4;
}

// Index of the x-th of T evenly spread picks among kept items: (2x+1)*kept/(2T), with the division replaced by a 24-bit
// reciprocal 'by'. Exact for T and kept up to 64.
inline int share_of(int x, int kept, uint32_t by) { return int(uint32_t((2 * x + 1) * kept) * by >> 24); }

// Copies the coordinates of T anchor pairs, spread evenly over t.keep, into a (chain A) and b (chain B). Picks repeat
// if T exceeds t.kept.
inline void anchors(const Job& j, const State& t, int T, Points& a, Points& b) {
    const uint32_t per = (1u << 24) / uint32_t(2 * T) + 1;
    const q::Chain &A = *j.A.c, &B = *j.B.c;
    for (int x = 0; x < T; ++x) {
        const auto& p = t.m[t.keep[share_of(x, t.kept, per)]];
        a.x[x] = A.x[p.first];
        a.y[x] = A.y[p.first];
        a.z[x] = A.z[p.first];
        b.x[x] = B.x[p.second];
        b.y[x] = B.y[p.second];
        b.z[x] = B.z[p.second];
    }
}

// Realigns without a band: dynamic programming over all residues near the anchors. step 2 uses every second row (of the
// given parity); run > 0 holds long trusted runs of t.m fixed.
void full(Job& j, const State& t, float reach, Pairs& out, int step, int parity, int T, int run) {
    T = enough_for(t, T);
    if (int(t.m.size()) >= knobs.long_from) reach = std::min(reach, knobs.reach2);
    Scratch& s = j.s;
    Work& w = j.w;
    const AChain &A = j.A, &B = j.B;
    Points pa, pb;
    anchors(j, t, T, pa, pb);
    // Padding: in_reach writes 32 sentinel floats past the nearness values and whole 16-entry blocks past the end of
    // each list; twice() lengthens a list by one entry per gap marker.
    float *na = w.na.need(size_t(A.n) + 32), *nb = w.nb.need(size_t(B.n) + 32);
    int *const ra = w.rows.need(2 * size_t(A.n) + 40), *const cb = w.cols.need(2 * size_t(B.n) + 40);
    s.count[10] += 2000;
    // Aligns residues [a0,a1) of A with [b0,b1) of B. Returns false, leaving out untouched, if either side is shorter
    // than 'least' or neither side is longer than 'small', before or after the reach filter.
    auto piece = [&](int a0, int a1, int b0, int b1, int least, int small, Pairs& out) {
        if (std::min(a1 - a0, b1 - b0) < least || std::max(a1 - a0, b1 - b0) <= small) return false;
        nearness(A, a0, a1, pa.x, pa.y, pa.z, T, knobs.far, na);
        nearness(B, b0, b1, pb.x, pb.y, pb.z, T, knobs.far, nb);
        s.count[10] += (a1 - a0 + b1 - b0) * 14;
        // Lists of residues close enough to the anchors; the chain length serves as the gap marker between stretches.
        int *rows = ra, *cols = cb, nr = in_reach(na, a0, a1, A.n, reach, rows),
            nc = in_reach(nb, b0, b1, B.n, reach, cols);
        if (std::min(nr, nc) < least || std::max(nr, nc) <= small) return false;
        s.count[10] +=
            std::min(nc * ((nr + 31) / 32 + 3), nr * ((nc + 31) / 32 + 3)) * (9 + 6 * ((T + 7) / 8)) / step + 3000;
        // Large problems scale cell scores down by 2^sh so that 16-bit sums do not overflow; the opening cost follows.
        const int sh = more_shift(std::min(nr, nc)), open = std::max(1, knobs.open / step >> sh);
        // Swap the roles of the chains if that needs fewer vector operations.
        const bool turn = nc * ((nr + 31) / 32 + 3) < nr * ((nc + 31) / 32 + 3);
        if (turn) {
            std::swap(rows, cols);
            std::swap(nr, nc);
        }
        const int pr = turn ? B.n : A.n, pc = turn ? A.n : B.n;
        if (step == 2) {
            nr = thin(rows, nr, pr, parity);
            nc = twice(cols, nc, pc);
        }
        auto go = [&](auto&& cells) {
            if (step == 2) full_path<2>(cells, rows, nr, pr, cols, nc, pc, open, turn, w.pass, out);
            else full_path<1>(cells, rows, nr, pr, cols, nc, pc, open, turn, w.pass, out);
        };
        const int S = std::max(step, (nc + 31) / 32);
        const AChain &R = turn ? B : A, &C = turn ? A : B;
        const Points &r = turn ? pb : pa, &c = turn ? pa : pb;
        // Anchors are coded in groups of 8; fixed group counts 1 and 2 get unrolled kernels, 0 is the general one.
        if (T <= 8) go(AllCells<1>(R, C, r, c, T, rows, nr, cols, nc, S, sh, w.cells));
        else if (T <= 16) go(AllCells<2>(R, C, r, c, T, rows, nr, cols, nc, S, sh, w.cells));
        else go(AllCells<0>(R, C, r, c, T, rows, nr, cols, nc, S, sh, w.cells));
        return true;
    };
    const int L = int(t.m.size()), E = knobs.held_end;
    const Two* m = t.m.data();
    int done = 0, a0 = 0, b0 = 0;
    out.clear();
    // Fills the gap from the last held run up to (a1,b1): realigns it, or copies pairs done..to of t.m if the gap is
    // too small.
    auto between = [&](int to, int a1, int b1) {
        if (!piece(a0, a1, b0, b1, 2 * E + knobs.held_least, knobs.held_small, w.part)) {
            out.insert(out.end(), m + done, m + to);
            return;
        }
        out.insert(out.end(), w.part.begin(), w.part.end());
        // At step 2 a cell stands for two pairs, and the second one may lie just past the end of the region.
        while (!out.empty() && (out.back().first >= a1 || out.back().second >= b1)) out.pop_back();
    };
    if (run && t.sampled)
        // Walk over the gapless runs [p,q) of t.m. A run is held if it is long enough, contains at least one sampled
        // pair, and every pair sampled in it survived as an anchor.
        for (int p = 0, q, x = 0, k = 0; p < L; p = q) {
            q = p + 1;
            while (q < L && m[q].first - m[p].first == q - p && m[q].second - m[p].second == q - p) ++q;
            int seen = 0, kept = 0;
            for (; x < t.sampled && t.at[x] < q; ++x) ++seen;
            for (; k < t.kept && t.keep[k] < q; ++k) ++kept;
            if (q - p < run || !kept || kept < seen) continue;
            // E pairs at each end of a held run are released to the neighbouring realigned pieces.
            between(p + E, m[p + E].first, m[p + E].second);
            out.insert(out.end(), m + p + E, m + q - E);
            done = q - E;
            a0 = m[done - 1].first + 1;
            b0 = m[done - 1].second + 1;
        }
    if (done) between(L, A.n, B.n);
    else piece(0, A.n, 0, B.n, 1, 0, out);
}

// Realigns within a band of 32 columns that follows t.m, extended by 'beyond' rows at both ends.
void band(Job& j, const State& t, int T, int beyond, Pairs& out) {
    T = enough_for(t, T);
    Scratch& s = j.s;
    Work& w = j.w;
    const AChain &A = j.A, &B = j.B;
    Points pa, pb;
    anchors(j, t, T, pa, pb);
    const int i0 = std::max(0, t.m[0].first - beyond), i1 = std::min(A.n - 1, t.m.back().first + beyond),
              R = i1 - i0 + 1;
    // windows_of stores whole vectors, so it may write up to 15 entries past the last row.
    int* j0 = w.j0.need(size_t(A.n) + 17);
    windows_of<32>(t.m, i0, i1, B.n, j0);
    band_cells(A, B, pa, pb, T, i0, R, j0, more_shift(R), w.cells, w.pass.H.need(size_t(R + 2) * 32));
    s.count[10] += R * (55 + T * 9 / 5) + 3000;
    band_path<32>(i0, R, j0, w.pass, out);
}

// A climb is an iterative improvement: 'fulls' unbanded passes, then up to 'bands' banded ones, each replacing t.m.
// Stops early when anchors run out, the result is tiny or the list settles.
void climb(Job& j, State& t, int fulls, float reach, int bands, int T, int turn, int sample, int held = 0) {
    for (int k = 0; k < fulls + bands && ready(j, t); ++k) {
        // turn 0 marks the first climb of a start, which has its own step, anchor count and band extension. In other
        // climbs a list with Z under coarse_under is aligned at step 2.
        if (k < fulls)
            full(j, t, reach, j.w.next,
                 !turn                      ? knobs.full_step
                 : t.z < knobs.coarse_under ? 2
                                            : knobs.grow_step,
                 (turn + k) & 1, turn ? knobs.anchors_grow : knobs.anchors_full, held);
        else band(j, t, T, turn ? knobs.beyond : knobs.beyond_start, j.w.next);
        if (j.w.next.size() < 4) break;
        // Settled: a band pass reproduced at least the share knobs.same of its pairs.
        const bool still = k >= fulls && (t.same = shared(j.w.next, t.m)) >= knobs.same;
        t.m.swap(j.w.next);
        // Anchor sampling for the new list is postponed until someone needs it.
        t.due = turn + k;
        t.due_sample = sample;
        if (still) {
            t.still = true;
            break;
        }
    }
}

// Z-score of t.m with the fast kernel; the full result is kept in t.quick.
inline float z_quick(Job& j, State& t) {
    Scratch& s = j.s;
    s.count[10] += long(t.m.size() * t.m.size()) * 9 / 20 + 2800;
    t.quick = kern::z_of(*j.A.c, *j.B.c, j.A.tree, j.B.tree, t.m.data(), int(t.m.size()), j.w.kern, kern::QUICK);
    return t.quick.z;
}

// Final effort on a chosen candidate: growth passes, settling passes, then the last band passes. Returns false if it
// stopped early with t.quick valid for t.m.
bool finish(Job& j, State& t, const Plan& p, int turn) {
    Work& w = j.w;
    const Knobs& k = knobs;
    // Unbanded passes with the nearness bar reach2 (by default lower than reach1, so more residues take part), repeated
    // while the list grows by at least the factor grow_by.
    for (int g = 0; g < p.grow; ++g) {
        const size_t before = t.m.size();
        climb(j, t, 1, k.reach2, 0, k.anchors, 7 + g, k.sample, p.held);
        if (t.m.size() < before * k.grow_by) break;
    }
    t.same = 0;
    if (!t.still || p.grow) climb(j, t, 0, 0, p.settle, k.anchors, std::max(1, turn), k.sample);
    // If the settling pass reproduced at least the share 'settled' of its pairs, the last passes are skipped. A value
    // above 1 turns this off.
    if (t.same >= k.settled) {
        z_quick(j, t);
        return false;
    }

    // With stop2 set, a list whose stored Z (t.z) is under 'sure' and whose fresh quick Z is under stop2 skips the last
    // passes.
    if (p.stop2 > -9 && t.z < k.sure && z_quick(j, t) < p.stop2) return false;
    // Last band passes with the largest sample and anchors_last anchors.
    for (int g = 0; g < p.last; ++g) {
        value(j, t, 20 + g, 64);
        if (t.kept < 4) break;
        band(j, t, k.anchors_last, k.beyond_last, w.next);
        if (w.next.size() < 4) break;
        const bool still = shared(w.next, t.m) >= k.same;
        t.m.swap(w.next);
        if (still) break;
    }
    return true;
}

// Scores t.m and copies it to out if out is empty or has a lower Z. With fine false, t.quick is reused.
void score(Job& j, State& t, q::Aligned& out, bool fine = true) {
    Scratch& s = j.s;
    if (fine) s.count[10] += long(t.m.size() * t.m.size()) * 7 / 10 + 2800;
    if (t.m.empty()) return;
    const kern::Z z = !fine ? t.quick
                                           : kern::z_of(*j.A.c, *j.B.c, j.A.tree, j.B.tree, t.m.data(), int(t.m.size()),
                                                        j.w.kern, kern::FINE);
    if (out.m.empty() || z.z > out.z) {
        out.m = t.m;
        out.S = z.S;
        out.z = z.z;
        out.S_units = z.S_units;
        out.unit_a = std::max(0, z.unit_a);
        out.unit_b = std::max(0, z.unit_b);
    }
}
}  // namespace

void align(const AChain& A, const AChain& B, const Plan& p, const Pairs* hints, int n_hints, Scratch& s,
           q::Aligned& out, const Pairs* known) {
    out.clear();
    if (A.n < 4 || B.n < 4) return;
    Work& w = *s.w;
    Job j{A, B, s, w};
    const Knobs& k = knobs;
    int n = 0;
    float top = -9;
    // Adds a start as candidate n and gives it a first climb. Refuses short lists, a 65th candidate and twins (lists
    // sharing over knobs.twin of their pairs with a candidate or with 'known').
    auto take = [&](const Pairs& m, bool all) {
        if (m.size() < 4 || n >= 64) return false;
        for (int d = 0; d < n; ++d)
            if (shared(m, w.st[d].m) > k.twin) return false;
        if (known && shared(m, *known) > k.twin) return false;
        if (int(w.st.size()) <= n) w.st.emplace_back();
        State& t = w.st[n];
        t.m = m;
        t.due = -1;
        // Frame skeletons are trusted as they are: anchors are spread over the list without the sample check.
        if (all) {
            t.sampled = 0;
            t.kept = std::min(int(m.size()), 64);
            for (int x = 0; x < t.kept; ++x) t.keep[x] = x * int(m.size()) / t.kept;
        } else value(j, t, 30, p.sample);
        t.still = false;
        climb(j, t, all ? p.full : p.hint_full, k.reach1, p.band, p.anchors, 0, p.sample);
        t.z = z_quick(j, t);
        top = std::max(top, t.z);
        ++n;
        return true;
    };

    // Hints first, then frame matches; both stop once a candidate reaches p.enough.
    for (int h = 0; h < n_hints && h < p.hints && top < p.enough; ++h) take(hints[h], false);
    if (p.frames > 0 && top < p.enough) {
        const long t0 = s.count[9];
        // Two spare starts are requested because take() may refuse some as twins.
        const int got = frame_starts(A, B, p.frames + 2, p.best ? p.best : k.best, p.per_a ? p.per_a : k.per_a,
                                     w.frames, s.count[9]);
        s.count[10] += (s.count[9] - t0) * 150 + A.from[2] * B.from[2] + 27000;
        for (int h = 0, used = 0; h < got && used < p.frames && top < p.enough; ++h) {
            skeleton(A, B, w.frames.start[w.frames.order[h]], w.start);
            used += take(w.start, true);
        }
    }
    if (!n) return;
    for (int d = 0; d < n; ++d) { w.order[d] = d; }
    std::stable_sort(w.order, w.order + n, [&](int x, int y) { return w.st[x].z > w.st[y].z; });
    // A hopeless pair: report the best candidate without further work.
    if (w.st[w.order[0]].z < p.stop1) {
        score(j, w.st[w.order[0]], out, false);
        return;
    }

    // Finish the best p.keep candidates, skipping those that converged to a better-ranked one.
    for (int d = 0, kept = 0; d < n && kept < p.keep; ++d) {
        State& t = w.st[w.order[d]];
        bool twin = false;
        for (int u = 0; u < d; ++u) twin = twin || shared(t.m, w.st[w.order[u]].m) > k.twin;
        if (twin) continue;
        ++kept;
        score(j, t, out, finish(j, t, p, p.full + p.band));
    }
}

// One exact improvement step: rescoring cells close to m against the whole list, followed by a banded path. Keeps m
// unless the trimmed S rises above S.
void step(const q::Chain& A, const q::Chain& B, float z, float S, Pairs& m, const char* ia, const char* ib,
          std::vector<float>& net) {
    const Knobs& k = knobs;
    if (z < k.step_from || m.size() < 8) return;
    // Callers have no Scratch, so each thread keeps its own buffers.
    static thread_local Work w;
    const int L = int(m.size()), d = k.step_near, i0 = std::max(0, m[0].first - 8),
              i1 = std::min(A.n - 1, m.back().first + 8), R = i1 - i0 + 1;
    int* j0 = w.j0.need(size_t(A.n) + 17);
    windows_of<32>(m, i0, i1, B.n, j0);
    uint32_t* wanted = w.wanted.need(size_t(R) + 16);
    // Mark per row the cells within step_near columns of the diagonals of the two nearest pairs, at most 8 rows away.
    for (int r = 0, x = 0; r < R; ++r) {
        const int i = i0 + r;
        while (x + 1 < L && m[x + 1].first <= i) ++x;
        uint32_t want = 0;
        for (const auto& e : {m[x], m[std::min(L - 1, x + 1)]})
            if (std::abs(i - e.first) <= 8) {
                const int c = i + e.second - e.first - j0[r], lo = std::max(0, c - d),
                          hi = std::min({31, c + d, B.n - 1 - j0[r]});
                if (lo <= hi) want |= (~0u >> (31 - hi)) & (~0u << lo);
            }
        const char in = ia[A.t_deepest[i]];
        // ia and ib hold one flag byte per unit, looked up by a residue's deepest unit. A cell stays only if the two
        // bytes share a set bit or the cell is already in m.
        for (uint32_t y = want; y; y &= y - 1) {
            const int l = __builtin_ctz(y), c = j0[r] + l;
            if (!(in & ib[B.t_deepest[c]]) && !(m[x].first == i && m[x].second == c)) want &= ~(1u << l);
        }
        wanted[r] = want;
    }

    // Scale chosen so that R rows at the cap step_top stay within 16 bits.
    const float scale = std::min(16.0f, 24000.0f / (float(R) * k.step_top));
    int16_t* H = w.pass.H.need(size_t(R + 2) * 32);
    kern::step_weights(A, B, m.data(), L, i0, R, j0, wanted, scale, -2000, H, w.kern);
    const int16_t top = int16_t(k.step_top * scale), most = int16_t(top / 4);
    // Soft cap: the part of a cell score above top counts one sixteenth, at most top / 4, so that the path prefers many
    // moderate gains to a few large ones. Negative scores count in full.
    for (int x = 0; x < R * 32; ++x) {
        const int16_t over = int16_t((H[x] - top) >> 4);
        H[x] = H[x] > top ? int16_t(top + std::min(over, most)) : H[x];
    }
    band_path<32, 1>(i0, R, j0, w.pass, w.next);
    if (w.next.size() < 4 || w.next == m || kern::trim(A, B, w.next, w.kern) <= S) return;
    m.swap(w.next);
    // Hand out the float scratch vector that kern::trim left behind.
    net = w.kern.f;
}

// Runs only the finishing stage of align() on the given list.
void refine(const AChain& A, const AChain& B, const Pairs& m, const Plan& p, Scratch& s, q::Aligned& out, float z) {
    out.clear();
    Work& w = *s.w;
    Job j{A, B, s, w};
    w.cur.z = z;
    w.cur.m = m;
    w.cur.still = false;
    value(j, w.cur, 30, knobs.sample);
    score(j, w.cur, out, finish(j, w.cur, p, 0));
}
}  // namespace qa

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The per-pair steps that the schedule calls: filter traceback, scoring, refinement, glance, search for other places,
// full search. Each step returns an estimate of the work it spent, in the schedule's budget units. Every thread uses
// only its own Mine scratch (index 'me'), so steps for different pairs may run in parallel.

#include <stdint.h>
#include <stddef.h>
#include <utility>
#include <vector>
#include "steps.hpp"
#include "options.hpp"
#include <algorithm>

namespace q {
namespace {
// Row limit meaning that the traceback covers the whole matrix.
constexpr int ALL = 1 << 30;
}  // namespace

QuickSteps::QuickSteps(const std::vector<Chain>& c, const std::vector<qf::FChain>& f, const std::vector<qa::AChain>& a,
                       const std::vector<uint16_t>& end, unsigned threads)
    : c_(c), f_(f), a_(a), end_(end), mine_(threads), places_(c, f, a, threads) {
    beyond_ = int(options::number("q_call_beyond", -1));
    keep_S_ = float(options::number("q_call_keep_S", 0));
    scored_ = int(options::number("q_call_paths_scored", 99));
    per_count_ = float(options::number("q_call_per_count", 0));
    paths_ = std::max(1, int(options::number("q_call_paths", 1)));
}

// Optionally trims the list, then fills in Z, S and the best unit pair with the quick kernel grade.
float QuickSteps::score(unsigned me, int i, int j, bool trim, Aligned& a) {
    const float L0 = trim ? float(a.m.size()) : 0.0f;
    if (trim) kern::trim(c_[i], c_[j], a.m, mine_[me].kern);
    const kern::Z z = kern::z_of(c_[i], c_[j], kern::tree_of_chain(c_[i]), kern::tree_of_chain(c_[j]), a.m.data(),
                                 int(a.m.size()), mine_[me].kern, kern::QUICK);
    a.z = z.z;
    a.S = z.S;
    a.S_units = z.S_units;
    // When z_of names no unit pair, record unit 0 on both sides.
    a.unit_a = z.unit_a < 0 ? 0 : z.unit_a;
    a.unit_b = z.unit_b < 0 ? 0 : z.unit_b;
    const float L = float(a.m.size());
    // Work estimate: quadratic in the list length, once for the trim and once for the scoring.
    return 1 + 4e-4f * L0 * L0 + 3e-4f * L * L;
}

// Row limit for the pair's first traceback, passed as upto and counted in residues of chain j: the position where the
// filter's best local score ended, plus 1 and q_call_beyond. Gives ALL when chain i goes first.
// Reference: SSW library, Zhao et al., PLoS ONE 2013.
int QuickSteps::behind(int i, int j) const {
    const size_t n = c_.size();
    return goes_first(c_[i], c_[j])
               ? ALL
               // Upper triangle index, needs i < j.
               : end_[size_t(i) * (2 * n - i - 1) / 2 + size_t(j - i - 1)] + 1 + beyond_;
}

// Fills x.hint[0 .. x.hints) with filter traceback paths for the pair, in goes_first order, and returns the work spent.
// With 'one' only the best path is made; a later call for the same pair without 'one' adds the others through
// trace_more.
float QuickSteps::trace(Mine& x, int i, int j, bool one, int upto) {
    // Callers set hint_i to -1 unless they continue from first() on the same pair, so the work charged does not depend
    // on what the thread did earlier.
    const bool again = x.hint_i == i && x.hint_j == j, sw = !goes_first(c_[i], c_[j]);
    // The cached paths for this pair already cover the request.
    if (again && (x.all || one)) return 0;
    const int had = again ? x.hints : 0;
    x.hints = again ? qf::trace_more(f_[sw ? j : i], f_[sw ? i : j], paths_, x.trace, x.paths)
                    : qf::trace(f_[sw ? j : i], f_[sw ? i : j], one ? 1 : paths_, x.trace, x.paths, upto);
    x.hint_i = i;
    x.hint_j = j;
    x.all = !one;
    // One slot more than needed, so hint[0] exists even with no paths.
    if (int(x.hint.size()) < x.hints + 1) x.hint.resize(size_t(x.hints + 1));
    // Takes over only the new paths; the earlier ones were swapped out of x.paths before.
    for (int h = had; h < x.hints; ++h) x.hint[size_t(h)].swap(x.paths[size_t(h)].m);
    // Work estimate: a small constant for added paths, otherwise proportional to the matrix cells covered.
    return again ? 2 : 3 + 1.7e-4f * float(c_[i].n) * float(std::min(upto, c_[j].n));
}

// Replaces io by x.other if that is not empty and io is empty or has lower merit (Z plus q_call_keep_S times a scaled
// S). 'swapped' says x.other is in (j, i) order and must be turned round first.
void QuickSteps::keep(Mine& x, int i, int j, bool swapped, Aligned& io) {
    if (x.other.m.empty() || !(io.m.empty() || merit(x.other.z, x.other.S, c_[i], c_[j], keep_S_) >
                                                   merit(io.z, io.S, c_[i], c_[j], keep_S_)))
        return;
    if (swapped) {
        for (auto& e : x.other.m) std::swap(e.first, e.second);
        std::swap(x.other.unit_a, x.other.unit_b);
    }
    std::swap(io, x.other);
}

// Cheapest alignment: trims and scores up to q_call_paths_scored traceback paths and keeps the one with the highest Z.
float QuickSteps::first(unsigned me, int i, int j, Aligned& out) {
    Mine& x = mine_[me];
    const bool sw = !goes_first(c_[i], c_[j]);
    x.hint_i = -1;  // drop the cached paths
    float work = trace(x, i, j, scored_ == 1, behind(i, j));
    const int n = x.hints < scored_ ? x.hints : scored_;
    for (int k = 0; k < n; ++k) {
        Aligned& a = x.other;
        a.clear();
        // Copies the path back into (i, j) order; the hint stays intact for a later refine.
        for (const auto& e : x.hint[size_t(k)]) a.m.emplace_back(sw ? e.second : e.first, sw ? e.first : e.second);
        work += score(me, i, j, true, a);
        if (!a.m.empty() && (out.m.empty() || a.z > out.z)) std::swap(out, a);
    }
    return work;
}

// Improves io with the SIMD aligner, starting from io itself (WAYS, THIN) or from the traceback paths (FIRST, OWN).
float QuickSteps::refine(unsigned me, int i, int j, From from, Aligned& io) {
    Mine& x = mine_[me];
    const bool sw = !goes_first(c_[i], c_[j]);
    const qa::AChain &A = a_[sw ? j : i], &B = a_[sw ? i : j];
    // The growth of aligner counter 10 during the call, times q_call_per_count, is charged as work.
    const long before = x.align.count[10];
    float work = 1;
    if (from == WAYS || from == THIN) {
        if (x.hint.empty()) x.hint.resize(1);
        Pairs& m = x.hint[0];
        x.hint_i = -1;  // hint[0] is overwritten, so the cache is void
        m = io.m;
        if (sw)
            for (auto& e : m) std::swap(e.first, e.second);
        qa::Plan p = qa::knobs.plan[2];
        if (from == THIN) p.grow = 0;  // THIN: no growth rounds
        qa::refine(A, B, m, p, x.align, x.other, io.z);
    } else {
        // FIRST may reuse the paths left by first() on this thread; OWN traces afresh.
        if (from == OWN) x.hint_i = -1;
        work += trace(x, i, j);
        qa::align(A, B, qa::knobs.plan[1], x.hint.data(), x.hints, x.align, x.other);
    }
    keep(x, i, j, sw, io);
    return work + per_count_ * float(x.align.count[10] - before);
}

// Glance: a short run of the aligner under plan 4. 'had' tells how io is used: not at all, as the only hint, or as an
// already known alignment.
float QuickSteps::glance(unsigned me, int i, int j, Had had, Aligned& io) {
    Mine& x = mine_[me];
    const bool sw = !goes_first(c_[i], c_[j]);
    const qa::Plan& p = qa::knobs.plan[4];
    x.hint_i = -1;
    const long before = x.align.count[10];
    float work = 1;
    if (had != NONE) {
        if (x.hint.empty()) x.hint.resize(1);
        x.hint[0] = io.m;
        x.hints = 1;
        if (sw)
            for (auto& e : x.hint[0]) std::swap(e.first, e.second);
        // Else branch: a plan that takes one hint needs only the best path, so the traceback may be limited.
    } else work += trace(x, i, j, p.hints <= 1, p.hints <= 1 ? behind(i, j) : ALL);
    // After a climb the list goes in as 'known' instead of as a hint.
    qa::align(a_[sw ? j : i], a_[sw ? i : j], p, x.hint.data(), had == CLIMBED ? 0 : x.hints, x.align, x.other,
              had == CLIMBED ? x.hint.data() : nullptr);
    keep(x, i, j, sw, io);
    return work + per_count_ * float(x.align.count[10] - before);
}

// Returns the cost of the survey of places, running it first unless 'ask' is set.
float QuickSteps::survey(bool ask) {
    if (!ask) {
        places_.survey();
    }
    return places_.cost();
}
float QuickSteps::places(unsigned me, int i, int j, Aligned& io) {
    return places_.look_for(me, i, j, io);
}

// Full search: all traceback paths as hints under plan 3.
float QuickSteps::search(unsigned me, int i, int j, Aligned& io) {
    Mine& x = mine_[me];
    const bool sw = !goes_first(c_[i], c_[j]);
    x.hint_i = -1;
    const long before = x.align.count[10];
    const float work = 1 + trace(x, i, j);
    qa::align(a_[sw ? j : i], a_[sw ? i : j], qa::knobs.plan[3], x.hint.data(), x.hints, x.align, x.other);
    keep(x, i, j, sw, io);
    return work + per_count_ * float(x.align.count[10] - before);
}
}  // namespace q

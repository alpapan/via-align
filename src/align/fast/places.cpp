// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Searches for an alternative placement of an alignment: each chain is cut into the leaf units of its domain tree, all
// leaf pieces are scored against each other with the filter, and the most promising leaf pair that the held alignment
// does not already cover is aligned on its own and then refined on the whole chains.

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <mutex>
#include <utility>
#include <vector>
#include "places.hpp"
#include "options.hpp"

namespace q {
// A residue within BESIDE positions of a held aligned residue counts as near it. The near_a and near_b masks are
// shifted by BESIDE and padded by BESIDE at both ends.
constexpr int BESIDE = 2;

// NONE means no leaf pair qualifies.
constexpr float NONE = -99;

PlaceKnobs PlaceKnobs::from_options() {
    PlaceKnobs k;
    const auto f = [](const char* name, float& v) { v = float(options::number(name, v)); };
    f("q_places_like", k.like);
    f("q_places_unlike", k.unlike);
    f("q_places_margin", k.margin);
    f("q_places_slack", k.slack);
    f("q_places_stop", k.stop);
    f("q_places_ratio", k.ratio);
    f("q_places_same", k.same);
    f("q_places_power", k.power);
    k.per_cell = options::number("q_call_per_cell", 0);  // cost knobs, used only for work estimates
    k.per_residue = options::number("q_places_per_residue", 0);
    k.per_count = options::number("q_call_per_count", 0);
    return k;
}
Places::Places(const std::vector<Chain>& c, const std::vector<qf::FChain>& f, const std::vector<qa::AChain>& a,
               unsigned threads)
    : K(PlaceKnobs::from_options()), c_(c), f_(f), a_(a), threads_(threads) {}

// Estimated work of survey(): a term in the summed products of chain lengths over all chain pairs and a term in the
// total residue count.
float Places::cost() const {
    double cells = 0, sum = 0;
    for (const Chain& c : c_) {
        cells += sum * c.n;
        sum += c.n;
    }
    return float(K.per_cell * cells * 1e-3 + K.per_residue * sum);
}

void Places::survey() {
    leaves_.reset(new Leaves[c_.size()]);
    mine_ = std::vector<Mine>(threads_);
    // One leaf piece: n residues, chain i, leaf number u within that chain.
    struct At {
        int n, i, u;
    };
    std::vector<At> all;
    for (int i = 0; i < int(c_.size()); ++i) {
        const Chain& c = c_[size_t(i)];
        Leaves& L = leaves_[size_t(i)];
        int n = 0;
        if (!c.n) continue;
        // Nodes that are some node's parent get -1; the remaining nodes are leaves and are numbered from 0.
        L.of.assign(size_t(c.tnodes), 0);
        for (int u = 1; u < c.tnodes; ++u) L.of[size_t(c.t_parent[size_t(u)])] = -1;
        for (int16_t& x : L.of)
            if (x == 0) x = int16_t(n++);
        L.leaf.resize(size_t(n));
        // Each residue whose deepest unit is a leaf joins that leaf; back lists the whole-chain residue indices.
        for (int r = 0; r < c.n; ++r) {
            const int u = L.of[size_t(c.t_deepest[size_t(r)])];
            if (u >= 0) L.leaf[size_t(u)].back.push_back(r);
        }
        for (int u = 0; u < n; ++u) all.push_back({int(L.leaf[size_t(u)].back.size()), i, u});
    }

    // Pieces of all chains form one list, longest first; Leaf::at is the position in that list.
    std::stable_sort(all.begin(), all.end(), [](const At& x, const At& y) { return x.n > y.n; });
    const size_t N = all.size();
    cut_.resize(N);
    std::vector<float> f(N);
    for (size_t k = 0; k < N; ++k) {
        Leaf& x = leaves_[size_t(all[k].i)].leaf[size_t(all[k].u)];
        x.at = int(k);
        qf::slice(f_[size_t(all[k].i)], x.back.data(), all[k].n, cut_[k]);
        f[k] = std::pow(float(std::max(1, all[k].n)), -K.power);  // size correction n^-power for the raw score
    }
    if (N < 2) return;
    // Upper triangle over the pieces, row by row; best_pair uses the same indexing.
    score_.resize(N * (N - 1) / 2);
    qf::look(cut_, threads_, score_.data());
    for (size_t x = 0, k = 0; x < N; ++x)
        for (size_t y = x + 1; y < N; ++y, ++k) score_[k] *= f[x] * f[y];
    qf::after_look(cut_);
}

// Builds, once per chain and safely across threads, the coordinates and aligner data of each leaf piece. Each piece
// gets a domain tree of a single unit, so its Z is over the whole piece.
const Places::Leaves& Places::leaves(int i) {
    Leaves& L = leaves_[size_t(i)];
    std::call_once(L.made, [&] {
        const Chain& c = c_[size_t(i)];
        for (Leaf& x : L.leaf) {
            Chain& o = x.c;
            o.n = int(x.back.size());
            o.key = c.key;
            for (int r : x.back) {
                o.x.push_back(c.x[size_t(r)]);
                o.y.push_back(c.y[size_t(r)]);
                o.z.push_back(c.z[size_t(r)]);
            }
            o.tnodes = 1;
            o.t_orig = {0};
            o.t_deepest.assign(size_t(o.n), 0);
            o.t_parent = {-1};
            o.t_size = {o.n};
            o.t_lca = {0};
            o.t_possible = {1};
            qa::prepare(o, x.a, false);  // no frames; look_for aligns from a hint only
        }
    });
    return L;
}

// Evidence for alignment a: its Z plus, if cells is set, K.like times the summed filter cell scores over the mean score
// of its units. Only pairs inside both units count; pairs is their number. With mark it fills the near masks from them;
// without, near counts those that fall on both marked masks.
float Places::witness(int i, int j, const Aligned& a, bool cells, bool mark, int& pairs, int& near, Mine& x) const {
    const Chain &A = c_[size_t(i)], &B = c_[size_t(j)];
    int ua = 0, ub = 0;
    float sum = 0;
    pairs = near = 0;
    // Finds the tree nodes of the alignment's units; the last node is taken if none matches.
    while (ua + 1 < A.tnodes && A.t_orig[size_t(ua)] != a.unit_a) ++ua;
    while (ub + 1 < B.tnodes && B.t_orig[size_t(ub)] != a.unit_b) ++ub;
    const int16_t *la = A.t_lca.data() + size_t(ua) * size_t(A.tnodes),
                  *lb = B.t_lca.data() + size_t(ub) * size_t(B.tnodes);
    if (mark) {
        x.near_a.assign(size_t(A.n) + 2 * BESIDE, 0);
        x.near_b.assign(size_t(B.n) + 2 * BESIDE, 0);
    }
    for (const auto& e : a.m) {
        // A residue lies in unit ua when the common ancestor of ua and its deepest unit is ua itself.
        if (la[A.t_deepest[size_t(e.first)]] != ua || lb[B.t_deepest[size_t(e.second)]] != ub) continue;
        ++pairs;
        if (cells) {
            const float v = qf::cell_score(f_[size_t(i)], e.first, f_[size_t(j)], e.second);
            sum += v < 0 ? K.unlike * v : v;  // negative cells are weighted by K.unlike
        }
        if (mark)
            for (int d = 0; d <= 2 * BESIDE; ++d) x.near_a[size_t(e.first + d)] = x.near_b[size_t(e.second + d)] = 1;
        else near += x.near_a[size_t(e.first + BESIDE)] & x.near_b[size_t(e.second + BESIDE)];
    }
    return a.z + K.like * sum / kern::mean_score(std::sqrt(float(A.t_size[size_t(ua)]) * float(B.t_size[size_t(ub)])));
}

// Picks the eligible leaf pair with the highest size-corrected score (x.u, x.v; -1 if none) and returns the highest
// figure among the eligible leaf pairs. Needs the near masks marked from held; pairs is the count of held pairs inside
// its units.
float Places::best_pair(int i, int j, const Aligned& held, int pairs, Mine& x) const {
    const Leaves &A = leaves_[size_t(i)], &B = leaves_[size_t(j)];
    const int na = int(A.leaf.size()), nb = int(B.leaf.size());
    const size_t N = cut_.size();
    x.held.assign(size_t(na) * size_t(nb), 0);
    x.u = x.v = -1;
    float top = NONE, best = NONE;
    // Counts, per leaf pair, the held pairs that lie in it and on the marked masks.
    for (const auto& e : held.m) {
        const int u = A.of[size_t(c_[size_t(i)].t_deepest[size_t(e.first)])],
                  v = B.of[size_t(c_[size_t(j)].t_deepest[size_t(e.second)])];
        if (u >= 0 && v >= 0)
            x.held[size_t(u * nb + v)] += x.near_a[size_t(e.first + BESIDE)] & x.near_b[size_t(e.second + BESIDE)];
    }
    for (int u = 0; u < na; ++u)
        for (int v = 0; v < nb; ++v) {
            const Leaf &a = A.leaf[size_t(u)], &b = B.leaf[size_t(v)];
            const int p = int(a.back.size()), r = int(b.back.size());
            const size_t lo = size_t(std::min(a.at, b.at)), hi = size_t(std::max(a.at, b.at)),
                         k = lo * (2 * N - lo - 1) / 2 + (hi - lo - 1);
            const float figure = score_[k];  // corrected score
            // A leaf pair is covered when its held pairs exceed the share K.same of the smallest of the held pair count
            // and the two leaf sizes. It is skipped.
            if (x.held[size_t(u * nb + v)] > K.same * float(std::min({pairs, p, r}))) {
                continue;
            }
            if (p > K.ratio * r || r > K.ratio * p) continue;  // sizes too different
            top = std::max(top, figure);
            if (score_[k] > best) {
                best = score_[k];
                x.u = u;
                x.v = v;
            }
        }
    return top;
}

// Uses the scratch of thread 0, so concurrent calls are not safe.
float Places::elsewhere(int i, int j, const Aligned& held) {
    if (score_.empty() || leaves_[size_t(i)].leaf.size() * leaves_[size_t(j)].leaf.size() < 2) return NONE;
    int pairs, near;
    witness(i, j, held, false, true, pairs, near, mine_[0]);
    return best_pair(i, j, held, pairs, mine_[0]);
}
float Places::look_for(unsigned me, int i, int j, Aligned& io) {
    Mine& x = mine_[me];
    const Leaves &A = leaves(i), &B = leaves(j);
    const Chain &ci = c_[size_t(i)], &cj = c_[size_t(j)];
    const long before = x.align.count[10];  // aligner counter, charged at K.per_count
    int held, pairs, near;
    // The held alignment's evidence plus K.margin is the bar a candidate must beat; an empty one sets no bar.
    const float own = witness(i, j, io, true, true, held, near, x), bar = io.m.empty() ? NONE : own + K.margin,
                z = io.m.empty() ? -2.0f : io.z;
    best_pair(i, j, io, held, x);
    io.clear();  // stays empty unless a candidate passes
    if (x.u < 0) return 2;
    const Leaf &a = A.leaf[size_t(x.u)], &b = B.leaf[size_t(x.v)];
    // The filter and aligner calls get the chain that goes_first selects as first argument: turn swaps the pieces, sw
    // the whole chains.
    const bool turn = !goes_first(a.c, b.c), sw = !goes_first(ci, cj);
    // Running work estimate that is returned to the caller: a fixed part plus a term per cell of the filter trace of
    // the two pieces.
    float work = 5 + 1.7e-4f * float(a.c.n) * float(b.c.n);
    const auto done = [&] { return work + float(K.per_count) * float(x.align.count[10] - before); };

    // A candidate passes if its evidence exceeds over, its unit score is positive and it shares at most the
    // fraction K.same of pairs with the held alignment.
    const auto passes = [&](const Aligned& t, float over, float& v) {
        v = witness(i, j, t, true, false, pairs, near, x);
        return v > over && t.S_units > 0 && near <= K.same * float(std::min(pairs, held));
    };

    // The best filter path between the two pieces serves as the only hint for the aligner.
    if (!qf::trace(cut_[size_t(turn ? b.at : a.at)], cut_[size_t(turn ? a.at : b.at)], 1, x.trace, x.paths))
        return work;
    qa::Plan p = qa::knobs.plan[5];
    p.frames = 0;
    p.stop1 = z - K.stop;  // Z threshold: K.stop below the held Z
    Aligned& t = x.x;
    qa::align(turn ? b.a : a.a, turn ? a.a : b.a, p, &x.paths[0].m, 1, x.align, t);
    if (t.m.empty() || t.z < p.stop1) return done();
    // Maps piece indices back to whole-chain residues in (i, j) order and rescores on the whole chains.
    for (auto& e : t.m)
        e = turn ? std::make_pair(a.back[size_t(e.second)], b.back[size_t(e.first)])
                 : std::make_pair(a.back[size_t(e.first)], b.back[size_t(e.second)]);
    const kern::Z s = kern::z_of(ci, cj, kern::tree_of_chain(ci), kern::tree_of_chain(cj), t.m.data(), int(t.m.size()),
                                 x.kern, kern::QUICK);
    t.z = s.z;
    t.S = s.S;
    t.S_units = s.S_units;
    t.unit_a = std::max(0, s.unit_a);
    t.unit_b = std::max(0, s.unit_b);
    work += 1 + 3e-4f * float(t.m.size() * t.m.size());  // rescoring cost, quadratic in the pair count
    float v, w;
    if (!passes(t, bar, v)) return done();
    std::swap(io, t);
    // Refines the accepted candidate on the whole chains; the result replaces it only if its evidence drops by less
    // than K.slack.
    Pairs& m = x.paths[0].m;
    m = io.m;
    if (sw)
        for (auto& e : m) std::swap(e.first, e.second);
    qa::refine(a_[size_t(sw ? j : i)], a_[size_t(sw ? i : j)], m, qa::knobs.plan[2], x.align, t, io.z);
    if (sw) {
        for (auto& e : t.m) std::swap(e.first, e.second);
        std::swap(t.unit_a, t.unit_b);
    }
    if (!t.m.empty() && passes(t, v - K.slack, w)) std::swap(io, t);
    return done();
}
}  // namespace q

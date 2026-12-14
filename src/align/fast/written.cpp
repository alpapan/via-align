// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Post-processing of the aligned pair list that is reported: cut the alignment to the unit pair that gave the
// best Z, add further units and strongly linked pairs, trim, refine and fill small gaps. Gains are estimated against a
// sample of aligned pairs (anchors) with the SIMD term of kterm.hpp.

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include "written.hpp"
#include "kterm.hpp"
#include "align_step.hpp"
#include "options.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace q {
using namespace kern;

// Fills the knobs from the q_written_* options. Absent thresholds get values that make their condition neutral.
WrittenKnobs WrittenKnobs::from_options() {
    WrittenKnobs k;
    k.rest_z = float(options::number("q_written_rest", k.rest_z));
    k.like = float(options::number("q_written_like", k.like));
    k.open = float(options::number("q_written_open", k.open));
    k.open_from = float(options::number("q_written_open_from", -9));
    k.open_gain = float(options::number("q_written_open_gain", 1e9));
    k.open_whole = float(options::number("q_written_open_whole", 9));
    k.couple = float(options::number("q_written_couple", k.couple));
    k.fill_theta = float(options::number("q_written_fill", k.fill_theta));
    k.fill_reach = int(options::number("q_written_reach", k.fill_reach));
    k.rest_size = int(options::number("q_written_rest_size", k.rest_size));
    k.like_least = int(options::number("q_written_like_least", k.like_least));
    k.allow = float(options::number("q_written_allow", 0));
    k.bar = float(options::number("q_written_bar", 0));
    k.fill_open = float(options::number("q_written_fill_open", 0));
    k.run_least = float(options::number("q_written_run_least", -1e9));
    k.run_most = int(options::number("q_written_run_most", k.run_most));
    k.polish = qa::PolishKnobs::from_options();
    k.sweep = qa::SweepKnobs::from_options();
    k.anchors = int(options::number("q_written_anchors", k.anchors));
    return k;
}

namespace {
// A sample of aligned pairs in structure-of-arrays form for the SIMD gain loops. T entries are real and each array is
// padded to n entries, a multiple of W.
struct Anchors {
    const float *xa, *ya, *za, *xb, *yb, *zb, *on;  // a scaled by SA, b by SB; on is 1 for real, 0 for padding
    int n, T;
    float scale;  // aligned pairs that one anchor stands for
};

// Picks at most `most` evenly spaced pairs of `part` and lays them out in `store`, which
// owns the memory. `part` must not be empty.
Anchors lay(const flat::Chain& a, const flat::Chain& b, const Pairs& part, int most, std::vector<float>& store) {
    const int L = int(part.size()), step = (L + most - 1) / most, T = (L + step - 1) / step,
              n = (T + W - 1) / W * W;
    store.resize(size_t(7) * n);
    float* p = store.data();
    int t = 0;
    // The start offset centres the sample within the list.
    for (int k = (L - 1 - (T - 1) * step) / 2; t < T; k += step, ++t) {
        const int i = part[k].first, j = part[k].second;
        p[t] = a.x[i] * SA;
        p[n + t] = a.y[i] * SA;
        p[2 * n + t] = a.z[i] * SA;
        p[3 * n + t] = b.x[j] * SB;
        p[4 * n + t] = b.y[j] * SB;
        p[5 * n + t] = b.z[j] * SB;
        p[6 * n + t] = 1;
    }

    // Padding lanes repeat the first anchor so the arithmetic stays finite; on = 0 removes them from sums.
    for (; t < n; ++t) {
        for (int c = 0; c < 6; ++c) p[c * n + t] = p[c * n];
        p[6 * n + t] = 0;
    }
    return Anchors{p, p + n, p + 2 * n, p + 3 * n, p + 4 * n, p + 5 * n, p + 6 * n, n, T, float(L) / float(T)};
}

// Estimated change of S from adding pair (i, j) to the alignment that the anchors sample. (i, j) must share no residue
// with an anchor. G is the precision grade of kern::term.
template <int G>
inline float gain_by(const Anchors& an, const flat::Chain& a, int i, const flat::Chain& b, int j) {
    const vf ax = all(a.x[i] * SA), ay = all(a.y[i] * SA), az = all(a.z[i] * SA), bx = all(b.x[j] * SB),
             by = all(b.y[j] * SB), bz = all(b.z[j] * SB);
    // Keeps the squared distances above zero so that the term stays finite.
    const vf tiny = all(1e-6f);
    vf sum = all(0);
    for (int k = 0; k < an.n; k += W) {
        const vf dx = load(an.xa + k) - ax, dy = load(an.ya + k) - ay, dz = load(an.za + k) - az,
                 ex = load(an.xb + k) - bx, ey = load(an.yb + k) - by, ez = load(an.zb + k) - bz;
        const vf u = fma(dx, dx, fma(dy, dy, fma(dz, dz, tiny))), v4 = fma(ex, ex, fma(ey, ey, fma(ez, ez, tiny)));
        vf num, r;
        term<G>(u, v4, num, r);
        sum = fma(num * load(an.on + k), r, sum);
    }

    // The sum is in units of THETA. The 1 is the pair's own 0.2, the 2 counts both orders of each couple, and scale
    // makes up for the sampling.
    return THETA * (1.0f + 2.0f * an.scale * hsum(sum));
}

// Uses the clamped quick approximation.
inline float gain(const Anchors& an, const flat::Chain& a, int i, const flat::Chain& b, int j) {
    return gain_by<2>(an, a, i, b, j);
}

// Gains of all cells rows x cols of one gap, in units of the tolerance that `back` encodes; cells with a positive gain
// go to s.cells as indices into rows and cols, ordered by (i, j). xr and xc are the anchor coordinates of the row and
// column chain, and fr and fc rescale them to the SA and SB scales.
template <int G>
void gains_by(const float* xr, float fr, const flat::Chain& cr, const std::vector<int32_t>& rows, const float* xc,
              float fc, const flat::Chain& cc, const std::vector<int32_t>& cols, const Anchors& an, vf back,
              float scale, WrittenScratch& s) {
    const int n = int(rows.size()), w = int(cols.size()), T = an.T, N = an.n;
    // wide is the column count rounded up to a power of two, at most W. A narrow block packs several rows into one
    // vector.
    int wide = 1, shift = 0;
    while (wide < w && wide < W) {
        wide *= 2;
        ++shift;
    }

    // R rows fit in one vector. The row pitch np has W spare floats because rows are loaded at offsets that are not
    // multiples of W.
    const int R = W / wide, np = (n + W - 1) / W * W + W;
    s.cells.clear();
    if (s.rows.size() < size_t(T) * (np + W) + 3 * W) s.rows.resize(size_t(T) * (np + W) + 3 * W);
    // u: squared distances anchor by row residue; v: the same for the current column block; x: staging for 3 * W
    // floats.
    float *u = s.rows.data(), *v = u + size_t(T) * np, *x = v + size_t(T) * W;
    const vf tiny = all(1e-6f);
    const vi row_of = lanes() >> shift, col_of = lanes() & (wide - 1);
    // Squared scaled distances from W residues to every anchor. The lane index is wrapped by mask and clamped to the
    // last entry, so all lanes hold valid data.
    const auto squares = [&](const flat::Chain& c, const int32_t* at, int from, int mask, int last, float scale_c,
                             const float* q, float f, float* out, int pitch) {
        for (int l = 0; l < W; ++l) {
            const int p = at[std::min(from + (l & mask), last)];
            x[l] = c.x[p];
            x[W + l] = c.y[p];
            x[2 * W + l] = c.z[p];
        }
        const vf px = load(x) * scale_c, py = load(x + W) * scale_c, pz = load(x + 2 * W) * scale_c, ff = all(f);
        for (int k = 0; k < T; ++k) {
            const vf dx = fnma(ff, all(q[k]), px), dy = fnma(ff, all(q[N + k]), py),
                     dz = fnma(ff, all(q[2 * N + k]), pz);
            store(out + k * pitch, fma(dx, dx, fma(dy, dy, fma(dz, dz, tiny))));
        }
    };
    for (int i = 0; i < n; i += W) squares(cr, rows.data(), i, W - 1, n - 1, SA, xr, fr, u + i, np);
    for (int j = 0; j < w; j += W) {
        squares(cc, cols.data(), j, wide - 1, w - 1, SB, xc, fc, v, W);
        for (int i = 0; i < n; i += R) {
            vf sum = all(0);
            for (int k = 0; k < T; ++k) {
                // Spreads each of the R row values over the `wide` lanes of its row.
                const vf p = __builtin_shuffle(load(u + k * np + i), row_of), y = load(v + k * W);
                vf num, r;
                term<G>(p, y, num, r);
                // Adding back * |difference| to the numerator replaces the 0.2 tolerance built into term by the one
                // that `back` encodes.
                sum = fma(fma(back, vabs(fnma(all(0.25f), y, p)), num), r, sum);
            }
            const vf g = fma(all(scale), sum, all(1.0f));
            store(x, g);
            // Walks the set bits of the mask of lanes that are positive and inside the block.
            for (unsigned m = bits((g > all(0)) & (row_of < n - i) & (col_of < w - j)); m; m &= m - 1) {
                const int l = __builtin_ctz(m);
                s.cells.push_back({i + (l >> shift), j + (l & (wide - 1)), x[l], 0, -1});
            }
        }
    }

    // With several column blocks the cells come out block by block, so the (i, j) order must be restored.
    if (w > W)
        std::sort(s.cells.begin(), s.cells.end(), [](const WrittenScratch::Cell& p, const WrittenScratch::Cell& q) {
            return p.i != q.i ? p.i < q.i : p.j < q.j;
        });
}
inline void gains(const float* xr, float fr, const flat::Chain& cr, const std::vector<int32_t>& rows, const float* xc,
                  float fc, const flat::Chain& cc, const std::vector<int32_t>& cols, const Anchors& an, vf back,
                  float scale, WrittenScratch& s) {
    gains_by<2>(xr, fr, cr, rows, xc, fc, cc, cols, an, back, scale, s);
}

// Collects the residues of the gap [from, to) that lie in a selected unit and within `reach` of a gap end. An end
// counts only if an aligned pair adjoins it (before, after).
inline void near_ends(int from, int to, bool before, bool after, int reach, const int32_t* deepest, const char* in,
                      std::vector<int32_t>& out) {
    out.clear();
    const int e = before ? std::min(to, from + reach) : from, f = after ? std::max(e, to - reach) : to;
    for (int p = from; p < e; ++p)
        if (in[deepest[p]]) out.push_back(p);
    for (int p = f; p < to; ++p)
        if (in[deepest[p]]) out.push_back(p);
}

// Sets `bit` on the tree node with original id `orig` and on all its descendants. Relies on parents preceding children
// in node order.
void mark(const flat::Chain& c, int orig, std::vector<char>& in, char bit) {
    for (int n = 0; n < c.tnodes; ++n)
        if (c.t_orig[n] == orig || (c.t_parent[n] >= 0 && (in[c.t_parent[n]] & bit))) in[n] |= bit;
}

// Most extra unit pairs that can be added, and the fewest aligned pairs outside the selection (the "rest"), overall and
// within a candidate unit pair, that make an addition worthwhile.
constexpr int REST_ROUNDS = 3, REST_LEAST = 12;

// Mark bits: 1 is the best unit pair, 2 << round an added one, OPEN everything. A pair is inside when its two nodes
// share a bit.
constexpr char OPEN = 2 << REST_ROUNDS;

// Looks among the aligned pairs outside the selection for one more unit pair worth writing and marks it with `bit`.
// Returns false if none qualifies.
bool more_units(const flat::Chain& a, const flat::Chain& b, const Pairs& m, const WrittenKnobs& k, char bit,
                WrittenScratch& s) {
    const int na = a.tnodes, nb = b.tnodes;
    const int32_t *da = a.t_deepest.data(), *db = b.t_deepest.data();
    const Anchors an = lay(a, b, s.part, k.anchors, s.xyz);
    s.rest.clear();
    s.G.assign(size_t(na) * nb, 0);
    s.pa.assign(a.t_size.begin(), a.t_size.end());
    s.pb.assign(b.t_size.begin(), b.t_size.end());
    // G collects, per deepest unit pair, the link of each outside pair to the selected part. THETA is removed because S
    // of the rest already counts it.
    for (const Pair& p : m)
        if (!(s.in_a[da[p.first]] & s.in_b[db[p.second]])) {
            s.rest.push_back(p);
            s.G[da[p.first] * nb + db[p.second]] += gain(an, a, p.first, b, p.second) - THETA;
        }

    // pa and pb become unit sizes without the residues that the selected part already uses.
    for (const Pair& p : s.part) {
        for (int u = da[p.first]; u >= 0; u = a.t_parent[u]) --s.pa[u];
        for (int v = db[p.second]; v >= 0; v = b.t_parent[v]) --s.pb[v];
    }
    float* G = s.G.data();
    // Sums G up both trees, children before parents, so each unit pair holds the total of its subtree.
    for (int u = na - 1; u > 0; --u)
        for (int v = 0; v < nb; ++v) G[a.t_parent[u] * nb + v] += G[u * nb + v];
    for (int u = 0; u < na; ++u)
        for (int v = nb - 1; v > 0; --v) G[u * nb + b.t_parent[v]] += G[u * nb + v];
    // Called for its side effect: S and the pair count of every unit pair are read from s.kern.T and s.kern.a.
    z_of(XYZ(a), XYZ(b), tree_of_chain(a), tree_of_chain(b), s.rest.data(), int(s.rest.size()), s.kern, QUICK);
    const float* S = s.kern.T.data();
    const int32_t* count = s.kern.a.data();
    float best = k.rest_z;
    int bu = -1, bv = -1;
    for (int u = 0; u < na; ++u)
        for (int v = 0; v < nb; ++v) {
            const int c = u * nb + v;
            if (count[c] < REST_LEAST || !a.t_possible[u] || !b.t_possible[v]) continue;
            // Z = (S - m) / (0.5 m) with the link to the part added to S and unit sizes floored at rest_size.
            const float z = 2 * (S[c] + G[c]) /
                                mean_score(std::sqrt(float(std::max(s.pa[u], k.rest_size)) *
                                                     float(std::max(s.pb[v], k.rest_size)))) -
                            2;
            if (z >= best) {
                best = z;
                bu = u;
                bv = v;
            }
        }

    // Fallback: the highest-scoring unit pair whose score per aligned pair is at least `like` times that of the
    // selected part.
    if (bu < 0) {
        // Copies are needed because S_of below reuses the same scratch.
        s.H.assign(S, S + size_t(na) * nb);
        s.n.assign(count, count + size_t(na) * nb);
        float top = 0, bar = -1;
        for (int u = 0; u < na; ++u)
            for (int v = 0; v < nb; ++v) {
                const int c = u * nb + v;
                const float sum = s.H[c] + G[c];
                if (s.n[c] < k.like_least || sum <= top || !a.t_possible[u] || !b.t_possible[v]) continue;
                if (bar < 0)
                    bar = k.like * S_of(XYZ(a), XYZ(b), s.part.data(), int(s.part.size()), s.kern, QUICK) /
                          float(s.part.size());
                if (sum >= bar * float(s.n[c])) {
                    top = sum;
                    bu = u;
                    bv = v;
                }
            }
    }
    if (bu < 0) return false;
    mark(a, a.t_orig[bu], s.in_a, bit);
    mark(b, b.t_orig[bv], s.in_b, bit);
    return true;
}

// Tries the trimmed whole alignment in place of the trimmed part with score S and adopts it if the extra pairs pay off.
// Returns the score of s.part as left.
float open_up(const flat::Chain& a, const flat::Chain& b, bool whole_a, bool whole_b, const Pairs& m, float S,
              const WrittenKnobs& k, WrittenScratch& s) {
    s.out = m;
    // Saves the per-pair values that the part's trim left in s.kern.f; they are swapped back if the part is kept.
    s.H.swap(s.kern.f);
    s.kern.f.clear();
    const float all = trim(XYZ(a), XYZ(b), s.out, s.kern, QUICK, k.bar), gain = all - S,
                L = float(s.part.size()), more = float(s.out.size()) - L;
    const float r = k.open;
    // A whole list that trims to the same pairs keeps the part, so rounding differences between the two
    // scores decide nothing.
    if (s.out == s.part) {
        s.H.swap(s.kern.f);
        return S;
    }

    // Needs a positive gain, and one of: the gain per added pair reaches r times the part's score per pair,
    // the gain is large, or the part already covers most of a chain.
    const bool take =
        gain > 0 && (gain * L >= r * more * S || gain >= k.open_gain ||
                     ((whole_a || whole_b) && L >= k.open_whole * float(whole_a ? a.n : b.n)));
    if (!take) {
        s.H.swap(s.kern.f);
        return S;
    }
    s.part.swap(s.out);
    for (char& x : s.in_a) x |= OPEN;
    for (char& x : s.in_b) x |= OPEN;
    return all;
}

// Rebuilds m as s.part plus pairs added in the gaps between consecutive pairs and at both ends. Each gap is solved by
// chaining cells of positive gain in order.
void fill(const flat::Chain& a, const flat::Chain& b, Pairs& m, const WrittenKnobs& k, WrittenScratch& s) {
    const int32_t *da = a.t_deepest.data(), *db = b.t_deepest.data();
    const char *ia = s.in_a.data(), *ib = s.in_b.data();
    const Anchors an = lay(a, b, s.part, k.anchors, s.xyz);
    const Pairs& r = s.part;
    const int L = int(r.size()), K = k.fill_reach;
    // Correction that changes the tolerance of the score term from 0.2 to fill_theta.
    const vf back = all(10.0f - 2.0f / k.fill_theta);
    const float scale = 2.0f * an.scale;
    m.clear();
    for (int t = 0; t <= L; ++t) {
        const int a0 = t ? r[t - 1].first + 1 : 0, b0 = t ? r[t - 1].second + 1 : 0, a1 = t < L ? r[t].first : a.n,
                  b1 = t < L ? r[t].second : b.n;
        if (a1 > a0 && b1 > b0) {
            near_ends(a0, a1, t > 0, t < L, K, da, ia, s.pa);
            near_ends(b0, b1, t > 0, t < L, K, db, ib, s.pb);
            const int n = int(s.pa.size()), w = int(s.pb.size());
            if (n && w) {
                // The longer residue list goes to the columns. When turned, the anchor coordinates are rescaled to the
                // other chain's scale.
                const bool turn = n > w;
                if (turn) gains(an.xb, SA / SB, b, s.pb, an.xa, SB / SA, a, s.pa, an, back, scale, s);
                else gains(an.xa, 1, a, s.pa, an.xb, 1, b, s.pb, an, back, scale, s);
                auto& c = s.cells;
                if (!c.empty()) {
                    int top = -1;
                    float best = 0;
                    const float open = k.fill_open;
                    // Quadratic chaining: `sum` is the best total of an order-keeping chain that ends in cell x, and
                    // `from` is the cell before x in that chain (-1 if none).
                    for (int x = 0; x < int(c.size()); ++x) {
                        const auto place = [&](int y) {
                            return Pair(s.pa[turn ? c[y].j : c[y].i], s.pb[turn ? c[y].i : c[y].j]);
                        };
                        const Pair at = place(x), before(at.first - 1, at.second - 1);
                        // Each new run costs `open`, except one that directly continues the pair before the gap.
                        c[x].sum = t > 0 && at == Pair(a0, b0) ? 0 : -open;
                        for (int y = 0; y < x; ++y)
                            if (c[y].i < c[x].i && c[y].j < c[x].j) {
                                const float v = place(y) != before ? c[y].sum - open : c[y].sum;
                                if (v > c[x].sum) {
                                    c[x].sum = v;
                                    c[x].from = y;
                                }
                            }
                        c[x].sum += c[x].g;
                        // A chain that runs straight into the pair after the gap gets one opening cost back.
                        const float end = c[x].sum + (t < L && at == Pair(a1 - 1, b1 - 1) ? open : 0);
                        if (end > best) {
                            best = end;
                            top = x;
                        }
                    }
                    const size_t from = m.size();
                    for (int x = top; x >= 0; x = c[x].from)
                        m.emplace_back(s.pa[turn ? c[x].j : c[x].i], s.pb[turn ? c[x].i : c[x].j]);
                    std::reverse(m.begin() + long(from), m.end());
                }
            }
        }
        if (t < L) m.push_back(r[t]);
    }
}

// Drops runs (stretches without gaps) of at most run_most pairs whose summed net score is below run_least. Active only
// with a net value for every pair.
void by_runs(Pairs& m, const WrittenKnobs& k, const std::vector<float>& net) {
    if (net.size() < m.size()) return;
    size_t o = 0;
    for (size_t p = 0, q; p < m.size(); p = q) {
        float sum = net[p];
        for (q = p + 1; q < m.size() && m[q].first == m[q - 1].first + 1 && m[q].second == m[q - 1].second + 1; ++q)
            sum += net[q];
        if (sum >= k.run_least || int(q - p) > k.run_most)
            for (size_t x = p; x < q; ++x) m[o++] = m[x];
    }

    // If every run would be dropped the list is left unchanged.
    if (o) m.resize(o);
}
}  // namespace

void written(const flat::Chain& a, const flat::Chain& b, int unit_a, int unit_b, float z, Pairs& m,
             const WrittenKnobs& k, WrittenScratch& s) {
    if (m.empty()) return;
    s.in_a.assign(size_t(a.tnodes), 0);
    s.in_b.assign(size_t(b.tnodes), 0);
    mark(a, unit_a, s.in_a, 1);
    mark(b, unit_b, s.in_b, 1);
    const int32_t *da = a.t_deepest.data(), *db = b.t_deepest.data();
    const char *ia = s.in_a.data(), *ib = s.in_b.data();
    // Copies to s.part, without branches, the pairs of m whose two residues lie in the same selected unit pair.
    const auto cut = [&] {
        s.part.resize(m.size());
        size_t n = 0;
        for (const Pair& p : m) {
            s.part[n] = p;
            n += (ia[da[p.first]] & ib[db[p.second]]) != 0;
        }
        s.part.resize(n);
    };

    // Node 0 is the whole chain, so nothing needs cutting when both roots are selected.
    if (ia[0] & ib[0]) s.part = m;
    else cut();
    if (s.part.empty()) {
        m.clear();
        return;
    }

    // Adds further unit pairs while enough aligned pairs remain outside the selection.
    for (int round = 0; round < REST_ROUNDS && int(m.size() - s.part.size()) >= REST_LEAST;
         ++round) {
        if (!more_units(a, b, m, k, char(2 << round), s)) break;
        cut();
    }

    // Also keeps outside pairs whose gain against the selected part reaches k.couple.
    if (s.part.size() < m.size()) {
        const Anchors an = lay(a, b, s.part, k.anchors, s.xyz);
        s.out.clear();
        for (const Pair& p : m)
            if ((ia[da[p.first]] & ib[db[p.second]]) || gain(an, a, p.first, b, p.second) >= k.couple)
                s.out.push_back(p);
        s.part.swap(s.out);
    }
    const bool more = z >= k.fill_from;
    const float* known = nullptr;
    // Cleared so that the size checks below never accept per-pair values left by another list.
    s.kern.f.clear();
    // First pass: trims the part as one list, may widen it to the whole alignment, then refines it. Filling can then
    // reuse the places that the trim freed.
    if (more) {
        const bool outside = m.size() > s.part.size();
        float S = trim(XYZ(a), XYZ(b), s.part, s.kern, QUICK, k.bar);
        if (outside && z >= k.open_from && !s.part.empty())
            S = open_up(a, b, unit_a == a.t_orig[0], unit_b == b.t_orig[0], m, S, k, s);
        if (z >= k.polish.from)
            qa::polish(a, b, s.part, S, s.kern.f, ia, ib, k.polish.passes, k.polish,
                       s.polish);
        qa::step(a, b, z, S, s.part, ia, ib, s.kern.f);
        if (z >= k.sweep.from)
            qa::sweep(a, b, s.part, S, s.kern.f, ia, ib, k.sweep.passes, k.allow, k.sweep,
                      s.sweep);
    }
    if (more && !s.part.empty()) fill(a, b, m, k, s);
    else m = s.part;
    // Filling added nothing and the part is already trimmed, so only the run filter remains.
    if (more && m.size() == s.part.size()) {
        by_runs(m, k, s.kern.f);
        return;
    }

    // Hands the per-pair values of the kept pairs to the last trim; NEW marks the pairs that filling added.
    if (more && s.kern.f.size() >= s.part.size()) {
        s.H.resize(m.size());
        for (size_t x = 0, y = 0; x < m.size(); ++x)
            s.H[x] = y < s.part.size() && m[x] == s.part[y] ? s.kern.f[y++] : NEW;
        known = s.H.data();
    }

    // Last trim; k.allow is a fraction of the list length and is passed on as a count of pairs.
    if (!m.empty()) {
        trim(XYZ(a), XYZ(b), m, s.kern, QUICK, k.bar, int(k.allow * float(m.size()) + 0.5f),
             known);
        by_runs(m, k, s.kern.f);
    }
}
}  // namespace q

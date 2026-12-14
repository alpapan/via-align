// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The C-alpha trace of a chain, its centred float form and the compact index of its unit tree.

#include "score.hpp"

namespace score {

Trace trace_of(const Chain& chain) {
    Trace t;
    t.reserve(chain.sites.size());
    for (const Site& s : chain.sites) t.push_back({s.ca[0], s.ca[1], s.ca[2]});
    return t;
}

// Compresses the domain tree to the root plus the possible units. Relies on every parent preceding its children in
// tree.nodes.
TreeIndex make_tree_index(const DomainTree& tree, int residues, const std::vector<char>& possible) {
    TreeIndex t;
    const int all = (int)tree.nodes.size();
    std::vector<int32_t> kept(all, -1);  // tree node to compressed node, or its nearest kept ancestor
    std::vector<int32_t> depth;
    t.deepest.assign(residues, 0);
    for (int n = 0; n < all; ++n) {
        const DomainNode& d = tree.nodes[n];
        // The root is kept even when it is not a possible unit, so that every residue has a kept node; t.possible
        // records whether a node may be chosen.
        if (n == 0 || possible[n]) {
            kept[n] = t.nodes++;
            t.orig.push_back(n);
            t.parent.push_back(n == 0 ? -1 : kept[d.parent]);
            t.size.push_back(d.size());
            t.possible.push_back(possible[n]);
            depth.push_back(n == 0 ? 0 : depth[kept[d.parent]] + 1);
            // Children come after parents and overwrite them, so each residue ends with its deepest kept unit.
            for (int32_t m = d.beg; m < d.end; ++m) t.deepest[tree.members[m]] = kept[n];
        } else {
            kept[n] = kept[d.parent];
        }
    }

    // Table of lowest common ancestors for all node pairs, found by walking up from the deeper node.
    t.lca.assign((size_t)t.nodes * t.nodes, 0);
    for (int u = 0; u < t.nodes; ++u)
        for (int v = 0; v < t.nodes; ++v) {
            int x = u, y = v;
            while (x != y) {
                if (depth[x] >= depth[y]) x = t.parent[x];
                else y = t.parent[y];
            }
            t.lca[(size_t)u * t.nodes + v] = (int16_t)x;
        }
    return t;
}

Coords make_coords(const Trace& t) {
    Coords c;
    c.n = (int)t.size();
    c.x.resize(c.n);
    c.y.resize(c.n);
    c.z.resize(c.n);
    // The centroid is removed in double precision before the cast, which keeps the float coordinates small and
    // accurate.
    double mx = 0, my = 0, mz = 0;
    for (const Point& p : t) {
        mx += p.x;
        my += p.y;
        mz += p.z;
    }
    if (c.n) {
        mx /= c.n;
        my /= c.n;
        mz /= c.n;
    }
    for (int i = 0; i < c.n; ++i) {
        c.x[i] = (float)(t[i].x - mx);
        c.y[i] = (float)(t[i].y - my);
        c.z[i] = (float)(t[i].z - mz);
    }
    return c;
}

}  // namespace score

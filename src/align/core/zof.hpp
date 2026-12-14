// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Unit tree of a chain as the core domain parser gives it. Call zof_set_up() once after the options are loaded and
// before any other function here.

#pragma once
#include "domains.hpp"
#include "prep.hpp"
#include "score.hpp"

// Settings read once from the options by zof_set_up() and shared by all threads as read-only data.
struct ZKnobs {
    DomainOptions parser;  // domain parser settings
};

// The single program-wide instance of the knobs.
inline ZKnobs& z_knobs() {
    static ZKnobs k;
    return k;
}

// Fills z_knobs() from the loaded options; call once, before any thread starts.
inline void zof_set_up() {
    ZKnobs& k = z_knobs();
    k.parser = DomainOptions::from_options();
}

// Reusable buffers for zof_prepare(); keep one per thread.
struct UnitsScratch {
    DomainTree tree;
    DomainScratch parser;
};

// Builds p.tree, the unit index, for one chain. s.tree holds the chain's domain tree on return.
inline void zof_prepare(const Chain& chain, Prepared& p, UnitsScratch& s) {
    const ZKnobs& k = z_knobs();
    const int n = (int)chain.sites.size();
    if (n > 0) {
        parse_domains(chain, k.parser, s.tree, s.parser);
        p.tree = score::make_tree_index(s.tree, n, possible_domains(s.tree));
    } else {
        // Empty chain: a tree with one node, the whole chain, marked as possible.
        s.tree.clear();
        DomainNode root;
        root.beg = 0;
        root.end = n;
        s.tree.nodes.push_back(root);
        p.tree = score::make_tree_index(s.tree, n, std::vector<char>(1, 1));
    }
}

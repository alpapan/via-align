// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Plain data structures for one protein chain as used in fast/: coordinates, mkdssp annotations,
// secondary-structure elements and the tree of units. Data only. The readers in io fill the arrays.

#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace flat {
// One secondary-structure element, reduced to a residue range.
struct Element {
    int32_t type, beg, end;  // type 1 helix, 2 strand; residues beg..end inclusive
};

// One node of the recursive split of a chain into compact parts.
struct Node {
    int32_t parent, beg, end;  // parent indexes Chain::nodes; the residues are Chain::members[beg, end)
    int8_t possible;           // marks a possible domain
};

// A tree of units in array form. It has the same fields as the t_* members of Chain, so the two can be swapped.
struct Units {
    int nodes = 0;                                     // number of units in the tree
    std::vector<int32_t> orig, deepest, parent, size;  // deepest has one entry per residue, the rest per unit
    std::vector<int16_t> lca;                          // nodes x nodes table of lowest common ancestors
    std::vector<char> possible;                        // nonzero if the unit is a possible domain
};

// One protein chain. Only residues with a C-alpha and a row in the mkdssp output are kept; they are addressed by
// position in the chain, not by their number in the file.
struct Chain {
    std::string name;  // file name, NAME.cif
    int32_t n = 0;     // number of residues kept; the n in the sizes below
    uint64_t key = 0;                                     // content hash; orders chains of equal n
    std::vector<int32_t> number;                          // residue number written to the output, by position
    std::vector<double> ca;                               // 3n: C-alpha coordinates as read; core reader only
    std::vector<float> x, y, z;                           // C-alpha coordinates with the centre subtracted
    std::vector<char> ss;                                 // mkdssp letter per residue, ' ' for none; fast reader only
    std::vector<int8_t> state;                            // 0 loop, 1 helix (H, G), 2 strand (E, B)
    std::vector<Element> elements;
    // The active tree of units (tnodes and the t_* arrays), used for the Z-score. Unit 0 is the whole chain; the fields
    // have the same meaning as in Units.
    int32_t tnodes = 0;
    std::vector<int32_t> t_orig, t_deepest, t_parent, t_size;
    std::vector<int16_t> t_lca;
    std::vector<char> t_possible;
    Units start;  // start tree: units as the core parser cuts them; gives the reported Z
    // Swaps the active tree of units with the one in start. Calling it twice restores the original state.
    void turn_units() {
        std::swap(tnodes, start.nodes);
        t_orig.swap(start.orig);
        t_deepest.swap(start.deepest);
        t_parent.swap(start.parent);
        t_size.swap(start.size);
        t_lca.swap(start.lca);
        t_possible.swap(start.possible);
    }
    std::shared_ptr<const Chain> all;  // chain with all residues; null if none was left out
    std::vector<int32_t> in_all;       // positions of the residues in *all
    std::vector<Node> nodes;           // tree from the domain parser; needed only while the chain is read
    std::vector<int32_t> members;      // residue lists of the nodes, see Node beg and end
};
}  // namespace flat

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The C-alpha trace of a chain, the list of aligned pairs and the compact index of a unit tree. Residue indices are
// 0-based positions in a Trace or Coords; distances are in Angstrom.

#pragma once
#include "chain.hpp"
#include "domains.hpp"
#include <cstdint>
#include <utility>
#include <vector>

namespace score {

struct Point {
    double x, y, z;
};

// The C-alpha positions of a chain, one per site, in double precision.
using Trace = std::vector<Point>;

// An alignment: (residue of the first chain, residue of the second chain) per aligned pair.
using Pairs = std::vector<std::pair<int32_t, int32_t>>;

Trace trace_of(const Chain& chain);

// Compact form of a domain tree that keeps the root and the possible nodes only. Node 0 is the root and parents come
// before their children.
struct TreeIndex {
    int nodes = 0;
    std::vector<int32_t> orig;          // per kept node: its number in the DomainTree
    std::vector<int32_t> deepest;       // per residue: the deepest kept node that holds it
    std::vector<int16_t> lca;           // nodes x nodes: lowest common ancestor
    std::vector<int32_t> parent, size;  // parent is -1 for the root; size in residues
    std::vector<char> possible;         // 1 if the node may be used as a unit for Z
};

// Builds the index for a chain of the given number of residues. possible has one flag per node of tree, as returned by
// possible_domains.
TreeIndex make_tree_index(const DomainTree& tree, int residues, const std::vector<char>& possible);

// C-alpha coordinates as separate float arrays of length n, without padding.
struct Coords {
    int n = 0;
    std::vector<float> x, y, z;
};

// Converts to float after moving the centroid to the origin, which keeps the float values small.
Coords make_coords(const Trace& t);

}  // namespace score

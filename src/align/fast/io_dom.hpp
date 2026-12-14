// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast domain parser: splits one chain recursively into compact units by bisecting its graph of atom contacts. The
// result is the unit tree from which a chain's possible domains are taken. A false return from parse() means the caller
// must build the tree with the core routines instead.

#pragma once
#include <cstdint>
#include <vector>

namespace io {

// Input for one chain. All pointers are borrowed and must stay valid during parse().
struct DomIn {
    int L = 0;  // number of residues, at most 65535
    // Atoms of residue i are the indices beg[i] to end[i]-1 of ax, ay, az. Every residue needs at least one atom, and
    // end[L-1] is taken as the total atom count.
    const int32_t *beg = nullptr, *end = nullptr;
    // Integer atom coordinates in thousandths of an Angstrom; two atoms are in contact at a distance of at most 4000
    // units (4 A). The arrays must be readable for 16 entries past end[L-1].
    const int32_t *ax = nullptr, *ay = nullptr, *az = nullptr;
    const uint8_t* brk = nullptr;  // L flags: 1 = chain is broken just before residue i
    // Hydrogen bonds between strand residues, each as (lower residue << 32) | higher residue, sorted ascending. A
    // repeated entry counts as a further bond.
    const int64_t* bonds = nullptr;
    int n_bonds = 0;
};

// One unit of the tree. In the tree returned by parse(), node 0 is the whole chain and nodes follow in breadth-first
// order.
struct DomNode {
    // parent, child0 and child1 are node indices, -1 if absent. The unit's residues are members[beg] to members[end-1];
    // size is their number.
    int32_t parent = -1, child0 = -1, child1 = -1, beg = 0, end = 0, size = 0;
    // accepted: the split stands. reached: all splits above it stand. possible: counts as a possible domain. cut_sheet:
    // bit 0 = some residue is bonded to both sides, bit 1 = tau2 above its limit. judged: the decision is made.
    int8_t accepted = 0, reached = 0, possible = 0, cut_sheet = 0, judged = 0;
};

// Result of parse(). Children of a refused split are left out.
struct DomTree {
    std::vector<DomNode> nodes;
    std::vector<int32_t> members;  // residue indices, one range [beg, end) per node
};

// Settings of the parser; the caller overwrites some of them from the q_dom_* options. The first group defines the
// result; from tol on the fields steer the iterative eigenvector solver and its safety check.
struct DomKnobs {
    // w_h: contact weight added per hydrogen bond. l_min: shortest run of consecutive residues allowed on one side of a
    // cut. s_dom: a unit larger than this counts as a domain. s_cut: units smaller than this are not split.
    int w_h = 15, l_min = 10, s_dom = 40, s_cut = 80;
    // tau2 rates a split: N0 * N1 / (N * I), with the atom counts of the two sides and of the unit and the contact
    // weight I across the cut. A split with tau2 above tau2_cut is accepted outright. gamma is the contact weight
    // inside a part between residues more than 3 apart in sequence, per atom; above gamma_cut the part is compact.
    double tau2_cut = 2.6, gamma_cut = 0.80;
    int bead = 1;            // consecutive residues merged into one graph node; 1 or 3
    bool cuts = false;       // split off one contiguous stretch, all cut pairs tried
    int cuts_chain = 42;     // with cuts: weight added between chain neighbours
    double cuts_tau2 = 1.8;  // with cuts: takes the place of tau2_cut
    float tol = 1e-5f;       // residual at which the Lanczos iteration stops
    // doubt > 0 turns on a check that the chosen split does not depend on the error left in the eigenvector; it scales
    // the error estimate, and doubt_most caps it. The checked path always sweeps with a shortest run of 10 and needs
    // the eigenvector order, so use it only with l_min = 10, bead = 1 and cuts = false.
    double doubt = 0, doubt_most = 1e-3;
    float near = 0.8f;    // check cuts rated at least this share of the best
    float noise = 0.05f;  // size of the pseudo-random part of the start vector
    float share = 1.0f;   // share of the predicted steps run before next check
    // first: Lanczos step of the first convergence check. most: limits the distance between checks. keep: log2 of the
    // number of floats kept for Lanczos vectors; a longer run repeats the iteration to build the eigenvector.
    int first = 24, most = 160, keep = 20;
};

// Opaque working memory, reused between calls to avoid allocation. Use one per thread; release it with
// free_dom_scratch().
struct DomScratch;
DomScratch* new_dom_scratch();
void free_dom_scratch(DomScratch*);

// Builds the unit tree of one chain; L = 0 gives an empty tree and true. Returns false, and the tree must not be used,
// if L exceeds 65535, a residue has no atoms, a contact weight overflows, or the doubt check cannot confirm a split;
// may throw std::bad_alloc. again = true allows reuse of the contact counts of the previous call, which must have had
// the same input, scratch and w_h.
bool parse(const DomIn& in, const DomKnobs& k, DomTree& tree, DomScratch& s, bool again = false);

// Strict settings: the default result-defining values, a tighter eigenvector tolerance and the doubt check on. With
// them parse() returns false rather than give an uncertain split, and the caller then builds the tree with the core
// routines.
inline DomKnobs start_knobs() {
    DomKnobs k;
    k.tol = 1e-6f;
    k.share = 0.7f;
    k.most = 80;
    k.noise = 0.5f;
    k.doubt = 0.1;
    return k;
}
}  // namespace io

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Domain parser: splits a chain recursively into compact units by spectral bisection of its residue contact matrix,
// decides with a series of filters which bisections are accepted, and selects the units used for the Z-score. Residues
// are addressed by their index in Chain::sites throughout.

#pragma once
#include "chain.hpp"
#include <cstdint>
#include <vector>

// Settings of the domain parser. Most are read from options named dom_<field>; d_c, w_H, d_gap, s_dom and s_cut always
// keep the defaults given here.
struct DomainOptions {
    double d_c = 4.0;              // heavy-atom contact distance, angstrom
    double w_H = 15.0;             // weight of one hydrogen bond, in atom contacts
    double bond_limit = -0.55;     // a bond needs a mkdssp energy below this
    int sweep_margin = 1;      // least residues on either side of a trial cut
    int l_min = 10;            // least residues in a segment and in a part
    double d_gap = 5.0;        // angstrom; a longer CA-CA step is a chain break
    int min_unit = 20;                // smaller units are not bisected; option default 2*l_min
    int s_dom = 40;                  // residues; structural domains are larger
    int s_cut = 80;                  // residues; smaller units stay whole (filter 1)
    double tau2_cut = 2.6;           // a higher tau2 accepts the cut (filter 2)
    double gamma_cut = 0.80;         // a higher gamma means compact

    // Reads the dom_* options. Prints a message and exits with status 3 on a value that is no number.
    static DomainOptions from_options();
};

// One unit of the tree: a set of residues, the best bisection found for it, and the verdict of the filters. The fields
// from accepted to structural_domain are set by apply_filters.
struct DomainNode {
    int32_t parent = -1;          // node index, -1 for the root
    int32_t child[2] = {-1, -1};  // node indices, -1 without a bisection
    int32_t beg = 0, end = 0;     // half-open range in DomainTree::members
    bool has_bisection = false;   // a valid bisection exists and children are set
    // Score of the best bisection: N1*N2/(N1+N2)/I12 with N1, N2 the atom counts of the two parts and I12 the summed
    // pair weights between them. Infinity if I12 is 0; 0 if there is no bisection.
    double tau2 = 0;
    double gamma = 0;           // pair weights over 3 apart in sequence, per atom
    bool sheet_is_cut = false;  // the bisection divides a sheet (filter 3)
    bool accepted = false;           // the filters accept the bisection
    bool reached = false;            // root, or every ancestor is accepted
    bool structural_domain = false;  // final part larger than s_dom, else a linker
    int32_t size() const { return end - beg; }
};

// The binary tree of units of one chain.
struct DomainTree {
    std::vector<DomainNode> nodes;  // node 0 is the whole chain; parents come first
    std::vector<int32_t> members;   // site indices of all nodes, ascending per node
    void clear() {
        nodes.clear();
        members.clear();
    }
};

// Working buffers of parse_domains, kept between calls to save allocations. Use one per thread; nothing in it carries
// meaning from one call to the next.
struct DomainScratch {
    // One off-diagonal entry of the symmetric residue contact matrix, stored by rows (row_ptr).
    struct Entry {
        int32_t col;                 // the other residue
        float a;                     // matrix value: contacts + w_H * bonds
        uint8_t sheet;               // number of sheet bonds
    };
    std::vector<int32_t> xyz;   // kept atoms, 3 values each, in 0.001 angstrom
    std::vector<float> centre;  // per residue: centre x, y, z and radius, angstrom
    std::vector<int32_t> atom_ptr, natoms, row_ptr, local, order, stack, lptr, lcol, comp, sub, sptr, scol;
    std::vector<Entry> entries;
    // The same data for a residue pair i < j, collected before the rows are built.
    struct Triple {
        int32_t i, j;
        float contacts;
        uint8_t sheet;
    };
    std::vector<Triple> triples;
    std::vector<double> diag, la, ldiag, r, x, xs, sa, sdiag, V, alpha, beta, w, y0, s, t0, t1, t2, rhs;
    // 0/1 part labels per position, flags per border.
    std::vector<uint8_t> lab, best, bnd, rawlab, rawbnd, cur, brk, gap, split;
    std::vector<int32_t> lent, latoms, frag;
    std::vector<int64_t> bonds;  // hydrogen bonds: (donor site << 32) | acceptor site
};

// Builds the tree of units of a chain by repeated bisection and then calls apply_filters. Needs Chain::atoms for the
// contacts and takes hydrogen bonds from Chain::dssp; an empty chain gives an empty tree, and a chain read without
// atoms gives a lone root.
void parse_domains(const Chain& chain, const DomainOptions& o, DomainTree& tree, DomainScratch& s);

// Dense-matrix entry to the eigen solver behind the bisection. A is symmetric, n x n, row-major, with positive row sums
// d; returns the leading eigenvalue of D^-1/2 A D^-1/2 apart from the trivial one (that of largest square)
// and puts its vector divided by sqrt(d) in x. For n < 2 it returns 0 and x is zero.
double first_nontrivial_dense(int n, const std::vector<double>& A, std::vector<double>& x);

// Sets accepted, reached and structural_domain of every node from the stored sizes, tau2, gamma and sheet_is_cut.
void apply_filters(DomainTree& tree, const DomainOptions& o);

// Returns one flag per node of the tree (after apply_filters): the nodes that count as possible domains in the Z-score.
std::vector<char> possible_domains(const DomainTree& tree);

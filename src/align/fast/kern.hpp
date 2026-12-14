// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Scoring kernels: the score S of a pair list, per-pair contributions, trimming, score
// fields over cells of the alignment matrix, and the Z-score over unit trees. Residue indices are 0-based and
// coordinates are in Angstrom. XYZ and Tree are views that own nothing. Each thread needs its own Scratch.

#pragma once
#include <cstddef>
#include <cstdint>
#include <stddef.h>
#include <utility>
#include <vector>

namespace kern {
// One aligned residue pair: first is the residue index in chain A, second the index in chain B.
using Pair = std::pair<int32_t, int32_t>;
using Pairs = std::vector<Pair>;

// Accuracy of the approximated score term, traded against speed. Typical relative error of S: 3e-3 at FINE, 5e-3 at
// QUICK. Only S_of and z_of honour FINEST; the other kernels treat every grade except FINE as QUICK.
enum Grade { FINE = 0, QUICK = 1, FINEST = 2 };

// View of the C-alpha coordinates of one chain as three separate arrays of n floats. The source must outlive the view.
// Centre the coordinates on the chain: squared distances are formed from norms and dot products, so a large offset
// costs accuracy.
struct XYZ {
    const float *x = nullptr, *y = nullptr, *z = nullptr;
    int n = 0;
    XYZ() = default;
    // Builds the view from any chain type with vector members x, y, z and a count n.
    template <class C>
    XYZ(const C& c) : x(c.x.data()), y(c.y.data()), z(c.z.data()), n(c.n) {}
};

// View of the unit tree of one chain. Node 0 is the whole chain and every parent has a lower index than its children.
struct Tree {
    int nodes = 0;  // number of units in the tree
    // orig[node]: unit number reported in Z. deepest[residue]: node farthest from the root that holds the residue.
    // parent[node]: index of the parent node. size[node]: residues in the unit.
    const int32_t *orig = nullptr, *deepest = nullptr, *parent = nullptr, *size = nullptr;
    const int16_t* lca = nullptr;    // nodes x nodes table of lowest common ancestors
    const char* possible = nullptr;  // nonzero if the unit may be used for Z
};

// Tree view of a tree index object with vector members orig, deepest, parent, size, lca and possible.
template <class T>
inline Tree tree_of_index(const T& t) {
    return Tree{t.nodes,       t.orig.data(), t.deepest.data(), t.parent.data(),
                t.size.data(), t.lca.data(),  t.possible.data()};
}

// Tree view of a chain that stores its tree in members tnodes and t_orig, t_deepest and so on.
template <class C>
inline Tree tree_of_chain(const C& c) {
    return Tree{c.tnodes,        c.t_orig.data(), c.t_deepest.data(), c.t_parent.data(),
                c.t_size.data(), c.t_lca.data(),  c.t_possible.data()};
}

// Working memory of the kernels, reused between calls to avoid allocation. Use one per thread; every kernel call
// overwrites it.
struct Scratch {
    float* p = nullptr;  // 64-byte aligned buffer of row arrays
    size_t room = 0;     // capacity of p in floats
    // Layout of the list last laid out in p. pitch: floats from one row to the next. off: empty lanes in front, so that
    // the list ends on a vector boundary. n: off plus list length.
    int pitch = 0, off = 0, n = 0;
    bool wide = false;                // extent too large (or NaN) for the quickest term
    float lift = 0;                   // added to squared distances to keep them above zero
    std::vector<int32_t> a, b;        // integer work; z_of leaves pair counts in a
    std::vector<float> T, f, g;       // T: sums left by z_of; f: nets left by trim; g: work
    Pairs sorted;                     // reordered copy of a list
    Scratch() = default;
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch();
    // Returns p with room for at least this many floats. Growing discards the contents; throws std::bad_alloc on
    // failure.
    float* need(size_t floats);
};

// Score S of the L pairs in m. If the fast sum is not finite or is implausibly large, S is recomputed in double
// precision.
float S_of(const XYZ& A, const XYZ& B, const Pair* m, int L, Scratch& ws, Grade g = FINE);

// Marker in arrays of nets: a value of NEW or more means that the net of that pair is not known.
constexpr float NEW = 1e29f;

// Repeatedly removes the pair with the lowest net from m (ascending along both chains) while that net is under bar, and
// returns S of what remains. allow > 0 stops once at most allow pairs are under bar, and known may give each pair's net
// within the list without the pairs marked NEW. ws.f holds the nets of the kept pairs afterwards, or NEW where they are
// not available.
float trim(const XYZ& A, const XYZ& B, Pairs& m, Scratch& ws, Grade g = QUICK, float bar = 0,
           int allow = 0, const float* known = nullptr);

// trim at grade QUICK for a list m that resembles another list, the argument was, with nets[k] the net
// of was[k]. Both lists must be sorted. The nets are updated for the pairs that came and went if all are known and the
// changes number under 40% of m; otherwise a plain trim runs.
float trim_from(const XYZ& A, const XYZ& B, Pairs& m, const Pairs& was, const float* nets, Scratch& ws, float bar = 0,
                int allow = 0);

// Field of T anchor pairs at n candidate cells: F[c] is the sum of phi between cells[c] and each anchor that differs
// from the cell in both residues. Anchors must ascend along both chains. T < 1 gives zeros. Cells may come in any
// order; the call is cheapest when neighbours in the list lie close together in both chains.
void field_cells(const XYZ& A, const XYZ& B, const Pair* anchors, int T, const Pair* cells, int n, float* F,
                 Scratch& ws, Grade g = QUICK);

// Integer weights for a band of cells. Row r is residue i0 + r of A and covers 32 residues of B from j0[r]
// (non-decreasing); bit e of wanted[r] selects a cell. H[32 * r + e] is scale * (0.2 + 2 * field of m),
// clamped to [none, 32767]. Cells not wanted or outside B get none. m must ascend along both chains, and H
// must be 32-byte aligned.
void step_weights(const XYZ& A, const XYZ& B, const Pair* m, int L, int i0, int rows, const int* j0,
                  const uint32_t* wanted, float scale, int none, int16_t* H, Scratch& ws);

// The field of T anchor pairs (1 to 256) over a band of cells laid out as in step_weights; an anchor counts if it lies
// more than h residues ahead on both chains or behind on both. Writes F[32 * r + e] for wanted cells only and leaves
// the rest untouched. Wanted cells must lie inside both chains and the anchors must ascend along both. Uses 16-bit
// integer arithmetic, coarser than QUICK.
void far_field(const XYZ& A, const XYZ& B, const Pair* anchors, int T, int i0, int rows, const int* j0,
               const uint32_t* wanted, int h, float* F, Scratch& ws);

// Result of z_of. If no pair of possible units exists, every field except S keeps its default.
struct Z {
    float z = -2, S = 0, S_units = 0;         // best Z; S of the whole list; S inside the best units
    int unit_a = -1, unit_b = -1, pairs = 0;  // best units (Tree::orig numbers); pairs inside both
};

// Highest Z over all pairs of possible units of the two trees for the list m. Among equal Z it prefers units that hold
// aligned pairs, then higher S, then more pairs. Afterwards ws.T[a * tb.nodes + b] and ws.a at the same index hold S
// and the pair count inside nodes a and b.
Z z_of(const XYZ& A, const XYZ& B, const Tree& ta, const Tree& tb, const Pair* m, int L, Scratch& ws, Grade g = FINE);

// Mean score m(L) used in Z: linear interpolation in a table with steps of 20 in L. From L = 400 it grows by 1 per unit
// of L.
float mean_score(float L);
}  // namespace kern

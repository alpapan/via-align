// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Post-processing of the aligned residue list that is reported: cuts a pair's whole alignment to its
// best-scoring units, then widens, trims, refines and gap-fills the result. One WrittenScratch serves one thread at a
// time; it can be reused for any number of calls.

#pragma once
#include <stdint.h>
#include "flat.hpp"
#include "kern.hpp"
#include "polish.hpp"
#include "sweep.hpp"
#include <vector>

namespace q {
// Settings of written(), read from the q_written_* options (all but fill_from). from_options() has its own fallback
// values for open_from, open_gain, open_whole and allow.
struct WrittenKnobs {
    float rest_z = 1.25f;  // least Z of a further unit pair to admit it for the pairs left outside ("rest")
    // rest_size: floor on the free residue count of a unit when the Z of a further unit pair is computed. like_least:
    // least number of aligned pairs in a unit pair admitted by the "like" check.
    int rest_size = 40, like_least = 20;
    // If no unit pair reaches rest_z, the "like" check is tried.
    float like = 1;          // least score per pair, as a share of the kept list's
    float couple = 7;        // outside pairs with this gain in S against the kept list are kept
    // The trimmed whole alignment may be taken instead ("open").
    float open = 1.1f;       // least S per added pair, relative to S per kept pair
    float open_from = 1.5f;  // least pair Z to consider opening
    float open_gain = 300;   // a gain in S of this size opens on its own
    // Opening is also accepted, if S rises, when the kept list covers open_whole of
    // a chain whose chosen unit is the whole chain.
    float open_whole = 0.6f;
    float fill_theta = 0.23f;  // tolerance used in place of 0.2 when scoring additions
    float fill_from = -9;      // least pair Z for filling and the refinement before it
    float allow = 0.015f;      // share of pairs that may stay though they lower S
    float bar = 0;             // trims drop a pair whose net score is below this
    float fill_open = 0;       // path cost of each filled run not joined to the list
    float run_least = -1e9f;   // runs whose per-pair scores sum to less are dropped
    int run_most = 6;          // runs longer than this are never dropped
    int fill_reach = 5;        // residues from each aligned end of a gap that may fill
    int anchors = 32;          // most kept pairs sampled to estimate a gain
    qa::PolishKnobs polish;
    qa::SweepKnobs sweep;
    // Reads all q_written_* knobs held here plus the polish and sweep knobs.
    static WrittenKnobs from_options();
};

// Working memory of written(). The contents carry no meaning between calls; buffers only grow, so reuse avoids
// allocation.
struct WrittenScratch {
    // A candidate pair inside one gap, and its state in the chaining that picks the best ordered subset.
    struct Cell {
        int i, j;      // indices into the gap's row and column residue lists
        float g, sum;  // own gain; best chain total ending at this cell
        int from;      // previous cell of that chain, -1 at its start
    };
    std::vector<Cell> cells;
    // xyz: scaled anchor coordinates, padded to the SIMD width. rows: squared distances from gap residues to anchors.
    // G: unit-by-unit sums of gains against the kept list. H: spare copy of unit or per-pair scores.
    std::vector<float> xyz, rows, G, H;
    // pa, pb: free residues per unit, or the candidate residues of a gap in each chain. n: aligned pair counts per unit
    // pair.
    std::vector<int32_t> pa, pb, n;
    // One bit mask per tree node of each chain. A residue pair is inside when the masks of its two deepest nodes share
    // a bit; each admitted unit pair has its own bit.
    std::vector<char> in_a, in_b;
    // part: the list kept so far. rest: pairs of the whole alignment outside all admitted units. out: temporary list.
    kern::Pairs part, rest, out;
    kern::Scratch kern;
    qa::PolishRoom polish;
    qa::SweepRoom sweep;
};

// Replaces m, the whole alignment of chains a and b in residue indices and ascending order, by the list to write.
// unit_a and unit_b are t_orig ids of the units to cut to, z is the pair's Z; m may come back empty.
void written(const flat::Chain& a, const flat::Chain& b, int unit_a, int unit_b, float z, kern::Pairs& m,
             const WrittenKnobs& k, WrittenScratch& s);
}  // namespace q

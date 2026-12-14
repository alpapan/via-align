// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Search for an alignment in a different place: between leaf units of the two chains' domain trees that the alignment
// already held for the pair does not cover. All leaves of all chains are compared once with the filter; the best
// uncovered leaf pair of a chain pair is then aligned.

#pragma once
#include <stddef.h>
#include <stdint.h>
#include <memory>
#include <mutex>
#include <vector>
#include "align.hpp"
#include "filter.hpp"
#include "kern.hpp"
#include "q.hpp"

namespace q {
// Settings of the search, read from the options q_places_* and q_call_*.
struct PlaceKnobs {
    float like = 0, unlike = 1;   // weight of filter cell scores; factor on negative ones
    float margin = 0, slack = 0;  // needed gain over held; loss allowed in refinement
    float stop = 2;               // give up if leaf Z is this far below the held Z
    // ratio: largest size ratio of two leaves to be compared. same: share of common pairs above which two alignments
    // count as the same place. power: raw leaf scores are divided by size^power of each leaf.
    float ratio = 3, same = 0.3f, power = 0.25f;
    // Cost model in the units of the schedule's budget: per 1000 cells of the filter matrix, per residue, and per unit
    // of the aligner's work counter.
    double per_cell = 0, per_residue = 0, per_count = 0;
    static PlaceKnobs from_options();
};

// Holds the leaf units of all chains and their all-against-all filter scores. Keeps references to the three vectors,
// which must have the same order and outlive the object.
class Places {
public:
    Places(const std::vector<Chain>& c, const std::vector<qf::FChain>& f, const std::vector<qa::AChain>& a,
           unsigned threads);
    // Estimated cost of survey() in the units of the schedule's budget: per_cell for each 1000 products of the lengths
    // of two chains, plus per_residue for each residue.
    float cost() const;
    // Cuts every chain into its leaf units and scores all leaf pairs with the filter. Must run once, from one thread,
    // before elsewhere() and look_for().
    void survey();

    // Highest filter figure (scaled score) over the leaf pairs of chains i and j that 'held'
    // does not cover and whose sizes are within 'ratio'. Returns -99 if there is none or the chains have fewer than two
    // leaf pairs. Uses the scratch of thread 0, so it is not safe to call concurrently.
    float elsewhere(int i, int j, const Aligned& held);
    // Aligns the best uncovered leaf pair of chains i and j. io holds the present alignment on entry; on return it
    // holds a different alignment that beats it, or is empty. Returns the work spent in the unit of cost(); safe to
    // call concurrently with distinct thread numbers below 'threads'.
    float look_for(unsigned thread, int i, int j, Aligned& io);

private:
    // One leaf unit (a tree node without children) as a chain of its own.
    struct Leaf {
        Chain c;                    // coordinates and one-node tree, made by leaves()
        std::vector<int32_t> back;  // residue of the whole chain for each leaf residue
        qa::AChain a;               // aligner form without frames, made by leaves()
        int at = 0;                 // index in cut_ (all leaves, largest first)
    };

    // The leaves of one chain.
    struct Leaves {
        std::once_flag made;  // guards the lazy build of Leaf::c and Leaf::a
        std::vector<Leaf> leaf;
        std::vector<int16_t> of;  // tree node to leaf index, -1 for inner nodes
    };

    // Scratch space owned by one thread.
    struct Mine {
        qf::TraceScratch trace;
        std::vector<qf::Path> paths;
        qa::Scratch align;
        kern::Scratch kern;
        Aligned x;  // candidate alignment being built
        // Marks residues within 2 positions of a residue aligned in the marked alignment. Index is residue + 2, so the
        // arrays have 2 extra entries at each end.
        std::vector<uint8_t> near_a, near_b;
        std::vector<int> held;  // held pairs per leaf pair, index u * leaves_of_j + v
        int u = -1, v = -1;     // leaf pair chosen by best_pair, -1 if none
        char pad[64];           // keeps threads off a shared cache line
    };

    // Leaves of chain i with Leaf::c and Leaf::a filled in; built on first use, thread-safe.
    const Leaves& leaves(int i);
    // Merit of alignment a: its Z plus, if cells is set, the weighted filter cell scores of its pairs inside its best
    // units, divided by the mean score for those units. 'pairs' gets the number of such pairs. With mark set they are
    // recorded in x.near_a and x.near_b; otherwise 'near' gets how many of them lie beside the recorded ones.
    float witness(int i, int j, const Aligned& a, bool cells, bool mark, int& pairs, int& near, Mine& x) const;
    // Picks into x.u and x.v the highest scoring leaf pair that 'held' does not cover and whose sizes are compatible.
    // Needs the marks of witness(); 'pairs' is its pair count. Returns the highest figure of such a
    // pair, -99 if none.
    float best_pair(int i, int j, const Aligned& held, int pairs, Mine& x) const;
    const PlaceKnobs K;
    const std::vector<Chain>& c_;
    const std::vector<qf::FChain>& f_;
    const std::vector<qa::AChain>& a_;
    const unsigned threads_;
    std::unique_ptr<Leaves[]> leaves_;  // one per chain; an array as once_flag cannot move
    std::vector<qf::FChain> cut_;       // filter form of every leaf, largest first
    // Size-scaled filter score of each leaf pair, as an upper triangle by rows over the order of cut_.
    std::vector<float> score_;
    std::vector<Mine> mine_;  // one per thread
};
}  // namespace q

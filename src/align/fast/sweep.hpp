// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Sweep: refines an existing alignment by a banded dynamic programme around its current path. Each pass rebuilds the
// path in a band 16 columns wide and takes over the stretches that pay under a search score (S plus a price per pair).
// The result replaces the input only if its plain S after trimming is higher. Chains longer than 16000 residues are
// refused.

#pragma once
#include <stdint.h>
#include <memory>
#include <vector>
#include "flat.hpp"
#include "kern.hpp"
namespace qa {
// Settings of the sweep, read from the options named q_sweep_<field>. Score-like values are in units of S.
struct SweepKnobs {
    // Z threshold for callers; sweep() does not read it. Only alignments with at least this Z are swept.
    float from = 99;
    int passes = 1;  // for callers; sweep() takes its own argument
    // price: bonus per aligned pair while paths are built and compared. bar: a cell whose estimated score against the
    // alignment is not above this is left out.
    float price = 4, bar = -2.5f;
    // near: cells up to this many columns from a run's diagonal are open. beyond: residues by which each run and the
    // row range are extended at both ends.
    int near = 4, beyond = 6;
    // Reach in residues (0 to 8): earlier pairs of a cell's own path that lie this close along either chain are scored
    // term by term, the rest of the alignment through the sampled anchors. forward applies to even passes, backward to
    // odd ones.
    int forward = 8, backward = 4;
    float share = 0.5f;          // fraction of the pairs sampled as anchors
    int least = 24, most = 128;  // lower and upper limit on the anchor count
    float brief = 0;             // penalty per pair in a run under 4 pairs, 0 to 10
    // Reads the options and clamps the values to their valid ranges.
    static SweepKnobs from_options();
};
struct SweepWork;

// Reusable work buffers of sweep(), hidden behind a pointer. Use one per thread.
struct SweepRoom {
    std::unique_ptr<SweepWork> w;
    SweepRoom();
    ~SweepRoom();
};

// Improves m in up to `passes` passes, alternating forward and backward along the chains. In: m in chain order, its
// score S > 0, and net with at least m.size() values, the net score of each pair. in_a and in_b are optional flags per
// tree unit (both or neither): new cells are opened only where the flags of the two residues' deepest units share a
// bit, and the limit is dropped when in_a[0] & in_b[0] is nonzero. allow is passed to the final trim as a count,
// allow * m.size(). m, S and net are updated if S rose; otherwise, and when m has fewer than 8 pairs, m, S and the
// first m.size() values of net stay unchanged (net may be cut to that length).
void sweep(const flat::Chain& a, const flat::Chain& b, kern::Pairs& m, float& S, std::vector<float>& net,
           const char* in_a, const char* in_b, int passes, float allow, const SweepKnobs& k, SweepRoom& room);
}  // namespace qa

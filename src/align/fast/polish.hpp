// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Polishing of a finished alignment: each pass re-scores a 32-column band of cells around the list against pairs taken
// from the list, takes the best order-keeping path and keeps it only if S rises.

#pragma once
#include <stdint.h>
#include <memory>
#include <vector>
#include "flat.hpp"
#include "kern.hpp"
namespace qa {
// Settings of polish(). Each field is read from the option q_polish_<field>, except bar (read from q_written_bar) and
// from (set by the caller). Penalties and bonuses are in units of S.
struct PolishKnobs {
    // anchors: most list pairs a cell is scored against. beyond: rows of chain a added before the first and after the
    // last aligned residue.
    int anchors = 64, beyond = 24;
    float share = 1;      // list fraction used as anchors, rounded up to multiple of 8
    int least = 24;       // lower limit of the anchor count given by share
    float rise = 0.003f;  // passes stop after a relative gain in S below this
    // Penalties on short runs of consecutive pairs: a run of n = 1, 2 or 3 pairs costs n * brief, and a run of one pair
    // costs lone on top.
    float brief = 0, lone = 0;
    // open: cost of starting any run. add: bonus added to every cell of the band.
    float open = 0, add = 0;
    float bar = 0;  // passed as bar to kern::trim_from on the new path
    // Read by the caller, not by polish(). from: only lists with Z of at least this are polished; the pair
    // driver sets it.
    float from = 99;
    int passes = 2;  // for the caller; polish() uses its own argument
    // Reads the knobs from the loaded options. Options that are not set keep the defaults above.
    static PolishKnobs from_options();
};

// Private buffers of polish(), defined in polish.cpp.
struct PolishWork;

// Reusable work space of polish(). Buffers grow on demand and are kept between calls; use one instance per thread.
struct PolishRoom {
    std::unique_ptr<PolishWork> w;
    PolishRoom();
    ~PolishRoom();
};

// Improves the alignment m of chains a and b in place. In: m sorted
// along both chains and already trimmed, S its score (> 0), net the net value of each pair of m as left in
// kern::Scratch::f by the trim; all three are replaced together on each accepted pass, and the new list is trimmed with
// k.bar. Does nothing if m has fewer than 8 pairs, net is shorter than m or S is not positive. in_a and
// in_b are bit masks indexed by unit of each chain's tree; a cell whose two residues lie in deepest units with no
// common bit is heavily penalised, except cells already in m. There is no such restriction if either pointer is null or
// if the two entries 0 share a bit. passes is the most passes to run.
void polish(const flat::Chain& a, const flat::Chain& b, kern::Pairs& m, float& S, std::vector<float>& net,
            const char* in_a, const char* in_b, int passes, const PolishKnobs& k, PolishRoom& room);
}  // namespace qa

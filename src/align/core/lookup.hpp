// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Secondary-structure elements: helices and strands, cut from the DSSP states.

#pragma once
#include "prep.hpp"
#include <cstdint>
#include <vector>

// How elements are cut from the DSSP states.
struct LookupKnobs {
    int min_helix = 8;     // residues; shorter helices are lengthened to this
    int min_strand = 6;    // residues; shorter strands are lengthened to this
};

// Gives per residue the state (0 loop, 1 helix, 2 strand). Residues without a DSSP record and all letters other than
// H, G, E, B are loop.
void states_of(const Chain& c, std::vector<int8_t>& state);

// Cuts runs of equal non-loop state into elements in chain order, lengthens short ones to the minimum length and drops
// those that cannot reach it. Sets type, beg and end (inclusive residue indices).
void segments_of(const std::vector<int8_t>& state, const LookupKnobs& k,
                 std::vector<Element>& out);

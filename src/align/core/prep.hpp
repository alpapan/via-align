// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Per-chain records of the core routines: a secondary-structure element and the unit tree.

#pragma once
#include "chain.hpp"
#include "score.hpp"
#include <cstdint>

// One secondary-structure segment of a chain.
struct Element {
    int8_t type;           // 1 helix, 2 strand
    int32_t beg, end;      // first and last residue index, both inclusive
};

// What is derived from one chain.
struct Prepared {
    score::TreeIndex tree;  // unit tree used for the Z-score
};

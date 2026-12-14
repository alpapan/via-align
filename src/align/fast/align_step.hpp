// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// One re-alignment step for a finished alignment, used when the written list is post-processed. Narrow header so that
// callers do not need the whole aligner interface; implemented in align.cpp.

#pragma once
#include <vector>
#include "flat.hpp"
#include "kern.hpp"
namespace qa {
// Re-aligns m once in a 32-column band around itself and trims the result. Candidate cells lie within 8 rows of an
// aligned pair and within the step_near knob of its diagonal; each is weighted by its score against the pairs of m,
// with high weights damped. If the trimmed score exceeds S, replaces m and sets net to the per-pair net scores left by
// the trim; otherwise leaves m and net unchanged. z is the pair's Z-score and S the
// score of m, which is expected to be trimmed already; nothing is done when z is below the step_from knob or m has
// fewer than 8 pairs. in_a and in_b hold one bit mask per tree unit of a and b: a cell (i, j) that is not already in m
// is allowed only if the masks of the deepest units of i and j share a bit. m must be in chain order. Uses thread-local
// work space, so it is safe to call from several threads.
void step(const flat::Chain& a, const flat::Chain& b, float z, float S, kern::Pairs& m, const char* in_a,
          const char* in_b, std::vector<float>& net);
}  // namespace qa

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// join.h: the settings and score formulas that join.cpp shares with the link step of list mode
// in lean_link.h.
// Both take them from here, so that both compute family scores from one set of numbers.

#pragma once
#include "kin.h"
#include "link.h"

// The settings of the link step, as returned by link_par().
struct Joining {
  agg::Par tree;  // settings of the family clustering (link.h)
  kin::Par kin;  // settings of the mean over partners (kin.h)
  float node, join, near, lowest;
  int knit, insert, pair, pairs;  // knit: node steps per unit of score; pair, pairs: 3 extra score digits
};

// Returns the settings of the link step.
Joining link_par();

// Score formulas of the link step; each call handles sixteen rows. own is the pair's own score; the non-const array (y,
// s) receives the result.
void link_told(const float* own, const float* e, float* y),
    link_printed(const float* own, const float* y, const float* level, float* s);
// The score of a line with this own score when one of its ends fits no node.
float link_none(float own);

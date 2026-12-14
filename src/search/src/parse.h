// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// parse.h: makes a Chain of the residues that are handed over (parse.cpp).

#pragma once
#include "stages.h"

// Fills c, in scratch arrays of the thread. Of a regular chain only CA is filled until parse_rest() (stages.h) has
// run; the residues must last until then.
void parse(Chain& c, const Handed::Chain& in);

// Counts the note of a model that is read as solved. Chain::solved lies below SOLVED.
enum { SOLVED = 5 };
void solved_note(const Chain& c);

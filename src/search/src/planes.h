// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// planes.h: compile-time sizes of the per-residue encoding that list searches use (written by enc.cpp).
// The encoded numbers of a residue are stored in planes of four numbers each.

#pragma once
// ZG: planes per residue; 8 planes = a row of 32 numbers. ZREST: constant of the match score: four times what the
// midpoints of a row add (about 255 * 255 / 2 per plane), plus half of the bits that the residue letter takes.
enum { ZG = 8, ZREST = 32512 * ZG + 68 };

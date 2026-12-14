// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Superposition of two sets of points.
#pragma once
#include <array>
#include <cstddef>
#include <vector>

using Point = std::array<double, 3>;

struct Fit {
    double turn[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    Point from = {}, to = {};   // the centres of the moved and of the fixed points
    double rmsd = 0;
    size_t pairs = 0;
    Point move(const Point& p) const;
};

// The least-squares fit that moves the points of "moved" onto those of "fixed".
Fit fit(const std::vector<Point>& fixed, const std::vector<Point>& moved);

// The fit on the largest set of pairs found that lie within "reach" Angstrom of each other.
Fit fit_core(const std::vector<Point>& fixed, const std::vector<Point>& moved, double reach);

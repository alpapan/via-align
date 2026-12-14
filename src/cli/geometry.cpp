// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "geometry.hpp"
#include <algorithm>
#include <cmath>

Point Fit::move(const Point& p) const {
    Point out;
    for (size_t d = 0; d < 3; ++d) out[d] = to[d] + turn[d][0] * (p[0] - from[0]) + turn[d][1] * (p[1] - from[1]) + turn[d][2] * (p[2] - from[2]);
    return out;
}

// The eigenvector of the largest eigenvalue of the 4 x 4 quaternion matrix (Horn 1987), by Jacobi rotations.
// Square roots and the four basic operations alone, so that all machines get the same digits.
Fit fit(const std::vector<Point>& fixed, const std::vector<Point>& moved) {
    Fit f;
    f.pairs = fixed.size();
    const double n = double(fixed.size());
    double r[3][3] = {}, squares = 0;
    for (size_t k = 0; k < fixed.size(); ++k) for (size_t d = 0; d < 3; ++d) { f.to[d] += fixed[k][d] / n; f.from[d] += moved[k][d] / n; }
    for (size_t k = 0; k < fixed.size(); ++k)
        for (size_t d = 0; d < 3; ++d) {
            const double a = moved[k][d] - f.from[d], b = fixed[k][d] - f.to[d];
            squares += a * a + b * b;
            for (size_t e = 0; e < 3; ++e) r[d][e] += a * (fixed[k][e] - f.to[e]);
        }
    double m[4][4] = {{r[0][0] + r[1][1] + r[2][2], r[1][2] - r[2][1], r[2][0] - r[0][2], r[0][1] - r[1][0]},
                      {0, r[0][0] - r[1][1] - r[2][2], r[0][1] + r[1][0], r[2][0] + r[0][2]},
                      {0, 0, r[1][1] - r[0][0] - r[2][2], r[1][2] + r[2][1]},
                      {0, 0, 0, r[2][2] - r[0][0] - r[1][1]}};
    double v[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    for (int i = 0; i < 4; ++i) for (int j = 0; j < i; ++j) m[i][j] = m[j][i];
    for (int sweep = 0, turns = 1; turns && sweep < 30; ++sweep) {
        turns = 0;
        for (int p = 0; p < 3; ++p) for (int q = p + 1; q < 4; ++q) {
            if (std::fabs(m[p][q]) <= 1e-12 * squares) continue;
            ++turns;
            const double x = (m[q][q] - m[p][p]) / (2 * m[p][q]), t = (x < 0 ? -1 : 1) / (std::fabs(x) + std::sqrt(x * x + 1)), c = 1 / std::sqrt(t * t + 1), s = t * c;
            const auto columns = [&](double (&a)[4][4]) { for (auto& row : a) { const double y = row[p], z = row[q]; row[p] = c * y - s * z; row[q] = s * y + c * z; } };
            columns(m);
            columns(v);
            for (int k = 0; k < 4; ++k) { const double y = m[p][k], z = m[q][k]; m[p][k] = c * y - s * z; m[q][k] = s * y + c * z; }
        }
    }
    int top = 0;
    for (int k = 1; k < 4; ++k) if (m[k][k] > m[top][top]) top = k;
    const double w = v[0][top], x = v[1][top], y = v[2][top], z = v[3][top];
    const double turn[3][3] = {{w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)},
                               {2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)},
                               {2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z}};
    std::copy(&turn[0][0], &turn[0][0] + 9, &f.turn[0][0]);
    f.rmsd = n ? std::sqrt(std::max(0.0, (squares - 2 * m[top][top]) / n)) : 0;
    return f;
}

Fit fit_core(const std::vector<Point>& fixed, const std::vector<Point>& moved, double reach) {
    const size_t n = fixed.size();
    Fit best = fit(fixed, moved);
    size_t most = 0;
    // Starts from all pairs and from windows of a half, a quarter ... of them, and refits on the pairs within reach until the set stays.
    for (size_t window = n; window >= std::min<size_t>(n, 6) && window >= 3; window /= 2)
        for (size_t from = 0; from + window <= n; from += std::max<size_t>(1, window / 2)) {
            std::vector<size_t> set, next;
            for (size_t k = from; k < from + window; ++k) set.push_back(k);
            for (int round = 0; round < 20 && set.size() >= 3; ++round, set.swap(next)) {
                std::vector<Point> a, b;
                for (size_t k : set) { a.push_back(fixed[k]); b.push_back(moved[k]); }
                const Fit f = fit(a, b);
                next.clear();
                for (size_t k = 0; k < n; ++k) {
                    const Point p = f.move(moved[k]);
                    const double dx = p[0] - fixed[k][0], dy = p[1] - fixed[k][1], dz = p[2] - fixed[k][2];
                    if (dx * dx + dy * dy + dz * dz <= reach * reach) next.push_back(k);
                }
                if (next != set) continue;
                if (set.size() > most) { most = set.size(); best = f; }
                break;
            }
        }
    return best;
}

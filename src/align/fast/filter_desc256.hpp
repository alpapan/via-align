// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The feature vector that describes one residue's surroundings. Included only by
// filter_desc.cpp, inside its anonymous namespace; uses the constants and tables defined there. Assumes TERMS == 8 (one
// __m256 per accumulator cell) and SHELLS == 4 (shell_w[0] to shell_w[3] are loaded into one register).

// Writes the FEATURES floats of residue i to o. P holds x, y, z as three 32-byte aligned arrays of S floats, padded
// past c.n with far-away points; fr holds the nine frame components with the same stride; near is scratch.
void one_256(const flat::Chain& c, int i, const float* P, const float* fr, size_t S, float* o,
             std::vector<int32_t>& near) {
    auto B = [](float v) { return _mm256_set1_ps(v); };  // broadcast a scalar to all 8 lanes
    float f[9];
    for (int k = 0; k < 9; ++k) f[k] = fr[k * S + i];
    const float *X = P, *Y = P + S, *Z = P + 2 * S;
    // far is the squared cutoff per lane: j advances by 8, so odd lanes are odd residue numbers, which are kept only
    // within the shorter thin2 radius.
    const __m256 xi = B(X[i]), yi = B(Y[i]), zi = B(Z[i]), far = _mm256_blend_ps(B(reach2), B(thin2), 0xAA),
                 tiny = B(1e-4f);
    near.resize(size_t(c.n) + 16);
    int n = 0;
    // Collect the neighbours within the cutoff, 8 candidates at a time. Padding points fail the distance check, so the
    // last block needs no mask.
    for (int j = 0; j < c.n; j += 8) {
        const __m256 dx = _mm256_load_ps(X + j) - xi, dy = _mm256_load_ps(Y + j) - yi, dz = _mm256_load_ps(Z + j) - zi;
        for (unsigned m =
                 unsigned(_mm256_movemask_ps(_mm256_cmp_ps(dx * dx + dy * dy + dz * dz + tiny, far, _CMP_LT_OQ)));
             m; m &= m - 1) {
            const int q = j + __builtin_ctz(m);
            near[size_t(n)] = q;
            n += std::abs(q - i) >= APART;  // branch-free: slot is reused if too close in sequence
        }
    }

    // Pad the list with a valid index so that the last group of 8 gathers from safe addresses.
    for (int l = 0; l < 8; ++l) near[size_t(n + l)] = i;
    // One cell of TERMS floats per side, state and shell. The extra cell takes the write to shell k + 1 from the very
    // last cell.
    alignas(32) float acc[(SIDES * STATES * SHELLS + 1) * TERMS] = {}, w0[8], w1[8];
    alignas(32) int32_t at[8];
    int buried = 0, above = 0;  // neighbours within sqrt(BURIED2), and those with uz > 0
    // Shell weights as an in-register lookup table. Index SHELLS reads 0, so spill into the next block of cells adds
    // nothing.
    const __m256 sw = _mm256_setr_ps(shell_w[0], shell_w[1], shell_w[2], shell_w[3], 0, 0, 0, 0);
    // Process the neighbours 8 at a time, one neighbour per lane.
    for (int p = 0; p < n; p += 8) {
        const int left = std::min(8, n - p);
        const unsigned live = (1u << left) - 1;  // bit mask of lanes that hold real neighbours
        const __m256i j = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&near[size_t(p)])),
                      sp = _mm256_sub_epi32(j, _mm256_set1_epi32(i));
        const __m256 dx = _mm256_i32gather_ps(X, j, 4) - xi, dy = _mm256_i32gather_ps(Y, j, 4) - yi,
                     dz = _mm256_i32gather_ps(Z, j, 4) - zi, a = _mm256_i32gather_ps(fr + 3 * S, j, 4),
                     b = _mm256_i32gather_ps(fr + 4 * S, j, 4), g = _mm256_i32gather_ps(fr + 5 * S, j, 4);
        // ux, uz: unit direction to the neighbour in the frame of residue i. tx, ty, tz: the neighbour's chain tangent
        // in the same frame.
        const __m256 d2 = dx * dx + dy * dy + dz * dz + tiny, id = B(1.0f) / _mm256_sqrt_ps(d2),
                     ux = (B(f[0]) * dx + B(f[1]) * dy + B(f[2]) * dz) * id,
                     uz = (B(f[6]) * dx + B(f[7]) * dy + B(f[8]) * dz) * id;
        const __m256 tx = B(f[0]) * a + B(f[1]) * b + B(f[2]) * g, ty = B(f[3]) * a + B(f[4]) * b + B(f[5]) * g,
                     tz = B(f[6]) * a + B(f[7]) * b + B(f[8]) * g, two = _mm256_cmp_ps(d2, B(thin2), _CMP_GE_OQ);
        // Even-numbered neighbours beyond thin2 count twice, to stand in for the odd ones that were skipped there.
        const unsigned in = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(d2, B(BURIED2), _CMP_LT_OQ))) & live,
                       up = unsigned(_mm256_movemask_ps(_mm256_cmp_ps(uz, B(0.0f), _CMP_GT_OQ))) & in,
                       twice = unsigned(_mm256_movemask_ps(two));
        buried += __builtin_popcount(in) + __builtin_popcount(in & twice);
        above += __builtin_popcount(up) + __builtin_popcount(up & twice);
        // Vector form of log2_quick(): exponent bits plus a cubic in the mantissa. u is the fractional shell number on
        // the logarithmic distance scale.
        const __m256i bits = _mm256_castps_si256(d2 * B(1.0f / (R0 * R0)));
        const __m256 m = _mm256_castsi256_ps(_mm256_or_si256(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFF)),
                                                             _mm256_set1_epi32(0x3F800000))) -
                         B(1.0f);
        __m256 u = (_mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(bits, 23), _mm256_set1_epi32(127))) +
                    m * (B(1.4234855f) + m * (B(-0.5877338f) + m * B(0.1655588f)))) *
                   B(per_log2);
        u = _mm256_min_ps(_mm256_max_ps(u, B(0.0f)), B(SHELLS - 1e-3f));
        const __m256i k = _mm256_cvttps_epi32(u);
        const __m256 fq = u - _mm256_cvtepi32_ps(k);
        // Weight W_NEAR for neighbours within NEAR residues along the chain, 1 otherwise.
        __m256 w = _mm256_blendv_ps(
            B(W_NEAR), B(1.0f), _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_abs_epi32(sp), _mm256_set1_epi32(NEAR))));
        w = w + _mm256_and_ps(w, two);  // doubles w where the mask two is set
        // Split each contribution linearly between shells k and k + 1.
        _mm256_store_ps(w0, w * (B(1.0f) - fq) * _mm256_permutevar8x32_ps(sw, k));
        _mm256_store_ps(w1, w * fq * _mm256_permutevar8x32_ps(sw, _mm256_add_epi32(k, _mm256_set1_epi32(1))));
        // Cell index without the state part: shell number, plus an offset for neighbours later in the chain.
        _mm256_store_si256(reinterpret_cast<__m256i*>(at),
                           _mm256_add_epi32(k, _mm256_and_si256(_mm256_cmpgt_epi32(sp, _mm256_setzero_si256()),
                                                                _mm256_set1_epi32(STATES * SHELLS))));
        const __m256 t[8] = {B(W1) * ux,       B(W1) * uz,       B(WT) * ty,       B(WT) * tz,
                             B(WTU) * ty * ux, B(WTU) * tx * uz, B(WZX) * tz * ux, B(WXX) * tx * ux};
        // 8x8 transpose: t[s] holds term s of 8 neighbours, row[r] holds the 8 terms of neighbour r.
        __m256 h[8], e[8], row[8];
        for (int x = 0; x < 4; ++x) {
            h[2 * x] = _mm256_unpacklo_ps(t[2 * x], t[2 * x + 1]);
            h[2 * x + 1] = _mm256_unpackhi_ps(t[2 * x], t[2 * x + 1]);
        }
        for (int x = 0; x < 2; ++x) {
            e[4 * x] = _mm256_shuffle_ps(h[4 * x], h[4 * x + 2], 0x44);
            e[4 * x + 1] = _mm256_shuffle_ps(h[4 * x], h[4 * x + 2], 0xEE);
            e[4 * x + 2] = _mm256_shuffle_ps(h[4 * x + 1], h[4 * x + 3], 0x44);
            e[4 * x + 3] = _mm256_shuffle_ps(h[4 * x + 1], h[4 * x + 3], 0xEE);
        }
        for (int q = 0; q < 4; ++q) {
            row[q] = _mm256_permute2f128_ps(e[q], e[4 + q], 0x20);
            row[4 + q] = _mm256_permute2f128_ps(e[q], e[4 + q], 0x31);
        }
        // Scatter one neighbour at a time, because several lanes may hit the same cell.
        for (int r = 0; r < left; ++r) {
            float* s = acc + (at[r] + (c.state[size_t(near[size_t(p + r)])] != 1) * SHELLS) * TERMS;
            _mm256_store_ps(s, _mm256_load_ps(s) + B(w0[r]) * row[r]);
            _mm256_store_ps(s + TERMS, _mm256_load_ps(s + TERMS) + B(w1[r]) * row[r]);
        }
    }

    // Signed square root of every sum: strip the sign bit, take the root, put the sign back.
    for (int k = 0; k < SIDES * STATES * SHELLS; ++k) {
        const __m256 v = _mm256_load_ps(acc + k * TERMS), sign = _mm256_and_ps(v, B(-0.0f));
        _mm256_storeu_ps(o + k * TERMS, _mm256_or_ps(_mm256_sqrt_ps(_mm256_xor_ps(v, sign)), sign));
    }
    local_terms(c, i, f, float(buried), float(above), o + FEATURES - LOCAL);
}

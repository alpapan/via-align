// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Storage for the result table: one Pair record per unordered pair of chains, with each alignment
// packed as runs of consecutive residue pairs in per-thread arenas.

#include <stddef.h>
#include <stdint.h>
#include "q.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace q {
// Smallest arena block, counted in Run records.
constexpr size_t BLOCK = 1 << 14;

void Table::init(size_t n, unsigned threads) {
    n_ = n;
    pair.assign(n >= 2 ? n * (n - 1) / 2 : 0, Pair());
    arena_.assign(threads, Arena());
}

// Frees all arena blocks; every Pair::run pointer into them becomes invalid.
Table::~Table() {
    for (Arena& a : arena_)
        for (Run* b : a.blocks) delete[] b;
}

// Packs r.m into runs and stores the result in the lower-index-first orientation. Each thread writes only to its own
// arena, so calls with distinct thread numbers and distinct pairs need no lock.
void Table::put(unsigned thread, size_t x, size_t y, const Aligned& r, int level) {
    const bool sw = x > y;
    Pair& p = at(x, y);
    const Pairs& m = r.m;
    Arena& a = arena_[thread];
    const size_t L = m.size();
    // start[k] is the index in m where run k begins; one extra slot holds the end sentinel L.
    if (a.start.size() < L + 1) a.start.resize(L + 1);
    uint32_t* start = a.start.data();
    size_t runs = L > 0;
    bool falls = false;
    start[0] = 0;
    // Branch-free run detection: the slot is always written and kept only when i breaks the diagonal.
    for (size_t i = 1; i < L; ++i) {
        const int32_t u = m[i].first - m[i - 1].first, v = m[i].second - m[i - 1].second;
        start[runs] = uint32_t(i);
        runs += (u != 1) | (v != 1);
        falls |= (u <= 0) | (v <= 0);  // set when residue order is not strictly rising
    }
    start[runs] = uint32_t(L);
    // Rejected input leaves the stored record untouched: values that do not fit the 16-bit Run fields, lists out of
    // order, non-finite scores.
    if (runs > 65535 || (runs && std::max(m.back().first, m.back().second) >= 65535)) return;
    if (falls) return;
    if (!std::isfinite(r.z) || !std::isfinite(r.S)) return;
    // Opens a fresh block when the current one lacks room. The runs of one pair are always contiguous, and the space of
    // a replaced alignment is not reused.
    if (a.used + runs > a.room) {
        a.room = std::max(BLOCK, runs);
        a.blocks.push_back(new Run[a.room]);
        a.used = 0;
    }
    Run* o = runs ? a.blocks.back() + a.used : nullptr;  // an empty alignment stores no runs
    a.used += runs;
    p.run = o;
    p.runs = uint16_t(runs);
    for (size_t k = 0; k < runs; ++k) {
        const auto& e = m[start[k]];
        o[k] = {uint16_t(sw ? e.second : e.first), uint16_t(sw ? e.first : e.second),
                uint16_t(start[k + 1] - start[k])};
    }
    p.z = r.z;
    p.S = r.S;
    p.S_units = r.S_units;
    p.level = uint8_t(level);
    p.unit_a = int16_t(sw ? r.unit_b : r.unit_a);
    p.unit_b = int16_t(sw ? r.unit_a : r.unit_b);
}

// Expands the stored runs into a list of residue pairs; swapped exchanges the two chains. Stored lists rise in both
// chains, so the exchanged list is in order too.
void Table::alignment(const Pair& p, bool swapped, Pairs& out) {
    size_t n = 0;
    for (int k = 0; k < p.runs; ++k) n += size_t(p.run[k].n);
    // lay_run writes four pairs at a time and may overrun a run by up to three, so spare room is added and cut off at
    // the end.
    out.resize(n + 4);
    n = 0;
    for (int k = 0; k < p.runs; ++k) {
        const Run& r = p.run[k];
        lay_run(out.data() + n, swapped ? r.b : r.a, swapped ? r.a : r.b, r.n);
        n += size_t(r.n);
    }
    out.resize(n);
}

}  // namespace q

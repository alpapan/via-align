// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Shared types of the aligner: one alignment result (Aligned), the stored record of a chain pair (Pair) and
// the triangular table of all pairs (Table), with alignments packed as runs of consecutive residue pairs. Residue
// indices are 0-based positions in a Chain; stored runs hold them in 16 bits, so they must stay below 65535.

#pragma once
#include <stddef.h>
#include "flat.hpp"
#include "score.hpp"
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace q {
using Chain = flat::Chain;

// List of aligned residue pairs (0-based index in the first chain, in the second chain), strictly rising in both.
using Pairs = score::Pairs;

// Fixed orientation of a pair for the aligner: the shorter chain goes first, ties are settled by the smaller key.
inline bool goes_first(const Chain& x, const Chain& y) { return x.n != y.n ? x.n < y.n : x.key <= y.key; }

// Result of aligning one pair of chains, in the orientation of the call. The cleared state is the empty alignment with
// z = -2.
struct Aligned {
    Pairs m;
    float S = 0, z = -2, S_units = 0;  // S of all pairs, best Z, S inside the best units
    int unit_a = 0, unit_b = 0;        // units that give z, as original tree node numbers
    void clear() {
        m.clear();
        S = S_units = 0;
        z = -2;
        unit_a = unit_b = 0;
    }
};

// Writes the n pairs (a,b), (a+1,b+1) and so on at o. It stores four pairs per step, so up to three pairs past o + n
// are overwritten and the buffer needs that spare room.
inline void lay_run(std::pair<int32_t, int32_t>* o, int32_t a, int32_t b, int n) {
    // One 32-byte vector holds four consecutive pairs; memcpy makes the store safe for unaligned o.
    typedef int32_t eight __attribute__((vector_size(32)));
    const eight step = {0, 0, 1, 1, 2, 2, 3, 3};
    eight v = eight{a, b, a, b, a, b, a, b} + step;
    for (int d = 0; d < n; d += 4, v += 4) std::memcpy(static_cast<void*>(o + d), &v, 32);
}

// Packed piece of a stored alignment: n consecutive pairs that start at residue a of the first and b of the second
// chain.
struct Run {
    uint16_t a, b, n;
};

// Stored record of one chain pair (i, j) with i < j; a refers to chain i and b to chain j.
struct Pair {
    float prior = 0;                   // filter's score before alignment; larger = more alike
    float z = -2, S = 0, S_units = 0;  // same meaning as in Aligned
    const Run* run = nullptr;          // stored alignment, owned by the Table; null if empty
    uint16_t runs = 0;                 // number of runs; 0 means no alignment
    int16_t unit_a = 0, unit_b = 0;    // units that give z, as original tree node numbers
    uint8_t level = 0;                 // 0: nothing aligned; else effort given to put()
};

// All unordered pairs of n chains in one upper-triangular array, plus the memory of their runs. Stored runs are never
// overwritten or freed before the table is destroyed, so a copy of a Pair taken earlier stays readable after the pair
// is replaced.
class Table {
public:
    std::vector<Pair> pair;  // row-major over i < j, n * (n - 1) / 2 entries
    // Sizes the table for n chains with default records and makes one run arena for each of the given threads.
    void init(size_t n, unsigned threads);

    // Position of pair (i, j) in the array, in either order. Requires i != j.
    size_t index(size_t i, size_t j) const {
        if (i > j) std::swap(i, j);
        return i * (2 * n_ - i - 1) / 2 + (j - i - 1);
    }
    Pair& at(size_t i, size_t j) { return pair[index(i, j)]; }
    const Pair& at(size_t i, size_t j) const { return pair[index(i, j)]; }

    // Stores r, given in the orientation (x, y), as the record of that pair, swapping sides if x > y; prior is
    // kept. The call leaves the record unchanged if r.m is not strictly rising in both chains, an index is 65535 or
    // more, there are more than 65535 runs, or z or S is not finite. Each thread must pass its own thread number, and
    // no two threads may write the same pair at once.
    void put(unsigned thread, size_t x, size_t y, const Aligned& r, int level);
    // Expands the runs of p into out, replacing its content; swapped puts chain j's residues in the first member.
    static void alignment(const Pair& p, bool swapped, Pairs& out);
    ~Table();

private:
    size_t n_ = 0;
    // Per-thread bump allocator for runs, so that put() needs no lock.
    struct Arena {
        std::vector<Run*> blocks;     // owned arrays; the last one is being filled
        std::vector<uint32_t> start;  // scratch of put(): first pair of each run
        size_t used = 0, room = 0;    // runs taken from, and capacity of, the last block
        char pad[64];                 // keeps threads' arenas off a shared cache line
    };
    std::vector<Arena> arena_;
};

}  // namespace q

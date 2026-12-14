// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Interface of the SIMD pair aligner: effort plans, tuning knobs, per-chain data and the two entry points. An alignment
// is a list of residue index pairs (first chain, second chain) that rises along both chains. knobs is a global: fill it
// before any thread calls align() or refine().

#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vector>
#include "kern.hpp"
#include "q.hpp"
#include <cstdlib>

namespace qa {
using q::Pairs;

// How much work one call of align() or refine() spends. A "start" is a first rough alignment; a "full" pass searches
// the whole matrix, a "band" pass only a 32-column window around the current list.
struct Plan {
    int frames = 3;                 // most starts taken from the frame search; 0 = none
    int full = 1;                   // full passes on a frame start
    int hints = 99;                 // most caller hints tried as starts
    int hint_full = 1;              // full passes on a hint start
    int band = 2;                   // band passes on each start
    int anchors = 16, sample = 32;  // band-pass anchors, sampled pairs for starts; held to 4..64
    int best = 0, per_a = 0;        // frame pairs examined, frames of A per element; 0: Knobs
    int keep = 1;                   // distinct starts that are carried to the end
    int grow = 3;                   // most full passes that try to lengthen the list
    int settle = 1;                 // band passes after growth
    int last = 2;                   // closing band passes with anchors_last
    int held = 0;                   // gap-free runs this long stay fixed in growth; 0 = off
    float enough = 99;              // no more starts once a quick Z reaches this
    float stop1 = -9, stop2 = -9;   // give up under this Z: after starts, after settling
};

// Tuning values shared by all plans, read from the options q_align_NAME. An "anchor" is an aligned pair whose distances
// to other residues give the cell scores of a pass.
struct Knobs {
    int open = 14;                        // gap-open cost of a full pass, in cell score units
    float reach1 = 0.35f, reach2 = 0.2f;  // least nearness to anchors in a full pass: starts, growth
    float far = 30;                       // distance (Angstrom) at which nearness ends
    int anchors_grow = 8;                 // anchors of a full pass in growth
    // per_anchor: use at least one anchor per this many pairs (at most 64). long_from: lists this long cap the nearness
    // bar at reach2. Both must be set above 0; the preset does so.
    int per_anchor = 0, long_from = 0;
    float step_from = 99, step_top = 2.5f;    // step(): least Z to run; soft cap on a cell weight
    int step_near = 2;                        // step(): columns tried each side of the list
    float grow_by = 1.1f;                     // growth stops when the length gains less than this factor
    int beyond = 60;                          // rows a band pass adds past each end of the list
    int beyond_start = 60, beyond_last = 60;  // the same for starts and for the closing passes
    // Sampled pairs after the start phase; anchors of a full pass on a start, of a settling band pass, and of a closing
    // band pass. All held to 4..64.
    int sample = 32, anchors_full = 8, anchors = 24, anchors_last = 48;
    float twin = 0.5f;                 // lists sharing more than this share are duplicates
    int full_step = 2, grow_step = 1;  // 1 = all rows, 2 = every second row: starts, growth
    float same = 2.0f;                 // fraction of pairs unchanged that ends band passes
    // From here to norm_cap: knobs of the frame search.
    float limit = 12, reach = 22, xs = 5, ys = 0.5f, r0 = 20, ds = 24, sigma = 5;
    // best, per_a: used when the plan has 0; per_b <= 100.
    int match = 45, first = 40, per_a = 3, per_b = 6, longest = 10, best = 24, arm = 3;
    int over = 0, link = 0, step = 20;
    int miss = 0;  // penalty per residue of an unmatched element; 0 = none
    // norm2: unit factor = mean_score(size)^(-norm2 / 2).
    float overlap = 0.5f, norm1 = 1.0f, norm2 = 0.7f, norm_cap = 150;
    // For held runs: pairs at each run end that stay free; a gap between runs is searched again only if its larger side
    // exceeds held_small and its smaller side has at least 2 * held_end + held_least residues.
    int held_end = 3, held_small = 24, held_least = 4;
    float coarse_under = -99;  // under this Z growth uses every second row; -99 = off
    float sure = 99;           // from this Z on the stop2 check is skipped
    float settled = 2;         // unchanged fraction after settling that skips closing passes
    Plan plan[6];              // by level; 1..5 come from q_align_LEVEL_NAME
};
extern Knobs knobs;

// Forces the values in knobs into their legal ranges. Call it after changing knobs by hand.
void set_up();

// Fills knobs from the options, then calls set_up().
void set_up_from_options();

// Scratch array aligned to 64 bytes that only grows. Elements are never initialised or constructed, so T must be a
// plain type.
template <class T>
struct Buf {
    T* p = nullptr;
    size_t n = 0;
    Buf() = default;
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : p(o.p), n(o.n) {
        o.p = nullptr;
        o.n = 0;
    }
    ~Buf() { std::free(p); }

    // Returns room for at least k elements. Growing discards the contents and invalidates earlier pointers; without
    // exact it adds spare room. Aborts when memory runs out.
    T* need(size_t k, bool exact = false) {
        if (k > n) {
            std::free(p);
            n = exact ? k : k + k / 2 + 64;
            p = static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64));
            if (!p) std::abort();
        }
        return p;
    }
};

// One entry of a chain's table for the frame search, which finds starts from the layout of secondary-structure
// elements. Filled by prepare().
struct Frame {
    alignas(64) uint8_t e[128];  // 16 slots x 8 bytes: place 3, direction 3, type/side, 0
    uint8_t w[16];
    int16_t a, ra, k, rank;
    float norm;
    uint32_t back;    // 2 bits per slot, see AChain::element
    int16_t res[16];  // one residue index per slot
};

// A chain as the aligner sees it. Filled by prepare(), read-only afterwards, so it can be shared between threads.
struct AChain {
    int n = 0;                    // residues
    const q::Chain* c = nullptr;  // not owned; must outlive this object
    std::vector<int16_t> el;      // last element holding the residue; 0 outside elements
    // Index of the secondary-structure element in slot s of frame f: the element of the slot's residue minus the slot's
    // 2-bit offset.
    int16_t element(const Frame& f, int s) const { return int16_t(el[size_t(f.res[s])] - int(f.back >> (2 * s) & 3)); }
    std::vector<uint8_t> rank;  // per frame: Frame::rank, plus 128 if over 8 elements
    Buf<Frame> frame;
    Buf<uint64_t> second;  // 8-byte entry of each frame's second element
    // Frames led by a helix are [from[0], from[1]), frames led by a strand [from[1], from[2]); from[2] is the number of
    // frames.
    int from[3] = {0, 0, 0}, second_at[2] = {0, 0};
    std::vector<int16_t> beg, end;  // first and last residue of each element
    std::vector<uint32_t> in;       // per element: bit u set if it lies in unit u < 32
    std::vector<float> unit;        // [u] size of unit u, [32 + u] its score factor
    kern::Tree tree;                // unit tree; points into *c
};

// Fills a from c and keeps a pointer to c. With frames off, or for chains of 32000 residues or more, only n, c and tree
// are set; pass frames = false only for chains used with refine() or with align() under Plan::frames 0.
void prepare(const q::Chain& c, AChain& a, bool frames = true);

struct Work;

// Working memory of the aligner, reused between calls. Each thread needs its own. count[10] is computed from the input
// alone, not timed, so it is the same on every machine; the schedule's budget reads it.
struct Scratch {
    Work* w;
    Scratch();
    ~Scratch();
    Scratch(const Scratch&) = delete;
    long count[12] = {0};  // [9] frame pairs tested, [10] modelled work in clock ticks
};

// Aligns A and B from scratch; callers pass the chains in the order given by q::goes_first (the shorter as A). Starts
// come from the caller's hints, which are rising lists and may be absent, and from the frame search;
// each is improved by repeated passes (a "climb"), and the best by Z is returned in out as the whole
// alignment. Starts that share more than Knobs::twin of their pairs with *known are
// skipped. out stays empty (z = -2) if a chain has fewer than 4 residues or no start is usable.
void align(const AChain& A, const AChain& B, const Plan& p, const Pairs* hints, int n_hints, Scratch& s,
           q::Aligned& out, const Pairs* known = nullptr);

// Improves the given alignment m with the growth, settling and closing passes of plan p and returns the scored result
// in out. z is the Z already known for m; it steers the coarse_under and sure checks.
void refine(const AChain& A, const AChain& B, const Pairs& m, const Plan& p, Scratch& s, q::Aligned& out, float z);
}  // namespace qa

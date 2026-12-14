// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Residue-surroundings filter: turns each residue's surroundings into 16 bytes, scores all chain pairs by a local
// alignment of these bytes (look, priors) and traces alignment paths that seed the aligner. Score units are natural-log
// odds; integer scores count 1/36 of a unit. set_up() must run before any other call.
// Reference: the outline (describe each residue's surroundings, score residues by their descriptions, align locally)
// follows the Foldseek (van Kempen et al., Nat. Biotechnol. 2024) and Reseek (Edgar, Bioinformatics 2024) papers.

#pragma once
#include <stddef.h>
#include "flat.hpp"
#include <cstdint>
#include <cstdlib>
#include <new>
#include <utility>
#include <vector>

namespace qf {
// Descriptor shape. Neighbours are binned by SIDES (before or after in sequence), STATES (secondary-structure state 1
// or not) and SHELLS (distance), with TERMS orientation sums per bin, plus LOCAL terms of the nearby backbone. COMPS
// components remain after the linear projection; REFS reference descriptors serve the dense correction; RING (a power
// of two) is the number of past columns look keeps per row.
constexpr int SIDES = 2, STATES = 2, SHELLS = 4, TERMS = 8, LOCAL = 32,
              FEATURES = SIDES * STATES * SHELLS * TERMS + LOCAL, COMPS = 15, REFS = 128, RING = 8;

// Tunable values of the filter, read from the options q_filter_* (all but trace_step). Costs are in score units; one
// unit is 36 integer units.
struct Knobs {
    float noise = 0.6f;                // noise variance as a share of the last component's
    float most_like = 0.8f;            // cap on the correlation assumed per component
    float offset = 1.0f;               // subtracted from every cell score, score units
    int step = 4;                      // 1 to 4; look takes one residue per run of step as a row
    float pick = 0.15f;                // weight of its self score in the choice
    float dense = 0.5f;                // weight of the penalty for commonplace descriptors
    float thin = 12.0f;                // A; beyond: every second neighbour, counted twice
    float open = 5.0f, extend = 0.4f;  // gap costs of look, score units
    int trace_step = 2;                // residue step of trace; the striped fill is built for 2
    // Gap costs of trace; trace_add: added to every cell.
    float trace_open = 7.0f, trace_extend = 0.5f, trace_add = 0.0f;
    float other_share = 0.3f;  // share of best score a further path must add in new cells
    int trace_room = 1500000;  // bytes; bigger matrices are kept in parts and recomputed
};

// The one set of knobs. Change it only before set_up(); worker threads read it without locks.
extern Knobs knobs;

// Derives the projection, clipping and reference tables from knobs. Call once, single-threaded, before prepare.
void set_up();

// Reads the q_filter_* options into knobs, then calls set_up().
void set_up_from_options();

// Owned byte buffer aligned to 64 bytes, for SIMD loads and stores. Movable by construction only; contents are lost
// whenever it reallocates.
struct Block {
    uint8_t* p = nullptr;
    size_t room = 0;  // bytes allocated, a multiple of 64
    Block() = default;
    Block(const Block&) = delete;
    Block& operator=(const Block&) = delete;
    Block(Block&& o) noexcept : p(o.p), room(o.room) {
        o.p = nullptr;
        o.room = 0;
    }
    ~Block() { std::free(p); }

    // Reallocates to n bytes plus at least 64 bytes of padding, without growth slack. Does not check for failure: p is
    // null if the allocation fails.
    void exactly(size_t n) {
        std::free(p);
        room = (n + 127) / 64 * 64;
        p = static_cast<uint8_t*>(std::aligned_alloc(64, room));
    }

    // Makes sure at least n bytes are there; a call that fits in room changes nothing, so only the n bytes asked for
    // may be relied on. Grows with 25% slack; on failure throws std::bad_alloc and leaves the block empty.
    void need(size_t n) {
        if (n > room) {
            std::free(p);
            room = (n + n / 4 + 127) / 64 * 64;
            p = static_cast<uint8_t*>(std::aligned_alloc(64, room));
            if (!p) {
                room = 0;
                throw std::bad_alloc();
            }
        }
    }
};

// One chain as the filter sees it. The score of residue i of one chain against j of another is start[j] plus the dot
// product of row bytes of i with col bytes of j, in 1/36 units.
struct FChain {
    int n = 0;                   // residues
    std::vector<uint8_t> row;    // 16 per residue: components + 64; [15]: own term / 4 + 220
    std::vector<int8_t> col;     // 16 per residue: signed components, [15] = 4
    std::vector<int32_t> start;  // per residue: own term, cancels the row biases
    Block lanes;                 // col and start in SIMD order, from lay_columns
    int stripes = 0;             // blocks of the striped layout; 0: columns in order
    std::vector<int32_t> at;     // striped only: slot in lanes of column j
    // Striped layout only, where lane l of slot group x holds column l * stripes + x. next[x]: bit l is set if lane l's
    // column in group x falls in a later block of 32 consecutive columns than its column in group x & ~31.
    std::vector<uint32_t> next;
    int rows = 0;                 // residues picked as rows for look
    std::vector<uint8_t> picked;  // row bytes of the picked residues, 16 each
    // place[r] is the residue index of picked row r, ascending. back[phase * rows + r], with phase = column & (RING -
    // 1), is the byte offset in look's state (64 bytes per entry) of the diagonal predecessor of row r.
    std::vector<int32_t> place, back;
};

// Working memory of prepare; one per thread, reusable across chains.
struct PrepScratch {
    Block a, f;
    std::vector<float> frame, merit;
    std::vector<int32_t> near;
};

// Fills n, row, col, start, rows, picked, place and back of f from the C-alpha trace and states of c. Does not build
// lanes; see lay_columns.
void prepare(const flat::Chain& c, FChain& f, PrepScratch& s);

// Best local alignment score of every pair i < j (picked rows of i against all columns of j), in 1/36 units, at raw[i *
// (2N - i - 1) / 2 + j - i - 1]. If given, end gets the residue of j where the best score is reached, or 65535 (not
// known) when the score exceeds 21000. f must be sorted by falling n and must not have been through after_look.
void look(const std::vector<FChain>& f, unsigned threads, float* raw, uint16_t* end = nullptr);

// Builds the FChain of a part of a chain, ready for look: list holds n ascending residue indexes of whole, and the
// descriptors stay those computed in the whole chain. Keeps the picked rows of whole that fall in the part and adds
// rows so that none are RING or more residues apart. Needs only row and place of whole; does not build lanes.
void slice(const FChain& whole, const int32_t* list, int n, FChain& out);

// Similarity of residue i of A and residue j of B in score units. Reads only row, so it stays valid after after_look.
float cell_score(const FChain& A, int i, const FChain& B, int j);

// Builds lanes, and the striped fields unless the chain is too long, from col and start. Padding columns get
// start -8000 so that they never score.
void lay_columns(FChain& f);

// Frees what only look needs (picked, back), calls lay_columns on every chain and then frees col and start.
void after_look(std::vector<FChain>& f);

// Copies the raw look scores to prior, same indexing.
void priors(const std::vector<FChain>& f, const float* raw, float* prior);

// One alignment path found by trace.
struct Path {
    int score = 0;
    std::vector<std::pair<int32_t, int32_t>> m;  // aligned residues (index in A, index in B), ascending
};

// Working memory and search state of trace and trace_more; one per thread.
struct TraceScratch {
    Block T, G, C, kept, tile;
    int part = 0, from = 0, add = 0;
    std::vector<int32_t> mark, tiles;
    std::vector<std::pair<int32_t, int32_t>> cells;
    int m = 0, open = 0, ext = 0, shift = 0, found = 0, marks = 0, best = 0, tries = 0, first = 0;
};

// Finds the best alignment path and up to most - 1 further ones, writes them best first to out from index 0 (out keeps
// its memory) and returns how many. A supplies the rows (pass the shorter chain; only its first upto residues are
// used), B the columns as laid out by lay_columns.
int trace(const FChain& A, const FChain& B, int most, TraceScratch& s, std::vector<Path>& out, int upto = 1 << 30);

// Continues a call trace(A, B, 1, s, out) with s untouched since: writes the further paths to out from index 1, as a
// single call of trace with this value of most would have found them. Returns the total number of paths.
int trace_more(const FChain& A, const FChain& B, int most, TraceScratch& s, std::vector<Path>& out);
}  // namespace qf

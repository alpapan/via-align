// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Implementation of the Steps interface: the alignment operations that the layout schedule applies to one
// pair of chains. Each step except elsewhere() returns its cost in abstract work units, which the schedule charges
// against its budget. Steps taking a thread index use scratch owned by that thread, so threads with different indices
// may run them concurrently.

#pragma once
#include <stdint.h>
#include <vector>
#include "align.hpp"
#include "filter.hpp"
#include "kern.hpp"
#include "places.hpp"
#include "wholecall.hpp"

namespace q {
// Binds the filter traces, the SIMD aligner, the scoring kernels and the search over chain parts to the Steps
// interface.
class QuickSteps : public Steps {
public:
    // Keeps references to all arguments, which must outlive the object; c, f and a use the same chain index. end holds
    // one value per pair i < j in upper-triangle order, as filled by qf::look. Reads the q_call_* options.
    QuickSteps(const std::vector<Chain>& c, const std::vector<qf::FChain>& f, const std::vector<qa::AChain>& a,
               const std::vector<uint16_t>& end, unsigned threads);
    // Traces filter paths for pair (i, j), trims and scores up to q_call_paths_scored of them, and puts the one with
    // the highest Z in out if it beats what out holds.
    float first(unsigned thread, int i, int j, Aligned& out) override;
    // Fills z, S, S_units and the best units of io from its pair list, at QUICK grade. With trim set, the list is
    // trimmed first. Units that were not found are stored as 0.
    float score(unsigned thread, int i, int j, bool trim, Aligned& io) override;
    // Improves io. WAYS and THIN refine the list held in io (THIN without growth); FIRST and OWN align from filter
    // paths, where FIRST may reuse the paths cached by first() and OWN traces afresh. The aligner's result replaces io
    // only if io is empty or the result has higher merit.
    float refine(unsigned thread, int i, int j, From from, Aligned& io) override;
    // A glance is a cheap alignment attempt with plan 4. had tells what io holds: NONE traces new paths, TRACED uses io
    // as the only hint, CLIMBED passes io to the aligner as an already known alignment.
    float glance(unsigned thread, int i, int j, Had had, Aligned& io) override;
    // Runs the survey over chain parts that places() relies on and returns its cost; with ask set, only returns the
    // cost.
    float survey(bool ask) override;
    // Forwards to Places::elsewhere for the held alignment. Returns -99 if ranked is asked for: two chains give no
    // ranking data.
    float elsewhere(int i, int j, const Aligned& held, bool ranked) override {
        return ranked ? -99.0f : places_.elsewhere(i, j, held);
    }

    // Forwards to Places::look_for, which may update io.
    float places(unsigned thread, int i, int j, Aligned& io) override;
    // Aligns pair (i, j) with plan 3 from freshly traced filter paths (up to q_call_paths). io is replaced only if it
    // is empty or the result has higher merit.
    float search(unsigned thread, int i, int j, Aligned& io) override;

protected:
    // Scratch and cached state owned by one thread.
    struct Mine {
        qf::TraceScratch trace;
        std::vector<qf::Path> paths;  // output buffer of qf::trace
        kern::Scratch kern;
        qa::Scratch align;
        Aligned other;                            // candidate result, compared with the caller's
        std::vector<Pairs> hint;                  // seed lists for the aligner, in aligner order
        int hints = 0, hint_i = -1, hint_j = -1;  // count, and the pair they belong to (-1: none)
        bool all = false;                         // all paths were asked for, not only the best
        char pad[64];  // keeps neighbours off a shared cache line
    };
    const std::vector<Chain>& c_;
    const std::vector<qf::FChain>& f_;
    const std::vector<qa::AChain>& a_;
    const std::vector<uint16_t>& end_;  // per pair, where the filter's alignment ends
    // Fills x.hint with filter paths for pair (i, j) and returns the cost. Cached paths for the same pair are reused or
    // extended. one asks for the best path only; upto is passed to qf::trace as its limit.
    float trace(Mine& x, int i, int j, bool one = false, int upto = 1 << 30);
    // Limit to pass as upto: the filter's end position for the pair plus 1 plus q_call_beyond. No limit if
    // chain i goes first in the aligner's order. Requires i < j.
    int behind(int i, int j) const;
    // Swaps x.other into io if x.other is not empty and io is empty or has lower merit. swapped says that x.other is in
    // (j, i) order and must be turned round first.
    void keep(Mine& x, int i, int j, bool swapped, Aligned& io);
    std::vector<Mine> mine_;
    Places places_;        // search over parts of chains
    // Options q_call_beyond (margin used by behind()), q_call_paths (paths per trace, at least 1)
    // and q_call_paths_scored (paths scored by first()).
    int beyond_ = -1, paths_ = 1, scored_ = 99;
    // Options q_call_keep_S (weight of S in the merit used by keep()) and q_call_per_count (work units per increment of
    // the aligner's counter 10).
    float keep_S_ = 0, per_count_ = 0;
};
}  // namespace q

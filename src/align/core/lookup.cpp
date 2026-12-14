// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Secondary-structure elements: the DSSP letters become states, and runs of helix or strand become elements.

#include "lookup.hpp"

// Per residue: state 0 = loop, 1 = helix, 2 = strand, from the mkdssp letter (residues without a record count as loop).
void states_of(const Chain& c, std::vector<int8_t>& state) {
    const int n = (int)c.sites.size();
    state.assign(n, 0);
    for (int i = 0; i < n; ++i) {
        const Site& s = c.sites[i];
        const char letter = s.dssp >= 0 ? c.dssp[s.dssp].secondary_structure : ' ';
        int8_t v = 0;
        if (letter == 'H' || letter == 'G') v = 1;
        else if (letter == 'E' || letter == 'B') v = 2;
        state[i] = v;
    }
}

namespace {

// Extends the run [beg, end] to at least need residues without leaving [lo, hi]. Returns false if the run must be
// dropped.
bool lengthen(int& beg, int& end, int need, int lo, int hi) {
    const int lack = need - (end - beg + 1);
    if (lack <= 0) return true;
    int down = 0, up = 0;  // residues to add on the N side and on the C side
    down = (lack + 1) / 2;
    up = lack / 2;
    const int room_down = beg - lo, room_up = hi - end;

    // Take all the room on the blocked side and the rest from the other side; fail if that does not fit either.
    if (down > room_down) {
        down = room_down;
        up = lack - down;
        if (up > room_up) return false;
    } else if (up > room_up) {
        up = room_up;
        down = lack - up;
        if (down > room_down) return false;
    }
    beg -= down;
    end += up;
    return true;
}

}  // namespace

// Collects runs of equal non-loop state and lengthens short ones to the minimum helix or strand length. Only type, beg
// and end of each element are filled; out is in chain order.
void segments_of(const std::vector<int8_t>& state, const LookupKnobs& k,
                 std::vector<Element>& out) {
    out.clear();
    const int n = (int)state.size();
    struct Run {
        int8_t type;
        int beg, end;  // run range
    };
    std::vector<Run> runs;
    for (int i = 0; i < n;) {
        if (!state[i]) {
            ++i;
            continue;
        }
        int j = i;
        while (j + 1 < n && state[j + 1] == state[i]) ++j;
        runs.push_back({state[i], i, j});
        i = j + 1;
    }
    const int m = (int)runs.size();
    auto add = [&](const Run& r, int beg, int end) {
        Element e{};
        e.type = r.type;
        e.beg = beg;
        e.end = end;
        out.push_back(e);
    };
    auto need = [&](const Run& r) { return r.type == 1 ? k.min_helix : k.min_strand; };

    // A run may grow up to the unlengthened limits of its neighbouring runs, so lengthened elements can overlap.
    for (int r = 0; r < m; ++r) {
        const int nb_lo = r ? runs[r - 1].end + 1 : 0, nb_hi = r + 1 < m ? runs[r + 1].beg - 1 : n - 1;
        int beg = runs[r].beg, end = runs[r].end;
        if (lengthen(beg, end, need(runs[r]), nb_lo, nb_hi))
            add(runs[r], beg, end);
    }
}

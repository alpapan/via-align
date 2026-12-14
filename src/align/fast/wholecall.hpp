// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Schedule ("layout") for one call: decides how hard a pair of chains gets aligned, within a work budget.
// The schedule reaches the alignment routines only through the abstract Steps interface declared here.

#pragma once
#include "kern.hpp"
#include "q.hpp"
#include <cmath>
#include <vector>

namespace q {

// Alignment operations the schedule can order for one table pair i < j (indices into the chain vector); lists hold
// (residue of i, residue of j). The calls that take a 'thread' index, which selects the scratch memory, return their
// cost in modelled microseconds that depend on the input alone, never on a clock.
struct Steps {
    virtual ~Steps() {}

    // First cheap alignment of a pair. Fills out with the list and its scores; out.m stays empty when nothing is found.
    virtual float first(unsigned thread, int i, int j, Aligned& out) = 0;
    // Scores the list given in io.m and fills S, z and the units; with trim set the list is trimmed first.
    virtual float score(unsigned thread, int i, int j, bool trim, Aligned& io) = 0;
    // Starting material for refine: WAYS = io.m as given, THIN = the same with the growth passes left out, FIRST = the
    // candidate alignments ("paths") that first() has just made on this thread, OWN = the pair's paths, made anew.
    enum From { WAYS, THIN, FIRST, OWN };

    // Optimises S of the alignment in io in place; the schedule records the result as REFINED. From FIRST is valid only
    // right after first() for the same pair on the same thread.
    virtual float refine(unsigned thread, int i, int j, From from, Aligned& io) = 0;
    // What glance need not repeat: NONE = nothing, TRACED = io.m is the trimmed best path of first(), CLIMBED = the
    // paths of first() have been refined.
    enum Had { NONE, TRACED, CLIMBED };

    // Glance: a short search for a pair with a promising prior that has no alignment or only a low Z. io holds the
    // stored alignment (possibly empty) and receives the result.
    virtual float glance(unsigned thread, int i, int j, Had had, Aligned& io) = 0;
    // Preparation over all chains needed by elsewhere() and places(). With ask = true only the cost is returned;
    // with ask = false the preparation is done and its cost returned.
    virtual float survey(bool ask) = 0;
    // Priority figure for trying places() on a pair that holds alignment 'held'; higher is tried first and -99 or less
    // means skip. With ranked set it returns -99, as two chains give no ranking data. Called after survey(false).
    virtual float elsewhere(int i, int j, const Aligned& held, bool ranked) = 0;
    // Looks for a different alignment than the one in io. Leaves io.m empty when there is none; a non-empty result
    // replaces the stored alignment without a merit comparison.
    virtual float places(unsigned thread, int i, int j, Aligned& io) = 0;
    // Most thorough attempt on a pair, starting from the stored alignment in io; the result is recorded as SEARCHED.
    virtual float search(unsigned thread, int i, int j, Aligned& io) = 0;
};

// How far a pair has been worked on, kept in Pair::level: NOTHING = no alignment stored, RAW = found but not refined,
// REFINED = refined, SEARCHED = given search() or moved by places().
enum Level : int { NOTHING = 0, RAW = 1, REFINED = 2, SEARCHED = 3 };

// Figure used to choose between two alignments of one pair: Z plus weight times S / (0.5 m(L)), with L taken from the
// whole chain lengths.
inline float merit(float z, float S, const Chain& a, const Chain& b, float weight) {
    return z + weight * 2.0f * S / kern::mean_score(std::sqrt(float(a.n) * float(b.n)));
}

// Reads every option of the schedule once and discards the values. This registers the option names, since the program
// stops on option names that no module has registered.
void read_layout_options();

// Runs the schedule over the two chains of c on the calling thread; 'threads' sizes the scratch. t must be sized for c
// with Pair::prior filled in; the best alignment found is stored in t. Does nothing for fewer than two chains.
void lay_out(const std::vector<Chain>& c, Table& t, Steps& steps, unsigned threads);
}  // namespace q

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Budgeted schedule for one call: decides which chain pairs get aligned, in what order and how hard. Pairs are taken
// best prior first; good results count as links. Work is counted in the units returned by the Steps callbacks.

#include <stddef.h>
#include <stdint.h>
#include <utility>
#include <vector>
#include "wholecall.hpp"
#include "options.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>

namespace q {
namespace {

// Runs the jobs of a round one after the other on the calling thread, with thread index 0.
class Crew {
public:
    // Calls f(0, k) once for each k in [0, n) and returns when all calls are done.
    void round(size_t n, const std::function<void(unsigned, size_t)>& f) {
        f_ = &f;
        n_ = n;
        next_.store(0);
        work(0);
    }

private:
    // Takes the items in order until none are left.
    void work(unsigned me) {
        for (size_t k; (k = next_.fetch_add(1, std::memory_order_relaxed)) < n_;) (*f_)(me, k);
    }
    size_t n_ = 0;  // items
    std::atomic<size_t> next_{0};
    const std::function<void(unsigned, size_t)>* f_ = nullptr;
};

constexpr float STEP = 8;            // byte units per unit of Z in the link map
constexpr size_t SORT_PIECE = 8192;  // open pairs sorted at a time, on demand

// Defaults that in effect disable a threshold: OFF is beyond nearly every Z (and -OFF marks a pair as not picked),
// NEVER is beyond any prior or amount of work.
constexpr float OFF = 99, NEVER = 1e9f;
constexpr int MANY = 1 << 20;   // upper limit for integer options
constexpr int SHUT = 255;       // largest byte

// Z as a byte in steps of 1/8, clamped to [0, SHUT]. Values that are not positive, NaN included, give 0.
inline int eighths(float z) { return !(z > 0) ? 0 : z >= SHUT / STEP ? SHUT : int(z * STEP); }

// All options of the schedule, read once on construction. Most fields hold the option q_call_<field>; the places*
// fields hold q_places*.
struct Knobs {
    double small_least, most, places_survey, places_least, places_under,
        raw_top, share, all_share, all_least, per_residue, per_cell, per_pair, per_link, gate,
        gate_next, gate_low, search_from, glance_from, glance_next, glance_under, glance_done,
        floor, band, raw_share,
        raw_prior, keep_S;
    int batch;
    Knobs() {
        using options::number;
        // Integer option clamped to [least, most]; the default is least.
        const auto whole = [](const char* name, int least, int most) {
            return std::max(least, std::min(most, int(number(name, least))));
        };
        share = number("q_call_share", 0);              // direct budget per 1000 cells
        all_share = number("q_call_all_share", 0);      // overall allowance per 1000 cells
        all_least = number("q_call_all_least", 0);      // lower limit of the overall allowance
        per_residue = number("q_call_per_residue", 0);  // this and the next two: rates of the outside work
        per_cell = number("q_call_per_cell", 0);
        per_pair = number("q_call_per_pair", 0);
        per_link = number("q_call_per_link", 0);            // work charged for each link
        gate = number("q_call_gate", -OFF);                 // least Z for refining a direct result
        gate_next = number("q_call_gate_next", OFF);        // least Z for refining raw pairs after the glances
        gate_low = number("q_call_gate_low", OFF);          // last gate for refining raw pairs
        search_from = number("q_call_search_from", OFF);    // least Z for the search step
        glance_from = number("q_call_glance_from", NEVER);  // least prior for the first glance stage
        glance_next = number("q_call_glance_next", NEVER);  // least prior for the second glance stage
        glance_under = number("q_call_glance_under", 0);    // glance only at pairs with Z below this
        glance_done = number("q_call_glance_done", 0);      // Z from which a glanced pair counts as REFINED
        raw_share = number("q_call_raw_share", 0);          // allowance per 1000 cells for the raw pairs
        raw_top = number("q_call_raw_top", 8);              // cap on the prior in that stage's order key
        raw_prior = number("q_call_raw_prior", 0);          // weight of the prior in that key
        keep_S = number("q_call_keep_S", 0);                // weight of S in merit() when choosing what to keep
        small_least = number("q_call_small_least", 0);      // allowance floor when the places survey is cheap
        most = number("q_call_most", NEVER);                // ceiling on all work, per unit of call size
        places_survey = number("q_places_survey", NEVER);    // survey cost below which places may run
        places_least = number("q_places_least", 0);          // allowance floor for the places stage
        places_under = number("q_places_under", 0);          // only pairs with Z below this
        floor = number("q_call_floor", 0);                   // least Z of a link
        band = number("q_call_band", 0);                     // a link gaining less Z than this is left as it is
        batch = whole("q_call_batch", 1, MANY);              // jobs per round of direct work
    }
};

// A pair of chain indices, i < j, to work on.
struct Job {
    int32_t i, j;
};

// Result slot of one job. Filled during a round and read after it.
struct Done {
    Aligned a;
    float work = 0;      // cost of the job
    int level = 0;       // Level reached
    bool heard = false;  // places() gave a list
};

// Scratch alignment of one thread index, padded so that neighbours do not share a cache line.
struct Mine {
    Aligned x;
    char pad[64];
};

// State and steps of the schedule for one call. Build it and call run() once.
class Layout {
public:
    Layout(const std::vector<Chain>& c, Table& t, Steps& s, unsigned threads)
        : c_(c), t_(t), s_(s), n_(int(c.size())), mine_(threads) {
        link_.assign(size_t(n_) * n_, 0);
        state_.assign(t.pair.size(), 0);
        low_ = std::max(1, eighths(float(K.floor)));
        band_ = std::max(1, int(K.band * STEP));
        out_.resize(size_t(K.batch));
    }

    // The whole schedule: the main loop within the direct budget, then optional stages, most of them bounded by the
    // overall allowance.
    void run() {
        // cells is the sum of n_i * n_j over all pairs and sum is the total number of residues. Budgets scale with
        // cells / 1000.
        double cells = 0, sum = 0;
        for (const Chain& x : c_) {
            cells += sum * x.n;
            sum += x.n;
        }
        budget_ = K.share * cells * 1e-3;  // work allowed for direct alignment in the main loop
        // Call size that scales the ceiling. A small call counts as one for which q_call_all_share
        // just yields q_call_all_least.
        const double size = std::max(cells * 1e-3, K.all_least / K.all_share);
        open_.reserve(t_.pair.size());
        // The order key of an open pair is its prior.
        for (int i = 0, k = 0; i < n_; ++i)
            for (int j = i + 1; j < n_; ++j, ++k)
                if (c_[i].n > 0 && c_[j].n > 0) open_.push_back({t_.pair[k].prior, i, j});
        // Overall allowance: all counted work, inside and outside the schedule, is compared with it in spare().
        all_ = std::max(K.all_least, K.all_share * cells * 1e-3);
        // A call whose places survey is cheap gets at least q_call_small_least as its allowance.
        if (s_.survey(true) < K.places_survey) all_ = std::max(all_, K.small_least);
        // Estimated work spent outside this schedule; it counts against the overall allowance.
        outside_ = K.per_residue * sum + K.per_cell * cells * 1e-3 + K.per_pair * double(t_.pair.size());
        // Main loop: align a batch directly.
        while (at_ < open_.size() && spent_ < budget_) {
            next();
            direct();
        }
        // Picker for more(): unrefined pairs with Z of at least from, highest Z first.
        const auto raw = [](double from) {
            return [=](const Pair& p) { return p.level == RAW && p.z >= from ? p.z : -OFF; };
        };
        // Picker for more(): pairs with a prior in [from, to) that have no alignment or only a weak one, highest prior
        // first.
        const auto low = [&](double from, double to) {
            return [=](const Pair& p) {
                return p.prior >= from && p.prior < to && (!p.level || p.z < K.glance_under) ? p.prior : -OFF;
            };
        };
        // The first glance stage runs in full whatever the allowance; the second stops when the allowance is used up.
        more(GLANCE, false, low(K.glance_from, NEVER));
        if (K.glance_next < K.glance_from) more(GLANCE, true, low(K.glance_next, K.glance_from));
        // Refine the raw pairs that pass the lower gate.
        if (K.gate_next < gate_) more(OWN, true, raw(K.gate_next));
        // Refine the raw pairs down to the last gate, then run the search step on pairs not yet searched, highest Z
        // first.
        more(OWN, true, raw(K.gate_low));
        more(SEARCH, true, [&](const Pair& p) {
            const float z = p.level ? p.z : -2.0f;
            return p.level < SEARCHED && z >= K.search_from ? z : -OFF;
        });
        // Work left under the hard ceiling q_call_most. It gates the closing stage.
        const double room = K.most * size - (outside_ + K.per_link * double(n_links_) + spent_);
        const double survey = s_.survey(true);
        // survey(true) only asks for the cost. If it is below q_places_survey the allowance rises to at least
        // q_places_least; the places stage runs if twice the cost still fits.
        if (survey < K.places_survey) {
            all_ = std::max(all_, K.places_least);
            if (outside_ + K.per_link * double(n_links_) + spent_ + 2 * survey < all_) {
                spent_ += s_.survey(false);
                places(true);
                places(false);
            }
        }
        // Grant a fresh allowance for refining the pairs that are still raw, ordered by Z plus a capped share of the
        // prior.
        if (room > 0) {
            all_ = outside_ + K.per_link * double(n_links_) + spent_ + K.raw_share * cells * 1e-3;
            more(HELD, true, [&](const Pair& p) {
                return p.level == RAW ? p.z + float(K.raw_prior) * std::min(p.prior, float(K.raw_top)) : -OFF;
            });
        }
    }

private:
    // A pair with the key that orders it in a work list.
    struct Open {
        float now;
        int32_t i, j;
    };

    // Bits of state_. PATH: holds the unrefined direct result; MOVED: replaced by places; CLIMBED: refined directly.
    enum : uint8_t { PATH = 8, MOVED = 64, CLIMBED = 128 };

    // Strict order: higher key first, ties by indices, so the schedule is deterministic.
    static bool ahead(const Open& a, const Open& b) {
        return a.now != b.now ? a.now > b.now : a.i != b.i ? a.i < b.i : a.j < b.j;
    }

    // True while all work counted so far is below the overall allowance all_ ("spare" work).
    bool spare() const { return outside_ + K.per_link * double(n_links_) + spent_ < all_; }

    // Adds the pair to the job list.
    void take(const Open& o) {
        job_.push_back({o.i, o.j});
    }

    // Fills the job list with the next batch of open pairs in key order.
    void next() {
        job_.clear();
        while (job_.size() < size_t(K.batch) && at_ < open_.size()) {
            // Sort lazily: select and order only the next SORT_PIECE entries.
            if (at_ == sorted_) {
                sorted_ = std::min(open_.size(), sorted_ + SORT_PIECE);
                std::nth_element(open_.begin() + long(at_), open_.begin() + long(sorted_ - 1), open_.end(), ahead);
                std::sort(open_.begin() + long(at_), open_.begin() + long(sorted_), ahead);
            }
            take(open_[at_++]);
        }
    }

    // Aligns each job from scratch, refines it if its Z reaches the gate, and stores the results.
    void direct() {
        // Index order lets neighbouring jobs share the first chain.
        std::sort(job_.begin(), job_.end(),
                  [](const Job& a, const Job& b) { return a.i != b.i ? a.i < b.i : a.j < b.j; });
        crew_.round(job_.size(), [&](unsigned me, size_t k) {
            Done& d = out_[k];
            const Job& y = job_[k];
            d.a.clear();
            d.work = s_.first(me, y.i, y.j, d.a);
            d.level = RAW;
            // Only a first alignment whose Z reaches the gate is refined at once; the others stay RAW.
            if (!d.a.m.empty() && d.a.z >= gate_) {
                d.work += s_.refine(me, y.i, y.j, Steps::FIRST, d.a);
                d.level = REFINED;
            }
        });
        // Results are booked in job order.
        for (size_t k = 0; k < job_.size(); ++k) {
            spent_ += out_[k].work;
            const size_t at = t_.index(job_[k].i, job_[k].j);
            if (out_[k].level == REFINED) state_[at] |= CLIMBED;
            else if (!t_.pair[at].level) state_[at] |= PATH;
            store(job_[k], out_[k]);
        }
    }

    // Puts a result in the table if it is forced (chosen), the pair holds nothing, or its merit beats the held one;
    // then updates the link. Otherwise only the level of a held pair is raised.
    void store(const Job& y, const Done& d, bool chosen = false) {
        Pair& p = t_.at(y.i, y.j);
        const int level = std::max<int>(p.level, d.level);
        if (d.level && !d.a.m.empty() &&
            (chosen || !p.level ||
             merit(d.a.z, d.a.S, c_[y.i], c_[y.j], float(K.keep_S)) >
                 merit(p.z, p.S, c_[y.i], c_[y.j], float(K.keep_S)))) {
            // A replaced alignment is not the one left by the first trace.
            if (p.level) state_[t_.index(y.i, y.j)] &= uint8_t(~PATH);
            t_.put(0, y.i, y.j, d.a, d.level);  // level of the new alignment, not the max of both
            linked(y.i, y.j, std::min(SHUT - 1, eighths(d.a.z)));
        } else if (p.level) p.level = uint8_t(level);
    }

    // Records the link strength z (eighths of Z) of the alignment stored for (i, j) and counts the link.
    void linked(int i, int j, int z) {
        uint8_t& old = link_[size_t(i) * n_ + j];
        if (z < low_ && !old) return;
        // The stored Z can fall, because merit() also counts S and a chosen result skips the comparison. The weakened
        // link is kept, at low_ or above.
        if (z < old) {
            old = link_[size_t(j) * n_ + i] = uint8_t(std::max(z, low_));
            return;
        }
        // A gain of less than one band is ignored.
        if (old && z < old + band_) return;
        if (!old) {
            ++n_links_;
        }
        old = link_[size_t(j) * n_ + i] = uint8_t(z);
    }

    // Asks Steps::elsewhere for a figure for each pair with Z under places_under that has not moved, then runs the
    // PLACES pass in order of that figure. The early call keeps no figure; it only charges the work.
    void places(bool early) {
        if (!spare()) return;
        std::vector<float> figure(t_.pair.size(), -OFF);
        Aligned& x = mine_[0].x;
        for (int i = 0, k = 0; i < n_; ++i)
            for (int j = i + 1; j < n_; ++j, ++k) {
                const Pair& p = t_.pair[size_t(k)];
                if (p.z >= K.places_under || state_[size_t(k)] & MOVED) continue;
                x.clear();
                Table::alignment(p, false, x.m);
                x.unit_a = p.unit_a;
                x.unit_b = p.unit_b;
                const float v = s_.elsewhere(i, j, x, early);
                if (!early) figure[size_t(k)] = v;
                spent_ += 1;  // flat charge of one work unit per pair asked
            }
        more(PLACES, true, [&](const Pair& p) { return figure[size_t(&p - t_.pair.data())]; });
    }

    // Tells glance what has been done to the held alignment, so that it need not be repeated. Always NONE if the
    // alignment has under 4 pairs.
    Steps::Had had(const Job& y, const Aligned& a) const {
        const uint8_t s = state_[t_.index(y.i, y.j)];
        return a.m.size() < 4            ? Steps::NONE
               : s & CLIMBED             ? Steps::CLIMBED
               : s & PATH                ? Steps::TRACED
                                         : Steps::NONE;
    }

    // Later passes of more(): refine the held alignment (OWN; HELD starts from the list itself), glance, full search, or
    // look for a different placement (PLACES).
    enum Kind { OWN, GLANCE, SEARCH, HELD, PLACES };

    // Runs one later pass over the pairs for which pick returns more than -OFF, highest value first. If
    // bound is set, the pass stops when the overall allowance is used up.
    template <class F>
    void more(Kind kind, bool bound, F pick) {
        if (bound && !spare()) return;
        rest_.clear();
        for (int i = 0, k = 0; i < n_; ++i)
            for (int j = i + 1; j < n_; ++j, ++k) {
                const float v = pick(t_.pair[k]);
                if (v > -OFF && c_[i].n > 0 && c_[j].n > 0) rest_.push_back({v, i, j});
            }
        std::sort(rest_.begin(), rest_.end(), ahead);
        for (size_t at = 0; at < rest_.size() && (!bound || spare());) {
            job_.clear();
            for (; at < rest_.size() && job_.size() < size_t(K.batch); ++at) job_.push_back({rest_[at].i, rest_[at].j});
            std::sort(job_.begin(), job_.end(),
                      [](const Job& a, const Job& b) { return a.i != b.i ? a.i < b.i : a.j < b.j; });
            crew_.round(job_.size(), [&](unsigned me, size_t k) {
                Done& d = out_[k];
                const Job& y = job_[k];
                const Pair& p = t_.at(y.i, y.j);
                // Each step starts from the alignment held in the table, if any.
                d.a.clear();
                Table::alignment(p, false, d.a.m);
                if (p.level) {
                    d.a.z = p.z;
                    d.a.S = p.S;
                    d.a.S_units = p.S_units;
                    d.a.unit_a = p.unit_a;
                    d.a.unit_b = p.unit_b;
                }
                if (kind == OWN) {
                    d.work = s_.refine(me, y.i, y.j, Steps::OWN, d.a);
                    d.level = REFINED;
                } else if (kind == GLANCE) {
                    d.work = s_.glance(me, y.i, y.j, had(y, d.a), d.a);
                    d.level = d.a.z >= K.glance_done ? REFINED : RAW;
                } else if (kind == HELD) {
                    d.work = s_.refine(me, y.i, y.j, Steps::WAYS, d.a);
                    d.level = REFINED;
                } else if (kind == PLACES) {
                    d.work = 0;
                    d.level = NOTHING;
                    // A held alignment below REFINED is refined first and then handed to places(); a non-empty answer
                    // replaces it.
                    if (p.level < REFINED) {
                        d.work = s_.refine(me, y.i, y.j, Steps::OWN, d.a);
                        d.level = REFINED;
                    }
                    Aligned& x = mine_[me].x;
                    x = d.a;
                    d.work += s_.places(me, y.i, y.j, x);
                    if ((d.heard = !x.m.empty())) {
                        std::swap(d.a, x);
                        d.level = SEARCHED;
                    }
                } else {
                    d.work = s_.search(me, y.i, y.j, d.a);
                    d.level = SEARCHED;
                }
            });
            for (size_t k = 0; k < job_.size(); ++k) {
                spent_ += out_[k].work;
                // A new placement is stored even if its merit is lower, and the pair is not asked again.
                const bool moved = kind == PLACES && out_[k].heard;
                if (moved) {
                    state_[t_.index(job_[k].i, job_[k].j)] |= MOVED;
                }
                store(job_[k], out_[k], moved);
            }
        }
    }

    const Knobs K;
    const std::vector<Chain>& c_;
    Table& t_;
    Steps& s_;
    const int n_;
    Crew crew_;
    std::vector<Mine> mine_;  // per-thread scratch alignment
    // link_ is a symmetric n x n matrix of link strengths in eighths of Z (0 = no link). state_ (flag bits) is indexed
    // like t_.pair.
    std::vector<uint8_t> link_, state_;
    std::vector<Open> open_, rest_;              // direct candidates; work list of one later pass
    std::vector<Job> job_;                       // jobs of the current round
    std::vector<Done> out_;                      // out_[k] is the result of job_[k]
    int low_ = 1, band_ = 1;                     // eighths of Z: least link, band width
    size_t at_ = 0, sorted_ = 0;  // next entry of open_; end of its sorted part
    // gate_ is the Z needed for immediate refinement. The rest are work amounts in the unit returned by Steps: limits
    // (budget_ direct, all_ overall), the estimate for stages outside this file (outside_), and the sum spent (spent_).
    double gate_ = K.gate, budget_ = 0, all_ = 0, outside_ = 0, spent_ = 0;
    size_t n_links_ = 0;  // links found; feeds the work estimate
};
}  // namespace

void lay_out(const std::vector<Chain>& c, Table& t, Steps& steps, unsigned threads) {
    if (c.size() >= 2) Layout(c, t, steps, threads).run();
}

// Building a Knobs reads every option used here; the listed names are passed to options::know directly.
void read_layout_options() {
    Knobs k;
    (void)k;
    for (const char* n : {"q_call_paths", "q_call_paths_scored", "q_call_per_count", "q_call_beyond"}) options::know(n);
}
}  // namespace q

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The search stage: finds and ranks the hits of each query. All choices on how the search engine is called stand in search_stage.cpp.
#pragma once
#include "crew.hpp"
#include "engines.hpp"
#include "search_run.hpp"
#include <set>
#include <string>
#include <vector>

struct Hit {
    uint32_t target;
    int32_t score;   // in units of 0.00001
    int32_t own;     // the part of it that depends on the two chains alone, in units of 0.0001
    bool turned = false;           // "start" names the target first
    const char* start = nullptr;   // the search's blocks, up to a tab or the end of the line; only with --adjust on
};

// The hits of some queries. Their starts point into the Search or into "files".
struct Hits { std::vector<std::vector<Hit>> lists; std::vector<Mapped> files; };

class Links;

class Search {
public:
    // queries and targets are the same object for a search of all against all. With --work, the folder "work" keeps the results of the engine's runs;
    // else they stay in memory, or in temporary files if they are many.
    Search(const Chains& queries, const Chains& targets, const Settings& s, const Engines& engines, const std::string& work);
    ~Search() { fetched_ = true; }

    // Starts the first runs and returns at once, so that the caller can do other work meanwhile. run() does it if it wasn't done.
    void start();
    // Makes the runs that are missing in the work folder, as far as they fall to this --part. Returns the number of runs still missing.
    size_t run();

    // The queries come in blocks; hits(b).lists[k] are the hits of query blocks()[b].from + k, best first, cut to --max-hits.
    const std::vector<Range>& blocks() const { return query_blocks_; }
    Hits hits(size_t block) const;

    // Frees the lists in memory; no hits or candidates can be asked for afterwards.
    void forget() { for (Run& r : runs_) const List gone = std::move(r.list); }

    // The alignments between the hits of some blocks of queries; with --adjust on, if the queries aren't the targets.
    Links company(Range queries) const;

    // With --work or --table: one line that tells the chains, options and programs of this search.
    const std::string& plan_text() const { return plan_; }

    // Says what the engine left out.
    void tell_limits() const;

    // Writes the engine's lines with the chains' names.
    void write_candidates(const std::string& file) const;

private:
    enum class How { alone, two_folders, joined, index };
    // A line of the engine between a query and a target. at: the place of its blocks in the text; turned: it names the target first.
    struct Line { uint32_t query, target; int32_t score, own; uint64_t at : 63, turned : 1; };
    struct List { std::vector<Line> lines; std::string text; };   // the text is kept only where it is needed
    struct Run {
        size_t a, b;   // a block of queries, of which the run takes "queries", and a block of targets
        How how;
        Range queries;
        std::string name;
        bool filed = true;                // the lines go to a file
        List list{};                      // else they are here
        std::unique_ptr<Output> file{};   // while the run lasts
        size_t count = 0;                 // lines written to the file
        std::string report{};             // without --work: what tell_limits() reads of the engine's report
        size_t steps = 0, ended = 0;      // calls of the engine that it takes, and those that have ended
    };
    struct Step { Run* run; size_t group; };
    void plan(const Engines& engines);
    void plan_reading(const std::vector<std::string>& parts, bool each_alone);
    bool make_groups(const std::vector<std::string>& parts, size_t size);
    void fetch_groups();
    Order order(const Step& step, const std::string& out, unsigned threads) const;
    void start_more(bool wait);
    std::string answer(const Step& step) const { return answers_->path() + "/" + step.run->name + "-" + std::to_string(step.group); }
    // For the lines between hits. Through the pipe, the engine would wait for them to be read while it holds all its memory.
    std::string among(const Step& step) const { return tmp_->path() + "/" + step.run->name + "-" + std::to_string(step.group) + ".among"; }
    void begin(Run& run);
    void take(Run& run, std::string_view lines);
    void done(Run& run, const SearchRuns::Ended& ended);
    void thin(const Run& run, std::vector<Line>& lines) const;
    template <class F> size_t parse(const Run& run, std::string_view text, F take) const;
    template <class F> Mapped read(const Run& run, F use) const;
    std::string_view lines_of_run(const Run& run) const;
    std::string list(const Run& run) const { return lists_ + "/" + run.name; }
    bool thinned() const;
    bool linking() const { return s_.links && !same_; }

    const Chains &queries_, &targets_;
    const bool same_, lasting_, named_;   // lasting_: --work is given; named_: the lines are read from a file of --candidates
    Mapped given_;                        // that file
    const Settings& s_;
    std::string lists_, index_, index_part_, plan_;
    std::vector<Range> query_blocks_, target_blocks_;
    std::vector<Run> runs_;
    size_t held_ = 0;             // bytes of the lists in memory
    std::vector<Step> due_;       // the steps of this call, of which the first "started_" have begun
    size_t started_ = 0, others_ = 0;   // others_: runs that are left to other parts
    unsigned side_by_side_ = 1, each_ = 1;   // runs at a time, and threads of each
    bool begun_ = false, tight_ = false;     // tight_: a run must hand back its memory before the next one starts
    std::unique_ptr<TempFolder> tmp_, answers_;   // answers_: of the index
    SearchRuns children_;
    uint64_t memory_ = 0;                // free bytes, if the index is searched
    std::atomic<bool> fetched_{false};   // the index need no longer be fetched ahead
    // An index that is too large for the memory is read in pieces, which the engine asks of the disk ahead of their use, or in groups of whole parts.
    bool ahead_ = false;
    std::vector<std::vector<std::string>> groups_;   // the files of each group
    std::set<std::string> to_forget_;                // those that leave the system's cache when all queries have asked them
    std::unique_ptr<TempFolder> links_;              // holds a folder of links for each group
    std::vector<size_t> group_ended_;                // steps that have ended, by group
    std::atomic<size_t> groups_read_{0}, groups_done_{0};
    std::atomic<bool> reading_{false};               // fetch_groups() has begun
    std::unique_ptr<Beside> fetching_;
};

// Builds the search engine's index of a database. Returns the number of parts still missing.
size_t create_index(const std::string& db, const Settings& s, const Engines& engines);

// The engine's own name for its score scale.
std::string search_version();

// --max-hits and --min-score (in units of 0.00001), or their defaults.
size_t max_hits(const Settings& s);
int32_t least_score(const Settings& s);
// --keep-from in the same units; INT32_MAX if it is not given.
int32_t keep_from(const Settings& s);

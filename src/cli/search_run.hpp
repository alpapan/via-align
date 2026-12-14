// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Runs of the search engine. Each run is a forked child of this process: it is handed its chains in memory and sends its lines and its report through pipes.
#pragma once
#include "chains.hpp"
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <vector>

// Chains [from, to) of a set.
struct Range { size_t from, to; };

// What a run is to do.
struct Order {
    struct Side { const Chains* set; Range range; };
    std::vector<Side> sides;              // one block, or two that are searched against each other
    bool joined = false;                  // the two blocks are taken as one, and only the lines of the first one's chains are written
    std::vector<std::string> argv, env;   // the engine's arguments, with "-" for a folder of chains, and its settings; no other SS_ variable reaches it
    unsigned threads = 1;
    bool brief = true;                    // lines in any order; the report leaves out the list of masked chains
    bool timed = false;                   // the report tells the time of each stage, in lines that start with '#'
    bool full = false;                    // pairs without a full line need no short one
    std::string among{};                  // as in Handed
    size_t links = 0, listed = 0;
    float listed_from = 0;
    std::function<void(std::string_view)> take;   // is given whole lines as they come; if empty, they go to the file named in argv
};

// What the engine makes of a chain before it compares it with others, for a database to keep (Database::FRONT). Empty for some odd chains.
std::string front_record(const Backbone& chain, bool predicted);

// What the engine's report says of a run.
struct Status {
    explicit Status(std::string_view report);
    std::string version, run, share, limits, failed, damaged;
    bool ended = false, ok = false;
};

class SearchRuns {
public:
    SearchRuns() = default;
    SearchRuns(const SearchRuns&) = delete;
    ~SearchRuns();   // stops the runs that haven't ended, and waits for all children
    void start(size_t tag, Order order);
    size_t running() const { return running_.size(); }
    struct Ended { size_t tag; std::string report; double seconds; Usage used; };
    // Waits until one of the runs has ended; throws Error if it failed. wait: until the child has handed back its memory too; "used" is then filled.
    Ended next(bool wait);
private:
    struct Child { size_t tag; int pid, lines, status; double began; std::function<void(std::string_view)> take; std::string rest, report; };
    void read_lines(Child& c);
    Ended end(std::list<Child>::iterator c, bool wait);
    std::list<Child> running_;
    std::vector<int> leaving_;   // children that have reported and may still be handing back their memory
    std::unique_ptr<char[]> piece_;
};

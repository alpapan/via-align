// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The alignment stage: aligns listed pairs of chains.
#pragma once
#include "chains.hpp"
#include "engines.hpp"
#include "mkdssp.hpp"
#include "ways.hpp"
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>

// Calls of mkdssp that begin as soon as a few chains have been read. An Aligner takes them over.
class EarlyCalls {
public:
    // For all chains of a small database in memory. Faults are left for the Aligner to meet.
    void start(const Database& db, const Settings& s);
private:
    friend class Aligner;
    std::unique_ptr<Dssp> dssp_;
    std::map<std::pair<const Database*, size_t>, Dssp::Call> calls_;
};

class Aligner {
public:
    // packs: a folder that keeps the chains in the engine's prepared form for later calls, or empty.
    Aligner(const Chains& queries, const Chains& targets, const Settings& s, const Engines& engines, std::string packs = "", EarlyCalls early = {});
    // Fills in Z and the blocks of each row. owner and partner are places in the two sets of chains.
    // A pair that can't be aligned is reported and gets the mark FAULT. Faults of the machine throw Error.
    // ways: the links with which the engine adjusts the alignments. A row that has Z and blocks keeps them unless it finds better ones.
    // Returns the number of rows that got the mark.
    size_t align(std::vector<TableRow>& rows, const Ways* ways = nullptr);
    const std::string& tmp() const { return tmp_.path(); }   // a folder that goes with this object
    // Stores the chains of a database in the engine's prepared form, which spares later calls the reading. A database serves without it too.
    // Nothing is done if they are there and fit.
    static void store_prepared(const std::string& db, const Settings& s);

private:
    struct Member { const Chains* set; size_t k; std::string id; };
    void align(std::vector<TableRow>& rows, std::vector<size_t> order);
    struct Call;   // of the engine, under way
    std::unique_ptr<Call> begin(const std::vector<TableRow>& rows, const std::vector<size_t>& chosen, const std::string& room);
    void write_list(const std::vector<TableRow>& rows, Call& call, const std::string& file) const;
    void end(std::vector<TableRow>& rows, Call& call);
    void read_numbers(Call& call) const;
    std::vector<std::string> prepare(const std::vector<Member>& members, const std::string& room);
    void lay(const std::vector<Member>& members, const std::string& folder);
    void pack(const std::vector<Member>& members, const std::string& room, const std::string& file);
    void pack_laid(const std::string& room, const std::string& file);
    std::string assign(const Database& db, size_t i, const std::string& id, const std::string& input);
    void report(const std::string& fault);
    void tell_versions();
    std::vector<std::string> command() const;
    std::string prepared(const Member& m) const;
    static std::string made_by(const Database& db, const std::string& engine);

    const Chains &queries_, &targets_;
    const Settings& s_;
    std::string program_, options_, packs_, engine_sum_;
    std::set<const Database*> prepared_;   // databases whose prepared chains fit this engine and these settings
    TempFolder tmp_;
    std::unique_ptr<Dssp> dssp_;
    std::map<std::pair<const Database*, size_t>, Dssp::Call> early_;
    std::map<std::string, std::string> assigned_;   // mkdssp's output for chains whose database lacks it, packed; empty if it failed
    std::mutex lock_;
    size_t told_ = 0;
    bool last_try_ = false, mixed_ = false;
    const Ways* ways_ = nullptr;   // while align() runs
    std::vector<char> failed_;     // of each row
    std::atomic<bool> any_laid_{false};
    const std::vector<std::string> env_ = plain_environment();
};

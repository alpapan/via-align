// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Runs mkdssp, which assigns the secondary structure that the alignment engine reads.
#pragma once
#include "settings.hpp"
#include "util.hpp"
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

// mkdssp can't handle this chain.
struct ChainError : Error { using Error::Error; };

// The path of mkdssp: as given with --mkdssp, on PATH, or beside via-align (as in a conda environment that isn't active). Empty if there is none.
std::string find_mkdssp(const Settings& s);

// All functions may be called from several threads.
class Dssp {
    // Ways to call mkdssp, fastest first. A way that fails on a chain is followed by the next.
    enum Way { SMALL, FULL };
public:
    // Finds the program. Throws Error with advice if there is none.
    explicit Dssp(const Settings& s);
    ~Dssp();

    // A call under way. Dropping it stops the program.
    class Call {
    public:
        Call() = default;
        Call(Call&& other) noexcept { *this = std::move(other); }
        Call& operator=(Call&& other) noexcept;
        ~Call();
        bool under_way() const { return child_.running(); }   // begun and not yet finished
    private:
        friend class Dssp;
        std::string input_, room_;   // room_: the folder that holds the files
        Way way_ = FULL;
        Child child_;
    };
    Call start(std::string input) const;
    // Returns the part of the output that the alignment engine reads; "listed" is the number of residues in it.
    // Throws ChainError if mkdssp fails on the chain, and Error if the program is too old or the machine is at fault.
    std::string finish(Call& call, int& listed) const;
    std::string run(std::string_view input, int& listed) const { Call call = start(std::string(input)); return finish(call, listed); }

    // Throws Error with advice if the version is too old or unknown. Costs nothing after a call that has succeeded.
    void confirm() const;
    const std::string& version() const { confirm(); return version_; }
    bool has_run() const { return done_; }
    // Throws Error if mkdssp has failed on every chain so far, which points to a fault of its installation.
    void check() const { if (failed_ && !done_) throw Error("mkdssp failed on every chain; check that it runs: " + path_); }
    // How many calls to keep under way so that "threads" processors stay busy.
    static unsigned abreast(unsigned threads) { return threads + threads / 2; }
private:
    void launch(Call& call, Way way) const;
    bool settle(Call& call, std::string& head, int& listed, std::string& fault) const;
    void learn(const std::string& version) const;
    std::string new_room() const;
    std::string path_, tmp_, data_;   // data_: the folder of the dictionaries
    std::vector<std::string> env_;
    std::vector<char*> vars_;
    mutable std::mutex lock_;
    mutable std::string version_;   // set once, before known_
    mutable std::atomic<bool> known_{false}, small_{false};   // small_: whether that way is open
    mutable std::unique_ptr<TempFolder> rooms_;
    mutable std::atomic<size_t> done_{0}, failed_{0}, made_{0};
};

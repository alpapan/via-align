// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The options of all commands.
#pragma once
#include "structure.hpp"
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

enum class Sort { score, z, both };
constexpr const char* SORT_NAMES[] = {"score", "z", "both"};
constexpr size_t SUPERPOSED_HITS = 100;   // default of --max-hits with --superpose, which writes a file for each hit
constexpr double EXHAUSTIVE_MIN_Z = 2;    // --exhaustive, which has no score to cut by, lists pairs from this Z on unless --min-z is given
constexpr Sort DEFAULT_SORT = Sort::both;

struct Settings {
    unsigned threads = 1;
    std::string tmp;                  // parent of the temporary folders
    std::string engines;              // folder of the two engines
    std::string mkdssp = "mkdssp";
    std::string address;              // of the prebuilt databases
    bool verbose = false;
    bool cache = false;               // keep the database made of a target folder for later calls
    std::string out = "-";
    // reading structures
    Kind kind = Kind::automatic, target_kind = Kind::automatic;
    const char* kind_option = "--input-kind";   // the option that sets the kind of the files being read
    int min_length = 10;
    std::string chain_list, file_list;
    uint64_t seed = 1;
    uint32_t first_key = 1;
    bool keep_order = false, skip_dssp = false, strict = false, by_key = false;
    // search stage
    bool plddt_filter = true, search_only = false, slow_disk = false, exhaustive = false, join = true;
    std::optional<double> min_score, keep_from;
    std::optional<size_t> max_hits;   // 0: no limit
    bool max_hits_given = false;
    size_t block_size = 0;            // 0: chosen from the number of chains
    std::string candidates, work, neighbours, runs;
    std::string stored, lines;        // of the command adjust: a table, and the search stage's lines for it
    size_t part = 1, parts = 1;
    // alignment stage and output
    double min_z = -std::numeric_limits<double>::infinity();
    bool min_z_given = false;
    Sort sort = DEFAULT_SORT;
    bool adjust = true;               // the search's alignments and third chains adjust the alignment of a pair
    bool links = true;                // the search stage hands over what that takes
    bool alignment = false, whole = false, residues = false, matrix = false, pairs_once = false, table = false, verify = false;
    std::string superpose, pairs;
    // True if --sort names an order that needs Z and is not the default.
    bool asks_for_z_order() const { return sort != Sort::score && sort != DEFAULT_SORT; }
};

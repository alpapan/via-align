// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The database: a folder of a few large files that hold all chains, each file in the order of the chains' keys.
//
//   VERSION     the format, and the version of mkdssp that was run
//   chains.tsv  key, name, source file, chain, residues, kind
//   backbone    per chain: residue numbers, letters, pLDDT and the atoms N, CA, C, O; enough for the search stage and the output table
//   atoms       per chain: the mmCIF text that the alignment engine reads
//   dssp        per chain: what the alignment engine reads of mkdssp's output, or the input for mkdssp if it hasn't been run yet
//   prepared/   the chains in the alignment engine's prepared form (may be absent); the part "packs" is not written
//   front       per chain: the search engine's prepared form (may be absent)
//   index       where each chain stands in these files, and the chains in the order of their names
//
// Structure files that serve one call alone become a database in memory (read_structures).
#pragma once
#include "settings.hpp"
#include "util.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

// What the output table needs of a chain.
struct Trace {
    std::vector<std::array<int32_t, 4>> ca;   // in thousandths of an Angstrom; the fourth number is 0
    std::string letters;
    Labels labels;
    std::vector<uint32_t> numbers;            // Residue::number of each residue; empty if they count from 1 without a gap
};

class Database {
public:
    static constexpr size_t NONE = ~size_t(0);
    explicit Database(const std::string& folder);
    ~Database();
    static bool is_one(const std::string& path);

    bool in_memory() const { return bool(made_); }   // made by read_structures; it has no folder
    const std::string& folder() const { return folder_; }
    const std::string& made_with() const { return made_with_; }   // the second line of VERSION
    size_t size() const { return count_; }
    uint32_t key(size_t k) const;                    // rises with k
    std::string_view name(size_t k) const;
    uint32_t residues(size_t k) const;
    bool predicted(size_t k) const;
    bool needs_dssp(size_t k) const;
    size_t find_name(std::string_view name) const;   // NONE if there is no such chain
    size_t find_key(uint32_t key) const;
    size_t by_name(size_t rank) const;               // the chain at this place in the order of names

    uint64_t fingerprint() const;                    // of the list of chains and the index
    uint64_t content() const;                        // a sum of the list of chains and the backbones, stored when the database was made

    Backbone backbone(size_t k) const { Backbone chain; backbone(k, chain); return chain; }
    void backbone(size_t k, Backbone& chain) const;
    Trace trace(size_t k) const;
    std::string atoms(size_t k) const;
    std::string dssp(size_t k) const;                // empty if mkdssp failed on the chain
    struct Texts { std::string atoms, dssp; };
    Texts texts(size_t k) const;                     // both at once, which is quicker for a database in memory
    bool texts_at_hand(size_t k) const;              // they lie in memory as they are

    // The stored form of a chain. PACK and FRONT are empty where the database lacks them; a lack of another part throws Error.
    enum Part { BACKBONE, ATOMS, DSSP, PACK, FRONT, PARTS };
    bool has(Part part) const { return !missing_[part]; }
    std::string_view stored(size_t k, Part part) const;
    std::string file(Part part) const;               // where a part is stored, and where in that file a chain begins
    uint64_t offset(size_t k, Part part) const;
    std::string_view line(size_t k) const;           // its line of chains.tsv, without the line end
    // Asks the system to fetch a part of the chains [from, to) from the disk, without waiting for it.
    void prefetch(size_t from, size_t to, Part part) const;

    struct Made;

private:
    friend std::shared_ptr<const Database> read_structures(const std::vector<std::string>&, const Settings&, bool, size_t&);
    explicit Database(std::unique_ptr<Made> made);
    void open(const std::string& folder);
    const char* record(size_t k) const;
    template <class Unpack> auto unpacked(size_t k, Part part, Unpack unpack) const;
    std::string folder_, made_with_;
    size_t count_ = 0;
    std::string_view index_, table_;
    Mapped index_file_, table_file_, data_[PARTS];
    bool missing_[PARTS] = {};
    std::unique_ptr<Made> made_;
};

// The key as the engines see it: six or more hexadecimal digits.
std::string key_text(uint32_t key);

// Makes a database from structure files and folders. Returns the number of files or chains that could not be used; each has been reported.
// An input may end in ":CHAIN" to take one chain of a file. The error messages are kept in the file "unusable", and the stamp, if given, in "source".
size_t create_db(const std::vector<std::string>& inputs, const std::string& db, const Settings& s, const std::string& stamp = "");

// The same without mkdssp and without a folder, for this call alone. "failed" grows by the number of files or chains that could not be used.
// keep_texts: all chains will be aligned. Else atoms() and dssp() read the chain's file again, which must not change meanwhile.
std::shared_ptr<const Database> read_structures(const std::vector<std::string>& inputs, const Settings& s, bool keep_texts, size_t& failed);

// A number that changes when the input files or the options that read them change.
std::string input_stamp(const std::vector<std::string>& inputs, const Settings& s);

// Copies the chains named in a file, with their keys and in the order of these. Returns the number of names that were not found.
size_t create_sub_db(const std::string& list, const std::vector<std::string>& sources, const std::string& db);

// Writes NAME.cif and NAME.dssp.mmcif for each chain.
size_t extract(const Database& db, const std::string& folder, const Settings& s);

bool is_structure_name(std::string_view path);
std::vector<std::string> read_names(const std::string& list);

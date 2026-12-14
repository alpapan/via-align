// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// A table of aligned pairs, stored so that all rows of one chain can be read without reading the rest.
// The keys of a table are running numbers of the chains. Its folder lists its parts in parts.tsv. A part holds the pairs between two ranges of keys, in three files:
// NAME.lo (each pair once, under its lower key), NAME.hi (the same pairs under their higher key) and NAME.idx (where the frames of both begin).
// A frame holds the rows of 16 consecutive keys, column by column, each column compressed by zlib.
// The last line of parts.tsv holds a checksum of the lines before it, and each entry of NAME.idx a check number of its frame's place.
#pragma once
#include "util.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

struct Block { uint32_t owner, partner, length; };   // positions from 1

struct TableRow {
    static constexpr int32_t NO_OWN = INT32_MIN, NOTHING_ALIGNED = INT32_MIN, FAULT = INT32_MIN + 1;
    uint32_t owner = 0, partner = 0;   // keys
    int32_t score = 0;                 // the search's score x 100,000
    int32_t own = NO_OWN;              // the search's score for the pair by itself x 10,000
    int32_t z = NOTHING_ALIGNED;       // Z x 100, or one of the two marks
    std::vector<Block> blocks, whole;  // the reported alignment; the alignment as found
    bool has_whole = false;
    void turn();                       // the same row seen from the partner
    uint64_t hash() const;             // of all but "whole"; the same from either side
};

struct KeyRange { uint32_t first, last; bool holds(uint32_t k) const { return first <= k && k <= last; } };

struct TablePart {
    std::string name;
    KeyRange lo, hi;     // of the lower and the higher key of its pairs
    uint64_t rows, sum;  // sum: of the rows' hashes, modulo 2^64
    std::string line() const;   // its line in parts.tsv
};

// Collects rows in memory (about 70 bytes a row), in any order and from either side, and writes one part.
class TablePartWriter {
public:
    TablePartWriter(std::string folder, std::string name, KeyRange lo, KeyRange hi, bool durable);
    void add(TableRow row);
    TablePart finish(unsigned threads);   // throws Error if a pair came twice
private:
    struct At { uint32_t lo, hi; uint64_t offset; };
    std::vector<uint64_t> write_side(bool high, unsigned threads);
    std::string folder_; TablePart part_; bool durable_;
    std::vector<std::string> store_; std::vector<At> at_;
};

void write_parts_list(const std::string& folder, const std::string& lines, bool durable);

// Can be read by several threads at once.
class Table {
public:
    explicit Table(const std::string& folder);
    ~Table();
    // A table of the first format names chains by their keys, has no check numbers, and may store the alignment as found under the lower key alone.
    bool first_format() const { return first_format_; }
    void add_whole(TableRow& row) const;   // fills in the alignment as found if the row lacks it
    bool whole(const std::vector<uint32_t>& keys) const;   // the parts cover every pair of these keys, which rise
    bool holds(uint32_t key) const;
    // The rows of the chains with keys in this range, seen from these chains. once: just those whose partner has the higher key.
    std::vector<TableRow> rows_of(KeyRange keys, bool once = false) const;
    // Reads all rows and holds their numbers and sums against parts.tsv. Throws Error if they differ; returns the number of pairs.
    uint64_t verify(unsigned threads) const;
private:
    struct Files;
    const Files& files(size_t part) const;
    void frame(size_t part, bool high, uint64_t k, const std::function<void(const TableRow&)>& take) const;
    std::string folder_; std::vector<TablePart> parts_;
    bool first_format_ = false;
    std::unique_ptr<Files[]> files_;   // opened when first needed
};

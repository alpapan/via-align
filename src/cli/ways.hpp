// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Writes the links (src/align/links.hpp) through which the alignment engine finds ways from one chain to another.
#pragma once
#include "../align/links.hpp"
#include "chains.hpp"
#include "search_stage.hpp"
#include "table.hpp"
#include <string>
#include <string_view>
#include <vector>

// Fills a file with the links of the chains with these numbers: for each chain in turn its alignments with other chains, best first; then, in words of
// 8 bytes, the number of each chain that has links and where they begin and end, the count of these chains, and the size of all this.
// most: links a chain. From the search stage's alignments of each chain with its hits:
void links_of_hits(Output&& file, Range numbers, const std::vector<std::vector<Hit>>& hits, size_t most, const Chains& chains, unsigned threads);
// From aligned rows. rows(from, to, take) hands take(k, row, turned) all rows of the numbers k in [from, to), seen from k.
using TakeRow = std::function<void(size_t, const TableRow&, bool)>;
void links_of_rows(Output&& file, Range numbers, const std::function<void(size_t, size_t, const TakeRow&)>& rows, size_t most, const Chains& chains, unsigned threads);
// From the search stage's lines between hits, for the chains that they name first, or just for those in "only". Several such texts may be appended to one file.
void links_among(Output&& file, std::string_view lines, const Chains& chains, std::vector<uint32_t>* only);

// The best hit that is a copy of the query, or UINT32_MAX.
uint32_t twin_of(uint32_t query, const std::vector<Hit>& hits, const Chains& queries, const Chains& targets);

// Files of links.
class Links {
public:
    // number: under which number the links of each chain are kept; without it, under its place.
    explicit Links(const std::vector<uint32_t>* number = nullptr) : number_(number) {}
    // The file holds the links of these numbers, for rows of these askers. Files come by askers, then by numbers.
    void take(Range numbers, const std::string& file, Range askers = {0, SIZE_MAX}) { files_.push_back({numbers, askers, file, Mapped(file)}); }
    size_t files() const { return files_.size(); }
    const std::string& file(size_t k) const { return files_[k].path; }
    // The file that holds the links of a chain for a row of "asker", and these links.
    std::pair<size_t, std::string_view> of(uint32_t chain, uint32_t asker) const;
    // Appends where they lie: the file, counted from "first", and the range of bytes.
    void append_place(uint32_t chain, uint32_t asker, size_t first, std::string& out) const;
private:
    struct File { Range numbers, askers; std::string path; Mapped bytes; };
    const std::vector<uint32_t>* number_;
    std::vector<File> files_;
};

// The links that the engine gets with the rows: those of the search stage, or in a second pass the rows of the first.
struct Ways {
    const Links *owners, *partners;
    const Links* back = nullptr;    // links of the partners that lead to owners, filed under these and asked for by the partner
    bool second = false;
    std::vector<uint32_t> twin{};   // twin_of() each query, if the queries aren't the targets
    void append_files(std::string& out) const;
    void append_cell(const TableRow& row, std::string& out) const;
};

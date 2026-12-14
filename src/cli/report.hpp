// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The output table.
#pragma once
#include "chains.hpp"
#include "table.hpp"
#include <string>
#include <vector>

constexpr int32_t NO_SCORE = INT32_MIN;                    // TableRow::score of a pair that was not searched for
constexpr int32_t NOT_ALIGNED = TableRow::FAULT;           // TableRow::z of a pair that was not aligned

// Where the table goes. On a terminal it is laid out for reading; otherwise it is tab-separated text, and a terminal gets the first rows of a file.
class Sheet {
public:
    // each_query: every query was asked for, so those without a row are told.
    Sheet(const std::string& path, const Chains& queries, const Chains& targets, const Settings& s, bool each_query = true);
    void write(std::string_view lines);
    void finish();
private:
    std::string laid_out(std::string_view table, bool details) const;
    Output out_;
    const Chains &queries_, &targets_;
    const Settings& s_;
    const std::string path_;
    const bool to_file_, for_reading_;
    std::string held_, first_rows_, last_query_;   // first_rows_: with the header
    size_t rows_ = 0, listed_queries_ = 0, of_query_ = 0, hidden_ = 0;   // hidden_: rows that the screen leaves out
    std::vector<bool> listed_;   // by query
};

std::string header(const Settings& s);

// A line of the table: a row, seen from its partner if "turned"; or, without a row, a text that is ready.
struct Shown { const TableRow* row; bool turned = false; std::string_view text = {}; };

// Hands over the lines in the same order, several at a time; owner and partner are places in the two sets of chains. Writes the superpositions if they are asked for.
void lines_of(const std::vector<Shown>& lines, const Chains& queries, const Chains& targets, const Settings& s, const std::function<void(std::string_view)>& take);

// Names or counts the queries that have no row.
void tell_no_hits(const std::vector<std::string_view>& names, const Settings& s);

// Says where the superpositions that lines_of wrote are.
void tell_superposed(const Settings& s);

// Asks the system to fetch from the disk what lines_of will read for these rows.
void fetch_traces(const std::vector<TableRow>& rows, const Chains& queries, const Chains& targets);

// Takes the lines of one query, from place "from" on, which are in the order of score and name. Drops those under --min-z and follows --sort.
void select_and_sort(std::vector<Shown>& lines, size_t from, const Settings& s);

// The places of the chains in the order of their names.
std::vector<uint32_t> by_name(const Chains& chains);

// Merges files of lines that are each in the order of the output table and hold other queries.
void join_lines(const std::vector<std::string>& files, Sheet& out);

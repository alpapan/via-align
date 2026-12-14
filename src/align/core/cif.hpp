// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Minimal mmCIF parser: splits the text into tokens and delivers one category at a time as a table. All string_view
// results point into the caller's text buffer, which must outlive them. No validation and no exceptions; malformed
// input gives short or odd tables, not errors.

#pragma once
#include <string>
#include <string_view>
#include <vector>

namespace cif {

// Splits one line of a loop_ body into fields separated by blanks or tabs; out is cleared first. A field in single or
// double quotes is returned without the quotes; the closing quote must be followed by a blank, a tab or the end of the
// line, otherwise the opening quote is treated as an ordinary character.
void split_row(std::string_view line, std::vector<std::string_view>& out);

// Returns s without leading and trailing white space (space, tab to carriage return, and bytes 0x1c to 0x1f).
std::string_view strip(std::string_view s);

// One mmCIF category, either a loop_ or a run of single name/value lines (then it has one row). The values are views
// into the text given to the Reader.
struct Table {
    std::string category;                  // part of the tag before the dot, e.g. _atom_site
    std::vector<std::string> items;        // column names: part of each tag after the dot
    std::vector<std::string_view> values;  // row-major, quotes removed; '.' and '?' kept as is

    // Number of complete rows; a trailing incomplete row is not counted.
    size_t rows() const { return items.empty() ? 0 : values.size() / items.size(); }

    // Index of the column with this exact (case-sensitive) name, or -1 if absent.
    int column(std::string_view item) const;
    // Cell value without bounds checks: row must be below rows() and col must be a valid index, not -1.
    std::string_view at(size_t row, int col) const { return values[row * items.size() + size_t(col)]; }
};

// Forward-only reader over a whole mmCIF text. It keeps only a view, so the text must stay alive and unchanged while
// the Reader and its tables are in use.
class Reader {
public:
    explicit Reader(std::string_view text) : t_(text) {}

    // Overwrites out with the next category that has at least one item and returns true; returns false at the end of
    // the text. data_ headers and stray values are skipped. A loop_ takes its category name from its first tag only.
    bool next(Table& out);

private:
    // Token kinds: END is the end of the text, WORD is a bare token (tag, keyword or unquoted value), VALUE is a quoted
    // string or a semicolon text block, which is never a tag or keyword.
    enum Kind { END, WORD, VALUE };

    // Reads the next token into v, skipping white space and # comments, and records the start state for push_back().
    Kind token(std::string_view& v);
    // Undoes the last token() call so that the same token is read again; only one level of undo.
    void push_back() {
        pos_ = last_;
        bol_ = last_bol_;
    }
    std::string_view t_;
    size_t pos_ = 0, last_ = 0;          // read offset; offset before the last token
    bool bol_ = true, last_bol_ = true;  // at line start, where ';' opens a text block
};

}  // namespace cif

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Minimal mmCIF tokenizer and table reader: splits text into tokens and groups them into categories. All returned
// string_views point into the caller's text, which must outlive them. Malformed input is tolerated, never reported:
// unclosed quotes become plain words, stray values are skipped.

#include "cif.hpp"

namespace cif {

// Separator between fields within one line.
static inline bool blank(char c) { return c == ' ' || c == '\t'; }

// Wider whitespace set used by strip: space, tab to carriage return, and the control codes 0x1c to 0x1f.
static inline bool space(char c) { return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1c && c <= 0x1f); }

std::string_view strip(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && space(s[a])) ++a;
    while (b > a && space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

// Works on a single line: no comments, no multi-line text fields, only blanks and quotes are special.
void split_row(std::string_view s, std::vector<std::string_view>& out) {
    out.clear();
    const size_t n = s.size();
    size_t p = 0;
    while (p < n) {
        if (blank(s[p])) {
            ++p;
            continue;
        }
        const char c = s[p];
        if (c == '\'' || c == '"') {
            size_t j = p + 1;
            bool closed = false;
            for (; j < n; ++j)
                // A quote closes the field only when a blank or the end of line follows, so names like C5' inside
                // quotes survive.
                if (s[j] == c && (j + 1 == n || blank(s[j + 1]))) {
                    closed = true;
                    break;
                }
            if (closed) {
                out.push_back(s.substr(p + 1, j - p - 1));
                p = j + 1;
                continue;
            }
        }
        // Plain field, or a field with an unclosed quote, which keeps its quote character.
        size_t j = p;
        while (j < n && !blank(s[j])) ++j;
        out.push_back(s.substr(p, j - p));
        p = j;
    }
}

int Table::column(std::string_view item) const {
    for (size_t i = 0; i < items.size(); ++i)
        if (items[i] == item) return int(i);
    return -1;
}

// Returns the next token. WORD is unquoted text (may be a keyword or an item name); VALUE is quoted or multi-line text
// and is always data.
Reader::Kind Reader::token(std::string_view& v) {
    // Save the state so that push_back() can undo this one call.
    last_ = pos_;
    last_bol_ = bol_;
    const size_t n = t_.size();
    for (;;) {
        if (pos_ >= n) return END;
        const char c = t_[pos_];
        if (c == '\n') {
            ++pos_;
            bol_ = true;
            continue;
        }
        // Text field: starts with ';' in the first column and runs to the next line that starts with ';'. Inner
        // newlines are kept.
        if (bol_ && c == ';') {
            const size_t from = pos_ + 1;
            size_t q = t_.find("\n;", pos_);
            // Unterminated text field: take the rest of the input.
            if (q == std::string_view::npos) {
                v = t_.substr(from);
                pos_ = n;
                return VALUE;
            }
            v = t_.substr(from, q - from);
            pos_ = q + 2;
            bol_ = false;
            return VALUE;
        }
        if (c == ' ' || c == '\t' || c == '\r') {
            ++pos_;
            bol_ = false;
            continue;
        }
        // Comment up to the end of line; '#' inside a word does not reach this test.
        if (c == '#') {
            while (pos_ < n && t_[pos_] != '\n') ++pos_;
            continue;
        }
        bol_ = false;
        if (c == '\'' || c == '"') {
            // Quoted value on one line; the closing quote must be followed by whitespace or the end of input. Without
            // one, fall through to a plain word.
            for (size_t j = pos_ + 1; j < n && t_[j] != '\n'; ++j)
                if (t_[j] == c &&
                    (j + 1 == n || t_[j + 1] == ' ' || t_[j + 1] == '\t' || t_[j + 1] == '\n' || t_[j + 1] == '\r')) {
                    v = t_.substr(pos_ + 1, j - pos_ - 1);
                    pos_ = j + 1;
                    return VALUE;
                }
        }
        size_t j = pos_;
        while (j < n && t_[j] != ' ' && t_[j] != '\t' && t_[j] != '\n' && t_[j] != '\r') ++j;
        v = t_.substr(pos_, j - pos_);
        pos_ = j;
        return WORD;
    }
}

// True if v starts with w, ignoring the case of v. w must be lower case. Callers that need an exact match also check
// the length.
static bool is_word(std::string_view v, const char* w) {
    size_t i = 0;
    for (; w[i]; ++i) {
        if (i >= v.size()) return false;
        char c = v[i];
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (c != w[i]) return false;
    }
    return true;
}

// Both mmCIF forms give the same Table: a loop_ block gives many rows, a run of "_category.item value" pairs gives one
// row.
bool Reader::next(Table& out) {
    out.category.clear();
    out.items.clear();
    out.values.clear();
    std::string_view v;
    for (;;) {
        Kind k = token(v);
        if (k == END) return false;
        // Values outside any table and data_ block headers are skipped.
        if (k == VALUE) continue;
        if (is_word(v, "data_")) continue;
        if (is_word(v, "loop_") && v.size() == 5) {
            // Loop header: item names; the category, with its leading underscore, is taken from the first name.
            for (;;) {
                k = token(v);
                if (k != WORD || v.empty() || v[0] != '_') break;
                size_t dot = v.find('.');
                if (dot == std::string_view::npos) dot = v.size();
                if (out.items.empty()) out.category.assign(v.substr(0, dot));
                out.items.emplace_back(dot < v.size() ? v.substr(dot + 1) : std::string_view());
            }
            // Loop body: values up to the next item name or keyword, which is handed back for the next call.
            for (;;) {
                if (k == END) break;
                if (k == WORD && (v[0] == '_' || (is_word(v, "loop_") && v.size() == 5) || is_word(v, "data_"))) {
                    push_back();
                    break;
                }
                out.values.push_back(v);  // count is not checked against the column count
                k = token(v);
            }
            if (out.items.empty()) continue;
            return true;
        }
        // Name and value pairs: collect them while the category stays the same.
        if (v[0] == '_') {
            for (;;) {
                size_t dot = v.find('.');
                if (dot == std::string_view::npos) dot = v.size();
                if (out.items.empty()) out.category.assign(v.substr(0, dot));
                else if (v.substr(0, dot) != out.category) {
                    push_back();
                    break;
                }
                std::string_view name = dot < v.size() ? v.substr(dot + 1) : std::string_view();
                std::string_view val;
                Kind kv = token(val);
                if (kv == END) break;  // a name without a value at end of input is dropped
                out.items.emplace_back(name);
                out.values.push_back(val);
                k = token(v);
                if (k == END) break;
                if (k != WORD || v[0] != '_') {
                    push_back();
                    break;
                }
            }
            if (out.items.empty()) continue;
            return true;
        }
    }
}

}  // namespace cif

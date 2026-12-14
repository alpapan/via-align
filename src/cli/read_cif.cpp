// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "atoms.hpp"
#include <algorithm>
#include <map>
#include <strings.h>

namespace {
bool starts_nocase(View text, View start) { return text.size() >= start.size() && strncasecmp(text.data(), start.data(), start.size()) == 0; }

// Appends the tokens of one line. A quote closes only before white space; "#" at the start of a token opens a comment.
void split(View line, std::vector<View>& tokens) {
    const char *p = line.data(), *const end = p + line.size();
    for (;;) {
        while (p < end && blank(*p)) ++p;
        if (p == end || *p == '#') return;
        const char* e = p + 1;
        if (quote(*p)) {
            while (e < end && !(*e == *p && (e + 1 == end || blank(e[1])))) ++e;
            e += e < end;
        } else {
            while (e < end && !blank(*e)) ++e;
        }
        tokens.emplace_back(p, size_t(e - p));
        p = e;
    }
}

// The values of two items of a category such as "_entity.", row by row; nothing if they can't be read.
std::vector<std::pair<View, View>> two_items(View text, const std::string& category, View first, View second) {
    const size_t start = text.find("\n" + category);
    if (start == View::npos) return {};
    std::vector<View> items, values;
    Lines lines{text, start + 1};
    for (View line; lines.next(line);) {
        const bool item = starts_with(line, category);
        if (starts_with(line, "#") || starts_with(line, "loop_") || (starts_with(line, "_") && !item)) break;
        if (starts_with(line, ";")) {   // a text of several lines
            const size_t from = size_t(line.data() - text.data()) + 1, end = std::min(text.find("\n;", from), text.size());
            values.push_back(text.substr(from, end - from));
            lines.at = end + 2;
            continue;
        }
        const size_t had = values.size();
        split(line, values);
        if (item) { items.push_back(values[had].substr(category.size())); values.erase(values.begin() + long(had)); }
    }
    const size_t a = size_t(std::find(items.begin(), items.end(), first) - items.begin()), b = size_t(std::find(items.begin(), items.end(), second) - items.begin());
    std::vector<std::pair<View, View>> rows;
    if (a < items.size() && b < items.size() && values.size() % items.size() == 0)
        for (size_t k = 0; k < values.size(); k += items.size()) rows.emplace_back(unquote(values[k + a]), unquote(values[k + b]));
    return rows;
}

// The lowest code of a character, and the highest below 128.
std::pair<uint8_t, uint8_t> range_of(View text) {
    uint8_t low = 255, high = 0;
    for (const char c : text) { low = std::min(low, uint8_t(c)); high = std::max(high, uint8_t(c + 128)); }
    return {low, uint8_t(high - 128)};
}
}  // namespace

std::string cif_title(View text, View chain) {
    const auto given = [](View v) { return !v.empty() && v != "?" && v != "."; };
    View entity;
    for (const auto& [id, chains] : two_items(text, "_entity_poly.", "entity_id", "pdbx_strand_id"))
        for (const View c : split_at(chains, ',')) if (entity.empty() && trim(c) == chain) entity = id;
    for (const auto& [id, name] : two_items(text, "_entity.", "id", "pdbx_description")) if (!entity.empty() && id == entity && given(name)) return std::string(name);
    for (const auto& [id, title] : two_items(text, "_struct.", "entry_id", "title")) if (given(title)) return std::string(title);
    return "";
}

void CifFile::scan(View text, const std::function<void(const std::vector<View>&, View)>& take) {
    Lines lines{text};
    std::vector<View> tokens;
    enum { OUTSIDE, HEAD, BODY } place = OUTSIDE;   // with respect to a loop
    bool in_sites = false, in_metric = false, in_exptl = false, seen_block = false, seen_sites = false;
    View line;
    const char* row_start = nullptr;
    size_t number = 0;
    while (lines.next(line)) {
        ++number;
        if (!line.empty() && line[0] == ';') {   // a text field
            if (in_sites && place != OUTSIDE) throw Error("line " + std::to_string(number) + ": a text field among the atoms");
            while (lines.next(line) && (++number, line.empty() || line[0] != ';')) {}
            if (place == HEAD) place = BODY;
            continue;
        }
        const View word = trim(line);
        if (word.empty()) continue;
        closed = true;
        if (word[0] == '#') { ruled = true; continue; }
        const bool is_item = word[0] == '_', is_loop = (word[0] | 32) == 'l' && starts_nocase(word, "loop_"), is_block = (word[0] | 32) == 'd' && starts_nocase(word, "data_");
        if (place == BODY && in_sites && !is_item && !is_loop && !is_block) {
            if (tokens.empty()) row_start = line.data();
            closed = false;
            split(line, tokens);
            if (tokens.size() < items.size()) continue;
            if (tokens.size() > items.size())
                throw Error("line " + std::to_string(number) + ": " + std::to_string(tokens.size()) + " values where the atom_site loop names " + std::to_string(items.size()));
            take(tokens, View(row_start, size_t(line.data() + line.size() - row_start)));
            tokens.clear();
            continue;
        }
        if (is_block) {
            if (seen_block && seen_sites) break;   // the first block with atoms is the one read
            seen_block = true; place = OUTSIDE; in_sites = false;
            block = word.substr(5, word.find_first_of(" \t") - 5);
        } else if (is_loop) {
            if (!tokens.empty()) break;
            place = HEAD; in_sites = in_exptl = false;
        } else if (is_item) {
            if (!tokens.empty()) break;
            if (place == BODY) { place = OUTSIDE; in_sites = false; }
            in_metric = starts_nocase(word, "_ma_qa_metric.");
            const bool method = starts_nocase(word, "_exptl.method") && (word.size() == 13 || blank(word[13]));
            in_exptl = method || (in_exptl && place == HEAD);
            if (place == HEAD && starts_nocase(word, "_atom_site.") && !seen_sites) { in_sites = true; items.push_back(word.substr(11)); }
        } else if (place == HEAD) {
            place = BODY;
            if (in_sites) {
                seen_sites = true;
                std::map<std::string, int> first;
                for (size_t k = 0; k < items.size(); ++k) first.try_emplace(lower(items[k]), int(k));
                for (int k = 0; k < ITEMS; ++k) { const auto at = first.find(lower(ITEM_NAMES[k])); column[k] = at == first.end() ? -1 : at->second; }
                marker = std::find(items.begin(), items.end(), View(MARKER)) != items.end();
                lines.at = size_t(line.data() - text.data()); --number;   // this line is the first row
                continue;
            }
        }
        if (in_metric && lower(word).find("plddt") != std::string::npos) plddt = true;
        if (in_exptl && names_experiment(word.substr(starts_with(word, block) ? block.size() : 0))) solved = true;
    }
    if (!tokens.empty()) throw Error("the last atom_site row is incomplete; the file may be cut short");
    if (!seen_sites) throw Error("no atom_site loop: the file holds no atoms");
    const auto need = [&](Item a, Item b) {
        if (column[a] < 0 && column[b] < 0) throw Error(std::string("the atom_site loop lacks the item ") + ITEM_NAMES[a]);
    };
    need(X, X); need(Y, Y); need(Z, Z); need(NAME, AUTH_NAME); need(COMP, AUTH_COMP); need(AUTH_SEQ, SEQ); need(CHAIN, ASYM);
}

std::vector<CifFile::Part> CifFile::first_model(View text) {
    std::vector<Part> parts;
    std::map<View, size_t> place;
    View model;
    size_t last = 0;
    scan(text, [&](const std::vector<View>& tokens, View row) {
        const View this_model = value(tokens, MODEL, MODEL), chain = value(tokens, CHAIN, ASYM);
        if (parts.empty()) model = this_model;
        if (this_model != model) { more_models = true; return; }
        if (parts.empty() || chain != parts[last].id) {
            const auto [at, fresh] = place.try_emplace(chain, parts.size());
            if (fresh) parts.push_back({chain, {}});
            last = at->second;
        }
        parts[last].rows.push_back(row);
    });
    return parts;
}

void CifFile::read(const Part& part, Chain& out) const {
    if (part.rows.size() >= INT32_MAX) throw Error("too many atoms");
    out.id = out.word(part.id);
    const View first = part.rows[0];
    bool copy = first.size() + 1 >= ROW_MIN && first.size() + 1 <= ROW_MAX && !blank(first[0]);
    for (int k = 0; k < ITEMS; ++k) copy = copy && column[k] >= 0 && items[size_t(column[k])] == ITEM_NAMES[k];
    std::vector<View> tokens;
    std::vector<size_t> starts;   // of the first row's values
    for (const View row : part.rows) {
        tokens.clear();
        Lines lines{row};
        for (View line; lines.next(line);) split(line, tokens);
        if (copy && starts.empty()) {
            for (View t : tokens) starts.push_back(size_t(t.data() - row.data()));
            starts.push_back(row.size() + 1);
            for (Item k : {NAME, COMP, ASYM, SEQ, INS, AUTH_SEQ}) copy = copy && starts[size_t(column[k]) + 1] - starts[size_t(column[k])] - 1 <= NAME_MAX_WIDTH;
        }
        const auto own = [&](Item k) { return column[k] >= 0 ? tokens[size_t(column[k])] : View(); };
        const View name = value(tokens, NAME, AUTH_NAME), comp = value(tokens, COMP, AUTH_COMP), number = value(tokens, AUTH_SEQ, SEQ);
        const auto [low, high] = range_of(row);
        if (copy) {
            copy = row.size() == first.size() && low >= ' ' && name == own(NAME) && comp == own(COMP) && number == own(AUTH_SEQ) && part.id == own(CHAIN);
            // The alignment engine takes a number with a plus sign for none, so such a row is written anew.
            for (size_t c = 0; c < tokens.size(); ++c)
                copy &= size_t(tokens[c].data() - row.data()) == starts[c] && tokens[c][0] != '+' && !(quote(tokens[c][0]) && tokens[c].find(' ') != View::npos);
        }
        Run run;
        run.group = out.word(own(GROUP)); run.comp = out.word(comp); run.asym = out.word(own(ASYM)); run.entity = out.word(own(ENTITY));
        run.seq = out.word(own(SEQ)); run.ins = out.word(own(INS)); run.number = out.word(number);
        const Run* last = out.runs.empty() ? nullptr : &out.runs.back();
        if (!last || run.seq != last->seq || run.number != last->number || run.comp != last->comp || run.ins != last->ins || run.asym != last->asym ||
            run.entity != last->entity || run.group != last->group)
            out.open(run);
        Atom& a = out.atoms.emplace_back();
        a.row = row;
        a.role = out.role_of(a.name = out.word(name));
        a.element = out.word(own(ELEMENT)); a.alt = out.word(own(ALT));
        a.occ = out.word(own(OCC), false); a.b = out.word(own(B)); a.charge = out.word(own(CHARGE));
        uint64_t fields[3];
        for (int d = 0; d < 3; ++d) { a.at[d] = out.word(own(Item(X + d)), false); fields[d] = a.at[d].held() ? a.at[d].flush_right() : 0; }
        size_t longest = 0;
        for (View t : tokens) longest = std::max(longest, t.size());
        if (low < ' ' || high == 127 || longest > VALUE_MAX)
            for (Item k : {ID, X, Y, Z, OCC, B, AUTH_COMP, AUTH_NAME, MODEL}) a.flags |= faults(own(k)) & Atom::BAD;
        if (low < ' ' || high == 127 || longest > VALUE_MAX || quote(name[0]) || quote(a.alt.first()) || quote(a.charge.first()))
            for (View v : {name, own(ALT), own(CHARGE)}) a.flags |= faults(v);
        out.add(fields);
    }
    out.can_copy = copy;
}

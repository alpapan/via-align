// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "atoms.hpp"
#include <algorithm>
#include <map>
#include <unordered_set>

namespace {
constexpr size_t WIDTH = 80;   // of a record; nothing beyond is read

View columns(View line, size_t from, size_t to) { return from > line.size() ? View() : trim(line.substr(from - 1, to - from + 1)); }

// Whether the characters are all printable ASCII; 16 <= size.
bool printable(const char* at, size_t size) {
    typedef signed char Sixteen __attribute__((vector_size(16)));
    typedef unsigned char Codes __attribute__((vector_size(16)));
    const auto fine = [](const char* p) { return Sixteen(load<Codes>(p) + 1) > ' '; };   // 127 and up turn negative or 0
    Sixteen all = fine(at + size - 16);
    for (size_t k = 0; k + 16 < size; k += 16) all &= fine(at + k);
    uint64_t half[2];
    std::memcpy(half, &all, 16);
    return !~(half[0] & half[1]);
}

bool has_byte(uint64_t v, char c) { v ^= Word::ONES * uint8_t(c); return (v - Word::ONES) & ~v & Word::TOPS; }

// A value of at most four characters as an mmCIF token.
Word token(Word w, size_t size, Word if_empty) {
    if (!size) return if_empty;
    constexpr uint64_t FROM_BLANK = 1ull << ('_' - ' ') | 1ull << ('#' - ' ') | 1ull << ('$' - ' ') | 1ull << ('[' - ' ') | 1ull << (']' - ' ') | 1ull << (';' - ' ');
    const unsigned first = unsigned(uint8_t(w.first())) - ' ', bits = unsigned(8 * size);
    const bool double_quote = has_byte(w.bits, '"');
    if (!double_quote && !has_byte(w.bits, '\'') && !has_byte(w.bits | ~0ull << bits, ' ') && !(first < 64 && FROM_BLANK >> first & 1)) return w;
    const uint64_t mark = double_quote ? '\'' : '"';
    return Word((w.bits << 8 | mark) ^ (mark ^ ' ') << (bits + 8));
}

Word short_word(View v) { Word w; v.copy(reinterpret_cast<char*>(&w.bits), 8); return w; }
Word token(Word w, Word if_empty) { return token(w, w.held_size(), if_empty); }
Word token(View v, Word if_empty) { return token(short_word(v), v.size(), if_empty); }

// The columns [from, to] of a clean record.
template <size_t from, size_t to> uint64_t field(const char* record) {
    constexpr uint64_t wanted = ~0ull >> 8 * (7 - (to - from));
    return (load<uint64_t>(record + from - 1) & wanted) | (Word::BLANKS & ~wanted);
}

// The standard name for a name that simulation programs give to a protonation state or a terminal residue; empty for other names.
Word standard_name(Word name) {
    if (!known(name).standard.empty() || name.held_size() != 4 || (name.first() != 'N' && name.first() != 'C')) return known(name).standard;
    const Word rest(name.bits >> 8 | Word::BLANKS << 56);
    return known(rest).letter != 'X' ? rest : known(rest).standard;
}
}  // namespace

std::string pdb_title(View text, View chain) {
    std::string title, compounds;
    Lines lines{text};
    for (View line; lines.next(line) && !starts_with(line, "ATOM  ");) {
        if (starts_with(line, "TITLE ")) title.append(columns(line, 11, WIDTH)) += ' ';
        if (starts_with(line, "COMPND")) compounds.append(columns(line, 11, WIDTH)) += ' ';
    }
    View molecule;
    for (View entry : split_at(compounds, ';')) {
        entry = trim(entry);
        if (starts_with(entry, "MOL_ID:")) molecule = {};
        if (starts_with(entry, "MOLECULE:")) molecule = entry.substr(9);
        if (starts_with(entry, "CHAIN:")) for (const View c : split_at(entry.substr(6), ',')) if (trim(c) == chain && !molecule.empty()) return std::string(molecule);
    }
    return title;
}

PdbFile::PdbFile(View text) : records_([]() -> auto& { thread_local std::vector<Record> kept; return kept; }()), end_(text.data() + text.size()) {
    constexpr size_t MOST_KEPT = 200000;   // records for which the memory is kept from file to file
    if (records_.capacity() > MOST_KEPT) std::vector<Record>().swap(records_);
    records_.clear();
    bool ended = false, after_ter = false;
    size_t number = 0, usual = WIDTH;   // the printable characters of the line before
    const char* last = nullptr;         // record
    for (const char *at = text.data(), *next; at < end_; at = next) {
        ++number;
        size_t size = usual;
        bool clean = size_t(end_ - at) > usual + 1 && (at[usual] == '\n' || (at[usual] == '\r' && at[usual + 1] == '\n')) && printable(at, usual);
        if (clean) {
            next = at + usual + 1 + (at[usual] == '\r');
        } else {
            const void* found = std::memchr(at, '\n', size_t(end_ - at));
            next = found ? static_cast<const char*>(found) + 1 : end_;
            size = size_t(next - at) - bool(found);
            const size_t used = std::min(size - (size && at[size - 1] == '\r'), WIDTH);
            if ((clean = used >= 16 && printable(at, used))) size = usual = used;
        }
        const View line(at, clean ? size_t(next - at) - (next[-1] == '\n') : size);
        if (starts_with(line, "ATOM") || starts_with(line, "HETATM")) {
            if (ended) { more_after_end = true; break; }
            if ((size < 54 || blank(at[53])) && trim(line).size() < 54) throw Error("line " + std::to_string(number) + ": an atom record without co-ordinates; the file may be cut short");
            if (records_.size() >= INT32_MAX) throw Error("too many atoms");
            if (!last || after_ter || load<uint64_t>(at + 17) != load<uint64_t>(last + 17) || load<uint16_t>(at + 25) != load<uint16_t>(last + 25) || *at != *last)
                pieces_.push_back({uint32_t(records_.size()), after_ter});
            Record& r = records_.emplace_back();
            r.at = last = at; r.size = uint32_t(std::min(size, WIDTH)); r.clean = clean;
            after_ter = false;
        } else if (starts_with(line, "TER")) {
            after_ter = true;
        } else if (starts_with(line, "ENDMDL") || starts_with(line, "MODEL ")) {
            if (last) { closed = true; more_models = View(at, size_t(end_ - at)).find("\nATOM") != View::npos; break; }
        } else if (trim(line) == "END") {
            closed = ended = last;
        } else if (starts_with(line, "HEADER")) {
            code = columns(line, 63, 66);
        } else if (starts_with(line, "TITLE ")) {
            const std::string title = lower(line);
            plddt = plddt || title.find("alphafold") != std::string::npos || title.find("esmfold") != std::string::npos;
        } else if (starts_with(line, "EXPDTA")) {
            solved = solved || names_experiment(line);
        }
    }
    if (!last) throw Error("neither an mmCIF file (no data_ line) nor a PDB file (no ATOM record)");
    plddt = plddt && !solved;
    share_out(after_ter);
}

// The record's line up to column 80, with a carriage return that ends it before.
View PdbFile::line(uint32_t record) const {
    const Record& r = records_[record];
    return {r.at, r.size + (r.clean && r.size < WIDTH && r.at + r.size < end_ && r.at[r.size] == '\r')};
}

// A new chain begins under an identifier in use if, after a TER record, the identifier is blank or a residue number comes again,
// or if the segment of a blank identifier changes.
void PdbFile::share_out(bool ter_at_end) {
    std::map<View, size_t> now;   // identifier in the file -> the chain that it stands for at this point
    struct Numbers { std::unordered_set<View> seen; size_t pieces = 0; };
    std::vector<Numbers> numbers;   // of each chain, filled in when they are asked for
    const auto has_number = [&](size_t chain, View residue) {
        numbers.resize(parts_.size());
        Numbers& n = numbers[chain];
        for (const auto& all = parts_[chain].pieces; n.pieces < all.size(); ++n.pieces) n.seen.insert({records_[pieces_[all[n.pieces]].from].at + 22, 5});
        return n.seen.count(residue) > 0;
    };
    const auto segment = [&](uint32_t record) {
        const View l = line(record);
        return l.size() > 73 && std::isalpha((unsigned char)l[72]) && (l[73] != ' ' || !columns(l, 77, 78).empty()) ? columns(l, 73, 76) : View();
    };
    const auto ter = [&](Part& part) { if (!part.before_ter) part.before_ter = part.pieces.size(); };
    const size_t count = pieces_.size();
    pieces_.push_back({uint32_t(records_.size()), true});
    size_t chain = 0, block_end = 0;
    View id;
    bool long_names = false;
    for (size_t k = 0; k < count; ++k) {
        const auto [from, after_ter] = pieces_[k];
        const char *at = records_[from].at, *before = k && !after_ter ? records_[from - 1].at : nullptr;
        if (k && after_ter) ter(parts_[chain]);
        if (before && !id.empty() && load<uint16_t>(at + 20) == load<uint16_t>(before + 20)) { parts_[chain].pieces.push_back(uint32_t(k)); continue; }
        // Column 21 belongs to a two-character chain identifier or to a four-character residue name. A run of records that agree in columns 21 and 22
        // has long names if all its names are known ones, or if it holds one name alone and goes on from a record with that column blank.
        if (k >= block_end && !blank(at[20])) {
            bool known_names = true, one_name = true;
            for (block_end = k; block_end == k || !pieces_[block_end].after_ter; ++block_end) {
                const char* other = records_[pieces_[block_end].from].at;
                if (load<uint16_t>(other + 20) != load<uint16_t>(at + 20)) break;
                known_names = known_names && !standard_name(short_word(trim({other + 17, 4}))).empty();
                one_name = one_name && load<uint32_t>(other + 17) == load<uint32_t>(at + 17);
            }
            long_names = known_names || (one_name && before && before[20] == ' ' && before[21] == at[21]);
        }
        id = trim({at + 20 + long_names, size_t(2 - long_names)});
        const auto known = now.find(id);
        bool fresh = known == now.end();
        if (!fresh && id.empty()) fresh = after_ter || (before && View(before + 17, 10) != View(at + 17, 10) && segment(from) != segment(from - 1));
        else if (!fresh) fresh = after_ter && has_number(known->second, {at + 22, 5});
        if (fresh) parts_.push_back({std::string(id), id.empty() || known != now.end(), {}});
        chain = fresh ? now[id] = parts_.size() - 1 : known->second;
        parts_[chain].pieces.push_back(uint32_t(k));
    }
    if (ter_at_end) ter(parts_[chain]);
    const View letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    size_t next = 0;
    for (Part& part : parts_) {
        if (!part.named_by_us) continue;
        while (next < letters.size() && now.count(letters.substr(next, 1))) ++next;
        part.id = next < letters.size() ? std::string(letters.substr(next, 1)) : "x" + std::to_string(next);
        ++next;
    }
}

void PdbFile::read(size_t chain, Chain& out) const {
    const Part& part = parts_[chain];
    out.id = part.named_by_us ? out.word(part.id) : token(View(part.id), "A");
    out.mended = true;
    struct Name { uint32_t columns = 0; uint8_t role = 0; Word word; };
    Name names[256];   // the atom names met last, by a hash of their columns
    char padded[WIDTH + 8];
    for (size_t k = 0; k < part.pieces.size(); ++k) {
        const uint32_t from = pieces_[part.pieces[k]].from, to = pieces_[part.pieces[k] + 1].from;
        const char* at = records_[from].at;
        const bool het = *at == 'H', long_name = at[20] != ' ' && (part.named_by_us || trim({at + 20, 2}) != part.id);
        const View name = trim({at + 17, size_t(3 + long_name)});
        const Word standard = het ? Word() : standard_name(short_word(name));
        Run run;
        run.group = het ? Word("HETATM") : Word("ATOM");
        run.comp = standard.empty() ? token(name.substr(0, 3), "UNK") : standard;
        run.number = token(trim({at + 22, 4}), "?");
        run.ins = token(trim({at + 26, 1}), "?");
        run.before_ter = k < part.before_ter;
        out.open(run);
        for (uint32_t i = from; i < to; ++i) {
            const Record& r = records_[i];
            uint64_t fields[3];
            if (r.clean) {
                const char* p = r.at;
                if (r.size < WIDTH || end_ - p < long(sizeof padded)) {
                    std::memset(padded, ' ', sizeof padded);
                    p = static_cast<char*>(std::memcpy(padded, p, r.size));
                }
                const uint32_t columns = load<uint32_t>(p + 12);
                Name& name = names[columns * 0x9e3779b1 >> 24];
                if (name.columns != columns) { name.columns = columns; name.role = out.role_of(name.word = token(Word::flush_left(field<13, 16>(p)), "?")); }
                for (int d = 0; d < 3; ++d) fields[d] = load<uint64_t>(p + 30 + 8 * d);
                const Word b = Word::flush_left(field<61, 66>(p));
                if (name.role == Atom::OTHER && p[16] == ' ' && !quote(name.word.first()) && out.can_skip(b) &&
                    (has_thousandths(fields[0]) & has_thousandths(fields[1]) & has_thousandths(fields[2]))) { ++out.skipped; continue; }
                Atom& a = out.atoms.emplace_back();
                a.name = name.word;
                a.role = name.role;
                a.alt = p[16] == ' ' ? Word(".") : token(Word(field<17, 17>(p)), ".");
                for (int d = 0; d < 3; ++d) a.at[d] = Word::flush_left(fields[d]);
                a.occ = Word::flush_left(field<55, 60>(p));
                a.b = b;
                a.element = Word::flush_left(field<77, 78>(p));
                if (quote(a.name.first()) || quote(a.alt.first())) a.flags = out.faults(a.name) | out.faults(a.alt);
            } else {
                const View l(r.at, r.size);
                Atom& a = out.atoms.emplace_back();
                a.role = out.role_of(a.name = token(columns(l, 13, 16), "?"));
                a.alt = token(columns(l, 17, 17), ".");
                for (size_t d = 0; d < 3; ++d) fields[d] = (a.at[d] = short_word(columns(l, 31 + 8 * d, 38 + 8 * d))).flush_right();
                a.occ = short_word(columns(l, 55, 60));
                a.b = short_word(columns(l, 61, 66));
                a.element = short_word(columns(l, 77, 78));
                for (const Word& w : {a.name, a.alt}) a.flags |= out.faults(w);
                for (const Word& w : {a.at[0], a.at[1], a.at[2], a.occ, a.b}) a.flags |= out.faults(w) & Atom::BAD;
            }
            out.add(fields);
        }
    }
}

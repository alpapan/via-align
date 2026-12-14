// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// A chain as the readers of PDB and mmCIF files hand it on: runs of atoms that agree in all values of their residue.
#pragma once
#include "structure.hpp"
#include "util.hpp"
#include <cstring>
#include <deque>
#include <unordered_map>

using View = std::string_view;

enum Item { GROUP, ID, ELEMENT, NAME, ALT, COMP, ASYM, ENTITY, SEQ, INS, X, Y, Z, OCC, B, CHARGE, AUTH_SEQ, AUTH_COMP, CHAIN, AUTH_NAME, MODEL, ITEMS };
extern const char* const ITEM_NAMES[ITEMS];

// The alignment engine takes a file for a predicted model if its atom_site loop has this item.
inline constexpr char MARKER[] = "pdbx_sifts_xref_db_acc";

// The alignment engine applies the pLDDT filter, and reads fastest, only if all rows have one length within these bounds (line end included)
// and the columns that name atoms and residues are at most 8 characters wide.
inline constexpr size_t ROW_MIN = 64, ROW_MAX = 127, NAME_MAX_WIDTH = 8;
inline constexpr size_t VALUE_MAX = 32;   // characters of any one value

inline bool blank(char c) { return (unsigned char)c <= ' '; }
inline bool quote(char c) { return c == '"' || c == '\''; }
inline View unquote(View v) { return v.size() >= 2 && quote(v[0]) && v.back() == v[0] ? v.substr(1, v.size() - 2) : v; }
bool to_double(View v, double& out);
bool names_experiment(View text);

struct Lines {
    View text;
    size_t at = 0;
    bool next(View& line) {
        if (at >= text.size()) return false;
        const size_t end = std::min(text.find('\n', at), text.size());
        line = text.substr(at, end - at);
        at = end + 1;
        return true;
    }
};

template <class T> T load(const char* at) { T v; std::memcpy(&v, at, sizeof v); return v; }
inline uint64_t turn_down(uint64_t v, unsigned bits) { return v >> (bits & 63) | v << (-bits & 63); }

// An mmCIF value, quotes included. Up to eight characters are held as they are, filled up with blanks; of a longer value the first character and its place in Chain's list.
struct Word {
    static constexpr uint64_t BLANKS = 0x2020202020202020, ONES = 0x0101010101010101, TOPS = 0x8080808080808080;
    uint64_t bits = BLANKS;
    constexpr Word() = default;
    constexpr explicit Word(uint64_t bits) : bits(bits) {}
    template <size_t N> constexpr Word(const char (&text)[N]) { for (size_t k = 0; k + 1 < N; ++k) bits ^= uint64_t(text[k] ^ ' ') << 8 * k; }
    // Of eight characters without control characters, which may begin with blanks.
    static Word flush_left(uint64_t field) { return Word(turn_down(field, unsigned(__builtin_ctzll((field ^ BLANKS) | uint64_t(1) << 63)) & 56)); }
    constexpr bool operator==(Word o) const { return bits == o.bits; }
    constexpr bool operator!=(Word o) const { return bits != o.bits; }
    bool held() const { return bits >> 56; }
    bool empty() const { return bits == BLANKS; }
    bool missing() const { return empty() || *this == "." || *this == "?"; }
    char first() const { return char(bits); }
    size_t held_size() const { return empty() ? 0 : 8 - size_t(__builtin_clzll(bits ^ BLANKS)) / 8; }
    uint64_t flush_right() const { return turn_down(bits, unsigned(8 * held_size())); }
};

// For look-ups of short names: empty if the text doesn't fit.
inline Word small_word(View v) {
    Word w;
    if (!v.empty() && v.size() <= 8 && !blank(v.back())) std::memcpy(&w.bits, v.data(), v.size());
    return w;
}

// Whether eight characters, flush right, are a number with one to four digits before the point and three after it.
inline bool has_thousandths(uint64_t field) {
    const uint64_t digits = field ^ 0x3030302e30303030, others = ((digits + 0x7676767676767676) | digits) & Word::TOPS;
    unsigned lead = unsigned(__builtin_ctzll((field ^ Word::BLANKS) | 1u << 24)) & 56;
    lead += char(field >> lead) == '-' ? 8 : 0;
    return lead <= 24 && others == (Word::TOPS & ((uint64_t(1) << lead) - 1)) && !char(digits >> 32);
}
// Eight digits, one a byte and the highest first, as a number.
inline uint32_t eight_digits(uint64_t d) {
    uint32_t value = 0;
    for (int k = 0; k < 8; ++k, d >>= 8) value = 10 * value + uint32_t(d & 0xff);
    return value;
}
// The value of such a number, in thousandths.
inline int32_t thousandths(uint64_t field) {
    const uint64_t digits = field & (field >> 4 & Word::ONES) * 15;   // digits alone have the bit 16
    const int32_t size = int32_t(eight_digits((digits << 8 & 0xffffffffff) | (digits & 0xffffff0000000000)));
    for (int k = 0; k < 4; ++k) if (char(field >> 8 * k) == '-') return -size;
    return size;
}
// The value in hundredths, if the word is a number without a sign that has two digits after the point.
inline bool hundredths(Word w, uint32_t& value) {
    const uint64_t field = w.flush_right(), digits = field ^ 0x30302e3030303030, others = ((digits + 0x7676767676767676) | digits) & Word::TOPS;
    const size_t size = w.held_size();
    if (!w.held() || size < 4 || others != (Word::TOPS & ((uint64_t(1) << (64 - 8 * size)) - 1)) || char(digits >> 40)) return false;
    const uint64_t only = field & (field >> 4 & Word::ONES) * 15;
    value = eight_digits((only << 8 & 0xffffffffffff) | (only & 0xffff000000000000));
    return true;
}

struct Atom {
    enum { OTHER = 4 };   // after Residue::N, CA, C and O
    enum { PLAIN = 1, BAD = 2, NO_NUMBER = 4, ODD = 8 };
    Word name, element, alt, at[3], occ, b, charge;
    View row;               // mmCIF input: the row as it stands in the file
    int32_t place[3];       // of backbone atoms that are PLAIN: the co-ordinates in thousandths
    uint8_t role = OTHER;   // Residue::N, CA, C or O, by its name
    // PLAIN: has_thousandths holds for the co-ordinates. BAD: a value is too long or holds a control character. NO_NUMBER: a co-ordinate is none.
    // ODD: a value wouldn't be read back as it was written.
    uint8_t flags = 0;
};

uint8_t faults(View value);   // Atom::BAD and ODD

struct Run {
    Word group, comp, asym, entity, seq, ins, number;   // number: the authors'
    uint32_t begin = 0, end = 0;                        // its atoms
    int32_t first[4] = {-1, -1, -1, -1};                // the first atom of each role; for CA the first that is carbon
    char letter = 'X', parent = 'X';                    // of a standard residue; of this or the amino acid that it derives from
    uint8_t flags = 0;                                  // those of any of its atoms, but PLAIN
    uint8_t top_b = 0;                                  // the highest B value: 0 if none is above 0, 1 if it is at most 1, else 2
    bool one_b = true;                                  // all atoms have the same text in the B column
    bool before_ter = false;                            // PDB input: it stands before the chain's first TER record
};

struct Chain {
    Word id;
    std::vector<Atom> atoms;
    std::vector<Run> runs;
    bool all_atoms = true;     // else only those that the backbone and the checks need
    size_t skipped = 0;        // atoms that were left out for that reason
    bool mended = false;       // an element was put right
    bool can_copy = false;     // mmCIF input: the rows have the shape that the alignment engine's quick reader takes

    void start(bool with_all_atoms);
    View text(const Word& w) const { return w.held() ? View(reinterpret_cast<const char*>(&w.bits), w.held_size()) : longs_[w.bits >> 8]; }
    bool all_held() const { return longs_.empty(); }
    View bare(const Word& w) const { return unquote(text(w)); }
    Word word(View v, bool comparable = true);   // the text must outlive the chain; comparable: equal texts give equal words
    Word keep(const std::string& v);
    uint8_t faults(const Word& w) const { return ::faults(text(w)); }

    // Begins a run; the caller has set its values.
    void open(Run run);
    // Whether an atom with these values adds nothing to the last run, if it has no role and no faults.
    bool can_skip(Word b) const { return !all_atoms && runs.back().begin != runs.back().end && b == last_b_; }
    // Takes atoms.back() into the last run. Its role is set. fields: its co-ordinates flush right, where they have at most eight characters.
    void add(const uint64_t (&fields)[3]) {
        Atom& a = atoms.back();
        Run& run = runs.back();
        const bool first = run.begin == run.end;
        if (a.element.bits - Word("A").bits >= 26) mend_element(a, run);
        if (has_thousandths(fields[0]) & has_thousandths(fields[1]) & has_thousandths(fields[2])) a.flags |= Atom::PLAIN; else check_place(a);
        if (first || a.b != last_b_) {
            run.one_b = first;
            if (run.top_b < 2) run.top_b = std::max(run.top_b, rank_b(a.b));
            last_b_ = a.b;
        }
        run.flags |= a.flags & ~Atom::PLAIN;
        if (a.role != Atom::OTHER) {
            if (a.flags & Atom::PLAIN) for (int d = 0; d < 3; ++d) a.place[d] = thousandths(fields[d]);
            if (run.first[a.role] < 0 && (a.role != Residue::CA || a.element == "C")) run.first[a.role] = int32_t(run.end);
        } else if (!all_atoms && !first && a.flags == Atom::PLAIN) {
            ++skipped;
            return atoms.pop_back();
        }
        ++run.end;
    }
    uint8_t role_of(const Word& name) const {
        const Word n = quote(name.first()) ? small_word(bare(name)) : name;
        return n == "CA" ? 1 : n == "C" ? 2 : n == "N" ? 0 : n == "O" ? 3 : 4;
    }
private:
    uint8_t rank_b(const Word& b) const;
    void check_place(Atom& a) const;
    void mend_element(Atom& a, const Run& run);
    Word last_b_;
    std::vector<View> longs_;
    std::unordered_map<View, uint64_t> place_of_;
    std::deque<std::string> kept_;
};

// What is known of a residue's name.
struct Known { Word name; char letter, parent; Word standard; };   // standard: the name of the residue, if this is a name that simulation programs give to one of its states
const Known& known(Word name);

// The chains of the first model of a PDB file.
class PdbFile {
public:
    explicit PdbFile(View text);
    View code;
    bool solved = false, plddt = false, more_after_end = false, more_models = false, closed = false;   // closed: END or ENDMDL follows the atoms
    size_t size() const { return parts_.size(); }
    View id(size_t chain) const { return parts_[chain].id; }
    bool named_by_us(size_t chain) const { return parts_[chain].named_by_us; }   // its identifier is blank or used twice
    void read(size_t chain, Chain& out) const;
private:
    struct Record { const char* at; uint32_t size; uint32_t clean; };   // clean: "size" printable characters; else the size is that of the line
    struct Piece { uint32_t from; bool after_ter; };                // records that agree in their type and in the columns 18 to 27
    struct Part { std::string id; bool named_by_us; std::vector<uint32_t> pieces; size_t before_ter = 0; };
    void share_out(bool ter_at_end);
    View line(uint32_t record) const;
    std::vector<Record>& records_;
    std::vector<Piece> pieces_;
    std::vector<Part> parts_;
    const char* end_;
};

// The name of a chain's molecule, else the title of the file, else "".
std::string pdb_title(View text, View chain);
std::string cif_title(View text, View chain);

// The head of an mmCIF file, and the rows of its atoms.
struct CifFile {
    View block;                  // the name after data_
    std::vector<View> items;     // the atom_site items, without the category
    int column[ITEMS];
    bool marker = false, solved = false, plddt = false, more_models = false;
    bool ruled = false, closed = false;   // there are lines of #; something follows the last atom
    // A row's value of the item, or of the second item where the first is missing.
    View value(const std::vector<View>& tokens, Item item, Item instead) const {
        const View v = column[item] >= 0 ? tokens[size_t(column[item])] : View();
        return (v.empty() || v == "." || v == "?") && column[instead] >= 0 ? tokens[size_t(column[instead])] : v;
    }
    // Reads the head of the file and hands every atom_site row to take(tokens, row).
    void scan(View text, const std::function<void(const std::vector<View>&, View)>& take);

    // The chains of the first model, in the order of the file. Their rows are taken apart only when they are read.
    struct Part { View id; std::vector<View> rows; };
    std::vector<Part> first_model(View text);
    void read(const Part& part, Chain& out) const;
};

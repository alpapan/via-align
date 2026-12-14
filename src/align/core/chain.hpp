// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Data model of one protein chain as read from NAME.cif and NAME.dssp.mmcif: atoms, residues (sites) and mkdssp rows.
// Plain data, filled by the readers.

#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

// Fixed-size, NUL-terminated text of at most N - 1 characters, stored inline without heap use.
template <size_t N>
struct Short {
    char s[N] = {0};

    // Copies v. A longer text is cut to N - 1 characters.
    void set(std::string_view v) {
        size_t n = v.size();
        if (n > N - 1) {
            n = N - 1;
        }
        std::memcpy(s, v.data(), n);
        s[n] = 0;
    }
    std::string_view view() const { return std::string_view(s); }
    bool empty() const { return s[0] == 0; }
    bool operator==(const Short& o) const { return std::strcmp(s, o.s) == 0; }
};

// One atom_site row of a kept residue. All alternate locations are stored; the user of the atoms chooses among them.
struct Atom {
    float x, y, z;     // position in Angstrom
    Short<6> name;     // label_atom_id without quotes, e.g. CA
    Short<4> element;  // type_symbol
};

// Bits of Site::has: which of the named atoms of the residue have coordinates.
enum : uint8_t { HAS_N = 1, HAS_CA = 2, HAS_C = 4, HAS_O = 8 };

// One kept residue of the structure file: it has a C-alpha atom and is kept by choose_residues.
struct Site {
    int32_t number = 0;                  // residue number used in the output
    int32_t dssp = -1;                   // index into Chain::dssp, -1 if no row
    int16_t asym = 0;                    // index into Chain::label_asym
    uint8_t has = 0;                     // HAS_* bits
    int32_t atom_beg = 0, atom_end = 0;  // half-open range in Chain::atoms, may be empty
    double ca[3] = {0, 0, 0};            // C-alpha position, Angstrom
};

// One backbone hydrogen bond as listed by mkdssp.
struct Bond {
    int32_t partner = -1;  // index into Chain::dssp, -1 if none
    float energy = 0;      // bond energy as given by mkdssp
};

// One residue row of the mkdssp summary table joined with the same residue's hydrogen bond row. Field names follow the
// file's columns; references to other residues are stored as indices.
struct DsspRow {
    int32_t site = -1;               // index into Chain::sites, -1 if none
    char secondary_structure = ' ';  // blank for "."
    Short<8> ladder_1, ladder_2;     // empty for "."
    Bond acceptor_1, acceptor_2, donor_1, donor_2;
};

// Everything known about one input chain.
struct Chain {
    int32_t residues = 0;              // residues counted, including those not kept
    std::vector<Site> sites;           // kept residues, by rising number
    std::vector<Atom> atoms;           // file order; no H or D
    std::vector<DsspRow> dssp;         // in file order
    std::vector<std::string> label_asym;             // names that Site::asym indexes
    std::string fault;                               // empty, or why a file could not be read
};

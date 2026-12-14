// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Core readers: fill a Chain from NAME.cif and from the mkdssp output NAME.dssp.mmcif.
// On failure a reader returns false and puts a short reason in Chain::fault; nothing is printed here. A ReadScratch
// holds reusable buffers; use one per thread.

#pragma once
#include "chain.hpp"
#include "cif.hpp"
#include <string>
#include <vector>

// Working buffers shared by the readers of one chain. The string_views in keys point into text_cif, so read_dssp must
// follow read_chain on the same scratch with no other chain read in between.
struct ReadScratch {
    std::vector<char> text;             // contents of the mkdssp file being read
    std::vector<std::string_view> row;  // values of the current atom_site row
    // Identity of one residue of the .cif file, as the texts of its atom_site items. One Key per residue, with or
    // without a C-alpha.
    struct Key {
        std::string_view asym, seq, comp;
        int32_t site;  // index in Chain::sites, -1 without a C-alpha
    };
    std::vector<Key> keys;       // residues in file order, set by read_chain
    std::vector<char> text_cif;  // contents of the .cif file; keys point into it
    cif::Table table;            // current category of the mkdssp file
    // Maps label_asym_id and label_seq_id, compared as text, to a row of Chain::dssp. Used to resolve bond partners by
    // binary search.
    struct RowKey {
        std::string_view asym, seq;
        int32_t row;  // index in Chain::dssp
        bool operator<(const RowKey& o) const {
            int c = asym.compare(o.asym);
            if (c) return c < 0;
            c = seq.compare(o.seq);
            if (c) return c < 0;
            return row < o.row;
        }
    };
    std::vector<RowKey> row_key;                  // sorted once the summary is read
    std::vector<int32_t> new_index;               // site index after choose_residues, -1 dropped
};

// Reads a whole file into buf and sizes buf to the file's length. Returns false if the file cannot be opened or read;
// buf is then unspecified.
bool read_file(const std::string& path, std::vector<char>& buf);

// Reads one chain completely: read_chain, read_dssp on the same stem, then choose_residues. cif_path must end in
// ".cif". Returns false if a reader failed; choose_residues runs all the same, so the chain holds what was read up to
// the failure.
bool read_structure(const std::string& cif_path, Chain& chain, ReadScratch& s);

// Reads NAME.cif, which must hold a single atom_site loop and nothing else but a data_ line and comments. Clears the
// chain's read data, counts all residues in Chain::residues (Site::number is this 1-based count) and stores those with
// a C-alpha as sites. Of repeated N, CA, C, O or CB rows the first counts; Chain::atoms gets all rows but H and D.
bool read_chain(const std::string& path, Chain& chain, ReadScratch& s);

// Reads NAME.dssp.mmcif into Chain::dssp and ties rows and sites to each other by label asym, seq and comp ids. Needs
// s.keys as left by read_chain for the same chain. Bond partners are indices of dssp rows, -1 if not found.
bool read_dssp(const std::string& path, Chain& chain, ReadScratch& s);

// Drops the sites without a mkdssp row (without N, CA, C or O if no rows were read), compacts Chain::sites and
// Chain::atoms, and renumbers DsspRow::site (-1 for dropped sites). Site::number is unchanged. Call after read_dssp:
// Key::site in s.keys is not updated.
void choose_residues(Chain& chain, ReadScratch& s);

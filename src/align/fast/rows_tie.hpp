// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Ties the rows of a chain's mkdssp output (NAME.dssp.mmcif) to the residues read from NAME.cif.
// Uses the fast row reader and falls back to the core routines when it declines a file.

#pragma once
#include <stddef.h>
#include <stdint.h>
#include "dssp_rows.hpp"
#include "io_cif.hpp"
#include "read.hpp"
#include <string>
#include <vector>

namespace rows {

// Result and reusable buffers of tie(). Keep one per thread and reuse it across files; it cannot be copied because
// Scratch is not copyable.
struct Tie {
    const Row* row = nullptr;  // rows in file order; points into quick or old
    size_t R = 0;              // number of rows at row
    int n = 0;                 // number of sites of the .cif that have a row
    Scratch quick;             // buffers and rows of the fast reader
    ::Chain chain;             // work chain for the core routines
    ReadScratch read;          // buffers of the core routines
    std::vector<Row> old;      // rows converted from the core routines
};

// Reads the mkdssp file that belongs to cif_path (which must end in ".cif"; the ending is replaced by .dssp.mmcif) and
// matches rows to the sites of c, the result of read_cif on that file. On success t.row, t.R and t.n are set,
// row_of[site] is the first row of that site or -1, and place[site] is the site's index among sites that have a row, or
// -1. Returns false if c has no sites or the file cannot be read; then nothing in t, row_of or place may be used.
bool tie(const std::string& cif_path, const io::Cif& c, Tie& t, std::vector<int32_t>& row_of,
         std::vector<int32_t>& place);

}  // namespace rows

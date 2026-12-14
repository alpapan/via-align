// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast reader for the atom table of a NAME.cif file with fixed-width rows. It accepts only a file that holds a single
// _atom_site loop with every row laid out alike. On any other input it returns false and the caller uses the core
// reader instead.

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace io {

// One residue as it appears in the file: a run of atom rows with the same comp, asym, seq, insertion code and auth_seq
// fields.
struct Key {
    uint64_t asym, seq, comp;  // field text, up to 8 bytes, first char lowest, zero filled
    int32_t site;              // index among kept residues, -1 if not kept
};

// Result of read_cif plus its reusable buffers; use one object per thread. A "site" is a residue with a C-alpha atom
// and a label_seq_id other than "."; only sites keep atoms, and hydrogen and deuterium atoms are skipped.
struct Cif {
    std::vector<Key> keys;        // all residues in file order; keys[k] has number k + 1
    int32_t sites = 0;            // number of kept residues
    std::vector<int32_t> key_of;  // per site: its index in keys
    std::vector<double> ca;       // C-alpha x, y, z per site, in Angstrom
    std::vector<int32_t> ca_atom; // scratch of read_cif: atom index of each site's C-alpha
    std::vector<int32_t> beg;     // sites+1 items; site i owns atoms [beg[i], beg[i+1])
    // Atom coordinates in thousandths of an Angstrom (rounded when exact is filled); of rows with the same atom name in
    // a residue only the first is kept. Only the first atoms entries are valid, but the vectors are longer, so reading
    // a little past them is safe.
    std::vector<int32_t> ax, ay, az;
    std::vector<double> exact;  // x, y, z per atom in Angstrom; filled in general mode only
    // Per site confidence of a predicted model, from the B_iso_or_equiv column. Filled only if the file has a
    // pdbx_sifts_xref_db_acc column and the value is within 0 to 100 and constant inside every residue; empty
    // otherwise.
    std::vector<float> sure;
    int32_t atoms = 0;  // number of kept atoms
    // Writes the position of atom a in Angstrom to v[0..2], from exact if that is filled.
    void place(size_t a, double* v) const {
        if (exact.empty()) {
            v[0] = ax[a] / 1000.0;
            v[1] = ay[a] / 1000.0;
            v[2] = az[a] / 1000.0;
        } else {
            v[0] = exact[3 * a];
            v[1] = exact[3 * a + 1];
            v[2] = exact[3 * a + 2];
        }
    }
    std::vector<char> text;       // read buffer, reused between calls
    std::vector<uint64_t> words;  // coordinate text awaiting conversion, reused
};

// When true, read_cif tries O_DIRECT and otherwise drops the file's pages after reading, so the page cache is not
// filled. Results do not depend on it; set it before reader threads start.
extern bool cold;

// True if the first page of the file is in the page cache. Also true if the file cannot be opened or the state cannot
// be found out.
bool cached(const char* path);

// Reads the file into c, replacing earlier results. Returns false if the file cannot be read or does not have the
// expected layout; c is then not usable. general = true parses coordinates with from_chars into exact; the reader
// switches to it itself when the three-decimal fast parse does not apply.
bool read_cif(const char* path, Cif& c, bool general = false);

// Removes sites in runs of at least run consecutive sites with sure < under, sparing edge sites at each run end that
// borders a confident site. Compacts c and returns true; returns false with c unchanged if nothing would go or fewer
// than least sites would remain.
bool drop_loose(Cif& c, float under, int run, int edge, int least);

}  // namespace io

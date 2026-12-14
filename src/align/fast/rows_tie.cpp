// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Links the residues (sites) of a chain read from NAME.cif to the rows of its mkdssp output. Uses the fast fixed-width
// reader when the file suits it, otherwise the core reader. Either way the rows end up as rows::Row.

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include <string>
#include <string_view>
#include "rows_tie.hpp"

namespace rows {
namespace {
// Views a name packed into a 64-bit word (first character in the lowest byte, at most 8 characters, zero filled) as
// text. The view points into v, so v must outlive it; the byte order assumes a little-endian machine.
std::string_view text(const uint64_t& v) {
    const char* p = reinterpret_cast<const char*>(&v);
    return std::string_view(p, strnlen(p, 8));
}

// Reads the mkdssp files with the core routines and copies the result into t.old as Row records. stem is the path
// without the ".cif" ending.
bool read_old(const std::string& stem, const io::Cif& c, Tie& t) {
    // The core reader matches rows to sites by textual keys; the views point into c.keys.
    t.read.keys.clear();
    for (const io::Key& k : c.keys)
        t.read.keys.push_back({text(k.asym), text(k.seq), text(k.comp), k.site});
    t.chain.sites.assign(size_t(c.sites), Site());
    if (!read_dssp(stem + ".dssp.mmcif", t.chain, t.read)) return false;
    // A row whose label_seq_id is "." makes the read fail, as it does in the fast reader (which also rejects "?").
    for (const auto& k : t.read.row_key)
        if (k.seq == ".") return false;
    t.old.resize(t.chain.dssp.size());
    for (size_t r = 0; r < t.old.size(); ++r) {
        const DsspRow& d = t.chain.dssp[r];
        Row& x = t.old[r];
        // Same order as Row::partner and Row::energy.
        const Bond* const b[4] = {&d.acceptor_1, &d.acceptor_2, &d.donor_1, &d.donor_2};
        for (int k = 0; k < 4; ++k) {
            x.partner[k] = b[k]->partner;
            x.energy[k] = b[k]->energy;
        }
        x.site = d.site;
        x.state = d.secondary_structure;
    }
    return true;
}
}  // namespace

bool tie(const std::string& cif_path, const io::Cif& c, Tie& t, std::vector<int32_t>& row_of,
         std::vector<int32_t>& place) {
    t.row = nullptr;
    t.R = 0;
    t.n = 0;
    if (c.sites == 0 || cif_path.size() < 4) return false;
    const size_t stem = cif_path.size() - 4;  // path length without ".cif"
    t.quick.cold = io::cold;
    // The fast reader returns false on any layout it does not handle; the core reader then takes over.
    if (read(cif_path.data(), stem, c.keys.data(), c.keys.size(), t.quick)) {
        t.row = t.quick.row.data();
        t.R = t.quick.n;
    } else if (read_old(cif_path.substr(0, stem), c, t)) {
        t.row = t.old.data();
        t.R = t.old.size();
    } else return false;
    row_of.assign(size_t(c.sites), -1);
    place.resize(size_t(c.sites));
    // Going backwards makes the first row win when several rows name the same site.
    for (size_t r = t.R; r-- > 0;)
        if (t.row[r].site >= 0) row_of[size_t(t.row[r].site)] = int32_t(r);
    // place numbers the sites that have a row consecutively from 0 (-1 for the others); t.n ends as their count.
    for (size_t i = 0; i < place.size(); ++i) place[i] = row_of[i] >= 0 ? t.n++ : -1;
    return true;
}

}  // namespace rows

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Reader for secondary structure: the mkdssp mmCIF output (summary, bridge pairs). Residues are matched to Chain::sites
// through ReadScratch::keys, so the structure must be read first.

#include "read.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fcntl.h>
#include <unistd.h>

// Parses the whole text as a number; returns NaN if any part fails to parse (this covers "." and "?").
static float to_float(std::string_view v) {
    double x;
    auto r = std::from_chars(v.data(), v.data() + v.size(), x);
    return (r.ec == std::errc() && r.ptr == v.data() + v.size()) ? float(x) : std::nanf("");
}

// True for the two mmCIF placeholders for a missing value.
static bool none(std::string_view v) { return v == "." || v == "?"; }

// First character of a value, or a blank if the value is missing.
static char one(std::string_view v) { return none(v) || v.empty() ? ' ' : v[0]; }

// Reads the file into buf. Unless whole is set, reading stops at the first "_atom_site." item, which skips the bulky
// coordinate table; cut reports that this happened.
static bool read_head(const std::string& path, std::vector<char>& buf, bool whole, bool& cut) {
    cut = false;
    if (whole) return read_file(path, buf);
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    static const char mark[] = "\n_atom_site.";
    const size_t m = sizeof(mark) - 1;
    size_t have = 0;
    for (;;) {
        // Keeps room for one 64 KiB read; buf is shrunk to the real length at the end.
        if (buf.size() < have + (1u << 16)) buf.resize(have + (1u << 17));
        ssize_t r = ::read(fd, buf.data() + have, 1u << 16);
        if (r < 0) {
            ::close(fd);
            return false;
        }
        if (r == 0) break;
        // The search starts a little before the fresh block so that a mark split across two reads is found.
        size_t from = have > m ? have - m : 0;
        have += size_t(r);
        std::string_view seen(buf.data() + from, have - from);
        size_t q = seen.find(mark);
        if (q != std::string_view::npos) {
            have = from + q + 1;  // keep only the newline that begins the mark
            cut = true;
            break;
        }
    }
    ::close(fd);
    buf.resize(have);
    return true;
}

namespace {
// Looks up a residue in the key list of the structure file. The scan is circular and starts at the last hit, so rows in
// file order are found at once.
struct Finder {
    const std::vector<ReadScratch::Key>& keys;
    size_t at = 0;  // index of the last hit
    // Returns the site index, -1 if the residue is in the structure file but has no C-alpha (its key has a negative
    // site), or -2 if no key matches.
    int32_t find(std::string_view asym, std::string_view seq, std::string_view comp) {
        const size_t n = keys.size();
        int32_t without_ca = -2;
        for (size_t k = 0; k < n; ++k) {
            size_t i = at + k;
            if (i >= n) i -= n;
            const auto& x = keys[i];
            if (x.seq == seq && x.asym == asym && x.comp == comp) {
                if (x.site >= 0) {
                    at = i;
                    return x.site;
                }
                without_ca = -1;
            }
        }
        return without_ca;
    }
};
}  // namespace

bool read_dssp(const std::string& path, Chain& ch, ReadScratch& s) {
    ch.dssp.clear();
    // The first pass reads only the part before the atom table. The second pass reads the whole file and runs only if a
    // needed category is missing.
    for (int pass = 0; pass < 2; ++pass) {
        bool cut = false;
        if (!read_head(path, s.text, pass == 1, cut)) {
            ch.fault = "the mkdssp file can't be read";
            return false;
        }
        std::string_view text(s.text.data(), s.text.size());
        // The cut leaves the "loop_" keyword of the atom table dangling at the end of the text; drop it.
        if (cut) {
            size_t q = text.rfind("loop_");
            if (q != std::string_view::npos && cif::strip(text.substr(q)) == "loop_") text = text.substr(0, q);
        }
        ch.dssp.clear();
        bool got_summary = false, got_pairs = false, got_ladder = false, wants_ladder = false;
        auto& row_key = s.row_key;
        row_key.clear();
        // Summary row with the given label ids, or -1. Binary search; valid once row_key is sorted. With duplicates the
        // lowest row wins.
        auto row_of = [&](std::string_view asym, std::string_view seq) -> int32_t {
            ReadScratch::RowKey want{asym, seq, -1};
            auto it = std::lower_bound(row_key.begin(), row_key.end(), want);
            return (it != row_key.end() && it->asym == asym && it->seq == seq) ? it->row : -1;
        };
        cif::Reader rd(text);
        cif::Table& t = s.table;
        // Copy of a table kept until the summary is complete, since categories may come in any order. The views point
        // into s.text.
        struct Kept {
            std::vector<std::string> items;
            std::vector<std::string_view> values;
        };
        Kept pairs;
        while (rd.next(t)) {
            if (t.category == "_dssp_struct_summary") {
                got_summary = true;
                const int a = t.column("label_asym_id"), q = t.column("label_seq_id"), c = t.column("label_comp_id");
                if (a < 0 || q < 0 || c < 0) {
                    ch.fault = "dssp_struct_summary lacks a label item";
                    return false;
                }
                const int ss = t.column("secondary_structure"), l1 = t.column("ladder_1"), l2 = t.column("ladder_2");
                Finder f{s.keys};
                const size_t n = t.rows();
                ch.dssp.resize(n);
                row_key.reserve(n);
                const std::string_view dot(".");
                for (size_t r = 0; r < n; ++r) {
                    // An absent column reads as the missing value ".".
                    auto v = [&](int col) { return col >= 0 ? t.at(r, col) : dot; };
                    auto lab = [&](Short<8>& x, int col) {
                        if (!none(v(col))) x.set(v(col));
                    };
                    DsspRow& d = ch.dssp[r];
                    row_key.push_back({t.at(r, a), t.at(r, q), int32_t(r)});
                    int32_t site = f.find(t.at(r, a), t.at(r, q), t.at(r, c));
                    d.site = site >= 0 ? site : -1;
                    // A site keeps the first summary row that maps to it.
                    if (site >= 0 && ch.sites[size_t(site)].dssp < 0) ch.sites[size_t(site)].dssp = int32_t(r);
                    d.secondary_structure = one(v(ss));
                    lab(d.ladder_1, l1);
                    lab(d.ladder_2, l2);
                    // The ladder table is needed only if a row names one.
                    if (!d.ladder_1.empty() || !d.ladder_2.empty()) wants_ladder = true;
                }
                std::sort(row_key.begin(), row_key.end());
            } else if (t.category == "_dssp_struct_bridge_pairs") {
                got_pairs = true;
                pairs.items = t.items;
                pairs.values = t.values;
            } else if (t.category == "_dssp_struct_ladder") {
                got_ladder = true;
            }
        }
        // A needed category may lie behind the atom table: try again with the whole file.
        if (cut && (!got_summary || !got_pairs || (wants_ladder && !got_ladder))) continue;
        if (!got_summary) {
            ch.fault = "no dssp_struct_summary";
            return false;
        }
        // Hydrogen bonds: up to two acceptors and two donors per residue, with partners stored as summary row indices.
        if (got_pairs) {
            t.items = pairs.items;
            t.values = pairs.values;
            const int a = t.column("label_asym_id"), q = t.column("label_seq_id");
            struct P {
                const char* name;
                Bond DsspRow::*to;  // the DsspRow field filled from this item group
            };
            static const P parts[4] = {{"acceptor_1", &DsspRow::acceptor_1},
                                       {"acceptor_2", &DsspRow::acceptor_2},
                                       {"donor_1", &DsspRow::donor_1},
                                       {"donor_2", &DsspRow::donor_2}};
            int ca[4], cq[4], ce[4];
            for (int k = 0; k < 4; ++k) {
                std::string b(parts[k].name);
                ca[k] = t.column(b + "_label_asym_id");
                cq[k] = t.column(b + "_label_seq_id");
                ce[k] = t.column(b + "_energy");
            }
            if (a >= 0 && q >= 0)
                for (size_t r = 0; r < t.rows(); ++r) {
                    int32_t me = row_of(t.at(r, a), t.at(r, q));
                    if (me < 0) continue;
                    for (int k = 0; k < 4; ++k) {
                        if (ca[k] < 0 || cq[k] < 0 || ce[k] < 0 || none(t.at(r, cq[k]))) continue;
                        Bond& b = ch.dssp[size_t(me)].*(parts[k].to);
                        b.partner = row_of(t.at(r, ca[k]), t.at(r, cq[k]));
                        b.energy = to_float(t.at(r, ce[k]));
                    }
                }
        }
        return true;
    }
    return false;
}

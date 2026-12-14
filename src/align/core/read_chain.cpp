// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Reads the coordinate file of one chain (a single mmCIF atom_site loop) into a Chain, then picks which residues the
// rest of the program sees. The string_views in ReadScratch::keys point into ReadScratch::text_cif and stay valid only
// until the next read.

#include "read.hpp"
#include <charconv>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>

// Reads the whole file with POSIX calls. The buffer keeps its capacity between calls, so a reused buffer rarely
// reallocates.
bool read_file(const std::string& path, std::vector<char>& buf) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    size_t have = 0;
    for (;;) {
        // Keeps at least 128 KiB of free room for each read; grows to 256 KiB past the data when short.
        if (buf.size() < have + (1u << 17)) buf.resize(have + (1u << 18));
        ssize_t r = ::read(fd, buf.data() + have, buf.size() - have);
        if (r < 0) {
            ::close(fd);
            return false;
        }
        if (r == 0) break;
        have += size_t(r);
    }
    ::close(fd);
    buf.resize(have);
    return true;
}

// True if v begins with w, ignoring ASCII case in v. The word w must be given in lower case.
static bool starts_nocase(std::string_view v, const char* w) {
    size_t i = 0;
    for (; w[i]; ++i) {
        if (i >= v.size()) return false;
        char c = v[i];
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        if (c != w[i]) return false;
    }
    return true;
}

// Parses the whole text as a number; false if any character is left over.
static bool to_double(std::string_view v, double& x) {
    auto r = std::from_chars(v.data(), v.data() + v.size(), x);
    return r.ec == std::errc() && r.ptr == v.data() + v.size();
}

// Returns the index of v in the pool, adding it if absent. Searches from the back because the last name added is the
// likeliest match.
static int16_t intern(std::vector<std::string>& pool, std::string_view v) {
    for (size_t i = pool.size(); i-- > 0;)
        if (pool[i] == v) return int16_t(i);
    pool.emplace_back(v);
    return int16_t(pool.size() - 1);
}

// Line-based parser: each atom_site row must sit on one line. A residue begins wherever any of its five identifying
// columns changes from the row before.
bool read_chain(const std::string& path, Chain& ch, ReadScratch& s) {
    ch.residues = 0;
    ch.sites.clear();
    ch.atoms.clear();
    ch.dssp.clear();
    ch.label_asym.clear();
    ch.fault.clear();
    s.keys.clear();
    if (!read_file(path, s.text_cif)) {
        ch.fault = "can't be read";
        return false;
    }
    std::string_view text(s.text_cif.data(), s.text_cif.size());

    std::vector<std::string_view> names;  // item names without the "_atom_site." prefix
    bool in_head = false, seen_loop = false, have_cols = false;
    // Column index of each item used, or -1 if the loop lacks it.
    int c_asym = -1, c_seq = -1, c_auth_seq = -1, c_ins = -1, c_comp = -1, c_atom = -1, c_x = -1,
        c_y = -1, c_z = -1, c_type = -1;
    auto col = [&](const char* n) {
        for (size_t i = 0; i < names.size(); ++i)
            if (names[i] == n) return int(i);
        return -1;
    };
    const std::string_view dash("-");                           // stands in for the value of a missing column
    std::string_view b_asym, b_seq, b_auth_seq, b_ins, b_comp;  // identifying values of the residue being read
    bool any = false;
    Site cur;
    bool cur_open = false;
    // Ends the open residue: stores it as a site if it has a C-alpha, otherwise discards the atoms kept for it.
    auto close = [&]() {
        if (cur_open && (cur.has & HAS_CA)) {
            cur.atom_end = int32_t(ch.atoms.size());
            s.keys.back().site = int32_t(ch.sites.size());
            ch.sites.push_back(cur);
        } else if (cur_open) ch.atoms.resize(size_t(cur.atom_beg));
        cur_open = false;
    };

    size_t p = 0;
    const size_t n = text.size();
    while (p < n) {
        size_t e = text.find('\n', p);
        if (e == std::string_view::npos) e = n;
        std::string_view line = text.substr(p, e - p);
        p = e + 1;
        while (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        std::string_view word = cif::strip(line);
        // Blank lines and comments are skipped anywhere; a data_ line only before the loop.
        if (word.empty() || word[0] == '#' || (!seen_loop && starts_nocase(word, "data_"))) continue;
        if (word.size() == 5 && starts_nocase(word, "loop_")) {
            if (seen_loop) {
                ch.fault = "a second loop";
                return false;
            }
            seen_loop = in_head = true;
            continue;
        }
        if (!seen_loop) {
            ch.fault = "a line before the loop";
            return false;
        }
        if (in_head && word[0] == '_') {
            if (!starts_nocase(word, "_atom_site.")) {
                ch.fault = "an item that isn't atom_site's";
                return false;
            }
            names.push_back(word.substr(11));
            continue;
        }
        // The first line that is not an item name ends the loop header; the columns are looked up once.
        in_head = false;
        if (!have_cols) {
            have_cols = true;
            c_asym = col("label_asym_id");
            c_seq = col("label_seq_id");
            c_auth_seq = col("auth_seq_id");
            c_ins = col("pdbx_PDB_ins_code");
            c_comp = col("label_comp_id");
            c_atom = col("label_atom_id");
            c_x = col("Cartn_x");
            c_y = col("Cartn_y");
            c_z = col("Cartn_z");
            c_type = col("type_symbol");
        }
        cif::split_row(line, s.row);
        if (s.row.size() != names.size()) {
            ch.fault = "a row with another number of values than items";
            return false;
        }
        auto val = [&](int c) { return c >= 0 ? s.row[size_t(c)] : dash; };
        std::string_view v_asym = val(c_asym), v_seq = val(c_seq), v_auth_seq = val(c_auth_seq), v_ins = val(c_ins),
                         v_comp = val(c_comp);
        // A new residue starts here. It is counted and gets a key even if it turns out to have no C-alpha.
        if (!any || v_asym != b_asym || v_seq != b_seq || v_auth_seq != b_auth_seq || v_ins != b_ins ||
            v_comp != b_comp) {
            close();
            any = true;
            b_asym = v_asym;
            b_seq = v_seq;
            b_auth_seq = v_auth_seq;
            b_ins = v_ins;
            b_comp = v_comp;
            ++ch.residues;
            // Site stays -1 unless close() stores the residue.
            s.keys.push_back({v_asym, v_seq, v_comp, -1});
            cur = Site();
            cur_open = true;
            cur.number = ch.residues;  // 1-based count over all residues in the file
            cur.atom_beg = cur.atom_end = int32_t(ch.atoms.size());
            cur.asym = intern(ch.label_asym, v_asym);
        }
        // Without the atom name or coordinate columns the residues are still counted, but none gets a C-alpha.
        if (c_atom < 0 || c_x < 0 || c_y < 0 || c_z < 0) continue;
        std::string_view a = s.row[size_t(c_atom)];
        // Index of the named atom, which is also its bit position in Site::has; -1 for any other atom.
        const int which = a == "N" ? 0 : a == "CA" ? 1 : a == "C" ? 2 : a == "O" ? 3 : a == "CB" ? 4 : -1;
        const std::string_view type = c_type >= 0 ? s.row[size_t(c_type)] : std::string_view();
        // Whether this row also goes into the full atom list, which leaves out hydrogen and deuterium.
        const bool keep_row = type != "H" && type != "D";
        if (which < 0 && !keep_row) continue;
        double x, y, z;
        // A row with unreadable coordinates is ignored, not treated as a fault.
        if (!to_double(s.row[size_t(c_x)], x) || !to_double(s.row[size_t(c_y)], y) || !to_double(s.row[size_t(c_z)], z))
            continue;
        if (keep_row) {
            Atom t;
            t.x = float(x);
            t.y = float(y);
            t.z = float(z);
            t.name.set(a);
            t.element.set(type);
            ch.atoms.push_back(t);
        }
        if (which < 0) continue;
        // An atom named CA that is not carbon (a calcium ion) is not a C-alpha.
        if (which == 1 && c_type >= 0 && type != "C") continue;
        const uint8_t bit = uint8_t(1u << which);
        // Repeated atom (alternate location): keep the first.
        if (cur.has & bit) continue;
        cur.has |= bit;
        if (which == 1) {
            cur.ca[0] = x;
            cur.ca[1] = y;
            cur.ca[2] = z;
        }
    }
    close();
    if (!any) {
        ch.fault = "no atom_site row";
        return false;
    }
    return true;
}

// Compacts sites and atoms in place, keeping the sites listed by mkdssp. The site indices in the dssp rows are remapped.
void choose_residues(Chain& ch, ReadScratch& s) {
    // With no mkdssp rows loaded, the sites with all of N, CA, C and O are kept.
    const bool by_mkdssp = !ch.dssp.empty();
    std::vector<int32_t>& now = s.new_index;  // new index of each site, -1 if dropped
    now.assign(ch.sites.size(), -1);
    size_t n = 0, atoms = 0;
    for (size_t i = 0; i < ch.sites.size(); ++i) {
        const Site& x = ch.sites[i];
        const bool keep =
            by_mkdssp ? x.dssp >= 0 : (x.has & (HAS_N | HAS_CA | HAS_C | HAS_O)) == (HAS_N | HAS_CA | HAS_C | HAS_O);
        if (!keep) continue;
        Site y = x;
        const size_t len = size_t(x.atom_end - x.atom_beg);
        // Slides the residue's atoms down over the gap left by dropped residues; the target never lies past the source.
        if (len && atoms != size_t(x.atom_beg))
            std::move(ch.atoms.begin() + x.atom_beg, ch.atoms.begin() + x.atom_end, ch.atoms.begin() + long(atoms));
        y.atom_beg = int32_t(atoms);
        y.atom_end = int32_t(atoms + len);
        atoms += len;
        now[i] = int32_t(n);
        ch.sites[n++] = y;
    }
    ch.sites.resize(n);
    ch.atoms.resize(atoms);
    for (DsspRow& d : ch.dssp)
        if (d.site >= 0) d.site = now[size_t(d.site)];
}

// The companion file names come from cif_path minus its last four characters, so the path must end in ".cif". A failed
// reader skips the readers after it, but residues are still chosen.
bool read_structure(const std::string& cif_path, Chain& ch, ReadScratch& s) {
    const std::string stem = cif_path.substr(0, cif_path.size() - 4);
    bool ok = read_chain(cif_path, ch, s) && read_dssp(stem + ".dssp.mmcif", ch, s);
    choose_residues(ch, s);
    return ok;
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Reads a folder of chains into flat::Chain records. Each chain goes through the fast
// readers and the fast domain parser, and falls back to the core routines where these decline it.

#include <stddef.h>
#include <stdint.h>
#include <utility>
#include <vector>
#include <string>
#include <memory>
#include "io_read.hpp"
#include "io_cif.hpp"
#include "io_dom.hpp"
#include "method.hpp"
#include "options.hpp"
#include "queue.hpp"
#include "read.hpp"
#include "rows_tie.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>

// Defined in core/prep.cpp: folds n bytes at p into the running content hash h.
void mix_into_key(uint64_t& h, const void* p, size_t n);

namespace io {
namespace {
// Options of this file, filled once by set_up() and only read afterwards.
struct Knobs {
    float loose = 0;                                     // threshold passed to drop_loose; 0 = no thinned copy
    int loose_run = 1, loose_edge = 0, loose_least = 0;  // further arguments of drop_loose
    LookupKnobs lookup;                                  // core knobs: least lengths of elements
    DomKnobs parser;           // settings of the fast domain parser
} K;

// Per-thread working memory, reused from chain to chain to avoid allocations.
struct Scratch {
    Cif cif;
    rows::Tie tie;
    DomScratch* dom = new_dom_scratch();
    DomTree tree;
    std::vector<int32_t> row_of, place, beg, end;  // per site: DSSP row, kept index; per residue: atom range
    std::vector<uint8_t> brk;                      // geometric chain breaks for the parser, n + 1 entries
    // Holds a tree that is needed for indexing only and is not kept in the chain (with members below).
    std::vector<flat::Node> nodes;
    std::vector<int32_t> members;
    std::vector<int64_t> bonds;        // strand hydrogen bonds, lower << 32 | higher index
    std::vector<Element> elements;     // finish: elements in the core layout
    std::vector<int32_t> kept, depth;  // index_tree: node to kept unit; depth of kept units
    std::string path;
    ::Chain old;  // chain as read by the core reader
    ReadScratch old_read;
    UnitsScratch old_units;
    ~Scratch() { free_dom_scratch(dom); }
};

// Builds the compact unit index (t_* fields) from f.nodes: only the root and the possible nodes are kept. The t_orig,
// t_parent, t_size and t_possible vectors are appended to, so they must be empty on entry.
void index_tree(flat::Chain& f, Scratch& s) {
    const size_t all = f.nodes.size();
    s.kept.assign(all, -1);
    s.depth.clear();
    f.t_deepest.assign(size_t(f.n), 0);
    f.tnodes = 0;
    for (size_t u = 0; u < all; ++u) {
        const flat::Node& d = f.nodes[u];
        // A dropped node maps to the kept unit of its parent; parents precede children in f.nodes.
        if (u && !d.possible) {
            s.kept[u] = s.kept[size_t(d.parent)];
            continue;
        }
        s.kept[u] = f.tnodes++;
        f.t_orig.push_back(int32_t(u));
        f.t_parent.push_back(u ? s.kept[size_t(d.parent)] : -1);
        f.t_size.push_back(d.end - d.beg);
        f.t_possible.push_back(d.possible);
        s.depth.push_back(u ? s.depth[size_t(s.kept[size_t(d.parent)])] + 1 : 0);
        // Later (deeper) units overwrite earlier ones, so each residue ends with its deepest kept unit.
        if (u)
            for (int32_t m = d.beg; m < d.end; ++m) f.t_deepest[size_t(f.members[size_t(m)])] = s.kept[u];
    }
    const int t = f.tnodes;
    // Full table of lowest common ancestors, found by walking up from the deeper unit.
    f.t_lca.assign(size_t(t) * size_t(t), 0);
    for (int u = 0; u < t; ++u)
        for (int v = 0; v < t; ++v) {
            int x = u, y = v;
            while (x != y) {
                if (s.depth[size_t(x)] >= s.depth[size_t(y)]) x = f.t_parent[size_t(x)];
                else y = f.t_parent[size_t(y)];
            }
            f.t_lca[size_t(u) * size_t(t) + size_t(v)] = int16_t(x);
        }
}

// Indexes the tree in f.nodes and moves the result into f.start, leaving the t_* vectors empty for the main tree.
void index_start(flat::Chain& f, Scratch& s) {
    index_tree(f, s);
    flat::Units& u = f.start;
    u.nodes = f.tnodes;
    u.orig.swap(f.t_orig);
    u.deepest.swap(f.t_deepest);
    u.parent.swap(f.t_parent);
    u.size.swap(f.t_size);
    u.lca.swap(f.t_lca);
    u.possible.swap(f.t_possible);
}

// Last step for both readers: secondary-structure elements, the unit index and the content key. ca holds 3 * f.n
// uncentred C-alpha coordinates.
void finish(flat::Chain& f, const double* ca, Scratch& s) {
    segments_of(f.state, K.lookup, s.elements);
    f.elements.clear();
    f.elements.reserve(s.elements.size());
    for (const Element& e : s.elements)
        f.elements.push_back(
            flat::Element{e.type, e.beg, e.end});
    index_tree(f, s);
    // The key hashes the length, the coordinates, the elements and the unit index. The start value is the 64-bit FNV
    // offset basis.
    uint64_t h = 14695981039346656037ULL;
    const uint64_t n = uint64_t(f.n);
    mix_into_key(h, &n, sizeof n);
    for (int i = 0; i < 3 * f.n; ++i) {
        const double v = ca[i] + 0.0;  // adding 0.0 turns -0.0 into +0.0
        uint64_t b;
        std::memcpy(&b, &v, 8);
        // One multiply and fold per coordinate instead of a bytewise mix.
        h = (h ^ b) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
    }
    for (const flat::Element& e : f.elements) {
        const int32_t v[3] = {e.type, e.beg, e.end};
        mix_into_key(h, v, sizeof v);
    }
    mix_into_key(h, f.t_deepest.data(), f.t_deepest.size() * 4);
    mix_into_key(h, f.t_parent.data(), f.t_parent.size() * 4);
    mix_into_key(h, f.t_possible.data(), f.t_possible.size());
    f.key = h;
}

// Runs the core domain parser on s.old and copies its tree, with the possible flags, into f.nodes and f.members.
void old_tree(flat::Chain& f, Scratch& s) {
    Prepared p;
    zof_prepare(s.old, p, s.old_units);
    const DomainTree& t = s.old_units.tree;
    f.nodes.clear();
    for (const DomainNode& d : t.nodes) f.nodes.push_back({d.parent, d.beg, d.end, 0});
    // The possible flags live in the core unit index; orig maps each unit back to its tree node.
    for (int k = 0; k < p.tree.nodes && !f.nodes.empty(); ++k)
        f.nodes[size_t(p.tree.orig[size_t(k)])].possible = p.tree.possible[size_t(k)];
    f.members = t.members;
}

// Fallback: reads the chain with the core reader and fills f. f must be freshly constructed apart from its name. A read
// fault is reported on stderr and f is filled from whatever sites the reader left.
void read_old(const std::string& path, flat::Chain& f, Scratch& s) {
    ::Chain& c = s.old;
    if (!read_structure(path, c, s.old_read)) std::fprintf(stderr, "%s: %s\n", f.name.c_str(), c.fault.c_str());
    const int n = f.n = int(c.sites.size());
    const score::Trace t = score::trace_of(c);
    score::Coords xyz = score::make_coords(t);
    f.x.swap(xyz.x);
    f.y.swap(xyz.y);
    f.z.swap(xyz.z);
    states_of(c, f.state);
    for (int i = 0; i < n; ++i) {
        const Site& x = c.sites[size_t(i)];
        f.number.push_back(x.number);
        for (int k = 0; k < 3; ++k) {
            f.ca.push_back(x.ca[k]);
        }
    }
    old_tree(f, s);
    index_start(f, s);
    finish(f, f.ca.data(), s);
}

// Fast path: fills f. With thin set, residues are first removed
// by drop_loose. Returns false when the fast path cannot handle the chain; the caller then takes the core reader (or
// gives up the thinned copy), and f may be partly filled.
bool read_fast(const std::string& path, flat::Chain& f, Scratch& s, bool thin = false) {
    Cif& c = s.cif;
    if (!read_cif(path.c_str(), c) || (thin && !drop_loose(c, K.loose, K.loose_run, K.loose_edge, K.loose_least)))
        return false;
    // Matches the sites of the structure file with the DSSP rows; s.tie.n sites are kept.
    if (!rows::tie(path, c, s.tie, s.row_of, s.place)) return false;
    const rows::Row* const row = s.tie.row;
    const size_t R = s.tie.R;
    const int n = s.tie.n;
    if (n == 0) return false;
    const size_t N = size_t(n);
    f.n = n;
    f.number.resize(N);
    f.x.resize(N);
    f.y.resize(N);
    f.z.resize(N);
    f.ss.resize(N);
    f.state.resize(N);
    // The exact coordinates are needed for the key only.
    static thread_local std::vector<double> trace;
    std::vector<double>& ca = trace;
    ca.resize(3 * N);
    s.beg.resize(N);
    s.end.resize(N);
    s.brk.assign(N + 1, 0);
    double m[3] = {0, 0, 0};
    uint64_t asym_before = 0;
    // First pass over the sites: i counts all sites, p the kept ones (those with a DSSP row).
    for (int i = 0, p = 0; i < c.sites; ++i) {
        const int r = s.row_of[size_t(i)];
        if (r < 0) continue;
        const Key& k = c.keys[size_t(c.key_of[size_t(i)])];
        f.number[size_t(p)] = c.key_of[size_t(i)] + 1;  // 1-based position in the list of keys
        double* v = &ca[3 * size_t(p)];
        for (int d = 0; d < 3; ++d) {
            v[d] = c.ca[3 * size_t(i) + size_t(d)];
            m[d] += v[d];
        }
        const char letter = f.ss[size_t(p)] = row[r].state;
        // Three-state class: 1 helix, 2 strand, 0 other.
        f.state[size_t(p)] =
            (letter == 'H' || letter == 'G')   ? 1
            : (letter == 'E' || letter == 'B') ? 2
                                               : 0;
        if (p) {
            const bool other = k.asym != asym_before;
            // s.brk, used by the parser, marks a break by geometry (other asym id or C-alpha step above 5 A).
            const double dx = v[-3] - v[0], dy = v[-2] - v[1], dz = v[-1] - v[2];
            s.brk[size_t(p)] = other || dx * dx + dy * dy + dz * dz > 5.0 * 5.0;
        }
        asym_before = k.asym;
        s.beg[size_t(p)] = c.beg[size_t(i)];
        s.end[size_t(p)] = c.beg[size_t(i) + 1];
        ++p;
    }

    // The float coordinates are centred on the C-alpha centroid.
    for (double& v : m) v /= n;
    for (size_t p = 0; p < N; ++p) {
        f.x[p] = float(ca[3 * p] - m[0]);
        f.y[p] = float(ca[3 * p + 1] - m[1]);
        f.z[p] = float(ca[3 * p + 2] - m[2]);
    }

    // Turns a DSSP row index into a kept residue index, -1 if there is none.
    auto place = [&](int r) { return r >= 0 && row[r].site >= 0 ? s.place[size_t(row[r].site)] : -1; };

    // Collects hydrogen bonds below -0.55 between residues with DSSP letter E or B, as input for the domain parser.
    s.bonds.clear();
    for (size_t r = 0; r < R; ++r) {
        const int me = place(int(r));
        if (me < 0 || f.state[size_t(me)] == 1 || (f.ss[size_t(me)] != 'E' && f.ss[size_t(me)] != 'B')) continue;
        for (int k = 0; k < 4; ++k) {
            if (!(row[r].energy[k] < -0.55)) continue;  // kcal/mol, as DomainOptions::bond_limit; NaN is skipped
            const int other = place(row[r].partner[k]);
            if (other < 0 || other == me || (f.ss[size_t(other)] != 'E' && f.ss[size_t(other)] != 'B')) continue;
            // Packs lower << 33 | higher << 1 | direction bit (which of the two is the donor). The same bond listed
            // from both ends gives equal values, so unique() keeps one copy.
            s.bonds.push_back(int64_t(std::min(me, other)) << 33 | int64_t(std::max(me, other)) << 1 |
                              int64_t((k < 2) == (me < other)));
        }
    }
    std::sort(s.bonds.begin(), s.bonds.end());
    s.bonds.erase(std::unique(s.bonds.begin(), s.bonds.end()), s.bonds.end());
    // Drops the direction bit, leaving lower << 32 | higher; a pair bonded in both directions stays listed twice.
    for (int64_t& b : s.bonds) b >>= 1;
    DomIn in;
    in.L = n;
    in.beg = s.beg.data();
    in.end = s.end.data();
    in.ax = c.ax.data();
    in.ay = c.ay.data();
    in.az = c.az.data();
    in.brk = s.brk.data();
    in.bonds = s.bonds.data();
    in.n_bonds = int(s.bonds.size());
    DomKnobs k = K.parser;
    // Copies the tree just parsed from the scratch into f.nodes and f.members.
    auto take = [&] {
        f.nodes.clear();
        f.nodes.reserve(s.tree.nodes.size());
        for (const DomNode& d : s.tree.nodes) f.nodes.push_back({d.parent, d.beg, d.end, d.possible});
        f.members = s.tree.members;
    };
    // The tree made with start_knobs() is built in scratch vectors lent to f; only its index (f.start) stays in
    // the chain.
    f.nodes.swap(s.nodes);
    f.members.swap(s.members);
    bool sound = true;
    DomKnobs first = start_knobs();
    if (thin) first.doubt = 0;
    if (parse(in, first, s.tree, *s.dom)) take();
    else {
        // The fast parser declined: take the tree from the core parser, provided both readers see the same
        // number of residues.
        read_structure(path, s.old, s.old_read);
        if ((sound = int(s.old.sites.size()) == n)) old_tree(f, s);
    }
    if (sound) index_start(f, s);
    f.nodes.swap(s.nodes);
    f.members.swap(s.members);
    if (!sound) return false;
    // Main tree. It lives in scratch vectors lent to f until finish() has indexed it.
    const bool parsed = parse(in, k, s.tree, *s.dom, true);
    if (parsed) {
        f.nodes.swap(s.nodes);
        f.members.swap(s.members);
        take();
    }

    // Without a tree from the fast parser, the core reader and parser supply it; in this case f keeps nodes and
    // members.
    if (!parsed) {
        read_structure(path, s.old, s.old_read);
        if (int(s.old.sites.size()) != n) return false;
        old_tree(f, s);
    }
    finish(f, ca.data(), s);
    if (parsed) {
        f.nodes.swap(s.nodes);
        f.members.swap(s.members);
    }
    return true;
}
}  // namespace

void set_up() {
    K.loose = float(options::number("q_io_loose", 0));
    K.loose_run = int(options::number("q_io_loose_run", 1));
    K.loose_edge = int(options::number("q_io_loose_edge", 0));
    K.loose_least = std::max(1, int(options::number("q_io_loose_least", 1)));
    DomKnobs& p = K.parser;
    p.s_dom = int(options::number("q_dom_s_dom", p.s_dom));
    p.s_cut = int(options::number("q_dom_s_cut", p.s_cut));
    p.cuts = options::word("q_dom_cuts", 0, {"off", "on"}) == 1;
    p.cuts_chain = std::min(1000, std::max(0, int(options::number("q_dom_cuts_chain", p.cuts_chain))));
    p.cuts_tau2 = options::number("q_dom_cuts_tau2", p.cuts_tau2);
    p.tol = float(options::number("q_dom_tol", p.tol));
    p.bead = std::min(p.l_min, std::max(1, int(options::number("q_dom_bead", p.bead))));
    p.first = int(options::number("q_dom_first", p.first));
}

void read_set(const std::string& dir, const std::vector<std::string>& names, unsigned threads,
              std::vector<flat::Chain>& out) {
    out.clear();
    out.resize(names.size());
    // One scratch per worker thread; each out[i] is written by a single thread.
    std::vector<Scratch> scratch(threads);
    // Samples up to 8 evenly spaced files; the set counts as cold if more than three quarters of them are not in the
    // page cache.
    const size_t looks = std::min<size_t>(8, names.size());
    size_t out_of_cache = 0;
    for (size_t k = 0; k < looks; ++k)
        out_of_cache += !cached((dir + "/" + names[k * names.size() / looks]).c_str());
    cold = 4 * out_of_cache > 3 * looks;
    share_out(names.size(), 1, threads, [&](unsigned me, size_t b, size_t e) {
        Scratch& s = scratch[me];
        for (size_t i = b; i < e; ++i) {
            flat::Chain& f = out[i];
            s.path.assign(dir);
            s.path += '/';
            s.path += names[i];
            try {
                // The core reader serves as fallback where the fast reader declines the file.
                if (!read_fast(s.path, f, s)) {
                    f = flat::Chain();
                    f.name = names[i];
                    read_old(s.path, f, s);
                } else if (K.loose > 0 && !s.cif.sure.empty()) {
                    // Second read with loose residues removed (drop_loose). If it succeeds, the thinned chain replaces
                    // f and keeps the full one in 'all'.
                    flat::Chain g;
                    if (read_fast(s.path, g, s, true)) {
                        g.in_all.resize(size_t(g.n));
                        size_t q = 0;
                        // Both chains are in file order, so one forward walk over residue numbers maps each kept
                        // residue to its index in the full chain.
                        for (size_t p = 0; p < size_t(g.n); ++p) {
                            while (q < size_t(f.n) && f.number[q] != g.number[p]) ++q;
                            g.in_all[p] = int32_t(q);
                        }
                        // q reaches f.n if some residue was not found; the full chain is then kept as it is.
                        if (q < size_t(f.n)) {
                            g.all = std::make_shared<const flat::Chain>(std::move(f));
                            f = std::move(g);
                        }
                    }
                }
            } catch (...) {
                std::fprintf(stderr, "%s: reading or preparing it failed; it is treated as a chain without residues\n",
                             names[i].c_str());
                f = flat::Chain();
            }
            f.name = names[i];
        }
    });
}

}  // namespace io

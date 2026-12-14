// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// pairs.cpp: aligns a list of named pairs. Each pair gets the alignment and the Z-score that the aligner gives it in
// a call on these two chains alone, unless links that came with the pair lead to a better one. Every chain is read and
// prepared once, however many pairs it takes part in.
//
//   pairs --options FILE [--set name=value ...] pack DB_DIR OUT.pack THREADS
//     Reads the chains of a database folder and writes them, ready for aligning, into one file. A pack serves only
//     builds with the same version, arithmetic and settings. Its index lets a run load only the chains asked for.
//   pairs --options FILE [--set name=value ...] align PAIRS OUT THREADS [--whole] [--limit S] SOURCE ...
//     SOURCE: a database folder or a pack. Of chains with the same name in several sources the first is taken.
//     PAIRS: two names a line, separated by a tab; empty lines are skipped. A chain is named as its file in the
//     database folder, without ".cif". Optional cells: "=" and Z x 100, the blocks and the blocks as found of a
//     pair that is aligned already (Votes::read); then where its links lie (vote), with "=" in front in the second
//     pass. Before the pairs: "#links", a tab, a path and a zero byte for each file of links; a line of
//     "#numbers", name and numbers for each chain whose residues with a C-alpha atom aren't numbered 1, 2, 3 ...
//     OUT: one line for each pair, in the same order: the two names, the aligned blocks, Z. Blocks read a-b:n:
//     n residues from number a of the first chain on are aligned with n residues from number b of the second.
//     Nothing aligned: "-" and -2.00. Not computed: "-", "-" and the reason in a fifth cell; the run goes on.
//     A given result that stays: "=" and "=".
//     --whole: the fifth cell of a computed pair holds the alignment as found, before it was held to the best pair
//     of domains. --limit: CPU seconds allowed a pair (120).
// Exit code: 0; 1 if some pair was not computed; 2 if the run failed, which includes lack of memory or disk space
// and a signal from outside.
#include "align.hpp"
#include "filter.hpp"
#include "io_read.hpp"
#include "method.hpp"
#include "options.hpp"
#include "places.hpp"
#include "q.hpp"
#include "queue.hpp"
#include "steps.hpp"
#include "votes.hpp"
#include "written.hpp"
#include <cerrno>
#include <charconv>
#include <csignal>
#include <deque>
#include <dirent.h>
#include <fcntl.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <stdexcept>
#include <sys/mman.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>

namespace {
using flat::Chain;

using Wanted = std::unordered_map<std::string, int32_t>;  // the names in the list of pairs

std::vector<std::string> parts;  // the workers' temporary files

[[noreturn]] void fail(const std::string& why) {
    std::fprintf(stderr, "pairs: %s\n", why.c_str());
    for (const std::string& p : parts) unlink(p.c_str());
    _exit(2);  // other threads may be at work
}

// A pack holds this mark, origin(), the chains, the index (count; name, offset, size and checksum of each chain)
// and the index's offset. A chain is followed by the filter's description of it.
const char MAGIC[] = "PAIRSPACK4\n";

// What a pack's contents depend on: the aligner's version, the arithmetic of the build, and the settings.
std::string origin() {
    return "aligner 21, portable arithmetic 1\n" + options::all();
}

uint64_t checksum(const std::string& bytes) {
    uint64_t sum = bytes.size();
    for (size_t at = 0; at < bytes.size(); at += 8) {
        uint64_t word = 0;
        std::memcpy(&word, bytes.data() + at, std::min<size_t>(8, bytes.size() - at));
        sum += word * (at / 4 + 1);
    }
    return sum;
}

// Lists the fields of flat::Chain that a pack holds, for writing and for reading; "all" is packed apart.
template <class IO, class C>
void members(IO& io, C& c) {
    io(c.name);
    io(c.n);
    io(c.key);
    io(c.number);
    io(c.x);
    io(c.y);
    io(c.z);
    io(c.state);
    io(c.elements);
    io(c.tnodes);
    io(c.t_orig);
    io(c.t_deepest);
    io(c.t_parent);
    io(c.t_size);
    io(c.t_lca);
    io(c.t_possible);
    io(c.start.nodes);
    io(c.start.orig);
    io(c.start.deepest);
    io(c.start.parent);
    io(c.start.size);
    io(c.start.lca);
    io(c.start.possible);
    io(c.in_all);
}
// Appends values to a string.
struct Put {
    std::string text;
    void bytes(const void* p, size_t n) { text.append(static_cast<const char*>(p), n); }
    template <class T>
    void operator()(const T& v) {
        static_assert(std::is_arithmetic<T>::value, "");
        bytes(&v, sizeof v);
    }
    template <class T>
    void operator()(const std::vector<T>& v) {
        static_assert(std::is_trivially_copyable<T>::value, "");
        (*this)(uint32_t(v.size()));
        bytes(v.data(), v.size() * sizeof(T));
    }
    void operator()(const std::string& v) {
        (*this)(uint32_t(v.size()));
        text += v;
    }
};
// Takes values from the front of a text that came from the file "path".
struct Get {
    std::string_view text;
    const std::string& path;
    void bytes(void* p, size_t n) {
        if (n > text.size()) fail(path + " is damaged");
        if (n) std::memcpy(p, text.data(), n);
        text.remove_prefix(n);
    }
    size_t count(size_t each) {
        uint32_t n;
        bytes(&n, 4);
        if (n * each > text.size()) fail(path + " is damaged");
        return n;
    }
    template <class T>
    void operator()(T& v) {
        bytes(&v, sizeof v);
    }
    template <class T>
    void operator()(std::vector<T>& v) {
        v.resize(count(sizeof(T)));
        bytes(v.data(), v.size() * sizeof(T));
    }
    void operator()(std::string& v) {
        v.resize(count(1));
        bytes(&v[0], v.size());
    }
};

FILE* open_file(const std::string& path, const char* mode) {
    FILE* f = std::fopen(path.c_str(), mode);
    if (!f) fail("cannot open " + path + ": " + std::strerror(errno));
    return f;
}
void write_to(FILE* f, const std::string& text, const std::string& path) {
    if (std::fwrite(text.data(), 1, text.size(), f) != text.size()) fail("cannot write " + path);
}
void read_from(FILE* f, size_t n, std::string& text, const std::string& path) {
    text.resize(n);
    if (std::fread(&text[0], 1, n, f) != n) fail(path + " is damaged");
}
std::string stem(const std::string& name) { return name.substr(0, name.size() - 4); }  // without ".cif"

// Reads the chains whose name is wanted; all if "wanted" is null.
void read_folder(const std::string& dir, const Wanted* wanted, unsigned threads, std::deque<Chain>& out) {
    std::vector<std::string> names;
    DIR* d = opendir(dir.c_str());
    if (!d) fail("cannot read the folder " + dir);
    while (dirent* e = readdir(d)) {
        const std::string n(e->d_name);
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".cif") == 0) names.push_back(n);
    }
    closedir(d);
    std::sort(names.begin(), names.end());
    if (wanted)
        names.erase(
            std::remove_if(names.begin(), names.end(), [&](const std::string& n) { return !wanted->count(stem(n)); }),
            names.end());
    std::vector<Chain> read;
    io::read_set(dir, names, threads, read);
    for (Chain& c : read) {
        if (access((dir + "/" + stem(c.name) + ".dssp.mmcif").c_str(), R_OK)) c.n = 0;  // counts as not read
        out.push_back(std::move(c));
    }
}

// Leaves out what neither preparing nor aligning reads.
void write_pack(std::deque<Chain>& all, unsigned threads, const std::string& path) {
    std::vector<qf::FChain> filter(all.size());
    std::vector<qf::PrepScratch> scratch(threads);
    share_out(all.size(), 4, threads, [&](unsigned me, size_t k, size_t until) {
        for (; k < until; ++k) try {
                qf::prepare(all[k], filter[k], scratch[me]);
            } catch (const std::exception&) { all[k].n = 0; }
    });
    FILE* f = open_file(path, "wb");
    Put head, index;
    head.bytes(MAGIC, sizeof MAGIC);
    head(origin());
    write_to(f, head.text, path);
    uint64_t at = head.text.size();
    index(uint64_t(all.size()));
    for (size_t k = 0; k < all.size(); ++k) {
        Chain &c = all[k], whole;
        if (c.all) {
            whole.n = c.all->n;
            whole.x = c.all->x;
            whole.y = c.all->y;
            whole.z = c.all->z;
            whole.start = c.all->start;
        }
        Put chain;
        members(chain, c);
        chain(uint8_t(bool(c.all)));
        if (c.all) members(chain, whole);
        chain(filter[k].row);
        chain(filter[k].place);
        write_to(f, chain.text, path);
        index(c.name);
        index(at);
        index(uint64_t(chain.text.size()));
        index(checksum(chain.text));
        at += chain.text.size();
    }
    index(at);
    write_to(f, index.text, path);
    if (std::fclose(f)) fail("cannot write " + path);
}

// Where a pack holds a chain. name: its place in the table of names.
struct Stored {
    const std::string* path = nullptr;
    int32_t name = 0;
    uint64_t at = 0, size = 0, sum = 0;
};

// Finds the chains whose name is wanted.
void list_pack(const std::string& path, const Wanted& wanted, std::vector<Stored>& out) {
    FILE* f = open_file(path, "rb");
    Put head;
    head.bytes(MAGIC, sizeof MAGIC);
    head(origin());
    std::string text(head.text.size(), 0), listing;
    text.resize(std::fread(&text[0], 1, text.size(), f));
    if (text.compare(0, sizeof MAGIC, MAGIC, sizeof MAGIC))
        fail(path + " is neither a database folder nor a pack of this version");
    if (text != head.text) fail(path + " was packed by another build or under other settings; pack it again");
    uint64_t index_at, n;
    if (fseeko(f, -8, SEEK_END)) fail(path + " is damaged");
    const uint64_t end = uint64_t(ftello(f));
    read_from(f, 8, text, path);
    std::memcpy(&index_at, text.data(), 8);
    if (index_at > end || fseeko(f, off_t(index_at), SEEK_SET)) fail(path + " is damaged");
    read_from(f, end - index_at, listing, path);
    Get index{listing, path};
    for (index(n); n; --n) {
        std::string name;
        uint64_t at, size, sum;
        index(name);
        index(at);
        index(size);
        index(sum);
        if (name.size() < 5 || at > index_at || size > index_at - at) fail(path + " is damaged");
        if (const auto w = wanted.find(stem(name)); w != wanted.end()) out.push_back({&path, w->second, at, size, sum});
    }
    std::fclose(f);
}

// Loads a chain from its pack, and the rows and places of its filter.
void load(const Stored& s, Chain& c, qf::FChain& filter) {
    const std::string& path = *s.path;
    std::string text(s.size, 0);
    const int file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (pread(file, &text[0], s.size, off_t(s.at)) != ssize_t(s.size) || checksum(text) != s.sum)
        fail(path + " is damaged");
    close(file);
    Get get{text, path};
    uint8_t whole;
    members(get, c);
    get(whole);
    if (whole) {
        auto all = std::make_shared<Chain>();
        members(get, *all);
        c.all = all;
    }
    if (!c.n) return;
    get(filter.row);
    get(filter.place);
    if (filter.row.size() != size_t(c.n) * 16) fail(path + " is damaged");
    filter.n = c.n;
}

// Makes all that the filter derives from the rows and places of s.
void unfold(const qf::FChain& s, qf::FChain& d) {
    thread_local std::vector<int32_t> residues;
    while (residues.size() < size_t(s.n)) residues.push_back(int32_t(residues.size()));
    qf::slice(s, residues.data(), s.n, d);
}

// The copies take what the schedule and its steps read of a prepared chain. d keeps its memory from pair to pair.
void copy(const Chain& s, Chain& d) {
    d.n = s.n;
    d.key = s.key;
    d.x = s.x;
    d.y = s.y;
    d.z = s.z;
    d.tnodes = s.tnodes;
    d.t_orig = s.t_orig;
    d.t_deepest = s.t_deepest;
    d.t_parent = s.t_parent;
    d.t_size = s.t_size;
    d.t_lca = s.t_lca;
    d.t_possible = s.t_possible;
    d.start = s.start;
}
void copy(const qf::FChain& s, qf::FChain& d) {
    d.n = s.n;
    d.row = s.row;
    if (d.lanes.room < s.lanes.room) d.lanes.exactly(s.lanes.room - 64);
    std::memcpy(d.lanes.p, s.lanes.p, s.lanes.room);
    d.stripes = s.stripes;
    d.at = s.at;
    d.next = s.next;
    d.place = s.place;
}
template <class T>
void copy(const qa::Buf<T>& s, qa::Buf<T>& d) {
    if (s.n) std::memcpy(static_cast<void*>(d.need(s.n)), s.p, s.n * sizeof(T));
}
void copy(const qa::AChain& s, qa::AChain& d) {
    d.n = s.n;
    d.c = s.c;
    d.el = s.el;
    d.rank = s.rank;
    copy(s.frame, d.frame);
    copy(s.second, d.second);
    std::copy(s.from, s.from + 3, d.from);
    std::copy(s.second_at, s.second_at + 2, d.second_at);
    d.beg = s.beg;
    d.end = s.end;
    d.in = s.in;
    d.unit = s.unit;
    d.tree = s.tree;
}

// A worker's places for two chains and its working memory, kept from pair to pair.
struct Bench {
    std::vector<Chain> c = std::vector<Chain>(2);
    std::vector<qf::FChain> f = std::vector<qf::FChain>(2);
    std::vector<qa::AChain> a = std::vector<qa::AChain>(2);
    std::vector<uint16_t> end = std::vector<uint16_t>(1);
    q::QuickSteps steps{c, f, a, end, 1};
    kern::Scratch zs;
    q::WrittenScratch ws;
};

// The settings of finish(), as a call on two chains takes them.
struct Finishing {
    q::WrittenKnobs full = q::WrittenKnobs::from_options();
    float least_S = float(options::number("q_written_least_S", -1e30)),
          start = float(options::number("q_written_start", -1)), near = float(options::number("q_written_near", -1));
    Finishing() {
        // With two chains there is one pair, so the thresholds on Z that are meant for large sets don't apply.
        full.polish.from = -99;
    }
};

// The alignment as found, the one that is reported, and the figures of that one.
struct Result {
    q::Pairs found, m;
    kern::Z z;
};

// The figures of a list of c0 and c1 on the whole chains.
kern::Z reported(const Chain& c0, const Chain& c1, q::Pairs m, kern::Scratch& zs) {
    if (m.empty()) return {};
    const Chain &x = c0.all ? *c0.all : c0, &y = c1.all ? *c1.all : c1;
    for (auto& e : m) {
        if (c0.all) e.first = c0.in_all[size_t(e.first)];
        if (c1.all) e.second = c1.in_all[size_t(e.second)];
    }
    return kern::z_of(x, y, kern::tree_of_index(x.start), kern::tree_of_index(y.start), m.data(), int(m.size()), zs,
                      kern::FINEST);
}

// What is reported of the list p of A and B, whose copies b holds. The pair of domains is chosen again among both
// kinds of domain tree, and the list is held to it and trimmed.
Result finish(const Chain& A, const Chain& B, Bench& b, const q::Aligned& p, const Finishing& k) {
    constexpr float START_MORE = 1.005f;
    std::vector<Chain>& c = b.c;
    kern::Scratch& zs = b.zs;
    if (p.m.empty() || !(p.S_units > k.least_S)) return {};
    q::Pairs a = p.m;
    int ua = p.unit_a, ub = p.unit_b;
    float most_S = p.S_units;
    bool turn = false;
    const float start = k.start, near = k.near;
    if (p.z >= k.full.polish.from)
        for (int own = 0; own < 2; ++own) {
            if (p.S == p.S_units) continue;
            const kern::Tree U = own ? kern::tree_of_chain(c[0]) : kern::tree_of_index(c[0].start),
                             V = own ? kern::tree_of_chain(c[1]) : kern::tree_of_index(c[1].start);
            const kern::Z z = kern::z_of(c[0], c[1], U, V, a.data(), int(a.size()), zs, kern::QUICK);
            if (!own && z.unit_a >= 0 && z.unit_b >= 0 && z.S_units > most_S * START_MORE &&
                z.z + 2 > (p.z + 2) * (1 - start)) {
                turn = true;
                ua = z.unit_a;
                ub = z.unit_b;
                most_S = z.S_units;
            }
            for (int u = 0; u < U.nodes; ++u)
                for (int v = 0; v < V.nodes; ++v) {
                    const float S = zs.T[size_t(u * V.nodes + v)];
                    if (S > most_S * START_MORE && U.possible[u] && V.possible[v] &&
                        2 * S > (std::max(p.z, z.z) + 2) * (1 - near) *
                                    kern::mean_score(std::sqrt(float(U.size[u]) * float(V.size[v])))) {
                        turn = !own;
                        ua = U.orig[u];
                        ub = V.orig[v];
                        most_S = S;
                    }
                }
        }
    if (turn) {
        c[0].turn_units();
        c[1].turn_units();
    }
    q::written(c[0], c[1], ua, ub, p.z, a, k.full, b.ws);
    if (turn) {
        c[0].turn_units();
        c[1].turn_units();
    }
    const kern::Z z = reported(A, B, a, zs);
    return {p.m, std::move(a), z};
}

void append_blocks(const Chain& A, const Chain& B, bool turned, q::Pairs& m, std::string& out) {
    const int32_t *a = A.number.data(), *b = B.number.data();
    if (turned)
        for (auto& e : m) std::swap(e.first, e.second);
    for (size_t k = 0; k < m.size();) {
        const int32_t x = a[m[k].first], y = b[m[k].second];
        size_t e = k + 1;
        while (e < m.size() && a[m[e].first] == x + int32_t(e - k) && b[m[e].second] == y + int32_t(e - k)) ++e;
        if (k) out += ',';
        out += std::to_string(x);
        out += '-';
        out += std::to_string(y);
        out += ':';
        out += std::to_string(e - k);
        k = e;
    }
    if (m.empty()) out += '-';
}

// Z x 100 as it is printed, halves rounded away from zero.
int64_t hundredths(double z) {
    if (!(std::fabs(z) < 1e15)) throw std::runtime_error("no finite Z-score");
    const int64_t v = int64_t(std::fabs(z) * 100 + 0.5);
    return z < 0 ? -v : v;
}

// The chains of a run, and what depends on one chain alone.
struct Loaded {
    std::deque<Chain> chains;
    std::vector<qf::FChain> filter;  // without what only the first look needs
    std::vector<qa::AChain> align;
    std::vector<std::vector<int>> place;  // 1 + the place of each residue that links count, or 0
    std::vector<std::string_view> links;  // the files of links
};

// The filter's first look at a pair: its score, and the residue at which that is reached.
struct Look {
    int16_t raw;
    uint16_t end;
};

// Aligns the chains i and j alone.
Result alone(const Loaded& all, size_t i, size_t j, Look look, const Finishing& last, Bench& b) {
    copy(all.filter[i], b.f[0]);
    copy(all.filter[j], b.f[1]);
    q::Table t;
    t.init(2, 1);
    float raw = look.raw, prior;
    b.end[0] = look.end;
    qf::priors(b.f, &raw, &prior);
    t.pair[0].prior = prior;
    q::lay_out(b.c, t, b.steps, 1);
    const q::Pair& p = t.pair[0];
    q::Aligned x{{}, p.S, p.z, p.S_units, p.unit_a, p.unit_b};
    q::Table::alignment(p, false, x.m);
    return finish(all.chains[i], all.chains[j], b, x, last);
}

// True if Z x 100 falls by at most 100.
bool may_move(int64_t from, int64_t to) { return from - to <= 100; }

// The share of the pairs of m that "with" holds too.
double shared_with(const q::Pairs& m, const q::Pairs& with) {
    size_t same = 0;
    auto h = with.begin();
    for (const auto& e : m) {
        while (h != with.end() && h->first < e.first) ++h;
        same += h != with.end() && *h == e;
    }
    return double(same) / double(m.size());
}

constexpr size_t LEAST = 4;  // pairs that refining needs

// A list to try, and how it is refined, if at all.
struct Start {
    q::Pairs m;
    std::optional<q::Steps::From> how;
};

// Finds the lists to try for a pair (a, b), whose result so far is r. cell: "@", the numbers of a and b among the
// links, then file, begin and end of the links of a, of b and, if a may lack the one with b, of further links of a. In
// the second pass the links are the results of the first, and r gets that of the pair. "&" in place of "@": a search,
// which has no second pass, so the last list is refined too.
void vote(const Loaded& all, std::string_view cell, bool second, Result& r, Votes& votes, std::vector<Start>& starts) {
    constexpr double SAME = 0.95;  // a list that shares more with the result or an earlier list is left out
    constexpr double MORE = 0.05;  // support that the last list must have over the result in the second pass
    uint64_t v[11] = {};
    const char* at = cell.data();
    for (uint64_t& x : v) at = std::from_chars(std::min(at + 1, cell.end()), cell.end(), x).ptr;
    const std::string_view of_a = all.links.at(v[2]).substr(v[3], v[4] - v[3]),
                           of_b = all.links.at(v[5]).substr(v[6], v[7] - v[6]),
                           further = all.links.at(v[8]).substr(v[9], v[10] - v[9]);
    q::Pairs own;
    const int64_t weight = votes.direct(of_a, further, of_b, uint32_t(v[0]), uint32_t(v[1]), own);
    votes.through(of_a, of_b);
    starts = {{{}, q::Steps::WAYS}, {own, q::Steps::THIN}, {{}, {}}};
    if (cell[0] == '&') starts[2].how = q::Steps::THIN;
    votes.own(r.m, 2 * weight);  // still empty in the second pass
    votes.own(own, 2 * weight);
    votes.heaviest(starts[2].m);
    if (second) {
        r.found = r.m = own;
        r.z.z = float(weight) / 100;
        if (votes.support(starts[2].m) < votes.support(own) + MORE) return starts.clear();
    }
    votes.heaviest_of_ways(starts[0].m);
    for (size_t k = starts.size(); k--;) {
        const auto s = starts.begin() + long(k);
        const auto repeats = [&](const q::Pairs& m) { return shared_with(s->m, m) > SAME; };
        if (s->m.size() < LEAST || repeats(r.found) ||
            std::any_of(starts.begin(), s, [&](const Start& t) { return repeats(t.m); }))
            starts.erase(s);
    }
}

// Tries the starts for the chains i and j, whose copies b holds, and replaces r if they lead to a better result.
// scored: r.z is computed. Else it holds the printed Z alone, valid from 0.02 on, as a link's strength is at least 0.01.
void adjust(const Loaded& all, size_t i, size_t j, Bench& b, const std::vector<Start>& starts, Votes& votes,
            Finishing last, bool scored, Result& r) {
    constexpr size_t SAMPLE = 64;  // pairs
    const Chain &c0 = all.chains[i], &c1 = all.chains[j];
    const qf::FChain &f0 = all.filter[i], &f1 = all.filter[j];
    const float mean = kern::mean_score(std::sqrt(float(c0.n) * float(c1.n)));
    // The filter's score of a residue pair, counted as the engine does when it judges places.
    static const float unlike = q::PlaceKnobs::from_options().unlike;
    const auto like = [&](std::pair<int, int> e) {
        const float v = qf::cell_score(f0, e.first, f1, e.second);
        return v < 0 ? unlike * v : v;
    };
    const auto likeness = [&](const q::Pairs& m) {
        float sum = 0;
        for (const auto& e : m) sum += like(e);
        return sum / mean;
    };
    const auto figure = [&](const q::Aligned& x) {
        return double(q::merit(x.z, x.S, c0, c1, 3)) + double(likeness(x.m)) + 2 * votes.support(x.m);
    };
    q::Aligned held, best, mixed;
    double top = -1e30;
    if (held.m = r.found; !held.m.empty()) {
        b.steps.score(0, 0, 1, false, held);
        top = figure(held);
    }
    const double to_beat = top;
    std::vector<q::Pairs> lists{{}, r.m};  // the best list, the reported one and all that were tried
    // Only the closing pass follows growth, and it is never skipped. Runs from 7 pairs on stay fixed in growth.
    const qa::Plan usual = qa::knobs.plan[2];
    qa::knobs.plan[2].settle = 0;
    qa::knobs.plan[2].held = 7;
    qa::knobs.plan[2].stop2 = -9;
    for (const Start& s : starts) {
        q::Aligned x;
        x.m = s.m;
        b.steps.score(0, 0, 1, true, x);
        if (x.m.size() < LEAST) continue;
        if (s.how) b.steps.refine(0, 0, 1, *s.how, x);
        if (x.m.empty() || !std::isfinite(x.z) || !std::isfinite(x.S)) continue;
        lists.push_back(x.m);
        if (const double v = figure(x); v > top) {
            top = v;
            best = std::move(x);
        }
    }
    qa::knobs.plan[2] = usual;

    // The best stretches of all lists. A pair weighs what it adds to S beside a sample of the best list, its filter
    // score and its votes.
    const q::Pairs& from = lists[0] = best.m.empty() ? held.m : best.m;
    if (const size_t n = from.size(); lists.size() > 2 && n >= LEAST) {
        const size_t count = std::min(n, SAMPLE);
        q::Pairs sample;
        for (size_t k = 0; k < count; ++k) sample.push_back(from[(2 * k + 1) * n / (2 * count)]);
        const auto weigh = [&](const q::Pairs& m, std::vector<double>& weight) {
            std::vector<float> field(m.size());
            kern::field_cells(c0, c1, sample.data(), int(count), m.data(), int(m.size()), field.data(), b.zs);
            for (size_t k = 0; k < m.size(); ++k)
                weight[k] = 0.2 + 2 * double(field[k]) * double(n) / double(count) + double(like(m[k]));
        };
        votes.mix(lists, weigh, mean, 6, mixed.m);
        if (mixed.m.size() < LEAST || mixed.m == from) mixed.m.clear();
        else if (b.steps.score(0, 0, 1, false, mixed); !(figure(mixed) > to_beat)) mixed.m.clear();
    }
    if (best.m.empty() && mixed.m.empty()) return;
    const auto score_r = [&] {
        if (!std::exchange(scored, true)) r.z = reported(c0, c1, r.m, b.zs);
    };
    if (hundredths(r.z.z) < 2) score_r();
    // A new list isn't polished. At first its gaps are filled to a wider tolerance, mainly by prolonging its runs.
    // What is reported of it must be higher than before in Z, S or likeness.
    last.full.polish.passes = 0;
    Finishing wide = last;
    wide.full.fill_theta = 0.33f;
    wide.full.fill_open = 25;
    for (const q::Aligned* x : {&mixed, &best})
        for (const Finishing* how : {&wide, &last}) {
            if (x->m.empty() || x->m == held.m) break;
            Result y = finish(c0, c1, b, *x, *how);
            if (y.m == r.m) return;
            if (y.m.empty() || !may_move(hundredths(r.z.z), hundredths(y.z.z))) continue;
            if (hundredths(y.z.z) <= hundredths(r.z.z) && !(likeness(y.m) > likeness(r.m)))
                if (score_r(); !(y.z.z > r.z.z || y.z.S > r.z.S)) continue;
            r = std::move(y);
            return;
        }
}

// The aligner takes the longer chain first, then goes by content.
bool goes_second(const Chain& A, const Chain& B) {
    return A.n != B.n ? A.n < B.n : A.key != B.key ? A.key > B.key : A.name > B.name;
}

// Appends the cells of the pair of chains (a, b) to out. cells: the further cells of its line, each behind a tab.
// bare: nothing is tried. False if the cells give a result that doesn't fit.
bool align_pair(const Loaded& all, int a, int b, Look look, std::string_view cells, bool bare, const Finishing& last,
                bool whole, Bench& bench, std::string& out) {
    const Chain &A = all.chains[size_t(a)], &B = all.chains[size_t(b)];
    const bool turned = goes_second(A, B);
    const int i = turned ? b : a, j = turned ? a : b;
    const auto lay_out = [&] {
        for (const int k : {0, 1}) {
            copy(all.chains[size_t(k ? j : i)], bench.c[size_t(k)]);
            copy(all.align[size_t(k ? j : i)], bench.a[size_t(k)]);
        }
    };
    const auto next_cell = [&] {
        const std::string_view cell = cells.substr(cells.empty() ? 0 : 1, cells.find('\t', 1) - 1);
        cells.remove_prefix(std::min(cell.size() + 1, cells.size()));
        return cell;
    };
    const auto whole_number = [](std::string_view text) {
        int32_t v = 0;
        std::from_chars(text.data(), text.data() + text.size(), v);
        return v;
    };
    const bool given = !cells.rfind("\t=", 0), second = !cells.rfind("\t=@", 0);
    static Votes votes;
    if (!cells.empty())
        votes.begin(all.place.at(size_t(a)), all.place.at(size_t(b)), turned, (turned ? B : A).n, (turned ? A : B).n);
    Result r;
    int64_t z_given = 0;
    if (!given) {
        lay_out();
        r = alone(all, size_t(i), size_t(j), look, last, bench);
    } else if (!second) {
        z_given = whole_number(next_cell().substr(1));
        for (q::Pairs* m : {&r.m, &r.found}) votes.read(next_cell(), *m);
        if (r.found.empty()) r.found = r.m;
    }
    std::vector<Start> starts;
    if (!cells.empty() && !bare) vote(all, next_cell().substr(second), second, r, votes, starts);
    if (given && !starts.empty()) {
        lay_out();
        if (!second) r.z = reported(all.chains[size_t(i)], all.chains[size_t(j)], r.m, bench.zs);
        if (!second && z_given != hundredths(r.z.z)) return false;
    }
    const q::Pairs before = given ? r.m : q::Pairs();
    if (!starts.empty()) adjust(all, size_t(i), size_t(j), bench, starts, votes, last, !second, r);
    if (given && r.m == before) {
        out += "=\t=";
        return true;
    }
    const int64_t z = hundredths(r.z.z), v = std::abs(z);
    append_blocks(A, B, turned, r.m, out);
    out += z < 0 ? "\t-" : "\t";
    out += std::to_string(v / 100);
    out += '.';
    out += char('0' + v / 10 % 10);
    out += char('0' + v % 10);
    if (whole) {
        out += '\t';
        append_blocks(A, B, turned, r.found, out);
    }
    return true;
}

// The pairs are dealt out in batches to worker processes, so that a crash or an endless pair costs that pair alone.
constexpr size_t NONE = ~size_t(0);
constexpr unsigned MOST_WORKERS = 1024;
#ifdef PORTABLE_STAND_IN
constexpr size_t WORTH_A_WORKER = 100000;
#else
constexpr size_t WORTH_A_WORKER = 600000;  // residues times residues; a worker costs some milliseconds
#endif
constexpr int PAIR_FAILED = 90, WRITE_FAILED = 91, NO_MEMORY = 92;  // exit codes of a worker
bool in_worker = false;
// A pair, as places in the table of names, and the place in the list at which its names end.
struct Asked {
    int32_t a, b;
    size_t rest;
    bool afresh;  // it comes without an earlier result
    Look look;
};
// chain: -1 if no source holds it.
struct Name {
    std::string text;
    int32_t chain;
    std::string_view numbers;  // of the residues that links count, if they aren't 1, 2, 3 ...
};
// What a worker has in hand.
struct Slot {
    volatile size_t batch, pair;
};
struct Shared {
    std::atomic<size_t> next, faults;
    Slot slot[MOST_WORKERS];
};

struct Run : Loaded {
    std::vector<Name> names;
    std::vector<Asked> asked;
    std::string_view list;               // the text of PAIRS
    std::set<size_t> bare;               // pairs on which a worker ended once; nothing is tried for them
    std::map<size_t, std::string> lost;  // pairs on which a worker ended again, and why
    Finishing last;
    bool whole = false;
    unsigned limit = 120;
    size_t batch_size = 64;
    Shared* shared = nullptr;

    // Appends the line of pair k. Returns whether the pair was computed.
    bool one(size_t k, Bench& bench, std::string& out) const {
        const Name &a = names[size_t(asked[k].a)], &b = names[size_t(asked[k].b)];
        out += a.text;
        out += '\t';
        out += b.text;
        out += '\t';
        std::string fault;
        if (const auto l = lost.find(k); l != lost.end()) fault = l->second;
        for (const Name* n : {&b, &a})
            if (n->chain < 0) fault = n->text + " is in no source";
            else if (!chains[size_t(n->chain)].n) fault = n->text + " could not be read";
        if (fault.empty()) {
            const itimerval clock{{0, 0}, {time_t(limit), 0}};
            setitimer(ITIMER_PROF, &clock, nullptr);
            std::string_view cells = list.substr(asked[k].rest);
            cells = cells.substr(0, cells.find('\n'));
            if (!cells.empty() && cells.back() == '\r') cells.remove_suffix(1);
            std::optional<Bench> own;  // so that the memory of a very large pair isn't kept
            if (size_t(chains[size_t(a.chain)].n) * size_t(chains[size_t(b.chain)].n) > 4000000) own.emplace();
            if (!align_pair(*this, a.chain, b.chain, asked[k].look, cells, bare.count(k), last, whole,
                            own ? *own : bench, out))
                fault = "the given result doesn't fit the chains";
            const itimerval off{};
            setitimer(ITIMER_PROF, &off, nullptr);  // time that is left must not run out between pairs
        }
        if (!fault.empty()) out += "-\t-\t" + fault;
        out += '\n';
        return fault.empty();
    }
    // A worker writes whole batches, each behind its number and length, in rising order. again: the batch on
    // which the worker before it ended; it is done first and appended to the same file.
    [[noreturn]] void work(Slot& slot, size_t again, const std::string& path) const {
#ifdef __linux__
        prctl(PR_SET_PDEATHSIG, SIGKILL);  // no worker outlives the run
#endif
        in_worker = true;
        std::signal(SIGPROF, SIG_DFL);
        FILE* f = std::fopen(path.c_str(), again == NONE ? "wb" : "ab");
        if (!f) _exit(WRITE_FAILED);
        std::string out;
        Bench bench;
        for (size_t batch; (batch = again != NONE ? again : shared->next++) * batch_size < asked.size(); again = NONE) {
            const size_t from = batch * batch_size, to = std::min(asked.size(), from + batch_size);
            slot.batch = batch;
            out.clear();
            size_t faults = 0;
            try {
                for (size_t k = from; k < to; ++k) {
                    slot.pair = k;
                    faults += !one(k, bench, out);
                }
            } catch (...) { _exit(PAIR_FAILED); }  // the aligner's buffers may be half written, so a new worker goes on
            slot.pair = NONE;
            shared->faults += faults;
            const uint64_t head[2] = {batch, out.size()};
            if (std::fwrite(head, 8, 2, f) != 2 || std::fwrite(out.data(), 1, out.size(), f) != out.size() ||
                std::fflush(f))
                _exit(WRITE_FAILED);
        }
        _exit(0);
    }
};

std::string_view mapped(const std::string& path) {
    const int file = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat x;
    if (file < 0 || fstat(file, &x) || !S_ISREG(x.st_mode)) fail("cannot open " + path);
    const void* text = x.st_size ? mmap(nullptr, size_t(x.st_size), PROT_READ, MAP_SHARED, file, 0) : "";
    if (text == MAP_FAILED) fail("cannot read " + path);
    close(file);
    return {static_cast<const char*>(text), size_t(x.st_size)};
}

void read_list(const std::string& path, Wanted& name_of, Run& r) {
    r.list = mapped(path);
    const auto name = [&](std::string_view s) {
        const auto [at, fresh] = name_of.emplace(s, int32_t(r.names.size()));
        if (fresh) r.names.push_back({at->first, -1, {}});
        return at->second;
    };
    size_t at = 0;
    for (size_t end; !r.list.compare(at, 7, "#links\t"); at = end + 1) {
        if ((end = r.list.find('\0', at)) == std::string::npos)
            fail(path + ": a #links entry lacks its closing zero byte");
        r.links.push_back(mapped(&r.list[at + 7]));
    }
    for (size_t end, number = 1; at < r.list.size(); at = end + 1, ++number) {
        end = std::min(r.list.find('\n', at), r.list.size());
        std::string_view line = r.list.substr(at, end - at);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
        if (line.empty()) continue;
        if (!line.rfind("#numbers\t", 0)) {
            const size_t tab = line.find('\t', 9);
            r.names[size_t(name(line.substr(9, tab - 9)))].numbers = line.substr(tab + 1);
            continue;
        }
        const size_t a = line.find('\t'), b = std::min(line.find('\t', a + 1), line.size());
        if (!a || a == std::string::npos || a + 1 == b)
            fail(path + ": line " + std::to_string(number) + " does not hold two names");
        const int32_t first = name(line.substr(0, a)), second = name(line.substr(a + 1, b - a - 1));
        r.asked.push_back({first, second, at + b, line.find("\t=", b) == std::string::npos, {}});
    }
}

void find_places(const Chain& c, std::string_view numbers, std::vector<int>& place) {
    place.assign(numbers.empty() ? size_t(c.number.back()) + 1 : 1, 0);
    if (numbers.empty())
        for (int k = 0; k < c.n; ++k) place[size_t(c.number[size_t(k)])] = k + 1;
    auto held = c.number.begin();
    for (const char *at = numbers.data(), *end = at + numbers.size(); at < end; ++at) {
        int32_t number = 0;
        at = std::from_chars(at, end, number).ptr;
        held = std::lower_bound(held, c.number.end(), number);
        place.push_back(held != c.number.end() && *held == number ? int(held - c.number.begin()) + 1 : 0);
    }
}

void prepare_chains(const std::vector<std::string>& sources, const Wanted& wanted, unsigned threads, Run& r) {
    std::vector<Stored> stored;  // of each chain; without a path if it came from a folder
    for (const std::string& s : sources) {
        struct stat x;
        if (!stat(s.c_str(), &x) && S_ISDIR(x.st_mode)) read_folder(s, &wanted, threads, r.chains);
        else list_pack(s, wanted, stored);
        for (size_t k = stored.size(); k < r.chains.size(); ++k)
            stored.push_back({nullptr, wanted.at(stem(r.chains[k].name))});
        r.chains.resize(stored.size());
    }
    for (size_t k = stored.size(); k--;) r.names[size_t(stored[k].name)].chain = int32_t(k);
    r.filter = std::vector<qf::FChain>(r.chains.size());
    r.align = std::vector<qa::AChain>(r.chains.size());
    r.place.resize(r.links.empty() ? 0 : r.chains.size());
    std::vector<qf::PrepScratch> scratch(threads);
    std::vector<qf::FChain> full(threads);
    const bool afresh = std::any_of(r.asked.begin(), r.asked.end(), [](const Asked& p) { return p.afresh; });
    share_out(r.chains.size(), 4, threads, [&](unsigned me, size_t b, size_t e) {
        for (size_t k = b; k < e; ++k) {
            Chain& c = r.chains[k];
            qf::FChain& filter = r.filter[k];
            if (stored[k].path) load(stored[k], c, filter);
            if (!c.n) continue;
            try {
                if (!filter.n) qf::prepare(c, full[me], scratch[me]);
                else if (afresh) unfold(filter, full[me]);
                if (afresh) {
                    qf::lay_columns(full[me]);
                    copy(full[me], filter);
                } else if (!filter.n) filter.row = full[me].row;  // all that the step reads
                qa::prepare(c, r.align[k], afresh);  // only a pair alone needs frames
                if (!r.links.empty()) find_places(c, r.names[size_t(stored[k].name)].numbers, r.place[k]);
            } catch (const std::exception&) { c.n = 0; }  // its pairs are then reported as not computed
        }
    });
}

// The filter scores a chain against 16 shorter ones at about the price of one, so the pairs that share their longer
// chain are looked at together.
void look_at_pairs(unsigned threads, Run& r) {
    constexpr size_t GROUP = 16;
    struct Job {
        int32_t first, second;  // chains, in the aligner's order
        size_t pair;
    };
    std::vector<Job> jobs;
    for (size_t k = 0; k < r.asked.size(); ++k) {
        const int32_t a = r.names[size_t(r.asked[k].a)].chain, b = r.names[size_t(r.asked[k].b)].chain;
        if (!r.asked[k].afresh || a < 0 || b < 0 || !r.chains[size_t(a)].n || !r.chains[size_t(b)].n) continue;
        jobs.push_back(goes_second(r.chains[size_t(a)], r.chains[size_t(b)]) ? Job{b, a, k} : Job{a, b, k});
    }
    std::sort(jobs.begin(), jobs.end(), [&](const Job& x, const Job& y) {
        return x.first != y.first ? x.first < y.first : r.chains[size_t(x.second)].n > r.chains[size_t(y.second)].n;
    });
    std::vector<size_t> groups;  // where each begins
    for (size_t k = 0; k < jobs.size(); ++k)
        if (!k || jobs[k].first != jobs[k - 1].first || k - groups.back() == GROUP) groups.push_back(k);
    groups.push_back(jobs.size());
    share_out(groups.size() - 1, 4, threads, [&](unsigned, size_t g, size_t until) {
        float raw[GROUP * (GROUP + 1) / 2];
        uint16_t end[GROUP * (GROUP + 1) / 2];
        for (std::vector<qf::FChain> f; g < until; ++g) {
            const Job* job = &jobs[groups[g]];
            f.resize(groups[g + 1] - groups[g] + 1);
            unfold(r.filter[size_t(job->first)], f[0]);
            for (size_t k = 1; k < f.size(); ++k) {
                unfold(r.filter[size_t(job[k - 1].second)], f[k]);
                f[k].rows = 0;  // so these aren't scored against each other
            }
            qf::look(f, 1, raw, end);
            for (size_t k = 0; k + 1 < f.size(); ++k) r.asked[job[k].pair].look = {int16_t(raw[k]), end[k]};
        }
    });
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

void run_workers(const std::string& out_file, unsigned threads, Run& r) {
    r.shared =
        static_cast<Shared*>(mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
    if (r.shared == MAP_FAILED) fail("out of memory");
    size_t work = 0;
    for (const Asked& p : r.asked)
        if (const int32_t a = r.names[size_t(p.a)].chain, b = r.names[size_t(p.b)].chain; a >= 0 && b >= 0)
            work += size_t(r.chains[size_t(a)].n) * size_t(r.chains[size_t(b)].n);
    threads = unsigned(std::min<size_t>(threads, 1 + work / WORTH_A_WORKER));
    const size_t share = r.asked.size() / threads;
    r.batch_size = std::clamp<size_t>(share / 8, 1, std::clamp<size_t>(share / 256, 16, 128));
    std::map<pid_t, unsigned> slot_of;
    const auto start = [&](unsigned s, size_t again) {
        if (again == NONE) parts.push_back(out_file + ".part" + std::to_string(s));
        r.shared->slot[s].pair = NONE;
        const pid_t p = fork();
        if (p < 0) fail("cannot start a worker process");
        if (!p) r.work(r.shared->slot[s], again, parts[s]);
        slot_of[p] = s;
    };
    for (unsigned s = 0; s < std::clamp<size_t>(r.asked.size(), 1, threads); ++s) start(s, NONE);
    while (!slot_of.empty()) {
        int status;
        const pid_t p = wait(&status);
        if (p < 0 && errno == EINTR) continue;
        if (p < 0) fail("waiting for the worker processes failed");
        const unsigned s = slot_of[p];
        slot_of.erase(p);
        if (WIFEXITED(status) && !WEXITSTATUS(status)) continue;
        const Slot& slot = r.shared->slot[s];
        const int signal = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
        if (signal && signal != SIGSEGV && signal != SIGFPE && signal != SIGABRT && signal != SIGPROF)
            fail("a worker process was stopped by signal " + std::to_string(signal));
        if (!signal && WEXITSTATUS(status) == WRITE_FAILED)
            fail("cannot write beside " + out_file + "; is the disk full?");
        if (!signal && WEXITSTATUS(status) == NO_MEMORY) fail("out of memory");
        if (!signal && WEXITSTATUS(status) == 2) fail("a worker process could not read a file or allocate memory");
        if (slot.pair == NONE || (!signal && WEXITSTATUS(status) != PAIR_FAILED)) fail("a worker process failed");
        if (!r.bare.insert(size_t(slot.pair)).second)
            r.lost[size_t(slot.pair)] =
                signal == SIGPROF ? "not finished within " + std::to_string(r.limit) + " CPU seconds"
                : signal          ? "the alignment program crashed on this pair (signal " + std::to_string(signal) + ")"
                                  : "the alignment program failed on this pair";
        start(s, slot.batch);
    }
}

// Joins the workers' files in the order of the batches.
void join_parts(const std::string& out_file, size_t batches) {
    struct Part {
        FILE* f;
        uint64_t head[2];
        bool more() { return std::fread(head, 8, 2, f) == 2; }
    };
    using At = std::pair<uint64_t, size_t>;  // batch, part
    rlimit files;
    if (!getrlimit(RLIMIT_NOFILE, &files)) {
        files.rlim_cur = std::min<rlim_t>(files.rlim_max, std::max<rlim_t>(files.rlim_cur, parts.size() + 16));
        setrlimit(RLIMIT_NOFILE, &files);
    }
    std::vector<Part> open;
    std::priority_queue<At, std::vector<At>, std::greater<At>> order;
    for (const std::string& p : parts) {
        open.push_back({open_file(p, "rb"), {}});
        if (open.back().more()) order.push({open.back().head[0], open.size() - 1});
    }
    FILE* out = open_file(out_file, "wb");
    size_t due = 0;
    std::string text;
    for (; !order.empty(); ++due) {
        const At at = order.top();
        order.pop();
        Part& part = open[at.second];
        if (at.first != due) fail("internal error: a batch of results is missing or duplicated");
        read_from(part.f, part.head[1], text, parts[at.second]);
        write_to(out, text, out_file);
        if (part.more()) order.push({part.head[0], at.second});
    }
    if (due != batches || std::fclose(out)) fail(out_file + " is incomplete");
    for (size_t k = 0; k < parts.size(); ++k) {
        std::fclose(open[k].f);
        unlink(parts[k].c_str());
    }
}

unsigned whole_number(const std::string& s, unsigned most) {
    char* end;
    const unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (*end || !v || v > most) fail(s + " is not a whole number from 1 to " + std::to_string(most));
    return unsigned(v);
}

// Reads the settings and stops at a name that no part of the aligner knows.
void set_up_aligner() {
    set_up();
    qa::set_up_from_options();
    qf::set_up_from_options();
    io::set_up();
    q::read_layout_options();
    q::PlaceKnobs::from_options();
    Finishing();
    options::know("preset");
    for (const std::string& n : options::strangers()) fail("unknown setting " + n);
}
}  // namespace

int main(int argc, char** argv) {
    std::set_new_handler([] {  // parts of the aligner would catch the exception and go on with less
        if (in_worker) _exit(NO_MEMORY);
        std::fputs("pairs: out of memory\n", stderr);
        _exit(2);
    });
    std::vector<std::string> a(argv + 1, argv + argc);
    while (a.size() >= 2 && (a[0] == "--options" || a[0] == "--set")) {
        const size_t e = a[1].find('=');
        if (a[0] == "--set" && e == std::string::npos) fail("--set needs name=value");
        if (a[0] == "--options" ? !options::load(a[1]) : !options::set(a[1].substr(0, e), a[1].substr(e + 1)))
            fail("cannot read the options file or preset " + a[1]);
        a.erase(a.begin(), a.begin() + 2);
    }
    const bool pack = a.size() == 4 && a[0] == "pack";
    if (!pack && (a.size() < 5 || a[0] != "align"))
        fail(
            "usage: pairs --options FILE [--set name=value ...] pack DB_DIR OUT.pack THREADS | align PAIRS OUT THREADS [--whole] [--limit SECONDS] SOURCE ...");
#ifdef __GLIBC__
    for (const int mark : {M_MMAP_THRESHOLD, M_TRIM_THRESHOLD}) mallopt(mark, 1 << 18);  // more than this is given back
#endif
    set_up_aligner();
    if (pack) {
        std::deque<flat::Chain> all;
        const unsigned threads = whole_number(a[3], MOST_WORKERS);
        read_folder(a[1], nullptr, threads, all);
        write_pack(all, threads, a[2]);
        return 0;
    }
    Run r;
    std::vector<std::string> sources;
    Wanted wanted;
    const unsigned threads = whole_number(a[3], MOST_WORKERS);
    for (size_t k = 4; k < a.size(); ++k) {
        if (a[k] == "--whole") r.whole = true;
        else if (a[k] == "--limit" && k + 1 < a.size()) r.limit = whole_number(a[++k], 100000);
        else if (!a[k].rfind("--", 0)) fail(a[k] + " is unknown or lacks its value");
        else sources.push_back(a[k]);
    }
    // On another thread, so that the heap in which the workers go on has no holes among shared data.
    const auto get_ready = [&] {
        read_list(a[1], wanted, r);
        prepare_chains(sources, wanted, threads, r);
        look_at_pairs(threads, r);
    };
    try {
        std::thread(get_ready).join();
    } catch (const std::system_error&) { get_ready(); }
    run_workers(a[2], threads, r);
    join_parts(a[2], (r.asked.size() + r.batch_size - 1) / r.batch_size);
    const size_t faults = r.shared->faults;
    std::fprintf(stderr, "pairs: %zu pairs of %zu chains; not computed: %zu\n", r.asked.size(), r.chains.size(),
                 faults);
    _exit(faults ? 1 : 0);  // spares the freeing of all chains
}

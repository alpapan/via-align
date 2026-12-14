// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "database.hpp"
#include "chains.hpp"
#include "mkdssp.hpp"
#include "search_run.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <dirent.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

#if __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the index of a database is read as little-endian numbers"
#endif

namespace {
using View = std::string_view;
using Part = Database::Part;
constexpr int PARTS = Database::PARTS;

const char VERSION[] = "via-align database 4\n";
const char* const PART_FILE[] = {"backbone", "atoms", "dssp", "packs", "front"};
const char REMAKE[] = "; make the database again with via-align createdb, or fetch it again";
const char TABLE_HEAD[] = "key\tname\tsource\tchain\tresidues\tkind\n";

// The index: the number of chains and the size of chains.tsv, one Record for each chain and one that tells where the files end, then the chains by name and a check number.
// In the place of key and residues the last Record holds the sum of the database's content.
struct Record {
    uint64_t line_at, at[PARTS];
    uint32_t key, residues;
    uint16_t name_at, name_size;
    uint8_t predicted, needs_dssp, unused[2];
};
static_assert(sizeof(Record) == 64, "the record has no padding");
constexpr size_t HEAD = 16;

Record read_record(const char* at) { Record r; std::memcpy(&r, at, sizeof r); return r; }

uint64_t zigzag(int64_t v) { return uint64_t(v) << 1 ^ uint64_t(v >> 63); }

template <class T> T load(const char* at) { T v; std::memcpy(&v, at, sizeof v); return v; }
template <class T> void store(char* at, T v) { std::memcpy(at, &v, sizeof v); }

// The stored backbone. Head: residues, wide residues (4 bytes each), flags. Then five bytes for each residue: the step from the C-alpha atom before in
// 3 x 13 bits, and a last bit that marks a wide residue. 14 bytes for each other residue: N and C as steps from the C-alpha atom, O from C, 12 bits each.
// A wide residue lacks an atom or has longer steps: one byte for the atoms present and 12 whole numbers. Then the B values (one, if all are alike),
// the letters, the residue numbers as steps (unless they count from 1 without a gap), the listed labels and a check number.
constexpr size_t PACK_HEAD = 9, CA_BYTES = 5, REST_BYTES = 14, WIDE_BYTES = 49;
enum { PLAIN_NUMBERS = 1, ONE_B = 2 };

bool fits(int64_t step, int bits) { return step >= -(int64_t(1) << (bits - 1)) && step < int64_t(1) << (bits - 1); }
uint64_t field(int64_t step, int bits, int place) { return (uint64_t(step) & ((uint64_t(1) << bits) - 1)) << (bits * place); }
uint32_t step_of(uint64_t word, int bits, int place) { return uint32_t(int64_t(word << (64 - bits * (place + 1))) >> (64 - bits)); }

std::string pack_backbone(const Backbone& chain, const Labels& labels) {
    const size_t n = chain.size();
    bool plain = true, one_b = true;
    for (size_t k = 0; k < n; ++k) { plain &= chain[k].number == k + 1; one_b &= chain[k].b == chain[0].b; }
    std::string out(PACK_HEAD + n * (CA_BYTES + REST_BYTES) + 8, '\0'), wide;
    char *ca = out.data() + PACK_HEAD, *rest = ca + n * CA_BYTES;
    const int32_t* before = nullptr;
    for (const Residue& r : chain) {
        int64_t step[12];
        bool narrow = before && r.present == 15;
        for (int d = 0; d < 3 && narrow; ++d) {
            step[d] = int64_t(r.at[Residue::CA][d]) - before[d];
            step[3 + d] = int64_t(r.at[Residue::N][d]) - r.at[Residue::CA][d];
            step[6 + d] = int64_t(r.at[Residue::C][d]) - r.at[Residue::CA][d];
            step[9 + d] = int64_t(r.at[Residue::O][d]) - r.at[Residue::C][d];
            narrow = fits(step[d], 13) && fits(step[3 + d], 12) && fits(step[6 + d], 12) && fits(step[9 + d], 12);
        }
        before = r.at[Residue::CA];
        uint64_t word = uint64_t(1) << 39;
        if (narrow) {
            word = field(step[0], 13, 0) | field(step[1], 13, 1) | field(step[2], 13, 2);
            store(rest, field(step[3], 12, 0) | field(step[4], 12, 1) | field(step[5], 12, 2) | field(step[6], 12, 3) | field(step[7], 12, 4));
            store(rest + 8, field(step[8], 12, 0) | field(step[9], 12, 1) | field(step[10], 12, 2) | field(step[11], 12, 3));
            rest += REST_BYTES;
        } else {
            wide += char(r.present);
            wide.append(reinterpret_cast<const char*>(r.at), sizeof r.at);
        }
        std::memcpy(ca, &word, CA_BYTES);
        ca += CA_BYTES;
    }
    out.resize(size_t(rest - out.data()));
    store(out.data(), uint32_t(n));
    store(out.data() + 4, uint32_t(wide.size() / WIDE_BYTES));
    out[8] = char(plain * PLAIN_NUMBERS + one_b * ONE_B);
    out += wide;
    size_t at = out.size();
    out.resize(at + (one_b ? 2 : 2 * n) + n);
    for (size_t k = 0; k < (one_b ? std::min<size_t>(n, 1) : n); ++k) store(&out[at + 2 * k], chain[k].b);
    at = out.size() - n;
    for (size_t k = 0; k < n; ++k) out[at + k] = chain[k].letter;
    uint32_t number = 0;
    if (!plain) for (const Residue& r : chain) { put_number(out, r.number - number); number = r.number; }
    put_number(out, labels.listed.size());
    for (const Labels::Listed& l : labels.listed) { put_number(out, l.residue); put_number(out, l.text.size()); out += l.text; }
    add_check(out);
    return out;
}

// The parts of a stored backbone, checked against its size and the index.
struct Packed {
    size_t n, wide_left, narrow_left;
    bool plain, one_b;
    const char *ca, *rest, *wide, *b, *letters;
    View tail;   // numbers and labels
    Packed(View in, size_t residues) {
        in = checked(in);
        if (in.size() < PACK_HEAD) damaged();
        n = load<uint32_t>(in.data());
        wide_left = load<uint32_t>(in.data() + 4);
        plain = in[8] & PLAIN_NUMBERS; one_b = in[8] & ONE_B;
        if (!n || n != residues || wide_left > n) damaged();
        narrow_left = n - wide_left;
        const size_t fixed = PACK_HEAD + n * CA_BYTES + narrow_left * REST_BYTES + wide_left * WIDE_BYTES + (one_b ? 2 : 2 * n) + n;
        if (fixed >= in.size()) damaged();   // so the eight-byte reads of steps stay inside
        ca = in.data() + PACK_HEAD; rest = ca + n * CA_BYTES; wide = rest + narrow_left * REST_BYTES; b = wide + wide_left * WIDE_BYTES;
        letters = in.data() + fixed - n;
        tail = in.substr(fixed);
    }
    [[noreturn]] static void damaged() { throw Error("a stored record is damaged"); }
    // The number of the residue after the one with this number. Numbers rise.
    uint32_t after(uint32_t number) {
        const uint64_t step = get_number(tail);
        if (!step || (step | (step + number)) >> 31) damaged();
        return number + uint32_t(step);
    }
    // Moves "at" to the next C-alpha atom. Returns the record of a wide residue, or null.
    const char* next(uint32_t (&at)[3]) {
        const uint64_t word = load<uint64_t>(ca);
        ca += CA_BYTES;
        if (word >> 39 & 1) {
            if (!wide_left--) damaged();
            std::memcpy(at, wide + 1 + 12 * Residue::CA, 12);
            return (wide += WIDE_BYTES) - WIDE_BYTES;
        }
        if (!narrow_left--) damaged();
        for (int d = 0; d < 3; ++d) at[d] += step_of(word, 13, d);
        return nullptr;
    }
};

void unpack_backbone(View packed, size_t residues, Backbone& chain) {
    Packed in(packed, residues);
    chain.resize(in.n);
    uint32_t ca[3] = {}, number = 0;
    for (size_t k = 0; k < in.n; ++k) {
        Residue& r = chain[k];
        r.number = number = in.plain ? number + 1 : in.after(number);
        r.letter = in.letters[k];
        r.b = load<uint16_t>(in.b + (in.one_b ? 0 : 2 * k));
        if (const char* wide = in.next(ca)) {
            r.present = uint8_t(*wide);
            std::memcpy(r.at, wide + 1, sizeof r.at);
            continue;
        }
        const uint64_t first = load<uint64_t>(in.rest), second = load<uint64_t>(in.rest + 8);
        in.rest += REST_BYTES;
        const uint32_t c[3] = {ca[0] + step_of(first, 12, 3), ca[1] + step_of(first, 12, 4), ca[2] + step_of(second, 12, 0)};
        r.present = 15;
        for (int d = 0; d < 3; ++d) {
            r.at[Residue::N][d] = int32_t(ca[d] + step_of(first, 12, d));
            r.at[Residue::CA][d] = int32_t(ca[d]);
            r.at[Residue::C][d] = int32_t(c[d]);
            r.at[Residue::O][d] = int32_t(c[d] + step_of(second, 12, 1 + d));
        }
    }
}

Trace unpack_trace(View packed, size_t residues) {
    Packed in(packed, residues);
    Trace t;
    t.ca.resize(in.n);
    uint32_t ca[3] = {}, number = 0;
    for (auto& point : t.ca) { in.next(ca); point = {int32_t(ca[0]), int32_t(ca[1]), int32_t(ca[2]), 0}; }
    t.letters.assign(in.letters, in.n);
    if (has_control(t.letters)) Packed::damaged();
    if (!in.plain) for (size_t k = 0; k < in.n; ++k) t.numbers.push_back(number = in.after(number));
    for (uint64_t count = get_number(in.tail); count; --count) {
        const uint64_t residue = get_number(in.tail), size = get_number(in.tail);
        if (residue >= in.n || size > in.tail.size() || has_control(in.tail.substr(0, size)) || (!t.labels.listed.empty() && residue <= t.labels.listed.back().residue)) Packed::damaged();
        t.labels.listed.push_back({uint32_t(residue), std::string(in.tail.substr(0, size))});
        in.tail.remove_prefix(size);
    }
    return t;
}

// A chain in its stored form.
struct Stored {
    std::string name, rest;   // rest: the cells of chains.tsv after the name
    uint64_t lot = 0;         // a hash of the sequence and the C-alpha atoms
    uint32_t key = 0, residues = 0, file = 0, check = 0;   // check: the check number of the backbone
    bool predicted = false, needs_dssp = false;
    enum { PACKED, PLAIN, AT_SOURCE } texts = PACKED;   // how the parts ATOMS and DSSP are kept
    std::string part[PARTS];
    uint32_t size[PARTS] = {};   // of the parts, which may have left the memory
};

// Collects chains and puts them in order: by "lot", then by name, or as they came. Beyond MOST_HELD bytes their parts wait on the disk, in heaps by lot.
class Writer {
public:
    // parent: where the draft of the database is made.
    Writer(std::string parent, bool keep_order) : parent_(std::move(parent)), keep_order_(keep_order) {}
    size_t size() const { return chains_.size(); }
    bool on_disk() const { return bool(draft_); }
    void add(Stored&& chain) {
        if (const std::string& b = chain.part[Database::BACKBONE]; b.size() >= 4) chain.check = load<uint32_t>(&b[b.size() - 4]);
        for (int p = 0; p < PARTS; ++p) held_ += chain.size[p] = uint32_t(chain.part[p].size());
        chains_.push_back(std::move(chain));
        if (held_ > MOST_HELD) put_aside();
    }
    // The keys stay in the order in which they were given.
    void put_in_order() {
        if (keep_order_) return;
        std::vector<uint32_t> keys;
        for (const Stored& c : chains_) keys.push_back(c.key);
        order_.resize(chains_.size());
        std::iota(order_.begin(), order_.end(), 0u);
        std::sort(order_.begin(), order_.end(), [&](uint32_t a, uint32_t b) { return std::tie(chains_[a].lot, chains_[a].name) < std::tie(chains_[b].lot, chains_[b].name); });
        for (size_t k = 0; k < keys.size(); ++k) chains_[order_[k]].key = keys[k];
    }
    Stored& chain(size_t k) { return chains_[order_.empty() ? k : order_[k]]; }
    // chains.tsv and the index.
    void list(std::string& table, std::string& index) {
        const size_t n = size();
        table = TABLE_HEAD;
        index.assign(HEAD + (n + 1) * sizeof(Record) + 4 * n, '\0');
        Record r{};
        for (size_t k = 0; k < n; ++k) {
            const Stored& c = chain(k);
            const std::string key = key_text(c.key);
            r.line_at = table.size(); r.key = c.key; r.residues = c.residues; r.predicted = c.predicted; r.needs_dssp = c.needs_dssp;
            r.name_at = uint16_t(key.size() + 1); r.name_size = uint16_t(c.name.size());
            table.append(key).append(1, '\t').append(c.name).append(1, '\t').append(c.rest).append(1, '\n');
            store(&index[HEAD + k * sizeof r], r);
            for (int p = 0; p < PARTS; ++p) r.at[p] += c.size[p];
        }
        Record end{};
        end.line_at = table.size();
        std::copy(r.at, r.at + PARTS, end.at);
        store(&index[HEAD + n * sizeof r], end);
        store(&index[0], uint64_t(n));
        store(&index[8], uint64_t(table.size()));
        std::vector<uint32_t> by_name(n);
        std::iota(by_name.begin(), by_name.end(), 0u);
        std::sort(by_name.begin(), by_name.end(), [&](uint32_t a, uint32_t b) { return chain(a).name < chain(b).name; });
        std::memcpy(&index[HEAD + (n + 1) * sizeof r], by_name.data(), 4 * n);
    }
    // Writes all files into the draft folder. made_with: the second line of VERSION. extra: further small files, by name.
    std::unique_ptr<TempFolder> finish(const std::string& made_with, const std::map<std::string, std::string>& extra = {}) {
        const std::string& folder = draft();
        Beside listing([&] {
            std::string table, index, checks(4 * size(), '\0');
            list(table, index);
            for (size_t k = 0; k < size(); ++k) store(&checks[4 * k], chain(k).check);
            store(&index[HEAD + size() * sizeof(Record) + offsetof(Record, key)], hash_text(table, hash_text(checks, 0)));
            for (const auto& [name, text] : extra) write_file(folder + "/" + name, text);
            write_file(folder + "/chains.tsv", table);
            add_check(index), write_file(folder + "/index", index);
            write_file(folder + "/VERSION", VERSION + made_with);
        });
        if (heaped_) put_aside(); else write_parts(written_, size());
        for (size_t h = 0, k = 0; heaped_ && h < HEAPS; ++h) {
            if (!is_file(heap_name(h))) continue;
            const Mapped heap(heap_name(h));
            std::unordered_map<uint32_t, const char*> place;
            for (View rest = heap.text(); !rest.empty();) {
                const uint32_t c = load<uint32_t>(rest.data());
                place[c] = rest.data() + 4;
                rest.remove_prefix(4 + std::accumulate(chains_[c].size, chains_[c].size + PARTS, size_t(0)));
            }
            std::vector<View> pieces[PARTS];
            for (const size_t end = k + place.size(); k < end; ++k) {
                const char* at = place.at(order_[k]);
                for (int p = 0; p < PARTS; ++p) { pieces[p].push_back({at, chain(k).size[p]}); at += chain(k).size[p]; }
            }
            for (int p = 0; p < PARTS; ++p) append_to(part_name(p), pieces[p]);
            ::unlink(heap_name(h).c_str());
        }
        for (int p = 0; p < Database::PACK; ++p) if (!is_file(part_name(p))) write_file(part_name(p), "");
        listing.wait();
        return std::move(draft_);
    }
private:
    static constexpr size_t MOST_HELD = size_t(1) << 30, HEAPS = 256;
    const std::string& draft() {
        if (!draft_) draft_ = std::make_unique<TempFolder>(parent_);
        return draft_->path();
    }
    std::string heap_name(size_t h) { return draft() + "/heap" + std::to_string(h); }
    std::string part_name(int p) { return draft() + "/" + PART_FILE[p]; }
    static void let_go(Stored& c, int p) { std::string().swap(c.part[p]); }
    // Appends the parts of the chains [from, to) to the database's files, a file a thread.
    void write_parts(size_t from, size_t to) {
        draft();
        for_each_parallel(PARTS, PARTS, [&](size_t item, unsigned) {
            const int p = PARTS - 1 - int(item);   // the longest files first
            std::vector<View> pieces;
            for (size_t k = from; k < to; ++k) pieces.push_back(chain(k).part[p]);
            append_to(part_name(p), pieces);
            for (size_t k = from; k < to; ++k) let_go(chain(k), p);
        });
    }
    void put_aside() {
        if (keep_order_) {
            write_parts(written_, size());
        } else {
            std::vector<uint32_t> numbers(size() - written_);
            std::iota(numbers.begin(), numbers.end(), uint32_t(written_));
            std::vector<View> pieces[HEAPS];
            for (const uint32_t& c : numbers) {
                std::vector<View>& heap = pieces[chains_[c].lot / (UINT64_MAX / HEAPS + 1)];
                heap.push_back({reinterpret_cast<const char*>(&c), 4});
                heap.insert(heap.end(), chains_[c].part, chains_[c].part + PARTS);
            }
            for (size_t h = 0; h < HEAPS; ++h) append_to(heap_name(h), pieces[h]);
            for (uint32_t c : numbers) for (int p = 0; p < PARTS; ++p) let_go(chains_[c], p);
            heaped_ = true;
        }
        written_ = size();
        held_ = 0;
    }
    std::string parent_;
    bool keep_order_, heaped_ = false;
    std::deque<Stored> chains_;
    std::vector<uint32_t> order_;
    size_t held_ = 0, written_ = 0;   // written_: chains whose parts have left the memory
    std::unique_ptr<TempFolder> draft_;
};

// The folder in which the draft of a new database is made.
std::string place_for(const std::string& db) {
    if (is_folder(db) && !list_folder(db).empty()) throw Error("the folder " + db + " isn't empty; give a new or empty folder for the database");
    if (is_file(db) || is_structure_name(db)) throw Error(db + " can't be the database; give a new or empty folder as the last argument");
    const std::string parent = std::filesystem::absolute(db + "/").lexically_normal().parent_path().parent_path().string();
    make_folder(parent);
    if (::access(parent.c_str(), W_OK) != 0) throw Error("no folder can be made in " + parent + ": " + std::strerror(errno));
    return parent;
}

bool ends_nocase(View text, View end) { return text.size() >= end.size() && strncasecmp(text.data() + text.size() - end.size(), end.data(), end.size()) == 0; }

// The file's name without its endings, or empty if it isn't named like a structure file.
View stem_of(View path) {
    View name = path.substr(path.rfind('/') + 1);
    if (ends_nocase(name, ".gz")) name.remove_suffix(3);
    if (ends_nocase(name, ".dssp.mmcif")) return {};
    for (View end : {".cif", ".mmcif", ".pdb", ".ent"}) {
        if (!ends_nocase(name, end)) continue;
        name.remove_suffix(end.size());
        if (end == ".ent" && name.size() == 7 && starts_with(name, "pdb")) name.remove_prefix(3);
        return name;
    }
    return {};
}

std::string safe(std::string name) {
    for (char& c : name) if (!std::isalnum((unsigned char)c) && c != '-' && c != '.' && c != '_') c = '_';
    return name;
}

bool is_pdb_code(const std::string& stem) {
    const bool plain = std::all_of(stem.begin(), stem.end(), [](char c) { return std::isalnum((unsigned char)c) || c == '_'; });
    return plain && ((stem.size() == 4 && std::isdigit((unsigned char)stem[0])) || (stem.size() == 12 && starts_with(lower(stem), "pdb_")));
}

using Folder = std::shared_ptr<const std::filesystem::path>;
struct Input {
    std::string path, chain;   // chain: the one to take, or empty for all
    Folder folder;             // whose names may tell the file from others: below the folder given, unless several inputs are given
    bool regular = false;      // known to be a regular file
};

Folder folder_of(const std::string& path) { return std::make_shared<const std::filesystem::path>(std::filesystem::absolute(path).lexically_normal().parent_path()); }

// Adds the structure files in and below a folder. below: the names of the folders between the input and this one.
void walk(const std::string& input, const std::string& folder, const std::filesystem::path& below, bool whole_paths, bool tell, std::vector<Input>& files) {
    const auto unreadable = [&] { return Error("the folder " + input + " can't be read: " + std::strerror(errno)); };
    std::unique_ptr<DIR, int (*)(DIR*)> d(::opendir(folder.c_str()), ::closedir);
    if (!d) throw unreadable();
    const std::string start = ends_with(folder, "/") ? folder : folder + "/";
    const Folder here = whole_paths ? folder_of(start + "x") : std::make_shared<const std::filesystem::path>(below);
    std::vector<std::string> further;
    for (dirent* e; errno = 0, (e = ::readdir(d.get()));) {
        const View name = e->d_name;
        if (name == "." || name == "..") continue;
        std::string path = start + e->d_name;
        if (e->d_type == DT_REG || (e->d_type != DT_DIR && !is_folder(path))) {
            if (is_structure_name(name)) files.push_back({std::move(path), "", here, e->d_type == DT_REG});
            continue;
        }
        const char* kind = TempFolder::is_named_like_one(path) ? "named like a temporary folder of via-align" : is_link(path) ? "a link to a folder" : Database::is_one(path) ? "a database" : nullptr;
        if (!kind) further.emplace_back(name);
        else if (tell) say("note: " + path + " not read: it is " + kind);
    }
    if (errno) throw unreadable();
    d.reset();
    for (const std::string& name : further) walk(input, start + name, below / name, whole_paths, tell, files);
}

// Throws if the folder holds an incomplete database.
void refuse_partial_database(const std::string& folder) {
    if (!is_file(folder + "/backbone") && !is_file(folder + "/chains.tsv") && !is_file(folder + "/index")) return;
    for (const char* name : {"VERSION", "chains.tsv", "index"})
        if (!is_file(folder + "/" + name)) throw Error(folder + " looks like a database, but its file " + name + " is missing" + REMAKE);
}

std::vector<Input> input_files(const std::vector<std::string>& inputs, bool tell = true) {
    std::vector<Input> files;
    for (const std::string& in : inputs) {
        if (!is_folder(in)) {
            const size_t colon = in.rfind(':');
            const bool one_chain = colon != std::string::npos && !is_file(in) && is_file(in.substr(0, colon));
            files.push_back({one_chain ? in.substr(0, colon) : in, one_chain ? in.substr(colon + 1) : "", folder_of(in)});
            continue;
        }
        if (Database::is_one(in)) throw Error(in + " is a database, not a folder of structure files");
        const size_t before = files.size();
        walk(in, in, {}, inputs.size() > 1, tell, files);
        if (files.size() == before) refuse_partial_database(in);
        if (files.size() == before) throw Error("the folder " + in + " holds no .cif, .mmcif, .pdb or .ent file (plain or .gz)");
        std::sort(files.begin() + long(before), files.end(), [](const Input& a, const Input& b) { return a.path < b.path; });
    }
    return files;
}

// The start of the chain names of each file. Files of one name in different folders (a/model.pdb, b/model.pdb) get as many folder names in front as tell them apart.
std::vector<std::string> stems_of(const std::vector<Input>& files) {
    std::vector<std::string> stems;
    for (const Input& f : files) stems.push_back(safe(std::string(is_structure_name(f.path) ? stem_of(f.path) : base_name(f.path))));
    if (std::unordered_set<View>(stems.begin(), stems.end()).size() == stems.size()) return stems;
    std::vector<std::filesystem::path> rest;   // the part of the folder's path not yet used
    for (const Input& f : files) rest.push_back(*f.folder);
    for (bool again = true; again;) {
        again = false;
        std::map<std::string, std::set<std::filesystem::path>> folders_with;
        for (size_t k = 0; k < files.size(); ++k) folders_with[stems[k]].insert(*files[k].folder);
        for (size_t k = 0; k < files.size(); ++k) {
            if (folders_with.at(stems[k]).size() < 2 || !rest[k].has_filename()) continue;
            stems[k] = safe(rest[k].filename()) + "_" + stems[k];
            rest[k] = rest[k].parent_path();
            again = true;
        }
    }
    return stems;
}

// A hash of the sequence and the C-alpha atoms.
uint64_t lot_of(const Backbone& chain, uint64_t seed) {
    std::string content;
    content.reserve(16 * chain.size());
    for (const Residue& r : chain) { content += r.letter; for (int32_t x : r.at[Residue::CA]) put_number(content, zigzag(x)); }
    return hash_text(content, seed);
}

// Tabs and line ends in a path would break chains.tsv.
std::string printable(std::string text) {
    for (char& c : text) if ((unsigned char)c < ' ') c = '?';
    return text;
}
}  // namespace

bool is_structure_name(View path) { return !stem_of(path).empty(); }

std::string key_text(uint32_t key) {
    std::string text(key >> 28 ? 8 : key >> 24 ? 7 : 6, '0');
    for (size_t k = text.size(); key; key >>= 4) text[--k] = "0123456789abcdef"[key & 15];
    return text;
}

std::vector<std::string> read_names(const std::string& list) {
    std::vector<std::string> names;
    for_each_line(list, [&](View line) { if (!trim(line).empty()) names.emplace_back(trim(line)); });
    if (names.empty()) throw Error(list + " is empty");
    return names;
}

// What a database that read_structures made holds beside its list of chains.
struct Database::Made {
    std::vector<Input> files;
    Kind kind;
    int min_length;
    std::vector<Stored> chains;          // their parts too, unless these lie in "folder"
    std::string table, index;
    std::unique_ptr<TempFolder> folder;
};

bool Database::is_one(const std::string& path) { return is_file(path + "/VERSION") && is_file(path + "/chains.tsv") && is_file(path + "/index"); }

Database::Database(const std::string& folder) {
    if (!is_one(folder)) refuse_partial_database(folder);
    if (!is_one(folder)) throw Error(folder + " is not a database; make one with via-align createdb");
    open(folder_ = absolute(folder));
}

Database::Database(std::unique_ptr<Made> made) : count_(made->chains.size()), index_(made->index), table_(made->table), made_(std::move(made)) {
    missing_[PACK] = missing_[FRONT] = true;
    if (made_->folder) open(made_->folder->path());
}

Database::~Database() = default;

void Database::open(const std::string& folder) {
    const std::string version = read_file(folder + "/VERSION");
    if (!starts_with(version, VERSION)) throw Error(folder + " was made by another version of via-align" + REMAKE);
    made_with_ = trim(View(version).substr(sizeof VERSION - 1, 40));
    try { index_ = checked((index_file_ = Mapped(folder + "/index")).text()); }
    catch (const Error&) { throw Error(folder + "/index is damaged" + REMAKE); }
    table_ = (table_file_ = Mapped(folder + "/chains.tsv")).text();
    const uint64_t count = index_.size() >= HEAD ? load<uint64_t>(index_.data()) : 0;
    if (!count || count > UINT32_MAX || index_.size() != HEAD + count * (sizeof(Record) + 4) + sizeof(Record) || load<uint64_t>(index_.data() + 8) != table_.size())
        throw Error(folder + " is damaged: its index doesn't fit chains.tsv" + REMAKE);
    count_ = count;
    for (int p = 0; p < PARTS; ++p) {
        if ((missing_[p] = !is_file(folder + "/" + PART_FILE[p]))) continue;
        data_[p] = Mapped(folder + "/" + PART_FILE[p]);
        if (data_[p].text().size() < offset(count_, Part(p))) throw Error(file(Part(p)) + " is cut short" + REMAKE);
    }
}

const char* Database::record(size_t k) const { return index_.data() + HEAD + k * sizeof(Record); }

size_t Database::by_name(size_t rank) const {
    const uint32_t k = load<uint32_t>(record(count_ + 1) + 4 * rank);
    if (k >= count_) throw Error(folder_ + " is damaged: its index names a chain that it doesn't hold" + REMAKE);
    return k;
}

uint32_t Database::key(size_t k) const { return load<uint32_t>(record(k) + offsetof(Record, key)); }
uint32_t Database::residues(size_t k) const { return load<uint32_t>(record(k) + offsetof(Record, residues)); }
bool Database::predicted(size_t k) const { return record(k)[offsetof(Record, predicted)]; }
bool Database::needs_dssp(size_t k) const { return record(k)[offsetof(Record, needs_dssp)]; }

View Database::line(size_t k) const {
    const Record r = read_record(record(k));
    const uint64_t end = load<uint64_t>(record(k + 1));   // one beyond the line end
    if (end > table_.size() || r.line_at >= end || size_t(r.name_at) + r.name_size + 1 >= end - r.line_at)
        throw Error(folder_ + " is damaged: its index doesn't fit chains.tsv" + REMAKE);
    return table_.substr(r.line_at, end - r.line_at - 1);
}

View Database::name(size_t k) const {
    const Record r = read_record(record(k));
    const View name = line(k).substr(r.name_at, r.name_size);
    if (has_control(name)) throw Error(folder_ + " is damaged: a name in chains.tsv holds a control character" + REMAKE);
    return name;
}

size_t Database::find_name(View wanted) const {
    size_t low = 0, high = count_;
    while (low < high) { const size_t mid = (low + high) / 2; if (name(by_name(mid)) < wanted) low = mid + 1; else high = mid; }
    return low < count_ && name(by_name(low)) == wanted ? by_name(low) : NONE;
}

size_t Database::find_key(uint32_t wanted) const {
    if (const size_t guess = uint32_t(wanted - key(0)); guess < count_ && key(guess) == wanted) return guess;
    size_t low = 0, high = count_;
    while (low < high) { const size_t mid = (low + high) / 2; if (key(mid) < wanted) low = mid + 1; else high = mid; }
    return low < count_ && key(low) == wanted ? low : NONE;
}

View Database::stored(size_t k, Part part) const {
    if (made_ && !made_->folder) return made_->chains[k].part[part];
    if (missing_[part] && part >= PACK) return {};
    const size_t place = offsetof(Record, at) + 8 * size_t(part);
    const uint64_t from = load<uint64_t>(record(k) + place), to = load<uint64_t>(record(k + 1) + place);
    const View all = data_[part].text();
    if (missing_[part] || from > to || to > all.size())
        throw Error(folder_ + "/" + PART_FILE[part] + " is missing or cut short: it doesn't hold the chain " + std::string(name(k)) + REMAKE);
    return all.substr(from, to - from);
}

std::string Database::file(Part part) const { return folder_ + "/" + PART_FILE[part]; }
uint64_t Database::offset(size_t k, Part part) const { return load<uint64_t>(record(k) + offsetof(Record, at) + 8 * size_t(part)); }

void Database::prefetch(size_t from, size_t to, Part part) const {
    if (!missing_[part] && from < to && !data_[part].text().empty()) data_[part].prefetch(offset(from, part), offset(to, part));
}

template <class Unpack> auto Database::unpacked(size_t k, Part part, Unpack unpack) const {
    const View record = stored(k, part);
    try { return unpack(record); }
    catch (const Error&) { throw Error(file(part) + " is damaged at the chain " + std::string(name(k)) + REMAKE); }
}

void Database::backbone(size_t k, Backbone& chain) const {
    unpacked(k, BACKBONE, [&](View record) { unpack_backbone(record, residues(k), chain); });
}

Trace Database::trace(size_t k) const {
    return unpacked(k, BACKBONE, [&](View record) { return unpack_trace(record, residues(k)); });
}

Database::Texts Database::texts(size_t k) const {
    if (!made_ || made_->chains[k].texts != Stored::AT_SOURCE) return {atoms(k), dssp(k)};
    const Input& file = made_->files[made_->chains[k].file];
    const View id = split_at(line(k), '\t')[3];
    try {
        for (CutChain& c : cut_chains(read_structure(file.path), made_->kind, made_->min_length, true, id).chains)
            if (pack_backbone(c.backbone, c.labels) == stored(k, BACKBONE)) return {std::move(c.cif), std::move(c.for_dssp)};
    } catch (const Error&) {}
    stop_if_interrupted();
    throw Error(file.path + " was changed or removed while via-align ran; run the command again");
}

bool Database::texts_at_hand(size_t k) const { return made_ && !made_->folder && made_->chains[k].texts == Stored::PLAIN; }

std::string Database::atoms(size_t k) const {
    if (made_ && made_->chains[k].texts == Stored::AT_SOURCE) return texts(k).atoms;
    return made_ && made_->chains[k].texts == Stored::PLAIN ? std::string(stored(k, ATOMS)) : unpacked(k, ATOMS, unpack_table);
}

std::string Database::dssp(size_t k) const {
    if (made_ && made_->chains[k].texts == Stored::AT_SOURCE) return texts(k).dssp;
    const View text = stored(k, DSSP);
    return text.empty() || (made_ && made_->chains[k].texts == Stored::PLAIN) ? std::string(text) : unpacked(k, DSSP, unpack_table);
}

uint64_t Database::fingerprint() const { return hash_text(table_, hash_text(index_, 0)); }
uint64_t Database::content() const { return load<uint64_t>(record(count_) + offsetof(Record, key)); }

std::string input_stamp(const std::vector<std::string>& inputs, const Settings& s) {
    uint64_t sum = hash_text(std::to_string(int(s.kind)) + " " + std::to_string(s.min_length), 0);
    for (const Input& f : input_files(inputs, false)) {
        struct stat x {};
        std::error_code ignored;
        ::stat(f.path.c_str(), &x);
        sum = hash_text(std::filesystem::absolute(f.path, ignored).string() + ":" + f.chain + " " + std::to_string(x.st_size) + " " + std::to_string(x.st_ino) + " " + std::to_string(x.st_ctime) + " " +
                        std::to_string(int64_t(std::filesystem::last_write_time(f.path, ignored).time_since_epoch().count())), sum);
    }
    return std::to_string(sum);
}

namespace {
// How the two texts of a chain are kept: packed, or for a database in memory as they are or not at all.
enum class Keep { packed, plain, nothing };

const char NO_PROTEIN[] = ": no protein chain found", MORE_MODELS[] = " holds several models; the first was read", RENAMED[] = " is listed as ",
           NO_SIDE_CHAINS[] = " has no side chains; its domains may be cut elsewhere, so Z under about 8 is less sure";

// Files that are kept in the cache or the work folder are not read again, so their notes don't come again.
std::string to_see_all(const Settings& s) { return !s.work.empty() ? "--verbose with a new --work folder" : s.cache ? "--verbose --no-cache" : "--verbose"; }

// Notes of one kind. With --verbose each is told as it comes. Else a single one is told at the end, and several are counted.
class Notes {
public:
    explicit Notes(const Settings& s) : s_(s) {}
    void add(const std::string& note) {
        if (s_.verbose) say(note);
        else if (!count_++) first_ = note;
    }
    // Such as tell("chain", "were left out").
    void tell(const char* things, const std::string& what) const {
        if (count_ == 1) say(first_);
        else if (count_) say("note: " + count_of(count_, things) + " " + what + "; " + to_see_all(s_) + " names them");
    }
private:
    const Settings& s_;
    size_t count_ = 0;
    std::string first_;
};

// Cuts the files into chains and hands these to the writer. Returns the number of files or chains that could not be used; "unusable" gets the error messages.
size_t read_files(const std::vector<Input>& files, const std::vector<std::string>& given, const Settings& s, const Dssp* dssp, Keep keep, Writer& writer,
                  std::string& unusable) {
    constexpr size_t MOST_READ_AGAIN = 8;   // chains of a file that is read again for each chain to be aligned
    constexpr size_t MOST_TOLD = 5;         // notes of other kinds that are shown
    constexpr size_t LAST_FILES = 4096;     // files at the end of the work that are taken by falling size
    constexpr size_t MOST_AHEAD = 1024;     // files that are asked for before they are read
    constexpr size_t ASKED_AT_ONCE = 16;
    std::set<std::string> wanted;
    if (!s.chain_list.empty()) for (std::string& name : read_names(s.chain_list)) wanted.insert(std::move(name));

    const std::vector<std::string> stems = stems_of(files);
    // Files are written in the order of their names, so that it doesn't matter how they were listed.
    std::vector<size_t> order(files.size());
    std::iota(order.begin(), order.end(), size_t(0));
    if (!s.keep_order)
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return std::tie(stems[a], files[a].path, files[a].chain) < std::tie(stems[b], files[b].path, files[b].chain); });

    // A chain that waits for mkdssp. told: the number of messages about its file that come before its own.
    struct Open { CutChain cut; size_t told; std::string assigned = {}, fault = {}; int listed = 0; };
    struct Done {
        std::vector<Stored> chains;
        std::vector<std::string> messages;
        std::string ends_early;
        bool bad = false, trailing = false, may_be_model = false;
        std::vector<Open> open;   // goes with "chains"
        Dssp::Call call;          // on the first of these
    };
    std::mutex lock;
    std::condition_variable moved;
    std::map<size_t, Done> waiting;   // files that are done before their turn to be written
    size_t turn = 0, failed = 0, other_notes = 0, models = 0;
    std::string first_model;
    Notes left_out(s), no_protein(s), cut_short(s), extra_bytes(s), more_models(s), renamed(s), no_side_chains(s);
    bool stopped = false, broken_off = false;
    std::unordered_map<std::string, size_t> taken;   // chain name -> file

    const auto cut_file = [&](size_t k) {
        const Input& file = files[k];
        Done done;
        const auto fault = [&](const std::string& what) { done.messages.push_back("ERROR: " + file.path + ": " + what); done.bad = true; };
        CutFile cut;
        bool texts = keep != Keep::nothing;
        try {
            if (!file.regular && !is_file(file.path)) throw Error("not found, or not a regular file");
            if (stems[k].size() > 200) throw Error("the name is too long");
            const View text = read_structure(file.path, &done.trailing);
            cut = cut_chains(text, s.kind, s.min_length, texts);
            if (!texts && cut.chains.size() > MOST_READ_AGAIN) cut = cut_chains(text, s.kind, s.min_length, texts = true);
            done.ends_early = cut.ends_early;
            done.may_be_model = cut.may_be_model;
        } catch (const Error& e) {
            stop_if_interrupted();
            fault(e.what());
            return done;
        }
        if (wanted.empty() && file.chain.empty()) {
            for (const std::string& note : cut.notes) done.messages.push_back("note: " + file.path + ": " + note);
            if (cut.chains.empty() && cut.notes.empty() && cut.errors.empty()) done.messages.push_back("note: " + file.path + NO_PROTEIN);
            if (cut.chains.empty() && cut.lacks_backbone) fault("no chain with a full backbone (N, CA, C, O)");
        }
        if (file.chain.empty()) {
            for (const std::string& error : cut.errors) fault(error);
        } else if (std::none_of(cut.chains.begin(), cut.chains.end(), [&](const CutChain& c) { return c.id == file.chain; })) {
            std::string why;
            for (const CutChain& c : cut.chains) why += (why.empty() ? "; usable chains: " : ", ") + c.id;
            for (const auto* said : {&cut.notes, &cut.errors}) for (const std::string& text : *said) if (starts_with(text, "chain " + file.chain + " ")) why = "; " + text;
            fault("no usable chain " + file.chain + why);
        }
        const std::string plain_stem(is_structure_name(file.path) ? stem_of(file.path) : base_name(file.path));
        for (CutChain& c : cut.chains) {
            Stored chain;
            const std::string tail = cut.protein_chains > 1 || is_pdb_code(stems[k]) ? "_" + c.id : "";
            chain.name = safe(stems[k] + tail);
            if ((!wanted.empty() && !wanted.count(chain.name)) || (!file.chain.empty() && c.id != file.chain)) continue;
            if (c.backbone.size() != c.with_ca) { fault("chain " + c.id + " left out: its atom records can't be read back"); continue; }
            if (chain.name != plain_stem + tail) done.messages.push_back("note: " + file.path + (tail.empty() ? "" : ":" + c.id) + RENAMED + chain.name);
            if (c.no_side_chains) done.messages.push_back("note: " + chain.name + NO_SIDE_CHAINS);
            chain.texts = !texts ? Stored::AT_SOURCE : keep == Keep::plain && cut.chains.size() <= MOST_READ_AGAIN ? Stored::PLAIN : Stored::PACKED;
            if (dssp && done.open.empty()) done.call = dssp->start(std::move(c.for_dssp));
            if (!dssp && texts) chain.part[Database::DSSP] = chain.texts == Stored::PLAIN ? std::move(c.for_dssp) : pack_table(c.for_dssp);
            if (texts) chain.part[Database::ATOMS] = chain.texts == Stored::PLAIN ? std::move(c.cif) : pack_table(c.cif);
            chain.part[Database::BACKBONE] = pack_backbone(c.backbone, c.labels);
            if (keep == Keep::packed) chain.part[Database::FRONT] = front_record(c.backbone, c.predicted);
            chain.residues = uint32_t(c.backbone.size());
            chain.lot = lot_of(c.backbone, s.seed);
            chain.file = uint32_t(k);
            chain.predicted = c.predicted;
            chain.needs_dssp = !dssp;
            chain.rest = printable(file.path) + "\t" + printable(c.id) + "\t" + std::to_string(chain.residues) + "\t" + (c.predicted ? "predicted" : "solved");
            done.chains.push_back(std::move(chain));
            if (dssp) done.open.push_back({std::move(c), done.messages.size()});
        }
        if (cut.more_models && !done.chains.empty()) done.messages.push_back("note: " + file.path + MORE_MODELS);
        return done;
    };
    const auto wait_for_dssp = [&](Done& done) {
        for (Open& o : done.open) {
            if (&o != &done.open[0]) done.call = dssp->start(std::move(o.cut.for_dssp));
            try { o.assigned = dssp->finish(done.call, o.listed); } catch (const ChainError& e) { o.fault = e.what(); }
        }
        done.call = {};
    };
    const auto store_dssp = [&](size_t file, Done& done) {
        for (size_t k = done.open.size(); k--;) {   // backwards, so that the places of messages hold
            const Open& o = done.open[k];
            const auto tell = [&](const char* kind, const std::string& what) { done.messages.insert(done.messages.begin() + long(o.told), kind + files[file].path + ": chain " + o.cut.id + what); };
            if (o.listed && o.listed < o.cut.residues)
                tell("note: ", ": mkdssp listed " + std::to_string(o.listed) + " of " + std::to_string(o.cut.residues) + " residues; the rest won't be aligned");
            if (!o.fault.empty()) { tell("ERROR: ", " can be found but not aligned: " + o.fault); done.bad = true; continue; }
            done.chains[k].part[Database::DSSP] = pack_table(o.assigned);
        }
        done.open = {};
    };
    const auto write_out = [&](size_t k, Done& done) {
        const auto tell = [&](const std::string& m) { say(m); if (starts_with(m, "ERROR")) unusable += printable(m) + "\n"; };
        if (done.trailing && !done.bad) extra_bytes.add("note: " + files[k].path + ": has extra bytes after the end of its gzip data; they were ignored");
        else if (!done.ends_early.empty()) cut_short.add("note: " + files[k].path + ": " + done.ends_early);
        for (const std::string& m : done.messages) {
            if (starts_with(m, "ERROR")) { tell(m); broken_off |= ends_with(m, " cut short"); }
            else if (m.find(" left out: ") != std::string::npos) left_out.add(m);
            else if (ends_with(m, NO_PROTEIN)) no_protein.add(m);
            else if (ends_with(m, MORE_MODELS)) more_models.add(m);
            else if (ends_with(m, NO_SIDE_CHAINS)) no_side_chains.add(m);
            else if (m.find(RENAMED) != std::string::npos) renamed.add(m);
            else if (s.verbose || ++other_notes <= MOST_TOLD) say(m);
        }
        if (done.may_be_model && !models++) first_model = files[k].path;
        if (done.may_be_model && s.verbose) say("note: " + files[k].path + " may be a predicted model");
        for (Stored& c : done.chains) {
            if (const auto [at, fresh] = taken.try_emplace(c.name, k); !fresh) {
                tell("ERROR: " + files[k].path + ": the name " + c.name + " is already taken by a chain of " + files[at->second].path);
                done.bad = true;
                continue;
            }
            if (writer.size() % 10000 == 9999) say(count_of(writer.size() + 1, "chain") + " read");
            if (writer.size() >= UINT32_MAX - s.first_key) throw Error("too many chains for one database");
            c.key = s.first_key + uint32_t(writer.size());
            writer.add(std::move(c));
        }
        if (done.bad && s.strict) throw Error(files[k].path + " could not be used in full, and --strict is set");
        failed += done.bad;
    };
    if (files.size() >= UINT32_MAX) throw Error("too many files for one database");
    Progress progress("reading", files.size(), "files");
    // mkdssp may have to be loaded from the disk, so the first call begins at once.
    Done first;
    std::unique_ptr<Beside> cutting_first;
    if (dssp && files.size() > 1 && s.threads > 1) cutting_first = std::make_unique<Beside>([&] { first = cut_file(order[0]); });
    // mkdssp takes longest on large files, which therefore shouldn't come last.
    std::vector<size_t> places(files.size());
    std::iota(places.begin(), places.end(), size_t(0));
    if (dssp && files.size() > s.threads) {
        const size_t from = files.size() - std::min(files.size() - 1, LAST_FILES);
        std::vector<int64_t> size(files.size() - from);
        for_each_run(size.size(), 32, s.threads, [&](size_t k, size_t end, unsigned) {
            for (struct stat x; k < end; ++k) size[k] = ::stat(files[order[from + k]].path.c_str(), &x) == 0 ? x.st_size : 0;
        });
        std::stable_sort(places.begin() + long(from), places.end(), [&](size_t a, size_t b) { return size[a - from] > size[b - from]; });
    }
    // A few threads ask for the files ahead of the readers, so that the disk always has work. They leave it to mkdssp until that has been loaded.
    std::atomic<size_t> asked{s.threads}, begun{cutting_first ? 1u : 0u};
    std::atomic<bool> loaded{!dssp};
    std::condition_variable room_ahead;
    const auto stop = [&](void* = nullptr) {
        std::lock_guard<std::mutex> hold(lock);
        stopped = true;
        moved.notify_all();
        room_ahead.notify_all();
    };
    const auto ask_ahead = [&] {
        for (size_t item; (item = asked.fetch_add(ASKED_AT_ONCE)) < files.size();) {
            std::unique_lock<std::mutex> hold(lock);
            room_ahead.wait(hold, [&] { return stopped || (loaded && item < begun + MOST_AHEAD); });
            if (stopped) return;
            hold.unlock();
            for (const size_t end = std::min(item + ASKED_AT_ONCE, files.size()); item < end; ++item)
                if (const Input& file = files[order[places[item]]]; file.regular && item >= begun) prefetch_file(file.path);
        }
    };
    std::deque<Beside> askers;
    const std::shared_ptr<void> at_the_end(nullptr, stop);
    for (unsigned k = 0; files.size() > s.threads && k < std::clamp(s.threads / 4, 1u, 4u); ++k) askers.emplace_back(ask_ahead);
    // A reader begins with its next file before it stores what mkdssp said of the last one, so that mkdssp is kept at work.
    for_each_parallel(std::min<size_t>(s.threads, files.size()), s.threads, [&](size_t reader, unsigned) {
        try {
            size_t item = files.size();
            Done next;
            // may_wait: for room among the files that are done, which bounds the memory behind one slow file.
            const auto take = [&](bool may_wait) {
                stop_if_interrupted();
                const auto room = [&] { return stopped || waiting.size() < LAST_FILES + 64 * size_t(s.threads); };
                std::unique_lock<std::mutex> hold(lock);
                if (may_wait) moved.wait(hold, room);
                if (stopped || !room() || begun == files.size()) return false;
                item = begun++;
                if (item % ASKED_AT_ONCE == 0) room_ahead.notify_all();
                hold.unlock();
                next = cut_file(order[places[item]]);
                return true;
            };
            bool have = cutting_first && !reader;
            if (have) { cutting_first->wait(); item = 0; next = std::move(first); }
            while (have || take(true)) {
                const size_t place = places[item];
                Done done = std::move(next);
                wait_for_dssp(done);
                if (!loaded) { std::lock_guard<std::mutex> hold(lock); loaded = true; room_ahead.notify_all(); }
                have = dssp && take(false);
                store_dssp(order[place], done);
                progress.add();
                std::lock_guard<std::mutex> hold(lock);
                waiting.emplace(place, std::move(done));
                // A file on which the writing fails stays first and holds back the rest.
                for (auto at = waiting.begin(); at != waiting.end() && at->first == turn; at = waiting.erase(at)) write_out(order[turn++], at->second);
                moved.notify_all();
            }
        } catch (...) {
            stop();
            throw;
        }
    });

    left_out.tell("chain", "were left out, because fewer than " + std::to_string(s.min_length) + " of their residues have N, CA, C and O (--min-length)");
    no_protein.tell("file", "hold no protein chain");
    cut_short.tell("file", "lack the END record or closing # line. Some programs write none, but the files may be cut short");
    extra_bytes.tell("file", "have extra bytes after the end of their gzip data, which were ignored");
    more_models.tell("file", "hold several models; the first of each was read");
    renamed.tell("chain", "are listed under a changed name (unusual characters become _, files of one name get their folders' names in front)");
    no_side_chains.tell("chain", "have no side chains; their domains may be cut elsewhere, so Z under about 8 is less sure");
    if (broken_off) say("note: to use what there is of a file that breaks off, drop the broken line; for the last line: gzip -dcf FILE | sed '$d' > NEW.pdb (or NEW.cif)");
    if (other_notes > MOST_TOLD) say("note: " + count_of(other_notes - MOST_TOLD, "further note") + " on input files; " + to_see_all(s) + " shows all");
    if (models)
        say("note: " + (models == 1 ? first_model + " may be a predicted model" : count_of(models, "file") + " may be predicted models (" + first_model + " ...)") +
            "; if the B column holds pLDDT, add " + s.kind_option + " predicted");
    if (dssp) dssp->check();
    for (const std::string& name : wanted)
        if (!taken.count(name)) { say("ERROR: " + s.chain_list + ": the input holds no usable chain named " + name); ++failed; }
    if (!writer.size()) throw Error("no usable protein chain in " + given[0] + (given.size() > 1 ? " and the other inputs" : ""));
    // The search compares blocks of neighbouring chains, which must be random mixes, and its results depend on the order. It follows from the structures alone.
    writer.put_in_order();
    return failed;
}
}  // namespace

size_t create_db(const std::vector<std::string>& inputs, const std::string& db, const Settings& s, const std::string& stamp) {
    std::vector<std::string> given = inputs;
    if (!s.file_list.empty()) for (std::string& path : read_names(s.file_list)) given.push_back(std::move(path));
    const std::vector<Input> files = input_files(given);
    std::unique_ptr<Dssp> dssp;
    if (!s.skip_dssp) dssp = std::make_unique<Dssp>(s);
    Writer writer(place_for(db), s.keep_order);
    std::string unusable;
    const size_t failed = read_files(files, given, s, dssp.get(), Keep::packed, writer, unusable);
    std::map<std::string, std::string> extra;
    if (!unusable.empty()) extra["unusable"] = unusable;
    if (!stamp.empty()) extra["source"] = stamp;
    writer.finish(dssp ? "mkdssp " + dssp->version() + "\n" : "mkdssp not run\n", extra)->keep_as(db, !stamp.empty());
    return failed;
}

std::shared_ptr<const Database> read_structures(const std::vector<std::string>& inputs, const Settings& s, bool keep_texts, size_t& failed) {
    constexpr size_t MOST_KEPT = 256;   // files whose texts stay in memory
    auto made = std::make_unique<Database::Made>();
    made->files = input_files(inputs);
    made->kind = s.kind;
    made->min_length = s.min_length;
    Writer writer(TempFolder::parent(s.tmp), s.keep_order);
    std::string unusable;
    failed += read_files(made->files, inputs, s, nullptr, keep_texts && made->files.size() <= MOST_KEPT ? Keep::plain : Keep::nothing, writer, unusable);
    if (writer.on_disk()) made->folder = writer.finish("mkdssp not run\n");
    else writer.list(made->table, made->index);
    made->chains.reserve(writer.size());
    for (size_t k = 0; k < writer.size(); ++k) made->chains.push_back(std::move(writer.chain(k)));
    return std::shared_ptr<const Database>(new Database(std::move(made)));
}

size_t create_sub_db(const std::string& list, const std::vector<std::string>& sources, const std::string& db) {
    const Chains chains(sources);
    // A database without the files atoms and dssp serves the search stage alone, and so does its copy.
    bool copied[PARTS];
    for (int p = 0; p < PARTS; ++p) {
        copied[p] = true;
        for (size_t d = 0; d < chains.databases() && p != Database::BACKBONE; ++d) copied[p] &= chains.database(d).has(p == Database::DSSP ? Database::ATOMS : Part(p));
    }
    Writer writer(place_for(db), true);
    std::map<uint32_t, size_t> chosen;   // by key
    size_t failed = 0;
    for (const std::string& s : sources)
        if (read_file(s + "/VERSION") != read_file(sources[0] + "/VERSION")) throw Error(s + " and " + sources[0] + " were made with different versions of mkdssp");
    for (const std::string& name : read_names(list)) {
        const size_t place = chains.find_name(name);
        if (place == Database::NONE) { say("ERROR: there is no chain named " + name); ++failed; continue; }
        chosen[chains.key(place)] = place;
    }
    for (const auto& [key, place] : chosen) {
        const auto [from, k] = chains.at(place);
        const View line = from.line(k), own = from.name(k);
        Stored c;
        c.name = own;
        c.rest = line.substr(size_t(own.data() - line.data()) + own.size() + 1);
        c.key = key; c.residues = from.residues(k); c.predicted = from.predicted(k); c.needs_dssp = from.needs_dssp(k);
        for (int p = 0; p < PARTS; ++p) if (copied[p]) c.part[p] = from.stored(k, Part(p));
        writer.add(std::move(c));
    }
    if (!writer.size()) throw Error("none of the chains named in " + list + " was found");
    const std::unique_ptr<TempFolder> draft = writer.finish(read_file(sources[0] + "/VERSION").substr(sizeof VERSION - 1));
    if (!copied[Database::ATOMS]) for (const char* name : {"/atoms", "/dssp"}) std::remove((draft->path() + name).c_str());
    draft->keep_as(db, false);
    return failed;
}

size_t extract(const Database& db, const std::string& folder, const Settings& s) {
    std::vector<size_t> chosen;
    size_t failed = 0;
    if (s.chain_list.empty()) for (size_t k = 0; k < db.size(); ++k) chosen.push_back(k);
    else for (const std::string& name : read_names(s.chain_list)) {
        if (const size_t k = db.find_name(name); k != Database::NONE) chosen.push_back(k);
        else { say("ERROR: " + db.folder() + " holds no chain named " + name); ++failed; }
    }
    make_folder(folder);
    for_each_parallel(chosen.size(), s.threads, [&](size_t i, unsigned) {
        const size_t k = chosen[i];
        const std::string stem = folder + "/" + (s.by_key ? key_text(db.key(k)) : safe(std::string(db.name(k))));
        write_file(stem + ".cif", db.atoms(k));
        if (!db.needs_dssp(k) && !db.stored(k, Database::DSSP).empty()) write_file(stem + ".dssp.mmcif", db.dssp(k));
    });
    say(count_of(chosen.size(), "chain") + " written to " + folder);
    return failed;
}

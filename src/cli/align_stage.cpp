// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "align_stage.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <unordered_map>
#include <fcntl.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <unistd.h>

namespace {
using View = std::string_view;

constexpr uint64_t RESIDUE_BYTES = 250;   // memory that the engine takes for a residue
constexpr size_t LOT = 1000;              // chains that lie in the temporary folder as text at a time
constexpr size_t MOST_FILES = 8000;       // of prepared chains in one call; each is an argument of the engine
constexpr size_t FEW_QUERIES = 200;              // up to which two calls of the engine run abreast
constexpr uint64_t ABREAST_RESIDUES = 2000000;   // in one such call
constexpr unsigned FETCHERS = 8;                 // threads that ask the disk for prepared chains
constexpr size_t MOST_MESSAGES = 20;
constexpr size_t LINES_AT_ONCE = 1024;           // of the list of pairs, on one thread
// True if mkdssp's table of residues appears once: its item names stand in a row, or each before its one plain value. The engine isn't safe against a second table.
bool one_summary(std::string_view text) {
    const std::string_view name = "_dssp_struct_summary", blanks = " \t\r\n";
    size_t step = 0;   // words from one name to the next
    for (size_t at = text.find(name), next; at != text.npos; at = next) {
        if (at && blanks.find(text[at - 1]) == blanks.npos) return false;
        if ((next = text.find(name, at + 1)) == text.npos) break;
        if (text.substr(at, next - at).find_first_of("'\";#") != text.npos) return false;
        size_t words = 0;
        for (size_t k = at; k < next && words < 3; k = text.find_first_not_of(blanks, text.find_first_of(blanks, k))) ++words;
        if (words > 2 || (step && words != step)) return false;
        step = words;
    }
    return true;
}
const char PREPARED[] = "/prepared/";     // in a database: a file for each lot, and "made-by"
const char PAIR_SECONDS[] = "86400";      // so high that no row depends on the speed of the machine

// Turns the engine's residue numbers into positions among the residues with a C-alpha atom. "a" and "b" hold the engine's number of each position.
// A second residue type at one place has no position and is left out.
std::vector<Block> positions(View blocks, const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    const auto position = [](const std::vector<uint32_t>& numbers, uint32_t n) -> uint32_t {
        if (n - 1 < numbers.size() && numbers[n - 1] == n) return n;
        const auto at = std::lower_bound(numbers.begin(), numbers.end(), n);
        return at != numbers.end() && *at == n ? uint32_t(at - numbers.begin()) + 1 : 0;
    };
    std::vector<Block> out;
    if (blocks == "-") return out;
    out.reserve(size_t(std::count(blocks.begin(), blocks.end(), ',')) + 1);
    for (View item : split_at(blocks, ',')) {
        uint32_t v[3] = {};
        const char* at = item.data();
        for (int k = 0; k < 3; ++k) {
            const auto r = std::from_chars(at, item.data() + item.size(), v[k]);
            const bool last = r.ptr == item.data() + item.size();
            if (r.ec != std::errc() || last != (k == 2) || v[k] > 100000000) throw Error("the alignment stage wrote blocks that can't be read");
            at = r.ptr + 1;
        }
        for (uint32_t k = 0; k < v[2]; ++k) {
            const uint32_t i = position(a, v[0] + k), j = position(b, v[1] + k);
            if (!i || !j) continue;
            if (!out.empty() && out.back().owner + out.back().length == i && out.back().partner + out.back().length == j) ++out.back().length;
            else out.push_back({i, j, 1});
        }
    }
    return out;
}

// Appends the cells that spare the engine the alignment of a row that has one.
void append_result(const TableRow& row, std::string& out) {
    out.append("\t=").append(std::to_string(row.z == TableRow::NOTHING_ALIGNED ? -200 : row.z));
    for (const std::vector<Block>* list : {&row.blocks, &row.whole}) {
        out += '\t';
        for (const Block& x : *list) for (const uint32_t v : {x.owner, x.partner, x.length}) (out += std::to_string(v)) += ',';
    }
}

// Asks the system to fetch these chains of a file of prepared chains from the disk, since the engine reads them one by one. The file ends with a
// list (count; then name, place, size and sum of each chain) and the place of that list, as src/align/pairs.cpp writes it. Faults are left to the engine.
void fetch_prepared([[maybe_unused]] const std::string& file, [[maybe_unused]] const std::set<std::string>& names) {
#ifdef POSIX_FADV_WILLNEED
    constexpr uint64_t HEAD = 16384, TAIL = 65536;   // bytes that hold the file's head, and its list
    const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    ::posix_fadvise(fd, 0, HEAD, POSIX_FADV_WILLNEED);
    const uint64_t end = uint64_t(std::max<off_t>(::lseek(fd, 0, SEEK_END), 0));
    std::string tail(std::min(end, TAIL), 0);
    uint64_t list = end;
    if (tail.size() >= 16 && ::pread(fd, tail.data(), tail.size(), off_t(end - tail.size())) == ssize_t(tail.size())) std::memcpy(&list, tail.data() + tail.size() - 8, 8);
    View rest = list <= end && end - list >= 16 && end - list <= tail.size() ? View(tail).substr(tail.size() - (end - list) + 8) : View();
    for (uint32_t letters = 0; rest.size() > 8 + 4; rest.remove_prefix(4 + letters + 24)) {
        std::memcpy(&letters, rest.data(), 4);
        if (rest.size() < 4 + size_t(letters) + 24) break;
        uint64_t place[2];
        std::memcpy(place, rest.data() + 4 + letters, 16);
        if (place[0] < list && place[1] && place[1] <= list - place[0] && names.count(std::string(rest.substr(4, letters)))) ::posix_fadvise(fd, off_t(place[0]), off_t(place[1]), POSIX_FADV_WILLNEED);
    }
    ::close(fd);
#endif
}

// The file of prepared chains that holds chain i. Its name bears the sum of the database, so that it can't be taken for that of another.
std::string lot_name(const Database& db, size_t i) { return key_text(db.key(i / LOT * LOT)) + "-" + std::to_string(db.content()); }
}  // namespace

void EarlyCalls::start(const Database& db, const Settings& s) {
    if (s.search_only || !db.in_memory() || calls_.size() + db.size() > Dssp::abreast(s.threads)) return;
    try {
        for (size_t i = 0; i < db.size(); ++i) {
            if (!db.texts_at_hand(i)) continue;
            if (!dssp_) dssp_ = std::make_unique<Dssp>(s);
            calls_.emplace(std::pair(&db, i), dssp_->start(db.dssp(i)));
        }
    } catch (const Error&) {
        stop_if_interrupted();
    }
}

Aligner::Aligner(const Chains& queries, const Chains& targets, const Settings& s, const Engines& engines, std::string packs, EarlyCalls early)
    : queries_(queries), targets_(targets), s_(s), program_(engines.align()), options_(engines.folder + "/options.txt"), packs_(std::move(packs)), tmp_(TempFolder::parent(s.tmp)),
      dssp_(std::move(early.dssp_)), early_(std::move(early.calls_)) {
    if (!is_file(options_)) throw Error(options_ + " was not found; run make again, or give the engines' folder with --engines");
    if (!packs_.empty()) make_folder(packs_);
    if (!is_file(program_)) throw Error(program_ + " was not found; run make again, or give the engines' folder with --engines");
    for (const Chains* set : {&queries, &targets})
        for (size_t d = 0; d < set->databases(); ++d)   // all chains of a database are alike in this
            if (!dssp_ && set->database(d).needs_dssp(0)) dssp_ = std::make_unique<Dssp>(s);
    if (dssp_) dssp_->confirm();
    const std::string sources = engines.sources();
    engine_sum_ = split_at(sources, ' ').back();
    for (size_t d = 0; d < targets.databases() && s.plddt_filter && engine_sum_ != "unknown"; ++d)
        if (const Database& db = targets.database(d); !db.in_memory() && is_file(db.folder() + PREPARED + "made-by"))
            if (const std::string found = read_file(db.folder() + PREPARED + "made-by"); found == made_by(db, engine_sum_)) prepared_.insert(&db);
}

// What the prepared chains of a database depend on.
std::string Aligner::made_by(const Database& db, const std::string& engine) { return engine + " " + std::to_string(db.content()) + " " + db.made_with() + "\n"; }

void Aligner::store_prepared(const std::string& db, const Settings& s) {
    const Chains chains({db});
    if (chains.database(0).needs_dssp(0) || !chains.database(0).has(Database::ATOMS) || !s.plddt_filter) return;
    try {
        Aligner aligner(chains, chains, s, Engines(s.engines));
        if (!aligner.prepared_.empty()) return;
        TempFolder draft(db);
        Progress progress("preparing", chains.size(), "chains");
        std::unique_ptr<Beside> packing;   // of one lot, while the next is laid out
        for (size_t from = 0; from < chains.size(); from += LOT) {
            std::vector<Member> lot;
            for (size_t k = from; k < std::min(chains.size(), from + LOT); ++k) lot.push_back({&chains, k, chains.id(k)});
            const std::string room = aligner.tmp_.path() + "/" + char('0' + from / LOT % 2), file = draft.path() + "/" + lot_name(chains.database(0), from);
            make_folder(room);
            aligner.lay(lot, room + "/chains");
            if (packing) packing->wait();
            packing = std::make_unique<Beside>([&aligner, room, file] { aligner.pack_laid(room, file); });
            progress.add(lot.size());
        }
        packing->wait();
        write_file(draft.path() + "/made-by", made_by(chains.database(0), aligner.engine_sum_));
        remove_all(db + "/prepared");
        draft.keep_as(db + "/prepared", false);
    } catch (const Error& e) {
        try { stop_if_interrupted(); }
        catch (const Error&) { throw Error("interrupted; " + db + " can be searched, but aligning is slower until createindex has been run on it to the end"); }
        say(std::string("note: the chains aren't stored ready for aligning, which slows later calls: ") + e.what());
    }
}

// The stored file that holds this chain under the name by which the engine is asked for it; empty if there is none.
std::string Aligner::prepared(const Member& m) const {
    const auto [db, i] = m.set->at(m.k);
    return !last_try_ && prepared_.count(&db) && m.id == key_text(db.key(i)) ? db.folder() + PREPARED + lot_name(db, i) : "";
}

std::vector<std::string> Aligner::command() const {
    std::vector<std::string> argv = {program_, "--options", options_, "--set", "preset=quick"};
    if (!s_.plddt_filter) argv.insert(argv.end(), {"--set", "q_io_loose=0"});
    return argv;
}

void Aligner::report(const std::string& fault) {
    std::lock_guard<std::mutex> hold(lock_);
    if (last_try_ && ++told_ <= MOST_MESSAGES) say("ERROR: " + fault + (told_ == MOST_MESSAGES ? " (further faults are only counted)" : ""));
}

void Aligner::tell_versions() {
    std::set<std::string> seen;
    for (const Chains* set : {&queries_, &targets_})
        for (size_t d = 0; d < set->databases(); ++d) if (!set->database(d).needs_dssp(0)) seen.insert(set->database(d).made_with());
    if (dssp_ && dssp_->has_run()) seen.insert("mkdssp " + dssp_->version());
    if (seen.size() > 1 && !std::exchange(mixed_, true))
        say("note: the secondary structure of these chains comes from " + *seen.begin() + " and " + *seen.rbegin() + "; with one version some alignments may differ");
}

// mkdssp's output for a chain whose database lacks it; empty if mkdssp fails on the chain.
std::string Aligner::assign(const Database& db, size_t i, const std::string& id, const std::string& input) {
    const std::string cache = db.folder() + "/dssp-cache", kept = cache + "/" + key_text(db.key(i));
    {
        std::lock_guard<std::mutex> hold(lock_);
        if (const auto known = assigned_.find(id); known != assigned_.end()) return known->second.empty() ? "" : unpack_table(known->second);
    }
    try {
        if (!db.in_memory() && is_file(kept)) if (std::string text = unpack_table(Mapped(kept).text()); !text.empty()) return text;
    } catch (const Error&) {}   // a damaged file is made anew
    if (!dssp_) throw Error(db.folder() + " is damaged: only some of its chains lack mkdssp's output");
    std::string text, packed;
    int listed = 0;
    try {
        const auto begun = early_.find({&db, i});
        packed = pack_table(text = begun != early_.end() && begun->second.under_way() ? dssp_->finish(begun->second, listed) : dssp_->run(input, listed));
    } catch (const ChainError& e) { report(std::string(db.name(i)) + " can't be aligned: " + e.what()); }
    if (!text.empty() && s_.cache && !db.in_memory() && is_file(db.folder() + "/source") && !is_link(cache)) { make_folder(cache); Output file(kept); file.write(packed); file.finish(); }
    else if (packs_.empty() || last_try_) { std::lock_guard<std::mutex> hold(lock_); assigned_.emplace(id, packed); }
    return text;
}

// Writes the two files that the engine reads of each chain. A chain on which mkdssp fails is left out.
void Aligner::lay(const std::vector<Member>& members, const std::string& folder) {
    remove_all(folder);
    make_folder(folder);
    const size_t lacking = size_t(std::count_if(members.begin(), members.end(), [&](const Member& m) {
        const auto [db, i] = m.set->at(m.k);
        return db.needs_dssp(i) && !assigned_.count(m.id) && (db.in_memory() || !is_file(db.folder() + "/dssp-cache/" + key_text(db.key(i))));
    }));
    if (lacking > 50) say("running mkdssp on " + count_of(lacking, "chain"));
    for_each_parallel(members.size(), lacking ? Dssp::abreast(s_.threads) : s_.threads, [&](size_t item, unsigned) {
        const Member& m = members[item];
        const auto [db, i] = m.set->at(m.k);
        auto [atoms, dssp] = db.texts(i);
        if (db.needs_dssp(i)) dssp = assign(db, i, m.id, dssp);
        if (dssp.empty()) return;
        if (!one_summary(dssp)) return report(std::string(db.name(i)) + " can't be aligned: mkdssp's output for it holds more than one table of residues");
        any_laid_ = true;
        write_file(folder + "/" + m.id + ".cif", atoms);
        write_file(folder + "/" + m.id + ".dssp.mmcif", dssp);
    });
}

void Aligner::pack(const std::vector<Member>& members, const std::string& room, const std::string& file) {
    lay(members, room + "/chains");
    pack_laid(room, file);
}

void Aligner::pack_laid(const std::string& room, const std::string& file) {
    const TempFolder draft(file.substr(0, file.rfind('/')));
    std::vector<std::string> argv = command();
    argv.insert(argv.end(), {"pack", room + "/chains", draft.path() + "/pack", std::to_string(s_.threads)});
    if (run_program(argv, room, room + "/log", &env_) != 0) throw Error("the alignment stage failed: " + last_line(room + "/log"));
    rename_file(draft.path() + "/pack", file);
    remove_all(room + "/chains");
}

// The folder or the packs from which the engine reads these chains. Packs take less room than text and are read faster.
std::vector<std::string> Aligner::prepare(const std::vector<Member>& asked, const std::string& room) {
    std::set<std::string> stored;
    std::vector<Member> members;
    for (const Member& m : asked) if (std::string file = prepared(m); !file.empty() && (stored.size() < MOST_FILES || stored.count(file))) stored.insert(std::move(file)); else members.push_back(m);
    std::vector<std::string> sources(stored.begin(), stored.end());
    if (members.empty()) return sources;
    if (!packs_.empty() && !last_try_) {
        std::set<size_t> lots;
        for (const Member& m : members) lots.insert(m.k / LOT);
        for (size_t lot : lots) {
            sources.push_back(packs_ + "/" + targets_.id(lot * LOT));
            if (is_file(sources.back())) continue;
            std::vector<Member> all;
            for (size_t k = lot * LOT; k < std::min(targets_.size(), (lot + 1) * LOT); ++k) all.push_back({&targets_, k, targets_.id(k)});
            pack(all, room, sources.back());
        }
    } else if (members.size() <= LOT) {
        lay(members, sources.emplace_back(room + "/chains"));
    } else {
        for (size_t from = 0; from < members.size(); from += LOT)
            pack({members.begin() + long(from), members.begin() + long(std::min(members.size(), from + LOT))}, room, sources.emplace_back(room + "/" + std::to_string(from) + ".pack"));
    }
    return sources;
}

size_t Aligner::align(std::vector<TableRow>& rows, const Ways* ways) {
    std::vector<size_t> order, failed;
    for (size_t k = 0; k < rows.size(); ++k) if (!ways || !ways->second || rows[k].z != TableRow::FAULT) order.push_back(k);
    last_try_ = false;
    ways_ = ways;
    failed_.assign(rows.size(), false);
    align(rows, order);
    tell_versions();
    // What failed gets a second try from scratch, since the cause may have passed.
    for (size_t k : order) if (failed_[k]) failed.push_back(k);
    if (failed.empty()) return 0;
    for (auto at = assigned_.begin(); at != assigned_.end();) at = at->second.empty() ? assigned_.erase(at) : std::next(at);
    last_try_ = true;
    align(rows, failed);
    if (dssp_ && !any_laid_) dssp_->check();
    return size_t(std::count_if(failed.begin(), failed.end(), [&](size_t k) { return rows[k].z == TableRow::FAULT; }));
}

struct Aligner::Call {
    std::vector<size_t> chosen;
    std::vector<Member> members;
    std::vector<std::pair<size_t, size_t>> sides;
    std::vector<std::vector<uint32_t>> numbers;   // Residue::number of each member's residues
    std::string room;
    bool with_prepared = false;
    int code = 0;
    std::unique_ptr<Beside> fetching, running;
};

void Aligner::align(std::vector<TableRow>& rows, std::vector<size_t> order) {
    std::vector<size_t> chosen;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return std::tie(rows[a].partner, rows[a].owner, a) < std::tie(rows[b].partner, rows[b].owner, b); });
    std::vector<bool> has_query(queries_.size()), has_target(targets_.size());
    std::vector<bool>& has_owner = &queries_ == &targets_ ? has_target : has_query;
    // Where few queries meet many targets, loading weighs much, so the next call begins while one runs.
    const bool abreast = &queries_ != &targets_ && queries_.size() <= FEW_QUERIES && s_.threads > 2;
    const uint64_t most = abreast ? std::min(free_memory() / 6 / RESIDUE_BYTES, ABREAST_RESIDUES) : free_memory() / 3 / RESIDUE_BYTES;   // residues in one call
    std::unique_ptr<Call> before;
    size_t calls = 0;
    uint64_t residues = 0;
    const auto flush = [&] {
        if (chosen.empty()) return;
        std::unique_ptr<Call> now = begin(rows, chosen, tmp_.path() + "/call" + char('0' + calls++ % 2));
        if (before) end(rows, *before);
        before = std::move(now);
        if (!abreast) end(rows, *std::exchange(before, nullptr));
        for (size_t k : chosen) has_owner[rows[k].owner] = has_target[rows[k].partner] = false;
        chosen.clear();
        residues = 0;
    };
    for (size_t k : order) {
        if (residues > most) flush();
        if (!has_owner[rows[k].owner]) { has_owner[rows[k].owner] = true; residues += queries_.residues(rows[k].owner); }
        if (!has_target[rows[k].partner]) { has_target[rows[k].partner] = true; residues += targets_.residues(rows[k].partner); }
        chosen.push_back(k);
    }
    flush();
    if (before) end(rows, *before);
}

std::unique_ptr<Aligner::Call> Aligner::begin(const std::vector<TableRow>& rows, const std::vector<size_t>& chosen, const std::string& room) {
    auto call = std::make_unique<Call>();
    std::vector<Member>& members = call->members;
    std::unordered_map<std::string, size_t> place;
    const auto member = [&](const Chains& set, size_t k, const char* prefix) {
        const auto [at, fresh] = place.try_emplace(prefix + set.id(k), members.size());
        if (fresh) members.push_back({&set, k, at->first});
        return at->second;
    };
    call->chosen = chosen;
    // The engine reads the links of an owner once for a run of its rows.
    if (ways_) std::stable_sort(call->chosen.begin(), call->chosen.end(), [&](size_t a, size_t b) { return rows[a].owner < rows[b].owner; });
    for (size_t k : call->chosen) {
        const bool itself = &queries_ == &targets_ && rows[k].owner == rows[k].partner;   // the engine wants two names
        const size_t a = member(queries_, rows[k].owner, itself ? "s" : ""), b = member(targets_, rows[k].partner, "");
        call->sides.emplace_back(a, b);
    }
    remove_all(room);
    make_folder(room);
    std::vector<std::string> argv = command();
    argv.insert(argv.end(), {"align", room + "/pairs", room + "/out", std::to_string(s_.threads), "--limit", PAIR_SECONDS});
    if (s_.whole) argv.push_back("--whole");
    std::map<std::string, std::set<std::string>> stored;
    for (const Member& m : members) if (const std::string file = prepared(m); !file.empty()) stored[file].insert(m.id + ".cif");
    if (stored.size() > 1)
        call->fetching = std::make_unique<Beside>([files = std::vector<std::pair<std::string, std::set<std::string>>>(stored.begin(), stored.end())] {
            for_each_parallel(files.size(), FETCHERS, [&](size_t k, unsigned) { fetch_prepared(files[k].first, files[k].second); });
        });
    write_list(rows, *call, room + "/pairs");
    for (std::string& source : prepare(members, room)) argv.push_back(std::move(source));
    call->room = room;
    call->with_prepared = !prepared_.empty();
    call->running = std::make_unique<Beside>([this, argv, &c = *call] { c.code = run_program(argv, c.room, c.room + "/log", &env_); });
    return call;
}

void Aligner::write_list(const std::vector<TableRow>& rows, Call& call, const std::string& file) const {
    Output list(file, false);
    std::vector<std::string> pieces(64);
    if (ways_) {
        read_numbers(call);
        ways_->append_files(pieces[0]);
    }
    for (size_t i = 0; i < call.numbers.size(); ++i) {
        if (call.numbers[i].empty() || call.numbers[i].back() == call.numbers[i].size()) continue;
        pieces[0] += "#numbers\t" + call.members[i].id + "\t";
        for (const uint32_t n : call.numbers[i]) pieces[0] += std::to_string(n) + ",";
        pieces[0] += '\n';
    }
    list.write(std::exchange(pieces[0], {}));
    for (size_t from = 0, lot = LINES_AT_ONCE * pieces.size(); from < call.chosen.size(); from += lot) {
        for_each_run(std::min(lot, call.chosen.size() - from), LINES_AT_ONCE, s_.threads, [&](size_t k, size_t end, unsigned) {
            std::string& piece = pieces[k / LINES_AT_ONCE];
            for (k += from, end += from; k < end; ++k) {
                const auto [a, b] = call.sides[k];
                const TableRow& row = rows[call.chosen[k]];
                piece.append(call.members[a].id).append(1, '\t').append(call.members[b].id);
                if (ways_) {
                    if (row.z != TableRow::FAULT && !ways_->second) append_result(row, piece);
                    ways_->append_cell(row, piece);
                }
                piece += '\n';
            }
        });
        for (std::string& piece : pieces) { list.write(piece); piece.clear(); }
    }
    list.finish();
#ifdef __GLIBC__
    pieces.clear();
    malloc_trim(0);   // the engine needs the room
#endif
}

void Aligner::read_numbers(Call& call) const {
    call.numbers.resize(call.members.size());
    for_each_parallel(call.members.size(), s_.threads, [&](size_t i, unsigned) {
        call.numbers[i].reserve(call.members[i].set->residues(call.members[i].k));
        for (const Residue& r : call.members[i].set->backbone(call.members[i].k)) call.numbers[i].push_back(r.number);
    });
}

void Aligner::end(std::vector<TableRow>& rows, Call& call) {
    call.running->wait();
    const std::vector<size_t>& chosen = call.chosen;
    const std::vector<Member>& members = call.members;
    const std::string& room = call.room;
    const int code = call.code;
    if (code > 1 && call.with_prepared) {
        stop_if_interrupted();
        if (!prepared_.empty()) say("note: the alignment stage failed with the prepared chains of a database (" + last_line(room + "/log") + "); it goes on without them");
        prepared_.clear();
        return end(rows, *begin(rows, chosen, room));
    }
    if (code > 1)
        throw Error("the alignment stage failed (code " + std::to_string(code) + "): " + (code == 137 ? "it was killed, probably for lack of memory" : code == 200 ? "this processor can't run " + program_ + "; run make on this machine" : last_line(room + "/log")) +
                    (packs_.empty() ? "" : "; if it names a pack, remove " + packs_));

    if (!ways_) read_numbers(call);
    const std::vector<std::vector<uint32_t>>& numbers = call.numbers;
    const Mapped result(room + "/out");
    const std::vector<View> lines = split_at(result.text(), '\n');
    if (lines.size() != chosen.size() + 1) throw Error("the output of the alignment stage is incomplete; is the disk that holds " + room + " full?");
    for_each_parallel(chosen.size(), s_.threads, [&](size_t i, unsigned) {
        const auto [a, b] = call.sides[i];
        TableRow& row = rows[chosen[i]];
        const std::vector<View> cell = split_at(lines[i], '\t');
        if (cell.size() < 4 || cell[0] != members[a].id || cell[1] != members[b].id) throw Error("the output of the alignment stage doesn't fit the list of pairs");
        if (cell[3] == "=") return;
        if (cell[3] == "-") {
            failed_[chosen[i]] = true;
            if (ways_ && ways_->second && !last_try_) return;   // the second try may leave the row as it is
            row.z = TableRow::FAULT; row.blocks = row.whole = {}; row.has_whole = false;
            std::string why(cell.back());
            const std::string culprit(starts_with(why, members[a].id + " ") ? queries_.name(row.owner) : targets_.name(row.partner));
            if (ends_with(why, " is in no source")) why = "mkdssp failed on " + culprit;
            else if (ends_with(why, " could not be read")) why = "the alignment stage can't read " + culprit;
            report(std::string(queries_.name(row.owner)) + " and " + std::string(targets_.name(row.partner)) + " could not be aligned: " + why);
            return;
        }
        row.z = TableRow::NOTHING_ALIGNED;
        row.blocks = positions(cell[2], numbers[a], numbers[b]);
        if ((row.has_whole = s_.whole && cell.size() > 4)) row.whole = positions(cell[4], numbers[a], numbers[b]);
        double z = 0;
        std::from_chars(cell[3].data(), cell[3].data() + cell[3].size(), z);
        if (!row.blocks.empty()) row.z = int32_t(std::lround(std::clamp(z * 100, -1e9, 1e9)));
    });
    remove_all(room);
}

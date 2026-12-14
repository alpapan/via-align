// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "commands.hpp"
#include "align_stage.hpp"
#include "cache.hpp"
#include "report.hpp"
#include "search_stage.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <numeric>
#include <set>
#include <unistd.h>

namespace {
using View = std::string_view;

// Refuses an output path that was probably given by mistake, before any work is done.
void check_output(const std::string& out, const Settings& s) {
    if (!s.candidates.empty()) {
        const std::string& c = s.candidates;
        const Mapped old = is_file(c) ? Mapped(c) : Mapped();
        if (is_folder(c) || is_structure_name(c) || (!old.text().empty() && split_at(old.text().substr(0, old.text().find('\n')), '\t').size() != 5))
            throw Error(c + " exists and is not a file written by --candidates; give another name");
    }
    if (out == "-" || s.table) return;
    if (is_folder(out)) throw Error(out + " is a folder; the last argument is the output file");
    if (is_structure_name(out)) throw Error(out + " is named like a structure file; the last argument is the output file");
    if (is_file(out) && std::filesystem::file_size(out) > 0 && !starts_with(Mapped(out).text(), "query\ttarget\t"))
        throw Error(out + " exists and is not an output table; remove it, or give another output file as the last argument");
    if (!is_file(out) && ::access(out.c_str(), F_OK) != 0 && ::access(std::filesystem::absolute(out).parent_path().c_str(), W_OK) != 0)
        throw Error(out + " can't be written: " + std::strerror(errno));
}

// The folder given with --work, or a temporary one that is made when it is first asked for.
class Work {
public:
    explicit Work(const Settings& s) : s_(s) { if (!s.work.empty()) { make_folder(s.work); path_ = absolute(s.work); } }
    const std::string& path() {
        if (path_.empty()) path_ = (tmp_ = std::make_unique<TempFolder>(TempFolder::parent(s_.tmp)))->path();
        return path_;
    }
    bool lasts() const { return !s_.work.empty(); }
private:
    const Settings& s_;
    std::unique_ptr<TempFolder> tmp_;
    std::string path_;
};

using Databases = std::vector<std::shared_ptr<const Database>>;

// The databases among "inputs", or a new one if they are structure files: in memory, or in the work folder if it must last. mkdssp is left for the chains that get aligned.
Databases as_databases(const std::vector<std::string>& inputs, Work& work, const char* label, Settings s, Kind kind, size_t& failed, bool may_cache = false) {
    for (const std::string& in : inputs)
        if (const std::string whole = in.substr(0, in.rfind(':')); !is_file(in) && !is_folder(in) && !is_file(whole))
            throw Error(in + (Database::is_one(whole) ? ": DB:NAME serves for aligning two chains; to search with a chain of a database, copy it out first (via-align createsubdb --help)" : " was not found"));
    const size_t ready = size_t(std::count_if(inputs.begin(), inputs.end(), Database::is_one));
    if (ready == inputs.size()) {
        if (kind != Kind::automatic) throw Error("the kind of the chains in " + inputs[0] + " was set by createdb and can't be changed; --query-kind and --target-kind act on one side alone");
        return Chains::opened(inputs);
    }
    if (ready) throw Error("databases and structure files can't be mixed on one side of a comparison");
    if (s.parts > 1) throw Error("--part needs databases as input; make them with createdb");
    s.kind = kind;
    if (*label != 'c') s.kind_option = *label == 'q' ? "--query-kind" : "--target-kind";   // labels: chains, queries or q, targets or t
    s.skip_dssp = true;
    if (may_cache && s.cache && s.work.empty() && inputs.size() == 1 && is_folder(inputs[0]))
        if (auto db = cached_database(inputs[0], s, failed)) return {std::move(db)};
    if (s.work.empty() && !s.table) return {read_structures(inputs, s, !may_cache, failed)};
    const std::string stamp = s.work.empty() ? "" : input_stamp(inputs, s), fresh = work.path() + "/" + label;
    if (!Database::is_one(fresh)) failed += create_db(inputs, fresh, s, stamp);
    else if (is_file(fresh + "/source") && read_file(fresh + "/source") == stamp) failed += repeat_errors(fresh);
    else throw Error(s.work + " holds the work of a search on other files or with other options; give another folder with --work");
    return Chains::opened({fresh});
}

void report_time(const Settings& s, const char* stage, const Clock& since) {
    if (!s.verbose) return;
    const Clock now = Clock::now();
    char text[96];
    std::snprintf(text, sizeof text, "%s: %.2f CPU s, %.2f s on the clock", stage, now.cpu - since.cpu, now.wall - since.wall);
    say(text);
}

// Work that is cut into units, each of which leaves one of these files. Does the units of this --part that are missing; returns how many are still missing.
size_t share(const std::vector<std::string>& files, const Settings& s, const std::function<void(size_t)>& make) {
    for (size_t k = s.part - 1; k < files.size(); k += s.parts) if (!is_file(files[k])) make(k);
    return size_t(std::count_if(files.begin(), files.end(), [](const std::string& f) { return !is_file(f); }));
}

// The same for units that are so small that no part waits for another: makes all that are missing, its own first.
void share_or_help(const std::vector<std::string>& files, const Settings& s, const std::function<void(size_t)>& make) {
    share(files, s, make);
    for (size_t k = 0; k < files.size(); ++k) if (!is_file(files[k])) make(k);
}

void say_missing(size_t count, const char* what, const Settings& s) {
    say(count_of(count, what) + " still missing in " + absolute(s.work) + "; run this command again when the other parts have ended");
}

// A folder in "work" for results that depend on these options.
std::string folder_for(const std::string& work, const std::string& name, const std::string& options) {
    const std::string folder = work + "/" + name + "." + std::to_string(hash_text(options, 0) % 1000000000);
    make_folder(folder);
    return folder;
}

std::string output_options(const Settings& s) {
    return header(s) + std::to_string(s.min_z) + " " + std::to_string(max_hits(s)) + " " + s.superpose + char('0' + int(s.sort) + 3 * s.pairs_once + 6 * s.search_only + 12 * s.adjust);
}

template <class Out>
void write_lines(const std::vector<Shown>& lines, const Chains& queries, const Chains& targets, const Settings& s, Out& out) {
    lines_of(lines, queries, targets, s, [&](View text) { out.write(text); });
}

void write_output(const std::vector<std::string>& files, const Chains& queries, const Chains& targets, const std::string& out, const Settings& s) {
    Sheet table(out, queries, targets, s);
    join_lines(files, table);
    table.finish();
}

// Runs the search stage, and "meanwhile" when it has begun. False if the command ends here, because other parts are missing or only some runs were asked for.
bool search_stage(Search& search, const Chains& queries, const Chains& targets, const std::string& out, const Settings& s, const std::function<void()>& meanwhile) {
    if (s.parts > 1 && out != "-" && is_file(out)) ::unlink(out.c_str());   // it shows again when all parts are done
    const Clock began = Clock::now();
    if (s.stored.empty()) say("search: " + count_of(queries.size(), "query") + " against " + count_of(targets.size(), "target"));
    search.start();
    meanwhile();
    const size_t missing = search.run();
    report_time(s, "search", began);
    if (missing) say_missing(missing, "search run", s); else search.tell_limits();
    if (missing || !s.join) return false;
    if (!s.search_only) say("alignment of the hits");
    return true;
}

// The file of --candidates is written beside the alignment stage. wait() comes before the first line of the table; without it, the file is finished all the same.
class Candidates {
public:
    Candidates(const Search& search, const Settings& s) {
        if (s.candidates.empty() || s.part != 1) return;
        if (s.threads > 1) job_ = std::make_unique<Beside>([&] { search.write_candidates(s.candidates); }); else search.write_candidates(s.candidates);
    }
    ~Candidates() { try { wait(); } catch (...) {} }
    void wait() { if (job_) std::exchange(job_, nullptr)->wait(); }
private:
    std::unique_ptr<Beside> job_;
};

constexpr size_t MOST_ROWS = 5000000;   // in memory at a time, roughly
constexpr size_t MOST_HITS = 20000000;  // the same for hits that wait to be aligned

// The alignment stage, if there is one.
class AlignStage {
public:
    AlignStage(const Chains& queries, const Chains& targets, const Settings& s) : queries_(queries), targets_(targets), s_(s) {}
    void begin(std::string lots = "", EarlyCalls early = {}) {
        if (s_.search_only) return;
        aligner_ = std::make_unique<Aligner>(queries_, targets_, s_, Engines(s_.engines), std::move(lots), std::move(early));
    }
    // Returns the number of pairs that failed. What the lines of these rows need is fetched from the disk meanwhile. last: no further rows will come.
    size_t align(std::vector<TableRow>& rows, bool last, const Ways* ways = nullptr) {
        if (!aligner_) return 0;
        const Beside fetching([&] { fetch_traces(rows, queries_, targets_); });
        const size_t faults = aligner_->align(rows, ways);
        if (last) leaving_ = std::make_unique<Beside>([this] { aligner_.reset(); });
        return faults;
    }
    // The name of the temporary file of links. What it held is removed.
    std::string links_file() const {
        const std::string path = aligner_->tmp() + "/links";
        ::unlink(path.c_str());
        return path;
    }
private:
    const Chains &queries_, &targets_;
    const Settings& s_;
    std::unique_ptr<Aligner> aligner_;
    std::unique_ptr<Beside> leaving_;
};

// Notes the number of failed pairs beside "file", so that later calls know it too.
// False if the unit must wait for another try: parts can't redo a unit once others build on it, so they try again before it counts as done.
bool note_faults(const std::string& file, size_t count, const Settings& s) {
    const bool again = is_file(file + ".faults") && read_file(file + ".faults") != "0";
    Output note(file + ".faults", !s.work.empty());
    note.write(std::to_string(count));
    note.finish();
    return !count || again || s.parts == 1;
}

// Removes the units in which pairs failed, so that they are done again. True if there were any.
bool reopen_faulty(const std::vector<std::string>& files, const Settings& s) {
    bool any = false;
    if (s.parts == 1) for (const std::string& f : files) if (is_file(f + ".faults") && read_file(f + ".faults") != "0") any |= ::unlink(f.c_str()) == 0;
    return any;
}

size_t tell_faults(size_t count, const Settings& s) {
    if (count) say("ERROR: " + count_of(count, "pair") + " could not be aligned; the column \"aligned\" of such a row holds \"-\"" +
                   (s.work.empty() ? "" : s.table ? "; to try them again, remove the table and call again without --part" : "; a further call without --part tries them again"));
    return count;
}

size_t count_faults(const std::vector<std::string>& files, const Settings& s) {
    size_t count = 0;
    for (const std::string& f : files) if (is_file(f + ".faults")) count += size_t(std::atol(read_file(f + ".faults").c_str()));
    return tell_faults(count, s);
}

TableRow unaligned(size_t query, const Hit& h) {
    TableRow row;
    row.owner = uint32_t(query); row.partner = h.target; row.score = h.score; row.own = h.own; row.z = NOT_ALIGNED;
    return row;
}

// The hits of all queries, if the rest of the work needs no files: there is no --work, and they lie in one block or number at most "most".
bool all_hits(const Search& search, size_t most, bool one_block_will_do, const Settings& s, Hits& hits) {
    if (!s.work.empty() || s.table) return false;
    size_t count = 0;
    for (size_t b = 0; b < search.blocks().size(); ++b) {
        Hits more = search.hits(b);
        for (const std::vector<Hit>& list : more.lists) count += list.size();
        if (count > most && !(one_block_will_do && search.blocks().size() == 1)) { hits = {}; return false; }
        std::move(more.lists.begin(), more.lists.end(), std::back_inserter(hits.lists));
        std::move(more.files.begin(), more.files.end(), std::back_inserter(hits.files));
    }
    return true;
}

// Aligns the hits of the queries in "order" and writes their lines, a lot of queries at a time. hits.lists[0] are those of the query "first". all: no others will follow.
template <class Out>
size_t write_hits(const Search& search, const Hits& hits, size_t first, const std::vector<uint32_t>& order, const Chains& queries, const Chains& targets, AlignStage& stage, bool all,
                  Candidates& candidates, const Settings& s, Out& out) {
    size_t faults = 0;
    Links searched, company;
    Ways ways{&searched, &company, nullptr, false, std::vector<uint32_t>(queries.size())};
    if (const Range some{first, first + hits.lists.size()}; s.adjust) {
        const std::string file = stage.links_file();
        links_of_hits(Output(file, false), some, hits.lists, SIZE_MAX, targets, s.threads);
        searched.take(some, file);
        company = search.company(some);
        for (const uint32_t q : order) ways.twin[q] = twin_of(q, hits.lists[q - first], queries, targets);
    }
    for (size_t k = 0; k < order.size();) {
        std::vector<TableRow> rows;
        std::vector<Shown> lines;
        for (; k < order.size() && rows.size() < MOST_ROWS; ++k) for (const Hit& h : hits.lists[order[k] - first]) rows.push_back(unaligned(order[k], h));
        faults += stage.align(rows, all && k == order.size(), s.adjust ? &ways : nullptr);
        candidates.wait();
        for (size_t r = 0; r < rows.size();) {
            const size_t from = lines.size();
            for (const uint32_t query = rows[r].owner; r < rows.size() && rows[r].owner == query; ++r) lines.push_back({&rows[r]});
            select_and_sort(lines, from, s);
        }
        write_lines(lines, queries, targets, s, out);
    }
    return faults;
}

size_t queries_against_targets(const Chains& queries, const Chains& targets, EarlyCalls early, const std::string& out, Work& work, const Settings& s) {
    const Engines engines(s.engines);
    Search search(queries, targets, s, engines, work.lasts() ? work.path() : "");
    AlignStage stage(queries, targets, s);
    if (!search_stage(search, queries, targets, out, s, [&] { stage.begin("", std::move(early)); })) return 0;
    const Clock began = Clock::now();
    Candidates candidates(search, s);
    const std::vector<uint32_t> order = by_name(queries);
    if (Hits hits; all_hits(search, MOST_HITS, true, s, hits)) {
        Sheet table(out, queries, targets, s);
        const size_t faults = write_hits(search, hits, 0, order, queries, targets, stage, true, candidates, s, table);
        table.finish();
        report_time(s, "alignment", began);
        return tell_faults(faults, s);
    }
    candidates.wait();
    const std::string folder = folder_for(work.path(), "rows", output_options(s));
    std::vector<std::string> files;
    for (const Range& b : search.blocks()) files.push_back(folder + "/" + queries.id(b.from));
    reopen_faulty(files, s);
    const size_t missing = share(files, s, [&](size_t b) {
        const Range block = search.blocks()[b];
        std::vector<uint32_t> some;
        for (const uint32_t q : order) if (q >= block.from && q < block.to) some.push_back(q);
        Output file(files[b], work.lasts());
        if (note_faults(files[b], write_hits(search, search.hits(b), block.from, some, queries, targets, stage, false, candidates, s, file), s)) file.finish();
    });
    report_time(s, "alignment", began);
    if (missing) { say_missing(missing, "block", s); return 0; }
    write_output(files, queries, targets, out, s);
    return count_faults(files, s);
}

// Aligns each query with every target. The rows have no score; they are ranked by Z and name.
size_t queries_against_all(const Chains& queries, const Chains& targets, EarlyCalls early, const std::string& out, Settings s) {
    constexpr size_t LOT = 200000;   // targets at a time
    s.sort = Sort::score;            // the order is made here
    say("alignment of " + count_of(queries.size(), "query") + " with each of " + count_of(targets.size(), "target") + "; there is no score, hits are ranked by z");
    AlignStage stage(queries, targets, s);
    stage.begin("", std::move(early));
    Sheet table(out, queries, targets, s);
    Progress progress("aligning", queries.size() * targets.size(), "pairs");
    size_t faults = 0;
    const std::vector<uint32_t> order = by_name(queries);
    const size_t together = std::max<size_t>(1, LOT / targets.size());   // queries
    for (size_t first = 0; first < order.size(); first += together) {
        const size_t last = std::min(order.size(), first + together);
        std::vector<TableRow> kept;
        for (size_t from = 0; from < targets.size(); from += LOT) {
            std::vector<TableRow> rows;
            std::vector<Shown> lines;
            for (size_t q = first; q < last; ++q)
                for (size_t t = from; t < std::min(targets.size(), from + LOT); ++t) rows.push_back(unaligned(order[q], {uint32_t(t), NO_SCORE, TableRow::NO_OWN}));
            faults += stage.align(rows, false);
            progress.add(rows.size());
            for (const TableRow& row : rows) lines.push_back({&row});
            select_and_sort(lines, 0, s);
            for (const Shown& line : lines) kept.push_back(std::move(rows[size_t(line.row - rows.data())]));
        }
        std::sort(kept.begin(), kept.end(), [&](const TableRow& a, const TableRow& b) {
            return a.owner != b.owner ? queries.name(a.owner) < queries.name(b.owner) : a.z != b.z ? a.z > b.z : targets.name(a.partner) < targets.name(b.partner);
        });
        std::vector<Shown> lines;
        for (size_t k = 0, count = 0; k < kept.size(); ++k)
            if ((count = k && kept[k - 1].owner == kept[k].owner ? count + 1 : 1) <= max_hits(s)) lines.push_back({&kept[k]});
        write_lines(lines, queries, targets, s, table);
    }
    table.finish();
    return tell_faults(faults, s);
}

// Stored rows by query, score and name, each query's cut to --max-hits if "cut" is set. name(k): what puts chains into the order of their names.
template <class Name>
std::vector<Shown> best_rows(const std::vector<TableRow>& rows, bool cut, Name name, const Settings& s) {
    std::vector<Shown> lines;
    for (const TableRow& row : rows) lines.push_back({&row});
    std::sort(lines.begin(), lines.end(), [&](const Shown& x, const Shown& y) {
        const TableRow &a = *x.row, &b = *y.row;
        return a.owner != b.owner ? a.owner < b.owner : a.score != b.score ? a.score > b.score : name(a.partner) < name(b.partner);
    });
    size_t kept = 0;
    for (size_t k = 0, count = 0; k < lines.size(); ++k) {
        count = k && lines[kept - 1].row->owner == lines[k].row->owner ? count + 1 : 1;
        if (!cut || count <= max_hits(s) || lines[k].row->score >= keep_from(s)) lines[kept++] = lines[k];
    }
    lines.resize(kept);
    return lines;
}

// A stored row names its chains by their numbers in the order of keys. place: the place of each number; empty if they are the same, as in one database.
TableRow by_place(TableRow row, const Chains& chains, const std::vector<uint32_t>& place = {}) {
    if (std::max(row.owner, row.partner) >= chains.size()) throw Error("the table names a chain that the database doesn't hold");
    if (!place.empty()) row.owner = place[row.owner], row.partner = place[row.partner];
    return row;
}

// The place of each chain in this order.
std::vector<uint32_t> ranks(const std::vector<uint32_t>& order) {
    std::vector<uint32_t> rank(order.size());
    for (size_t k = 0; k < order.size(); ++k) rank[order[k]] = uint32_t(k);
    return rank;
}

// All against all in memory: a pair is aligned once, with the chain of the lower key first, and shown under each chain that keeps it.
size_t write_pairs(Search& search, std::vector<std::vector<Hit>> hits, const Chains& chains, AlignStage& stage, Candidates& candidates, const std::string& out, const Settings& s) {
    struct End { uint32_t high, hit; };   // a hit, by its running number, under the chain of the lower key
    const size_t n = chains.size();
    std::vector<uint32_t> key(n), first_hit(n + 1), first_end(n + 2);
    for (size_t a = 0; a < n; ++a) { key[a] = chains.key(a); first_hit[a + 1] = first_hit[a] + uint32_t(hits[a].size()); }
    for (size_t a = 0; a < n; ++a) for (const Hit& h : hits[a]) ++first_end[(key[a] < key[h.target] ? a : h.target) + 2];
    std::partial_sum(first_end.begin(), first_end.end(), first_end.begin());
    std::vector<End> ends(first_hit[n]);
    std::vector<const Hit*> hit(first_hit[n]);
    for (uint32_t a = 0, k = 0; a < n; ++a)
        for (const Hit& h : hits[a]) {
            const bool low = key[a] < key[h.target];
            ends[first_end[(low ? a : h.target) + 1]++] = {low ? h.target : a, k};
            hit[k++] = &h;
        }
    std::vector<TableRow> rows;
    std::vector<uint32_t> row_of(ends.size());
    rows.reserve(ends.size());
    for (size_t a = 0; a < n; ++a) {
        std::sort(ends.begin() + first_end[a], ends.begin() + first_end[a + 1], [](End x, End y) { return x.high < y.high; });
        for (size_t k = first_end[a]; k < first_end[a + 1]; ++k) {
            if (k == first_end[a] || ends[k].high != ends[k - 1].high) rows.push_back(unaligned(a, {ends[k].high, hit[ends[k].hit]->score, hit[ends[k].hit]->own}));
            row_of[ends[k].hit] = uint32_t(rows.size() - 1);
        }
    }
    size_t faults;
    if (!s.adjust) {
        faults = stage.align(rows, true);
    } else {
        Links filed;
        const std::string file = stage.links_file();
        links_of_hits(Output(file, false), {0, n}, hits, SIZE_MAX, chains, s.threads);
        filed.take({0, n}, file);
        hits.clear();
        ends = decltype(ends)();
        hit = decltype(hit)();
        if (s.candidates.empty()) search.forget();
        const Ways first{&filed, &filed}, second{&filed, &filed, nullptr, true};
        faults = stage.align(rows, false, &first);
        filed = Links();
        std::vector<uint32_t> first_seen(n + 2), seen(2 * rows.size());   // the rows of each chain
        for (const TableRow& row : rows) ++first_seen[row.owner + 2], ++first_seen[row.partner + 2];
        std::partial_sum(first_seen.begin(), first_seen.end(), first_seen.begin());
        for (uint32_t r = 0; r < rows.size(); ++r) seen[first_seen[rows[r].owner + 1]++] = seen[first_seen[rows[r].partner + 1]++] = r;
        links_of_rows(Output(stage.links_file(), false), {0, n}, [&](size_t a, size_t end, const TakeRow& take) {
            for (; a < end; ++a) for (size_t k = first_seen[a]; k < first_seen[a + 1]; ++k) take(a, rows[seen[k]], rows[seen[k]].owner != a);
        }, SIZE_MAX, chains, s.threads);
        filed.take({0, n}, file);
        faults += stage.align(rows, true, &second);
    }
    candidates.wait();

    const std::vector<uint32_t> order = by_name(chains);
    std::vector<Shown> lines;
    if (s.pairs_once) {
        const std::vector<uint32_t> rank = ranks(order);
        std::vector<Shown> all;
        for (const TableRow& row : rows) all.push_back({&row, rank[row.partner] < rank[row.owner]});
        const auto place = [&](const Shown& l) { return std::tuple(std::min(rank[l.row->owner], rank[l.row->partner]), -int64_t(l.row->score), std::max(rank[l.row->owner], rank[l.row->partner])); };
        std::sort(all.begin(), all.end(), [&](const Shown& x, const Shown& y) { return place(x) < place(y); });
        for (size_t k = 0; k < all.size();) {
            const size_t from = lines.size();
            for (const uint32_t query = std::get<0>(place(all[k])); k < all.size() && std::get<0>(place(all[k])) == query; ++k) lines.push_back(all[k]);
            select_and_sort(lines, from, s);
        }
    } else {
        for (const uint32_t a : order) {
            const size_t from = lines.size();
            for (size_t k = first_hit[a]; k < first_hit[a + 1]; ++k) lines.push_back({&rows[row_of[k]], rows[row_of[k]].owner != a});
            select_and_sort(lines, from, s);
        }
    }
    Sheet table(out, chains, chains, s);
    write_lines(lines, chains, chains, s, table);
    table.finish();
    return faults;
}

// The lines of the chains with these numbers, from a stored table. "rows" keeps what they point to.
std::vector<Shown> stored_lines(const Table& table, KeyRange numbers, const std::vector<uint32_t>& place, const Chains& chains, const std::vector<uint32_t>& rank, const Settings& s,
                                std::vector<std::vector<TableRow>>& rows) {
    constexpr size_t KEYS_AT_ONCE = 256;
    const size_t count = size_t(numbers.last - numbers.first) + 1;
    struct Piece { uint32_t rank; const Shown *from, *to; };   // the lines of one query
    rows.resize((count + KEYS_AT_ONCE - 1) / KEYS_AT_ONCE);
    std::vector<std::vector<Shown>> some(rows.size());
    for_each_run(count, KEYS_AT_ONCE, s.threads, [&](size_t from, size_t to, unsigned) {
        std::vector<TableRow>& mine = rows[from / KEYS_AT_ONCE] = table.rows_of({numbers.first + uint32_t(from), numbers.first + uint32_t(to - 1)});
        for (TableRow& row : mine) row = by_place(std::move(row), chains, place);
        if (s.pairs_once) mine.erase(std::remove_if(mine.begin(), mine.end(), [&](const TableRow& r) { return rank[r.owner] > rank[r.partner]; }), mine.end());
        const std::vector<Shown> best = best_rows(mine, !s.pairs_once, [&](uint32_t k) { return rank[k]; }, s);
        std::vector<Shown>& lines = some[from / KEYS_AT_ONCE];
        for (size_t k = 0; k < best.size();) {
            const size_t first = lines.size();
            for (const uint32_t query = best[k].row->owner; k < best.size() && best[k].row->owner == query; ++k) lines.push_back(best[k]);
            select_and_sort(lines, first, s);
        }
    });
    std::vector<Piece> pieces;
    for (const std::vector<Shown>& lines : some)
        for (const Shown& line : lines) {
            if (&line == lines.data() || line.row->owner != (&line)[-1].row->owner) pieces.push_back({rank[line.row->owner], &line, &line});
            ++pieces.back().to;
        }
    std::sort(pieces.begin(), pieces.end(), [](const Piece& a, const Piece& b) { return a.rank < b.rank; });
    std::vector<Shown> lines;
    for (const Piece& p : pieces) lines.insert(lines.end(), p.from, p.to);
    return lines;
}

// Gives the rows the alignments that the table s.stored holds for them. They are all the pairs whose lower number lies in "group", in rising order.
void take_stored(KeyRange group, const Chains& chains, std::vector<TableRow>& rows, const Settings& s) {
    constexpr size_t KEYS_AT_ONCE = 64;
    const Table table(s.stored);
    const bool by_key = table.first_format();
    const auto first_row = [&](size_t owner) { return std::partition_point(rows.begin(), rows.end(), [&](const TableRow& r) { return r.owner < owner; }); };
    for_each_run(size_t(group.last - group.first) + 1, KEYS_AT_ONCE, s.threads, [&](size_t from, size_t to, unsigned) {
        const uint32_t first = group.first + uint32_t(from), last = group.first + uint32_t(to - 1);
        std::vector<TableRow> stored = table.rows_of(by_key ? KeyRange{chains.key(first), chains.key(last)} : KeyRange{first, last}, true);
        if (by_key) for (TableRow& r : stored) r.owner = uint32_t(chains.find_key(r.owner)), r.partner = uint32_t(chains.find_key(r.partner));
        std::sort(stored.begin(), stored.end(), [](const TableRow& a, const TableRow& b) { return std::tie(a.owner, a.partner) < std::tie(b.owner, b.partner); });
        const auto begin = first_row(first), end = first_row(last + size_t(1));
        const auto fits = [](const TableRow& a, const TableRow& b) { return std::tie(a.owner, a.partner, a.score, a.own) == std::tie(b.owner, b.partner, b.score, b.own); };
        if (!std::equal(begin, end, stored.begin(), stored.end(), fits)) throw Error(s.lines + " doesn't hold the hits of " + s.stored + "; give the lines of the search that made the table");
        for (size_t k = 0; k < stored.size(); ++k) {
            TableRow& row = begin[long(k)];
            row.z = stored[k].z; row.blocks.swap(stored[k].blocks); row.whole.swap(stored[k].whole); row.has_whole = stored[k].has_whole;
        }
    });
}

// Each pair is aligned once, even if both chains list the other. With --work or --table, or if they are too many for the memory, the pairs are collected
// and aligned in groups, by the lower of their two keys, and stored as a table, from which the output is made.
size_t each_against_each(const Chains& chains, const std::string& out, Work& place, const Settings& s) {
    const size_t group = std::clamp<size_t>(MOST_ROWS / max_hits(s), 1000, 24000);   // chains
    std::vector<KeyRange> groups;
    for (size_t k = 0; k < chains.size(); k += group) groups.push_back({uint32_t(k), uint32_t(std::min(chains.size(), k + group) - 1)});

    const Engines engines(s.engines);
    Search search(chains, chains, s, engines, place.lasts() ? place.path() : "");
    AlignStage stage(chains, chains, s);
    const std::string options = std::to_string(max_hits(s)) + " " + std::to_string(least_score(s)) + " " + (s.whole ? "whole" : "-") + " " + (s.plddt_filter ? "on " : "off ") + std::to_string(keep_from(s)) + (s.adjust ? " adjusted\n" : "\n") + search.plan_text();
    const bool written = s.table && is_file(out + "/options");   // by another part
    if (written && read_file(out + "/options") != options) throw Error(out + " holds another table; give a new folder for the table");
    if (!search_stage(search, chains, chains, out, s, [&] { stage.begin(groups.size() > 1 && !s.search_only ? place.path() + "/packs" : ""); })) return 0;

    const Clock began = Clock::now();
    Candidates candidates(search, s);
    if (Hits hits; all_hits(search, MOST_ROWS, false, s, hits)) {
        const size_t faults = write_pairs(search, std::move(hits.lists), chains, stage, candidates, out, s);
        report_time(s, "alignment", began);
        return tell_faults(faults, s);
    }
    candidates.wait();
    const std::string& work = place.path();
    // The table numbers the chains in the order of their keys, so that gaps between keys cost nothing.
    std::vector<uint32_t> by_key(chains.size());
    std::iota(by_key.begin(), by_key.end(), 0u);
    if (chains.databases() > 1) std::sort(by_key.begin(), by_key.end(), [&](uint32_t a, uint32_t b) { return chains.key(a) < chains.key(b); });
    const std::vector<uint32_t> number = ranks(by_key);
    struct Found { uint32_t low, high; int32_t score, own; };   // numbers
    const auto before = [](const Found& a, const Found& b) { return std::tie(a.low, a.high) < std::tie(b.low, b.high); };
    const std::string table = folder_for(work, "table", std::to_string(max_hits(s)) + char('0' + s.whole + 2 * s.search_only + 4 * s.adjust));
    const std::string first = s.adjust ? table + "/first" : table;   // the table of the first pass
    const auto write = [&](const std::string& path, View text) { Output file(path, place.lasts()); file.write(text); file.finish(); };
    const bool cut = s.adjust && max_hits(s) != SIZE_MAX;   // a pair may then stand among the hits of its higher chain alone
    std::vector<std::string> hit_files, part_files, link_files, second_files, row_files;
    for (const Range& b : search.blocks()) hit_files.push_back(table + "/" + chains.id(b.from) + ".hits");
    size_t missing = share(hit_files, s, [&](size_t b) {
        std::vector<Found> found;
        size_t query = search.blocks()[b].from;
        const Hits hits = search.hits(b);
        std::vector<std::vector<Hit>> back(cut ? chains.size() : 0);
        for (const std::vector<Hit>& list : hits.lists) {
            const uint32_t one = number[query];
            for (const Hit& h : list) {
                found.push_back({std::min(one, number[h.target]), std::max(one, number[h.target]), h.score, h.own});
                if (cut && number[h.target] < one) back[h.target].push_back({uint32_t(query), h.score, h.own, !h.turned, h.start});
            }
            ++query;
        }
        std::sort(found.begin(), found.end(), before);
        if (s.adjust) {
            links_of_hits(Output(hit_files[b] + ".links", place.lasts()), search.blocks()[b], hits.lists, SIZE_MAX, chains, s.threads);
            links_of_hits(Output(hit_files[b] + ".first", place.lasts()), search.blocks()[b], hits.lists, links::ASKED, chains, s.threads);
            links_of_hits(Output(hit_files[b] + ".back", place.lasts()), {0, back.size()}, back, SIZE_MAX, chains, s.threads);
        }
        write(hit_files[b], {reinterpret_cast<const char*>(found.data()), found.size() * sizeof(Found)});
    });
    if (missing) { say_missing(missing, "block", s); return 0; }

    Links searched, strongest, back;
    for (size_t b = 0; b < hit_files.size() && s.adjust; ++b) {
        searched.take(search.blocks()[b], hit_files[b] + ".links");
        strongest.take(search.blocks()[b], hit_files[b] + ".first");
        back.take({0, chains.size()}, hit_files[b] + ".back", search.blocks()[b]);
    }
    const auto store = [&](std::vector<TableRow>& rows, size_t g, const std::string& folder) {
        TablePartWriter writer(folder, key_text(groups[g].first), groups[g], {groups[g].first, groups.back().last}, place.lasts());
        for (TableRow& row : rows) { row.owner = number[row.owner]; row.partner = number[row.partner]; writer.add(std::move(row)); }
        rows = {};
        write(folder + "/" + key_text(groups[g].first) + ".part", writer.finish(s.threads).line());
    };
    const auto list_parts = [&](const std::vector<std::string>& files, const std::string& folder) {
        std::string parts;
        for (const std::string& f : files) parts += read_file(f);
        write_parts_list(folder, parts, place.lasts());
    };
    make_folder(first);
    for (const KeyRange& g : groups) {
        part_files.push_back(first + "/" + key_text(g.first) + ".part");
        link_files.push_back(first + "/" + key_text(g.first) + ".links");
        if (s.adjust) second_files.push_back(table + "/" + key_text(g.first) + ".part");
    }
    const bool again = !written && reopen_faulty(part_files, s);
    for (size_t g = 0; again && g < second_files.size(); ++g) for (const std::string* f : {&link_files[g], &second_files[g]}) ::unlink(f->c_str());
    if (again || (!written && reopen_faulty(second_files, s)))
        for (const std::string& name : list_folder(work)) if (starts_with(name, "rows.")) remove_all(work + "/" + name);
    missing = share(part_files, s, [&](size_t g) {
        std::vector<Found> found;
        for (const std::string& f : hit_files) {
            const Mapped file(f);
            if (file.text().size() % sizeof(Found)) throw Error(f + " is damaged; remove it");
            const Found *begin = reinterpret_cast<const Found*>(file.text().data()), *end = begin + file.text().size() / sizeof(Found);
            found.insert(found.end(), std::lower_bound(begin, end, Found{groups[g].first, 0, 0, 0}, before), std::upper_bound(begin, end, Found{groups[g].last, UINT32_MAX, 0, 0}, before));
        }
        std::sort(found.begin(), found.end(), before);
        std::vector<TableRow> rows;
        for (size_t k = 0; k < found.size(); ++k) {
            if (k && !before(found[k - 1], found[k])) continue;
            rows.push_back(by_place(unaligned(found[k].low, {found[k].high, found[k].score, found[k].own}), chains, by_key));
        }
        found = {};
        if (!s.stored.empty()) take_stored(groups[g], chains, rows, s);
        const Ways ways{&searched, &strongest, &back};
        if (note_faults(part_files[g], stage.align(rows, false, s.adjust ? &ways : nullptr), s)) store(rows, g, first);
    });
    if (!missing) list_parts(part_files, first);
    if (!missing && s.adjust) {
        const Table made(first);
        const auto numbers = [&](size_t g) { return Range{groups[g].first, groups[g].last + size_t(1)}; };
        // Files the links of the chains of a group. lower: gets the rows in which they have the lower number.
        const auto file_links = [&](Output&& file, size_t g, size_t most, std::vector<TableRow>* lower) {
            std::mutex lock;
            links_of_rows(std::move(file), numbers(g), [&](size_t from, size_t to, const TakeRow& take) {
                std::vector<TableRow> rows = made.rows_of({uint32_t(from), uint32_t(to - 1)});
                for (TableRow& row : rows) { const size_t k = row.owner; take(k, row = by_place(std::move(row), chains, by_key), false); }
                const std::lock_guard<std::mutex> hold(lock);
                for (TableRow& row : rows) if (lower && number[row.owner] < number[row.partner]) lower->push_back(std::move(row));
            }, most, chains, s.threads);
        };
        share_or_help(link_files, s, [&](size_t g) { file_links(Output(link_files[g], place.lasts()), g, links::ASKED, nullptr); });
        Links partners(&number);
        for (size_t g = 0; g < groups.size(); ++g) partners.take(numbers(g), link_files[g]);
        missing = share(second_files, s, [&](size_t g) {
            std::vector<TableRow> rows;
            Links owners(&number);
            const std::string file = stage.links_file();
            file_links(Output(file, false), g, SIZE_MAX, &rows);
            owners.take(numbers(g), file);
            const Ways ways{&owners, &partners, nullptr, true};
            if (note_faults(second_files[g], stage.align(rows, false, &ways), s)) store(rows, g, table);
        });
        if (!missing) list_parts(second_files, table);
        part_files.insert(part_files.end(), second_files.begin(), second_files.end());
    }
    report_time(s, "alignment", began);
    if (missing) { say_missing(missing, "group", s); return 0; }

    if (written) { say(out + " is complete"); return count_faults(part_files, s); }
    if (s.table) {
        TempFolder draft(std::filesystem::absolute(out + "/").lexically_normal().parent_path().parent_path().string());
        const auto copy = [&](const std::string& from, const std::string& name) { std::filesystem::copy_file(from + "/" + name, draft.path() + "/" + name); };
        for (const char* name : {"VERSION", "chains.tsv", "index", "backbone"}) copy(chains.database(0).folder(), name);
        for (const KeyRange& g : groups) for (const char* end : {".lo", ".hi", ".idx"}) copy(table, key_text(g.first) + end);
        copy(table, "parts.tsv");
        write_file(draft.path() + "/options", options);
        try { draft.keep_as(out); }
        catch (const Error&) { if (!is_file(out + "/options") || read_file(out + "/options") != options) throw; }   // else another part was quicker
        say("the table of " + count_of(chains.size(), "chain") + " is in " + out + "; read it with: via-align lookup " + out + " " + std::string(chains.name(0)));
        return count_faults(part_files, s);
    }
    const std::string folder = folder_for(work, "rows", output_options(s));
    for (const KeyRange& g : groups) row_files.push_back(folder + "/" + key_text(g.first));
    const std::vector<uint32_t> rank = ranks(by_name(chains));
    missing = share(row_files, s, [&](size_t g) {
        std::vector<std::vector<TableRow>> rows;
        const std::vector<Shown> lines = stored_lines(Table(table), groups[g], by_key, chains, rank, s, rows);
        Output file(row_files[g], place.lasts());
        write_lines(lines, chains, chains, s, file);
        file.finish();
    });
    if (missing) { say_missing(missing, "group", s); return 0; }
    write_output(row_files, chains, chains, out, s);
    return count_faults(part_files, s);
}

// The chain of this name, or the only one named NAME_CHAIN.
size_t find_chain(const Database& db, View name) {
    if (const size_t k = db.find_name(name); k != Database::NONE) return k;
    const std::string start = std::string(name) + "_";
    size_t low = 0, high = db.size();
    while (low < high) { const size_t mid = (low + high) / 2; if (db.name(db.by_name(mid)) < start) low = mid + 1; else high = mid; }
    const auto fits = [&](size_t rank) { return rank < db.size() && starts_with(db.name(db.by_name(rank)), start); };
    if (!fits(low) || fits(low + 1)) return Database::NONE;
    const std::vector<View> cells = split_at(db.line(db.by_name(low)), '\t');
    return cells.size() > 3 && cells[3] == db.name(db.by_name(low)).substr(start.size()) ? db.by_name(low) : Database::NONE;
}

// The file "options" tells how a table was made: --max-hits, --min-score in units of 0.00001, --whole, --plddt-filter, --keep-from (if it is there), and "adjusted" if the step was on.
struct Made { size_t most = 0; int least = 0, keep = INT32_MAX; bool whole, filter; std::string text; };
Made how_made(const std::string& folder) {
    if (!is_file(folder + "/parts.tsv") || !is_file(folder + "/options")) throw Error(folder + " is not a table (make one with allvsall --table)");
    Made m;
    char whole[8] = {}, filter[4] = "on";
    m.text = read_file(folder + "/options");
    if (std::sscanf(m.text.c_str(), "%zu %d %7s %3[onf]%*[ ]%d", &m.most, &m.least, whole, filter, &m.keep) < 3) throw Error(folder + "/options is damaged");
    m.whole = whole[0] != '-';
    m.filter = filter[1] == 'n';
    return m;
}

struct Pair { uint32_t query, target; };

// unknown: the lines for the pairs with query UINT32_MAX, in their order.
size_t align_pairs(const Chains& queries, const Chains& targets, AlignStage& stage, const std::vector<Pair>& pairs, const std::vector<std::string>& unknown, const std::string& out, const Settings& s) {
    Sheet table(out, queries, targets, s, false);
    constexpr size_t LOT = 1000000;
    size_t failed = unknown.size();
    for (size_t from = 0, lost = 0; from < pairs.size(); from += LOT) {
        const size_t to = std::min(pairs.size(), from + LOT);
        std::vector<TableRow> rows;
        for (size_t k = from; k < to; ++k) if (pairs[k].query != UINT32_MAX) rows.push_back(unaligned(pairs[k].query, {pairs[k].target, NO_SCORE, TableRow::NO_OWN}));
        failed += stage.align(rows, to == pairs.size());
        std::vector<Shown> lines;
        for (size_t k = from, r = 0; k < to; ++k) lines.push_back(pairs[k].query != UINT32_MAX ? Shown{&rows[r++]} : Shown{nullptr, false, unknown[lost++]});
        write_lines(lines, queries, targets, s, table);
    }
    table.finish();
    return failed;
}
}  // namespace

size_t search(const std::vector<std::string>& queries, const std::string& target, const std::string& out, const Settings& s) {
    if (!s.exhaustive && queries.size() == 1 && (is_file(target) || is_folder(target)) && (is_file(queries[0]) || is_folder(queries[0])) && absolute(queries[0]) == absolute(target)) {
        Settings both = s;
        if (s.kind == Kind::automatic) both.kind = s.target_kind;
        else if (s.target_kind != Kind::automatic && s.target_kind != s.kind) throw Error("query and target are the same input, so --query-kind and --target-kind must agree");
        return all_vs_all(queries, out, both);
    }
    check_output(out, s);
    Work work(s);
    size_t failed = 0;
    EarlyCalls early;
    const Chains q(as_databases(queries, work, "queries", s, s.kind, failed), "q");
    early.start(q.database(0), s);
    const Chains t(as_databases({target}, work, "targets", s, s.target_kind, failed, true));
    return failed + (s.exhaustive ? queries_against_all(q, t, std::move(early), out, s) : queries_against_targets(q, t, std::move(early), out, work, s));
}

size_t all_vs_all(const std::vector<std::string>& inputs, const std::string& out, const Settings& s) {
    check_output(out, s);
    if (s.table && out == "-") throw Error("--table needs a folder to write to; give it with -o");
    if (s.table && (s.search_only || s.pairs_once || s.asks_for_z_order() || s.alignment || s.residues || s.matrix || !s.superpose.empty() || std::isfinite(s.min_z)))
        throw Error("--table stores all aligned pairs; give --min-z, --sort, --alignment, --residues, --matrix and --superpose to lookup");
    if (s.table && (is_file(out) || (is_folder(out) && !list_folder(out).empty() && (s.work.empty() || !is_file(out + "/options"))))) throw Error(out + " exists; give a new folder for the table");
    Work work(s);
    size_t failed = 0;
    const Chains chains(as_databases(inputs, work, "chains", s, s.kind, failed, true));
    if (!s.max_hits && chains.size() > 100000) say("note: all hits of all chains are kept, which takes much memory and time on so many chains; --max-hits sets a limit");
    if (s.table && chains.databases() > 1) throw Error("--table takes one database");
    return failed + each_against_each(chains, out, work, s);
}

size_t align_two(const std::vector<std::string>& a, const std::string& b, const std::string& out, const Settings& s) {
    check_output(out, s);
    Work work(s);
    size_t failed = 0;
    EarlyCalls early;
    // DB:NAME is one chain of a database; anything else is read as structures, and all its chains are taken.
    const auto side = [&](const std::vector<std::string>& all, const char* label, Kind kind, std::vector<uint32_t>& chosen) {
        const std::string& given = all[0];
        const size_t colon = given.rfind(':');
        const bool named = all.size() == 1 && colon != std::string::npos && Database::is_one(given.substr(0, colon));
        Chains chains(as_databases(named ? std::vector<std::string>{given.substr(0, colon)} : all, work, label, s, kind, failed), label);
        if (named) {
            const size_t k = chains.find_name(View(given).substr(colon + 1));
            if (k == Database::NONE) throw Error(given.substr(0, colon) + " holds no chain named " + given.substr(colon + 1));
            chosen.push_back(uint32_t(k));
        } else {
            if (chains.databases() > 1) throw Error("align takes one database a side");
            early.start(chains.database(0), s);
            for (size_t rank = 0; rank < chains.size(); ++rank) chosen.push_back(uint32_t(chains.database(0).by_name(rank)));
        }
        return chains;
    };
    std::vector<uint32_t> from_a, from_b;
    const Chains q = side(a, "q", s.kind, from_a), t = side({b}, "t", s.target_kind, from_b);
    std::vector<Pair> pairs;
    for (uint32_t i : from_a) for (uint32_t j : from_b) pairs.push_back({i, j});
    AlignStage stage(q, t, s);
    stage.begin("", std::move(early));
    return failed + align_pairs(q, t, stage, pairs, {}, out, s);
}

size_t align_list(const std::vector<std::string>& inputs, const std::string& out, const Settings& s) {
    check_output(out, s);
    Work work(s);
    size_t failed = 0;
    const bool two = inputs.size() > 1;
    const Chains q(as_databases({inputs[0]}, work, "queries", s, s.kind, failed), two ? "q" : "");
    const Chains second(two ? as_databases({inputs[1]}, work, "targets", s, s.target_kind, failed) : Databases());
    const Chains& t = two ? second : q;
    AlignStage stage(q, t, s);
    stage.begin();
    std::vector<Pair> pairs;
    std::set<std::string> told;
    std::vector<std::string> unknown;   // the rows of pairs with a name that isn't there
    for_each_line(s.pairs, [&](View line) {
        line = trim(line);
        if (line.empty() || line[0] == '#') return;
        const View a = line.substr(0, line.find_first_of(" \t")), rest = trim(line.substr(a.size())), b = rest.substr(0, rest.find_first_of(" \t"));
        if (b.empty()) throw Error(s.pairs + " has a line with one name alone: " + std::string(a.substr(0, 80)));
        if (pairs.empty() && a == "query" && b == "target") return;
        const size_t i = find_chain(q.database(0), a), j = find_chain(t.database(0), b);
        if (i != Database::NONE && j != Database::NONE) { pairs.push_back({uint32_t(i), uint32_t(j)}); return; }
        if (const std::string name(i == Database::NONE ? a : b); told.insert(name).second) say("ERROR: " + s.pairs + ": there is no chain named " + name);
        pairs.push_back({UINT32_MAX, 0});
        const std::string head = header(s);
        std::string cells = std::string(a) + "\t" + std::string(b);
        for (char& c : cells) if (c != '\t' && is_control(c)) c = '?';
        for (long k = std::count(head.begin(), head.end(), '\t') - 1; k > 0; --k) cells += "\t-";
        unknown.push_back(cells + "\n");
    });
    return failed + align_pairs(q, t, stage, pairs, unknown, out, s);
}

size_t adjust(const std::string& db, const std::string& table, const std::string& lines, const std::string& out, Settings s) {
    const auto [most, least, keep, whole, filter, text] = how_made(table);
    if (!Database::is_one(db) || Database(db).content() != Database(table).content()) throw Error(table + " wasn't made from the database " + db);
    if (text.find(" adjusted\n") != std::string::npos) throw Error(table + " is adjusted already; give a table made with --adjust off");
    if (!s.adjust) throw Error("adjust can't run while VIA_ALIGN_ADJUST is off; unset it");
    if (!is_file(lines) && !is_folder(lines)) throw Error(lines + " was not found");
    if (const size_t at = text.find(", first block "); at != std::string::npos && !s.block_size) s.block_size = std::strtoul(text.c_str() + at + 14, nullptr, 10);
    s.max_hits = most == SIZE_MAX ? 0 : most;
    s.min_score = least / 1e5;
    if (keep != INT32_MAX) s.keep_from = keep / 1e5;
    s.whole = whole; s.plddt_filter = filter; s.table = true; s.stored = table; s.lines = lines;
    return all_vs_all({db}, out, s);
}

size_t lookup(const std::string& folder, std::vector<std::string> names, Settings s) {
    const auto [most, least, keep, whole, filter, text] = how_made(folder);
    if (!s.superpose.empty() && !s.max_hits && !s.keep_from && most > SUPERPOSED_HITS) {
        s.max_hits = SUPERPOSED_HITS;
        say("note: with --superpose the best " + std::to_string(SUPERPOSED_HITS) + " hits of each chain are kept; give --max-hits for more");
    }
    if (!s.keep_from && !s.max_hits && keep != INT32_MAX) s.keep_from = keep / 1e5;
    if (!s.max_hits) s.max_hits = most == SIZE_MAX ? 0 : most;
    if (!s.min_score) s.min_score = least / 1e5;
    if (max_hits(s) > most || least_score(s) < least || (keep_from(s) < keep && most != SIZE_MAX))
        throw Error(folder + " was made with a lower --max-hits, or a higher --min-score or --keep-from (see its file \"options\"); it can't give more");
    if (s.whole && !whole) throw Error(folder + " was made without --whole");
    if (!s.superpose.empty() && !is_file(folder + "/atoms")) throw Error("--superpose needs the database's file \"atoms\"; copy or link it into " + folder);
    const Chains chains({folder});
    const Table table(folder);
    if (table.first_format()) {
        std::vector<uint32_t> keys(chains.size());
        for (size_t k = 0; k < keys.size(); ++k) keys[k] = chains.key(k);
        if (!table.whole(keys)) throw Error(folder + "/parts.tsv is incomplete; make or fetch the table again");
    }
    if (!s.chain_list.empty()) for (std::string& name : read_names(s.chain_list)) names.push_back(std::move(name));
    check_output(s.out, s);
    if (s.verify) say(folder + " is whole: " + count_of(table.verify(s.threads), "pair"));
    if (names.empty()) return 0;
    Sheet out(s.out, chains, chains, s, false);
    std::vector<View> unlisted;
    size_t failed = 0;
    constexpr size_t LOT = 1000;   // names at a time
    for (size_t from = 0; from < names.size(); from += LOT) {
        struct Asked { size_t chain; std::vector<TableRow> rows; std::vector<Shown> best; };
        std::vector<Asked> asked(std::min(LOT, names.size() - from));
        for_each_parallel(asked.size(), s.threads, [&](size_t i, unsigned) {
            Asked& a = asked[i];
            if ((a.chain = chains.find_name(names[from + i])) == Database::NONE) return;
            const uint32_t number = table.first_format() ? chains.key(a.chain) : uint32_t(a.chain);
            if (!table.holds(number)) throw Error(folder + "/parts.tsv doesn't fit the list of chains; make or fetch the table again");
            for (TableRow& stored : table.rows_of({number, number})) {
                if (stored.score < least_score(s)) continue;
                if (table.first_format()) stored.owner = uint32_t(a.chain), stored.partner = uint32_t(chains.find_key(stored.partner));
                a.rows.push_back(by_place(std::move(stored), chains));
            }
            a.best = best_rows(a.rows, true, [&](uint32_t k) { return chains.name(k); }, s);
            if (s.whole && table.first_format()) for (const Shown& line : a.best) {
                TableRow& row = a.rows[size_t(line.row - a.rows.data())];
                const uint32_t partner = std::exchange(row.partner, chains.key(row.partner));
                row.owner = number;
                table.add_whole(row);
                row.owner = uint32_t(a.chain), row.partner = partner;
            }
        });
        std::vector<Shown> lines;
        for (size_t i = 0; i < asked.size(); ++i) {
            const std::vector<Shown>& best = asked[i].best;
            if (asked[i].chain == Database::NONE) { say("ERROR: " + folder + " holds no chain named " + names[from + i]); ++failed; }
            if (const long faults = std::count_if(best.begin(), best.end(), [](const Shown& l) { return l.row->z == TableRow::FAULT; })) {
                say("ERROR: " + count_of(size_t(faults), "pair") + " of " + names[from + i] + " could not be aligned when the table was made");
                failed += size_t(faults);
            }
            const size_t first = lines.size();
            lines.insert(lines.end(), best.begin(), best.end());
            select_and_sort(lines, first, s);
            if (lines.size() == first && asked[i].chain != Database::NONE) unlisted.push_back(names[from + i]);
        }
        write_lines(lines, chains, chains, s, out);
    }
    out.finish();
    tell_no_hits(unlisted, s);
    return failed;
}

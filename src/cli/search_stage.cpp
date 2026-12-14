// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "search_stage.hpp"
#include "ways.hpp"
#include "mkdssp.hpp"
#include "../search/handed.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <map>
#include <numeric>
#include <set>
#include <utility>
#include <unistd.h>

namespace {
using View = std::string_view;

const char SETTING[] = "mid";              // the engine's level of effort
constexpr double MIN_SCORE = -2;           // default of --min-score
constexpr size_t MAX_HITS = 0;             // default of --max-hits: no limit
constexpr size_t BLOCK = 17850;            // most chains in a block, unless --block-size says otherwise
constexpr size_t INDEX_QUERIES = 200;      // most queries for which the index is quicker than reading all targets
constexpr size_t CHAINS_A_THREAD = 4000;   // a query of an index of one part gets a further thread for so many chains
constexpr size_t INDEX_PART = 35700;       // most chains in a part of the index
constexpr uint32_t MOST_RESIDUES = 65000;  // of a chain, that the engine reads
constexpr uint64_t RUN_MEMORY = 3300000000;    // bytes set aside for a run on two blocks
constexpr uint64_t PART_MEMORY = 1800000000;   // and for asking one part of an index, with the part itself
constexpr uint64_t ASKING_MEMORY = 400000000;  // the same without the part,
constexpr uint64_t ASKING_RESIDUE = 500000;    // plus this for each residue of the query
constexpr size_t GROUP_QUERIES = 4, GROUP_RESIDUES = 1000;   // from either on, reading a large index whole is quicker than reading the pieces that the queries need
// Checksums of other builds of the search engine that make the same index.
// Drop them when the index changes.
const char* const SEARCH_BEFORE[] = {"4123107018-4143404", "3984019157-4145958", "3113592728-4068890"};
constexpr size_t MOST_HELD = size_t(1) << 29;  // bytes of lists in memory; further lists go to temporary files
constexpr size_t MANY_LINES = 20000;           // from which lines are sorted and written on several threads
constexpr int32_t STUB = INT32_MIN;            // Line::score of a line that shows a short matching core and has no full alignment

// Blocks of "size" chains, or, with size 0, of equal size and at most "most". No block spans two databases.
std::vector<Range> cut_blocks(const Chains& c, size_t size, size_t most) {
    std::vector<Range> blocks;
    for (size_t d = 0; d < c.databases(); ++d) {
        if (!c.database(d).size()) throw Error("an input holds no chains, so it can't be searched or indexed");
        const size_t n = c.database(d).size(), count = (n + most - 1) / most, step = size ? size : (n + count - 1) / count;
        for (size_t from = 0; from < n; from += step) blocks.push_back({c.first_of(d) + from, c.first_of(d) + std::min(n, from + step)});
    }
    return blocks;
}

std::string number_text(double v) { char text[32]; std::snprintf(text, sizeof text, "%g", v); return text; }

// The start of an index's .done file: the database, the parts and the search engine that it belongs to.
// found: what such a file holds now. If an engine of SEARCH_BEFORE wrote it, its start stands.
std::string index_owner(const Database& db, const std::vector<std::string>& parts, const Engines& engines, View found) {
    const auto by = [&](View engine) {
        uint64_t sum = hash_text(engine, db.content());
        for (const std::string& name : parts) sum = hash_text(name, sum);
        return std::to_string(sum) + ", ";
    };
    for (const char* engine : SEARCH_BEFORE) if (starts_with(found, by(engine))) return by(engine);
    return by(split_at(engines.sources(), ' ')[0]);
}

std::string index_folder(const std::string& db, const Settings& s) { return db + (s.plddt_filter ? "/search-index" : "/search-index-unfiltered"); }

std::string how_to_remove(const std::string& index) { return "remove it (rm -r '" + index + "' '" + index + "'.*)"; }
std::string how_to_remake(const std::string& index, const Settings& s) { return how_to_remove(index) + " and run via-align createindex " + (s.plddt_filter ? "" : "--plddt-filter off ") + "again"; }

// The engine's lines on its stages: name, CPU seconds, seconds on the clock, items.
void tell_times(View report) { for (const View line : split_at(report, '\n')) if (starts_with(line, "#")) say(std::string(line)); }

// How many runs go side by side.
unsigned abreast(size_t runs, unsigned threads, uint64_t fit) { return unsigned(std::max<uint64_t>(1, std::min<uint64_t>({runs, threads, fit}))); }

// How much longer the engine takes than with the newest AVX-512 sets.
#if defined(__AVX512VBMI__)
constexpr double SLOWER = 1;
#elif defined(__AVX512BW__)
constexpr double SLOWER = 1.5;
#elif defined(__AVX2__)
constexpr double SLOWER = 2;
#elif defined(__aarch64__)
constexpr double SLOWER = 3;
#else
constexpr double SLOWER = 6;
#endif

// Small runs get no more threads than pay for their start: about the root of the work, which grows with the residues in a search
// and with their square in the making of an index. Chains that aren't stored ready for the engine count four times.
void spare_threads(Order& o, bool index, unsigned abreast) {
    double residues = 0;
    for (const Order::Side& side : o.sides) {
        const bool ready = side.set->at(side.range.from).first.has(Database::FRONT);
        for (size_t k = side.range.from; k < side.range.to; ++k) residues += side.set->residues(k) * (ready ? 1 : 4);
    }
    const double work = index ? residues * residues / 3e8 : residues / (5000. * abreast);
    o.threads = unsigned(std::clamp(std::round(std::sqrt(SLOWER * work)), 1., double(o.threads)));
}

// Appends "a-b:n,..." with its two sides swapped.
void turn_blocks(View blocks, std::string& out) {
    if (blocks == "-") { out += blocks; return; }
    const size_t had = out.size();
    out.resize(had + blocks.size());
    char* to = out.data() + had;
    for (const char *p = blocks.data(), *end = p + blocks.size(); p < end;) {
        const char *dash = std::find(p, end, '-'), *colon = std::find(p, end, ':'), *comma = std::find(p, end, ',');
        if (dash > colon || colon >= comma || comma + 1 == end) throw Error("the search stage wrote blocks that can't be read");
        to = std::copy(dash + 1, colon, to);
        *to++ = '-';
        to = std::copy(p, dash, to);
        to = std::copy(colon, p = std::min(comma + 1, end), to);
    }
}

// The number in units of 10^-decimals.
int32_t parse_score(View text, int decimals) {
    const size_t sign = !text.empty() && text[0] == '-', point = text.find('.');
    if (const size_t after = text.size() - point - 1; point > sign && point <= sign + 4 && after && after <= size_t(decimals)) {
        int32_t v = 0;
        bool digits = true;
        for (size_t k = sign; k < text.size(); ++k) if (k != point) { digits &= unsigned(text[k] - '0') < 10; v = 10 * v + (text[k] & 15); }
        for (size_t k = after; k < size_t(decimals); ++k) v *= 10;
        if (digits) return sign ? -v : v;
    }
    double v = 0;
    const auto r = std::from_chars(text.data(), text.data() + text.size(), v);
    if (r.ec != std::errc() || r.ptr != text.data() + text.size() || !(std::fabs(v) < 10000)) throw Error("the search stage wrote a score that can't be read");
    return int32_t(std::lround(v * (decimals == 5 ? 1e5 : 1e4)));
}

View line_at(View text, size_t at) { return text.substr(at, text.find('\n', at) + 1 - at); }

// The chains of a set that some lines name, numbered in the order of their names.
class Names {
public:
    Names(const Chains& set, size_t chains) : set_(set), rank_(chains) {}
    void add(uint32_t chain) { if (!rank_[chain]) { rank_[chain] = 1; named_.emplace_back(set_.name(chain), chain); } }
    void sort() { std::sort(named_.begin(), named_.end()); for (size_t k = 0; k < named_.size(); ++k) rank_[named_[k].second] = uint32_t(k + 1); }
    void clear() { for (const auto& n : named_) rank_[n.second] = 0; named_.clear(); }
    size_t size() const { return named_.size(); }
    uint32_t rank(uint32_t chain) const { return rank_[chain] - 1; }
    View name(uint32_t rank) const { return named_[rank].first; }
private:
    const Chains& set_;
    std::vector<uint32_t> rank_;   // 0: not named
    std::vector<std::pair<View, uint32_t>> named_;
};
}  // namespace

static int32_t score_units(double x) { return int32_t(std::ceil(std::clamp(x * 1e5, -2e9, 2e9) - 1e-6)); }
int32_t least_score(const Settings& s) { return score_units(s.min_score.value_or(MIN_SCORE)); }
int32_t keep_from(const Settings& s) { return s.keep_from ? score_units(*s.keep_from) : INT32_MAX; }

size_t max_hits(const Settings& s) { return s.max_hits.value_or(MAX_HITS) ? s.max_hits.value_or(MAX_HITS) : SIZE_MAX; }

Search::Search(const Chains& queries, const Chains& targets, const Settings& s, const Engines& engines, const std::string& work)
    : queries_(queries), targets_(targets), same_(&queries == &targets), lasting_(!s.work.empty()), named_(is_file(s.lines)), s_(s) {
    plan(engines);
    if (named_) given_ = Mapped(s.lines);
    if (!lasting_ && !s.table) return;
    // A work folder serves one search: the same chains, blocks, options and programs.
    uint64_t sum = 0;
    for (const Chains* c : {&queries_, &targets_}) for (size_t d = 0; d < c->databases(); ++d) sum = hash_text(std::to_string(c->database(d).fingerprint()), sum);
    for (const auto* blocks : {&query_blocks_, &target_blocks_}) for (const Range& r : *blocks) sum = hash_text(std::to_string(r.from) + "-" + std::to_string(r.to), sum);
    for (const Chains* c : {&queries_, &targets_}) for (size_t d = 0; d < c->databases(); ++d) sum = hash_text(read_file(c->database(d).folder() + "/VERSION"), sum);
    for (const std::string& file : {engines.folder + "/options.txt", engines.folder + "/presets/quick.txt", index_ + ".done"})
        if (file != ".done" && is_file(file)) sum = hash_text(read_file(file), sum);
    sum = hash_text(engines.sources(), sum);
    if (!s.stored.empty()) sum = hash_text(read_file(s.stored + "/options") + read_file(s.stored + "/parts.tsv") + absolute(s.lines), sum);
    bool needs_dssp = false;
    for (const Chains* c : {&queries_, &targets_}) for (size_t d = 0; d < c->databases(); ++d) needs_dssp |= c->database(d).needs_dssp(0);
    if (!s.search_only && needs_dssp) sum = hash_text(Dssp(s).version(), sum);
    plan_ = std::to_string(sum) + ", min-score " + std::to_string(least_score(s)) + ", max-hits " + (s.candidates.empty() ? std::to_string(max_hits(s)) : "all") + ", keep-from " + std::to_string(keep_from(s)) +
            ", plddt-filter " + (s.plddt_filter ? "on" : "off") + ", first block " + std::to_string(query_blocks_[0].to) +
            (linking() ? ", links among " + std::to_string(max_hits(s)) : "") + ", sources " + engines.sources() + "\n";
    if (!lasting_) return;
    make_folder(lists_ = work + "/lists");
    if (!claim(work + "/plan", plan_)) throw Error(work + " holds the work of a search with other chains, options or programs; give another folder with --work");
}

void Search::plan(const Engines& engines) {
    const auto add = [&](size_t a, size_t b, How how) {
        runs_.push_back({a, b, how, query_blocks_[a], queries_.id(query_blocks_[a].from) + "-" + targets_.id(target_blocks_[b].from)});
    };
    if (same_) {
        query_blocks_ = target_blocks_ = cut_blocks(targets_, s_.block_size, BLOCK);
        for (size_t a = 0; a < query_blocks_.size(); ++a)
            for (size_t b = a; b < query_blocks_.size(); ++b) add(a, b, a == b ? How::alone : How::two_folders);
    } else if (index_ = index_folder(targets_.database(0).folder(), s_); targets_.databases() == 1 && !targets_.database(0).in_memory() && is_file(index_ + ".done") && queries_.size() <= INDEX_QUERIES) {
        const std::vector<std::string> parts = list_folder(index_);
        const std::string made = read_file(index_ + ".done");
        if (!starts_with(made, index_owner(targets_.database(0), parts, engines, made)))
            throw Error(index_ + " is incomplete, or belongs to another database or version; " + how_to_remake(index_, s_));
        for (const std::string& part : parts) if (!is_file(index_ + "/" + part)) throw Error(index_ + "/" + part + " isn't a regular file; " + how_to_remake(index_, s_));
        index_part_ = parts.size() == 1 ? index_ + "/" + parts[0] : index_;
        plan_reading(parts, ends_with(made, "neighbours none\n"));
        if (s_.block_size) say("note: --block-size is not used, because the index is searched");
        query_blocks_ = cut_blocks(queries_, 0, BLOCK);
        for (size_t a = 0; a < query_blocks_.size(); ++a)   // one query a run, so that its hits don't depend on the other queries
            for (size_t k = query_blocks_[a].from; k < query_blocks_[a].to; ++k) runs_.push_back({a, 0, How::index, {k, k + 1}, queries_.id(k) + "-index"});
    } else {
        index_.clear();
        query_blocks_ = cut_blocks(queries_, s_.block_size, BLOCK);
        target_blocks_ = cut_blocks(targets_, s_.block_size, BLOCK);
        const bool one_set = !s_.block_size && query_blocks_.size() == 1 && target_blocks_.size() == 1 && queries_.size() + targets_.size() <= BLOCK;
        for (size_t a = 0; a < query_blocks_.size(); ++a)
            for (size_t b = 0; b < target_blocks_.size(); ++b) add(a, b, one_set ? How::joined : How::two_folders);
    }
    if (s_.runs.empty()) return;
    std::map<std::string, Run> all;
    for (Run& r : runs_) all.emplace(r.name, std::move(r));
    runs_.clear();
    for (const std::string& name : read_names(s_.runs)) {
        const auto at = all.find(name);
        if (at == all.end()) throw Error(s_.runs + " names " + name + ", which is no run of this search or is named twice");
        runs_.push_back(std::move(at->second));
        all.erase(at);
    }
}

// Chooses how the index is read. No hit depends on it. each_alone: the answer of a part owes nothing to the other parts.
void Search::plan_reading(const std::vector<std::string>& parts, bool each_alone) {
    uint64_t all = 0, largest = 1;
    for (const std::string& part : parts) {
        std::error_code none;
        const uint64_t bytes = std::filesystem::file_size(index_ + "/" + part, none);
        if (!none) { all += bytes; largest = std::max(largest, bytes); }
    }
    memory_ = free_memory();
    std::set<std::string> cold;
    bool cached = true;
    for (size_t k = 0; k < parts.size() && all > memory_ / 2; ++k) {
        const Cached found = is_cached(index_ + "/" + parts[k]);
        cached &= found == Cached::yes;
        if (found == Cached::no) cold.insert(index_ + "/" + parts[k]);
    }
    const bool large = all > memory_ / 2 && (!cached || given_memory());
    size_t residues = 0;
    for (size_t k = 0; k < queries_.size(); ++k) residues += queries_.residues(k);
    if (large && (s_.slow_disk || queries_.size() >= GROUP_QUERIES || residues >= GROUP_RESIDUES) && parts.size() > 1 && each_alone && !lasting_) {
        // Two groups lie in memory at a time. A group holds enough parts to keep the threads busy.
        const size_t most = std::max<uint64_t>(1, memory_ / 4 / largest);
        if (all > memory_ / 5 * 4) to_forget_ = cold;
        if (make_groups(parts, std::min(most, std::max<size_t>(2, 2 * s_.threads / queries_.size())))) return;
    }
    if ((ahead_ = large && !s_.slow_disk)) return;
    fetching_ = std::make_unique<Beside>([this, parts, room = memory_ / 4]() mutable {
        for (const std::string& part : parts) room -= search_fetch((index_ + "/" + part).c_str(), room, fetched_);
    });
}

// False if the temporary folder takes no links.
bool Search::make_groups(const std::vector<std::string>& parts, size_t size) {
    links_ = std::make_unique<TempFolder>(TempFolder::parent(s_.tmp));
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string folder = links_->path() + "/" + std::to_string(k / size);
        if (k % size == 0) { groups_.emplace_back(); make_folder(folder); }
        if (::symlink(groups_.back().emplace_back(index_ + "/" + parts[k]).c_str(), (folder + "/" + parts[k]).c_str()) == 0) continue;
        groups_.clear();
        links_.reset();
        return false;
    }
    group_ended_.resize(groups_.size());
    return true;
}

// Reads each group while the one before is being asked.
void Search::fetch_groups() {
    constexpr unsigned READERS = 4;
    const struct Release { std::atomic<size_t>& read; ~Release() { read = SIZE_MAX; } } release{groups_read_};   // no step waits after a fault
    reading_ = true;
    for (size_t g = 0; g < groups_.size() && !fetched_; groups_read_ = ++g) {
        while (g > groups_done_ + 1 && !fetched_) ::usleep(2000);
        if (g > 1) for (const std::string& part : groups_[g - 2]) if (to_forget_.count(part)) forget_file(part);
        for_each_parallel(groups_[g].size(), READERS, [&](size_t k, unsigned) { search_fetch(groups_[g][k].c_str(), SIZE_MAX, fetched_); });
    }
}

Order Search::order(const Step& step, const std::string& out, unsigned threads) const {
    const Run& run = *step.run;
    Order o;
    o.sides.push_back({&queries_, run.queries});
    if (run.how == How::two_folders || run.how == How::joined) o.sides.push_back({&targets_, target_blocks_[run.b]});
    o.joined = run.how == How::joined;
    o.threads = threads;
    o.brief = !lasting_;
    o.timed = s_.verbose;
    o.full = !lasting_ && s_.candidates.empty() && out == "-";
    if (run.how == How::index) {   // a query to an index keeps the engine's caps, which make it quick
        o.argv = {"db-query", SETTING, links_ ? links_->path() + "/" + std::to_string(step.group) : index_part_, "-", out};
        if (ahead_) o.env.push_back("SS_AHEAD=1");
    } else {
        o.argv = {SETTING, "-", out};
        o.env.push_back("SS_CAP=off");
        // The family score is never under the own score less 1, so a sum of x needs a family score of (x - 1) / 2; 0.01 allows for rounding.
        if (const double x = least_score(s_) / 1e5; x >= -12) o.env.push_back("SS_FROM_SCORE=" + std::to_string((x - 1) / 2 - 0.01));
    }
    if (linking()) { o.among = among(step); o.links = run.how == How::index ? links::VOTING : links::ASKED; o.listed = s_.keep_from ? SIZE_MAX : max_hits(s_); o.listed_from = float(least_score(s_) / 1e5); }
    if (s_.slow_disk) o.env.push_back("SS_IN_ORDER=1");
    if (!s_.plddt_filter) o.env.push_back("SS_MASK=off");
    return o;
}

// Lists keep only the lines that can be among the hits, unless all lines are asked for.
bool Search::thinned() const { return max_hits(s_) != SIZE_MAX && s_.candidates.empty(); }

// Calls take(line, its text) for each line between a query and a target. A line holds two chains, the blocks, the family score and the pair's own score;
// hits are ranked by the sum of the two scores. Returns the number of all lines, or SIZE_MAX if one can't be read.
template <class F>
size_t Search::parse(const Run& run, View text, F take) const {
    size_t count = 0;
    for (size_t at = 0, end; at < text.size(); at = end + 1, ++count) {
        if ((end = text.find('\n', at)) == View::npos) return SIZE_MAX;
        const View line = text.substr(at, end - at);
        const size_t second = line.find('\t') + 1, third = line.find('\t', second) + 1, fifth = line.rfind('\t') + 1, fourth = line.rfind('\t', fifth - 2) + 1;
        if (!second || !third || fourth <= third || line.find('\t', third) + 1 != fourth) return SIZE_MAX;
        const View a = line.substr(0, second - 1), b = line.substr(second, third - second - 1);
        if (a == b) return SIZE_MAX;
        const auto find = [&](const Chains& set, View id) { return named_ ? set.find_name(id) : set.find_id(id); };
        size_t q = find(queries_, a), t = q == Database::NONE ? q : find(targets_, b);
        const bool turned = t == Database::NONE;
        if (turned) { q = find(queries_, b); t = find(targets_, a); }
        if (q == Database::NONE || t == Database::NONE) {
            if (run.how == How::joined) continue;   // a line between two queries
            throw Error((!s_.stored.empty() ? s_.lines : lasting_ ? list(run) + ".tsv" : "the search stage") + " names a chain that the databases don't hold");
        }
        const bool stub = starts_with(line.substr(fifth), "stub");
        const int32_t own = stub ? 0 : parse_score(line.substr(fifth), 4);
        take(Line{uint32_t(q), uint32_t(t), stub ? STUB : parse_score(line.substr(fourth, fifth - fourth - 1), 5) + 10 * own, own, at + third, turned}, text.substr(at, end + 1 - at));
    }
    return count;
}

void Search::begin(Run& run) {
    run.filed = lasting_ || held_ > MOST_HELD || (links_ && !s_.candidates.empty());
    if (!tmp_ && (linking() || (run.filed && lists_.empty()))) tmp_ = std::make_unique<TempFolder>(TempFolder::parent(s_.tmp));
    if (tmp_ && lists_.empty()) lists_ = tmp_->path();
    if (run.filed) run.file = std::make_unique<Output>(list(run) + ".tsv", lasting_);
}

void Search::take(Run& run, View text) {
    if (run.filed && !thinned()) {
        run.file->write(text);
        run.count += size_t(std::count(text.begin(), text.end(), '\n'));
        return;
    }
    const bool all = !s_.candidates.empty();
    const int32_t least = least_score(s_);
    const size_t had = run.list.text.size();
    if (all) run.list.text += text;
    const size_t count = parse(run, text, [&](Line line, View whole) {
        if (all) { line.at += had; }
        else if (line.score == STUB || line.score < least) { return; }
        else if (run.filed) { line.at += run.list.text.size() - size_t(whole.data() - text.data()); run.list.text += whole; }
        else if (s_.adjust) { const size_t at = line.at; line.at = run.list.text.size(); run.list.text.append(text.substr(at, text.find('\t', at) - at)) += '\n'; }
        run.list.lines.push_back(line);
    });
    if (count == SIZE_MAX) throw Error("the search stage wrote a line that can't be read");
}

// Keeps the lines that can be among the best hits of a query, or reach --keep-from.
void Search::thin(const Run& run, std::vector<Line>& lines) const {
    const size_t most = max_hits(s_);
    if (lines.size() <= most) return;
    const Range a = run.queries, b = same_ ? target_blocks_[run.b] : Range{0, 0};
    const auto place = [&](size_t k) {
        if (k >= a.from && k < a.to) return k - a.from;
        if (k >= b.from && k < b.to) return a.to - a.from + k - b.from;
        throw Error("the search stage names a chain that it wasn't given");
    };
    std::vector<size_t> first(a.to - a.from + b.to - b.from + 2);
    for (const Line& l : lines) { ++first[place(l.query) + 2]; if (same_) ++first[place(l.target) + 2]; }
    if (*std::max_element(first.begin(), first.end()) <= most) return;
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::vector<int32_t> scores(first.back()), bar(first.size() - 2, INT32_MIN);
    for (const Line& l : lines) { scores[first[place(l.query) + 1]++] = l.score; if (same_) scores[first[place(l.target) + 1]++] = l.score; }
    for (size_t k = 0; k < bar.size(); ++k) {
        if (first[k + 1] - first[k] <= most) continue;
        const auto from = scores.begin() + long(first[k]);
        std::nth_element(from, from + long(most - 1), scores.begin() + long(first[k + 1]), std::greater<>());
        bar[k] = from[long(most - 1)];
    }
    const int32_t keep = keep_from(s_);
    lines.erase(std::remove_if(lines.begin(), lines.end(), [&](const Line& l) { return l.score < keep && l.score < bar[place(l.query)] && (!same_ || l.score < bar[place(l.target)]); }), lines.end());
}

void Search::done(Run& run, const SearchRuns::Ended& ended) {
    const Status status(ended.report);
    const bool last = ++run.ended == run.steps;
    if (!run.filed && s_.adjust && s_.candidates.empty()) {   // the text shrinks to the blocks of the lines that are left
        std::string kept;
        size_t size = 0;
        for (const Line& l : run.list.lines) size += line_at(run.list.text, l.at).size();
        kept.reserve(size);
        for (Line& l : run.list.lines) { const View blocks = line_at(run.list.text, l.at); l.at = kept.size(); kept += blocks; }
        run.list.text = std::move(kept);
    }
    if (!lasting_)   // a run keeps one line "run": that of a step that was cut short, else of the last
        for (const View line : split_at(ended.report, '\n'))
            if (starts_with(line, "run\t") ? (last || status.run != "whole") && ("\n" + run.report).find("\nrun\t") == std::string::npos :
                starts_with(line, "note\tmask\t") || (starts_with(line, "left\t") && line.find("\twide\t") != View::npos)) run.report.append(line) += '\n';
    if (s_.verbose) tell_times(ended.report);
    if (!last) return;
    if (!run.filed) {
        held_ += run.list.lines.capacity() * sizeof(Line) + run.list.text.capacity();
        run.count = run.list.lines.size();
    } else {
        if (lasting_) { Output report(list(run) + ".status"); report.write(ended.report); report.finish(); }
        for (const Line& l : run.list.lines) run.file->write(line_at(run.list.text, run.list.text.rfind('\n', l.at) + 1));
        run.count += run.list.lines.size();
        run.file->finish();
        run.file.reset();
        run.list = {};
    }
    if (lasting_) {
        char used[96];
        std::snprintf(used, sizeof used, "\t%.2f\t%.2f\t%ld\t%zu\t", ended.used.cpu_seconds, ended.seconds, ended.used.peak_kb, run.count);
        Output done(list(run) + ".done");
        done.write(run.name + "\t" + status.run + "\t" + status.share + used + (status.limits.empty() ? "-" : status.limits) + "\t" + plan_);
        done.finish();
    }
    if (!s_.verbose) return;
    say("search run " + run.name + ": " + count_of(run.count, "line") + (run.steps > 1 ? "" : ", " + number_text(ended.seconds) + " s, " + status.share + " of the planned work done"));
}

void Search::start() {
    if (std::exchange(begun_, true)) return;
    for (size_t k = 0; k < runs_.size() && s_.stored.empty(); ++k) {
        if (lasting_ && is_file(list(runs_[k]) + ".done")) continue;
        if (k % s_.parts == s_.part - 1) due_.push_back({&runs_[k], 0}); else ++others_;
    }
    if (due_.empty()) return;
    const size_t runs = due_.size();
    uint64_t longest = 0;
    for (const Step& step : due_) { step.run->steps = std::max<size_t>(1, groups_.size()); longest = std::max<uint64_t>(longest, queries_.residues(step.run->queries.from)); }
    for (size_t g = 1; g < groups_.size(); ++g) for (size_t k = 0; k < runs; ++k) due_.push_back({due_[k].run, g});
    const uint64_t fit = ahead_ || links_ ? memory_ / 2 / std::min(PART_MEMORY, ASKING_MEMORY + ASKING_RESIDUE * longest) :
                         !index_.empty() ? memory_ / PART_MEMORY : runs == 1 ? 1 : free_memory() / RUN_MEMORY;
    const unsigned threads = ahead_ && index_part_ == index_ ? 2 * s_.threads : s_.threads;   // half of them wait for the disk
    side_by_side_ = abreast(runs, threads, fit);
    each_ = index_.empty() ? std::max(1u, threads / side_by_side_) : abreast(threads / side_by_side_, threads, fit / side_by_side_);   // a query asks a part on each thread
    if (!index_.empty() && index_part_ != index_) each_ = unsigned(std::min<size_t>(each_, 1 + targets_.size() / CHAINS_A_THREAD));
    tight_ = due_.size() > side_by_side_ && side_by_side_ >= fit;
    if (!index_.empty() && index_part_ == index_) answers_ = std::make_unique<TempFolder>(TempFolder::parent(s_.tmp));
    if (s_.verbose && (ahead_ || links_))
        say("the index is larger than half of the free memory; " + (ahead_ ? "each query reads the pieces that it needs" : "it is read once, in " + count_of(groups_.size(), "group") + " of parts"));
    if (links_) fetching_ = std::make_unique<Beside>([this] { fetch_groups(); });
    start_more(false);
}

// wait: if nothing runs, until the group of the next step has been read.
void Search::start_more(bool wait) {
    for (; started_ < due_.size() && children_.running() < side_by_side_; ++started_) {
        const Step& step = due_[started_];
        for (int naps = 0; links_ && step.group >= groups_read_; ++naps) {
            if (!wait || children_.running()) return;
            if (!reading_ && naps > 2500) groups_read_ = SIZE_MAX;   // no thread has begun to read in 5 s
            stop_if_interrupted();
            ::usleep(2000);
        }
        Run& r = *step.run;
        if (!step.group) begin(r);
        Order o = order(step, answers_ ? answer(step) : "-", each_);
        if (index_.empty()) spare_threads(o, false, side_by_side_);
        if (!answers_) o.take = [this, &r](View lines) { take(r, lines); };
        children_.start(started_, std::move(o));
    }
}

size_t Search::run() {
    start();
    if (due_.empty()) return others_;
    constexpr double QUIET = 30;   // seconds between two lines on the progress
    const char* things = index_.empty() || links_ ? "steps" : "queries";
    Progress progress("searching", due_.size() > 1 ? due_.size() : 0, things);
    double told = Clock::now().wall;
    const auto next = [&] {
        try { return children_.next(lasting_ || tight_ || s_.verbose); }
        catch (const Error& e) {
            const View said = e.what();
            if (index_.empty() || (said.find("build it anew") == View::npos && said.find("no whole database") == View::npos)) throw;
            for (const std::string& part : list_folder(index_))
                if (::access((index_ + "/" + part).c_str(), R_OK) != 0) throw Error(index_ + "/" + part + " can't be read: " + std::strerror(errno));
            throw Error(index_ + " is damaged; " + how_to_remake(index_, s_));
        }
    };
    for (size_t n = 1; n <= due_.size(); ++n) {
        start_more(true);
        const SearchRuns::Ended ended = next();
        const Step& step = due_[ended.tag];
        if (links_) for (++group_ended_[step.group]; groups_done_ < groups_.size() && group_ended_[groups_done_] == due_.size() / groups_.size();) ++groups_done_;
        start_more(false);
        Run& r = *step.run;
        if (answers_) { const std::string file = answer(step); take(r, Mapped(file).text()); ::unlink(file.c_str()); }
        if (thinned()) thin(r, r.list.lines);
        if (linking()) {
            std::vector<uint32_t> left;   // each part of an index hands over links for its own best hits
            for (size_t k = 0; thinned() && k < r.list.lines.size(); ++k) left.push_back(r.list.lines[k].target);
            const std::string file = among(step);
            links_among(Output(list(r) + ".links", lasting_, r.ended > 0), is_file(file) ? Mapped(file).text() : View(), targets_, thinned() ? &left : nullptr);
            ::unlink(file.c_str());
        }
        done(r, ended);
        progress.add();
        if (due_.size() == 1 || n * 20 / due_.size() == (n - 1) * 20 / due_.size()) continue;
        if (const double now = Clock::now().wall; s_.verbose || now - told >= QUIET) {
            say("search: " + std::to_string(n) + " of " + std::to_string(due_.size()) + " " + things + " done");
            told = now;
        }
    }
    answers_.reset();
    fetched_ = true;
    return lasting_ ? size_t(std::count_if(runs_.begin(), runs_.end(), [&](const Run& r) { return !is_file(list(r) + ".done"); })) : 0;
}

// Calls use(lines, text) with the list of a run. Returns the file that holds the text, if it isn't in memory.
template <class F>
Mapped Search::read(const Run& run, F use) const {
    if (!run.filed) { use(run.list.lines, View(run.list.text)); return {}; }
    Mapped file = named_ ? Mapped() : Mapped(s_.stored.empty() ? list(run) + ".tsv" : s_.lines + "/" + run.name + ".tsv");
    const View text = named_ ? lines_of_run(run) : file.text();
    std::vector<Line> lines;
    const size_t count = parse(run, text, [&](const Line& line, View) { lines.push_back(line); });
    if (!s_.stored.empty()) {   // what is missing shows when the hits are held against the table
        if (count == SIZE_MAX) throw Error(s_.lines + " has a line that can't be read; give the --candidates file or the folder \"lists\" as the search wrote it");
    } else if (lasting_) {
        const std::string done = read_file(list(run) + ".done");
        if (const std::vector<View> cell = split_at(done, '\t'); count == SIZE_MAX || cell.size() != 9 || cell[6] != std::to_string(count) || cell[8] != plan_)
            throw Error(list(run) + ".tsv is damaged or was made with other options; remove it and its .done file");
    } else if (count != run.count) {
        throw Error(list(run) + ".tsv was changed while via-align ran");
    }
    use(lines, text);
    return file;
}

// The lines of one run in a file of --candidates, which holds the runs one after the other.
View Search::lines_of_run(const Run& run) const {
    const View text = given_.text();
    const auto line_from = [&](size_t at) { return at ? std::min(text.find('\n', at - 1), text.size() - 1) + 1 : 0; };
    const auto first_of = [&](std::pair<size_t, size_t> blocks) {   // the first line of these blocks or of later ones
        size_t low = 0, high = text.size();
        while (low < high) {
            const size_t mid = (low + high) / 2, at = line_from(mid);
            bool before = false;
            parse(run, line_at(text, at), [&](const Line& l, View) { before = std::pair(std::min(l.query, l.target) / query_blocks_[0].to, std::max(l.query, l.target) / query_blocks_[0].to) < blocks; });
            if (before) low = mid + 1; else high = mid;
        }
        return line_from(low);
    };
    const size_t from = first_of({run.a, run.b});
    return text.substr(from, first_of({run.a, run.b + 1}) - from);
}

void Search::tell_limits() const {
    std::set<std::string> notes;
    size_t cut = 0;
    const auto name = [&](View id) {
        for (const Chains* c : {&queries_, &targets_}) if (const size_t k = c->find_id(id); k != Database::NONE) return std::string(c->name(k));
        return std::string(id);
    };
    for (const Run& r : runs_) {
        if (!s_.stored.empty()) return;
        const std::string report = lasting_ ? read_file(list(r) + ".status") : r.report;
        for (const View line : split_at(report, '\n')) {
            const std::vector<View> cell = split_at(line, '\t');
            if (cell.size() < 3) continue;
            if (cell[0] == "run") cut += cell[1] != "whole";
            else if (cell[0] == "left" && cell[2] == "wide") notes.insert(name(cell[1]) + " spans more than 3,400 Angstrom and gets no hits");
            else if (cell[0] == "note" && cell[1] == "mask" && s_.plddt_filter)
                notes.insert(name(line.substr(line.rfind(' ') + 1)) + ": the B column doesn't look like pLDDT, so the chain was searched in full (this may hold for further models)");
        }
    }
    for (const Chains* c : {&queries_, &targets_})
        for (size_t k = 0; k < c->size() && (c == &queries_ || index_.empty()); ++k) if (c->residues(k) > MOST_RESIDUES) notes.insert("the search read only the first 65,000 residues of " + std::string(c->name(k)));
    constexpr size_t MOST_TOLD = 5;
    size_t told = 0;
    for (const std::string& note : notes) if (s_.verbose || ++told <= MOST_TOLD) say("note: " + note);
    if (told > MOST_TOLD) say("note: " + count_of(told - MOST_TOLD, "further note") + " from the search; --verbose shows all");
    if (!cut) return;
    say(std::string("note: ") + (index_.empty() ? "the search does a limited amount of work for chains with many relatives" : "a search with the index does a limited amount of work for each query") +
        "; this is normal, but some weak hits may be missing");
    if (s_.verbose) say("the limit was reached in " + std::to_string(cut) + " of " + count_of(runs_.size(), "search run"));
}

Hits Search::hits(size_t block) const {
    const Range b = query_blocks_[block];
    const size_t most = max_hits(s_);
    const int32_t least = least_score(s_), keep = keep_from(s_);
    Hits found{std::vector<std::vector<Hit>>(b.to - b.from), {}};
    std::vector<std::vector<Hit>>& lists = found.lists;
    const auto better = [&](const Hit& x, const Hit& y) { return x.score != y.score ? x.score > y.score : targets_.name(x.target) < targets_.name(y.target); };
    const auto cut = [&](std::vector<Hit>& list) {
        if (list.size() <= most) return;
        std::nth_element(list.begin(), list.begin() + long(most), list.end(), better);
        list.erase(std::remove_if(list.begin() + long(most), list.end(), [&](const Hit& h) { return h.score < keep; }), list.end());
    };
    std::vector<size_t> more(lists.size()), kept(lists.size());   // kept: the size of each list after its last cut
    size_t all = 0;
    for (const Run& r : runs_) {
        if (r.a != block && !(same_ && r.b == block)) continue;
        Mapped file = read(r, [&](const std::vector<Line>& lines, View text) {
            const auto each_hit = [&](auto offer) {
                for (const Line& l : lines) {
                    if (l.score == STUB || l.score < least) continue;
                    const char* start = s_.adjust ? text.data() + l.at : nullptr;
                    if (l.query >= b.from && l.query < b.to) offer(l.query - b.from, Hit{l.target, l.score, l.own, bool(l.turned), start});
                    if (same_ && l.target >= b.from && l.target < b.to) offer(l.target - b.from, Hit{l.query, l.score, l.own, !l.turned, start});
                }
            };
            each_hit([&](size_t k, const Hit&) { ++more[k]; });
            for (size_t k = r.how == How::index ? r.queries.from - b.from : 0, end = r.how == How::index ? k + 1 : lists.size(); k < end; ++k) lists[k].reserve(lists[k].size() + more[k]);
            each_hit([&](size_t k, const Hit& h) {
                lists[k].push_back(h);
                if (!--more[k] && lists[k].size() / 2 >= std::max(most, kept[k])) { cut(lists[k]); lists[k].shrink_to_fit(); kept[k] = lists[k].size(); }
            });
            all += lines.size();
        });
        if (s_.adjust) found.files.push_back(std::move(file));
    }
    for_each_run(lists.size(), 64, all >= MANY_LINES ? s_.threads : 1, [&](size_t k, size_t end, unsigned) {
        std::vector<uint32_t> seen;
        for (; k < end; ++k) {
            cut(lists[k]);
            std::sort(lists[k].begin(), lists[k].end(), better);
            seen.clear();
            for (const Hit& h : lists[k]) seen.push_back(h.target);
            std::sort(seen.begin(), seen.end());
            if (std::adjacent_find(seen.begin(), seen.end()) != seen.end())
                throw Error("the search stage named a pair twice" + (lasting_ ? "; remove " + lists_ + " and run the command again" : ""));
        }
    });
    return found;
}

Links Search::company(Range queries) const {
    Links found;
    for (const Run& r : runs_)
        if (r.queries.from >= queries.from && r.queries.to <= queries.to) found.take(index_.empty() ? target_blocks_[r.b] : Range{0, targets_.size()}, list(r) + ".links", r.queries);
    return found;
}

// The lines of each run are written in the order of their text.
void Search::write_candidates(const std::string& file) const {
    constexpr size_t AT_ONCE = 2048;   // lines
    Output out(file, false, false, true);
    Names queries(queries_, queries_.size()), others(targets_, same_ ? 0 : targets_.size());
    Names& targets = same_ ? queries : others;
    for (const Run& r : runs_)
        read(r, [&](const std::vector<Line>& lines, View text) {
            for (const Line& l : lines) { queries.add(l.query); targets.add(l.target); }
            queries.sort();
            if (!same_) targets.sort();
            struct Shown { uint32_t query, target; uint64_t at : 63, turned : 1; };   // the chains by their ranks
            const auto shown = [&](const Line& l) {
                const uint32_t q = queries.rank(l.query), t = targets.rank(l.target);
                return same_ && t < q ? Shown{t, q, l.at, !l.turned} : Shown{q, t, l.at, l.turned};
            };
            const auto append = [&](const Shown& x, std::string& to) {
                View rest = line_at(text, x.at);
                to.append(queries.name(x.query)).append(1, '\t').append(targets.name(x.target)).append(1, '\t');
                if (const size_t blocks = rest.find('\t'); x.turned) { turn_blocks(rest.substr(0, blocks), to); rest.remove_prefix(blocks); }
                to += rest;
            };
            std::vector<size_t> first(queries.size() + 2);
            for (const Line& l : lines) ++first[shown(l).query + 2];
            std::partial_sum(first.begin(), first.end(), first.begin());
            std::vector<Shown> all(lines.size());
            for (const Line& l : lines) { const Shown x = shown(l); all[first[x.query + 1]++] = x; }
            const unsigned threads = lines.size() >= MANY_LINES ? s_.threads : 1;
            for_each_run(queries.size(), 64, threads, [&](size_t k, size_t end, unsigned) {
                for (; k < end; ++k)
                    std::sort(all.begin() + long(first[k]), all.begin() + long(first[k + 1]), [&](const Shown& x, const Shown& y) {
                        if (x.target != y.target) return x.target < y.target;
                        std::string a, b;
                        append(x, a); append(y, b);
                        return a < b;
                    });
            });
            for (size_t from = 0, lot = AT_ONCE * 64; from < all.size(); from += lot) {
                const size_t to = std::min(all.size(), from + lot);
                std::vector<std::string> pieces((to - from + AT_ONCE - 1) / AT_ONCE);
                for_each_run(to - from, AT_ONCE, threads, [&](size_t k, size_t end, unsigned) {
                    std::string& piece = pieces[k / AT_ONCE];
                    piece.reserve((end - k) * (text.size() / all.size() + 64));
                    for (; k < end; ++k) append(all[from + k], piece);
                });
                for (const std::string& piece : pieces) out.write(piece);
            }
            queries.clear();
            others.clear();
        });
    out.finish();
}

size_t create_index(const std::string& db, const Settings& s, const Engines& engines) {
    const Chains chains({db});
    const std::string index = index_folder(chains.database(0).folder(), s), drafts = index + ".work";
    const std::vector<Range> parts = cut_blocks(chains, s.block_size, INDEX_PART);
    std::unique_ptr<TempFolder> tmp;
    std::vector<std::string> env;
    if (!s.plddt_filter) env.push_back("SS_MASK=off");
    if (!s.neighbours.empty()) {
        tmp = std::make_unique<TempFolder>(TempFolder::parent(s.tmp));
        Output known(tmp->path() + "/known", false);
        for_each_line(s.neighbours, [&](View line) {
            const std::vector<View> cell = split_at(line, '\t');
            if (cell.size() != 5) throw Error(s.neighbours + " is not a file written by --candidates");
            const size_t a = chains.find_name(cell[0]), b = chains.find_name(cell[1]);
            if (a != Database::NONE && b != Database::NONE) known.write(chains.id(a) + "\t" + chains.id(b) + std::string(line.substr(cell[0].size() + cell[1].size() + 1)) + "\n");
        });
        known.finish();
        env.push_back("SS_KNOWN=" + tmp->path() + "/known");
    }
    std::vector<std::string> names;
    for (const Range& p : parts) names.push_back(chains.id(p.from));
    std::sort(names.begin(), names.end());
    const std::string made = index_owner(chains.database(0), names, engines, is_file(index + ".plan") ? read_file(index + ".plan") : "") + "neighbours " +
                             (s.neighbours.empty() ? "none" : std::to_string(hash_text(Mapped(tmp->path() + "/known").text(), 0))) + "\n";
    const bool durable = parts.size() > 1;   // an index of one part is quickly made again
    if (!claim(index + ".plan", made, durable)) throw Error("an index with other options was begun or made; to make it anew, " + how_to_remove(index));
    make_folder(index);
    if (is_link(drafts)) throw Error(drafts + " is a link; remove it");
    make_folder(drafts);
    size_t missing = 0;
    for (size_t k = 0; k < parts.size(); ++k) {
        const std::string name = chains.id(parts[k].from), draft = drafts + "/" + name;
        if (k % s.parts != s.part - 1 || is_file(index + "/" + name)) continue;
        if (parts.size() > 1) say("indexing part " + std::to_string(k + 1) + " of " + std::to_string(parts.size()));
        ::unlink(draft.c_str());   // it may be a link
        SearchRuns engine;
        Order o{{{&chains, parts[k]}}, false, {"db-build", SETTING, "-", draft}, env, s.threads, true, s.verbose, false, {}, 0, 0, 0, {}};
        spare_threads(o, true, 1);
        engine.start(0, std::move(o));
        tell_times(engine.next(false).report);
        rename_file(draft, index + "/" + name, durable);
    }
    for (const Range& p : parts) missing += !is_file(index + "/" + chains.id(p.from));
    if (missing) return missing;
    ::rmdir(drafts.c_str());
    Output done(index + ".done", durable);
    done.write(made);
    done.finish();
    return 0;
}

std::string search_version() { return search_version_word(); }

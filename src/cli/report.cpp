// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "report.hpp"
#include "geometry.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstring>
#include <mutex>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {
using View = std::string_view;

// A chain on one side of a row.
struct Side : Trace {
    View name;
    Side() = default;
    Side(const Chains& set, size_t k) : Trace(set.trace(k)), name(set.name(k)) {
    }
    size_t size() const { return letters.size(); }
    Point point(size_t k) const { return {ca[k][0] / 1000.0, ca[k][1] / 1000.0, ca[k][2] / 1000.0}; }
};

// These write at "p", where the caller has made room, and return the end.
char* put(char* p, View text) { std::memcpy(p, text.data(), text.size()); return p + text.size(); }
char* put(char* p, char c, View text) { *p = c; return put(p + 1, text); }
char* put_whole(char* p, uint64_t v) { return std::to_chars(p, p + 20, v).ptr; }
char* put_fixed(char* p, int32_t v, int unit) {   // v / unit, where unit is a power of ten
    const uint32_t size = v < 0 ? 0u - uint32_t(v) : uint32_t(v);
    if (v < 0) *p++ = '-';
    p = put_whole(p, size / uint32_t(unit));
    *p++ = '.';
    for (uint32_t rest = size % uint32_t(unit), step = uint32_t(unit) / 10; step; rest %= step, step /= 10) *p++ = char('0' + rest / step);
    return p;
}
constexpr size_t BLOCK_TEXT = 33;   // most bytes of a block
char* put_blocks(char* p, const std::vector<Block>& blocks, bool turned) {
    for (const Block& b : blocks) {
        p = put_whole(p, turned ? b.partner : b.owner);
        *p++ = '-';
        p = put_whole(p, turned ? b.owner : b.partner);
        *p++ = ':';
        p = put_whole(p, b.length);
        *p++ = ',';
    }
    if (blocks.empty()) { *p = '-'; return p + 1; }
    return p - 1;
}

std::string fixed(int32_t v, int unit) { char text[16]; return {text, put_fixed(text, v, unit)}; }

std::mutex superposed_lock;
size_t superposed = 0;   // files written
std::string last_superposed;
Fit last_fit;

// A PDB file with the query as chain A and the target, moved onto it, as chain B.
void write_superposition(const Chains& queries, size_t q, const Chains& targets, size_t t, const Fit& onto, const std::string& folder) {
    const std::string query(queries.name(q)), target(targets.name(t));
    if ((query + target).find('/') != std::string::npos) throw Error("the name " + query + " or " + target + " can't be part of a file name");
    std::string text = "REMARK   1 CHAIN A: " + query + "\nREMARK   1 CHAIN B: " + target + "\n";
    size_t serial = 0;
    for (const bool second : {false, true}) {
        const auto [db, i] = second ? targets.at(t) : queries.at(q);
        for (const PlainAtom& atom : read_atoms(db.atoms(i))) {
            Point at = {atom.at[0], atom.at[1], atom.at[2]};
            if (second) at = onto.move(at);
            for (double& x : at) x = std::clamp(x, -999.999, 9999.999);
            const std::string name = atom.name.size() < 4 && atom.element.size() < 2 ? " " + atom.name : atom.name;
            char line[128];
            std::snprintf(line, sizeof line, "%-6s%5zu %-4.4s %3.3s %c%4.4s%c   %8.3f%8.3f%8.3f  1.00%6.2f          %2.2s\n", atom.hetero ? "HETATM" : "ATOM",
                          ++serial % 100000, name.c_str(), atom.residue.c_str(), second ? 'B' : 'A',
                          atom.number.c_str() + (atom.number.size() > 4 ? atom.number.size() - 4 : 0), atom.insertion, at[0], at[1], at[2],
                          std::clamp(atom.b, -99.99, 999.99), atom.element.c_str());
            text += line;
        }
        text += "TER\n";
    }
    std::string name = query + "+" + target;
    if (name.size() > 240) name = name.substr(0, 220) + "+" + std::to_string(hash_text(name, 0) % 1000000000);
    name = folder + "/" + name + ".pdb";
    write_file(name, text + "END\n");
    const std::lock_guard<std::mutex> hold(superposed_lock);
    ++superposed;
    last_superposed = name;
    last_fit = onto;
}

// The cells of --matrix: the pairs and RMSD of the fit, the rotation R row by row and the shift t, so that a point x of the target goes to R x + t.
std::string matrix_cells(const Fit& f) {
    const auto text = [](double v, int decimals) {
        char made[48];
        std::snprintf(made, sizeof made, "%.*f", decimals, v);
        return std::string(made[0] == '-' && !made[1 + std::strspn(made + 1, "0.")] ? made + 1 : made);   // no -0.000
    };
    std::string cells = "\t" + std::to_string(f.pairs) + "\t" + text(f.rmsd, 2);
    for (int k = 0; k < 9; ++k) cells += (k ? "," : "\t") + text(f.turn[k / 3][k % 3], 6);
    const Point shift = f.move({0, 0, 0});
    for (size_t d = 0; d < 3; ++d) cells += (d ? "," : "\t") + text(shift[d], 3);
    return cells;
}

bool rising(const TableRow& row) {
    for (size_t k = 1; k < row.blocks.size(); ++k) {
        const Block &a = row.blocks[k - 1], &b = row.blocks[k];
        if (uint64_t(a.owner) + a.length > b.owner || uint64_t(a.partner) + a.length > b.partner) return false;
    }
    return true;
}

// One side of the aligned sequences. What lies between two blocks is not aligned: lower case against a gap, the query's residues first.
char* put_sequence(char* p, const TableRow& row, bool turned, const Side& chain, bool query) {
    size_t own_at = 0, other_at = 0;
    for (const Block& x : row.blocks) {
        const size_t own = (query == turned ? x.partner : x.owner) - 1, other = (query == turned ? x.owner : x.partner) - 1;
        if (&x != row.blocks.data()) {
            const size_t gap = other > other_at ? other - other_at : 0;
            if (!query) p = static_cast<char*>(std::memset(p, '-', gap)) + gap;
            for (; own_at < own; ++own_at) { const char c = chain.letters[own_at]; *p++ = c >= 'A' && c <= 'Z' ? char(c + 32) : c; }
            if (query) p = static_cast<char*>(std::memset(p, '-', gap)) + gap;
        }
        p = put(p, View(chain.letters).substr(own, x.length));
        own_at = own + x.length;
        other_at = other + x.length;
    }
    return p;
}

// Appends the line of a row; a is the query and b the target.
void add_line(const Shown& line, const Side& a, const Side& b, const Chains& queries, const Chains& targets, const Settings& s, std::string& out) {
    constexpr double CORE_REACH = 4.0;   // Angstrom
    const TableRow& row = *line.row;
    const bool turned = line.turned;
    size_t count = 0, same = 0, end_a = 0, end_b = 0;
    for (const Block& x : row.blocks) {
        const size_t i = (turned ? x.partner : x.owner) - 1, j = (turned ? x.owner : x.partner) - 1;
        if (i + x.length > a.size() || j + x.length > b.size()) throw Error("an alignment of " + std::string(a.name) + " doesn't fit its chains");
        const char *u = a.letters.data() + i, *v = b.letters.data() + j;
        for (size_t k = 0; k < x.length; ++k) same += (u[k] == v[k]) & (u[k] != 'X');
        count += x.length;
        end_a = i + x.length;
        end_b = j + x.length;
    }
    const size_t had = out.size(), sequences = s.alignment ? 2 * (count + row.blocks.size() * (a.size() + b.size())) : 0;
    std::string ends[4] = {"-", "-", "-", "-"}, more;   // more: the cells of --residues and --matrix
    if (s.residues)
        for (const Block& x : row.blocks)
            for (size_t k = 0; k < x.length; ++k)
                more.append(more.empty() ? "\t" : ",").append(a.labels[(turned ? x.partner : x.owner) - 1 + k]).append(":").append(b.labels[(turned ? x.owner : x.partner) - 1 + k]);
    if (!count) more = std::string(s.residues ? "\t-" : "") + (s.matrix ? "\t-\t-\t-\t-" : "");
    if (count) {
        ends[0] = a.labels[(turned ? row.blocks[0].partner : row.blocks[0].owner) - 1]; ends[1] = a.labels[end_a - 1];
        ends[2] = b.labels[(turned ? row.blocks[0].owner : row.blocks[0].partner) - 1]; ends[3] = b.labels[end_b - 1];
    }
    out.resize(had + a.name.size() + b.name.size() + ends[0].size() + ends[1].size() + ends[2].size() + ends[3].size() + 256 +
               BLOCK_TEXT * (row.blocks.size() + row.whole.size()) + std::min(sequences, rising(row) ? 2 * (a.size() + b.size()) : sequences));
    char* p = put(put(out.data() + had, a.name), '\t', b.name);
    *p++ = '\t';
    if (row.score == NO_SCORE) *p++ = '-'; else p = put_fixed(p, row.score, 100000);
    if (!count) {
        p = put(p, row.z == NOT_ALIGNED ? "\t-\t-\t-\t-" : "\t-\t0\t-\t-");
    } else {
        *p++ = '\t';
        p = put_fixed(p, row.z, 100);
        *p++ = '\t';
        p = put_whole(p, count);
        *p++ = '\t';
        std::vector<Point> fixed_points, moved;
        fixed_points.reserve(count);
        moved.reserve(count);
        for (const Block& x : row.blocks)
            for (size_t k = 0; k < x.length; ++k) {
                fixed_points.push_back(a.point((turned ? x.partner : x.owner) - 1 + k));
                moved.push_back(b.point((turned ? x.owner : x.partner) - 1 + k));
            }
        p += std::min(std::snprintf(p, 40, "%.2f", fit(fixed_points, moved).rmsd), 39);
        const Fit core = s.matrix || !s.superpose.empty() ? fit_core(fixed_points, moved, CORE_REACH) : Fit();
        if (s.matrix) more += matrix_cells(core);
        if (!s.superpose.empty()) write_superposition(queries, turned ? row.partner : row.owner, targets, turned ? row.owner : row.partner, core, s.superpose);
        *p++ = '\t';
        // Per cent with one decimal. Where the share lies in the middle of two tenths, the rounding is left to printf.
        if (const size_t twice = 2000 * same % (2 * count); twice == count) p += std::snprintf(p, 8, "%.1f", 100.0 * double(same) / double(count));
        else p = put_fixed(p, int32_t(1000 * same / count + (twice > count)), 10);
    }
    *p++ = '\t';
    p = put_whole(p, a.size());
    *p++ = '\t';
    p = put_whole(p, b.size());
    for (View end : ends) p = put(p, '\t', end);
    *p++ = '\t';
    if (count) p = put_blocks(p, row.blocks, turned); else *p++ = '-';
    if (s.whole) { *p++ = '\t'; p = put_blocks(p, row.whole, turned); }
    if (!more.empty()) {
        const size_t at = size_t(p - out.data());
        out.resize(out.size() + more.size());
        p = put(out.data() + at, more);
    }
    if (s.alignment && !count) p = put(p, "\t-\t-");
    if (s.alignment && count) for (const bool query : {true, false}) { *p++ = '\t'; p = put_sequence(p, row, turned, query ? a : b, query); }
    *p++ = '\t';
    if (count && row.score != NO_SCORE) p = put_fixed(p, int32_t(std::clamp<int64_t>(row.score + 1000 * int64_t(row.z), -INT32_MAX, INT32_MAX)), 100000); else *p++ = '-';
    *p++ = '\t';
    if (const size_t longer = std::max(a.size(), b.size()); count) p = put_fixed(p, int32_t((2000 * count + longer) / (2 * longer)), 10); else *p++ = '-';
    *p++ = '\n';
    out.resize(size_t(p - out.data()));
}

constexpr size_t FIRST_ROWS = 20;   // of a table in a file, shown on the screen
std::atomic<size_t> weak_rows{0};   // left out by the default cut of --exhaustive
constexpr size_t SCREEN_ROWS = 50;  // of a query on the screen, unless --max-hits is given

// The title of a chain from the file named in chains.tsv, if that file still holds the chain. Paths in tables and fetched databases come from another machine and are not opened.
std::string stored_title(const Database& db, size_t k) {
    const std::vector<View> cells = split_at(db.line(k), '\t');   // key, name, file, chain
    if (!db.in_memory() && (is_file(db.folder() + "/parts.tsv") || is_file(db.folder() + "/SHA256SUMS"))) return "";
    if (cells.size() < 4 || !is_structure_name(cells[2]) || !is_file(std::string(cells[2]))) return "";
    const View text = read_structure(std::string(cells[2]));
    std::string letters;
    for (const CutChain& c : cut_chains(text, db.predicted(k) ? Kind::predicted : Kind::solved, 2, false, cells[3]).chains) for (const Residue& r : c.backbone) letters += r.letter;
    return letters == db.trace(k).letters ? title_of(text, cells[3]) : "";
}

// Every name gets an entry, "" if there is no title.
std::unordered_map<View, std::string> titles_of(const Chains& set, const std::vector<View>& names, unsigned threads) {
    constexpr size_t MOST = 50;   // files to read
    std::unordered_map<View, std::string> titles;
    std::vector<std::pair<const View, std::string>*> wanted;
    for (const View name : names) if (const auto [at, fresh] = titles.try_emplace(name); fresh && wanted.size() < MOST) wanted.push_back(&*at);
    for_each_parallel(wanted.size(), threads, [&](size_t i, unsigned) {
        try {
            const size_t k = set.find_name(wanted[i]->first);
            if (k == Database::NONE) return;
            const auto [db, place] = set.at(k);
            wanted[i]->second = stored_title(db, place);
        } catch (const std::exception&) {}
    });
    return titles;
}

// One side of an alignment on the screen, handed out in lines with the chain's name and the numbers of the first and the last residue.
class Strand {
public:
    // first: text that begins with the position (from 1) of the first residue. Numbers are shown only if the last residue has the number "last".
    Strand(const Chains& set, View name, View letters, View first, View last) : name_(name), rest_(letters) {
        std::from_chars(first.data(), first.data() + first.size(), at_);
        try {
            const size_t k = set.find_name(name);
            if (k == Database::NONE || !at_--) return;
            labels_ = set.trace(k).labels;
            numbered_ = labels_[at_ + residues(letters) - 1] == last;
        } catch (const Error&) {}
    }
    bool done() const { return rest_.empty(); }
    // The line that goes between the next lines of the two sides, with a bar for each pair of identical residues.
    std::string same_as(const Strand& other, size_t name_width) const {
        std::string bars(name_width + NUMBER + 4, ' ');
        for (size_t k = 0; k < std::min({WRAP, rest_.size(), other.rest_.size()}); ++k) bars += rest_[k] == other.rest_[k] && rest_[k] != 'X' ? '|' : ' ';
        return bars.substr(0, bars.find_last_not_of(' ') + 1) + "\n";
    }
    std::string next_line(size_t name_width) {
        const View piece = rest_.substr(0, WRAP);
        rest_.remove_prefix(piece.size());
        const size_t count = residues(piece);
        const bool numbers = numbered_ && count;
        const std::string from = numbers ? labels_[at_] : "", to = numbers ? " " + labels_[at_ + count - 1] : "";
        at_ += count;
        return "  " + std::string(name_) + " " + std::string(name_width - name_.size() + NUMBER - std::min(from.size(), NUMBER), ' ') + from + " " + std::string(piece) + to + "\n";
    }
private:
    static constexpr size_t WRAP = 60, NUMBER = 5;   // letters in a line, and room for a number
    static size_t residues(View text) { return text.size() - size_t(std::count(text.begin(), text.end(), '-')); }
    View name_, rest_;
    Labels labels_;
    size_t at_ = 0;
    bool numbered_ = false;
};
}  // namespace

std::string header(const Settings& s) {
    return std::string("query\ttarget\tscore\tz\taligned\trmsd\tidentity\tquery_length\ttarget_length\tquery_start\tquery_end\ttarget_start\ttarget_end\tblocks") +
           (s.whole ? "\twhole" : "") + (s.residues ? "\tresidues" : "") + (s.matrix ? "\tfit_pairs\tfit_rmsd\trotation\tshift" : "") + (s.alignment ? "\tquery_alignment\ttarget_alignment" : "") + "\tscore_plus_z\tcover\n";
}

Sheet::Sheet(const std::string& path, const Chains& queries, const Chains& targets, const Settings& s, bool each_query)
    : out_(path, !s.work.empty(), false, true), queries_(queries), targets_(targets), s_(s), path_(path), to_file_(path != "-" && !is_standard_output(path)),
      for_reading_(path == "-" && ::isatty(1)), held_(header(s)), first_rows_(held_), listed_(each_query && !s.pairs_once ? queries.size() : 0) {}

// The header waits for the first lines, so that a run that fails before them prints nothing.
void Sheet::write(View lines) {
    for (View rest = lines; !rest.empty();) {
        const View line = rest.substr(0, rest.find('\n')), query = line.substr(0, line.find('\t'));
        if (query != last_query_) {
            last_query_ = query; ++listed_queries_; of_query_ = 0;
            if (const size_t k = listed_.empty() ? Database::NONE : queries_.find_name(query); k != Database::NONE) listed_[k] = true;
        }
        if (for_reading_ && (++of_query_ <= SCREEN_ROWS || s_.max_hits_given)) held_.append(line) += '\n'; else hidden_ += for_reading_;
        if (++rows_ <= FIRST_ROWS) first_rows_.append(line) += '\n';
        rest.remove_prefix(std::min(line.size() + 1, rest.size()));
    }
    if (for_reading_) return;
    out_.write(std::exchange(held_, {}));
    out_.write(lines);
}

// Columns of equal width, ranges in one cell, no blocks, and, if "details" is set, what --residues, --matrix and --alignment add under their row.
// Added are score + z, the aligned share of the longer chain and the target's title.
std::string Sheet::laid_out(View table, bool details) const {
    constexpr size_t SHOWN = 13, FIRST_LENGTH = 9, FIRST_RANGE = 11;
    std::vector<std::array<std::string, SHOWN>> cells;
    std::vector<std::string> below;
    std::vector<View> names;   // of the targets
    size_t width[SHOWN] = {};
    for (View line : split_at(table, '\n')) {
        const std::vector<View> c = split_at(line, '\t');
        if (c.size() < 14) continue;
        const bool head = cells.empty();
        const auto cell = [&](size_t k) { return std::string(c[k]); };
        const auto number = [&](size_t k) { return std::atof(cell(k).c_str()); };
        const auto range = [&](size_t k) { return c[k] == "-" ? "-" : cell(k) + ".." + cell(k + 1); };
        auto& row = cells.emplace_back();
        if (head) row = {"query", "target", "score", "z", "score+z", "aligned", "cover", "rmsd", "identity", "q_len", "t_len", "q_range", "t_range"};
        else row = {cell(0), cell(1), c[2] == "-" ? "-" : fixed(int32_t(std::lround(number(2) * 100)), 100), cell(3),
                    c[2] == "-" || c[3] == "-" ? "-" : fixed(int32_t(std::lround((number(2) + number(3)) * 10)), 10), cell(4),
                    c[3] == "-" ? "-" : std::to_string(std::lround(100 * number(4) / std::max({number(7), number(8), 1.0}))) + "%",
                    cell(5), cell(6), cell(7), cell(8), range(9), range(11)};
        for (size_t k = 0; k < SHOWN; ++k) width[k] = std::max(width[k], row[k].size());
        if (!head) names.push_back(c[1]);
        std::string& text = below.emplace_back();
        if (!details || head || c[13] == "-") continue;
        size_t at = 14 + s_.whole;
        if (s_.residues) {
            size_t count = 0;
            for (const View pair : split_at(c[at++], ',')) text.append(count++ % 10 ? " " : count > 1 ? "\n            " : "  residues  ").append(pair);
            text += '\n';
        }
        if (s_.matrix) text += "  fit       " + cell(at) + " pairs, RMSD " + cell(at + 1) + "\n  rotation  " + cell(at + 2) + "\n  shift     " + cell(at + 3) + "\n";
        if (!s_.alignment) continue;
        const View blocks = c[13];   // such as 3-1:20,25-24:9
        Strand a(queries_, c[0], c[c.size() - 4], blocks, c[10]), b(targets_, c[1], c[c.size() - 3], blocks.substr(blocks.find('-') + 1), c[12]);
        const size_t name_width = std::max(c[0].size(), c[1].size());
        while (!a.done()) {
            const std::string same = a.same_as(b, name_width);
            text.append("\n").append(a.next_line(name_width)).append(same).append(b.next_line(name_width));
        }
        text += '\n';
    }
    constexpr size_t LEAST_ROOM = 16;   // for a title
    const auto titles = titles_of(targets_, names, s_.threads);
    bool titled = 2 * size_t(std::count_if(titles.begin(), titles.end(), [](const auto& t) { return !t.second.empty(); })) > std::min<size_t>(titles.size(), 50);   // most that were read
    winsize window {};
    const size_t screen = ::ioctl(1, TIOCGWINSZ, &window) == 0 && window.ws_col ? window.ws_col - 1 : 120;
    // In a narrow window the ranges go first, then the title, then the lengths.
    size_t shown = SHOWN;
    const auto fits = [&] { return std::accumulate(width, width + shown, 2 * shown - 2) + (titled ? LEAST_ROOM + 2 : 0) <= screen; };
    if (!fits()) shown = FIRST_RANGE;
    if (!fits()) titled = false;
    if (!fits()) shown = FIRST_LENGTH;
    std::string all;
    for (size_t r = 0; r < cells.size(); ++r) {
        std::string line;
        for (size_t k = 0; k < shown; ++k) {
            const std::string pad(width[k] - cells[r][k].size(), ' ');
            line += k < 2 || k >= FIRST_RANGE ? cells[r][k] + pad + "  " : pad + cells[r][k] + "  ";
        }
        if (titled) line += (r ? View(titles.at(names[r - 1])) : "title").substr(0, screen - line.size());
        all.append(trim(line)).append("\n").append(below[r]);
    }
    return cells.size() == 1 ? all + "(no hits)\n" : all;
}

void Sheet::finish() {
    if (for_reading_) out_.write(laid_out(held_, true)); else write({});
    out_.finish();
    if (to_file_ && !is_file(path_)) return;
    const bool shown = (for_reading_ || to_file_) && rows_ && ::isatty(1);
    if (to_file_ && shown) {
        try { std::fputs((laid_out(first_rows_, rows_ == 1) + (rows_ > FIRST_ROWS ? "...\n" : "")).c_str(), stdout); }
        catch (const std::exception&) {}   // the file is complete
        std::fflush(stdout);
    }
    const std::vector<View> first = split_at(View(first_rows_).substr(first_rows_.find('\n') + 1), '\t');
    const bool searched = first.size() < 3 || first[2] != "-";
    const std::string size = !searched ? count_of(rows_, "pair") : count_of(rows_, "hit") + (listed_queries_ > 1 ? " for " + count_of(listed_queries_, "query") : "");
    if (to_file_) say("the table is in " + path_ + ": " + size);
    else if (for_reading_ ? rows_ > FIRST_ROWS : ::isatty(2)) say("the table has " + size + (hidden_ ? "; the screen shows the first " + std::to_string(SCREEN_ROWS) + " of each query, -o FILE gives all" : ""));
    std::vector<View> unlisted;
    for (size_t k = 0; k < listed_.size(); ++k) if (!listed_[k]) unlisted.push_back(queries_.name(k));
    if (rows_ || !for_reading_) tell_no_hits(unlisted, s_);
    if (weak_rows && (to_file_ || ::isatty(2))) say(count_of(weak_rows, "pair") + " with Z under " + std::to_string(int(EXHAUSTIVE_MIN_Z)) + " left out; --min-z off lists all");
    if (shown && searched && rows_ > listed_queries_ && !s_.search_only && s_.sort == Sort::score && DEFAULT_SORT == Sort::score) say("to see the closest matches first, add --sort both");
}

void tell_no_hits(const std::vector<View>& names, const Settings& s) {
    if (s.verbose || names.size() == 1) for (const View name : names) say("note: no hits for " + std::string(name));
    else if (!names.empty()) say("note: no hits for " + count_of(names.size(), "query") + "; --verbose names them");
}

void tell_superposed(const Settings& s) {
    if (s.superpose.empty() || !is_folder(s.superpose) || !superposed) return;
    if (superposed == 1) say("the superposition is in " + last_superposed + ": the query is chain A, the target chain B; ligands, water and hydrogens are left out");
    else say(count_of(superposed, "superposition") + " written to " + s.superpose + ": in each file the query is chain A, the target chain B; ligands, water and hydrogens are left out");
    char rmsd[48];
    std::snprintf(rmsd, sizeof rmsd, "%.2f", last_fit.rmsd);
    say("note: the fit is on " + (superposed == 1 ? count_of(last_fit.pairs, "pair") + " (RMSD " + rmsd + ")" : std::string("the rigid core of each alignment")) +
        ", while the column rmsd is over all aligned pairs" + (s.matrix ? "" : "; --matrix prints the fit"));
}

void lines_of(const std::vector<Shown>& lines, const Chains& queries, const Chains& targets, const Settings& s, const std::function<void(View)>& take) {
    constexpr size_t MOST_HELD = 40000, MOST_LINES = 500000;   // chains and lines in memory
    constexpr size_t CHAINS_AT_ONCE = 4, LINES_AT_ONCE = 96;   // for a thread
    if (!s.superpose.empty()) make_folder(s.superpose);
    const bool same = &queries == &targets;
    for (size_t from = 0, to = 0; from < lines.size(); from = to) {
        // Where a chain stands in "wanted": a plain list serves for sets that are small beside the table.
        const bool few = queries.size() + targets.size() < 8 * (lines.size() - from) + 4096;
        std::vector<uint32_t> listed(few ? queries.size() + targets.size() : 0, UINT32_MAX);
        std::unordered_map<uint64_t, uint32_t> place;
        std::vector<uint64_t> wanted;
        std::vector<std::pair<uint32_t, uint32_t>> sides;   // the query and the target of each line, as places in "wanted"
        const auto find = [&](bool query, uint32_t k) {
            const uint64_t chain = uint64_t(query && !same) << 32 | k;
            uint32_t& at = few ? listed[(chain >> 32 ? targets.size() : 0) + k] : place.try_emplace(chain, UINT32_MAX).first->second;
            if (at == UINT32_MAX) { at = uint32_t(wanted.size()); wanted.push_back(chain); }
            return at;
        };
        for (; to < lines.size() && wanted.size() < MOST_HELD && to - from < MOST_LINES; ++to) {
            const TableRow* row = lines[to].row;
            if (!row) sides.emplace_back();
            else if (lines[to].turned) sides.emplace_back(find(true, row->partner), find(false, row->owner));
            else sides.emplace_back(find(true, row->owner), find(false, row->partner));
        }
        std::vector<Side> traces(wanted.size());
        for_each_run(wanted.size(), CHAINS_AT_ONCE, s.threads, [&](size_t k, size_t end, unsigned) {
            for (; k < end; ++k) traces[k] = Side(wanted[k] >> 32 ? queries : targets, uint32_t(wanted[k]));
        });
        // The texts are handed over in their order, by whichever thread finds the next one ready, while the others go on.
        const size_t step = s.superpose.empty() ? LINES_AT_ONCE : 1, count = (to - from + step - 1) / step;
        std::vector<std::string> texts(count);
        std::vector<std::atomic<bool>> ready(count);
        std::mutex pen;
        size_t due = 0;
        const auto hand_over = [&] { for (; due < count && ready[due].load(std::memory_order_acquire); ++due) { take(texts[due]); std::string().swap(texts[due]); } };
        for_each_run(to - from, step, s.threads, [&](size_t first, size_t end, unsigned) {
            std::string& text = texts[first / step];
            for (size_t k = first; k < end; ++k) {
                const Shown& line = lines[from + k];
                if (line.row) add_line(line, traces[sides[k].first], traces[sides[k].second], queries, targets, s, text); else text += line.text;
            }
            ready[first / step].store(true, std::memory_order_release);
            if (std::unique_lock<std::mutex> hold(pen, std::try_to_lock); hold) hand_over();
        });
        hand_over();
    }
}

void fetch_traces(const std::vector<TableRow>& rows, const Chains& queries, const Chains& targets) {
    constexpr size_t NEAR = 8, MOST = 2048;   // chains that lie so close are fetched together, up to so many a call
    for (const bool query : {false, true}) {
        const Chains& set = query ? queries : targets;
        if ((query && &queries == &targets) || set.database(0).in_memory()) continue;
        std::vector<bool> wanted(set.size());
        for (const TableRow& row : rows) {
            wanted[query ? row.owner : row.partner] = true;
            if (&queries == &targets) wanted[row.owner] = true;
        }
        for (size_t d = 0; d < set.databases(); ++d) {
            const Database& db = set.database(d);
            for (size_t k = 0, first = set.first_of(d); k < db.size(); ++k) {
                if (!wanted[first + k]) continue;
                const size_t from = k;
                for (size_t next = k + 1; next < db.size() && next <= k + NEAR && next < from + MOST; ++next) if (wanted[first + next]) k = next;
                db.prefetch(from, k + 1, Database::BACKBONE);
            }
        }
    }
}

void select_and_sort(std::vector<Shown>& lines, size_t from, const Settings& s) {
    if (s.exhaustive && !s.min_z_given) {
        const size_t had = lines.size();
        lines.erase(std::remove_if(lines.begin() + long(from), lines.end(), [](const Shown& l) { return l.row->z != TableRow::FAULT && (l.row->blocks.empty() || l.row->z < EXHAUSTIVE_MIN_Z * 100); }), lines.end());
        weak_rows += had - lines.size();
    }
    if (std::isfinite(s.min_z))
        lines.erase(std::remove_if(lines.begin() + long(from), lines.end(), [&](const Shown& l) { return l.row->blocks.empty() || l.row->z / 100.0 < s.min_z; }), lines.end());
    // score in units of 0.00001, z in units of 0.01; rows without an alignment come last
    const auto worth = [&](const Shown& l) { return l.row->blocks.empty() ? INT64_MIN : s.sort == Sort::z ? l.row->z : l.row->score + 1000 * int64_t(l.row->z); };
    if (s.sort != Sort::score) std::stable_sort(lines.begin() + long(from), lines.end(), [&](const Shown& a, const Shown& b) { return worth(a) > worth(b); });
}

std::vector<uint32_t> by_name(const Chains& chains) {
    std::vector<std::pair<View, uint32_t>> names(chains.size());
    for (size_t k = 0; k < names.size(); ++k) { const size_t at = chains.databases() == 1 ? chains.database(0).by_name(k) : k; names[k] = {chains.name(at), uint32_t(at)}; }
    if (std::adjacent_find(names.begin(), names.end(), std::greater_equal<>()) != names.end()) {
        for (size_t k = 0; k < names.size(); ++k) names[k] = {chains.name(k), uint32_t(k)};
        std::sort(names.begin(), names.end());
    }
    std::vector<uint32_t> order;
    order.reserve(names.size());
    for (const auto& [name, k] : names) order.push_back(k);
    return order;
}

void join_lines(const std::vector<std::string>& files, Sheet& out) {
    std::vector<Mapped> mapped;
    std::vector<View> rest;
    using Head = std::pair<View, size_t>;   // the query, and the file in which its lines come next
    std::priority_queue<Head, std::vector<Head>, std::greater<Head>> heads;
    const auto next = [&](size_t k) {
        if (rest[k].empty()) return;
        const size_t tab = rest[k].find('\t');
        if (tab >= rest[k].find('\n')) throw Error(files[k] + " is damaged; remove it");
        heads.emplace(rest[k].substr(0, tab), k);
    };
    for (const std::string& f : files) { rest.push_back(mapped.emplace_back(f).text()); next(rest.size() - 1); }
    while (!heads.empty()) {
        const auto [query, k] = heads.top();
        heads.pop();
        const View start = rest[k].substr(0, query.size() + 1);
        size_t end = heads.empty() ? rest[k].size() : 0;
        while (end < rest[k].size() && starts_with(rest[k].substr(end), start)) end = std::min(rest[k].find('\n', end), rest[k].size() - 1) + 1;
        out.write(rest[k].substr(0, end));
        rest[k].remove_prefix(end);
        next(k);
    }
}

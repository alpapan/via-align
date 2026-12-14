// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "table.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <mutex>
#include <tuple>

namespace {
using View = std::string_view;
constexpr uint32_t FRAME_KEYS = 16;
constexpr size_t PIECE = size_t(1) << 26;   // bytes of one piece of the writer's store
const char MARK[8] = {'V', 'I', 'A', 'T', 'A', 'B', '3', '\n'};
const char FIRST_MARK[8] = {'V', 'I', 'A', 'T', 'A', 'B', '1', '\n'};
constexpr int PLACE_BITS = 48;              // of an entry of NAME.idx; the others hold the check number
enum Column { COUNTS, PARTNER, SCORE, OWN, Z, BLOCKS, GAP_OWNER, GAP_PARTNER, LENGTH, W_BLOCKS, W_GAP_OWNER, W_GAP_PARTNER, W_LENGTH, COLUMNS };

[[noreturn]] void damaged() { throw Error("the stored table is damaged; make or fetch it again"); }
uint64_t fold(int64_t v) { return uint64_t(v) << 1 ^ uint64_t(v >> 63); }
int64_t unfold(uint64_t v) { return int64_t(v >> 1) ^ -int64_t(v & 1); }
// Values from INT32_MIN on are marks: they become 0, 1; the others follow.
uint64_t fold_marked(int32_t v) { return v <= INT32_MIN + 1 ? uint64_t(v - INT32_MIN) : fold(v) + 2; }
int32_t unfold_marked(uint64_t v) { if (v >> 32) damaged(); return v < 2 ? INT32_MIN + int32_t(v) : int32_t(unfold(v - 2)); }
bool same(const std::vector<Block>& a, const std::vector<Block>& b) { return a.size() == b.size() && (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(Block))); }

// A block is stored as its distances from the end of the block before, and its length.
void put_blocks(const std::vector<Block>& blocks, std::string& owner, std::string& partner, std::string& length) {
    uint32_t a = 0, b = 0;
    for (const Block& x : blocks) {
        if (x.owner <= a || x.partner <= b || !x.length) throw Error("an alignment whose blocks don't rise can't be stored");
        put_number(owner, x.owner - a - 1); put_number(partner, x.partner - b - 1); put_number(length, x.length);
        a = x.owner + x.length - 1; b = x.partner + x.length - 1;
    }
}
void get_blocks(uint64_t count, View& owner, View& partner, View& length, std::vector<Block>& blocks) {
    if (count > length.size()) damaged();
    blocks.resize(count);
    uint64_t a = 0, b = 0;
    for (Block& x : blocks) {
        const uint64_t gap_a = get_number(owner), gap_b = get_number(partner), n = get_number(length);
        a += gap_a + 1; b += gap_b + 1;
        if (!n || (gap_a | gap_b | a | b | n) >> 31) damaged();
        x = {uint32_t(a), uint32_t(b), uint32_t(n)}; a += n - 1; b += n - 1;
    }
}
// The cells of a row behind its keys. With all columns the same string, this is the row as the writer keeps it in memory.
// The count of "whole" blocks: 0 none stored, 1 the same as the reported ones, else the count + 2.
template <class C> void put_cells(const TableRow& r, C column) {
    put_number(column(SCORE), fold(r.score)); put_number(column(OWN), fold_marked(r.own)); put_number(column(Z), fold_marked(r.z));
    put_number(column(BLOCKS), r.blocks.size()); put_blocks(r.blocks, column(GAP_OWNER), column(GAP_PARTNER), column(LENGTH));
    const bool apart = r.has_whole && !same(r.blocks, r.whole);
    put_number(column(W_BLOCKS), apart ? r.whole.size() + 2 : r.has_whole);
    if (apart) put_blocks(r.whole, column(W_GAP_OWNER), column(W_GAP_PARTNER), column(W_LENGTH));
}
template <class C> void get_cells(TableRow& r, C column) {
    r.score = int32_t(unfold(get_number(column(SCORE)))); r.own = unfold_marked(get_number(column(OWN))); r.z = unfold_marked(get_number(column(Z)));
    get_blocks(get_number(column(BLOCKS)), column(GAP_OWNER), column(GAP_PARTNER), column(LENGTH), r.blocks);
    const uint64_t w = get_number(column(W_BLOCKS));
    r.has_whole = w;
    if (w >= 2) get_blocks(w - 2, column(W_GAP_OWNER), column(W_GAP_PARTNER), column(W_LENGTH), r.whole); else if (w) r.whole = r.blocks; else r.whole.clear();
}
uint64_t frames_of(KeyRange r) { return (r.last - r.first) / FRAME_KEYS + 1; }
uint64_t word(View index, uint64_t k) { uint64_t v = 0; for (int b = 0; b < 8; ++b) v |= uint64_t((unsigned char)index[8 * k + b]) << 8 * b; return v; }
// The entry of NAME.idx, at place "at", for bytes [from, to) of a side.
uint64_t entry(const TablePart& p, uint64_t at, uint64_t from, uint64_t to) {
    uint64_t h = p.sum ^ p.rows;
    for (uint64_t v : {at, from, to}) { h = (h ^ v) * 0xFF51AFD7ED558CCDULL; h ^= h >> 32; }
    return from | h << PLACE_BITS;
}
uint64_t place(uint64_t entry) { return entry << (64 - PLACE_BITS) >> (64 - PLACE_BITS); }
std::string sum_line(View lines) { return "checksum\t" + std::to_string(hash_text(lines, 0)) + "\n"; }
template <class T> T number(View text, int base = 10) { T v = 0; if (std::from_chars(text.data(), text.data() + text.size(), v, base).ptr != text.data() + text.size() || text.empty()) damaged(); return v; }
}  // namespace

void TableRow::turn() {
    std::swap(owner, partner);
    for (auto* list : {&blocks, &whole}) for (Block& b : *list) std::swap(b.owner, b.partner);
}

uint64_t TableRow::hash() const {
    const bool low = owner < partner;
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    const auto mix = [&](uint64_t v) { h = (h ^ v) * 0xFF51AFD7ED558CCDULL; h ^= h >> 32; };
    mix(low ? owner : partner); mix(low ? partner : owner); mix(uint32_t(score)); mix(uint32_t(own)); mix(uint32_t(z));
    for (const Block& b : blocks) { mix(low ? b.owner : b.partner); mix(low ? b.partner : b.owner); mix(b.length); }
    return h;
}

std::string TablePart::line() const {
    char text[200];
    std::snprintf(text, sizeof text, "\t%06x\t%06x\t%06x\t%06x\t%llu\t%016llx\n", lo.first, lo.last, hi.first, hi.last, (unsigned long long)rows, (unsigned long long)sum);
    return name + text;
}

void write_parts_list(const std::string& folder, const std::string& lines, bool durable) {
    const std::string text = "part\tlower_from\tlower_to\thigher_from\thigher_to\trows\tsum\n" + lines;
    Output out(folder + "/parts.tsv", durable);
    out.write(text + sum_line(text));
    out.finish();
}

TablePartWriter::TablePartWriter(std::string folder, std::string name, KeyRange lo, KeyRange hi, bool durable)
    : folder_(std::move(folder)), part_{std::move(name), lo, hi, 0, 0}, durable_(durable) {}

void TablePartWriter::add(TableRow row) {
    if (row.owner > row.partner) row.turn();
    if (row.owner == row.partner || !part_.lo.holds(row.owner) || !part_.hi.holds(row.partner)) throw Error("a pair doesn't belong to the part " + part_.name);
    if (store_.empty() || store_.back().size() + 16 * (row.blocks.size() + row.whole.size() + 4) > PIECE) store_.emplace_back().reserve(PIECE);
    std::string& piece = store_.back();
    at_.push_back({row.owner, row.partner, (store_.size() - 1) * PIECE + piece.size()});
    put_cells(row, [&](Column) -> std::string& { return piece; });
    ++part_.rows; part_.sum += row.hash();
}

// Writes one side and returns where its frames begin, and where the last ends.
std::vector<uint64_t> TablePartWriter::write_side(bool high, unsigned threads) {
    const auto key = [high](const At& x) { return high ? uint64_t(x.hi) << 32 | x.lo : uint64_t(x.lo) << 32 | x.hi; };
    const KeyRange owners = high ? part_.hi : part_.lo;
    const uint64_t frames = frames_of(owners), first_partner = (high ? part_.lo : part_.hi).first;
    std::vector<uint64_t> begin(frames + 1, 0), offsets{0};   // the rows are dealt to their frames, then sorted within each
    for (const At& x : at_) ++begin[((key(x) >> 32) - owners.first) / FRAME_KEYS + 1];
    for (uint64_t f = 0; f < frames; ++f) begin[f + 1] += begin[f];
    std::vector<At> dealt(at_.size());
    { std::vector<uint64_t> next(begin); for (const At& x : at_) dealt[next[((key(x) >> 32) - owners.first) / FRAME_KEYS]++] = x; }
    Output out(folder_ + "/" + part_.name + (high ? ".hi" : ".lo"), durable_);
    constexpr uint64_t AT_ONCE = 1024;
    for (uint64_t from = 0; from < frames; from += AT_ONCE) {
        std::vector<std::string> packed(std::min(AT_ONCE, frames - from));
        for_each_parallel(packed.size(), threads, [&](size_t k, unsigned) {
            const auto b = dealt.begin() + long(begin[from + k]), e = dealt.begin() + long(begin[from + k + 1]);
            if (b == e) return;
            std::sort(b, e, [&](const At& x, const At& y) { return key(x) < key(y); });
            std::array<std::string, COLUMNS> column; std::array<uint64_t, FRAME_KEYS> count{}; TableRow row; uint64_t before = 0;
            for (auto at = b; at != e; ++at) {
                const uint64_t owner = key(*at) >> 32, partner = uint32_t(key(*at));
                if (at != b && key(*at) == key(at[-1])) throw Error("a pair came twice for the part " + part_.name);
                if (!count[(owner - owners.first) % FRAME_KEYS]++) before = first_partner;
                put_number(column[PARTNER], partner - before); before = partner;
                View cells = View(store_[at->offset / PIECE]).substr(at->offset % PIECE);
                get_cells(row, [&](Column) -> View& { return cells; });
                if (high) row.turn();
                put_cells(row, [&](Column c) -> std::string& { return column[c]; });
            }
            for (uint64_t n : count) put_number(column[COUNTS], n);
            for (const std::string& c : column) { const std::string z = deflate_text(c); put_number(packed[k], z.size()); packed[k] += z; }
        });
        for (const std::string& p : packed) { out.write(p); offsets.push_back(out.size()); }
    }
    out.finish();
    return offsets;
}

TablePart TablePartWriter::finish(unsigned threads) {
    std::string index(MARK, sizeof MARK);
    for (bool high : {false, true}) {
        const std::vector<uint64_t> offsets = write_side(high, threads);
        for (size_t k = 0; k < offsets.size(); ++k) {
            const uint64_t v = entry(part_, index.size() / 8, offsets[k], offsets[std::min(k + 1, offsets.size() - 1)]);
            for (int b = 0; b < 8; ++b) index += char(v >> 8 * b);
        }
    }
    Output out(folder_ + "/" + part_.name + ".idx", durable_);
    out.write(index);
    out.finish();
    return part_;
}

struct Table::Files { std::mutex lock; std::atomic<bool> open{false}; Mapped index, side[2]; };

Table::Table(const std::string& folder) : folder_(folder) {
    const std::string text = read_file(folder + "/parts.tsv");
    const size_t name = text.find('\n') + 1;   // the index of the first part tells the format
    const std::string index = folder + "/" + text.substr(name, text.find('\t', name) - name) + ".idx";
    first_format_ = is_file(index) && starts_with(Mapped(index).text(), View(FIRST_MARK, sizeof FIRST_MARK));
    size_t end = text.rfind('\n', text.size() < 2 ? 0 : text.size() - 2) + 1;   // of the lines before the checksum
    if (first_format_ && ends_with(text, "\n")) end = text.size();
    else if (View(text).substr(end) != sum_line(View(text).substr(0, end))) throw Error(folder + "/parts.tsv is incomplete or from another version; make or fetch the table again");
    const std::vector<View> lines = split_at(View(text).substr(0, end), '\n');
    for (size_t k = 1; k + 1 < lines.size(); ++k) {
        const std::vector<View> c = split_at(lines[k], '\t');
        if (c.size() != 7 || c[0].empty() || c[0].find('/') != View::npos) damaged();
        TablePart p{std::string(c[0]), {number<uint32_t>(c[1], 16), number<uint32_t>(c[2], 16)}, {number<uint32_t>(c[3], 16), number<uint32_t>(c[4], 16)}, number<uint64_t>(c[5]), number<uint64_t>(c[6], 16)};
        if (p.lo.first > p.lo.last || p.hi.first > p.hi.last) damaged();
        parts_.push_back(p);
    }
    files_.reset(new Files[parts_.size()]);
}
Table::~Table() = default;

const Table::Files& Table::files(size_t part) const {
    Files& f = files_[part];
    if (f.open) return f;
    std::lock_guard<std::mutex> hold(f.lock);
    if (f.open) return f;
    const TablePart& p = parts_[part]; const std::string stem = folder_ + "/" + p.name;
    f.index = Mapped(stem + ".idx"); f.side[0] = Mapped(stem + ".lo"); f.side[1] = Mapped(stem + ".hi");
    const View index = f.index.text();
    if (index.size() != 8 * (3 + frames_of(p.lo) + frames_of(p.hi)) || std::memcmp(index.data(), first_format_ ? FIRST_MARK : MARK, sizeof MARK)) damaged();
    for (bool high : {false, true}) {
        const uint64_t at = 1 + frames_of(p.lo) + (high ? 1 + frames_of(p.hi) : 0), size = f.side[high].text().size();
        if (word(index, at) != (first_format_ ? size : entry(p, at, size, size))) damaged();
    }
    f.open = true;
    return f;
}

void Table::frame(size_t part, bool high, uint64_t k, const std::function<void(const TableRow&)>& take) const {
    const TablePart& p = parts_[part]; const Files& f = files(part);
    const uint64_t at = 1 + (high ? frames_of(p.lo) + 1 : 0) + k, from = place(word(f.index.text(), at)), to = place(word(f.index.text(), at + 1));
    if (from > to || to > f.side[high].text().size() || (!first_format_ && word(f.index.text(), at) != entry(p, at, from, to))) damaged();
    if (from == to) return;
    View packed = f.side[high].text().substr(from, to - from);
    std::array<std::string, COLUMNS> plain; std::array<View, COLUMNS> column;
    for (int c = 0; c < COLUMNS; ++c) {
        const uint64_t size = get_number(packed);
        if (size > packed.size()) damaged();
        column[size_t(c)] = plain[size_t(c)] = inflate_text(packed.substr(0, size)); packed.remove_prefix(size);
    }
    if (!packed.empty()) damaged();
    const KeyRange owners = high ? p.hi : p.lo, partners = high ? p.lo : p.hi;
    TableRow row;
    for (uint32_t i = 0; i < FRAME_KEYS; ++i) {
        uint64_t partner = partners.first;
        for (uint64_t n = get_number(column[COUNTS]); n; --n) {
            partner += get_number(column[PARTNER]);
            if (partner > partners.last) damaged();
            row.owner = owners.first + uint32_t(k) * FRAME_KEYS + i; row.partner = uint32_t(partner);
            get_cells(row, [&](Column c) -> View& { return column[c]; });
            take(row);
        }
    }
    for (View c : column) if (!c.empty()) damaged();
}

bool Table::holds(uint32_t key) const { return std::any_of(parts_.begin(), parts_.end(), [&](const TablePart& p) { return p.lo.holds(key); }); }

std::vector<TableRow> Table::rows_of(KeyRange keys, bool once) const {
    std::vector<TableRow> rows;
    for (size_t p = 0; p < parts_.size(); ++p) for (bool high : {false, true}) {
        if (high && once) continue;
        const KeyRange owners = high ? parts_[p].hi : parts_[p].lo;
        const uint32_t first = std::max(keys.first, owners.first), last = std::min(keys.last, owners.last);
        if (first > last) continue;
        for (uint64_t k = (first - owners.first) / FRAME_KEYS; k <= (last - owners.first) / FRAME_KEYS; ++k)
            frame(p, high, k, [&](const TableRow& r) { if (keys.holds(r.owner)) rows.push_back(r); });
    }
    return rows;
}

void Table::add_whole(TableRow& row) const {
    if (row.has_whole || row.owner < row.partner) return;
    for (size_t p = 0; p < parts_.size(); ++p) if (parts_[p].lo.holds(row.partner) && parts_[p].hi.holds(row.owner))
        frame(p, false, (row.partner - parts_[p].lo.first) / FRAME_KEYS, [&](const TableRow& r) { if (r.owner == row.partner && r.partner == row.owner) { row = r; row.turn(); } });
}

bool Table::whole(const std::vector<uint32_t>& keys) const {
    const auto after = [&](uint32_t key) { const auto at = std::upper_bound(keys.begin(), keys.end(), key); return at == keys.end() ? UINT64_MAX : uint64_t(*at); };
    std::vector<TablePart> parts = parts_;
    std::sort(parts.begin(), parts.end(), [](const TablePart& a, const TablePart& b) { return std::tie(a.lo.first, a.hi.first) < std::tie(b.lo.first, b.hi.first); });
    uint64_t low = keys[0];   // lower keys before this one are covered
    for (size_t p = 0; p < parts.size() && parts[p].lo.first <= low;) {
        const KeyRange lo = parts[p].lo;
        uint64_t high = lo.first;
        for (; p < parts.size() && parts[p].lo.first == lo.first; ++p) if (parts[p].hi.first <= high) high = std::max(high, after(parts[p].hi.last));
        if (high != UINT64_MAX) return false;
        low = after(lo.last);
    }
    return low == UINT64_MAX;
}

uint64_t Table::verify(unsigned threads) const {
    uint64_t pairs = 0;
    for (size_t p = 0; p < parts_.size(); ++p) for (bool high : {false, true}) {
        std::atomic<uint64_t> rows{0}, sum{0};
        for_each_parallel(frames_of(high ? parts_[p].hi : parts_[p].lo), threads, [&](size_t k, unsigned) {
            uint64_t count = 0, hashes = 0;
            frame(p, high, k, [&](const TableRow& r) { ++count; hashes += r.hash(); });
            rows += count; sum += hashes;
        });
        if (rows != parts_[p].rows || sum != parts_[p].sum) damaged();
        if (high) pairs += rows;
    }
    return pairs;
}

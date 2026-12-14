// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "ways.hpp"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <filesystem>

namespace {
using View = std::string_view;
constexpr int64_t SHIFT = 300000;   // the strength of the search's alignment is (score + 3) x 100, at least 1

struct Writer {
    std::string text, blocks;
    std::vector<uint64_t> named;    // of each chain its number, and where its links begin and end
    uint32_t here = 0, there = 0;   // the ends of the block before
    void block(Block x, bool turned) {
        if (turned) std::swap(x.owner, x.partner);
        put_number(blocks, x.length); put_number(blocks, x.owner - here); put_number(blocks, x.partner - there);
        here = x.owner + x.length; there = x.partner + x.length;
    }
    // Blocks "a-b:n,..." up to a tab or the end of the line, and a search score.
    void link(uint32_t other, int32_t score, const char* at, bool turned) {
        for (const char* last = at + std::strcspn(at, "\t\n"); at < last && *at != '-';) {
            Block x{};
            for (uint32_t* v : {&x.owner, &x.partner, &x.length}) at = std::min(std::from_chars(at, last, *v).ptr + 1, last);
            if ((x.owner | x.partner | x.length) >> 24) throw Error("the lines of the search stage are damaged: a residue number is too large");
            block(x, turned);
        }
        link(other, uint32_t(std::max<int64_t>(score + SHIFT, 1000) / 1000));
    }
    void link(uint32_t other, uint32_t strength) {
        put_number(text, other); put_number(text, strength); put_number(text, blocks.size());
        text += blocks;
        blocks.clear();
        here = there = 0;
    }
    void end(size_t chain) { if (const uint64_t from = named.empty() ? 0 : named.back(); from < text.size()) named.insert(named.end(), {chain, from, text.size()}); }
};

// write(from, to, writer) writes the links of the chains with the numbers [from, to).
template <class F>
void write_links(Output& file, Range numbers, unsigned threads, F write) {
    constexpr size_t AT_ONCE = 64, LOT = 32 * AT_ONCE;   // chains on one thread, and in memory
    std::vector<uint64_t> named;
    for (size_t lot = numbers.from; lot < numbers.to; lot += LOT) {
        std::vector<Writer> pieces(LOT / AT_ONCE);
        for_each_run(std::min(LOT, numbers.to - lot), AT_ONCE, threads, [&](size_t from, size_t to, unsigned) { write(lot + from, lot + to, pieces[from / AT_ONCE]); });
        for (const Writer& w : pieces) {
            for (size_t k = 0; k < w.named.size(); ++k) named.push_back(w.named[k] + (k % 3 ? file.size() : 0));
            file.write(w.text);
        }
    }
    file.write(std::string(7 - (file.size() + 7) % 8, 0));
    named.insert(named.end(), {named.size() / 3, file.size() + (named.size() + 2) * 8});
    file.write({reinterpret_cast<const char*>(named.data()), named.size() * 8});
    file.finish();
}

bool linked(View links, uint32_t other) {
    for (links::Link l; l.read(links);) if (l.other == other) return true;
    return false;
}
}  // namespace

void links_of_hits(Output&& file, Range numbers, const std::vector<std::vector<Hit>>& hits, size_t most, const Chains& chains, unsigned threads) {
    write_links(file, numbers, threads, [&](size_t k, size_t end, Writer& to) {
        for (std::vector<Hit> list; k < end; ++k) {
            list = hits[k - numbers.from];
            std::sort(list.begin(), list.end(), [&](const Hit& x, const Hit& y) { return x.score != y.score ? x.score > y.score : chains.key(x.target) < chains.key(y.target); });
            list.resize(std::min(most, list.size()));
            for (const Hit& h : list) to.link(h.target, h.score, h.start, h.turned);
            to.end(k);
        }
    });
}

void links_of_rows(Output&& file, Range numbers, const std::function<void(size_t, size_t, const TakeRow&)>& rows, size_t most, const Chains& chains, unsigned threads) {
    write_links(file, numbers, threads, [&](size_t from, size_t end, Writer& to) {
        struct Seen { size_t k; int32_t z; uint32_t key; size_t at, size; };
        std::vector<Seen> seen;
        Writer all;
        rows(from, end, [&](size_t k, const TableRow& row, bool turned) {
            if (row.z == TableRow::FAULT) return;
            const uint32_t other = turned ? row.owner : row.partner;
            const int32_t strength = std::max(row.z, 1);
            const size_t at = all.text.size();
            for (const Block& x : row.blocks) all.block(x, turned);
            all.link(other, uint32_t(strength));
            seen.push_back({k, -strength, chains.key(other), at, all.text.size() - at});
        });
        std::sort(seen.begin(), seen.end(), [](const Seen& x, const Seen& y) { return std::tie(x.k, x.z, x.key) < std::tie(y.k, y.z, y.key); });
        for (size_t k = from, s = 0; k < end; ++k) {
            for (size_t count = 0; s < seen.size() && seen[s].k == k; ++s) if (count++ < most) to.text.append(all.text, seen[s].at, seen[s].size);
            to.end(k);
        }
    });
}

void links_among(Output&& file, View lines, const Chains& chains, std::vector<uint32_t>* only) {
    struct End { uint32_t chain, other; int32_t score; const char* blocks; };
    std::vector<End> ends;
    if (only) std::sort(only->begin(), only->end());
    for (size_t at = 0, end; at < lines.size(); at = end + 1) {
        if ((end = lines.find('\n', at)) == View::npos) throw Error("the search stage wrote a line that can't be read");
        const View line = lines.substr(at, end - at);
        const size_t second = line.find('\t') + 1, third = line.find('\t', second) + 1;
        const size_t a = chains.find_id(line.substr(0, second - 1)), b = chains.find_id(line.substr(second, third - second - 1));
        int32_t score = 0;
        const auto [blocks, fault] = std::from_chars(line.data() + third, line.end(), score);
        if (a == Database::NONE || b == Database::NONE || fault != std::errc()) throw Error("the search stage wrote a line that can't be read");
        if (!only || std::binary_search(only->begin(), only->end(), uint32_t(a))) ends.push_back({uint32_t(a), uint32_t(b), 1000 * score, blocks + (blocks < line.end())});
    }
    std::stable_sort(ends.begin(), ends.end(), [](const End& x, const End& y) { return x.chain < y.chain; });
    write_links(file, {0, 1}, 1, [&](size_t, size_t, Writer& to) {
        for (size_t k = 0; k < ends.size(); ++k) {
            to.link(ends[k].other, ends[k].score, ends[k].blocks, false);
            if (k + 1 == ends.size() || ends[k + 1].chain != ends[k].chain) to.end(ends[k].chain);
        }
    });
}

uint32_t twin_of(uint32_t query, const std::vector<Hit>& hits, const Chains& queries, const Chains& targets) {
    const auto backbone = [](const Chains& set, uint32_t k) { const auto [db, i] = set.at(k); return db.stored(i, Database::BACKBONE); };
    for (const Hit& h : hits) if (targets.residues(h.target) == queries.residues(query) && backbone(targets, h.target) == backbone(queries, query)) return h.target;
    return UINT32_MAX;
}

std::pair<size_t, View> Links::of(uint32_t chain, uint32_t asker) const {
    struct Named { uint64_t number, from, to; };
    const size_t number = number_ ? (*number_)[chain] : chain;
    const auto at = std::partition_point(files_.begin(), files_.end(), [&](const File& f) { return f.askers.to <= asker || (f.askers.from <= asker && f.numbers.to <= number); });
    View text = at->bytes.text();
    for (const uint64_t* last = nullptr; !last || !text.empty(); text.remove_suffix(last[1])) {
        last = reinterpret_cast<const uint64_t*>(text.end()) - 2;
        if (text.size() % 8 || text.size() < 16 || last[1] < 16 || last[1] > text.size() || last[0] > (last[1] - 16) / sizeof(Named)) throw Error(at->path + " is damaged; run the command again, with a new --work folder if you gave one");
        const Named *end = reinterpret_cast<const Named*>(last), *found = std::partition_point(end - last[0], end, [&](const Named& n) { return n.number < number; });
        if (found != end && found->number == number) return {size_t(at - files_.begin()), text.substr(text.size() - last[1] + found->from, found->to - found->from)};
    }
    return {size_t(at - files_.begin()), text};
}

void Links::append_place(uint32_t chain, uint32_t asker, size_t first, std::string& out) const {
    const auto [file, links] = of(chain, asker);
    const size_t from = size_t(links.data() - files_[file].bytes.text().data());
    for (const size_t v : {first + file, from, from + links.size()}) (out += ',') += std::to_string(v);
}

void Ways::append_files(std::string& out) const {
    for (const Links* links : {owners, partners, back})
        for (size_t k = 0; links && k < links->files(); ++k) (out += "#links\t" + std::filesystem::absolute(links->file(k)).string()) += '\0';
}

void Ways::append_cell(const TableRow& row, std::string& out) const {
    const bool lent = !twin.empty() && twin[row.owner] != UINT32_MAX && linked(partners->of(twin[row.owner], row.owner).second, row.partner);
    out.append(second ? "\t=@" : twin.empty() ? "\t@" : "\t&").append(std::to_string(lent ? twin[row.owner] : twin.empty() ? row.owner : UINT32_MAX)).append(1, ',').append(std::to_string(row.partner));
    if (lent) partners->append_place(twin[row.owner], row.owner, owners->files(), out); else owners->append_place(row.owner, row.owner, 0, out);
    partners->append_place(row.partner, row.owner, owners->files(), out);
    if (back) back->append_place(row.owner, row.partner, owners->files() + partners->files(), out);
}

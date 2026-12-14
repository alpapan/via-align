// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// votes.hpp: where a and b are both aligned with a third chain, the two alignments lead from residues of a to residues
// of b (Holm and Rosenstrom 2010). Each such way votes for the residue pairs to which it leads (Notredame et al. 2000).
#pragma once
#include "links.hpp"
#include <algorithm>
#include <charconv>
#include <numeric>
#include <utility>
#include <vector>

class Votes {
public:
    using Pairs = std::vector<std::pair<int, int>>;
    using Text = std::string_view;

    // place_a, place_b: 1 + the aligner's place of each residue that links count, or 0. turned: the aligner takes b
    // first. n, m: the residues of its first and second chain.
    void begin(const std::vector<int>& place_a, const std::vector<int>& place_b, bool turned, int n, int m) {
        a_ = &place_a;
        b_ = &place_b;
        turned_ = turned;
        for (const Cell& c : cells_) slots_[c.slot] = 0;
        slots_.resize(std::max(slots_.size(), size_t(n) * ROOM));
        cells_.assign(1, {});
        row_.assign(size_t(n), 0);
        column_.assign(size_t(m), 0);
        mass_ = 0;
    }
    // Reads blocks from a text of numbers, each before a comma: the first residue in a, in b, and the length.
    void read(Text text, Pairs& m) const {
        for (const char* at = text.data(); at < text.end();) {
            uint32_t v[3] = {};
            for (uint32_t& x : v) at = std::min(std::from_chars(at, text.end(), x).ptr + 1, text.end());
            run(v[0], v[1], v[2], [&](int i, int j) { m.emplace_back(i, j); });
        }
    }
    // The link between a and b themselves, from the links of either. Returns its strength, or 0 if there is none.
    uint32_t direct(Text of_a, Text further_of_a, Text of_b, uint32_t a, uint32_t b, Pairs& m) {
        const auto take = [&](int i, int j) { m.emplace_back(i, j); };
        const links::Link* own = find(of_a, b);
        links::Link l;
        while (!own && l.read(further_of_a))
            if (l.other == b) own = &l;
        if (own) {
            for (links::Walk w{own->blocks}; w.next();) run(w.here, w.there, w.length, take);
            return own->strength;
        }
        while (l.read(of_b))
            if (l.other == a) {
                for (links::Walk w{l.blocks}; w.next();) run(w.there, w.here, w.length, take);
                return l.strength;
            }
        return 0;
    }
    // The strongest of the ways through b's first links vote. A way is as strong as its weaker link.
    void through(Text of_a, Text of_b) {
        ways_.clear();
        links::Link l;
        for (size_t k = 0; k < links::ASKED && l.read(of_b); ++k)
            if (const links::Link* o = find(of_a, l.other))
                ways_.push_back({std::min(o->strength, l.strength), o->blocks, l.blocks});
        if (ways_.size() > links::VOTING)
            std::stable_sort(ways_.begin(), ways_.end(),
                             [](const Way& x, const Way& y) { return x.strength > y.strength; });
        size_t voted = 0;
        for (const Way& way : ways_) {
            bool leads = false;
            const auto take = [&](int i, int j) {
                cells_[cell({i, j})].ways += way.strength;
                mass_ += way.strength;
                leads = true;
            };
            links::Walk x{way.from_a}, y{way.from_b};
            for (bool more = x.next() && y.next(); more;
                 more = x.there + x.length <= y.there + y.length ? x.next() : y.next()) {
                const uint32_t from = std::max(x.there, y.there), to = std::min(x.there + x.length, y.there + y.length);
                if (from < to) run(x.here + from - x.there, y.here + from - y.there, to - from, take);
            }
            if (leads && ++voted == links::VOTING) break;
        }
        for (Cell& c : cells_) {
            c.weight = c.ways;
            row_[c.slot / ROOM] += c.ways;
            column_[c.j] += c.ways;
        }
        of_ways_ = cells_.size();
    }
    // One of the pair's own lists votes.
    void own(const Pairs& m, int64_t weight) {
        for (const auto& e : m) cells_[cell(e)].weight += weight;
    }
    // The list with the most votes that rises in both chains.
    void heaviest(Pairs& out) {
        order_.resize(cells_.size() - 1);
        std::iota(order_.begin(), order_.end(), 1);
        sort();
        chain(0, out);
    }
    // After heaviest(): the same by the ways' votes alone.
    void heaviest_of_ways(Pairs& out) {
        order_.erase(std::remove_if(order_.begin(), order_.end(), [&](uint32_t c) { return c >= of_ways_; }),
                     order_.end());
        for (const uint32_t c : order_) cells_[c].weight = cells_[c].ways;
        chain(0, out);
    }
    // The share of the ways' votes that go to pairs of m, less half the share of those that give one of their
    // residues another partner.
    double support(const Pairs& m) {
        double sum = 0;
        for (const auto& e : m) sum += support(e);
        return sum;
    }
    // The heaviest rising list among the pairs that "lists" hold. weigh(pairs, weights) gives each pair a weight, to
    // which "share" times its support is added; a run of neighbouring pairs costs "open".
    template <class Weigh>
    void mix(const std::vector<Pairs>& lists, Weigh weigh, double share, double open, Pairs& out) {
        constexpr double UNITS = 1024;
        Pairs all;
        order_.clear();
        for (Cell& c : cells_) c.before = 0;
        for (const Pairs& m : lists)
            for (const auto& e : m)
                if (const uint32_t c = cell(e); !std::exchange(cells_[c].before, 1)) {
                    all.push_back(e);
                    order_.push_back(c);
                }
        std::vector<double> weight(all.size());
        weigh(all, weight);
        for (size_t k = 0; k < all.size(); ++k)
            cells_[order_[k]].weight = int64_t(UNITS * (weight[k] + share * support(all[k])));
        sort();
        chain(int64_t(UNITS * open), out);
    }

private:
    static constexpr uint32_t ROOM = 32;     // slots for a residue of the first chain: more than ways and other lists
    static constexpr int64_t ONE = 1 << 24;  // a sum of weights holds the number of its last cell in the bits below
    static_assert(links::VOTING + 8 < ROOM, "a residue needs a slot for each way and list, and a free one");
    struct Cell {
        uint32_t slot, j, before;
        int64_t ways, weight, sum;
    };
    struct Way {
        uint32_t strength;
        Text from_a, from_b;
    };

    // The two lists that were asked last are kept in the order of the other chains, as rows of one chain come in turn
    // and a query's links take turns with its twin's.
    const links::Link* find(Text of, uint32_t other) {
        const auto fresh = [&] { return of.data() != sorted_text_.data() || of.size() != sorted_text_.size(); };
        if (fresh()) {
            sorted_text_.swap(earlier_text_);
            sorted_.swap(earlier_);
        }
        if (fresh()) {
            sorted_text_ = of;
            sorted_.clear();
            for (links::Link l; l.read(of);) sorted_.push_back(l);
            std::stable_sort(sorted_.begin(), sorted_.end(),
                             [](const links::Link& x, const links::Link& y) { return x.other < y.other; });
        }
        const auto at =
            std::partition_point(sorted_.begin(), sorted_.end(), [&](const links::Link& l) { return l.other < other; });
        return at != sorted_.end() && at->other == other ? &*at : nullptr;
    }
    template <class Take>
    void run(uint32_t i, uint32_t j, uint32_t length, Take take) const {
        for (; length-- && i < a_->size() && j < b_->size(); ++i, ++j)
            if (const int x = (*a_)[i], y = (*b_)[j]; x && y) take((turned_ ? y : x) - 1, (turned_ ? x : y) - 1);
    }
    // Where the number of a pair's cell stands, or will stand.
    uint32_t slot(std::pair<int, int> e) const {
        const uint32_t row = uint32_t(e.first) * ROOM, j = uint32_t(e.second);
        uint32_t k = j % ROOM;
        while (slots_[row + k] && cells_[slots_[row + k]].j != j) k = (k + 1) % ROOM;
        return row + k;
    }
    uint32_t cell(std::pair<int, int> e) {
        const uint32_t at = slot(e);
        if (!slots_[at]) {
            slots_[at] = uint32_t(cells_.size());
            cells_.push_back({at, uint32_t(e.second), 0, 0, 0, 0});
        }
        return slots_[at];
    }
    double support(std::pair<int, int> e) const {
        const int64_t votes = 4 * cells_[slots_[slot(e)]].ways - row_[size_t(e.first)] - column_[size_t(e.second)];
        return mass_ ? double(votes) / double(2 * mass_) : 0;
    }
    template <class Key>
    void sort_by(size_t keys, Key key) {
        count_.assign(keys + 1, 0);
        for (const uint32_t c : order_) ++count_[key(cells_[c]) + 1];
        std::partial_sum(count_.begin(), count_.end(), count_.begin());
        spare_.resize(order_.size());
        for (const uint32_t c : order_) spare_[count_[key(cells_[c])]++] = c;
        order_.swap(spare_);
    }
    // Row by row, in a row from right to left.
    void sort() {
        sort_by(column_.size(), [&](const Cell& c) { return column_.size() - 1 - c.j; });
        sort_by(row_.size(), [](const Cell& c) { return c.slot / ROOM; });
    }
    // The heaviest rising list among the cells of order_, which is sorted (Jacobson and Vo 1992). best_[y]: the
    // heaviest list left of column y, written up to "reach" and the same beyond. last_[y]: the cell that was taken
    // last in the column before y.
    void chain(int64_t open, Pairs& out) {
        const size_t columns = column_.size();
        best_.assign(columns + 1, 0);
        last_.assign(columns + 1, 0);
        size_t reach = 0;
        for (const uint32_t c : order_) {
            Cell& x = cells_[c];
            for (; reach <= x.j; ++reach) best_[reach + 1] = best_[reach];
            int64_t before = best_[x.j] - open * ONE;
            if (const uint32_t d = last_[x.j]; open && d && cells_[d].slot / ROOM + 1 == x.slot / ROOM)
                before = std::max(before, cells_[d].sum);
            last_[x.j + 1] = c;
            x.before = uint32_t(before & (ONE - 1));
            x.sum = before - x.before + x.weight * ONE + c;
            if (best_[reach] < x.sum) reach = x.j + 1;
            for (size_t y = x.j + 1; y <= reach && best_[y] < x.sum; ++y) best_[y] = x.sum;
        }
        out.clear();
        out.reserve(columns);
        for (uint32_t c = uint32_t(best_[reach] & (ONE - 1)); c; c = cells_[c].before)
            out.emplace_back(cells_[c].slot / ROOM, cells_[c].j);
        std::reverse(out.begin(), out.end());
    }

    const std::vector<int>*a_ = nullptr, *b_ = nullptr;
    bool turned_ = false;
    int64_t mass_ = 0;    // all votes of the ways
    size_t of_ways_ = 0;  // the cells below this number have them
    Text sorted_text_, earlier_text_;
    std::vector<links::Link> sorted_, earlier_;
    std::vector<Way> ways_;
    std::vector<Cell> cells_;
    std::vector<uint32_t> slots_, order_, spare_, count_, last_;  // 0 is no cell
    std::vector<int64_t> row_, column_, best_;                    // row_, column_: the ways' votes
};

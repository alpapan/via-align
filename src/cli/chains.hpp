// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// One or more databases, taken as one numbered set of chains, in the order of their first keys.
#pragma once
#include "database.hpp"
#include <algorithm>
#include <charconv>
#include <memory>

class Chains {
public:
    // prefix: put before the keys, to tell this set's chains from those of another set.
    explicit Chains(const std::vector<std::string>& folders) : Chains(opened(folders)) {}
    explicit Chains(std::vector<std::shared_ptr<const Database>> databases, std::string prefix = "") : dbs_(std::move(databases)), prefix_(std::move(prefix)) {
        std::sort(dbs_.begin(), dbs_.end(), [](const auto& a, const auto& b) { return a->key(0) < b->key(0); });
        for (const auto& db : dbs_) end_.push_back(size() + db->size());
        if (size() >= UINT32_MAX) throw Error("too many chains");
        if (dbs_.size() == 1) return;
        for (size_t k = 0; k < size(); ++k) { by_name_.emplace_back(name(k), uint32_t(k)); by_key_.emplace_back(key(k), uint32_t(k)); }
        std::sort(by_name_.begin(), by_name_.end());
        std::sort(by_key_.begin(), by_key_.end());
        const auto twice = [](const auto& a, const auto& b) { return a.first == b.first; };
        if (const auto twin = std::adjacent_find(by_name_.begin(), by_name_.end(), twice); twin != by_name_.end()) throw Error("two of the databases hold a chain named " + std::string(twin->first));
        if (const auto twin = std::adjacent_find(by_key_.begin(), by_key_.end(), twice); twin != by_key_.end())
            throw Error("databases that are used together must number their chains apart: make " + at(twin[1].second).first.folder() + " with a --first-key beyond the chains of the others");
    }

    size_t size() const { return end_.empty() ? 0 : end_.back(); }
    size_t databases() const { return dbs_.size(); }
    const Database& database(size_t d) const { return *dbs_[d]; }
    size_t first_of(size_t d) const { return d ? end_[d - 1] : 0; }

    std::pair<const Database&, size_t> at(size_t k) const {
        const size_t d = size_t(std::upper_bound(end_.begin(), end_.end(), k) - end_.begin());
        return {*dbs_[d], k - first_of(d)};
    }
    std::string_view name(size_t k) const { const auto [db, i] = at(k); return db.name(i); }
    uint32_t key(size_t k) const { const auto [db, i] = at(k); return db.key(i); }
    uint32_t residues(size_t k) const { const auto [db, i] = at(k); return db.residues(i); }
    Backbone backbone(size_t k) const { const auto [db, i] = at(k); return db.backbone(i); }
    Trace trace(size_t k) const { const auto [db, i] = at(k); return db.trace(i); }
    // The name under which the engines see the chain.
    std::string id(size_t k) const { const auto [db, i] = at(k); return prefix_ + key_text(db.key(i)); }

    size_t find_name(std::string_view name) const { return dbs_.size() == 1 ? dbs_[0]->find_name(name) : find(by_name_, name); }
    size_t find_id(std::string_view id) const {
        uint32_t key = 0;
        if (!starts_with(id, prefix_)) return Database::NONE;
        const auto r = std::from_chars(id.data() + prefix_.size(), id.data() + id.size(), key, 16);
        return r.ec == std::errc() && r.ptr == id.data() + id.size() ? find_key(key) : Database::NONE;
    }
    size_t find_key(uint32_t key) const { return dbs_.size() == 1 ? dbs_[0]->find_key(key) : find(by_key_, key); }
    static std::vector<std::shared_ptr<const Database>> opened(const std::vector<std::string>& folders) {
        std::vector<std::shared_ptr<const Database>> all;
        for (const std::string& f : folders) all.push_back(std::make_shared<const Database>(f));
        return all;
    }
private:
    template <class T>
    static size_t find(const std::vector<std::pair<T, uint32_t>>& sorted, T wanted) {
        const auto at = std::lower_bound(sorted.begin(), sorted.end(), std::pair(wanted, 0u));
        return at != sorted.end() && at->first == wanted ? at->second : Database::NONE;
    }
    std::vector<std::pair<std::string_view, uint32_t>> by_name_;   // of all chains, if there are several databases
    std::vector<std::pair<uint32_t, uint32_t>> by_key_;
    std::vector<std::shared_ptr<const Database>> dbs_;
    std::vector<size_t> end_;
    std::string prefix_;
};

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The commands that compare structures. Each returns the number of inputs, chains or pairs that could not be used; each has been reported.
#pragma once
#include "settings.hpp"
#include <string>
#include <vector>

size_t search(const std::vector<std::string>& queries, const std::string& target, const std::string& out, const Settings& s);
size_t all_vs_all(const std::vector<std::string>& inputs, const std::string& out, const Settings& s);
size_t align_two(const std::vector<std::string>& a, const std::string& b, const std::string& out, const Settings& s);
size_t adjust(const std::string& db, const std::string& table, const std::string& lines, const std::string& out, Settings s);
size_t lookup(const std::string& table, std::vector<std::string> names, Settings s);
size_t align_list(const std::vector<std::string>& inputs, const std::string& out, const Settings& s);

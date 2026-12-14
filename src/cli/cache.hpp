// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The cache: databases made of folders of structure files, kept for later calls in $XDG_CACHE_HOME/via-align or ~/.cache/via-align.
#pragma once
#include "database.hpp"
#include <memory>
#include <string>

// The database of a folder, made at the first call and used until the folder, via-align or mkdssp changes. Null if it can't be kept.
// "failed" grows by the number of files or chains that could not be used.
std::shared_ptr<const Database> cached_database(const std::string& folder, const Settings& s, size_t& failed);

// If the error message tells of damage, the cached database in use is marked to be made anew.
void drop_if_damaged(std::string_view message);

// Repeats the error messages of the call that made a database. Returns their number.
size_t repeat_errors(const std::string& db);

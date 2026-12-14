// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Finds this program's folder, the program itself and the alignment program.
#pragma once
#include <string>

struct Engines {
    // folder: as given with --engines; empty for the folder that holds this program.
    explicit Engines(const std::string& folder);
    std::string folder;
    std::string search() const;   // the path of this program
    std::string align() const;
    // Checksums made by the build: of the search engine's files, which an index depends on, of all source files, and of the alignment engine's.
    std::string sources() const;
};

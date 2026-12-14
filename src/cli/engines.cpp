// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "engines.hpp"
#include "util.hpp"

Engines::Engines(const std::string& given) {
    if (!given.empty()) { folder = absolute(given); return; }
    folder = own_path();
    folder.resize(folder.rfind('/'));
}

std::string Engines::search() const { return folder + "/via-align-" VIA_KIND; }
std::string Engines::align() const { const std::string kind = VIA_KIND; return folder + (kind == "plain" || kind == "neon" ? "/align-plain" : "/align-avx2"); }
std::string Engines::sources() const { return is_file(folder + "/sources") ? std::string(trim(read_file(folder + "/sources"))) : "unknown"; }

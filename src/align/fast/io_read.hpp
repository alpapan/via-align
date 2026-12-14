// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Reads a folder of chains into flat::Chain records. Call set_up() once, after the options are loaded and before any
// other function here.

#pragma once
#include "flat.hpp"
#include <string>
#include <vector>

namespace io {
// Reads the reader and domain-parser options (q_io_*, q_dom_*) into file-level state. Call once, before any worker
// thread starts.
void set_up();

// Reads dir/names[i] and its mkdssp file into out[i] for every i, on 'threads' threads. A chain whose reading throws is
// reported on stderr and left with n = 0; out[i].name is always names[i].
void read_set(const std::string& dir, const std::vector<std::string>& names, unsigned threads,
              std::vector<flat::Chain>& out);

}  // namespace io

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Process-wide store of named options, read as text and converted on lookup. Three layers; the first that holds the
// name wins: set() calls, the preset file, the options file. Not thread-safe: no locks, and even lookups record the
// name asked for. Read options before worker threads start. A malformed file line or a value that does not convert
// prints a STOP message to stderr and exits with status 3.

#pragma once
#include <initializer_list>
#include <string>
#include <vector>

namespace options {
// Reads the options file: one "name value" per line, '#' starts a comment. If it names a preset,
// also reads presets/NAME.txt from the same folder. Returns false if a file cannot be opened.
bool load(const std::string& path);

// Sets one option in the top layer (the --set name=value form). Setting "preset" replaces the preset layer;
// presets are sought beside the file given to load(), or in "." before load(). False if the preset file
// cannot be opened.
bool set(const std::string& name, const std::string& value);

// The value parsed by strtod, or fallback if absent. Exits with status 3 unless the whole value is a number.
double number(const std::string& name, double fallback);

// The zero-based index of the value within words, or fallback if absent. Exits with status 3, listing the accepted
// words, if the value is none of them.
int word(const std::string& name, int fallback, std::initializer_list<const char*> words);

// Declares a name as known without reading it.
void know(const std::string& name);

// Names that are set in some layer but have never been looked up or declared by know(), such as misspelt options.
// Meaningful only after all set-up code has read its options.
std::vector<std::string> strangers();

// All names set in any layer, sorted, each once.
std::vector<std::string> names();

// The effective settings as "name value" lines, sorted by name, in the format load() reads.
std::string all();
}  // namespace options

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Store of named option values in three layers: options file, preset file, and values set for this call. On lookup the
// call layer wins over the preset, and the preset wins over the options file. A malformed line or value prints a STOP
// message to stderr and exits with status 3. The tables are plain function-local statics without locks, and every
// lookup also writes to one of them.

#include "options.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

namespace options {
using Map = std::map<std::string, std::string>;

// Values read from the options file given to load(). Lowest priority.
static Map& file() {
    static Map t;
    return t;
}

// Values read from the preset file that is in force. Middle priority.
static Map& preset() {
    static Map t;
    return t;
}

// Values given through set(). Highest priority.
static Map& call() {
    static Map t;
    return t;
}

// Folder of the options file; preset files are looked up in its presets/ subfolder.
static std::string& folder() {
    static std::string f = ".";
    return f;
}

// Reads lines of the form "name value" into a table; '#' starts a comment and blank lines are skipped. Returns false if
// the file cannot be opened; a later line for the same name replaces the earlier one.
static bool read_lines(const std::string& path, Map& to) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        size_t h = line.find('#');
        if (h != std::string::npos) line.resize(h);
        std::istringstream in(line);
        std::string name, value;
        if (!(in >> name)) continue;
        // A name without a value, or with more than one, stops the program, so it cannot be mistaken for an unset
        // option or lose a word unnoticed.
        if (!(in >> value)) {
            std::fprintf(stderr, "STOP: %s: the line of %s has no value\n", path.c_str(), name.c_str());
            std::exit(3);
        }
        std::string more;
        if (in >> more) {
            std::fprintf(stderr, "STOP: %s: the line of %s has more than one value\n", path.c_str(), name.c_str());
            std::exit(3);
        }
        to[name] = value;
    }
    return true;
}

// Replaces the preset layer by presets/NAME.txt.
static bool take_preset(const std::string& name) {
    preset().clear();
    return read_lines(folder() + "/presets/" + name + ".txt", preset());
}

bool load(const std::string& path) {
    size_t s = path.rfind('/');
    // Only '/' counts as a path separator.
    folder() = s == std::string::npos ? "." : path.substr(0, s);
    if (!read_lines(path, file())) return false;
    auto it = file().find("preset");
    return it == file().end() || take_preset(it->second);
}

bool set(const std::string& name, const std::string& value) {
    call()[name] = value;
    // Setting "preset" loads the preset file at once, relative to the folder known at this moment.
    return name != "preset" || take_preset(value);
}

// Every name looked up or declared with know(); strangers() checks the given names against it. Lookups insert here
// without a lock, so read all options before worker threads start.
static std::set<std::string>& asked() {
    static std::set<std::string> s;
    return s;
}

// Returns the value from the highest layer that has the name, or nullptr. Records the name as asked even if it is
// absent.
static const std::string* find(const std::string& name) {
    asked().insert(name);
    for (Map* m : {&call(), &preset(), &file()}) {
        auto it = m->find(name);
        if (it != m->end()) return &it->second;
    }
    return nullptr;
}

double number(const std::string& name, double fallback) {
    const std::string* v = find(name);
    if (!v) return fallback;
    char* end = nullptr;
    double x = std::strtod(v->c_str(), &end);
    // The whole string must parse as a number; empty values and trailing characters are refused.
    if (end && *end == 0 && end != v->c_str()) return x;
    std::fprintf(stderr, "STOP: option %s: the value %s is no number\n", name.c_str(), v->c_str());
    std::exit(3);
}
int word(const std::string& name, int fallback, std::initializer_list<const char*> words) {
    const std::string* v = find(name);
    if (!v) return fallback;
    int i = 0;
    std::string all;  // list of accepted words for the error message
    for (const char* w : words) {
        if (*v == w) return i;
        ++i;
        all += all.empty() ? w : std::string(" | ") + w;
    }
    std::fprintf(stderr, "STOP: option %s: the value %s isn't known; it takes: %s\n", name.c_str(), v->c_str(),
                 all.c_str());
    std::exit(3);
}
void know(const std::string& name) { asked().insert(name); }

// Given names that the program never asked for, which are likely misspellings.
std::vector<std::string> strangers() {
    std::vector<std::string> out;
    for (const std::string& n : names()) {
        bool ok = asked().count(n) != 0;
        if (!ok) out.push_back(n);
    }
    return out;
}
std::vector<std::string> names() {
    // Merging in order of rising priority gives each name once, sorted.
    Map m = file();
    for (auto& kv : preset()) m[kv.first] = kv.second;
    for (auto& kv : call()) m[kv.first] = kv.second;
    std::vector<std::string> out;
    for (auto& kv : m) out.push_back(kv.first);
    return out;
}

// Same merge as names(), so each line carries the value that a lookup would return.
std::string all() {
    Map m = file();
    for (auto& kv : preset()) m[kv.first] = kv.second;
    for (auto& kv : call()) m[kv.first] = kv.second;
    std::string out;
    for (auto& kv : m) out += kv.first + " " + kv.second + "\n";
    return out;
}
}  // namespace options

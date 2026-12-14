// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// links.hpp: a chain's links are its alignments with other chains, best first. The front end writes them, the pair
// driver reads them. A link: the other chain's number, the strength, the size of the blocks, the blocks. A block: its
// length, then the residues skipped before it here and in the other chain. Residues are counted from 1 among those with
// a C-alpha atom. Numbers take 7 bits a byte, low bits first.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace links {
constexpr size_t ASKED = 32;   // links of a pair's second chain in which third chains are looked for
constexpr size_t VOTING = 16;  // ways that vote

inline uint32_t number(std::string_view& rest) {
    uint32_t v = 0;
    for (int shift = 0; shift < 35 && !rest.empty(); shift += 7) {
        const unsigned char c = (unsigned char)rest[0];
        rest.remove_prefix(1);
        v |= uint32_t(c & 127) << shift;
        if (c < 128) break;
    }
    return v;
}

struct Link {
    uint32_t other, strength;
    std::string_view blocks;
    // Takes the next link of a chain.
    bool read(std::string_view& rest) {
        if (rest.empty()) return false;
        other = number(rest);
        strength = number(rest);
        blocks = rest.substr(0, number(rest));
        rest.remove_prefix(blocks.size());
        return true;
    }
};

// Walks through the blocks of a link, as far as they rise.
struct Walk {
    std::string_view rest;
    uint32_t here = 0, there = 0, length = 0;
    bool next() {
        if (rest.empty()) return false;
        here += length;
        there += length;
        length = number(rest);
        const uint32_t x = number(rest), y = number(rest);
        here += x;
        there += y;
        return !((length | x | y) >> 24);
    }
};
}  // namespace links

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// The byte mix of the content hash that orders chains of equal length.

#include "prep.hpp"
#include <cstring>

// Folds n bytes into h with the 64-bit FNV-1a step.
// Reference: 64-bit FNV-1a and its two constants, G. Fowler, L. C. Noll, K.-P. Vo, D. Eastlake, The FNV
// Non-Cryptographic Hash Algorithm, IETF draft (2011).
void mix_into_key(uint64_t& h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t k = 0; k < n; ++k) {
        h ^= b[k];
        h *= 1099511628211ULL;
    }
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// test_macos.cpp: holds the macOS form of from_chars against the library's own. Runs where the library has from_chars for double (Linux).
#include <charconv>
#include <cstdio>
#include <cstring>
#include <random>
static std::from_chars_result library(const char* p, const char* e, double& x) { return std::from_chars(p, e, x); }
#include "macos.hpp"
int main() {
    std::mt19937 rng(1); long bad = 0;
    const char signs[] = "0123456789012345..--+eE xinfa?";
    for (int k = 0; k < 3000000; ++k) {
        char s[40]; int n = 0;
        if (k % 3 == 0) n = std::snprintf(s, sizeof s, "%.*f", int(rng() % 8), (double(rng()) - 2e9) / double(1 + rng() % 100000));
        else if (k % 3 == 1) n = std::snprintf(s, sizeof s, "%.*fe%d", int(rng() % 18), double(rng()) / 1e9, int(rng() % 700) - 350);
        else for (n = 0; n < int(rng() % 12); ++n) s[n] = signs[rng() % (sizeof signs - 1)];
        double a = 7, b = 7;
        const auto u = library(s, s + n, a); const auto v = std::from_chars(s, s + n, b);
        if (u.ptr != v.ptr || u.ec != v.ec || (std::memcmp(&a, &b, 8) && a == a)) { if (++bad < 10) std::printf("differs on \"%.*s\"\n", n, s); }
    }
    std::printf("%s\n", bad ? "FAIL" : "pass");
    return bad != 0;
}

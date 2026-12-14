// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// test_math.cpp: holds exact_math.hpp against the C library's long double functions and prints a checksum of its results.
#include "exact_math.hpp"
#include <cstdio>
#include <initializer_list>
using namespace portable;
static uint64_t state = 88172645463325252ULL, sum = 0;
static double uniform(double a, double b) { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return a + (b - a) * (double(state >> 11) * 0x1p-53); }
template <class T> static void mix(T v) { uint64_t b = 0; std::memcpy(&b, &v, sizeof v); sum = (sum ^ b) * 0x100000001b3ULL; }
template <class T> static double ulps(T got, long double want) {
    int e; std::frexp(double(want), &e);
    return double(std::fabs(got - want) / std::ldexp(1.0L, e - std::numeric_limits<T>::digits));
}
template <class T, class F, class G> static bool check(const char* name, double a, double b, double allowed, F ours, G reference) {
    double worst = 0;
    for (int k = 0; k < 2000000; ++k) { const T x = T(uniform(a, b)), v = ours(x); mix(v); const double u = ulps(v, reference((long double)x)); if (u > worst) worst = u; }
    std::printf("%-8s [%g, %g]: worst error %.3f units in the last place (allowed %.3f)\n", name, a, b, worst, allowed);
    return worst <= allowed;
}
int main() {
    bool ok = true;
    const double d = sizeof(long double) > 8 ? 1.5 : 2.5, f = 0.501;   // where long double is double the reference has an error of its own
    ok &= check<double>("exp", -700, 700, d, exact_exp<double>, expl); ok &= check<double>("exp", -2, 2, d, exact_exp<double>, expl);
    ok &= check<double>("log", 0, 4, d, exact_log<double>, logl); ok &= check<double>("log", 0.5, 1e9, d, exact_log<double>, logl);
    ok &= check<double>("log2", 0, 4, 2 * d, exact_log2<double>, log2l);
    ok &= check<float>("expf", -80, 80, f, exact_exp<float>, expl); ok &= check<float>("logf", 1e-6, 1e4, f, exact_log<float>, logl);
    ok &= check<float>("log2f", 1e-6, 16, f, exact_log2<float>, log2l);
    for (float y : {-2.5f, -0.5f, 0.3f, 1.0f, 7.0f}) ok &= check<float>("powf", 1e-3, 3000, f, [y](float x) { return exact_pow(x, y); }, [y](long double x) { return powl(x, y); });
    const float inf = std::numeric_limits<float>::infinity(), edge[] = {0.0f, -0.0f, 1, -1, 2, -2, 0.5f, -0.5f, 3, -3, inf, -inf, NAN, 1e-45f, 3e38f, -3e38f};
    const auto same = [](float a, float b) { return (a != a && b != b) || (a == b && std::signbit(a) == std::signbit(b)) || std::fabs(a - b) <= 1e-6f * std::fabs(b); };
    for (float x : edge) {
        if (!same(exact_exp(x), expf(x)) || !same(exact_log(x), logf(x)) || !same(exact_log2(x), log2f(x))) { ok = false; std::printf("edge %g differs\n", x); }
        for (float y : edge) if (!same(exact_pow(x, y), powf(x, y))) { ok = false; std::printf("pow(%g, %g): %g, library %g\n", x, y, exact_pow(x, y), powf(x, y)); }
    }
    std::printf("checksum %016llx\n%s\n", (unsigned long long)sum, ok ? "pass" : "FAIL");
    return !ok;
}

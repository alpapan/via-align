// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// test_intrinsics.cpp: runs every intrinsic of the stand-in on random and on edge inputs and prints one checksum for each.
// Built for AVX2 it uses the processor's instructions, else the stand-in; both must print the same lines (intrinsics.expected).
// Results that are NaN count as equal whatever their bits.
#include <cstdio>
#include <cstring>
static uint64_t state = 0x9e3779b97f4a7c15ULL, sum;
static uint64_t next() { state ^= state << 13; state ^= state >> 7; state ^= state << 17; return state; }
alignas(32) static unsigned char in[3][64];
static void fill(int kind) {
    static const uint32_t edge[] = {0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 0x80008000, 0x7fff7fff, 0x80808080, 0x7f7f7f7f, 0xff00ff00, 0x00ff00ff, 0x7f800000, 0xff800000, 0x7fc00000,
                                    0x3f800000, 0xbf800000, 0x4f000000, 0xcf000000, 0x4effffff, 0x3f000000, 0x3fc00000, 0x40200000, 0x00800000, 0x007fffff, 0x7f7fffff, 0x8000ffff};
    for (auto& row : in) for (int k = 0; k < 16; ++k) {
        uint32_t x = uint32_t(next() >> 20);
        if (kind == 1) x = edge[x % (sizeof edge / 4)];
        if (kind == 2) { const float f = float(int32_t(x)) * 0x1p-24f; std::memcpy(&x, &f, 4); }   // floats of like size
        if (kind == 3) x &= 0x00070007;                                                              // small numbers, often equal
        if (kind == 4) x = (x & 0x807fffff) | (100 + (x >> 23) % 56) << 23;                          // floats of any middling size
        std::memcpy(row + 4 * k, &x, 4);
    }
}
template <class T> static void mix(const T& v, bool floats) {
    uint32_t w[(sizeof v + 3) / 4]; std::memcpy(w, &v, sizeof v);
    for (uint32_t x : w) { if (floats && (x & 0x7fffffff) > 0x7f800000) x = 0x7fc00000; sum = (sum ^ x) * 0x100000001b3ULL; }
}
static void mix(const __m256d& v, bool) { for (int k = 0; k < 4; ++k) mix(v[k] != v[k] ? 0.5 : double(v[k]), false); }
template <class T> static T get(int k) { T v; std::memcpy(&v, in[k], sizeof v); return v; }
template <class F> static void run(const char* name, F f) {
    sum = 0; state = 0x9e3779b97f4a7c15ULL;
    for (int k = 0; k < 100000; ++k) { fill(k % 5); f(); }
    std::printf("%016llx %s\n", (unsigned long long)sum, name);
}
#define RUN(name, floats, ...) run(name, [] { \
    [[maybe_unused]] const __m256i a = get<__m256i>(0), b = get<__m256i>(1), c = get<__m256i>(2); [[maybe_unused]] const __m256 x = get<__m256>(0), y = get<__m256>(1), z = get<__m256>(2); \
    [[maybe_unused]] const __m128i p = get<__m128i>(0), q = get<__m128i>(1); [[maybe_unused]] const __m128 u = get<__m128>(0), v = get<__m128>(1); \
    [[maybe_unused]] const __m256d d = get<__m256d>(0), e = get<__m256d>(1); [[maybe_unused]] const int n = in[2][0] % 70; [[maybe_unused]] const unsigned char* s = in[2]; \
    const auto r = __VA_ARGS__; mix(r, floats); });
#define I(...) RUN(#__VA_ARGS__, false, __VA_ARGS__)
#define F(...) RUN(#__VA_ARGS__, true, __VA_ARGS__)
#define STORE(T, ...) RUN(#__VA_ARGS__, false, [&] { struct { alignas(32) unsigned char o[96]; } m = {}; T* o = (T*)(m.o + 32); __VA_ARGS__; return m; }())
typedef int32_t eight __attribute__((vector_size(32)));
int main() {
#include "test_intrinsics.inc"
}

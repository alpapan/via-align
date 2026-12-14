// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// macos.hpp: what the aligner takes from Linux and its C and C++ libraries and macOS lacks.
// Not yet tried on a Mac. -DPORTABLE_TRY_MACOS switches these on under Linux, for testing.
#pragma once
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/uio.h>

// Hints on memory and disk use are ignored, and every file counts as cached. Results don't depend on either.
#undef M_TRIM_THRESHOLD
#undef M_MMAP_THRESHOLD
#undef O_DIRECT
#undef POSIX_FADV_RANDOM
#undef POSIX_FADV_DONTNEED
#undef RWF_NOWAIT
#define M_TRIM_THRESHOLD 0
#define M_MMAP_THRESHOLD 0
#define O_DIRECT 0
#define POSIX_FADV_RANDOM 0
#define POSIX_FADV_DONTNEED 0
#define RWF_NOWAIT 0
inline int portable_mallopt(int, int) { return 1; }
inline int portable_fadvise(int, long, long, int) { return 0; }
inline long portable_preadv2(int, const iovec*, int, long, int) { return 0; }
inline int portable_mincore(void*, size_t, unsigned char*) { return -1; }
#define mallopt portable_mallopt
#define posix_fadvise portable_fadvise
#define preadv2 portable_preadv2
#define mincore portable_mincore

inline const void* portable_memrchr(const void* p, int c, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    while (n--) if (b[n] == static_cast<unsigned char>(c)) return b + n;
    return nullptr;
}
#define memrchr portable_memrchr

namespace std {
template <class... A> inline from_chars_result portable_from_chars(const char* p, const char* end, A&&... more) { return from_chars(p, end, more...); }
// from_chars for a double, by strtod on a copy of the text that from_chars would take: no blank, plus sign or hexadecimal form.
inline from_chars_result portable_from_chars(const char* p, const char* end, double& x) {
    const char* q = p + (p != end && *p == '-');
    const bool word = q != end && ((*q | 32) == 'i' || (*q | 32) == 'n');
    if (!word && (q == end || !((*q >= '0' && *q <= '9') || *q == '.'))) return {p, errc::invalid_argument};
    while (q != end && (word ? *q > ' ' : (*q >= '0' && *q <= '9') || *q == '.' || (*q | 32) == 'e' || *q == '-' || *q == '+')) ++q;
    const string text(p, q);
    char* stop; errno = 0;
    const double v = strtod(text.c_str(), &stop);
    if (stop == text.c_str()) return {p, errc::invalid_argument};
    const char* after = p + (stop - text.c_str());
    if (errno == ERANGE && (v == 0 || v - v != 0)) return {after, errc::result_out_of_range};
    x = v;
    return {after, errc()};
}
}
#define from_chars portable_from_chars

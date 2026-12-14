// Copyright 2026 Anthropic PBC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// launcher.cpp: the program via-align. It finds out what this processor can run and starts the program built for it,
// libexec/via-align/via-align-KIND, with the same arguments. It is built for the oldest processors.
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <initializer_list>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
namespace {
void put(const char* text, long n) { if (write(2, text, size_t(n)) < 0) {} }
[[noreturn]] void leave(int code) { _exit(code); }
long own_file(char* to, long size) {
#ifdef __APPLE__
    char link[PATH_MAX];
    uint32_t room = sizeof link;
    return size >= PATH_MAX - 1 && _NSGetExecutablePath(link, &room) == 0 && realpath(link, to) ? long(std::strlen(to)) : -1;
#else
    return readlink("/proc/self/exe", to, size_t(size));
#endif
}
int start(const char* program, char** argv, char** env) { execve(program, argv, env); return errno; }
}

namespace {
const char* const KINDS[] = {"avx512", "wide", "avx2", "plain", "neon"};   // fastest first

#if defined(__x86_64__)
// The feature bits are those of the Intel and AMD manuals (CPUID leaves 1, 7 and 0x80000001; XGETBV).
struct Features {
    unsigned c1 = 0, b7 = 0, c7 = 0, a71 = 0, cx = 0, state = 0;
    Features() {
        unsigned top, a, b, c, d;
        __cpuid(0, top, b, c, d);
        __cpuid(1, a, b, c1, d);
        if (top >= 7) {
            __cpuid_count(7, 0, a, b7, c7, d);
            if (a >= 1) __cpuid_count(7, 1, a71, b, c, d);
        }
        __cpuid(0x80000000, a, b, c, d);
        if (a >= 0x80000001) __cpuid(0x80000001, a, b, cx, d);
        if (c1 >> 27 & 1) __asm__("xgetbv" : "=a"(state), "=d"(d) : "c"(0));   // the registers that the system saves
    }
    static bool all(unsigned have, unsigned want) { return (have & want) == want; }
    // SSE3, SSSE3, FMA, CX16, SSE4.1, SSE4.2, MOVBE, POPCNT, AVX, F16C; BMI1, AVX2, BMI2; LAHF, LZCNT.
    bool avx2() const {
        return all(c1, 1u | 1u << 9 | 1u << 12 | 1u << 13 | 1u << 19 | 1u << 20 | 1u << 22 | 1u << 23 | 1u << 28 | 1u << 29) &&
               all(b7, 1u << 3 | 1u << 5 | 1u << 8) && all(cx, 1u | 1u << 5) && all(state, 6);
    }
    // AVX-512 F, DQ, CD, BW, VL.
    bool wide() const { return avx2() && all(b7, 1u << 16 | 1u << 17 | 1u << 28 | 1u << 30 | 1u << 31) && all(state, 0xe0); }
    // VBMI, VBMI2, GFNI, VNNI, BITALG, VPOPCNTDQ; IFMA; BF16.
    bool avx512() const { return wide() && all(c7, 1u << 1 | 1u << 6 | 1u << 8 | 1u << 11 | 1u << 12 | 1u << 14) && all(b7, 1u << 21) && all(a71, 1u << 5); }
    bool runs(int kind) const { return kind == 0 ? avx512() : kind == 1 ? wide() : kind == 2 ? avx2() : kind == 3; }
};
#else
struct Features { bool runs(int kind) const { return kind == 4; } };
#endif

long length(const char* s) { long n = 0; while (s[n]) ++n; return n; }
// What follows the beginning `head` of s, or null if s begins otherwise.
const char* after(const char* s, const char* head) { for (; *head; ++s, ++head) if (*s != *head) return nullptr; return s; }
bool same(const char* a, const char* b) { const char* rest = after(a, b); return rest && !*rest; }

[[noreturn]] void stop(const char* a, const char* b = "", const char* c = "", const char* d = "", const char* e = "") {
    for (const char* s : {"ERROR: ", a, b, c, d, e, "\n"}) put(s, length(s));
    leave(2);
}

// A path in the making.
struct Path {
    char text[PATH_MAX + 64];
    long n = 0;
    void add(const char* s) {
        for (; *s; text[n++] = *s++) if (n + 1 >= long(sizeof text)) stop("the path of via-align's programs is too long");
        text[n] = 0;
    }
};

// The folder of the programs: that of --engines, else ../libexec/via-align from the place of this file.
void find_folder(char** argv, Path& folder) {
    const char* given = nullptr;
    for (char** a = argv + 1; *a && !same(*a, "--"); ++a) {
        if (struct stat s; after(*a, "--engines") && lstat(*a, &s) == 0) stop(*a, " is the name of a file here; if the file is meant, put ./ before it");
        if (same(*a, "--engines") && a[1]) given = *++a;
        else if (const char* rest = after(*a, "--engines=")) given = rest;
    }
    if (given && *given) return folder.add(given);
    folder.n = own_file(folder.text, PATH_MAX - 1);
    if (folder.n <= 0 || folder.n >= PATH_MAX - 1) stop("via-align can't find the place of its own file; give the folder libexec/via-align with --engines");
    for (int up = 0; up < 2; ++up) while (folder.n > 0 && folder.text[--folder.n] != '/') {}
    folder.add("/libexec/via-align");
}

[[noreturn]] void launch(char** argv, char** env) {
    const Features cpu;
    if (!*argv) stop("via-align was started without its own name");
    Path path;
    find_folder(argv, path);
    const long folder = path.n;
    const char* forced = nullptr;
    for (char** e = env; *e && !forced; ++e) forced = after(*e, "VIA_ALIGN_FORCE=");
    if (forced && !*forced) forced = nullptr;
    for (int kind = 0; kind < 5; ++kind) {
        if (forced ? !same(forced, KINDS[kind]) : !cpu.runs(kind)) continue;
        if (!cpu.runs(kind)) stop("VIA_ALIGN_FORCE is ", forced, ", which this processor can't run; unset it");
        path.n = folder;
        path.add("/via-align-");
        path.add(KINDS[kind]);
        const int fault = start(path.text, argv, env);
        if (fault != ENOENT)
            stop(path.text, " can't be started: ", fault == EACCES ? "permission denied" : fault == ENOEXEC ? "it is no program for this system" :
                 fault == ENOMEM ? "out of memory" : fault == E2BIG ? "the command line is too long" : "the system refuses");
        if (forced) stop("VIA_ALIGN_FORCE is ", forced, ", but ", path.text, " was not built; run make FORMS=all");
    }
    if (forced) stop("VIA_ALIGN_FORCE takes one of avx512, wide, avx2, plain, neon, not \"", forced, "\"");
    path.text[folder] = 0;
    stop("there is no program for this processor in ", path.text, "; run make on this machine or with FORMS=all, or give the folder with --engines");
}
}  // namespace

extern "C" char** environ;
int main(int, char** argv) { launch(argv, environ); }

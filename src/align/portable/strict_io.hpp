// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// strict_io.hpp: ends the program with exit code 2 when a file can't be opened or read, or memory can't be had.
// The aligner would else go on by another route, and a passing fault could change a result unnoticed.
#pragma once
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <new>
#include <sstream>
#include <unistd.h>

[[noreturn]] inline void portable_stop(const char* what, const char* path, int error) {
    std::fprintf(stderr, "%s%s: %s\n", what, path, std::strerror(error));
    _exit(2);
}
[[noreturn]] inline void portable_out_of_memory() {
    std::fputs("out of memory\n", stderr);
    _exit(2);
}
inline const std::new_handler portable_old_handler = std::set_new_handler(portable_out_of_memory);   // set before main starts

// Left to the caller: a file that doesn't exist, and a file system that refuses direct access (O_DIRECT).
inline int portable_open(const char* path, int flags, int mode = 0) {
    int fd;
    do fd = open(path, flags, mode); while (fd < 0 && errno == EINTR);
    if (fd < 0 && errno != ENOENT && !(errno == EINVAL && (flags & O_DIRECT))) portable_stop("cannot open ", path, errno);
    return fd;
}
inline ssize_t portable_read(int fd, void* to, size_t n) {
    ssize_t got;
    do got = read(fd, to, n); while (got < 0 && errno == EINTR);
    if (got < 0) {
        const int error = errno, flags = fcntl(fd, F_GETFL);
        if (error != EINVAL || flags < 0 || !(flags & O_DIRECT)) portable_stop("cannot read an input file", "", error);
        errno = error;
    }
    return got;
}
inline int portable_posix_memalign(void** p, size_t align, size_t size) {
    if (posix_memalign(p, align, size)) portable_out_of_memory();
    return 0;
}
namespace std {
inline void* portable_aligned_alloc(size_t align, size_t size) {
    void* p = nullptr;
    portable_posix_memalign(&p, align, size ? size : 1);
    return p;
}
}
// These also rename the aligner's own functions called open and read, which does no harm.
#define open(...) portable_open(__VA_ARGS__)
#define read(...) portable_read(__VA_ARGS__)
#define posix_memalign(...) portable_posix_memalign(__VA_ARGS__)
#define aligned_alloc(...) portable_aligned_alloc(__VA_ARGS__)

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// macos.h: what the search engine takes from Linux and its C library and macOS lacks. No result depends on the hints
// that are dropped here. Not yet tried on a Mac; -U__linux__ switches it on under Linux, for testing.
#pragma once
#include <cerrno>
#include <cstring>
#include <sys/mman.h>
#include <sys/types.h>

inline const void* ss_memrchr(const void* p, int c, size_t n) {
  for (const unsigned char* b = (const unsigned char*)p; n--;)
    if (b[n] == (unsigned char)c) return b + n;
  return nullptr;
}

inline void* ss_mempcpy(void* to, const void* from, size_t n) { return (char*)memcpy(to, from, n) + n; }

// Room on the disk can't be claimed ahead; the caller then only sets the size of the file.
inline int ss_fallocate(int, int, off_t, off_t) { return errno = ENOTSUP, -1; }

// There are no huge pages to ask for.
#undef MADV_HUGEPAGE
#undef MADV_NOHUGEPAGE
#define MADV_HUGEPAGE -1
#define MADV_NOHUGEPAGE -1
inline int ss_madvise(void* p, size_t n, int advice) { return advice < 0 ? -1 : madvise(p, n, advice); }

#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif

#define memrchr ss_memrchr
#define mempcpy ss_mempcpy
#define fallocate ss_fallocate
#define madvise ss_madvise
#define prctl(...) 0  // a child is not told when its parent dies

#ifdef __APPLE__
extern "C" size_t malloc_size(const void*);
#endif

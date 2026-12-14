// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// memory.h: the search engine's own malloc family (src/mem.cpp). Its sources call these under the usual names (unit.cpp).
// ss_free and ss_realloc also take blocks that came from the C library.
#pragma once
#include <cstddef>

extern bool ss_own_memory;   // new and delete use these too; set once, in a process that runs the search engine alone

extern "C" {
void* ss_malloc(size_t n) __attribute__((malloc, alloc_size(1)));
void* ss_realloc(void* p, size_t n) __attribute__((alloc_size(2)));
void* ss_memalign(size_t a, size_t n) __attribute__((malloc, alloc_size(2)));
void* ss_aligned_alloc(size_t a, size_t n) __attribute__((malloc, alloc_size(2)));
void ss_free(void* p);
}

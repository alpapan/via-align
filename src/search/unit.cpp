// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// unit.cpp: compiles one source file of the search engine (UNIT_FILE) inside the namespace ss, so that its names stay apart from
// those of the front end. System headers and headers shared with the front end come first.
#include "system_headers.h"   // made by the build: every <header> that the sources name
#ifndef SS_128
#include <immintrin.h>
#endif
#ifndef __linux__
#include "macos.h"
#endif
inline namespace ss {}
#include "memory.h"
#include "handed.h"
#define malloc(n) ss_malloc(n)
#define realloc(p, n) ss_realloc(p, n)
#define memalign(a, n) ss_memalign(a, n)
#define aligned_alloc(a, n) ss_aligned_alloc(a, n)
#define free(p) ss_free(p)
inline namespace ss {
#include UNIT_FILE
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Found before the compiler's own header (-I), so that the aligner's #include works on every processor.
#if defined(__x86_64__) && !defined(STAND_IN_PLAIN)
#include_next <emmintrin.h>
#endif

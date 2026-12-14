// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Found before the compiler's own header (-I), so that the aligner's #include works on every processor.
#ifndef PORTABLE_STAND_IN
#include_next <immintrin.h>
#endif

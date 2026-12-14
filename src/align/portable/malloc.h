// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Found before the system's own header (-I); macOS has none.
#if !defined(__APPLE__) && !defined(PORTABLE_TRY_MACOS)
#include_next <malloc.h>
#endif

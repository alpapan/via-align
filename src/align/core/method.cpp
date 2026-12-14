// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Set-up of the core routines. set_up() must run once before any other function.

#include "method.hpp"

// Writes the settings without locking: call it before any worker thread starts.
void set_up() {
    zof_set_up();
}

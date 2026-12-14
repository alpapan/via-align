// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Set-up of the core routines from the options. Call set_up() once before anything else.

#pragma once
#include "lookup.hpp"
#include "zof.hpp"

// Reads the options of the core domain parser. Call once, after the options are loaded and before any thread starts;
// prints a STOP message and exits with status 3 on an invalid option.
void set_up();

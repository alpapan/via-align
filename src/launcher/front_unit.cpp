// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// front_unit.cpp: compiles one source file of the front end (UNIT_FILE) inside the namespace cli, so that its names stay apart from
// those of the engines. System headers and the engines' headers come first.
#include "system_headers.h"   // made by the build: every <header> that the sources name
#include "../search/handed.h"
inline namespace cli {
#include UNIT_FILE
}

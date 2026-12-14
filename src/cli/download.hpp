// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Prebuilt databases: fetching them, and finding them by name.
#pragma once
#include "settings.hpp"
#include <string>
#include <vector>

// Where databases are looked up by name.
std::string data_folder();

// Fetches ADDRESS/NAME/SHA256SUMS and the files that it lists into folder/NAME, and checks their sums.
void download(const std::string& name, const std::string& folder, const Settings& s);

// Prints the databases in data_folder() and, if an address is set, those that it offers (ADDRESS/databases.txt).
void list_databases(const Settings& s);

// The names of the databases in data_folder().
std::vector<std::string> local_databases();

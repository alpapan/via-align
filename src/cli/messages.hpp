// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Messages and progress on standard error.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

// Prints one line, without control characters. Safe to call from several threads.
void say(const std::string& line);

// What another program or a library said, without the words of its inner workings.
std::string plain_words(std::string_view said);

// While it lives, a line on the terminal tells how far a step has come. It is silent if standard error is no terminal.
class Progress {
public:
    // "aligning", 100, "pairs". The words must outlive the object. Without a total, the time alone is shown.
    explicit Progress(const char* doing, size_t total = 0, const char* things = "");
    ~Progress();
    Progress(const Progress&) = delete;
    Progress& operator=(const Progress&) = delete;
    void add(size_t count = 1) { done_.fetch_add(count, std::memory_order_relaxed); }
private:
    static void* tick(void*);
    const char *doing_, *things_;
    size_t total_;
    std::atomic<uint64_t> done_{0};
    double began_ = 0;
    Progress* older_ = nullptr;
    bool listed_ = false;
};

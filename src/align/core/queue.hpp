// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Small threading helper: a dynamic parallel loop over an index range. Header only.

#pragma once
#include <atomic>
#include <cstddef>
#include <system_error>
#include <thread>
#include <vector>

// Parallel loop over [0, n): calls f(me, b, e) for consecutive ranges [b, e) of at most `piece` items (piece >= 1),
// handed out on demand, and returns when all are done. `me` is below max(threads, 1) and is unique among concurrent
// calls, so it can index per-thread scratch; f must be thread-safe and must not throw.
template <class F>
void share_out(size_t n, size_t piece, unsigned threads, F f) {
    std::atomic<size_t> next{0};  // first index not yet handed out
    auto work = [&](unsigned me) {
        for (;;) {
            // The counter only hands out ranges, so relaxed order is enough; join() below publishes the results to the
            // caller.
            size_t b = next.fetch_add(piece, std::memory_order_relaxed);
            if (b >= n) return;
            size_t e = b + piece < n ? b + piece : n;
            f(me, b, e);
        }
    };
    if (threads <= 1) {
        work(0);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (unsigned t = 1; t < threads; ++t) {
        // If a thread cannot be started, the threads that exist do all the work.
        try {
            pool.emplace_back(work, t);
        } catch (const std::system_error&) { break; }
    }

    // The calling thread takes part as worker 0.
    work(0);
    for (auto& t : pool) t.join();
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Work on several threads. The threads are started when first needed and sleep between jobs.
#pragma once
#include <cstddef>
#include <functional>
#include <memory>

// Calls work(item, thread) for every item in [0, count), with thread < threads. The first exception stops the loop and is thrown again.
void for_each_parallel(size_t count, unsigned threads, const std::function<void(size_t, unsigned)>& work);

// The same for runs of up to "grain" items: work(from, to, thread). Runs are handed out in rising order.
void for_each_run(size_t count, size_t grain, unsigned threads, const std::function<void(size_t, size_t, unsigned)>& work);

// A job that is done on another thread while the caller goes on.
class Beside {
public:
    explicit Beside(std::function<void()> work);
    ~Beside();     // waits for the job, or drops it if it hasn't begun
    Beside(const Beside&) = delete;
    Beside& operator=(const Beside&) = delete;
    void wait();   // returns when the job is done, and throws what it threw
private:
    struct State;
    std::unique_ptr<State> state_;
};

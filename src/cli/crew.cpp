// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "crew.hpp"
#include "util.hpp"
#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <utility>
#include <vector>
#include <pthread.h>
#include <sched.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {
using Word = std::atomic<uint32_t>;

// sleep_while may return early. wake may be called on a word that is gone; it then wakes nobody, or somebody early.
#ifdef __linux__
void sleep_while(Word& word, uint32_t value) { ::syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, value, nullptr, nullptr, 0); }
void wake(Word* word, unsigned sleepers) { ::syscall(SYS_futex, word, FUTEX_WAKE_PRIVATE, int(std::min<unsigned>(sleepers, INT_MAX)), nullptr, nullptr, 0); }
void forget_sleepers() {}
#else
struct Bed { std::mutex lock; std::condition_variable woken; };
Bed* bed = new Bed;
void sleep_while(Word& word, uint32_t value) { std::unique_lock<std::mutex> hold(bed->lock); if (word.load() == value) bed->woken.wait(hold); }
void wake(Word*, unsigned) { { std::lock_guard<std::mutex> hold(bed->lock); } bed->woken.notify_all(); }
void forget_sleepers() { bed = new Bed; }
#endif

struct Job {
    const std::function<void(size_t, size_t, unsigned)>& work;
    const size_t count, grain;
    std::atomic<size_t> next{0};
    unsigned seats = 0, taken = 0;   // for threads of the crew; under the lock
    Word busy{0};                    // threads of the crew at work on it
    std::exception_ptr fault{};      // under the lock
};

// Held for a few instructions at a time.
class Lock {
public:
    void lock() { for (int tries = 0; held_.exchange(true, std::memory_order_acquire);) while (held_.load(std::memory_order_relaxed)) if (++tries > 200) ::sched_yield(); }
    void unlock() { held_.store(false, std::memory_order_release); }
private:
    std::atomic<bool> held_{false};
};
using Hold = std::lock_guard<Lock>;

Lock lock;
std::vector<Job*>& open_jobs = *new std::vector<Job*>;   // jobs with free seats
unsigned free_seats = 0, idle = 0;                       // idle: threads without a job, those that are being started among them
Word bell{0};                                            // changes when a job opens

void serve(Job& job, unsigned me) {
    try {
        for (size_t from; (from = job.next.fetch_add(job.grain)) < job.count;) {
            stop_if_interrupted();
            job.work(from, std::min(job.count, from + job.grain), me);
        }
    } catch (...) {
        job.next = job.count;
        Hold hold(lock);
        if (!job.fault) job.fault = std::current_exception();
    }
}

void* hand(void*);

// Starts a thread if there are more free seats than idle threads. The starting is passed on from thread to thread, so that the caller isn't held up.
void recruit() {
    {
        Hold hold(lock);
        if (free_seats <= idle) return;
        ++idle;
    }
    pthread_attr_t how;
    pthread_t thread;
    pthread_attr_init(&how);
    pthread_attr_setdetachstate(&how, PTHREAD_CREATE_DETACHED);
    pthread_attr_setstacksize(&how, size_t(8) << 20);
    if (pthread_create(&thread, &how, hand, nullptr) != 0) { Hold hold(lock); --idle; }   // the others do the work
    pthread_attr_destroy(&how);
}

void* hand(void*) {
    for (;;) {
        Job* job = nullptr;
        unsigned me = 0;
        uint32_t heard;
        {
            Hold hold(lock);
            heard = bell.load();
            if (!open_jobs.empty()) {
                job = open_jobs.back();
                me = ++job->taken;
                if (job->taken == job->seats) open_jobs.pop_back();
                --free_seats; --idle; ++job->busy;
            }
        }
        if (!job) { sleep_while(bell, heard); continue; }
        recruit();
        recruit();
        serve(*job, me);
        { Hold hold(lock); ++idle; }
        Word* busy = &job->busy;
        if (busy->fetch_sub(1) == 1) wake(busy, 1);
    }
}

void open(Job& job, unsigned seats) {
    static const int once = pthread_atfork([] { lock.lock(); }, [] { lock.unlock(); }, [] {   // a forked child has no crew
        open_jobs.clear();
        free_seats = idle = 0;
        forget_sleepers();
        lock.unlock();
    });
    (void)once;
    unsigned sleepers;
    {
        Hold hold(lock);
        job.seats = seats;
        open_jobs.push_back(&job);
        free_seats += seats;
        sleepers = std::min(idle, seats);
        ++bell;
    }
    if (sleepers) wake(&bell, sleepers);
    recruit();
}

// Takes back the seats that are still free and waits for the threads at work.
void close(Job& job) {
    {
        Hold hold(lock);
        if (job.taken < job.seats) {
            if (const auto at = std::find(open_jobs.begin(), open_jobs.end(), &job); at != open_jobs.end()) { open_jobs.erase(at); free_seats -= job.seats - job.taken; }
            job.seats = job.taken;
        }
    }
    for (uint32_t busy; (busy = job.busy.load());) sleep_while(job.busy, busy);
}
}  // namespace

void for_each_run(size_t count, size_t grain, unsigned threads, const std::function<void(size_t, size_t, unsigned)>& work) {
    Job job{work, count, std::max<size_t>(grain, 1)};
    const size_t runs = (count + job.grain - 1) / job.grain;
    if (threads > 1 && runs > 1) open(job, unsigned(std::min<size_t>(threads, runs) - 1));
    serve(job, 0);
    close(job);
    if (job.fault) std::rethrow_exception(job.fault);
}

void for_each_parallel(size_t count, unsigned threads, const std::function<void(size_t, unsigned)>& work) {
    for_each_run(count, 1, threads, [&](size_t k, size_t, unsigned me) { work(k, me); });
}

struct Beside::State {
    std::function<void()> work;
    const std::function<void(size_t, size_t, unsigned)> call = [this](size_t, size_t, unsigned) { work(); };
    Job job{call, 1, 1};
};

Beside::Beside(std::function<void()> work) : state_(new State{std::move(work)}) { open(state_->job, 1); }

Beside::~Beside() { close(state_->job); }

void Beside::wait() {
    serve(state_->job, 0);   // does the job here if no other thread has begun it
    close(state_->job);
    if (std::exception_ptr fault = std::exchange(state_->job.fault, nullptr)) std::rethrow_exception(fault);
}

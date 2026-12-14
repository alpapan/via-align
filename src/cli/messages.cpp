// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "messages.hpp"
#include "util.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {
const char WIPE[] = "\r\033[K";   // back to the start of the line, and clear it

pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;   // for the two below and for the terminal
Progress* newest = nullptr;
bool drawn = false;
std::atomic<bool> ticking{false}, forked{false};    // a forked child has no ticker and leaves the lock alone

struct Hold {
    const bool held = ticking && !forked;
    Hold() { if (held) pthread_mutex_lock(&lock); }
    ~Hold() { if (held) pthread_mutex_unlock(&lock); }
};

void put(std::string_view text) {
    while (!text.empty()) {
        const ssize_t done = ::write(2, text.data(), text.size());
        if (done < 0 && errno != EINTR) return;
        if (done > 0) text.remove_prefix(size_t(done));
    }
}

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool on_terminal() {
    static const bool yes = [] { const char* kind = std::getenv("TERM"); return ::isatty(2) && kind && std::strcmp(kind, "dumb"); }();
    return yes;
}

// "40 s", "12 min", "3.5 h".
int put_time(char* at, size_t room, double s) {
    return s < 100 ? std::snprintf(at, room, "%.0f s", s) : s < 6000 ? std::snprintf(at, room, "%.0f min", s / 60) : std::snprintf(at, room, "%.1f h", s / 3600);
}
}  // namespace

void say(const std::string& line) {
    std::string text = line.substr(0, 1000);
    for (char& c : text) if ((unsigned char)c < ' ' || c == 127) c = '?';
    text += '\n';
    const Hold hold;
    if (drawn || (ticking && forked)) text.insert(0, WIPE);
    if (hold.held) drawn = false;
    put(text);
}

std::string plain_words(std::string_view said) {
    if (const size_t at = said.find("what():"); at != std::string_view::npos) said.remove_prefix(at + 7);
    std::string text(trim(said));
    const std::string small = lower(text);
    if (small.find("bad_alloc") != std::string::npos) return "out of memory";
    if (starts_with(small, "aborted") || (starts_with(small, "#") && small.find(" 0x") != std::string::npos)) return "it broke down";
    for (const char* word : {"terminate called", "segmentation fault", "core dumped", "assertion", "bus error", "illegal instruction", "floating point exception",
                             "stack smashing", "double free", "free():", "sigsegv", "sigabrt", "sigbus", "sigill", "sigfpe", "traceback", "sanitizer", ".py\", line"})
        if (small.find(word) != std::string::npos) return "it broke down";
    for (size_t at; (at = text.find("std::")) != std::string::npos;) text.erase(at, 5);
    return text.empty() ? "no message" : text;
}

Progress::Progress(const char* doing, size_t total, const char* things)
    : doing_(doing), things_(things), total_(total) {
    if (!on_terminal() || forked) return;
    if (!ticking.exchange(true)) {
        pthread_atfork(nullptr, nullptr, [] { forked = true; });
        pthread_t thread;
        if (pthread_create(&thread, nullptr, tick, nullptr) == 0) pthread_detach(thread);
    }
    began_ = seconds();
    const Hold hold;
    older_ = newest;
    newest = this;
    listed_ = true;
}

Progress::~Progress() {
    if (!listed_ || forked) return;
    const Hold hold;
    Progress** link = &newest;
    while (*link != this) link = &(*link)->older_;
    *link = older_;
    if (drawn) put(WIPE);
    drawn = false;
}

// Draws the line five times a second, for the steps that have lasted a second. It allocates no memory, since the search engine may have taken over new.
void* Progress::tick(void*) {
    for (;; ::usleep(200000)) {
        char text[256];
        size_t size = 0;
        const auto room = [&] { return sizeof text - size; };
        const auto grow = [&](int written) { size = std::min(size + size_t(std::max(written, 0)), sizeof text - 1); };
        const Hold hold;
        const double now = seconds();
        for (const Progress* p = newest; p; p = p->older_) {
            const double spent = now - p->began_;
            const size_t done = std::min<size_t>(p->done_.load(std::memory_order_relaxed), p->total_);
            if (spent < 1) continue;
            grow(std::snprintf(text + size, room(), "%s%s: ", size ? "; " : "", p->doing_));
            if (!p->total_) { grow(put_time(text + size, room(), spent)); continue; }
            grow(std::snprintf(text + size, room(), "%zu of %zu %s", done, p->total_, p->things_));
            if (!done || spent < 3) continue;
            grow(std::snprintf(text + size, room(), ", "));
            grow(put_time(text + size, room(), spent * double(p->total_ - done) / double(done)));
            grow(std::snprintf(text + size, room(), " left"));
        }
        if (!size) continue;
        winsize window {};
        const size_t width = ::ioctl(2, TIOCGWINSZ, &window) == 0 && window.ws_col ? window.ws_col : 80;
        put(WIPE);
        put({text, std::min(size, width - 1)});
        drawn = true;
    }
}

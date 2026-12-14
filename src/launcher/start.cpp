// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// start.cpp: the start of via-align-KIND, the program that holds the front end and the search engine, built for one kind of processor.
#include <cstdlib>
#include <new>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include "../search/memory.h"

namespace cli { int main(int argc, char** argv); }

int main(int argc, char** argv) {
#ifdef __GLIBC__
    // Memory is taken from the system in large steps and kept, since threads that map and unmap small pieces hold each other up.
    mallopt(M_MMAP_THRESHOLD, 32 << 20);
    mallopt(M_TOP_PAD, 8 << 20);
    mallopt(M_TRIM_THRESHOLD, 64 << 20);
#endif
    return cli::main(argc, argv);
}

// new and delete serve both parts. In a process that runs the search engine they take its memory.
bool ss_own_memory = false;

namespace {
void* take(std::size_t size, std::size_t align, bool may_throw) {
    for (;;) {
        void* p = nullptr;
        if (ss_own_memory) p = align ? ss_memalign(align, size) : ss_malloc(size);
        else if (!align) p = std::malloc(size ? size : 1);
        else if (posix_memalign(&p, align < sizeof p ? sizeof p : align, size ? size : 1)) p = nullptr;
        if (p) return p;
        const std::new_handler handler = std::get_new_handler();
        if (!handler) { if (may_throw) throw std::bad_alloc(); return nullptr; }
        if (may_throw) handler();
        else try { handler(); } catch (const std::bad_alloc&) { return nullptr; }
    }
}
inline void give(void* p) { if (ss_own_memory) ss_free(p); else std::free(p); }
}

void* operator new(std::size_t n) { return take(n, 0, true); }
void* operator new[](std::size_t n) { return take(n, 0, true); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return take(n, 0, false); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return take(n, 0, false); }
void* operator new(std::size_t n, std::align_val_t a) { return take(n, std::size_t(a), true); }
void* operator new[](std::size_t n, std::align_val_t a) { return take(n, std::size_t(a), true); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return take(n, std::size_t(a), false); }
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept { return take(n, std::size_t(a), false); }
void operator delete(void* p) noexcept { give(p); }
void operator delete[](void* p) noexcept { give(p); }
void operator delete(void* p, std::size_t) noexcept { give(p); }
void operator delete[](void* p, std::size_t) noexcept { give(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { give(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { give(p); }
void operator delete(void* p, std::align_val_t) noexcept { give(p); }
void operator delete[](void* p, std::align_val_t) noexcept { give(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { give(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { give(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { give(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { give(p); }

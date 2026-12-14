// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// mem.h: the memory services of mem.cpp. The first touch of fresh memory is costly: keep arrays small and reuse scratch.

#pragma once
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <utility>

size_t mem_used();
bool mem_vast();  // true once mem_huge() was called
// mem_huge(): huge pages from now on. mem_try(): huge pages while they prove cheaper, for a run that will hold about
// `bytes`.
void mem_huge(), mem_try(size_t bytes);
void mem_busy(bool busy);  // the thread pool tells whether several threads are at work
void* mem_space(size_t bytes);  // zeroed, never freed; pages are obtained at first touch and not counted
size_t mem_spare();  // bytes of mem_used() that lie free
void mem_shed();  // gives back what lies free
void* big_alloc(size_t bytes);  // zeroed; pages are obtained at first touch

// Like big_alloc(), for an array that will be used completely: all pages are obtained at once, which is cheaper. zero:
// whether the array is cleared.
void* full_alloc(size_t bytes, bool zero = true);

// Hands back an array from big_alloc() or full_alloc(), or any part of one, for reuse; reuse is cheaper than fresh
// memory.
void mem_give(void* p, size_t bytes);

// Allocator for a large std::vector that is filled after resize(): elements are not initialised, and the memory comes
// from full_alloc().
template <class T> struct Raw {
  typedef T value_type;

  T* allocate(size_t n) { return (T*)full_alloc(n * sizeof(T), false); }

  void deallocate(T* p, size_t n) { mem_give(p, n * sizeof(T)); }

  void construct(T*) {}

  void construct(T* p, const T& x) { *p = x; }

  bool operator==(const Raw&) const { return true; }

  bool operator!=(const Raw&) const { return false; }
};

// Per-thread bump arena: not zeroed, never freed. The `slack` bytes behind the block may be read (they belong to other
// blocks).
void* tl_alloc(size_t bytes, size_t align = 8, size_t slack = 0);

// tl_alloc() for n objects of type T.
template <class T> inline T* tl_new(size_t n, size_t align = alignof(T) < 8 ? 8 : alignof(T)) {
  return (T*)tl_alloc(n * sizeof(T), align);
}

// Persistent scratch that starts `line` cache lines into a page: stores that cross a page are slow, and the placement
// fixes how many do. loose: room for the longest chains, whose pages are obtained when touched.
__attribute__((malloc, assume_aligned(64))) void* placed(size_t line, size_t bytes, bool loose = false);

// Scratch that grows; its pages are obtained at first touch.
void* room(void* p, size_t& cap, size_t bytes);

// A zeroed array that is filled from its start on: its pages are obtained piece by piece, ahead of use. Call upto(p)
// before writing up to p.
struct Grow {
  // ready: usable up to here; have: used pages lie up to here
  char *ready = nullptr, *end = nullptr, *have = nullptr, *from = nullptr;
  bool any = false;  // the pages need not be zero
  void* make(size_t most, size_t wish = 0, size_t lead = 512 << 10);  // lead: bytes before the first huge page
  void more(const void* upto);
  void* lazy(size_t most, bool loose);  // as Lazy uses it
  void done(void* from);  // the pages from `from` on are released for reuse

  void upto(const void* p) {
    if (__builtin_expect((const char*)p > ready, 0)) more(p);
  }
};

// Blocks of one thread that are released together (64-byte aligned).
struct Pool : Grow {
  char *base = nullptr, *cur = nullptr;
  size_t got = 0;  // bytes of the stretches that are full

  struct Was {
    char *from, *to;
    Was* next;
  }* was = nullptr;  // the stretches that are full

  void* get(size_t bytes, size_t slack = 0);
  void span(size_t most), cut(size_t bytes), drop();  // span: room paged in by upto(); cut: keep so many bytes of it
  void again();  // empties the pool, which keeps its room
};

// An array of at most `most` elements, not zeroed, filled from its start on; call upto(n) before using the first n.
// What was used is released for reuse when the array goes. Small arrays come whole, unless `loose` says that n is a
// loose bound.
template <class T> struct Lazy : Grow {
  T* p = nullptr;
  size_t most = 0;

  Lazy(size_t n = 0, bool loose = false) {
    if (n) start(n, loose);
  }

  Lazy(const Lazy&) = delete;

  ~Lazy() { drop(); }

  void start(size_t n, bool loose = false) {
    drop();
    p = (T*)lazy((most = n) * sizeof(T), loose);
  }

  void drop() {
    if (p) done(p);
    p = nullptr;
    most = 0;
  }

  void upto(size_t n) { Grow::upto(p + n); }

  // upto(n); the first `kept` elements move to a new array if there is no room for n, or for `room`.
  void wider(size_t n, size_t kept, size_t room = 0) {
    if (room = std::max(n, room); room > most) {
      Lazy t(room);
      t.upto(kept);
      memcpy(t.p, p, kept * sizeof(T));
      std::swap((Grow&)t, (Grow&)*this);
      std::swap(t.p, p);
      std::swap(t.most, most);
    }
    upto(n);
  }

  // Keeps the first n elements and releases the rest; the array grows no more afterwards.
  void cut(size_t n) {
    if (char *to = (char*)((uintptr_t)(p + n) + 255 & -64), *z = std::max(ready, have); to < z)
      mem_give(to, z - to), end = have = ready = to;
  }

  T& operator[](size_t i) const { return p[i]; }
};

void tl_zone(Pool* z);  // tl_alloc takes from z, until called with null

// Growable 64-byte aligned scratch; use as `static thread_local Buf b;`. Growing discards the contents.
struct Buf {
  void* p = nullptr;
  size_t cap = 0;
  Buf* next = nullptr;
  static inline thread_local Buf* all;  // list of the thread's buffers that hold memory

  // Room for n objects of type T, plus 256 spare bytes.
  template <class T> T* get(size_t n) {
    size_t need = n * sizeof(T) + 256;
    if (need > cap) grow(need);
    return (T*)p;
  }

  __attribute__((noinline, cold)) void grow(size_t need) {
    if (!p) next = all, all = this;
    free(p);
    cap = (need + need / 2 + 4095) & ~(size_t)4095;
    p = aligned_alloc(64, cap);
  }

  // Frees all buffers that the calling thread holds.
  static void drop() {
    for (; all; all = all->next) free(all->p), all->p = nullptr, all->cap = 0;
  }
};

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// db.cpp: writes and maps the file of a database (db.h).

#include "db.h"
#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <thread>
#include <unistd.h>

namespace {
enum : size_t { LOT = 1 << 20, HUGE_PAGE = 2 << 20 };  // bytes written at a time; bytes of a huge page

int fd = -1;
DbHead head;
char* lot;  // the bytes of the part in hand that wait to be written, `held` of them
size_t held;

std::mutex lock;
std::condition_variable changed;
std::deque<std::function<void()>> jobs;  // the first one is running

void write_at(const char* p, size_t n, uint64_t at) {
  for (ssize_t r; n; p += r, n -= r, at += r)
    if ((r = pwrite(fd, p, n, at)) <= 0) {
      if (r && errno == EINTR) r = 0;
      else run_fail("write", "cannot write $", G.db);
    }
}

void writer() {
  guard_thread();
  for (std::unique_lock<std::mutex> hold(lock);;) {
    changed.wait(hold, [] { return !jobs.empty(); });
    std::function<void()>& job = jobs.front();
    hold.unlock();
    job();
    job = nullptr;
    hold.lock();
    jobs.pop_front();
    changed.notify_all();
  }
}

char* pages(size_t n, int rights) {
  void* m = mmap(nullptr, n, rights, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (m == MAP_FAILED) run_fail("memory", "out of memory");
  return (char*)m;
}

// The head of the open file f, checked against its size.
DbHead checked(int f, const char* path) {
  DbHead h;
  struct stat st;
  if (f < 0 || fstat(f, &st) || pread(f, &h, sizeof h, 0) != sizeof h)
    run_fail("read", "$ holds no whole database", path, EXIT_START);
  if (h.form != DB_FORM)
    run_fail("read", "the database $ is not whole, or was made by another version of the program: build it anew", path,
             EXIT_START);
  bool whole = h.bytes == st.st_size && h.bytes >= 2 * DB_PAGE;
  for (auto& x : h.part) whole &= x.at % DB_PAGE == 0 && x.at <= (uint64_t)h.bytes && x.size <= h.bytes - x.at;
  if (!whole) run_fail("read", "the database $ is not whole: build it anew", path, EXIT_START);
  return h;
}
}

void db_make() {
  if ((fd = open(G.db, O_WRONLY | O_CREAT | O_TRUNC, 0644)) < 0) run_fail("write", "cannot write $", G.db, EXIT_START);
  head.bytes = DB_PAGE;
  lot = pages(LOT, PROT_READ | PROT_WRITE);
  std::thread(writer).detach();
}

void db_later(std::function<void()> job) {
  std::lock_guard<std::mutex> hold(lock);
  jobs.push_back(std::move(job));
  changed.notify_all();
}

void db_wait() {
  std::unique_lock<std::mutex> hold(lock);
  changed.wait(hold, [] { return jobs.empty(); });
}

void db_close() {
  db_wait();
  static const char zero[DB_PAGE] = {};
  write_at(zero, DB_PAGE, head.bytes);
  head.bytes += DB_PAGE;
  head.form = DB_FORM;
  write_at((const char*)&head, sizeof head, 0);
  if (close(fd)) run_fail("write", "cannot write $", G.db);
}

void db_write(DbPart part, uint64_t at, const void* p, size_t n) { write_at((const char*)p, n, head.part[part].at + at); }

DbOut::DbOut(DbPart part) : part(part) { head.part[part].at = head.bytes; }

void DbOut::raw(const void* p, size_t n) {
  // What fills the buffer by itself is written from where it lies.
  if (p && n >= LOT) {
    db_write(part, at - held, lot, held);
    db_write(part, at, p, n);
    held = 0;
    at += n;
    return;
  }
  for (size_t k; n; n -= k) {
    k = std::min(n, LOT - held);
    if (p) memcpy(lot + held, p, k), p = (const char*)p + k;
    else memset(lot + held, 0, k);
    at += k;
    if ((held += k) == LOT) db_write(part, at - held, lot, held), held = 0;
  }
}

DbOut::~DbOut() {
  head.part[part].size = at;
  raw(nullptr, -at & DB_PAGE - 1);
  db_write(part, at - held, lot, held);
  held = 0;
  head.bytes += at;
}

std::shared_ptr<char> db_pages(size_t n) {
  n += !n;
  return {pages(n, PROT_READ | PROT_WRITE), [n](char* p) { munmap(p, n); }};
}

DbHead db_check(const char* path) {
  const int f = open(path, O_RDONLY);
  const DbHead h = checked(f, path);
  close(f);
  return h;
}

// Brings a file into the system's cache from start to end, unless samples show that it is there. Network and
// spinning disks serve this faster than the scattered pages that a query asks for.
static void read_in_order(int f, size_t bytes) {
#ifdef RWF_NOWAIT
  bool cached = true;
  for (size_t k = 0; k < 64 && cached; k++) {
    char one;
    const iovec to = {&one, 1};
    cached = preadv2(f, &to, 1, bytes / 64 * k, RWF_NOWAIT) == 1;
  }
  if (cached) return;
  posix_fadvise(f, 0, 0, POSIX_FADV_SEQUENTIAL);
  std::vector<char> piece(1 << 20);
  for (size_t k = 0; k < bytes && pread(f, piece.data(), piece.size(), k) > 0;) k += piece.size();
#endif
}

const char* db_map(size_t before) {
  static char* at;
  static size_t room;
  if (at) {
    if (before > room) run_fail("room", "more residues than the last test can count");
    return at;
  }
  const int f = open(G.db, O_RDONLY);
  head = checked(f, G.db);
  // The file starts at a boundary of huge pages, so that the system can map such pages of the file at once.
  char* m = pages(before + head.bytes + HUGE_PAGE, PROT_READ | PROT_WRITE);
  at = m + before + (-uintptr_t(m + before) & HUGE_PAGE - 1);
  room = at - m;
  if (mmap(at, head.bytes, PROT_READ, MAP_PRIVATE | MAP_FIXED, f, 0) == MAP_FAILED)
    run_fail("device", "cannot map the database $", G.db, EXIT_START);
  // Huge pages if the database, with all its parts, takes no more than half of the memory; else page by page.
  db_ahead = getenv("SS_AHEAD");
  const bool fits = !db_ahead && std::max<double>(db_all, head.bytes) <= .5 * mem_real() * G.side;
  if (getenv("SS_IN_ORDER")) read_in_order(f, head.bytes);
  close(f);
  madvise(at, head.bytes, fits ? MADV_HUGEPAGE : MADV_RANDOM);
  if (!db_ahead) return at;
  // A query reads pages all over these three small parts, and a few long stretches of the trees.
  for (DbPart k : {DB_SEEDS, DB_CHAINS, DB_RANKS}) db_want(at + head.part[k].at, head.part[k].size), db_fetch();
  madvise(at + head.part[DB_TREES].at, head.part[DB_TREES].size, MADV_NORMAL);
  return at;
}

static std::vector<std::pair<uintptr_t, uintptr_t>> wanted;  // whole pages, from and to

void db_want(const void* p, size_t n) {
  const uintptr_t from = uintptr_t(p), file = uintptr_t(db_map()), end = file + head.bytes;
  if (from >= file && from < end && n <= end - from) wanted.push_back({from & -DB_PAGE, from + n + DB_PAGE - 1 & -DB_PAGE});
}

void db_fetch() {
  const uintptr_t most = 1 << 17;  // Linux may fetch no more than this for one call
  std::sort(wanted.begin(), wanted.end());
  for (size_t i = 0; i < wanted.size();) {
    auto [from, to] = wanted[i];
    while (++i < wanted.size() && wanted[i].first <= to) to = std::max(to, wanted[i].second);
    for (; from < to; from += most) madvise((void*)from, std::min(to - from, most), MADV_WILLNEED);
  }
  wanted.clear();
}

const DbHead& db_mapped() { return head; }

extern "C" size_t search_fetch(const char* path, size_t most, const std::atomic<bool>& stop) {
#ifdef __linux__
  enum { POPULATE_READ = 22 };  // madvise code (Linux 5.14 on)
  const int f = open(path, O_RDONLY | O_CLOEXEC);
  DbHead h;
  struct stat st;
  void* m = MAP_FAILED;
  if (f >= 0 && !fstat(f, &st) && (size_t)st.st_size <= most && pread(f, &h, sizeof h, 0) == sizeof h && h.form == DB_FORM)
    m = mmap(nullptr, st.st_size + HUGE_PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  const size_t n = m == MAP_FAILED ? 0 : st.st_size;
  char* at = (char*)m + (-uintptr_t(m) & HUGE_PAGE - 1);
  // As in db_map(), so that the pages come as huge pages.
  if (n && mmap(at, n, PROT_READ, MAP_PRIVATE | MAP_FIXED, f, 0) != MAP_FAILED) {
    madvise(at, n, MADV_HUGEPAGE);
    for (auto& x : h.part)
      for (size_t k = x.at & -HUGE_PAGE; k < n && k < x.at + x.size && !stop; k += HUGE_PAGE)
        if (const size_t piece = std::min<size_t>(HUGE_PAGE, n - k); madvise(at + k, piece, POPULATE_READ))
          madvise(at + k, piece, MADV_WILLNEED);
  }
  if (n) munmap(m, n + HUGE_PAGE);
  if (f >= 0) close(f);
  return n;
#else
  return 0;
#endif
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// db.h: the file of a database (one part of an index), written once by a build, then mapped and read in place.
// The first page is a DbHead. The parts follow, each from a page boundary on, in the order in which the build made them.
// A part consists of records padded with zero bytes to whole cache lines; its first line holds counts (int64).
// Any failure to open, map, read or write ends the run.

#pragma once
#include "common.h"
#include <memory>

// DB_FORM: number of the format; a reader rejects any other. DB_LINE: bytes of a cache line. DB_PAGE: parts start at
// multiples of it, and as many zero bytes end the file, so that vectors may be read past the end of a part.
enum { DB_FORM = 10, DB_LINE = 64, DB_PAGE = 4096 };

// The parts, in the order in which a query needs them.
enum DbPart { DB_SEEDS, DB_CHAINS, DB_RANKS, DB_RECORDS, DB_LINKS, DB_TREES, DB_TABLE, DB_PARTS };

struct DbHead {
  int64_t form, bytes;  // DB_FORM; size of the file

  struct {
    uint64_t at, size;  // size 0: the part is absent
  } part[DB_PARTS];
};

// n bytes rounded up to a multiple of DB_LINE.
inline size_t whole_lines(size_t n) { return (n + DB_LINE - 1) & ~(size_t)(DB_LINE - 1); }

// True while this run builds a database.
inline bool db_building() { return G.db && !G.known; }

// Build. db_make() creates the file G.db. db_later() hands a job to the one thread that writes it; jobs run in the order
// of the calls, and db_wait() returns when all are done. db_close() writes the head, which makes the file whole.
void db_make(), db_later(std::function<void()> job), db_wait(), db_close();
// Inside a job: writes n bytes at offset `at` of a part that an earlier job has made.
void db_write(DbPart part, uint64_t at, const void* p, size_t n);

// Appends one part to the file. To be used inside a job, one at a time.
struct DbOut {
  const DbPart part;
  uint64_t at = 0;  // bytes of the part so far

  explicit DbOut(DbPart part);
  ~DbOut();
  void raw(const void* p, size_t n);  // n bytes as they are; p = null: zero bytes

  // n bytes from p, then zero bytes up to max(n, room) rounded up to whole lines.
  void put(const void* p, size_t n, size_t room = 0) { raw(p, n), raw(nullptr, whole_lines(std::max(n, room)) - n); }

  template <class T> void put(const std::vector<T>& v) { put(v.data(), sizeof(T) * v.size()); }
};

// Zero pages of their own for a job's data; they go back to the system when the last copy is gone.
std::shared_ptr<char> db_pages(size_t n);

// Query. The head of the file at `path`; the run fails if the file is no whole database of this format.
DbHead db_check(const char* path);
// Maps the file G.db, unless that was done, and returns its start; `before` bytes of fresh memory lie in front of it.
const char* db_map(size_t before = 0);
const DbHead& db_mapped();
inline double db_all;  // bytes of all parts of the index, if it has several

// True if the file is read from a disk in small pieces (SS_AHEAD). Steps then name the bytes that they will read next
// with db_want(), and db_fetch() has the system fetch these without waiting. Bytes outside the file are ignored. For the
// main thread alone.
inline bool db_ahead;
void db_want(const void* p, size_t n), db_fetch();

// One part of the mapped file, consumed from the front with take().
struct DbIn {
  const char *p, *end;  // next unread byte; end of the part
  const int64_t* n;  // the counts of the first line

  explicit DbIn(DbPart part) {
    p = db_map() + db_mapped().part[part].at;
    end = p + db_mapped().part[part].size;
    n = take<int64_t>(DB_LINE / 8);
  }

  // Returns the next k values of type T and moves on by whole cache lines; the run fails if the part is too short.
  template <class T> const T* take(size_t k) {
    const T* x = (const T*)p;
    if (p > end || k > size_t(end - p) / sizeof(T))
      run_fail("read", "the database $ is not whole: build it anew", G.db, EXIT_START);
    p += whole_lines(sizeof(T) * k);
    return x;
  }
};

extern std::vector<int32_t> DB_OF;  // by Chain::parent: number in the database, -1 for a query
int db_here(uint32_t chain);  // inverse: chain of this run for a database number, -1 if absent
// Build: by unit, the offset of its wide look rows in the part DB_RECORDS.
extern std::vector<uint64_t> DB_WIDE;

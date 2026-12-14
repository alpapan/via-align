// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// spill.h: arrays, temporary files and sorters for join.cpp that respect a memory limit whatever their length.
// The limit only moves data between memory and disk; it changes no result. Files and sorters hold their data in
// fixed-size chunks from one shared pool while chunks are available, and move to unnamed temporary files otherwise.
// Sorting is by distribution: first by the leading digit as the records arrive, then bin by bin, last digit first; what
// memory cannot hold is written as sorted runs that are merged (Knuth, The Art of Computer Programming, vol. 3,
// sections 5.2.5 and 5.4). Records with equal keys keep their order.

#pragma once
#include "stages.h"
#include <fcntl.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <utility>

namespace spill {
#define HOT inline __attribute__((always_inline))
typedef uint32_t u32;
typedef uint64_t u64;

// BUF: bytes of a reader's or writer's disk buffer, twice the longest line. LEAST: the least room in bytes. AHEAD:
// bytes of pages that may come in between two checks of the memory in use.
enum { BUF = 1 << 17, LEAST = 80000000, AHEAD = 16000000 };

// CHUNK: bytes of a pool chunk; ROOM: its payload, the last 16 bytes being its Tail.
enum { CHUNK = 1 << 15, ROOM = CHUNK - 16 };

// arrays: limit in bytes on all Arrays kept in memory; held: bytes they hold now; top: resident pages above which
// watch() releases mapped pages; fan: number of runs merged at a time.
inline size_t arrays, held, top, fan;
inline std::string where;  // directory in which temporary files are made
inline bool roomy;  // the work is expected to fit in memory

// Maps n bytes of zeroed anonymous memory; large mappings ask for huge pages. Fails the run if there is none.
inline void* fresh(size_t n) {
  void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (p == MAP_FAILED) run_fail("memory", "out of memory");
  if (n > 1 << 26) madvise(p, n, MADV_HUGEPAGE);
  return p;
}

// Ends the run after a failed write in directory `at`, telling a full disk or quota from other errors by errno.
[[noreturn]] inline void no_room(const char* at) {
  if (errno == ENOSPC || errno == EDQUOT) run_fail("disk", "the disk is full at $", at);
  run_fail("write", "cannot write in $", at);
}

// Trailer at offset ROOM of every chunk. Chunks are reused once given back to the pool.
struct Tail {
  char* next;  // next chunk of the same list, or null
  u32 used;  // payload bytes written in this chunk
};

inline Tail& tail(char* c) { return *(Tail*)(c + ROOM); }

// The pool of chunks. Each sorter has some chunks reserved for it; the others are shared by files and sorters.
inline struct Pool {
  char *at, *end, *idle = nullptr;  // unused address range; list of returned chunks
  int64_t shared, sure;  // chunks still free to share; reserved for a sorter
  std::vector<char*> gone;  // idle chunks whose pages went back to the system

  // Returns a chunk with a cleared Tail: an idle one first, then one from gone, then fresh address space.
  char* take() {
    char* c = idle;
    if (c) idle = tail(c).next;
    else if (gone.size()) c = gone.back(), gone.pop_back();
    else if (c = at, (at += CHUNK) > end) run_fail("memory", "out of memory");
    tail(c) = {};
    return c;
  }

  // Moves all idle chunks to gone and releases the whole pages of each contiguous run of them; called when an array is
  // mapped from a file and needs the memory.
  void trim() {
    const size_t was = gone.size(), page = sysconf(_SC_PAGESIZE);
    for (; idle; idle = tail(idle).next) gone.push_back(idle);
    std::sort(gone.begin() + was, gone.end());
    for (size_t i = was, j; i < gone.size(); i = j) {
      for (j = i + 1; j < gone.size() && gone[j] == gone[j - 1] + CHUNK;) j++;
      if (const size_t a = (size_t)gone[i] + page - 1 & -page, b = (size_t)gone[j - 1] + CHUNK & -page; a < b)
        madvise((void*)a, b - a, MADV_DONTNEED);
    }
  }

  void give(char* c) {
    tail(c).next = idle;
    idle = c;
  }
} pool;

// A temporary file: a list of chunks while shared chunks are available, otherwise an unlinked file on disk, which
// vanishes with the process. fd >= 0 means that it lies on disk.
struct File {
  int fd = -1;
  u64 size = 0;  // bytes written
  char *first = nullptr, *last = nullptr;  // chunk list, when in memory

  File(bool disk = !roomy) {
    if (disk) make();
  }

  File(const File&) = delete;

  ~File() {
    while (first) shed();
    if (fd >= 0) close(fd);
  }

  // Creates the disk file in `where` and unlinks it at once.
  void make() {
    std::string s = where + "/ss-link-XXXXXX";
    if ((fd = mkstemp(s.data())) < 0) no_room(where.c_str());
    unlink(s.c_str());
  }

  // Appends n bytes to the disk file.
  void put(const void* p, size_t n) {
    for (ssize_t w; n; p = (const char*)p + w, n -= w, size += w)
      if ((w = pwrite(fd, p, n, size)) <= 0) no_room(where.c_str());
  }

  // Gives the first chunk back to the pool.
  void shed() {
    char* c = first;
    first = tail(c).next;
    pool.give(c);
    pool.shared++;
  }

  // Appends a chunk and returns it. Returns null if the file is on disk; when no shared chunk is left, the chunks held
  // so far are first written to a new disk file.
  char* more() {
    if (fd >= 0) return nullptr;
    if (pool.shared > 0) {
      char* c = pool.take();
      pool.shared--;
      (first ? tail(last).next : first) = c;
      return last = c;
    }
    make();
    size = 0;
    path_note("disk", "% files went to the disk: the memory that the run may hold has no room for them");
    for (; first; shed()) put(first, tail(first).used);
    return nullptr;
  }

  // Empties the file for reuse; a disk file stays on disk.
  void again() {
    while (first) shed();
    if (fd >= 0 && ftruncate(fd, 0)) no_room(where.c_str());
    size = 0;
  }
};

// Buffered writer to a File. A record never crosses a chunk boundary, so it must be read in the sizes in which it was
// written.
struct Put {
  File& f;
  std::unique_ptr<char[]> own;  // buffer of BUF bytes, used when f is on disk
  char *b = nullptr, *p = nullptr, *z = nullptr;  // buffer or chunk: start, write position, end

  Put(File& f) : f(f) {}

  ~Put() { done(); }

  // Flushes the buffer to disk, or records the fill of the current chunk.
  void done() {
    if (f.fd >= 0) f.put(b, p - b);
    else if (b) tail(b).used = p - b, f.size += p - b;
    b = p = z = nullptr;
  }

  // Flushes and takes the next chunk, or the own buffer if the file is on disk.
  __attribute__((noinline)) void more() {
    done();
    if ((b = f.more())) z = b + ROOM;
    else {
      if (!own) own.reset(new char[BUF]);
      z = (b = own.get()) + BUF;
    }
    p = b;
  }

  // Returns k contiguous bytes to be filled in place; the caller then advances p.
  HOT char* room(size_t k) {
    if (__builtin_expect(size_t(z - p) < k, 0)) more();
    return p;
  }

  HOT void raw(const void* x, size_t k) {
    memcpy(room(k), x, k);
    p += k;
  }

  template <class T> HOT void operator()(const T& x) {
    *(T*)room(sizeof x) = x;
    p += sizeof x;
  }
};

// Buffered reader of a File. With last set, chunks are given back to the pool once read. The range [from, to) applies
// to a file on disk; a file in chunks is read whole, and only with from = 0 (otherwise nothing is read).
struct Get {
  File& f;
  u64 at, end;  // disk: read offset, limit; chunks: at != 0 once begun
  bool last;
  std::unique_ptr<char[]> b;  // buffer of BUF bytes; null if f is in chunks
  char *c = nullptr, *p = nullptr, *z = nullptr;  // current chunk; read position and end of data

  Get(File& f, bool last = false, u64 from = 0, u64 to = ~0ull)
      : f(f), at(from), end(std::min(to, f.size)), last(last) {
    if (f.fd >= 0) b.reset(p = z = new char[BUF]);
  }

  // Refill: steps to the next chunk, or moves the unread bytes to the front of the buffer and reads on from disk.
  // Returns the read position, or null at the end (disk: if fewer than n bytes remain).
  __attribute__((noinline)) const char* more(size_t n) {
    if (!b) {
      char* next = c ? tail(c).next : at ? nullptr : f.first;
      if (last && c) f.shed();
      at = 1;
      if (!(c = next)) return p = z = nullptr;
      z = (p = c) + tail(c).used;
      return p;
    }
    memmove(b.get(), p, z - p);
    z = b.get() + (z - p);
    p = b.get();
    for (ssize_t r; at < end && z < p + BUF; z += r, at += r)
      if ((r = pread(f.fd, z, std::min<u64>(p + BUF - z, end - at), at)) <= 0)
        run_fail("device", "cannot read the files of the work in $", where.c_str());
    return size_t(z - p) >= n ? p : nullptr;
  }

  // Pointer to the next n bytes without consuming them, or null at the end.
  HOT const char* see(size_t n) { return __builtin_expect(size_t(z - p) >= n, 1) ? p : more(n); }

  template <class T> HOT bool operator()(T& x) {
    if (!see(sizeof x)) return false;
    x = *(const T*)p;
    p += sizeof x;
    return true;
  }
};

// File-backed arrays release their pages when the process holds too many; the files keep what was written. lock guards
// maps, the list of such mappings (address, bytes); watcher is the thread that runs watch().
inline std::mutex lock;
inline pthread_t watcher;
inline std::vector<std::pair<void*, size_t>> maps;

// Thread body: every millisecond reads the resident page count from /proc/self/statm and, when it exceeds top, releases
// the pages of all file-backed arrays. If the count cannot be read, it releases on every 16th turn.
inline void* watch(void*) {
  const int f = open("/proc/self/statm", O_RDONLY);
  char t[64];
  for (int turn = 1;; turn++, usleep(1000)) {
    const ssize_t n = pread(f, t, 63, 0);
    char* e = n > 0 ? (char*)memchr(t, ' ', n) : nullptr;
    if (e ? (t[n] = 0, strtoull(e, nullptr, 10) <= top) : turn % 16) continue;
    std::lock_guard<std::mutex> g(lock);
    for (auto [p, n] : maps) madvise(p, n, MADV_DONTNEED);
  }
}

// An array of T, zero at first, in anonymous memory while the limit `arrays` allows, else mapped from a file. 4096
// spare bytes follow the data, so a SIMD vector past the end may be read and written.
template <class T> struct Array {
  T* p = nullptr;
  size_t bytes = 0;  // mapped size, spare bytes included
  bool filed = false;  // mapped from a file on disk

  Array() {}

  Array(size_t n) { make(n); }

  Array(const Array&) = delete;

  ~Array() { drop(); }

  // Maps n bytes (plus the spare) of the file fd as a shared mapping, extending the file to that size, registers the
  // mapping in maps and starts the watcher thread at the first use.
  void map(int fd, size_t n) {
    drop();
    pool.trim();
    filed = true;
    bytes = n + 4096;
    if (const int e = fallocate(fd, 0, 0, bytes) ? errno : 0; e == ENOSPC || e == EDQUOT || (e && ftruncate(fd, bytes)))
      no_room(where.c_str());
    if ((p = (T*)mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)) == MAP_FAILED)
      run_fail("memory", "out of memory");
    if (!watcher && pthread_create(&watcher, nullptr, watch, nullptr))
      run_fail("memory", "no thread to watch the memory");
    std::lock_guard<std::mutex> g(lock);
    maps.push_back({p, bytes});
  }

  // Turns the contents of f into the array: a disk file is mapped, chunks are copied. f is left empty.
  void map(File& f) {
    if (f.fd >= 0) {
      map(f.fd, f.size);
      close(f.fd);
      f.fd = -1;
      f.size = 0;
      return;
    }
    make(f.size / sizeof(T) + 1);
    for (char* to = (char*)p; f.first; f.shed()) to = (char*)mempcpy(to, f.first, tail(f.first).used);
    f.size = 0;
  }

  // Allocates n zeroed elements, dropping what the array held.
  void make(size_t n) {
    drop();
    n *= sizeof(T);
    if (held + n + 4096 <= arrays) held += bytes = n + 4096, p = (T*)fresh(bytes);
    else {
      File f(true);
      map(f.fd, n);
      path_note("disk", "% arrays lay in files: the memory that the run may hold has no room for them");
    }
  }

  void drop() {
    if (!p) return;
    std::lock_guard<std::mutex> g(lock);
    if (filed) maps.erase(std::find(maps.begin(), maps.end(), std::pair<void*, size_t>(p, bytes)));
    else held -= bytes;
    munmap(p, bytes);
    p = nullptr;
    filed = false;
  }

  // Replaces the array by one of n elements that keeps the first `keep`.
  void wider(size_t n, size_t keep) {
    Array o(n);
    memcpy((void*)o.p, p, keep * sizeof(T));
    swap(o);
  }

  void swap(Array& o) {
    std::swap(p, o.p);
    std::swap(bytes, o.bytes);
    std::swap(filed, o.filed);
  }

  T& operator[](size_t i) const { return p[i]; }
};

// Sets `where`, the directory for temporary files: the directory of the output file `out`, else the current directory.
inline void place(const char* out) {
  const char* s = strrchr(out, '/');
  where = s ? std::string(out, s - out + (s == out)) : ".";
}

// Shares out `room` bytes of memory: half for the chunks of the pool (address space for half as much again, which may
// be overdrawn while bins are split), a fifth for arrays, a twentieth for the buffers of a merge. streams: the most
// bytes that files and sorters are expected to hold. Fails if room is under LEAST.
inline void limit(double room, double streams) {
  if (room < LEAST) run_fail("memory", "the step needs 100 MB at least");
  room = std::min(room, 8 * streams + 1e9);  // more room than this is of no use
  const int64_t n = room / 2 / CHUNK;
  // Up to four sorters hold chunks at a time: each is sure of a sixteenth, the rest is shared.
  pool.sure = n / 16;
  pool.shared = n - 4 * pool.sure;
  roomy = streams < (double)pool.shared * CHUNK;
  pool.end = (pool.at = (char*)fresh((n + n / 2 + 64) * CHUNK)) + (n + n / 2 + 64) * CHUNK;
  if (streams < 1 << 26) madvise(pool.at, pool.end - pool.at, MADV_NOHUGEPAGE);
  arrays = .2 * room;
  fan = room / 20 / (BUF + 4096);  // runs merged at a time: one read buffer each
  top = (room - std::max<double>(.15 * room, AHEAD)) / sysconf(_SC_PAGESIZE);  // most pages that the run may hold
}

// Sorted runs of records T, one after the other in one file on disk, and their merge by a binary heap. T::key() gives
// the 64-bit sort key.
template <class T> struct Runs {
  std::unique_ptr<File> f;
  std::vector<u64> at{0};  // run r takes bytes at[r] to at[r + 1] of the file
  std::vector<Get> in;  // one reader for each run that is being merged
  std::vector<std::pair<u64, u32>> heap;  // min-heap: (key of a run's next record, index in `in`)
  bool had = false;  // next() has handed out the record at the top of the heap

  static HOT u64 key(const char* p) { return ((const T*)p)->key(); }

  size_t n() const { return at.size() - 1; }

  // The file of the runs, made on disk at first use.
  File& file() {
    if (!f) f.reset(new File(true));
    return *f;
  }

  // Closes the run that was just written: it ends at the present size of the file.
  void ends() {
    at.push_back(f->size);
    path_note("disk", "% runs were sorted apart and merged; their length follows the memory that the run may hold");
  }

  // Sifts the top of the heap down to its place. Equal keys go by the number of the run, so they keep their order.
  void down() {
    for (size_t i = 0, c, n = heap.size(); (c = 2 * i + 1) < n; i = c) {
      c += c + 1 < n && heap[c + 1] < heap[c];
      if (!(heap[c] < heap[i])) break;
      std::swap(heap[c], heap[i]);
    }
  }

  // Starts a merge of the runs from .. to - 1; empty runs are left out of the heap.
  void start(size_t from, size_t to) {
    in.clear();
    heap.clear();
    had = false;
    for (size_t r = from; r < to; r++)
      if (const char* p = in.emplace_back(*f, false, at[r], at[r + 1]).see(sizeof(T)))
        heap.push_back({key(p), r - from});
    std::sort(heap.begin(), heap.end());
  }

  // The next record of the merge in key order, or null at the end. The pointer is valid until the next call.
  __attribute__((noinline)) const char* next() {
    if (had) {
      Get& g = in[heap[0].second];
      g.p += sizeof(T);
      if (const char* p = g.see(sizeof(T))) heap[0].first = key(p);
      else heap[0] = heap.back(), heap.pop_back();
      down();
    }
    if (!(had = heap.size())) return in.clear(), nullptr;
    return in[heap[0].second].p;
  }

  // Merges groups of `fan` runs into a new file, again and again, until at most `fan` runs are left: as many as the
  // memory for read buffers allows in one merge.
  void fewer() {
    while (n() > fan) {
      std::unique_ptr<File> g(new File(true));
      std::vector<u64> now{0};
      for (size_t r = 0; r < n(); r += fan) {
        {
          Put o(*g);
          for (start(r, std::min(r + fan, n())); const char* p = next();) o.raw(p, sizeof(T));
        }
        now.push_back(g->size);
      }
      in.clear();
      f.swap(g);
      at.swap(now);
    }
  }
};

inline int width(u64 x) { return x ? 64 - __builtin_clzll(x) : 0; }  // bits needed to write x; 0 for 0

// Stable sorter of records T by the 64-bit T::key(). Records are distributed into bins by the leading digit of the key
// as they come; on reading, each bin in turn is split further or radix sorted, last digit first. When no chunks are
// left, all that is held is written as a sorted run, and the runs are merged on reading. Use: operator() for each
// record, start(), then next() until null.
template <class T> struct Sorter {
  // PER: records in a chunk. AIM: bytes that a bin should hold. MOST: the most chunks that are sorted at once. FIRST,
  // DIGIT: the most bits of the first digit and of the later ones. SLOT: bits for the place of a record in its chunk.
  // PLACE: bits for chunk and place together.
  enum { PER = ROOM / sizeof(T), AIM = 1 << 17, MOST = 32, FIRST = 11, DIGIT = 11, SLOT = 12, PLACE = SLOT + 6 };

  static_assert(PER < 1 << SLOT && MOST < 1 << PLACE - SLOT, "bits");
  struct Bins;

  // A bin: a linked list of chunks (through Tail::next) that is filled at its end, or finer bins in its place.
  struct Bin {
    char *p = nullptr, *z = nullptr, *first = nullptr;  // write position, end of the last chunk's records, first chunk
    u32 n = 0;  // number of chunks
    std::unique_ptr<Bins> sub;  // the finer bins, once fill() has split this one

    char* last() const { return z - PER * sizeof(T); }  // start of the last chunk
  };

  // 2^b bins over keys from `low` on that span `bits` bits: a key goes by the b leading bits of key - low, and keys
  // beyond the range go to the last bin.
  struct Bins {
    u64 low, most;
    int shift;
    std::vector<Bin> v;

    Bins(u64 low, int bits, int b) : low(low), most((1ull << b) - 1), shift(bits - b), v(most + 1) {}

    Bin& of(u64 k) { return v[std::min((k - low) >> shift, most)]; }
  };

  Bins all;  // the bins of the first digit
  int64_t has = 0;  // chunks that this sorter holds
  Runs<T> r;  // runs on disk, if the chunks ran out
  bool open = true, last = false;  // open: still taking records; last: chunks are freed as they are read
  // State of the reading. item: the sorted places of the current bin, i .. e those still to be handed out; tab: its
  // chunks; walk: the next chunk of a bin whose keys are all equal; now: the current bin; way: the stack of (bins, next
  // index) down to it.
  u64 *item = nullptr, *i = nullptr, *e = nullptr;
  char *tab[MOST + 1], *walk = nullptr;
  Bin* now = nullptr;
  std::vector<std::pair<Bins*, size_t>> way;

  // Bits of a digit for keys of `bits` bits and so many bytes of records, so that a bin holds about AIM bytes.
  static int digit(int bits, double bytes) { return std::min({bits, (int)FIRST, width(bytes / AIM)}); }

  // keys: a value above all keys; about: the expected number of records. Both serve the speed alone. The number of bins
  // also allows for the chunks at hand, taken as half full.
  Sorter(u64 keys, double about)
      : all(0, width(keys),
            digit(width(keys),
                  std::min(about * sizeof(T), (pool.sure + std::max<int64_t>(pool.shared, 0)) * (CHUNK / 2.)))) {}

  Sorter(const Sorter&) = delete;

  ~Sorter() { drop(); }

  // Appends a fresh chunk to b. Chunks beyond the sorter's sure number count against the shared ones.
  void grow(Bin& b) {
    char* c = pool.take();
    pool.shared -= has++ >= pool.sure;
    (b.first ? tail(b.last()).next : b.first) = c;
    b.p = c;
    b.z = c + PER * sizeof(T);
    b.n++;
  }

  // Returns a chunk to the pool, with the reverse bookkeeping of grow().
  void give(char* c) {
    pool.give(c);
    pool.shared += --has >= pool.sure;
  }

  // A new chunk for b; if neither sure nor shared chunks are left, all that is held first goes to disk as a run.
  __attribute__((noinline)) void more(Bin& b) {
    if (has >= pool.sure && pool.shared <= 0) out();
    grow(b);
  }

  // Adds a record.
  HOT void operator()(const T& x) {
    Bin& b = all.of(x.key());
    if (__builtin_expect(b.p == b.z, 0)) more(b);
    *(T*)b.p = x;
    b.p += sizeof x;
  }

  // Frees the chunks of b and of its finer bins, and resets it.
  void empty(Bin& b) {
    for (char* c = b.first; c;) give(std::exchange(c, tail(c).next));
    if (b.sub)
      for (Bin& x : b.sub->v) empty(x);
    b = {};
  }

  // Records in chunk c of bin b: only the last chunk may be partly filled.
  static int count(const Bin& b, char* c) { return tail(c).next ? PER : (b.p - c) / sizeof(T); }

  static HOT u64 key(const char* p) { return ((const T*)p)->key(); }

  // Prepares the next non-empty bin in key order: fills tab with its chunks and item[i .. e) with the places of its
  // records in sorted order (see record()). Returns false when all bins are read.
  __attribute__((noinline)) bool fill() {
    enum { N = MOST * PER };

    static u64* const spare = (u64*)fresh(8 * (MOST << SLOT));  // second buffer of the radix sort
    static u32 at[6][1 << DIGIT];  // digit counts, one table for each pass
    if (!item) item = (u64*)fresh(8 * N);
    for (;;) {
      // A bin of equal keys needs no sorting: it is handed out chunk by chunk, in the order of arrival.
      if (walk) {
        if (last && walk != now->first) give(std::exchange(now->first, walk));
        const int n = count(*now, *tab = walk);
        walk = tail(walk).next;
        e = (i = item) + n;
        for (int k = 0; k < n; k++) i[k] = k;
        return true;
      }
      // Step to the next bin, descending into finer bins where there are any.
      if (last && now) empty(*now);
      now = nullptr;
      while (way.size() && way.back().second == way.back().first->v.size()) way.pop_back();
      if (way.empty()) return false;
      Bin& b = way.back().first->v[way.back().second++];
      if (b.sub) {
        way.push_back({b.sub.get(), 0});
        continue;
      }
      if (!b.n) continue;
      // Find the range of the keys. If the bin is small enough to be sorted at once, the keys are kept in item[];
      // otherwise n is reset after each chunk, so that item[] does not overflow.
      u64 low = ~0ull, high = 0, n = 0;
      const bool many = b.n > MOST;
      for (char* c = b.first; c; c = tail(c).next, n = many ? 0 : n)
        for (const char *p = c, *z = p + count(b, c) * sizeof(T); p < z; p += sizeof(T)) {
          const u64 k = item[n++] = key(p);
          low = std::min(low, k);
          high = std::max(high, k);
        }
      const int bits = width(high - low);
      if (!bits) {
        walk = (now = &b)->first;
        continue;
      }
      // Too many chunks to sort at once: distribute the records into finer bins by the leading bits of key - low, and
      // free the old chunks on the way.
      if (many) {
        std::unique_ptr<Bins> s(new Bins(low, bits, digit(bits, b.n * (CHUNK / 4.))));
        for (char* c = b.first; c; give(std::exchange(c, tail(c).next)))
          for (const char *p = c, *z = p + count(b, c) * sizeof(T); p < z; p += sizeof(T)) {
            Bin& x = s->of(key(p));
            if (x.p == x.z) grow(x);
            memcpy(x.p, p, sizeof(T));
            x.p += sizeof(T);
          }
        b = {};
        b.sub.swap(s);
        way.push_back({b.sub.get(), 0});
        continue;
      }
      now = &b;
      u64 *a = item, *o = spare;
      int c = 0;
      for (char* x = b.first; x; x = tail(x).next) tab[c++] = x;
      // An item packs (key - low) << PLACE | chunk << SLOT | place in the chunk, so that sorting items is stable. Keys
      // too wide to leave room for the place are sorted as (key, place) pairs instead.
      if (bits > 64 - PLACE) {
        std::vector<std::pair<u64, u32>> v(n);
        for (u64 k = 0; k < n; k++) v[k] = {a[k], k / PER << SLOT | k % PER};
        std::sort(v.begin(), v.end());
        for (u64 k = 0; k < n; k++) a[k] = v[k].second;
      } else {
        // The key bits are divided into `turns` digits of w bits each, at most DIGIT bits and fewer for small bins.
        const int most = std::clamp(width(n) - 1, 4, (int)DIGIT), turns = (bits + most - 1) / most,
                  w = (bits + turns - 1) / turns;
        const u64 mask = (1u << w) - 1;
        // More passes than there are count tables, or very few records: a comparison sort of the packed items.
        if (turns > 6 || n < 32) {
          for (u64 k = 0; k < n; k++) a[k] = a[k] - low << PLACE | k / PER << SLOT | k % PER;
          std::sort(a, a + n);
        } else {
          for (int t = 0; t < turns; t++) memset(at[t], 0, 4 << w);
          // One pass packs the items and counts all digits. j turns the running index k into chunk << SLOT | place.
          for (u64 k = 0, j = 0; k < n; j += (1 << SLOT) - PER)
            for (const u64 z = std::min<u64>(k + PER, n); k < z; k++) {
              u64 x = a[k] - low;
              a[k] = x << PLACE | k + j;
              for (int t = 0; t < turns; t++, x >>= w) at[t][x & mask]++;
            }
          // Counting sort, lowest digit first, back and forth between the two buffers.
          for (int t = 0; t < turns; t++, std::swap(a, o)) {
            u32 s = 0, *c = at[t];
            const int by = PLACE + t * w;
            for (u64 d = 0; d <= mask; d++) s += std::exchange(c[d], s);
            for (u64 k = 0; k < n; k++) o[c[a[k] >> by & mask]++] = a[k];
          }
          if (a != item) memcpy(item, a, 8 * n);
        }
      }
      e = (i = item) + n;
      return true;
    }
  }

  // Resets the reading to the first bin in memory. l: this is the last reading, so chunks are freed as they are read.
  void begin(bool l) {
    last = l;
    i = e = nullptr;
    walk = nullptr;
    now = nullptr;
    way = {{&all, 0}};
  }

  // The record named by the low PLACE bits of an item: index in tab, then place in that chunk.
  HOT const char* record(u32 x) const {
    return tab[x >> SLOT & (1 << PLACE - SLOT) - 1] + (x & (1 << SLOT) - 1) * sizeof(T);
  }

  // The next record in key order from the bins in memory, or null at the end.
  HOT const char* mine() { return __builtin_expect(i == e, 0) && !fill() ? nullptr : record(*i++); }

  // A record that will come about k calls later, so that the caller can prefetch what it needs. It stays within the
  // current bin; with runs on disk it returns `now`.
  HOT const T* ahead(const T* now, int k) const { return r.f ? now : (const T*)record(*std::min(i + k, e - 1)); }

  // Writes all records held in memory to disk as one sorted run, which frees their chunks.
  void out() {
    {
      Put o(r.file());
      for (begin(true); const char* p = mine();) o.raw(p, sizeof(T));
    }
    r.ends();
    for (Bin& b : all.v) b = {};
  }

  // Starts a reading from the first record. l: it is the last one, so memory may be freed on the way. The first call
  // ends the input: if there are runs, the rest in memory becomes one more, and they are reduced for one merge.
  void start(bool l = true) {
    if (std::exchange(open, false) && r.n()) out(), r.fewer();
    if (r.n()) r.start(0, r.n());
    else begin(l);
  }

  // The next record in key order, or null at the end. The pointer is valid until the next call.
  HOT const T* next() { return (const T*)(__builtin_expect(!r.f, 1) ? mine() : r.next()); }

  HOT bool next(T& x) {
    const T* p = next();
    return p && (x = *p, true);
  }

  // Frees all chunks, the item buffer and the runs.
  void drop() {
    for (Bin& b : all.v) empty(b);
    if (item) munmap(item, 8 * MOST * PER);
    item = nullptr;
    r = {};
  }
};
}

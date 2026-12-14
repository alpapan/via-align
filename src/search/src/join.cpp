// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// join.cpp: the link step of a query in parts, which merges the lines of several lists into one list with every pair once.
// The scores are computed anew from the families over all lines, without coordinates: the steps of evid.h (knit), kin.h
// and link.h, done in passes over sorted files (spill.h).
// The output depends only on the set of input lines, not on their order, the files they came in, or the memory.
// A stretch or a gap of a chain is packed in 32 bits as from | to << 16, with positions as in the text of the line.

#include "spill.h"
#include "join.h"
#include <deque>
#include <string_view>
#include <sys/wait.h>
#include <tuple>
#include <unordered_map>

namespace {
using namespace spill;
#define PACKED __attribute__((packed))

enum : u32 { NONE = ~0u };  // no value

enum { LONGEST = BUF / 2 - 64, LANES = 16 };  // LONGEST: bytes of a line that always fit the buffer; vector lanes

Joining J;  // the numbers shared with lean_link.h (join.h)
int64_t most_links;

// Number of positions that two stretches share, each packed as from | to << 16; both(x, x) is the length of x.
HOT int both(u32 x, u32 y) {
  return std::max(int(std::min(x >> 16, y >> 16)) - std::max<int>(x & 0xffff, y & 0xffff), 0);
}

// Union-find: returns the head of the set of x, which is its least member, and shortens the path on the way (Tarjan, J
// ACM 22, 215 (1975)).
u32 find(const Array<u32>& up, u32 x) {
  while (up[x] != x) x = up[x] = up[up[x]];
  return x;
}

// Merges the sets of x and y; the lesser head stays.
void unite(const Array<u32>& up, u32 x, u32 y) {
  x = find(up, x), y = find(up, y);
  up[std::max(x, y)] = std::min(x, y);
}

// Makes each of the first n elements a set of its own.
void alone(const Array<u32>& up, u64 n) {
  for (u64 i = 0; i < n; i++) up[i] = i;
}

// A score in whole steps as in kin.h: kin::STEP steps a unit from J.kin.zero on, held within 0 .. kin::QS - 1.
int step(float s) { return std::lrint(std::clamp((s - J.kin.zero) * kin::STEP, 0.f, kin::QS - 1.f)); }

// Calls each(begin, end) for every non-empty line of the text file that a setting names, without its line end. The run
// fails if the file cannot be opened or read.
template <class F> void lines(const char* path, F each) {
  FILE* f = fopen(path, "r");
  char* t = nullptr;
  size_t cap = 0;
  if (!f) run_fail("read", "cannot open $", path, EXIT_START);
  for (ssize_t n; (n = getline(&t, &cap, f)) > 0;) {
    while (n && (t[n - 1] == '\n' || t[n - 1] == '\r')) n--;
    if (n) each(t, t + n);
  }
  if (ferror(f)) run_fail("device", "cannot read $", path);
  fclose(f);
  free(t);
}

// The line of a pair as the family steps read it.
struct Row {
  u32 c[2], sp[2], gp[2];  // chains; stretch covered and longest gap in each
  float own;  // own score of the pair

  union {
    u64 k;  // packed word, bits as in the enum at DIGITS below
    u32 copy;  // as Line::read() leaves it: 1 for a near copy
  };
} PACKED;

// Summary of a parsed line that is kept.
struct Head {
  u32 len, at, end;  // bytes of the line; start and end of its fourth field (score)
  float own;
  int16_t digits;  // the three digits that repeat the own score in steps
  bool row;  // the line takes part in the families
} PACKED;

// 64-bit hash of a text, eight bytes at a time; the result is odd, so never zero.
u64 sum(std::string_view s) {
  u64 k = s.size();
  for (size_t i = 0; i < s.size(); i += 8) {
    u64 w = 0;
    memcpy(&w, s.data() + i, std::min<size_t>(s.size() - i, 8));
    k = (k ^ w) * agg::Tree::MUL;
    k ^= k >> 29;
  }
  return k * agg::Tree::MUL | 1;
}

// Reads all of [p, e) as a finite decimal number into x; false if it is none. Plain decimals of up to 15 characters,
// whose digits 53 bits hold, are read directly, all else by strtod.
bool number(const char* p, const char* e, double& x) {
  const char* s = p + (p < e && (*p == '-' || *p == '+'));
  double m = 0, by = 1;
  bool point = false;
  for (; s < e && e - p <= 15; s++)
    if (*s == '.' && !point) point = true;
    else if ((uint8_t)(*s - '0') < 10) m = 10 * m + (*s - '0'), by *= point ? 10 : 1;
    else break;
  if (s == e && (uint8_t)(e[-1] - '0') < 10) return x = *p == '-' ? -m / by : m / by, true;
  char* to;
  x = strtod(p, &to);
  return to == e && p < e && std::isfinite(x);
}

// General parser of one line: id, id, blocks, score and, in lines of five fields, the own score, with tabs between.
struct Line {
  std::string_view a, b, all;  // the two ids; the whole line
  double score;  // the printed score (fourth field)
  Row r;
  Head h;
  bool stub, bare;  // stub: short line; bare: four fields, no digits for the own score

  // Parses [p, e), a line without its line end; false if it is malformed.
  bool read(const char* p, const char* e) {
    const char* t[5];
    int n = 0;
    all = {p, size_t(e - p)};
    for (const char* s = p; n < 5 && (s = (const char*)memchr(s, '\t', e - s)); s++) t[n++] = s;
    if (n < 3 || n > 4 || t[0] == p || t[1] == t[0] + 1) return false;
    const char* z = n > 3 ? t[3] : e;
    a = {p, size_t(t[0] - p)};
    b = {t[0] + 1, size_t(t[1] - t[0] - 1)};
    r = {};
    u32 to[2] = {}, from[2] = {};
    // Blocks a-b:n, separated by commas; numbers saturate at 65535. Kept of each chain: the first start, the last end
    // and the longest gap of at least J.insert positions (of equal ones the last).
    for (const char* s = t[1] + 1; s < t[2];) {
      u32 v[3];
      const bool more = s > t[1] + 1;
      for (int k = 0; k < 3; k++) {
        const char* was = s;
        for (v[k] = 0; (uint8_t)(*s - '0') < 10; s++) v[k] = std::min(10 * v[k] + (*s - '0'), 65535u);
        if (s == was || (*s != "-:,"[k] && (k < 2 || s != t[2]))) return false;
        s++;
      }
      for (int h : {0, 1}) {
        if (!more) from[h] = v[h];
        else if (const int d = v[h] - to[h]; d >= J.insert && d >= both(r.gp[h], r.gp[h])) r.gp[h] = to[h] | v[h] << 16;
        to[h] = std::min(v[h] + v[2], 65535u);
      }
    }
    if (!to[0] || !number(t[2] + 1, z, score)) return false;
    for (int h : {0, 1}) r.sp[h] = from[h] | to[h] << 16;
    // has: the score has five decimals, of which the last three digits repeat the own score in steps of 1 / J.pair from
    // J.lowest on; under a negative score they count down from J.pairs - 1.
    const bool has = z - t[2] > 7 && z[-6] == '.' && (uint8_t)(z[-1] - '0') < 10 && (uint8_t)(z[-2] - '0') < 10 &&
                     (uint8_t)(z[-3] - '0') < 10;
    int x = has ? z[-3] * 100 + z[-2] * 10 + z[-1] - '0' * 111 : -1;
    double own = J.lowest - 1;
    bare = n == 3 && !has;
    if (n > 3) {
      if (stub = e - z > 5 && !memcmp(z + 1, "stub:", 5); !number(z + 1 + 5 * stub, e, own)) return false;
      // Four fields: the own score is the middle of the step that the digits name; digits 0, or none, mark a short
      // line.
    } else if (stub = x <= 0; !stub) own = J.lowest + ((t[2][1] == '-' ? J.pairs - 1 - x : x) + .5) / J.pair;
    r.own = own;
    x = has && t[2][1] == '-' ? J.pairs - 1 - x : x;
    r.copy = has && r.own >= J.near && x & 1;  // odd digits from J.near on mark a near copy
    // Without digits in the text they are made from the own score, even from J.near on.
    if (!has) x = std::clamp<int>((r.own - J.lowest) * J.pair, 0, J.pairs - 1), x &= r.own >= J.near ? ~1 : ~0;
    // Last member (row): the ids differ and the own score reaches J.lowest, in a short line J.node.
    h = {u32(e - p), u32(t[2] + 1 - p), u32(z - p), r.own, (int16_t)x, a != b && r.own >= (stub ? J.node : J.lowest)};
    return true;
  }
};

// One input list. The lists are read twice, to score the lines and to print them.
struct Input {
  const char* name;
  u64 to;  // its bytes
};

// All input lists and the buffer through which they are read.
struct Text {
  enum { SLACK = 128, MOST_ID = 255 };  // SLACK: spare bytes on either side of buf; MOST_ID: bytes of an id

  std::vector<Input> in;
  u64 bytes = 0;  // bytes of all inputs
  double a_line = 1;  // mean bytes of a line, estimated from a sample
  char* const buf = (char*)fresh(BUF + 2 * SLACK) + SLACK;

  // Opens every list and counts line ends in the first BUF bytes of each list until 8 * BUF bytes have been sampled.
  Text(int files, char** names) {
    u64 seen = 0, ends = 0;
    for (int f = 0; f < files; f++) {
      const int fd = open(names[f], O_RDONLY);
      struct stat st;
      Input& x = in.emplace_back(Input{names[f], 0});
      if (fd < 0 || fstat(fd, &st)) run_fail("read", "cannot open $", x.name, EXIT_START);
      x.to = st.st_size;
      if (const ssize_t r = seen < 8 * BUF ? pread(fd, buf, std::min<u64>(BUF, x.to), 0) : 0; r > 0)
        seen += r, ends += std::count(buf, buf + r, '\n');
      bytes += x.to;
      close(fd);
    }
    a_line = (seen + 1.) / (ends + 1);
  }

  // Calls whole(p, z, name) on runs of whole lines with their line ends, list by list. A line that is too long arrives
  // as an empty line; text behind the last line end of a list is not delivered (first: and is reported). The run fails
  // if a file has changed its size since it was opened.
  template <class F> void read_all(F whole, bool first) {
    for (const Input& x : in) {
      const int fd = open(x.name, O_RDONLY);
      size_t has = 0;
      bool skip = false;
      struct stat st;
      if (fd < 0 || fstat(fd, &st) || (u64)st.st_size != x.to)
        run_fail("device", "$ has changed while it was read", x.name);
      for (u64 at = 0; at < x.to;) {
        const ssize_t r = pread(fd, buf + has, std::min<u64>(BUF - has, x.to - at), at);
        if (r <= 0) run_fail("device", "cannot read $", x.name);
        char *p = buf, *z = p + has + r, *e = (char*)memrchr(p, '\n', z - p);
        at += r;
        if (e && std::exchange(skip, false)) p = (char*)memchr(p, '\n', z - p);
        if (e) whole(p, e + 1, x.name), p = e + 1;
        if (z - p > LONGEST) p = z, skip = true;
        memmove(buf, p, has = z - p);
      }
      if (first && (has || skip))
        fail_note("lines", "% lists end within a line, which was left out; the first: $", 1, 0, x.name);
      close(fd);
    }
  }
};

// Checks the free space on disk: `work` bytes for the temporary files and `list` bytes for the output, added where both
// lie on one device; the run fails if it is too little. No check on a file system that does not report its size.
void room(double work, double list, const char* out) {
  const std::string o = out;
  const size_t s = o.rfind('/');
  const std::string at[2] = {where, s == o.npos ? "." : o.substr(0, s + !s)};
  struct stat st[2];
  struct statvfs v;
  double need[2] = {work, list};
  // a missing folder is not reported here
  if (stat(at[0].c_str(), st) || stat(at[1].c_str(), st + 1)) return;
  if (st[0].st_dev == st[1].st_dev) need[1] += std::exchange(need[0], 0);
  for (int k : {0, 1})
    if (need[k] > 0 && !statvfs(at[k].c_str(), &v) && v.f_blocks && need[k] > (double)v.f_bavail * v.f_frsize) {
      info_note("disk", "the step may need % MB on a disk that has % MB free", need[k] / 1e6 + 1,
                v.f_bavail * 1e-6 * v.f_frsize);
      run_fail("disk", "too little room on the disk at $",
               at[k].c_str());
    }
}

// Numbers the ids in the order in which they first come: an open-addressing table keyed by a 64-bit hash of the id (key
// 0: empty slot; the texts are not compared). The texts go to a file, each as a length byte and its bytes.
struct Names {
  struct Slot {
    u64 key;
    u32 n;
  } PACKED;

  Array<Slot> t;
  u64 size = 1 << 12, n = 0;  // slots (a power of two); ids so far
  File text;
  Put put{text};

  Names() { t.make(size); }

  // The slot of key k, or the empty slot where it belongs; linear probing from bits 20 and up of the key.
  Slot& slot(u64 k) {
    u64 i = (k >> 20) & size - 1;
    while (t[i].key && t[i].key != k) i = i + 1 & size - 1;
    return t[i];
  }

  // Enters a new id and returns its number; the table doubles when it is over half full.
  __attribute__((noinline)) u32 add(Slot& s, u64 k, std::string_view id) {
    char x[Text::MOST_ID + 1] = {(char)id.size()};
    memcpy(x + 1, id.data(), id.size());
    put.raw(x, id.size() + 1);
    s = {k, (u32)n};
    if (2 * ++n > size) {
      Array<Slot> was(2 * size);
      was.swap(t);
      size *= 2;
      for (u64 i = 0; i < size / 2; i++)
        if (was[i].key) slot(was[i].key) = was[i];
    }
    if (n >> 31) run_fail("room", "more chains than the numbers hold");
    return n - 1;
  }

  // The number of the id whose hash is k; a new id is entered.
  u32 of(u64 k, std::string_view id) {
    Slot& s = slot(k);
    return __builtin_expect(s.key != 0, 1) ? s.n : add(s, k, id);
  }
};

// Bits of the packed word k of a line or of a row; Cand::k also holds COPY, ROW and KIND.
enum : u64 {
  DIGITS = 1023,  // mask: the three digits
  FIVE = 1 << 10,  // the line has five fields
  HIDDEN = 1 << 11,  // the line is not printed (it names no query)
  LINE = 12,  // shift: the number of the line
  LESS = 50,  // shift, rows: steps by which the pair's worst whole line is lower
  FINE = 64,
  COPY = 1ull << 60,  // near copy
  ROW = 1ull << 61,  // takes part in the families
  KIND = 62  // shift: WHOLE, FOREIGN or SHORT
};

float twice, upto;  // score taken off per step of the LESS field; the most taken off

// The own score with which a pair is heard in the families: lowered by its LESS field, but not to under J.node.
HOT float heard(float own, u64 k) {
  return std::max(own - std::min(twice * (k >> LESS & DIGITS), upto), std::min(own, J.node));
}

// Kinds of a line, the better first: a whole line, one of four fields that does not tell its own score, a short line.
enum { WHOLE, FOREIGN, SHORT };

u64 chains;  // number of chains, the base of Cand::key()

// A parsed line as a candidate for the line of its pair; c, sp, gp, own as in Row.
struct Cand {
  u32 c[2], sp[2], gp[2];
  float own;
  int32_t score;  // printed score; quick() stores it in units of 1e-5
  u64 k, sum;  // k: packed word (see DIGITS); sum: breaks the last ties

  // Sort key of the pair.
  u64 key() const { return c[0] * chains + c[1]; }

  // True if this line is preferred: the better kind, then the higher own score, the higher score, the lesser sum.
  bool beats(const Cand& o) const {
    return std::tuple(k >> KIND, -own, -score, sum) < std::tuple(o.k >> KIND, -o.own, -o.score, o.sum);
  }
};

struct Strong {
  u32 c[2];
  uint8_t x;
} PACKED;

// By chain: the text of its id (id_text, id_at), its first node, the links that had no say (lost). owner: the chain of
// a family.
Array<char> id_text;
Array<u64> id_at;
Array<u32> first_node, owner, lost;

// What is printed of a line, sorted by its number: the number from bit AT on, whether it has five fields, the sign,
// then hundredths of the score (AS_IS: the line stays as it came) and the three digits.
struct Res {
  enum : u64 { AT = 26, FIELDS = 1 << 25, MINUS = 1 << 24, AS_IS = 16383 };

  u64 v;

  u64 key() const { return v >> AT; }
};

// Unaligned loads of eight and of four bytes.
u64 load(const char* p) {
  u64 w;
  memcpy(&w, p, 8);
  return w;
}

u32 half(const char* p) {
  u32 w;
  memcpy(&w, p, 4);
  return w;
}

// Sets the digits, COPY, ROW and the kind in c.k as Line::read() would. x: the three digits, counted upwards; has: they
// stood in the text.
HOT void flags(Cand& c, bool stub, bool has, int x) {
  const bool copy = has && c.own >= J.near && x & 1;
  c.k |= x | (copy ? COPY : 0) | (c.own >= (stub ? J.node : J.lowest) ? ROW : 0) | u64(stub ? SHORT : WHOLE) << KIND;
}

// Sixteen odd 32-bit multipliers for text_sum(), from the high halves of successive powers of agg::Tree::MUL.
struct Weights {
  alignas(64) u64 w[16];

  Weights() {
    u64 z = 1;
    for (u64& x : w) x = (z *= agg::Tree::MUL) >> 32 | 1;
  }
} const BY;

// 64-bit hash of the text [p, e): for every 64 bytes the eight sums are rotated by 5 bits, and each 32-bit word is
// added times the multiplier of its place. Up to 63 bytes behind e are loaded and masked off.
HOT u64 text_sum(const char* p, const char* e) {
  __m512i s = _mm512_set1_epi64(e - p);
  for (; p < e; p += 64) {
    const __m512i x = _mm512_maskz_mov_epi8(_bzhi_u64(~0ull, std::min<size_t>(e - p, 64)), _mm512_loadu_si512(p));
    s = _mm512_add_epi64(_mm512_add_epi64(_mm512_rol_epi64(s, 5), _mm512_mul_epu32(x, _mm512_load_si512(BY.w))),
                         _mm512_mul_epu32(_mm512_srli_epi64(x, 32), _mm512_load_si512(BY.w + 8)));
  }
  return _mm512_reduce_add_epi64(s);
}

// Fast parser of the blocks from s on (a-b:n, commas between, a tab behind; numbers of one to four digits): fills c.sp
// and c.gp. Returns the place behind the tab, or null for any other form. It loads a few bytes before s and up to a
// vector behind the text, so the buffer needs spare bytes (Text::SLACK).
HOT const char* stretches(const char* s, Cand& c) {
  const __m512i zero = _mm512_set1_epi8('0'), nine = _mm512_set1_epi8(9);
  u32 from = NONE, to = 0;  // start and end so far: chain 0 low, chain 1 high 16 bits
  int gap[2] = {J.insert, J.insert};  // length that a gap must reach to be kept
  c.gp[0] = c.gp[1] = 0;
  auto hole = [&](int h, int a, int b) {
    if (b - a >= gap[h]) gap[h] = b - a, c.gp[h] = a | b << 16;
  };
#if SS_NATIVE
  // Constants: the separators in their order; for the 16-bit lanes 2i, 2i + 1 (the two chains of block i) the lanes of
  // v that hold the start, the length, and the start of the next block.
  struct Tab {
    alignas(64) char signs[64];
    alignas(64) uint16_t at[32], len[32], next[32];

    constexpr Tab() : signs(), at(), len(), next() {
      for (int j = 0; j < 64; j++) signs[j] = "-:,"[j % 3];
      for (int j = 0; j < 32; j++) at[j] = j / 2 * 3 + j % 2, len[j] = j / 2 * 3 + 2, next[j] = at[j] + 3;
    }
  };

  static constexpr Tab T;
  auto get = [](const void* p) { return _mm512_loadu_si512(p); };
  // Each round takes the whole blocks within 64 bytes, up to the tab or the last comma, all numbers side by side.
  for (u64 tabs = 0; !tabs;) {
    const __m512i x = get(s);
    const u64 digit = _mm512_cmple_epu8_mask(_mm512_sub_epi8(x, zero), nine);
    tabs = _mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8('\t'));
    const int end =
        tabs ? __builtin_ctzll(tabs) : 63 - __builtin_clzll(_mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8(',')) | 1);
    // sign: the bytes up to there that are no digits; m1 .. m4: bytes with at least one .. four digits just before.
    const u64 sign = _bzhi_u64(~digit, end + 1), m1 = digit << 1, m2 = m1 & digit << 2, m3 = m2 & digit << 3,
              m4 = m3 & digit << 4;
    const u32 n = __builtin_popcountll(sign), k = n * 43 >> 7;  // n separators, k = n / 3 blocks
    // Refused: a separator without a digit or with over four before it, a count that is no multiple of three,
    // separators out of order (the last one, comma or tab, is not compared).
    if (sign & (~m1 | m4 & digit << 5) || n != 3 * k ||
        _mm512_mask_cmpneq_epi8_mask(_bzhi_u64(~0ull, n - 1), _mm512_maskz_compress_epi8(sign, x), get(T.signs)))
      return nullptr;
    // For every separator, the value of the two digits that end `by` bytes before it (absent digits count 0), one
    // 16-bit lane a number.
    auto two = [&](int by, u64 a, u64 b) {
      const __m512i y =
          _mm512_add_epi8(_mm512_maskz_sub_epi8(a, get(s - by), zero),
                          _mm512_mullo_epi16(_mm512_maskz_sub_epi8(b, get(s - by - 1), zero), _mm512_set1_epi16(10)));
      return _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi8(sign, y)));
    };
    // v: the numbers a, b, n of all blocks in turn; ends: start plus length; next: the starts of the following block.
    const __m512i v = _mm512_add_epi16(two(1, m1, m2), _mm512_mullo_epi16(two(3, m3, m4), _mm512_set1_epi16(100))),
                  ends =
                      _mm512_add_epi16(_mm512_permutexvar_epi16(get(T.at), v), _mm512_permutexvar_epi16(get(T.len), v)),
                  next = _mm512_permutexvar_epi16(get(T.next), v);
    const u32 first = _mm_cvtsi128_si32(_mm512_castsi512_si128(v));
    if (from == NONE) from = first;
    else hole(0, to & 0xffff, first & 0xffff), hole(1, to >> 16, first >> 16);
    // Gaps between blocks of this round that reach J.insert are looked at one by one.
    if (u32 z = _mm512_mask_cmpge_epi16_mask(_bzhi_u32(~0u, 2 * k - 2), _mm512_sub_epi16(next, ends),
                                             _mm512_set1_epi16(J.insert))) {
      alignas(64) uint16_t a[32], b[32];
      _mm512_store_si512(a, ends);
      _mm512_store_si512(b, next);
      for (; z; z &= z - 1) {
        const int j = __builtin_ctz(z);
        hole(j & 1, a[j], b[j]);
      }
    }
    // The ends of the last block, both chains in one 32-bit lane.
    to = _mm_cvtsi128_si32(_mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_set1_epi32(k - 1), ends)));
    s += end + 1;
  }
#else
  // Form for the other builds, block by block. m: the bytes among the 64 at s that are no digits; LAST keeps the bit
  // scans defined.
  const u64 LAST = 1ull << 63;
  u32 at = 0, bad = 0;
  auto signs = [&] { return _mm512_cmpgt_epu8_mask(_mm512_sub_epi8(_mm512_loadu_si512(s), zero), nine) | LAST; };
  for (u64 m = signs();;) {
    const u32 e0 = __builtin_ctzll(m);
    m = m & m - 1 | LAST;
    const u32 e1 = __builtin_ctzll(m);
    m = m & m - 1 | LAST;
    const u32 e2 = __builtin_ctzll(m);
    m = m & m - 1 | LAST;
    // digits that each number lacks of four; valid: 0 .. 3
    const u32 l0 = at + 4 - e0, l1 = e0 + 5 - e1, l2 = e1 + 5 - e2;
    // The number whose last digit stands before s[e]: four bytes are loaded and the first l of them cleared.
    auto four = [&](u32 e, u32 l) {
      const u32 w = (half(s + e - 4) ^ 0x30303030) >> 8 * (l & 3) << 8 * (l & 3);
      return (w & 255) * 1000 + (w >> 8 & 255) * 100 + (w >> 16 & 255) * 10 + (w >> 24);
    };
    bad |= (l0 | l1 | l2) & ~3u | (s[e0] ^ '-') | (s[e1] ^ ':');
    const u32 first = four(e0, l0) | four(e1, l1) << 16;
    if (from == NONE) from = first;
    else hole(0, to & 0xffff, first & 0xffff), hole(1, to >> 16, first >> 16);
    to = first + four(e2, l2) * 0x10001;
    at = e2 + 1;
    if (s[e2] != ',' || bad) break;
    if (at > 48) s += at, at = 0, m = signs();  // a valid block has at most 15 bytes, so it fits behind 48
  }
  if (s += at; bad || s[-1] != '\t') return nullptr;
#endif
  c.sp[0] = from & 0xffff | to << 16;
  c.sp[1] = from >> 16 | to & 0xffff0000;
  return to & 0xffff ? s : nullptr;  // null if the end in chain 0 is 0
}

// Fast parser of a line in the exact form that lists print: two ids whose tabs lie within 64 bytes, blocks, a score of
// eight characters (a digit or '-', a digit, '.', five decimals), an own score of seven with four decimals, with or
// without "stub:" before it, and a newline. Returns the place of the newline, or null: then Line::read() takes the
// line. t0, t1: offsets of the tabs behind the ids.
HOT const char* quick(const char* p, Cand& c, int& t0, int& t1) {
  const u64 LAST = 1ull << 63,
            m = _mm512_cmplt_epu8_mask(_mm512_sub_epi8(_mm512_loadu_si512(p), _mm512_set1_epi8('\t')),
                                       _mm512_set1_epi8(2)) |
                LAST;  // tabs and newlines
  t0 = __builtin_ctzll(m);
  t1 = __builtin_ctzll(m & m - 1 | LAST);
  const char* s;
  if (!t0 || t1 <= t0 + 1 || p[t0] != '\t' || p[t1] != '\t' || !(s = stretches(p + t1 + 1, c))) return nullptr;
  // sign: which of the 32 bytes from the score on are no digits.
  const u32 sign =
      _mm512_cmpgt_epu8_mask(_mm512_sub_epi8(_mm512_loadu_si512(s), _mm512_set1_epi8('0')), _mm512_set1_epi8(9));
  auto d = [&](int i) { return s[i] - '0'; };
  // six bytes compared: tab and "stub:"
  const bool minus = *s == '-', stub = load(s + 8) << 16 == load("\tstub:..") << 16;
  if ((sign & 0x1ff) != (0x104u | minus) || s[2] != '.' || s[8] != '\t') return nullptr;
  const int three = d(5) * 100 + d(6) * 10 + d(7),
            all = (minus ? 0 : d(0) * 1000000) + d(1) * 100000 + d(3) * 10000 + d(4) * 1000 + three;
  s += 9 + 5 * stub;
  const bool less = *s == '-';
  if ((sign >> 9 + 5 * stub & 0xff) != (0x84u | less) || s[2] != '.' || s[7] != '\n') return nullptr;
  const float own = ((less ? 0 : d(0) * 100000) + d(1) * 10000 + d(3) * 1000 + d(4) * 100 + d(5) * 10 + d(6)) / 1e4;
  c.own = less ? -own : own;
  c.score = minus ? -all : all;
  c.k = FIVE;
  flags(c, stub, true, minus ? J.pairs - 1 - three : three);
  return s + 7;
}

// sum() of an id that lies in the buffer: up to eight bytes are hashed from one load, which may read behind the id.
HOT u64 key_of(const char* p, size_t n) {
  if (n > 8) return sum({p, n});
  u64 k = (n ^ _bzhi_u64(load(p), 8 * n)) * agg::Tree::MUL;
  k ^= k >> 29;
  return k * agg::Tree::MUL | 1;
}

// J.kin.close in steps as in step(), rounded down and held within 1 .. kin::QS - 1.
int close_from() { return std::clamp<int>((J.kin.close - J.kin.zero) * kin::STEP, 1, kin::QS - 1); }

// Stage gather and pairs: parses every input line into a Cand, numbers the chains, sorts the lines by pair and keeps
// the best line of each pair. That line goes to `rows` if it takes part in the scoring; otherwise it is queued in `res`
// to be printed unchanged. `lines` returns the number of lines read. Chains are numbered by the order of their ids,
// with related chains side by side, so that their nodes share pages.
void gather(Text& text, File& rows, std::unique_ptr<Sorter<Res>>& res, u64& lines) {
  File all, strong;  // all parsed lines; the pairs that score at least J.kin.sure
  Array<u32> now;  // number of a chain as first seen to its final number
  Array<uint8_t> asked;  // by first number: 1 if SET.queries names the chain
  int64_t foreign = 0;
  // Three score thresholds, in steps of step(), at which chains are clustered for the numbering below.
  const int bar[3] = {step(J.kin.sure), step(J.kin.mid), close_from()};
  {
    Names id;
    {
      Put A(all), S(strong);
      text.read_all(
          [&](const char* p, const char* z, const char* name) {
            // The key and number of the previous line's ids are kept, so that a repeated id is not looked up again.
            u64 key0 = 0, key1 = 0, at = lines;
            u32 was0 = 0, was1 = 0;
            for (const char* e; p < z; p = e + 1, at++) {
              Cand& c = *(Cand*)A.room(sizeof(Cand));
              int t0, t1;
              // quick() parses lines in the form that this program prints; any other line goes through the general
              // Line::read().
              if (__builtin_expect(!(e = quick(p, c, t0, t1)), 0)) {
                e = (const char*)memchr(p, '\n', z - p);
                const char* end = e - (e > p && e[-1] == '\r');
                Line l;
                if (end - p > LONGEST || !l.read(p, end) || std::max(l.a.size(), l.b.size()) > Text::MOST_ID) {
                  fail_note("lines", "% lines that are no lines of a list, or too long, were left out; the first in $",
                            1, 0, name);
                  continue;
                }
                c = {{},
                     {l.r.sp[0], l.r.sp[1]},
                     {l.r.gp[0], l.r.gp[1]},
                     l.r.own,
                     // score in units of 1e-5; the clamp keeps it in 32 bits
                     (int32_t)std::lrint(std::clamp(l.score, -2e4, 2e4) * 1e5),
                     l.h.end < l.h.len ? FIVE : 0};
                t0 = l.a.size();
                t1 = t0 + 1 + l.b.size();
                flags(c, l.stub, l.r.copy, l.h.digits);
                if (l.bare) c.k = c.k & ~(3ull << KIND) | (u64)FOREIGN << KIND;
              }
              const u64 k0 = key_of(p, t0), k1 = key_of(p + t0 + 1, t1 - t0 - 1);
              if (k0 != key0) was0 = id.of(key0 = k0, {p, size_t(t0)});
              if (k1 != key1) was1 = id.of(key1 = k1, {p + t0 + 1, size_t(t1 - t0 - 1)});
              // The line number goes into the flags; a line of a chain with itself is never a row.
              const u64 k = (c.k | at << LINE) & ~(k0 == k1 ? ROW : 0);
              const float own = c.own;
              c.c[0] = was0;
              c.c[1] = was1;
              c.k = k;
              c.sum = text_sum(p, e);
              A.p += sizeof c;
              if (own >= J.kin.sure - 1 && k & ROW && step(own) >= bar[0]) S(Strong{{was0, was1}, (uint8_t)step(own)});
            }
            lines = at;
          },
          true);
    }
    // A line number must fit into the bits above Res::AT.
    if (lines >> (64 - Res::AT)) run_fail("room", "more lines than the numbers hold");
    stage("pairs");
    chains = id.n;
    id.put.done();
    now.make(chains);
    asked.make(chains), ::lines(SET.queries, [&](const char* p, const char* e) {
      if (const auto& s = id.slot(sum({p, size_t(e - p)})); s.key) asked[s.n] = 1;
    });
    id.t.drop();
    // id_text holds each id as a length byte followed by its text, in the order of first numbers. Sort by text:
    // now[first number] = rank of the id.
    {
      struct Id {
        u64 at;
        u32 n, len;
      };

      Array<char>& t = id_text;
      t.map(id.text);
      Array<Id> v(chains);
      u64 at = 0;
      for (u32 c = 0; c < chains; c++) v[c] = {at + 1, c, (uint8_t)t[at]}, at += v[c].len + 1;
      std::sort(v.p, v.p + chains, [&](const Id& a, const Id& b) {
        return std::string_view(&t[a.at], a.len) < std::string_view(&t[b.at], b.len);
      });
      for (u32 c = 0; c < chains; c++) now[v[c].n] = c;
    }
    // Union-find at the three thresholds over the strong pairs; chains are then sorted by the heads of their sets from
    // the loosest level to the tightest, then by id rank, which puts relatives side by side.
    Array<u32> up[3], to(chains);

    struct Key {
      u32 k[4];
    };

    Array<Key> v(chains);
    Strong s;
    for (auto& x : up) x.make(chains), alone(x, chains);
    for (Get g(strong, true); g(s);)
      for (int l = 0; l < 3 && s.x >= bar[l]; l++) unite(up[l], now[s.c[0]], now[s.c[1]]);
    for (u32 c = 0; c < chains; c++) v[c] = {find(up[0], c), find(up[1], c), find(up[2], c), c};
    std::sort(v.p, v.p + chains,
              [](const Key& a, const Key& b) { return std::lexicographical_compare(a.k, a.k + 4, b.k, b.k + 4); });
    for (u32 c = 0; c < chains; c++) to[v[c].k[3]] = c;
    for (u32 c = 0; c < chains; c++) now[c] = to[now[c]];
    // id_at[final number] = offset of the length byte of the id in id_text.
    id_at.make(chains);
    u64 at = 0;
    for (u32 c = 0; c < chains; c++) id_at[now[c]] = at, at += (uint8_t)id_text[at] + 1;
  }
  Sorter<Cand> by(chains * chains, all.size / sizeof(Cand));
  Cand c, best;
  res.reset(new Sorter<Res>(lines, lines));
  // Renumber the chains of every line, put the lower number first (stretches and gaps change sides with it), and sort.
  // A line is printed if at least one of its chains is a query.
  for (Get g(all, true); g(c); by(c)) {
    if (asked.p && asked[c.c[0]] + asked[c.c[1]] < 1) c.k |= HIDDEN;
    c.c[0] = now[c.c[0]];
    c.c[1] = now[c.c[1]];
    if (c.c[0] > c.c[1]) std::swap(c.c[0], c.c[1]), std::swap(c.sp[0], c.sp[1]), std::swap(c.gp[0], c.gp[1]);
  }
  all.again();
  Put R(rows);
  by.start();
  // One turn per pair: best = the line that beats the others, low = the lowest own score among its whole lines.
  for (bool more = by.next(c); more;) {
    float low = c.k >> KIND == WHOLE ? c.own : INFINITY;
    for (best = c; (more = by.next(c)) && c.c[0] == best.c[0] && c.c[1] == best.c[1];) {
      if (c.k >> KIND == WHOLE) low = std::min(low, c.own);
      if (c.beats(best)) best = c;
    }
    // best own score minus low, in steps of 1 / FINE
    const u64 less = std::clamp((best.own - low) * FINE, 0.f, (float)DIGITS);
    if (best.k & ROW)
      R(Row{{best.c[0], best.c[1]},
            {best.sp[0], best.sp[1]},
            {best.gp[0], best.gp[1]},
            best.own,
            best.k & ~(3ull << KIND | ROW) | less << LESS});
    // No row: the line keeps its text (Res::AS_IS in the field of the hundredths), unless it is left unprinted.
    else if (foreign += best.k >> KIND == FOREIGN; !(best.k & HIDDEN))
      (*res)({(best.k & COPY - 1) >> LINE << Res::AT | Res::AS_IS << 10});
  }
  R.done();
  if (foreign)
    info_note(
        "lines",
        "% lines of four fields do not tell the pair's own score: they stay as they are, and have no say in families",
        foreign);
}

int64_t shown;  // lines that are printed

// Queues score s for the line whose flags are k, in the printed form: line number, five-field flag, sign, hundredths of
// |s| (s clamped to -9.99 .. 99.9) from bit 10 on, and the three digits in the low bits. Under zero the digits count
// down from J.pairs - 1. Lines marked as unprinted are skipped.
void scored(Sorter<Res>& to, u64 k, float s) {
  if (k & HIDDEN) return;
  const float x = std::clamp(s, -9.99f, 99.9f);
  const u64 w = lrintf(fabsf(x) * 1e4f) / 100, minus = std::signbit(x), d = k & DIGITS;
  shown += x + .02f >= SET.from;
  to({k >> LINE << Res::AT | (k & FIVE ? Res::FIELDS : 0) | (minus ? Res::MINUS : 0) | w << 10 |
      (minus ? J.pairs - 1 - d : d)});
}

// A row between two nodes u and v (node = a stretch of a chain shared by the ends of rows): the stretches of the line
// on both chains (from | to << 16), the own score, the flags of the line.
struct Link {
  u32 u, v, sp[2];
  float own;
  u64 k;
} PACKED;

// One end of a link whose score is heard: node u, partner v, score x in steps of step(). Sorted by u, then by falling
// x.
struct Side {
  u32 u, v;
  uint8_t x;

  u64 key() const { return (u64)u << 8 | 255 - x; }
} PACKED;

// One end of a link of score J.kin.sure or more: as Side, with the stretch sp and longest gap gp of the line on u. at =
// 2 * number of the link + end (0 or 1).
struct End {
  u32 u, v, sp, gp;
  u64 at;
  uint8_t x;

  u64 key() const { return (u64)u << 8 | 255 - x; }
} PACKED;

// A link of at least close_from() steps (close relatives), sorted by falling score.
struct Close {
  u32 u, v;
  uint8_t x;

  u64 key() const { return 255 - x; }
} PACKED;

// For end `at` of a sure link (numbered as End::at): the family that it hears, and its home, the family that stands for
// the part of the node on which the end lies. Sorted by at.
struct Place {
  u64 at;
  u32 fam, home;

  u64 key() const { return at; }
};

typedef __m512i VI;

HOT VI all(int x) { return _mm512_set1_epi32(x); }

HOT VI get(const void* p) { return _mm512_loadu_si512(p); }

// Overlap of two stretches (from | to << 16) in each 32-bit lane. Low half: min(to) - max(from), saturated at 0; the
// high half saturates to 0 as well, so each lane holds the plain overlap.
HOT VI both(VI x, VI y) {
  return _mm512_subs_epu16(_mm512_srli_epi32(_mm512_min_epu16(x, y), 16), _mm512_max_epu16(x, y));
}

// Bit mask of those of sixteen stretches s (longest gaps g) that share enough with the stretch sp (longest gap gp): the
// overlap outside the gaps must exceed share / 65536 of the shorter of the two lengths, each less its gap.
HOT u32 meet(u32 sp, u32 gp, VI s, VI g, int share) {
  const VI x = all(sp), y = all(gp),
           least = _mm512_min_epi32(all(both(sp, sp) - both(gp, gp)), _mm512_sub_epi32(both(s, s), both(g, g)));
  return mask_bits(_mm512_cmpgt_epi32_mask(
      _mm512_sub_epi32(_mm512_add_epi32(both(x, s), both(y, g)), _mm512_add_epi32(both(y, s), both(x, g))),
      _mm512_mulhi_epu16(least, all(share))));
}

// The three sorted views of the ends of links that nodes() fills. N: nodes, m: rows; m / 4 and m / 64 are estimates of
// the counts and affect speed only.
struct Ends {
  Sorter<Side> all;
  Sorter<End> sure;
  Sorter<Close> close;

  Ends(u64 N, u64 m) : all(N << 8, m), sure(N << 8, m / 4), close(kin::QS, m / 64) {}
};

// Groups the ends of rows into nodes, chain by chain, as evid::Graph::knit() does, and returns the number of nodes.
// Rows with a node at both ends become `links` and fill `ends`; the others get their score at once (link_none) and are
// finished. copy[node] marks one node of each pair of near copies. Also fills first_node.
u32 nodes(File& rows, File& links, std::unique_ptr<Ends>& ends, Array<uint8_t>& copy, Sorter<Res>& res) {
  // The node u (or NONE) of end number `at` (2 * row + end), sorted back into the order of the rows.
  struct Node {
    u64 at;
    u32 u;

    u64 key() const { return at; }
  } PACKED;

  const u64 m = rows.size / sizeof(Row);
  Sorter<Node> of(2 * m, 2 * m);
  u64 N = 0, at = 0;
  {
    // An end of a row on chain c. at = number of the end << 8 | quality byte (0 best; 255: own score under J.node).
    // Sorted by chain, then best first.
    struct Part {
      u32 c, sp, gp;
      u64 at;

      u64 key() const { return (u64)c << 8 | at & 255; }
    } PACKED;

    Sorter<Part> by(chains << 8, 2 * m);
    for (Get g(rows); const Row* r = (const Row*)g.see(sizeof *r); g.p += sizeof *r, at += 2 << 8) {
      const u64 x = at | 255 - (int)std::clamp((r->own - J.node) * J.knit + 1, 0.f, 255.f);
      by({r->c[0], r->sp[0], r->gp[0], x});
      by({r->c[1], r->sp[1], r->gp[1], x + 256});
    }
    std::vector<u32> sp(16), gp(16);
    u32 chain = NONE, n = 0;
    const int share = J.join * 65535;
    first_node.make(chains + 1);
    // sp[0..n), gp[0..n) are the nodes of the current chain; both arrays always have room for a load of sixteen.
    for (by.start(); const Part* e = by.next();) {
      if (e->c != chain)
        for (N += n, n = 0; chain != e->c;) first_node[++chain] = N;
      u32 i = 0, on;
      // An end joins the first node with which it shares enough (J.join), tested sixteen at a time; lanes beyond n are
      // masked off. Otherwise it founds a node, unless its quality byte is 255: such an end founds none and gets NONE.
      while (!(on = _bzhi_u32(meet(e->sp, e->gp, get(&sp[i]), get(&gp[i]), share), std::min(n - i, 16u))) &&
             (i += 16) < n) {}
      if (on) i += __builtin_ctz(on);
      else if (i = n; ~e->at & 255) {
        sp[n] = e->sp;
        gp[n++] = e->gp;
        if (n == sp.size()) sp.resize(n + 16), gp.resize(n + 16);
      }
      of({e->at >> 8, i < n ? u32(N + i) : NONE});
    }
    if ((N += n) >> 31) run_fail("room", "more stretches than the numbers hold");
    while (chain != chains) first_node[++chain] = N;  // first_node[chains] = N closes the table
  }
  copy.make(N);
  ends.reset(new Ends(N, m));
  Put L(links);
  Get g(rows, true);
  const int bar = close_from();
  at = 0;
  Ends& E = *ends;
  of.start();
  for (const Row* r; (r = (const Row*)g.see(sizeof *r)); g.p += sizeof *r) {
    const u32 u = of.next()->u, v = of.next()->u;
    const float own = heard(r->own, r->k);  // the score as families hear it
    if (u == NONE || v == NONE) {
      scored(res, r->k & COPY - 1, link_none(r->own));
      continue;
    }
    L(Link{u, v, {r->sp[0], r->sp[1]}, r->own, r->k & COPY - 1});
    // A link of step 0 is not listed among partners; its ends still count as sure if the score reaches J.kin.sure.
    if (const uint8_t x = step(own)) {
      E.all({u, v, x});
      E.all({v, u, x});
      if (own >= J.kin.sure) E.sure({u, v, r->sp[0], r->gp[0], at, x}), E.sure({v, u, r->sp[1], r->gp[1], at + 1, x});
      if (x >= bar) E.close({u, v, x});
    } else if (own >= J.kin.sure)
      E.sure({u, v, r->sp[0], r->gp[0], at, x}), E.sure({v, u, r->sp[1], r->gp[1], at + 1, x});
    if (r->k & COPY) copy[std::max(u, v)] = 1;  // of two near copies the higher-numbered node is marked
    at += 2;
  }
  return N;
}

using kin::FAM;
using kin::SOME;
using kin::QS;

// A block of SOME entries: nodes v with a byte x each. In the partner lists x is the score in steps and 0 ends a list;
// in families x is the square root of the weight, scaled as Kin::root.
struct Some {
  u32 v[SOME];
  uint8_t x[SOME];
};

// A family: at = index of its first block in Kin::F, size = number of members, first = 1 for the family of a node as a
// whole; inv, few = 1 / sum of squared roots over all members and over the first SOME.
struct Fam {
  u64 at : 56, size : 7, first : 1;
  float inv, few;
};

// A link after the families were heard: u, v are the homes (see Place) of its two ends; own and k as in Link.
struct Told {
  u32 u, v;
  float y, own;
  u64 k;
} PACKED;

// What the families say of a link, as kin::run() computes it, on arrays that may lie in files. A node has one family as
// a whole; sure ends that lie elsewhere on the node form further nodes (Spot) with families of their own.
struct Kin {
  const kin::Par& p = J.kin;
  u32 N, M = 0;  // number of nodes, number of families
  File fa, ff, fm, fs, fo;  // files behind A, F, fam, spots and owner
  Array<Some> A, F;  // partner lists of all nodes; members of all families
  Array<Fam> fam;
  Array<u64> from;  // from[u]: first block of node u in A
  // clan[u]: head of u's cluster of close relatives; sent[clan]: counter for takes(); further[u]: first Spot of u.
  Array<u32> clan, sent, further;
  const Array<uint8_t>& copy;
  u32 mark = 0;  // base value of the counters in sent for the current family
  uint8_t root[QS];  // by step: (QS - 1) * sqrt(weight of that score)
  int least = 0;  // last step whose weight is under kin::FAINT

  struct Whole {
    u32 fam;  // the family of the node as a whole
    uint8_t spots;  // number of its further nodes, 255 at most
  } PACKED;

  // A further node: its stretch on the chain (from | to << 16) and its family.
  struct Spot {
    u32 sp, fam;
  };

  Array<Whole> whole;
  Array<Spot> spots;

  Kin(u32 N, const Array<uint8_t>& copy) : N(N), from(N + 1ull), clan(N), sent(N), further(N), copy(copy), whole(N) {
    for (int k = 0; k < QS; k++) {
      const float w = p.weight(p.zero + (float)k / kin::STEP);
      root[k] = lrintf((QS - 1) * sqrtf(w));
      least = w < kin::FAINT ? k : least;
    }
  }

  // Calls fn(partner, score in steps) for the partners of node u, best first, until fn returns false or the list ends.
  template <class Fn> void partners(u32 u, Fn fn) const {
    for (const Some* s = &A[from[u]];; s++)
      for (int l = 0; l < SOME; l++)
        if (!s->x[l] || !fn(s->v[l], s->x[l])) return;
  }

  // Writes the partner list of every node (best first, starting on a new block, closed by at least one zero entry),
  // then forms the clans. Frees both sorters.
  void lists(Sorter<Side>& ends, Sorter<Close>& close) {
    {
      Put o(fa);
      Some* s;
      int n = 0;
      u64 at = 0;
      u32 u = 0;
      auto fresh = [&] { *(s = (Some*)o.room(sizeof *s)) = {}; };
      auto full = [&] {
        o.p += sizeof *s;
        fresh();
        n = 0;
        at++;
      };
      fresh();
      for (ends.start(); const Side* e = ends.next();) {
        for (; u < e->u; from[++u] = at) full();
        if (s->v[n] = e->v, s->x[n] = e->x, ++n == SOME) full();
      }
      for (; u < N; from[++u] = at) full();
    }
    ends.drop();
    A.map(fa);
    memset(clan.p, -1, 4ull * N);
    const int bar = close_from();
    Close c;
    auto many = [&](u32 u) {
      u64 n = 0;
      partners(u, [&](u32, int x) { return x >= bar && ++n; });
      return n;
    };
    // Close links, best first: where neither end has a clan yet, the end with more close partners heads a new one and
    // takes in those of its close partners that have none. Nodes left over are clans of their own.
    for (close.start(); close.next(c);)
      if (clan[c.u] == NONE && clan[c.v] == NONE) {
        const u32 u = many(c.v) > many(c.u) ? c.v : c.u;
        clan[u] = u;
        partners(u, [&](u32 v, int x) {
          if (x >= bar && clan[v] == NONE) clan[v] = u;
          return x >= bar;
        });
      }
    for (u32 u = 0; u < N; u++)
      if (clan[u] == NONE) clan[u] = u;
    close.drop();
  }

  // Starts the counts for a new family of node u: mark moves past every earlier count, and u counts as one member of
  // its own clan. When mark nears 2^31 the counters are cleared and start again.
  void opens(u32 u) {
    if ((mark += p.twins + p.ours + 1) >> 31) memset(sent.p, 0, 4ull * N), mark = 0;
    sent[clan[u]] = mark + 1;
  }

  // True, and counted, if the clan of v may still send a member to the family of u: at most p.twins of a clan, p.ours
  // of u's own.
  bool takes(u32 u, u32 v) {
    const u32 y = clan[v];
    u32& z = sent[y];
    z = std::max(z, mark);
    const bool in = z < mark + u32(y == clan[u] ? p.ours : p.twins);
    z += in;
    return in;
  }

  // Makes all families. Each node gets its family as a whole. Its sure ends are then compared by their place on the
  // node: an end that does not lie with all reference partners gets a family of those with which it does, recorded in
  // `moved`; ends that lie apart from the bulk form further nodes. Maps the result arrays and frees what only this step
  // needs.
  void families(Sorter<End>& ends, Sorter<Place>& moved) {
    // A sure end on the current node: partner v, stretch and gap on the node, root of its weight, number of the end.
    struct Sure {
      u32 v, sp, gp, r;
      u64 at;
    };

    u64 wide = 64;  // capacity of a, b and who; doubles when full
    Array<Sure> a(wide), b(wide);
    Array<u32> who(wide + 1);
    u32 spotted = 0;  // further nodes written so far
    Put of(ff), om(fm), os(fs), oo(fo);
    u32 chain = 0;
    u64 at = 0;
    const int share = p.share * 65535;  // required shared part, 16-bit fixed point
    int64_t thinned = 0;  // ends that got a reduced family, for the note below
    // Writes a family of n members v with roots r: its blocks, its Fam record and the chain that owns it.
    auto made = [&](const u32* v, const u32* r, int n, bool first) {
      int all = 0, few = 0;
      Some s[FAM / SOME] = {};
      for (int i = 0; i < n; i++)
        s[i / SOME].v[i % SOME] = v[i], s[i / SOME].x[i % SOME] = r[i], all += r[i] * r[i],
                          few += r[i] * r[i] * (i < SOME);
      const int g = (n + SOME - 1) / SOME;
      of.raw(s, g * sizeof *s);
      om(Fam{at, (u64)n, first, 1.f / all, 1.f / few});
      oo(chain);
      at += g;
      if (++M >> 31) run_fail("room", "more families than the numbers hold");
    };
    End e;
    ends.start();
    bool more = ends.next(e);
    for (u32 u = 0; u < N; u++) {
      // The family of the node as a whole: u itself with full weight, then its best partners over `least` that are not
      // marked as near copies, within the limits per clan, FAM members at most.
      u32 v[FAM] = {u}, r[FAM] = {QS - 1};
      int n = 1;
      u64 all = 0;
      while (first_node[chain + 1] <= u) chain++;
      opens(u);
      partners(u, [&](u32 y, int x) {
        if (x > least && !copy[y] && takes(u, y)) v[n] = y, r[n++] = root[x];
        return x > least && n < FAM;
      });
      whole[u].fam = M;
      further[u] = spotted;
      made(v, r, n, true);
      for (; more && e.u == u; more = ends.next(e)) {
        if (all == wide) a.wider(2 * wide, wide), wide *= 2, b.make(wide), who.make(wide + 1);
        a[all++] = {e.v, e.sp, e.gp, copy[e.v] ? 1u : root[e.x], e.at};  // a near copy weighs next to nothing
      }
      bool first = true;
      // Rounds over the sure ends: the first treats all c of them, each later round the `rest` that the one before put
      // off, and founds one further node. The first round needs at least two ends.
      for (u64 c = all, rest; c > first; c = rest, first = false) {
        u64 heard = 0, late = 0;
        rest = 0;
        // Ends to near copies move behind the others, the order otherwise kept (best first).
        for (u64 j = 0; j < c; j++)
          if (copy[a[j].v]) b[late++] = a[j];
          else a[heard++] = a[j];
        std::copy_n(b.p, late, a.p + heard);
        Sure x[FAM];
        int k = 1, len[FAM];
        opens(u);
        // Reference partners x[1..k): the best ends within the limits per clan; len = their length on the node less the
        // gap.
        for (u64 j = 0; j < (heard ?: c) && k < FAM; j++)
          if (takes(u, a[j].v)) x[k] = a[j], len[k] = both(a[j].sp, a[j].sp) - both(a[j].gp, a[j].gp), k++;
        // Sum of the weights (squared roots) of the reference partners named by the bits of `on`.
        auto part = [&](u32 on) {
          int s = 0;
          for (; on; on &= on - 1) s += x[__builtin_ctz(on)].r * x[__builtin_ctz(on)].r;
          return (float)s;
        };
        // in: bits 1 .. k-1; was: first family of this round
        const u32 in = (1ull << k) - 2, was = M, home = first ? whole[u].fam : M;
        u32 mine = in;
        float bar = p.half * part(in);
        for (u64 j = 0; j < c; j++) {
          const Sure z = a[j];
          const int own = both(z.sp, z.sp) - both(z.gp, z.gp);
          u32 on = 0, i = 0;
          // on: bit l is set if end z shares enough of the node with reference partner l (same test as meet()).
          for (int l = 1; l < k; l++)
            on |= u32(both(z.sp, x[l].sp) + both(z.gp, x[l].gp) - both(z.gp, x[l].sp) - both(z.sp, x[l].gp) >
                      std::min(own, len[l]) * share >> 16)
                  << l;
          if (on == in && first) continue;  // lies with all of them: keeps the family of the whole node
          // The first end of a later round founds the further node: its partners `mine` define the place. Any other end
          // that shares less than p.half of their weight waits for the next round.
          if (!j && !first) bar = p.half * part(mine = on), os(Spot{z.sp, M}), spotted++;
          if (j && part(on & mine) < bar) {
            a[rest++] = z;
            continue;
          }
          // Look for a family of this round with the same members; who[M - was] = on is the sentinel that ends the
          // search. Where families times ends reach kin::CROWD, the set is cut to its best members (number set by
          // kin::SEVEN), and any earlier family that lies within the full set and has as many members serves.
          if (const u32 off = ~on; (M - was) * all < kin::CROWD)
            for (who[M - was] = on; who[i] != on;) i++;
          else {
            u32 cut = on;
            for (int t = kin::SEVEN; t; t >>= 1) cut &= cut - 1;
            for (thinned++, who[M - was] = on ^= cut;
                 who[i] & off || __builtin_popcount(who[i]) < __builtin_popcount(on);)
              i++;
          }
          moved({z.at, was + i, home});
          if (was + i < M) continue;
          for (n = 1; on; on &= on - 1) v[n] = x[__builtin_ctz(on)].v, r[n++] = x[__builtin_ctz(on)].r;
          made(v, r, n, false);
        }
      }
      whole[u].spots = std::min(spotted - further[u], 255u);  // a byte: no more than 255 are searched by weak()
    }
    if (thinned)
      limit_note("families", "% ends of lines on stretches with very many partners at many places heard fewer of them",
                 thinned);
    of.done();
    om.done();
    os.done();
    oo.done();
    F.map(ff);
    fam.map(fm);
    spots.map(fs);
    owner.map(fo);
    first_node.drop();
    ends.drop();
    clan.drop();
    sent.drop();
  }

  // The family for an end that is not sure, at stretch a of node u: that of the further node whose stretch overlaps a
  // by the largest share of the shorter of the two, if over p.half; else the family of the node as a whole.
  u32 weak(u32 u, u32 a) const {
    float best = p.half;
    u32 to = whole[u].fam;
    // signed overlap of two stretches (from | to << 16)
    auto over = [](u32 x, u32 y) { return int(std::min(x, y) >> 16) - std::max<uint16_t>(x, y); };
    for (const Spot *s = &spots[further[u]], *z = s + whole[u].spots; s < z; s++)
      if (const u32 b = s->sp; over(a, b) > best * std::min(over(a, a), over(b, b)))
        best = over(a, b) / (float)std::min(over(a, a), over(b, b)), to = s->fam;
    return to;
  }

  // Second step of the score, as kin::run(): for every link, the weighted mean of the scores between the members of the
  // families of its two ends. Pass 1 picks the two families of each link and sorts the links by one of them. Pass 2
  // spreads the links of that family over an array by node and sums the array over the members of the other. Writes one
  // Told per link to `told` and calls each(u, v, y) with the homes of its ends and the result of link_told().
  template <class Fn> void tell(File& links, Sorter<Place>& moved, File& told, Fn each) {
    // One link that waits for its family `by`.
    struct Job {
      u32 by, u, v;  // by: family spread into B; u, v: homes of the two ends
      float own, inv;  // own score of the link; normalising factor of the other family
      u64 to, k;  // to: place of the other family in F << 2 | groups - 1; k: Link::k

      u64 key() const { return by; }
    } PACKED;

    Sorter<Job> jobs(M, links.size / sizeof(Link));
    Place m;
    moved.start();
    bool more = moved.next(m);
    u64 k = 0;
    for (Get g(links, true); const Link* l = (const Link*)g.see(sizeof *l); g.p += sizeof *l, k++) {
      const Whole x = whole[l->u], y = whole[l->v];
      u32 f[2] = {x.fam, y.fam};
      const float own = heard(l->own, l->k);
      // An end of a link that is not sure, on a node with spots, takes the family that weak() finds for its stretch.
      if (x.spots | y.spots && own < p.sure) {
        if (x.spots) f[0] = weak(l->u, l->sp[0]);
        if (y.spots) f[1] = weak(l->v, l->sp[1]);
      }
      u32 home[2] = {f[0], f[1]};
      // Entries of `moved` (in the order of 2 * link + end) replace the family and the home of single ends.
      for (; more && m.at / 2 == k; more = moved.next(m)) f[m.at & 1] = m.fam, home[m.at & 1] = m.home;
      const Fam a = fam[f[0]], b = fam[f[1]];
      // The family with the smaller (first, size) is read member by member (`to`), the other one is spread (`by`).
      const bool v = (a.first << 7 | a.size) < (b.first << 7 | b.size);
      const Fam to = v ? a : b;
      // kind = groups of SOME members beyond the first. A link under p.brief, or a family of one group, reads the first
      // group alone, with the factor `few` in place of `inv`.
      const u64 kind = own >= p.brief ? (to.size - 1u) / SOME : 0;
      jobs({f[v], home[0], home[1], l->own, kind ? to.inv : to.few, to.at << 2 | kind, l->k});
    }
    moved.drop();
    whole.drop();
    further.drop();
    spots.drop();

    // ONE: fixed-point scale of the member weights, as in kin.h; AHEAD: jobs that are prefetched ahead; WIPE: B is
    // cleared whole once WIPE * terms exceeds N.
    enum { ONE = (1 << 15) - FAM, AHEAD = 8, WIPE = 16 };

    Array<int16_t> B(N);  // by node: weighted sum of the link scores from family `now`
    const int most = std::min<int>(p.top * kin::STEP, QS - 1);  // score step at which a link is capped (p.top)
    const Some *f = nullptr, *end[FAM];  // f: members of `now`; end[k]: end of the links read of member k
    int size = 0, n = 0;
    u32 now = NONE;
    u64 terms = 0;  // entries added to B for the family `now`
    Put o(told);
    float own[LANES], e[LANES], y[LANES];
    Told t[LANES];
    // Turns the waiting batch of up to LANES links into results y (link_told), writes their records and reports them.
    auto out = [&] {
      link_told(own, e, y);
      for (int i = 0; i < n; i++) {
        Told* x = (Told*)o.room(sizeof *x);
        *x = t[i];
        x->y = y[i];
        o.p += sizeof *x;
        each(t[i].u, t[i].v, y[i]);
      }
      n = 0;
    };
    auto member = [&](int i) { return f[i / SOME].v[i % SOME]; };  // node of member i of `now`
    for (jobs.start(); const Job* j = jobs.next();) {
      if (j->by != now) {
        // A new family: clear what the last one wrote into B, entry by entry or, where that is more work, all of B.
        if (WIPE * terms > N) memset(B.p, 0, 2ull * N);
        else
          for (int k = 0; k < size; k++) {
            B[member(k)] = 0;
            for (const Some* a = &A[from[member(k)]]; a < end[k]; a++)
              for (u32 v : a->v) B[v] = 0;
          }
        const Fam me = fam[now = j->by];
        f = &F[me.at];
        size = me.size;
        terms = 0;
        for (int k = 0; k < size; k++) __builtin_prefetch(&from[member(k)]);
        for (int k = 0; k < size; k++) {
          // c: weight of member k (the square of its root byte) over the family's sum, in units of ONE. Links under the
          // step `bar` would add too little and are left out: a list is sorted best first and ends in a zero, and bar
          // is at least 1, so the loop ends.
          const float r = f[k / SOME].x[k % SOME], w = r * r * (me.inv * ONE);
          const u32 c = lrintf(w), bar = std::min(kin::SLIGHT * kin::STEP * ONE / w + 1, (float)QS);
          const Some *a = &A[from[member(k)]], *was = a;
          if (k + 2 < size)
            for (int t : {0, 64, 128}) __builtin_prefetch((const char*)&A[from[member(k + 2)]] + t);
          B[member(k)] += most * c >> 8;  // the member itself counts as a link of the top step
          // SOME links at a time: min(step, most) * c >> 8 is added at the node of each partner.
          if (const __m256i by = _mm256_set1_epi32(c), top = _mm256_set1_epi32(most); std::min<u32>(*a->x, most) >= bar)
            do {
              alignas(32) int32_t d[SOME];
              _mm256_store_si256(
                  (__m256i*)d,
                  _mm256_srli_epi32(
                      _mm256_madd_epi16(
                          _mm256_min_epi32(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)a->x)), top), by),
                      8));
              asm("" : "+m"(d));  // barrier: d is stored as one vector, read as scalars
              for (int l = 0; l < SOME; l++) B[a->v[l]] += d[l];
            } while (std::min<u32>(a++->x[SOME - 1], most) >= bar);
          terms += SOME * ((end[k] = a) - was);
        }
      }
      __builtin_prefetch(&F[jobs.ahead(j, AHEAD)->to >> 2]);
      const Some* x = &F[j->to >> 2];
      __m256i s = _mm256_setzero_si256();
      // Sum of B over the members of the other family, each times its weight, the square of its root byte. The square
      // is shifted right by 2 so that it fits a signed word of 16 bits; the factor 4 below makes up for it.
      for (int g = j->to & 3; g >= 0; g--, x++) {
        // Four entries of B in the even 16-bit lanes. The odd lanes may hold anything: they meet a zero in the product.
        auto four = [&](int i) {
          return _mm_insert_epi16(
              _mm_insert_epi16(_mm_insert_epi16(_mm_loadu_si32(&B[x->v[i]]), B[x->v[i + 1]], 2), B[x->v[i + 2]], 4),
              B[x->v[i + 3]], 6);
        };
        const __m256i r = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)x->x));
        s = _mm256_add_epi32(
            s, _mm256_madd_epi16(_mm256_set_m128i(four(4), four(0)), _mm256_srli_epi16(_mm256_mullo_epi16(r, r), 2)));
      }
      const __m256 h = _mm256_cvtepi32_ps(s);
      __m128 z = _mm256_castps256_ps128(h) + _mm256_extractf128_ps(h, 1);
      z += _mm_movehl_ps(z, z);
      // The factors undo the fixed-point scales of B and of the squared roots; inv normalises by the other family.
      e[n] = j->inv * (4.f * QS / kin::STEP / ONE * (z[0] + z[1]));
      own[n] = heard(j->own, j->k);
      t[n] = {j->u, j->v, 0, j->own, j->k};
      if (++n == LANES) out();
    }
    // The last batch is filled up with zeros.
    std::fill(own + n, own + LANES, 0);
    std::fill(e + n, e + LANES, 0);
    out();
  }
};

// Allocator handed to the trees of link.h: every block has 128 spare bytes behind it for vector access past its end,
// and all blocks are freed together with the object.
struct Rooms {
  std::deque<Array<char>> all;

  void* operator()(size_t n) { return all.emplace_back(n + 128).p; }
};

// A batch of up to LOT links that wait for their levels in a tree. The arrays have LANES spare entries, as the vector
// steps run past n.
struct Levels {
  enum { LOT = agg::Tree::LOT };

  alignas(64) agg::Link uv[LOT + LANES] = {};  // the two ends, numbered as in the tree
  // y: result of tell(); lev: level, then the printed score
  alignas(64) float y[LOT + LANES] = {}, own[LOT + LANES] = {}, lev[LOT + LANES] = {};
  u64 k[LOT];  // Told::k of the link
  int n = 0;
  Sorter<Res>& to;

  Levels(Sorter<Res>& to) : to(to) {}

  // Adds a link with its ends u, v in the tree; true: the batch is full and out() must be called.
  bool add(const Told& r, int u, int v) {
    uv[n] = {u, v};
    y[n] = r.y;
    own[n] = r.own;
    k[n] = r.k;
    return ++n == LOT;
  }

  // Levels from tree t (null: the ends never join, the level is y, at most J.tree.low), then the printed score by
  // link_printed(), which goes to the results; empties the batch.
  void out(const agg::Tree* t) {
    if (t) t->levels(uv, y, n, lev);
    else
      for (int i = 0; i < n; i++) lev[i] = std::min(y[i], J.tree.low);
    for (int i = 0; i < n; i += LANES) link_printed(own + i, y + i, lev + i, lev + i);
    for (int i = 0; i < n; i++) scored(to, k[i], lev[i]);
    n = 0;
  }
};

u64 homes;  // radix of the pair key Two::key(): the number of families

// Third step of the score: the clustering of link.h over the M families. Above the level p.fork (the fork) there is one
// clustering, made separately for each set of families that strong links connect; below it the clusters so found are
// joined in Tree::FORKS trees.
struct Trees {
  const agg::Par& p = J.tree;
  agg::Tree t;
  float odds[agg::Tree::NB];  // by step: what a link adds to a tie (filled by Tree::start)
  // top: the highest step of the level scale, as Tree::start() returns it; end: the step of p.fork.
  const int top = t.start(p, odds), end = std::clamp<int>((p.fork - p.low) * t.STEP, 0, top);
  const float over = t.over;
  const u32 M;  // number of families (Kin::M)
  Array<u32> of;  // union-find of the sets; in grow(): head of the cluster

  Trees(u32 M) : M(M), of(M) { alone(of, M); }

  // y in steps of 1 / Tree::STEP from p.low on, 0 to 254, so that steps + 1 fits a byte.
  int steps(float y) const { return std::clamp<int>((y - p.low) * t.STEP, 0, 254); }

  // Called for every link: its ends fall into one set if its step, capped at top, plus the margin `over` reaches the
  // fork.
  void sees(u32 u, u32 v, float y) {
    if (y >= p.low && std::min(steps(y), top) + over >= end) unite(of, u, v);
  }

  void grow(File& told, Sorter<Res>& to);
};

// Gives every record of `told` its level and printed score (into `to`). Phase 1: the sets are clustered down to the
// fork, several whole sets at a time; links within a cluster are scored from that tree. Phase 2: the other links are
// summed into ties between clusters, the forked trees are built on these, and the links are scored there.
void Trees::grow(File& told, Sorter<Res>& to) {
  // A link whose ends lie in one set.
  struct In {
    Told r;
    u32 set;  // head of its set; later 1 if it enters the tree, else 0
    uint8_t x;  // 0 under p.low, else steps(y) + 1

    u64 key() const { return (u64)set << 8 | 255 - x; }  // by set, the highest step first
  } PACKED;

  // By family: way = Tree::R.way of it within its cluster; size = members of the cluster less one, kept at its head;
  // here = its number in the tree at hand (NONE: not in it).
  Array<u32> way(M), size(M), here(M);
  Array<uint16_t> had(M);  // links and ties counted so far, up to most_links
  File apart;  // links whose ends lie in different sets or clusters
  Told r;
  int64_t cut = 0, all = 0;  // links and ties without a say; all that were counted
  std::unique_ptr<Levels> L(new Levels(to));
  // Limit on work: a link or tie, taken best first, has a say in the trees unless both ends have had most_links better
  // ones. What is cut is counted for the chains of both ends.
  auto stays = [&](u32 u, u32 v) {
    const bool in = std::min(had[u], had[v]) < most_links;
    had[u] += had[u] < most_links;
    had[v] += had[v] < most_links;
    all++;
    if (!in) cut++, lost[owner[u]]++, lost[owner[v]]++;
    return in;
  };
  lost.make(chains);
  {
    Sorter<In> by((u64)M << 8, told.size / sizeof(Told) / 4);
    Put o(apart);
    memset(here.p, -1, 4ull * M);
    // A parent has the lower number, so one rising pass makes every entry point at the head of its set.
    for (u32 u = 0; u < M; u++) of[u] = of[of[u]];
    for (Get g(told, true); g(r);)
      if (of[r.u] == of[r.v]) by({r, of[r.u], uint8_t(r.y < p.low ? 0 : steps(r.y) + 1)});
      else o(r);
    told.again();
    // From here on of[u] is the head of the cluster of u; a family that enters no tree stays alone.
    alone(of, M);
    In x;
    by.start();
    const int64_t lot = std::max<size_t>(arrays / 400, 1);  // whole sets join a batch until it holds so many links
    for (bool more = by.next(x); more;) {
      File rows;
      int64_t e = 0;
      int N = 0;
      Rooms rooms;
      auto take = [&](size_t n) { return rooms(n); };
      {
        Put w(rows);
        // Collect a batch in `rows`: mark the links that enter the tree and number their ends from 0 on.
        for (u32 set = NONE; more && (x.set == set || e < lot); more = by.next(x)) {
          set = x.set;
          x.set = x.x && stays(x.r.u, x.r.v);
          w(x);
          if (x.set) {
            e++;
            for (u32 u : {x.r.u, x.r.v})
              if (here[u] == NONE) here[u] = N++;
          }
          if (e >> 30 || N >> 26)
            run_fail("room", "one set of relatives has more links than the numbers hold");
        }
      }
      agg::Link* uv = (agg::Link*)take(8 * e);
      float* s = (float*)take(4 * e);
      u32 *was = (u32*)take(4ull * N), *head = (u32*)take(4ull * N);
      int32_t* in;
      In z;
      e = 0;
      // Second reading of the batch: ends and scores of the links that enter, and was[] = family of a local number.
      for (Get g(rows); g(z);)
        if (z.set)
          uv[e] = {(int)here[z.r.u], (int)here[z.r.v]}, s[e++] = z.r.y, was[here[z.r.u]] = z.r.u,
          was[here[z.r.v]] = z.r.v;
      // Cluster the batch; in[u] is then the cluster of local node u.
      t.clusters = &in;
      t.run(e, uv, s, N, p, take);
      t.open = p.low;
      // The local nodes that have a size head the clusters, in the order of the cluster numbers.
      for (int u = 0, c = 0; u < N; u++)
        if (t.D[u].size) size[head[c++] = was[u]] = t.D[u].size - 1;
      for (int u = 0; u < N; u++) of[was[u]] = head[in[u]], way[was[u]] = t.R.way[u];
      // A link within one cluster gets its level from this tree; the others wait in `apart`.
      for (Get g(rows, true); g(z);)
        if (of[z.r.u] != of[z.r.v]) o(z.r);
        else if (L->add(z.r, here[z.r.u], here[z.r.v])) L->out(&t);
      L->out(&t);
    }
  }

  // A link between two clusters: their heads a <= b and its step q, capped at top.
  struct Two {
    u32 a, b;
    uint8_t q;

    u64 key() const { return a * homes + b; }
  } PACKED;

  // A tie between two clusters; rank: its strength in 16 bits, the strongest first.
  struct Tie {
    agg::Tree::Tie t;
    uint16_t rank;

    u64 key() const { return rank; }
  } PACKED;

  File kept;
  Rooms rooms;
  auto take = [&](size_t n) { return rooms(n); };
  int n = 0;
  homes = M;
  t.start(p, odds);
  memset(here.p, -1, 4ull * M);
  memset(had.p, 0, 2ull * M);
  {
    Sorter<Tie> best(65536, M);
    {
      Sorter<Two> two(homes * M, apart.size / sizeof(Told) / 4);
      Two x;
      // The links from p.low on between clusters, sorted by the pair of clusters.
      for (Get g(apart); g(r);)
        if (r.y >= p.low)
          two({std::min(of[r.u], of[r.v]), std::max(of[r.u], of[r.v]), (uint8_t)std::min(steps(r.y), top)});
      two.start();
      for (bool more = two.next(x); more;) {
        const u32 a = x.a, b = x.b;
        double sum = 0;
        int q = 0;
        // A tie sums the odds of its links and keeps their best step; Tree::tie() sets this against the ln of both
        // sizes (all lanes are equal, lane 0 is read).
        for (; more && x.a == a && x.b == b; more = two.next(x)) sum += odds[x.q], q = std::max<int>(q, x.q);
        const float v = t.tie(_mm512_set1_ps(sum), _mm512_set1_ps(t.ln(size[a] + 1.f)),
                              _mm512_set1_ps(t.ln(size[b] + 1.f)), t.all(q))[0];
        best({{(int)a, (int)b, (float)sum, (uint16_t)q, 0}, (uint16_t)std::clamp<int>(t.NB - v, 0, 65535)});
      }
    }
    Put o(kept);
    Tie x;
    // Ties pass the same limit as links, best first; here = 0 marks a cluster that keeps a tie.
    for (best.start(); best.next(x);)
      if (stays(x.t.x, x.t.y)) o(x), here[x.t.x] = here[x.t.y] = 0;
  }
  if (cut)
    limit_note("work", "% of % links and ties had no say in the trees: both ends have better ones", cut,
               all),
        work_left((double)cut / all);
  for (u64 c = 0; cut && c < chains; c++)
    if (lost[c]) left_now("say", {&id_text[id_at[c] + 1], (uint8_t)id_text[id_at[c]]}, lost[c]);
  lost.drop();
  owner.drop();
  // The clusters that keep a tie are numbered 0 to n - 1.
  for (u32 u = 0; u < M; u++)
    if (!here[u]) here[u] = n++;
  if (const u64 e = kept.size / sizeof(Tie)) {
    if (e >> 30 || n >> 24) run_fail("room", "more ties between families than the numbers hold");
    t.e = e;
    t.rooms(n, take);
    int32_t* same = (int32_t*)take(4ull * n);
    Tie x;
    int i = 0;
    *t.gone = 1;  // ties are numbered from 1; entry 0 is marked as gone
    for (Get g(kept); g(x);) t.T[++i] = {(int)here[x.t.x], (int)here[x.t.y], x.t.sum, x.t.best};
    for (u32 u = 0; u < M; u++)
      if (const u32 c = here[u]; c != NONE) same[c] = c, t.D[c].size = size[u] + 1, t.lsize[c] = t.ln(size[u] + 1.f);
    kept.again();
    t.fork(p, same, take);
  }
  // Score the links in `apart`. Tree::S becomes a scratch table of two seats per waiting link: copies of the seats of
  // the two clusters, to which the way of each end within its cluster is added. A cluster without a tie never joins.
  std::unique_ptr<Levels> none(new Levels(to));
  const agg::Tree::Seat* S = t.S;
  t.S = (agg::Tree::Seat*)take(sizeof *S * 2 * L->LOT);
  for (Get g(apart, true); g(r);) {
    const u32 a = here[of[r.u]], b = here[of[r.v]];
    if (a == NONE || b == NONE) {
      if (none->add(r, 0, 0)) none->out(nullptr);
      continue;
    }
    agg::Tree::Seat* s = t.S + 2 * L->n;
    s[0] = S[a];
    s[1] = S[b];
    for (int q = 0; q < t.FORKS; q++) s[0].way[q] += way[r.u], s[1].way[q] += way[r.v];
    if (L->add(r, 2 * L->n, 2 * L->n + 1)) L->out(&t);
  }
  none->out(nullptr);
  L->out(&t);
}

// The scores of all rows anew, in the stages nodes, kin, tell and trees; the results go to `res`. The scopes free the
// data of a stage as soon as the next one has read it.
void remake(File& rows, Sorter<Res>& res) {
  File told;
  std::unique_ptr<Trees> T;
  const u64 m = rows.size / sizeof(Row);
  {
    File links;
    Sorter<Place> moved(2 * m, m / 16);
    Array<uint8_t> copy;
    std::unique_ptr<Kin> K;
    {
      std::unique_ptr<Ends> ends;
      stage("nodes");
      const u32 N = nodes(rows, links, ends, copy, res);
      K.reset(new Kin(N, copy));
      stage("kin");
      K->lists(ends->all, ends->close);
      K->families(ends->sure, moved);
    }
    stage("tell");
    T.reset(new Trees(K->M));
    K->tell(links, moved, told, [&](u32 u, u32 v, float y) { T->sees(u, v, y); });
  }
  stage("trees");
  T->grow(told, res);
}

// Reads the lists a second time and writes the lines that have a result, in the order in which they came, with the new
// score in place of the old one. `lines`: the number of lines counted at the first reading. The list is written to
// <out>.part and then renamed to `out`.
void print(Text& text, Sorter<Res>& res, u64 lines, const char* out) {
  const std::string part = out + std::string(".part");
  const int fd = open(part_file = part.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) no_room(part.c_str());
  char *const buf = (char*)fresh(2 * BUF), *q = buf;
  Res r;
  res.start();
  bool more = res.next(r);
  u64 at = 0;  // number of the line at hand, over all files
  static u32 digits[1000];  // 0..999 as three ASCII digits, hundreds in the low byte
  for (u32 i = 0; i < 1000; i++) digits[i] = '0' + i / 100 | '0' + i / 10 % 10 << 8 | '0' + i % 10 << 16;
  auto flush = [&] {
    for (char* p = buf; p < q;)
      if (const ssize_t w = write(fd, p, q - p); w > 0) p += w;
      else no_room(out);
    q = buf;
  };
  // Bit i is set where byte p[i] of 64 equals c.
  auto where_is = [](const char* p, char c) {
    return (u64)_mm512_cmpeq_epi8_mask(_mm512_loadu_si512(p), _mm512_set1_epi8(c));
  };
  text.read_all(
      [&](const char* p, const char* z, const char* name) {
        for (const char* b = p; b < z; b += 64)
          for (u64 m = _bzhi_u64(where_is(b, '\n'), std::min<size_t>(z - b, 64)); m; m &= m - 1, at++) {
            const char *const l = p, *e = b + __builtin_ctzll(m);
            p = e + 1;
            if (!more || r.key() != at) continue;  // results are sorted by line number; no result: not printed
            const u32 w = r.v >> 10 & Res::AS_IS;  // hundredths of the score, or AS_IS: the line is not changed
            e -= e[-1] == '\r';
            // The line is copied in whole vectors, which may write past its end within the buffer of 2 * BUF bytes.
            for (const char* s = l; s < e; s += 64) _mm512_storeu_si512(q + (s - l), _mm512_loadu_si512(s));
            if (w != Res::AS_IS) {
              // Tabs in the last 64 bytes of the line (bit 63 = e[-1]); where these hold none, memrchr looks for them.
              u64 t = where_is(e - 64, '\t');
              const char *to = e, *from;
              // The new score as 8 bytes of text: a minus or the tens digit, the units digit, a point, two decimals,
              // three digits.
              const u64 now = (r.v & Res::MINUS ? '-' : '0' + w / 1000) | u64(digits[w % 1000] & 255) << 8 | '.' << 16 |
                              u64(digits[w % 1000] >> 8) << 24 | u64(digits[r.v & DIGITS]) << 40;
              // [from, to) is the old score: the last field, or with five fields the one before the last.
              if (r.v & Res::FIELDS) {
                if (t) to = e - 1 - __builtin_clzll(t), t &= ~(1ull << 63 >> __builtin_clzll(t));
                else to = (const char*)memrchr(l, '\t', e - l);
              }
              from = t ? e - __builtin_clzll(t) : to > l ? (const char*)memrchr(l, '\t', to - l) + 1 : nullptr;
              if (from <= l || to < from) run_fail("device", "$ has changed while it was read", name);
              // The usual case is an old score of 8 bytes; otherwise the rest of the line is moved.
              if (__builtin_expect(to - from == 8, 1)) {
                memcpy(q + (from - l), &now, 8);
              } else {
                char* o = q + (from - l);
                memcpy(o, &now, 8);
                memcpy(o + 8, to, e - to);
                q += 8 - (to - from);
              }
            }
            q += e - l;
            *q++ = '\n';
            more = res.next(r);
            if (q - buf >= BUF) flush();
          }
      },
      false);
  flush();
  if (more || at != lines) run_fail("device", "the lists have changed while they were read");
  if (close(fd)) no_room(out);
  if (rename(part.c_str(), out)) run_fail("write", "cannot write $", out);
  part_file = nullptr;
}
}

// Joins the lines of the lists `in` into G.out, every pair once, with scores made anew from the families of
// all lines. Stages: gather, then those of remake(), then print.
void join_lists(int files, char** in) {
  J = link_par();
  place(G.out);
  // Settings of heard(): jn.twice, the fraction of the gap in own score between the best and the worst whole line of a
  // pair that is taken off (0: the best line is heard as it is); jn.upto, the most that is taken off.
  twice = P("jn.twice", 0) / FINE;
  upto = P("jn.upto", 16);
  // jn.most: the links and ties of a family that have a say in the trees (Trees::grow).
  most_links = P("jn.most", 256);
  stage("gather");
  Text text(files, in);
  const double about = text.bytes / text.a_line;  // estimated number of lines
  const double share = P("mem.share", .8);  // share of the memory that this step may plan with
  // Bytes a line that files and sorters hold at most, in memory (jn.held) and on the disk (jn.disk).
  const double held = P("jn.held", 80), disk = P("jn.disk", 150);
  const double wide = text.a_line + 8;  // bytes of a printed line: a score may grow by 8
  // Set the limit on memory and test the room on the disk for the work files, unless `roomy` is set.
  limit(share * mem_real(), held * about);
  room(roomy ? 0 : disk * about, 0, G.out);
  File rows;
  std::unique_ptr<Sorter<Res>> res;
  u64 lines = 0;
  gather(text, rows, res, lines);
  const u64 m = rows.size / sizeof(Row);
  remake(rows, *res);
  stage("print");
  // The room for the list is tested now that the number of its lines is known.
  room(0, wide * shown, G.out);
  print(text, *res, lines, G.out);
  stage_items(m);
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// db_code.h: variable-length bit codes for the numbers that the database files hold (part of lean_db.h).
// A value is mapped to a kind (symbol): each small value is a kind of its own; larger values share a kind given by
// their bit length and leading bits, and their remaining low bits follow the code word unchanged.
// Kinds get prefix code words by their frequency in the database itself (Huffman, Proc IRE 40, 1098 (1952)); the file
// stores the resulting decoding tables for direct lookup.
// Bits are packed from the lowest bit of each byte upwards.

#pragma once
#include "db.h"
#include <queue>

namespace dbc {
// Shape of one code, all fields in bits. top: longest code word allowed (the table has 1 << top entries); own: values
// below 1 << own are a kind each; lead: bits after the top bit of a larger value that are part of its kind; flags:
// width of a small flag field that is coded together with the kind.
struct Form {
  int top, own, lead, flags;

  // number of kinds for 32-bit values, flags not counted
  constexpr int kinds() const { return (1 << own) + (32 - own << lead); }
};

// Bit offsets in a 32-bit table entry: word length in bits 0..3, number of raw bits that follow from REST, the value
// before these raw bits from LEAD, the flags from FLAG. A word[] entry is code bits << REST | length.
enum { REST = 4, LEAD = 9, FLAG = 21 };

// Maps a signed number to an unsigned one with the sign in the lowest bit: 0, -1, 1, -2 become 0, 1, 2, 3.
inline uint32_t folded(int x) { return x < 0 ? -2 * x - 1 : 2 * x; }

inline int unfolded(uint32_t x) { return x >> 1 ^ -(x & 1); }  // inverse of folded()

// position of the highest set bit plus 1; 0 for x = 0
inline int bits_of(uint64_t x) { return x ? 64 - __builtin_clzll(x) : 0; }

// Returns the kind of value v under form f; rest is set to the number of low bits of v that the kind does not determine
// and that must follow the code word.
inline int kind(const Form& f, uint32_t v, int& rest) {
  if (!(v >> f.own)) return rest = 0, v;
  const int e = bits_of(v) - 1;
  rest = e - f.lead;
  return (1 << f.own) + (e - f.own << f.lead) + (v >> rest & (1 << f.lead) - 1);
}

// Builds the Huffman code of one form. had: count of each symbol, indexed flags * f.kinds() + kind. Output:
// word[symbol] = code bits << REST | length (0 if unused), and the decoding table t of 1 << f.top entries, indexed by
// the next f.top bits of the stream. Fails the run if more symbols occur than the table has entries.
inline void words(const Form& f, std::vector<uint64_t> had, std::vector<uint32_t>& word, uint32_t* t) {
  const int n = had.size();
  word.assign(n, 0);
  std::fill_n(t, 1 << f.top, 0);
  if (n - std::count(had.begin(), had.end(), 0) > 1 << f.top)
    run_fail("size", "more kinds of a number than the database has words for");
  // Build the tree; if some word is longer than f.top bits, halve all counts (rounding up) and build it again.
  for (bool fits = false; !fits;) {
    typedef std::pair<uint64_t, int> Some;
    std::priority_queue<Some, std::vector<Some>, std::greater<>> q;
    std::vector<int> up(n, -1);  // 2 * index of the parent node, + 1 for its second child; -1: root
    for (int k = 0; k < n; k++)
      if (had[k]) q.push({had[k], k});
    while (q.size() > 1) {
      const Some a = q.top();
      q.pop();
      const Some b = q.top();
      q.pop();
      up[a.second] = 2 * up.size();
      up[b.second] = 2 * up.size() + 1;
      q.push({a.first + b.first, (int)up.size()});
      up.push_back(-1);
    }
    fits = true;
    for (int k = 0; k < n; k++)
      if (had[k]) {
        uint32_t w = 0;
        int l = 0;
        // Climb from the leaf to the root; the branch at the root ends in the lowest bit, which is read first.
        for (int x = up[k]; x >= 0 && l <= f.top; x = up[x / 2]) w = w << 1 | x & 1, l++;
        fits &= l <= f.top;
        word[k] = w << REST | l;
      }
    if (!fits)
      for (uint64_t& x : had) x -= x / 2;
  }
  // Fill the table: the entry of a symbol is stored at every index whose low l bits equal its code word.
  for (int k = 0; k < n; k++)
    if (had[k]) {
      // s < 0: the kind is the value itself; l: word length
      const int s = k % f.kinds() - (1 << f.own), l = word[k] & (1 << REST) - 1;
      const uint32_t x =
          l | k / f.kinds() << FLAG |
          (s < 0 ? k % f.kinds() << LEAD
                 : (s >> f.lead) + f.own - f.lead << REST | (1 << f.lead | s & (1 << f.lead) - 1) << LEAD);
      for (uint32_t i = word[k] >> REST; i < 1u << f.top; i += 1u << l) t[i] = x;
    }
}

// A set of N codes with the forms F[0..N). Count and Write share the calls code() and raw(), so that one routine can
// count and then encode a record; Read decodes with calls of its own. Use: count all records, make(), then write.
template <const Form* F, int N> struct Codes {
  // offset of the table of code k within `table`
  static constexpr int at(int k) { return k ? at(k - 1) + (1 << F[k - 1].top) : 0; }

  // First pass: counts how often each symbol of each code occurs. Raw bits need no count.
  struct Count {
    std::vector<uint64_t> had[N];

    Count() {
      for (int k = 0; k < N; k++) had[k].resize(F[k].kinds() << F[k].flags);
    }

    void code(int k, uint32_t v, int flags = 0) {
      int rest;
      had[k][flags * F[k].kinds() + kind(F[k], v, rest)]++;
    }

    void raw(uint64_t, int) {}

    void add(const Count& o) {  // adds the counts of another Count
      for (int k = 0; k < N; k++)
        for (size_t i = 0; i < had[k].size(); i++) had[k][i] += o.had[k][i];
    }
  };

  // encoder words of each code; all decoding tables in a row
  std::vector<uint32_t> word[N], table = std::vector<uint32_t>(at(N));

  // Builds the words and tables of the codes from .. to - 1 from the counts c.
  void make(const Count& c, int from, int to) {
    for (int k = from; k < to; k++) words(F[k], c.had[k], word[k], &table[at(k)]);
  }

  // Bit writer that appends to v. x holds the n (under 8) pending bits that do not yet fill a byte.
  struct Write {
    const Codes& c;
    std::vector<uint8_t>& v;
    uint64_t x = 0;
    int n = 0;

    // Appends the k low bits of y, k <= 56; the bits of y above these must be zero.
    void raw(uint64_t y, int k) {
      x |= y << n;
      for (n += k; n >= 8; n -= 8) v.push_back(x), x >>= 8;
    }

    // Appends value y (with its flags) in code k: the code word, then the low bits of y that the kind leaves open.
    void code(int k, uint32_t y, int flags = 0) {
      int rest;
      const uint32_t w = c.word[k][flags * F[k].kinds() + kind(F[k], y, rest)];
      const int l = w & (1 << REST) - 1;
      raw(w >> REST | uint64_t(y & (1u << rest) - 1) << l, l + rest);
    }

    void whole() {  // pads with zero bits to a whole byte
      if (n) raw(0, 8 - n);
    }
  };

  // Bit reader. fill() loads at least 57 valid bits into x; the caller calls it before raw() and code() use them up. Up
  // to eight bytes behind the last byte of the data may be read.
  struct Read {
    const uint32_t* t;  // the decoding tables, as Codes::table
    const uint8_t* p;  // start of the coded bytes
    uint64_t at = 0, x = 0;  // at: position in bits from p; x: the bits from there on
    uint32_t flags = 0;  // flags that came with the last code()

    Read& fill() {
      memcpy(&x, p + (at >> 3), 8);
      x >>= at & 7;
      return *this;
    }

    uint32_t raw(int k) {  // takes the next k bits as they are; k <= 32
      const uint32_t y = x & (1ull << k) - 1;
      at += k;
      x >>= k;
      return y;
    }

    // Decodes one value of code K: one table lookup on the next F[K].top bits gives the word length, the leading part
    // of the value and the number of raw bits to append. Sets flags.
    template <int K> uint32_t code() {
      constexpr int from = Codes::at(K);
      const uint32_t e = t[from + (x & (1 << F[K].top) - 1)], l = e & (1 << REST) - 1, rest = e >> REST & 31,
                     y = uint32_t(x >> l) & (1u << rest) - 1;
      at += l + rest;
      x >>= l + rest;
      flags = e >> FLAG;
      return (e >> LEAD & (1 << FLAG - LEAD) - 1) << rest | y;
    }
  };
};
}

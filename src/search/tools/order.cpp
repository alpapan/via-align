// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// order.cpp: a build tool, run as `order in.s out.s table [report]`, that reorders the instructions of straight-line
// blocks of x86-64 assembly (AT&T syntax).
// The table gives a new order for each block that it knows. A block is known by its shape: the instructions and which
// of them feeds which, whatever the names of registers and symbols, the displacements and the order that the compiler
// chose (shape()). The order of instructions affects speed only.
// An order is taken only if proven() shows that it computes the same: every instruction reads each register and flag
// from the same writer as before, the last writers at the end of the block are the same, and a store stays on its side
// of every access that may touch its bytes. Otherwise the block stays as the compiler wrote it.
// Precondition: the table holds only kernels that work on the data of their own thread (no atomics); the proof does not
// consider other threads.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
using S = std::string;

// What parse() knows of one instruction: the registers and flags it uses and its memory operand, if any.
struct Ins {
  uint64_t r = 0, w = 0;  // bit sets of registers and flags read, written (enum below)
  int b = -1, x = -1, sc = 1, n = 0;  // base, index register (-1: none), scale; n: bytes touched
  long d = 0;  // numeric displacement of the address
  S y;  // symbol in the displacement, or empty
  // mem: has a memory operand; st: it is a store; ro: it loads read-only data; wild: the address cannot be analysed;
  // wall: the instruction is not understood, and no other may change sides with it.
  bool mem = 0, st = 0, ro = 0, wild = 0, wall = 0;
  // For shape(): the registers whose values it takes, operand by operand, and a hash of all else that names it.
  std::vector<int> in;
  uint64_t what = 0;
};

// Bit positions in Ins::r and Ins::w: 16 general registers from 0, 32 vector registers from VEC, 8 mask registers from
// MASK, the carry flag, all other flags.
enum { VEC = 16, MASK = 48, CF = 56, REST = 57 };

// Mixes x into the hash h; the multiplier is a random odd number.
static uint64_t mix(uint64_t h, uint64_t x) {
  h = (h ^ x) * 0x996ffc5f68a8aeafull;
  return h ^ h >> 29;
}

static uint64_t mix(uint64_t h, const S& s) {
  for (char c : s) h = mix(h, (uint8_t)c);
  return mix(h, 256);
}

// The line without its comment (from '#' on) and without blanks at either end.
static S trim(S s) {
  s = s.substr(0, s.find('#'));
  const size_t a = s.find_first_not_of(" \t");
  return a == s.npos ? "" : s.substr(a, s.find_last_not_of(" \t") + 1 - a);
}

// True if s starts with one of the blank-separated words of l; whole: if it equals one.
static bool pre(const S& s, const char* l, bool whole = false) {
  for (size_t n; *l; l += n + !!l[n])
    if (n = strcspn(l, " "); (whole ? s.size() == n : s.size() >= n) && !memcmp(s.data(), l, n)) return true;
  return false;
}

static bool one(const S& s, const char* l) { return pre(s, l, true); }

// If s is a word of l, alone or with a size suffix b, w, l, q: the operand size in bytes (8 without suffix); else 0.
static int sized(const S& s, const char* l) {
  if (one(s, l)) return 8;
  const char* p = strchr("bwlq", s.back());
  return p && one(s.substr(0, s.size() - 1), l) ? 1 << (p - "bwlq") : 0;
}

// Bit position of a register given by its name without '%'; all widths of a register share one position. -1: unknown.
static int reg(const S& r) {
  if (r.size() > 3 && strchr("xyz", r[0]) && !r.compare(1, 2, "mm")) return VEC + atoi(&r[3]);
  if (r.size() == 2 && r[0] == 'k' && isdigit(r[1])) return MASK + r[1] - '0';
  if (r.size() > 1 && r[0] == 'r' && isdigit(r[1])) return atoi(&r[1]);
  const char* n[] = {"rax eax ax al ah", "rcx ecx cx cl ch", "rdx edx dx dl dh", "rbx ebx bx bl bh",
                     "rsp esp sp spl",   "rbp ebp bp bpl",   "rsi esi si sil",   "rdi edi di dil"};
  for (int i = 0; i < 8; i++)
    if (one(r, n[i])) return i;
  return -1;
}

// Parses one trimmed instruction. ro: the labels that lie in read-only sections. The result errs on the safe side: an
// instruction or operand that is not recognised sets wall or wild.
static Ins parse(const S& s, const std::set<S>& ro) {
  Ins I;
  const size_t e = s.find_first_of(" \t");
  const S op = s.substr(0, e);
  S a;
  std::vector<S> p;
  uint64_t ks = 0;
  bool few = false, zeroes = false;
  int depth = 0;
  // The bit of register r; an unknown register makes the instruction a wall.
  auto bit = [&](int r) {
    if (r < 0 || r >= CF) {
      I.wall = true;
      return 0ull;
    }
    return 1ull << r;
  };
  // Splits the operands at commas outside parentheses into p. Of {...}, a mask register goes to ks, and a broadcast
  // {1toN} sets few: the memory operand is a single element.
  for (size_t i = e == s.npos ? s.size() : e; i < s.size(); i++) {
    if (s[i] == '{') {
      const size_t z = s.find('}', i);
      const S k = s.substr(i + 1, z - i - 1);
      if (k[0] == '%') ks |= bit(reg(k.substr(1))), I.in.push_back(reg(k.substr(1)));
      few |= pre(k, "1to");
      zeroes |= k == "z";
      i = z == s.npos ? s.size() : z;
      continue;
    }
    depth += (s[i] == '(') - (s[i] == ')');
    if (s[i] == ',' && !depth) {
      if (!a.empty()) p.push_back(a);
      a.clear();
    } else if (!isspace(s[i])) a += s[i];
  }
  if (!a.empty()) p.push_back(a);
  // test: vector and mask instructions that only set flags; look: instructions whose last operand is not written.
  const bool test = pre(op, "kortest ktest vcomis vucomis") || op == "vptest",
             look = test || sized(op, "cmp test bt") || pre(op, "prefetch");
  // Scalar instructions by their effect on the flags: full writes all, step all but the carry, shift and both may keep
  // some, plain touches none. Each holds the operand size in bytes, or 0.
  const int full =
                sized(op, "add sub and or xor cmp test neg imul tzcnt lzcnt popcnt bzhi blsr blsi blsmsk andn bextr"),
            step = sized(op, "inc dec"), shift = sized(op, "sal shl shr sar"),
            both = sized(op, "adc sbb bt rol ror bsf bsr"),
            plain = sized(op, "mov movabs lea not shlx shrx sarx pdep pext rorx bswap");
  const uint64_t F = 3ull << CF;  // both flag bits
  I.r = ks;
  if (test || full) I.w = F;
  // A shift by one (no count operand) or by a constant from 1 to 31 (to 63 with suffix q) sets the flags. With any
  // other count they may stay, so the flags count as read and written.
  else if (shift && p.size() &&
           (p.size() == 1 ||
            (p[0][0] == '$' && atoi(&p[0][1]) > 0 && atoi(&p[0][1]) < (shift == 8 && op.back() == 'q' ? 64 : 32))))
    I.w = F;
  else if (shift || both) I.r |= F, I.w = F;
  else if (step) I.w = 1ull << REST;
  else if (pre(op, "cmov set")) I.r |= F;
  else if (one(op, "cltq cwtl")) I.r = I.w = 1;  // rax
  else if (one(op, "cltd cqto")) I.r = 5, I.w = 4;  // read rax and rdx, write rdx
  else if (!plain && !one(op, "movzbl movzbw movzbq movzwl movzwq movsbl movsbw movsbq movswl movswq movslq nop") &&
           !pre(op, "prefetch v k"))
    I.wall = true;
  if (pre(op, "vp2inter vpcmpestr vpcmpistr vzero vmaskmovdqu vldmx vstmx v4f vp4d vtest") ||
      (pre(op, "imul") && p.size() < 2))
    I.wall = true;
  // Gathers and scatters also write their mask register; without one they are not understood.
  if (op.find("gather") != op.npos || op.find("scatter") != op.npos) I.w |= ks, I.wall |= !ks;
  // For shape(). anew: the old value of the destination plays no part; nil: nor do the sources (x ^ x).
  const bool anew = op[0] == 'v' ? (!ks || zeroes) && !pre(op, "vfm vfnm vpternlog vpdp vdp vpermt2 vpermi2 vpshldv vpshrdv vpmadd52 vfixup")
                                 : pre(op, "k mov lea set tzcnt lzcnt popcnt pdep pext shlx shrx sarx rorx andn bzhi bextr bls") ||
                                       (pre(op, "imul") && p.size() > 2),
             nil = pre(op, "xor vxor vpxor kxor") && p.size() > 1 && p[0] == p[1];
  I.what = mix(mix(0, op), few + 2 * zeroes);
  if (I.r & F) I.in.push_back(REST);
  for (size_t i = 0; i < p.size(); i++) {
    const S& x = p[i];
    const bool last = i + 1 == p.size() && !look;  // the destination operand
    if (x[0] == '$') {
      I.what = mix(I.what, isdigit(x[1]) || x[1] == '-' ? x : "$");
      continue;
    }
    if (x[0] == '%' && x.find(':') == x.npos) {
      const uint64_t m = bit(reg(x.substr(1)));
      // Every register operand counts as read, the destination too.
      I.r |= m;
      if (last) I.w |= m;
      I.what = mix(I.what, reg(x.substr(1)) >= VEC ? x[1] : 'r');
      if (m && !nil && !(last && anew)) I.in.push_back(reg(x.substr(1)));
      continue;
    }
    // Memory operand disp(base,index,scale): d = disp, f = the three fields in the parentheses.
    const size_t o = x.find('(');
    S d = x.substr(0, o), f[3];
    int b = -1, ix = -1;
    if (o != x.npos)
      for (size_t j = o + 1, k = 0; j + 1 < x.size(); j++) {
        if (x[j] == ',') k += k < 2;
        else f[k] += x[j];
      }
    if (f[0].size() && f[0] != "%rip") I.r |= bit(b = reg(f[0].substr(1)));
    if (f[1].size()) I.r |= bit(ix = reg(f[1].substr(1)));
    I.what = mix(mix(I.what, 256 + (b >= 0) + 2 * (ix >= 0)), f[2]);
    for (int r : {b, ix})
      if (r >= 0) I.in.push_back(r);
    if (pre(op, "lea prefetch")) {  // these use the address registers only
      I.d = atol(d.c_str());
      continue;
    }
    // A second memory operand, or bt on memory, is not modelled.
    I.wall |= I.mem || pre(op, "bt");
    I.mem = true;
    I.b = b;
    I.x = ix;
    I.sc = f[2].empty() ? 1 : atoi(f[2].c_str());
    I.wild = ix >= VEC || d.find_first_of(":@*") != d.npos;
    I.st = last || op.find("scatter") != op.npos;
    // The displacement must be a sum of numbers and at most one symbol with positive sign; else the address is wild.
    for (size_t j = 0; j < d.size() && !I.wild;) {
      const int sg = d[j] == '-' ? -1 : 1;
      j += d[j] == '-' || d[j] == '+';
      const size_t z = std::min(d.find_first_of("+-", j), d.size());
      const S t = d.substr(j, z - j);
      j = z;
      if (isdigit(t[0])) I.d += sg * strtol(t.c_str(), 0, 0);
      else I.wild = sg < 0 || I.y.size() || t.empty(), I.y = t;
    }
    // Loads from compiler constants (.LC) and from labels of read-only sections cannot meet a store.
    I.ro = !I.wild && !I.st && (pre(I.y, ".LC") || ro.count(I.y));
    const int g = full | step | shift | plain;  // operand size of a scalar instruction
    // Bytes that the access touches, or an upper bound.
    I.n = few                                                                              ? 8
          : g && p.size() && op[0] != 'v'                                                  ? g
          : one(op, "vpbroadcastb kmovb movzbl movzbw movzbq movsbl movsbw movsbq")        ? 1
          : one(op, "vpbroadcastw kmovw movzwl movzwq movswl movswq vpinsrw vpextrw")      ? 2
          : one(op, "vpbroadcastd vbroadcastss vmovd vmovss vpinsrd vpextrd kmovd movslq") ? 4
          : one(op, "vpbroadcastq vbroadcastsd vmovq vmovsd vpinsrq vpextrq kmovq")        ? 8
          : pre(op, "vbroadcasti32x4 vbroadcastf32x4 vbroadcasti64x2 vbroadcastf64x2 vbroadcasti128 vbroadcastf128")
              ? 16
          : s.find("%zmm") != s.npos || pre(op, "vcvt vfpclass") ? 64
          : s.find("%ymm") != s.npos                             ? 32
          : s.find("%xmm") != s.npos                             ? 16
          : op[0] == 'v'                                         ? 64
                                                                 : 8;
  }
  I.wall |= I.w >> 4 & 1;  // writes the stack pointer
  if (I.wall) I.r |= F, I.w |= F;
  return I;
}

// True if the instructions I, executed in the order o, compute the same as in their own order. o holds indices into I,
// each exactly once; negative entries stand for inserted jumps and are skipped.
static bool proven(const std::vector<Ins>& I, const std::vector<int>& o) {
  const int n = I.size();
  // at[i]: new position of instruction i. from[64 * i + r]: last writer of bit position r before instruction i in the
  // original order (-1: before the block); row n holds the last writers at the end of the block.
  std::vector<int> at(n, -1), from(64 * (n + 1)), last(64, -1);
  int k = 0;
  // o must be a permutation of 0 .. n - 1.
  for (int i : o)
    if (i >= 0) {
      if (i >= n || at[i] >= 0) return false;
      at[i] = k++;
    }
  if (k != n) return false;
  for (int i = 0; i <= n; i++) {
    for (int r = 0; r < 64; r++) from[64 * i + r] = last[r];
    if (i == n) break;
    for (int r = 0; r < 64; r++)
      if (I[i].w >> r & 1) last[r] = i;
  }
  // Replay in the new order: every read must see the same writer, and the final writers must be the same.
  last.assign(64, -1);
  for (int i : o)
    if (i >= 0)
      for (int r = 0; r < 64; r++) {
        if ((I[i].r >> r & 1) && last[r] != from[64 * i + r]) return false;
        if (I[i].w >> r & 1) last[r] = i;
      }
  for (int r = 0; r < 64; r++)
    if (last[r] != from[64 * n + r]) return false;
  // Every two instructions that change sides: neither is a wall; if both access memory, one stores and neither is
  // read-only, they must be shown not to overlap.
  for (int j = 0; j < n; j++)
    for (int i = 0; i < j; i++)
      if (at[i] > at[j]) {
        const Ins &a = I[i], &b = I[j];
        if (a.wall || b.wall) return false;
        if (!a.mem || !b.mem || !(a.st || b.st) || a.ro || b.ro) continue;
        if (a.wild || b.wild) return false;
        // Two different symbols without registers are taken as distinct objects.
        if (a.b < 0 && a.x < 0 && b.b < 0 && b.x < 0 && a.y.size() && b.y.size() && a.y != b.y) continue;
        // Otherwise both addresses must have the same form with unchanged register values, and disjoint byte ranges.
        const bool same = a.b == b.b && a.x == b.x && a.sc == b.sc && a.y == b.y &&
                          (a.b < 0 || from[64 * i + a.b] == from[64 * j + a.b]) &&
                          (a.x < 0 || from[64 * i + a.x] == from[64 * j + a.x]);
        if (!same || (a.d + a.n > b.d && b.d + b.n > a.d)) return false;
      }
  return true;
}

// The shape of a block: returns its key and fills `by` with the instructions in an order that follows from the shape
// alone. Nodes are the instructions and the registers as the block finds them. A node's label starts from Ins::what and
// takes in, round after round, the labels of the nodes that feed it and of those that it feeds, a load being fed by
// the store to its address (colour refinement; Weisfeiler & Leman, Nauchno-Tekhn. Inform. 2(9):12, 1968). Instructions
// with one label go by their displacements.
static uint64_t shape(const std::vector<Ins>& I, std::vector<int>& by) {
  const int n = I.size();
  std::vector<std::vector<int>> from(n);
  std::vector<uint64_t> label(n + 64), next;
  int last[64];
  for (int r = 0; r < 64; r++) last[r] = n + r, label[n + r] = r == 4 ? 4 : r < VEC ? 0 : r < MASK ? 1 : r < CF ? 2 : 3;
  std::vector<int> base(n), index(n);
  for (int i = 0; i < n; i++) {
    const Ins& a = I[i];
    label[i] = a.what;
    for (int r : a.in) from[i].push_back(last[r]);
    base[i] = a.b < 0 ? -1 : last[a.b];
    index[i] = a.x < 0 ? -1 : last[a.x];
    for (int j = i; a.mem && j--;)
      if (const Ins& b = I[j]; b.st && base[j] == base[i] && index[j] == index[i] && b.y == a.y && b.d == a.d) {
        from[i].push_back(j);
        break;
      }
    for (int r = 0; r < 64; r++)
      if (a.w >> r & 1) last[r] = i;
  }
  for (size_t kinds = 0, round = 0; round < 64; round++) {
    next.assign(n + 64, 0);
    for (int i = 0; i < n; i++)
      for (size_t k = 0; k < from[i].size(); k++) next[from[i][k]] += mix(label[i], k);
    for (int i = 0; i < n + 64; i++) {
      uint64_t h = mix(label[i], next[i]);
      for (size_t k = 0; i < n && k < from[i].size(); k++) h = mix(h, label[from[i][k]]);
      next[i] = h;
    }
    label.swap(next);
    const size_t now = std::set<uint64_t>(label.begin(), label.end()).size();
    if (now == kinds) break;
    kinds = now;
  }
  uint64_t key = n;
  by.resize(n);
  for (int i = 0; i < n; i++) by[i] = i, key += mix(1, label[i]);
  std::stable_sort(by.begin(), by.end(),
                   [&](int a, int b) { return label[a] != label[b] ? label[a] < label[b] : I[a].d < I[b].d; });
  return key;
}

// Tells blocks of one shape apart: the compiler's order and the displacements.
static uint64_t detail(const std::vector<Ins>& I, const std::vector<int>& by) {
  uint64_t h = 0;
  for (int k : by) h = mix(mix(h, k), I[k].d);
  return h;
}

// A quick key that spares shape() for most blocks: the instruction names, in any order.
static uint64_t names(const std::vector<S>& t) {
  uint64_t h = 0;
  for (const S& s : t) h += mix(0, s.substr(0, s.find_first_of(" \t")));
  return h;
}

// The kind of each line of L: 0 ends a block, 1 instruction, 2 blank or comment, 3 a jump to the next line (.LJ) and its
// label. A spare entry at the end closes the last block. ro receives the labels in read-only sections.
static std::vector<char> kinds(const std::vector<S>& L, std::set<S>& ro) {
  const int n = L.size();
  std::vector<char> kind(n + 1, 0);
  bool fixed = false;  // the current section starts with .rodata
  for (int i = 0; i < n; i++) {
    const S t = trim(L[i]);
    if (pre(t, ".section .text .data .bss .pushsection .popsection .previous"))
      fixed = pre(t, ".section") && t.find(".rodata") == t.find('.', 1);
    if (fixed && t.size() && t.back() == ':') ro.insert(t.substr(0, t.size() - 1));
    if (pre(t, "jmp") && t.find(".LJ") != t.npos && i + 1 < n && L[i + 1] == t.substr(t.find(".LJ")) + ":") {
      kind[i] = kind[i + 1] = 3;
      i++;
      continue;
    }
    kind[i] =
        t.empty()
            ? 2
            // Labels, directives, jumps, calls, stack and ordering instructions end a block; popcnt is named since the
            // prefix pop would catch it.
            : pre(t, "popcnt") ||
                  (t.back() != ':' &&
                   !pre(
                       t,
                       ". j call ret rep lock leave push pop vzero syscall ud2 int3 notrack cpuid rdtsc pause sfence lfence mfence"));
  }
  // Inline assembly (#APP to #NO_APP, statements parted by the line marker): a statement with labels, directives or
  // several instructions on a line stays as it is.
  for (int i = 0; i < n; i++)
    if (L[i] == "#APP")
      for (int a = i + 1; a < n && L[a] != "#NO_APP"; i = a) {
        int e = a;
        bool odd = false;
        for (; e < n && L[e] != "# 0 \"\" 2" && L[e] != "#NO_APP"; e++) {
          const S t = trim(L[e]);
          odd |= kind[e] != 3 && t.size() &&
                 (t[0] == '.' || t.find_first_of(";\\") != t.npos || t.substr(0, t.find_first_of(" \t")).back() == ':');
        }
        if (odd)
          for (int k = a; k < e; k++) kind[k] = 0;
        a = e + (e < n && L[e] != "#NO_APP");
      }
  return kind;
}

// The block that begins at line i: t receives its instructions. Returns the line behind it; the block runs to the last
// line that is no comment before a line of kind 0.
static int block(const std::vector<S>& L, const std::vector<char>& kind, int i, std::vector<S>& t) {
  int e = i;
  for (int j = i; kind[j]; j++)
    if (kind[j] != 2) e = j + 1;
  for (int j = i; j < e; j++)
    if (kind[j] == 1) t.push_back(trim(L[j]));
  return e;
}

// Arguments: assembly in, assembly out, table; a fourth argument of any value reports each known block on stderr.
// Returns nonzero if the output could not be written.
int main(int, char** v) {
  std::vector<S> L;
  std::ifstream in(v[1]), tab(v[3], std::ios::binary);
  std::ofstream out(v[2]);
  // By shape(): detail() and the new order of each block that was tuned.
  std::unordered_map<uint64_t, std::vector<std::pair<uint64_t, std::vector<int>>>> T;
  std::set<uint64_t> quick;  // names() of the blocks in T
  std::set<S> ro;  // labels in read-only sections
  // Table records: names(), shape() and detail() (8 bytes each), count (2 bytes), then count places of 16 bits in the
  // order that shape() gives; -1 inserts a jump to the next line.
  for (uint64_t h[3]; tab.read((char*)h, 24);) {
    uint16_t m = 0, x = 0;
    tab.read((char*)&m, 2);
    quick.insert(h[0]);
    auto& o = T[h[1]].emplace_back(h[2], std::vector<int>()).second;
    while (m-- && tab.read((char*)&x, 2)) o.push_back((int16_t)x);
  }
  for (S s; getline(in, s);) L.push_back(s);
  const int n = L.size();
  const std::vector<char> kind = kinds(L, ro);
  // Writes the output block by block; jumps numbers the labels .LO of inserted jumps.
  for (int i = 0, jumps = 0; i < n;) {
    if (kind[i] != 1 && kind[i] != 3) {
      out << L[i++] << '\n';
      continue;
    }
    std::vector<S> t;
    const int e = block(L, kind, i, t);
    std::vector<int> o;  // the new order, as indices into t
    bool ok = false;
    if (quick.count(names(t))) {
      std::vector<Ins> I;
      std::vector<int> by;
      for (const S& s : t) I.push_back(parse(s, ro));
      const uint64_t h = shape(I, by);
      if (const auto f = T.find(h); f != T.end()) {
        // First the order made for this very block, then those of its like.
        for (int like = 0; like < 2; like++)
          for (const auto& [d, x] : f->second)
            if (!ok && like == (d != detail(I, by))) {
              o.clear();
              for (int k : x) o.push_back(k < 0 || k >= (int)by.size() ? k : by[k]);
              ok = proven(I, o);
            }
        if (v[4]) fprintf(stderr, "line %d: %zu instructions %s\n", i + 1, t.size(), ok ? "taken" : "REFUSED");
      }
    }
    // A proven order is written without the comments and .LJ jumps of the block; else the lines are copied.
    if (ok) {
      for (int k : o)
        if (k >= 0) out << '\t' << t[k] << '\n';
        else out << "\tjmp\t.LO" << jumps << "\n.LO" << jumps << ":\n", jumps++;
      i = e;
    } else
      while (i < e) out << L[i++] << '\n';
  }
  return !out;
}

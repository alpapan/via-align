// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// front.cpp: all that is done for one chain alone, and the record in which a database stores the result.
// A record is the same on every kind of processor and is read in place. One that does not pass the tests of sound() is
// not used: the chain is then worked out from its residues.

#include "parse.h"
#include "cpl.h"
#include <csignal>
#include <mutex>

namespace {
enum : uint32_t { FORM = 0x46310000 + 257 * ZG };  // to be counted up when a step of shape() or its weights change

// The first 64 bytes of a record. full, L: residues as in the file and after the mask; units, inserts, pieces: entries
// of Chain::unit, ins and piece; given: Handed::Chain::predicted; sh: of cpl::Pts; sum: of sums().
struct Head {
  uint32_t form;
  uint16_t full, L, units, inserts, pieces;
  uint8_t given, predicted, solved, bare, sh, unused[29];
  uint64_t sum[2];
};

static_assert(sizeof(Head) == 64, "one line");

enum Part { UNITS, INSERTS, PIECES, LETTERS, ORIG, FULL, PLANES, POINTS, FITS, END };

// Bounds on what shape() gives: entries (dom2.h, cut.h), letters, points (cpl.h), the bias term of the planes (enc.ssn).
constexpr int MOST_UNITS = 516, MOST_INSERTS = 16, MOST_PIECES = 640, LAST = AA_X, FAR_POINT = 26000, BIAS = 32 * 76;

size_t lines(size_t bytes) { return bytes + 63 & ~(size_t)63; }

// Where the parts lie. In this order all that may be read before and behind a part lies within the record.
struct Plan {
  size_t at[END + 1], bytes[END];
  int zld, W;

  explicit Plan(const Head& h) : zld(64 * ((h.L + 15) / 16 | 1)), W((h.full + 31) & ~15) {
    const bool cut = h.L < h.full;
    bytes[UNITS] = sizeof(Dun) * h.units;
    bytes[INSERTS] = sizeof(Skip) * h.inserts;
    bytes[PIECES] = sizeof(Dom) * h.pieces;
    bytes[LETTERS] = h.L + PADL;
    bytes[ORIG] = cut ? 2 * (h.L + PADL) : 0;
    bytes[FULL] = cut ? h.full + PADL : 0;
    bytes[PLANES] = (ZG + 1) * zld;
    bytes[POINTS] = 8 * (W + cpl::mids(h.full));
    bytes[FITS] = 8 * h.full;
    at[0] = sizeof h;
    for (int k = 0; k < END; k++) at[k + 1] = at[k] + lines(bytes[k]);
    at[END] += 8 * 32;
  }
};

// Vectors of the processor's width, N dwords.
#if defined(__AVX512F__)
enum { N = 16 };
#elif defined(__AVX2__)
enum { N = 8 };
#else
enum { N = 4 };
#endif
typedef uint64_t Q __attribute__((vector_size(4 * N)));
typedef uint32_t D __attribute__((vector_size(4 * N)));
typedef int32_t S __attribute__((vector_size(4 * N)));
typedef uint8_t B __attribute__((vector_size(4 * N)));

template <class V> bool none(V v) {
  uint64_t any = 0;
  for (int k = 0; k < N / 2; k++) any |= ((Q)v)[k];
  return !any;
}

// Two sums over the record but for its own sums, the second weighted by place (Fletcher, IEEE Trans Commun 30:247, 1982).
void sums(const char* record, size_t bytes, uint64_t* sum) {
  Q a[16 / N] = {}, b[16 / N];
  memcpy(a, record, offsetof(Head, sum));
  memcpy(b, a, sizeof a);
  for (const Q *p = (const Q*)(record + 64), *e = (const Q*)(record + bytes); p < e; p += 16 / N)
    for (int k = 0; k < 16 / N; k++) a[k] += p[k], b[k] += a[k];
  sum[0] = sum[1] = 0;
  for (int k = 0; k < 8; k++)
    sum[0] += a[2 * k / N][k % (N / 2)] * (2 * k + 1), sum[1] += b[2 * k / N][k % (N / 2)] * (2 * k + 1);
}

// n letters, then PADL unknown ones.
bool letters(const uint8_t* aa, int n) {
  B bad = {};
  for (int i = 0; i < n; i += 4 * N) bad |= (B)(*(const B*)(aa + i) > LAST);
  for (int i = n; i < n + PADL; i++) bad[0] |= aa[i] ^ AA_X;
  return none(bad);
}

bool within(float x, float low, float high) { return x >= low && x <= high; }

// True if the record is whole and holds no value that shape() cannot give and that could lead a step out of its arrays.
bool sound(const char* r, size_t bytes, const Plan& p) {
  const Head& h = *(const Head*)r;
  const int L = h.L, full = h.full;
  uint64_t sum[2];
  if (h.form != FORM || L < 1 || L > full || bytes != p.at[END] || h.units & 3 || !h.units || h.units > MOST_UNITS ||
      h.inserts > MOST_INSERTS || h.pieces == 1 || h.pieces > MOST_PIECES || h.sh < 1 || h.sh > 14 || h.solved >= SOLVED ||
      (h.predicted | h.bare) > 1)
    return false;
  sums(r, bytes, sum);
  if (sum[0] != h.sum[0] || sum[1] != h.sum[1]) return false;

  const Dun* unit = (const Dun*)(r + p.at[UNITS]);
  for (int k = 0; k < h.units; k++)
    if (const Dun& u = unit[k]; u.s > (uint32_t)full || u.n > full - u.s || !within(u.small, 0, 1e30f) ||
                                !within(u.large, 0, 1e30f) || (k + 4 < h.units ? !u.n : k + 1 == h.units ? u.n : !u.n && (&u)[1].n))
      return false;
  const Skip* ins = (const Skip*)(r + p.at[INSERTS]);
  for (int k = 0; k < h.inserts; k++)
    if (const Skip& q = ins[k]; !q.c || q.c >= q.d || q.d >= L || !within(q.p, 0, 1) || !within(q.price, 0, 1e3f))
      return false;
  const Dom* piece = (const Dom*)(r + p.at[PIECES]);
  for (int k = 0; k < h.pieces; k++)
    if (const Dom& d = piece[k]; d.nseg != 1 || d.s[0] != (k ? (&d)[-1].e[0] : 0) || d.e[0] <= d.s[0] ||
                                 (k + 1 == h.pieces && d.e[0] != L))
      return false;
  const uint8_t* aa = (const uint8_t*)r + p.at[LETTERS];
  if (!letters(aa, L)) return false;
  if (L < full) {
    const uint16_t* orig = (const uint16_t*)(r + p.at[ORIG]);
    bool bad = orig[L - 1] >= full;
    for (int i = 1; i < L; i++) bad |= orig[i] <= orig[i - 1];
    for (int i = L; i < L + PADL; i++) bad |= orig[i] != full - 1;
    if (bad || !letters((const uint8_t*)r + p.at[FULL], full)) return false;
  }

  S lane, bad = {};
  for (int k = 0; k < N; k++) lane[k] = k;
  // Planes: bytes under 128, the first one 64; the last plane holds a letter and a rest that fits the sum of the bytes
  // (enc.cpp).
  const char* z = r + p.at[PLANES];
  for (int i = 0; i < L; i += N, z += 4 * N) {
    D any = {}, halves = {};
    for (int g = 0; g < ZG; g++) {
      const D u = *(const D*)(z + g * p.zld);
      any |= u;
      halves += (u & 0x00ff00ff) + (u >> 8 & 0x00ff00ff);
    }
    const D sum = (halves & 0xffff) + (halves >> 16);
    const S last = *(const S*)(z + ZG * p.zld), a = last + (S)((sum << 8) - sum >> 2) - ZREST / 4;
    bad |= (lane + i < L) & ((S)(any & 0x80808080 | (*(const D*)z ^ 64) & 255) | ((last & 31) > LAST) | (a > BIAS) | (a < -BIAS));
  }
  // Points: within the limit, zero from the end on, and the fourth number follows from the others (cpl::pack).
  const S *xy = (const S*)(r + p.at[POINTS]), *zw = xy + p.W / N;
  auto far = [](S x) { return (x > FAR_POINT) | (x < -FAR_POINT); };
  for (int i = 0; i < p.W; i += N, xy++, zw++) {
    const S x = *xy << 16 >> 16, y = *xy >> 16, t = *zw << 16 >> 16, n = (S)((D)(x * x) + (D)(y * y) + (D)(t * t));
    bad |= far(x) | far(y) | far(t) | (((1 << h.sh) - n >> h.sh + 1) ^ *zw >> 16) | (lane + i >= full) & (*xy | *zw);
  }
  // Rows of the fit: a level from 1 on and a letter in the last word (fit16::Res).
  const Q* fit = (const Q*)(r + p.at[FITS]);
  for (int i = 0; i < full; i += N / 2, fit++) {
    const S c = (S)(*fit >> 48);
    bad |= ((lane >> 1) + i < full) & ((lane & 1) == 0) & (((c & 7) == 0) | ((c >> 3 & 31) > LAST));
  }
  return none(bad);
}

// Backbone rebuilding, mask, encoding, domains and pieces. Of the atoms only those that are read later stay.
void shape(Chain& c) {
  check_names(c);
  if (c.ca_only) catrace(c);
  lean_chain(c);
  mask(c);
  parse_rest(c);
  chain_keep(c);
  encode_chain(c);
  lean_say(c);
  domain_chain(c);  // likely inserts for the alignment, likely domains for later steps
  cut_chain(c);
  // The coordinates and plddt lay in scratch arrays of the thread; what was not kept is no longer reachable.
  for (int a = 0; a < NATOM; a++) c.x[a] = c.y[a] = c.z[a] = nullptr;
  c.plddt = nullptr;
}

// What follows shape() in a run: the notes of the chain and its seed keys.
void enter(Chain& c) {
  solved_note(c);
  if (c.bare) nameless++;
  if (c.orig) mask_note(c, c.full->L - c.L);
  seed_chain(c);
}

const int FAULTS[] = {SIGSEGV, SIGBUS, SIGFPE, SIGILL};
struct sigaction before[4];

// A fault in search_front() drops the record; any other is left to whoever handled it before.
void dropped(int sig) {
  if (t_held) siglongjmp(t_guard_jump->jb, 1);
  for (int k = 0; k < 4; k++)
    if (FAULTS[k] == sig) sigaction(sig, before + k, nullptr);
}
}

void front(Chain& c) {
  shape(c);
  enter(c);
}

bool front_take(Chain& c, const Handed::Stored& in) {
  const char* r = (const char*)in.record;
  if (SET.mask != MASK_ON || in.bytes < sizeof(Head) || (uintptr_t)r & 63) return false;
  const Head& h = *(const Head*)r;
  const Plan p(h);
  if (h.full != in.n || h.given != in.predicted || !sound(r, in.bytes, p)) return false;
  cpl::Pts* points = tl_new<cpl::Pts>(1);
  *points = {(const int32_t*)(r + p.at[POINTS]), (const int32_t*)(r + p.at[POINTS]) + p.W, h.sh};
  c.L = h.L;
  c.predicted = h.predicted;
  c.solved = h.solved;
  c.bare = h.bare;
  c.aa = (uint8_t*)r + p.at[LETTERS];
  c.zp = (uint8_t*)r + p.at[PLANES];
  c.zld = p.zld;
  c.unit = (Dun*)(r + p.at[UNITS]);
  c.ins = (c.nins = h.inserts) ? (Skip*)(r + p.at[INSERTS]) : nullptr;
  c.piece = (c.npc = h.pieces) ? (Dom*)(r + p.at[PIECES]) : nullptr;
  c.ext[EXT_POL] = points;
  c.ext[EXT_EXACT] = (void*)(r + p.at[FITS]);
  c.full = &c;
  if (h.L < h.full) {
    Chain& f = *tl_new<Chain>(1) = c;
    f.L = h.full, f.aa = (uint8_t*)r + p.at[FULL], c.full = f.full = &f, c.orig = (const uint16_t*)(r + p.at[ORIG]);
  }
  enter(c);
  return true;
}

extern "C" size_t search_front(const Handed::Chain& in, const void** record) {
  static std::once_flag once;
  std::call_once(once, [] {
    encode_net();
    struct sigaction a = {};
    a.sa_handler = dropped;
    a.sa_flags = SA_NODEFER;
    for (int k = 0; k < 4; k++) sigaction(FAULTS[k], &a, before + k);
  });
  if (!in.n || in.n > MAXL) return 0;
  static thread_local Pool zone;
  static thread_local Buf out;
  GuardJump back;
  volatile size_t bytes = 0;
  int notes = 0;
  if (!sigsetjmp(back.jb, 0)) {
    t_guard_jump = &back;
    t_held = &notes;
    tl_zone(&zone);
    Chain c = {};
    c.id = "";
    parse(c, in);
    shape(c);
    Head h = {FORM, (uint16_t)c.full->L, (uint16_t)c.L, 4, (uint16_t)c.nins, (uint16_t)c.npc, in.predicted, c.predicted,
              c.solved, c.bare, (uint8_t)((const cpl::Pts*)c.ext[EXT_POL])->sh};
    while (c.unit[h.units - 1].n) h.units += 4;
    const Plan p(h);
    char* r = (char*)memset(out.get<char>(p.at[END]), 0, p.at[END]);
    const void* part[END] = {c.unit, c.ins, c.piece, c.aa, c.orig, c.full->aa, nullptr,
                             ((const cpl::Pts*)c.ext[EXT_POL])->xy, c.ext[EXT_EXACT]};
    for (int k = 0; k < END; k++)
      if (part[k]) memcpy(r + p.at[k], part[k], p.bytes[k]);
    for (int g = 0; g <= ZG; g++) memcpy(r + p.at[PLANES] + g * p.zld, c.zp + g * c.zld, 4 * c.L);
    *(Head*)r = h;
    sums(r, p.at[END], ((Head*)r)->sum);
    *record = r;
    // A chain that meets a limit gets no record, so that every run on it tells of the limit.
    if (!notes && sound(r, p.at[END], p)) bytes = p.at[END];
  }
  tl_zone(nullptr);
  zone.again();
  encode_again();
  t_held = nullptr;
  t_guard_jump = nullptr;
  return bytes;
}

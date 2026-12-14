// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// out.cpp: writes the output list as text, through one small buffer that is used again and again.
// A line is: id of A, tab, id of B, tab, blocks "a-b:n" separated by commas, tab, score, tab, own score (after "stub:"
// on a short line), newline.
// Positions are 0-based inside and printed 1-based, in the numbering of the chain files (before the mask).
// The file also holds the limits on bytes and lines of a list, and the extension of alignments between files of nearly
// one sequence by their letters.

#include "stages.h"
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

enum { NUMS = 10000 };  // size of T_num: numbers of up to four digits

// Numbers as text: the digits from the first byte on, their count in the last (top) byte. Only the first T_made entries
// are filled (out_open).
uint64_t T_num[NUMS];

namespace {
unsigned T_made;  // entries of T_num that are filled

// Writes the decimal digits of v at p and returns the end.
char* put_big(char* p, uint64_t v) {
  char t[24];
  int k = 0;
  do {
    t[k++] = '0' + v % 10;
    v /= 10;
  } while (v);
  while (k) *p++ = t[--k];
  return p;
}

// Writes v in decimal and the character `then` behind it; returns the end. Eight bytes at p may be overwritten.
inline char* put(char* p, unsigned v, char then) {
  if (__builtin_expect(v < T_made, 1)) {
    const uint64_t w = T_num[v];
    memcpy(p, &w, 8);
    p += w >> 56;
  } else p = put_big(p, v);
  *p = then;
  return p + 1;
}

// Writes the blocks of four pairs or more as "a-b:n,", their starts counted from 1; a comma follows the last one too.
// small: every printed number has at most four digits. Returns the end; 64 bytes behind it may be written.
char* put_blocks(char* p, const Blk* b, int nb, bool small) {
  const int least = 4;
#if SS_NATIVE
  // Vector form, eight blocks (24 numbers of 16 bits) a turn. Each number is split into four digits by multiplication
  // with reciprocals (Granlund & Montgomery, PLDI 1994, section 4). 12 numbers with their separators make 60 bytes,
  // from which leading zeros are removed. at[g]: source byte of each digit for group g of 12 numbers; add: '0' or the
  // separator.
  struct Tab {
    alignas(64) uint8_t at[2][64], add[64];

    constexpr Tab() : at(), add() {
      for (int j = 0; j < 60; j++) {
        const int i = j / 5, r = j % 5;
        for (int g = 0; g < 2; g++) at[g][j] = 2 * (12 * g + i) + (r & 1) + (r & 2) * 32;
        add[j] = r < 4 ? '0' : "-:,"[i % 3];
      }
    }
  };

  static constexpr Tab T;
  // FIRST: every fifth bit; DIGITS: the four bits from each on
  const uint64_t FIRST = 0x0084210842108421ull, DIGITS = FIRST * 15;

  enum { BY100 = (1 << 19) / 100 + 1, BY10 = (1 << 16) / 10 + 1 };  // reciprocals 2^19 / 100 and 2^16 / 10, rounded up

  if (small) {
    // A block is three words a, b, n: 1 goes to every a and b, nothing to the lengths.
    const __m512i off = _mm512_maskz_set1_epi16(0x249249 | 0x492492, 1);
    for (; nb > 0; nb -= 8, b += 8) {
      const __m512i all = _mm512_maskz_loadu_epi16((1u << 3 * std::min(nb, 8)) - 1, b);
      // on: the length words of the blocks that are long enough; all three words of these blocks are packed together.
      const uint32_t on = _mm512_mask_cmpge_epu16_mask(0x924924, all, _mm512_set1_epi16(least));
      const int n = __builtin_popcount(on);
      const __m512i v = _mm512_add_epi16(_mm512_maskz_compress_epi16((on >> 2) * 7, all), off);
      // hi = v / 100 (19 - 16 = 3 bits are still to be shifted out), lo = v % 100.
      const __m512i hi = _mm512_srli_epi16(_mm512_mulhi_epu16(v, _mm512_set1_epi16(BY100)), 3),
                    lo = _mm512_sub_epi16(v, _mm512_mullo_epi16(hi, _mm512_set1_epi16(100)));
      auto two = [](__m512i x) {  // tens t in the low byte, units in the high: t + 256 (x - 10 t)
        const __m512i t = _mm512_mulhi_epu16(x, _mm512_set1_epi16(BY10));
        return _mm512_sub_epi16(_mm512_slli_epi16(x, 8), _mm512_mullo_epi16(t, _mm512_set1_epi16(2560 - 1)));
      };
      const __m512i h = two(hi), l = two(lo);
      // Each group holds up to four blocks of 15 bytes. Of a number the first one to three digits go while they are
      // zero; the fourth digit and the separator always stay.
      for (int g = 0; g < 2; g++) {
        const __m512i d = _mm512_maskz_permutex2var_epi8(DIGITS, h, _mm512_load_si512(T.at[g]), l);
        const uint64_t zero = _mm512_testn_epi8_mask(d, d), z1 = zero & FIRST, z2 = z1 << 1 & zero, z3 = z2 << 1 & zero;
        const uint64_t keep = ((1ull << 15 * std::min(std::max(n - 4 * g, 0), 4)) - 1) & ~(z1 | z2 | z3);
        _mm512_storeu_si512(p, _mm512_maskz_compress_epi8(keep, _mm512_add_epi8(d, _mm512_load_si512(T.add))));
        p += __builtin_popcountll(keep);
      }
    }
    return p;
  }
#endif
  for (int k = 0; k < nb; k++)
    if (b[k].n >= least) p = put(put(put(p, b[k].a + 1, '-'), b[k].b + 1, ':'), b[k].n, ',');
  return p;
}

// What a line needs of a chain, packed in one small record (one for each entry of G.ch).
struct Side {
  uint64_t id, head;  // first 8 bytes of the id; first 8 letters of the file chain
  const uint8_t* aa;  // letters of the chain as in its file
  uint16_t idlen, L;  // L: file length
  bool cut;  // the mask has removed residues
};

// Number of positions t < n at which a[t] and b[t] differ or the letter is unknown.
int differing(const uint8_t* a, const uint8_t* b, int n) {
  int d = 0;
  for (int t = 0; t < n; t += 64) {
    const __mmask64 in = n - t >= 64 ? ~0ull : (1ull << (n - t)) - 1;
    const __m512i x = _mm512_maskz_loadu_epi8(in, a + t), y = _mm512_maskz_loadu_epi8(in, b + t);
    d += __builtin_popcountll(_mm512_cmpneq_epi8_mask(x, y) | _mm512_cmpeq_epi8_mask(x, _mm512_set1_epi8(AA_X)));
  }
  return d;
}

// For two files of nearly one sequence: extends each block along its diagonal, also over residues that mask() removed,
// as far as the letters agree, and merges blocks that then touch. al and the result are in file numbering. If more than
// a tenth of the aligned letters differ, al is returned as it is. The result lasts until the thread's next call.
Aln join_twins(const Side& A, const Side& B, const Aln& al) {
  const int MISS = 2, DROP = 6, TENTH = 10;  // cost of a differing letter; drop that ends a run; share 1/10
  auto same = [&](int i, int j) { return A.aa[i] == B.aa[j] && A.aa[i] != AA_X; };
  int spare = al.len() / TENTH;
  for (int k = 0; k < al.nb; k++)
    if ((spare -= differing(A.aa + al.blk[k].a, B.aa + al.blk[k].b, al.blk[k].n)) < 0) return al;
  // Steps from (i, j) in direction `step`, at most `most` pairs: +1 for equal letters, -MISS otherwise, until the sum
  // falls DROP under its best. Returns the number of steps at the best sum.
  auto run = [&](int i, int j, int step, int most) {
    int s = 0, best = 0, at = 0;
    for (int t = 1; t <= most && s > best - DROP; t++) {
      s += same(i + t * step, j + t * step) ? 1 : -MISS;
      if (s > best) best = s, at = t;
    }
    return at;
  };
  static thread_local Buf bf;
  Blk* o = bf.get<Blk>(al.nb);
  int no = 0, ea = 0, eb = 0;  // ea, eb: ends of the previous output block
  for (int k = 0; k < al.nb; k++) {
    Blk b = al.blk[k];
    const int na = k + 1 < al.nb ? al.blk[k + 1].a : A.L, nb = k + 1 < al.nb ? al.blk[k + 1].b : B.L;
    const int l = run(b.a, b.b, -1, std::min(b.a - ea, b.b - eb)),
              r = run(b.a + b.n - 1, b.b + b.n - 1, 1, std::min(na - b.a, nb - b.b) - b.n);
    b.a -= l;
    b.b -= l;
    b.n += l + r;
    if (no && ea == b.a && eb == b.b) o[no - 1].n += b.n;
    else o[no++] = b;
    ea = b.a + b.n;
    eb = b.b + b.n;
  }
  Aln x;
  x.blk = o;
  x.nb = no;
  return x;
}

// For two files of one sequence: a chain of repeats may have been aligned some repeats off. Returns the alignment of
// residue k to residue k over the whole length if al is shorter and its lDDT is not higher; else al.
Aln on_itself(const Chain& A, const Chain& B, const Aln& al) {
  static thread_local Blk all;
  all = {0, 0, (uint16_t)A.full->L};
  const Aln d{&all, 1};
  return al.len() < all.n && aln_lddt(A, B, d) >= aln_lddt(A, B, al) ? d : al;
}
}

namespace {
const size_t CAP = 1 << 17, ROOM = 1 << 16;  // bytes written at a time; spare room for the longest line
const int MAXBLK = 1000, MAXID = 2000;  // most blocks of a line; most bytes of its two ids together
int fd;
char *buf, *p;  // the buffer of cap + ROOM bytes; end of the text in it
size_t cap = CAP;  // grows while lines are held back (G.fuse)
Side* side;  // one record for each entry of G.ch
// most: byte limit of the list; given: bytes of all lines so far, also of those that SS_FROM_SCORE removes, so that the
// limit acts as without it. cuts: SS_FROM_SCORE is applied as lines are written.
size_t most, given;
bool cuts;

void send(const char* q, const char* end) {
  while (q < end) {
    ssize_t r = write(fd, q, end - q);
    if (r > 0) q += r;
    else if (!r || errno != EINTR) run_fail("write", "cannot write $", G.out);
  }
}

// Writes the first n bytes of the buffer to the file and moves the rest to its start. Lines that are held back stay.
void flush(size_t n) {
  if (G.fuse) {
    if (const size_t has = p - buf; has >= cap) p = (buf = (char*)realloc(buf, (cap *= 2) + ROOM)) + has;
    return;
  }
  send(buf, buf + n);
  p -= n;
  memcpy(buf, buf + n, p - buf);
}

// Appends the id of chain i and a tab; ids of up to 8 bytes come from the Side record.
inline void name(int i) {
  const Side& s = side[i];
  if (s.idlen <= 8) memcpy(p, &s.id, 8);
  else memcpy(p, G.ch[i].id, s.idlen);
  p += s.idlen;
  *p++ = '\t';
}
}

// The most bytes that the list may take: 70,000 a chain of the folder, no less than 256 MiB; practically unlimited
// with the cap off.
size_t out_bytes() { return cap_on() ? std::max(70e3 * G.n_folder, 1. * (1 << 28)) : 1e18; }

// Sets G.read_lines (`share`, or no limit with the cap off) and G.max_lines (as many lines of SHORT_LINE bytes as the
// file holds).
void line_caps(int64_t share) {
  G.read_lines = cap_on() || !share ? share : INT64_MAX / 2;
  G.max_lines = share ? (int64_t)P("out.maxlines", out_bytes() / SHORT_LINE) : 0;
}

// Bytes that the list may still take, less a margin of twice the buffer.
size_t out_left() { return std::max<int64_t>(most - given - 2 * (CAP + ROOM), 0); }

// Where a caller may write whole lines itself; at least ROOM bytes are free there. out_took() then takes them over.
char* out_at() { return p; }

// Counts, for both ids of every line of the text [p, end), one line left out for the reason `what`.
__attribute__((cold)) static void left_lines(const char* what, const char* p, const char* end) {
  for (const char *t, *u; p < end; p = (const char*)memchr(u, '\n', end - u) + 1)
    t = (const char*)memchr(p, '\t', end - p), u = (const char*)memchr(t + 1, '\t', end - t - 1),
    left_note(what, {p, size_t(t - p)}), left_note(what, {t + 1, size_t(u - t - 1)});
}

// Takes over the whole lines between out_at() and end: drops and reports them once the byte limit is passed, applies
// SS_FROM_SCORE if it is due here, and writes CAP bytes when the buffer holds that many.
void out_took(char* end) {
  if (__builtin_expect((given += end - p) > most, 0))
    return left_lines("bytes", p, end),
           limit_note("bytes", "the file was full: % bytes of lines were not written", end - p);
  if (__builtin_expect(cuts, 0)) end = sieve_lines(p, end);
  if ((size_t)((p = end) - buf) >= cap) flush(CAP);
}

// Takes the descriptor that was handed over for the lines; else creates the output file, or empties it. The run ends
// with EXIT_START if that fails.
void out_make() {
  fd = IN->lines >= 0 && !G.form ? IN->lines : open(G.out, O_RDWR | O_CREAT | O_TRUNC | O_APPEND, 0644);
  if (fd < 0) run_fail("write", "cannot write $", G.out, EXIT_START);
}

// Writes all buffered text to the file.
void out_whole() {
  if (p > buf) flush(p - buf);
}

// Prepares writing: limits, the table of numbers, the buffer and the Side records.
void out_open() {
  most = out_bytes();
  cuts = sieve_now();
  // Where put_blocks() uses its vector form, the table serves the whole part of scores alone; else positions too.
  T_made = SS_NATIVE && G.maxL < NUMS ? 100 : std::min<int>(G.maxL + 2, NUMS);
  for (unsigned v = 0; v < T_made; v++) {
    char t[24] = {};
    t[7] = put_big(t, v) - t;
    memcpy(&T_num[v], t, 8);
  }
  p = buf = (char*)malloc(CAP + ROOM);
  out_more(0);
}

// Fills the Side records from chain `from` on (0: all G.n chains; else G.ch has grown, up to G.nall).
void out_more(int from) {
  const int n = from ? G.nall : G.n;
  side = (Side*)realloc(side, sizeof(Side) * n + 1);
  for (int i = from; i < n; i++) {
    // x, y: chains 24 and 12 ahead, prefetched
    const Chain &c = G.ch[i], &x = G.ch[std::min(i + 24, n - 1)], &y = G.ch[std::min(i + 12, n - 1)];
    Side& s = side[i];
    line_ahead(&x.full->L);
    line_ahead(&x.full->aa);
    line_ahead(y.full->aa);
    s = {0, 0, c.full->aa, (uint16_t)std::min(c.idlen, MAXID), (uint16_t)c.full->L, c.orig != nullptr};
    memcpy(&s.id, c.id, std::min(c.idlen, 8));
    memcpy(&s.head, s.aa, 8);
  }
}

// For files of nearly one sequence: proposes the alignment extended by the letters (join_twins, on_itself). al and the
// result are in file numbering. The caller still has to test the result on the coordinates (sift.h).
Aln out_twins(int a, int b, Aln al) {
  const Side &A = side[a], &B = side[b];
  // one: the same letters, of more than one kind
  const bool one = A.L == B.L && A.head == B.head && !memcmp(A.aa, B.aa, A.L) && memcmp(A.aa, A.aa + 1, A.L - 1);
  if (one || A.cut || B.cut) al = join_twins(A, B, al);
  return one ? on_itself(G.ch[a], G.ch[b], al) : al;
}

// Prints s, limited to +-1e6, with four decimals and returns the end. two: a value from 0 to under 10 gets a leading
// zero, so that two digits stand before the point.
static char* decimals(char* q, double s, bool two) {
  if (!(s > -1e6)) s = -1e6;
  if (s > 1e6) s = 1e6;
  *q = '-';
  q += s < 0;
  const uint64_t w = (uint64_t)(std::fabs(s) * 1e4 + 0.5);  // |s| in units of 1e-4, rounded
  *q = '0';
  q += two && s >= 0 && w < 100000;
  q = put(q, w / 10000, '.');
  unsigned fr = w % 10000;
  for (int k = 3; k >= 0; k--) {
    q[k] = '0' + fr % 10;
    fr /= 10;
  }
  return q + 4;
}

// Writes one line for chains a and b of G.ch; al is in file numbering. own: the own score; stub: marks a short line;
// pair >= 0: three digits that replace the third and fourth decimal of the score and add a fifth. Nothing is written if
// al is empty, no block is long enough, or the ids are too long.
void out_line(int a, int b, Aln al, float score, float own, bool stub, int pair) {
  const Side &A = side[a], &B = side[b];
  if (!al.nb) return;
  if (A.idlen + B.idlen > MAXID)
    return left_note("names", G.ch[a].id), left_note("names", G.ch[b].id),
           limit_note("names", "% lines were not written: their ids are too long");
  if (al.nb > MAXBLK) limit_note("blocks", "% lines were cut to the most blocks that a line may hold");
  char* was = p;
  name(a);
  name(b);
  char* q = put_blocks(p, al.blk, std::min(al.nb, MAXBLK), G.maxL < NUMS);
  if (q == p) {
    p = was;
    return;
  }
  q[-1] = '\t';
  q = decimals(q, score, pair >= 0);
  if (pair >= 0) q[-2] = '0' + pair / 100, q[-1] = '0' + pair / 10 % 10, *q++ = '0' + pair % 10;
  // The tab always stays; the own score overwrites "stub:" unless the line is a short one.
  memcpy(q, "\tstub:", 6);
  q = decimals(q + (stub ? 6 : 1), own, pair >= 0);
  *q = '\n';
  p = was;
  out_took(q + 1);
}

// Writes the rest and closes the file.
void out_close() {
  if (G.fuse) {
    const std::string all = fuse_lines(buf, p);
    send(all.data(), all.data() + all.size());
  } else out_whole();
  if (close(fd)) run_fail("write", "cannot write $", G.out);
  sieve_file();
}

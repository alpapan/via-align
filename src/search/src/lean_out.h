// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_out.h: part of lean.cpp: the last stage of a list, which chooses the rows that are written and turns them into
// text.
// Rows (Ln) are gathered 64 at a time into a Sheaf (a structure of arrays), and ids, blocks and scores are formatted
// with vector code.
// Positions are 0-based in the rows and 1-based in the text; blocks shorter than cpl::MINB pairs are not written.
// The fast path handles ids of up to 31 letters, chains of up to 9999 residues and scores from -9.99 to 99.9; every
// other row is passed to out_line().

#pragma once
#include "lean_worth.h"
#include "lean_link.h"

namespace {
// What the writer needs of a chain. q: as Dense::Of::q. l: chain length | (letters of the id, at most 31, plus the tab)
// << 16 | wide << 28 (longer than NARROW) | 1 << 31 (id or chain too long: the line is left to out_line()).
struct Name {
  uint64_t id;  // up to 7 letters of the id, then a tab
  uint32_t q, l;
};

// SHEAF: rows handled at a time. TURN: blocks in one vector. TURNS: most vectors of blocks in a line. NARROW, WIDEST:
// largest numbers of three and of four digits.
enum { SHEAF = 64, TURN = 10, TURNS = 4, NARROW = 999, WIDEST = 9999 };

enum { FIFTH = 8, MARK = 5 };  // bytes: fifth field with its tab; the text "stub:"

// SHEAF rows as a structure of arrays. o: low and high halves of the pointer to the blocks; a, b: chain numbers; no:
// number of blocks (0: the row is not written) | wide << 28 (four-digit numbers) | 1 << 30 (left to out_line()); pair:
// the last three digits of the printed score; own: own score, float bits as in OWN; s: the score.
struct alignas(64) Sheaf {
  uint32_t o[2][SHEAF], a[SHEAF], b[SHEAF], no[SHEAF], pair[SHEAF], own[SHEAF];
  float s[SHEAF];

  const Blk* at(int k) const { return (const Blk*)(o[0][k] | (uint64_t)o[1][k] << 32); }  // blocks of row k

  int n(int k) const { return no[k] & 0xffff; }  // number of blocks of row k
};

// Under SS_V3 the blocks are written number by number from the table T_num of out.cpp; otherwise by the 512-bit forms
// below.
#if SS_V3
// Writes x in decimal and then the character `then`; returns the new end. T_num[x] holds the digits in its low bytes
// and their count in the top byte; eight bytes are always stored at p.
inline char* number(char* p, uint32_t x, char then) {
  const uint64_t w = T_num[x];
  memcpy(p, &w, 8);
  p += w >> 56;
  *p = then;
  return p + 1;
}

// Appends n blocks at `to` as "a-b:n," with 1-based positions; the text of a block shorter than cpl::MINB is
// overwritten by the next one.
inline void all_blocks(char*& to, const Blk* b, int n) {
  char* p = to;
  for (const Blk* e = b + n; b < e; b++) {
    char* q = number(number(number(p, b->a + 1, '-'), b->b + 1, ':'), b->n, ',');
    p = b->n >= cpl::MINB ? q : p;
  }
  to = p;
}
#else
// Appends up to ten blocks as "a-b:n," (1-based) where no number exceeds three digits. Each number becomes a dword of
// three digits and a separator; leading zeros and skipped blocks stay zero bytes, which a byte compress removes. Whole
// vectors are stored at p. Division by reciprocals: Granlund & Montgomery, PLDI 1994, section 4.
inline void ten_blocks(char*& p, const Blk* b, int n) {
  // Per output word j: at = source word i, in the order that the 128-bit unpack below puts right again; len = the word
  // with the length of i's block; one = 1 for positions (made 1-based); sign = '0' and the separator after the number.
  struct Tab {
    alignas(64) uint16_t at[32], len[32], one[32], sign[32];

    constexpr Tab() : at(), len(), one(), sign() {
      for (int j = 0; j < 32; j++) {
        const int i = j / 8 * 4 + j % 4 + j % 8 / 4 * 16;
        at[j] = i;
        len[j] = i < 30 ? i / 3 * 3 + 2 : i;
        one[j] = i % 3 < 2;
        sign[j] = '0' | "-:,"[i % 3] << 8;
      }
    }
  };

  static constexpr Tab T;
  auto w = [](int x) { return _mm512_set1_epi16(x); };
  const VI raw = _mm512_maskz_loadu_epi16(_bzhi_u32(~0u, 3 * n), b), len = _mm512_permutexvar_epi16(vi(T.len), raw),
           by = w((1 << 16) / 10 + 1);
  const __mmask32 on = _mm512_cmpge_epu16_mask(len, w(cpl::MINB));  // words of blocks long enough to be written
  const VI v = _mm512_maskz_add_epi16(on, _mm512_permutexvar_epi16(vi(T.at), raw), vi(T.one)),
           t = _mm512_mulhi_epu16(v, by);
  // t = v / 10. x: hundreds in the low byte, tens in the high byte; '0' is added only where the digit is not a leading
  // zero.
  VI x = _mm512_sub_epi16(_mm512_slli_epi16(t, 8), _mm512_mullo_epi16(_mm512_mulhi_epu16(t, by), w(2560 - 1)));
  x = _mm512_mask_add_epi16(x, _mm512_cmpge_epu16_mask(v, w(10)), x, w('0' << 8));
  x = _mm512_mask_add_epi16(x, _mm512_cmpge_epu16_mask(v, w(100)), x, w('0'));
  // units digit and separator
  const VI y = _mm512_maskz_add_epi16(on, _mm512_sub_epi16(v, _mm512_mullo_epi16(t, w(10))), vi(T.sign));
  for (VI d : {_mm512_unpacklo_epi16(x, y), _mm512_unpackhi_epi16(x, y)}) {
    const __mmask64 m = _mm512_test_epi8_mask(d, d);
    put(p, _mm512_maskz_compress_epi8(m, d));
    p += __builtin_popcountll(m);
  }
}

// The same for up to eight blocks of numbers of up to four digits: five bytes a number (four digits and a separator),
// twelve numbers a vector. Division by reciprocals: Granlund & Montgomery, PLDI 1994, section 4.
inline void eight_blocks(char*& p, const Blk* b, int n) {
  // len, one, sign: as in ten_blocks, in source order. at: byte indices that collect for each number two bytes of x,
  // two of y (index + 64) and, at every fifth byte, the separator.
  struct Tab {
    alignas(64) uint16_t len[32], one[32], sign[32];
    uint8_t at[2][64];

    constexpr Tab() : len(), one(), sign(), at() {
      for (int j = 0; j < 32; j++) len[j] = j < 24 ? j / 3 * 3 + 2 : j, one[j] = j % 3 < 2, sign[j] = "-:,"[j % 3];
      for (int j = 0; j < 120; j++) at[j / 60][j % 60] = j / 5 * 2 + (j % 5 & 1) + (j % 5 & 2) * 32;
    }
  };

  static constexpr Tab T;
  auto w = [](int x) { return _mm512_set1_epi16(x); };
  const uint64_t SIGN = 0x0842108421084210;  // every fifth byte: the separators
  // A number under 100 in each word becomes its tens (low byte) and units (high byte).
  auto two = [&](VI x) {
    return _mm512_sub_epi16(_mm512_slli_epi16(x, 8),
                            _mm512_mullo_epi16(_mm512_mulhi_epu16(x, w((1 << 16) / 10 + 1)), w(2560 - 1)));
  };
  const VI raw = _mm512_maskz_loadu_epi16(_bzhi_u32(~0u, 3 * n), b), len = _mm512_permutexvar_epi16(vi(T.len), raw);
  const __mmask32 on = _mm512_cmpge_epu16_mask(len, w(cpl::MINB));
  const VI v = _mm512_maskz_add_epi16(on, raw, vi(T.one)),
           hi = _mm512_srli_epi16(_mm512_mulhi_epu16(v, w((1 << 19) / 100 + 1)), 3),  // v / 100
           sign = _mm512_maskz_mov_epi16(on, vi(T.sign));
  // Adds `add` where v >= least, so that leading zeros stay zero bytes.
  auto from = [&](VI x, int least, int add) {
    return _mm512_mask_add_epi16(x, _mm512_cmpge_epu16_mask(v, w(least)), x, w(add));
  };
  // x: thousands and hundreds; y: tens and units.
  const VI x = from(from(two(hi), 1000, '0'), 100, '0' << 8),
           y = from(from(two(_mm512_sub_epi16(v, _mm512_mullo_epi16(hi, w(100)))), 10, '0'), 1, '0' << 8);
  for (auto& at : T.at) {
    const VI d = _mm512_mask_permutexvar_epi8(_mm512_maskz_permutex2var_epi8(SIGN - (SIGN >> 4), x, vi(at), y), SIGN,
                                              vi(at), sign);
    const __mmask64 m = _mm512_test_epi8_mask(d, d);
    put(p, _mm512_maskz_compress_epi8(m, d));
    p += __builtin_popcountll(m);
  }
}
#endif
// Sixteen scores over -10 and under 100 as eight bytes each in o: two digits (or a minus sign and one digit), a point,
// four decimals and a newline.
inline void scores(VF s, uint64_t* o) {
  // w = |s| in units of 1e-4, a = w / 100, h = a / 100 (the whole part).
  const VI w = _mm512_cvtps_epi32(_mm512_abs_ps(s) * vf(1e4f)),
           a = _mm512_cvttps_epi32(_mm512_fmadd_ps(vf(w), vf(1e-2f), vf(5e-3f))),
           h = _mm512_cvttps_epi32(_mm512_fmadd_ps(vf(a), vf(1e-2f), vf(5e-3f)));
  auto two = [](VI x) {
    return _mm512_sub_epi16(
        _mm512_slli_epi16(x, 8),
        _mm512_mullo_epi16(_mm512_mulhi_epu16(x, _mm512_set1_epi16((1 << 16) / 10 + 1)), _mm512_set1_epi16(2560 - 1)));
  };
  auto less = [](VI x, VI y) { return sub(x, _mm512_mullo_epi32(y, vi(100))); };
  // x: whole part, decimals 1-2; y: decimals 3-4
  const VI x = two(_mm512_or_si512(h, _mm512_slli_epi32(less(a, h), 16))), y = two(less(w, a));
  const VI lo = add(_mm512_or_si512(vlow(x), _mm512_slli_epi32(vhigh(x), 24)),
                    _mm512_mask_mov_epi32(vi('0' | '0' << 8 | '.' << 16 | '0' << 24), _mm512_movepi32_mask(as_i(s)),
                                          vi('-' | '0' << 8 | '.' << 16 | '0' << 24))),
           hi = add(_mm512_or_si512(_mm512_srli_epi32(x, 24), _mm512_slli_epi32(y, 8)),
                    vi('0' | '0' << 8 | '0' << 16 | '\n' << 24)),
           // interleaves the lanes of lo and hi
           zip = _mm512_or_si512(_mm512_srli_epi32(LANE, 1), _mm512_slli_epi32(_mm512_and_si512(LANE, vi(1)), 4));
  put(o, _mm512_permutex2var_epi32(lo, zip, hi));
  put(o + 8, _mm512_permutex2var_epi32(lo, add(zip, vi(8)), hi));
}

// A number under 1000 in each 32-bit lane becomes four bytes: three digits, leading zeros included, and a tab.
inline VI three(VI x) {
  const VI t = _mm512_mulhi_epu16(x, vi((1 << 16) / 10 + 1)), h = _mm512_mulhi_epu16(t, vi((1 << 16) / 10 + 1));
  return add(add(_mm512_slli_epi32(x, 16), _mm512_mullo_epi32(t, vi(256 - (10 << 16)))),
             add(_mm512_mullo_epi32(h, vi(1 - (10 << 8))), vi('0' | '0' << 8 | '0' << 16 | '\t' << 24)));
}

inline int digits(int x) { return 1 + (x > 9) + (x > 99) + (x > 999); }  // decimal digits of x, 0 <= x <= 9999

// Bytes of text that n blocks take: for each number of a block of at least cpl::MINB pairs a separator and one to four
// digits. Ten blocks are counted per vector.
inline int text_of(const Blk* b, int n) {
  struct Tab {
    alignas(64) uint16_t len[32], one[32];

    constexpr Tab() : len(), one() {
      for (int j = 0; j < 30; j++) len[j] = j / 3 * 3 + 2, one[j] = j % 3 < 2;
    }
  };

  static constexpr Tab T;
  int m = 0;
  for (; n > 0; b += TURN, n -= TURN) {
    const __mmask32 in = _bzhi_u32(~0u, 3 * std::min<int>(n, TURN));
    const VI raw = _mm512_maskz_loadu_epi16(in, b), v = _mm512_add_epi16(raw, vi(T.one));
    const __mmask32 on =
        _mm512_mask_cmpge_epu16_mask(in, _mm512_permutexvar_epi16(vi(T.len), raw), _mm512_set1_epi16(cpl::MINB));
    auto from = [&](int x) {
      return __builtin_popcount(_cvtmask32_u32(_mm512_mask_cmpge_epu16_mask(on, v, _mm512_set1_epi16(x))));
    };
    m += 2 * from(0) + from(10) + from(100) + from(1000);
  }
  return m;
}

// Bytes of the whole line of a row: 11 for the score and the tabs, the fifth field, both ids and the blocks.
inline int text_of(const Ln& z) {
  return 11 + FIFTH + G.ch[C[z.a].u0].idlen + G.ch[C[z.b].u0].idlen + text_of(z.o, z.no);
}

// Per row, what the scores that precede the printed one say of it; used only where the output file may become full.
std::vector<float> SAID;

// The writer of a list: the table of chain names, the choice of the rows that are written, and their text.
struct Last {
  Name* nm;  // one record per chain (NC)
  __m256i* big = nullptr;  // ids with tab, 32 bytes each; only if an id has over 7 letters
  std::vector<uint16_t> gone;  // a bit a row, 16 rows a word: set = not written; may be empty
  int64_t lines = 0;

  // Builds the name records of all NC chains. `big` is allocated at the first id of more than 7 letters; the entries
  // before it are filled from the short form.
  Last() : nm(tl_new<Name>(NC, 16)) {
    for (int i = 0; i < NC; i++) {
      // Prefetch the chain record 16 chains ahead and the id 8 chains ahead.
      const Chain& far = G.ch[C[std::min(i + 16, NC - 1)].u0];
      line_ahead(&far);
      line_ahead(&far.orig);
      line_ahead(G.ch[C[std::min(i + 8, NC - 1)].u0].id);
      const Chain& c = G.ch[C[i].u0];
      const int n = std::min(c.idlen, 7), m = std::min(c.idlen, 31);  // letters kept in Name::id, and in big
      Name& x = nm[i];
      x = {(uint64_t)'\t' << 8 * n, D.of[i].q,
           C[i].L | m + 1 << 16 | (C[i].L > NARROW) << 28 | (uint32_t)(c.idlen > m || C[i].L > WIDEST) << 31};
      memcpy(&x.id, c.id, n);
      if (m > n && !big) {
        big = tl_new<__m256i>(NC, 32);
        for (int k = 0; k < i; k++) big[k] = _mm256_set1_epi64x(nm[k].id);
      }
      if (big) big[i] = _mm256_mask_loadu_epi8(_mm256_set1_epi8('\t'), _bzhi_u32(~0u, m), c.id);
    }
  }

  // Copies the id of chain c with its tab to p and returns the end. Needs `big`; always stores 32 bytes.
  char* name(char* p, int c) const {
    _mm256_storeu_si256((__m256i*)p, big[c]);
    return p + (nm[c].l >> 16 & 63);
  }

  // Fills z from the rows [from, min(to, from + SHEAF)), sixteen at a time; places beyond `to` get no = 0. A row is
  // written if it has blocks, passes across() and is not marked in `gone`.
  void take(Sheaf& z, int64_t from, int64_t to) const {
    for (int g = 0; g < SHEAF; g += 16) {
      const int64_t i = from + g;
      const Ln* l = LN + i;
      const int n = std::min<int64_t>(to - i, 16);
      VI h[16], A[4], B[4];
      if (n <= 0) {
        put(z.no + g, vi(0));
        continue;
      }
      heads(l, n, h);
      four(nm, h[HEAD_AT(a)], A);
      four(nm, h[HEAD_AT(b)], B);
      const VF s = as_f(h[HEAD_AT(s)]);
      const VI any = _mm512_or_si512(A[3], B[3]), no = vhigh(h[HEAD_AT(no)]);
      __mmask16 on = _mm512_mask_test_epi32_mask(first(n), no, no) & across(h[HEAD_AT(a)], h[HEAD_AT(b)]);
      if (gone.size()) on &= ~gone[i / 16];
      const VI own = vi(&OWN[i]);
      put(z.own + g, own);
      // odd: rows that scores() or the name table cannot render (a chain flagged in Name::l, a score or own score under
      // -9.99 or over 99.9); they are left to out_line().
      const __mmask16 odd = _mm512_movepi32_mask(any) | ~from_on(from_on(on, s, -9.99f), as_f(own), -9.99f) |
                            from_on(on, greater(s, as_f(own)), 99.9f);
      const VI x = _mm512_ternarylogic_epi32(no, any, vi(1 << 28), 0xf8);  // blocks | wide bit of either chain
      put(z.no + g, _mm512_maskz_mov_epi32(on, _mm512_mask_or_epi32(x, odd, x, vi(1 << 30))));
      put(z.o[0] + g, h[HEAD_AT(o)]);
      put(z.o[1] + g, vlow(h[HEAD_AT(o) + 1]));
      put(z.a + g, h[HEAD_AT(a)]);
      put(z.b + g, h[HEAD_AT(b)]);
      put(z.s + g, s);
      // The last three digits of the score; under a negative score they count down from PAIRS - 1.
      const VI y = vlow(h[HEAD_AT(pair)]);
      put(z.pair + g, _mm512_mask_sub_epi32(y, _mm512_movepi32_mask(as_i(s)), vi(PAIRS - 1), y));
      if (big)
        for (int k = g; k < g + n; k++) line_ahead(big + z.a[k]), line_ahead(big + z.b[k]);
    }
  }

  // Calls fn(first row, its sheaf, ahead) for every SHEAF rows of [from, to). Each call of ahead() prefetches the
  // blocks of one row of the next sheaf and one row record two sheaves on; calls that fn leaves out are made after it.
  // The two sheaves are static, so only one thread may run this at a time.
  template <class Fn> void sheaves(int64_t from, int64_t to, Fn fn) const {
    static Sheaf z[2];
    take(z[0], from, to);
    for (int c = 0; from < to; from += SHEAF, c ^= 1) {
      const Sheaf& next = z[!c];
      const Ln* far = LN + from + 2 * SHEAF;
      int j = 0;
      take(z[!c], from + SHEAF, to);
      auto ahead = [&] {
        const Blk* x = next.at(j);
        line_ahead(x);
        line_ahead(x + TURN);
        line_ahead(x + 2 * TURN);
        line_ahead(x + next.n(j));
        line_ahead(far + j);
        j++;
      };
      fn(from, z[c], ahead);
      while (j < SHEAF) ahead();
    }
  }

  // For sixteen rows, the probability that the line covers half of the shared domain, given that its chains are
  // related: a logistic model on features of r.
  static VF covering(const rw::Face& r) {
    // The model: number of features, the features, their weights, and further constants of rw::Odds.
    static const rw::Odds m = {
        5, {rw::COV, rw::COVL, rw::HAS, rw::FIT, rw::ONE}, {17.5, 1.5, -1.8, 4, -10.7}, {.4}, {.6, 1, 1, 1, 1}};
    return vsigm(m.of(r.x));
  }

  // Marks in `gone` the rows that are not written where there is more text than `room` bytes (0: no limit on bytes).
  // The least likely lines go, sooner where both chains have many better lines. cut(rows, fn) reduces the given rows to
  // a core (short line) where their bytes serve other lines better; fn(row) then records the new length. The best `few`
  // pairs that wait for a short line compete for bytes on the same scale. The value passed as n is not read.
  template <class Fn> void most(int64_t n, double room, double few, Fn cut) {
    if (!room) return;
    std::vector<uint16_t> len(NL);  // bytes of text of each row, 0: not written
    double all = 0;
    // Text length of every row: the two names, the blocks and the score fields (9 + FIFTH bytes).
    sheaves(0, NL, [&](int64_t from, const Sheaf& z, auto ahead) {
      int sum = 0;
      for (int k = 0; k < SHEAF; k++)
        if (ahead(); z.no[k])
          sum += len[from + k] = z.no[k] >> 30 ? text_of(LN[from + k])
                                               : 9 + FIFTH + (nm[z.a[k]].l >> 16 & 63) + (nm[z.b[k]].l >> 16 & 63) +
                                                     text_of(z.at(k), z.n(k));
      all += sum;
    });
    const double small = short_text();  // bytes of a short line
    // All text fits.
    if (all + few * small <= room) return;

    enum { FINE = 64, N = 128 * FINE };  // bins a unit of score; bins in all (128 units)

    // A line to be ranked: its two chains, its score and its row number.
    struct Rec {
      int32_t a, b;
      float s;
      int32_t i;
    };

    Lazy<uint32_t> col[4];  // columns: chain a, chain b, score or key, row
    std::vector<uint32_t> at(N + 1);  // counts or offsets by bin
    int64_t on = 0;  // entries at the front of the columns
    // Bin of x, counted downwards from `top` in steps of 1/FINE and clamped to 0 .. N - 1: bin 0 holds the best.
    auto bin = [](VF x, float top) {
      return _mm512_cvttps_epi32(lesser(vf(N - 1), greater(vf(0), vf(FINE) * (vf(top) - x))));
    };
    // sure: lines from this score on stay whatever the crowd of their chains; below it the crowd term grows by `fade` a
    // unit of score, up to its full weight; rest: the least share of that term, which orders equal scores.
    const float sure = sure_score(), fade = P("out.fade", .5), rest = .01f;
    // mid: midpoint of the logistic term of the key; crowd: weight of the log of the product of ranks.
    const float mid = P("out.mid", 2), crowd = P("out.crowd", .25);
    // Keys in a full file: weight of the printed score, weight of the log of the bytes.
    const float link = P("out.link", .3), bytes = P("out.text", .85);
    // more: what a line that covers the shared domain is worth beyond one that only names the pair; called: so many
    // times that from the cutoff on; zero, power: offset of the key of a short line and the exponent on its own key.
    const float more = P("out.core", 1.25), called = P("out.called", 2), zero = P("out.short", -3.3),
                power = P("out.power", .6);
    const float covers = more / 255;  // worth of one step of met[]
    std::vector<uint8_t> met(NL);  // chance to cover, 1..255; 0: not written, or a core
    const float under = 4;  // puts the keys of weak lines below the others
    // Where lines over the cutoff would fill the list, each draws a deterministic pseudo-random place among the near
    // relatives of whichever of its chains has fewer. has[c]: near relatives of chain c, each counted by the square of
    // its score. from_[0]: place from which lines come last; from_[1]: place from which they are cut to a core.
    std::vector<float> has;
    float from_[2] = {HUGE_VALF, HUGE_VALF};
    const float cutoff = sure_score();
    // The place of pair (a, b): a 24-bit hash of the pair as a fraction, times the lesser count of near relatives.
    auto place = [&](VI a, VI b) {
      return vf(1.f / (1 << 24)) * lesser(pick(has.data(), a), pick(has.data(), b)) *
             vf(_mm512_srli_epi32(_mm512_mullo_epi32(add(a, _mm512_mullo_epi32(b, vi((uint32_t)agg::Tree::MUL))),
                                                     vi(agg::Tree::MUL >> 32)),
                                  8));
    };
    // Penalty on the key by the place: 0 before from_[k], then 32 + 8 ln(place / from_[k]); 0 if no draw is in force.
    auto lot = [&](VI a, VI b, int k = 0) {
      if (has.empty()) return vf(0);
      const VF x = place(a, b) * vf(1 / from_[k]);
      return _mm512_maskz_mov_ps(from_on(0xffff, x, 1), vf(32) + vf(8) * vln(greater(x, vf(1))));
    };
    // Decides whether the draw is needed and sets from_[]. out.rest: share of the list kept for weaker lines;
    // out.whole: places up to which lines stay whole; out.near: score from which a relative counts in full.
    auto draw = [&] {
      const double share = 1 - P("out.rest", .15), bytes = share * room, core = SHORT_LINE;
      const int least = std::min<int>(P("out.whole", 50), NC);
      const float near = 1 / P("out.near", 18);
      std::vector<double> so(NC + 2), to(NC + 2);  // lines and bytes by place, then running sums
      int k = least;
      // f(first row, bits of the rows, a, b) for 16 rows at a time; a bit is set for a row that holds a line, passes
      // across() and scores at least the cutoff.
      auto each = [&](auto f) {
        for (int64_t i = 0; i < NL; i += 16) {
          VI h[16];
          const int c = std::min<int64_t>(NL - i, 16);
          heads(LN + i, c, h);
          const VI a = h[HEAD_AT(a)], b = h[HEAD_AT(b)];
          f(i,
            mask_bits(from_on(_mm512_mask_test_epi32_mask(first(c), h[HEAD_AT(no)], vi(~0u << 16)) & across(a, b),
                              as_f(h[HEAD_AT(s)]), cutoff)),
            a, b);
        }
      };
      has.resize(NC);
      // First pass: the near relatives of each chain, and the bytes of these lines.
      each([&](int64_t i, uint32_t m, VI, VI) {
        for (; m; m &= m - 1) {
          const int64_t j = i + __builtin_ctz(m);
          const float x = std::min(LN[j].s * near, 1.f), w = x * x;
          has[LN[j].a] += w;
          has[LN[j].b] += w;
          to[0] += len[j];
        }
      });
      // They fit into their share: no draw.
      if (std::exchange(to[0], 0) <= bytes) return has.clear();
      // Second pass: lines and bytes by whole-numbered place.
      each([&](int64_t i, uint32_t m, VI a, VI b) {
        alignas(64) int32_t x[16];
        put(x, lesser(_mm512_cvttps_epi32(place(a, b)), vi(NC)));
        for (; m; m &= m - 1) {
          const int j = __builtin_ctz(m);
          so[x[j] + 1]++;
          to[x[j] + 1] += len[i + j];
        }
      });
      for (int c = 0; c <= NC; c++) so[c + 1] += so[c], to[c + 1] += to[c];
      // The last place up to which the lines fit, those past `least` counted as cores; then the place up to which lines
      // can stay whole if the others up to `last` are cores.
      while (k <= NC && to[least] + core * (so[k + 1] - so[least]) <= bytes) k++;
      const int last = from_[0] = k;
      for (k = least; k < last && to[k + 1] + core * (so[last] - so[k + 1]) <= bytes;) k++;
      from_[1] = k;
      limit_note(
          "bytes",
          "crowds of relatives would fill the list: between chains with more than % near ones a lot says which lines are cut down to a core, with more than % which come last",
          k, last);
    };
    draw();
    // Key of a line under `sure` in a full file: what the earlier scores said (SAID), the printed score held to -3 ..
    // 3, less the weighted log of `cost`, the bytes for each unit of worth.
    auto key = [&](__mmask16 z, int64_t i, VF s, VF cost) {
      return _mm512_maskz_loadu_ps(z, &SAID[i]) + vf(link) * lesser(greater(s, vf(-3)), vf(3)) - vf(bytes) * vln(cost) -
             vf(under);
    };
    // The bytes of 16 rows as floats.
    auto text = [&](__mmask16 z, int64_t i) { return vf(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(z, &len[i]))); };
    // What covering adds to the worth of each of 16 rows.
    auto worth = [&](__mmask16 z, int64_t i) {
      return vf(covers) * vf(_mm512_cvtepu8_epi32(_mm_maskz_loadu_epi8(z, &met[i])));
    };
    SAID.resize(NL);
    // Each line has three states: none, a core, whole; the last two steps are one where the whole line is worth more a
    // byte. Bytes are summed by the bin of each step, and lines whose second step does not fit are cut to a core.
    {
      struct Step {
        uint16_t one, two;  // bins of the first step and of the rest of the line
      };

      std::vector<Step> step(NL + 16);
      std::vector<uint8_t> core(NL + 16);  // estimated bytes of the core
      std::vector<float> id(NC);  // length of the id of each chain
      std::vector<double> takes(N);  // bytes asked for, by bin
      std::vector<int32_t> rows;  // rows to cut to a core
      int k = 0;  // bin at which the bytes end
      int64_t done = 0, high = 0;  // rows cut; those of them from `sure` on
      // Adds the bytes of both steps of rows i .. to - 1 to takes[].
      auto sum = [&](int64_t i, int64_t to) {
        for (; i < to; i++)
          if (len[i]) takes[step[i].one] += core[i], takes[step[i].two] += len[i] - core[i];
      };
      // Estimated digits of two positions: twice the number of digits of the mean of the two 16-bit halves of x.
      auto wide = [](VI x) {
        VF d = vf(2);
        for (int m : {18, 198, 1998})
          d = _mm512_mask_add_ps(d, _mm512_cmpgt_epi32_mask(add(vlow(x), vhigh(x)), vi(m)), d, vf(2));
        return d;
      };
      for (int c = 0; c < NC; c++) id[c] = G.ch[C[c].u0].idlen;
      for (int64_t i = 0; i < NL; i += 16) {
        alignas(64) int32_t row[16];
        put(row, lesser(add(vi(i), LANE), vi(NL - 1)));
        const int c = std::min<int64_t>(NL - i, 16);
        const rw::Face r(row);
        const VI* h = r.h;
        const VF s = r.x[rw::S], all = text(first(c), i);
        // on: rows with text; weak: those under `sure`
        const __mmask16 on = from_on(first(c), all, 1), weak = on & ~from_on(on, s, sure);
        _mm512_mask_cvtepi32_storeu_epi8(&met[i], on, add(vi(1), _mm512_cvttps_epi32(vf(254) * covering(r))));
        // q: worth of covering; two: estimated bytes of the core, 255 at most; whole: bytes of the whole line for each
        // unit of worth.
        const VF q = worth(on, i) * _mm512_mask_mov_ps(vf(called), weak, vf(1)),
                 two =
                     lesser(vf(255), vf(19 + FIFTH + MARK) + pick(id.data(), h[HEAD_AT(a)]) +
                                         pick(id.data(), h[HEAD_AT(b)]) + wide(h[HEAD_AT(a0)]) + wide(h[HEAD_AT(b0)])),
                 whole = all / (vf(1) + q);
        const VF off = lot(h[HEAD_AT(a)], h[HEAD_AT(b)]), cored = lot(h[HEAD_AT(a)], h[HEAD_AT(b)], 1);
        // apart: the two steps differ, as the bytes beyond the core cost more for their worth than the core does, or
        // the draw asks for a core.
        const __mmask16 apart =
            _mm512_mask_cmp_ps_mask(on, all - two, _mm512_maskz_mov_ps(~from_on(on, cored, 1), q * two), _CMP_GT_OQ);
        // Lines from `sure` on take their first step at key 0, less the penalty of the draw.
        const VI one = bin(_mm512_maskz_mov_ps(weak, key(on, i, s, _mm512_mask_mov_ps(whole, apart, two))) - off, 0);
        put(&step[i],
            _mm512_or_si512(
                one,
                _mm512_slli_epi32(
                    greater(one, _mm512_maskz_mov_epi32(
                                     weak | apart,
                                     bin(key(on, i, s, _mm512_mask_div_ps(whole, apart, all - two, q)) - cored, 0))),
                    16)));
        _mm_storeu_si128((__m128i*)&core[i], _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(two)));
        if (i) sum(i - 16, i);
      }
      sum((NL - 1) / 16 * 16, NL);

      enum { BY = 16 };  // one waiting short line in BY is read

      std::vector<double> aside(N), wait(SHORT.NB + 1);  // bytes short lines ask for by bin; their counts by key
      for (int64_t i = 0; i < SHORT.n; i += BY) wait[int(SHORT.FINE * SHORT[i].key())] += BY;
      // The best `few` of them ask for `small` bytes each, at the bin of their key on the scale of the lines.
      for (int e = SHORT.NB; e-- && few > 0; few -= wait[e])
        aside[std::clamp<int>(FINE * (under - zero - bytes * dm::log(dm::pow((e + .5) / SHORT.FINE, power) / small)), 0,
                              N - 1)] += small * std::min(wait[e], few);
      // k = the bin at which the bytes run out; what short lines take before it is taken from `room`.
      for (double free = room; k < N && (free -= takes[k] + aside[k]) > 0; k++) room -= aside[k];
      k += !k;
      for (int64_t i = 0; i < NL; i++)
        if (len[i] && step[i].one < k && step[i].two >= k) rows.push_back(i);
      step = {};
      Lost left("core");
      // A row that has become shorter keeps its new length and no longer counts as covering.
      cut(rows, [&](int32_t i) {
        if (const int m = text_of(LN[i]) + MARK; m < len[i])
          len[i] = m, met[i] = 0, done++, high += LN[i].s >= sure, left(LN[i].a, LN[i].b);
      });
      if (done) limit_note("bytes", "% lines were cut down to a core of two blocks: the file holds no more", done);
      if (high) limit_note("bytes", "% lines over the cutoff are among those cut down to a core", high);
    }
    int64_t top = NL + 16;  // weak keys fill columns 2 and 3 downwards from here
    for (auto& c : col) c.start(top);
    col[2].upto(top), col[3].upto(top);
    // Gathers the lines. Those under `sure` need no ranks: their keys and rows fill columns 2 and 3 from the end; all
    // others go to the front of the four columns.
    for (int64_t i = 0; i < NL; i += 16) {
      VI h[16];
      const int c = std::min<int64_t>(NL - i, 16);
      heads(LN + i, c, h);
      const VF s = as_f(h[HEAD_AT(s)]);
      const __mmask16 all = _mm512_mask_test_epi32_mask(first(c), h[HEAD_AT(no)], vi(~0u << 16)) &
                            across(h[HEAD_AT(a)], h[HEAD_AT(b)]),
                      m = from_on(all, s, sure);
      if (const __mmask16 z = all & ~m) {
        const VF y = key(z, i, s, text(z, i) / (vf(1) + worth(z, i))) - lot(h[HEAD_AT(a)], h[HEAD_AT(b)]);
        const int k = __builtin_popcount(z);
        top -= k;
        _mm512_mask_storeu_ps(col[2].p + top, first(k), _mm512_maskz_compress_ps(z, y));
        _mm512_mask_storeu_epi32(col[3].p + top, first(k), _mm512_maskz_compress_epi32(z, add(vi(i), LANE)));
      }
      if (!m) continue;
      for (auto& x : col) x.upto(on + 16);
      const __mmask16 k = first(__builtin_popcount(m));
      squeeze(col[0].p + on, m, h[HEAD_AT(a)]);
      squeeze(col[1].p + on, m, h[HEAD_AT(b)]);
      _mm512_mask_storeu_epi32(col[2].p + on, k, _mm512_maskz_compress_epi32(m, h[HEAD_AT(s)]));
      _mm512_mask_storeu_epi32(col[3].p + on, k, _mm512_maskz_compress_epi32(m, add(vi(i), LANE)));
      on += __builtin_popcount(m);
    }
    // each(index, bin) for the first `on` floats at x, binned downwards from `top`.
    auto bins = [&](const void* x, float top, auto each) {
      for (int64_t i = 0; i < on; i += 16) {
        alignas(64) uint32_t k[16];
        put(k, bin(as_f(vi((const uint32_t*)x + i)), top));
        for (int j = 0, e = std::min<int64_t>(on - i, 16); j < e; j++) each(i + j, k[j]);
      }
    };
    Lazy<Rec> by(on + 16);  // the lines by falling score
    by.upto(on + 16);
    std::vector<int32_t> rank(NC);  // lines seen so far of each chain
    // Counting sort by score; 110 lies above every score.
    bins(col[2].p, 110, [&](int64_t, uint32_t k) { at[k + 1]++; });
    for (int k = 0; k < N; k++) at[k + 1] += at[k];
    bins(col[2].p, 110, [&](int64_t i, uint32_t k) {
      Rec* r = &by[at[k]++];
      _mm_storeu_si128((__m128i*)r, _mm_setr_epi32(col[0][i], col[1][i], col[2][i], col[3][i]));
      __builtin_prefetch(r + 8, 1);
    });
    // The new keys are laid right before those of the weak lines, so that v and row hold all of them in one run.
    const int64_t from = top - on;
    float* const v = (float*)col[2].p + from;
    uint32_t* const row = col[3].p + from;
    // In order of falling score, the crowd of a line is the product of its ranks among the lines of its two chains. Key
    // = log of a logistic curve of the score, less the weighted log of that product, less the penalty of the draw.
    for (int64_t i = 0; i < on; i += 16) {
      alignas(64) float r[16] = {};
      VI x[4];
      rows4(&by[i], x);
      const int e = std::min<int64_t>(on - i, 16);
      for (int j = 0; j < e; j++) r[j] = (float)++rank[by[i + j].a] * ++rank[by[i + j].b];
      const VF s = as_f(x[2]), rk = vln(greater(vf(r), vf(1)));
      _mm512_mask_storeu_ps(v + i, first(e),
                            -vln(vf(1) + vexp(vf(mid) - s)) -
                                vf(crowd) * lesser(vf(1), greater(vf(rest), (vf(sure) - s) * vf(fade))) * rk -
                                lot(_mm512_maskz_mov_epi32(first(e), x[0]), _mm512_maskz_mov_epi32(first(e), x[1])));
      _mm512_mask_storeu_epi32(row + i, first(e), x[3]);
    }
    by.drop();
    on = NL + 16 - from;
    std::vector<double> takes(N);
    std::fill(at.begin(), at.end(), 0);
    // Lines and bytes by the bin of the key.
    bins(v, 0, [&](int64_t i, uint32_t k) {
      at[k]++;
      takes[k] += len[row[i]];
    });
    uint32_t edge = 0;  // bin in which the last kept line falls
    float* t = (float*)col[0].p;  // the keys of that bin
    int64_t m = 0;  // their number
    // How many lines the bytes hold: whole bins, and of the first bin that does not fit .9 of its proportional share,
    // as the better lines of a bin may be the longer.
    {
      int64_t fit = 0;
      int k = 0;
      for (; k < N && room > takes[k]; room -= takes[k++]) fit += at[k];
      if (k == N) return;
      fit += 1 + .9 * at[k] * room / takes[k];
      limit_note("bytes",
                 "% lines more than the file may hold (% bytes) were not written: those worth least for their bytes",
                 on - (n = fit), out_bytes());
    }
    const char* const why = "bytes";
    work_left(1 - (double)n / on);
    // Finds the bin of the n-th line and the exact threshold within it, then marks all rows with lower keys in `gone`
    // (a bit a row, 16 rows an entry).
    while (n > at[edge]) n -= at[edge++];
    col[0].upto(at[edge] + 16);
    bins(v, 0, [&](int64_t i, uint32_t k) {
      t[m] = v[i];
      m += k == edge;
    });
    std::nth_element(t, t + m - n, t + m);
    gone.resize(NL / 16 + SHEAF);
    for (int64_t i = 0; i < on; i++) gone[row[i] >> 4] |= (v[i] < t[m - n]) << (row[i] & 15);
    told(why);
  }

  // Counts the rows marked in `gone` against both of their chains, under the kind `what`, for the status file.
  void told(const char* what) const {
    Lost left(what);
    for (size_t i = 0; i < gone.size(); i++)
      for (uint32_t k = gone[i]; k; k &= k - 1) {
        const Ln& l = LN[16 * i + __builtin_ctz(k)];
        left(l.a, l.b);
      }
  }

  // Writes the rows of one sheaf (SHEAF rows) as text into the output buffer. Names and blocks are written line by
  // line, by the kernel that suits the number and width of the blocks; the score fields follow, 16 rows at a time.
  // ahead() is called once a line and prefetches what later rows will read.
  template <class Fn> void text(const Sheaf& z, Fn ahead) {
    char* end[SHEAF];  // where the score fields of a row begin
    uint64_t none[3];  // dummy target for rows that are not written
    int32_t of[4][SHEAF + 16];  // rows by kind: <= TURN blocks, more, wide, out_line()
    char* p = out_at();
    int n[4] = {};
    const bool far = big;  // far: names go through name(), not Name::id
    // Sorts the rows into the four kinds by the bits of Sheaf::no; lines of over TURN * TURNS blocks go to out_line().
    for (int g = 0; g < SHEAF; g += 16) {
      const VI x = vi(z.no + g), no = vlow(x);
      const __mmask16 on = _mm512_test_epi32_mask(x, x),
                      odd = _mm512_test_epi32_mask(x, vi(1 << 30)) | _mm512_cmpgt_epi32_mask(no, vi(TURN * TURNS)),
                      wide = _mm512_mask_test_epi32_mask(~odd, x, vi(1 << 28)),
                      more = _mm512_mask_cmpgt_epi32_mask(~odd & ~wide, no, vi(TURN)),
                      m[4] = {(__mmask16)(on & ~odd & ~more & ~wide), more, wide, odd};
      for (int c = 0; c < 4; c++) squeeze(of[c] + n[c], m[c], add(vi(g), LANE)), n[c] += __builtin_popcount(m[c]);
    }
    // Writes the names and blocks of row k and leaves room for the scores; a line of which no block is written is taken
    // back.
    auto line = [&](int k, auto blocks) {
      char* was = p;
      ahead();
      if (__builtin_expect(far, 0)) p = name(name(p, z.a[k]), z.b[k]);
      else
        for (const Name& x : {nm[z.a[k]], nm[z.b[k]]}) memcpy(p, &x.id, 8), p += x.l >> 16 & 15;
      char* from = p;
      blocks(z.at(k), z.n(k));
      if (__builtin_expect(p == from, 0)) {
        p = was;
        return;
      }
      p[-1] = '\t';
      end[k] = p;
      p += 9 + FIFTH + MARK * (z.own[k] & STUB);  // room: score 9 bytes, own score FIFTH, the stub mark
    };
    std::fill(end, end + SHEAF, (char*)none);
#if SS_V3
    for (int c = 0; c < 3; c++)
      for (int i = 0; i < n[c]; i++) line(of[c][i], [&](const Blk* b, int m) { all_blocks(p, b, m); });
#else
    for (int i = 0; i < n[0]; i++) line(of[0][i], [&](const Blk* b, int m) { ten_blocks(p, b, m); });
    for (int i = 0; i < n[1]; i++)
      line(of[1][i], [&](const Blk* b, int m) {
        ten_blocks(p, b, TURN);
        do b += TURN, m -= TURN, ten_blocks(p, b, std::min<int>(m, TURN));
        while (m > TURN);
      });
    for (int i = 0; i < n[2]; i++)
      line(of[2][i], [&](const Blk* b, int m) {
        for (; m > 0; b += 8, m -= 8) eight_blocks(p, b, std::min(m, 8));
      });
#endif
    // The score fields: the score with two decimals, three digits of Sheaf::pair and a tab, then stub: if marked, the
    // own score and the end of the line. Each copy overwrites the tail of the one before.
    for (int g = 0; g < SHEAF; g += 16) {
      alignas(64) uint64_t t[16], w[16];
      alignas(64) uint32_t u[16];
      scores(vf(z.s + g), t);
      put(u, three(vi(z.pair + g)));
      scores(as_f(_mm512_andnot_si512(vi(STUB), vi(z.own + g))), w);
      for (int k = 0; k < 16; k++) {
        char* e = end[g + k];
        memcpy(e, t + k, 8);
        memcpy(e + 5, u + k, 4);
        memcpy(e + 9, "stub:..", 8);
        memcpy(e + 9 + MARK * (z.own[g + k] & STUB), w + k, 8);
      }
    }
    out_took(p);
    // The remaining lines go one by one through out_line().
    for (int i = 0; i < n[3]; i++) {
      const int k = of[3][i];
      Aln a;
      a.blk = (Blk*)z.at(k);
      a.nb = z.n(k);
      ahead();
      const uint32_t x = z.own[k] & ~STUB;
      float own;
      memcpy(&own, &x, 4);
      out_line(C[z.a[k]].u0, C[z.b[k]].u0, a, z.s[k], own, z.own[k] & STUB, z.pair[k]);
    }
    lines += n[0] + n[1] + n[2] + n[3];
  }

  // Writes all rows, sheaf by sheaf.
  void write() {
    sheaves(0, NL, [&](int64_t, const Sheaf& z, auto ahead) { text(z, ahead); });
  }
};
}  // namespace

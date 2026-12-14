// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lookk.h: a second look at the hits of the seed search. The weight of a hit is computed anew from the 16 residue pairs
// around it on its diagonal (ungapped extension of a hit: Altschul, Gish, Miller, Myers and Lipman, J Mol Biol 215:403,
// 1990).
// Each residue has 16 numbers of four bits, centred on 8, packed two to a byte: 15 that are multiplied and a bias (the
// low half of the last byte).
// For extb.h the same numbers are also written as whole bytes in 0..127, centred on 64; the 15 add up to nothing, so
// the centre weighs the bias alone.
// The weights and tables come from the model file <encoder>.look (struct LookHead).

#pragma once
#include "seedk.h"
#include "lnet_k.h"
#include <cmath>

namespace seedk {
// LB: packed bytes per residue; LW: residues in the window of a hit; LN: numbers per residue.
enum { LB = 8, LW = 16, LN = 16 };

// Header of a .look model file; two tiles of net weights (layout of lnet_k.h, see Look::tile) follow it.
struct LookHead {
  char magic[4];  // "LOOZ"
  int32_t D, none0;
  uint32_t sum;  // check sum
  float nat, fine, add, w0, go, ge, skip, least;
  int32_t bias, spare[3];  // bias: weight of the bias; a multiple of 16, at most 112
  // none: filler bytes for the padding, [0] packed form, [1] whole bytes. four: byte 0..127 to four bits, [0] for the
  // numbers, [1] for the bias. let: what a residue letter adds, plane by plane (four numbers per letter and plane).
  uint8_t none[2][64], four[2][128], let[4][128];
};

// The second look: makes the packed numbers of each chain from its encoder planes (chain, or eight and ends), lays out
// the windows of query tokens (block, copy, lay) and weighs hits anew (again).
struct Look {
  const LookHead* h = nullptr;  // the model file; null until open() succeeds
  const uint8_t* rows;  // packed numbers of all residues, LB bytes each
  uint32_t* base;  // per part: start of its first window, in residues from rows
  float a, c;  // weight in steps = a * window sum + c
  int least, from, mid;  // least weight kept; first query laid out (-1 none); see begin
  const uint64_t* who;  // tokens of the current cell and its visitors
  V *win, *seen;  // win: prepared query windows; seen: copied windows of the tokens
  Ahead* next;  // how far the copying of windows has come
  lk::Seg seg[2];  // input planes for lk::run: in threes, then the rest
  alignas(64) char k[128];  // constants of the kernel in lnet_k.h
  alignas(64) int32_t own[FEW];  // per laid-out query: the upper word of its token
  alignas(64) int16_t mine[FEW];  // per laid-out query: correction added to its window sums

  // Bytes of one tile of weights (lnet_k.h).
  long tile() const { return 96 + 8 * h->D; }

  // Takes the n bytes at p as the model file. False if the magic, the bias (must fit a byte) or the size (header and
  // two tiles) is wrong, or if the 256-bit form cannot represent the tables.
  bool open(const uint8_t* p, size_t n) {
    const LookHead* x = (const LookHead*)p;
    if (n < sizeof *x || memcmp(x->magic, "LOOZ", 4) || x->bias < 1 || x->bias > 119 || x->bias % 16 ||
        n < sizeof *x + 2 * (96 + 8 * (size_t)x->D))
      return false;
    h = x;
    lk::constants(k);
    const int g = x->D / 4;
#if SS_V3
    if (!narrow()) return false;
#endif
    seg[0] = {0, LD, 2 * LD, 3 * LD, 0, g / 3};
    seg[1] = {g / 3 * 3 * LD, 0, 0, LD, g % 3, 0};
    return true;
  }

  // SPARE: padding bytes before and behind a chain in packed form; WIDE: the same for whole bytes; ROOM: bytes of the
  // buffer `win`, two vectors per query.
  enum { SPARE = LB * LW / 2, WIDE = LN * LW, ROOM = (128 << SS_V3) * FEW };

  // Sets up a search. r: the packed numbers; parts: where the window of each part's first residue starts, in residues
  // from r; unit: nats per step of the weight; w0: added to the weight, low: the least weight kept, both in nats. The
  // caller gives win its ROOM bytes.
  void begin(const void* r, uint32_t* parts, float unit, float w0, float low) {
    rows = (const uint8_t*)r;
    base = parts;
    a = h->nat / unit;
    c = (h->add + w0) / unit;
    least = lrintf(low / unit);
    // What a window of centre values adds to the sum.
    mid = LW * 8 * (h->bias - 128 * 15);
  }

  // Fills n bytes at o, rounded up to 64, with the filler of the padding (kind 0: packed, 1: whole bytes).
  void spare(uint8_t* o, int n = SPARE, int kind = 0) const {
    for (int k = 0; k < n; k += 64) _mm512_storeu_si512(o + k, ldu(h->none[kind]));
  }
#if SS_V3
  // 256-bit form: the same numbers, made from the planes of 8 residues held in registers (seedk2.h). col: the weights,
  // column by column.
  Cols<LN> col;
  // by: output multipliers of two columns; let: what a letter adds, per number; step, bar: four[0] per group of eight
  // byte values, as the first value and the last byte before the single step up; high: four[0] << 4.
  alignas(32) uint8_t by[LN / 2][32], let[32][LN], step[32], bar[32], high[128];

  // Unpacks the tiles of weights (layout of lnet_k.h) and the tables into the fields above. False if the model has too
  // many planes, a column cannot be set, or four[0] rises more than once, or by more than 1, within eight values.
  bool narrow() {
    const int G = h->D / 4;
    bool ok = G <= ZG;
    for (int c = 0; ok && c < LN; c++) {
      const int8_t* w = (const int8_t*)(h + 1) + c / 8 * tile();
      int8_t x[ZG][4];
      int32_t b;
      memcpy(&b, w + c % 8 * 4, 4);
      for (int g = 0; g < G; g++)
        for (int k = 0; k < 4; k++) {
          const int8_t* v = w + 32 + g / 3 * 96 + k;
          const bool three = g / 3 < G / 3;
          x[g][k] = three ? v[c % 8 * 12 + g % 3 * 4] + (g % 3 ? g % 3 - 2 : 1) * 64 : v[g % 3 * 32 + c % 8 * 4];
          if (three && g % 3 == 0) b += v[c % 8 * 12] * v[c % 8 * 12 + 4] + 64 * 64;
        }
      ok = col.set(c, G, 0, 128, b, [&](int g) { return x[g]; });
      for (int u = 0; u < 2; u++) memcpy(by[c / 2] + 16 * u + c % 2 * 8, w + 32 + 8 * h->D + c % 8 * 8, 8);
      for (int a = 0; a < 32; a++) let[a][c] = h->let[c / 4][4 * a + c % 4];
    }
    // Going down through the byte values leaves in bar[a] the last value of group a that still maps to step[a].
    for (int x = 127; x >= 0; x--) {
      const int a = x / 8;
      high[x] = h->four[0][x] << 4;
      step[a] = step[16 + a] = h->four[0][x & ~7];
      if (x % 8 == 7) bar[a] = 127;
      if (h->four[0][x] != step[a]) bar[a] = x - 1;
      bar[16 + a] = bar[a];
    }
    for (int x = 0; x < 128; x++) ok &= h->four[0][x] == step[x / 8] + (x > bar[x / 8]);
    return ok;
  }

  // Numbers of 8 residues. x: their G planes; aa: a code per residue that selects its row of let; o: 64 packed bytes;
  // wide: 128 whole bytes (always written).
  template <int G> SK_MY void eight(const Y* x, const uint8_t* aa, uint8_t* o, uint8_t* wide) const {
    Y p[4];
    uint64_t l;
    memcpy(&l, aa, 8);
    // Four columns at a time: dot products, scaled, saturated to bytes; yturn then brings them into residue order.
    SK_ALL (q, 4) {
      auto two = [&](int c) __attribute__((always_inline)) {
        return _mm256_mulhrs_epi16(_mm256_packs_epi32(col.template of<G>(c, x), col.template of<G>(c + 1, x)),
                                   yld(by[c / 2]));
      };
      p[q] = _mm256_shuffle_epi8(_mm256_packs_epi16(two(4 * q), two(4 * q + 2)),
                                 _mm256_setr_epi32(0x0c080400, 0x0d090501, 0x0e0a0602, 0x0f0b0703, 0x0c080400,
                                                   0x0d090501, 0x0e0a0602, 0x0f0b0703));
      SS_HOLD(p[q]);
    }
    yturn(p);
    // Add what the letter gives and clamp at zero: the whole bytes 0..127.
    SK_ALL (r, 4)
      p[r] = _mm256_max_epi8(
          _mm256_setzero_si256(),
          _mm256_adds_epi8(p[r], ytwo(let[0] + 2 * (l >> 8 * r & 255), let[0] + 2 * (l >> 8 * r + 32 & 255))));
    SK_ALL (u, 2)
      yst(wide + 32 * u, _mm256_permute2x128_si256(p[2 * u], p[2 * u + 1], 0x20)),
          yst(wide + 64 + 32 * u, _mm256_permute2x128_si256(p[2 * u], p[2 * u + 1], 0x31));
    // Byte to four bits: the first value of its group of eight, plus one where the byte lies above the group's bar.
    SK_ALL (r, 4) {
      const Y a = _mm256_and_si256(_mm256_srli_epi16(p[r], 3), _mm256_set1_epi8(15));
      p[r] =
          _mm256_sub_epi8(_mm256_shuffle_epi8(yld(step), a), _mm256_cmpgt_epi8(p[r], _mm256_shuffle_epi8(yld(bar), a)));
    }
    // Pack numbers 0..7 of a residue into the low halves and 8..15 into the high halves of its eight bytes.
    SK_ALL (u, 2)
      p[u] = _mm256_or_si256(_mm256_unpacklo_epi64(p[2 * u], p[2 * u + 1]),
                             _mm256_slli_epi16(_mm256_unpackhi_epi64(p[2 * u], p[2 * u + 1]), 4));
    yst(o, _mm256_permute2x128_si256(p[0], p[1], 0x20));
    yst(o + 32, _mm256_permute2x128_si256(p[0], p[1], 0x31));
    // The bias (number 7, low half of the last byte) has a table of its own, so the last byte is made again.
    SK_ALL (r, 8) o[LB * r + 7] = h->four[1][wide[LN * r + 7]] | high[wide[LN * r + 15]];
  }

  // Writes the padding behind a chain of L residues, up to the cache line on which the next chain starts.
  void ends(int L, uint8_t* o, uint8_t* wide) const {
    spare(o + LB * L, SPARE + 64);
    spare(wide + LN * L, WIDE + 64, 1);
  }
#else
  // Writes the packed bytes of a chain of L residues to o, the whole bytes to wide, and the padding behind them.
  // r: the encoder planes; let: the plane with the letters; y: four planes of scratch.
  void chain(const Rows& r, const uint8_t* let, int L, char* y, uint8_t* o, uint8_t* wide) const {
    lk::run({(const char*)r.x, seg, 1 + !!seg[1].ns, (const char*)(h + 1), tile(), 2, y, LD, (L + 31) / 32, k,
             (char*)wide, o - wide, 4});
    // lo, hi: index vectors that interleave two planes word by word; a, b: the same for 64-bit words; t0, t1: four[0].
    const V i = iota(),
            lo = _mm512_ternarylogic_epi32(_mm512_set1_epi32(16), _mm512_slli_epi32(i, 4), _mm512_srli_epi32(i, 1),
                                           0xea),
            hi = _mm512_add_epi32(lo, _mm512_set1_epi32(8)), a = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11),
            b = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15), t0 = ldu(h->four[0]), t1 = ldu(h->four[0] + 64);
    for (long j = 0; j < L; j += 16) {
      V p[4], q[4];
      const V at = ldu(let + 4 * j);
      SK_ALL (g, 4)
        p[g] = _mm512_max_epi8(_mm512_setzero_si512(),
                               _mm512_adds_epi8(ld(y + g * LD + 4 * j),
                                                _mm512_permutex2var_epi32(ldu(h->let[g]), at, ldu(h->let[g] + 64))));
      SK_ALL (g, 4) q[g] = _mm512_permutex2var_epi32(p[g & 2], g & 1 ? hi : lo, p[g | 1]);
      SK_ALL (g, 4)
        _mm512_storeu_si512(wide + LN * j + 64 * g, _mm512_permutex2var_epi64(q[g / 2], g & 1 ? b : a, q[2 + g / 2]));
      SK_ALL (u, 2) {
        // The last byte of each residue holds the bias in its low half, which has a table of its own (four[1]).
        const V l = _mm512_mask_mov_epi8(_mm512_permutex2var_epi8(t0, q[u], t1), 0x8080808080808080,
                                         _mm512_permutex2var_epi8(ldu(h->four[1]), q[u], ldu(h->four[1] + 64)));
        _mm512_storeu_si512(o + LB * j + 64 * u,
                            _mm512_or_si512(l, _mm512_slli_epi16(_mm512_permutex2var_epi8(t0, q[2 + u], t1), 4)));
      }
    }
    // Padding up to the cache line on which the next chain starts.
    spare(o + LB * L, SPARE + 64);
    spare(wide + LN * L, WIDE + 64, 1);
  }
#endif
  // Prefetches the window of LB * LW bytes at p.
  SK_IN void ask(const uint8_t* p) {
    __builtin_prefetch(p);
    __builtin_prefetch(p + 64);
    __builtin_prefetch(p + LB * LW - 1);
  }

  // Starts a block: all = the tokens of a cell and its visitors, to = where their windows are put side by side (scan()
  // has begun that), h = the state of that copying. Up to FEW queries among them are laid out before their first hit.
  void block(const uint64_t* all, V* to, Ahead* h) {
    who = all;
    seen = to;
    next = h;
    from = -1;
  }

  // Continues copying windows (two vectors each, next->gap bytes apart) up to token e, prefetching LAG tokens ahead.
  void copy(const uint64_t* e) {
    const uint64_t* p = next->spot;
    V* to = next->to;
    for (const size_t gap = next->gap / 64; p < e; p++, to++) {
      const uint8_t* x = rows + 8ul * (uint32_t)*p;
      ask(rows + 8ul * (uint32_t)p[LAG]);
      SK_ALL (u, 2) to[u * gap] = ldu(x + 64 * u);
    }
    next->spot = p;
    next->to = to;
  }
#if SS_V3
  alignas(64) uint64_t tab[FEW];  // per laid-out query, filled by s2::lay

  // As in the 512-bit form below; the kernels are s2::lay and s2::again.
  void lay(int first, int nq) {
    if (first != from) copy(who + (from = first) + (nq + 15 & ~15)), s2::lay(*this, nq);
  }

  size_t again(const uint32_t* two, size_t n2, uint32_t* lone, size_t n1, int bits, uint32_t* hi, uint64_t* x) const {
    return s2::again(*this, two, n2, lone, n1, bits, hi, x);
  }
#else
  // Prepares the nq queries from token `first` on, unless that is done. For a target byte x = 16 h + l: x . q0 + l . q1
  // = 16 (h . h' + l . l') + bias. Only q1 is kept, in win; its low half gives q0. mine: the query's own bias, less
  // what the centre of the target's numbers adds.
  void lay(int first, int nq) {
    if (first == from) return;
    copy(who + (from = first) + (nq + 15 & ~15));
    const V nib = _mm512_set1_epi8(15), eight = _mm512_set1_epi8(8), keep = _mm512_set1_epi64(~0ull >> 8),
            put = _mm512_set1_epi64(0x80808080808080ull | (uint64_t)h->bias << 56), all = _mm512_set1_epi8(-8),
            rest = _mm512_set1_epi64(0x88888888888888ull | (uint64_t)(h->bias + 8) << 56);
    const size_t gap = next->gap / 64;
    for (int i = 0; i < nq; i += 16) {
      V s[16];
      SK_ALL (r, 16) {
        s[r] = _mm512_setzero_si512();
        SK_ALL (u, 2) {
          const V x = seen[from + i + r + u * gap], l = _mm512_and_si512(x, nib),
                  q = _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(x, 4), nib), eight);
          win[i + r + u * FEW] =
              _mm512_sub_epi8(_mm512_ternarylogic_epi32(_mm512_slli_epi16(l, 4), keep, put, 0x6a), q);
          dpbusd(s[r], x, all);
          dpbusd(s[r], l, rest);
        }
      }
      _mm256_store_si256((__m256i*)(mine + i),
                         _mm512_cvtsepi32_epi16(_mm512_sub_epi32(sums(s), _mm512_set1_epi32(mid))));
      _mm512_store_si512(own + i, evens(ldu(who + from + i), ldu(who + from + i + 8), 1));
    }
  }
  // line<D>(b, i): aligned load from b + 8 * i + D; less(c, top): c & ~top. Here forced to one instruction each.
  template <int D> SK_IN V line(const char* b, size_t i) {
    V x;
    asm("vmovdqa64 %c3(%1, %2, 8), %0" : "=v"(x) : "r"(b), "r"(i), "n"(D), "m"(*(const char(*)[ROOM])b));
    return x;
  }

  SK_IN size_t less(uint32_t c, uint32_t top) {
    size_t p;
    asm("andn %k1, %k2, %k0" : "=r"(p) : "r"(c), "r"(top));
    return p;
  }
  // Weighs hits anew. In: numbers as scan() gives them; two[k] and two[MET + k] share one query, n2 is a multiple of 8;
  // lone holds n1 single ones, with room for 16 more behind them. Out, through wait(): the higher part, the lower part,
  // places and weight of the hits that weigh at least `least`. Returns their number.
  __attribute__((noinline)) size_t again(const uint32_t* two, size_t n2, uint32_t* lone, size_t n1, int bits,
                                         uint32_t* hi, uint64_t* x) const {
    const V zero = _mm512_setzero_si512(), nib = _mm512_set1_epi8(15), one = _mm512_set1_epi16(1),
            // table: q0 from the low half of q1
            back = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1));
    const V o0 = ld(own), o1 = ld(own + 16), o2 = ld(own + 32), o3 = ld(own + 48), m0 = ld(mine), m1 = ld(mine + 32),
            bar = once(_mm512_set1_epi32(least)), add = once(_mm512_set1_epi32(mid));
    const __m512 fa = _mm512_castsi512_ps(once(_mm512_castps_si512(_mm512_set1_ps(a)))),
                 fc = _mm512_castsi512_ps(once(_mm512_castps_si512(_mm512_set1_ps(c))));
    const char *const win = (char*)this->win, *const seen[2] = {(char*)this->seen, (char*)this->seen + next->gap},
                      *const word = (const char*)who + 4;
    const uint32_t top = ~0u << QB;
    alignas(128) uint32_t far[32];  // target words of two rounds, used in turn
    // Fills the last round of lone with a token paired with itself, which put() drops.
    _mm512_storeu_si512(lone + n1, _mm512_set1_epi32(from << VB));
    size_t k = 0;
    // t, y: sums and query numbers of the previous round; the first t lies under every threshold.
    V t = _mm512_set1_epi32(-(1 << 30)), y = zero;
    uint32_t* to = far;
    // Finishes the previous round, one round late as in scan(): scales the sums to weights, orders the two tokens,
    // drops pairs within one part or under `least`, and packs both places and the weight.
    auto put = [&]() __attribute__((always_inline)) {
      const V b = ld(to = (uint32_t*)((uintptr_t)to ^ 64)),
              f = _mm512_mask_blend_epi32(_mm512_test_epi32_mask(y, _mm512_set1_epi32(32)),
                                          _mm512_permutex2var_epi32(o0, y, o1), _mm512_permutex2var_epi32(o2, y, o3));
      const V v = _mm512_cvtps_epi32(_mm512_fmadd_ps(
          _mm512_cvtepi32_ps(_mm512_dpwssd_epi32(t, _mm512_permutex2var_epi16(m0, y, m1), _mm512_set1_epi32(1))), fa,
          fc));
      const V up = _mm512_max_epu32(f, b), down = _mm512_min_epu32(f, b), ch = _mm512_srli_epi32(up, POSB),
              cl = _mm512_srli_epi32(down, POSB);
      const __mmask16 on = _mm512_mask_cmpge_epi32_mask(_mm512_cmpneq_epi32_mask(ch, cl), v, bar);
      const V z = _mm512_or_si512(
          _mm512_slli_epi32(up, 20),
          _mm512_ternarylogic_epi32(_mm512_set1_epi32(4095 << 8), _mm512_slli_epi32(down, 8),
                                    // weight 0..254; 255 marks empty rows
                                    _mm512_min_epi32(_mm512_max_epi32(v, zero), _mm512_set1_epi32(254)), 0xca));
      k += wait(on, ch, cl, z, bits, hi + k, x + k);
    };
    // One round of 16 hits: 8 queries with two targets each (kind true) or 16 single hits.
    auto round = [&](auto kind, const uint32_t* in) __attribute__((always_inline)) {
      constexpr bool TWO = kind;
      uint64_t c2[2], c3[2];
      V q[2][2];
      // Window sum of hit r (w: which target of the query), as partial sums. Two hit numbers are fetched per load, as
      // loads bound this loop; the query vectors made for w = 0 serve w = 1.
      auto dot = [&](int r, int w) __attribute__((always_inline)) {
        if (r % 2 == 0) {
          c2[w] = both(in + MET * w + r);
          c3[w] = c2[w] >> 32 | c2[w] << 32;
          asm("" : "+r"(c3[w]));
        }
        const uint32_t c = r % 2 ? c3[w] : c2[w];
        const size_t p = less(c, top), o = c >> QB - VB;
        V s = zero;
        memcpy(to + r + 8 * w, word + p, 4);
        SK_ALL (u, 2) {
          const V x = once(ld(seen[u] + 8 * p));
          if (!w)
            q[u][0] = u ? line<64 * FEW>(win, o) : line<0>(win, o), q[u][1] = _mm512_permutexvar_epi8(q[u][0], back);
          dots(s, _mm512_and_si512(x, nib), q[u][0]);
          dots(s, x, q[u][1]);
        }
        return s;
      };
      // join: adds neighbouring lanes of two vectors into one; half: adds their 128-bit quarters in pairs.
      auto join = [&](V a, V b) { return here(_mm512_madd_epi16(_mm512_packs_epi32(a, b), one)); };
      auto half = [](V a, V b) {
        return _mm512_add_epi32(_mm512_shuffle_i32x4(a, b, 0x88), _mm512_shuffle_i32x4(a, b, 0xdd));
      };
      V s[4];
      if (TWO)
        SK_ALL (g, 2) {
          V j[2][2];
          SK_ALL (u, 2) {
            const int r = 4 * g + 2 * u;
            const V a = dot(r, 0), b = dot(r, 1), c = dot(r + 1, 0);
            j[u][0] = join(a, c);
            j[u][1] = join(b, dot(r + 1, 1));
          }
          SK_ALL (w, 2) s[g + 2 * w] = join(j[0][w], j[1][w]);
        }
      else
        SK_ALL (g, 4) {
          const int r = 4 * g;
          const V a = dot(r, 0), b = dot(r + 1, 0), ab = join(a, b), c = dot(r + 2, 0), d = dot(r + 3, 0);
          s[g] = join(ab, join(c, d));
        }
      put();
      y = _mm512_srli_epi32(TWO ? _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)in)) : ldu(in), QB);
      t = _mm512_add_epi32(add, half(half(s[0], s[1]), half(s[2], s[3])));
    };
    for (size_t i = 0; i < n2; i += 8) round(std::true_type(), two + i);
    for (size_t i = 0; i < n1; i += 16) round(std::false_type(), lone + i);
    put();
    return k;
  }
#endif
};
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// sift.h: the last test of a line before it is printed; every aligned pair is checked on the coordinates of both
// chains.
// The own lDDT of a pair is its lDDT within the line (Mariani et al., Bioinformatics 29:2722, 2013; counted by cnt.h).
// A pair without any contact (long helices, stretched ends) gets the value `lone` if its distance to the pair cpl::SEP
// places before or behind it in the line is the same in both chains within `far`, else 0.
// A pair passes by itself if its own lDDT reaches `own`, or if its distance to a pair two or three places away in its
// block is the same in both chains within `near`.
// It stays if it lies in a run of four pairs of one block that all pass and whose mean own lDDT reaches `run`; all
// other pairs go, and blocks under four pairs with them.
// The cut (optional): of the pairs under `good` only those stay that a good pair (own lDDT from `good` on) needs for
// its run of four.
// Pairs are numbered along the line and kept as bit masks, 64 pairs a word. SS_V3 selects the 256-bit form, which must
// give the same result as the 512-bit one.

#pragma once
#include "trim3.h"

namespace sift {
// Thresholds of the test: read() sets those of the test itself, cuts() those of the optional cut.
struct Par {
  float own, run, near, far, lone, good, spare;

  void read() {
    own = P("sf.own", .3);  // own lDDT from which a pair passes by itself
    run = P("sf.run", .25);  // least mean own lDDT of a run of four
    near = P("sf.near", 2);  // A: tolerance on distances 2 or 3 places away
    far = P("sf.far", 1);  // A: tolerance on the distance cpl::SEP places away
    lone = P("sf.lone", 1);  // own lDDT given to a pair without contacts that holds
  }

  void cuts() {
    good = P("sf.good", .39);  // own lDDT from which a pair is good
    spare = P("sf.spare", .62);  // share of the shorter chain, see cut()
  }

  // Number of good pairs from which a line has cover to spare, so that isolated good pairs count no more (`spare` of
  // needed(), `cut` of run()).
  int cut(int LA, int LB) const { return 1 + spare * std::min(LA, LB); }
};
#if SS_V3
// The fewest runs of four that hold the good pairs. good: bit p = pair p is good (m pairs; one zero word before and
// behind is read); k.first marks the first pair of a block, k.run the ends of runs of four within one block. Sets in
// part the bit of the first pair of each run that is needed. False: no run is left. This form goes word by word.
static inline bool needed(const gath::Work& k, int m, int spare, const uint64_t* good, uint64_t* part) {
  typedef uint64_t U;
  const int top = (m - 1) >> 6;  // index of the last word
  int c = 0;
  for (int w = 0; w <= top; w++) c += __builtin_popcountll(good[w]);
  const U all = -U(c < spare);  // all ones: fewer than `spare` good pairs, each counts
  U e1 = 0, k1 = 0, q1 = 0, r1 = 0, n = 0;
  // Shifts over word borders: bit p of up() is bit p - s of x, bit p of dn() is bit p + s; was, next: the adjacent
  // words.
  auto up = [](U x, U was, int s) { return x << s | was >> (64 - s); };
  auto dn = [](U x, U next, int s) { return x >> s | next << (64 - s); };
  // The good pairs that count: all of them, or with `spare` good pairs only those with a good neighbour in their block.
  auto kept = [&](int w) {
    const U g = good[w], f = k.first[w];
    return g & (all | (up(g, good[w - 1], 1) & ~f) | (dn(g, good[w + 1], 1) & ~dn(f, k.first[w + 1], 1)));
  };
  U g = kept(top);
  // From the last word down; e1, k1, q1, r1 are e, x, q, r of the word above. e: ends of runs that end on a good pair,
  // or start their block and hold one; x: the pairs of these runs; q: x without a pair that is not good, follows a run
  // of four good pairs and has a full run behind it; s: starts of runs within q that start on a good pair or end their
  // stretch.
  for (int w = top; w >= 0; w--) {
    const U gp = w ? kept(w - 1) : 0, g1 = up(g, gp, 1), g2 = up(g, gp, 2), g3 = up(g, gp, 3), f = k.first[w],
            r = _bzhi_u64(k.run[w], std::min(m - 64 * w, 64)),
            e = r & (g | (up(f, *(k.first + w - 1), 3) & (g1 | g2 | g3))),
            x = e | dn(e, e1, 1) | dn(e, e1, 2) | dn(e, e1, 3),
            four = g1 & g2 & g3 & up(g, gp, 4) & up(r, *(k.run + w - 1), 1),
            on = dn(x, k1, 1) & dn(x, k1, 2) & dn(x, k1, 3) & dn(x, k1, 4) & dn(r, r1, 4), q = x & ~(four & on & ~g),
            s = q & dn(q, q1, 1) & dn(q, q1, 2) & dn(q, q1, 3) & dn(r, r1, 3) &
                (g | ~dn(q, q1, 4) | dn(f, k.first[w + 1], 4));
    part[w] = s;
    n |= s;
    e1 = e;
    k1 = x;
    q1 = q;
    r1 = r;
    g = gp;
  }
  return n;
}
#else
// The same as the word form of needed(), eight words at a time; neighbouring words come by alignr or unaligned loads.
static inline bool needed(const gath::Work& k, int m, int spare, const __m512i* good, uint64_t* part) {
  typedef __m512i I;
  const I zero = _mm512_setzero_si512();
  const int top = (m - 1) >> 9;
  I n = zero;
  for (int c = 0; c <= top; c++) n = _mm512_add_epi64(n, _mm512_popcnt_epi64(good[c]));
  const I all = _mm512_set1_epi64(-int64_t(_mm512_reduce_add_epi64(n) < spare));
  I e1 = zero, k1 = zero, q1 = zero, r1 = zero;
  n = zero;
// UP, DN: the shifts by s bits over word borders, as up and dn of the word form.
#define UP(x, was, s) _mm512_shldi_epi64(x, was, s)
#define DN(x, next, s) _mm512_shrdi_epi64(x, next, s)
#define T3(a, b, c, f) _mm512_ternarylogic_epi64(a, b, c, f)  // f: truth table, bit 4a + 2b + c
  // The good pairs that count: all of them, or with `spare` good pairs only those with a good neighbour in their block.
  auto kept = [&](int c) {
    const I g = good[c], f = _mm512_loadu_si512(k.first + 8 * c);
    return T3(g, all,
              T3(_mm512_andnot_si512(f, UP(g, _mm512_alignr_epi64(g, c ? good[c - 1] : zero, 7), 1)),
                 DN(f, _mm512_loadu_si512(k.first + 8 * c + 1), 1),
                 DN(g, _mm512_alignr_epi64(c < top ? good[c + 1] : zero, g, 1), 1), 0xf2),
              0xe0);
  };
  I g = kept(top);
  // From the last vector down; e, x, q, s and the carried e1, k1, q1, r1 mean what they mean in the word form.
  for (int c = top; c >= 0; c--) {
    const I below = c ? kept(c - 1) : zero, gp = _mm512_alignr_epi64(g, below, 7), g1 = UP(g, gp, 1), g2 = UP(g, gp, 2),
            g3 = UP(g, gp, 3), f = _mm512_loadu_si512(k.first + 8 * c),
            // r: k.run with the bits from pair m on cleared.
            r = _mm512_andnot_si512(
                _mm512_sllv_epi64(
                    _mm512_set1_epi64(-1),
                    _mm512_max_epi64(zero, _mm512_sub_epi64(_mm512_set1_epi64(m - 512 * c),
                                                            _mm512_setr_epi64(0, 64, 128, 192, 256, 320, 384, 448)))),
                _mm512_loadu_si512(k.run + 8 * c)),
            rn = _mm512_alignr_epi64(r1, r, 1),
            e = T3(r, g, _mm512_and_si512(UP(f, _mm512_loadu_si512(k.first + 8 * c - 1), 3), T3(g1, g2, g3, 0xfe)),
                   0xe0),
            en = _mm512_alignr_epi64(e1, e, 1), x = T3(T3(e, DN(e, en, 1), DN(e, en, 2), 0xfe), DN(e, en, 3), e, 0xfe),
            xn = _mm512_alignr_epi64(k1, x, 1),
            four = T3(T3(g1, g2, g3, 0x80), UP(g, gp, 4), UP(r, _mm512_loadu_si512(k.run + 8 * c - 1), 1), 0x80),
            on = T3(T3(DN(x, xn, 1), DN(x, xn, 2), DN(x, xn, 3), 0x80), DN(x, xn, 4), DN(r, rn, 4), 0x80),
            q = _mm512_andnot_si512(T3(four, on, g, 0x40), x), qn = _mm512_alignr_epi64(q1, q, 1),
            s = T3(T3(T3(q, DN(q, qn, 1), DN(q, qn, 2), 0x80), DN(q, qn, 3), DN(r, rn, 3), 0x80),
                   T3(g, DN(q, qn, 4), DN(f, _mm512_loadu_si512(k.first + 8 * c + 1), 4), 0xfb), zero, 0xc0);
    _mm512_storeu_si512(part + 8 * c, s);
    n = _mm512_or_si512(n, s);
    e1 = e;
    k1 = x;
    q1 = q;
    r1 = r;
    g = below;
  }
#undef UP
#undef DN
#undef T3
  return _mm512_test_epi64_mask(n, n);
}
#endif
// Result of run().
struct Got {
  int nb, n, fit;  // blocks left, pairs kept, kept pairs that fit in the line as it came
  bool all;  // the line stands as it came; out was not written
};

// Number of Blk that `out` of run() must hold for a shorter chain of LA residues: a block has at least four pairs, and
// emit() writes whole vectors.
inline size_t room(int LA) { return std::min<int>(LA, cpl::CAP) / 4 + 16; }

// Tests the line blk[0..nb) of the chains A and B and writes the blocks that stay to out (room() entries). k: scratch;
// afterwards k.keep marks the pairs kept and k.in those that fit. cut: Par::cut(), or 0 for no cut. NEW: the pairs
// marked in `fresh` (moved block ends, climb.h) pass by their own lDDT alone, and only with contacts in both chains.
template <bool NEW = false> static inline Got run(trim3::Work& k, const Par& P, const cpl::Pts& A, const cpl::Pts& B,
                                                  const Blk* blk, int nb, Blk* out, int cut = 0,
                                                  const uint64_t* fresh = nullptr) {
  typedef __m512 F;
  typedef __m512i I;

  enum { NW = cpl::CAP / 64 + 2 };  // words of a bit mask over the pairs, with spare

  // Collect the m pairs of the line with their coordinates and count their contacts and kept distances.
  const int m = k.m = gath::gather(A, B, blk, nb, k.c, k.g);
  if (!m) return {};
  cnt::count(k.c);
  const int W = (m + 63) >> 6;
  // Masks over the pairs. keep: passes by its own lDDT; fit: own lDDT at least 0.4; end: the four pairs ending here
  // reach `run`; two, three: same distance to the pair 2, 3 places on; part: starts of needed runs; both: contacts in
  // both chains.
  uint64_t *keep = k.keep, *fit = k.in, end[NW], two[NW], three[NW], part[NW + 8], both[NW];
  end[W] = keep[W] = 0;
#if SS_V3  // 256-bit form, eight pairs a step
  typedef __m256 G;
  typedef __m256i J;
  uint64_t fine[NW + 2], *good = fine + 1;
  good[-1] = good[W] = 0;
  auto all = [](float x) { return _mm256_set1_ps(x); };
  auto bits = [](G x) { return _mm256_castps_si256(x); };
  // Own lDDT is held times 8 (four thresholds, two chains): 3.2 = 8 x 0.4, and the sum over a run of four times 32.
  // Squared tolerances are in the fixed-point units of the coordinates (cpl::UNIT2 a square Angstrom).
  const G one = all(1), low = all(8 * P.own), top = all(3.2f), four = all(32 * P.run),
          t2 = all(P.near * P.near * cpl::UNIT2), nice = all(8 * P.good);
  G last = _mm256_setzero_ps(), before = last;
  // For eight pairs from q on: |r - s| <= t for the distances r, s of the pairs q and q + d in the two chains, without
  // roots as (r^2 + s^2 - t^2)^2 <= 4 r^2 s^2 (which also asks r + s >= t). t2 = t^2.
  auto same = [&](int q, int d, G t2) {
    // Squared distance in one chain: k.c.p[h] holds two 16-bit coordinates a pair, k.c.p[h + 1] the third in its low
    // half.
    auto sq = [&](int h) {
      auto at = [&](int g, int i) { return _mm256_loadu_si256((const J*)(k.c.p[g] + i)); };
      const J u = _mm256_subs_epi16(at(h, q + d), at(h, q)),
              v = _mm256_blend_epi16(_mm256_subs_epi16(at(h + 1, q + d), at(h + 1, q)), _mm256_setzero_si256(), 0xaa);
      return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_madd_epi16(u, u), _mm256_madd_epi16(v, v)));
    };  // holds for distances under 3,400 A
    const G a = sq(0), b = sq(2), s = _mm256_sub_ps(_mm256_add_ps(a, b), t2);
    return _mm256_cmp_ps(_mm256_mul_ps(s, s), _mm256_mul_ps(_mm256_add_ps(a, a), _mm256_add_ps(b, b)), _CMP_LE_OQ);
  };
  for (int w = 0; w < W; w++) {
    uint64_t u[5] = {};
    for (int p = 64 * w, e = std::min(m, p + 64); p < e; p += 8) {
      // Counts of chain h as floats; k.c.nc[h] holds, for every 16 pairs, 16 numbers of contacts (at 0), then 16 kept
      // sums (at 16).
      auto ld = [&](int h, int at) {
        return _mm256_cvtepi32_ps(
            _mm256_cvtepu16_epi32(_mm_load_si128((const __m128i*)(k.c.nc[h] + 2 * p - (p & 8) + at))));
      };
      // n1, n2: contacts in the two chains; was: 8 x own lDDT, the sum of the two kept shares; none: no contact in
      // either.
      const G n1 = ld(0, 0), n2 = ld(1, 0), x = _mm256_max_ps(n1, one), y = _mm256_max_ps(n2, one),
              was = _mm256_div_ps(_mm256_fmadd_ps(ld(0, 16), y, _mm256_mul_ps(ld(1, 16), x)), _mm256_mul_ps(x, y)),
              none = _mm256_cmp_ps(_mm256_add_ps(n1, n2), one, _CMP_LT_OQ);
      G own = was;
      // Rare: a pair without contacts gets `lone` if its distance to the pair cpl::SEP places on or back holds within
      // `far`.
      if (__builtin_expect(_bzhi_u32(_mm256_movemask_ps(none), std::min(m - p, 8)), 0)) {
        const G f2 = all(P.far * P.far * cpl::UNIT2);
        const J at = _mm256_add_epi32(_mm256_set1_epi32(p), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
        const J on = _mm256_and_si256(bits(same(p, cpl::SEP, f2)),
                                      _mm256_cmpgt_epi32(_mm256_set1_epi32(m - cpl::SEP), at)),
                back = _mm256_and_si256(bits(same(p - cpl::SEP, cpl::SEP, f2)),
                                        _mm256_cmpgt_epi32(at, _mm256_set1_epi32(cpl::SEP - 1)));
        own =
            _mm256_blendv_ps(was, all(8 * P.lone), _mm256_and_ps(none, _mm256_castsi256_ps(_mm256_or_si256(on, back))));
      }
      // sum: own lDDT summed over the pair and the three before it; last and before carry over from the previous step.
      const G pair = _mm256_add_ps(
          own, _mm256_castsi256_ps(_mm256_alignr_epi8(bits(own), bits(_mm256_permute2f128_ps(last, own, 0x21)), 12)));
      const G sum = _mm256_add_ps(pair, _mm256_castsi256_ps(_mm256_alignr_epi8(
                                            bits(pair), bits(_mm256_permute2f128_ps(before, pair, 0x21)), 8)));
      last = own;
      before = pair;
      auto put = [&](int i, G x) { u[i] |= uint64_t(_mm256_movemask_ps(x)) << (p & 63); };
      auto from = [](G a, G b) { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); };
      put(0, from(own, low));  // passes by itself
      put(1, from(was, top));  // fits (a value from `lone` does not count)
      put(2, from(sum, four));  // the four pairs ending here reach `run`
      put(3, from(was, nice));  // good, for the cut
      if (NEW) put(4, from(_mm256_min_ps(n1, n2), one));  // contacts in both chains
    }
    const int in = std::min(m - 64 * w, 64);
    keep[w] = _bzhi_u64(u[0], in);
    fit[w] = _bzhi_u64(u[1], in);
    end[w] = _bzhi_u64(u[2], in);
    good[w] = _bzhi_u64(u[3], in);
    both[w] = u[4];
  }
  // Distances to neighbours only serve pairs that do not pass by themselves: they are compared for the groups of eight
  // that hold such a pair or have one among the three pairs behind them.
  for (int w = 0; w < W; w++) {
    const uint64_t x = _bzhi_u64(~keep[w], std::min(m - 64 * w, 64)), y = w + 1 < W ? ~keep[w + 1] & 7 : 0;
    uint64_t u = 0, v = 0, z = x | x >> 3 | y << 61;
    z |= z >> 4;
    z |= z >> 2;
    z |= z >> 1;
    // z now has the lowest bit of each byte set where its group of eight needs the comparison.
    for (z &= 0x0101010101010101; z; z &= z - 1) {
      const int p = _tzcnt_u64(z);
      u |= uint64_t(_mm256_movemask_ps(same(64 * w + p, 2, t2))) << p;
      v |= uint64_t(_mm256_movemask_ps(same(64 * w + p, 3, t2))) << p;
    }
    two[w] = u;
    three[w] = v;
  }
#else
  // 512-bit form, sixteen pairs a step; own lDDT times 8 and squared tolerances in cpl::UNIT2 as in the other form.
  I good[NW / 8 + 1], some = _mm512_setzero_si512();
  uint64_t word[6] = {};
  const F one = _mm512_set1_ps(1), low = _mm512_set1_ps(8 * P.own), top = _mm512_set1_ps(3.2f),
          four = _mm512_set1_ps(32 * P.run), t2 = _mm512_set1_ps(P.near * P.near * cpl::UNIT2);
  F last = _mm512_setzero_ps(), before = last;
  const F f2 = _mm512_set1_ps(P.far * P.far * cpl::UNIT2), fine = _mm512_set1_ps(8 * P.good);
  for (int p = 0; p < m; p += 16) {
    // For sixteen pairs from q on: |r - s| <= t for the distances r, s of the pairs q and q + d in the two chains,
    // without roots as (r^2 + s^2 - t^2)^2 <= 4 r^2 s^2 (which also asks r + s >= t). t2 = t^2.
    auto same = [&](int q, int d, F t2) {
      // Squared distance in one chain: k.c.p[h] holds two 16-bit coordinates a pair, k.c.p[h + 1] the third in its low
      // half.
      auto sq = [&](int h) {
        const I u = _mm512_subs_epi16(_mm512_loadu_si512(k.c.p[h] + q + d), _mm512_loadu_si512(k.c.p[h] + q)),
                v = _mm512_maskz_subs_epi16(0x55555555, _mm512_loadu_si512(k.c.p[h + 1] + q + d),
                                            _mm512_loadu_si512(k.c.p[h + 1] + q));
        I s = _mm512_madd_epi16(u, u);
        dpwssd(s, v, v);
        return _mm512_cvtepu32_ps(s);
      };
      const F a = sq(0), b = sq(2), s = _mm512_sub_ps(_mm512_add_ps(a, b), t2), ab = _mm512_add_ps(a, a);
      return _mm512_cmp_ps_mask(_mm512_mul_ps(s, s), _mm512_mul_ps(ab, _mm512_add_ps(b, b)), _CMP_LE_OQ);
    };
    // Counts of chain h as floats; k.c.nc[h] holds, for every 16 pairs, 16 numbers of contacts (at 0), then 16 kept
    // sums (at 16).
    auto ld = [&](int h, int at) {
      return _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_load_si256((const __m256i*)(k.c.nc[h] + 2 * p + at))));
    };
    // n1, n2: contacts in the two chains; was: 8 x own lDDT, the sum of the two kept shares; none: no contact in
    // either.
    const F n1 = ld(0, 0), n2 = ld(1, 0), x = _mm512_max_ps(n1, one), y = _mm512_max_ps(n2, one),
            was = _mm512_div_ps(_mm512_fmadd_ps(ld(0, 16), y, _mm512_mul_ps(ld(1, 16), x)), _mm512_mul_ps(x, y));
    const __mmask16 in = _bzhi_u32(0xffff, std::min(m - p, 16)),
                    none = _mm512_mask_cmp_ps_mask(in, _mm512_add_ps(n1, n2), one, _CMP_LT_OQ);
    F own = was;
    // Rare: a pair without contacts gets `lone` if its distance to the pair cpl::SEP places on or back holds within
    // `far`.
    if (__builtin_expect(!_kortestz_mask16_u8(none, none), 0)) {
      const uint32_t on = mask_bits(same(p, cpl::SEP, f2)) &
                          _bzhi_u32(0xffff, std::max(0, std::min(m - cpl::SEP - p, 16))),
                     back = mask_bits(same(p - cpl::SEP, cpl::SEP, f2)) & ~_bzhi_u32(0xffff, std::max(cpl::SEP - p, 0));
      own = _mm512_mask_mov_ps(was, mask_bits(none) & (on | back), _mm512_set1_ps(8 * P.lone));
    }
    // sum: own lDDT summed over the pair and the three before it; last and before carry over from the previous step.
    const F pair = _mm512_add_ps(
        own, _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(own), _mm512_castps_si512(last), 15)));
    const F sum = _mm512_add_ps(
        pair, _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(pair), _mm512_castps_si512(before), 14)));
    // Adds sixteen bits to a mask; the whole word is stored each time, with zeros above, as words are later read whole.
    auto put = [&](uint64_t* v, uint64_t& w, __mmask16 x) {
      v[p >> 6] = w = _bzhi_u64(w, p & 63) | (uint64_t)mask_bits(x) << (p & 63);
    };
    put(keep, word[0], _mm512_mask_cmp_ps_mask(in, own, low, _CMP_GE_OQ));
    put(fit, word[1], _mm512_mask_cmp_ps_mask(in, was, top, _CMP_GE_OQ));
    put(end, word[2], _mm512_mask_cmp_ps_mask(in, sum, four, _CMP_GE_OQ));
    put(two, word[3], same(p, 2, t2));
    put(three, word[4], same(p, 3, t2));
    last = own;
    before = pair;
    if (NEW) put(both, word[5], _mm512_cmp_ps_mask(_mm512_min_ps(n1, n2), one, _CMP_GE_OQ));
    // The good pairs, gathered sixteen bits a step into vectors of 512 pairs for needed().
    good[p >> 9] = some = _mm512_mask_set1_epi16(p & 511 ? some : _mm512_setzero_si512(), 1u << (p >> 4 & 31),
                                                 mask_bits(_mm512_mask_cmp_ps_mask(in, was, fine, _CMP_GE_OQ)));
  }
#endif
#if SS_V3
  // Without a cut, or where the cut would leave nothing, every run of four is allowed.
  if (!cut || !needed(k.g, m, cut, good, part))
    for (int w = 0; w < W; w += 4) v8::st(v8::loop(part + w), v8::all(-1));
#else
  if (!cut || !needed(k.g, m, cut, good, part)) std::fill_n(part, W, ~0ull);
#endif
  uint64_t was = 0, c2 = 0, c3 = 0, c4 = 0;  // x, p2, p3, u of the word before
  int n = 0, f = 0;
  // v2, v3: p and p + 2, p + 3 lie in one block. x: the pair passes (by itself or through a neighbour, which then
  // passes too), meets the terms for fresh pairs and lies in an allowed run. end keeps the ends of runs of four of one
  // block that all pass.
  for (int w = 0; w < W; w++) {
    const uint64_t s = k.g.first[w], t = k.g.first[w + 1], v2 = ~(s >> 1 | s >> 2 | t << 63 | t << 62),
                   v3 = v2 & ~(s >> 3 | t << 61), p2 = two[w] & v2, p3 = three[w] & v3;
    const uint64_t z = NEW ? fresh[w] : 0, u = part[w],
                   x = (keep[w] | p2 | p3 | p2 << 2 | c2 >> 62 | p3 << 3 | c3 >> 61) &
                       (NEW ? ~z | (keep[w] & both[w]) : ~z) &
                       (u | u << 1 | u << 2 | u << 3 | c4 >> 63 | c4 >> 62 | c4 >> 61),
                   y = x & (x << 1 | was >> 63);
    end[w] &= y & (x << 2 | was >> 62) & (x << 3 | was >> 61) & k.g.run[w];
    was = x;
    c2 = p2;
    c3 = p3;
    c4 = u;
  }
  // A pair stays if it lies in one of these runs; count the pairs kept and those of them that fit.
  for (int w = 0; w < W; w++) {
    const uint64_t e = end[w], y = end[w + 1], x = keep[w] = e | e >> 1 | e >> 2 | e >> 3 | y << 63 | y << 62 | y << 61;
    n += __builtin_popcountll(x);
    f += __builtin_popcountll(x & fit[w]);
  }
  if (m == cpl::CAP) limit_note("pairs", "% lines were cut to the most pairs that the last test holds");
  // Nothing was dropped: the caller keeps blk. It may still hold blocks under four pairs, which the writer drops.
  if (n == m && blk[nb - 1].a + blk[nb - 1].n <= cpl::CAP) return {nb, n, f, true};
  return {n ? trim3::emit(k, out) : 0, n, f, false};
}
}

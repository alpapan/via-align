// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// trim3.h: the workspace of the last test of a line on the coordinates (the test itself is in sift.h), and emit(),
// which turns the pairs that the test keeps into blocks.
// The aligned pairs of a line are numbered 0 .. m-1 and held as bitmaps of one bit per pair, 64 pairs per word.
// gath::Work supplies for each pair its two residue positions packed in 32 bits (ab: A low, B high) and a bitmap
// (first) of the pairs that begin a block. emit() exists in two forms that do the same job: a scalar one under
// SS_NARROW and a 512-bit vector one.

#pragma once
#include "gath.h"

namespace trim3 {
typedef __m512i I;

enum { CAP = cpl::CAP };  // most aligned pairs of a line that the bitmaps can hold

// Two values that describe the units around a line; see gate.h.
struct Par {
  float odds, holds;
};

// Scratch of the last test for one line: the workspaces of the counting (cnt) and gathering (gath) steps and the
// bitmaps over its aligned pairs.
struct alignas(64) Work {
  cnt::Work c;
  gath::Work g;
  uint64_t in[CAP / 64 + 8], keep[CAP / 64 + 8];  // one bit per pair, spare words behind; keep: pairs that stay
  int m;  // number of aligned pairs of the line
};
#if SS_NARROW
// Writes the maximal runs of kept pairs (bits of k.keep, never across the start of an original block) to out as blocks
// and returns their number. Scalar form. Each block is written when its end is met, four per turn of the loop, so up to
// four entries behind the returned count may be overwritten with junk.
static inline int emit(Work& k, Blk* out) {
  int ne = 0, open = 0;  // open: start of a run from an earlier word, relative to p
  uint64_t was = 0;  // top bit of the previous word of keep
  for (int p = 0; p < k.m; p += 64) {
    // on: kept pairs that continue the run of the pair before; st: starts of runs; en: ends of runs. The end test of
    // bit 63 reads bit 0 of the next word.
    const uint64_t *kp = k.keep + (p >> 6), *f = k.g.first + (p >> 6), x = kp[0], on = x & (2 * x + was) & ~f[0];
    const uint64_t st = x & ~on;
    uint64_t en = x & ~(on >> 1 | (kp[1] & ~f[1]) << 63);
    was = x >> 63;
    Blk* o = out + ne;
    ne += __builtin_popcountll(en);
    do
      for (int i = 0; i < 4; i++, o++, en &= en - 1) {
        // e: lowest end left; z finds the last start at or below e (none in this word: the open run); d = length - 1.
        const int e = _tzcnt_u64(en), z = _lzcnt_u64(st & (en ^ (en - 1))), d = e - (z < 64 ? 63 - z : open);
        // Stepping both packed positions back by d gives the first pair of the block; the four bytes are Blk::a and
        // Blk::b.
        const uint32_t ab = k.g.ab[p + e] - d * 0x10001;
        memcpy(o, &ab, 4);
        o->n = d + 1;
      }
    while (en);
    open = (st ? 63 - (int)_lzcnt_u64(st) : open) - 64;
  }
  return ne;
}
#else
// Constant tables of 16-bit lanes for the vector form of emit(): 1, 2 * i, i / 3 and i % 3. A Blk is three words, so
// lane i belongs to block i / 3, field i % 3.
struct alignas(64) Steps {
  int16_t one[32], two[32], third[32], rest[32];

  Steps() {
    for (int i = 0; i < 32; i++) one[i] = 1, two[i] = 2 * i, third[i] = i / 3, rest[i] = i % 3;
  }
};

static const Steps ST;

// Writes the maximal runs of kept pairs (bits of k.keep, never across the start of an original block) to out as blocks
// and returns their number. Vector form, 32 pairs per step. Each step stores exactly eight blocks at out + ne: no more
// than eight runs may end within 32 pairs, and up to eight entries behind the returned count may be overwritten with
// junk.
static inline int emit(Work& k, Blk* out) {
  int ne = 0, open = 0;  // open: start of a run from an earlier half, 2 * offset
  uint64_t was = 0;
  auto tb = [](const int16_t* v) { return _mm512_load_si512(v); };
  for (int p = 0; p < k.m; p += 64) {
    // on: kept pairs that continue the run of the pair before; st: starts of runs; en: ends of runs. The end test of
    // bit 63 reads bit 0 of the next word.
    const uint64_t *kp = k.keep + (p >> 6), *f = k.g.first + (p >> 6), x = kp[0], on = x & (2 * x + was) & ~f[0];
    const uint64_t st = x & ~on, en = x & ~(on >> 1 | (kp[1] & ~f[1]) << 63);
    was = x >> 63;
    // One half word. Positions are doubled, as they index the 16-bit words of ab (two per pair). The argument on is 1
    // if the first pair continues a run from before; that run then starts at open.
    auto half = [&](uint32_t st, uint32_t en, uint32_t on, const uint32_t* ab) {
      // e, s: the ends and the starts of the runs that end here, packed into the low lanes in matching order.
      const I e = _mm512_maskz_compress_epi16(en, tb(ST.two)),
              s = _mm512_maskz_compress_epi16(st | on, _mm512_mask_set1_epi16(tb(ST.two), 1, open & -on));
      // d: length - 1 of each block, spread over its three lanes. x: positions a, b of the last pair of each block in
      // lanes 0 and 1 of three (mask 0xdb6db6db), zero in the third.
      const I d = _mm512_srai_epi16(_mm512_permutexvar_epi16(tb(ST.third), _mm512_sub_epi16(e, s)), 1);
      const I x = _mm512_maskz_permutex2var_epi16(
          0xdb6db6db, _mm512_load_si512(ab), _mm512_add_epi16(_mm512_permutexvar_epi16(tb(ST.third), e), tb(ST.rest)),
          _mm512_load_si512(ab + 16));
      // Lanes a and b step back by d to the first pair of the block, lane n becomes d + 1.
      _mm512_mask_storeu_epi16(out + ne, 0xffffff,
                               _mm512_add_epi16(x, _mm512_mask_sub_epi16(_mm512_add_epi16(d, tb(ST.one)), 0xdb6db6db,
                                                                         _mm512_setzero_si512(), d)));
      ne += __builtin_popcount(en);
      open = (st ? 62 - 2 * (int)_lzcnt_u32(st) : open) - 64;
    };
    half(st, en, on & 1, k.g.ab + p);
    half(st >> 32, en >> 32, on >> 32 & 1, k.g.ab + p + 32);
  }
  return ne;
}
#endif
}

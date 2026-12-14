// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// cnt2.h: part of cnt.h, count() on 256-bit vectors; it gives the same numbers as the other forms.
// The aligned pairs of a line are compared two by two (couples). Pairs are taken as columns in tiles of 16 and as rows
// in groups of 4, and a column meets only rows at least two groups further on. A vector holds 2 rows x 16 columns of
// bytes (root2.h).
// For each pair and each chain, w.nc gets the number of its couples that lie within range in that chain and the sum of
// the values that say how well their distances are kept in the other chain.

// MANY: groups of rows taken in one batch, so that the byte sums of a column cannot overflow. NW: 64-bit words of a bit
// set over the groups.
enum { MANY = 31, NW = SG / 64 + 1 };

// Scratch of a thread. col: the prepared data of the current column tile; got: the quantised squared distances of a
// batch, four vectors a group; row: the prepared coordinates of every group of rows.
struct alignas(64) Room {
#ifdef S128_SSE2
  enum { KEPT = 63 };  // most rows summed in bytes: each passes four thresholds at most
  s2::Q col[20], got[4 * KEPT], row[ST / 4][6];  // see cnt_sse2.h
  uint32_t kept[KEPT + 1];                       // offset into w.row of each row kept in got
#else
  Y col[28], got[4 * MANY], row[ST / 4][4];
#endif
  uint64_t hit[ST / 16][NW];  // by column tile: bit set of the row groups to visit
  uint32_t at[2 * MANY];  // byte offset into w.row of each two rows kept in got
};

// Fills r.hit: for every column tile, the groups of rows whose middle lies within REACH, in either chain, of the middle
// of one of its four groups; the same bits as near() of cnt.h. G: number of groups. Also fills w.mid.
static inline void near(Work& w, Room& r, int G) {
  const Y lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), low = d32(0xffff),
          reach = d32(-0.5f * REACH * REACH * cpl::UNIT2);  // -REACH^2 / 2 in squared fixed-point units
  for (int g = 0; g < G; g += 8) {
    const Y last = _mm256_cmpeq_epi32(lane, d32(G - 1 - g));  // lane of the last group, which may be incomplete
    Y xy[2], zc[2], n[2];
    // The middles of eight groups in chain h: x and y as two 16-bit halves of a dword, z in the low half of another.
    for (int h = 0; h < 2; h++) {
      xy[h] = middles(w.p[2 * h], 4 * g, w.m, last);
      const Y z = _mm256_and_si256(middles(w.p[2 * h + 1], 4 * g, w.m, last), low);
      // n = minus half the squared norm of the middle.
      n[h] = _mm256_srai_epi32(
          _mm256_sub_epi32(_mm256_setzero_si256(),
                           _mm256_add_epi32(_mm256_madd_epi16(xy[h], xy[h]), _mm256_madd_epi16(z, z))),
          1);
      zc[h] = _mm256_or_si256(z, d32(w.unit[h]));
      st(w.mid[2 * h] + g, xy[h]);
      // Stored beside z, in the high half, is n shifted down by sha (shb) bits, so that one madd against (z, unit) adds
      // both z * z' and the other middle's n.
      st(w.mid[2 * h + 1] + g,
         _mm256_blend_epi16(z, _mm256_sll_epi32(n[h], _mm_cvtsi32_si128(16 - (h ? w.shb : w.sha))), 0xaa));
    }
    const int32_t* x = w.mid[0];
    uint8_t* o = (uint8_t*)r.hit + (g >> 3);
    // One step a column tile, one byte of bits for these eight groups. A row group counts only from two groups behind
    // group i of the column on, which is lane + s > i.
    for (int s = g - 1; s > -7; s -= 4, x += 4, o += sizeof *r.hit) {
      // a.b - |a|^2 / 2 - |b|^2 / 2 = -|a - b|^2 / 2 against group i of the column; the larger (nearer) of the two
      // chains.
      auto in = [&](int i) __attribute__((always_inline)) {
        auto d = [&](int h) __attribute__((always_inline)) {
          return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(xy[h], d32(x[2 * h * SG + i])), n[h]),
                                  _mm256_madd_epi16(zc[h], d32(x[(2 * h + 1) * SG + i])));
        };
        return _mm256_max_epi32(d(0), d(1));
      };
      auto bits = [&](Y a) __attribute__((always_inline)) {
        return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(a, reach)));
      };
      if (s > 3) *o = bits(_mm256_max_epi32(_mm256_max_epi32(in(0), in(1)), _mm256_max_epi32(in(2), in(3))));
      else {
        // Near the diagonal: each of the four column groups masks off the lanes that are not two groups on.
        const unsigned k = ~0u << (4 - s);
        *o = (bits(in(0)) & k >> 3) | (bits(in(1)) & k >> 2) | (bits(in(2)) & k >> 1) | (bits(in(3)) & k);
      }
    }
  }
}

// Under SS_WIDE, cnt4.h gives its own forms of tile() and rows_out().
#if SS_WIDE
#include "cnt4.h"
#elif defined(S128_SSE2)
#include "cnt_sse2.h"
#else
// Column tile t (pairs 16 t to 16 t + 15) against the row groups named in r.hit[t] (all: every group from 4 t + 2 on).
// Adds the sums of its columns to w.nc and those of the rows, as bytes, to w.row.
static __attribute__((noinline)) void tile(Work& w, Room& r, int t, int G, bool all) {
  Y* const c = r.col;
  const int q = 16 * t;
  for (int h = 0; h < 2; h++) columns(c + 12 * h, w.p[2 * h] + q, w.p[2 * h + 1] + q, w.unit + h);
  // c[24 + h]: bytes made from w.back which, with T2.less of the row group added, bound the quantised distance of a
  // couple, so that couples that are not SEP apart count as far.
  for (int h = 0; h < 2; h++)
    st(c + 24 + h,
       _mm256_xor_si256(_mm256_add_epi8(twice(w.back + q),
                                        _mm256_permute2x128_si256(ld(TB.skew), ld(TB.skew + 32), h ? 0x31 : 0x20)),
                        b8(-1)));
  // The named groups, word by word of the bit set, limited to groups from 4 t + 2 up to G.
  for (int k = (4 * t + 2) >> 6; 64 * k < G; k++)
    for (uint64_t left =
             _bzhi_u64(all ? ~0ull : r.hit[t][k], std::min(G - 64 * k, 64)) & ~0ull << std::max(4 * t + 2 - 64 * k, 0);
         left;) {
      // on: the lowest MANY set bits of left, one batch.
      uint64_t on = left & _pdep_u64(1ull << MANY, left) - 1, some = 0;
      left ^= on;
      Y *g = r.got, s[4] = {};
      uint32_t* l = r.at;
// First pass: the quantised squared distances of two rows x 16 columns in both chains go to got, their offset to at. A
// bit is shifted into `some`: set if any couple of the two rows is near in either chain; the others add nothing.
#if SS_AVX2  // assembly form of the loop under #else, same results
      {
        R2_WORK(Y), m0, m1;
        size_t i, j;
        __asm__(".p2align 5\n 1: tzcnt %[on],%[i]\n add %[k],%[i]\n vpbroadcastd (%[from],%[i],4),%[m1]\n shl $7,%[i]\n vpaddb 24*32(%[c]),%[m1],%[m0]\n vpaddb 25*32(%[c]),%[m1],%[m1]\n" R2_TWO("0", "%c[row]", "(%[c],%[i])", "lea 32(%[i]),%[j]\n mov %k[i],(%[l])\n mov %k[j],4(%[l])\n add $8,%[l]\n")
              "vpminsb %[m0],%[x],%[x]\n vpminsb %[m1],%[y],%[y]\n vmovdqa %[x],(%[g])\n vmovdqa %[y],64(%[g])\n" R2_TWO("384", "%c[row]+64", "(%[c],%[i])", "")
              "vpminsb %[m0],%[x],%[x]\n vpminsb %[m1],%[y],%[y]\n vmovdqa %[x],32(%[g])\n vmovdqa %[y],96(%[g])\n vpmaxub (%[g]),%[x],%[x]\n vpmaxub 64(%[g]),%[y],%[y]\n vpaddb %[near],%[x],%[x]\n vpaddb %[near],%[y],%[y]\n sub $-128,%[g]\n"
              "vpmovmskb %[x],%k[i]\n vpmovmskb %[y],%k[j]\n neg %k[i]\n adc %[some],%[some]\n neg %k[j]\n adc %[some],%[some]\n blsr %[on],%[on]\n jnz 1b"
              : R2_REGS, [m0] "=&x"(m0), [m1] "=&x"(m1), [on] "+&r"(on), [g] "+&r"(g), [l] "+&r"(l), [some] "+&r"(some), [i] "=&r"(i), [j] "=&r"(j)
              : [odd] "x"(ld(T2.odd)), [near] "x"(b8(cpl::NEAR + 1 - 128)), [c] "r"(c), [k] "r"(size_t(64 * k)), [from] "r"(T2.less - 4 * t), [row] "i"(offsetof(Room, row)) : "cc", "memory");
      }
#else
      for (const Roots root; on; on &= on - 1) {
        const int i = 64 * k + _tzcnt_u64(on);
        for (int h = 0; h < 2; h++, g += 2) {
          const Y *x = r.row[i], in = _mm256_add_epi8(d32(T2.less[i - 4 * t]), c[24 + h]),
                  a = _mm256_min_epi8(root.step(c, x, h), in), b = _mm256_min_epi8(root.step(c + 12, x + 2, h), in);
          st(g, a);
          st(g + 1, b);
          *l++ = 128 * i + 32 * h;
          some = 2 * some + topped(_mm256_add_epi8(_mm256_max_epu8(a, b), b8(cpl::NEAR + 1 - 128)));
        }
      }
#endif
      // Second pass, over the set bits of `some`: bit i - 1 names the i-th last entry of got and at.
      if (some) {
        const Roots root;
        // a, b: quantised distances in chains A and B. For each chain, couples within range (above OUTSIDE) are counted
        // in s[2 j], and their value from steps(), by the difference of a and b, is added to s[2 j + 1] and to the row
        // sums.
        auto up = [&](Y a, Y b, size_t at) __attribute__((always_inline)) {
          Y* row = (Y*)((char*)w.row + at);
          const Y out = b8(OUTSIDE), o = steps(a, b, ld(T2.kept[1]), b8(WIDEST), root.four);
          for (int j = 0; j < 2; j++) {
            const Y k = _mm256_cmpgt_epi8(j ? b : a, out), y = _mm256_and_si256(o, k);
            s[2 * j] = _mm256_sub_epi8(s[2 * j], k);
            s[2 * j + 1] = _mm256_add_epi8(s[2 * j + 1], y);
            row[2 * j] = _mm256_add_epi8(row[2 * j], y);
          }
        };
// Assembly form of the loop under #else, with the roots of the next two rows computed beside the sums of the current
// ones. The instruction order affects speed only.
#if SS_AVX2
        size_t i = 1 + _tzcnt_u64(some), j = l[-i], k;
        register Y a __asm__("ymm10") = root.of(g[-2 * i]), b __asm__("ymm11") = root.of(g[1 - 2 * i]);
        if (some &= some - 1) {
          register Y t0 __asm__("ymm0") = root.far, t1 __asm__("ymm1") = root.near, four __asm__("ymm2") = root.four,
                        out __asm__("ymm3") = b8(OUTSIDE), wide __asm__("ymm4") = b8(WIDEST - 1),
                        tab __asm__("ymm5") = twice(TB.kept), s0 __asm__("ymm6") = s[0], s1 __asm__("ymm7") = s0,
                        s2 __asm__("ymm8") = s0, s3 __asm__("ymm9") = s0;
          __asm__(
              ".p2align 5\n 1:\n"
              "tzcnt %[some],%[i]\n neg %[i]\n vpsubb %%ymm11,%%ymm10,%%ymm12\n vpabsb %%ymm12,%%ymm13\n mov %[j],%[k]\n mov -4(%[l],%[i],4),%k[j]\n vpminub %%ymm2,%%ymm13,%%ymm14\n shl $3,%[i]\n vpshufb %%ymm14,%%ymm5,%%ymm15\n "
              "vpcmpgtb %%ymm3,%%ymm10,%%ymm12\n vpsubb %%ymm12,%%ymm6,%%ymm6\n vpcmpgtb %%ymm3,%%ymm11,%%ymm14\n vmovdqa -32(%[g],%[i],8),%%ymm11\n vpsubb %%ymm14,%%ymm8,%%ymm8\n blsr %[some],%[some]\n vpcmpgtb %%ymm4,%%ymm13,%%ymm13\n "
              "vmovdqa -64(%[g],%[i],8),%%ymm10\n vpaddb %%ymm15,%%ymm13,%%ymm15\n vpand %%ymm15,%%ymm14,%%ymm13\n vpaddb %%ymm13,%%ymm9,%%ymm9\n vpand %%ymm15,%%ymm12,%%ymm14\n vpaddb %%ymm14,%%ymm7,%%ymm7\n "
              "vpaddb 64(%[row],%[k]),%%ymm13,%%ymm12\n vpaddb 0(%[row],%[k]),%%ymm14,%%ymm15\n vpsrlw $2,%%ymm11,%%ymm13\n vpsrlw $2,%%ymm10,%%ymm14\n vpand %%ymm2,%%ymm14,%%ymm14\n vmovdqa %%ymm12,64(%[row],%[k])\n "
              "vpshufb %%ymm14,%%ymm0,%%ymm12\n vmovdqa %%ymm15,0(%[row],%[k])\n vpaddb %%ymm10,%%ymm10,%%ymm15\n vpand %%ymm2,%%ymm13,%%ymm13\n vpshufb %%ymm14,%%ymm1,%%ymm14\n vpblendvb %%ymm15,%%ymm14,%%ymm12,%%ymm12\n "
              "vpshufb %%ymm13,%%ymm1,%%ymm15\n vpshufb %%ymm13,%%ymm0,%%ymm14\n vpaddb %%ymm11,%%ymm11,%%ymm13\n vpblendvb %%ymm13,%%ymm15,%%ymm14,%%ymm13\n vpavgb %%ymm12,%%ymm10,%%ymm15\n vpavgb %%ymm13,%%ymm11,%%ymm14\n "
              "vpavgb %%ymm15,%%ymm10,%%ymm10\n vpavgb %%ymm14,%%ymm11,%%ymm11\n "
              "jnz 1b"
              : "+x"(a), "+x"(b), "+x"(s0), "+x"(s1), "+x"(s2),
                "+x"(s3), [some] "+&r"(some), [i] "=&r"(i), [j] "+&r"(j), [k] "=&r"(k)
              : "x"(t0), "x"(t1), "x"(four), "x"(out), "x"(wide), "x"(tab), [g] "r"(g), [l] "r"(l), [row] "r"(w.row)
              : "cc", "memory", "ymm12", "ymm13", "ymm14", "ymm15");
          s[0] = s0;
          s[1] = s1;
          s[2] = s2;
          s[3] = s3;
        }
        up(a, b, j);
#else
        for (; some; some &= some - 1) {
          const int i = 1 + _tzcnt_u64(some);
          up(root.of(g[-2 * i]), root.of(g[1 - 2 * i]), l[-i]);
        }
#endif
      }
      // The byte sums of the batch are widened to 16 bits and added to w.nc: for each tile of 16 pairs a vector of
      // counts, then one of values. Each added value carries 32 for its couple, which is taken off here by the count.
      for (int j = 0; j < 4; j++) {
        Y* o = (Y*)(w.nc[j >> 1] + 2 * q) + (j & 1);
        if (j & 1) s[j] = _mm256_sub_epi8(s[j], _mm256_and_si256(_mm256_slli_epi16(s[j - 1], 5), b8(-32)));
        *o = _mm256_add_epi16(*o, both(s[j], b8(1)));
      }
    }
}

// Adds what the rows of tiles u to T - 1 have gathered in w.row to w.nc, and clears it. A byte of w.row holds a count
// of couples in its top three bits and a sum of values in its low five.
static inline void rows_out(Work& w, int u, int T) {
  const Y zero = _mm256_setzero_si256(), low = b8(31), one = w16(1);
  for (; u < T; u++) {
    Y *e = (Y*)w.row + 16 * u, x[4];
    // Sums the 16 columns of each row and clears them. Dwords of each 128-bit lane: sum of the whole bytes and sum of
    // their low five bits, for chain A, then for chain B.
    auto two = [&](Y * e) __attribute__((always_inline)) {
      const Y a = e[0], b = e[2];
      e[0] = e[2] = zero;
      return _mm256_madd_epi16(
          _mm256_packus_epi32(
              _mm256_packus_epi32(_mm256_sad_epu8(a, zero), _mm256_sad_epu8(_mm256_and_si256(a, low), zero)),
              _mm256_packus_epi32(_mm256_sad_epu8(b, zero), _mm256_sad_epu8(_mm256_and_si256(b, low), zero))),
          one);
    };
    // x[g], group g of the tile: rows 0, 1 in the 16-bit halves of the low lane, rows 2, 3 in those of the high lane.
    for (int g = 0; g < 4; g++) x[g] = _mm256_or_si256(two(e + 4 * g), _mm256_slli_epi32(two(e + 4 * g + 1), 16));
    for (int h = 0; h < 2; h++) {  // h: chain A, B
      const Y a = h ? _mm256_unpackhi_epi32(x[0], x[1]) : _mm256_unpacklo_epi32(x[0], x[1]),
              b = h ? _mm256_unpackhi_epi32(x[2], x[3]) : _mm256_unpacklo_epi32(x[2], x[3]),
              s = _mm256_unpackhi_epi64(a, b),
              // s: values; n: counts, (whole - low bits) / 32
              n = _mm256_srli_epi16(_mm256_sub_epi16(_mm256_unpacklo_epi64(a, b), s), 5),
              p = _mm256_permute2x128_si256(n, s, 0x20), q = _mm256_permute2x128_si256(n, s, 0x31),
              lo = _mm256_unpacklo_epi32(p, q), hi = _mm256_unpackhi_epi32(p, q);
      Y* o = (Y*)w.nc[h] + 2 * u;
      o[0] = _mm256_add_epi16(o[0], _mm256_permute2x128_si256(lo, hi, 0x20));
      o[1] = _mm256_add_epi16(o[1], _mm256_permute2x128_si256(lo, hi, 0x31));
    }
  }
}
#endif
// Fills w.nc (counts and values of every aligned pair, for each chain) and w.all (their totals) from the w.m pairs
// whose packed coordinates lie in w.p.
static __attribute__((noinline)) void count(Work& w) {
  static thread_local Room* room = (Room*)aligned_alloc(64, sizeof(Room));
  Room& r = *room;
  // tiles of 16, groups of 4, tiles that meet any rows
  const int T = (w.m + 15) >> 4, G = (w.m + 3) >> 2, C = (G + 1) >> 2;
  Y s[4] = {};
  // With at most FEW groups the test of nearness is left out and every tile meets all its groups.
  if (G > FEW) near(w, r, G);
#ifdef S128_SSE2
  for (int i = 2; i < G; i++)
    for (int h = 0; h < 2; h++) q::rows(r.row[i] + 3 * h, w.p[2 * h] + 4 * i, w.p[2 * h + 1] + 4 * i, w.unit + h);
#else
  if (!SS_WIDE)
    for (int i = 2; i < G; i++)
      for (int k = 0; k < 4; k++) rows(r.row[i] + k, w.p[k] + 4 * i);
#endif
  for (int u = 0; u < 2 * T; u += 2) {
    Y* a = v8::loop((Y*)w.nc[0] + u);
    a[0] = a[1] = ((Y*)w.nc[1])[u] = ((Y*)w.nc[1])[u + 1] = s[0];
  }
  // The byte sums of w.row are moved to w.nc after every FILL column tiles.
  for (int t = 0; t < C; t += FILL) {
    for (int u = t, e = std::min(C, t + FILL); u < e; u++) tile(w, r, u, G, G <= FEW);
    rows_out(w, t, T);
  }
  // Totals in the order count in A, values in A, count in B, values in B; halved, as every couple was added at both of
  // its pairs.
  for (int u = 0; u < T; u++)
    for (int j = 0; j < 4; j++)
      s[j] = _mm256_add_epi32(s[j], _mm256_madd_epi16(((Y*)w.nc[j >> 1])[2 * u + (j & 1)], w16(1)));
  const Y x = _mm256_hadd_epi32(_mm256_hadd_epi32(s[0], s[1]), _mm256_hadd_epi32(s[2], s[3]));
  const __m128i y = _mm_srai_epi32(_mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)), 1);
  w.all = Sums{_mm_cvtsi128_si32(y), _mm_extract_epi32(y, 1), _mm_extract_epi32(y, 2), _mm_extract_epi32(y, 3)};
}

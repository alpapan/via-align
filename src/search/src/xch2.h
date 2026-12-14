// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// xch2.h: the part of xch.h that is written for 256-bit vectors: the tile of 16 columns and the masked copy of rows.
// It must give exactly the same numbers as the 512-bit form. Distance roots and score steps are taken as in tri2.h.
// A column and a row are both aligned pairs. A tile sums, for each of its columns, over the couples with the rows.

using cnt::Y;

// Constant byte-shuffle and lane masks for the 256-bit code.
static const struct alignas(32) Tabs2 {
  // high[j]: shuffle mask applied to two rows packed to words. It moves the high byte of each word to byte 2j or 2j + 1
  // of the dword of its column and clears the other two bytes.
  uint8_t high[2][32];
  int32_t upto[16];  // eight -1, then eight 0: upto + 8 - k selects the first k dwords

  Tabs2() {
    for (int i = 0; i < 32; i++) {
      for (int h = 0; h < 2; h++) high[h][i] = (i >> 1 & 1) == h ? 8 * (i & 1) + (i >> 2 & 3) * 2 + 1 : 128;
      upto[i & 15] = -!(i & 8);
    }
  }
} T2;

// Puts two 256-bit vectors into one 512-bit value, a in the low half.
static XCH_FI I join(Y a, Y b) { return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1); }

#ifdef S128_SSE2
#include "xch_sse2.h"
#else
// Sums for 16 columns, held as two vectors of eight dwords (index h = half). Index s is the chain: 0 = A, 1 = B. Each
// dword of a column holds four bytes, one for each of the four rows handled by a call of rows().
struct Tile {
  // xy, zc, n: coordinate words and constant term of the columns. a, b: biased position bytes in A and B. c[h]: 0, 1 =
  // steps of the couples counted in A, in B; 2, 3 = number of couples counted in B, in A.
  Y xy[2][2], zc[2][2], n[2][2], a[2], b[2], c[2][4];

  // Loads columns 16 t .. 16 t + 15 from the rows w.q and clears the sums.
  XCH_FI void load(const Work& w, int t) {
    for (int h = 0; h < 2; h++) {
      const int at = 16 * t + 8 * h;
      for (int s = 0; s < 2; s++) {
        const int sh = s ? w.shb : w.sha;
        const Y u = cnt::d32(1 << (16 + sh)), z = cnt::ld(w.q[2 * s + 1] + at);
        xy[s][h] = cnt::ld(w.q[2 * s] + at);
        zc[s][h] = _mm256_blend_epi16(z, u, 0xaa);  // low word z, high word 1 << sh
        // high word of z times 1 << sh, plus cpl::below(sh)
        n[s][h] = _mm256_add_epi32(_mm256_madd_epi16(z, u), cnt::d32(cpl::below(sh)));
      }
      // The bias SEP - 1 - 128 lets rows() test the separation along the chain with one signed byte comparison.
      const Y x = _mm256_add_epi8(cnt::ld(w.q[4] + at), cnt::b8(SEP - 1 - 128));
      a[h] = _mm256_shuffle_epi8(x, cnt::ld(TB.ca));
      b[h] = _mm256_shuffle_epi8(x, cnt::ld(TB.cb));
      for (int i = 0; i < 4; i++) c[h][i] = _mm256_setzero_si256();
    }
  }

  // Adds the couples of the 16 columns with the pairs (rows) r .. r + 3. With SIGN each row is weighted by its signed
  // byte in w.sg and the steps are summed in words; without it steps and counts are summed in unsigned bytes.
  template <bool SIGN> XCH_FI void rows(const Work& w, size_t r) {
    using cnt::ld;
    using cnt::d32;
    using cnt::b8;
    const cnt::Roots root;
    Y x[2][2];
    // Broadcasts the four bytes of rows r .. r + 3 of a byte array to every dword.
    auto four = [&](const void* p) {
      int v;
      memcpy(&v, (const char*)p + r, 4);
      return d32(v);
    };
    for (int s = 0; s < 2; s++) {
      Y y[2][2];
      const int32_t* p = w.q[2 * s] + r;
      for (int j = 0; j < 2; j++, p += 2)
        for (int h = 0; h < 2; h++) {
          // The 32-bit distance term of the eight columns with row i, as a sum of word products and the constant n.
          auto d = [&](int i) __attribute__((always_inline)) {
            return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(xy[s][h], d32(p[i])), n[s][h]),
                                    _mm256_madd_epi16(zc[s][h], d32(p[ST + i])));
          };
          // Saturate two rows to words and keep the high bytes, each at the place of its row in the dword of its
          // column.
          y[h][j] = _mm256_shuffle_epi8(_mm256_packs_epi32(d(0), d(1)), ld(T2.high[j]));
        }
      // distance bytes of four rows by eight columns
      for (int h = 0; h < 2; h++) x[s][h] = root.of(_mm256_or_si256(y[h][0], y[h][1]));
    }
    const Y sa = four(w.sa), sb = four(w.sb), sg = four(w.sg), wide = b8(2 * SEP - 2 - 128);
    for (int h = 0; h < 2; h++) {
      Y* const z = c[h];
      // o: steps of each couple, looked up in tri::T2.kept from the difference of its two distance bytes. in:
      // cnt::OUTSIDE where the position bytes differ by SEP or more in both chains, else 0. ka, kb: the couples whose
      // distance byte in A, in B is greater than in; only these are counted.
      const Y o = _mm256_shuffle_epi8(
                  ld(tri::T2.kept),
                  _mm256_min_epi8(_mm256_add_epi8(_mm256_abs_epi8(_mm256_sub_epi8(x[0][h], x[1][h])), ld(tri::T2.lift)),
                                  ld(tri::T2.most))),
              in = _mm256_and_si256(_mm256_and_si256(_mm256_cmpgt_epi8(_mm256_sub_epi8(a[h], sa), wide),
                                                     _mm256_cmpgt_epi8(_mm256_sub_epi8(b[h], sb), wide)),
                                    b8(cnt::OUTSIDE)),
              ka = _mm256_cmpgt_epi8(x[0][h], in), kb = _mm256_cmpgt_epi8(x[1][h], in);
      if (SIGN) {
        // maddubs adds the signed steps of two neighbouring rows into a word; the counts stay signed bytes.
        const Y u = _mm256_and_si256(ka, sg), v = _mm256_and_si256(kb, sg);
        z[0] = _mm256_add_epi16(z[0], _mm256_maddubs_epi16(o, u));
        z[1] = _mm256_add_epi16(z[1], _mm256_maddubs_epi16(o, v));
        z[2] = _mm256_add_epi8(z[2], v);
        z[3] = _mm256_add_epi8(z[3], u);
      } else {
        // Steps saturate at 255. Subtracting the mask (-1) adds one to a count.
        z[0] = _mm256_adds_epu8(z[0], _mm256_and_si256(o, ka));
        z[1] = _mm256_adds_epu8(z[1], _mm256_and_si256(o, kb));
        z[2] = _mm256_sub_epi8(z[2], kb);
        z[3] = _mm256_sub_epi8(z[3], ka);
      }
    }
  }

  // For each of the 16 columns one dword: the sum of c[.][i] plus the sum of c[.][i + 1] shifted left by 16. words()
  // turns a vector of sums into 16-bit words.
  template <class F> XCH_FI I both(int i, F words) {
    auto of = [&](int h) {
      return _mm256_add_epi32(_mm256_madd_epi16(words(c[h][i]), cnt::w16(1)),
                              _mm256_slli_epi32(_mm256_madd_epi16(words(c[h][i + 1]), cnt::w16(1)), 16));
    };
    return join(of(0), of(1));
  }

  // both() for sums held in bytes, read as signed bytes with SIGN and as unsigned bytes without.
  template <bool SIGN> XCH_FI I sum(int i) {
    return both(i,
                [](Y x) { return SIGN ? _mm256_maddubs_epi16(cnt::b8(1), x) : _mm256_maddubs_epi16(x, cnt::b8(1)); });
  }

  // both() for the steps of rows<true>, which already are words.
  XCH_FI I signs() {
    return both(0, [](Y x) { return x; });
  }
};
#endif

// Copies the first m dwords of five rows to w.q[0..4] from column x on; from(k, t) gives eight dwords of row k from
// dword t. What lies behind the m dwords keeps its value, but whole vectors are read and written back there.
template <class F> static XCH_FI void lay(Work& w, size_t x, size_t m, F from) {
  for (size_t t = 0; t < m; t += 8) {
    const Y in = cnt::ldu(T2.upto + 8 - std::min<size_t>(m - t, 8));  // mask of the dwords that are still within m
    for (int k = 0; k < 5; k++) cnt::stu(w.q[k] + x + t, cnt::pick(cnt::ldu(w.q[k] + x + t), from(k, t), in));
  }
}

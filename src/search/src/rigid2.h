// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// rigid2.h: part of struct Rigid (lean_rigid.h): lay() and test() on 256-bit vectors. They give the same runs as the
// wide form.
// Sixteen rows are tested together. lay() cuts the blocks of the rows into cells of eight consecutive aligned pairs and
// writes the cells of a block four at a time. test() superposes every cell under the rigid fit of its row and gets one
// bit a pair: near enough or not. The bits of all cells form one string.
// A pair is kept if it lies in a run of at least four passing pairs of one block. The runs are read off the places
// where the string of kept bits changes, one byte (one cell) at a time.
// Lanes, words, bit positions and coordinate units follow fit16.h.

typedef v8::Y Y;  // 256-bit integer vector

// The blocks of up to 16 rows, cut into cells of eight consecutive pairs. By cell: ab = index from base of the first
// residue in A and in B (interleaved); d = the same positions within the chains, a | b << 16; r = row; in = one bit for
// each pair that the cell really holds. By row: mid = index from base of the middle pair in A and in B; first = first
// cell (first[j + 1] ends row j).
struct alignas(64) Set {
  uint32_t ab[2 * CE], d[CE], mid[2][16], first[32];
  uint8_t r[CE], in[CE];
  int n;  // cells in use
};

Set set[2];  // test() of one set prefetches the residues of the other
const fit16::Res* base;  // residues (8 bytes each) that all places index
uint64_t bar;  // upper 32 bits: largest squared distance that passes
// T: by row, the fit as words of four int16: the three columns of the rotation (Q15), minus the middle pair of A, the
// middle pair of B plus the shift. S: one bit a pair, a byte a cell; set where the string of kept pairs changes.
alignas(64) uint64_t T[5][16], S[CE / 8];

// from[j]: first run of row j; kept[j]: pairs in the runs before row j; sum[k]: pairs in the runs before run k.
uint32_t from[32], kept[32], sum[RUNS];

// was[c]: changes of the bit string before cell c; at2: the bit positions (8 * cell + bit) of the changes, alternately
// the start of a run and the place behind its end.
uint16_t was[CE], at2[2 * RUNS];

// ok: by cell, the bits of the pairs that are near enough (lane order, see test()); of: by block, its row.
alignas(64) uint8_t ok[CE] = {}, of[BL];
Blk out[RUNS];  // the runs as blocks, positions within the chains

// Turns pointers to fit16::Res, given lane by lane as low and high 32-bit halves, into indices from base.
VI place(VI lo, VI hi) const { return sub(_mm512_shrdi_epi32(lo, hi, 3), vi(int((uint64_t)base >> 3))); }

// Cuts the blocks of m rows (16 at most) into the cells of s. q holds columns with one row a lane: QA, QB = index from
// base of residue 0 of chains A and B; QO, QO + 1 = low and high half of the pointer to the blocks; QN = number of
// blocks (low 16 bits).
__attribute__((noinline)) void lay(Set& s, uint32_t* const* q, int m) {
  using v8::st, v8::all, v8::nil, v8::bc;
  alignas(32) uint64_t AB[16];
  const char* src[16];
  int nb = 0, p = 0;
  // AB[j] = QA[j] | QB[j] << 32. The permutation undoes the 128-bit lane order of the unpack instructions.
  V8_ALL (h, 2) {
    const Y a = _mm256_permute4x64_epi64(v8::ld(q[QA] + 8 * h), 0xd8),
            b = _mm256_permute4x64_epi64(v8::ld(q[QB] + 8 * h), 0xd8);
    st(AB + 8 * h, _mm256_unpacklo_epi32(a, b));
    st(AB + 8 * h + 4, _mm256_unpackhi_epi32(a, b));
  }
  __m128i row = _mm_setzero_si128();
  // By row: the middle pair of the middle block, and the row number of each of its blocks in of[]. Blocks are numbered
  // through all rows; src[j] is shifted so that src[row] + 6 * i is block i.
  for (int j = 0; j < 16; j++, row = _mm_sub_epi8(row, _mm_set1_epi8(-1))) {
    const Blk* b = (const Blk*)(q[QO][j] | (uint64_t)q[QO + 1][j] << 32);
    const int n = j < m ? q[QN][j] & 0xffff : 0;
    const Blk& x = b[n >> 1];
    s.mid[0][j] = q[QA][j] + x.a + (x.n >> 1);
    s.mid[1][j] = q[QB][j] + x.b + (x.n >> 1);
    src[j] = (const char*)(b - nb);
    for (int k = 0;; k += 16) {
      _mm_storeu_si128((__m128i*)(of + nb + k), row);
      if (__builtin_expect(k + 16 >= n, 1)) break;
    }
    nb += n;
  }
  // wide spreads a and b of a block to 32 bits, four times over; step and step2 add 0, 8, 16, 24 pairs for the four
  // cells.
  const Y wide = _mm256_setr_epi8(0, 1, -1, -1, 2, 3, -1, -1, 0, 1, -1, -1, 2, 3, -1, -1, 0, 1, -1, -1, 2, 3, -1, -1, 0,
                                  1, -1, -1, 2, 3, -1, -1),
          step = _mm256_setr_epi32(0, 0, 8, 8, 16, 16, 24, 24);
  const __m128i step2 = _mm_setr_epi32(0, 0x80008, 0x100010, 0x180018);
  s.first[0] = 0;
  // IN[n]: the n lowest bits set, that is the `in` bytes of four cells that together hold n pairs.
  static constexpr auto IN = [] {
    std::array<uint32_t, 33> a{};
    for (int n = 0; n <= 32; n++) a[n] = (1ull << n) - 1;
    return a;
  }();
  for (int i = 0; i < nb; i++) {
    const int r = of[i];
    const char* b = src[r] + 6 * i;
    const Y x = bc(b);
    uint16_t w;
    memcpy(&w, b + 4, 2);
    int n = w;
    const uint32_t r4 = r * 0x01010101u;
    Y u = v8::add(v8::add(_mm256_shuffle_epi8(x, wide), step), _mm256_set1_epi64x(AB[r]));
    __m128i v = _mm_add_epi32(_mm256_castsi256_si128(x), step2);
    // Four cells a turn. What is written behind the cells of this block is overwritten by the next block or by the
    // padding below.
    for (int c = p;; c += 4, n -= 32, u = v8::add(u, all(32)), v = _mm_add_epi32(v, _mm_set1_epi32(0x200020))) {
      st(s.ab + 2 * c, u);
      _mm_storeu_si128((__m128i*)(s.d + c), v);
      memcpy(s.r + c, &r4, 4);
      memcpy(s.in + c, &IN[std::min(n, 32)], 4);
      if (__builtin_expect(n < 32, 1)) break;
    }
    // A block of w pairs takes w / 8 + 1 cells, so at least one zero bit of `in` follows its last pair and no run
    // passes from one block into the next.
    s.first[r + 1] = p += (w >> 3) + 1;
  }
  for (int j = m + 1; j <= 16; j++) s.first[j] = p;
  s.n = p;
  // test() reads past the last cell in whole vectors: the cells there hold no pairs.
  st(s.ab + 2 * p, nil());
  st(s.r + p, nil());
  st(s.in + p, nil());
  st(s.in + p + 32, nil());
}

// Tests all pairs of s under the rigid fit of their row (q[QP] to q[QP + 4], one row a lane) and keeps those in runs of
// at least four pairs within the distance of bar. Result: out, sum, from, kept. Meanwhile it prefetches the residues
// that the set `next` will read.
__attribute__((noinline)) void test(const Set& s, uint32_t* const* q, const Set& next) {
  using v8::st, v8::all, v8::nil, v8::both, v8::any, v8::most, v8::least, v8::same, v8::bits, v8::by;
  const fit16::Res* const at = base;
  const int n = s.n;
  for (int j = 0; j < 16; j++) line_ahead(at + next.mid[0][j]), line_ahead(at + next.mid[1][j]);
  // Step 1: the table T. The lanes u, v, w hold the first two rows of the rotation as six int16 (Q15); the shift is the
  // upper half of t0 and both halves of t1.
  V8_ALL (h, 2) {
    auto of = [&](int g) { return _mm256_permute4x64_epi64(v8::ld(q[QP + g] + 8 * h), 0xd8); };
    const Y t0 = of(0), t1 = of(1), u = of(2), v = of(3), w = of(4);
    auto mix = [](Y a, Y b) { return _mm256_blend_epi16(a, b, 0xaa); };
    auto up = [](Y a) { return _mm256_slli_epi32(a, 16); };
    auto dn = [](Y a) { return _mm256_srli_epi32(a, 16); };
    // One component of the third row, the cross product of the first two: a.lo * b.lo - a.hi * b.hi, rounded back to
    // Q15 and limited to +-32767.
    auto cross = [](Y a, Y b) {
      return both(
          least(most(_mm256_srai_epi32(
                         v8::add(_mm256_madd_epi16(a, _mm256_sign_epi16(b, all(0xffff0001))), all(1 << 14)), 15),
                     all(-32767)),
                all(32767)),
          all(0xffff));
    };
    // lo, hi: the first two and the third int16 of each column of the rotation (0 to 2) and of the shift (3).
    const Y lo[4] = {mix(u, v), mix(dn(u), up(w)), mix(v, w), mix(dn(t0), up(t1))},
            hi[4] = {cross(mix(dn(u), up(v)), mix(dn(w), up(w))), cross(mix(v, up(u)), mix(dn(v), w)),
                     cross(u, mix(w, v)), dn(t1)};
    V8_ALL (g, 2) {
      auto zip = [&](int k) { return g ? _mm256_unpackhi_epi32(lo[k], hi[k]) : _mm256_unpacklo_epi32(lo[k], hi[k]); };
      auto mid = [&](int k) {
        auto x = [&](int i) {
          long long z;
          memcpy(&z, at + s.mid[k][8 * h + 4 * g + i], 8);
          return z;
        };
        return _mm256_setr_epi64x(x(0), x(1), x(2), x(3));
      };
      V8_ALL (k, 3) st(T[k] + 8 * h + 4 * g, zip(k));
      st(T[3] + 8 * h + 4 * g, _mm256_sub_epi16(nil(), mid(0)));
      st(T[4] + 8 * h + 4 * g, _mm256_add_epi16(mid(1), zip(3)));
    }
  }
  // Step 2: by cell, rotate the eight residues of A about the middle pair, subtract those of B and compare the squared
  // distance with the threshold.
  {
    // Shuffle mask that repeats coordinate k of each residue over the four words of that residue.
    auto word = [](int k) {
      return _mm256_add_epi8(
          _mm256_setr_epi64x(0x0100010001000100, 0x0908090809080908, 0x0100010001000100, 0x0908090809080908),
          _mm256_set1_epi8(2 * k));
    };
    const Y X = word(0), W = word(1), Z = word(2), low = all(0xffff), top = all(bar >> 32);
    // Prefetches the 64 bytes of a cell, which may lie in two cache lines.
    auto ask = [&](uint32_t i) {
      line_ahead(at + i);
      line_ahead((const char*)(at + i) + 63);
    };
    for (int i = 0; i < n; i += 2)
      V8_ALL (g, 2) {
        const int k = i + g;
        const uint64_t* t = T[0] + s.r[k];
        auto of = [&](int g) { return _mm256_set1_epi64x(t[16 * g]); };
        ask(next.ab[2 * k]);
        ask(next.ab[2 * k + 1]);
        const fit16::Res *pa = at + s.ab[2 * k], *pb = at + s.ab[2 * k + 1];
        const Y x = of(0), y = of(1), z = of(2), ma = of(3), mb = of(4);
        // Four pairs from pair h on: rotation * (a - middle of A) + middle of B + shift - b, four int16 a pair; the
        // fourth word means nothing.
        auto half = [&](int h) __attribute__((always_inline)) {
          const Y a = _mm256_add_epi16(ma, v8::ld(pa + h));
          return _mm256_castsi256_ps(
              _mm256_add_epi16(_mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_shuffle_epi8(a, X), x),
                                                _mm256_mulhrs_epi16(_mm256_shuffle_epi8(a, W), y)),
                               _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_shuffle_epi8(a, Z), z),
                                                _mm256_sub_epi16(mb, v8::ld(pb + h)))));
        };
        const __m256 lo = half(0), hi = half(4);
        // u = the (x, y) words of the eight pairs, v = their z words with the fourth word masked out; d = squared
        // distance.
        const Y u = _mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0x88)),
                v = both(low, _mm256_castps_si256(_mm256_shuffle_ps(lo, hi, 0xdd))),
                d = v8::add(_mm256_madd_epi16(u, u), _mm256_madd_epi16(v, v));
        ok[k] = bits(same(_mm256_min_epu32(d, top), d));  // bits stand for pairs 0 1 4 5 2 3 6 7
      }
    for (int k = 2 * n; k < 2 * next.n; k++) ask(next.ab[k]);  // cells of next beyond the number of this set
  }
  // The bits of 32 cells from c on in the order of the pairs (bits 2, 3 change places with 4, 5 in each byte), without
  // the bits behind the end of a block.
  auto good = [&](int c) {
    const Y x = v8::ld(ok + c), t = both(_mm256_xor_si256(x, _mm256_srli_epi64(x, 2)), _mm256_set1_epi8(12));
    return both(_mm256_xor_si256(_mm256_xor_si256(x, t), _mm256_slli_epi64(t, 2)), v8::ld(s.in + c));
  };
  // on, back: the vector moved by one 64-bit word towards the next or the previous vector; dn, up use them to shift the
  // whole bit string by k places across word borders.
  auto on = [](Y a, Y b) { return _mm256_alignr_epi8(_mm256_permute2x128_si256(a, b, 0x21), a, 8); };
  auto back = [](Y a, Y b) { return _mm256_alignr_epi8(b, _mm256_permute2x128_si256(a, b, 0x21), 8); };
  auto dn = [](Y x, Y next, int k) { return any(_mm256_srli_epi64(x, k), _mm256_slli_epi64(next, 64 - k)); };
  auto up = [](Y x, Y was, int k) { return any(_mm256_slli_epi64(x, k), _mm256_srli_epi64(was, 64 - k)); };
  // Step 3: y = four passing pairs start here; z = the pair lies in such a run; S = z xor z moved up by one, set at the
  // start of each run and just behind its end.
  Y x = good(0), y0 = nil(), z0 = y0;
  for (int c = 0; c <= n; c += 32) {
    const Y x1 = good(c + 32), xn = on(x, x1), y = both(both(x, dn(x, xn, 1)), both(dn(x, xn, 2), dn(x, xn, 3))),
            yp = back(y0, y), z = any(any(y, up(y, yp, 1)), any(up(y, yp, 2), up(y, yp, 3)));
    st(S + c / 8, _mm256_xor_si256(z, up(z, back(z0, z), 1)));
    x = x1;
    y0 = y;
    z0 = z;
  }
  // AT[m]: the positions of the set bits of byte m as 16-bit words. A byte holds at most four changes, as a run is at
  // least four pairs long.
  alignas(64) static constexpr auto AT = [] {
    std::array<uint64_t, 256> a{};
    for (int m = 0; m < 256; m++)
      for (int i = 0, n = 0; i < 8 && n < 4; i++)
        if (m >> i & 1) a[m] |= (uint64_t)i << 16 * n++;
    return a;
  }();
  // Step 4: the positions of all changes go to at2, a byte of S at a time; c8 holds 8 * cell in each of its four words.
  uint64_t nt = 0, c8 = 0;
  for (int c = 0; c <= n; c += 8)
    V8_ALL (i, 8) {
      const unsigned b = ((const uint8_t*)S)[c + i];
      const uint64_t v = AT[b] + c8;
      memcpy(at2 + nt, &v, 8);
      was[c + i] = nt;
      nt += __builtin_popcount(b);
      c8 += 0x0008000800080008;
    }
  const int ns = nt >> 1;  // number of runs
  Y tot = nil();
  memset(at2 + nt, 0, 32);
  sum[0] = 0;
  // Packs two (a | b << 16, length) pairs of 32-bit words into two records Blk of six bytes.
  const Y six = _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 8, 9, 10, 11,
                                 12, 13, -1, -1, -1, -1);
  // Step 5: eight runs a turn become blocks: position of the cell within the chains plus the offset of the start in its
  // cell, length = end - start. Each store of 16 bytes holds two blocks; the next one overwrites the four spare bytes.
  for (int k = 0; k < ns; k += 8) {
    const uint16_t* p = at2 + 2 * k;
    auto d = [&](int i) { return (int)s.d[p[2 * i] >> 3]; };
    const Y v = v8::ld(p), low = both(v, all(7)), c = v8::sub(_mm256_srli_epi32(v, 16), both(v, all(0xffff))),
            ab = v8::add(_mm256_setr_epi32(d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7)),
                         any(low, _mm256_slli_epi32(low, 16))),
            lo = _mm256_shuffle_epi8(_mm256_unpacklo_epi32(ab, c), six),
            hi = _mm256_shuffle_epi8(_mm256_unpackhi_epi32(ab, c), six);
    auto put = [&](int i, __m128i x) { _mm_storeu_si128((__m128i*)(out + k + i), x); };
    put(0, _mm256_castsi256_si128(lo));
    put(2, _mm256_castsi256_si128(hi));
    put(4, _mm256_extracti128_si256(lo, 1));
    put(6, _mm256_extracti128_si256(hi, 1));
    // Running sum of the lengths over the eight lanes, on top of the total so far (tot, lane 7 of the last turn).
    Y t = v8::add(c, _mm256_slli_si256(c, 4));
    t = v8::add(t, _mm256_slli_si256(t, 8));
    t = v8::add(t, _mm256_shuffle_epi32(_mm256_permute2x128_si256(t, t, 8), 0xff));
    st(sum + k + 1, t = v8::add(t, tot));
    tot = by(t, all(7));
  }
  // A row starts outside any run, so half the changes before its first cell is the number of its first run.
  for (int j = 0; j <= 16; j++) kept[j] = sum[from[j] = was[s.first[j]] >> 1];
}

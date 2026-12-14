// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// gath2.h: part of gath.h: gather() on vectors of 256 bits, eight aligned pairs a step. It gives the same numbers for
// all pairs of the line.
// The pairs of all blocks that are long enough are laid side by side and numbered from 0. Many words hold a number
// twice, or one number for each chain, in their two halves of 16 bits (A low, B high), so that one 32-bit operation
// serves both chains.

// Constant tables of bytes for gather().
static const struct alignas(64) Ramp {
  // by[e][i] = clamp(i - 32 + SEP, 0, e): a ramp that rises by one a pair towards a later block and is limited by the
  // gap e before that block. gather() reads sixteen bytes of a row, from a column that says how far the block is.
  uint8_t by[SEP][64];
  // way[f][l], f = bit mask of the block starts among eight successive pairs: in the low bits the number of blocks
  // begun up to pair l; bit 7 is set if no block starts behind l, that is, if l lies in the last block of the eight.
  int8_t way[256][8];

  Ramp() {
    for (int e = 0; e < SEP; e++)
      for (int i = 0; i < 64; i++) by[e][i] = std::clamp(i - 32 + SEP, 0, e);
    for (int f = 0; f < 256; f++)
      for (int l = 0; l < 8; l++) way[f][l] = __builtin_popcount(f & (2 << l) - 1) | (f >> l > 1 ? 0 : 128);
  }
} RAMP;

// Lists the blocks of at least MINB pairs. For block j, g.to[j] is the number of its first pair (in both halves) and
// g.pad[16 + j] is (a | b << 16) less that word, so that number + offset gives the residues. Returns the count of pairs
// in both halves. CLIP: blocks are cut so that the count stays within CAP, and each cut is noted.
template <bool CLIP> static inline uint64_t blocks(const Blk* b, const Blk* end, Work& g, size_t& j) {
  uint64_t m = 0;
  for (; b != end; b++) {
    uint32_t ab, n = b->n;
    memcpy(&ab, b, 4);  // a in the low half, b in the high half
    if (CLIP && n > CAP - (m & 0xffff))
      n = CAP - (m & 0xffff), limit_note("room", "% blocks lay beyond the pairs that gath.h counts");
    if (__builtin_expect(n >= MINB, 1)) g.pad[16 + j] = ab - m, g.to[j++] = m, m += n * 0x10001;
  }
  return m;
}

// Lays the pairs of the blocks blk[0..nb) that have at least MINB pairs side by side. For each pair g.ab gets residue
// of A | residue of B << 16, w.p[0..3] the packed coordinates (A.xy, A.zw, B.xy, B.zw), and w.back a byte that is not
// zero only near the end of a block. g.first and g.run are bit masks over the pairs. Returns the number of pairs, at
// most CAP, and leaves it in w.m.
static inline int gather(const cpl::Pts& A, const cpl::Pts& B, const Blk* blk, int nb, cnt::Work& w, Work& g) {
  using cnt::Y;
  using cnt::ld;
  using cnt::st;
  using cnt::ldu;
  using cnt::stu;
  using cnt::d32;
  using cnt::w16;
  using cnt::pick;
  if (!nb) return w.m = 0;
  uint32_t *const d = g.pad + 16, *const s = g.to;  // by block: offset to the residues; number of first pair
  size_t j = 0;
  // The pass without clipping runs only if it can write no more than CAP / MINB entries; if there are more blocks, or
  // the pairs come near CAP, the clipping pass does the work.
  uint64_t all = nb <= CAP / MINB ? blocks<false>(blk, blk + nb, g, j) : ~0ull;
  if (__builtin_expect(all > (CAP - MINB) * 0x10001ull, 0)) j = 0, all = blocks<true>(blk, blk + nb, g, j);
  const uint32_t mm = all, m = mm & 0xffff;  // mm: count of pairs in both halves; m: the count
  // Entries behind the last block: the same offset (a gap of 0, whose ramp is all zero) and the end of the list.
  stu(d + j, d32(*(d + j - 1)));
  stu(s + j, d32(mm));
  const size_t W = m >> 6;  // index of the last 64-bit word of the masks
  const Y zero = _mm256_setzero_si256();
  for (size_t i = 0; i < W + 2; i += 4) stu(v8::loop(g.first + i), zero);
  for (size_t i = 0; i <= W; i++) {
    int8_t* p = v8::loop(w.back + 64 * i);
    st(p, zero);
    st(p + 32, zero);
  }
  // Eight blocks a step. For the last sixteen pairs of a block: the offsets into RAMP.by of the ramps of the next three
  // blocks (g.by[0]: first and second, low half of g.by[1]: third), and in the high half of g.by[1] the number of the
  // pair at which the block ends. u, v, y hold the gaps to these blocks, in A (low) and in B (high).
  for (size_t k = 0; k < j; k += 8) {
    const Y x = ldu(d + k), e = ldu(s + k + 1), u = _mm256_sub_epi32(ldu(d + k + 1), x),
            v = _mm256_sub_epi32(ldu(d + k + 2), x), y = _mm256_sub_epi32(ldu(d + k + 3), x), top = w16(SEP - 1),
            far = w16(16);
    // Row = the gap, at most SEP - 1 (64 bytes a row); column = 16 less the pairs between the end e of this block and
    // the start `to` of the later one, not under 0.
    auto at = [&](Y gap, Y to) __attribute__((always_inline)) {
      return _mm256_add_epi16(_mm256_slli_epi16(_mm256_min_epu16(gap, top), 6),
                              _mm256_subs_epu16(far, _mm256_sub_epi16(to, e)));
    };
    // The gap that counts is the smaller of those in A and in B.
    stu(g.by[0] + k, at(_mm256_min_epu16(_mm256_blend_epi16(u, v, 0xaa),
                                         _mm256_blend_epi16(_mm256_srli_epi32(u, 16), _mm256_slli_epi32(v, 16), 0xaa)),
                        _mm256_blend_epi16(e, ldu(s + k + 2), 0xaa)));
    stu(g.by[1] + k, _mm256_blend_epi16(at(_mm256_min_epu16(y, _mm256_srli_epi32(y, 16)), ldu(s + k + 3)), e, 0xaa));
  }
  // From the last block to the first: a store of sixteen bytes may reach before the start of a short block, and the
  // store of the block before it then overwrites that part.
  for (size_t k = j; k--;) {
    const uint16_t *u = (const uint16_t*)(g.by[0] + k), *v = (const uint16_t*)(g.by[1] + k);
    auto by = [](size_t o) { return _mm_loadu_si128((const __m128i*)(RAMP.by[0] + o)); };
    // w.back of the last sixteen pairs of the block: byte by byte the largest of the three ramps.
    _mm_storeu_si128((__m128i*)(w.back + v[1] - 16), _mm_max_epu8(_mm_max_epu8(by(u[0]), by(u[1])), by(v[0])));
    const uint32_t p = s[k];
    // Marks the start of the block: the high half of p gives the word (>> 16, >> 6), the low half the bit.
    g.first[p >> 22] |= 1ull << (p & 63);
  }
  const int32_t* const of[4] = {A.xy, A.zw, B.xy, B.zw};
  const uint8_t* f = (const uint8_t*)g.first;
  const uint32_t* at = d - 1;  // at[0]: offset of the block that runs into the eight pairs
  // numbers of the eight pairs, in both halves
  Y x = _mm256_setr_epi32(0, 0x10001, 0x20002, 0x30003, 0x40004, 0x50005, 0x60006, 0x70007);
  // Eight pairs a step. The coordinates are read as eight successive residues along the block of the first pair and
  // eight along the block of the last pair; the sign of k picks the lanes that belong to the latter.
  for (size_t p = 0; p < m; p += 8, x = _mm256_add_epi32(x, d32(0x80008))) {
    const size_t z = *f++, y = z >> 1;  // z: block starts among these pairs; y: behind the first
    const Y k = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i*)RAMP.way[z]));
    // Each lane takes the offset of its own block (the permutation reads the low three bits of k alone).
    st(g.ab + p, _mm256_add_epi32(x, _mm256_permutevar8x32_epi32(ldu(at), k)));
    at += __builtin_popcountll(z);
    const uint16_t* u = (const uint16_t*)v8::loop(g.ab + p);
    auto word = [&](long i) -> size_t {
      uint16_t r;
      memcpy(&r, u + i, 2);
      return r;
    };
    // residues in A and B of the first and of the last pair
    const size_t lo[2] = {word(0), word(1)}, hi[2] = {word(14), word(15)};
    // Two starts behind the first pair: a third block lies in between. It is read along its own residues, from its
    // first lane i, and taken where the count of blocks begun is odd. No more than three blocks are handled.
    if (__builtin_expect(y & y - 1, 0)) {
      const long i = __builtin_ctzll(z);
      const size_t in[2] = {word(2 * i) - i, word(2 * i + 1) - i};
      const Y one = _mm256_srai_epi32(_mm256_slli_epi32(k, 31), 31);
      for (int h = 0; h < 4; h++)
        st(w.p[h] + p,
           pick(pick(ldu(of[h] + lo[h >> 1]), ldu(of[h] + in[h >> 1]), one), ldu(of[h] + hi[h >> 1] - 7), k));
    } else
      for (int h = 0; h < 4; h++) st(w.p[h] + p, pick(ldu(of[h] + lo[h >> 1]), ldu(of[h] + hi[h >> 1] - 7), k));
  }
  g.first[W] |= 1ull << (m & 63);  // the end of the list counts as a start
  uint64_t was = 0;
  // g.run: bit p is set if no block starts at p, p - 1 or p - 2, so that pairs p - 3 to p lie in one block; `was`
  // carries the top bits of the word before.
  for (size_t i = 0; i <= W; i++) {
    const uint64_t f = g.first[i];
    g.run[i] = ~(f | f << 1 | f << 2 | was >> 63 | was >> 62);
    was = f;
  }
  for (int k = 0; k < 4; k++)
    for (int i = 0; i < 16; i += 8) stu(w.p[k] + m + i, d32(k & 1 ? TB.far : 0));  // sixteen spare pairs, far from all
  w.m = m;
  // The fixed-point shifts of the two chains, and constants that follow from them.
  w.sha = A.sh;
  w.shb = B.sh;
  w.unit[0] = 1 << (16 + A.sh);
  w.unit[1] = 1 << (16 + B.sh);
  w.unit[2] = cpl::below(A.sh);
  w.unit[3] = cpl::below(B.sh);
  return m;
}

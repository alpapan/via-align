// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// walk2.h: the form of compose() for 256-bit vectors, a part of lean_walk.h; it gives the same lines as the wide form.
// compose() is the core of the walk, the transitive alignment of two chains through a third one. Two lines that share a
// chain are intersected on that chain, and each overlap of two blocks gives a block between the other two chains.
// Sixteen blocks of one line lie in the 16-bit lanes of a vector and are compared with each block of the other line.
// Blocks rise in both chains, so the lanes that a block overlaps are consecutive.

// Composes n (at most 16) paths. For path k the lines T[e1[k]] and T[e2[k]], which share a third chain, give the blocks
// between their other chains (Blk::a: the chain of e1, Blk::b: that of e2). An Edge has its blocks (Blk, 6 bytes) at w
// and their number in bits 16-27 of info; bit 31 set: the shared chain is the b side of the blocks. The new blocks are
// appended to RAW; l gets the records of the non-empty paths, whose number is returned. e1 and e2 must hold 32 valid
// entries: those from 16 on are only prefetched.
int compose(const Edge* T, const int32_t* e1, const int32_t* e2, int n, Lines& l) {
  using v8::Y;
  using v8::ld;
  using v8::st;
  using v8::both;
  using v8::halves;

  // Up to sixteen blocks of one line, a 16-bit lane each, and the blocks of the other line to compare with them. Only
  // lanes 0-15 are filled; the arrays are 32 wide so that an unaligned load from any lane up to 16 stays inside.
  struct alignas(32) Lot {
    uint16_t s[32], e[32], d[32];  // start, end on the shared chain; offset to the other chain
    const char *p, *end;  // the blocks of the other line, [p, end)
    uint32_t f, swap, k;  // f: field of p on the shared chain (0 a, 1 b); swapped; path
  };

  // Byte shuffles. in[k]: after the blends, puts field k of eight Blk per 128-bit half in block order; out[k]: the
  // inverse; one[k]: copies field k of a single Blk to all lanes. upto: 16 words of ones, then 16 of zeros; a load at
  // upto + 16 - c gives a mask of the first c lanes.
  alignas(32) static constexpr struct Tab {
    uint8_t in[3][32], out[3][32], one[3][32];
    uint16_t upto[32];

    constexpr Tab() : in(), out(), one(), upto() {
      for (int k = 0; k < 3; k++)
        for (int i = 0; i < 32; i++) {
          const int at = (i / 2 % 8 * 3 + k) % 8;
          in[k][i] = 2 * at + i % 2;
          out[k][2 * at + i % 2 + i / 16 * 16] = i % 16;
          one[k][i] = 2 * k + i % 2;
        }
      for (int i = 0; i < 16; i++) upto[i] = -1;
    }
  } tab;

  static Buf bf, bo;
  alignas(64) uint32_t r[6][16] = {}, at[17];  // r: result records by field; at[k], at[k+1]: blocks of path k
  int m = 0;
  size_t most = 32, lots = 0;  // most: room for composed blocks; lots: entries of L in use
  // Prefetches the cache lines behind the first one that hold the blocks of edge e.
  auto ahead = [&](int e) {
    const Edge& z = T[e];
    const long to = 6 * (z.info >> 16 & 0xfff);
    for (long at : {63L, std::min(to, 127L), to}) line_ahead((char*)z.w + at);
  };
  // The first cache line of the blocks of the sixteen paths that follow.
  for (int k = 16; k < 32; k++) line_ahead(T[e1[k]].w), line_ahead(T[e2[k]].w);
  for (int k = 0; k < n; k++) most += (T[e1[k]].info >> 16 & 0xfff) + (T[e2[k]].info >> 16 & 0xfff);
  Lot* const L = bf.get<Lot>(most / 16 + 16);
  // Three arrays of words for the composed blocks: place in the chain of e1, place in that of e2, length.
  uint16_t* const o[3] = {bo.get<uint16_t>(3 * (most += 16)), o[0] + most, o[1] + most};
  // Step 1: one line of every path is laid into lots of sixteen lanes.
  for (int k = 0; k < n; k++) {
    const Edge &u = T[e1[k]], &v = T[e2[k]];
    // q, the line that goes into the lanes, is the one with more blocks if both have at most 16, else the one with
    // fewer; p is the line that is taken block by block. swap = 1: p is the line of e2. The exchange is done by xor.
    const uint32_t na = u.info >> 16 & 0xfff, nb = v.info >> 16 & 0xfff, swap = (na > nb) ^ (std::max(na, nb) > 16),
                   x = -swap & (u.info ^ v.info), ip = u.info ^ x, iq = v.info ^ x;
    const uintptr_t w = -(uintptr_t)swap & ((uintptr_t)u.w ^ (uintptr_t)v.w);
    const char *p = (const char*)((uintptr_t)u.w ^ w), *q = (const char*)((uintptr_t)v.w ^ w),
               *end = p + 6 * (ip >> 16 & 0xfff);
    const Y flip = v8::all((int)iq >> 31);  // all ones: the shared chain is the b side of q
    ahead(e1[k + 16]);
    ahead(e2[k + 16]);
    for (int c = iq >> 16 & 0xfff;; q += 96) {
      Lot& z = L[lots++];
      // Eight blocks (48 bytes) per 128-bit half; with eight or fewer left the upper half repeats the lower one. Blends
      // and a shuffle gather each field: s = a, d = b - a, then start and end on the shared chain. Whole groups of
      // eight are read.
      const char* h = q + (c > 8 ? 48 : 0);
      const Y a = halves(q, h), b = halves(q + 16, h + 16), g = halves(q + 32, h + 32);
      const Y s = _mm256_shuffle_epi8(_mm256_blend_epi16(_mm256_blend_epi16(a, b, 0x92), g, 0x24), ld(tab.in[0])),
              d = _mm256_sub_epi16(
                  _mm256_shuffle_epi8(_mm256_blend_epi16(_mm256_blend_epi16(a, b, 0x24), g, 0x49), ld(tab.in[1])), s),
              from = _mm256_add_epi16(s, both(d, flip)),
              to = _mm256_add_epi16(
                  from,
                  _mm256_shuffle_epi8(_mm256_blend_epi16(_mm256_blend_epi16(a, b, 0x49), g, 0x92), ld(tab.in[2])));
      st(z.s, from);
      // lanes beyond the c blocks get end 0 and overlap nothing
      st(z.e, both(to, ld(tab.upto + 16 - std::min(c, 16))));
      // place in the other chain minus place in the shared one
      st(z.d, _mm256_sub_epi16(_mm256_xor_si256(d, flip), flip));
      z.p = p;
      z.end = end;
      z.f = ip >> 31;
      z.swap = swap;
      z.k = k;
      if (__builtin_expect((c -= 16) <= 0, 1)) break;
      // Both lines are long: each lot takes the blocks of p that begin before the end of its last lane, and the next
      // lot goes on from the last of these.
      const uint16_t* y = (const uint16_t*)p + z.f;
      const uint32_t last = z.e[15];
      while ((const char*)(y - z.f) < end && *y < last) y += 3;
      z.end = (const char*)(y - z.f);
      p = std::max(p, z.end - 6);
    }
  }
  size_t ns = 0;
  at[0] = 0;
  // Step 2: every block of p against the lanes of its lot. The mask k has two bits per overlapping lane, so its lowest
  // set bit is a byte offset and its bit count a number of bytes. Loads from the first such lane give the overlaps
  // packed; 16 words are stored, ns (in bytes) moves on by the overlaps alone, and the next store overwrites the rest.
  for (const Lot* z = L; z < L + lots; z++) {
    const Y s = ld(z->s), e = ld(z->e), mid = ld(tab.one[z->f]), far = ld(tab.one[z->f ^ 1]), len = ld(tab.one[2]);
    char *a = (char*)o[z->swap], *b = (char*)o[z->swap ^ 1], *c = (char*)o[2];
    for (const char *p = z->p, *end = z->end; p < end; p += 6) {
      long long w;
      memcpy(&w, p, 8);  // reads two bytes behind the block
      // x, y: start and end of the block of p on the shared chain.
      const Y all = _mm256_set1_epi64x(w), x = _mm256_shuffle_epi8(all, mid),
              y = _mm256_add_epi16(x, _mm256_shuffle_epi8(all, len));
      const uint32_t k = ~_mm256_movemask_epi8(
          _mm256_cmpeq_epi16(_mm256_subs_epu16(_mm256_min_epu16(e, y), _mm256_max_epu16(s, x)), v8::nil()));
      const char* q = (const char*)z->s + _tzcnt_u32(k);  // q + 64, q + 128: the same lanes of e and d
      const Y lo = _mm256_max_epu16(x, ld(q));
      st(a + ns, _mm256_add_epi16(lo, _mm256_sub_epi16(_mm256_shuffle_epi8(all, far), x)));
      st(b + ns, _mm256_add_epi16(lo, ld(q + 128)));
      st(c + ns, _mm256_sub_epi16(_mm256_min_epu16(y, ld(q + 64)), lo));
      ns += __builtin_popcount(k);
    }
    at[z->k + 1] = ns / 2;  // in blocks; the last lot of a path sets the final value
  }
  // From here on ns counts blocks. The spare room takes the whole groups of sixteen that step 3 stores past the end.
  RAW.upto(raw_at + (ns /= 2) + 32);
  Blk* const b = RAW.p + raw_at;
  raw_at += ns;
  Y sum = v8::nil();
  // Step 3: the three arrays are interleaved into Blk records, sixteen (96 bytes) at a time; o[0] then receives the
  // running sum of the lengths, this block included, modulo 65536.
  for (size_t i = 0; i < ns; i += 16) {
    Y c = ld(o[2] + i);
    const Y x = _mm256_shuffle_epi8(ld(o[0] + i), ld(tab.out[0])),
            y = _mm256_shuffle_epi8(ld(o[1] + i), ld(tab.out[1])), z = _mm256_shuffle_epi8(c, ld(tab.out[2])),
            u = _mm256_blend_epi16(_mm256_blend_epi16(x, y, 0x92), z, 0x24),
            v = _mm256_blend_epi16(_mm256_blend_epi16(x, y, 0x24), z, 0x49),
            w = _mm256_blend_epi16(_mm256_blend_epi16(x, y, 0x49), z, 0x92);
    char* p = (char*)(b + i);
    st(p, _mm256_permute2x128_si256(u, v, 0x20));
    st(p + 32, _mm256_blend_epi32(w, u, 0xf0));
    st(p + 64, _mm256_permute2x128_si256(v, w, 0x31));
    // Prefix sum within each 128-bit half; t holds the total of a half in all its lanes. The upper half adds the total
    // of the lower one, and sum carries the total of all earlier groups.
    c = _mm256_add_epi16(c, _mm256_slli_si256(c, 2));
    c = _mm256_add_epi16(c, _mm256_slli_si256(c, 4));
    c = _mm256_add_epi16(c, _mm256_slli_si256(c, 8));
    const Y t = _mm256_shuffle_epi8(c, v8::all16(0x0f0e));
    st(o[0] + i, _mm256_add_epi16(_mm256_add_epi16(c, sum), _mm256_permute2x128_si256(t, t, 0x08)));
    sum = _mm256_add_epi16(_mm256_add_epi16(sum, t), _mm256_permute2x128_si256(t, t, 0x01));
  }
  // Step 4: one record per path. m moves on only for a path with blocks, so the record of an empty one is overwritten.
  for (int k = 0, had = 0; k < n; k++) {
    const uint32_t from = at[k], to = at[k + 1], last = to - (to > 0), all = o[0][last];
    const Blk &y = b[from], &z = b[last];
    r[0][m] = k;
    r[1][m] = y.a | z.a + z.n << 16;  // first place in a | end in a (exclusive) << 16
    r[2][m] = y.b | z.b + z.n << 16;  // the same in b
    r[3][m] = all - had & 0xffff;  // aligned pairs of the path
    r[4][m] = from;  // its blocks are b[from .. to)
    r[5][m] = to;
    had = to ? all : 0;
    m += to > from;
  }
  l = {b, vi(r[0]), vi(r[1]), vi(r[2]), vi(r[3]), vi(r[4]), vi(r[5])};
  return m;
}

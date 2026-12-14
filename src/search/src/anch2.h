// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// anch2.h: the steps of anch.h on 256-bit vectors; every step gives the same results as the 512-bit form.
// Only lane orders, byte layouts and positions in tables differ. All numeric constants are those of anch.h (its tables
// TB), rearranged here in Tabs2.
// Cell values are held relative to 8, so they count down and up from it. Which windows pass is found per window of
// rows: one byte holds the bits of the column windows of one set, with one set in each 128-bit half.

namespace y {
using v8::Y, v8::ld, v8::st, v8::here, v8::all, v8::all16, v8::bc, v8::nil, v8::iota, v8::add, v8::sub, v8::most,
    v8::both, v8::any, v8::but, v8::over, v8::same, v8::pick, v8::bits, v8::upto, v8::halves, v8::twice, v8::real,
    v8::close, v8::by;

// Swaps bits 1 and 2 of a 3-bit index: the lane order that results when two vectors of four residues are shuffled
// within 128-bit halves.
constexpr int turn(int k) { return (k & 1) | (k & 2) << 1 | (k & 4) >> 1; }

// Look-up tables of this file, mostly byte tables for shuffles within 128-bit halves. They are built from the tables TB
// of anch.h, in the lane and byte orders used here.
struct alignas(64) Tabs2 {
  uint8_t left[256][16], sep[16][64], root[8][32], worth[32], thrice[32], flip[32], part[32], place[3][32], mark[2][32],
      cols[2][32], code[2][32], run[2][32], less[32], at[32], win[32], on[2][32], kept[32];
  uint16_t keep[2][7][96];
  uint64_t early[2][64];

  Tabs2() {
    // left[m]: byte shuffle that moves the 16-bit words named by the 8 bits of m to the front; 128 yields zero bytes.
    for (int m = 0; m < 256; m++) {
      memset(left[m], 128, 16);
      for (int j = 0, n = 0; j < 8; j++)
        if (m >> j & 1) left[m][n++] = 2 * j, left[m][n++] = 2 * j + 1;
    }
    // keep[s][e][j]: limits for a signed byte minimum: 127 keeps a value, -128 drops a residue closer than SEP to the
    // site. Low byte: group j of four residues; upper byte: the group one block of 64 residues further on (s = 0) or
    // two (s = 1).
    for (int s = 0; s < 2; s++) {
      for (int e = 0; e < 7; e++)
        for (int j = 0; j < 96; j++) {
          auto on = [&](int g) { return abs(4 * (g - 64) + e - 3) >= SEP ? 127 : 128; };
          keep[s][e][j] = on(j) | on(j + 16 + 16 * s) << 8;
        }
      // early[s][g]: of the 64 mask bits of stretches(), those whose group of four residues comes before group g.
      for (int g = 0; g < 64; g++) {
        early[s][g] = 0;
        for (int k = 0; k < 64; k++)
          early[s][g] |= uint64_t(16 * ((k >> 5) + (k >> 3 & 1) * (1 + s)) + (k >> 4 & 1) * 8 + (k & 7) < g) << k;
      }
    }
    // sep[g][k]: the bits of TB.sep[g] as bytes, 2 if set and -64 if not, in the byte order of cells().
    for (int g = 0; g < 16; g++)
      for (int k = 0; k < 64; k++)
        sep[g][k] = TB.sep[g] >> (8 * turn(k >> 2 & 7) + (k >> 5) * 4 + (k & 3)) & 1 ? 2 : -64;
    // Indices into TB.win of the windows of rows, in the order in which their sums arrive.
    const int row[16] = {0, 1, 2, 3, 8, 9, 10, 11, 5, 6, 7, 4, 12, 13, 14, 15};
    for (int k = 0; k < 32; k++) {
      // j: byte within a half, c: the half. f, n: start and length of window row[j] (TB.win: start in the low four
      // bits, length in the high four).
      const int j = k & 15, c = k >> 4, f = TB.win[row[j]] & 15, n = TB.win[row[j]] >> 4;
      // root[h]: slice h of 16 entries of TB.root, xored with the slice before it. The xor of the look-ups in slices 0
      // .. h then gives the entry of slice h (see line()).
      for (int h = 0; h < 8; h++) root[h][k] = TB.root[16 * h + j] ^ (h ? TB.root[16 * h - 16 + j] : 0);
      kept[k] = TB.kept[12 + (j & 7)];
      thrice[k] = 3 * kept[k];
      flip[k] = j ^ 1;  // swaps the two bytes of every word
      part[k] = 2 * (j & 7) + (j >> 3);  // low bytes of the 8 words first, then their upper bytes
      // place[s]: residue number of each byte of stretches() after the order `part`: 4 x group, plus the offset of its
      // block. s = 0: one vector; s = 1, 2: the first and the second of two vectors.
      for (int s = 0; s < 3; s++) place[s][k] = 4 * (8 * c + (j & 7)) + (s ? 128 : 64) * (j >> 3) + 64 * (s == 2);
      // TB.worth relative to the base of 8
      worth[k] = j % 3 ? TB.worth[j % 3 - 1][std::max(19 - j / 3 * 2, 12)] - 8 : 0;
      win[k] = TB.win[j];
      less[k] = 255 - (n ? 8 * (n - 4) : 0);
      at[k] = 255 - row[j];
      run[0][k] = n ? 8 * c + f : 128;
      run[1][k] = 8 * c + f + std::max(n - 4, 0);
      for (int h = 0; h < 2; h++) {
        mark[h][k] = 8 * (j >> 3) + 2 * (2 * h + c) + ((j & 7) < 7);
        on[h][k] = TB.len[h][k] < 200 ? 128 : 127;
        code[h][k] = !h ? TB.code[c][j] : j < 8 ? TB.code[c][16 * j] : c ? 0 : 64 + 16 + 2;
        cols[h][k] = 0;
        // cols[h][k]: indexed by four column bits j (h = 0: the lower four columns, 1: the upper four). Bit w is set if
        // window TB.win[8 c + w] has length above 0 and all of its columns among those four are set in j.
        for (int w = 0; w < 8; w++)
          if (const int x = TB.win[8 * c + w], need = ((1 << (x >> 4)) - 1 << (x & 15)) >> 4 * h & 15;
              x >> 4 && (j & need) == need)
            cols[h][k] |= 1 << w;
      }
    }
  }
};

static const Tabs2 T2;

// lo, hi, join: the lower and upper half of a 512-bit vector, and the two put together again.
AN Y lo(I x) { return _mm512_castsi512_si256(x); }

AN Y hi(I x) { return _mm512_extracti64x4_epi64(x, 1); }

AN I join(Y a, Y b) { return _mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1); }

AN Y y8(int x) { return _mm256_set1_epi8(x); }

// Byte look-up in a table of 16 entries per half: t[i]; an index with its top bit set gives 0.
AN Y look(const void* t, Y i) { return _mm256_shuffle_epi8(ld(t), i); }

// Permutes the bytes of x within each half by the indices in table t.
AN Y order(Y x, const void* t) { return _mm256_shuffle_epi8(x, ld(t)); }

AN Y dot(Y a, Y b) { return _mm256_madd_epi16(a, b); }  // products of 16-bit words, summed in pairs to dwords

// Swaps the two 16-bit words of every dword.
AN Y swap(Y x) {
  return _mm256_shuffle_epi8(x, _mm256_setr_epi32(0x01000302, 0x05040706, 0x09080b0a, 0x0d0c0f0e, 0x01000302,
                                                  0x05040706, 0x09080b0a, 0x0d0c0f0e));
}

// shufps on integer vectors: in each half two dwords of a, then two of b, selected by C.
template <int C> AN Y dwords(Y a, Y b) {
  return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), C));
}

// Compressed store: writes the dwords of x named by the 16 bits of k contiguously at p. Two whole vectors are stored,
// so p needs room for 16 dwords.
AN void pack(void* p, unsigned k, I x) {
  st(p, by(lo(x), close(k & 255)));
  st((uint32_t*)p + __builtin_popcount(k & 255), by(hi(x), close(k >> 8 & 255)));
}

// Working state of the sites of one chain; up to SITES sites wait here until done() turns them into descriptors.
struct alignas(64) Lists {
  struct {
    uint8_t pad[32], x[160];
  } l[SITES];

  uint64_t z[SITES][4];  // four() of each waiting site's list
  const uint8_t* from[SITES];  // the words of each waiting site that four() reads
  const uint32_t* at[SITES];  // each waiting site's point among the byte points of lay()
  // Points as lay() transposes them, 128 dwords per block of 64 residues: 64 of xy, then 64 of zw. Vector r of 16
  // dwords holds the residues 4 g + r, with g in the order 0-3 8-11 4-7 12-15.
  int32_t* t;
  uint32_t* pts;
  const int32_t *soon, *end;
  int room, used, m;  // m: sites that wait for done()
};

// Prepares the L points P of a chain in two forms. o: one dword per residue with x, y, z as bytes, scaled by 1 /
// sqrt(8). t: the transposed layout of Lists::t. Both are read and written in whole blocks of 64 residues.
static __attribute__((noinline)) void lay(const cpl::Pts P, int L, uint32_t* o, int32_t* t) {
  // by = 2^15 / sqrt(8), so that mulhrs scales by 1 / sqrt(8); xy picks the low bytes of the x and y words of a dword.
  const Y by = all16(11585), last = all(L - END - UP),
          xy = _mm256_setr_epi32(0x80800200, 0x80800604, 0x80800a08, 0x80800e0c, 0x80800200, 0x80800604, 0x80800a08,
                                 0x80800e0c);
  for (int k = 0; k < L; k += 64, t += 128) {
    // Byte points: the low bytes of the scaled x, y and z in bytes 0, 1 and 2.
    V8_ALL (q, 8)
      st(o + k + 8 * q,
         any(_mm256_shuffle_epi8(_mm256_mulhrs_epi16(ld(P.xy + k + 8 * q), by), xy),
             _mm256_srli_epi32(_mm256_slli_epi32(_mm256_mulhrs_epi16(ld(P.zw + k + 8 * q), by), 24), 8)));
    // Transposes 4 x 4 dwords; the lower halves take residues j .. j + 3, the upper halves those 32 further on.
    V8_ALL (h, 2) {
      Y v[2][4];
      V8_ALL (g, 4) {
        const int j = k + 16 * h + 4 * g;
        // on: residues UP .. L - END. All others get xy = 0 and zw = 1 << 31.
        const Y at = add(all(j - UP), _mm256_setr_epi32(0, 1, 2, 3, 32, 33, 34, 35)),
                on = same(_mm256_min_epu32(at, last), at);
        v[0][g] = both(on, halves(P.xy + j, P.xy + j + 32));
        v[1][g] = pick(on, halves(P.zw + j, P.zw + j + 32), all(1u << 31));
      }
      V8_ALL (s, 2) {
        const Y a = _mm256_unpacklo_epi32(v[s][0], v[s][1]), b = _mm256_unpackhi_epi32(v[s][0], v[s][1]),
                c = _mm256_unpacklo_epi32(v[s][2], v[s][3]), d = _mm256_unpackhi_epi32(v[s][2], v[s][3]);
        int32_t* u = t + 64 * s + 8 * h;
        st(u, _mm256_unpacklo_epi64(a, c));
        st(u + 16, _mm256_unpackhi_epi64(a, c));
        st(u + 32, _mm256_unpacklo_epi64(b, d));
        st(u + 48, _mm256_unpackhi_epi64(b, d));
      }
    }
  }
}

// Lists the stretches near site i of chain P among NB blocks of 64 residues at t (layout of Lists::t); rel is the
// number of the site counted from the first residue of t. The nearness of a residue comes from dot products with the
// sum of points i - 1 and i + 1. Of each group of four residues the best local maximum along the chain counts if over
// bar. Writes words (low byte: residue number less rel, upper byte: nearness) to x in chain order, cut to 32 and ended
// by zeros. Returns how many of them lie in groups before that of the site, at most 32.
template <int NB>
AN int stretches(const cpl::Pts& P, const int32_t* t, Y unit, Y less, Y bar, int i, int rel, uint8_t* x) {
  constexpr int N = NB > 2 ? 2 : 1;  // vectors per phase; each holds two blocks, one per byte of a word
  // xy, zc: sum of the two neighbours of the site, with `unit` in the odd words of zc. n: the part of the nearness that
  // does not depend on the other residue; TOP - 128 makes the upper byte of the result the nearness less 128.
  const Y xy = _mm256_adds_epi16(bc(P.xy + i - 1), bc(P.xy + i + 1)),
          zc = _mm256_blend_epi16(_mm256_adds_epi16(bc(P.zw + i - 1), bc(P.zw + i + 1)), unit, 0xaa),
          n = sub(all(256 * (TOP - 128) + 255), _mm256_srai_epi32(add(add(less, dot(xy, xy)), dot(zc, zc)), 2)),
          far = y8(-128), odd = all16(0xff00);
  // Limits that drop the residues closer than SEP to the site; row r of 96 words serves the residues 4 g + r.
  const uint16_t* keep = T2.keep[N - 1][3 - (rel & 3)] + 64 - (rel >> 2);
  // near(b, r): nearness less 128 of the residues 4 g + r. The low bytes hold block b, the upper bytes block b + N
  // (-128 if there is none).
  auto near = [&](int b, int r) __attribute__((always_inline)) {
    auto d = [&](const int32_t* a) __attribute__((always_inline)) {
      return add(add(n, dot(xy, ld(a))), dot(zc, ld(a + 64)));
    };
    auto w = [&](int b) __attribute__((always_inline)) {
      return _mm256_packs_epi32(d(t + 128 * b + 16 * r), d(t + 128 * b + 16 * r + 8));
    };
    return here(_mm256_min_epi8(pick(odd, b + N < NB ? w(b + N) : far, _mm256_srli_epi16(w(b), 8)),
                                ld(keep + 96 * r + 16 * b)));
  };
  auto gt = [](Y a, Y b) { return _mm256_cmpgt_epi8(a, b); };
  Y v0[N], v3[N], c3[N], w[N][2];
  uint64_t m = 0;
  uint8_t* o = x;
  V8_ALL (b, N) v0[b] = near(b, 0), v3[b] = near(b, 3);
  // c3: is the first residue of the next group nearer than the last of this group. The group behind the last of a
  // vector comes from the vector that holds the next block.
  V8_ALL (b, N) {
    const Y to = b + 1 < N ? v0[b + 1 < N]
                 : NB > 2  ? order(v0[0], T2.flip)
                           : any(_mm256_srli_epi16(v0[0], 8), all16(0x8000));
    c3[b] = gt(_mm256_alignr_epi8(_mm256_permute2x128_si256(v0[b], to, 0x21), v0[b], 2), v3[b]);
  }
  const Y at = y8(rel);
  // c0 .. c2 compare neighbours within a group. p, q: the local maximum among residues 0, 1 and among 2, 3 (-128 if
  // none). top: the better of both, r: its residue number less rel, u: its nearness as an unsigned byte.
  V8_ALL (b, N) {
    const Y v1 = near(b, 1), v2 = near(b, 2), c0 = gt(v1, v0[b]), c1 = gt(v2, v1), c2 = gt(v3[b], v2),
            was = b ? c3[0] : _mm256_slli_epi16(c3[N - 1], 8),
            in = _mm256_alignr_epi8(c3[b], _mm256_permute2x128_si256(was, c3[b], 0x21), 14),
            p = pick(c0, pick(c1, far, v1), pick(in, v0[b], far)),
            q = pick(c2, pick(c3[b], far, v3[b]), pick(c1, v2, far)), top = order(_mm256_max_epi8(p, q), T2.part),
            r = _mm256_sub_epi8(ld(T2.place[N - 1 + b]),
                                order(_mm256_add_epi8(at, pick(gt(q, p), _mm256_sub_epi8(c2, y8(2)), c0)), T2.part)),
            u = _mm256_xor_si256(top, far);
    m |= uint64_t((unsigned)_mm256_movemask_epi8(gt(top, bar))) << 32 * b;
    w[b][0] = _mm256_unpacklo_epi8(r, u);
    w[b][1] = _mm256_unpackhi_epi8(r, u);
  }
  // Packs the words whose nearness passed the threshold to the front, block by block, eight words at a time.
  V8_ALL (b, NB) {
    // eight mask bits from bit s, times the 16 bytes of an entry of left
    auto of = [&](int s) -> size_t { return (s ? m >> (s - 4) : m << 4) & 0xff0; };
    const size_t k0 = of(32 * (b % N) + 8 * (b / N)), k1 = of(32 * (b % N) + 8 * (b / N) + 16);
    const Y y = _mm256_shuffle_epi8(w[b % N][b / N], halves(T2.left[0] + k0, T2.left[0] + k1));
    _mm_storeu_si128((__m128i*)o, _mm256_castsi256_si128(y));
    o += 2 * (size_t)__builtin_popcountll(k0);
    _mm_storeu_si128((__m128i*)o, _mm256_extracti128_si256(y, 1));
    o += 2 * (size_t)__builtin_popcountll(k1);
  }
  // Eight zero words end the list, after 32 entries at most.
  _mm_storeu_si128((__m128i*)std::min(o, x + 64), _mm_setzero_si128());
  return std::min(__builtin_popcountll(m & T2.early[N - 1][rel >> 2]), 32);
}

// Selection network on unsigned 16-bit words (nearness in the upper byte): sorts every four words in falling order,
// then takes the maximum with the words permuted by TB.back. line() reads qwords 0 and 2 of the result.
AN Y four(Y z) {
  auto step = [&](Y t, auto k) { z = _mm256_blend_epi16(_mm256_max_epu16(z, t), _mm256_min_epu16(z, t), k()); };
  step(swap(z), std::integral_constant<int, 0xaa>());
  step(_mm256_shuffle_epi32(z, 0xb1), std::integral_constant<int, 0xcc>());
  step(order(z, TB.swap), std::integral_constant<int, 0x44>());
  return _mm256_max_epu16(z, order(z, TB.back));
}

// The descriptor of the site at byte point p: eight qwords at o, one for each of the eight stretches in qwords 0 and 2
// of z. Seven bytes hold TB.root of squared distances from points round the stretch to the points p - 1 and p + 1. The
// top byte holds the place byte of the stretch. An empty entry has 255 in its seven bytes.
AN void line(const uint32_t* p, const uint64_t* z, uint64_t* o) {
  const Y a = bc(p + 1), b = bc(p - 1), w = _mm256_permute4x64_epi64(ld(z), 0x88),
          // mark: per word, the place in the low byte, and 255 in the upper byte if the nearness byte is zero (no
          // stretch).
          mark = pick(all16(255), w, _mm256_cmpeq_epi8(w, nil()));
  auto sq = [](Y a, Y b) {
    const Y d = _mm256_abs_epi8(_mm256_sub_epi8(a, b));
    return dot(_mm256_maddubs_epi16(d, d), all16(1));
  };
  // side: two stretches, one per half. Of each, the points 0, 1, 3, 4 from its place on, as squared byte distances to p
  // + 1 and p - 1, divided by 64.
  auto side = [&](const uint32_t* q, uint64_t w) {
    const uint32_t *u = q + (w & 255), *v = q + (w >> 16 & 255);
    const Y x = _mm256_blend_epi32(halves(u, v), halves(u + 1, v + 1), 0xcc);
    return _mm256_srli_epi16(_mm256_packus_epi32(sq(x, a), sq(x, b)), 6);
  };
  V8_ALL (h, 2) {
    Y s = _mm256_packs_epi16(side(p - 2 - WIN, z[0] >> 32 * h), side(p - 2, z[2] >> 32 * h)), r = look(T2.root[0], s);
    // Look-up in the 128 entries of TB.root: slices beyond that of s see a negative index and add nothing to the xor.
    V8_ALL (j, 7) s = _mm256_sub_epi8(s, y8(16)), r = _mm256_xor_si256(r, look(T2.root[j + 1], s));
    st(o + 4 * h, any(both(r, _mm256_set1_epi64x(0xffffffffffffff)), order(mark, T2.mark[h])));
  }
}

// Turns the waiting sites of L into descriptors of eight qwords each at o, empties the queue, returns the new end of o.
__attribute__((noinline)) static uint64_t* done(Lists& L, uint64_t* o) {
  for (int s = 0; s < L.m; s++) st(L.z[s], four(ld(L.from[s])));
  for (int s = 0; s < L.m; s++, o += 8) line(L.at[s], L.z[s], o);
  L.m = 0;
  return o;
}

// Eight anchors of Sites::mark, jobs k .. k + 7. An anchor (J.one: position in chain x in the low word, in chain y in
// the upper) is moved by the same amount in both chains until both positions lie in UP .. length - END. If that works,
// J.one is updated and gx, gy get the positions among all points (of[]: start, length); otherwise they get `none`.
AN void spots(const Of* of, const Jobs& J, size_t k, uint32_t none, uint32_t* gx, uint32_t* gy) {
  const Y on = upto(std::min<int64_t>(J.n - k, 8));
  alignas(32) uint32_t c[2][8];
  Y at[2], len[2];
  V8_ALL (h, 2) {
    st(c[h], both(on, ld((h ? J.y : J.x) + k)));
    auto q = [&](int i) {
      int64_t x;
      memcpy(&x, of + c[h][i], 8);
      return x;
    };
    const Y x = _mm256_setr_epi64x(q(0), q(1), q(4), q(5)), y = _mm256_setr_epi64x(q(2), q(3), q(6), q(7));
    at[h] = dwords<0x88>(x, y);
    len[h] = dwords<0xdd>(x, y);
  }
  const Y top = _mm256_subs_epu16(any(len[0], _mm256_slli_epi32(len[1], 16)), all16(END)), was = ld(J.one + k),
          u = _mm256_subs_epu16(all16(UP), was), d = _mm256_subs_epu16(was, top),
          a = _mm256_sub_epi16(_mm256_add_epi16(was, _mm256_max_epu16(u, swap(u))), _mm256_max_epu16(d, swap(d))),
          live = both(on, same(any(_mm256_subs_epu16(all16(UP), a), _mm256_subs_epu16(a, top)), nil()));
  st(J.one + k, pick(live, a, was));
  st(gx + k, pick(live, add(at[0], both(a, all(0xffff))), all(none)));
  st(gy + k, pick(live, add(at[1], _mm256_srli_epi32(a, 16)), all(none)));
}

// Compares the stretches of two site descriptors (line()): each of the eight of la with the four of lb whose index has
// the same parity, 32 pairs. key = 32 x (sum of absolute differences of the seven bytes + difference of places, at most
// charge) + number of the pair, or 0xffff if the places differ by more than gap. rel: place in la, place in lb << 8.
AN void keys(const uint64_t* la, const uint64_t* lb, Y charge, Y gap, uint16_t* key, uint16_t* rel) {
  const Y low = _mm256_set1_epi64x(0xff7f7f7f7f7f7f7full);
  Y b[4];
  b[0] = both(ld(lb), low);
  b[2] = both(ld(lb + 4), low);
  b[1] = _mm256_permute2x128_si256(b[0], b[2], 0x21);
  b[3] = _mm256_permute2x128_si256(b[2], b[0], 0x21);
  // there: the place bytes (top byte of each qword) of the four arrangements of lb, as words.
  const Y there = _mm256_packus_epi32(_mm256_srli_epi32(dwords<0xdd>(b[0], b[1]), 24),
                                      _mm256_srli_epi32(dwords<0xdd>(b[2], b[3]), 24));
  V8_ALL (h, 2) {
    const Y a = ld(la + 4 * h), pa = _mm256_shuffle_epi8(a, all(0x800f8007)),
            pb = h ? _mm256_shuffle_epi32(there, 0x4e) : there, off = _mm256_abs_epi16(_mm256_sub_epi16(pa, pb));
    auto sad = [&](int l) { return _mm256_sad_epu8(a, b[l + 2 * h & 3]); };
    const Y s = _mm256_packus_epi32(_mm256_packus_epi32(sad(0), sad(1)), _mm256_packus_epi32(sad(2), sad(3)));
    // The sum s includes the difference of the place bytes; the part of it beyond charge is taken off again.
    st(key + 16 * h, any(any(_mm256_slli_epi16(_mm256_sub_epi16(s, _mm256_subs_epu16(off, charge)), 5),
                             _mm256_add_epi16(_mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                                              all16(16 * h))),
                         _mm256_cmpgt_epi16(off, gap)));
    st(rel + 16 * h, any(pa, _mm256_slli_epi16(pb, 8)));
  }
}

// A tile of 8 rows by 8 columns at any distance. p[0], p[1]: the row residues in the two chains; p[2], p[3]: the
// columns. Calls out(h, steps, far0, far1) for rows 4 h .. 4 h + 3, one byte per cell: four columns per dword, the
// later columns in the upper half. steps: 0 .. 7, steps of the exponent of the squared difference of the two distances,
// from the first threshold on. far0, far1: set where the distance in that chain is beyond cpl::RAD.
template <class F> AN void differ(const Res* const* p, F out) {
  Y xy[2], z[2];
  // RAD squared times 2^16, less 1: limit on squared distances
  const Y bar = all((int(cpl::RAD * cpl::RAD) << 16) - 1);
  V8_ALL (c, 2) {
    const Y a = halves(p[2 + c], p[2 + c] + 4), b = halves(p[2 + c] + 2, p[2 + c] + 6);
    xy[c] = dwords<0x88>(a, b);
    z[c] = dwords<0xdd>(a, b);
  }
  V8_ALL (h, 2) {
    Y e[2], f[2][2];
    V8_ALL (j, 2) {
      Y x[2], g[2][2];
      V8_ALL (i, 2) {
        __m256 s[2];
        V8_ALL (c, 2) {
          const Res* u = p[c] + 4 * h + 2 * j + i;
          const Y d = _mm256_sub_epi16(xy[c], bc(&u->x)), dz = _mm256_sub_epi16(z[c], bc(&u->z));
          // Squared distance; the word that shares a dword with z is masked out of the product.
          Y q = add(dot(d, d), dot(dz, both(dz, all(0xffff))));
          q = _mm256_min_epu32(q, all(INT32_MAX));  // stays positive as a signed number; far enough for all uses
          s[c] = real(q);
          g[c][i] = over(q, bar);
        }
        // r = s0 + s1 - 2 sqrt(s0 s1), the squared difference of the two distances, as a float.
        const Y r = _mm256_castps_si256(_mm256_fnmadd_ps(_mm256_sqrt_ps(_mm256_mul_ps(s[0], s[1])),
                                                         _mm256_set1_ps(SS_TWO), _mm256_add_ps(s[0], s[1])));
        x[i] = _mm256_srli_epi32(add(r, r), 24);  // drops the sign bit: the biased exponent of r
      }
      e[j] = here(_mm256_packus_epi32(x[0], x[1]));
      V8_ALL (c, 2) f[c][j] = here(_mm256_packs_epi32(g[c][0], g[c][1]));
    }
    out(h,
        // Exponent relative to that of the first threshold, limited to 0 .. 7.
        _mm256_min_epu8(_mm256_subs_epu8(_mm256_add_epi8(_mm256_packus_epi16(e[0], e[1]), y8(1)), y8(128 + 13)), y8(7)),
        _mm256_packs_epi16(f[0][0], f[0][1]), _mm256_packs_epi16(f[1][0], f[1][1]));
  }
}

// Stores the z coordinates of the eight column residues of a tile (p[2], p[3]: the two chains), each alone in the low
// 16 bits of a dword, in the lane order of turn().
AN void thirds(const Res* const* p, int32_t (*z)[8]) {
  V8_ALL (c, 2) st(z[c], both(dwords<0xdd>(v8::ld(p[2 + c]), v8::ld(p[2 + c] + 4)), all(0xffff)));
}

// Cell values of one 8 x 8 tile, transposed against anch.h: a 64-bit lane a row, a byte a column. p: row residues in
// the two chains, then column residues in the two chains; zc: output of thirds() for the columns; sep: a row of T2.sep,
// which blanks cells that lie too close in sequence. s[0] gets rows 0 .. 3, s[1] rows 4 .. 7.
AN void cells(const Res* const* p, const int32_t (*zc)[8], const uint8_t* sep, Y* s) {
  Y xy[2], z[2], t[2];
  // bar: squared cpl::RAD at the fixed-point scale of Res
  const Y bar = all((int(cpl::RAD * cpl::RAD) << 16) - 1), odd = all16(0xff00);
  V8_ALL (c, 2) {
    const Y a = v8::ld(p[c]), b = v8::ld(p[c] + 4);
    xy[c] = dwords<0x88>(a, b);
    z[c] = both(dwords<0xdd>(a, b), all(0xffff));
  }
  V8_ALL (h, 2) {
    Y e[2], f[2];
    V8_ALL (j, 2) {
      Y x[2], g[2];
      V8_ALL (i, 2) {
        const int v = 4 * h + 2 * i + j;
        Y q[2];
        V8_ALL (c, 2) {
          const Y d = _mm256_sub_epi16(xy[c], bc(&p[2 + c][v].x)), dz = _mm256_sub_epi16(z[c], bc(zc[c] + turn(v)));
          q[c] = add(dot(d, d), dot(dz, dz));
        }
        // Squared difference of the two distances, from the squared distances a and b: a + b - SS_TWO * sqrt(a b). g
        // counts -1 for each chain in which the two residues are farther apart than the radius.
        const __m256 a = real(q[0]), b = real(q[1]);
        x[i] = _mm256_castps_si256(
            _mm256_fnmadd_ps(_mm256_sqrt_ps(_mm256_mul_ps(a, b)), _mm256_set1_ps(SS_TWO), _mm256_add_ps(a, b)));
        g[i] = _mm256_add_epi8(over(q[0], bar), over(q[1], bar));
      }
      e[j] = here(_mm256_blend_epi16(_mm256_srli_epi32(x[0], 16), x[1], 0xaa));
      f[j] = here(_mm256_blend_epi16(g[0], g[1], 0xaa));
    }
    // x: the exponent byte of each float; steps: 0 .. 7 steps of the exponent from the first threshold. The index into
    // T2.worth is 3 x thresholds kept + the number of chains in which the two residues are near.
    const Y x = pick(odd, _mm256_slli_epi16(e[1], 1), _mm256_srli_epi16(e[0], 7)),
            steps = _mm256_min_epu8(_mm256_subs_epu8(_mm256_add_epi8(x, y8(1)), y8(128 + 13)), y8(7));
    t[h] = here(look(
        T2.worth, _mm256_add_epi8(look(T2.thrice, steps), _mm256_add_epi8(pick(odd, f[1], f[0]), ld(sep + 32 * h)))));
  }
  s[0] = _mm256_unpacklo_epi32(t[0], t[1]);
  s[1] = _mm256_unpackhi_epi32(t[0], t[1]);
}

enum { BRIEF = 128 };  // most aligned pairs that fits() reads

// Number of aligned pairs that fit (own lDDT of at least 0.4), among the first BRIEF pairs of the blocks that have at
// least cpl::MINB pairs; the lDDT is taken within these pairs. x, y: the fixed-point residues of the two chains. The
// own lDDT is the mean of two shares: over the couples that are near in x, and over those near in y.
static inline int fits(const Res* x, const Res* y, const Blk* b, int nb) {
  alignas(64) Res r[2][BRIEF + 8];
  alignas(64) uint16_t at[2][BRIEF + 48];
  alignas(64) uint8_t from[BRIEF + 32];
  Y sum[BRIEF / 8][4];
  int n = 0, f = 0;
  const Y lane = _mm256_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
          col = _mm256_setr_epi32(0x03020100, 0x03020100, 0x03020100, 0x03020100, 0x07060504, 0x07060504, 0x07060504,
                                  0x07060504);
  // Gather the residues (r) and their positions plus one (at) of the pairs that are read, side by side; the padding
  // behind them holds zero residues and positions of 0xffff.
  for (const Blk* e = b + nb; b < e; b++)
    if (const int m = std::min<int>(b->n, BRIEF - n); b->n >= cpl::MINB) {
      for (int t = 0; t < m; t += 4)
        v8::st(v8::loop(r[0] + n + t), v8::ld(x + b->a + t)), v8::st(v8::loop(r[1] + n + t), v8::ld(y + b->b + t));
      for (int t = 0; t < m; t += 16)
        st(at[0] + n + t, _mm256_add_epi16(lane, all16(b->a + t))),
            st(at[1] + n + t, _mm256_add_epi16(lane, all16(b->b + t)));
      n += m;
    }
  V8_ALL (c, 2)
    st(at[c] + n, all(-1)), st(at[c] + n + 16, all(-1)), v8::st(r[c] + n, nil()), v8::st(r[c] + n + 4, nil());
  // from[i]: index of the first later pair that lies at least SEP residues beyond pair i in both chains.
  for (int j = 0; j < n; j += 16) {
    Y k = _mm256_add_epi16(lane, all16(j + SEP - 1));
    for (int d = 1; d < SEP; d++) {
      const Y w = _mm256_min_epu16(_mm256_sub_epi16(ld(at[0] + j + d), ld(at[0] + j)),
                                   _mm256_sub_epi16(ld(at[1] + j + d), ld(at[1] + j)));
      k = _mm256_add_epi16(k, _mm256_cmpeq_epi16(_mm256_max_epu16(w, all16(SEP)), w));
    }
    _mm_store_si128((__m128i*)(from + j), _mm_packus_epi16(_mm256_castsi256_si128(k), _mm256_extracti128_si256(k, 1)));
  }
  memset(from + n, 255, 8);
  for (int u = 0; u < n; u += 8)
    for (Y& z : sum[u >> 3]) z = nil();
  // Tiles of 8 x 8 couples, each couple seen once: it adds to its row pair (s) and to its column pair (sum). The four
  // sums: couples near in x, thresholds they keep, couples near in y, thresholds they keep.
  for (int u = 0; u < n; u += 8) {
    Y s[2][4] = {}, first[2];
    int64_t w;
    memcpy(&w, from + u, 8);
    // first[h]: from[] of rows 4 h .. 4 h + 3, spread over the four column bytes of each dword.
    V8_ALL (h, 2)
      first[h] = _mm256_shuffle_epi8(
          _mm256_set1_epi64x(w),
          add(_mm256_setr_epi32(0, 0x01010101, 0x02020202, 0x03030303, 0, 0x01010101, 0x02020202, 0x03030303),
              all(0x04040404 * h)));
    for (int v = from[u] & ~7; v < n; v += 8) {
      const Res* p[4] = {r[0] + u, r[1] + u, r[0] + v, r[1] + v};
      Y* z = sum[v >> 3];
      const Y c = _mm256_add_epi8(col, y8(v)), out = _mm256_cmpgt_epi8(c, y8(n - 1));
      differ(
          p, [&](int h, Y e, Y f0, Y f1) __attribute__((always_inline)) {
            const Y t = look(T2.kept, e), on = but(_mm256_cmpeq_epi8(_mm256_max_epu8(c, first[h]), c), out),
                    a = but(on, f0), b = but(on, f1), w[4] = {both(a, y8(1)), both(a, t), both(b, y8(1)), both(b, t)};
            V8_ALL (k, 4) s[h][k] = _mm256_add_epi8(s[h][k], w[k]), z[k] = _mm256_add_epi8(z[k], w[k]);
          });
    }
    // g[k]: the totals of the eight pairs of tile u, as rows here plus as columns of this and earlier tiles.
    Y g[4];
    V8_ALL (k, 4) {
      auto fours = [](Y x) { return dot(_mm256_maddubs_epi16(x, y8(1)), all16(1)); };
      const Y a = fours(s[0][k]), b = fours(s[1][k]);
      g[k] = add(add(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)),
                 fours(_mm256_shuffle_epi8(sum[u >> 3][k],
                                           _mm256_setr_epi32(0x0c080400, 0x0d090501, 0x0e0a0602, 0x0f0b0703, 0x0c080400,
                                                             0x0d090501, 0x0e0a0602, 0x0f0b0703))));
    }
    // A pair fits if 5 (g1 c + g3 a) >= 16 a c, that is (g1 / 4a + g3 / 4c) / 2 >= 0.4; empty counts are taken as 1.
    const Y a = most(g[0], all(1)), c = most(g[2], all(1)), got = add(dot(g[1], c), dot(g[3], a));
    f += 8 - __builtin_popcount(bits(over(_mm256_slli_epi32(dot(a, c), 4), add(got, _mm256_slli_epi32(got, 2)))));
  }
  return f;
}

enum { SOON = 8 };  // tiles whose residues are prefetched ahead

// Working state of lines() and tiles() for one run of up to RUN jobs. Places are packed as position in chain x in the
// low 16 bits and position in chain y in the high 16 bits.
struct alignas(64) Run {
  uint16_t key[RUN][32], rel[RUN][32];  // per job: the 32 keys of keys() and their offsets
  int8_t pad[64], m[RUN + 1][64];  // m: 64 cells a tile; pad and the spare tile may be read
  uint32_t ok[RUN + 1][8];  // per tile: bit masks of the row and column sums that pass
  const Res *p[ROOM][4], *r[2][RUN];  // p: tile rows in x, y, columns in x, y; r: chains of a job
  // k: job in the run | rows << 8 | (sum - rows) << 16 | sum << 24 of its best window so far; one: the job's anchor;
  // bu, bv: first row and column of the best window; u, v: first row and column of the tile; g: class of sequence
  // separation 0 .. 15 | (job << 5 | key slot) << 16; best: output of tiles(); f[s]: finished jobs (job, u, v, n).
  uint32_t k[ROOM], one[ROOM], bu[ROOM], bv[ROOM], u[ROOM], v[ROOM], g[ROOM], best[ROOM], f[2][4][ROOM];
};

// Finds the largest window of each of the c tiles given by R.p and R.g and writes it to R.best, coded as by largest()
// of anch.h but with the bits complemented (decoded by eight()). in: null, or a 64-bit mask a tile of the cells that
// count. next(0 .. many - 1) is called once each on the way, for prefetches of the caller. R.p[c .. c + SOON) is
// overwritten, so that fetches may run ahead of the last tile.
template <class F>
__attribute__((noinline)) static void tiles(Run& R, int c, const Par& par, const uint64_t* in, int many, F next) {
  const Y bar = y8(par.margin - 1), bars[2] = {_mm256_max_epi8(bar, ld(T2.on[0])), _mm256_max_epi8(bar, ld(T2.on[1]))};
  auto pass = [](uint32_t* o, Y x, Y bar) { *o = _mm256_movemask_epi8(_mm256_cmpgt_epi8(x, bar)); };
  auto fetch = [&](int q) __attribute__((always_inline)) {
    V8_ALL (z, 4) line_ahead(R.p[q][z]), line_ahead(R.p[q][z] + 7);
  };
  for (int q = c; q < many; q++) next(q);
  if (!c) return;
  for (int q = c; q < c + SOON; q++) v8::st(R.p[q], v8::ld(R.p[0]));
  for (int q = 0; q < SOON; q++) fetch(q);
  alignas(64) int32_t z[2][2][8];
  thirds(R.p[0], z[0]);
  // First pass: the cells of every tile to R.m; cells outside `in` get -8. The z values of the next tile are made one
  // tile ahead, in the other half of z.
  for (int q = 0; q < c; q++) {
    fetch(q + SOON);
    if (q < many) next(q);
    thirds(R.p[q + 1], z[~q & 1]);
    Y t[2];
    cells(R.p[q], z[q & 1], T2.sep[R.g[q] & 15], t);
    V8_ALL (h, 2) st(R.m[q] + 32 * h, in ? pick(lo(_mm512_movm_epi8(in[q] >> 32 * h)), t[h], y8(-8)) : t[h]);
  }
  // Second pass: sums over windows of columns in every row (prefix sums along the bytes of a row, then differences) and
  // sums over windows of 4 to 8 rows in every column, each compared with par.margin; the outcomes go to R.ok as bits.
  for (int q = 0; q < c; q++) {
    V8_ALL (h, 2) {
      Y s = ld(R.m[q] + 32 * h);
      s = _mm256_add_epi8(s, _mm256_slli_epi64(s, 8));
      s = _mm256_add_epi8(s, _mm256_slli_epi64(s, 16));
      s = _mm256_add_epi8(s, _mm256_slli_epi64(s, 32));
      V8_ALL (k, 2) pass(R.ok[q] + 2 * k + h, _mm256_sub_epi8(order(s, TB.hi[k]), order(s, TB.lo[k])), bars[k]);
    }
    // row(r) loads rows r .. r + 3; loads outside 0 .. 7 touch the neighbouring tile or pad and are blended away.
    auto row = [&](int r) { return ld(R.m[q] + 8 * r); };
    auto plus = [](Y a, Y b) { return _mm256_add_epi8(a, b); };
    const Y s4 = plus(plus(row(0), row(1)), plus(row(2), row(3))), s5 = plus(s4, row(4)),
            s6 = _mm256_blend_epi32(plus(s5, row(5)), _mm256_sub_epi8(s5, row(0)), 0xc0),
            s7 = plus(s6, _mm256_blend_epi32(row(6), plus(row(-2), row(-1)), 0x30));
    pass(R.ok[q] + 4, s4, bar);
    pass(R.ok[q] + 5, s5, bar);
    pass(R.ok[q] + 6, s6, bar);
    pass(R.ok[q] + 7, s7, bar);
  }
  // Third pass, two tiles a step: for each window of rows, the windows of columns that pass in all their sums; the best
  // code is found as a minimum over complemented words, hence the complemented result.
  for (int q = 0; q < c; q += 2) {
    auto code = [&](const uint32_t* ok) {
      const Y low = y8(15), t = twice(ok + 4);
      Y a = twice(ok);
      a = both(a, _mm256_srli_epi64(a, 8));
      a = both(a, _mm256_srli_epi64(a, 16));
      const Y x = both(both(order(a, T2.run[0]), order(a, T2.run[1])),
                       both(look(T2.cols[0], both(t, low)), look(T2.cols[1], both(_mm256_srli_epi16(t, 4), low))));
      return _mm256_max_epu8(look(T2.code[0], both(x, low)), look(T2.code[1], both(_mm256_srli_epi16(x, 4), low)));
    };
    const Y a = code(R.ok[q]), b = code(R.ok[q + 1]),
            z = _mm256_sub_epi8(ld(T2.less), _mm256_max_epu8(_mm256_permute2x128_si256(a, b, 0x20),
                                                             _mm256_permute2x128_si256(a, b, 0x31))),
            w = _mm256_min_epu16(_mm256_unpacklo_epi8(ld(T2.at), z), _mm256_unpackhi_epi8(ld(T2.at), z));
    R.best[q] = _mm_cvtsi128_si32(_mm_minpos_epu16(_mm256_castsi256_si128(w)));
    R.best[q + 1] = _mm_cvtsi128_si32(_mm_minpos_epu16(_mm256_extracti128_si256(w, 1)));
  }
}

// The same without calls on the way.
AN void tiles(Run& R, int c, const Par& par, const uint64_t* in) {
  tiles(R, c, par, in, 0, [](int) {});
}

// Decoded windows: sum = the value by which windows are compared, rows = number of rows, du, dv = offset of the first
// row and of the first column within the tile, repeated in both 16-bit halves (one for each chain).
template <class T> struct Wins {
  T sum, rows, du, dv;
};

// Decodes eight results of tiles(). After complementing: bits 0-3 index the window of rows in T2.win (low nibble first
// row, high nibble number of rows), bits 8-10 are the first column, bits 11 and up the sum.
AN Wins<Y> eight(const uint32_t* best) {
  const Y b = but(all(0xffff), ld(best)), w = look(T2.win, any(both(b, all(15)), all(0x80808000))),
          u = both(w, all(15)), v = both(_mm256_srli_epi32(b, 8), all(7));
  return {_mm256_srli_epi32(b, 11), _mm256_srli_epi32(w, 4), any(u, _mm256_slli_epi32(u, 16)),
          any(v, _mm256_slli_epi32(v, 16))};
}

// Sixteen results of tiles() from R.best[q] on, as vectors of 512 bits.
AN Wins<I> window(const Run& R, int q) {
  const auto a = eight(R.best + q), b = eight(R.best + q + 8);
  return {join(a.sum, b.sum), join(a.rows, b.rows), join(a.du, b.du), join(a.dv, b.dv)};
}

// Searches the jobs from .. to - 1 of J for their best window, RUN jobs at a time. Each job tries its pairs of
// stretches in rising order of key, one tile a round, until no key is within par.unlike, its window reaches par.enough,
// or par.tries rounds are done. After each run emit() gets two Found lists (job, first row, first column, rows | (sum -
// rows) << 8): the jobs that reached par.enough, then the others.
template <class Sites, class Emit> __attribute__((noinline)) void lines(const Sites& S, const Jobs& J, size_t from,
                                                                        size_t to, const Par& par, Run& R, Emit emit) {
  auto ahead = [&](size_t k) __attribute__((always_inline)) {
    line_ahead(S.slot(S.gx[k])), line_ahead(S.slot(S.gy[k]));
  };
  for (size_t k = from; k < std::min<size_t>(to, from + RUN); k++) ahead(k);
  // a key holds its slot in the low 5 bits
  const Y charge = all16(par.charge), gap = all16(par.gap), bar = all((par.unlike + 1) << 5), low = all(0xffff),
          enough = all(par.enough << 24);
  for (size_t at = from; at < to; at += RUN) {
    int m = std::min<size_t>(RUN, to - at), f[2] = {};
    const int next = std::min<size_t>(RUN, to - at - m);
    for (int k = 0; k < m; k++) keys(S.slot(S.gx[at + k]), S.slot(S.gy[at + k]), charge, gap, R.key[k], R.rel[k]);
    for (int q = 0; q < m; q += 8) st(R.k + q, add(iota(), all(q))), st(R.one + q, ld(J.one + at + q));
    for (int q = 0; q < m; q++) R.r[0][q] = S.res[J.x[at + q]], R.r[1][q] = S.res[J.y[at + q]];
    // Appends the jobs of mask z to the output lists: list 0 if the sum in k reaches par.enough, else list 1.
    auto done = [&](unsigned z, Y k, Y u, Y v) __attribute__((always_inline)) {
      const unsigned few = bits(over(enough, k)), to[2] = {z & ~few, z & few};
      const Y job = add(both(k, all(255)), all(at)), n = both(_mm256_srli_epi32(k, 8), low);
      V8_ALL (s, 2) {
        const Y w = close(to[s]);
        st(R.f[s][0] + f[s], by(job, w));
        st(R.f[s][1] + f[s], by(u, w));
        st(R.f[s][2] + f[s], by(v, w));
        st(R.f[s][3] + f[s], by(n, w));
        f[s] += __builtin_popcount(to[s]);
      }
    };
    for (int t = 1; m; t++) {
      int c = 0;
      for (int q = 0; q < m; q++) {  // the least key of each job, with its offsets above
        const unsigned k = (uint8_t)R.k[q];
        const Y x = _mm256_min_epu16(ld(R.key[k]), ld(R.key[k] + 16));
        const unsigned w = (uint16_t)_mm_cvtsi128_si32(
            _mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1))));
        R.best[q] = w | R.rel[k][w & 31] << 16;
      }
      // Jobs whose least key is too high end here. For the others the partner site `you` follows from the anchor and
      // the offsets of the key; the earlier of the two sites gives the rows of the tile, the later one its columns.
      for (int q = 0; q < m; q += 8) {
        const Y two = ld(R.best + q), key = both(two, low), k = ld(R.k + q), me = ld(R.one + q), bu = ld(R.bu + q),
                bv = ld(R.bv + q);
        const unsigned on = _bzhi_u32(255, std::min(m - q, 8)), go = on & bits(over(bar, key));
        const Y you = sub(
                    _mm256_add_epi16(me, _mm256_shuffle_epi8(
                                             two, _mm256_setr_epi32(0x80038002, 0x80078006, 0x800b800a, 0x800f800e,
                                                                    0x80038002, 0x80078006, 0x800b800a, 0x800f800e))),
                    both(same(both(key, all(1)), nil()), all16(WIN))),
                u = _mm256_sub_epi16(_mm256_min_epu16(me, you), all16(UP)),
                v = _mm256_sub_epi16(_mm256_max_epu16(me, you), all16(VP)), d = _mm256_sub_epi16(v, u),
                g = any(_mm256_slli_epi32(any(_mm256_slli_epi32(both(k, all(RUN - 1)), 5), both(key, all(31))), 16),
                        _mm256_min_epu16(_mm256_subs_epu16(_mm256_min_epu16(d, swap(d)), all16(2)), all(15))),
                w = close(go);
        done(on & ~go, k, bu, bv);
        st(R.k + c, by(k, w));
        st(R.one + c, by(me, w));
        st(R.bu + c, by(bu, w));
        st(R.bv + c, by(bv, w));
        st(R.u + c, by(u, w));
        st(R.v + c, by(v, w));
        st(R.g + c, by(g, w));
        c += __builtin_popcount(go);
      }
      for (int q = 0; q < c; q++) {
        const unsigned k = (uint8_t)R.k[q], u = R.u[q], v = R.v[q];
        const Res *x = R.r[0][k], *y = R.r[1][k],
                  *p[4] = {x + (u & 0xffff), y + (u >> 16), x + (v & 0xffff), y + (v >> 16)};
        for (int z = 0; z < 4; z++) R.p[q][z] = p[z];
        R.key[0][R.g[q] >> 16] = 0xffff;  // the key is spent
      }
      // In the first round the sites of the next run are prefetched on the way.
      tiles(R, c, par, nullptr, t == 1 ? next : 0, [&](int k) __attribute__((always_inline)) { ahead(at + RUN + k); });
      m = 0;
      // A window replaces the job's best if its sum is over 7 and over the best so far; jobs still short of par.enough
      // go into the next round.
      for (int q = 0; q < c; q += 8) {
        const auto [sum, rows, du, dv] = eight(R.best + q);
        const Y k = ld(R.k + q), won = both(over(sum, all(7)), over(sum, _mm256_srli_epi32(k, 24))),
                nk = pick(won,
                          any(any(both(k, all(255)), _mm256_slli_epi32(rows, 8)),
                              _mm256_slli_epi32(any(_mm256_slli_epi32(sum, 8), sub(sum, rows)), 16)),
                          k),
                bu = pick(won, add(ld(R.u + q), du), ld(R.bu + q)), bv = pick(won, add(ld(R.v + q), dv), ld(R.bv + q)),
                one = ld(R.one + q);
        const unsigned on = _bzhi_u32(255, std::min(c - q, 8)), again = t < par.tries ? on & bits(over(enough, nk)) : 0;
        const Y w = close(again);
        done(on & ~again, nk, bu, bv);
        st(R.k + m, by(nk, w));
        st(R.one + m, by(one, w));
        st(R.bu + m, by(bu, w));
        st(R.bv + m, by(bv, w));
        m += __builtin_popcount(again);
      }
    }
    emit(Found{R.f[0][0], R.f[0][1], R.f[0][2], R.f[0][3], f[0]},
         Found{R.f[1][0], R.f[1][1], R.f[1][2], R.f[1][3], f[1]});
  }
}
}  // namespace y

using y::Y, y::pack, y::Lists, y::lay, y::stretches, y::done, y::spots, y::BRIEF, y::fits, y::Run, y::tiles, y::window,
    y::lines;

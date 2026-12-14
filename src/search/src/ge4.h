// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// ge4.h: the encoder kernels of ge3.h (16-bit words) on 512-bit vectors, for the builds that have them.
// A vector holds a block of 16 residues; a tile is 16 residues x 2 points. The results are the same bytes as those of
// ge3.h: all sums are exact, and a half of a tile that ge3.h would not compute has weight zero.
// The two long layers take two blocks at a time; where a dot product of words is one instruction, two rows of every
// three are multiplied in pairs (Winograd, IEEE Trans Comput C-17:693, 1968).
// Lane orders, masks and byte offsets belong to this file; its other numbers are those of ge3.h.

namespace g2 {
namespace f3 {
namespace z {
#if SS_NATIVE
#define GE4_ONE 1  // a word dot product with its sum is one instruction (vpdpwssd)
#else
#define GE4_ONE 0
#endif
typedef __m512i Z;  // 512 bits of integers: 32 words or 16 lanes of 32 bits
typedef __m512 S;  // 16 floats

// Bytes of a row of two blocks and of a tile; OFF: an entry of a list of places is record << OFF | mask.
enum { ROW = 128, TIL = 256, OFF = 12 };

// Short names for the 512-bit intrinsics, like those that namespace g2 has for 256 bits.
FI Z ld(const void* p) { return _mm512_loadu_si512(p); }

FI void st(void* p, Z a) { _mm512_storeu_si512(p, a); }

FI S lf(const float* p) { return _mm512_loadu_ps(p); }

// The four bytes at p in all 16 lanes.
FI Z b4(const void* p) {
  int x;
  memcpy(&x, p, 4);
  return _mm512_set1_epi32(x);
}

// The 16 bytes at p in all four 128-bit lanes.
FI Z b16(const void* p) { return _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*)p)); }

// The low 128 bits of a in all four 128-bit lanes.
FI Z all4(Y a) { return _mm512_broadcast_i32x4(_mm256_castsi256_si128(a)); }

FI Z w1(int a) { return _mm512_set1_epi16(a); }

FI Z c1(int a) { return _mm512_set1_epi8(a); }

FI Z d1(int a) { return _mm512_set1_epi32(a); }

FI S r1(float a) { return _mm512_set1_ps(a); }

FI Z zero() { return _mm512_setzero_si512(); }

FI Z mr(Z a, Z b) { return _mm512_mulhrs_epi16(a, b); }  // words: a * b >> 15, rounded

FI Z aw(Z a, Z b) { return _mm512_add_epi16(a, b); }

FI Z sw(Z a, Z b) { return _mm512_sub_epi16(a, b); }

FI Z as(Z a, Z b) { return _mm512_adds_epi16(a, b); }  // signed words, saturating

FI Z au(Z a, Z b) { return _mm512_adds_epu16(a, b); }  // unsigned words, saturating

FI Z ad(Z a, Z b) { return _mm512_add_epi32(a, b); }

FI Z pk(Z a, Z b) { return _mm512_packs_epi32(a, b); }  // 32 to 16 bits, saturating, per 128-bit lane

FI Z dw(Z a, Z b) { return _mm512_madd_epi16(a, b); }  // products of word pairs, summed into 32 bits

FI Z sh(Z a, Z b) { return _mm512_shuffle_epi8(a, b); }  // byte shuffle within 128-bit lanes

FI Z lo(Z a, Z b) { return _mm512_min_epi16(a, b); }

FI Z hi(Z a, Z b) { return _mm512_max_epi16(a, b); }

FI Z cv(S a) { return _mm512_cvtps_epi32(a); }  // floats rounded to 32-bit integers

// The shuffle pattern g2::zip() in all four 128-bit lanes.
FI Z zip() { return all4(g2::zip()); }

// The low word of every 32-bit lane, copied into both words of the lane.
FI Z low(Z a) { return sh(a, all4(lanes(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13))); }

// 16 floats rounded and saturated to words, each word twice in its 32-bit lane.
FI Z twice(S a) {
  Z t = cv(a);
  t = pk(t, t);
  return _mm512_unpacklo_epi16(t, t);
}

// Clamps words to 0 .. TOP.
FI Z clip(Z a) { return lo(hi(a, zero()), w1(TOP)); }

// 16 bytes widened to 32-bit lanes.
FI Z letters(const uint8_t* aa) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)aa)); }

// Component of the word vector (x, y, z) along the axis whose x, y, z lie at e, e + 64, e + 128 (scale 32767).
FI Z turned(Z x, Z y, Z z, const char* e) { return as(as(mr(x, ld(e)), mr(y, ld(e + 64))), mr(z, ld(e + 128))); }

// Stores the four 128-bit lanes of a into four consecutive records, REC bytes apart.
FI void quarters(char* p, Z a) {
  UNR for (int l = 0; l < 4; l++) _mm_storeu_si128((__m128i*)(p + REC * l), l == 0   ? _mm512_castsi512_si128(a)
                                                                            : l == 1 ? _mm512_extracti32x4_epi32(a, 1)
                                                                            : l == 2 ? _mm512_extracti32x4_epi32(a, 2)
                                                                                     : _mm512_extracti32x4_epi32(a, 3));
}

// s += a . b: word pairs are multiplied and summed into the 32-bit lanes.
FI void dpw(Z& s, Z a, Z b) {
#if GE4_ONE
  __asm__("vpdpwssd %2, %1, %0" : "+v"(s) : "v"(a), "v"(b));
#else
  Z t;
  __asm__("vpmaddwd %3, %2, %1\n\tvpaddd %1, %0, %0" : "+v"(s), "=&v"(t) : "v"(a), "v"(b));
#endif
}

// The same with the word pair at b in all lanes.
FI void dpb(Z& s, Z a, const char* b) {
#if GE4_ONE
  __asm__("vpdpwssd %2%{1to16%}, %1, %0" : "+v"(s) : "v"(a), "m"(*(const char(*)[4])b));
#else
  Z t;
  __asm__("vpbroadcastd %3, %1\n\tvpmaddwd %2, %1, %1\n\tvpaddd %1, %0, %0"
          : "+v"(s), "=&v"(t)
          : "v"(a), "m"(*(const char(*)[4])b));
#endif
}

// Arithmetic shift right of all 32-bit lanes by the count stored at k.
FI Z down(Z a, const char* k) {
  Z t;
  __asm__("vpsravd %2%{1to16%}, %1, %0" : "=v"(t) : "v"(a), "m"(*(const char(*)[4])k));
  return t;
}

// a shifted by the count at k and b by that at k + far, packed to saturated words and reordered by zip().
FI Z both(Z a, Z b, const char* k, int far) { return sh(pk(down(a, k), down(b, k + far)), zip()); }

// Tables that this form needs beside Net.
struct More {
  const char *b, *d;
  alignas(64) char mask[18][64];  // masks of tiles, by halves
  int32_t side[2][8];  // list entries of the places beside a block
  alignas(64) char w[24576];  // the long layers, in tiles of eight columns
};

// x, y, z of 16 points.
struct V {
  S x, y, z;
};

// Coordinates of residues i .. i + 15 from the three arrays p[0], p[1], p[2].
FI V l3(const float* const* p, int i) { return {lf(p[0] + i), lf(p[1] + i), lf(p[2] + i)}; }

FI V sub(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

FI V mul(V a, S s) { return {a.x * s, a.y * s, a.z * s}; }

FI S fm(S a, S b, S c) { return _mm512_fmadd_ps(a, b, c); }

FI S fs(S a, S b, S c) { return _mm512_fmsub_ps(a, b, c); }

FI S dot(V a, V b) { return fm(a.z, b.z, fm(a.y, b.y, a.x * b.x)); }

// k / |a|; the squared length is taken as 1e-12 at least.
FI S over(float k, V a) { return r1(k) / _mm512_sqrt_ps(_mm512_max_ps(dot(a, a), r1(1e-12f))); }

// Swaps neighbouring 128-bit lanes (0 with 1, 2 with 3).
FI S turn(S a) { return _mm512_shuffle_f32x4(a, a, 0xB1); }

// b where the mask bit is set, else a.
FI V pick(__mmask16 m, V a, V b) {
  return {_mm512_mask_blend_ps(m, a.x, b.x), _mm512_mask_blend_ps(m, a.y, b.y), _mm512_mask_blend_ps(m, a.z, b.z)};
}

// A short layer: NT tiles of four columns as they lie in Net, all at once. A tile: four start sums | 16 rows of four
// word pairs | for each two columns: shifts (at 0 and 8) and 16 bytes of factors. x: 16 input rows of word pairs, sx
// bytes apart; o: 2 * NT vectors of two columns each, clamped to 0 .. TOP.
template <int NT> FI void brief(const char* w, const char* x, long sx, char* o) {
  enum { SIZE = 16 + 16 * 16 + 64 };

  Z a[4 * NT];
  UNR for (int c = 0; c < 4 * NT; c++) a[c] = b4(w + SIZE * (c / 4) + 4 * (c % 4));
  w += 16;
  _Pragma("GCC unroll 1") for (int k = 0; k < 16; k += 2) UNR for (int j = 0; j < 2; j++, w += 16, x += sx) {
    const Z v = ld(x);
    UNR for (int c = 0; c < 4 * NT; c++) dpb(a[c], v, w + SIZE * (c / 4) + 4 * (c % 4));
  }
  UNR for (int j = 0; j < 2 * NT; j++) {
    const char* k = w + SIZE * (j / 2) + 32 * (j % 2);
    st(o + 64 * j, clip(mr(pk(down(a[2 * j], k), down(a[2 * j + 1], k + 8)), b16(k + 16))));
  }
}

// Bytes of a tile of eight columns of a long layer: 32 bytes of start sums, 32 of start sums for rows taken in pairs |
// ROWS rows of eight word pairs | for each two columns: shifts, factors, zero point (32 bytes in FORM 3, else 16).
template <int ROWS, int FORM> constexpr int size() { return 64 + 32 * ROWS + (FORM == 3 ? 128 : 64); }

// Turns the sums a, b of two columns into words. FORM 4: shifts (k, k + 4) and factor (k + 8). Otherwise the larger of
// two such terms (the second from k + 12 on) plus the zero point at k + 24, clamped to 0 .. TOP.
template <int FORM> FI Z ending(Z a, Z b, const char* k) {
  const Z t = mr(both(a, b, k, 4), b4(k + 8));
  return FORM == 4 ? t : clip(as(hi(t, mr(both(a, b, k + 12, 4), b4(k + 20))), b4(k + 24)));
}

// A long layer (32 columns) on one block, two tiles at a time. x0: ROWS rows, ROW bytes apart; o: 16 vectors of two
// columns each, so bytes apart.
template <int ROWS, int FORM> NI void single(const char* w, const char* x0, char* o, long so) {
  enum { SIZE = size<ROWS, FORM>() };

  _Pragma("GCC unroll 1") for (int t = 0; t < 2; t++, w += 2 * SIZE, o += 8 * so) {
    Z a[16];
    const char *x = x0, *y = w + 64;
    UNR for (int c = 0; c < 16; c++) a[c] = b4(w + SIZE * (c / 8) + 4 * (c % 8));
    _Pragma("GCC unroll 1") for (int k = 0; k < ROWS; k += 2) UNR for (int j = 0; j < 2; j++, y += 32, x += ROW) {
      const Z v = ld(x);
      UNR for (int c = 0; c < 16; c++) dpb(a[c], v, y + SIZE * (c / 8) + 4 * (c % 8));
    }
    UNR for (int j = 0; j < 8; j++)
        st(o + j * so, ending<FORM>(a[2 * j], a[2 * j + 1], y + SIZE * (j / 4) + (FORM == 3 ? 32 : 16) * (j % 4)));
  }
}
#if GE4_ONE
// Load, broadcast, addition and dot product as volatile asm: couple() keeps them in the order as written.
FI Z held(const char* p) {
  Z r;
  __asm__ volatile("vmovdqu64 %1, %0" : "=v"(r) : "m"(*(const char(*)[64])p));
  return r;
}

FI Z wide(const char* p) {
  Z r;
  __asm__ volatile("vpbroadcastd %1, %0" : "=v"(r) : "m"(*(const char(*)[4])p));
  return r;
}

FI Z plus(Z a, Z b) {
  Z r;
  __asm__ volatile("vpaddw %2, %1, %0" : "=v"(r) : "v"(a), "v"(b));
  return r;
}

FI void more(Z& s, Z a, Z b) { __asm__ volatile("vpdpwssd %2, %1, %0" : "+v"(s) : "v"(a), "v"(b)); }

// A long layer on two blocks at once, tile by tile. Of every three rows the first two (x, y; weights u, v) go in pairs:
// x u + y v = (x + v)(y + u) - x y - u v, so that the additions run beside the dot products. The sums of x y are taken
// once (less) and subtracted from the tile's start sums for rows in pairs; the third row and the last ROWS % 3 rows are
// plain dot products.
template <int ROWS, int FORM> NI void couple(const char* w, const char* x0, char* o, long so) {
  enum { SIZE = size<ROWS, FORM>(), N3 = ROWS / 3 };

  // Sum of x y over the paired rows, for each of the two blocks.
  Z q[4] = {};
  UNR for (int i = 0; i < N3; i++) UNR for (int r = 0; r < 2; r++)
      dpw(q[i % 2 * 2 + r], ld(x0 + ROW * 3 * i + 64 * r), ld(x0 + ROW * (3 * i + 1) + 64 * r));
  alignas(64) char less[2][64];
  UNR for (int r = 0; r < 2; r++) st(less[r], ad(q[r], q[2 + r]));
  _Pragma("GCC unroll 1") for (int t = 0; t < 4; t++, w += SIZE, o += 4 * so) {
    Z a[16];
    const char *x = x0, *y = w + 64;
    UNR for (int c = 0; c < 8; c++) {
      const Z s = b4(w + 32 + 4 * c);
      UNR for (int r = 0; r < 2; r++) a[2 * c + r] = _mm512_sub_epi32(s, ld(less[r]));
    }
    _Pragma("GCC unroll 1") for (int k = 0; k < N3; k++, y += 96, x += 3 * ROW) {
      Z v[6];
      UNR for (int j : {0, 2, 1, 3, 4, 5}) v[j] = held(x + 64 * j);
      UNR for (int c = 0; c < 8; c++) {
        const int d = (c + 4) % 8;  // the column that gets its third row in this step
        const Z u0 = wide(y + 4 * c), u1 = wide(y + 32 + 4 * c), p0 = plus(v[0], u1), p1 = plus(v[2], u0),
                u2 = wide(y + 64 + 4 * d), p2 = plus(v[1], u1), p3 = plus(v[3], u0);
        more(a[2 * d], v[4], u2);
        more(a[2 * d + 1], v[5], u2);
        more(a[2 * c], p0, p1);
        more(a[2 * c + 1], p2, p3);
      }
    }
    UNR for (int j = 0; j < ROWS % 3; j++, y += 32, x += ROW) {
      const Z v0 = ld(x), v1 = ld(x + 64);
      UNR for (int c = 0; c < 8; c++) {
        const Z u = b4(y + 4 * c);
        dpw(a[2 * c], v0, u);
        dpw(a[2 * c + 1], v1, u);
      }
    }
    UNR for (int j = 0; j < 8; j++)
        st(o + j / 2 * so + 64 * (j % 2),
           ending<FORM>(a[j / 2 * 4 + j % 2], a[j / 2 * 4 + 2 + j % 2], y + (FORM == 3 ? 32 : 16) * (j / 2)));
  }
}
#endif
// A long layer on n (1 or 2) blocks that lie side by side in rows of ROW bytes.
template <int ROWS, int FORM> FI void layer(const char* w, const char* x, char* o, long so, int n) {
#if GE4_ONE
  if (n > 1) return couple<ROWS, FORM>(w, x, o, so);
#endif
  for (int r = 0; r < n; r++) single<ROWS, FORM>(w, x + 64 * r, o + 64 * r, so);
}

// Geometry of the 16 residues from i on (A: x, y, z of CA). Writes rows of w.ca, each word twice in its lane: 0-2 CA
// times 8 unit_of(s), 7-9 times 4, 10-12 times 1/16; 6 the number of the piece between chain breaks (-1 outside the
// chain). Also the points, one for two residues, into the records and w.far, and the bounding spheres w.g and w.hs.
// EDGE: the block touches an end of the chain. pieces, least and most run on from block to block.
template <bool EDGE> FI void points(const Geo& s, const Near& nr, const Work& w, const float* const* A, int L, int i,
                                    int& pieces, R& least, R& most) {
  const S U = r1(4 * unit_of(s)), half = r1(0.5f), rough = r1(unit_of(s) / 16);
  S w0 = lf(IX.share[1][0]), w1_ = lf(IX.share[1][1]);
  V c = l3(A, i), b, last;
  const __mmask16 in = upto(L - i);
  // Places behind the chain take the coordinates of the last residue; residues before the first or behind the last get
  // weight zero.
  if (EDGE) {
    last = {r1(A[0][L - 1]), r1(A[1][L - 1]), r1(A[2][L - 1])};
    const Z back = _mm512_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
    b = i ? l3(A, i - 2)
          : V{_mm512_permutexvar_ps(back, c.x), _mm512_permutexvar_ps(back, c.y), _mm512_permutexvar_ps(back, c.z)};
    c = pick(in, last, c);
    w0 = _mm512_maskz_mov_ps(in, w0);
    w1_ = _mm512_maskz_mov_ps(upto(L + 2 - i) & ~upto(2 - i), w1_);
  } else b = l3(A, i - 2);
  const V cu = mul(c, U);
  int32_t* to = w.ca + i;
  st(to, low(cv(cu.x + cu.x)));
  st(to + w.row, low(cv(cu.y + cu.y)));
  st(to + 2 * w.row, low(cv(cu.z + cu.z)));
  st(to + 7 * w.row, low(cv(cu.x)));
  st(to + 8 * w.row, low(cv(cu.y)));
  st(to + 9 * w.row, low(cv(cu.z)));
  st(to + 10 * w.row, low(cv(c.x * rough)));
  st(to + 11 * w.row, low(cv(c.y * rough)));
  st(to + 12 * w.row, low(cv(c.z * rough)));
  // A chain break: the squared distance to the next CA exceeds nr.brk. The count stands in both words of a lane.
  const V dn = sub(l3(A, i + 1), c);
  const unsigned bk = mask_bits(_mm512_cmp_ps_mask(dot(dn, dn), r1(nr.brk), _CMP_GT_OQ));
  Z pc = d1(pieces);
  if (bk) {
    alignas(64) int t[16];
    for (int l = 0; l < 16; l++) t[l] = pieces, pieces += (bk >> l & 1) * 0x10001;
    pc = ld(t);
  }
  st(to + 6 * w.row, EDGE ? _mm512_mask_blend_epi32(in, d1(-1), pc) : pc);
  // A point is a weighted sum of two residue pairs: its own (weights w0) and the pair before it (b, two residues back,
  // weights w1_). Both lanes of the pair get it.
  auto mix = [&](S p, S q) {
    const S y = fm(p, w0, q * w1_);
    return y + _mm512_permute_ps(y, 0xB1);
  };
  V p = {mix(c.x, b.x), mix(c.y, b.y), mix(c.z, b.z)};
  // At the ends the weights that remain are scaled to sum 1; a point without any weight is the last residue.
  if (EDGE) {
    const S all = mix(r1(1), r1(1)), inv = r1(1) / all;
    p = pick(_mm512_cmp_ps_mask(all, _mm512_setzero_ps(), _CMP_GT_OQ), last, mul(p, inv));
  }
  // For each record (four residues, two points) the words x0 x1 y0 y1 z0 z1 0 0, scaled by k.
  auto words = [&](S k) {
    return sh(_mm512_mask_blend_epi32(0xaaaa, cv(p.x * k), cv(p.y * k)),
              all4(lanes(0, 1, 8, 9, 4, 5, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1))) |
           sh(cv(p.z * k), all4(lanes(-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1, -1, -1)));
  };
  quarters(w.pair + REC * (i / 4) + PX, words(U));
  st(w.far + i, words(rough));
  // c8: centre of each eight CA; cg: centre of the two points of a record; f: the largest squared distance from the
  // centre, in lanes 0, 1 of each 128 bits for the record, in lanes 2, 3 for the eight residues.
  auto s8 = [](S a) {
    a = a + _mm512_permute_ps(a, 0xB1);
    a = a + _mm512_permute_ps(a, 0x4E);
    return (a + turn(a)) * r1(0.125f);
  };
  auto s2 = [&](S a) { return (a + _mm512_permute_ps(a, 0x4E)) * half; };
  const V c8 = {s8(c.x), s8(c.y), s8(c.z)}, cg = {s2(p.x), s2(p.y), s2(p.z)}, d8 = sub(c, c8), dg = sub(p, cg);
  const S a8 = dot(d8, d8), ag = dot(dg, dg),
          m = _mm512_max_ps(_mm512_shuffle_ps(ag, a8, 0x44), _mm512_shuffle_ps(ag, a8, 0xEE)),
          n = _mm512_max_ps(m, _mm512_permute_ps(m, 0xB1)),
          f = _mm512_mask_blend_ps(0xcccc, n, _mm512_max_ps(n, turn(n)));
  auto xyz = [](V c) { return _mm512_mask_blend_ps(0x4444, _mm512_mask_blend_ps(0x2222, c.x, c.y), c.z); };
  auto h0 = [](S a) { return _mm512_castps512_ps256(a); };
  auto h1 = [](S a) { return _mm512_extractf32x8_ps(a, 1); };
  // From here on on 256 bits, as in ge3.h: radii (stored ones at most 120), the bounding box of the chain, and the
  // spheres scaled by 128. w.g: rows x, y, z, radius, a word a record; w.hs: centre and radius + reach of each eight
  // residues.
  const S x8 = xyz(c8), xg = xyz(cg);
  const R fine = g2::r1(128.f), r0 = _mm256_sqrt_ps(_mm256_blend_ps(h0(f), h1(f), 0xAA)),
          r = _mm256_min_ps(r0, g2::r1(120.f)), reach = g2::r1(reach_of(s) + 0.15f);
  const R mid = _mm256_blend_ps(h0(x8), h1(x8), 0xF0),
          rh = _mm256_blend_ps(_mm256_permute_ps(r0, 0xAA), _mm256_permute_ps(r0, 0xFF), 0xF0);
  least = _mm256_min_ps(least, mid - rh);
  most = _mm256_max_ps(most, mid + rh);
  const Y g = _mm256_blend_epi16(
      g2::cv(_mm256_blend_ps(h0(xg), _mm256_permute_ps(r, 0), 0x88) * fine),
      _mm256_slli_epi32(g2::cv(_mm256_blend_ps(h1(xg), _mm256_permute_ps(r, 0x55), 0x88) * fine), 16), 0xAA);
  const __m128i g0 = _mm256_castsi256_si128(g), g1 = _mm256_extracti128_si256(g, 1);
  const __m128d xy = _mm_castsi128_pd(_mm_unpacklo_epi16(g0, g1)), zr = _mm_castsi128_pd(_mm_unpackhi_epi16(g0, g1));
  int16_t* q = w.g + i / 4;
  _mm_storel_pd((double*)q, xy);
  _mm_storeh_pd((double*)(q + w.gr), xy);
  _mm_storel_pd((double*)(q + 2 * w.gr), zr);
  _mm_storeh_pd((double*)(q + 3 * w.gr), zr);
  g2::st(w.hs + i / 2, g2::low(g2::cv(_mm256_blend_ps(mid, _mm256_min_ps(rh, g2::r1(120.f)) + reach, 0x88) * fine)));
}

// Fills the geometry of a chain in w: points() block by block, w.wide, the local frame of every residue (w.e) and rows
// 3-5 of w.ca.
NI void places(const Ge& G, const GeIn& in, Work& w) {
  const Geo& s = *G.geo;
  const Near& nr = *G.near;
  const int L = in.L, n = (end_of(s, L) + 15) / 16 * 16;
  int pieces = 0;
  R least = g2::r1(1e9f), most = g2::r1(-1e9f);
  const float *const N[3] = {in.p[0][0], in.p[0][1], in.p[0][2]}, *const A[3] = {in.p[1][0], in.p[1][1], in.p[1][2]},
                     *const C[3] = {in.p[2][0], in.p[2][1], in.p[2][2]};
  // Piece number -1 in the 16 places before the first block and behind the last.
  st(w.ca + 6 * w.row - 16, d1(-1));
  st(w.ca + 6 * w.row + n, d1(-1));
  int i = 16;
  z::points<true>(s, nr, w, A, L, 0, pieces, least, most);
  for (; i + 16 <= L; i += 16) z::points<false>(s, nr, w, A, L, i, pieces, least, most);
  for (; i < n; i += 16) z::points<true>(s, nr, w, A, L, i, pieces, least, most);
  alignas(32) float d[8];
  _mm256_store_ps(d, _mm256_max_ps(most, g2::turn(most)) - _mm256_min_ps(least, g2::turn(least)));
  // wide: the bounding box spans 200 or more along an axis, 90 or more where the chain has breaks.
  w.wide = !(std::max({d[0], d[1], d[2]}) < (pieces ? 90 : 200));
  const int m = 16 * w.nb;
  const S U = r1(unit_of(s)), i0 = r1(nr.ideal[0]), i1_ = r1(nr.ideal[1]), eight = r1(8);
  // Frames, 256 residues at a time through the scratch w.t. First pass: difference and sum of the unit vectors from N
  // to CA and from C to CA.
  for (int j0 = 0; j0 < m; j0 += 256) {
    const int j1 = std::min(m, j0 + 256);
    float* t = (float*)w.t;
    for (int j = j0; j < j1; j += 16, t += 96) {
      const V ca = l3(A, j), u = sub(ca, l3(N, j)), v = sub(ca, l3(C, j)), c = mul(v, over(1, v));
      const S ra = over(1, u);
      const S x[6] = {fs(u.x, ra, c.x), fs(u.y, ra, c.y), fs(u.z, ra, c.z),
                      u.x * ra + c.x,   u.y * ra + c.y,   u.z * ra + c.z};
      UNR for (int k = 0; k < 6; k++) _mm512_storeu_ps(t + 16 * k, x[k]);
    }
    t = (float*)w.t;
    // Second pass: e0 = the difference, e1 = the sum, both normalised, e2 = e0 x e1; scale 32767, each word twice, nine
    // vectors (576 bytes) a block.
    for (int j = j0; j < j1; j += 16, t += 96) {
      char* e = w.e + 36 * j;
      const V a = {lf(t), lf(t + 16), lf(t + 32)}, b = {lf(t + 48), lf(t + 64), lf(t + 80)},
              e0 = mul(a, over(32767.f, a)), h = mul(b, over(1, b)), e1 = mul(h, r1(32767.f)),
              e2 = {fs(e0.y, h.z, e0.z * h.y), fs(e0.z, h.x, e0.x * h.z), fs(e0.x, h.y, e0.y * h.x)},
              cu = mul(l3(A, j), U);
      auto put = [&](int c, V x) {
        st(e + 64 * c, twice(x.x));
        st(e + 64 * c + 64, twice(x.y));
        st(e + 64 * c + 128, twice(x.z));
      };
      put(0, e0);
      put(3, e1);
      put(6, e2);
      // Rows 3-5 of w.ca, the point cb: 8 * (CA * unit_of(s) + ideal[0] e1 + ideal[1] e2).
      int32_t* cb = w.ca + 3 * w.row + j;
      st(cb, low(cv(eight * fm(i0, e1.x, fm(i1_, e2.x, cu.x)))));
      st(cb + w.row, low(cv(eight * fm(i0, e1.y, fm(i1_, e2.y, cu.y)))));
      st(cb + 2 * w.row, low(cv(eight * fm(i0, e1.z, fm(i1_, e2.z, cu.z)))));
    }
  }
}

// Channel values of the points. p and q hold two channels each in the layout that brief() writes; a point sums its own
// residue pair (weights at k, scale 32768) and the pair before it (weights at k + 32). was carries the sums of the
// previous block over the boundary. Result: for each channel a lane with the record's two points.
FI Z mean4(Z p, Z q, const char* k, Z& was) {
  auto two = [&](const char* k) {
    return pk(_mm512_srai_epi32(dw(p, b16(k)), 15), _mm512_srai_epi32(dw(q, b16(k + 16)), 15));
  };
  const Z next = two(k + 32),
          r = as(two(k), _mm512_slli_epi32(next, 16) | _mm512_srli_epi32(_mm512_alignr_epi32(next, was, 12), 16));
  was = next;
  return r;
}

// All ones in the words of the first n residues of a block, in the layout that brief() writes.
FI Z inside(int n) {
  const Z m = _mm512_movm_epi32(upto(n));
  return pk(m, m);
}

// Local features of every residue (FE rows of 64 bytes a block in w.fe), the first short layer on them, and the means
// of its output over the residues of each point, which go to the records (w.pair): eight plain channels at bytes 0-31,
// then the x, y and z of four channels times an axis at 32, 48 and 64.
NI void features(const Ge& G, const Net& n, const GeIn& in, Work& w) {
  const Geo& geo = *G.geo;
  const long row = w.row;
  const int L = in.L;
  const Z c1_ = w1(lrintf(geo.cb[0] * 32767)), c2 = w1(lrintf(geo.cb[1] * 32767)), base = d1(n.pl[1 + (in.pred != 0)]);
  Z was[5] = {};  // carries of the five calls of mean4
  alignas(64) char t[6][64];
  char* pair = w.pair;
  for (int b = 0; 2 * b < w.ng; b++, pair += 4 * REC) {
    char* out = w.fe + 64L * FE * b;
    const char* e = w.e + 576 * b;
    if (b < w.nb) {
      const int i = 16 * b;
      const int32_t* ca = w.ca + i;
      const Z ox = ld(ca), oy = ld(ca + row), oz = ld(ca + 2 * row), op = ld(ca + 6 * row);
      __mmask32 m;
      // Rows 0-11: four pairs of neighbours along the chain (n.off; one in the low, one in the high word): the vector
      // from the residue's CA to the neighbour's CA (p = 3: to rows 3-5 of w.ca) in the residue's frame, times n.mul;
      // the product is zero where the neighbour lies in another piece.
      UNR for (int p = 0; p < 4; p++) {
        const int32_t *a = ca + n.off[2 * p], *c = ca + n.off[2 * p + 1];
        auto two = [&](int r) { return _mm512_mask_blend_epi16(0xaaaaaaaa, ld(a + r * row), ld(c + r * row)); };
        auto up = [&](Z d) { return p & 1 ? _mm512_slli_epi16(d, p / 2 + 1) : d; };
        const Z x = up(sw(two(p / 3 * 3), ox)), y = up(sw(two(p / 3 * 3 + 1), oy)), z = up(sw(two(p / 3 * 3 + 2), oz));
        m = _mm512_cmpeq_epi16_mask(two(6), op);
        UNR for (int k = 0; k < 3; k++)
            st(out + 64 * (3 * p + k),
               clip(as(_mm512_maskz_mulhrs_epi16(m, turned(x, y, z, e + 192 * k), d1(n.mul[3 * p + k])),
                       d1(n.nought[3 * p + k]))));
      }
      // Row 12: pLDDT; row 13: n.pl[3] where a neighbour of the last pair lies in another piece. Both 0 .. 127 << 7.
      const Z pl = sh(letters(in.plddt + i), all4(lanes(-1, 0, -1, 0, -1, 4, -1, 4, -1, 8, -1, 8, -1, 12, -1, 12)));
      auto byte = [&](Z a, int k) { return _mm512_slli_epi16(lo(hi(aw(a, d1(n.nought[k])), zero()), w1(127)), 7); };
      st(out + 768, byte(aw(mr(pl, d1(n.pl[0])), base), 12));
      st(out + 832, byte(_mm512_mask_blend_epi16(m, d1(n.pl[3]), zero()), 13));
      // Rows 14 and 15: the table entries of the residue's letter.
      const Z l = letters(in.aa + i);
      UNR for (int r = 0; r < 2; r++)
          st(out + 896 + 64 * r,
             _mm512_permutex2var_epi32(ld(n.tab[r]), l, _mm512_broadcast_i64x4(g2::ld(n.tab[r] + 64))));
      brief<3>(n.a, out, 64, t[0]);
    }
    // in_ clears residues beyond L; packed brings axis words (twice a lane) into the layout that brief() writes.
    const Z in_ = inside(L - 16 * b), packed = all4(lanes(0, 1, 4, 5, 8, 9, 12, 13, 0, 1, 4, 5, 8, 9, 12, 13));
    auto get = [&](int r) { return ld(t[r]) & in_; };
    quarters(pair, mean4(get(0), get(1), n.mean[0][0][0], was[0]));
    quarters(pair + 16, mean4(get(2), get(3), n.mean[0][0][0], was[1]));
    const Z x = get(4), y = get(5);
    // The channels of t[4] times e0, those of t[5] times cb[0] e1 + cb[1] e2, component by component.
    UNR for (int f = 0; f < 3; f++) {
      const Z u = mr(x, sh(ld(e + 64 * f), packed)),
              v = mr(y, sh(aw(mr(ld(e + 192 + 64 * f), c1_), mr(ld(e + 384 + 64 * f), c2)), packed));
      quarters(pair + 32 + 16 * f, mean4(u, v, n.mean[0][1][0], was[2 + f]));
    }
  }
}

// Candidate point pairs for block b (16 residues). Fills w.cand[0] with entries record offset << OFF | mask offset:
// q[0]..q[1] are the pairs before the block, q[1]..q[2] those after it; the mask blanks a half block (8 residues) that
// does not reach the pair. The pairs beside the block come from n.side and stand at both ends of the list. Returns the
// number of candidates that ge3.h would try for this block; the caller holds it against w.room.
FI long cull(const More& n, const Work& w, int b, int32_t** q) {
  const int np = 2 * w.ng, nv = (np + 31) / 32;
  const int16_t *gx = w.g, *gy = gx + w.gr, *gz = gy + w.gr, *gr = gz + w.gr;
  const uint32_t tail = ~0u >> (32 * nv - np);
  const int32_t* s = w.hs + 8 * b;  // two half blocks: x, y, z, radius, each as a pair of words
  auto sq = [](Z a, Z b) {
    const Z d = sw(a, b);
    return mr(d, d);
  };
  int32_t* c = w.cand[0];
  uint32_t* had = (uint32_t*)w.cand[1];  // per 32 pairs and half block: bits of the pairs reached
  long tried = 14, before = 0;
  Z at = _mm512_mullo_epi32(ld(IX.lane), d1(REC << OFF));  // entries of 16 successive pairs, mask offset 0
  const Z step = d1(16 * REC << OFF), one = d1(64), two = d1(128);
  for (int v = 0; v < nv; v++) {
    const Z x = ld(gx + 32 * v), y = ld(gy + 32 * v), z = ld(gz + 32 * v), r = ld(gr + 32 * v);
    const int from = 4 * b - 2 - 32 * v;  // first pair beside the block, relative to this vector
    // Clears the bits m placed at pair from + by of this vector: the pairs beside the block. The offset of 8 and the
    // limit of 40 keep the shift valid where these pairs lie outside the vector.
    auto bar = [&](uint64_t m, int by) { return ~uint32_t(m << std::min(from + by + 8u, 40u) >> 8); };
    // Half block h reaches a pair if their spheres overlap: (r + r of the half)^2 exceeds the squared distance of the
    // centres, in saturating words. The bits are kept in had[].
    auto in = [&](int h) {
      const int32_t* t = s + 4 * h;
      const Z u = aw(r, b4(t + 3)),
              d = _mm512_subs_epu16(mr(u, u), au(au(sq(x, b4(t)), sq(y, b4(t + 1))), sq(z, b4(t + 2))));
      return had[2 * v + h] = _cvtmask32_u32(_mm512_test_epi16_mask(d, d)) & (v + 1 < nv ? ~0u : tail) & bar(63, 2 * h);
    };
    const uint32_t m0 = in(0), m1 = in(1), u = (m0 | m1) & bar(255, 0);
    tried += __builtin_popcount(m0) + __builtin_popcount(m1);
    before += __builtin_popcount(_bzhi_u32(u, std::min(std::max(from, 0), 32)));
    UNR for (int k = 0; k < 2; k++) {
      const __mmask16 a = m0 >> 16 * k, e = m1 >> 16 * k;
      const unsigned x = u >> 16 * k & 0xffff;
      // Mask offset 0: both halves reach the pair; 64: the first alone; 128: the second alone.
      st(c, _mm512_maskz_compress_epi32(
                x, _mm512_mask_blend_epi32(e, ad(at, one), _mm512_mask_blend_epi32(a, ad(at, two), at))));
      c += __builtin_popcount(x);
      at = ad(at, step);
    }
  }
  had[2 * nv] = 0;  // read below where f lies past the last vector
  const int p = 4 * b - 2, f = 4 * b + 4;
  const Y base = g2::d1(4 * REC * b << OFF), by = g2::d1(64);
  const Y e0 = g2::ad(g2::ld(n.side[0]), base), e1 = g2::ad(g2::ld(n.side[1]), base);
  // Pairs beside the block: the fixed entries of n.side, moved on by one mask (64 bytes) where the farther half block
  // reaches the pair too.
  g2::st(w.cand[0] - 8, _mm256_mask_add_epi32(e0, (had[2 * (p >> 5) + 1] >> (p & 31) & 3) << 2, e0, by));
  g2::st(c, _mm256_mask_add_epi32(e1, (had[2 * (f >> 5)] >> (f & 31) & 3) << 3, e1, by));
  q[0] = w.cand[0] - 6;
  q[1] = w.cand[0] + before;
  q[2] = c + 5;
  return tried;
}

// Makes the tiles of block b from the lists of cull(). First pass: squared distances of the 16 residues to both points
// of each pair (w.code); a pair is near if some lane is under n.both, far if some lane is only under TOP / 2. Second
// pass: a tile of four vectors, the radial weight and the weight times the three components of the direction in the
// residue's frame; near pairs give a tile in T[0] and in T[1], far ones in T[1] alone. n0, n1: fill of T[0] and T[1], 4
// a tile (n1 is also the byte offset in w.of).
template <bool WIDE>
NI void tiles(const Net& n, const More& mo, const Work& w, int b, int32_t* const* q, long& n0, long& n1) {
  const int32_t* ca = w.ca + 7 * w.row + 16 * b;
  const char *e = w.e + 576 * b, *pair = w.pair + PX, *mask = mo.mask[0];
  const Z px = ld(ca), py = ld(ca + w.row), pz = ld(ca + 2 * w.row), top = w1(TOP / 2);
  char* code = w.code;
  int64_t *near[2], *far[2];
  long k = 0;
  const long room = w.kept[1] - w.kept[0];
  {
    const Z both = w1(n.both);
    UNR for (int c = 0; c < 2; c++) {
      int64_t *a = w.kept[0] + 2 * c * room, *f = a + room;
      for (const int32_t* p = q[c]; p != q[c + 1]; p++) {
        const long g = *p >> OFF;
        auto way = [&](const char* r, Z p) __attribute__((always_inline)) {
          const Z d = sw(b4(r), p);
          return as(d, d);
        };
        const Z x = way(pair + g, px), y = way(pair + g + 4, py), z = way(pair + g + 8, pz);
        // mask ORed in: all ones = out of reach
        Z s = au(au(mr(x, x), mr(y, y)), mr(z, z)) | ld(mask + (*p & (1 << OFF) - 1));
        if (WIDE) {
          // WIDE: a second, coarser set of coordinates (w.far; rows 3 to 5 from ca) excludes a lane that lies more than
          // 400 of its units from the pair on any axis.
          const int32_t* u = w.far + 4 * (g / REC);
          auto d = [&](int k) { return _mm512_abs_epi16(sw(b4(u + k), ld(ca + (3 + k) * w.row))); };
          s = _mm512_mask_blend_epi16(
              _mm512_cmpgt_epu16_mask(_mm512_max_epu16(_mm512_max_epu16(d(0), d(1)), d(2)), w1(400)), s, d1(-1));
        }
        st(code + k, s);
        const unsigned x0 = _cvtmask32_u32(_mm512_cmplt_epu16_mask(s, both)) != 0,
                       x1 = _cvtmask32_u32(_mm512_cmplt_epu16_mask(s, top)) != 0;
        // Entry: record offset << 32 | offset in code. It is stored at the end of both lists; only the pointer of the
        // list that keeps it moves on.
        *a = *f = (int64_t)g << 32 | k;
        k += 64;
        a += x0;
        f += x1 - x0;
      }
      near[c] = a;
      far[c] = f;
    }
  }
  // Where a weight is not zero, neither the difference vector nor its rotation into the frame overflows 16 bits, so the
  // additions below need not saturate.
  const Z low = b4(n.shell[0]), mid = b4(n.shell[1]), one = w1(ONE), s2 = b4(n.shell[2]), s3 = b4(n.shell[3]),
          s4 = b4(n.shell[4]), s5 = b4(n.shell[5]);
  char *T0 = w.T[0] + 64 * n0, *T1 = w.T[1] + 64 * n1;
  int32_t* of = (int32_t*)((char*)w.of + n1);
  auto tile = [&](int64_t x, auto two) __attribute__((always_inline)) {
    const long g = x >> 32;
    auto way = [&](const char* r, Z p) __attribute__((always_inline)) {
      const Z d = sw(b4(r), p);
      return aw(d, d);
    };
    // t: the squared distance held between low and top, measured from mid; s: a cubic in t with the coefficients
    // n.shell[2..5].
    const Z t = _mm512_slli_epi16(sw(hi(_mm512_min_epu16(ld(code + (uint32_t)x), top), low), mid), 3),
            s = aw(mr(aw(mr(aw(mr(t, s5), s4), t), s3), t), s2), dx = way(pair + g, px), dy = way(pair + g + 4, py),
            dz = way(pair + g + 8, pz);
    auto in = [&](const char* e) __attribute__((always_inline)) {
      return aw(aw(mr(dx, ld(e)), mr(dy, ld(e + 64))), mr(dz, ld(e + 128)));
    };
    const Z u = in(e), v = in(e + 192), r = in(e + 384);  // the difference vector in the residue's frame
    auto put = [&](char*& o, Z a) __attribute__((always_inline)) {
      st(o, _mm512_srli_epi16(a, 3));
      st(o + 64, mr(a, u));
      st(o + 128, mr(a, v));
      st(o + 192, mr(a, r));
      o += TIL;
    };
    // Weight of the inner shell: s clipped to 0..ONE; of the outer shell: ONE - |s|, not under 0.
    if (two) put(T0, lo(hi(s, zero()), one));
    put(T1, _mm512_subs_epu16(one, _mm512_abs_epi16(s)));
    *of++ = g;
  };
  _Pragma("GCC unroll 1") for (int c = 0; c < 2; c++) {
    const int64_t *a = w.kept[0] + 2 * c * room, *f = a + room;
    int32_t* at = w.ends[b].at[0][c];
    const long na = 4 * (near[c] - a);
    // at[0], at[1], at[2]: start, end of the near and end of the far tiles of this side in T[1] and w.of; at[3]: end in
    // T[0].
    at[0] = n1;
    at[1] = n1 + na;
    at[2] = n1 += na + 4 * (far[c] - f);
    at[3] = n0 += na;
    for (; a != near[c]; a++) tile(*a, std::true_type());
    for (; f != far[c]; f++) tile(*f, std::false_type());
  }
}

// The tiles of shell t of one side as a List: pointers to the ends of the tiles and of their record offsets, and a
// negative index that runs up to 0. t = 0: the near tiles in T[0]; t = 1: all tiles in T[1].
FI List list(const Work& w, const int32_t* at, int t) {
  return {w.T[t] + 64L * at[3 - t], (const char*)w.of + at[1 + t], at[0] - at[1 + t]};
}

// Turns two vectors of 32-bit sums into one row of interleaved words: down() with the constants at k and k + 8, then
// factor (k + 16), offset (k + 20) and a clip to 0..TOP.
FI void put(Z x, Z y, const char* k, char* out) { st(out, clip(as(mr(both(x, y, k, 8), b4(k + 16)), b4(k + 20)))); }

// Byte offset in a pair record of axis entry j: component j / 2 % 3 of vector j % 2 + j / 6 * 2.
constexpr int axis(int j) { return 32 + j % 2 * 4 + j / 2 % 3 * 16 + j / 6 * 8; }

// Sums over the tiles of a list; each 32-bit lane adds both points of a pair. a[3 c + f]: channel c (the first four)
// times component f of the weighted direction, which makes six rows of words; s[0..7]: weight times the eight channels;
// s[8..8 + N): weight times N axis entries.
template <int N> FI void pass(const List& l, const char* pair, Z* a, Z* s) {
  UNR for (int j = 0; j < 12; j++) a[j] = zero();
  UNR for (int j = 0; j < 8 + N; j++) s[j] = zero();
  for (long i = l.i; i; i += 4) {
    int g;
    memcpy(&g, l.of + i, 4);
    const char *r = pair + g, *t = l.t + 64 * i;
    asm("" : "+r"(r), "+r"(t));  // forces both addresses into registers
    const Z w = ld(t), x = ld(t + 64), y = ld(t + 128), z = ld(t + 192);
    UNR for (int c = 0; c < 4; c++) {
      const Z m = b4(r + 4 * c);
      dpw(a[3 * c], m, x);
      dpw(a[3 * c + 1], m, y);
      dpw(a[3 * c + 2], m, z);
      dpw(s[c], m, w);
    }
    UNR for (int j = 4; j < 8 + N; j++) dpb(s[j], w, r + (j < 8 ? 4 * j : axis(j - 8)));
  }
}

// Writes the twelve direction sums of pass() as six rows: row j holds component j % 3 of two channels side by side.
FI void ways(const Z* a, const char* k, char* out) {
  UNR for (int j = 0; j < 6; j++) put(a[j / 3 * 6 + j % 3], a[j / 3 * 6 + 3 + j % 3], k + PUT * j, out + ROW * j);
}

// Six axis sums (three components of two vectors) are scaled down, rotated into the residue's frame e, then scaled,
// offset and clipped component by component: three rows.
FI void spin(const Z* a, const char* e, const char* k, char* out) {
  Z v[3];
  UNR for (int f = 0; f < 3; f++) v[f] = both(a[2 * f], a[2 * f + 1], k, 8);
  UNR for (int f = 0; f < 3; f++)
      st(out + ROW * f, clip(as(mr(turned(v[0], v[1], v[2], e + 192 * f), b4(k + 16 + 8 * f)), b4(k + 20 + 8 * f))));
}

// Neighbour sums of one side of a block for the first long layer. Inner shell: six direction rows, four channel rows,
// two times three rows of rotated axes (16 rows); outer shell: six, four and three rows. fr: the frames of the block;
// k: the scaling constants: six put(), twice (two put(), one spin()), then ten put() and one spin().
NI void sums1(const Work& w, const int32_t* at, const char* fr, const char* k, char* out) {
  enum { D = 2 * PUT + SPIN };  // bytes of constants of two put() and one spin()

  Z a[12], s[14];
  const List l = z::list(w, at, 0), m = z::list(w, at, 1);
  pass<0>(l, w.pair, a, s);
  ways(a, k, out);
  k += 6 * PUT;
  UNR for (int j = 0; j < 4; j++) put(s[2 * j], s[2 * j + 1], k + j % 2 * D + j / 2 * PUT, out + ROW * (6 + j));
  UNR for (int j = 0; j < 12; j++) a[j] = zero();
  for (long i = l.i; i; i += 4) {
    int g;
    memcpy(&g, l.of + i, 4);
    const char* r = w.pair + g;
    asm("" : "+r"(r));
    const Z x = ld(l.t + 64 * i);
    UNR for (int j = 0; j < 12; j++) dpb(a[j], x, r + axis(j));
  }
  UNR for (int d = 0; d < 2; d++) spin(a + 6 * d, fr, k + d * D + 2 * PUT, out + ROW * (10 + 3 * d));
  k += 2 * D;
  out += 16 * ROW;
  pass<6>(m, w.pair, a, s);
  ways(a, k, out);
  k += 6 * PUT;
  UNR for (int j = 0; j < 4; j++) put(s[2 * j], s[2 * j + 1], k + PUT * j, out + ROW * (6 + j));
  spin(s + 8, fr, k + 4 * PUT, out + ROW * 10);
}

// Neighbour sums of one side and shell t for the second long layer: six direction rows and four channel rows.
FI void sums2(const Work& w, const int32_t* at, int t, const char* k, char* out) {
  Z a[12], s[8];
  pass<0>(z::list(w, at, t), w.pair, a, s);
  ways(a, k, out);
  UNR for (int j = 0; j < 4; j++) put(s[2 * j], s[2 * j + 1], k + PUT * (6 + j), out + ROW * (6 + j));
}

// First round, block by block: candidates, tiles, the rows of features and of neighbour sums of both sides; the first
// long layer then takes two blocks at a time and writes w.l2. Returns false as soon as the candidates tried pass
// w.room.
template <bool WIDE> NI bool hidden(const Net& n, const More& mo, Work& w, int L) {
  long n0 = 0, n1 = 0, tried = 0;
  for (int b = 0; b < w.nb; b++) {
    char* t = w.t + 64 * (b & 1);  // this block's half of the input rows of two blocks
    int32_t* q[3];
    const long more = cull(mo, w, b, q);
    if ((tried += more) > w.room) return false;
    w.ready(n0, n1, more + 17, TIL);
    UNR for (int r = 0; r < FE; r++) st(t + ROW * r, ld(w.fe + 64L * FE * b + 64 * r));
    tiles<WIDE>(n, mo, w, b, q, n0, n1);
    for (int k = 0; k < 2; k++) sums1(w, w.ends[b].at[0][k], w.e + 576 * b, n.one[k], t + ROW * (FE + N1 * k));
    if (b & 1 || b + 1 == w.nb) layer<FE + 2 * N1, 3>(mo.b, w.t, w.l2 + 64 * (b & ~1), w.ld, (b & 1) + 1);
  }
  // The first eight rows get a fill value before residue 0 and behind residue L - 1: last() also reads them one residue
  // to either side (4 bytes a residue).
  UNR for (int r = 0; r < 8; r++) memcpy(w.l2 + r * w.ld - 4, n.fill + r, 4),
      memcpy(w.l2 + r * w.ld + 4 * L, n.fill + r, 4);
  return true;
}

// Second round of point channels: a short layer on the rows of w.l2, its zero point (n.none) taken off, zero beyond L,
// averaged by mean4(), clipped and written to bytes 0..31 of the four pair records of each block.
NI void channels(const Net& n, Work& w, int L) {
  Z was[2] = {};
  alignas(64) char t[4][64];
  char* pair = w.pair;
  for (int b = 0; 2 * b < w.ng; b++, pair += 4 * REC) {
    if (b < w.nb) brief<2>(n.c, w.l2 + 64 * b, w.ld, t[0]);
    const Z in = inside(L - 16 * b);
    auto get = [&](int r) { return sw(ld(t[r]), b16(n.none[r])) & in; };
    UNR for (int r = 0; r < 2; r++)
        quarters(pair + 16 * r, lo(hi(mean4(get(2 * r), get(2 * r + 1), n.mean[1][r][0], was[r]), w1(-ONE)), w1(TOP)));
  }
}

// Normalising factor of each residue, in both words of its lane: end[34] / sqrt(half the sum of squares * end[36] +
// end[35]), at most 32767. The sum runs over the 32 columns of the 16 rows at x without the first column, and saturates
// at 2^31 - 1.
FI Z factor(const Net& n, const char* x) {
  const Z most = d1(0x7fffffff);
  Z q[2];
  UNR for (int g = 0; g < 16; g++) {
    const Z v = ld(x + ROW * g), t = dw(g ? v : v & d1(~0xffff), v);
    q[g & 1] = g < 2 ? t : _mm512_min_epu32(ad(q[g & 1], t), most);
  }
  auto f = [&](int k) { return _mm512_castsi512_ps(b4(n.end[k])); };
  const Z r = cv(_mm512_min_ps(
      f(34) / _mm512_sqrt_ps(_mm512_cvtepi32_ps(ad(_mm512_srli_epi32(q[0], 1), _mm512_srli_epi32(q[1], 1))) * f(36) +
                             f(35)),
      r1(32767.f)));
  return r | _mm512_slli_epi32(r, 16);
}

// Writes the planes of one block, l bytes apart. Each column is multiplied by the factor f, scaled and offset (n.end),
// packed to a signed byte and stored in seven bits as byte / 2 + 64: eight planes of four columns a residue. The ninth
// plane holds the letter in its low five bits and a 32-bit term above them.
FI void planes(const Net& n, const char* x, Z f, const uint8_t* aa, uint8_t* p, long l, Z t0, Z t1, Z by, Z sum) {
  auto on = [&](const char* x, int k) { return aw(mr(mr(ld(x), f), b4(n.end[k])), b4(n.end[k + 1])); };
  Z s = zero();
  UNR for (int g = 0; g < 8; g++) {
    const Z y = sh(_mm512_packs_epi16(on(x + 2 * ROW * g, 4 * g), on(x + 2 * ROW * g + ROW, 4 * g + 2)), zip());
    const Z u = (_mm512_srli_epi16(y, 1) & c1(127)) ^ c1(64);
    st(p + g * l, u);
    s = aw(s, _mm512_maddubs_epi16(u, c1(1)));  // sum of the stored bytes
  }
  const Z c = letters(aa);
  // The first column as a signed byte, plus what the letter adds (lookup in t0, t1), not under -127; the term is
  // end[37] + this byte * by + the byte sums * sum, shifted down by 2.
  Z a = lo(hi(on(x, 32), w1(-128)), w1(127));
  a = _mm512_max_epi8(_mm512_adds_epi8(a, sh(t0, c) ^ sh(t1, _mm512_sub_epi8(c, c1(16)))), c1(-127));
  const Z t = ad(ad(b4(n.end[37]), dw(_mm512_srai_epi16(_mm512_slli_epi16(a, 8), 8), by)), dw(s, sum));
  st(p + 8 * l, (c & d1(31)) | (_mm512_srai_epi32(t, 2) & d1(~31)));
}

// Second round, two blocks at a time: the input rows from w.l2 and the neighbour sums of both sides and shells, the
// second long layer and the normalising factors. The planes of two blocks are written one turn later, from the other of
// the two buffers z.
NI void last(const Ge& G, const Net& n, const More& mo, Work& w, GeWork& gw) {
  alignas(64) char z[2][16 * ROW];
  Z f[2] = {};
  const char* b0 = G.blob + G.op[10].s;
  alignas(16) char t[32];
  const int both = G.blob[G.op[10].w + 33] - 255 * 65536;
  // Table of 32 letters for two byte shuffles: the upper half is stored XORed with the lower, so that sh(t0, c) ^
  // sh(t1, c - 16) gives entry c for every c under 32.
  for (int k = 0; k < 32; k++) t[k] = b0[4 * k] ^ (k < 16 ? 0 : b0[4 * k - 64]);
  const Z t0 = b16(t), t1 = b16(t + 16), by = d1(both & 65535), sum = w1(both >> 16);
  for (int b = 0; b < w.nb + 2; b += 2) {
    const int m = std::min(w.nb - b, 2);
    const Z g[2] = {f[0], f[1]};
    char* o = z[b / 2 & 1];
    for (int h = 0; h < m; h++) {
      const char* x = w.l2 + 64 * (b + h);
      char* to = w.t + 64 * h;
      // Rows 0..23: the first eight rows of l2 at the residue before, the residue itself and the one after; rows
      // 24..31: rows 8..15 of l2.
      UNR for (int r = 0; r < 32; r++)
          st(to + ROW * r, ld(x + (r < 24 ? r % 8 : r - 16) * w.ld + (r < 24 ? r / 8 * 4 - 4 : 0)));
      for (int k = 0; k < 4; k++)
        z::sums2(w, w.ends[b + h].at[0][k / 2], k & 1, n.two[k / 2] + 10 * PUT * (k & 1), to + ROW * (32 + 10 * k));
    }
    if (m > 0) {
      layer<32 + 2 * N2, 4>(mo.d, w.t, o, ROW, m);
      UNR for (int h = 0; h < 2; h++) f[h] = factor(n, o + 64 * h);
    }
    if (b)
      for (int h = 0; h < std::min(w.nb - b + 2, 2); h++)
        planes(n, z[b / 2 + 1 & 1] + 64 * h, h ? g[1] : g[0], gw.in->aa + 16 * (b - 2 + h), gw.zp + 64 * (b - 2 + h),
               gw.zld, t0, t1, by, sum);
  }
}

// Encodes the chain of L residues in gw.in into the planes gw.zp. The scratch lies in gw.mem2, which grows as needed
// and stays for the next chain. Returns false, before any plane is written, if the candidates tried pass w.room.
bool run(const Ge& G, const Net& n, const More& mo, GeWork& gw, int L) {
  Work w;
  w.nb = (L + 15) / 16;  // blocks of 16 residues
  w.nh = (L + 7) / 8;  // half blocks of 8 residues
  w.ng = groups(*G.geo, L);
  w.room = ROOM * w.nh + 1024;
  // np: room for point pairs; most: bound on the tiles
  const size_t nb = w.nb + 1, np = 2 * w.ng + 32, most = std::min<size_t>(w.room + 16, nb * np);
  w.row = 16 * nb + 48;
  w.gr = 4 * nb + 16;
  w.ld = 64 * (nb + 1 | 1);
  // Sizes of the scratch arrays in the order of the take() calls below; each is rounded up to 64 bytes and followed by
  // 64 spare bytes.
  const size_t part[] = {ROW * 80,
                         64 * FE * nb,
                         REC * (4 * nb + 8),
                         576 * nb,
                         16 * (size_t)w.ld + 64,
                         52 * (size_t)w.row,
                         32 * nb,
                         4 * np + 128,
                         np + 64,
                         64 * (nb + 1),
                         8 * (size_t)w.gr,
                         sizeof(Ends) * nb,
                         64 * np,
                         32 * np};
  size_t need = 0;
  for (size_t x : part) need += (x + 63) / 64 * 64 + 64;
  if (need > gw.cap2) {
    free(gw.mem2);
    gw.cap2 = (need + need / 2 + 4095) & ~(size_t)4095;
    gw.mem2 = (char*)aligned_alloc(64, gw.cap2);
  }
  char* q = gw.mem2;
  int k = 0;
  auto take = [&] {
    char* r = q;
    q += (part[k++] + 63) / 64 * 64 + 64;
    return r;
  };
  w.t = take();
  w.fe = take();
  w.pair = take() + 2 * REC;
  w.e = take();
  w.l2 = take() + 64;
  w.ca = (int32_t*)take() + 16;
  w.hs = (int32_t*)take();
  w.cand[0] = (int32_t*)take() + 16;
  w.cand[1] = (int32_t*)take() + 2;
  w.far = (int32_t*)take() + 16;
  w.g = (int16_t*)take();
  w.ends = (Ends*)take();
  w.code = take();
  w.kept[0] = (int64_t*)take();
  w.kept[1] = w.kept[0] + np;
  w.tile = gw.tile;
  w.of = (int32_t*)gw.tile[2].room(4 * most + 128);
  w.T[0] = gw.tile[0].room(TIL * most + 128);
  w.T[1] = gw.tile[1].room(TIL * most + 1088 + 128) + 1088;  // 17 cache lines on: other cache sets than T[0]
  w.cand[1][-1] = 0;  // cull() reads it for block 0
  // Zeroes the records just outside the point pairs, two before and four behind, which the entries beside the end
  // blocks may name.
  auto none = [&] {
    for (int p : {-2, -1, 2 * w.ng, 2 * w.ng + 1, 2 * w.ng + 2, 2 * w.ng + 3}) memset(w.pair + REC * p, 0, REC);
  };
  z::places(G, *gw.in, w);
  z::features(G, n, *gw.in, w);
  none();
  if (!(w.wide ? hidden<true>(n, mo, w, L) : hidden<false>(n, mo, w, L))) return false;
  z::channels(n, w, L);
  none();
  last(G, n, mo, w, gw);
  return true;
}

// Relays the weights of a long layer from the layout of Net (eight tiles of four columns) to that of this file (four of
// eight): start sums | the same for rows taken by pairs, less the products of the paired weights | rows | end constants
// of each two columns. Moves w past what it wrote. Returns false if a weight is too large (32767 - TOP or more in size)
// for input plus weight to fit a word.
bool relay(const char* from, int rows, int form, char*& w) {
  const int end = form == 3 ? 80 : 32, size = 16 + 16 * rows + 2 * end;
  bool ok = true;
  for (int c = 0; c < 32; c++) {
    const char* s = from + c / 4 * size;
    char* t = w + c / 8 * (64 + 32 * rows + (form == 3 ? 128 : 64));
    uint32_t bias;
    memcpy(&bias, s + c % 4 * 4, 4);
    memcpy(t + c % 8 * 4, &bias, 4);
    auto at = [&](int r, int h) { return (int)((const int16_t*)(s + 16))[8 * r + c % 4 * 2 + h]; };
    for (int r = 0; r < rows; r++) {
      memcpy(t + 64 + 32 * r + c % 8 * 4, s + 16 + 16 * r + c % 4 * 4, 4);
      ok &= std::max(std::abs(at(r, 0)), std::abs(at(r, 1))) < 32767 - TOP;
    }
    // of each three rows, the first two go as a pair
    for (int r = 0; r + 2 < rows; r += 3) bias -= at(r, 0) * at(r + 1, 0) + at(r, 1) * at(r + 1, 1);
    memcpy(t + 32 + c % 8 * 4, &bias, 4);
    const char* e = s + 16 + 16 * rows + c % 4 / 2 * end + c % 2 * 8;
    char* k = t + 64 + 32 * rows + c % 8 / 2 * (form == 3 ? 32 : 16);
    for (int h = 0; h < (form == 3 ? 2 : 1); h++)
      memcpy(k + 12 * h + c % 2 * 4, e + 32 * h, 4), memcpy(k + 12 * h + 8 + c % 2 * 2, e + 32 * h + 16, 2);
    if (form == 3) memcpy(k + 24 + c % 2 * 2, e + 64, 2);
  }
  w += 4 * (64 + 32 * rows + (form == 3 ? 128 : 64));
  return ok;
}

// Builds from a Net what this file needs besides: the masks of whole blocks, the list entries of the pairs beside a
// block and the relaid weights of the two long layers. Memory from aligned_alloc; null if relay() refuses the weights.
More* make(const Net& n) {
  More& m = *(More*)memset(aligned_alloc(64, sizeof(More)), 0, sizeof(More));
  char* w = m.w;
  // The 18 masks of a block, for either half: 7 = all lanes pass (zeros), 8 = none passes (all ones), else the number
  // of a mask of Net.
  const char of[18][2] = {{7, 7}, {7, 8}, {8, 7}, {0, 8}, {0, 7}, {1, 8}, {1, 7}, {2, 0}, {3, 1},
                          {8, 2}, {8, 3}, {4, 8}, {5, 8}, {6, 4}, {8, 5}, {7, 5}, {8, 6}, {7, 6}};
  for (int k = 0; k < 36; k++) {
    const int a = of[k / 2][k % 2];
    char* to = m.mask[k / 2] + k % 2 * 32;
    if (a < 7) memcpy(to, n.mask[a], 32);
    else memset(to, 7 - a, 32);
  }
  // Entries for the pairs beside a block, relative to its first record: record offset << OFF | 64 * number of the mask.
  for (int j = 0; j < 6; j++)
    m.side[0][2 + j] = REC * (j - 2) * (1 << OFF) + 64 * (j < 2 ? 3 + 2 * j : 5 + j),
                  m.side[1][j] = (REC * (j + 1) << OFF) + 64 * (j < 3 ? 11 + j : 8 + 2 * j);
  m.b = w;
  bool ok = relay(n.b, FE + 2 * N1, 3, w);
  m.d = w;
  ok &= relay(n.d, 32 + 2 * N2, 4, w);
  if (!ok) free(&m);
  return ok ? &m : nullptr;
}
}
}
}  // namespace g2::f3::z

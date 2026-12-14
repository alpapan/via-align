// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// ge3.h: the encoder net of ge.cpp on 256-bit vectors, in 16-bit words where ge.cpp works in bytes.
// Every variable keeps seven further bits, and the weight of a neighbour in space follows its distance continuously, so
// that a chain that is moved in space keeps its encoded planes. The numbers are those of the weight file (make() checks
// its shape). The net runs in integer arithmetic, so every build gives the same values.
// Layout: a block is 16 residues, a half is 8 (one 256-bit vector). A row holds two channels of a residue in 32 bits,
// 64 bytes a block. A point is a weighted mean over four residues; there is one for every two residues.
// A tile is 8 residues x 2 points: the weights, and the weights times the vector to the point in the residue's frame.

namespace g2 {
namespace f3 {
// Fixed-point scales and sizes of the layouts.
enum {
  TOP = 127 << 7,  // largest activation: 127 with seven further bits
  ONE = 1 << 14,  // neighbour weight 1 in fixed point
  REC = 96,  // bytes of the record of a pair of points (Work::pair)
  PX = 80,  // byte offset of the coordinates x x' y y' z z' in a record
  ENT = 128,  // bytes of a tile: weights, then weights times three components
  FE = 16,  // input feature rows of a block
  N1 = 29,  // rows of the first neighbour sums of a class (16 + 13)
  N2 = 20,  // rows of the second neighbour sums of a class (10 + 10)
  ROOM = 128,  // room for tiles per half, as a mean over the chain
  PUT = 24,  // bytes of constants read by one put()
  SPIN = 40
};

// s += a x b: products of 16-bit words, summed two by two into the 32-bit lanes of s. Written as inline assembly that
// updates s in place, so that the compiler does not spill the sums.
FI void dpw(Y& s, Y a, Y b) {
#ifdef __AVX512VNNI__
  __asm__("vpdpwssd %2, %1, %0" : "+v"(s) : "v"(a), "v"(b));
#elif SS_AVX2
  Y t;
  __asm__("vpmaddwd %3, %2, %1\n\tvpaddd %1, %0, %0" : "+x"(s), "=&x"(t) : "x"(a), "x"(b));
#else
  s = ad(s, dw(a, b));
  SS_HOLDX(s);
#endif
}

// dpw() with b read from 32 bytes of memory.
FI void dpm(Y& s, Y a, const char* b) {
#ifdef __AVX512VNNI__
  __asm__("vpdpwssd %2, %1, %0" : "+v"(s) : "v"(a), "m"(*(const __m256i_u*)b));
#elif SS_AVX2
  Y t;
  __asm__("vpmaddwd %3, %2, %1\n\tvpaddd %1, %0, %0" : "+x"(s), "=&x"(t) : "x"(a), "m"(*(const __m256i_u*)b));
#else
  dpw(s, a, ld(b));
#endif
}

// dpw() with the four bytes at b (two words) repeated in all lanes.
FI void dpb(Y& s, Y a, const char* b) {
#ifdef __AVX512VNNI__
  __asm__("vpdpwssd %2%{1to8%}, %1, %0" : "+v"(s) : "v"(a), "m"(*(const char(*)[4])b));
#elif SS_AVX2
  Y t;
  __asm__("vpbroadcastd %3, %1\n\tvpmaddwd %2, %1, %1\n\tvpaddd %1, %0, %0"
          : "+x"(s), "=&x"(t)
          : "x"(a), "m"(*(const char(*)[4])b));
#else
  dpw(s, a, b4(b));
#endif
}

// Arithmetic right shift of all 32-bit lanes by the count in the lower 64 bits at k (16 bytes are loaded).
FI Y down(Y a, const char* k) {
#if SS_AVX2 || SS_NATIVE
  Y t;
  __asm__("vpsrad %2, %1, %0" : "=x"(t) : "x"(a), "m"(*(const __m128i_u*)k));
  return t;
#else
  return _mm256_sra_epi32(a, _mm_loadu_si128((const __m128i*)k));
#endif
}

// Saturating sum of 16-bit words.
FI Y as(Y a, Y b) { return _mm256_adds_epi16(a, b); }

// Limits 16-bit words to 0 .. TOP.
FI Y clip(Y a) { return _mm256_min_epi16(_mm256_max_epi16(a, zero()), w1(TOP)); }

// Component of the vector (x, y, z) along one axis of the residues' frames; the x, y and z components of the axis lie
// at e, e + 64 and e + 128. The sum saturates.
FI Y turned(Y x, Y y, Y z, const char* e) { return as(as(mr(x, ld(e)), mr(y, ld(e + 64))), mr(z, ld(e + 128))); }

// at[m]: for every set bit b of the byte m, in rising order, b * REC / 8. cull() uses it to turn a bit mask of pairs of
// points into a packed list; times 8 the entries are byte offsets of records.
struct Steps {
  uint8_t at[256][8];

  constexpr Steps() : at() {
    for (int m = 0; m < 256; m++)
      for (int b = 0, n = 0; b < 8; b++)
        if (m >> b & 1) at[m][n++] = b * REC / 8;
  }
};

alignas(64) constexpr Steps STEPS;

// The net in the layouts of this file, filled by make().
struct Net {
  const char *a, *b, *c, *d;  // a: the layer of features(), in the format of layer()
  int off[8];  // offsets in Work::ca of the eight chain neighbours of features()
  // mul, nought: factors and offsets of the feature rows. pl: factor of pLDDT, its base without and with in.pred, the
  // value of the chain-break flag.
  int32_t mul[12], nought[14], pl[4], fill[8], none[4][4];
  unsigned both;  // distance code below which a tile enters both tables
  // shell: lower bound, centre and four coefficients of the weight cubic in tiles(); mask: class masks of the pairs of
  // points beside a half; tab: two feature rows by residue letter; mean: shares of residues in their points (mean4).
  alignas(64) char end[38][32], shell[6][32], mask[7][32], tab[2][96], mean[2][2][4][16], one[2][1024], two[2][512],
      w[32768];
};

// Where the tiles of a block lie, by half and class: the first tile, the end of those in both tables and the end of all
// (places in the second table), the end in the first table. A tile counts 4.
struct Ends {
  int32_t at[2][2][4];
};

// The working arrays of one chain.
struct Work {
  // fe: feature rows, 64 * FE bytes a block; pair: records of REC bytes, one for each pair of points; e: frames, 576
  // bytes a block (3 axes x 3 components, a row each); T: the tiles of the two tables; t: scratch; code: distance codes
  // of the tiles under test.
  char *fe, *pair, *e, *T[2], *t, *l2, *code;
  int64_t* kept[2];  // tiles that passed: record offset << 32 | offset in code
  // ca: planes of `row` entries, a residue each: 0-2 CA at 8 x unit_of(), 3-5 virtual CB at the same scale, 6 number of
  // the chain piece, 7-9 CA at 4 x, 10-12 CA at 1/16. hs: sphere of each half (x, y, z, radius + reach). of: record
  // offset of each tile. cand: the lists of cull(). far: coarse coordinates of the points.
  int32_t *ca, *hs, *of, *cand[2], *far;
  int16_t* g;  // spheres of pairs of points: planes x, y, z, radius
  Ends* ends;
  long row, gr, ld, room;  // row, gr: entries between the planes of ca and of g
  int nb, nh, ng;  // nh: halves of residues; 2 * ng: pairs of points
  bool wide;  // the chain spans too far for fine coordinates alone (places())
  GeWork::Tiles* tile;  // page supply of T[0], T[1] and of

  // Makes the pages ready for `more` further tiles of `each` bytes; n0, n1 as in tiles().
  void ready(long n0, long n1, long more, long each) const {
    tile[0].upto(T[0] + each * (n0 / 4 + more));
    tile[1].upto(T[1] + each * (n1 / 4 + more));
    tile[2].upto((char*)of + n1 + 4 * more);
  }
};

// Two vectors of 32-bit sums, shifted down by the counts at k and k + 8, packed to words and multiplied by the 16 bytes
// of factors at k + 16.
FI Y scaled(Y a, Y b, const char* k) { return mr(pk(down(a, k), down(b, k + 8)), b16(k + 16)); }

// The end of a layer for two columns of sums. FORM as in ge.cpp: 3 takes the larger of two scalings and adds an offset,
// 4 does not clip, 1 leaves the words as they are packed (four residues of a column, four of the next); the other forms
// interleave them into a row of two channels a residue.
template <int FORM> FI Y ending(Y a, Y b, const char* k) {
  Y t = scaled(a, b, k);
  if (FORM == 3) t = as(_mm256_max_epi16(t, scaled(a, b, k + 32)), b16(k + 64));
  if (FORM != 4) t = clip(t);
  return FORM == 1 ? t : sh(t, zip());
}

// A dense layer for N vectors of 8 residues: ROWS input rows (even; sx bytes apart at x), nt groups of four output
// columns, each written as two rows (so bytes apart at o). For each group w holds four 32-bit start values, 16 bytes of
// weights for each input row (two words a column), then the constants of ending() for its two rows.
template <int N, int ROWS, int FORM> FI void layer(const char* w, int nt, const char* x, long sx, char* o, long so) {
// On 128-bit builds one vector at a time.
#ifdef SS_128
  if constexpr (N > 1) {
    _Pragma("GCC unroll 1") for (int r = 0; r < N; r++) layer<1, ROWS, FORM>(w, nt, x + 32 * r, sx, o + 32 * r, so);
    return;
  }
#endif
  for (; nt > 0; nt--, o += 2 * so) {
    Y a[4 * N];
    const char* y = x;
    UNR for (int c = 0; c < 4; c++) UNR for (int r = 0; r < N; r++) a[c * N + r] = b4(w + 4 * c);
    w += 16;
    _Pragma("GCC unroll 1") for (int k = 0; k < ROWS; k += 2) UNR for (int j = 0; j < 2; j++, w += 16, y += sx) {
      Y v[N];
      UNR for (int r = 0; r < N; r++) v[r] = ld(y + 32 * r);
      UNR for (int c = 0; c < 4; c++) {
        if (N == 1) {
          dpb(a[c], v[0], w + 4 * c);
          continue;
        }
        const Y k = b4(w + 4 * c);
        UNR for (int r = 0; r < N; r++) dpw(a[c * N + r], v[r], k);
      }
    }
    UNR for (int j = 0; j < 2 * N; j++)
        st(o + j / N * so + 32 * (j % N),
           ending<FORM>(a[j / N * 2 * N + j % N], a[j / N * 2 * N + N + j % N], w + j / N * (FORM == 3 ? 80 : 32)));
    w += FORM == 3 ? 160 : 64;
  }
}

// The fixed-point coordinates of 16 residues from i on, as in ge.cpp but finer: CA eight times as fine for residues near
// in the chain, four times for the tiles, and coarse against differences that wrap round. Also numbers the chain
// pieces, makes the points and the bounding spheres of halves and of pairs of points, and widens the box lo .. hi.
// EDGE: the residues touch the start or the end of the chain; places behind L take the last CA with weight zero.
template <bool EDGE> FI void points(const Geo& s, const Near& nr, const Work& w, const float* const* A, int L, int i,
                                    int& pieces, R& lo, R& hi) {
  const R U = r1(4 * unit_of(s)), own = lf(IX.share[1][0]), next = lf(IX.share[1][1]), half = r1(0.5f),
          fine = r1(128.f), rough = r1(unit_of(s) / 16);
  V ca[2], pj[2], c8[2], cg[2];
  R f[2];
  UNR for (int h = 0; h < 2; h++) {
    const int j = i + 8 * h;
    V c = l3(A, j), b;
    R w0 = own, w1_ = next;
    const Y in = first(L - j);
    V last;
    if (EDGE) {
      last = {r1(A[0][L - 1]), r1(A[1][L - 1]), r1(A[2][L - 1])};
      const R m = _mm256_castsi256_ps(in);
      const Y back = _mm256_setr_epi32(0, 0, 0, 1, 2, 3, 4, 5);
      b = j ? l3(A, j - 2)
            : V{_mm256_permutevar8x32_ps(c.x, back), _mm256_permutevar8x32_ps(c.y, back),
                _mm256_permutevar8x32_ps(c.z, back)};
      c = {_mm256_blendv_ps(last.x, c.x, m), _mm256_blendv_ps(last.y, c.y, m), _mm256_blendv_ps(last.z, c.z, m)};
      w0 = _mm256_and_ps(w0, m);
      w1_ = _mm256_andnot_ps(_mm256_castsi256_ps(first(2 - j)),
                             _mm256_and_ps(w1_, _mm256_castsi256_ps(first(L + 2 - j))));
    } else b = l3(A, j - 2);
    ca[h] = c;
    const V cu = mul(c, U);
    int32_t* to = w.ca + j;
    // CA at three scales: planes 0-2, 7-9 and 10-12 of w.ca.
    st(to, low(cv(cu.x + cu.x)));
    st(to + w.row, low(cv(cu.y + cu.y)));
    st(to + 2 * w.row, low(cv(cu.z + cu.z)));
    st(to + 7 * w.row, low(cv(cu.x)));
    st(to + 8 * w.row, low(cv(cu.y)));
    st(to + 9 * w.row, low(cv(cu.z)));
    st(to + 10 * w.row, low(cv(c.x * rough)));
    st(to + 11 * w.row, low(cv(c.y * rough)));
    st(to + 12 * w.row, low(cv(c.z * rough)));
    // The chain breaks where the squared distance to the next CA exceeds nr.brk; plane 6 numbers the pieces, the same
    // number in both words of a lane. Places behind the end get all bits set.
    const V dn = sub(l3(A, j + 1), c);
    const unsigned bk = _mm256_movemask_ps(_mm256_cmp_ps(dot(dn, dn), r1(nr.brk), _CMP_GT_OQ));
    Y pc = d1(pieces);
    if (bk) {
      alignas(32) int t[8];
      for (int l = 0; l < 8; l++) t[l] = pieces, pieces += (bk >> l & 1) * 0x10001;
      pc = ld(t);
    }
    st(to + 6 * w.row, EDGE ? _mm256_or_si256(pc, _mm256_xor_si256(in, d1(-1))) : pc);
    // A point: the two residues of its own place with weight w0 and the two before them with weight w1_.
    auto mix = [&](R p, R q) {
      const R y = fm(p, w0, q * w1_);
      return y + _mm256_permute_ps(y, 0xB1);
    };
    V p = {mix(c.x, b.x), mix(c.y, b.y), mix(c.z, b.z)};
    // At an edge the weights that are present are normalised; a point without any residue takes the last CA.
    if (EDGE) {
      const R all = mix(r1(1), r1(1)), has = _mm256_cmp_ps(all, _mm256_setzero_ps(), _CMP_GT_OQ), inv = r1(1) / all;
      p = {_mm256_blendv_ps(last.x, p.x * inv, has), _mm256_blendv_ps(last.y, p.y * inv, has),
           _mm256_blendv_ps(last.z, p.z * inv, has)};
    }
    pj[h] = p;
    // The two points of each 128-bit lane as words x x' y y' z z', scaled by k; the last four bytes are zero.
    auto words = [&](R k) {
      return sh(_mm256_blend_epi32(cv(p.x * k), cv(p.y * k), 0xAA),
                lanes(0, 1, 8, 9, 4, 5, 12, 13, -1, -1, -1, -1, -1, -1, -1, -1)) |
             sh(cv(p.z * k), lanes(-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 8, 9, -1, -1, -1, -1));
    };
    char* at = w.pair + REC * (j / 4) + PX;
    halves(at, at + REC, words(U));
    st(w.far + j, words(rough));
    // s8: mean over the eight residues of a half; s2: mean of a pair of points.
    auto s8 = [](R a) {
      a = a + _mm256_permute_ps(a, 0xB1);
      a = a + _mm256_permute_ps(a, 0x4E);
      return (a + turn(a)) * r1(0.125f);
    };
    auto s2 = [&](R a) { return (a + _mm256_permute_ps(a, 0x4E)) * half; };
    c8[h] = {s8(c.x), s8(c.y), s8(c.z)};
    cg[h] = {s2(p.x), s2(p.y), s2(p.z)};
  }
  // Squared radii: the largest distance of a point from the centre of its pair, of a CA from the centre of its half.
  UNR for (int h = 0; h < 2; h++) {
    const V d8 = sub(ca[h], c8[h]), dg = sub(pj[h], cg[h]);
    const R a8 = dot(d8, d8), ag = dot(dg, dg),
            m = _mm256_max_ps(_mm256_shuffle_ps(ag, a8, 0x44), _mm256_shuffle_ps(ag, a8, 0xEE)),
            n = _mm256_max_ps(m, _mm256_permute_ps(m, 0xB1));
    f[h] = _mm256_blend_ps(n, _mm256_max_ps(n, turn(n)), 0xCC);  // lanes: pair of points twice, half twice
  }
  // Lanes of r0: pair of half 0, pair of half 1, half 0, half 1. Stored radii are limited to 120 A.
  const R r0 = _mm256_sqrt_ps(_mm256_blend_ps(f[0], f[1], 0xAA)), r = _mm256_min_ps(r0, r1(120.f)),
          reach = r1(reach_of(s) + 0.15f);
  auto xyz = [](V c) { return _mm256_blend_ps(_mm256_blend_ps(c.x, c.y, 0x22), c.z, 0x44); };
  const R mid = _mm256_blend_ps(xyz(c8[0]), xyz(c8[1]), 0xF0),
          rh = _mm256_blend_ps(_mm256_permute_ps(r0, 0xAA), _mm256_permute_ps(r0, 0xFF), 0xF0);
  lo = _mm256_min_ps(lo, mid - rh);
  hi = _mm256_max_ps(hi, mid + rh);
  // Spheres of the four pairs of points, 128 steps an Angstrom, into the planes of w.g.
  const Y g = _mm256_blend_epi16(
      cv(_mm256_blend_ps(xyz(cg[0]), _mm256_permute_ps(r, 0), 0x88) * fine),
      _mm256_slli_epi32(cv(_mm256_blend_ps(xyz(cg[1]), _mm256_permute_ps(r, 0x55), 0x88) * fine), 16), 0xAA);
  const __m128i g0 = _mm256_castsi256_si128(g), g1 = _mm256_extracti128_si256(g, 1);
  const __m128d xy = _mm_castsi128_pd(_mm_unpacklo_epi16(g0, g1)), zr = _mm_castsi128_pd(_mm_unpackhi_epi16(g0, g1));
  int16_t* to = w.g + i / 4;
  _mm_storel_pd((double*)to, xy);
  _mm_storeh_pd((double*)(to + w.gr), xy);
  _mm_storel_pd((double*)(to + 2 * w.gr), zr);
  _mm_storeh_pd((double*)(to + 3 * w.gr), zr);
  // Spheres of the two halves, their radius widened by the reach of a neighbour, at the same scale.
  st(w.hs + i / 2, low(cv(_mm256_blend_ps(mid, _mm256_min_ps(rh, r1(120.f)) + reach, 0x88) * fine)));
}

// Fills the coordinates, pieces, points and spheres of the chain (points()), decides w.wide, then makes the local frame
// of every residue (w.e, three axes as words scaled by 32767) and its virtual CB.
NI void places(const Ge& G, const GeIn& in, Work& w) {
  const Geo& s = *G.geo;
  const Near& nr = *G.near;
  const int L = in.L, n = (end_of(s, L) + 15) / 16 * 16;
  int pieces = 0;
  R lo = r1(1e9f), hi = r1(-1e9f);
  const float *const N[3] = {in.p[0][0], in.p[0][1], in.p[0][2]}, *const A[3] = {in.p[1][0], in.p[1][1], in.p[1][2]},
                     *const C[3] = {in.p[2][0], in.p[2][1], in.p[2][2]};
  // Piece number -1 before the start and behind the end.
  st(w.ca + 6 * w.row - 8, d1(-1));
  st(w.ca + 6 * w.row + n, d1(-1));
  int i = 16;
  points<true>(s, nr, w, A, L, 0, pieces, lo, hi);
  for (; i + 16 <= L; i += 16) points<false>(s, nr, w, A, L, i, pieces, lo, hi);
  for (; i < n; i += 16) points<true>(s, nr, w, A, L, i, pieces, lo, hi);
  alignas(32) float d[8];
  _mm256_store_ps(d, _mm256_max_ps(hi, turn(hi)) - _mm256_min_ps(lo, turn(lo)));
  // Differences of tile coordinates wrap round at 104 A, those of spheres at 512 A; a chain that extends further than
  // the bound here (lower if it has breaks) is marked wide.
  w.wide = !(std::max({d[0], d[1], d[2]}) < (pieces ? 90 : 200));
  float* t = (float*)w.t;
  const int m = 8 * w.nh;
  const R U = r1(unit_of(s)), i0 = r1(nr.ideal[0]), i1_ = r1(nr.ideal[1]), eight = r1(8);
  // In two passes over up to 128 residues, through the scratch w.t, so that the square roots overlap.
  for (int j0 = 0; j0 < m; j0 += 128) {
    const int j1 = std::min(m, j0 + 128);
    t = (float*)w.t;
    for (int j = j0; j < j1; j += 8, t += 48) {
      // Difference and sum of the unit vectors from N to CA and from C to CA.
      const V ca = l3(A, j), u = sub(ca, l3(N, j)), v = sub(ca, l3(C, j)), c = mul(v, over(1, v));
      const R ra = over(1, u);
      const R x[6] = {fs(u.x, ra, c.x), fs(u.y, ra, c.y), fs(u.z, ra, c.z),
                      u.x * ra + c.x,   u.y * ra + c.y,   u.z * ra + c.z};
      UNR for (int k = 0; k < 6; k++) _mm256_storeu_ps(t + 8 * k, x[k]);
    }
    t = (float*)w.t;
    for (int j = j0; j < j1; j += 8, t += 48) {
      char* e = w.e + 576 * (j / 16) + 4 * (j & 8);
      // Axes: the normalised difference, the normalised sum, and their cross product.
      const V a = {lf(t), lf(t + 8), lf(t + 16)}, b = {lf(t + 24), lf(t + 32), lf(t + 40)},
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
      // Virtual CB: CA plus nr.ideal along the second and third axis, planes 3-5 of w.ca.
      int32_t* cb = w.ca + 3 * w.row + j;
      st(cb, low(cv(eight * fm(i0, e1.x, fm(i1_, e2.x, cu.x)))));
      st(cb + w.row, low(cv(eight * fm(i0, e1.y, fm(i1_, e2.y, cu.y)))));
      st(cb + 2 * w.row, low(cv(eight * fm(i0, e1.z, fm(i1_, e2.z, cu.z)))));
    }
  }
}

// Four channels of the points of a half, from packed words p and q. k holds the shares of two residues in their own
// point (16 bytes for p, 16 for q), and from k + 32 on their shares in the next point; `was` carries what the last
// residues of the half before give to the first point.
FI Y mean4(Y p, Y q, const char* k, Y& was) {
  auto two = [&](const char* k) {
    return pk(_mm256_srai_epi32(dw(p, b16(k)), 15), _mm256_srai_epi32(dw(q, b16(k + 16)), 15));
  };
  const Y next = two(k + 32),
          r = as(two(k), _mm256_or_si256(_mm256_slli_epi32(next, 16),
                                         _mm256_srli_epi32(_mm256_permute2x128_si256(was, next, 0x21), 16)));
  was = next;
  return r;
}

// Makes the FE feature rows of every block, runs the first layer (n.a) on them and writes the means of its twelve
// output channels over the points into the records: bytes 0-31 eight channels, bytes 32-79 the x, y, z components of
// four channels that are multiplied by a direction of the residue's frame.
NI void features(const Ge& G, const Net& n, const GeIn& in, Work& w) {
  const Geo& geo = *G.geo;
  const long row = w.row;
  const int L = in.L;
  const Y c1_ = w1(lrintf(geo.cb[0] * 32767)), c2 = w1(lrintf(geo.cb[1] * 32767)), base = d1(n.pl[1 + (in.pred != 0)]);
  Y was[5] = {};
  alignas(32) char t[6][64];
  char* pair = w.pair;
  for (int b = 0; 2 * b < w.ng; b++) {
    char* rec = w.fe + 64L * FE * b;
    const int nh = std::min(w.nh - 2 * b, 2);
    for (int h = 0; h < nh; h++) {
      const int i = 16 * b + 8 * h;
      const int32_t *ca = w.ca + i, *pc = ca + 6 * row;
      const char* e = w.e + 576 * b + 32 * h;
      char* out = rec + 32 * h;
      const Y ox = ld(ca), oy = ld(ca + row), oz = ld(ca + 2 * row), op = ld(pc);
      Y m;
      // Rows 0-11: the vectors to four pairs of chain neighbours (the last pair: their CB) in the frame of the residue,
      // scaled; the vector is set to zero where the neighbour lies in another piece of the chain, then the offset is
      // added.
      UNR for (int p = 0; p < 4; p++) {
        const int32_t *a = ca + n.off[2 * p], *c = ca + n.off[2 * p + 1];
        auto two = [&](int r) { return _mm256_blend_epi16(ld(a + r * row), ld(c + r * row), 0xAA); };
        auto up = [&](Y d) { return p & 1 ? _mm256_slli_epi16(d, p / 2 + 1) : d; };
        const Y x = up(sw(two(p / 3 * 3), ox)), y = up(sw(two(p / 3 * 3 + 1), oy)), z = up(sw(two(p / 3 * 3 + 2), oz));
        m = _mm256_cmpeq_epi16(two(6), op);
        UNR for (int k = 0; k < 3; k++)
            st(out + 64 * (3 * p + k),
               clip(as(m & mr(turned(x, y, z, e + 192 * k), d1(n.mul[3 * p + k])), d1(n.nought[3 * p + k]))));
      }
      // Row 12: pLDDT, the byte in the upper half of both words of a residue. Row 13: a flag where a neighbour of the
      // last pair lies in another piece.
      const Y pl = sh(b8(in.plddt + i), _mm256_setr_epi8(-1, 0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1, 4,
                                                         -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7));
      auto byte = [&](Y a, int k) {
        return _mm256_slli_epi16(_mm256_min_epi16(_mm256_max_epi16(aw(a, d1(n.nought[k])), zero()), w1(127)), 7);
      };
      st(out + 768, byte(aw(mr(pl, d1(n.pl[0])), base), 12));
      st(out + 832, byte(_mm256_andnot_si256(m, d1(n.pl[3])), 13));
      // Rows 14 and 15: looked up by residue letter in three vectors of eight entries; bits 3 and 4 of the letter
      // choose.
      const Y l = letters(in.aa + i);
      const R by8 = _mm256_castsi256_ps(_mm256_slli_epi32(l, 28)), by16 = _mm256_castsi256_ps(_mm256_slli_epi32(l, 27));
      UNR for (int r = 0; r < 2; r++) {
        auto of = [&](int k) { return _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(ld(n.tab[r] + 32 * k), l)); };
        _mm256_storeu_ps((float*)(out + 896 + 64 * r),
                         _mm256_blendv_ps(_mm256_blendv_ps(of(0), of(1), by8), of(2), by16));
      }
    }
    if (nh > 1) layer<2, FE, 1>(n.a, 3, rec, 64, t[0], 64);
    else if (nh > 0) layer<1, FE, 1>(n.a, 3, rec, 64, t[0], 64);
    // Means over the points; residues behind the end of the chain count as zero.
    for (int h = 0; h < 2; h++, pair += 2 * REC) {
      const Y in_ = pk(first(L - 16 * b - 8 * h), first(L - 16 * b - 8 * h));
      const char* e = w.e + 576 * b + 32 * h;
      auto get = [&](int r) { return ld(t[r] + 32 * h) & in_; };
      halves(pair, pair + REC, mean4(get(0), get(1), n.mean[0][0][0], was[0]));
      halves(pair + 16, pair + REC + 16, mean4(get(2), get(3), n.mean[0][0][0], was[1]));
      const Y x = get(4), y = get(5), packed = lanes(0, 1, 4, 5, 8, 9, 12, 13, 0, 1, 4, 5, 8, 9, 12, 13);
      // Two channels along the first axis, two along the CB direction (geo.cb on the second and third axis).
      UNR for (int f = 0; f < 3; f++) {
        const Y u = mr(x, sh(ld(e + 64 * f), packed)),
                v = mr(y, sh(aw(mr(ld(e + 192 + 64 * f), c1_), mr(ld(e + 384 + 64 * f), c2)), packed));
        halves(pair + 32 + 16 * f, pair + REC + 32 + 16 * f, mean4(u, v, n.mean[0][1][0], was[2 + f]));
      }
    }
  }
}

// For both halves of block b: the pairs of points whose sphere meets that of the half, as byte offsets of their records
// in rising order, in w.cand[h], closed by INT32_MAX. c[h] is left at the closing entry.
FI void cull(const Work& w, int b, int32_t** c) {
  const int np = 2 * w.ng, nv = (np + 15) / 16;
  const int16_t *gx = w.g, *gy = gx + w.gr, *gz = gy + w.gr, *gr = gz + w.gr;
  const unsigned tail = 0xffff >> (16 * nv - np);
  const int32_t* s = w.hs + 8 * b;
  auto sq = [](Y a, Y b) {
    const Y d = sw(a, b);
    return mr(d, d);
  };
  c[0] = w.cand[0];
  c[1] = w.cand[1];
  for (int v = 0; v < nv; v++) {
    const Y x = ld(gx + 16 * v), y = ld(gy + 16 * v), z = ld(gz + 16 * v), r = ld(gr + 16 * v);
    // All ones where the squared distance of the centres is not below the squared sum of the radii (saturating words).
    auto out = [&](const int32_t* s) {
      const Y t = aw(r, b4(s + 3));
      return _mm256_cmpeq_epi16(
          _mm256_subs_epu16(mr(t, t),
                            _mm256_adds_epu16(_mm256_adds_epu16(sq(x, b4(s)), sq(y, b4(s + 1))), sq(z, b4(s + 2)))),
          zero());
    };
    const unsigned both = ~_mm256_movemask_epi8(_mm256_permute4x64_epi64(pb(out(s), out(s + 4)), 0xD8));
    UNR for (int h = 0; h < 2; h++) {
      // The six pairs of points beside the half are left out: tiles() tests them under the masks of the classes.
      const unsigned m =
          both >> 16 * h & (v + 1 < nv ? 0xffffu : tail) & ~(63u << std::min(4 * b + 2 * h + 6u - 16 * v, 24u) >> 8);
      UNR for (int k = 0; k < 2; k++) {
        const unsigned x = m >> 8 * k & 255;
        // Eight bits of the mask become a packed list of record offsets; eight entries are stored, the set bits are
        // kept.
        st(c[h],
           _mm256_slli_epi32(
               ad(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)STEPS.at[x])), d1(2 * REC * v + REC * k)), 3));
        c[h] += __builtin_popcount(x);
      }
    }
  }
  *c[0] = *c[1] = INT32_MAX;
}

// The tiles of half h of block b, by class; within a class those that both tables reach come first. With r the distance
// and shells at R - 2 s, R - s, R: n = (R - s - r) / s, approximated by a cubic of r squared; the weight in the first
// table is n limited to 0 .. 1, in the second 1 - |n|. n0, n1: places in the two tables (4 a tile), moved on. WIDE:
// coarse coordinates are compared too.
template <bool WIDE> NI void tiles(const Net& n, const Work& w, int b, int h, long& n0, long& n1) {
  const int32_t* ca = w.ca + 7 * w.row + 16 * b + 8 * h;
  const char *e = w.e + 576 * b + 32 * h, *pair = w.pair + PX;
  const Y px = ld(ca), py = ld(ca + w.row), pz = ld(ca + 2 * w.row);
  char* code = w.code;
  int64_t *near = w.kept[0], *far = w.kept[1];
  long k = 0;
  const unsigned both = n.both, span = TOP / 2 - both;
  // Twice the difference between the two points at r and the eight residues in p; the doubling saturates.
  auto way = [&](const char* r, Y p) __attribute__((always_inline)) {
    const Y d = sw(b4(r), p);
    return as(d, d);
  };
  // Tests the pair of points at record offset g: stores the squared distances as codes and notes the tile as near
  // (least code below n.both: both tables) or far (below TOP / 2: second table alone). Bits set in `mask` exclude a
  // lane.
  auto test = [&](int g, const char* mask) __attribute__((always_inline)) {
    const Y x = way(pair + g, px), y = way(pair + g + 4, py), z = way(pair + g + 8, pz);
    Y c = _mm256_adds_epu16(_mm256_adds_epu16(mr(x, x), mr(y, y)), mr(z, z));
    if (mask) c = c | ld(mask);
    // Over 400 coarse steps (41 A) on any axis excludes a lane: between what a tile reaches and what wraps round.
    if (WIDE) {
      const int32_t* f = w.far + 4 * (g / REC);
      auto d = [&](int k) { return _mm256_abs_epi16(sw(b4(f + k), ld(ca + (3 + k) * w.row))); };
      c = c | _mm256_cmpgt_epi16(_mm256_min_epu16(_mm256_max_epu16(_mm256_max_epu16(d(0), d(1)), d(2)), w1(32767)),
                                 w1(400));
    }
    st(code + k, c);
    const unsigned m = (uint16_t)_mm_cvtsi128_si32(
        _mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(c), _mm256_extracti128_si256(c, 1))));
    // Without a branch: the entry is written to both lists, and a list moves on only if it keeps the entry.
    *near = *far = (int64_t)g << 32 | k;
    k += 32;
    near += m < both;
    far += m - both < span;
  };
  // Turns the noted tiles of a class into entries of the tables, writes the four places of Ends and empties the lists.
  auto fill = [&](int32_t * at) __attribute__((always_inline)) {
    const Y top = w1(TOP / 2), low = ld(n.shell[0]), mid = ld(n.shell[1]), one = w1(ONE);
    char *T0 = w.T[0] + 32 * n0, *T1 = w.T[1] + 32 * n1;
    int32_t* of = (int32_t*)((char*)w.of + n1);
    auto tile = [&](int64_t x, auto two) __attribute__((always_inline)) {
      const long g = x >> 32;
      // s: the cubic, by Horner's scheme, of the code limited to the range of the shells; u, v, q: the vector to the
      // points in the frame of the residue.
      const Y t = _mm256_slli_epi16(sw(_mm256_max_epi16(_mm256_min_epu16(ld(code + (uint32_t)x), top), low), mid), 3),
              s = aw(mr(aw(mr(aw(mr(t, ld(n.shell[5])), ld(n.shell[4])), t), ld(n.shell[3])), t), ld(n.shell[2])),
              dx = way(pair + g, px), dy = way(pair + g + 4, py), dz = way(pair + g + 8, pz), u = turned(dx, dy, dz, e),
              v = turned(dx, dy, dz, e + 192), q = turned(dx, dy, dz, e + 384);
      auto put = [&](char*& o, Y a) __attribute__((always_inline)) {
        st(o, _mm256_srli_epi16(a, 3));
        st(o + 32, mr(a, u));
        st(o + 64, mr(a, v));
        st(o + 96, mr(a, q));
        o += ENT;
      };
      if (two) put(T0, _mm256_min_epi16(_mm256_max_epi16(s, zero()), one));
      put(T1, _mm256_subs_epu16(one, _mm256_abs_epi16(s)));
      *of++ = g;
    };
    at[0] = n1;
    for (const int64_t* q = w.kept[0]; q < near; q++) tile(*q, std::true_type());
    for (const int64_t* q = w.kept[1]; q < far; q++) tile(*q, std::false_type());
    const long a = 4 * (near - w.kept[0]);
    at[1] = n1 + a;
    at[2] = n1 += a + 4 * (far - w.kept[1]);
    at[3] = n0 += a;
    near = w.kept[0];
    far = w.kept[1];
    k = 0;
  };
  const int32_t* q = w.cand[h];
  const int g0 = REC * (4 * b + 2 * h - 2);
  // Class 0 takes the candidates before the half in the chain, class 1 those behind it.
  UNR for (int c = 0; c < 2; c++) {
    // The pairs of points beside the half go by the masks of the classes.
    _Pragma("GCC unroll 1") for (int d = 4 * c; d < 4 + 3 * c; d++) test(g0 + REC * (d - c), n.mask[d]);
    for (; *q < (c ? INT32_MAX : g0); q++) test(*q, nullptr);
    fill(w.ends[b].at[h][c]);
  }
}

// A run of tiles: t and of are the ends of the tiles and of their record offsets; i is the first tile counted from
// there (negative, 4 a tile).
struct List {
  const char *t, *of;
  long i;
};

// The tiles of one half and class (at: the four places of Ends) in table t.
FI List list(const Work& w, const int32_t* at, int t) {
  return {w.T[t] + 32L * at[3 - t], (const char*)w.of + at[1 + t], at[0] - at[1 + t]};
}

// Two vectors of sums become a row: shifted down by the counts at k and k + 8, packed, interleaved, multiplied by the
// words at k + 16, offset by those at k + 20 and clipped.
FI void put(Y x, Y y, const char* k, char* out) {
  st(out, clip(as(mr(sh(pk(down(x, k), down(y, k + 8)), zip()), b4(k + 16)), b4(k + 20))));
}

// Sums over the tiles of l of the weighted vector components times the first four channels of the points: six rows, 64
// bytes apart at out; k holds PUT bytes of constants a row.
FI void ways(const List& l, const char* pair, const char* k, char* out) {
  Y a[12];
  UNR for (int j = 0; j < 12; j++) a[j] = zero();
  for (long i = l.i; i; i += 4) {
    int g;
    memcpy(&g, l.of + i, 4);
    const char *r = pair + g, *t = l.t + 32 * i;
    const Y x = ld(t + 32), y = ld(t + 64);
    UNR for (int c = 0; c < 4; c++) {
      const Y m = b4(r + 4 * c);
      dpw(a[3 * c], m, x);
      dpw(a[3 * c + 1], m, y);
      dpm(a[3 * c + 2], m, t + 96);
    }
  }
  UNR for (int j = 0; j < 6; j++) put(a[j / 3 * 6 + j % 3], a[j / 3 * 6 + 3 + j % 3], k + PUT * j, out + 64 * j);
}

// N weighted sums over the tiles of list l: a[j] += the weights of a tile (8 residues x 2 points) times the two words
// at byte at(j) of the record of its two points. i runs from l.i (negative or 0) up to 0, four bytes a tile.
template <int N, class F> FI void weighed(const List& l, const char* pair, Y* a, F at) {
  UNR for (int j = 0; j < N; j++) a[j] = zero();
  for (long i = l.i; i; i += 4) {
    int g;
    memcpy(&g, l.of + i, 4);
    const char* r = pair + g;
    asm("" : "+r"(r));
    const Y x = ld(l.t + 32 * i);
    UNR for (int j = 0; j < N; j++) dpb(a[j], x, r + at(j));
  }
}

// Turns two summed vectors (a = x x' y y' z z', 32-bit sums) into the frame e of each residue and stores three rows,
// one per axis. k: two shift counts of 8 bytes, then per axis the factors and the zero points of both vectors (SPIN
// bytes in all). The results are clipped to 0..TOP.
FI void spin(const Y* a, const char* e, const char* k, char* out) {
  Y v[3];
  UNR for (int f = 0; f < 3; f++) v[f] = sh(pk(down(a[2 * f], k), down(a[2 * f + 1], k + 8)), zip());
  UNR for (int f = 0; f < 3; f++)
      st(out + 64 * f, clip(as(mr(turned(v[0], v[1], v[2], e + 192 * f), b4(k + 16 + 8 * f)), b4(k + 20 + 8 * f))));
}

// The N1 = 29 rows of the first sums for half h and class c of tiles, 64 bytes apart from out on. First table: 6 rows
// of ways, 4 of weighted channels, 6 of vectors; second table: 6 + 4 + 3. fr: the frames of the half; k: the scaling
// constants (Net::one[c]), read in the order of the rows.
NI void sums1(const Work& w, const Ends& e, int h, int c, const char* fr, const char* k, char* out) {
  Y a[14];
  const List l = list(w, e.at[h][c], 0), m = list(w, e.at[h][c], 1);
  ways(l, w.pair, k, out);
  k += 6 * PUT;
  int d = 0;
  // First table, in two rounds (d = 0, 1) of ten sums: four channels and two vectors each. The empty asm makes d opaque
  // to the compiler.
  do {
    weighed<10>(l, w.pair + 8 * d, a, [](int j) {
      return j < 2 ? 4 * j : j < 4 ? 8 + 4 * j : 32 + j % 2 * 4 + (j - 4) / 2 * 16;
    });
    put(a[0], a[1], k, out + 384 + 64 * d);
    put(a[2], a[3], k + PUT, out + 512 + 64 * d);
    spin(a + 4, fr, k + 2 * PUT, out + 640 + 192 * d);
    k += 2 * PUT + SPIN;
    asm("" : "+r"(d));
  } while (!d++);
  // Second table: ways, eight channels and one pair of vectors.
  ways(m, w.pair, k, out + 1024);
  k += 6 * PUT;
  weighed<14>(m, w.pair, a, [](int j) { return j < 8 ? 4 * j : 32 + j % 2 * 4 + (j - 8) / 2 * 16; });
  UNR for (int j = 0; j < 4; j++) put(a[2 * j], a[2 * j + 1], k + PUT * j, out + 1408 + 64 * j);
  spin(a + 8, fr, k + 4 * PUT, out + 1664);
}

// Ten rows of the second sums for table t of the tiles listed at `at`: 6 rows of ways, then 4 of weighted channels. k:
// their scaling constants, PUT bytes a row.
FI void sums2(const Work& w, const int32_t* at, int t, const char* k, char* out) {
  Y a[8];
  const List l = list(w, at, t);
  ways(l, w.pair, k, out);
  weighed<8>(l, w.pair, a, [](int j) { return 4 * j; });
  UNR for (int j = 0; j < 4; j++) put(a[2 * j], a[2 * j + 1], k + PUT * (6 + j), out + 384 + 64 * j);
}

// Second linear layer of a block: FE feature rows and 2 x N1 rows of sums at t give 32 channels (16 rows, ld bytes
// apart, at o). nh: halves of the block that hold residues (1 or 2).
NI void second(const Net& n, const char* t, char* o, long ld, int nh) {
  if (nh > 1) layer<2, FE + 2 * N1, 3>(n.b, 8, t, 64, o, ld);
  else layer<1, FE + 2 * N1, 3>(n.b, 8, t, 64, o, ld);
}

// For each block of 16 residues: candidate neighbours, tiles, first sums and the second layer, whose output goes to
// w.l2. Returns false if the candidates counted so far pass w.room. WIDE is handed on to tiles().
template <bool WIDE> NI bool hidden(const Net& n, Work& w, int L) {
  long n0 = 0, n1 = 0, tried = 0;
  char* t = w.t;
  for (int b = 0; b < w.nb; b++) {
    const int nh = std::min(w.nh - 2 * b, 2);
    int32_t* c[2];
    cull(w, b, c);
    const long more = c[0] - w.cand[0] + c[1] - w.cand[1] + 14;
    if ((tried += more) > w.room) return false;
    w.ready(n0, n1, more + 17, ENT);
    // The feature rows of the block come first in the input of the layer, then the sums of both classes.
    UNR for (int r = 0; r < 2 * FE; r++) st(t + 32 * r, ld(w.fe + 64L * FE * b + 32 * r));
    for (int h = 0; h < nh; h++) {
      tiles<WIDE>(n, w, b, h, n0, n1);
      int k = 0;
      // Both classes of tiles (k = 0, 1); a block has 9 rows of 64 bytes in w.e, its frames.
      do {
        sums1(w, w.ends[b], h, k, w.e + 576 * b + 32 * h, n.one[k], t + 64 * (FE + N1 * k) + 32 * h);
        asm("" : "+r"(k));
      } while (!k++);
    }
    second(n, t, w.l2 + 64 * b, w.ld, nh);
  }
  // The first eight rows are later read one residue to either side: the places before and behind the chain get the
  // padding values of the layer.
  UNR for (int r = 0; r < 8; r++) memcpy(w.l2 + r * w.ld - 4, n.fill + r, 4),
      memcpy(w.l2 + r * w.ld + 4 * L, n.fill + r, 4);
  return true;
}

// Third linear layer (8 channels from the 16 rows of w.l2) and the means over points (mean4): fills the channels of the
// records w.pair for the second sums, clamped to -ONE..TOP.
NI void channels(const Net& n, Work& w, int L) {
  Y was[2] = {};
  alignas(32) char t[4][64];
  char* pair = w.pair;
  for (int b = 0; 2 * b < w.ng; b++) {
    const int nh = w.nh - 2 * b;
    if (nh > 1) layer<2, 16, 1>(n.c, 2, w.l2 + 64 * b, w.ld, t[0], 64);
    else if (nh > 0) layer<1, 16, 1>(n.c, 2, w.l2 + 64 * b, w.ld, t[0], 64);
    for (int h = 0; h < 2; h++, pair += 2 * REC) {
      const Y in = pk(first(L - 16 * b - 8 * h), first(L - 16 * b - 8 * h));
      // A row of the layer less its zero point; residues behind L give 0.
      auto get = [&](int r) { return sw(ld(t[r] + 32 * h), b16(n.none[r])) & in; };
      UNR for (int r = 0; r < 2; r++)
          halves(pair + 16 * r, pair + REC + 16 * r,
                 _mm256_min_epi16(
                     _mm256_max_epi16(mean4(get(2 * r), get(2 * r + 1), n.mean[1][r][0], was[r]), w1(-ONE)), w1(TOP)));
    }
  }
}

// Second sums, the last linear layer, the norm and the planes, written to gw.zp. The loop is staggered: while block b
// is computed into one of the two buffers z, the planes of block b - 1 are made from the other.
NI void last(const Ge& G, const Net& n, Work& w, GeWork& gw) {
  alignas(64) char z[2][16 * 64];
  Y f[2] = {};
  // Constants of the last operation of the file (OP_ROWS), in the form that planes() takes.
  const char* b0 = G.blob + G.op[10].s;
  alignas(16) char t[32];
  const int both = G.blob[G.op[10].w + 33] - 255 * 65536;
  for (int k = 0; k < 32; k++) t[k] = b0[4 * k] ^ (k < 16 ? 0 : b0[4 * k - 64]);
  const Y t0 = b16(t), t1 = b16(t + 16), by = d1(both & 65535), sum = w1(both >> 16);
  for (int b = 0; b <= w.nb; b++) {
    const int nh = std::min(w.nh - 2 * b, 2);
    Y g[2] = {f[0], f[1]};  // the factors of block b - 1
    if (b < w.nb) {
      const char* x = w.l2 + 64 * b;
      // Input rows 0..23: rows 0..7 of l2 at the residue before, the residue itself and the next one (4 bytes a
      // residue); input rows 24..31: rows 8..15 of l2 at the residue itself.
      UNR for (int r = 0; r < 32; r++) {
        const char* y = x + (r < 24 ? r % 8 : r - 16) * w.ld + (r < 24 ? r / 8 * 4 - 4 : 0);
        st(w.t + 64 * r, ld(y));
        st(w.t + 64 * r + 32, ld(y + 32));
      }
      // Then 2 x N2 rows of sums: two classes of tiles, two tables each, ten rows a table.
      for (int h = 0; h < nh; h++)
        for (int k = 0; k < 4; k++)
          sums2(w, w.ends[b].at[h][k / 2], k & 1, n.two[k / 2] + 10 * PUT * (k & 1), w.t + 64 * (32 + 10 * k) + 32 * h);
      if (nh > 1) layer<2, 32 + 2 * N2, 4>(n.d, 8, w.t, 64, z[b & 1], 64);
      else layer<1, 32 + 2 * N2, 4>(n.d, 8, w.t, 64, z[b & 1], 64);
      UNR for (int h = 0; h < 2; h++) f[h] = factor(n, z[b & 1] + 32 * h);
    }
    if (b)
      UNR for (int h = 0; h < 2; h++) planes(n, z[~b & 1] + 32 * h, g[h], gw.in->aa + 16 * b - 16 + 8 * h,
                                             gw.zp + 64 * b - 64 + 32 * h, gw.zld, t0, t1, by, sum);
  }
}

// Encodes a chain of L residues (gw.in) into its planes gw.zp, in 16-bit words. Scratch comes from gw.mem2, which grows
// as needed and stays for the next chain. Returns false if the chain has more neighbours than there is room for; ge.cpp
// then goes on in bytes and reports what it leaves out.
bool run(const Ge& G, const Net& n, GeWork& gw, int L) {
  Work w;
  w.nb = (L + 15) / 16;  // blocks of 16 residues
  w.nh = (L + 7) / 8;  // halves of 8 residues
  w.ng = groups(*G.geo, L);
  w.room = ROOM * w.nh + 1024;  // limit on counted candidates: ROOM a half
  const size_t nb = w.nb + 1, most = std::min<size_t>(w.room + 16, 2 * nb * (2 * w.ng + 8));
  w.row = 16 * nb + 48;
  w.gr = 4 * nb + 16;
  w.ld = 64 * (nb + 1 | 1);  // bytes between rows of l2: an odd number of cache lines
  // Bytes of each scratch array, in the order of the calls of take() below; each is rounded up to 64 bytes and gets 64
  // more.
  const size_t part[] = {8192,
                         64 * FE * nb,
                         REC * (4 * nb + 8),
                         576 * nb,
                         16 * (size_t)w.ld + 64,
                         52 * (size_t)w.row,
                         32 * nb,
                         8 * (size_t)w.ng + 64,
                         8 * (size_t)w.ng + 64,
                         16 * (4 * nb + 8),
                         8 * (size_t)w.gr,
                         sizeof(Ends) * nb,
                         64 * (size_t)w.ng + 256,
                         16 * (size_t)w.ng + 64,
                         16 * (size_t)w.ng + 64};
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
  w.cand[0] = (int32_t*)take();
  w.cand[1] = (int32_t*)take();
  w.far = (int32_t*)take() + 8;
  w.g = (int16_t*)take();
  w.ends = (Ends*)take();
  w.code = take();
  w.kept[0] = (int64_t*)take();
  w.kept[1] = (int64_t*)take();
  w.tile = gw.tile;
  w.of = (int32_t*)gw.tile[2].room(4 * most + 128);
  w.T[0] = gw.tile[0].room(ENT * most + 128);
  w.T[1] = gw.tile[1].room(ENT * most + 1088 + 128) + 1088;  // 17 cache lines on: other cache sets than T[0]
  // Zeroes the records before and behind the chain, so that these pairs of points add nothing to a sum.
  auto none = [&] {
    for (int p : {-2, -1, 2 * w.ng, 2 * w.ng + 1, 2 * w.ng + 2, 2 * w.ng + 3}) memset(w.pair + REC * p, 0, REC);
  };
  places(G, *gw.in, w);
  features(G, n, *gw.in, w);
  none();
  if (!(w.wide ? hidden<true>(n, w, L) : hidden<false>(n, w, L))) return false;
  channels(n, w, L);
  none();
  last(G, n, w, gw);
  return true;
}

// Writes x as m / 2^(15 + k), with m in the upper half of the range of a 16-bit word where k <= most allows it. Returns
// false if x is too large for a word.
bool split(double x, int most, int64_t& k, int16_t& m) {
  double y = x * 32768;
  for (k = 0; k < most && std::fabs(y) * 2 < 32767; k++) y *= 2;
  m = std::lrint(y);
  return std::fabs(y) < 32767;
}

// Lays linear layer o of the file (weights in bytes) at w in the form that layer() reads, and moves w on. A tile of
// four columns holds 4 biases of 32 bits, 8 words a row (column x channel of the row), then the closing constants.
// skip: bit t set leaves tile t out. to(row, byte, shift) gives the word of our rows that holds an input of the file;
// -1 - z means that none does, as it is always z, which goes into the bias. The memory at w must be zero. Returns false
// if an input has no place or a range is passed.
template <class T> bool lay(const Ge& g, const Op& o, int rows, unsigned skip, char*& w, T to) {
  const long size = (o.form == 3 ? 192 : 96) + 32L * o.k4;
  const int32_t* p0 = (const int32_t*)(g.blob + o.src);
  bool ok = true;
  for (int t = 0; t < o.n / 4; t++) {
    if (skip >> t & 1) continue;
    const char* src = g.blob + o.w + t / 2 * size;
    int32_t* bias = (int32_t*)memcpy(w, src + t % 2 * 16, 16);
    int16_t* v = (int16_t*)(w + 16);
    long all[4] = {};  // sum of |weight| per column, for the range check
    // Adds weight y of column c for input (row r, byte j, shift).
    auto set = [&](int r, int shift, int c, int j, int y) {
      if (!y) return;
      const int a = to(r, j, shift);
      all[c] += std::abs(y);
      if (a < 0) bias[c] += y * (-1 - a);
      else ok &= a < 2 * rows, v[a / 2 % rows * 8 + 2 * c + a % 2] += y;
    };
    const int8_t* y = (const int8_t*)src + 32;
    // The entries of the layer's source list, ten numbers each: q[8] steps with one weight per input, or else q[9]
    // steps with three weights for three inputs and a term for the bias.
    for (const int32_t* q = p0; q < p0 + 10 * o.b; q += 10)
      for (int i = 0; i < q[8] + q[9]; i++, y += q[8] ? 32 : 96)
        for (int c = 0; c < 4; c++)
          for (int j = 0, r = q[0] + i * q[6], s = q[1] + i * q[7], e = c + t % 2 * 4; j < 4; j++) {
            if (q[8]) {
              set(r, s, c, j, y[4 * e + j]);
              continue;
            }
            const int8_t* z = y + 12 * e + j;
            set(r, s, c, j, z[0] + 64);
            set(r + q[2], s + q[3], c, j, z[4] - 64);
            set(r + q[4], s + q[5], c, j, z[8]);
            bias[c] += z[0] * z[4] + 4096;
          }
    w += 16 + 16 * rows;
    // Closing constants, per two columns: shift counts of 8 bytes and factors in four copies a column, as scaled()
    // reads them. Form 3 has a second such set and a third word, 128 times a byte of the file.
    for (int c = 0; c < 4; c++) {
      char* e = w + c / 2 * (o.form == 3 ? 80 : 32);
      const int j = c + t % 2 * 4;
      int64_t k[2] = {7 + o.s, 99};
      int16_t m[3];
      for (int h = 0; h < (o.form == 3 ? 2 : 1); h++) {
        memcpy(m + h, y + 64 * h + 8 * j, 2);
        if (o.form < 4) ok &= split(m[h] / 32768., 7, k[h], m[h]);
        memcpy(e + 32 * h + c % 2 * 8, k + h, 8);
      }
      if (o.form == 3) m[2] = 128 * y[128 + 4 * j], ok &= m[2] >= 0;
      for (int h = 0; h < (o.form == 3 ? 3 : 1); h++)
        std::fill_n((int16_t*)(e + (h < 2 ? 16 + 32 * h : 64)) + c % 2 * 4, 4, m[h]);
      // Inputs reach 127 * 128 at most: the sums must stay within 32 bits.
      ok &= 128 * (127 * all[c] + std::abs(bias[c])) < INT32_MAX;
      // The bias gets the seven further bits, and half a step of the smaller shift so that the shift rounds.
      bias[c] = 128 * bias[c] + (o.form < 4 ? 1 << std::min(k[0], k[1]) >> 1 : 0);
    }
    w += o.form == 3 ? 160 : 64;
  }
  return ok;
}

// Builds the net in the layouts of this file from the program g of the encoder file. Returns null if the program does
// not have the exact shape that the kernels here assume, or if a number leaves its range. Must be called before the
// program g is changed by later preparation. The Net comes from aligned_alloc and belongs to the caller.
Net* make(const Ge& g) {
  const Op* o = g.op;
  // The eleven operations that the program must consist of, in this order.
  const int ops[11] = {OP_GEO, OP_NEAR, OP_TAB, OP_LIN, OP_GS, OP_LIN, OP_LIN, OP_GS, OP_LIN, OP_NORM, OP_ROWS};
  if (ZG != 8 || g.h->nop != 11) return nullptr;
  for (int k = 0; k < 11; k++)
    if (o[k].op != ops[k] || (o[k].padn && k != 5)) return nullptr;
  const Geo& s = *(const Geo*)(g.blob + o[0].w);
  const Near& nr = *(const Near*)(g.blob + o[1].w);
  const Pair* pr = (const Pair*)(&nr + 1);
  const Gs* gs[2] = {(const Gs*)(g.blob + o[4].w), (const Gs*)(g.blob + o[7].w)};
  const Two &t1 = *(const Two*)(g.blob + gs[0]->slot), &t2 = *(const Two*)(g.blob + gs[1]->slot);
  const int8_t* nought = (const int8_t*)(pr + 4);
  // Sizes, forms and places of the operations, as fixed in the kernels.
  bool ok = nr.np == 4 && nr.cb && nr.nw == 14 && o[1].dst == 0 && o[2].dst == 7 && o[2].n == 1 && o[3].dst == 8 &&
            o[3].n == 16 && o[3].form == 1 && o[5].form == 3 && o[5].n == 32 && o[5].pad0 == o[5].dst &&
            o[5].padn > 3 && o[6].form == 1 && o[6].n == 8 && o[6].dst == gs[1]->src && o[8].form == 4 &&
            o[8].n == 32 && o[9].form == 3 && o[9].n == 16 && o[9].b == 9 && o[9].src == o[8].dst && o[10].k4 == 64 &&
            o[10].form == 32 && s.jp == 2 && s.tri == 2 && s.t == 2 && s.ti == s.tj && s.na == 2 && s.lo[0] < -PART &&
            s.lo[1] == 0 && s.hi[0] == 2 && s.hi[1] > PART && gs[0]->src == 8 && !gs[0]->zero && !gs[0]->by &&
            gs[1]->zero && gs[1]->by && t1.plain == 3 && t1.np == 4 && t2.plain == 3 && !t2.np;
  for (int p = 0; p < 4; p++) ok &= t1.of[p][0] == 3 && t1.byte[p] == p && t1.kind[t1.of[p][1] & 3] == p / 2 * 3;
  const uint8_t* tab = (const uint8_t*)g.blob + s.tab;
  const uint64_t* km = (const uint64_t*)(g.blob + s.km);
  // The mask table km and the offset tables at[] must follow the regular patterns that the kernels compute by
  // themselves.
  for (int r = 0; r < 64; r++)
    for (int h = 0; h < 2; h++)
      for (int c = 0; c < 2; c++) {
        const int d = r - 32 - h - c;
        ok &= uint32_t(km[64 * c + r] >> 32 * h) == (d < -1  ? c - 1u
                                                     : d > 0 ? 0u - c
                                                             : uint32_t(km[64 * c + 32 + c + d]));
      }
  ok &= !(km[96] & 0x33333333);
  for (int p = 0; p < 5; p++)
    for (int j = 0; j < 32; j++) {
      const int16_t* a = p < 4 ? pr[p].at : nr.at;
      ok &= a[j] == a[j & 4] + j / 8 * 4 + j % 4 && (p < 4 ? a[j] / 32 == p / 3 : a[j] == pr[3].at[j] % 32);
    }
  // Table values, padding and stand-in values must not be negative.
  for (int j = 0; j < 128; j++)
    ok &= g.blob[o[2].w + j] >= 0 && g.blob[o[5].pad + j % 16] >= 0 && nought[4 * j % 448] >= 0;
  if (!ok) return nullptr;
  Net& n = *(Net*)memset(aligned_alloc(64, sizeof(Net)), 0, sizeof(Net));
  // two(): two words in 32 bits, a below b. Bytes of the file are taken times 128 below, as every variable here keeps
  // seven further bits.
  auto two = [](int a, int b) { return a & 65535 | b << 16; };
  // Offsets along the chain of the near pairs; the largest scaled distance must fit a word.
  for (int k = 0; k < 8; k++) {
    n.off[k] = pr[k / 2].at[k % 2 * 4] % 32 - 8;
    const double d =
        (std::abs(n.off[k]) * std::sqrt(nr.brk) + k / 6 * 32767 * (nr.ideal[0] + nr.ideal[1]) / unit_of(s)) *
        unit_of(s);
    ok &= d * (8 << (k / 2 % 2 * (k / 4 + 1))) < 32767;
  }
  // Factors of the near pairs, scaled up by 16, 8 or 4; each must fit a word.
  for (int k = 0; k < 12; k++) {
    const int16_t* m = pr[k / 3].mul[k % 3];
    const int by = 16 >> (k / 3 % 2 * (k / 6 + 1));
    n.mul[k] = two(by * m[0], by * m[4]);
    ok &= by * std::max(std::abs(m[0]), std::abs(m[4])) < 32768;
  }
  for (int k = 0; k < 14; k++) {
    const int8_t* z = nought + k / 2 * 64 + k % 2 * 8;
    n.nought[k] = k < 12 ? two(128 * z[0], 128 * z[4]) : two(z[0], z[4]);
  }
  for (int k = 0; k < 4; k++) n.pl[k] = two(nr.pl[8 * k], nr.pl[8 * k + 4]);
  for (int k = 0; k < 48; k++) {
    const char* z = g.blob + o[2].w + k % 24 * 4 + k / 24 * 2;
    ((int32_t*)n.tab[k / 24])[k % 24] = two(128 * z[0], 128 * z[1]);
  }
  // Padding values of the second layer's output, for the places beside the chain.
  for (int k = 0; k < 8; k++) n.fill[k] = two(128 * g.blob[o[5].pad + 2 * k], 128 * g.blob[o[5].pad + 2 * k + 1]);
  // Masks as words: 0 where the bit of km is set, else -1.
  for (int k = 0; k < 7; k++)
    for (int j = 0, d = k - (k > 3); j < 16; j++)
      ((int16_t*)n.mask[k])[j] = km[64 * (k > 3) + 31 + d / 2] >> (j / 2 * 4 + d % 2 * 2 + j % 2) & 1 ? 0 : -1;
  // Weights of the means over points (mean4): 1 3 3 1 times 4096 for the first channels, 32 95 95 32 times 129 for axes
  // (as in ge.cpp), 1 3 3 1 times the factor of the channel for the second sums. none: zero points of those channels.
  for (int k = 0; k < 128; k++) {
    const int r = k / 32 % 2, c = k / 8 % 2 * 2 + k / 4 % 2, more = (k ^ k >> 4) & 1;
    const int16_t* by = (const int16_t*)(g.blob + gs[1]->by + 128 * r);
    const int f = r ? by[32 + 8 * c] : by[8 * c] >> s.gain;
    ((int16_t*)n.mean)[k] = k < 32 ? more ? 4096 : 3 * 4096 : k < 64 ? more ? 32 * 129 : 95 * 129 : more ? f : 3 * f;
    ok &= std::abs(f) < 32768 / 3;
    if (k < 32) ((int16_t*)n.none)[k] = 128 * (uint8_t)g.blob[gs[1]->zero + k / 4];
  }
  // The shells lie at 7, 10 and 13 thirteenths of the reach R, and the tables of the file are these straight lines,
  // rounded. amp[h], the height of table h, is the middle of the range of heights that round to the table; an empty
  // range fails. top, low: squared distance, in the units of the tiles, at R and at 7/13 R.
  const double step = s.R * 3 / 13, top = TOP / 2, low = top * 49 / 169;
  double amp[2], y[4], x[4];
  for (int h = 0; h < 2; h++) {
    double lo = 0, hi = 256;
    for (int c = 0; c < 128; c++) {
      const double v = (s.R - step - s.R * std::sqrt(c / 127.)) / step, l = std::min(h ? 1 - std::fabs(v) : v, 1.);
      const int t = tab[128 * h + c];
      if (l > 1e-9) lo = std::max(lo, (t - 0.5) / l), hi = std::min(hi, (t + 0.5) / l);
      else ok &= !t;
    }
    amp[h] = (lo + hi) / 2;
    ok &= lo <= hi;
  }
  // n = (R - step - r) / step, in units of ONE, as a cubic of the squared distance: it passes through both ends, taken
  // a little beyond them (+16, -8), and two places between. Divided differences, then plain coefficients cu. sh: lower
  // end, centre, the four coefficients; x counts from the centre in units of 4096.
  int sh[6] = {(int)low, int(top + low) / 2};
  double cu[4];
  for (int k = 0; k < 4; k++) {
    const double c = sh[0] + (top - sh[0]) * (k == 0 ? 0 : k == 1 ? 0.22 : k == 2 ? 0.7 : 1);
    x[k] = (c - sh[1]) / 4096;
    y[k] = ONE * (s.R - step - s.R * std::sqrt(c / top)) / step + (k == 0 ? 16 : k == 3 ? -8 : 0);
  }
  for (int j = 1; j < 4; j++)
    for (int k = 3; k >= j; k--) y[k] = (y[k] - y[k - 1]) / (x[k] - x[k - j]);
  cu[0] = y[3];
  cu[1] = cu[2] = cu[3] = 0;
  for (int k = 2; k >= 0; k--) {
    for (int j = 3; j > 0; j--) cu[j] = cu[j - 1] - x[k] * cu[j];
    cu[0] = y[k] - x[k] * cu[0];
  }
  for (int k = 0; k < 4; k++) sh[2 + k] = std::lrint(cu[k]);
  for (int k = 0; k < 96; k++) ((int16_t*)n.shell)[k] = sh[k / 16];
  // The cubic in whole numbers (Horner steps with a rounding shift by 15). n.both: one past the last squared distance
  // at which it is positive. It must reach ONE at the lower end and -ONE at the upper one.
  auto at = [&](int c) {
    int v = sh[5];
    for (int k = 4; k > 1; k--) v = (v * (c - sh[1]) * 8 + 16384 >> 15) + sh[k];
    return v;
  };
  for (int c = sh[0]; c <= top; c++)
    if (at(c) > 0) n.both = c + 1;
  ok &= at(sh[0]) >= ONE && at(top) <= -ONE;
  // go[q][row][byte]: the word of our rows to which a byte of sums q of the file goes, or -1 - z if it is always z; its
  // factor and zero point are laid into Net::one or Net::two on the way. first: the first row of each sums in the file.
  int16_t go[2][40][4];
  const int first[2] = {((const Pass*)(g.blob + gs[0]->pass))->of[0].row,
                        ((const Pass*)(g.blob + gs[1]->pass))->of[0].row};
  std::fill_n(**go, 320, -1);
  uint64_t had[4] = {};  // bit set of words that are taken: each may be used once
  for (int q = 0; q < 2; q++) {
    const Gs& u = *gs[q];
    const Two& t = q ? t2 : t1;
    const int16_t* selp = (const int16_t*)(g.blob + u.selp);
    const int32_t* selm = (const int32_t*)(g.blob + u.selm);
    // Factors and zero points of the vectors: [class][pair of vectors][which of the two][axis].
    double mu[2][3][2][3] = {};
    int ze[2][3][2][3] = {};
    for (const Pass *p0 = (const Pass*)(g.blob + u.pass), *p = p0; p < p0 + u.npass && ok; p++) {
      const int D = p->shape[0], Sn = p->shape[1], H0 = p->shape[2], H = H0 + p->shape[3], E = 4 * D + Sn,
                NV = (H + 1) / 2;
      int dch[8], sv[32];  // the channel behind each way; the source of each sum
      if (p->n != 2 || p->tab[0] || p->tab[1] != 64 || p->shape[4] || D > 8 || Sn + 3 * H > 32) {
        ok = false;
        break;
      }
      for (int d = 0; d < D; d++) {
        const int v = p->own / 64 + d / 2, x = selp[64 * v + 16 * (d % 2)];
        dch[d] = 4 * t.d[v][x / 32] + x % 32 / 8;
        ok &= dch[d] < 4;
      }
      for (int a = 0; a < Sn + 3 * H; a++) {
        const int at = (p->at - 64 * u.nm) / 4 + a, v = at / 16, x = selm[32 * v + at % 16];
        sv[a] = 4 * t.s[v][x / 16 * 2 + x % 4 / 2] + x % 16 / 4;
        ok &= a < Sn ? sv[a] / 4 == 1 : sv[a] / 4 > 3 && sv[a] % 4 == (a - Sn) % 3;
      }
      for (int c = 0; c < 2 && ok; c++) {
        ok &= p->of[c].nr == 2 && p->of[c].r[0] == c && p->of[c].r[1] == c + 1;
        const char* code = g.blob + p->of[c].code;
        int row = p->of[c].row - first[q], b = 0;
        char* k = q ? n.two[c] : n.one[c];
        // Places the next byte of the file's rows, under table h. kind 0: a way (channel ch, axis f), 1: a sum of
        // weights (channel ch), 2: an axis of points (vector ch, axis f), 3: nothing.
        auto byte = [&](int kind, int h, int ch, int f) {
          const int m = *(const int16_t*)(code + b / 2 * 64 + b % 2 * 8), z = code[128 + 4 * b],
                    base = q ? 10 * h : 16 * h;
          ok &= z >= 0 && row >= 0 && row < 40;
          if (!ok) return;
          if (kind == 3 || !m) go[q][row][b] = -1 - z;
          else {
            const int r = base + (kind == 0   ? ch / 2 * 3 + f
                                  : kind == 1 ? 6 + ch / 2
                                              : 10 + ch / 2 * 3 + f),
                      word = 2 * (r + c * (q ? N2 : N1)) + ch % 2;
            go[q][row][b] = word;
            ok &= !(had[2 * q + word / 64] >> word % 64 & 1) && (kind < 2 || (!q && ch < 4 - 2 * h));
            had[2 * q + word / 64] |= 1ull << word % 64;
            if (kind == 2)
              mu[c][h ? 2 : ch / 2][ch % 2][f] = amp[h] * m * 0x1p-26, ze[c][h ? 2 : ch / 2][ch % 2][f] = z;
            else {
              // A record of PUT bytes for a row: two shift counts of 8 bytes, two factors, two zero points.
              char* e = k + (q       ? PUT * r
                             : h     ? PUT * (r - 6) + 2 * SPIN
                             : r < 6 ? PUT * r
                                     : PUT * (6 + r % 2 * 2 + (r - 6) / 2) + r % 2 * SPIN);
              int64_t by;
              int16_t y[2] = {0, int16_t(128 * z)};
              ok &= split(amp[h] * m * (kind ? 0x1p-26 : 0x1p-31 * (1 << s.gain)), 30, by, *y);
              memcpy(e + ch % 2 * 8, &by, 8);
              memcpy(e + 16 + ch % 2 * 2, y, 2);
              memcpy(e + 20 + ch % 2 * 2, y + 1, 2);
            }
          }
          if (++b == 4) b = 0, row++, code += CODE;
        };
        // Sum a of a pass under both tables; from E on there is none.
        auto plain = [&](int a) {
          for (int h = 0; h < 2; h++) byte(a < E ? 1 : 3, h, a < E ? sv[a - 4 * D] : 0, 0);
        };
        // The bytes in the order of the file: ways and their sums of weights, vectors two by two with a plain sum, the
        // rest.
        for (int d = 0; d < D; d++)
          for (int f = 0; f < 4; f++)
            for (int h = 0; h < 2; h++) byte(f / 3, h, dch[d], f);
        for (int v = 0; v < NV; v++) {
          for (int f = 0; f < 3; f++)
            for (int a = 2 * v; a < 2 * v + 2; a++) byte(a < H ? 2 : 3, a >= H0, a < H ? sv[Sn + 3 * a] / 4 - 4 : 0, f);
          plain(4 * D + v);
        }
        for (int a = 4 * D + NV; a < E; a += 2) plain(a), plain(a + 1);
      }
    }
    // Constants of spin(): a vector has one shift count, fixed by its largest factor, then factor and zero point per
    // axis.
    if (!q)
      for (int c = 0; c < 2; c++)
        for (int v = 0; v < 3; v++)
          for (int j = 0; j < 2; j++) {
            char* e = n.one[c] + (v < 2 ? PUT * (8 + 2 * v) + SPIN * v : 20 * PUT + 2 * SPIN);
            const double* m = mu[c][v][j];
            int64_t by;
            int16_t y;
            ok &= split(std::max({std::fabs(m[0]), std::fabs(m[1]), std::fabs(m[2])}), 30, by, y);
            memcpy(e + 8 * j, &by, 8);
            for (int f = 0; f < 3; f++)
              ((int16_t*)(e + 16))[4 * f + j] = std::lrint(std::ldexp(m[f], 15 + by)),
                                           ((int16_t*)(e + 16))[4 * f + 2 + j] = 128 * ze[c][v][j][f];
          }
  }
  // The four linear layers, one after the other in n.w.
  char* w = n.w;
  const int h0 = o[5].dst, none = 1 << 20;  // none: no such input here; lay() fails if it has a weight
  n.a = w;
  ok = ok && lay(g, o[3], FE, 4, w, [&](int r, int b, int s) { return r < 8 && !s ? 4 * r + b : none; });
  n.b = w;
  ok = ok && lay(g, o[5], FE + 2 * N1, 0, w, [&](int r, int b, int s) {
         const int x = r - first[0];
         return s ? none : r < 8 ? 4 * r + b : x < 0 || x >= 40 ? none : go[0][x][b] + (go[0][x][b] < 0 ? 0 : 2 * FE);
       });
  n.c = w;
  ok = ok && lay(g, o[6], 16, 0, w,
                 [&](int r, int b, int s) { return !s && r >= h0 && r < h0 + 8 ? 4 * (r - h0) + b : none; });
  n.d = w;
  ok = ok && lay(g, o[8], 32 + 2 * N2, 0, w, [&](int r, int b, int s) {
         const int x = r - first[1], y = r - h0;
         return y >= 0 && y < 4 && std::abs(s) < 5 && s % 4 == 0 ? 4 * y + b + 4 * (s + 4)
                : s                                              ? none
                : y >= 4 && y < 8                                ? 32 + 4 * y + b
                : x < 0 || x >= 40                               ? none
                                                                 : go[1][x][b] + (go[1][x][b] < 0 ? 0 : 64);
       });
  // Constants of the norm and the planes: each row of n.end holds one value of four bytes in all eight lanes.
  const float* par = (const float*)(g.blob + o[9].w);
  const char* k = (const char*)(par + 2);
  const float inv = 2.f / o[9].k4;
  const int rest = ZREST - 255 * 256 * (ZG - 8);
  for (int r = 0; r < 38; r++)
    for (int j = 0; j < 32; j += 4)
      memcpy(n.end[r] + j,
             r < 34   ? k + r / 4 * 16 + r / 2 % 2 * 4 + r % 2 * 8
             : r < 36 ? (const char*)(par + r - 34)
             : r < 37 ? (const char*)&inv
                      : (const char*)&rest,
             4);
  // Range check on the output factors of the last layer, so that no square of a word reaches 2^30.
  for (int t = 0; t < 32; t++) {
    int16_t m;
    memcpy(&m, g.blob + o[8].w + t / 8 * (96 + 32L * o[8].k4) + 32 + 32L * o[8].k4 + t % 8 * 8, 2);
    ok &= m > -32768 && std::abs(m) < 32767;
  }
  if (!ok) free(&n);
  return ok ? &n : nullptr;
}
}  // namespace f3
}  // namespace g2

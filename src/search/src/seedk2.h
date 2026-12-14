// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// seedk2.h: the part of seedk.h that finds keypoints, makes tokens and assigns branches, written for 256-bit vectors.
// It gives the same numbers as the other form.
// Dot products of bytes are summed in 16-bit words, two words for each 32-bit number. Each word starts from a value
// that keeps its final sum within int16 whatever the bytes are (see start()), and the starts of one number add up to
// its bias.
// The bounds rest on these ranges: a byte of a plane is 0..128, a byte of a token lies within +-TOP.

typedef __m256i Y;

SK_IN Y yld(const void* p) { return _mm256_load_si256((const Y*)p); }

SK_IN Y ylu(const void* p) { return _mm256_loadu_si256((const Y*)p); }

SK_IN void yst(void* p, Y x) { _mm256_storeu_si256((Y*)p, x); }

SK_IN Y y32(int x) { return _mm256_set1_epi32(x); }

// The four bytes at p, repeated in all eight 32-bit lanes.
SK_IN Y ybc(const void* p) {
  int32_t x;
  memcpy(&x, p, 4);
  return y32(x);
}

// 16 bytes from a in the low half, 16 bytes from b in the high half.
SK_IN Y ytwo(const void* a, const void* b) {
  return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)a)),
                                 _mm_loadu_si128((const __m128i*)b), 1);
}

// Adds to the 16-bit sums s the products of unsigned bytes x and signed bytes w, two neighbouring products a word.
SK_IN Y ydot(Y s, Y x, Y w) { return _mm256_add_epi16(s, _mm256_maddubs_epi16(x, w)); }

// Adds the two 16-bit words of each 32-bit lane into a 32-bit number.
SK_IN Y ysum(Y s) { return _mm256_madd_epi16(s, _mm256_set1_epi16(1)); }

SK_IN Y yiota() { return _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7); }

// Transposes a[0..3] as a 4 x 4 matrix of 32-bit lanes, separately in each 128-bit half.
SK_IN void yturn(Y* a) {
  const Y b0 = _mm256_unpacklo_epi32(a[0], a[1]), b1 = _mm256_unpackhi_epi32(a[0], a[1]),
          b2 = _mm256_unpacklo_epi32(a[2], a[3]), b3 = _mm256_unpackhi_epi32(a[2], a[3]);
  a[0] = _mm256_unpacklo_epi64(b0, b2);
  a[1] = _mm256_unpackhi_epi64(b0, b2);
  a[2] = _mm256_unpacklo_epi64(b1, b3);
  a[3] = _mm256_unpackhi_epi64(b1, b3);
}

// Finds start values to[0..n), n <= 64, for n 16-bit words. Each word sums k pair products of the weights w(word, j, 0)
// and w(word, j, 1) with bytes in lo..hi. The starts add up to `all` and keep every final sum in int16. Returns false
// if there are no such starts, or if a single pair product could leave int16.
template <class F> bool start(int n, int k, int lo, int hi, int all, F w, int* to) {
  int room[2][64];
  for (int i = 0; i < n; i++) {
    int least = 0, most = 0;
    for (int j = 0; j < k; j++) {
      int a = 0, b = 0;
      for (int u = 0; u < 2; u++) {
        const int x = w(i, j, u);
        a += x * (x < 0 ? hi : lo);
        b += x * (x < 0 ? lo : hi);
      }
      if (a < -32768 || b > 32767) return false;
      least += a;
      most += b;
    }
    if ((room[0][i] = -32768 - least) > (room[1][i] = 32767 - most)) return false;
    // First the start nearest to zero; the loop below spreads what is left of `all` over the words that have room.
    all -= to[i] = std::clamp(0, room[0][i], room[1][i]);
  }
  for (int i = 0; i < n; i++) {
    const int d = std::clamp(all, room[0][i] - to[i], room[1][i] - to[i]);
    to[i] += d;
    all -= d;
  }
  return !all;
}

// N dot products (numbers) for 8 rows stored plane by plane. w[c][0] holds the two starts of number c, w[c][1 + g] its
// four weights for plane g; each is repeated in all eight lanes.
template <int N> struct Cols {
  alignas(32) int32_t w[N][1 + ZG][8];

  // Fills number c for G planes of bytes in lo..hi; at(g) points to the four weights of plane g. Returns false if the
  // sums cannot be held in 16 bits.
  template <class F> bool set(int c, int G, int lo, int hi, int bias, F at) {
    int s[2];
    if (!start(2, G, lo, hi, bias, [&](int i, int g, int u) { return (int)at(g)[2 * i + u]; }, s)) return false;
    for (int k = 0; k < 8; k++) {
      w[c][0][k] = (s[0] & 0xffff) | (uint32_t)s[1] << 16;
      for (int g = 0; g < G; g++) memcpy(&w[c][1 + g][k], at(g), 4);
    }
    return true;
  }

  // Number c of 8 rows; lane k of x[g] holds bytes 4g .. 4g + 3 of row k.
  template <int G> SK_MY Y of(int c, const Y* x) const {
    Y s = yld(w[c][0]);
    SK_ALL (g, G) {
      s = ydot(s, x[g], yld(w[c][1 + g]));
      SS_HOLD(s);
    }
    return ysum(s);
  }
};

// FAN centres, and for 8 tokens the centre with the largest number. The tokens come as turn() lays them, with 128 added
// to every byte so that the bytes are unsigned.
struct Centres : Cols<FAN> {
  // c: the centres, TD bytes each; b: their biases. Returns false if a sum cannot be held in 16 bits.
  bool open(const int8_t* c, const int32_t* b) {
    bool ok = true;
    for (int i = 0; i < FAN; i++)
      ok &= set(i, NG, 128 - TOP, 128 + TOP, b[i], [&](int g) { return c + TD * i + 4 * g; });
    return ok;
  }

  // Index of the best centre for each of 8 tokens. The low bits of every number (mask FAN - 1) are replaced by the
  // index i, so that one max keeps both the number and its index; among equal numbers the larger index stays.
  SK_MY Y nearest(const Y* z) const {
    Y n = y32(INT32_MIN), k = y32(FAN - 1);
    const Y low = k;
    _Pragma("GCC unroll 2") for (int i = 0; i < FAN; i++) n =
        _mm256_max_epi32(n, _mm256_sub_epi32(_mm256_or_si256(of<NG>(i, z), low), k)),
                                                          k = _mm256_add_epi32(k, y32(-1));
    return _mm256_and_si256(n, low);
  }
};

// Transposes 8 tokens of TD bytes: lane k of z[g] gets bytes 4g .. 4g + 3 of token k.
SK_IN void turn(const void* tok, Y* z) {
  SK_ALL (u, 2) {
    SK_ALL (k, 4) z[4 * u + k] = ytwo((const char*)tok + TD * k + 16 * u, (const char*)tok + TD * (k + 4) + 16 * u);
    yturn(z + 4 * u);
  }
}

// The weights of the model, laid out for the kernels of this file.
struct Front {
  int weak = INT32_MIN, few = 0;  // weak: tokens under this value are marked, see branch()
  float knee = 1, slope = 0, by = 0;  // the window grows by slope * log2(L / knee), within +-by
  int32_t none[8];  // by tap: its sum on the mean row, used before the chain's start
  alignas(32) int32_t sal[TAPS][ZG][8];  // salience weights by tap and plane, repeated in all lanes
  // Token weights, plane by plane: w[g][0] holds the starts, w[g][1 + j] the weights of tap j. Lane k belongs to token
  // number number(k): vector v holds numbers 4v .. 4v + 3 and 16 + 4v .. 16 + 4v + 3.
  alignas(32) int32_t w[ZG][1 + GAP][TD];
  alignas(32) float mul[TD], add[TD];  // from a sum to a token byte, lanes ordered as in w
  // What a letter adds to a token, by tap and letter. The words of two vectors of w's order are interleaved, so that a
  // multiply-add in tokens() picks the even or the odd words.
  alignas(32) int16_t tl[GAP][32][TD];
  Centres first;  // the centres that branch() compares with

  // The token number at lane k of w, mul and add. In this order the packs in tokens() leave the bytes in sequence.
  static int number(int k) { return k / 8 * 4 + k % 4 + k / 4 % 2 * 16; }

  // Fills all tables from the model. Returns false if some sum cannot be held in 16 bits.
  bool open(const Model& m) {
    const int D = m.h->D, G = D / 4;
    bool ok = first.open(m.c1, m.b1);
    int s[2 * ZG];
    for (int t = 0; t < TAPS; t++) {
      none[t] = 0;
      for (int k = 0; k < D; k++) none[t] += ((const int8_t*)m.mean)[k] * m.sal[t * D + k];
      for (int g = 0; g < G; g++)
        for (int k = 0; k < 8; k++) memcpy(&sal[t][g][k], m.sal + t * D + 4 * g, 4);
      // Checks that each word summed over half of the planes stays in 16 bits from a start of zero, as lay() sums it.
      for (int h = 0; h < 4; h++)
        ok &= start(
            1, G / 2, 0, 128, 0,
            [&](int, int g, int u) { return (int)m.sal[t * D + h / 2 * D / 2 + 4 * g + h % 2 * 2 + u]; }, s);
// Arm inner loop: the bound is checked with the first byte 64 lower as well.
#ifdef S128_MAC
      int most[2] = {};
      for (int k = 0; k < D / 2; k++)
        if (const int x = m.sal[t * D + k]; k % 4 < 2)
          most[x < 0] += (k ? 128 : 64) * abs(x), most[x > 0] += (k ? 0 : 64) * abs(x);
      ok &= most[0] < 32768 && most[1] < 32768;
#endif
    }
    for (int k = 0; k < TD; k++) {
      const int c = number(k);
      // The last number, TD - 1, has weights of its own (m.wb, m.bl); tokens() also returns its raw sum.
      auto at = [&](int g, int j) { return c < TD - 1 ? m.wt + 128 * (j * G + g) + 4 * c : m.wb + 4 * (g * GAP + j); };
      ok &= start(2 * G, GAP, 0, 128, 0, [&](int i, int j, int u) { return (int)at(i / 2, j)[i % 2 * 2 + u]; }, s);
      for (int g = 0; g < G; g++) {
        w[g][0][k] = (s[2 * g] & 0xffff) | (uint32_t)s[2 * g + 1] << 16;
        for (int j = 0; j < GAP; j++) memcpy(&w[g][1 + j][k], at(g, j), 4);
      }
// Arm inner loop: the bytes are multiplied as signed ones, 128 lower, and the starts make up for it.
#ifdef S128_MAC
      for (int g = 0; g < G; g++)
        for (int i = 0; i < 4 * GAP; i++) ((int16_t*)&w[g][0][k])[i / 2 % 2] += 128 * at(g, i / 4)[i % 4];
#endif
      mul[k] = m.mul[c];
      add[k] = m.add[c];
      for (int a = 0; a < GAP * 32; a++)
        tl[a / 32][a % 32][k / 16 * 16 + k % 8 * 2 + k / 8 % 2] =
            c < TD - 1 ? ((const int16_t*)m.tl)[32 * a + c % 16 * 2 + c / 16] : m.bl[2 * a] / m.mean[G + 1];
    }
    return ok;
  }
};

// Working arrays of one chain, filled by lay() and keypoints() and read by tokens().
struct Rows {
  uint8_t *x, *aa;  // x: planes, LD bytes apart, 4 bytes a residue; aa: letter * 8
  uint16_t* is;  // a bit a residue: 1 = keypoint
  int32_t *s, *t, *u, *p;  // s[i + TAPS / 2]: salience of i; t, u, p: scratch of keypoints()
};

// The sequence K places back (K = 1..4): x moved up by K lanes, with the last K lanes of the preceding vector `was`
// entering at the bottom.
template <int K> SK_IN Y yback(Y x, Y was) {
  const Y h = _mm256_permute2x128_si256(was, x, 0x21);
  if constexpr (K == 4) return h;
  else return _mm256_alignr_epi8(x, h, 16 - 4 * K);
}

// Copies the first G planes of a chain to r.x, its letters to r.aa, and writes the salience sums to r.s, 8 residues at
// a time. z: the planes of the chain, ld_ bytes apart; L: its length; n: positions to fill, those from L on with the
// mean row and letter 31. For i < L, look(i, x) is handed the planes of residues i .. i + 7.
template <int G, class F> __attribute__((noinline)) void lay(const Model& m, const Front& f, const Rows& r,
                                                             const uint8_t* z, long ld_, int L, long n, F look) {
  const Y off = y32(128 * m.mean[G] - (ZREST - 64)), by = y32(16384 / m.mean[G]), one = _mm256_set1_epi8(1);
  Y was[6];
  // The preceding vectors of the taps and of their partial sums; before the chain starts they hold the mean row's sums.
  SK_ALL (t, 3) was[t] = y32(f.none[t]);
  was[3] = y32(f.none[5] + f.none[1]);
  was[4] = y32(f.none[4] + f.none[0]);
  was[5] = y32(f.none[3]);
  for (long i = 0; i < n; i += 8) {
    Y x[G], b = _mm256_setzero_si256(), on = y32(255), l;
    const uint8_t* q = z + 4 * i;
    SK_ALL (g, G) {
      __builtin_prefetch(q + 256);
      __builtin_prefetch(r.x + g * LD + 4 * i + 256);
      x[g] = ylu(q);
      q += ld_;
    }
    // The last plane l holds the letters.
    __builtin_prefetch(q + 256);
    l = ylu(q);
    if (i + 8 > L) {
      const Y in = _mm256_cmpgt_epi32(y32(L - i), yiota());
      SK_ALL (g, G) x[g] = _mm256_blendv_epi8(ybc(m.mean + g), x[g], in);
      l = _mm256_blendv_epi8(y32(31), l, in);
      on = _mm256_and_si256(on, in);
    }
    // The first byte of each row inside the chain is replaced by a number made from the sum of the bytes of the planes
    // and the bits above the letter in the last plane, scaled by m.mean[G].
    SK_ALL (g, G / 2) b = ydot(b, _mm256_add_epi8(x[2 * g], x[2 * g + 1]), one);
    b = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(_mm256_srai_epi32(l, 5), 7), off),
                         _mm256_madd_epi16(b, _mm256_set1_epi16(255)));
    x[0] = _mm256_blendv_epi8(x[0], _mm256_mulhrs_epi16(b, by), on);
    // The letter (low five bits) times 8, packed to a byte a residue.
    l = _mm256_slli_epi32(_mm256_and_si256(l, y32(31)), 3);
    l = _mm256_packs_epi32(l, l);
    l = _mm256_packus_epi16(l, l);
    _mm_storel_epi64((__m128i*)(r.aa + i),
                     _mm_unpacklo_epi32(_mm256_castsi256_si128(l), _mm256_extracti128_si256(l, 1)));
    SK_ALL (g, G) yst(r.x + g * LD + 4 * i, x[g]);
#ifdef S128_MAC
    const Y low = _mm256_sub_epi8(x[0], y32(MID));
#endif
    // Dot product of the 8 rows with the salience weights of tap t, summed in 16 bits over each half of the planes.
    auto tap = [&](int t) __attribute__((always_inline)) {
// Arm inner loop: the same sum, with the first byte lowered by MID and that made up for in 32 bits.
#ifdef S128_MAC
      {
        s128_four a, b;
        SK_ALL (g, G / 2)
          if (g) a.add(x[g], yld(f.sal[t][g]).lo), b.add(x[G / 2 + g], yld(f.sal[t][G / 2 + g]).lo);
          else a.add<false>(low, yld(f.sal[t][0]).lo), b.add<false>(x[G / 2], yld(f.sal[t][G / 2]).lo);
        return s128_wide(s128_wide(y32(MID * (int8_t)f.sal[t][0][0]), a.sum()), b.sum());
      }
#endif
      Y s[2];
      SK_ALL (h, 2) {
        s[h] = _mm256_maddubs_epi16(x[G - 1 - h * G / 2], yld(f.sal[t][G - 1 - h * G / 2]));
        SK_ALL (g, G / 2 - 1) {
          s[h] = ydot(s[h], x[G - 2 - h * G / 2 - g], yld(f.sal[t][G - 2 - h * G / 2 - g]));
          SS_HOLD(s[h]);
        }
      }
      return _mm256_add_epi32(ysum(s[0]), ysum(s[1]));
    };
    // r.s[i] sums tap t at residue i - (TAPS - 1) + t. Taps four places apart are joined first, then these sums are
    // shifted by one, two and three places.
    Y s[3];
    SK_ALL (t, 3) {
      const Y a = tap(t);
      s[t] = _mm256_add_epi32(tap(t + 4), yback<4>(a, was[t]));
      was[t] = a;
    }
    const Y a = tap(3);
    yst(r.s + i, _mm256_add_epi32(_mm256_add_epi32(s[2], yback<1>(s[1], was[3])),
                                  _mm256_add_epi32(yback<2>(s[0], was[4]), yback<3>(a, was[5]))));
    was[3] = s[1];
    was[4] = s[0];
    was[5] = a;
    if (i < L) look(i, x);
  }
}

// Marks the keypoints of a chain in o.is and returns their number. A residue is a keypoint if it has the largest
// salience in some window of w residues that holds it. Done in passes through memory: maximum of four, maximum of each
// window, then the minimum of these over the windows that hold a residue, which equals its own value if it is one.
inline int keypoints(const Model& m, const Front& f, const Rows& o, int L) {
  // Window: that of the model, changed with the log of the length, within 4..32.
  const int w =
      std::clamp<int>(m.h->win + lrintf(std::clamp(f.slope * dm::log2f(std::max(L, 1) / f.knee), -f.by, f.by)), 4, 32);

  enum { PAD = 32 };  // entries filled before and behind the arrays

  const int n = L + 15 & ~15, na = std::max(1, L - w + 1);  // na: number of windows
  int32_t *u = o.u, *p = o.p, *t = o.t + PAD;
  const Y least = y32(INT32_MIN), most = y32(INT32_MAX);
  Y at = yiota();
  // The low six bits of the salience give way to the position mod 64, so that no two values in a window are equal.
  for (int i = 0; i < n; i += 8, at = _mm256_add_epi32(at, y32(8)))
    yst(u + i, _mm256_or_si256(_mm256_and_si256(at, y32(63)), _mm256_and_si256(ylu(o.s + i + TAPS / 2), y32(~63))));
  SK_ALL (k, 7) yst(u + L + 8 * k, least);
  for (int i = 0; i < std::max<int>(n, PAD); i += 8)
    yst(p + i, _mm256_max_epi32(_mm256_max_epi32(ylu(u + i), ylu(u + i + 1)),
                                _mm256_max_epi32(ylu(u + i + 2), ylu(u + i + 3))));
  // t[i]: the maximum of the window that starts at i, from overlapping maxima of four.
  for (int i = 0; i < na; i += 8) {
    Y x = _mm256_max_epi32(ylu(p + i), ylu(p + i + w - 4));
    for (int k = 4; k < w - 4; k += 4) x = _mm256_max_epi32(x, ylu(p + i + k));
    yst(t + i, x);
  }
  // Where there is no window, t holds the largest value, which never lowers a minimum.
  SK_ALL (k, 4) yst(t - PAD + 8 * k, most);
  SK_ALL (k, 6) yst(t + na + 8 * k, most);
  for (int i = -PAD + 8; i < n; i += 8)
    yst(p + PAD + i, _mm256_min_epi32(_mm256_min_epi32(ylu(t + i), ylu(t + i - 1)),
                                      _mm256_min_epi32(ylu(t + i - 2), ylu(t + i - 3))));
  int k = 0;
  yst(p, most);
  p += PAD;
  for (int i = 0; i < n; i += 8) {
    Y x = _mm256_min_epi32(ylu(p + i), ylu(p + i - w + 4));
    for (int k = 4; k < w - 4; k += 4) x = _mm256_min_epi32(x, ylu(p + i - k));
    k += __builtin_popcount(((uint8_t*)o.is)[i / 8] =
                                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(x, ylu(u + i)))));
  }
  o.is[n / 16] = 0;  // a zero word ends the mask
  return k;
}

// Makes the TT tokens at the keypoints key[0..TT), two at a time and plane by plane. A token reads the GAP residues
// from key - GAP / 2 on. tok: TD bytes a token, within +-TOP; lin: the raw sum of number TD - 1.
template <int G> __attribute__((noinline)) void tokens(const Model& m, const Front& f, const Rows& o,
                                                       const uint16_t* key, int8_t* tok, int32_t* lin) {
  const Y even = y32(m.mean[G + 1]), odd = y32(m.mean[G + 1] << 16);
  for (int r = 0; r < TT; r += 2) {
    alignas(32) int32_t s[2][TD];
    const uint8_t* p[2];
    SK_ALL (u, 2) {
      const long i = key[r + u] - GAP / 2;
      p[u] = o.x + 4 * i;
      // The sums start with what the letters of the GAP residues add (Front::tl), times m.mean[G + 1].
      uint64_t l;
      memcpy(&l, o.aa + i, 8);
      Y y[2] = {};
      SK_ALL (j, GAP)
        SK_ALL (h, 2) y[h] = _mm256_add_epi16(y[h], yld(f.tl[j][0] + 4 * (l >> 8 * j & 255) + 16 * h));
      SK_ALL (v, 4) yst(s[u] + 8 * v, _mm256_madd_epi16(y[v / 2], v % 2 ? odd : even));
    }
    for (int g = 0; g < G; g++, p[0] += LD, p[1] += LD) {
// Arm inner loop: the bytes are taken as signed ones, 128 lower; the starts of Front::open make up for it.
#ifdef S128_MAC
      SK_ALL (u, 2) {
        s128_four a[4];
        const Y x = _mm256_xor_si256(ylu(p[u]), _mm256_set1_epi8(-128));
        SK_ALL (j, GAP) {
          const __m128i y = s128_lane32(j < 4 ? x.lo : x.hi, j % 4);
          SK_ALL (v, 4)
            if (j) a[v].add(yld(f.w[g][1 + j] + 8 * v), y);
            else a[v].add<false>(yld(f.w[g][1] + 8 * v), y);
        }
        SK_ALL (v, 4)
          yst(s[u] + 8 * v, s128_wide(yld(s[u] + 8 * v), _mm256_add_epi16(a[v].sum(), yld(f.w[g][0] + 8 * v))));
      }
      continue;
#endif
      Y a[2][4];
      SK_ALL (v, 4) a[0][v] = a[1][v] = yld(f.w[g][0] + 8 * v);
      SK_ALL (j, GAP) {
        const Y x[2] = {ybc(p[0] + 4 * j), ybc(p[1] + 4 * j)};
        SK_ALL (v, 4) {
          Y w = yld(f.w[g][1 + j] + 8 * v);
          SS_HOLD(w);
          SK_ALL (u, 2) {
            a[u][v] = ydot(a[u][v], x[u], w);
            SS_HOLD(a[u][v]);
          }
        }
      }
      SK_ALL (u, 2)
        SK_ALL (v, 4) yst(s[u] + 8 * v, _mm256_add_epi32(ysum(a[u][v]), yld(s[u] + 8 * v)));
    }
    // Scale, round, pack to bytes in the order of the numbers, and limit to +-TOP.
    SK_ALL (u, 2) {
      auto y = [&](int v) {
        return _mm256_cvtps_epi32(_mm256_fmadd_ps(_mm256_cvtepi32_ps(yld(s[u] + 8 * v)), _mm256_load_ps(f.mul + 8 * v),
                                                  _mm256_load_ps(f.add + 8 * v)));
      };
      yst(tok + (r + u) * TD,
          _mm256_max_epi8(_mm256_set1_epi8(-TOP),
                          _mm256_min_epi8(_mm256_set1_epi8(TOP), _mm256_packs_epi16(_mm256_packs_epi32(y(0), y(1)),
                                                                                    _mm256_packs_epi32(y(2), y(3))))));
      lin[r + u] = s[u][TD - 1];
    }
  }
}

// For 8 tokens: lin = round(part * mula + adda) + round(lam * n2), where part is the raw sum from tokens() and n2 the
// squared norm of the token. br gets a byte a token: the index of the best centre, plus the bit FAN if n2 + 2 * lin is
// under f.weak.
SK_IN void branch(const Model& m, const Front& f, const int8_t* tok, const int32_t* part, int32_t* lin, uint8_t* br) {
  Y z[NG], sq[2] = {};
  turn(tok, z);
  SK_ALL (g, NG) {
    // Absolute values serve as both the unsigned and the signed factor of the squares; the xor adds 128 to every byte.
    const Y y = _mm256_abs_epi8(z[g]);
    sq[g % 2] = ydot(sq[g % 2], y, y);
    z[g] = _mm256_xor_si256(z[g], _mm256_set1_epi8(-128));
  }
  const Y n2 = _mm256_add_epi32(ysum(sq[0]), ysum(sq[1])),
          b = _mm256_add_epi32(
              _mm256_cvtps_epi32(
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(ylu(part)), _mm256_set1_ps(m.h->mula), _mm256_set1_ps(m.h->adda))),
              _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_set1_ps(m.h->lam), _mm256_cvtepi32_ps(n2))));
  yst(lin, b);
  Y n = _mm256_or_si256(
      f.first.nearest(z),
      _mm256_and_si256(y32(FAN), _mm256_cmpgt_epi32(y32(f.weak), _mm256_add_epi32(n2, _mm256_add_epi32(b, b)))));
  n = _mm256_packs_epi32(n, n);
  n = _mm256_packus_epi16(n, n);
  _mm_storel_epi64((__m128i*)br, _mm_unpacklo_epi32(_mm256_castsi256_si128(n), _mm256_extracti128_si256(n, 1)));
}

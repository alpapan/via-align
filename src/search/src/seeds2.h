// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// seeds2.h: the 256-bit form of part of seedk.h (cells, visits, scan and chaining of the seed search). It gives the
// same hits in the same order.
// A token is a row of TD signed bytes. Tokens are grouped in cells round centres and handled in tiles of up to TILE; a
// visitor is a token that is compared with the tokens of a cell; a bar is a score threshold.
// A vector holds sixteen tokens, one 16-bit word each; the other side of a dot product is broadcast as pairs of bytes
// to all words.
// Sums are 16-bit words, modulo 2^16. Where the norms do not prove (Cauchy-Schwarz) that a sum stays within its window,
// it is computed number by number in scalar code.
// A slot is named by four times its number, which serves as an address offset. In a mask of visits the first visitor
// has the lowest bit.

namespace s2 {
using v8::Y;
using v8::ld;
using v8::st;
using v8::all;
using v8::all16;
using v8::bc;
using v8::nil;
using v8::iota;
using v8::add;
using v8::sub;
using v8::both;
using v8::any;
using v8::but;
using v8::over;
using v8::same;
using v8::pick;
using v8::mix;
using v8::bits;
using v8::upto;
using v8::halves;
using v8::twice;
using v8::real;
using v8::fetch;
using v8::close;
using v8::by;
using v8::here;
using v8::most;
using v8::least;

// NW: byte pairs in a token row. HALF: added to signed bytes to make the unsigned operand of dot(). WIN: largest value
// of a 16-bit sum.
enum { NW = TD / 2, HALF = 64, WIN = 32767 };

V8 Y add16(Y a, Y b) { return _mm256_add_epi16(a, b); }

// Unsigned bytes u times signed bytes s; each pair of products is summed into a 16-bit word (saturating).
V8 Y dot(Y u, Y s) { return _mm256_maddubs_epi16(u, s); }

// Sums adjacent signed 16-bit words into 32-bit lanes.
V8 Y wide(Y x) { return _mm256_madd_epi16(x, all16(1)); }

// The float shuffle on integer vectors: in each 128-bit half, two 32-bit lanes of a, then two of b, chosen by M.
template <int M> V8 Y twixt(Y a, Y b) {
  return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b), M));
}

// Floats to 32-bit integers, rounded.
V8 Y whole(__m256 x) { return _mm256_cvtps_epi32(x); }

V8 __m256 fl(float x) { return _mm256_set1_ps(x); }

// Loads two adjacent 32-bit numbers as one 64-bit value; the empty asm makes the compiler hold it in a register.
V8 uint64_t two(const uint32_t* p) {
  uint64_t x;
  memcpy(&x, p, 8);
  asm("" : "+r"(x));
  return x;
}

// Makes the compiler keep the address in one register.
V8 const char* fixed(const char* p) {
  asm("" : "+r"(p));
  return p;
}

// Exact dot product of two token rows of TD signed bytes (scalar path).
inline int dot(const int8_t* a, const int8_t* b) {
  int s = 0;
  for (int k = 0; k < TD; k++) s += a[k] * b[k];
  return s;
}

// The low 16 bits of x in both halves of a 32-bit number, so that a 32-bit broadcast fills all 16-bit words.
inline int twin(int x) { return (x & 0xffff) * 0x10001u; }

// The largest (top) or the smallest of the eight 32-bit lanes of x.
inline int ends(Y x, bool top) {
  alignas(32) int32_t v[8];
  st(v, x);
  return top ? *std::max_element(v, v + 8) : *std::min_element(v, v + 8);
}

// Writes a row as NW pairs of bytes, each pair twice in a 32-bit entry, ready to be broadcast to all words. The pairs
// stand in the order that the unpack instructions leave; turn() numbers them alike.
V8 void spread(Y x, int32_t* w) {
  st(w, _mm256_unpacklo_epi16(x, x));
  st(w + 8, _mm256_unpackhi_epi16(x, x));
}

// Transposes 16 rows: put(e, x) receives the vector whose word j holds the byte pair of row(j) that spread() leaves at
// entry e.
template <class F, class G> V8 void turn(F row, G put) {
  V8_ALL (h, 2) {
    Y a[8], b[8];
    V8_ALL (j, 8) a[j] = halves(row(j) + 16 * h, row(8 + j) + 16 * h);
    V8_ALL (k, 4)
      b[2 * k] = _mm256_unpacklo_epi16(a[2 * k], a[2 * k + 1]),
            b[2 * k + 1] = _mm256_unpackhi_epi16(a[2 * k], a[2 * k + 1]);
    V8_ALL (w, 2) {
      V8_ALL (m, 2)
        a[2 * m] = _mm256_unpacklo_epi32(b[4 * m + w], b[4 * m + 2 + w]),
              a[2 * m + 1] = _mm256_unpackhi_epi32(b[4 * m + w], b[4 * m + 2 + w]);
      V8_ALL (t, 2)
        put(8 * w + 4 * h + 2 * t, _mm256_unpacklo_epi64(a[t], a[2 + t])),
            put(8 * w + 4 * h + 2 * t + 1, _mm256_unpackhi_epi64(a[t], a[2 + t]));
    }
  }
}

// Adds to the 16-bit sums a[r][u] the dot products of four rows w(r), as spread() writes them, with U vectors of 16
// tokens z[e][u], as turn() gives them. HIGH: the vectors hold bytes + HALF (unsigned operand), else the rows do.
template <int U, bool HIGH, class F> V8 void dots(Y (*a)[U], const Y (*z)[2], F w) {
#ifdef S128_MAC  // NEON form: both sides are multiplied as signed bytes
  V8_ALL (u, U) {
    s128_four s[4];
    __m128i y[4];
    V8_ALL (e, NW) {
      const Y x = z[e][u];
      V8_ALL (r, 4) {
        if (e % 4 == 0) y[r] = s128_held(w(r) + e);
        if (e) s[r].add(x, s128_lane32(y[r], e % 4));
        else s[r].add<false>(x, s128_lane32(y[r], 0));
      }
    }
    V8_ALL (r, 4) a[r][u] = add16(a[r][u], s[r].sum());
  }
  return;
#endif
  V8_ALL (e, NW) {
    Y x[U];
    V8_ALL (u, U) x[u] = here(_mm256_load_si256(z[e] + u));
    V8_ALL (r, 4) {
      const Y y = bc(w(r) + e);
      V8_ALL (u, U) a[r][u] = here(add16(a[r][u], HIGH ? dot(x[u], y) : dot(y, x[u])));
    }
  }
}

// The centres of the cells: FAN branches of FAN centres each. w: the centres as spread() writes them. near: the value
// at which the sum for the nearest centre starts. room[b]: the largest norm^2 of a token for which the 16-bit sums of
// branch b hold, room[FAN]: the same for the scores of probe(); -1: never. All 16-bit constants are stored as twin().
struct Mids {
  // The score / 4 of a token is (start + dot) / 4 + high. wide: factor on the token's norm^2 / 4 in the score; size:
  // what the cell adds to the count of probe(). fill() does not set wide and size.
  struct Cell {
    int32_t start, high, wide, size;
  };

  int32_t (*w)[NW], *near;
  Cell* of;
  int room[FAN + 1], far[FAN];  // the caller sets room[FAN] to the least of far

  // Bytes of memory that open() needs for K centres.
  static size_t bytes(int K) { return K * (4 * NW + 4 + sizeof(Cell)); }

  // Lays the arrays into p.
  void open(const Model& m, void* p) {
    w = (int32_t(*)[NW])p;
    of = (Cell*)(w + m.h->K);
    near = (int32_t*)(of + m.h->K);
  }

  // Fills w, near, start, high, room and far of branch b from the model.
  void fill(const Model& m, int b) {
    // Largest norm^2 of a token for which |dot| with a centre of this norm^2 stays within `left` (Cauchy-Schwarz); -1
    // if none.
    auto fits = [](int left, int norm) {
      return left < 0 ? -1 : norm ? (int)std::min<int64_t>((int64_t)left * left / norm, INT32_MAX) : INT32_MAX;
    };
    int at[FAN], sum[FAN], norm[FAN];
    room[b] = far[b] = INT32_MAX;
    for (int k = 0; k < FAN; k++) {
      const int d = b * FAN + k;
      const int8_t* c = m.c2 + d * TD;
      spread(ld(c), w[d]);
      norm[k] = dot(c, c);
      sum[k] = 0;
      for (int j = 0; j < TD; j++) sum[k] += c[j];
      const int cb = m.cb[d] + 128 * sum[k];
      at[k] = m.b2[d] + 128 * sum[k];
      // HALF * sum takes back what the HALF added to the bytes of the token brings into the dot product.
      of[d].start = twin((cb & 3) - HALF * sum[k]);
      of[d].high = twin(cb >> 2);
      far[b] = std::min(far[b], fits(cb >> 2 == (int16_t)(cb >> 2) ? WIN - 3 : -1, norm[k]));
    }
    // The start values of a branch are centred round mid. It is a multiple of FAN, so the low bits that nearest()
    // replaces by the index are cut alike.
    const int mid = (*std::max_element(at, at + FAN) / 2 + *std::min_element(at, at + FAN) / 2) & -FAN;
    for (int k = 0; k < FAN; k++)
      near[b * FAN + k] = twin(at[k] - mid - HALF * sum[k]),
                     room[b] = std::min(room[b], fits(WIN - std::abs(at[k] - mid), norm[k]));
  }
};

// For the n tokens of a tile (rows of TD bytes, U vectors of 16): br[i] = index, 0 to FAN - 1, of the nearest centre of
// branch b, the one with the largest bias + dot product.
template <int U> SK_OUT void nearest(const Model& m, const Mids& c, int b, const char* row, int n, uint32_t* br) {
  Y z[NW][2], top[U], norm = nil();
  // Transpose the rows, add HALF to the bytes, and take the largest norm^2 (saturating) over the tokens before n.
  V8_ALL (u, U) {
    Y s = nil();
    top[u] = all16(-WIN - 1);
    turn([&](int j) { return row + TD * (16 * u + j); },
         [&](int e, Y x) {
           const Y y = _mm256_abs_epi8(x);
           s = _mm256_adds_epu16(s, dot(y, y));
           z[e][u] = _mm256_add_epi8(x, _mm256_set1_epi8(HALF));
         });
    norm = _mm256_max_epu16(
        norm, both(s, _mm256_cmpgt_epi16(all16(n - 16 * u),
                                         _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15))));
  }
  // Scalar path where a norm is too large for the 16-bit sums; a saturated norm (65535) always counts as too large.
  const Y more = _mm256_subs_epu16(norm, all16(std::min(c.room[b], 65534)));
  if (__builtin_expect(c.room[b] < 0 || !_mm256_testz_si256(more, more), 0)) {
    for (int i = 0; i < n; i++) {
      int best = INT32_MIN;
      alignas(32) int8_t one[TD];
      memset(one, 1, TD);
      for (int k = 0; k < FAN; k++) {
        const int8_t* x = m.c2 + (b * FAN + k) * TD;
        best = std::max(best, (m.b2[b * FAN + k] + dot(x, (const int8_t*)row + TD * i) + 128 * dot(x, one) & -FAN) | k);
      }
      br[i] = best & FAN - 1;
    }
    return;
  }
  const int32_t(*w)[NW] = c.w + b * FAN, *near = c.near + b * FAN;
  Y k = nil();
  const Y cut = all16(-FAN);
  // Four centres at a time. The low bits of each sum are replaced by the index of the centre, so one maximum gives
  // both.
  for (int i = 0; i < FAN; i += 4, w += 4) {
    Y a[4][U];
    V8_ALL (r, 4)
      V8_ALL (u, U) a[r][u] = bc(near + i + r);
    dots<U, true>(a, z, [&](int r) { return w[r]; });
    V8_ALL (r, 4) {
      V8_ALL (u, U) top[u] = _mm256_max_epi16(top[u], any(both(a[r][u], cut), k));
      k = add16(k, all16(1));
    }
  }
  V8_ALL (u, U) {
    const Y x = but(top[u], cut);
    st(br + 16 * u, _mm256_cvtepu16_epi32(_mm256_castsi256_si128(x)));
    st(br + 16 * u + 8, _mm256_cvtepu16_epi32(_mm256_extracti128_si256(x, 1)));
  }
}

// The order of the tokens of a tile. who[bit of a mask of visits] = 4 x token (second half: the second tile of a pair).
// For a tile of n tokens: at[n] = the tokens in the order in which they are scanned, up[n] = the distance of their bit
// from the sign bit, in[n] = the mask of their bits.
struct Order {
  uint8_t who[2 * TILE], at[TILE + 1][TILE], up[TILE + 1][TILE];
  uint32_t in[TILE + 1];
};

constexpr Order order() {
  Order o{};
  for (int n = 0; n <= TILE; n++)
    for (int l = 0, k = 0; l < TILE; l++) {
      // l: place in the order of the scan; t: the token; bit: its bit in the byte mask that probe() takes of the packed
      // comparisons.
      const int t = l / 16 * 16 + l % 8 * 2 + l / 8 % 2, bit = l % 16 / 4 * 8 + l / 16 * 4 + l % 4;
      o.who[bit] = 4 * t;
      o.who[TILE + bit] = 4 * (TILE + t);
      if (t < n) o.at[n][k] = t, o.up[n][k++] = 31 - bit, o.in[n] |= 1u << bit;
    }
  return o;
}

alignas(64) inline constexpr Order ORDER = order();

// Constants of probe(). A token's own part of the bar for a visit is visit - vb * bias - vn * norm^2; its half bar is
// bias - (sa * (bias - th) + sb * best score + s0).
struct Bars {
  float vn, vb, visit, sa, sb, s0;
  int th;
};

// Does for a tile of n tokens what probe() of seedk.h and the lines around it do: scores the tokens against the NC
// candidate cells cand[], sets each token's bar for a visit, and stores for cell k the mask of visiting tokens (bits as
// in ORDER) at see[spot[k]]. sc: room for the scores. odd: 32 bits of a mask are written, else 64, of which the upper
// half is zero. note and span: see below.
template <int U> SK_OUT void probe(const Model& m, const Mids& c, const char* row, uint64_t* note, int n,
                                   const uint16_t* cand, const Visit& v, const Bars& p, Y (*sc)[2], uint32_t* see,
                                   const uint32_t* spot, bool odd, Y* span) {
  Y z[NW][2], norm[U], own[U], top[U], best[U], x[2 * U], sum[2 * U], b[2 * U], hi[2 * U], in[2 * U], big = nil();
  // The token whose row lies in word j of vector u, chosen so that the packed comparisons give the bits of ORDER.
  auto who = [](int u, int j) { return U > 1 ? ORDER.who[j / 8 * 16 + 8 * u + j % 8] / 4 : j % 8 * 2 + j / 8; };
  V8_ALL (u, U) {
    Y s[2] = {}, t = nil();
    turn([&](int j) { return row + TD * who(u, j); },
         [&](int e, Y x) {
           const Y y = _mm256_abs_epi8(x);
           s[e / 8] = add16(s[e / 8], dot(y, y));
           t = add16(t, dot(_mm256_set1_epi8(1), x));
           z[e][u] = _mm256_add_epi8(x, _mm256_set1_epi8(HALF));
         });
    // In 32-bit lanes: eight consecutive tokens, the even ones first. x: norm^2; sum: HALF x the sum of the bytes; b,
    // hi: low half (the bias) and high half of the notes; in: lanes of tokens before n.
    V8_ALL (h, 2) {
      auto half = [&](Y a, Y b) { return h ? _mm256_unpackhi_epi16(a, b) : _mm256_unpacklo_epi16(a, b); };
      const int k = 2 * u + h, o = who(u, 4 * h);
      const Y n0 = ld(note + o), n1 = ld(note + o + 4);
      x[k] = add(half(s[0], nil()), half(s[1], nil()));
      sum[k] = _mm256_srai_epi32(half(nil(), t), 10);
      hi[k] = twixt<0xdd>(n0, n1);
      b[k] = by(twixt<0x88>(n0, n1), _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7));
      in[k] = over(all(n - o), _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
      big = most(big, both(x[k], in[k]));
    }
    // The token's own part of the bar for a visit.
    auto mine = [&](int k) {
      return whole(_mm256_fnmadd_ps(real(x[k]), fl(p.vn), _mm256_fnmadd_ps(real(b[k]), fl(p.vb), fl(p.visit))));
    };
    norm[u] = _mm256_packs_epi32(_mm256_srai_epi32(x[2 * u], 2), _mm256_srai_epi32(x[2 * u + 1], 2));
    own[u] = _mm256_packs_epi32(mine(2 * u), mine(2 * u + 1));
    top[u] = best[u] = all16(-WIN - 1);
  }
  // span[0]: running largest norm^2, lane by lane.
  span[0] = most(span[0], big);
  // top: the best plain score s; sc[k][u]: s plus the term of the norm, and best its maximum.
  auto score = [&](int k, int u, Y s) __attribute__((always_inline)) {
    top[u] = _mm256_max_epi16(top[u], s);
    best[u] = _mm256_max_epi16(best[u],
                               sc[k][u] = _mm256_adds_epi16(s, _mm256_mulhi_epi16(norm[u], bc(&c.of[cand[k]].wide))));
  };
  // Scalar path where a norm is too large for the 16-bit sums, else four cells at a time.
  if (__builtin_expect(bits(over(big, all(c.room[FAN]))) || c.room[FAN] < 0, 0))
    for (int k = 0; k < NC; k++)
      V8_ALL (u, U) {
        alignas(32) int16_t s[16];
        int8_t one[TD];
        memset(one, 1, TD);
        const int8_t* y = m.c2 + cand[k] * TD;
        for (int j = 0; j < 16; j++)
          s[j] = std::clamp(m.cb[cand[k]] + dot(y, (const int8_t*)row + TD * who(u, j)) + 128 * dot(y, one) >> 2,
                            -WIN - 1, +WIN);
        score(k, u, ld(s));
      }
  else
    for (int k = 0; k < NC; k += 4) {
      Y a[4][U];
      const int32_t* w[4];
      V8_ALL (r, 4) {
        const int d = cand[k + r];
        w[r] = c.w[d];
        V8_ALL (u, U) a[r][u] = bc(&c.of[d].start);
        __builtin_prefetch(see + spot[k + r + NC], 1);
      }
      dots<U, true>(a, z, [&](int r) { return w[r]; });
      V8_ALL (r, 4)
        V8_ALL (u, U) score(k + r, u, _mm256_adds_epi16(_mm256_srai_epi16(a[r][u], 2), bc(&c.of[cand[k + r]].high)));
    }
  // The bar lo: a share of the best score plus the token's own part.
  Y lo[U], has[2][U] = {};
  V8_ALL (u, U) lo[u] = _mm256_adds_epi16(_mm256_mulhrs_epi16(best[u], all16(v.share)), own[u]);
  // Sum the sizes of the cells that pass the bar (saturating); what exceeds v.most raises the bar by v.slope, by v.top
  // at most.
  for (int k = 0; k < NC; k += 2)
    V8_ALL (r, 2) {
      const Y s = bc(&c.of[cand[k + r]].size);
      V8_ALL (u, U) has[r][u] = _mm256_adds_epu16(has[r][u], but(s, _mm256_cmpgt_epi16(lo[u], sc[k + r][u])));
    }
  V8_ALL (u, U)
    lo[u] = _mm256_adds_epi16(
        lo[u],
        _mm256_min_epu16(all16(v.top),
                         _mm256_mulhi_epu16(_mm256_subs_epu16(_mm256_adds_epu16(has[0][u], has[1][u]), all16(v.most)),
                                            all16(v.slope))));
  const uint32_t on = ORDER.in[n];
  // Mask of the tokens before n whose score for cell k is not under their bar.
  auto visits = [&](int k) __attribute__((always_inline)) {
    const Y a = _mm256_cmpgt_epi16(lo[0], sc[k][0]);
    return ~(uint32_t)_mm256_movemask_epi8(U > 1 ? _mm256_packs_epi16(a, _mm256_cmpgt_epi16(lo[U - 1], sc[k][U - 1]))
                                                 : _mm256_shuffle_epi32(_mm256_packs_epi16(a, a), 0x50)) &
           on;
  };
  if (odd)
    for (int k = 0; k < NC; k++) see[spot[k]] = visits(k);
  else
    for (int k = 0; k < NC; k++) {
      const uint64_t y = visits(k);
      memcpy(see + spot[k], &y, 8);
    }
  // In the low half of each note the bias gives way to the half bar less HALF x the sum of the token's bytes, which is
  // what the HALF of the other side adds to a dot product; the high half stays. span[1], span[2]: running least and
  // largest half bar.
  V8_ALL (k, 2 * U) {
    const Y t = _mm256_srai_epi32(
                k % 2 ? _mm256_unpackhi_epi16(top[k / 2], top[k / 2]) : _mm256_unpacklo_epi16(top[k / 2], top[k / 2]),
                16),
            half = sub(b[k], whole(_mm256_fmadd_ps(real(sub(b[k], all(p.th))), fl(p.sa),
                                                   _mm256_fmadd_ps(real(t), fl(p.sb), fl(p.s0))))),
            y = by(sub(half, sum[k]), _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7));
    span[1] = least(span[1], pick(in[k], half, span[1]));
    span[2] = most(span[2], pick(in[k], half, span[2]));
    uint64_t* o = note + who(k / 2, k % 2 * 4);
    st(o, _mm256_unpacklo_epi32(y, hi[k]));
    st(o + 4, _mm256_unpackhi_epi32(y, hi[k]));
  }
}

// Ranges over a set of tokens: largest norm^2, least and largest half bar.
struct Span {
  int norm, low, high;

  void with(const Span& x) {
    norm = std::max(norm, x.norm);
    low = std::min(low, x.low);
    high = std::max(high, x.high);
  }

  // Whether the half bar of any of these visitors + mid + its dot product with any token of q stays a 16-bit word. Sets
  // mid so that the half bars are centred round zero.
  bool holds(const Span& q, int& mid) const {
    mid = -(low / 2 + high / 2);
    return std::max<double>(high + mid, -low - mid) + std::sqrt((double)norm * q.norm) < WIN;
  }
};

// home[c] = first slot of cell c | number of entries << 32, an entry being a pair of tiles. For each of the n cells:
// first[i] = where its entries start in tag; each entry = 4 x its first slot. Cells are read in fours and tags written
// in eights, so both arrays need spare room.
SK_OUT void tags(const uint16_t* cell, size_t n, const uint64_t* home, U tag, U first) {
  const Y step = _mm256_slli_epi32(iota(), 8);
  size_t o = 0;
  for (size_t i = 0; i < n; i += 4) {
    uint64_t x[4];
    V8_ALL (u, 4) x[u] = home[cell[i + u]];
    V8_ALL (u, 4) {
      Y y = add(all(4 * x[u]), step);
      first[i + u] = o;
      size_t j = o;
      o += x[u] >> 32;
      while (st(tag + j, y), __builtin_expect((j += 8) < o, 0)) y = add(y, all(64 * TILE));
    }
  }
}

// Of the n cells cell[], finds those above d that stand in the candidate list cand[] of cell d: to[] = i << 16 | place
// in that list; returns their number. place[cell] is set to d << 8 | place in the list of d. `to` is written one entry
// past the result.
SK_OUT uint32_t twins(const uint16_t* cell, int n, uint32_t d, const uint16_t* cand, U place, U to) {
  uint32_t k = 0;
  for (uint32_t l = 0; l < NC; l++) place[cand[l]] = d << 8 | l;
  for (int i = 0; i < n; i++) {
    const uint32_t c = cell[i], x = place[c] ^ d << 8;
    to[k] = i << 16 | x;
    k += c > d & x < NC;
  }
  return k;
}

// Expands the 64-bit masks of visits k[i]: slot gets the visitors' names (tag[i] + 4 x token, lowest bit first), end[i
// + 1] the running count. Names are written in fours, so slot needs spare entries behind the last.
SK_OUT void guests(const uint64_t* k, CU tag, size_t n, U slot, U end) {
  size_t at = end[0] = 0;
  for (size_t i = 0; i < n; i++) {
    uint64_t x = k[i];
    const uint32_t o = tag[i];
    uint32_t* to = slot + at;
    end[i + 1] = at += __builtin_popcountll(x);
    do
      V8_ALL (u, 4) *to++ = o + ORDER.who[_tzcnt_u64(x) & 63], x &= x - 1;
    while (__builtin_expect(x != 0, 0));
  }
}

// WORD visitors: their bytes as turn() gives them, and half their bars + mid as 16-bit words.
struct Word {
  Y z[NW][2];
  int16_t bias[WORD];
};

// The tokens of a tile as the broadcast side of the scan, in the order of ORDER.at. w: bytes + HALF as spread() writes
// them; bar: the bar as a 16-bit word, twice; full: the same in 32 bits; number: token number << QB; n: their number,
// rounded up to a multiple of four.
struct Tile {
  alignas(32) int32_t w[TILE][NW], bar[TILE], number[TILE], up[TILE], full[TILE];
  int n;
};

// Collects the n visitors named in slot[] (read in groups of WORD). g.who = high half of the note, with base[unit] +
// position in the low half; for the visitors before `words`, g.row gets a Word with bias = low half of the note + mid.
// look: if set, the look rows of the first LAG visitors are prefetched.
SK_OUT void gather(const uint32_t* slot, size_t n, size_t words, const char* row, const char* note,
                   const uint32_t* base, const char* look, int mid, const Guests g) {
  Word* w = (Word*)g.row;
  int16_t spare[WORD];
  for (size_t a = 0; a < n; a += WORD, w++) {
    int16_t* bias = a < words ? w->bias : spare;
    for (int i = 0; i < WORD; i += 4) {
      uint64_t x[4];
      V8_ALL (u, 2) {
        const uint64_t s = two(slot + a + i + 2 * u);
        memcpy(x + 2 * u, note + 2 * (s & ~0u), 8);
        memcpy(x + 2 * u + 1, note + 2 * (s >> 32), 8);
      }
      uint32_t y[4];
      // The high half of a note holds a number << POSB | position.
      V8_ALL (u, 4) y[u] = base[x[u] >> 32 + POSB] + (x[u] >> 32 & (1 << POSB) - 1);
      V8_ALL (u, 4) g.who[a + i + u] = x[u], memcpy(g.who + a + i + u, y + u, 4), bias[i + u] = x[u] + mid;
    }
    if (!a && look)
      for (int i = 0; i < LAG; i++) {
        const char* w = look + 8ul * (uint32_t)g.who[i];
        V8_ALL (u, 3) __builtin_prefetch(w + 64 * u - u / 2);
      }
    if (a < words)
      for (int u = 0; u < 2; u++) {
        const uint32_t* s = slot + a + 16 * u;
        turn([&](int j) { return row + 8ul * s[j]; }, [&](int e, Y x) { w->z[e][u] = x; });
      }
  }
}

// Fills t with the n tokens of a tile. first: the number of its first token; less: the bar + mid - 1. A token meets
// only the visitors before it: last gets, for a tile that starts at place o of a Word, the bits that do not count in
// that Word and, from last + WORD on, in the next.
V8 void tile(Tile& t, const char* row, const uint64_t* note, int n, int first, int less, int o, uint32_t* last) {
  const uint8_t* at = ORDER.at[n];
  t.n = n + 3 & ~3;
  for (int c = 0; c < n; c += 8) {
    Y s[8];
    V8_ALL (r, 8) {
      const Y x = _mm256_add_epi8(ld(row + TD * at[c + r]), _mm256_set1_epi8(HALF));
      spread(x, t.w[c + r]);
      // Sums of the bytes + HALF of eight rows, brought into one vector in the order of the rows.
      s[r] = _mm256_sad_epu8(x, nil());
    }
    V8_ALL (r, 4) s[r] = any(s[2 * r], _mm256_slli_epi64(s[2 * r + 1], 32));
    V8_ALL (r, 2)
      s[r] = add(_mm256_unpacklo_epi64(s[2 * r], s[2 * r + 1]), _mm256_unpackhi_epi64(s[2 * r], s[2 * r + 1]));
    const Y sum = add(_mm256_permute2x128_si256(s[0], s[1], 0x20), _mm256_permute2x128_si256(s[0], s[1], 0x31)),
            who = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(at + c)));
    auto low = [&](int r) { return (int)note[at[c + r]]; };
    // bar = less minus the token's half bar: the note holds that less HALF x the sum of its bytes, which the sum of the
    // bytes + HALF gives back. Lanes from n on get a bar that no sum reaches.
    const Y bar = pick(upto(n - c),
                       sub(sub(all(less + HALF * HALF * TD), _mm256_slli_epi32(sum, 6)),
                           _mm256_setr_epi32(low(0), low(1), low(2), low(3), low(4), low(5), low(6), low(7))),
                       all(INT32_MAX)),
            word = _mm256_packs_epi32(bar, bar), p = add(who, all(o));
    st(t.full + c, bar);
    st(t.bar + c, _mm256_unpacklo_epi16(word, word));
    st(t.number + c, _mm256_slli_epi32(add(who, all(first)), QB));
    st(last + c, any(ld(last + c), _mm256_sllv_epi32(all(-1), p)));
    st(last + WORD + c, _mm256_sllv_epi32(all(-1), _mm256_subs_epu16(p, all(WORD))));
  }
}

// Builds, for every token of a tile, the masks of visitors that do not count. Item i sets item.bits in the mask of word
// item.word for each token whose bit is set in see[item.see]; item.keep selects the bits carried over from the previous
// item. up[j]: left shift that brings the bit of lane j to the sign. N vectors of eight tokens.
template <int N> V8 void strike(const Item* item, int n, CU see, const uint8_t* up, U gone) {
  Y y[N] = {}, by[N];
  V8_ALL (u, N) by[u] = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(up + 8 * u)));
  for (int i = 0; i < n; i++) {
    const Y s = bc(see + item[i].see), b = bc(&item[i].bits), keep = bc(&item[i].keep);
    uint32_t* to = gone + 16 * item[i].word;
    V8_ALL (u, N)
      st(to + 8 * u, y[u] = any(both(y[u], keep), both(b, _mm256_srai_epi32(_mm256_sllv_epi32(s, by[u]), 31))));
  }
}

// The same with the width chosen: four vectors for more than 16 tokens, else two; the shifts come from ORDER.up.
SK_OUT void strike(const Item* item, int n, CU see, int tokens, U gone) {
  const uint8_t* up = ORDER.up[tokens];
  if (tokens > 16) strike<4>(item, n, see, up, gone);
  else strike<2>(item, n, see, up, gone);
}

// Scans the visitors [at, stop), WORD at a time, against the n tokens of tile t. For each token with hits in a word
// (less the bits of v.gone) it appends the 32-bit hit mask at out and, MET entries further, t.number of the token |
// first visitor of the word << VB. Stops once out reaches full; returns the visitor reached, updates out and next. W:
// rows of the look (lookk.h) are copied ahead as well. SLOW: exact scalar sums; slot names the visitors, note + 2 x
// slot holds their half bars in full, mid as in gather().
template <bool W, bool SLOW = false>
__attribute__((noinline)) size_t scan(const Tile& t, const Guests& v, Ahead& next, size_t at, size_t stop,
                                      uint32_t*& out, const uint32_t* full, const uint32_t* slot = nullptr,
                                      int mid = 0) {
  alignas(32) uint32_t held[2][TILE];
  uint32_t *met = out, *now = held[0];
  const uint32_t* gone = (const uint32_t*)v.gone + at;
  Y was = nil();
  Ahead h = next;
  const int n = t.n;
  V8_ALL (u, 8) st(held[0] + 8 * u, nil());
  // Compresses the non-empty masks of the previous word into out: one round late, when the stored masks have reached
  // the cache. The byte shuffle undoes the lane order of the pack in word().
  auto put = [&]() __attribute__((always_inline)) {
    now = (uint32_t*)((uintptr_t)now ^ (uintptr_t)held[0] ^ (uintptr_t)held[1]);
    for (int c = 0; c < n; c += 8) {
      const Y s =
          but(_mm256_shuffle_epi8(ld(now + c), _mm256_setr_epi32(0x03010200, 0x07050604, 0x0b090a08, 0x0f0d0e0c,
                                                                 0x03010200, 0x07050604, 0x0b090a08, 0x0f0d0e0c)),
              ld(gone + c));
      const unsigned k = bits(same(s, nil())) ^ 255;
      const Y to = close(k);
      st(met, by(s, to));
      st(met + MET, by(any(ld(t.number + c), was), to));
      met += __builtin_popcount(k);
    }
  };
  // One word of visitors against all tokens, four tokens a step; kind = vectors of 16 visitors (1 or 2).
  auto word = [&](auto kind, const Word& w) __attribute__((always_inline)) {
    constexpr int U = kind;
    for (int c = 0; c < n; c += 4) {
      if (SLOW)
        V8_ALL (r, 4) {
          uint32_t s = 0;
          int8_t q[TD];
          // The token's signed bytes, restored from the pair layout of t.w (bytes + HALF).
          for (int e = 0; e < NW; e++)
            V8_ALL (u, 2) q[2 * (e % 4 + e / 8 * 4 + e / 4 % 2 * 8) + u] = (t.w[c + r][e] >> 8 * u & 255) - HALF;
          for (int i = 0; i < WORD; i++) {
            const int8_t* x = (const int8_t*)h.row + 8ul * slot[at + i];
            int b, all = 0;
            memcpy(&b, h.note + 2ul * slot[at + i], 4);
            for (int j = 0; j < TD; j++) all += x[j];
            // The bit order is the one that pack and movemask of the fast path leave.
            s |= uint32_t((int64_t)b + HALF * all + mid + dot(q, x) > t.full[c + r])
                 << (i & 7 | i >> 1 & 8 | i << 1 & 16);
          }
          now[c + r] = s;
        }
      else {
        const Word* y = &w;
        asm volatile("" : "+r"(y));  // keeps the compiler from copying the Word
        Y a[4][U];
        V8_ALL (u, U) {
          const Y b = ld(y->bias + 16 * u);
          V8_ALL (r, 4) a[r][u] = b;
        }
        dots<U, false>(a, y->z, [&](int r) { return t.w[c + r]; });
        V8_ALL (r, 4) {
          const Y bar = bc(t.bar + c + r), x = _mm256_cmpgt_epi16(a[r][0], bar);
          uint32_t s = _mm256_movemask_epi8(_mm256_packs_epi16(x, U > 1 ? _mm256_cmpgt_epi16(a[r][U - 1], bar) : x));
          asm("" : "+r"(s));
          now[c + r] = s;
        }
      }
      // Reading ahead, two visitors a step: prefetch their rows and notes; with W, prefetch the look row LAG entries on
      // and copy the current one to h.to, in two halves h.gap bytes apart.
      V8_ALL (k, 2) {
        const size_t i = *h.slot++;
        __builtin_prefetch(h.row + 8 * i);
        __builtin_prefetch(h.note + 2 * i);
        if (W) {
          const char *w = h.look + 8ul * (uint32_t)h.spot[LAG], *y = h.look + 8ul * (uint32_t)*h.spot++;
          V8_ALL (u, 3) __builtin_prefetch(w + 64 * u - u / 2);
          V8_ALL (u, 4) _mm256_store_si256((Y*)((char*)h.to + u / 2 * h.gap) + u % 2, ld(y + 32 * u));
          h.to++;
        }
      }
    }
  };
  while (at < stop && met < full) {
    const Word& w = ((const Word*)v.row)[at / WORD];
    if (stop - at > 16) word(std::integral_constant<int, 2>(), w);
    else word(std::integral_constant<int, 1>(), w);
    put();
    was = all(at << VB);
    gone = (const uint32_t*)v.gone + at;
    at += WORD;
    // The read-ahead pointers stop at the ends of their lists.
    h.slot = std::min(h.slot, h.last);
    if (h.spot > h.end) h.to -= h.spot - h.end, h.spot = h.end;
  }
  put();  // the masks of the last word
  out = met;
  next = h;
  return at;
}

// One round of spell() of seedk.h: turns hit masks into single hits. Input: n masks at met, their records at met + MET,
// as scan() leaves them. A hit is the record plus the bit's position << VB. The lowest bit goes to `one` if the mask
// has no other bit or second is false; else the two lowest go to two and two + MET. Masks with more bits move to the
// front of met; returns their number. FIRST: masks are first rotated right by the token number mod WORD.
template <bool FIRST> V8 int spell(uint32_t* met, int n, bool second, U one, int& k1, U two, int& k2) {
  int left = 0;
  Y x1 = ld(met + MET), s1 = ld(met);
  const Y some = all(-second);
  for (int i = 0; i < n; i += 8) {
    const Y in = upto(n - i), x = x1, q = _mm256_srli_epi32(x, QB), from = _mm256_slli_epi32(add(q, all(1)), VB);
    Y s = s1;
    x1 = ld(met + MET + i + 8);
    s1 = ld(met + i + 8);
    if (FIRST) {
      const Y r = both(q, all(WORD - 1));
      s = any(_mm256_srlv_epi32(s, r), _mm256_sllv_epi32(s, sub(all(WORD), r)));
    }
    // Removes the lowest set bit. As a float it has the exponent 127 + position; adding token number + 1 modulo WORD
    // undoes the rotation.
    auto take = [&] {
      const Y b = both(s, sub(nil(), s));
      s = _mm256_xor_si256(s, b);
      return add(x, both(add(_mm256_srli_epi32(_mm256_castps_si256(real(b)), 23 - VB), from), all(WORD - 1 << VB)));
    };
    const Y a = take(), on = but(both(in, some), same(s, nil())), b = take();
    const unsigned m2 = bits(on), m1 = bits(in) ^ m2, m3 = bits(but(on, same(s, nil())));
    const Y w2 = close(m2), w3 = close(m3);
    st(one + k1, by(a, close(m1)));
    st(two + k2, by(a, w2));
    st(two + MET + k2, by(b, w2));
    st(met + left, by(s, w3));
    st(met + MET + left, by(x, w3));
    k1 += __builtin_popcount(m1);
    k2 += __builtin_popcount(m2);
    left += __builtin_popcount(m3);
  }
  return left;
}

// The compress controls of v8::WAYS with entries 2, 3 and 4, 5 exchanged, so that the unpack by 128-bit halves in
// wait() leaves the records in order.
struct Pairs {
  uint64_t to[256];
};

constexpr Pairs pairs() {
  Pairs p{};
  for (int k = 0; k < 256; k++) {
    const uint64_t x = v8::WAYS.to[k];
    p.to[k] = x & 0xffff00000000ffffull | (x & 0xffff0000) << 16 | x >> 16 & 0xffff0000;
  }
  return p;
}

alignas(64) inline constexpr Pairs PAIRS = pairs();

// wait() of seedk.h for eight records: for the lanes in mask `on`, writes lo | hit << bits | hi << (32 + bits) as
// 64-bit records to x; for bits > 16 hi is also written, compressed, to a. Returns how many were written.
V8 int wait(unsigned on, Y hi, Y lo, Y hit, int bits, uint32_t* a, uint64_t* x) {
  const __m128i up = _mm_cvtsi32_si128(bits), down = _mm_cvtsi32_si128(32 - bits);
  const Y to = v8::way(PAIRS.to + on), p = by(any(lo, _mm256_sll_epi32(hit, up)), to),
          q = by(any(_mm256_srl_epi32(hit, down), _mm256_sll_epi32(hi, up)), to);
  if (bits > 16) st(a, by(hi, close(on)));
  st(x, _mm256_unpacklo_epi32(p, q));
  st(x + 4, _mm256_unpackhi_epi32(p, q));
  return __builtin_popcount(on);
}

// Prepares the look (lookk.h) for the nq tokens from o.from on. The four 32-byte quarters of a token's window (two
// halves, gap bytes apart in o.seen) are unpacked from nibbles into two multiplier vectors each, in o.win, a plane of
// FEW rows for each quarter. o.tab[i] = the token's own place | the constant added to its sums << 32.
template <class L> void lay(L& o, int nq) {
  const Y nib = _mm256_set1_epi8(15), keep = _mm256_set1_epi64x(~0ull >> 8),
          put = _mm256_set1_epi64x(0x80808080808080ull | (uint64_t)o.h->bias << 56),
          rest = _mm256_set1_epi64x(0x88888888888888ull | (uint64_t)(o.h->bias + 8) << 56);
  const char* seen = (const char*)(o.seen + o.from);
  const size_t gap = o.next->gap;
  for (int i = 0; i < nq; i += 8) {
    Y s[8];
    V8_ALL (r, 8) {
      s[r] = nil();
      V8_ALL (u, 4) {
        const Y x = ld(seen + 64 * (i + r) + u / 2 * gap + u % 2 * 32), l = both(x, nib),
                q = _mm256_sub_epi8(both(_mm256_srli_epi16(x, 4), nib), _mm256_set1_epi8(8));
        char* to = (char*)o.win + 64 * (FEW * u + i + r);
        st(to, _mm256_sub_epi8(_mm256_xor_si256(both(_mm256_slli_epi16(l, 4), keep), put), q));
        st(to + 32, q);
        s[r] = add16(s[r], add16(dot(x, _mm256_set1_epi8(-8)), dot(l, rest)));
      }
      s[r] = here(wide(s[r]));
    }
    // The constant is held within a 16-bit window round o.mid; the lane order suits the unpack below.
    const Y mine = by(add(most(least(sub(v8::fold(s, [](Y a, Y b) { return add(a, b); }), all(o.mid)), all(WIN)),
                               all(-WIN - 1)),
                          all(o.mid)),
                      _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7)),
            own = twixt<0xdd>(ld(o.who + o.from + i), ld(o.who + o.from + i + 4));
    st(o.tab + i, _mm256_unpacklo_epi32(own, mine));
    st(o.tab + i + 4, _mm256_unpackhi_epi32(own, mine));
  }
}

// The second look at the hits that spell() left: n2 tokens with two visitors each (twos, twos + MET), then n1 with one
// (lone; eight entries behind n1 are written). The products of the two windows plus the token's constant give v =
// round(o.a * sum + o.c). Hits with v >= o.least between different chains go to wait(): chain of the higher place,
// chain of the lower, and position << 20 | position << 8 | v held to 0..254. Returns the number of records.
template <class L> __attribute__((noinline)) size_t again(const L& o, const uint32_t* twos, size_t n2, uint32_t* lone,
                                                          size_t n1, int bits_, uint32_t* hi, uint64_t* x) {
  const Y nib = _mm256_set1_epi8(15);
  const char *const win = (char*)o.win, *const seen[2] = {(char*)o.seen, (char*)o.seen + o.next->gap},
                    *const word = (const char*)o.who + 4, *const tab = (const char*)o.tab;

  // What a group of eight leaves for put(): the entries of o.tab of its tokens, the places of their visitors.
  struct alignas(128) Held {
    uint64_t of[8];
    uint32_t far[2][8];
  } held[2];

  Held* to = held;
  alignas(32) Y t[2];
  size_t k = 0;
  alignas(32) const Y bar = all(o.least - 1), fa = _mm256_castps_si256(fl(o.a)), fc = _mm256_castps_si256(fl(o.c));
  // Pads the last group of eight with the first token against itself; hits within one chain are dropped.
  st(lone + n1, all(o.from << VB));
  // Scores and writes the previous group of eight, one round late as in scan().
  auto put = [&](int n) __attribute__((always_inline)) {
    to = (Held*)((uintptr_t)to ^ (uintptr_t)held ^ (uintptr_t)(held + 1));
    const Y p = halves(to->of, to->of + 4), q = halves(to->of + 2, to->of + 6), f = twixt<0x88>(p, q),
            plus = twixt<0xdd>(p, q);
    V8_ALL (w, n) {
      const Y b = ld(to->far[w]),
              v = whole(_mm256_fmadd_ps(real(add(t[w], plus)), _mm256_castsi256_ps(fa), _mm256_castsi256_ps(fc))),
              up = _mm256_max_epu32(f, b), down = _mm256_min_epu32(f, b), ch = _mm256_srli_epi32(up, POSB),
              cl = _mm256_srli_epi32(down, POSB);
      const Y z = any(any(_mm256_slli_epi32(up, 20), _mm256_srli_epi32(_mm256_slli_epi32(down, 20), 12)),
                      least(most(v, nil()), all(254)));
      k += wait(bits(but(over(v, bar), same(ch, cl))), ch, cl, z, bits_, hi + k, x + k);
    }
  };
  // Groups of eight records; kind = visitors a token (1 or 2), which share the token's vectors.
  auto rounds = [&](auto kind, const uint32_t* in, size_t n) __attribute__((always_inline)) {
    constexpr int N = kind;
    V8_ALL (w, N) t[w] = all(-(1 << 30));  // so that nothing passes in the first put()
    memset(held, 0, sizeof held);
    for (const uint32_t* end = in + n; in < end; in += 8) {
      Y e[2][N], d[2][N], s[2][N];
      V8_ALL (r, 8) {
        const char *p[N][2], *q;
        Y a[2][N];
        V8_ALL (w, N) {
          const uint32_t c = in[MET * w + r];
          const size_t i = c & ~(~0u << QB);
          memcpy(to->far[w] + r, word + i, 4);
          V8_ALL (u, 2) p[w][u] = fixed(seen[u] + 8 * i);
          if (!w) memcpy(to->of + r, tab + (c >> QB - VB), 8), q = fixed(win + 8 * size_t(c >> QB - VB));
        }
        V8_ALL (u, 4) {
          const int j = u / 2 + u % 2 * 2;
          Y q0 = ld(q + 64 * FEW * j), q1 = ld(q + 64 * FEW * j + 32);
          if (N > 1) q0 = here(q0), q1 = here(q1);
          V8_ALL (w, N) {
            const Y y = here(ld(p[w][j / 2] + j % 2 * 32)), z = add16(dot(both(y, nib), q0), dot(y, q1));
            a[u / 2][w] = here(u % 2 ? wide(add16(a[u / 2][w], z)) : z);
          }
        }
        // Horizontal sums, step by step: the sums of the eight records end in the eight lanes of t[w].
        V8_ALL (w, N) {
          s[r % 2][w] = here(wide(_mm256_packs_epi32(a[0][w], a[1][w])));
          if (r % 2) d[r / 2 % 2][w] = here(wide(_mm256_packs_epi32(s[0][w], s[1][w])));
          if (r % 4 == 3) e[r / 4][w] = here(add(twixt<0x88>(d[0][w], d[1][w]), twixt<0xdd>(d[0][w], d[1][w])));
        }
      }
      put(N);
      V8_ALL (w, N)
        t[w] =
            add(_mm256_permute2x128_si256(e[0][w], e[1][w], 0x20), _mm256_permute2x128_si256(e[0][w], e[1][w], 0x31));
    }
    put(N);
  };
  rounds(std::integral_constant<int, 2>(), twos, n2);
  rounds(std::integral_constant<int, 1>(), lone, n1);
  return k;
}

// Of k hits, copies low and hit of those whose row number is 0 to fb and fh and returns their count. Every row number,
// capped at MOST - 1, becomes an offset (x 32).
SK_OUT int firsts(CU low, CU hit, U row, int k, U fb, U fh) {
  int n = 0;
  for (int i = 0; i < k; i += 8) {
    const Y r = ld(row + i);
    const unsigned f = bits(both(upto(k - i), same(r, nil())));
    const Y to = close(f);
    st(fb + n, by(ld(low + i), to));
    st(fh + n, by(ld(hit + i), to));
    n += __builtin_popcount(f);
    st(row + i, _mm256_slli_epi32(_mm256_min_epu32(r, all(MOST - 1)), 5));
  }
  return n;
}

// The n partners fb of chain a, with their first hits fh; at[b] = number of hits of the pair. A pair with one hit is
// written to o at once if its score byte + c.w0 reaches c.least (score | 1 << 16; first = last). Pairs with more hits
// go to more, their counts to many; returns how many these are.
SK_OUT int singles(uint32_t a, U fb, CU fh, int n, CU at, const Costs& c, U more, U many, Found& o) {
  const Y byte = all(255), one = all(1), under = all(c.least - c.w0 - 1), plus = all(c.w0 + (1 << 16));
  const Found f = o;
  size_t k = o.n;
  int nm = 0;
  st(fb + n, nil());  // valid indices for the gather past n
  for (int i = 0; i < n; i += 8) {
    const Y in = upto(n - i), b = ld(fb + i), v = fetch(at, fb + i), x = ld(fh + i);
    const unsigned m = bits(both(in, over(v, one))), s = bits(both(both(in, same(v, one)), over(both(x, byte), under)));
    const Y to = close(s), h = by(x, to),
            // p: place in a << 16 | place in b, from bits 20..31 and 8..19 of the hit.
            p = mix(all(4095), _mm256_srli_epi32(h, 8), _mm256_slli_epi32(_mm256_srli_epi32(h, 20), 16)), w = close(m);
    st(f.a + k, all(a));
    st(f.b + k, by(b, to));
    st(f.s + k, add(both(h, byte), plus));
    st(f.first + k, p);
    st(f.last + k, p);
    k += __builtin_popcount(s);
    st(more + nm, by(b, w));
    st(many + nm, by(v, w));
    nm += __builtin_popcount(m);
  }
  o.n = k;
  return nm;
}

// Chains the hits of the pairs of a block, sixteen at a time in 16-bit lanes. h: m rows by LANES lanes of hits (place
// in a << 20 | place in b << 8 | score byte; NONE = empty), who: a << 32 | b for each lane. net: a sorting network of
// nn comparators on rows. w: scratch, seven vectors a row. The best chain of hits of a pair goes to its lane in o, the
// five arrays of Found with LANES words each.
inline void chains(uint32_t* h, int m, const uint8_t* net, int nn, const uint64_t* who, const Costs& c, Y* w,
                   uint32_t* o) {
  const Y low = all(4095), byte = all(255), one = all16(1), none = all(NONE);
  const __m128i shift = _mm_cvtsi32_si128(c.shift);
  alignas(32) const Y w0 = all16(c.w0), go = all16(c.go), ge = all16(c.ge), skip = all16(c.skip), far = all16(c.wide),
                      cap = all16(c.cap), past = all16(c.over);
  auto words = [](Y a, Y b) { return _mm256_packus_epi32(a, b); };
  for (int half = 0; half < 2; half++, h += 16, who += 16, o += 16) {
    if (*h == NONE) continue;  // no pair in this half
    // Sorts the hits of every lane in rising order; empty entries come last.
    for (int k = 0; k < nn; k++) {
      uint32_t *x = h + LANES * net[2 * k], *y = h + LANES * net[2 * k + 1];
      V8_ALL (u, 2) {
        const Y p = ld(x + 8 * u), q = ld(y + 8 * u);
        st(x + 8 * u, _mm256_min_epu32(p, q));
        st(y + 8 * u, _mm256_max_epu32(p, q));
      }
    }
    Y end[2], len[2];
    alignas(32) uint32_t of[2][16];
    // of[0], of[1]: the chains b and a of the lanes, 0 for an empty lane.
    V8_ALL (u, 2) {
      const Y a = halves(who + 8 * u, who + 8 * u + 4), b = halves(who + 8 * u + 2, who + 8 * u + 6),
              no = same(ld(h + 8 * u), none);
      st(of[0] + 8 * u, but(twixt<0x88>(a, b), no));
      st(of[1] + 8 * u, but(twixt<0xdd>(a, b), no));
    }
    // c.hole of both chains: the low 12 bits give an end, the upper 16 a length.
    V8_ALL (s, 2) {
      const Y x = fetch(c.hole, of[s]), y = fetch(c.hole, of[s] + 8);
      end[s] = words(both(x, low), both(y, low));
      len[s] = words(_mm256_srli_epi32(x, 16), _mm256_srli_epi32(y, 16));
    }
    Y best = all(-1), fa = nil(), fb = nil(), la = nil(), lb = nil(), count = nil();
    for (int y = 0; y < m; y++) {
      const Y h0 = ld(h + LANES * y), h1 = ld(h + LANES * y + 8),
              no = _mm256_packs_epi32(same(h0, none), same(h1, none));
      if (_mm256_testc_si256(no, none)) break;
      const Y pa = words(_mm256_srli_epi32(h0, 20), _mm256_srli_epi32(h1, 20)),
              pb = words(both(_mm256_srli_epi32(h0, 8), low), both(_mm256_srli_epi32(h1, 8), low));
      // v: the value of the hit; dg: four times its diagonal; d2: dg corrected by the hole lengths of the chains in
      // which the hit lies at or behind the end of the hole.
      const Y v = add16(words(both(h0, byte), both(h1, byte)), w0), dg = _mm256_slli_epi16(_mm256_sub_epi16(pa, pb), 2);
      const Y d2 = add16(_mm256_sub_epi16(dg, but(len[1], _mm256_cmpgt_epi16(end[1], pa))),
                         but(len[0], _mm256_cmpgt_epi16(end[0], pb)));
      Y val = v, sa = pa, sb = pb, top = add16(v, one);
      // Joins the hit to the best of the c.look hits before it that lie earlier in both chains. The gain grows with the
      // distance up to c.wide; the cost has a term for the shift of diagonal (the lesser of dg, and d2 plus c.over; at
      // most c.cap), one for distance beyond c.wide, and c.go for any shift.
      for (int l = std::max(0, y - c.look); l < y; l++) {
        const Y* p = w + 7 * l;  // place in a, in b, dg, value, start in a, in b, d2
        const Y mn = _mm256_min_epi16(_mm256_sub_epi16(pa, p[0]), _mm256_sub_epi16(pb, p[1]));
        const Y dd = _mm256_min_epu16(_mm256_abs_epi16(_mm256_sub_epi16(dg, p[2])),
                                      _mm256_adds_epu16(_mm256_abs_epi16(_mm256_sub_epi16(d2, p[6])), past));
        const Y gain = _mm256_srl_epi16(_mm256_mullo_epi16(v, _mm256_min_epu16(mn, far)), shift);
        const Y cost = add16(add16(_mm256_min_epu16(cap, _mm256_mulhi_epu16(dd, ge)),
                                   _mm256_mulhi_epu16(_mm256_subs_epu16(mn, far), skip)),
                             but(go, _mm256_cmpeq_epi16(dd, nil())));
        const Y x = both(_mm256_cmpgt_epi16(mn, nil()), _mm256_adds_epi16(p[3], _mm256_sub_epi16(gain, cost))),
                k = _mm256_cmpgt_epi16(top, x);
        val = _mm256_max_epi16(val, x);
        top = _mm256_max_epi16(top, x);
        sa = pick(k, sa, p[4]);
        sb = pick(k, sb, p[5]);
      }
      Y* p = w + 7 * y;
      p[0] = pa;
      p[1] = pb;
      p[2] = dg;
      p[3] = val;
      p[4] = sa;
      p[5] = sb;
      p[6] = d2;
      const Y k = but(_mm256_cmpgt_epi16(val, best), no);
      best = pick(k, val, best);
      fa = pick(k, sa, fa);
      fb = pick(k, sb, fb);
      la = pick(k, pa, la);
      lb = pick(k, pb, lb);
      count = add16(count, but(one, no));
    }
    // The unpack undoes the lane order of the pack in words().
    V8_ALL (u, 2) {
      auto part = [&](Y x, Y y) { return u ? _mm256_unpackhi_epi16(x, y) : _mm256_unpacklo_epi16(x, y); };
      const Y x[5] = {ld(of[1] + 8 * u), ld(of[0] + 8 * u), part(best, count), part(fb, fa), part(lb, la)};
      V8_ALL (k, 5) st(o + LANES * k + 8 * u, x[k]);
    }
  }
}
}  // namespace s2

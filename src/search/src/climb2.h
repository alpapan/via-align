// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// climb2.h: part of climb.h; the same moves of block ends on 256-bit vectors, with the same results. One exception is
// known: where two C-alphas ten or more residues apart lie within 0.25 A of each other in both chains, which no real
// chain does, a gap may be placed a few residues from where climb.h places it.
// A couple is two aligned pairs whose distances in both chains are compared. A tile is a vector of eight couples, with
// chain A in the low and chain B in the high 16-bit word of each lane. A step is one of the four tolerances of lDDT
// that a couple meets. A cell is a residue pair beside a block end that a move may add to the line.
// Squared distances are held doubled, so that the top byte of a float names the step. A pair or cell is left out of a
// tile where it lies beyond the radius from a ball round the eight pairs, in both chains.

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
using v8::bits;
using v8::upto;
using v8::real;

// SC, SL, SG: row lengths of Work::c, lp and ball. FILL: number of tiles whose summed steps fit in a byte.
enum { SC = CELLS + ST, SL = LV + 8, SG = 64, TWICE = 2 * UP, FILL = 63 };

// Scratch of run() and moves(): pairs and cells as fixed-point columns, the list of possible moves, the state of the
// blocks. lp holds rows as p for the pairs that moves() watches (those whose fit a move may change). ball holds centres
// and bounds of the balls round each group of eight pairs.
struct alignas(64) Work {
  // p: a column per pair, two 16-bit halves per entry: rows 0, 1 = x, y in chain A, B; rows 2, 3 = z, norm; row 4 =
  // places. c: the cells and, from column CELLS on, the pairs, as the other factor of the products: scaled coordinates,
  // places + SEP - 1 and norms, in the rows that Side reads.
  int32_t p[5][ST], c[7][SC], lp[5][SL], ball[12][SG];
  Y row[ST], z[8 * CELLS];  // z: per move, its change to the watched pairs (NV vectors)
  // a, n: 5 steps - 8 couples, and couples, of the watched pairs. cell (first the pair that goes, later the index into
  // z), info (bit fields, see moves()) and gone (mask of watched pairs that no longer count after the move): the
  // possible moves. xc, xi, xg: cell, info and gone of the moves that grow; eat: the entry of z of the removal that
  // goes with each.
  int32_t a[SL], n[SL], ga[ST], gn[ST], col[ST], du[ST + 8], dear[CELLS], cell[2 * CELLS], gone[2 * CELLS],
      info[2 * CELLS], eat[CELLS], xc[CELLS], xg[CELLS], xi[CELLS], on[2 * CELLS], from[NK + 8], len[NK + 8],
      gap[NK + 8];
  uint32_t list[2][ST];
  int32_t win[2 * NK];
  float r[ST];
  int fit;
  uint64_t fresh[CAP / 64 + 4];
  Blk out[cpl::CAP / 4 + 16];
  // has: bytes by block or joint, kept by moves(). 0: closed ends of the joint (bit 0 right end of the block before it,
  // bit 1 left end of the next); 1: follows the length of the block; 2: follows the pairs that the gap can still take;
  // 3, 4: pairs added at the left, the right end of the block.
  alignas(64) uint8_t most[64], has[5][NK];
};

// Eight ones, eight zeros, eight ones as lane masks: a load of eight entries at an offset masks the first or the last
// lanes.
alignas(32) static constexpr int32_t EDGE[24] = {-1, -1, -1, -1, -1, -1, -1, -1, 0,  0,  0,  0,
                                                 0,  0,  0,  0,  -1, -1, -1, -1, -1, -1, -1, -1};
// CB, CI: always inlined, for free functions and for members.
#define CB static inline __attribute__((always_inline))
#define CI inline __attribute__((always_inline))

CB Y dot(Y a, Y b) { return _mm256_madd_epi16(a, b); }  // per lane: sum of the products of the 16-bit halves

CB Y look(Y t, Y i) { return _mm256_shuffle_epi8(t, i); }  // byte lookup within each 128-bit half

CB Y add16(Y a, Y b) { return _mm256_add_epi16(a, b); }

CB Y sub16(Y a, Y b) { return _mm256_sub_epi16(a, b); }

CB Y high(Y lo, Y hi) { return _mm256_blend_epi16(lo, hi, 0xaa); }  // even 16-bit words of lo, odd ones of hi

// four lanes, repeated in both halves
CB Y four(int a, int b, int c, int d) { return _mm256_setr_epi32(a, b, c, d, a, b, c, d); }

// swaps the 16-bit halves of every lane
CB Y turned(Y x) { return look(x, four(0x01000302, 0x05040706, 0x09080b0a, 0x0d0c0f0e)); }

// Running sums over the four lanes of each 128-bit half.
CB Y sofar(Y v) {
  v = add(v, _mm256_slli_si256(v, 4));
  return add(v, _mm256_slli_si256(v, 8));
}

// all ones in the lanes where this bit is set
CB Y flag(Y x, int bit) { return _mm256_srai_epi32(_mm256_slli_epi32(x, 31 - bit), 31); }

// Sum of the eight lanes.
CB int total(Y x) {
  const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)),
                b = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4e));
  return _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32(b, 0xb1)));
}

// Steps of eight couples from root = sqrt(u v), sum = u + v (u, v: doubled squared distances): sum - SS_TWO * root = 2
// (difference of distances)^2; its top float byte drops by one per halving. Per word: steps (0-4) << 8 | 1, or 0 where
// `in` is 0 (not near in that chain). NET: high byte -5 per missed step (index bytes from 128 on give 0).
template <bool NET = false> CB Y steps(__m256 root, __m256 sum, Y in) {
  const Y t = _mm256_subs_epu8(all16((NET ? 193 : 74) << 8 | 1),
                               look(_mm256_castps_si256(_mm256_fnmadd_ps(root, _mm256_set1_ps(SS_TWO), sum)),
                                    four(0x03800380, 0x07800780, 0x0b800b80, 0x0f800f80)));
  return _mm256_sign_epi16(
      NET ? look(four(0xecec01ec, 0xecececec, 0xfbf6f1, 0), t) : _mm256_min_epu8(t, all16(4 << 8 | 1)), in);
}

// steps() from the doubled squared distances a (chain A) and b (chain B) as integers. A couple is near in a chain where
// the upper 16 bits of that number are under 2 cpl::RAD^2.
template <bool NET = false> CB Y tile(Y a, Y b) {
  const __m256 u = real(a), v = real(b);
#ifdef S128_SSE2
  // The same in steps that plain x86-64 has; k: the missed steps in the high byte.
  auto four = [](Q r, Q a, Q b) __attribute__((always_inline)) {
    using namespace s2;
    const Q k = _mm_min_epu8(under8(upper(r), w16(70 << 8 | 255)), w16(4 << 8)),
            top = either(_mm_srli_epi32(a, 16), s2::both(b, d32(-65536))),
            far = _mm_subs_epu16(top, w16(2 * cpl::RAD * cpl::RAD - 1));
    return s2::both(NET ? either(_mm_mullo_epi16(k, w16(-5)), w16(1)) : s2::sub16(w16(4 << 8 | 1), k),
                    _mm_cmpeq_epi16(far, zero()));
  };
  const Y r = s2::apart(u, v);
  return s128_mki(four(r.lo, a.lo, b.lo), four(r.hi, a.hi, b.hi));
#endif
  return steps<NET>(_mm256_sqrt_ps(_mm256_mul_ps(u, v)), _mm256_add_ps(u, v),
                    _mm256_subs_epu16(all16(2 * cpl::RAD * cpl::RAD), high(_mm256_srli_epi32(a, 16), b)));
}

// From sums of NET tiles, per word: 12 couples - 5 missed steps = 5 steps - 8 couples, which is 0 or more where the
// lDDT is at least 0.4.
CB Y net(Y z) { return _mm256_maddubs_epi16(all16(1 << 8 | 12), z); }

// The couple counts (low bytes) of sums of tiles, sign-extended, each in the word of the other chain.
CB Y couples(Y z) { return _mm256_srai_epi16(look(z, four(0x200, 0x4000600, 0x8000a00, 0xc000e00)), 8); }

// A plain tile per word as the negative of steps << 7 | couples, a form that can be summed in 16 bits.
CB Y minus(Y t) { return _mm256_maddubs_epi16(t, all16(0x80ff)); }

// One column of Work::c (a cell or a pair) in all lanes: norms, x y and z factors for chains A (0) and B (1), places
// (ab).
struct Side {
  Y n0, n1, x0, x1, z0, z1, ab;

  CI Side() {}

  CI Side(const int32_t* c)
      : n0(bc(c + NN * SC)),
        n1(bc(c + (NN + 1) * SC)),
        x0(bc(c)),
        x1(bc(c + SC)),
        z0(bc(c + 2 * SC)),
        z1(bc(c + 3 * SC)),
        ab(bc(c + AB * SC)) {}

  // Tile against a single pair, given as the byte address of its entry in row 0 of Work::p.
  CI Y one(const char* p) const {
    return tile(add(add(n0, dot(x0, bc(p))), dot(z0, bc(p + 8 * ST))),
                add(add(n1, dot(x1, bc(p + 4 * ST))), dot(z1, bc(p + 12 * ST))));
  }

  // fa, fb: doubled squared distances in chain A, B to the eight pairs at p, in rows laid out as Work::p with s entries
  // each.
  CI Y fa(const int32_t* p, size_t s) const { return add(add(n0, dot(x0, ld(p))), dot(z0, ld(p + 2 * s))); }

  CI Y fb(const int32_t* p, size_t s) const { return add(add(n1, dot(x1, ld(p + s))), dot(z1, ld(p + 3 * s))); }

  // Lane mask: at least SEP places apart in both chains. ab holds places + SEP - 1, so one unsigned compare tests both
  // signs.
  CI Y apart(const int32_t* p, size_t s) const {
    const Y d = sub16(ab, ld(p + AB * s));
    return same(_mm256_max_epu16(d, all16(2 * SEP - 1)), d);
  }

  // NET tile against the eight pairs at p, zero where the two lie too close along a chain.
  CI Y many(const int32_t* p, size_t s) const { return both(tile<true>(fa(p, s), fb(p, s)), apart(p, s)); }
};

// Sums each of eight rows of tiles, in the form of minus(), and gathers the eight sums in one vector (v8::fold).
CB Y sums(const Y* r) {
  Y a[8];
  V8_ALL (i, 8) a[i] = minus(r[i]);
  return v8::fold(a, [](Y x, Y y) { return add16(x, y); });
}

// The fit of eight pairs from the negated sums of sums(). Per chain word: n = couples (at least 1), a = 5 steps - 8 n.
// Per lane: g = a_A n_B + a_B n_A, whose sign compares the mean lDDT of the two chains with 0.4; no = mask, does not
// fit; pass = mask, g is at least -low times the product of the two counts and both chains have couples.
struct Own {
  Y a, n, g, no, pass;

  CI Own(Y s, int low) {
    s = sub16(nil(), s);
    const Y y = both(s, all16(127)), c = _mm256_srli_epi16(s, 7), two = dot(y, _mm256_srli_epi32(y, 16));
    n = _mm256_max_epu16(y, all16(1));
    a = sub16(_mm256_mullo_epi16(c, all16(5)), _mm256_slli_epi16(n, 3));
    g = dot(a, turned(n));
    no = _mm256_srai_epi32(g, 31);
    pass = but(over(add(g, dot(two, all(low))), all(-1)), same(two, nil()));
  }
};

// Makes the best move of a block end, one after the other, until none gains more than P.bar or P.rounds are made;
// returns the number made. NV: vectors of eight watched pairs (nl pairs); nb: blocks; entries 1 to nt - 1 of k.info
// remove pairs from an end, entries nt to nx - 1 (k.xi) add cells; out: the blocks, changed in place. The gain of a
// move is the part stored in its info plus 64 for every watched pair that comes to fit, less 64 for every one that
// ceases to.
template <int NV> static inline int moves(Work& k, const Par& P, int nb, int nl, int nt, int nx, Blk* out) {
  Y a[NV], n[NV];
  uint32_t alive = _bzhi_u32(~0u, nl);  // bit i: watched pair i still counts
  V8_ALL (v, NV) a[v] = ld(k.a + 8 * v), n[v] = turned(ld(k.n + 8 * v)), k.z[v] = nil();
  // Bit mask of the watched pairs that would not fit after the change z. The second term makes a sum of zero count as
  // not fitting where a chain has no couples left.
  auto lost = [&](const Y* z) __attribute__((always_inline)) {
    uint32_t m = 0;
    V8_ALL (v, NV) {
      const Y y = add16(n[v], couples(z[v]));
      m |= bits(add(dot(add16(a[v], net(z[v])), y), dot(_mm256_cmpeq_epi16(y, nil()), all16(1)))) << 8 * v;
    }
    return m;
  };
  // Entries of one end follow each other with 1, 2, ... pairs: on = mask of the entries with two or more pairs (bits 4,
  // 5 of info), whose sums continue those of the entry before. So an entry covers the last, or the first, j pairs of a
  // block.
  for (int i = 1; i < nt; i += 8) st(k.on + i, over(both(ld(k.info + i), all(0x30)), nil()));
  for (int i = nt; i < nx; i += 8) st(k.on + i, over(both(ld(k.xi + i - nt), all(0x30)), nil()));
  {
    Y s[NV];
    V8_ALL (v, NV) s[v] = nil();
    // Removals: the running sum loses the couples of the pair that goes with each watched pair.
    for (int i = 1; i < nt; i++) {
      const Side c(k.c[0] + CELLS + k.cell[i]);
      const Y on = bc(k.on + i);
      V8_ALL (v, NV) k.z[NV * i + v] = s[v] = _mm256_sub_epi8(both(s[v], on), c.many(k.lp[0] + 8 * v, SL));
    }
    // Growth: the running sum gains the couples of the new cell; the removal that goes with the move (eat) is added on
    // top.
    for (int i = nt; i < nx; i++) {
      const Side c(k.c[0] + k.xc[i - nt]);
      const Y on = bc(k.on + i), *z = k.z + NV * k.eat[i - nt];
      V8_ALL (v, NV)
        s[v] = _mm256_add_epi8(both(s[v], on), c.many(k.lp[0] + 8 * v, SL)),
        k.z[NV * i + v] = _mm256_add_epi8(s[v], z[v]);
    }
  }
  int left = 0, made = 0, won = 0;
  // Appends the lanes named by the bits of `on`, closed up, to the list of possible moves (k.cell, k.info, k.gone).
  auto list = [&](unsigned on, Y x, Y info, Y gone) __attribute__((always_inline)) {
    const Y to = v8::close(on);
    st(k.cell + left, v8::by(x, to));
    st(k.info + left, v8::by(info, to));
    st(k.gone + left, v8::by(gone, to));
    left += __builtin_popcount(on);
  };
  // The first list: the removals whose info is above -OFF << 15, and all moves that grow; k.cell now holds the index
  // into k.z.
  for (int i = 1; i < nt; i += 8) {
    const Y x = ld(k.info + i);
    list(_bzhi_u32(bits(over(x, all(-OFF << 15))), std::min(nt - i, 8)), add(iota(), all(i)), x, ld(k.gone + i));
  }
  for (int i = nt; i < nx; i += 8)
    list(_bzhi_u32(255, std::min(nx - i, 8)), add(iota(), all(i)), ld(k.xi + i - nt), ld(k.xg + i - nt));
  for (;;) {
    // 64 times the number of watched pairs that would fit after each move.
    for (int t = 0; t < left; t++) k.on[t] = 64 * __builtin_popcount(alive & ~(k.gone[t] | lost(k.z + NV * k.cell[t])));
    const int had = left;
    // now: the same with no move (the first NV vectors of k.z are zero).
    const Y now = all(64 * __builtin_popcount(alive & ~lost(k.z))), least = all((4 - won << 6) - 1);
    Y top = all(P.bar << 16);
    left = 0;
    // Moves whose gain is under P.drop leave the list for good; the best of those that may be made is kept in top.
    for (int t = 0; t < had; t += 8) {
      const Y x = ld(k.cell + t), info = ld(k.info + t), gone = ld(k.gone + t), live = sub(ld(k.on + t), now),
              gain = add(_mm256_srai_epi32(info, 16), live), in = over(gain, all(P.drop - 1));
      const unsigned on = _bzhi_u32(bits(in), std::min(had - t, 8));
      // A move that grows may lose no fitting pair by itself; any other may not bring the pairs won so far (won) under
      // zero.
      const Y may = both(both(in, upto(had - t)), over(add(live, both(_mm256_srli_epi32(info, 7), all(7 << 6))),
                                                       pick(flag(info, 7), all((4 << 6) - 1), least)));
      // top: gain << 16 | position of the move in the closed-up list, so that one signed maximum finds both.
      top = v8::most(top, pick(may, any(_mm256_slli_epi32(gain, 16), add(v8::open(on), all(left))), top));
      list(on, x, info, gone);
    }
    top = v8::most(top, _mm256_permute2x128_si256(top, top, 1));
    top = v8::most(top, _mm256_shuffle_epi32(top, 0x4e));
    const int best = _mm_cvtsi128_si32(_mm256_castsi256_si128(v8::most(top, _mm256_shuffle_epi32(top, 0xb1))));
    if (best >> 16 <= P.bar) break;
    // info: bits 0-2 e, pairs taken from the opposite end; 3-5 j, pairs moved; 6 l, 1 = left end of the next block, 0 =
    // right end of block g; 7 grow; 8-12 g, the joint behind block g (the last joins the first); 13-15 a count of pairs
    // won, plus 4; from 16 on the stored part of the gain.
    const int t = best & 0xffff, i = k.cell[t], v = k.info[t], g = v >> 8 & 31, h = g + 1 == nb ? 0 : g + 1,
              f = g ? g - 1 : nb - 1, j = v >> 3 & 7, e = v & 7, l = v >> 6 & 1, grow = v >> 7 & 1;
    // Fitting pairs won: the change among the watched pairs plus the count in bits 13-15.
    won += ((best >> 16) - (v >> 16) >> 6) + (v >> 13 & 7) - 4;
    V8_ALL (u, NV) {
      const Y z = k.z[NV * i + u];
      a[u] = add16(a[u], net(z));
      n[u] = add16(n[u], couples(z));
    }
    alive &= ~k.gone[t];
    // r: change of the length of block g at its right end; s: shift of the start of block h; got: pairs that the gap
    // gives.
    const int by = grow ? j : -j, r = l ? -e : by, s = l ? -by : e, got = grow ? j : 0;
    Blk &R = out[g], &L = out[h];
    R.n += r;
    L.a += s;
    L.b += s;
    L.n -= s;
    k.has[1][g] += r;
    k.has[1][h] -= s;
    k.has[2][g] -= got;
    k.has[4][g] += l ? 0 : got;
    k.has[3][h] += l ? got : 0;
    // An end that has moved is closed to further moves; both ends of a joint are closed where a move took pairs from
    // the opposite end or a block beside it has become empty.
    k.has[0][f] |= R.n ? 0 : 3;
    k.has[0][h] |= L.n ? 0 : 3;
    k.has[0][g] |= e | !R.n | !L.n ? 3 : 1 << l;
    if (++made == P.rounds) break;
    const int kept = left;
    left = 0;
    // Drops the moves that no longer apply. Three bytes per lane are looked up in k.has (two tables of 16, chosen by
    // bit 4 of the index): the ends that must be open; the length of the block that loses pairs, which may not be left
    // with one to three (none is allowed); the room of the gap for j more pairs (not tested where the move takes pairs
    // from the opposite end).
    for (int t = 0; t < kept; t += 8) {
      const Y info = ld(k.info + t), g = both(_mm256_srli_epi32(info, 8), all(31)),
              j = both(_mm256_srli_epi32(info, 3), all(7)), e = both(info, all(7)), l = flag(info, 6),
              grow = flag(info, 7), eats = over(e, nil()), b = sub(g, _mm256_xor_si256(l, grow)),
              at = any(any(g, _mm256_slli_epi32(g, 16)), _mm256_slli_epi32(both(b, over(all(nb), b)), 8)),
              up = _mm256_slli_epi16(at, 3);
      auto has = [&](int x) __attribute__((always_inline)) {
        return pick(up, look(v8::twice(k.has[x] + 16), at), look(v8::twice(k.has[x]), at));
      };
      const Y bad = any(
          any(both(has(0), pick(eats, all(3), sub(all(1), l))),
              both(_mm256_sub_epi8(has(2), _mm256_slli_epi32(both(j, grow), 16)), but(all(128 << 16), eats))),
          _mm256_subs_epu8(all(3 << 8), _mm256_sub_epi8(has(1), _mm256_slli_epi32(add(pick(grow, e, j), all(1)), 8))));
      list(_bzhi_u32(bits(same(bad, nil())), std::min(kept - t, 8)), ld(k.cell + t), info, ld(k.gone + t));
    }
  }
  return made;
}

// The climb on 256-bit vectors: moves the ends of the blocks of one line. A, B: the residues of the two chains in fixed
// point (8 bytes each); LA, LB: their lengths; blk, count: the line. Returns the number of blocks written to out
// (k.fresh then marks the new pairs), or 0 if the line stays as it came: no move, or no room in Work. out needs room
// for count + 2 blocks; A and B are read a few residues beyond both of their ends.
static inline int run(Work& k, const Par& P, const Res* A, int LA, const Res* B, int LB, const Blk* blk, int count,
                      Blk* out) {
  int nb = 0, m = 0;
  // Only blocks of MINB pairs or more take part.
  for (int i = 0; i < count; i++) memcpy(out + nb, blk + i, 8), nb += blk[i].n >= MINB;
  if (nb > NK) return NO_ROOM("climb.h");
  if (!nb) return 0;
  st(k.most, nil());
  st(k.most + 32, nil());
  out[nb] = out[nb + 1] = out[0];  // the first block follows the last
  Y mid[2], wide2 = nil();
  const Y lane = _mm256_setr_epi16(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), low = all(0xffff);
  // mid[h]: a centre of the line in chain h, from the starts of the first and the middle block and the end of the last.
  // All coordinates are taken relative to it.
  for (int h = 0; h < 2; h++) {
    const Res* X = h ? B : A;
    auto at = [&](int g, int t) { return _mm_loadl_epi64((const Q*)(X + (h ? out[g].b : out[g].a) + t)); };
    const Q c = at(nb >> 1, 0);
    mid[h] = _mm256_broadcastq_epi64(_mm_add_epi16(
        c, _mm_srai_epi16(_mm_adds_epi16(_mm_sub_epi16(at(0, 0), c), _mm_sub_epi16(at(nb - 1, out[nb - 1].n - 1), c)),
                          2)));
  }
  // The even (x, y) or the odd (z) 32-bit words of u and v.
  auto part = [](Y u, Y v, auto odd) __attribute__((always_inline)) {
    return _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(u), _mm256_castsi256_ps(v), odd() ? 0xdd : 0x88));
  };
  // Block by block: the pairs go to k.p, the eight cells of the gap behind the block to k.c. A cell is a residue pair
  // beyond an end of a block, by which the block may grow.
  for (int g = 0; g < nb; g++) {
    const Blk &R = out[g], &L = out[g + 1];
    const int n = R.n, a = R.a + n, b = R.b + n, last = g + 1 == nb, ga = L.a - a, gb = L.b - b,
              // gap: pairs that fit between the blocks, 8 at most
              gap = last ? 8 : std::min({ga, gb, 8}), alike = ga == gb;
    if (m + n > CAP) return NO_ROOM("climb.h");
    const Res* x[2] = {A + R.a, B + R.b};
    const int ab = R.a | R.b << 16;
    int t = 0;
    // Eight pairs a turn: places a | b << 16; for each chain 2 (x, y), and 2 z with the squared norm in the high word,
    // rounded to units of 4096 and shifted by 2^27 so that it fits a signed word.
    do {
      const Y in = upto(n - t);
      st(k.p[AB] + m + t, add16(lane, all(ab + t * 0x10001)));
      V8_ALL (h, 2) {
        const Res* y = x[h] + t;
        const Y u = sub16(v8::halves(y, y + 4), mid[h]), v = sub16(v8::halves(y + 2, y + 6), mid[h]),
                xy = part(u, v, std::false_type()), z = both(part(u, v, std::true_type()), low),
                e = add(dot(xy, xy), dot(z, z));
        wide2 = _mm256_max_epu32(wide2, both(e, in));  // largest squared norm, checked below
        st(k.p[h] + m + t, add16(xy, xy));
        st(k.p[2 + h] + m + t, high(add16(z, z), _mm256_slli_epi32(add(e, all((1 << 27) + 2048)), 4)));
      }
    } while ((t += 8) < n);
    // The cells beyond the ends: lanes 0 to 3 behind block g, lanes 4 to 7 before the next block, each outwards from
    // its block. Stored negated (-2 x y; -2 z with TWICE in the high word, which meets the norm word of a pair), the
    // norm 2 e + 2^28 apart. A cell out of range gets zero coordinates and a norm that puts it far from every pair.
    V8_ALL (h, 2) {
      const Y u = v8::by(sub16(v8::ld(x[h] + n), mid[h]), _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7)),
              v = v8::by(sub16(v8::ld((h ? B + L.b : A + L.a) - 4), mid[h]), _mm256_setr_epi32(6, 4, 2, 0, 7, 5, 3, 1)),
              xy = _mm256_permute2x128_si256(u, v, 0x20), z = both(_mm256_permute2x128_si256(u, v, 0x31), low),
              e = add(dot(xy, xy), dot(z, z)), in = same(_mm256_srli_epi32(e, 28), nil());
      st(k.c[h] + 8 * g, both(sub16(sub16(nil(), xy), xy), in));
      st(k.c[2 + h] + 8 * g, high(both(sub16(sub16(nil(), z), z), in), all(TWICE)));
      st(k.c[NN + h] + 8 * g, pick(in, add(add(e, e), all(1 << 28)), all(1 << 30)));
    }
    // Their places, plus SEP - 1 as for all cells.
    st(k.c[AB] + 8 * g, add16(_mm256_blend_epi32(all(a | b << 16), all(L.a | L.b << 16), 0xf0),
                              _mm256_setr_epi16(9, 9, 10, 10, 11, 11, 12, 12, 8, 8, 7, 7, 6, 6, 5, 5)));
    k.from[g] = m;  // index of the block's first pair
    k.len[g] = n;
    k.has[1][g] = std::min(n, 200);
    k.gap[g] = gap;
    k.has[0][g] = k.has[3][g] = k.has[4][g] = 0;
    k.has[2][g] = gap;
    m += n;
    // win[e]: the first of the 24 pairs that hold all pairs near end e along the chains.
    k.win[2 * g] = std::max(m - SEP, 0);
    k.win[2 * g + 1] = last ? 0 : std::max(m - SEP - 4, 0);
    // most[e]: the cells that end e may take, 4 at most: bounded by the gap, where the gaps of the two chains differ
    // also by the pairs that the neighbouring block can give up, and by the ends of the chains.
    k.most[2 * g] = std::min({4, alike ? gap : L.n == MINB ? 4 : gap + L.n - MINB, LA - a, LB - b});
    k.most[2 * g + 1] = std::min<int>({4, alike ? gap : n == MINB ? 4 : gap + n - MINB, L.a, L.b});
  }
  if (m < 2 * MINB) return 0;
  // Squared norms must stay under 2^28 for the fixed-point sums.
  if (bits(same(_mm256_max_epu32(wide2, all((1 << 28) - 2048)), wide2))) return NO_ROOM("climb.h");
  k.from[nb] = m;
  k.len[nb] = k.len[0];
  const int top = (m + 7) & ~7, ng = top >> 3;
  // For the balls, the last pair is repeated behind the pairs.
  V8_ALL (h, 4) {
    const Y e = bc(k.p[h] + m - 1);
    V8_ALL (i, 4) st(k.p[h] + m + 8 * i, e);
  }
  // A ball round every eight pairs in each chain, eight balls a turn: the centre is the mean of four of the pairs, the
  // radius the largest distance to it plus 256 * cpl::RAD + 4 coordinate units. Stored in the form of a pair (2 x y, 2
  // z, bound: ball[0..5]) and of a cell (negated, with TWICE, bound: ball[6..11]); past the bound a point is out of
  // reach.
  for (int g = 0; g < ng; g += 8)
    V8_ALL (h, 2) {
      Y c[2][2], r[2];
      auto half = [](Y x) { return _mm256_srai_epi16(x, 1); };
      auto swap = [](Y x) { return _mm256_permute2x128_si256(x, x, 1); };
      V8_ALL (q, 2) {
        Y d[4];
        V8_ALL (z, 2) {
          const int32_t* p = k.p[2 * z + h] + 8 * g + 32 * q;
          auto keep = [&](Y x) { return z ? both(x, low) : x; };
          const Y a = _mm256_unpacklo_epi32(ld(p), ld(p + 8)), b = _mm256_unpackhi_epi32(ld(p), ld(p + 8)),
                  e = _mm256_unpacklo_epi32(ld(p + 16), ld(p + 24)), f = _mm256_unpackhi_epi32(ld(p + 16), ld(p + 24)),
                  t[4] = {half(_mm256_unpacklo_epi64(a, e)), half(_mm256_unpackhi_epi64(a, e)),
                          half(_mm256_unpacklo_epi64(b, f)), half(_mm256_unpackhi_epi64(b, f))},
                  u = half(add16(t[0], t[3])), o = half(add16(u, swap(u)));
          c[z][q] = o;
          V8_ALL (i, 4) {
            const Y x = keep(sub16(t[i], o));
            d[i] = z ? add(d[i], dot(x, x)) : dot(x, x);
          }
        }
        r[q] = v8::most(v8::most(d[0], d[1]), v8::most(d[2], d[3]));
        r[q] = v8::most(r[q], swap(r[q]));
      }
      auto of = [](const Y* x) { return _mm256_blend_epi32(x[0], x[1], 0xf0); };
      int32_t(*b)[SG] = k.ball;
      const Y u = of(c[0]), v = both(of(c[1]), low), x = add16(u, u), z = add16(v, v);
      const __m256 t = _mm256_add_ps(_mm256_sqrt_ps(real(of(r))), _mm256_set1_ps(256 * cpl::RAD + 4)),
                   d = _mm256_fmsub_ps(t, t, real(add(dot(u, u), dot(v, v))));
      const Y e = _mm256_cvtps_epi32(
          _mm256_min_ps(_mm256_fmadd_ps(d, _mm256_set1_ps(2), _mm256_set1_ps(0x1p28f)), _mm256_set1_ps(0x1.fp30f)));
      st(b[h] + g, x);
      st(b[2 + h] + g, z);
      st(b[4 + h] + g, e);
      st(b[6 + h] + g, sub16(nil(), x));
      st(b[8 + h] + g, high(sub16(nil(), z), all(TWICE)));
      st(b[10 + h] + g, add(e, all(4096 - (1 << 29))));
    }
  // The padding from now on: zero coordinates, places of -32768.
  V8_ALL (h, 4) st(k.p[h] + m, nil());
  V8_ALL (i, 3) st(k.p[AB] + m + 8 * i, all16(-32768));
  // The pairs once more in the form of cells, behind the CELLS cells of k.c; the sums of the rows are cleared.
  for (int x = 0; x < top; x += 8) {
    st(k.c[AB] + CELLS + x, add16(ld(k.p[AB] + x), all16(SEP - 1)));
    V8_ALL (h, 2) {
      const Y u = ld(k.p[h] + x), v = ld(k.p[2 + h] + x);
      st(k.c[h] + CELLS + x, sub16(nil(), u));
      st(k.c[2 + h] + CELLS + x, high(sub16(nil(), v), all(TWICE)));
      st(k.c[NN + h] + CELLS + x, add(all(1 << 29), dot(v, all(TWICE))));
    }
    V8_ALL (i, 8) k.row[x + i] = nil();
  }
  const int32_t* const ab = k.c[AB] + CELLS;
  const uint32_t *head, *tail;
  int close = 0;
  // Prepares the tile of the eight pairs from x on. head to tail: the earlier pairs (rows) before `far` that lie within
  // the ball of the tile in either chain, as byte offsets into k.p[0]. The rows from `far` up to `close` are near along
  // the chains and are checked lane by lane. Two lists take turns, so that one is made while the other is read.
  auto ahead = [&](int x) __attribute__((always_inline)) {
    const int far = std::max(x - SEP + 1, 0);
    Y c[6], at = nil();
    uint32_t* next = k.list[x >> 3 & 1];
    unsigned on = 0;
    head = next;
    V8_ALL (i, 6) c[i] = bc(k.ball[6 + i] + (x >> 3));
    for (const int32_t *r = k.p[0], *e = r + far; r < e; r += 8, at = add(at, all(32))) {
      auto in = [&](int h) __attribute__((always_inline)) {
        return over(c[4 + h], add(dot(c[h], ld(r + h * ST)), dot(c[2 + h], ld(r + (2 + h) * ST))));
      };
      on = bits(any(in(0), in(1)));
      st(next, add(_mm256_slli_epi32(v8::close(on), 2), at));
      next += __builtin_popcount(on);
    }
    static_assert(
        SEP == 10,
        "the last row of the eight before is near in the chains; 24 pairs from win on hold all that are near a cell");
    tail = next - (on >> 7);  // that last row belongs to the near ones
    // close: behind the last row that lies SEP or more before the last pair of the tile in both chains.
    const Y lim = _mm256_subs_epu16(bc(k.p[AB] + std::min(x + 7, m - 1)), all16(1));
    auto before = [&](int r) __attribute__((always_inline)) {
      return bits(same(_mm256_subs_epu16(ld(ab + r), lim), nil()));
    };
    close = far + __builtin_popcount(_bzhi_u32(before(far) | before(far + 8) << 8, std::min(m - far, 16)));
  };
  ahead(0);
#if SS_AVX2
  // The constants of steps() in memory, for the assembly; K[4] takes the places of the tile.
  Y K[5] = {_mm256_castps_si256(_mm256_set1_ps(SS_TWO)), four(0x03800380, 0x07800780, 0x0b800b80, 0x0f800f80),
            all16(4 << 8 | 1), nil()};
#endif
  // Every couple once: the eight pairs from x on, as cells, against every earlier row that ahead() named. A result is
  // added to the vector of the row in k.row and to the sum of the eight, which ends in k.col.
  for (int x = 0; x < top; x += 8) {
    const int far = std::max(x - SEP + 1, 0), near = close;
    const uint32_t *l = head, *end = tail;
    if (x + 8 < top) ahead(x + 8);  // the lists of the next tile, made ahead
    Side c;
    {
      const int32_t* q = k.c[0] + CELLS + x;
      c.n0 = ld(q + NN * SC);
      c.n1 = ld(q + (NN + 1) * SC);
      c.x0 = ld(q);
      c.x1 = ld(q + SC);
      c.z0 = ld(q + 2 * SC);
      c.z1 = ld(q + 3 * SC);
    }
    Y s = nil(), sum = nil();
    // i: byte offset of the row in k.p[0], so 8 i in k.row.
    auto more = [&](size_t i, Y t) __attribute__((always_inline)) {
      Y* y = (Y*)((char*)k.row + 8 * i);
      s = add16(s, t);
      *y = add16(*y, t);
    };
// The two loops under #else in assembly, software-pipelined: the root of a row runs beside the steps of the row before,
// starting with a row that adds nothing. The instruction order affects speed only; the sums are those of the C++ form.
#if SS_AVX2
#define CL_Y(n) register Y y##n __asm__("ymm" #n)
#define CL_END                                \
  , "+x"(y8), "+x"(y9), "+x"(y10), "+x"(y11), \
      [j] "+&r"(j)                            \
      : "x"(y0),                              \
        "x"(y1),                              \
        "x"(y2),                              \
        "x"(y3),                              \
        "x"(y4),                              \
        "x"(y5),                              \
        "x"(y6),                              \
        "x"(y7),                              \
        [row] "r"(k.row),                     \
        [p] "r"(k.p),                         \
        [K] "r"(K),                           \
        [to] "r"(to),                         \
        [S] "i"(sizeof *k.p),                 \
        [A] "i"(offsetof(Work, c[AB][CELLS])) \
      : "cc", "memory", "ymm12", "ymm13", "ymm14", "ymm15"
    K[4] = _mm256_subs_epu16(ld(k.p[AB] + x), all16(1));
    size_t i = 4 * far, j = 0;
    CL_Y(0) = c.n0;
    CL_Y(1) = c.n1;
    CL_Y(2) = c.x0;
    CL_Y(3) = c.x1;
    CL_Y(4) = c.z0;
    CL_Y(5) = c.z1;
    CL_Y(6) = all16(2 * cpl::RAD * cpl::RAD);
    CL_Y(7) = all16(74 << 8 | 1);
    CL_Y(8) = s;
    CL_Y(9) = s;
    CL_Y(10) = s;
    CL_Y(11) = s;
    // Rows near along the chains: a lane counts only where the row lies SEP or more before it in both chains.
    if (const size_t to = 4 * near; far < near)
      __asm__(
          ".p2align 5\n 1:\n"
          "vpbroadcastd (%[p],%[i]),%%ymm12\n vpbroadcastd %c[S](%[p],%[i]),%%ymm13\n vpbroadcastd %c[S]*2(%[p],%[i]),%%ymm14\n vpmaddwd %%ymm13,%%ymm3,%%ymm15\n vfnmadd132ps 0(%[K]),%%ymm10,%%ymm9\n vpmaddwd %%ymm14,%%ymm4,%%ymm13\n "
          "vpaddd %%ymm1,%%ymm15,%%ymm14\n vpmaddwd %%ymm12,%%ymm2,%%ymm15\n vpbroadcastd %c[S]*3(%[p],%[i]),%%ymm12\n vpmaddwd %%ymm12,%%ymm5,%%ymm12\n vpaddd %%ymm0,%%ymm15,%%ymm15\n vpaddd %%ymm13,%%ymm15,%%ymm15\n "
          "vpbroadcastd %c[A](%[p],%[i]),%%ymm13\n vpsubusw 128(%[K]),%%ymm13,%%ymm13\n vpaddd %%ymm12,%%ymm14,%%ymm14\n vcvtdq2ps %%ymm15,%%ymm12\n vpshufb 32(%[K]),%%ymm9,%%ymm10\n vpsrld $16,%%ymm15,%%ymm15\n "
          "vpblendw $170,%%ymm14,%%ymm15,%%ymm15\n vpcmpeqd 96(%[K]),%%ymm13,%%ymm13\n vcvtdq2ps %%ymm14,%%ymm14\n vpsubusb %%ymm10,%%ymm7,%%ymm10\n vpminub 64(%[K]),%%ymm10,%%ymm10\n vpsignw %%ymm11,%%ymm10,%%ymm11\n "
          "vpsubusw %%ymm15,%%ymm6,%%ymm15\n vpaddw (%[row],%[j],8),%%ymm11,%%ymm10\n vmovdqa %%ymm10,(%[row],%[j],8)\n vmulps %%ymm14,%%ymm12,%%ymm9\n vaddps %%ymm14,%%ymm12,%%ymm10\n vsqrtps %%ymm9,%%ymm9\n vpaddw %%ymm11,%%ymm8,%%ymm8\n "
          "vpand %%ymm13,%%ymm15,%%ymm11\n mov %[i],%[j]\n "
          "add $4,%[i]\n cmp %[i],%[to]\n jne 1b"
          : [i] "+&r"(i)CL_END);
    // Rows of the list. The sums in bytes are emptied before they can overflow; FILL - 16 leaves room for the near
    // rows, of which there are 16 at most.
    while (l != end) {
      const uint32_t* to = std::min(l + FILL - 16, end);
      __asm__(
          "movl (%[l]),%k[i]\n .p2align 5\n 1:\n"
          "vpbroadcastd %c[S](%[p],%[i]),%%ymm12\n vfnmadd132ps 0(%[K]),%%ymm10,%%ymm9\n vpshufb 32(%[K]),%%ymm9,%%ymm13\n vpsubusb %%ymm13,%%ymm7,%%ymm14\n vpminub 64(%[K]),%%ymm14,%%ymm15\n vpsignw %%ymm11,%%ymm15,%%ymm13\n "
          "vpaddw (%[row],%[j],8),%%ymm13,%%ymm14\n vpbroadcastd (%[p],%[i]),%%ymm15\n vpbroadcastd %c[S]*2(%[p],%[i]),%%ymm10\n vpmaddwd %%ymm15,%%ymm2,%%ymm15\n vpaddd %%ymm0,%%ymm15,%%ymm15\n vpmaddwd %%ymm12,%%ymm3,%%ymm12\n "
          "vmovdqa %%ymm14,(%[row],%[j],8)\n vpaddd %%ymm1,%%ymm12,%%ymm14\n vpmaddwd %%ymm10,%%ymm4,%%ymm12\n vpaddd %%ymm12,%%ymm15,%%ymm15\n mov %[i],%[j]\n vpbroadcastd %c[S]*3(%[p],%[i]),%%ymm12\n vpmaddwd %%ymm12,%%ymm5,%%ymm12\n "
          "vpaddd %%ymm12,%%ymm14,%%ymm14\n movl 4(%[l]),%k[i]\n vpsrld $16,%%ymm15,%%ymm12\n vcvtdq2ps %%ymm14,%%ymm11\n vpblendw $170,%%ymm14,%%ymm12,%%ymm12\n vpaddw %%ymm13,%%ymm8,%%ymm8\n vcvtdq2ps %%ymm15,%%ymm14\n "
          "vaddps %%ymm11,%%ymm14,%%ymm10\n vmulps %%ymm11,%%ymm14,%%ymm13\n vpsubusw %%ymm12,%%ymm6,%%ymm11\n vsqrtps %%ymm13,%%ymm9\n "
          "add $4,%[l]\n cmp %[l],%[to]\n jne 1b"
          : [i] "=&r"(i), [l] "+&r"(l)CL_END);
      if (l != end) sum = add16(sum, minus(y8)), y8 = nil();
    }
    s = y8;
    more(j, steps(_mm256_castsi256_ps(y9), _mm256_castsi256_ps(y10), y11));  // the steps of the last row
#undef CL_Y
#undef CL_END
#else
    // Rows of the list, at most FILL to a sum in bytes; then the rows near along the chains, masked lane by lane.
    while (l != end) {
      for (const uint32_t* to = std::min(l + FILL, end); l != to; l++) more(*l, c.one((const char*)k.p[0] + *l));
      sum = add16(sum, minus(s));
      s = nil();
    }
    c.ab = _mm256_subs_epu16(ld(k.p[AB] + x), all16(1));
    for (int r = far; r < near; r++)
      more(4 * r, both(c.one((const char*)(k.p[0] + r)), same(_mm256_subs_epu16(bc(ab + r), c.ab), nil())));
#endif
    st(k.col + x, add16(sum, minus(s)));
  }
  int nl = 0, nf = 0;
  float wide = P.wide;
  Y sa = nil(), sn = nil();
  // Bits of the eight pairs from x on whose k.r is under `wide`: the live pairs.
  auto under = [&](int x) __attribute__((always_inline)) {
    return (unsigned)_mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(k.r + x), _mm256_set1_ps(wide), _CMP_LT_OQ));
  };
  // The own sums of every pair, row and column parts together: k.r = |o.g| per couple; nf counts the pairs that fit; sa
  // and sn total o.a and the couples over both chains.
  for (int x = 0; x < top; x += 8) {
    const Own o(add16(sums(k.row + x), ld(k.col + x)), 0);
    const Y in = upto(m - x), n = dot(o.n, all16(1));
    _mm256_store_ps(
        k.r + x, _mm256_blendv_ps(_mm256_set1_ps(1e9f),
                                  _mm256_mul_ps(real(_mm256_abs_epi32(o.g)), _mm256_div_ps(_mm256_set1_ps(1), real(n))),
                                  _mm256_castsi256_ps(in)));
    nf += __builtin_popcount(bits(but(in, o.no)));
    sa = add(sa, both(dot(o.a, all16(1)), in));
    sn = add(sn, both(n, in));
    st(k.ga + x, o.a);
    st(k.gn + x, o.n);
    nl += __builtin_popcount(under(x));
    st(k.du + x, but(all(64), o.no));
  }
  // At most LV pairs may be live (16 where there are P.few or fewer): `wide` shrinks until that holds.
  for (const int most = nl > P.few ? LV : 16; nl > most;) {
    wide = wide < 1e-3f ? 0 : wide * (.85f * most / nl + .1f);
    nl = 0;
    for (int x = 0; x < top; x += 8) nl += __builtin_popcount(under(x));
  }
  const float ta = total(sa), tn = total(sn), by = P.aim * nf / (ta + 8 * tn + 1);
  k.fit = nf - (P.bar < 32);
  const __m256 c0 = _mm256_set1_ps((float)P.pen * nf / m), ca = _mm256_set1_ps(-by), cn = _mm256_set1_ps(by * ta / tn);
  // The price of a pair or cell: a linear form of its sums a and n, rounded and limited to a signed byte.
  auto price = [&](Y a, Y n) __attribute__((always_inline)) {
    return v8::least(v8::most(_mm256_cvtps_epi32(_mm256_fmadd_ps(real(dot(a, all16(1))), ca,
                                                                 _mm256_fmadd_ps(real(dot(n, all16(1))), cn, c0))),
                              all(-128)),
                     all(127));
  };
  nl = 0;
  // The live pairs are copied side by side to k.lp, k.a and k.n. du of a pair: its lane there | not live << 5 | fits <<
  // 6 | price << 8.
  for (int x = 0; x < top; x += 8) {
    const unsigned on = under(x);
    const Y to = v8::close(on), a = ld(k.ga + x), n = ld(k.gn + x);
    V8_ALL (h, 5) st(k.lp[h] + nl, v8::by(ld(k.p[h] + x), to));
    st(k.a + nl, v8::by(a, to));
    st(k.n + nl, v8::by(n, to));
    st(k.du + x, any(any(ld(k.du + x), _mm256_slli_epi32(price(a, n), 8)),
                     pick(v8::lanes(on), add(v8::open(on), all(nl)), all(32))));
    nl += __builtin_popcount(on);
  }
  V8_ALL (h, 5) st(k.lp[h] + nl, nil());
  memcpy(k.du + m, k.du, 16);  // the first four pairs follow the last
  // The cells beyond the ends, the next one of an end only where the one before passed. End 2 g lies behind block g,
  // end 2 g + 1 before the next block. on: a bit an end; got[0], got[1]: a bit a cell (4 * end + j) that passed, that
  // passed and fits.
  uint64_t on = ~0ull, got[2][4] = {};
  // The ends that may take more than j cells.
  auto room = [&](int j) {
    return (uint32_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(ld(k.most), _mm256_set1_epi8(j))) |
           (uint64_t)_mm256_movemask_epi8(_mm256_cmpgt_epi8(ld(k.most + 32), _mm256_set1_epi8(j))) << 32;
  };
  for (int j = 0; j < 4 && (on &= room(j)); j++) {
    int nu = 0;
    uint64_t pass = 0, fit = 0;

    // near: a bit for each eight of pairs within reach of the cell, without the eights round lo and hi; the pairs from
    // lo on and before hi are too near along the chains to count.
    struct Due {
      uint64_t near;
      long lo, hi;
    };

    // What cell j of the lowest end in y is to be compared with; made one cell ahead of its use.
    auto reach = [&](uint64_t y) __attribute__((always_inline)) {
      const int e = __builtin_ctzll(y), w = k.win[e];
      const Side c(k.c[0] + 4 * e + j);
      uint64_t off = 0;
      unsigned x = 0xffffff;
      for (int g = 0; g < ng; g += 8)
        off |= (uint64_t)bits(both(over(c.fa(k.ball[0] + g, SG), ld(k.ball[4] + g)),
                                   over(c.fb(k.ball[0] + g, SG), ld(k.ball[5] + g))))
               << g;
      V8_ALL (i, 3) x ^= bits(c.apart(k.p[0] + w + 8 * i, ST)) << 8 * i;
      const long lo = w + __builtin_ctz(x), hi = w + 32 - __builtin_clz(x);
      return Due{_bzhi_u64(~off, ng) & ~((2ull << (hi >> 3)) - (1ull << (std::max(lo - 1, 0l) >> 3))), lo, hi};
    };
    Due next = reach(on);
    for (uint64_t y = on; y;) {
      const int at = 4 * __builtin_ctzll(y) + j;
      Due d = next;
      if (y &= y - 1) next = reach(y);
      const Side c(k.c[0] + at);
      auto of = [&](long i) __attribute__((always_inline)) { return tile(c.fa(k.p[0] + i, ST), c.fb(k.p[0] + i, ST)); };
      const long g = std::max(d.lo - 1, 0l) & -8;
      // The eights at lo and hi, masked by EDGE to the pairs before lo and from hi on; then the other eights within
      // reach.
      Y s = add16(both(of(g), ld(EDGE + 8 + g - d.lo)), both(of(d.hi & -8), ld(EDGE + 16 - (d.hi & 7))));
      for (; d.near; d.near &= d.near - 1) s = add16(s, of(8 * __builtin_ctzll(d.near)));
      k.list[0][nu] = at;  // k.list[0], k.row, k.col serve as scratch here
      k.row[nu++] = s;
    }
    // The own sums of the cells, eight at a time: their price (k.dear), whether they pass (P.low) and fit.
    for (int i = 0; i < nu; i += 8) {
      const Own o(sums(k.row + i), P.low);
      st(k.col + i, price(o.a, o.n));
      pass |= (uint64_t)bits(o.pass) << i;
      fit |= (uint64_t)bits(o.no) << i;
    }
    for (int i = 0; i < nu; i++) k.dear[k.list[0][i]] = k.col[i];
    // From the order in which the cells were done back to a bit an end.
    fit = _pdep_u64(pass & ~fit, on);
    on = _pdep_u64(pass, on);
    for (int q = 0; q < 4; q++)
      got[0][q] |= _pdep_u64(on >> 16 * q, 0x1111111111111111) << j,
          got[1][q] |= _pdep_u64(fit >> 16 * q, 0x1111111111111111) << j;
  }
  int nt = 1, nx = 0;  // moves that shorten (numbered from 1), moves that lengthen
  // A joint: the end of block g (lanes 0 to 3, its last pair first) and the start of the next block (lanes 4 to 7).
  // Lane j - 1 of an end stands for j pairs given up, or for j cells taken.
  for (int g = 0; g < nb; g++) {
    const Y du = look(ld(k.du + k.from[g + 1] - 4), _mm256_setr_epi32(0x0f0e0d0c, 0x0b0a0908, 0x07060504, 0x03020100,
                                                                      0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c)),
            j = four(1, 2, 3, 4), gap = bc(k.gap + g), len = _mm256_blend_epi32(bc(k.len + g), bc(k.len + g + 1), 0xf0),
            other = _mm256_setr_epi32(4, 4, 4, 4, 0, 0, 0, 0), least = same(len, all(MINB));
    const uint32_t pass = got[0][g >> 3] >> 8 * (g & 7) & 255, fits = got[1][g >> 3] >> 8 * (g & 7) & 255;
    // sure: pairs among these j that fit and are not live. may: the shortening is allowed by itself: MINB pairs stay
    // and fewer than two sure pairs go, or a block of MINB pairs goes whole.
    const Y sure = sofar(_mm256_srli_epi32(same(both(du, all(96)), all(96)), 31)),
            may = both(any(over(sub(len, j), all(MINB - 1)), both(least, four(0, 0, 0, -1))),
                       any(over(all(2), sure), least)),
            by = add(gap, pick(least, all(1), j));  // number of the other end's cell that eats this pair
    // need: the lanes that are listed: allowed moves, pairs that a passed cell of the other end eats, and all lanes
    // before such a lane.
    uint32_t need =
        bits(any(may, both(_mm256_slli_epi32(_mm256_srlv_epi32(all(2 * pass), add(by, other)), 31), over(all(5), by))));
    need |= need >> 1 & 0x77;
    need |= need >> 2 & 0x33;
    // own: what giving up j pairs is worth, their prices less 64 a sure pair. info: pairs eaten | j << 3 | end << 6 |
    // lengthens << 7 | g << 8 | (4 + change in the sure fitting pairs) << 13 | worth << 16.
    const Y own = sub(sofar(_mm256_srai_epi32(du, 8)), _mm256_slli_epi32(sure, 6)),
            info = add(_mm256_setr_epi32(8, 16, 24, 32, 72, 80, 88, 96), all(g << 8)), to = v8::close(need);
    // gone: a bit for each live lane among the j pairs.
    Y gone = _mm256_sllv_epi32(all(1), both(du, all(63)));
    gone = any(gone, _mm256_slli_si256(gone, 4));
    gone = any(gone, _mm256_slli_si256(gone, 8));
    // x: the index of the pair; behind the last pair of the line it wraps to the first.
    Y x = add(bc(k.from + g + 1), _mm256_setr_epi32(-1, -2, -3, -4, 0, 1, 2, 3));
    x = sub(x, both(over(x, all(m - 1)), all(m)));
    st(k.cell + nt, v8::by(x, to));
    st(k.gone + nt, v8::by(gone, to));
    st(k.info + nt, v8::by(any(any(info, _mm256_slli_epi32(sub(all(4), sure), 13)),
                               _mm256_slli_epi32(pick(may, own, all(-OFF)), 16)),
                           to));
    // Lengthening by j cells eats e pairs of the other end (4 where that block has MINB pairs); of(v) reads v of that
    // shortening, or 0 where nothing is eaten.
    Y e = v8::most(sub(j, gap), nil());
    const Y eats = over(e, nil());
    e = pick(both(eats, _mm256_permute2x128_si256(least, least, 1)), all(4), e);
    const Y at = add(other, sub(e, all(1))), tp = v8::close(pass);
    auto of = [&](Y v) __attribute__((always_inline)) { return both(v8::by(v, at), eats); };
    // more: cells so far that fit; gain: 64 a fitting cell less the prices of the cells, plus the worth of what is
    // eaten.
    const Y more = sofar(_mm256_srli_epi32(v8::lanes(fits), 31)),
            gain = add(sub(_mm256_slli_epi32(more, 6), sofar(ld(k.dear + 8 * g))), of(own)),
            won = v8::least(sub(add(more, all(4)), of(sure)), all(7));
    // xc: the cell; xg: live lanes lost; eat: the listed shortening that goes with the move, 0 for none; xi: as info.
    st(k.xc + nx, add(tp, all(8 * g)));
    st(k.xg + nx, v8::by(of(gone), tp));
    st(k.eat + nx, v8::by(of(both(add(v8::open(need), all(nt)), v8::lanes(need))), tp));
    st(k.xi + nx,
       v8::by(any(any(any(info, all(128)), e), any(_mm256_slli_epi32(won, 13), _mm256_slli_epi32(gain, 16))), tp));
    nt += __builtin_popcount(need);
    nx += __builtin_popcount(pass);
  }
  nx += nt;
  // moves() is instantiated for the number of vectors of eight that the live pairs fill; 0: the line stays as it came.
  if (!(nl > 16 ? nl > 24 ? moves<4> : moves<3> : nl > 8 ? moves<2> : moves<1>)(k, P, nb, nl, nt, nx, out)) return 0;
  int no = 0;
  memset(k.fresh, 0, sizeof k.fresh);
  m = 0;
  // Sets n bits of k.fresh, 4 at most, from bit `at` on.
  auto mark = [&](int at, int n) {
    const unsigned __int128 x = (unsigned __int128)_bzhi_u32(15, n) << (at & 63);
    k.fresh[at >> 6] |= x;
    k.fresh[(at >> 6) + 1] |= x >> 64;
  };
  // k.fresh gets a bit for each pair of the new line that has[3] and has[4] count at the start and the end of a block.
  // Blocks that now touch on one diagonal are joined, empty ones dropped.
  for (int g = 0; g < nb; g++) {
    const Blk x = out[g];
    Blk& y = out[no - 1];
    if (k.has[3][g] | k.has[4][g]) mark(m, k.has[3][g]), mark(m + x.n - k.has[4][g], k.has[4][g]);
    m += x.n;
    if (no && y.a + y.n == x.a && y.b + y.n == x.b) y.n += x.n;
    else out[no] = x, no += x.n > 0;
  }
  return no;
}

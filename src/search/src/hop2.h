// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// hop2.h: part of hop.h, its steps columns, middles, tiles and cells on vectors of 256 bits. The results must be byte
// for byte those of the wide form in hop.h, and all constants are those of hop.h.
// Values that hop.h holds in bytes lie here in 16-bit words, two to a 32-bit lane, clamped to -127..127.
// Chain B, one lane a column (a window of four residues): bm = x, y of the middle, bd = x, y of the step (first two
// residues less last two), be = z of the middle and z of the step, bn = a constant less half the squared norm. Coarse
// middles, one to 16 columns: cm = x, y; cn = z and minus half the squared norm.
// Chain A: am = x, y and az = z, 1 of a coarse middle, an = its threshold. A tile is four rows of A by 16 columns of B;
// its rows lie in w.row as x, y, then z and half the squared norms, in the order 0 2 1 3.

namespace y {
using v3::Y;
using v3::lu;
using v3::su;
using v3::bd;
using v3::dot;
using v3::zero;
using v3::look;
using v3::over;
using v3::signs;
using v3::pick;
using v3::add;
using v3::sub;
using v3::both;
using v3::d32;
using v3::w16;

V3_IN Y add16(Y a, Y b) { return _mm256_add_epi16(a, b); }

V3_IN Y sub16(Y a, Y b) { return _mm256_sub_epi16(a, b); }

// Clamps every 16-bit word to the range of a byte, -127..127.
V3_IN Y byte(Y x) { return _mm256_max_epi16(_mm256_min_epi16(x, w16(127)), w16(-127)); }

// Low word of every 32-bit lane from a, high word from b.
V3_IN Y high(Y a, Y b) { return _mm256_blend_epi16(a, b, 0xaa); }

// Fills the tables of chain B in w for the groups of 16 columns [lo, hi); groups that an earlier call for the same
// chain filled are kept. cx, cz: the centre that is subtracted, packed as B.xy and B.zw. Column j covers residues j ..
// j + 3.
static __attribute__((noinline)) void columns(Work& w, const cpl::Pts& B, int LB, int lo, int hi, int cx, int cz) {
  const Y x4 = _mm256_slli_epi16(d32(cx), 2), z4 = _mm256_slli_epi16(d32(cz), 2), s1 = w16(TB.scale),
          s2 = w16(2 * TB.scale);
  // fixed point: x * by / 2^15, rounded, then clamped
  auto to = [](Y x, Y by) { return byte(_mm256_mulhrs_epi16(x, by)); };
  // A new chain: room in the tables from w.top on (w.off = place of column 0) and its coarse middles. Where B.sh > 5
  // only the middles of the range asked for are made, and no key is kept, so the next call makes them again.
  if (const bool big = B.sh > 5; w.key != B.xy) {
    const int n = cpl::mids(LB), from = big ? lo : 0, upto = big ? hi + 1 : n;
    const int32_t* m = B.mids();
    w.key = big ? nullptr : B.xy;
    w.lo = w.hi = lo;  // no column is filled yet
    w.off = w.top - 16 * from;
    w.top += 16 * (upto - from + 1);
    for (int q = from; q < upto; q += 8) {
      const Y x = to(sub16(lu(m + q), x4), s1), z = high(to(sub16(lu(m + n + q), z4), s1), zero());
      su(w.cm + (w.off >> 4) + q, x);
      // The shift by 15 leaves minus half the squared norm in the high word, beside z in the low word.
      su(w.cn + (w.off >> 4) + q, high(z, _mm256_slli_epi32(sub(zero(), add(dot(x, x), dot(z, z))), 15)));
    }
  }
  auto fill = [&](int from, int upto) {
    for (int j = 16 * from, k = j + w.off; j < 16 * upto; j += 8, k += 8) {
      // p, r: sums of the first two residues of the window, q, s: of the last two. Middle = p + q less four times the
      // centre, step = p - q at twice the scale.
      const Y p = add16(lu(B.xy + j), lu(B.xy + j + 1)), q = add16(lu(B.xy + j + 2), lu(B.xy + j + 3)),
              r = add16(lu(B.zw + j), lu(B.zw + j + 1)), s = add16(lu(B.zw + j + 2), lu(B.zw + j + 3)),
              m = to(sub16(add16(p, q), x4), s1), d = to(sub16(p, q), s2),
              e = to(high(sub16(add16(r, s), z4), _mm256_slli_epi32(sub16(r, s), 16)), high(s1, s2)),
              n = add(add(dot(m, m), dot(d, d)), dot(e, e));
      su(w.bm + k, m);
      su(w.bd + k, d);
      su(w.be + k, e);
      // LIFT less half the squared norm of middle and step; a column whose squared norm is not under 126 * 126 gets a
      // large negative value, so that none of its cells counts.
      su(w.bn + k,
         pick(d32(-(1 << 20)), add(_mm256_srai_epi32(sub(zero(), n), 1), d32(+LIFT)), over(d32(126 * 126), n)));
    }
  };
  if (lo < w.lo) fill(lo, w.lo), w.lo = lo;
  if (hi > w.hi) fill(w.hi, hi), w.hi = hi;
}

// Applies a superposition in fixed point: coordinate p is by(16 + 2p) + xy . by(2p) + zw . by(6 + 2p), with the result
// in the high word of each lane. Returns x, y as clamped words; z is left as it comes, in the high words, not clamped.
template <class F> V3_IN Y turned(Y xy, Y zw, F by, Y& z) {
  auto one = [&](int p) __attribute__((always_inline)) {
    return add(add(by(16 + 2 * p), dot(xy, by(2 * p))), dot(zw, by(6 + 2 * p)));
  };
  z = one(2);
  return byte(high(_mm256_srli_epi32(one(0), 16), one(1)));
}

// Superposes 16 coarse middles of A (xy, zw) by the coefficients `by` (low 256 bits of each) and stores them at index
// `at`: am = x, y; az = z, 1; an = P.apart plus half the squared norm, the threshold that tiles() compares with.
V3_IN void middles(Work& w, const Par& P, int at, const int32_t* xy, const int32_t* zw, const I* by) {
  for (int h = 0; h < 16; h += 8) {
    Y z;
    const Y x = turned(
        lu(xy + h), lu(zw + h),
        [&](int k) __attribute__((always_inline)) { return _mm512_castsi512_si256(by[k / 2 - (k > 15) * 2]); }, z);
    z = byte(_mm256_srli_epi32(z, 16));
    su(w.am + at + h, x);
    su(w.az + at + h, high(z, w16(1)));
    su(w.an + at + h, add(d32(P.apart), _mm256_srli_epi32(add(dot(x, x), dot(z, z)), 1)));
  }
}

// Lists the tiles of the nj jobs in w.rows whose coarse middles of A and B lie near enough: a . b - |b|^2 / 2 over an.
// Writes w.tile and w.of and returns their number. A job covers up to 16 tiles side by side in B.
V3_IN int tiles(Work& w, int nj) {
  int nt = 0;
  const Y up = _mm256_setr_epi32(0, 1 << 20, 2 << 20, 3 << 20, 4 << 20, 5 << 20, 6 << 20, 7 << 20),
          top = d32(0xf0000000);
  for (int k = 0; k < nj; k++) {
    const int32_t* job = w.job[0][0] + w.rows[k];
    const uint16_t* m = (const uint16_t*)(job + 32);  // m[0]: middle of A; m[1]: first middle of B
    const Y x = bd(w.am + m[0]), z = bd(w.az + m[0]), n = bd(w.an + m[0]);
    const uint32_t last = (uint32_t)*job >> 31;  // 1: pad the list to an even number after this job
    su(w.of + nt, v3::bw(job + 16));
    auto eight = [&](int h) __attribute__((always_inline)) {
      // What is left of the job's columns at each of the eight tiles (1 << 20 a tile); a negative lane lies beyond the
      // job.
      const Y left = sub(d32(job[16] - (h << 20)), up);
      const unsigned on = signs(v3::but(over(add(dot(lu(w.cm + m[1] + h), x), dot(lu(w.cn + m[1] + h), z)), n), left));
      // Tile word: job[0] moved on by 1 << 20 a tile (bits 0-11 residue of A, 16-27 column of B); the top four bits are
      // bits 16-19 of `left`, 15 where a whole tile is left. Only the lanes that passed are stored.
      su(w.tile + nt, v3::packed(v3::either(both(top, _mm256_slli_epi32(v3::least(left, d32(0xfffff)), 12)),
                                            v3::but(add(up, d32(job[0] + (h << 20))), top)),
                                 on));
      nt += __builtin_popcount(on);
    };
    eight(0);
    if (__builtin_expect(job[16] >= 8 << 20, 0)) eight(8);
    // An empty tile behind the list; it counts only where `last` rounds nt up to an even number.
    w.tile[nt] = 0;
    w.of[nt] = job[16];
    nt = (nt + last) & ~last;
  }
  return nt;
}

// Scores the cells (a row of A against a column of B) of the nt tiles and collects those with a score over zero in the
// three planes of w.cell: score, place in the tile, low byte of the tile number. Each item gets the end of its cells
// and tiles. Where the room (CELLS) runs out, the lines of the items not finished are flagged in `gone`.
V3_IN void cells(Work& w, const Par& P, int ni, int nt, uint64_t& gone) {
  int t = 0, nh = 0, had = 0;  // nh: cells so far; had: nh at the last even tile
  Item* was = w.item + ITEMS;
  alignas(32) uint8_t now[96];  // the 64 scores of the tile at hand
  for (; t < nt && had <= CELLS;) {
    const int n = std::min(nt - t, 64);
    // First pass over up to 64 tiles: the four rows of each are made from A and superposed into w.row.
    for (int k = 0; k < n; k++) {
      const Item& it = w.item[w.of[t + k] & 63];
      const int i = w.tile[t + k] & 0xfff;
      // 16 residues from i on as four windows of four: even lanes hold the sum, odd lanes the first two less the last
      // two; the shuffles leave the windows in the order 0 2 1 3.
      auto fours = [&](const int32_t* a) __attribute__((always_inline)) {
        const __m256 u = _mm256_castsi256_ps(lu(a + i)), v = _mm256_castsi256_ps(lu(a + i + 8));
        const Y p = add16(_mm256_castps_si256(_mm256_shuffle_ps(u, v, 0x88)),
                          _mm256_castps_si256(_mm256_shuffle_ps(u, v, 0xdd))),
                q = _mm256_shuffle_epi32(p, 0xb1);
        return _mm256_blend_epi32(add16(p, q), sub16(q, p), 0xaa);
      };
      Y z;
      const Y x = turned(
                  fours(it.xy), fours(it.zw),
                  // The item's coefficients come in pairs of lanes: one for the sums, one for the differences.
                  [&](int k) __attribute__((always_inline)) {
                    long long v;
                    memcpy(&v, it.turn + k, 8);
                    return _mm256_set1_epi64x(v);
                  },
                  z),
              s = dot(x, x);
      // Gathers the high words of two lanes: z of the middle and z of the step in one lane, as in be.
      z = byte(look(z, _mm256_setr_epi32(0x07060302, -1, 0x0f0e0b0a, -1, 0x07060302, -1, 0x0f0e0b0a, -1)));
      // Half the squared norm of the row plus P.bar, at most 32767; it goes into the lane beside z.
      const Y half = v3::least(
          _mm256_srli_epi32(add(add(s, _mm256_shuffle_epi32(s, 0xb1)), add(dot(z, z), d32(2 * P.bar))), 1), d32(32767));
      v3::st(w.row + 16 * k, x);
      v3::st(w.row + 16 * k + 8, v3::either(z, _mm256_slli_epi64(half, 32)));
    }
    // Second pass: the 64 cells of each tile.
    for (int k = 0; k < n; k++, t++) {
      const uint32_t x = w.tile[t];
      const int of = w.of[t];
      if (!(k & 1)) had = nh, was = w.item + (of & 63);  // every second tile: the item at hand
      // Mask of the cells that lie within both chains, from bits 12-14 and the top four bits of the tile word.
      if (uint64_t in = TB.in[(x >> 12 & 7) | (x >> 25 & 0x78)]; __builtin_expect(in != 0, 1)) {
        // first column in the tables; of >> 6: offset in sixteens
        const long j = int16_t((x >> 16 & 0xfff) + (of >> 6) * 16);
        const int32_t* a = w.row + 16 * k;
        Y c[4][2];
        const Y m[2] = {lu(w.bm + j), lu(w.bm + j + 8)}, d[2] = {lu(w.bd + j), lu(w.bd + j + 8)},
                e[2] = {lu(w.be + j), lu(w.be + j + 8)};
#pragma GCC unroll 4
        for (int r = 0; r < 4; r++) {
          const int32_t* p = a + (r & 1) * 4 + (r & 2);  // undoes the row order 0 2 1 3
          const Y u = bd(p), v = bd(p + 1), z = bd(p + 8), half = bd(p + 9);
          for (int h = 0; h < 2; h++) {
            // bn - half + a . b, that is LIFT - P.bar less half the squared distance of middles and steps.
            c[r][h] = add(add(sub(lu(w.bn + j + 8 * h), half), dot(u, m[h])), add(dot(v, d[h]), dot(z, e[h])));
            if (r & 1) c[r][h] = _mm256_packs_epi32(c[r - 1][h], c[r][h]);
          }
        }
        // Saturated to unsigned bytes: a cell at or under zero becomes 0 and is dropped from the mask. TB.in and TB.at
        // follow the byte order that the packs leave.
        const Y lo = _mm256_packus_epi16(c[1][0], c[3][0]), hi = _mm256_packus_epi16(c[1][1], c[3][1]);
        v3::st(now, lo);
        v3::st(now + 32, hi);
        in &= ~((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(lo, zero())) |
                (uint64_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hi, zero())) << 32);
        const int got = __builtin_popcountll(in);
        uint8_t* o = w.cell[0] + nh;
        nh += got;
        auto put = [&]() __attribute__((always_inline)) {
          const unsigned b = _tzcnt_u64(in) & 63;
          o[0] = now[b];
          o[sizeof *w.cell] = TB.at[b];
          o[2 * sizeof *w.cell] = t;
          o++;
          in &= in - 1;
        };
        // Two stores without a test: a store too many lands at or behind nh, where the next cells overwrite it.
        put();
        put();
        while (in) put();
      }
      was->end = nh;
      was->tiles = t + 1;
    }
  }
  if (__builtin_expect(t < nt, 0))
    for (; was < w.item + ni; was++) gone |= 1ull << was->line;
}
}

using y::columns;

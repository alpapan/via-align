// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// grow2.h: the 256-bit form of grow.h. It lengthens the blocks of LANES fitted lines at once by up to four aligned
// pairs at each block end, where the residues lie near each other under the superposition.
// It must give the same blocks and the same shifts as grow.h; the numbers are those of grow.h, and the lanes, words and
// units those of fit16.h.
// Data flow: room, take, form, point, gains, join, give, shift. Positions are packed as a in the low and b in the high
// 16 bits of a word.
// One vector holds the four candidate pairs of one side of a unit (a gap or line end with room to grow) as they lie in
// memory.
// The pose of a lane is five words of 64 bits: the three cyclic diagonals of its rotation, its shift, and its middle
// pair.

namespace y {
using v8::Y;
using v8::ld;
using v8::st;
using v8::all;
using v8::all16;
using v8::nil;
using v8::iota;
using v8::both;
using v8::any;
using v8::but;
using v8::over;
using v8::same;
using v8::pick;
using v8::bits;
using v8::halves;
using v8::twice;
using v8::fetch;
using v8::close;
using v8::open;
using v8::by;

V8 Y plus(Y a, Y b) { return _mm256_add_epi16(a, b); }  // 16-bit add

V8 Y less(Y a, Y b) { return _mm256_sub_epi16(a, b); }  // 16-bit subtract, a - b

V8 Y mix(Y a, Y k) { return _mm256_shuffle_epi8(a, k); }  // byte shuffle within each 128-bit half

// the same four 32-bit words in both halves
V8 Y four(int a, int b, int c, int d) { return _mm256_setr_epi32(a, b, c, d, a, b, c, d); }

// swaps the 16-bit halves of every 32-bit word
V8 Y swap(Y a) { return mix(a, four(0x01000302, 0x05040706, 0x09080b0a, 0x0d0c0f0e)); }

// Constants of the step: the table of fit16 that gives the gain of a pair, and per vector word the cost and the room
// needed for an extension by 1 | 3 pairs (row 0: low | high half) or 2 | 4 pairs (row 1).
struct Par {
  Bytes ts;
  // A sum of gains counts eightfold, less cost = pairs * (8 * round(500 * price) + 1): the value, negated, holds the
  // number of pairs in its low three bits. pos = (pairs - 1) << 8 | 255: a word room << 8 | lane above it has the room.
  alignas(32) int16_t cost[2][16], pos[2][16];

  void prep(const fit16::Par& f, float price) {
    ts.set(f.ts);
    for (int k = 0; k < 32; k++) {
      const int at = k / 16 + (k & 8) / 4;
      cost[k / 16][k % 16] = (at + 1) * (8 * lrintf(500 * price) + 1);
      pos[k / 16][k % 16] = at << 8 | 255;
    }
  }
};

enum { WIDE = 48 };  // row of Work::pose: lanes 0..15 and the marks 0x1f, 0x2f

// Working arrays of one batch of LANES lines. The kept blocks of all lanes lie in one flat list; entry k stands for the
// gap before block k: st[k] is the start of block k, xp[k] the end (one past the last pair) of block k - 1. One more
// entry closes the list. A unit is an entry with room to grow on at least one of its two sides.
struct Work {
  alignas(64) int32_t upto[LANES], last[LANES];  // upto: entry behind a lane's blocks; last: copy for give()
  uint64_t pose[5][WIDE] = {};  // pose word k by lane; stays zero at the two marks
  const Job* job;
  // By entry: rw: lane of the block, in both halves; lm: lengths of the chains of the block before; um, fm: masks, the
  // entry is a unit, begins a line. By unit: us, ux: start and end; pk: lanes and room (form); uc: best values (gains).
  // join() uses us, ux, um and pk again for its results.
  uint32_t *st = nullptr, *xp, *rw, *lm, *us, *ux, *pk, *uc, *um, *fm;
  const char** at;  // four residue pointers a unit (point)
  long cap = 0, p, nu, nb;  // cap: entries allocated; p: entries; nu: units; nb: blocks
};

// Makes the arrays of w large enough for the n jobs: 16 times the largest number of blocks, plus padding. All lie in
// one allocation of 72 bytes an entry: ten arrays of words and four pointers.
static inline void room(Work& w, const Job* job, int n) {
  long R = 0;
  for (int j = 0; j < n; j++) R = std::max<long>(R, job[j].nb);
  if ((R = 16 * R + 48) <= w.cap) return;
  free(w.st);
  const long m = w.cap = (R | 511) + 49;
  w.st = (uint32_t*)aligned_alloc(64, 72 * m);
  w.xp = w.st + m;
  w.rw = w.xp + m;
  w.lm = w.rw + m;
  w.us = w.lm + m;
  w.ux = w.us + m;
  w.pk = w.ux + m;
  w.uc = w.pk + m;
  w.um = w.uc + m;
  w.fm = w.um + m;
  w.at = (const char**)(w.fm + m);
  w.rw[-1] = 0x1f001f;  // mark before the first entry: no lane has this number
}

// Lists the blocks of all lanes in w.st, w.xp, w.rw, w.lm, eight at a time; blocks under MINB pairs are left out.
// lim[j]: the lengths of the two chains of lane j (a low, b high); lanes from n on and lanes with lim 0 give no blocks,
// but all LANES entries of job are read.
static __attribute__((noinline)) void take(const Par&, Work& w, const Job* job, const uint32_t* lim, int n) {
  // xp and lm are written one entry further on, so that entry k finds there the values of block k - 1.
  uint32_t *st_ = w.st, *xp = w.xp + 1, *rw = w.rw, *lm = w.lm + 1;
  long p = 0;
  Y lane = nil();
  // k turns two blocks of 6 bytes (a, b, n) into their two words a | b and two words n | n.
  const Y k = four(0x03020100, 0x09080706, 0x05040504, 0x0b0a0b0a), least = all((MINB - 1) * 0x10001);
  for (int j = 0; j < LANES; j++, lane = plus(lane, all16(1))) {
    const char* b = (const char*)job[j].blk;
    const uint32_t most = j < n ? lim[j] : 0;
    int left = job[j].nb & -(most != 0);
    const Y l = all(most);
    // Reads eight blocks at byte offset `at`, and appends those that are within the count (in) and long enough.
    auto eight = [&](long at, Y in) __attribute__((always_inline)) {
      const Y u = mix(halves(b + at, b + at + 24), k), v = mix(halves(b + at + 12, b + at + 36), k),
              ab = _mm256_unpacklo_epi64(u, v), c = _mm256_unpackhi_epi64(u, v);
      const unsigned m = bits(both(in, over(c, least)));
      const Y to = close(m);
      st(st_ + p, by(ab, to));
      st(xp + p, by(plus(ab, c), to));
      st(rw + p, lane);
      st(lm + p, l);
      p += __builtin_popcount(m);
    };
    do {
      const Y x = all(left);
      eight(0, over(x, iota()));
      eight(left > 8 ? 48 : 0, over(x, v8::add(iota(), all(8))));  // with 8 blocks or fewer nothing further is read
      b += 96;
    } while (__builtin_expect((left -= 16) > 0, 0));
    w.upto[j] = p;
  }
  // The closing entry: start 0, so that it has no room before it, and a lane mark that differs from every lane.
  xp[-1] = lm[-1] = st_[p] = 0;
  rw[p] = 0x2f002f;
  w.p = ++p;
}

// Finds the units. For each entry the room behind the block before (low half) and before its own block (high half): the
// lesser of the gaps in the two chains, at a line end the distance to the end of the chain, 4 at most. Writes us, ux,
// pk for entries with room, the masks um and fm for all, and four zero units behind the last.
static __attribute__((noinline)) void form(Work& w) {
  const uint32_t *st_ = w.st, *xp = w.xp, *rw = w.rw, *lm = w.lm;
  uint32_t *us = w.us, *ux = w.ux, *pk = w.pk, *um = w.um, *fm = w.fm;
  long nu = 0;
  const long p = w.p;
  Y left = v8::sub(all(p), iota());
  for (long k = 0; k < p; k += 8, left = v8::sub(left, all(8))) {
    const Y in = over(left, nil()), s = ld(st_ + k), x = ld(xp + k), r = ld(rw + k), q = ld(rw + k - 1), g = less(s, x),
            f = but(in, same(r, q)), gx = pick(f, v8::sub(ld(lm + k), x), g), gy = pick(f, s, g),
            room = _mm256_min_epu16(
                _mm256_min_epu16(_mm256_blend_epi16(gx, gy, 0xaa), swap(_mm256_blend_epi16(gy, gx, 0xaa))), all16(4)),
            u = but(in, same(room, nil()));
    const unsigned m = bits(u);
    const Y to = close(m);
    st(us + nu, by(s, to));
    st(ux + nu, by(x, to));
    // pk, by byte: lane of the block before, room behind it, lane of this block, room before it.
    st(pk + nu, by(any(_mm256_blend_epi16(q, r, 0xaa), _mm256_slli_epi32(room, 8)), to));
    st(um + k, u);
    st(fm + k, f);
    nu += __builtin_popcount(m);
  }
  w.nu = nu;
  for (uint32_t* v : {us, ux, pk}) _mm_storeu_si128((__m128i*)(v + nu), _mm_setzero_si128());
}

// Sets the four pointers of every unit and prefetches them: the four residues of a and of b behind the block before,
// then the four of a and of b before this block. gains() loads 32 bytes at each, whatever the room.
static __attribute__((noinline)) void point(Work& w, const Job* job) {
  static_assert(sizeof(Res) == 8 && sizeof(Job) == 32, "as the places are reckoned");
  const uint32_t *us = w.us, *ux = w.ux, *pk = w.pk;
  const char** at = w.at;
  w.job = job;
  for (long u = 0, nu = w.nu + 3 & ~3; u < nu; u++, at += 4) {
    const uint32_t j = pk[u], x = ux[u], s = us[u];
    const Job &q = job[j & 15], &r = job[j >> 16 & 15];
    line_ahead((at[0] = (const char*)(q.a + (x & 0xffff))) + 31);
    line_ahead((at[1] = (const char*)(q.b + (x >> 16))) + 31);
    line_ahead(at[2] = (const char*)(r.a + (s & 0xffff) - 4));
    line_ahead(at[3] = (const char*)(r.b + (s >> 16) - 4));
  }
}

// Vector from the residues b to the superposed residues a (x, y, z in int16, four words a residue; the fourth is not
// used). q(k) gives word k of the poses: rotation diagonals 0..2, 3: shift plus middle of b, 4: middle of a.
template <class Q> V8 Y apart(Y a, Y b, Q q) {
  a = less(a, q(4));
  return plus(plus(ymul(a, q(0)), ymul(mix(a, four(0x05040302, 0x0100, 0x0d0c0b0a, 0x0908)), q(1))),
              plus(ymul(mix(a, four(0x01000504, 0x0302, 0x09080d0c, 0x0b0a)), q(2)), less(q(3), b)));
}

// For every unit and side, the best value of an extension by 1 to 4 pairs (0 if none is allowed), into w.uc: low half
// the side behind the block before, high half the side before the block. h: the poses, one vector a component;
// mid[0..2], mid[4..6]: the residues of the middle pair in a and in b.
static __attribute__((noinline)) void gains(const Par& P, Work& w, const I* mid, const Pose& h) {
  // Transpose the poses into five 64-bit words a lane (w.pose), eight lanes a turn.
  for (int g = 0; g < 2; g++) {
    const Y *q = (const Y*)h.q + g, *c = (const Y*)mid + g;
    auto put = [&](int k, Y a, Y b, Y d) {
      a = _mm256_permute4x64_epi64(_mm256_blend_epi16(a, b, 0xaa), 0xd8);
      d = _mm256_permute4x64_epi64(d, 0xd8);
      st(w.pose[k] + 8 * g, _mm256_unpacklo_epi32(a, d));
      st(w.pose[k] + 8 * g + 4, _mm256_unpackhi_epi32(a, d));
    };
    put(0, q[0], q[8], q[16]);
    put(1, q[2], q[10], q[12]);
    put(2, q[4], q[6], q[14]);
    put(3, plus(q[18], c[8]), plus(q[20], c[10]), plus(q[22], c[12]));
    put(4, c[0], c[2], c[4]);
  }
  const char* const* at = w.at;
  const uint8_t* pk = (const uint8_t*)w.pk;
  uint32_t* uc = w.uc;
  for (long u = 0, nu = w.nu; u < nu; u += 4, at += 16, pk += 16) {
    Y d[2];
    // Squared distances of the four pairs of side s of four units; 64 bits hold one pair position of the four units.
    V8_ALL (s, 2) {
      Y e[4];
      V8_ALL (k, 4) {
        const uint64_t* z = w.pose[0] + pk[4 * k + 2 * s];
        const Y x = apart(ld(at[4 * k + 2 * s]), ld(at[4 * k + 2 * s + 1]),
                          [&](int i) { return _mm256_set1_epi64x(z[WIDE * i]); });
        e[k] = v8::here(ymul(x, x));
      }
      const Y a = _mm256_unpacklo_epi16(e[0], e[1]), b = _mm256_unpackhi_epi16(e[0], e[1]),
              c = _mm256_unpacklo_epi16(e[2], e[3]), f = _mm256_unpackhi_epi16(e[2], e[3]),
              xa = _mm256_unpacklo_epi32(a, c), xb = _mm256_unpacklo_epi32(b, f);
      d[s] =
          v8::here(_mm256_adds_epu16(plus(_mm256_unpacklo_epi64(xa, xb), _mm256_unpackhi_epi64(xa, xb)),
                                     _mm256_unpacklo_epi64(_mm256_unpackhi_epi32(a, c), _mm256_unpackhi_epi32(b, f))));
    }
    // Gains from the table: t.a holds the pairs 0 | 2 and t.b the pairs 1 | 3 (low | high half) of both sides; the
    // pairs before a block are counted from the block outwards.
    const Two t = small(*anew(&P.ts), Four(mix(by(places<2>(d[0], d[1]), _mm256_setr_epi32(0, 1, 7, 6, 4, 5, 3, 2)),
                                               four(0x09010800, 0x0b030a02, 0x0d050c04, 0x0f070e06))));
    const Y two = plus(t.a, t.b), low = _mm256_permute2x128_si256(two, two, 0x08), e = twice(pk);
    // Value of the running sums of row k of P.cost; zero where the room of the side is too small.
    auto sum = [&](Y x, int k) {
      return both(less(_mm256_slli_epi16(plus(x, low), 3), ld(P.cost[k])), _mm256_cmpgt_epi16(e, ld(P.pos[k])));
    };
    const Y m = _mm256_max_epi16(sum(t.a, 0), sum(two, 1));
    _mm_storeu_si128((__m128i*)(uc + u), _mm_max_epi16(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1)));
  }
}

// Applies the extensions and merges blocks that now touch. Afterwards us[i] is the start of new block i, ux[i + 1] its
// end, um[i] its lane; pk[k] holds the pairs of all blocks before entry k (low half, modulo 65536) and the number of
// new blocks up to and including k (high half).
static __attribute__((noinline)) void join(const Par&, Work& w) {
  const long p = w.p;
  uint32_t *us = w.us, *ux = w.ux, *pk = w.pk, *um = w.um;
  const uint32_t *st_ = w.st, *xp = w.xp, *uc = w.uc, *fm = w.fm, *rw = w.rw;
  Y sum = nil(), left = v8::sub(all(p), iota());
  long nb = 0, nu = 0;
  const Y low = all(0xffff);
  memcpy(w.last, w.upto, sizeof w.last);
  for (long k = 0; k < p; k += 8, left = v8::sub(left, all(8))) {
    const Y u = ld(um + k), f = ld(fm + k), b = ld(st_ + k);
    const unsigned mu = bits(u);
    // n: pairs to add on each side, from the low three bits of the negated value. The block before grows first; the
    // start of this block then moves back by no more than the gap that is left (no such bound where a line begins).
    const Y n = both(less(nil(), _mm256_max_epi16(both(by(ld(uc + nu), open(mu)), u), nil())), all16(7)),
            x = plus(ld(xp + k), mix(n, four(0x01000100, 0x05040504, 0x09080908, 0x0d0c0d0c))), g = less(b, x),
            s = less(b, _mm256_min_epu16(mix(n, four(0x03020302, 0x07060706, 0x0b0a0b0a, 0x0f0e0f0e)),
                                         any(_mm256_min_epu16(g, swap(g)), f))),
            go = any(but(over(left, nil()), same(s, x)), f);  // a new block starts here unless it meets the one before
    const unsigned m = bits(go);
    const Y to = close(m);
    st(us + nb, by(s, to));
    st(ux + nb, by(x, to));
    st(um + nb, by(ld(rw + k), to));
    // Running sums over the entries: negative gaps in a (low half) and new blocks (high half).
    Y t = _mm256_blend_epi16(less(x, s), _mm256_srli_epi16(go, 15), 0xaa);
    t = plus(t, _mm256_slli_si256(t, 4));
    t = plus(t, _mm256_slli_si256(t, 8));
    t = plus(plus(t, sum), _mm256_shuffle_epi32(_mm256_permute2x128_si256(t, t, 0x08), 0xff));
    sum = by(t, all(7));
    st(pk + k, plus(t, both(s, low)));
    nb += __builtin_popcount(m);
    nu += __builtin_popcount(mu);
  }
  w.nb = nb - 1;  // the closing entry counted as a block
}

// Writes the new blocks over job[j].blk. o[j & 3][j >> 2] gets for lane j: first start and last end in a, the same in
// b, start and end of the middle block. Returns for each lane the pairs (low half) and blocks (high half) of its line.
static __attribute__((noinline)) I give(const Par&, Work& w, const Job* job, __m128i (*o)[4]) {
  const uint32_t *us = w.us, *ux = w.ux, *um = w.um;
  alignas(32) uint32_t now[LANES + 1];
  char* to[LANES];
  now[0] = w.pk[0];
  const Y a = fetch(w.pk, (uint32_t*)w.last), b = fetch(w.pk, (uint32_t*)w.last + 8);
  st(now + 1, a);
  st(now + 9, b);
  for (int j = 0; j < LANES; j++) {
    const long from = now[j] >> 16, n = uint16_t((now[j + 1] >> 16) - from);
    const uint32_t *s = us + from - 1, *e = ux + from;
    to[j] = (char*)job[j].blk - 6 * (from - 1);  // so that to[j] + 6 * i is the place of block i
    o[j & 3][j >> 2] = _mm_insert_epi32(
        _mm_insert_epi32(_mm_unpacklo_epi16(_mm_cvtsi32_si128(*s), _mm_cvtsi32_si128(e[n - 1])), s[n >> 1], 2),
        e[n >> 1], 3);
  }
  for (long i = 0, nb = w.nb; i < nb; i++) {
    char* p = to[um[i] & 15] + 6 * i;
    const uint32_t s = us[i];
    const uint16_t n = ux[i + 1] - s;
    memcpy(p, &s, 4);
    memcpy(p + 4, &n, 2);
  }
  const Y up = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6), c = by(a, up);
  return _mm512_inserti64x4(_mm512_castsi256_si512(less(a, _mm256_blend_epi32(c, all(now[0]), 1))),
                            less(b, _mm256_blend_epi32(by(b, up), c, 1)), 1);
}

// Restates the shift of each pose (h.q[9..11]) relative to the middle pair of the middle block of the new line, as
// give() left it in o. Lanes whose `more` is zero keep their shift. Uses the poses that gains() left in w.pose.
static __attribute__((noinline)) void shift(const Par&, Work& w, const I*, Pose& h, const __m128i (*o)[4], I more) {
  for (int g = 0; g < 2; g++) {
    const Y off = same(g ? _mm512_extracti64x4_epi64(more, 1) : _mm512_castsi512_si256(more), nil()),
            lo = _mm256_unpackhi_epi32(ld(o[0] + 2 * g), ld(o[1] + 2 * g)),
            hi = _mm256_unpackhi_epi32(ld(o[2] + 2 * g), ld(o[3] + 2 * g)), s = _mm256_unpacklo_epi64(lo, hi);
    alignas(32) uint16_t at[16];
    // at: positions in a and b of the middle pair, start + (end - start) / 2; zero for lanes that are off.
    st(at, but(v8::add(s, _mm256_srli_epi16(less(_mm256_unpackhi_epi64(lo, hi), s), 1)), off));
    Y e[2];
    V8_ALL (k, 2) {
      const Job* q = w.job + 8 * g + 4 * k;
      const uint16_t* i = at + 8 * k;
      auto get = [](const Res* r) {
        long long x;
        memcpy(&x, r, 8);
        return x;
      };
      e[k] = apart(_mm256_setr_epi64x(get(q->a + i[0]), get(q[1].a + i[2]), get(q[2].a + i[4]), get(q[3].a + i[6])),
                   _mm256_setr_epi64x(get(q->b + i[1]), get(q[1].b + i[3]), get(q[2].b + i[5]), get(q[3].b + i[7])),
                   [&](int c) { return ld(w.pose[c] + 8 * g + 4 * k); });
    }
    // Component k of the result goes into both 16-bit halves of the lane's word.
    V8_ALL (k, 3) {
      Y& q = ((Y*)h.q)[18 + 2 * k + g];
      const int i = 0x01000100 + 0x02020202 * k;
      const Y c = four(i, i + 0x08080808, i, i + 0x08080808);
      q = pick(off, q, _mm256_permute4x64_epi64(_mm256_unpacklo_epi64(mix(e[0], c), mix(e[1], c)), 0xd8));
    }
  }
}
}

// The 256-bit forms are used under the plain names.
using y::Par;
using y::Work;
using y::room;
using y::take;
using y::form;
using y::point;
using y::gains;
using y::join;
using y::give;
using y::shift;

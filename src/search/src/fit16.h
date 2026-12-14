// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// fit16.h: rigid superposition and C-alpha scores of sixteen alignments at once, one alignment per SIMD lane.
// The best rotation for weighted point pairs is that of sup.h (Horn, J. Opt. Soc. Am. A 4:629, 1987; Theobald, Acta
// Cryst. A61:478, 2005; Markley, J. Astronaut. Sci. 41:261, 1993). The score of a pair is 1/(1 + d^2/d0^2) (Levitt &
// Gerstein, PNAS 95:5913, 1998); it is raised by weighted fits whose weights are the squared terms (majorise-minimise:
// Hunter & Lange, Am. Stat. 58:30, 2004).
// A residue is four 16-bit words: x, y, z in 1/256 A modulo 2^16, and a label. The pairs of sixteen alignments are read
// in eights and transposed, relative to a middle pair, so that a dword lane holds two consecutive pairs (a step) of one
// alignment and all sums stay in their lanes. The starting poses are unweighted fits of all pairs and of each half.

#pragma once
#include "sup.h"
#ifdef S128_SSE2
#include "fused_sse2.h"
#endif
#include <algorithm>

namespace fit16 {
using sup::V;
using sup::bc;
typedef __m512i I;
#define F16 static inline __attribute__((always_inline))
#define F16M inline __attribute__((always_inline))

// A gapless block with the layout of Blk (common.h): residues a..a+n-1 of A on b..b+n-1 of B.
struct B3 {
  uint16_t a, b, n;
};

// A packed residue. c, from bit 0: level 1..7 of the span of five residues (3 bits, see pack()), amino acid (5 bits),
// the value of say() in lean_fit.h (7 bits), low confidence (1 bit).
struct Res {
  int16_t x, y, z;  // C-alpha in 1/256 A, modulo 2^16
  uint16_t c;
};

// One alignment to fit. The packed rows must be readable from 8 residues before to 16 past every block.
struct Job {
  const Res *a, *b;  // packed residues of the two chains
  const B3* blk;
  int nb, n;  // nb: blocks; n: the sum of their lengths
};

// MINB: shortest block that is read; LANES: alignments per batch; NH: starting poses; FAR: 100 A in 1/256 A, beyond
// every table; MOST: most pairs of a job; MUTE: the middle of the seven-bit say field, which pack() writes.
enum { MINB = 4, LANES = 16, NH = 3, FAR = 100 * 256, MOST = 4000, MUTE = 64 };

// The score columns that columns() computes for each alignment; NCOL is their number.
enum Col { TM3, TM8, G0, G12, G12N, GA, TB, NB, SAME, SAY, TM4, NP, NID, LOW, NCOL };

F16 I ld(const void* p) { return _mm512_load_si512(p); }

F16 I ldu(const void* p) { return _mm512_loadu_si512(p); }

F16 void st(void* p, I x) { _mm512_store_si512(p, x); }

F16 void stu(void* p, I x) { _mm512_storeu_si512(p, x); }

F16 I w16(int x) { return _mm512_set1_epi16(x); }  // x in all 32 words

F16 I mul(I a, I b) { return _mm512_mulhrs_epi16(a, b); }  // Q15 product: (a * b) >> 15, rounded

F16 I add(I a, I b) { return _mm512_add_epi16(a, b); }

F16 I sub(I a, I b) { return _mm512_sub_epi16(a, b); }

F16 I zero() { return _mm512_setzero_si512(); }

// Packs L residues into o. The inputs must be readable and o writable up to the next multiple of 16. The level is the
// distance of residues i - 2 and i + 2 in steps of `step` A from `from`, limited to 1..7 (4 within two residues of an
// end); pl under `low` sets the low-confidence bit; the say field is set to MUTE.
static inline void pack(const float* x, const float* y, const float* z, const uint8_t* aa, const uint8_t* pl, int low,
                        int L, float from, float step, Res* o) {
  const I lo = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
          hi = _mm512_add_epi32(lo, _mm512_set1_epi32(8)),
          io = _mm512_setr_epi32(-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13);
  auto q = [](const float* p) { return _mm512_cvtps_epi32(_mm512_loadu_ps(p) * bc(256.f)); };
  auto u = [](const uint8_t* p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)); };
  for (int i = 0; i < L; i += 16) {
    // in: the residues that have both i - 2 and i + 2
    const __mmask16 in =
        _mm512_cmplt_epu32_mask(_mm512_add_epi32(io, _mm512_set1_epi32(i)), _mm512_set1_epi32(std::max(L - 4, 0)));
    auto d = [&](const float* p) {
      const V t = _mm512_maskz_loadu_ps(in, p + i + 2) - _mm512_maskz_loadu_ps(in, p + i - 2);
      return t * t;
    };
    const V r = sup::vmin(sup::vmax((_mm512_sqrt_ps(d(x) + d(y) + d(z)) - bc(from)) * bc(1 / step), bc(1)), bc(7));
    const I k = _mm512_mask_set1_epi32(_mm512_set1_epi32(MUTE << 8),
                                       _mm512_cmplt_epu32_mask(u(pl + i), _mm512_set1_epi32(low)), (128 + MUTE) << 8);
    const I c = _mm512_ternarylogic_epi32(_mm512_mask_cvtps_epi32(_mm512_set1_epi32(4), in, r),
                                          _mm512_slli_epi32(u(aa + i), 3), k, 0xfe);
    // Dwords x | y << 16 and z | c << 16, interleaved into records of eight bytes.
    const I xy = _mm512_mask_blend_epi16(0xaaaaaaaa, q(x + i), _mm512_slli_epi32(q(y + i), 16)),
            zc = _mm512_mask_blend_epi16(0xaaaaaaaa, q(z + i), _mm512_slli_epi32(c, 16));
    stu(o + i, _mm512_permutex2var_epi32(xy, lo, zc));
    stu(o + i + 8, _mm512_permutex2var_epi32(xy, hi, zc));
  }
}

// Sixteen poses, one per dword lane: q[0..8] the rotation x 2^15, row by row, q[9..11] the shift in 1/256 A; each
// number stands in both words of its dword.
struct alignas(64) Pose {
  I q[12];
};

// Moments of sixteen alignments, one per dword lane: m[0..8] the products b a, m[9..11] the sum of a, m[12..14] that of
// b, m[15] the sum of the weights.
struct alignas(64) Sums {
  I m[16];
};
#if SS_NARROW  // the tables in the form that fit16_v3.h reads
// A table of 64 words as low and high bytes in four quarters of 16 entries, each quarter copied to both halves of 32
// bytes and stored XORed with the next quarter (the last as it is). set() returns true if every entry from index 16 on
// is under 256.
struct alignas(32) Bytes {
  uint8_t lo[4][32], hi[4][32];

  bool set(const int16_t* t) {
    int up = 0;  // high bytes met from entry 16 on
    for (int k = 0; k < 128; k++) {
      const int i = k / 32 * 16 + k % 16, x = t[i] ^ (i < 48 ? t[i + 16] : 0);
      lo[k / 32][k % 32] = x;
      hi[k / 32][k % 32] = x >> 8;
      up |= i > 15 ? t[i] >> 8 : 0;
    }
    return !up;
  }
};

// A table of weights by two levels (8 u + v) in compact form. Levels with any weight are numbered 0..n-1; row[] of the
// higher level (a triangular offset) plus col[] of the lower one is the index of the weight in lo, hi (its bytes); 128
// marks a level without weight. set() returns true if the table is symmetric and uses at most five levels.
struct alignas(32) Span {
  uint8_t row[32], col[32], lo[32], hi[32];

  bool set(const int16_t* t) {
    int n = 0, odd = 0;
    memset(this, 0, sizeof *this);
    for (int u = 0; u < 8; u++) {
      int any = 0;
      for (int v = 0; v < 8; v++) any |= t[8 * u + v], odd |= t[8 * u + v] ^ t[8 * v + u];
      col[u] = any ? n : 128;
      row[u] = any ? n * (n + 1) / 2 : 128;
      n += !!any;
    }
    for (int u = 0; u < 8 && n < 6; u++)
      for (int v = 0; v <= u; v++)
        if (const int i = row[u] + col[v]; i < 16) lo[i] = t[8 * u + v], hi[i] = t[8 * u + v] >> 8;
    for (uint8_t* x : {row, col, lo, hi}) memcpy(x + 16, x, 16);
    return n < 6 && !odd;
  }
};
#ifdef S128_SSE2
// The tables of fit16_sse2.h. score, weight: by the indices i + 64 j of two pairs, the sum of their scores and both
// weights. A pair has a vector u from near, by its distance, and a vector v from even (low half; by the changes f + 64 g
// of the residual vector) and kind (high half; by the labels). Words 0, 1, 2, 4, 5 are multiplied, u being held four
// times: G0, G12, the term for GA, TB, SAME. Words 3, 6, 7 are summed: TM8, TM3, TM4 in u and G12N, NB, NID in v. An
// entry of kind begins with twice the weight for GA in word 2.
struct alignas(64) Quick {
  uint16_t near[256][8], kind[128][16], even[4096][4], score[4096];
  uint32_t weight[4096];
};
#endif
#endif
// Settings and tables of a fit. prep() fills the distance tables, kinds() (after prep()) the kinds; ready() is called
// once pw is set.
struct Par {
  float d0 = 4;  // scale of the search score, in A
  // steps: weighted fits; most: steps of an alignment that are searched (32 at most); look: steps on which a pose is
  // evaluated; starts: 1 (all pairs) or NH.
  int steps = 2, most = 32, look = 16, starts = NH;
  // Tables of 64 entries by binned squared distance, see prep().
  alignas(64) int16_t tw[64], ts[64], t3[64], t8[64], tg[64], t1[64];
  alignas(64) int16_t pw[2][64] = {};  // by levels 8 a + b, x 2^15: [0] for GA, [1] for TB and NB

  // Alignments are sorted by their number of steps into kinds, and a batch holds one kind, so that the result of a fit
  // depends on its own alignment alone. KINDS: room for kinds; FEW: top of the first kind where there are several
  // starts.
  enum { KINDS = 40, FEW = 7 };

  // top: most steps of the kind; u: distance from one searched step to the next, x 2^16; by: every so many of the
  // searched steps are evaluated.
  struct Kind {
    int top, u, by;
  } kind[KINDS];

  uint8_t of[MOST / 2 + 2];  // kind by number of steps
  int slack;  // constant that absent() adds to G12N

  // Fills kind, of and slack. grow: ratio of the top of one kind to the next beyond `most`, in 1/256; more: the slack,
  // in units of tg[0] >> 6.
  void kinds(int grow, float more) {
    int n = 0;
    slack = lrintf(more * (tg[0] >> 6));
    for (int t = 0; t <= MOST / 2; n++) {
      // Tops: FEW, then multiples of look up to most (with one start: most at once), then growing by grow / 256; the
      // last kind reaches MOST / 2.
      const int top = t <= FEW && starts > 1 ? FEW
                      : t <= most            ? starts > 1 ? std::min(most, (t + look - 1) / look * look) : most
                      : n == KINDS - 1       ? MOST / 2
                                             : std::min<int>(MOST / 2, (t - 1) * grow + 255 >> 8);
      kind[n] = {top, top > most ? (top << 16) / most : 1 << 16, (std::min(top, most) + look - 1) / look};
      for (; t <= top; t++) of[t] = n;
    }
    of[MOST / 2 + 1] = n - 1;
  }

  const Kind& kind_of(int n) const { return kind[of[std::min(n + 1 >> 1, MOST / 2 + 1)]]; }  // n: pairs, as Job::n

  // Fills the tables. tw (weight, x 1000), ts (score at d0, x 500) and t3 (scale 3 A, x 500) have bins of 2 A^2, t8
  // (scale 8 A, x 500) bins of 8 A^2; tg (scale 2 A) and t1 (scale 1 A) are x 32767. The last entry of each is 0.
  void prep() {
    for (int k = 0; k < 64; k++) {
      const float d = 2 * k + 1, t = 1 / (1 + d / (d0 * d0));  // d: the middle of a bin of 2 A^2
      tw[k] = lrintf(1000 * t * t);
      ts[k] = lrintf(500 * t);
      t3[k] = lrintf(500 * 9 / (9 + d));
      t8[k] = lrintf(500 * 64 / (64 + 4 * d));
      tg[k] = lrintf(32767 * 4 / (4 + (k + .25f)));
      t1[k] = lrintf(32767 / (1 + 0.5f * k));
    }
    tw[63] = ts[63] = t3[63] = t8[63] = tg[63] = t1[63] = 0;
  }
#if SS_NARROW
  Bytes bw, bs, b3, b8, bg, b1;
  Span span[2];
#ifdef S128_SSE2
  const Quick* quick;  // shared by the copies of a Par

  void fill(Quick& T) {
    auto put = [](uint16_t* o, std::initializer_list<int> x) { std::copy(x.begin(), x.end(), o); };
    for (int i = 0; i < 256; i++) {
      const int s = ts[std::min(i, 63)], t = t3[std::min(i, 63)];
      put(T.near[i], {4 * s, 4 * s, 4 * t, t8[i >> 2], 4 * t, 4 * t, t, s});
    }
    for (int i = 0; i < 128; i++) {
      const int c = 8 * (i & 7) + (i >> 4), like = !(i & 8);
      put(T.kind[i], {0, 0, 2 * pw[0][c], 0, 0, 0, 0, 0, pw[1][c], like << 15, pw[1][c] >> 6, like});
    }
    for (int i = 0; i < 4096; i++) {
      const int f = i & 63, g = i >> 6;
      put(T.even[i], {t1[f], tg[g], tg[g], tg[g] >> 6});
      T.score[i] = ts[f] + ts[g];
      T.weight[i] = tw[f] | tw[g] << 16;
    }
    quick = &T;
  }
#endif

  // Makes the byte forms, once pw is set. False: the tables do not have the shape that these forms need.
  bool ready() {
#ifdef S128_SSE2
    fill(*(Quick*)aligned_alloc(64, sizeof(Quick)));
#endif
    bg.set(tg);
    b1.set(t1);
    return bw.set(tw) & bs.set(ts) & b3.set(t3) & b8.set(t8) & span[0].set(pw[0]) & span[1].set(pw[1]);
  }
#else
  bool ready() { return true; }
#endif
};
#if !SS_NARROW
// The poses for 1 or 3 sets of moments are made by begin() and end(): begin() ends in a long dependency chain, beside
// which other work can run. Root holds the three results of sup::root; start h has v[h], v[3 + h], v[6 + h].
union Root {
  sup::V3 k[3];
  V v[9];
};

// Converts n (1 or 3) sets of integer moments to floats, opens the fits in t and solves for their roots.
static __attribute__((noipa)) void begin(const Sums* m, int n, sup::Half* t, Root& r) {
  for (int h = 0; h < n; h++, m++) {
    sup::Mom s;  // an integer weight k counts as k / 2^15
    for (int k = 0; k < 9; k++) s.ba[k] = _mm512_cvtepi32_ps(m->m[k]);
    for (int k = 0; k < 3; k++)
      s.a[k] = _mm512_cvtepi32_ps(m->m[9 + k]), s.b[k] = _mm512_cvtepi32_ps(m->m[12 + k]) * bc(1 / 32768.f);
    s.w = _mm512_cvtepi32_ps(m->m[15]) * bc(1 / 32768.f);
    sup::open(s, t[h]);
  }
  if (n == 1) {
    sup::root<V>(t->n2, t->det, t->c2, r.v[0], r.v[3], r.v[6]);
    return;
  }
  sup::root<sup::V3>({t->n2, t[1].n2, t[2].n2}, {t->det, t[1].det, t[2].det}, {t->c2, t[1].c2, t[2].c2}, r.k[0], r.k[1],
                     r.k[2]);
}

// Completes the n fits and stores them as poses; the entries of a rotation are limited in magnitude to 32767.
static __attribute__((noipa)) void end(Pose* o, int n, const sup::Half* t, const Root& r) {
  // low word of a dword to both words
  const I twice = _mm512_set4_epi32(0x0d0c0d0c, 0x09080908, 0x05040504, 0x01000100);
  for (int h = 0; h < n; h++, o++) {
    sup::Xf16 x;
    sup::shut(t[h], r.v[h], r.v[3 + h], r.v[6 + h], x);
    for (int k = 0; k < 9; k++)
      o->q[k] = _mm512_shuffle_epi8(_mm512_cvtps_epi32(_mm512_range_ps(x.r[k] * bc(32768.f), bc(32767.f), 2)), twice);
    for (int k = 0; k < 3; k++) o->q[9 + k] = _mm512_shuffle_epi8(_mm512_cvtps_epi32(x.t[k]), twice);
  }
}
#endif
// A vector of differences for 32 pairs, in 1/256 A.
struct E {
  I x, y, z;
};

// Rotation of a plus shift minus b, modulo 2^16.
F16 E off(const Pose& h, I ax, I ay, I az, I bx, I by, I bz) {
  const I* q = h.q;
  return {add(add(mul(q[0], ax), mul(q[1], ay)), add(mul(q[2], az), sub(q[9], bx))),
          add(add(mul(q[3], ax), mul(q[4], ay)), add(mul(q[5], az), sub(q[10], by))),
          add(add(mul(q[6], ax), mul(q[7], ay)), add(mul(q[8], az), sub(q[11], bz)))};
}

// The same from memory: the planes x, y, z of a and of b lie l bytes apart.
F16 E off(const Pose& h, const char* a, const char* b, long l) {
  return off(h, ld(a), ld(a + l), ld(a + 2 * l), ld(b), ld(b + l), ld(b + 2 * l));
}

// Squared length in halves of A^2, saturated. The sum of the first two squares passes a word only if both differences
// are 128 A.
F16 I sq(const E& e) { return _mm512_adds_epu16(add(mul(e.x, e.x), mul(e.y, e.y)), mul(e.z, e.z)); }

// Table index of a squared length: s >> SH, 63 at most.
template <int SH> F16 I at(I s) { return _mm512_srli_epi16(_mm512_min_epu16(s, w16((64 << SH) - 1)), SH); }

// Looks up 32 word indices in a table of 64 words.
F16 I look(const int16_t* t, I i) { return _mm512_permutex2var_epi16(ld(t), i, ld(t + 32)); }

// Sets the steps that are searched: w.at[0 .. w.ns), as byte offsets (512 bytes a step). Those before index lo lie in
// the first half of every alignment of the batch, those from hi on in the second half of all.
template <class W> F16 void searched(const Par& P, const Par::Kind& kind, W& w, int& lo, int& hi) {
  const int u = kind.u;
  const I n = ld(w.n), least = _mm512_set1_epi32(_mm512_reduce_min_epi32(n)),
          most = _mm512_set1_epi32(_mm512_reduce_max_epi32(n));
  int s = lo = hi = 0;
  auto over = [](I a, I b) { return __builtin_popcount(_cvtmask16_u32(_mm512_cmpgt_epi32_mask(a, b))); };
  for (int i = 0; i < 32; i += 16) {
    const I t = _mm512_srli_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                                                                        10, 11, 12, 13, 14, 15),
                                                                      _mm512_set1_epi32(u)),
                                                   _mm512_set1_epi32(i * u + (u >> 1))),
                                  16),
            // t: step number; mid < n: it lies in the first half
            mid = _mm512_add_epi32(_mm512_slli_epi32(t, 2), _mm512_set1_epi32(2));
    stu(w.at + i, _mm512_slli_epi32(t, 9));
    s += over(_mm512_set1_epi32(w.steps), t);
    lo += over(least, mid);
    hi += over(most, mid);
  }
  w.ns = s = std::min(s, P.most);
  lo = std::min(lo, s);
  hi = std::min(hi, s);
}

// Correction of G12N for each lane. The places behind the end of an alignment, but for the first, were counted and are
// taken off; the pairs of blocks too short to be read (len - n) and P.slack are added. Unit: P.tg[0] >> 6 a place.
F16 I absent(const Par& P, I len, I n, int steps) {
  const I behind = _mm512_max_epi32(_mm512_sub_epi32(_mm512_set1_epi32(2 * steps - 1), n), zero());
  return _mm512_add_epi32(
      _mm512_mullo_epi32(_mm512_sub_epi32(_mm512_sub_epi32(len, n), behind), _mm512_set1_epi32(P.tg[0] >> 6)),
      _mm512_set1_epi32(P.slack));
}

#if SS_NARROW
#include "fit16_v3.h"
#else
// WIN: cell words of a window (16 groups x 16 rows x 2 chains); ODD: uint16 slots of a window's list of odd cells;
// MANY: blocks that fit in two vectors (three words each).
enum { WIN = 512, ODD = 288, MANY = 21 };

enum { WAY = 4 };  // binary searches interleaved in plan()

// What a batch reads. A cell is eight consecutive pairs (a group) of an alignment in one chain: they lie on the
// diagonal of the block that holds the first of them and, from some pair on, on that of the next block. A 64-bit word
// per cell: mask of the pairs on the second diagonal | step to that diagonal in residues << 8 | byte address << 16.
// Order: by group, then i, chain, x for job 4 x + i, which a plan numbers as row 4 i + x. Cells that do not fit this
// form are listed in `odd`, by windows of 16 groups.
struct alignas(64) Plan {
  I n, last;  // n: pairs read per job; last: first pair of last group + 1
  uint64_t at[2 * LANES];  // (address of a chain's rows - 8) << 16, in cell order
  const Res* mid[2][LANES];  // middle residue of the middle block in A, B, by row
  const Job* job;  // the sixteen jobs
  uint64_t* cell = nullptr;  // WIN words per window
  uint16_t *tab = nullptr, *odd;  // tab: block tables, see plan(); odd: ODD slots per window
  uint32_t* from;  // 16 per window: where each row's part of tab begins
  // steps: steps of the longest job; per: words per array in tab; end: number of the last window; wins, room: capacity
  // of cell and of tab.
  int steps, per, end, wins = 0, room = 0;
};

// Builds the plan of the sixteen jobs job[0..15]: for each row a table of its blocks of at least MINB pairs (shorter
// ones are skipped), then for every group the block of its first pair and the cell words of both chains. The buffers of
// p grow as needed and stay for the next call.
static __attribute__((noinline)) void plan(const Job* job, Plan& p) {
  p.job = job;
  // The largest nb and n of the jobs: a Job has 32 bytes, two per vector, and these are its last two dwords.
  I big = ldu(job);
  for (int j = 2; j < LANES; j += 2) big = _mm512_max_epi32(big, ldu(job + j));
  const uint64_t both =
      _mm_extract_epi64(_mm_max_epi32(_mm512_extracti32x4_epi32(big, 1), _mm512_extracti32x4_epi32(big, 3)), 1);
  const int most = both;
  const long per = p.per = most + 64 & ~31;
  const int end = p.end = (both >> 32) + 1 >> 7;  // a window holds 128 pairs
  int more = end || most > MANY;  // 1: several windows, or more than MANY blocks
  if (per > p.room) {
    free(p.tab);
    p.room = 2 * per;
    p.tab = (uint16_t*)aligned_alloc(64, 2 * 48 * p.room);
  }
  if (end >= p.wins) {
    free(p.cell);
    p.wins = 2 * end + 2;
    p.cell = (uint64_t*)aligned_alloc(64, p.wins * (8 * WIN + 2 * ODD + 64));
    p.odd = (uint16_t*)(p.cell + WIN * p.wins);
    p.from = (uint32_t*)(p.odd + ODD * p.wins);
  }
  // The addresses of the chains, less one Res because the places of groups below are counted from 1, in cell order.
  for (int c = 0; c < 4; c += 2) {
    const I ab = _mm512_setr_epi64(0, 8, 1, 9, 4, 12, 5, 13),
            x = _mm512_permutex2var_epi64(ldu(job + c), ab, ldu(job + c + 4)),
            y = _mm512_permutex2var_epi64(ldu(job + c + 8), ab, ldu(job + c + 12));
    for (int k = 0; k < 2; k++)
      st(p.at + 8 * (c + k),
         _mm512_slli_epi64(
             _mm512_sub_epi64(_mm512_permutex2var_epi64(x,
                                                        _mm512_setr_epi64(4 * k, 4 * k + 1, 4 * k + 8, 4 * k + 9,
                                                                          4 * k + 2, 4 * k + 3, 4 * k + 10, 4 * k + 11),
                                                        y),
                              _mm512_set1_epi64(8)),
             16));
  }
  // third: picks the lengths of up to MANY blocks out of two vectors of (a, b, n); low, top, four serve the running
  // sums.
  const I z = zero(), one = w16(1),
          third = _mm512_set_epi16(63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 62, 59, 56, 53, 50, 47, 44, 41, 38, 35,
                                   32, 29, 26, 23, 20, 17, 14, 11, 8, 5, 2),
          low = _mm512_set1_epi64(0xf000b00070003),
          top = _mm512_set4_epi32(0x0f0e0f0e, 0x0f0e0f0e, 0x07060706, 0x07060706);
  I len = z, half, four = _mm512_set1_epi64(0x1000100010001);
#ifdef __AVX512F__
  asm("" : "+v"(four));  // empty asm: the compiler takes the value as unknown
#endif
  uint16_t* t = p.tab;
  __mmask32 lane = 3;
  // For each row three arrays of `per` words over its blocks of at least MINB pairs, in order: the number of the first
  // pair; the diagonal (residue position less pair number) in A; in B. 0x7fff ends the first array.
  for (long j = 0; j < LANES; j++, t += 3 * per, lane = _kshiftli_mask32(lane, 2)) {
    const Job& q = *(const Job*)((const char*)job + (136 * j & 480));  // row j = 4 i + x is job 4 x + i
    const B3* b = q.blk;
    const B3& mid = b[q.nb >> 1];
    const unsigned h = mid.n >> 1;
    p.mid[0][j] = q.a + mid.a + h;
    p.mid[1][j] = q.b + mid.b + h;
    I s = z;
    uint16_t* o = t;
    // MANY blocks a round; between rounds s holds the total so far in all words.
    for (int left = q.nb;; b += MANY, s = _mm512_permutexvar_epi16(w16(31), s)) {
      const uint64_t k = _bzhi_u64(~0ull, 3 * std::min<int>(left, MANY));
      const I x = _mm512_maskz_loadu_epi16(k, b), y = _mm512_maskz_loadu_epi16(k >> 32, (const char*)b + 64);
      const I n = _mm512_permutex2var_epi16(x, third, y);
      const __mmask32 m = _mm512_cmpge_epu16_mask(n, w16(MINB));
      // Running sums of the lengths: a 64-bit product with 0x0001000100010001 gives them within each four words; the
      // totals of the fours before are summed in the same way and added.
      const I l = _mm512_maskz_mov_epi16(m, n), u = _mm512_mullo_epi64(l, four),
              c = _mm512_mullo_epi64(add(_mm512_maskz_permutexvar_epi16(0xffff7310, low, u),
                                         _mm512_maskz_permutexvar_epi16(0x73100000, add(low, w16(16)), u)),
                                     four);
      s = add(add(u, s), _mm512_shuffle_epi8(c, top));
      const I f = sub(s, l);  // first pair of each block
      stu(o, _mm512_mask_compress_epi16(w16(0x7fff), m, f));
      stu(o + per, _mm512_maskz_compress_epi16(m, sub(_mm512_permutex2var_epi16(x, sub(third, w16(2)), y), f)));
      stu(o + 2 * per, _mm512_maskz_compress_epi16(m, sub(_mm512_permutex2var_epi16(x, sub(third, one), y), f)));
      asm("" : "+r"(more));
      if (__builtin_expect(!more, 1)) break;
      o += __builtin_popcount(m);
      if ((left -= MANY) <= 0) {
        stu(o + 1, w16(0x7fff));
        break;
      }
    }
    len = _mm512_mask_permutexvar_epi16(len, lane, w16(31), s);  // pairs read, in both words of dword j
    if (j == 7) half = len;
  }
  // Two rows at once: word lane 16 q + 8 r + i has group 8 q + i of row j + 2 r. The block of a group's first pair is
  // found by binary search in an implicit tree over 32 table entries: `up` orders its four upper levels, `down` the
  // leaves.
  const I row = _mm512_maskz_mov_epi16(0xff00ff00, one),
          grp = _mm512_set_epi16(15, 14, 13, 12, 11, 10, 9, 8, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 7,
                                 6, 5, 4, 3, 2, 1, 0),
          up = _mm512_set_epi16(62, 58, 54, 50, 46, 42, 38, 34, 30, 26, 22, 18, 14, 10, 6, 2, 60, 52, 44, 36, 28, 20,
                                12, 4, 56, 40, 24, 8, 48, 16, 0, 0),
          down = _mm512_set_epi16(63, 61, 59, 57, 55, 53, 51, 49, 47, 45, 43, 41, 39, 37, 35, 33, 31, 29, 27, 25, 23,
                                  21, 19, 17, 15, 13, 11, 9, 7, 5, 3, 1),
          root = add(row, w16(2));
  // In window 0 every row begins at the head of its table.
  st(p.from, _mm512_mullo_epi32(_mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45),
                                _mm512_set1_epi32(per)));
  for (int w = 0; w <= end; w++) {
    const I g8 = add(_mm512_slli_epi16(add(grp, w16(16 * w)), 3), one);  // first pair of each group, + 1
    I id = add(grp, _mm512_slli_epi16(row, 5)), pick = _mm512_slli_epi16(row, 2), last;
    uint16_t *odd = p.odd + ODD * w, *o = odd + 1;
    uint32_t* from = p.from + 16 * w;
    uint64_t* cell = p.cell + WIN * w;
    t = p.tab;
    more = w < end;
    I U[8], G[8];
    // The searches, WAY at a time. Groups behind the last one of a row repeat it.
#pragma GCC unroll 1
    for (int j0 = 0; j0 < LANES; j0 += 2 * WAY, pick = add(pick, w16(4 * WAY))) {
      p.last = last = _mm512_ternarylogic_epi32(_mm512_subs_epu16(j0 ? len : half, one), w16(7), one, 0xba);
      I g[WAY], u[WAY], a[WAY], b[WAY];
#pragma GCC unroll 4
      for (int k = 0; k < WAY; k++) {
        const int j = (k & 1) + 2 * (k & ~1);
        const I s0 = ldu(t + from[j0 + j]), s1 = ldu(t + from[j0 + j + 2]);
        g[k] = _mm512_min_epu16(g8, _mm512_permutexvar_epi16(add(pick, w16(2 * j)), last));
        u[k] = root;
        a[k] = _mm512_permutex2var_epi16(s0, up, s1);
        b[k] = _mm512_permutex2var_epi16(s0, down, s1);
      }
      // Each level shifts in a 1 where the entry begins at or before the first pair; u ends as the index of the block.
#pragma GCC unroll 5
      for (int h = 0; h < 5; h++)
#pragma GCC unroll 4
        for (int k = 0; k < WAY; k++)
          u[k] = _mm512_shldi_epi16(u[k], sub(_mm512_permutexvar_epi16(u[k], h < 4 ? a[k] : b[k]), g[k]), 1);
#pragma GCC unroll 4
      for (int k = 0; k < WAY; k++) U[j0 / 2 + k] = u[k], G[j0 / 2 + k] = g[k];
    }
    // The cell words, four rows a round.
#pragma GCC unroll 1
    for (int j0 = 0; j0 < LANES; j0 += 4, cell += 8, id = add(id, w16(64))) {
      const uint16_t *t0[2], *t1[2];
      I s0[2], s1[2], g[2], u[2], x[2][2], y[2][2];
      for (int k = 0; k < 2; k++) {
        t0[k] = t + from[j0 + k];
        t1[k] = t + from[j0 + k + 2];
        s0[k] = ldu(t0[k]);
        s1[k] = ldu(t1[k]);
        g[k] = G[j0 / 2 + k];
        u[k] = U[j0 / 2 + k];
      }
#pragma GCC unroll 4
      for (int k = 0; k < 2; k++) {
        const int j = j0 + k;
        // v: the next block; r: the pairs of the cell before it begins, less one; in: it begins within the cell.
        const I v = add(u[k], one), r = sub(_mm512_permutex2var_epi16(s0[k], v, s1[k]), g[k]);
        const __mmask32 in = _mm512_cmplt_epu16_mask(r, w16(7));
        I any = z;
        // h: chain A, B. A cell on a single diagonal has an empty mask, and its step takes the second read to a
        // multiple of eight residues, so that it reads a whole cache line.
        for (int h = 0; h < 2; h++) {
          const I d0 = ldu(t0[k] + (h + 1) * per), d1 = ldu(t1[k] + (h + 1) * per),
                  d = _mm512_permutex2var_epi16(d0, u[k], d1), f = _mm512_permutex2var_epi16(d0, v, d1), nd = sub(z, d);
          const __mmask32 on = _mm512_mask_cmpneq_epi16_mask(in, d, f);
          // e: the step; lo: mask | step << 8; hi: byte offset of the first pair, + 8.
          const I e = _mm512_mask_add_epi16(_mm512_and_si512(nd, w16(7)), on, f, nd),
                  lo = _mm512_shldi_epi16(e, _mm512_maskz_sllv_epi16(on, w16(0xfe00), r), 8), far = add(d, g[k]),
                  hi = _mm512_slli_epi16(far, 3);
          x[h][k] = _mm512_unpacklo_epi16(lo, hi);
          y[h][k] = _mm512_unpackhi_epi16(lo, hi);
          any = _mm512_ternarylogic_epi32(any, e, _mm512_srli_epi16(far, 5), 0xfe);
        }
        // Odd: a third block begins within the cell, a step does not fit a byte, a position does not fit 13 bits, or the
        // block is among the last two of the 32 entries, beyond which the test for a third block can't look.
        // The entry of the list is u << 8 | group + 16 * row.
        const __mmask32 m =
            _mm512_cmplt_epu16_mask(sub(_mm512_permutex2var_epi16(s0[k], add(v, one), s1[k]), g[k]), w16(7)) |
            _mm512_test_epi16_mask(any, w16(0xff00)) |
            _mm512_cmpge_epu16_mask(_mm512_and_si512(u[k], w16(31)), w16(30));
        stu(o, _mm512_maskz_compress_epi16(m, add(_mm512_slli_epi16(u[k], 8), add(id, w16(16 * k)))));
        o += __builtin_popcount(m);
        asm("" : "+r"(more));
        // For the next window, each row's start in tab moves on to the last block that begins at or before its first
        // pair.
        if (__builtin_expect(more, 0)) {
          const I nx = w16(128 * (w + 1));
          from[j + 16] = from[j] + __builtin_popcount(_mm512_cmple_epu16_mask(ldu(t0[k] + 1), nx));
          from[j + 18] = from[j + 2] + __builtin_popcount(_mm512_cmple_epu16_mask(ldu(t1[k] + 1), nx));
        }
      }
      const I at = ld(p.at + 2 * j0);
      // Transposition into the cell order stated at Plan; the addresses of the chains are added.
      auto put = [&](uint64_t* c, I q) {
        st(c, _mm512_add_epi64(_mm512_unpacklo_epi32(q, z), at));
        st(c + 32, _mm512_add_epi64(_mm512_unpackhi_epi32(q, z), at));
      };
      auto both = [&](uint64_t* c, I q, I r) {
        put(c, _mm512_shuffle_i64x2(q, r, 0x44));
        put(c + 256, _mm512_shuffle_i64x2(q, r, 0xee));
      };
      auto four = [&](uint64_t* c, I(*q)[2]) {
        both(c, _mm512_unpacklo_epi32(q[0][0], q[0][1]), _mm512_unpacklo_epi32(q[1][0], q[1][1]));
        both(c + 64, _mm512_unpackhi_epi32(q[0][0], q[0][1]), _mm512_unpackhi_epi32(q[1][0], q[1][1]));
      };
      four(cell, x);
      four(cell + 128, y);
    }
    *odd = o - odd - 1;  // the list begins with its length
  }
  // Back in the order of the jobs; each dword holds the count in both words.
  p.n = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15), len);
  p.steps = (_mm512_reduce_max_epu32(len) >> 16) + 1 >> 1;  // two pairs a step
}

// Prefetches the residue rows that the next batch will read, a few cache lines per call: fore() runs forward from the
// first pair of each row, aft() backward from the last. With more == false both calls do nothing.
struct Feed {
  const uint64_t *on, *end, *back, *last;  // cell words still to serve: fore() on..end, aft() back..last
  long ahead, behind;  // 128-byte strides prefetched per call of fore() and of aft()

  Feed(const Plan& p, bool more)
      : on(p.cell),
        end(on + (more ? 32 : 0)),
        back(on + WIN * p.end + 480),
        last(back + (more ? 32 : 0)),
        ahead(p.steps + 24 >> 4),
        behind(p.steps + 16 >> 4) {}

  // Takes one cell word of the first group and prefetches forward from the address in its bits 16 and up.
  __attribute__((always_inline)) void fore() {
    if (on == end) return;
    const char* a = (const char*)(*on++ >> 16);
    long k = ahead;
#pragma GCC unroll 1
    do _mm_prefetch(a, _MM_HINT_T0), _mm_prefetch(a + 64, _MM_HINT_T0), a += 128;
    while (--k);
  }

  // Takes one cell word of the last group, adds its diagonal step (bits 8..15, in residues of 8 bytes) to the address,
  // and prefetches backward from there.
  __attribute__((always_inline)) void aft() {
    if (back >= last) return;
    const char* a = (const char*)(*back >> 16) + 8 * (*back >> 8 & 255);
    back++;
    long k = behind;
#pragma GCC unroll 1
    do _mm_prefetch(a + 63, _MM_HINT_T0), _mm_prefetch(a - 1, _MM_HINT_T0), a -= 128;
    while (--k);
  }
};

// Assembles the odd cells of window w (cells that one word cannot describe): the eight pairs of each are merged from
// three block diagonals into `spare`, for both chains, and the cell words are pointed at these copies.
static __attribute__((noinline)) void mend(const Plan& p, long w, Res* spare) {
  const uint16_t *o = p.odd + ODD * w, *tab = p.tab;
  const uint32_t* from = p.from + 16 * w;
  const long per = p.per;
  uint64_t* cell = p.cell + WIN * w;
  for (const uint16_t* end = o + *o; o++ < end; spare += 16) {
    const unsigned long id = *o, j = id >> 4 & 15,
                        g = std::min<unsigned>(8 * (id & 15) + 128 * w + 1, ((const uint16_t*)&p.last)[2 * j]),
                        e = j + (j & 12);
    const uint16_t* t = tab + from[j] + (id >> 8 & 31);
    const __m128i at = _mm_add_epi16(_mm_set1_epi16(g), _mm_setr_epi16(-1, 0, 1, 2, 3, 4, 5, 6));
    const __mmask8 k1 = _mm_cmpge_epu16_mask(at, _mm_set1_epi16(t[1])),
                   k2 = _mm_cmpge_epu16_mask(at, _mm_set1_epi16(t[2]));
    uint64_t* c = cell + 32 * (id & 15) + e;
    for (int k = 0; k < 2; k++) {
      const Res* x = (const Res*)(p.at[e + 4 * k] >> 16) + g;
      t += per;
      st(spare + 8 * k, _mm512_mask_loadu_epi64(_mm512_mask_loadu_epi64(ldu(x + t[0]), k1, x + t[1]), k2, x + t[2]));
      c[4 * k] = (uint64_t)(spare + 8 * k) << 16;
    }
  }
}

// Sizes in bytes. STEP: one step, four planes of A then four of B; L: one plane; AB: offset of the planes of B; SPARE:
// room behind the steps for the assembled odd cells.
enum { STEP = 512, L = 64, AB = 256, SPARE = 1 << 15 };

// State and results of one batch of sixteen alignments, one alignment per lane; reused from batch to batch.
struct alignas(64) Work {
  Sums s[NH];  // moment sums: all pairs, first half, second half
  Pose h[NH];  // superpositions from the sums; h[0] ends as the result
  float f[NCOL][LANES];  // result columns (enum Col) by lane
  I mid[8];  // per chain: x, y, z of the middle pair, then the pad value of x
  sup::Half half[NH];
  Root root;
  int n[LANES], len[LANES], at[32];  // n: pairs read; len: Job::n; at: byte offsets of searched steps
  char* a = nullptr;  // transposed steps, STEP bytes each, then SPARE bytes
  Plan plan;  // read plan of this batch, then of the next one
  size_t cap = 0;  // bytes of a, without SPARE
  int steps, ns;  // steps of the batch; entries used in at[]

  const char* step(int t) const { return a + t * STEP; }
};

// Transposes 16 cells of one chain into 4 steps of 4 planes (x, y, z, label), coordinates relative to the middle pair
// m[0..2]. in[s] masks the pairs that exist; absent ones get x = m[3] and zeros elsewhere. Pipelined: the cells at
// `cell` are read and half transposed into v while v of the previous call is finished and stored at p.
F16 void turn(I* v, const uint64_t* cell, char* p, const I* m, const __mmask32* in) {
  // lo, hi: word permutations that interleave two cells, for the lower and the upper four pairs of each. up: gathers
  // the label plane.
  I lo = _mm512_set_epi16(47, 43, 46, 42, 45, 41, 44, 40, 39, 35, 38, 34, 37, 33, 36, 32, 15, 11, 14, 10, 13, 9, 12, 8,
                          7, 3, 6, 2, 5, 1, 4, 0),
    hi = add(lo, w16(16)),
    up = _mm512_set_epi16(63, 62, 61, 60, 31, 30, 29, 28, 55, 54, 53, 52, 23, 22, 21, 20, 47, 46, 45, 44, 15, 14, 13,
                          12, 39, 38, 37, 36, 7, 6, 5, 4);
#ifdef __AVX512F__
  asm("" : "+v"(lo), "+v"(hi));
#endif
  const I mid[4] = {m[0], m[1], m[2], m[3]};
  long sh = 16;
  asm("" : "+r"(sh));
  // Reads the eight residues of a cell: from the address in bits 16 and up, and for the pairs set in the low mask byte
  // from the next diagonal, bits 8..15 residues further on.
  auto get = [&](uint64_t q) {
    const uint64_t at = q >> sh;
    return _mm512_mask_loadu_epi64(ldu((Res*)at), q, (Res*)at + (q >> 8 & 255));
  };
  I n[16];
#pragma GCC unroll 4
  for (int s = 0; s < 4; s++, p += STEP) {
    __m256i q = _mm256_load_si256((const __m256i*)(cell + 8 * s));
    SS_HOLDX(q);  // four cell words in one load, so narrow loads do not delay wide ones
    const __m128i q0 = _mm256_castsi256_si128(q), q1 = _mm256_extracti128_si256(q, 1);
    const I x = get(_mm_cvtsi128_si64(q0)), y = get(_mm_extract_epi64(q0, 1)), e = get(_mm_cvtsi128_si64(q1)),
            f = get(_mm_extract_epi64(q1, 1)), *o = v + 4 * s;
    const I a = _mm512_unpacklo_epi32(o[0], o[1]), b = _mm512_unpackhi_epi32(o[0], o[1]),
            c = _mm512_unpacklo_epi32(o[2], o[3]), d = _mm512_unpackhi_epi32(o[2], o[3]);
    const __mmask32 k = in[s];
    st(p, _mm512_mask_sub_epi16(mid[3], k, _mm512_unpacklo_epi64(a, c), mid[0]));
    st(p + L, _mm512_maskz_sub_epi16(k, _mm512_unpackhi_epi64(a, c), mid[1]));
    st(p + 2 * L, _mm512_maskz_sub_epi16(k, _mm512_unpacklo_epi64(b, d), mid[2]));
    st(p + 3 * L, _mm512_maskz_permutex2var_epi16(k, b, up, d));
    const I u0 = _mm512_permutex2var_epi16(x, lo, y), u8 = _mm512_permutex2var_epi16(x, hi, y),
            u4 = _mm512_permutex2var_epi16(e, lo, f), u12 = _mm512_permutex2var_epi16(e, hi, f);
    n[s] = _mm512_shuffle_i32x4(u0, u4, 0x88);
    n[s + 4] = _mm512_shuffle_i32x4(u0, u4, 0xdd);
    n[s + 8] = _mm512_shuffle_i32x4(u8, u12, 0x88);
    n[s + 12] = _mm512_shuffle_i32x4(u8, u12, 0xdd);
  }
#pragma GCC unroll 16
  for (int k = 0; k < 16; k++) v[k] = n[k];
}

// F16_M applies X to 0..15. With F16_Z it declares and zeroes the sixteen accumulators m0..m15 as separate variables;
// with F16_S it stores them in a Sums.
#define F16_M(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15)
#define F16_Z(k) m##k = zero(),

// Unweighted moment sums for a fit over the searched steps from .. to. Of each alignment only the pairs of its first
// half count, or with late = all ones those of its second half; n holds the pair counts of the lanes. Sums: m0..8
// products b*a, m9..11 sums of a, m12..14 sums of b, m15 the weight, which is 1024 per pair.
F16 void plain(const Work& w, int from, int to, I n, uint32_t late, Sums& o) {
  I F16_M(F16_Z)
  one = w16(1), k1 = w16(1024);
  const long l = L, ab = AB;
  for (int i = from; i < to; i++) {
    const char *a = w.a + w.at[i], *b = a + ab;
    const I c = ld(a + 3 * l);
    const __mmask32 k = _mm512_mask_test_epi16_mask(
        _cvtu32_mask32(_cvtmask32_u32(_mm512_cmpgt_epi16_mask(n, w16((w.at[i] >> 7) + 2))) ^ late), c, c);
    const I ax = _mm512_maskz_srai_epi16(k, ld(a), 5), ay = _mm512_maskz_srai_epi16(k, ld(a + l), 5),
            az = _mm512_maskz_srai_epi16(k, ld(a + 2 * l), 5), bx = _mm512_maskz_mov_epi16(k, ld(b)),
            by = _mm512_maskz_mov_epi16(k, ld(b + l)), bz = _mm512_maskz_mov_epi16(k, ld(b + 2 * l));
    dpwssd(m0, bx, ax);
    dpwssd(m1, bx, ay);
    dpwssd(m2, bx, az);
    dpwssd(m3, by, ax);
    dpwssd(m4, by, ay);
    dpwssd(m5, by, az);
    dpwssd(m6, bz, ax);
    dpwssd(m7, bz, ay);
    dpwssd(m8, bz, az);
    dpwssd(m12, bx, k1);
    dpwssd(m13, by, k1);
    dpwssd(m14, bz, k1);
    m9 = add(m9, ax);
    m10 = add(m10, ay);
    m11 = add(m11, az);
    m15 = _mm512_mask_add_epi16(m15, k, m15, one);
  }
  m9 = _mm512_madd_epi16(m9, one);
  m10 = _mm512_madd_epi16(m10, one);
  m11 = _mm512_madd_epi16(m11, one);
  m15 = _mm512_madd_epi16(m15, k1);
#define F16_S(k) o.m[k] = m##k;
  F16_M(F16_S)
}

// Score of superposition h per lane: the sum of table P.ts at the squared pair distance, over every by-th searched
// step.
F16 I judge(const Par& P, const Work& w, const Pose& h, int by) {
  const Pose q = h;
  I t = zero();
  const long l = L, ab = AB;
  for (int i = by >> 1; i < w.ns; i += by) {
    const char* a = w.a + w.at[i];
    t = add(t, look(P.ts, at<2>(sq(off(q, a, a + ab, l)))));
  }
  return _mm512_madd_epi16(t, w16(1));
}

// Weighted moment sums under superposition h over all searched steps, in the layout of plain(): the weight of a pair
// comes from table P.tw at its squared distance. Input to the next fit of the refinement.
F16 void again(const Par& P, const Work& w, const Pose& h, Sums& o, Feed& fd) {
  I F16_M(F16_Z)
  one = w16(1);
  const long l = L, ab = AB;
  for (int i = 0; i < w.ns; i++) {
    fd.aft();
    fd.aft();
    const char *a = w.a + w.at[i], *b = a + ab;
    asm("" : "+r"(a));
    I ax = ld(a), ay = ld(a + l), az = ld(a + 2 * l);
    const I bx = ld(b), by = ld(b + l), bz = ld(b + 2 * l);
    const Pose* hp = &h;
    asm("" : "+r"(hp));  // keep the pose in memory: the sums need the registers
    const I k = look(P.tw, at<2>(sq(off(*hp, ax, ay, az, bx, by, bz))));
    ax = mul(k, ax);
    ay = mul(k, ay);
    az = mul(k, az);
    dpwssd(m0, bx, ax);
    dpwssd(m1, bx, ay);
    dpwssd(m2, bx, az);
    dpwssd(m3, by, ax);
    dpwssd(m4, by, ay);
    dpwssd(m5, by, az);
    dpwssd(m6, bz, ax);
    dpwssd(m7, bz, ay);
    dpwssd(m8, bz, az);
    dpwssd(m12, bx, k);
    dpwssd(m13, by, k);
    dpwssd(m14, bz, k);
    m9 = add(m9, ax);
    m10 = add(m10, ay);
    m11 = add(m11, az);
    m15 = add(m15, k);
  }
  m9 = _mm512_madd_epi16(m9, one);
  m10 = _mm512_madd_epi16(m10, one);
  m11 = _mm512_madd_epi16(m11, one);
  m15 = _mm512_madd_epi16(m15, one);
  F16_M(F16_S)
}

// Fills w.f: the columns of enum Col as sums over all pairs under superposition h, in units of 1/500 (G12N and NB:
// 1/512; counts: 1).
F16 void columns(const Par& P, Work& w, const Pose& h, Feed& fd) {
  const long l = L, ab = AB;
  const I one = w16(1);
  I sum[NCOL];
  for (int c = 0; c < NCOL; c++) sum[c] = zero();
  E e = off(h, w.a, w.a + ab, l);
  I was = w16(-1);
  // Sums run in 16-bit words for 64 steps at a time and are then widened into 32-bit lanes.
  for (int t0 = 0; t0 < w.steps; t0 += 64) {
    I tm3 = zero(), tm4 = tm3, tm8 = tm3, g0 = tm3, g12 = tm3, gn = tm3, ga = tm3, tb = tm3, nb = tm3, same = tm3,
      cr = tm3, id = tm3, lw = tm3;
    for (int t = t0, end = std::min(w.steps, t0 + 64); t < end; t++) {
      fd.fore();
      const char *a = w.step(t), *an = w.step(t + 1);
      const Pose* hp = &h;
      asm("" : "+r"(hp));
      const E nx = off(*hp, an, an + ab, l);
      // f: squared change of the offset vector from a pair to the next pair of the same alignment.
      const I f = sq({sub(_mm512_shrdi_epi32(e.x, nx.x, 16), e.x), sub(_mm512_shrdi_epi32(e.y, nx.y, 16), e.y),
                      sub(_mm512_shrdi_epi32(e.z, nx.z, 16), e.z)});
      const I d = sq(e), i2 = at<2>(d), k3 = look(P.t3, i2), k4 = look(P.ts, i2);
      // u12 is looked up at f of this pair plus f of the pair before, by the identity |f + g|^2 + |f - g|^2 = 2 |f|^2 +
      // 2 |g|^2, where g of a pair is f of the pair before.
      const I u12 = look(P.tg, _mm512_min_epu16(_mm512_adds_epu16(f, _mm512_shrdi_epi32(was, f, 16)), w16(63))),
              u0 = look(P.t1, _mm512_min_epu16(f, w16(63)));
      tm3 = add(tm3, k3);
      tm4 = add(tm4, k4);
      tm8 = add(tm8, look(P.t8, at<4>(d)));
      g0 = add(g0, mul(k4, u0));
      g12 = add(g12, mul(k4, u12));
      gn = add(gn, _mm512_srli_epi16(u12, 6));
      const I ca = ld(a + 3 * l), cb = ld(a + ab + 3 * l),
              // index: level of A << 3 | level of B
              lv = _mm512_ternarylogic_epi32(w16(7), cb, _mm512_slli_epi16(ca, 3), 0xca), wb = look(P.pw[1], lv);
      ga = add(ga, mul(mul(k3, u12), look(P.pw[0], lv)));
      tb = add(tb, mul(k3, wb));
      nb = add(nb, _mm512_srli_epi16(wb, 6));
      // label bits 3..7 equal: same amino acid
      const __mmask32 eq = _mm512_testn_epi16_mask(_mm512_xor_si512(ca, cb), w16(0xf8));
      same = _mm512_mask_add_epi16(same, eq, same, k3);
      id = _mm512_mask_add_epi16(id, eq, id, one);
      cr = add(cr, add(_mm512_srli_epi16(ca, 8), _mm512_srli_epi16(cb, 8)));
      lw = add(lw, add(_mm512_srli_epi16(ca, 15), _mm512_srli_epi16(cb, 15)));
      was = f;
      e = nx;
    }
    dpwssd(sum[TM3], tm3, one);
    dpwssd(sum[TM4], tm4, one);
    dpwssd(sum[TM8], tm8, one);
    dpwssd(sum[G0], g0, one);
    dpwssd(sum[G12], g12, one);
    dpwssd(sum[G12N], gn, one);
    dpwssd(sum[GA], ga, one);
    dpwssd(sum[TB], tb, one);
    dpwssd(sum[NB], nb, one);
    dpwssd(sum[SAME], same, one);
    dpwssd(sum[SAY], cr, one);
    dpwssd(sum[NID], id, one);
    dpwssd(sum[LOW], lw, one);
  }
  sum[NP] = ld(w.n);
  // Empty places have equal (zero) labels and were counted as identical: subtract them.
  sum[NID] = _mm512_sub_epi32(_mm512_add_epi32(sum[NID], sum[NP]), _mm512_set1_epi32(2 * w.steps));
  // The high byte of a label carries the low-confidence flag as its bit 7: take it out of the SAY sum.
  sum[SAY] = _mm512_sub_epi32(sum[SAY], _mm512_slli_epi32(sum[LOW], 7));
  sum[G12N] = _mm512_add_epi32(sum[G12N], absent(P, ld(w.len), sum[NP], w.steps));
  for (int c = 0; c < NCOL; c++) _mm512_store_ps(w.f[c], _mm512_cvtepi32_ps(sum[c]));
}

// Runs the batch planned in w.plan: transposes its pairs, fits the starts, keeps the best start of each lane, refines
// it with weighted fits and, if cols, fills the columns. Leaves w.h[0] (poses relative to the middle pairs) and
// w.f[column][lane]. next: the jobs of the following batch, planned and prefetched here, or null. ask(0..3) is called
// at points where other memory requests can overlap the arithmetic.
template <class A>
static __attribute__((noinline)) void batch(const Par& P, Work& w, const Job* next, bool cols, A ask) {
  Plan& p = w.plan;
  const Par::Kind& kind = P.kind_of(p.job->n);
  const int T = w.steps = p.steps;
  for (int j = 0; j < LANES; j++) w.len[j] = p.job[j].n;
  if (STEP * (T + 4ul) > w.cap) {
    free(w.a);
    w.cap = std::max<size_t>(STEP * (2 * T + 4), 1 << 16);
    w.a = (char*)aligned_alloc(64, w.cap + SPARE);
  }
  // Fetch the middle pair of every alignment in both chains and broadcast x, y, z to the two words of each lane. The
  // pad value of x is 0 for A and FAR for B, so that absent pairs lie outside every table.
  const I quad = _mm512_set_epi16(60, 60, 44, 44, 28, 28, 12, 12, 56, 56, 40, 40, 24, 24, 8, 8, 52, 52, 36, 36, 20, 20,
                                  4, 4, 48, 48, 32, 32, 16, 16, 0, 0);
  for (int h = 0; h < 2; h++) {
    const I x = _mm512_i64gather_epi64(ld(p.mid[h]), nullptr, 1),
            y = _mm512_i64gather_epi64(ld(p.mid[h] + 8), nullptr, 1);
    for (int k = 0; k < 3; k++) w.mid[4 * h + k] = _mm512_permutex2var_epi16(x, add(quad, w16(k)), y);
    w.mid[4 * h + 3] = w16(FAR * h);
  }
  int two = 2;
  asm("" : "+r"(two));  // hides the count so the loop stays a loop; keeps the code small
  const I pairs = p.n;
  st(w.n, _mm512_srli_epi32(pairs, 16));
  I at = _mm512_set1_epi32(1 << 16);
  mend(p, 0, (Res*)(w.a + w.cap));
  I v[16];
#pragma GCC unroll 16
  for (int k = 0; k < 16; k++) v[k] = at;
  const uint64_t *c0 = p.cell, *c = c0;
  char *o0 = w.a, *o = o0 + AB;
  const I* m = w.mid;
  __mmask32 in[4] = {};
  // Transpose all cells, alternating chain A and chain B of each group of four steps. turn() stores one call late, so
  // the first call only loads and one call past the last cells stores the rest; each new window is mended first.
  for (long t = 0, n = 2 * (T >> 2) + 1;; t++) {
    turn(v, c, o, m, in);
    if (t > n) break;
    const long f = t & 1, u = std::min(t + 1, n);
    if (!f)
      for (auto& k : in) k = _mm512_cmplt_epu16_mask(at, p.n), at = add(at, w16(2));
    o = o0 + 2 * STEP * (t - f) + AB * f;
    m = w.mid + 4 * f;
    c = c0 + 16 * (u & ~1) + 4 * (u & 1);
    if (__builtin_expect(!(u & 31), 0)) mend(p, u >> 5, (Res*)(w.a + w.cap));
  }
  if (next) plan(next, p);
  Feed fd(p, next);
  int lo, hi;
  searched(P, kind, w, lo, hi);
  // Starts: unweighted fits of the two halves and, as their sum, of the whole alignment.
  for (int h = 0; h < two; h++) plain(w, h ? lo : 0, h ? w.ns : hi, pairs, -h, w.s[h + 1]);
  for (int k = 0; k < 16; k++) w.s[0].m[k] = _mm512_add_epi32(w.s[1].m[k], w.s[2].m[k]);
  if (kind.top == Par::FEW) w.s[1] = w.s[0];
  begin(w.s, P.starts, w.half, w.root);
  ask(0);
  ask(1);
  end(w.h, P.starts, w.half, w.root);
  const int by = kind.by;
  I top = _mm512_set1_epi32(-1);
  // Each lane keeps in h[0] the start that scores best.
#pragma GCC unroll 1
  for (int h = 0; h < NH && P.starts > 1; h++) {
    const I t = judge(P, w, w.h[h], by);
    const __mmask16 k = _mm512_cmpgt_epi32_mask(t, top);
    top = _mm512_max_epi32(t, top);
    for (int c = 0; c < 12; c++) w.h[0].q[c] = _mm512_mask_mov_epi32(w.h[0].q[c], k, w.h[h].q[c]);
  }
  ask(2);
  // Refinement: P.steps rounds of a weighted fit.
  for (int r = 0; r < P.steps; r++)
    again(P, w, w.h[0], w.s[0], fd), begin(w.s, 1, w.half, w.root), end(w.h, 1, w.half, w.root);
  ask(3);
  if (cols) columns(P, w, w.h[0], fd);
  // Issue what is left of the prefetches for the next batch.
  while (fd.on != fd.end) fd.fore();
  while (fd.back < fd.last) fd.aft();
}
#endif
// Runs all n jobs in batches of sixteen. Jobs are best sorted by length; a batch must be of one kind (Par), each job
// needs at least one block, and the last job must be repeated 16 more times behind the array. done(first, count) reads
// w after each batch; ask(job) should prefetch what done() will touch for that job.
template <class F, class A>
static inline void run(const Par& P, Work& at, const Job* job, int n, bool cols, F done, A ask) {
  Work* place = &at;
  asm("" : "+r"(place));
  Work& w = *place;  // base held in a register, for short addresses
  if (n) plan(job, w.plan);
  for (int i = 0; i < n; i += 16) {
    batch(
        // k 0, 1: ask() for 8 jobs each; k 2, 3: prefetch blocks for the next plan
        P, w, i + 16 < n ? job + i + 16 : nullptr, cols, [&](int k) __attribute__((always_inline)) {
          for (int j = i + 8 * k; j < i + 8 * k + 8; j++)
            if (k < 2) ask(j);
            else
              for (int o : {0, 63, 126}) _mm_prefetch((const char*)job[std::min(j + 16, n)].blk + o, _MM_HINT_T0);
        });
    done(i, std::min(16, n - i));
  }
}

// Transposes four vectors of 16 dwords so that the four dwords of a lane lie side by side: lane j at o[j & 3][j >> 2].
F16 void rows(const I* d, __m128i (*o)[4]) {
  const I a = _mm512_unpacklo_epi32(d[0], d[1]), b = _mm512_unpackhi_epi32(d[0], d[1]),
          c = _mm512_unpacklo_epi32(d[2], d[3]), e = _mm512_unpackhi_epi32(d[2], d[3]);
  st(o[0], _mm512_unpacklo_epi64(a, c));
  st(o[1], _mm512_unpackhi_epi64(a, c));
  st(o[2], _mm512_unpacklo_epi64(b, e));
  st(o[3], _mm512_unpackhi_epi64(b, e));
}
}

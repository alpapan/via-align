// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_rigid.h: part of lean.cpp: the cheap coordinate test for rows that stand as they were fitted and whose rigid fit
// holds.
// An aligned pair passes if it lies within c3::near Angstrom under the superposition of its line (the pose of the row);
// it stays if it lies in a run of four pairs of one block that all pass.
// Layout: the blocks of sixteen rows are cut into cells of eight pairs, and each cell gives a byte of verdicts. Every
// block ends in at least one spare zero bit, so that no run crosses a block and the runs of all rows are read off one
// string of bits.
// The file also holds the score of such lines (namespace c3) and cheap_road(), which decides for each row between this
// test, a second look and the full test of sift.h.

#pragma once
#include "lean_pol.h"
#include "v8.h"
#include <array>

namespace {
// Permutation and mask tables of the vector code. in: picks the words (a, b), and n, of Blk records in a vector; out:
// packs dwords (a, b) and dwords n back into Blk records; xyz[k]: byte shuffle that copies coordinate k of each 8-byte
// residue to all its words; io: identity bytes; upto[i]: bits 0 .. i; zip: interleaves dwords of two vectors.
constexpr struct RigidTab {
  alignas(64) uint16_t in[2][32], out[64];
  uint8_t xyz[3][64], io[64];
  uint32_t upto[16], zip[2][16];

  constexpr RigidTab() : in(), out(), xyz(), io(), upto(), zip() {
    for (int i = 0; i < 64; i++) {
      out[i] = i / 3 * 2 + (i % 3 < 2 ? i % 3 : 32);
      io[i] = i;
      for (int k = 0; k < 3; k++) xyz[k][i] = (i & 8) + 2 * k + (i & 1);
    }
    for (int i = 0; i < 32; i++)
      in[0][i] = i / 2 * 3 + (i & 1), in[1][i] = i / 2 * 3 + 2, zip[i / 16][i % 16] = i / 2 + (i & 1) * 16;
    for (int i = 0; i < 16; i++) upto[i] = (2 << i) - 1;
  }
} RT;

// The cheap test, sixteen rows at a time: lay() cuts their blocks into cells of eight pairs, test() applies each row's
// superposition and extracts the runs that stay, run() drives both over any number of rows. Not thread safe;
// cheap_road() keeps one object a thread.
struct Rigid {
  // MOSTB, MOSTN: most blocks and pairs of a row that is tested here (longer lines go to sift.h). BL, CE, RUNS: room
  // for the blocks, cells and runs of sixteen rows.
  enum { MOSTB = 40, MOSTN = 600, BL = 16 * MOSTB + 32, CE = 16 * (MOSTB + MOSTN / 8) + 192, RUNS = CE * 8 / 5 + 32 };

  // Columns of the input q, a dword a row. QR: number of the row; QA, QB: places of its chains (see place()); QO:
  // pointer to its blocks (two dwords); QN: blocks | pairs << 16; QP: pose (five dwords); QL: lengths of A and B, a
  // word each; QF: the bytes F_QT3, F_QTS, F_ID, F_PL of the fit; QS: the row's score so far, as float bits.
  enum { QR, QA, QB, QO, QN = QO + 2, QP, QL = QP + 5, QF, QS, NQ };
// rigid2.h holds the form for 256-bit vectors of what stands here up to #endif.
#if SS_NARROW
#include "rigid2.h"
#else
  // The cells of sixteen rows. By cell: a, b = places of its first residues in A and B; d = words (a, b) of its block
  // less the bit number of the block's first pair; r = lane of its row; in = mask of the pairs that it holds. By row:
  // mid = places of the middle pair in A and B; first = first cell (entry 16: the end). n = number of cells.
  struct alignas(64) Set {
    uint32_t a[CE], b[CE], d[CE], r[CE], mid[2][16], first[32];
    uint8_t in[CE];
    int n;
  };

  Set set[2];  // one is laid while the other is tested
  const fit16::Res* base;  // the residue from which places are counted
  uint64_t bar;  // limit on the squared distance << 32 | ~0u (units of fit16.h)
  // By block: ab = words (a, b), nr = n | lane << 16, da, db = places, all rebased by lay(); off = first cell. By run:
  // rs, re = first bit and bit behind the last, rd = Set::d of its first cell. By 64-bit word: ps, pz = runs and kept
  // pairs before it. By row: from = first block in out, kept = kept pairs before it (entry j + 1 ends row j).
  alignas(64) uint32_t ab[BL], nr[BL], da[BL], db[BL], off[BL], rs[RUNS], re[RUNS], rd[RUNS], ps[CE / 8], pz[CE / 8],
      from[32], kept[32];
  // T: by row, the three columns of the rotation, the middle residue of A, and that of B plus the shift. S, E, Z:
  // strings of a bit a pair: starts of runs, first bits behind runs, pairs that stay.
  alignas(64) uint64_t T[5][16], S[CE / 8], E[CE / 8], Z[CE / 8];
  // mark: 1 at the first cell of a block (all zero between calls); ok: the verdicts, a byte a cell.
  alignas(64) uint8_t mark[CE] = {}, ok[CE] = {};
  Blk out[RUNS];  // the runs that stay, as blocks of their rows

  // Turns pointers to residues (low and high dwords) into places: the index from base, in residues of 8 bytes.
  VI place(VI lo, VI hi) const { return sub(_mm512_shrdi_epi32(lo, hi, 3), vi(int((uint64_t)base >> 3))); }

  // Fills s with the cells of the rows q[..][0 .. m), m <= 16. All sixteen entries of q must hold readable block
  // pointers, as a vector is loaded from each.
  __attribute__((noinline)) void lay(Set& s, uint32_t* const* q, int m) {
    int p = 0;
    alignas(64) uint32_t at[32];
    VI lane = vi(0);
    // Step 1: unpack the blocks of each row, ten Blk a vector, into (a, b) and n | lane << 16, and note the middle pair
    // of the middle block. A store writes sixteen dwords; the next one overwrites the surplus.
    for (int j = 0; j < 16; j++, lane = add(lane, vi(1 << 16))) {
      const Blk* b = (const Blk*)(q[QO][j] | (uint64_t)q[QO + 1][j] << 32);
      const int n = j < m ? q[QN][j] & 0xffff : 0;
      const Blk& x = b[n >> 1];
      at[j] = p;
      s.mid[0][j] = q[QA][j] + x.a + (x.n >> 1);
      s.mid[1][j] = q[QB][j] + x.b + (x.n >> 1);
      for (int k = 0;; k += 10) {
        const VI v = vi(b + k);
        put(ab + p + k, _mm512_permutexvar_epi16(vi(RT.in[0]), v));
        put(nr + p + k, _mm512_mask_permutexvar_epi16(lane, LO, vi(RT.in[1]), v));
        if (__builtin_expect(k + 10 >= n, 1)) break;
      }
      p += n;
    }
    at[16] = p;
    VI sum = vi(0);
    const VI A = vi(q[QA]), B = vi(q[QB]);
    // Step 2: a block of n pairs takes n / 8 + 1 cells, so that at least one spare bit ends it. A running sum gives its
    // first cell; positions are rebased by 8 times that cell, so that adding a bit number gives a residue.
    for (int k = 0; k <= p; k += 16) {
      const VI x = vi(ab + k), y = vi(nr + k),
               c = _mm512_maskz_add_epi32(first(std::min(p - k, 16)), _mm512_srli_epi32(vlow(y), 3), vi(1)),
               t = add(run_sum(c), sum), o = sub(t, c), o8 = _mm512_slli_epi32(o, 3), j = vhigh(y);
      sum = _mm512_permutexvar_epi32(vi(15), t);
      put(off + k, o);
      put(nr + k, add(y, o8));
      put(da + k, add(_mm512_permutexvar_epi32(j, A), sub(vlow(x), o8)));
      put(db + k, add(_mm512_permutexvar_epi32(j, B), sub(vhigh(x), o8)));
      put(ab + k, _mm512_sub_epi16(x, _mm512_or_si512(o8, _mm512_slli_epi32(o8, 16))));
    }
    // Step 3: from blocks to cells. The first cell of every block is marked; among sixteen cells, the count of marks up
    // to a lane says which block the cell belongs to.
    for (int k = 0; k < p; k++) mark[off[k]] = 1;
    for (int j = 0; j <= 16; j++) s.first[j] = off[at[j]];
    const int n = s.n = off[p];
    VI c8 = _mm512_slli_epi32(LANE, 3);
    int c = 0;
    for (int k = 0; c < n + 4; c += 16, c8 = add(c8, vi(128))) {
      const __m128i x = _mm_load_si128((__m128i*)(mark + c));
      const int on = _mm_movemask_epi8(_mm_slli_epi16(x, 7)), w = k - (~on & 1);  // w: block of the group's first cell
      _mm_store_si128((__m128i*)(mark + c), _mm_setzero_si128());
      const VI by = sub(_mm512_popcnt_epi32(_mm512_and_si512(vi(on), vi(RT.upto))), vi(on & 1)),
               y = _mm512_permutexvar_epi32(by, vi(nr + w));
      const __mmask16 in = first(std::clamp(n - c, 0, 16));
      put(s.a + c, _mm512_maskz_add_epi32(in, _mm512_permutexvar_epi32(by, vi(da + w)), c8));
      put(s.b + c, _mm512_maskz_add_epi32(in, _mm512_permutexvar_epi32(by, vi(db + w)), c8));
      put(s.d + c, _mm512_permutexvar_epi32(by, vi(ab + w)));
      put(s.r + c, _mm512_maskz_srli_epi32(in, y, 16));
      // Mask of the cell: as many low bits as pairs of the block are left, eight at most.
      _mm_store_si128((__m128i*)(s.in + c), _mm512_cvtepi32_epi8(_mm512_maskz_sub_epi32(
                                                in, _mm512_sllv_epi32(vi(1), lesser(sub(vlow(y), c8), vi(8))), vi(1))));
      k += __builtin_popcount(on);
    }
    // Zero masks behind the last cell, as test() reads whole vectors.
    put(s.in + c, vi(0));
    put(s.in + c + 64, vi(0));
  }

  // Tests the cells of s under the poses q[QP ..]. Result: row j keeps the blocks out[from[j] .. from[j + 1]) with
  // kept[j + 1] - kept[j] pairs. Residues that the set `next` will read are prefetched meanwhile.
  __attribute__((noinline)) void test(const Set& s, uint32_t* const* q, const Set& next) {
    const fit16::Res* const at = base;
    const int n = s.n;
    for (int j = 0; j < 16; j++) line_ahead(at + next.mid[0][j]), line_ahead(at + next.mid[1][j]);
    // The transform of each row, into T. The pose holds the shift and two rows of the rotation as 16-bit words
    // (rotation in Q15, as mulhrs expects); the third row is their cross product, rounded and clamped. T[k] is column k
    // of the rotation.
    {
      const VI t0 = vi(q[QP]), t1 = vi(q[QP + 1]), u = vi(q[QP + 2]), v = vi(q[QP + 3]), w = vi(q[QP + 4]);
      auto mix = [](VI a, VI b) { return _mm512_mask_blend_epi16(HI, a, b); };
      auto cross = [](VI a, VI b) {
        return vlow(lesser(
            greater(
                _mm512_srai_epi32(add(_mm512_madd_epi16(a, _mm512_mask_sub_epi16(b, HI, vi(0), b)), vi(1 << 14)), 15),
                vi(-32767)),
            vi(32767)));
      };
      const VI lo[4] = {mix(u, v), _mm512_shrdi_epi32(u, w, 16), mix(v, w), _mm512_shrdi_epi32(t0, t1, 16)},
               hi[4] = {cross(_mm512_shrdi_epi32(u, v, 16), _mm512_rol_epi32(w, 16)),
                        cross(mix(v, _mm512_slli_epi32(u, 16)), mix(vhigh(v), w)), cross(u, mix(w, v)), vhigh(t1)};
      for (int h : {0, 1}) {
        auto zip = [&](int k) { return _mm512_permutex2var_epi32(lo[k], vi(RT.zip[h]), hi[k]); };
        auto mid = [&](int k) {
          return _mm512_i32gather_epi64(_mm256_load_si256((__m256i*)(s.mid[k] + 8 * h)), at, 8);
        };
        for (int k = 0; k < 3; k++) put(T[k] + 8 * h, zip(k));
        put(T[3] + 8 * h, mid(0));
        put(T[4] + 8 * h, _mm512_add_epi16(mid(1), zip(3)));
      }
    }
    // By cell, for eight pairs of four words a residue: e = R (a - middle of A) + middle of B + shift - b, the fourth
    // word masked out. A pair passes if |e|^2 <= bar; the eight verdicts make the byte ok[k].
    const VI X = vi(RT.xyz[0]), Y = vi(RT.xyz[1]), Zz = vi(RT.xyz[2]), most = _mm512_set1_epi64(bar);
    for (int i = 0; i < n; i += 2)
#pragma GCC unroll 2
      for (int k = i; k < i + 2; k++) {
        const uint64_t* t = T[0] + s.r[k];
        auto of = [&](int g) { return _mm512_set1_epi64(t[16 * g]); };
        const char* z = (const char*)(at + next.b[k]);
        line_ahead(z);
        line_ahead(z + 63);
        const VI a = _mm512_sub_epi16(vi(at + s.a[k]), of(3));
        const VI e = _mm512_add_epi16(_mm512_add_epi16(_mm512_mulhrs_epi16(_mm512_shuffle_epi8(a, X), of(0)),
                                                       _mm512_mulhrs_epi16(_mm512_shuffle_epi8(a, Y), of(1))),
                                      _mm512_add_epi16(_mm512_mulhrs_epi16(_mm512_shuffle_epi8(a, Zz), of(2)),
                                                       _mm512_maskz_sub_epi16(0x77777777, of(4), vi(at + s.b[k])))),
                 d = _mm512_madd_epi16(e, e);
        // Both dwords of a residue hold |e|^2 and the low dword of bar is all ones, so one 64-bit compare decides.
        _store_mask8((__mmask8*)ok + k, _mm512_cmple_epu64_mask(add(d, _mm512_shuffle_epi32(d, _MM_PERM_CDAB)), most));
      }
    // Prefetch for the cells of `next` beyond the number of cells here.
    for (int k = n; k < next.n; k++) {
      const char* z = (const char*)(at + next.b[k]);
      line_ahead(z);
      line_ahead(z + 63);
    }
    // Runs, on the string of bits, with carries between the 64-bit words: y = four passing pairs start here, z = the
    // pair lies in such a run, S = a run begins, E = first bit behind a run. The spare bits keep runs within a block.
    VI y0 = vi(0), z0 = y0;
    for (int c = 0; c <= n; c += 64) {
      const VI x = _mm512_and_si512(vi(ok + c), vi(s.in + c)), xn = _mm512_and_si512(vi(ok + c + 8), vi(s.in + c + 8)),
               y = _mm512_ternarylogic_epi32(
                   _mm512_ternarylogic_epi32(x, _mm512_shrdi_epi64(x, xn, 1), _mm512_shrdi_epi64(x, xn, 2), 0x80),
                   _mm512_shrdi_epi64(x, xn, 3), x, 0x80),
               yp = _mm512_alignr_epi64(y, y0, 7),
               z = _mm512_ternarylogic_epi32(
                   _mm512_ternarylogic_epi32(y, _mm512_shldi_epi64(y, yp, 1), _mm512_shldi_epi64(y, yp, 2), 0xfe),
                   _mm512_shldi_epi64(y, yp, 3), y, 0xfe),
               zs = _mm512_shldi_epi64(z, _mm512_alignr_epi64(z, z0, 7), 1);
      put(S + c / 8, _mm512_andnot_si512(zs, z));
      put(E + c / 8, _mm512_andnot_si512(z, zs));
      put(Z + c / 8, z);
      y0 = y;
      z0 = z;
    }
    // Bit numbers of the starts and ends, word by word. Starts lie at least five bits apart, so a word holds at most 13
    // and one vector of sixteen takes them.
    int ns = 0, ne = 0, nz = 0;
    VI w64 = vi(0);
    for (int w = 0; w <= n >> 3; w++, w64 = add(w64, vi(64))) {
      auto bits = [&](uint64_t x) {
        return _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_maskz_compress_epi8(x, vi(RT.io))));
      };
      const VI p = bits(S[w]);
      put(rs + ns, add(p, w64));
      put(rd + ns, _mm512_permutexvar_epi32(_mm512_srli_epi32(p, 3), vi(s.d + 8 * w)));
      put(re + ne, add(bits(E[w]), w64));
      ps[w] = ns;
      pz[w] = nz;
      ns += __builtin_popcountll(S[w]);
      ne += __builtin_popcountll(E[w]);
      nz += __builtin_popcountll(Z[w]);
    }
    // Runs become blocks: (a, b) = Set::d + first bit, n = end - start; sixteen Blk (96 bytes) a step.
    for (int k = 0; k < ns; k += 16) {
      const VI a = vi(rs + k), x = _mm512_add_epi16(vi(rd + k), _mm512_or_si512(a, _mm512_slli_epi32(a, 16))),
               c = sub(vi(re + k), a);
      put(out + k, _mm512_permutex2var_epi16(x, vi(RT.out), c));
      _mm256_storeu_si256((__m256i*)((char*)(out + k) + 64),
                          _mm512_castsi512_si256(_mm512_permutex2var_epi16(x, vi(RT.out + 32), c)));
    }
    // Runs and kept pairs before the first cell of each row.
    for (int j = 0; j <= 16; j++) {
      const uint32_t c = s.first[j], w = c >> 3, b = c % 8 * 8;
      from[j] = ps[w] + __builtin_popcountll(_bzhi_u64(S[w], b));
      kept[j] = pz[w] + __builtin_popcountll(_bzhi_u64(Z[w], b));
    }
  }
#endif
  // Tests all rows q[..][0 .. m); the columns must be readable, with valid block pointers, 48 entries beyond m. After
  // each group of up to sixteen rows done(first, count) is called and may read out, from and kept. While a group is
  // tested the next one has been laid, and the blocks of later ones are prefetched.
  template <class Fn> void run(uint32_t* const* q, int m, Fn done) {
    auto at = [&](int i, uint32_t** o) {
      for (int g = 0; g < NQ; g++) o[g] = q[g] + i;
    };
    auto ask = [&](int i) {
      for (int j = i; j < i + 16; j++) {
        const char* b = (const char*)(q[QO][j] | (uint64_t)q[QO + 1][j] << 32);
        line_ahead(b);
        line_ahead(b + 63);
      }
    };
    uint32_t *u[NQ], *v[NQ];
    ask(0);
    ask(16);
    at(0, u);
    lay(set[0], u, std::min(m, 16));
    for (int i = 0, c = 0; i < m; i += 16, c ^= 1) {
      ask(i + 32);
      at(i, u);
      at(i + 16, v);
      lay(set[!c], v, std::clamp(m - i - 16, 0, 16));
      test(set[c], u, set[!c]);
      done(i, std::min(m - i, 16));
    }
  }
};

// Value of the identity column CID from which two sequences count as nearly equal.
constexpr float ALIKE = .5f;

// The score of a line that takes the cheap test: a weighted sum of clipped columns, on the scale of score3.h
// (weights/cheap3.bin), and the thresholds that say which rows this test settles.
namespace c3 {
// Columns; k = pairs kept. CK ln(k + 1), CKS k / pairs before the test, CBLK blocks / k, CSPAN and CGAP k / the longer
// and the shorter stretch covered, CCS and CCL k / the shorter and the longer chain, CT3 CTS CID CPL bytes of the fit,
// CTL = CTS * shorter / longer chain, CLN ln(pairs before), C3 the score; those behind C3 are not filled in this file.
#define C3_COLS(X) \
  X(CK)            \
  X(CKS)           \
  X(CBLK)          \
  X(CSPAN)         \
  X(CGAP)          \
  X(CCS)           \
  X(CCL)           \
  X(CT3)           \
  X(CTS)           \
  X(CTL)           \
  X(CID)           \
  X(CPL)           \
  X(CLN)           \
  X(C3)            \
  X(CHD)           \
  X(CHM)           \
  X(CHN)           \
  X(CHO)           \
  X(C4)

enum Col {

#define X(n) n,
  C3_COLS(X)
#undef X
      NCOL
};
const char* const NAME[] = {
#define X(n) #n,
    C3_COLS(X)
#undef X
};

// A linear model: bias + sum of w[c] * clamp(x[c], lo[c], hi[c]). u, v: columns() limits the score s of M from above by
// the line u * s + v. M: cheap3.bin; MID[0], MID[1]: mid3.bin, midg.bin, for the second look.
struct Model {
  float w[NCOL], lo[NCOL], hi[NCOL], bias, u, v;
} M, MID[2];

constexpr float share = .25f;  // counted cost of a row without polish, in full tests
// Thresholds, set and explained in read().
float near, bar, core, weak, from, upto, top, whole, high;
int few;
const fit16::Res* base;  // lowest residue array of all chains: origin of places

// Reads the settings and the three model files. A model is text, a line a column: name, weight, least, most; the line
// ONE holds bias, u, v.
void read() {
  near = P("fin.near", 8);  // a pair passes within this distance under the fit, A
  core = dm::logf(P("fin.core", .3));  // the fit holds if CT3 - ln(pairs) reaches ln of this
  bar = P("fin.bar", -3);  // only rows that score under it here are settled here
  few = P("fin.few", 20);  // least number of pairs that must stay
  // key = score here + score so far. Under `from` a row may be settled here; other rows under `upto` get a second look
  // (lean_final.h), which settles them under `top`.
  from = P("fin.from", -4);
  upto = P("fin.upto", 2);
  top = P("fin.top", 3);
  // The second look also settles rows that keep the share `whole` of their pairs and score `high` or more.
  whole = P("fin.whole", .9);
  high = P("fin.high", 8);
  weak = P("fin.weak", -3);  // weaker rows whose fit does not hold get no line
  base = std::min_element(C, C + NC, [](const Ch& x, const Ch& y) { return x.r < y.r; })->r;
  for (auto [file, M] : {std::pair{"cheap3.bin", &M}, {"mid3.bin", MID}, {"midg.bin", MID + 1}}) {
    const Blob b = model_file(file);
    for (const char *p = (const char*)b.p, *e = p + b.n; p && p < e;
         p = (const char*)memchr(p, '\n', e - p), p += !!p) {
      const char* ne = strchr(p, ' ');
      char* q;
      const float w = strtof(ne, &q), lo = strtof(q, &q), hi = strtof(q, &q);
      if (!strncmp(p, "ONE ", 4)) M->bias = w, M->u = lo, M->v = hi;
      for (int k = 0; k < NCOL; k++)
        if (!strncmp(p, NAME[k], ne - p) && !NAME[k][ne - p]) M->w[k] = w, M->lo[k] = lo, M->hi[k] = hi;
    }
  }
}

// Adds the clipped, weighted columns from .. to - 1 of x to s; sixteen rows in the lanes.
inline VF sum(const Model& M, const VF* x, int from, int to, VF s) {
  for (int c = from; c < to; c++) s = _mm512_fmadd_ps(lesser(greater(x[c], vf(M.lo[c])), vf(M.hi[c])), vf(M.w[c]), s);
  return s;
}

// Fills the columns up to C3 for sixteen rows. n pairs in nb blocks stay of `was` pairs, over the stretches sa of A and
// sb of B (first | end << 16); lc: the lengths of the chains, a word each; f: the four bytes of the fit (Rigid::QF).
inline void columns(VI n, VI nb, VI sa, VI sb, VI was, VI lc, VI f, VF* x) {
  const VF k = greater(vf(n), vf(1)), a = vf(span(sa)), b = vf(span(sb)), lo = vf(lesser(vlow(lc), vhigh(lc))),
           hi = vf(greater(vlow(lc), vhigh(lc)));
  auto of = [&](int c, int at) { return of_bytes(c, _mm512_and_si512(_mm512_srli_epi32(f, at), vi(255))); };
  auto by = [](VF u, VF v) { return u / v; };
  x[CK] = vln(k + vf(1));
  x[CKS] = by(k, vf(was));
  x[CBLK] = by(vf(nb), k);
  x[CSPAN] = by(k, greater(a, b));
  x[CGAP] = by(k, lesser(a, b));
  x[CCS] = by(k, lo);
  x[CCL] = by(k, hi);
  x[CT3] = of(F_QT3, 0);
  x[CTS] = of(F_QTS, 8);
  x[CTL] = x[CTS] * by(lo, hi);
  x[CID] = of(F_ID, 16);
  x[CPL] = of(F_PL, 24);
  x[CLN] = vln(vf(was));
  const VF s = sum(M, x, 0, C3, vf(M.bias));
  x[C3] = lesser(s, _mm512_fmadd_ps(s, vf(M.u), vf(M.v)));  // limited from above by the line u s + v
}
}

// Rows that wait for a second look (lean_final.h), as columns q[..][0 .. n). ROW: number; SA, SB: stretches; LEN: pairs
// kept; FIT: estimate of the pairs that fit, with the flags UNDER and FIRM; FROM, TO: its blocks b[FROM .. TO); S3,
// GEO: what the columns above add to the two scores of the second look (float bits).
struct Mid {
  // UNDER, FIRM: which threshold may settle the row
  enum { ROW, SA, SB, LEN, FIT, FROM, TO, S3, GEO, N, UNDER = 1 << 16, FIRM = 2 << 16 };

  uint32_t* q[N];  // scratch of cheap_road(), valid until the thread's next call
  int n, full;  // full: rows that cheap_road() listed for the full test without a cheap one
  std::vector<Blk> b;
};

// Writes the outcome of a cheap test into row l: the blocks b[0 .. n) become its line, worked on and written alike,
// with len pairs, an estimated number of fitting pairs (flag GUESS), the stretches sa, sb and the score s (float bits).
inline void settle(Ln& l, const Blk* b, int n, uint32_t len, uint32_t fit, uint32_t sa, uint32_t sb, uint32_t s) {
  renew(l, b, n);
  l.w = l.o;
  l.nw = l.no;
  l.len = len;
  fit_of(l) = GUESS | fit;
  memcpy(&l.a0, &sa, 4);
  memcpy(&l.b0, &sb, 4);
  memcpy(&l.s, &s, 4);
}

// Setting x.graph: with two folders, rows within one folder are scored from this score on, as evidence for third
// chains.
inline float inside() {
  static const float x = P("x.graph", -7);
  return x;
}

// Sorts the rows LN[from .. to) before the last test. Rows without blocks, or with a score under `low` (rows for which
// across() is false: under `within`), lose their line. Rows without polish whose line stands as fitted take the cheap
// test: if the fit holds, enough pairs stay and the score is low they are settled here, likelier ones wait in d for a
// second look, weak ones whose fit does not hold lose their line. All others are listed in row[] for the full test
// (sift.h). Returns the number of rows listed.
int cheap_road(int64_t from, int64_t to, float low, float within, int32_t* row, Mid& d) {
  static thread_local Rigid* rg = new Rigid;
  static thread_local Buf b;
  const int R = to - from + 64;  // room of a column, with the padding for Rigid::run()
  uint32_t *q[Rigid::NQ], *mem = b.get<uint32_t>((Rigid::NQ + Mid::N) * R);
  int m = 0, n = 0;
  for (auto& x : q) x = mem, mem += R;
  for (auto& x : d.q) x = mem, mem += R;
  d.n = 0;
  d.b.clear();
  rg->base = c3::base;
  // near^2 in the fixed-point units of fit16::Res, in the upper dword (see Rigid::test()).
  rg->bar = uint64_t(65536 * c3::near * c3::near) << 32 | ~0u;
  for (int64_t i = from; i < to; i += 16) {
    const int c = std::min<int64_t>(16, to - i);
    VI h[16], A[4], B[4];
    heads<4>(LN + i, c, h);
    const VI a = h[HEAD_AT(a)], z = h[HEAD_AT(b)], no = vhigh(h[HEAD_AT(no)]), o = h[HEAD_AT(o)], len = h[HEAD_AT(len)],
             me = add(vi((int)i), LANE);
    const VF s = as_f(h[HEAD_AT(s)]);
    const __mmask16 in = first(c) & (G.some() ? across(a, z) : 0xffff);  // lines of earlier runs stand as they are
    // on: rows that keep a line so far. k: of these, the rows for the cheap test: no polish taken (got), the line to be
    // written is the one that was fitted (o == w, no == nw), and it fits the room of Rigid.
    __mmask16 on = _mm512_mask_cmp_ps_mask(_mm512_mask_test_epi32_mask(in, no, no), s,
                                           _mm512_mask_mov_ps(vf(within), across(a, z), vf(low)), _CMP_GE_OQ),
              k = _mm512_mask_testn_epi32_mask(on, h[HEAD_AT(got)], vi(0xff << HEAD_BIT(got))) &
                  _mm512_cmpeq_epi32_mask(o, h[HEAD_AT(w)]) & _mm512_cmpeq_epi32_mask(no, vlow(h[HEAD_AT(nw)])) &
                  _mm512_cmple_epi32_mask(no, vi(Rigid::MOSTB)) & _mm512_cmple_epi32_mask(vhigh(len), vi(Rigid::MOSTN));
    // lost: weak rows that are too short or whose fit does not hold; they get no line.
    const __mmask16 lost =
        _mm512_mask_cmp_ps_mask(k, s, vf(c3::weak), _CMP_LT_OQ) &
        (_mm512_cmplt_epi32_mask(vhigh(len), vi(c3::few)) |
         _mm512_cmp_ps_mask(of_bytes(F_QT3, _mm512_and_si512(vhigh(h[HEAD_AT(w) + 1]), vi(255))) - vln(vf(vhigh(len))),
                            vf(c3::core), _CMP_LT_OQ));
    on &= ~lost;
    k &= ~lost;
    squeeze(row + m, on & ~k, me);
    m += __builtin_popcount(on & ~k);
    // Rows that are out lose their blocks and get a score below all others.
    for (uint32_t x = in & ~on; x; x &= x - 1) {
      Ln& l = LN[i + __builtin_ctz(x)];
      l.no = 0;
      l.s = -1e9f;
    }
    if (!k) continue;
    four(FAT, a, A);
    four(FAT, z, B);
    auto mix = [](VI x, VI y) { return _mm512_mask_blend_epi16(HI, x, y); };
    // The columns of Rigid, in the order of its enum. The upper words of the dwords behind w and o hold the four bytes
    // of the fit.
    const VI v[] = {me,
                    rg->place(A[0], A[1]),
                    rg->place(B[0], B[1]),
                    o,
                    vlow(h[HEAD_AT(o) + 1]),
                    mix(no, len),
                    h[11],
                    h[12],
                    h[13],
                    h[14],
                    h[15],
                    mix(A[2], _mm512_slli_epi32(B[2], 16)),
                    mix(vhigh(h[HEAD_AT(w) + 1]), h[HEAD_AT(o) + 1]),
                    h[HEAD_AT(s)]};
    for (int g = 0; g < Rigid::NQ; g++) squeeze(q[g] + n, k, v[g]);
    n += __builtin_popcount(k);
  }
  d.full = m;
  if (!n) return m;
  // Copies of the last row pad the columns, as run() reads up to 48 entries further.
  for (auto& x : q) std::fill_n(x + n, 48, x[n - 1]);
  rg->run(q, n, [&](int at, int count) {
    const VI f = vi(rg->from), e = vi(rg->from + 1), len = sub(vi(rg->kept + 1), vi(rg->kept));
    const uint32_t* me = q[Rigid::QR] + at;
    auto blk = [&](VI k, int w) { return _mm512_i32gather_epi32(add(add(k, add(k, k)), vi(w)), rg->out, 2); };
    // The first and the last kept block of each row give the stretches sa, sb: first | end << 16.
    const VI x0 = blk(f, 0), n1 = vhigh(blk(e, -2)),
             x1 = _mm512_add_epi16(blk(e, -3), _mm512_or_si512(n1, _mm512_slli_epi32(n1, 16))),
             sa = _mm512_mask_blend_epi16(HI, x0, _mm512_slli_epi32(x1, 16)),
             sb = _mm512_mask_blend_epi16(HI, vhigh(x0), x1);
    VF x[c3::NCOL];
    c3::columns(len, sub(e, f), sa, sb, vhigh(vi(q[Rigid::QN] + at)), vi(q[Rigid::QL] + at), vi(q[Rigid::QF] + at), x);
    // ok: enough pairs stay and the fit holds.
    const __mmask16 ok = _mm512_mask_cmpge_epi32_mask(first(count), len, vi(c3::few)) &
                         _mm512_cmp_ps_mask(x[c3::CT3] - x[c3::CLN], vf(c3::core), _CMP_GE_OQ);
    const VF key = x[c3::C3] + vf((float*)q[Rigid::QS] + at);
    // k: settled here. under, firm: the two reasons for a second look.
    const __mmask16 k = _mm512_mask_cmp_ps_mask(ok, x[c3::C3], vf(c3::bar), _CMP_LT_OQ) &
                        _mm512_cmp_ps_mask(key, vf(c3::from), _CMP_LT_OQ),
                    under = _mm512_cmp_ps_mask(key, vf(c3::upto), _CMP_LT_OQ);
    __mmask16 firm = _mm512_mask_cmp_ps_mask(ok, x[c3::CKS], vf(c3::whole), _CMP_GE_OQ);
    // Not firm where out_twins() may lay the line anew: nearly equal sequences where a chain was cut by the mask (L !=
    // Lc) or both chains have one length.
    for (uint32_t g = _mm512_mask_cmp_ps_mask(firm, x[c3::CID], vf(ALIKE), _CMP_GE_OQ); g; g &= g - 1)
      if (const Ln& l = LN[me[__builtin_ctz(g)]];
          FAT[l.a].L != FAT[l.a].Lc || FAT[l.b].L != FAT[l.b].Lc || FAT[l.a].L == FAT[l.b].L)
        firm ^= g & -g;
    const __mmask16 mid = (ok & ~k) & (under | firm);
    // The rest goes to the full test, but for weak rows that score under c3::bar here: these lose their line.
    uint32_t full = first(count) & ~k & ~mid;
    for (uint32_t g = _mm512_mask_cmp_ps_mask(full, x[c3::C3], vf(c3::bar), _CMP_LT_OQ); g; g &= g - 1)
      if (Ln& l = LN[me[__builtin_ctz(g)]]; l.s < c3::weak) l.no = 0, l.s = -1e9f, full ^= g & -g;
    squeeze(row + m, full, vi(me));
    m += __builtin_popcount(full);
    alignas(64) uint32_t u[5][16];
    put(u[0], sa);
    put(u[1], sb);
    put(u[2], x[c3::C3]);
    put(u[3], len);
    // Estimate of the pairs that sift.h would count as fitting: .4 len + .8 exp(CT3) - 4, held within 0 .. len.
    put(u[4], lesser(len, _mm512_cvtps_epi32(greater(vf(.4f) * vf(len) + vf(.8f) * vexp(x[c3::CT3]) - vf(4), vf(0)))));
    for (uint32_t g = k; g; g &= g - 1) {
      const int j = __builtin_ctz(g);
      settle(LN[me[j]], rg->out + rg->from[j], rg->from[j + 1] - rg->from[j], u[3][j], u[4][j], u[0][j], u[1][j],
             u[2][j]);
    }
    if (!mid) return;
    // Rows for the second look: their columns are appended to d, block numbers shifted by what d.b holds already.
    const VI had = vi((int)d.b.size()),
             v[] = {vi(me),
                    sa,
                    sb,
                    len,
                    _mm512_or_si512(vi(u[4]), _mm512_or_si512(_mm512_maskz_set1_epi32(under, Mid::UNDER),
                                                              _mm512_maskz_set1_epi32(firm, Mid::FIRM))),
                    add(f, had),
                    add(e, had),
                    as_i(c3::sum(c3::MID[0], x, 0, c3::C3, vf(0))),
                    as_i(c3::sum(c3::MID[1], x, 0, c3::C3, vf(0)))};
    for (int g = 0; g < Mid::N; g++) squeeze(d.q[g] + d.n, mid, v[g]);
    d.n += __builtin_popcount(mid);
    d.b.insert(d.b.end(), rg->out, rg->out + rg->from[count]);
  });
  return m;
}
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// dom2.h: predicts where the domains of a chain lie, from its C-alpha atoms, residue letters and confidence (pLDDT).
// The chain is divided into bins of about 12 residues; a bin is treated as one point, drawn towards its apolar
// residues.
// Cuts (bin boundaries) at which no unit is likely to end are dropped. A unit (candidate domain) is what lies between
// two cuts. A semi-Markov conditional random field (Sarawagi and Cohen, NIPS 2004) over units and linkers gives every
// unit a probability; its potentials are three small nets (units, cuts, linker bins) on contacts between the points,
// shape and composition. Likely inserts (a domain within another, its host) are scored on their own.
// Cuts are numbered 0 .. n; (a, b) is the unit between cuts a and b; a bin has the number of the cut behind it.
// Tables have a row per b and a lane per a; lanes past the end of a row hold anything and are masked where they matter.

#pragma once
#include "common.h"

namespace d2 {
// Sizes of the model and limits of the parse; lengths are in residues.
enum {
  BIN = 12,  // residues a bin
  H = 6,  // inner nodes of the net of units
  HB = 8,  // inner nodes of the net of cuts
  HL = 6,  // inner nodes of the net of linker bins
  NL = 4,  // unit inputs that are logarithms
  NQ = 5,  // unit inputs that are sums over bins
  NA = 3,  // unit inputs from each of the two cuts
  NK = 3,  // unit inputs of hosts, which the file holds and no step reads
  // Where each group of inputs starts among the inputs of the net of units (order: see MID).
  X0 = NL,
  Q0 = X0 + 5,
  A0 = Q0 + NQ,
  B0 = A0 + NA,
  K0 = B0 + NA,
  NF = K0 + NK,  // number of inputs of the net of units
  FB = 14,  // inputs of the net of cuts
  FL = 6,  // inputs of the net of linker bins
  NZ = 3,  // inputs of the insert score
  NG = 5,  // outputs of the net of cuts
  NM = 10,  // moments kept as running sums over bins
  MINSEG = 24,  // least span of a unit
  MAXSEG = 800,  // largest span of a unit
  MININS = 30,  // least insert
  MINPART = 10,  // least part of a host on one side of its insert
  MINHOST = 40,  // least host
  KPER = 300,  // inserts that are tried: 1 + L / KPER
  KMAX = 16,  // and no more than this
  MAXRES = 4400,  // longer chains are not parsed
  CAP = 512  // most units kept
};

// The weights as stored. W1, b1, W2, b2: net of units; B1, c1, B2, c2: net of cuts; L1, d1, L2, d2: net of linker bins;
// hz: the numbers of the insert score. Outputs of the net of cuts: unit to unit, unit to linker, linker to unit, unit
// to unit at an end of an insert; the cut is kept if the last output exceeds a threshold.
struct Model {
  float W1[NF][H], b1[H], W2[H], b2, B1[FB][HB], c1[HB], B2[HB][NG], c2[NG], L1[FL][HL], d1[HL], L2[HL], d2, hz[NZ + 1];
};

// Input of the net of units = (x - MID) * BY. Order: log2 of weight, contacts with the rest, spread; roundness; over
// the weight: contacts inside, before, behind, with the insert, 1; sums over the bins (K_Q); from the first and the
// last cut: folded residues beyond it, chain end, near contacts across; hosts: 1, insert length, distance of the bins
// beside it.
static const float MID[NF] = {6.6, 4.5, 4,   2.5, 1.7, .2,  .2, 0, .01, .5,  .35, .33,
                              0,   .4,  3.5, 0,   2,   3.5, 0,  2, 0,   6.6, 7};
static const float BY[NF] = {.7, .35, 1.5, 2, .6, 1.2, 1.2, 1.2, 60, 5, 5, 6, 10, 3, .28, 1, .7, .28, 1, .7, 1, .7, .5};

// TILT: power of the weight that is taken off the spread. ROUND = 3 * 2^(2/3): roundness lies in [4, 8), where the bits
// of a float are linear in its value.
const float TILT = 5.f / 3, ROUND = 4.7622f;

// Short names for operations on vectors of 16 floats (V) and 16 int32 (VI).
typedef __m512 V;
typedef __m512i VI;

static inline V vs(float x) { return _mm512_set1_ps(x); }

static inline V vl(const float* p) { return _mm512_loadu_ps(p); }

static inline void vst(float* p, V x) { _mm512_storeu_ps(p, x); }

static inline V fma_(V a, V b, V c) { return _mm512_fmadd_ps(a, b, c); }

static inline V fms_(V a, V b, V c) { return _mm512_fnmadd_ps(a, b, c); }  // c - a * b

static inline V vmax(V a, V b) { return _mm512_max_ps(a, b); }

static inline V vmin(V a, V b) { return _mm512_min_ps(a, b); }

static inline V rcp(V a) { return ss_rcp(a); }

static inline V clamp(V x, float a, float b) { return vmin(vmax(x, vs(a)), vs(b)); }

static inline V flt(VI x) { return _mm512_cvtepi32_ps(x); }

static inline VI bits(V x) { return _mm512_castps_si512(x); }

static inline V real(VI x) { return _mm512_castsi512_ps(x); }

static inline VI is(int x) { return _mm512_set1_epi32(x); }

static inline VI il(const int* p) { return _mm512_loadu_si512(p); }

static inline void ist(int* p, VI x) { _mm512_storeu_si512(p, x); }

static inline VI add(VI a, VI b) { return _mm512_add_epi32(a, b); }

static inline VI sub(VI a, VI b) { return _mm512_sub_epi32(a, b); }

// lane numbers 0 .. 15
static inline VI iota() { return _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0); }

// 16 bytes widened to int32 lanes
static inline VI bytes(const uint8_t* p) { return _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)p)); }

// Bits S .. S + W - 1 of every lane, as a float.
template <int S, int W> static inline V field(VI x) {
  return flt(_mm512_and_si512(_mm512_srli_epi32(x, S), is((1 << W) - 1)));
}

// mask of the first k lanes
static inline __mmask16 first(int k) { return k >= 16 ? 0xffff : k <= 0 ? 0 : (__mmask16)((1u << k) - 1); }

// lanes of k where a > b
static inline __mmask16 over(__mmask16 k, V a, V b) { return _mm512_mask_cmp_ps_mask(k, a, b, _CMP_GT_OQ); }

static inline V one(__mmask16 k) { return _mm512_maskz_mov_ps(k, vs(1)); }  // 1 in the lanes of k, else 0

static inline V len2(V u, V v, V w) { return fma_(u, u, fma_(v, v, w * w)); }  // squared length

// Approximate log2: exponent and mantissa bits of a float read as a number, linear between powers of two (Mitchell, IRE
// Trans Electron Comput EC-11:512, 1962).
static inline V lg(V x) { return fma_(flt(bits(x)), vs(1.f / (1 << 23)), vs(-127)); }

static inline V lg1(V x) { return lg(vmax(x + vs(1), vs(1))); }  // lg(1 + x), never under 0

const float ONE = 1 << 23;  // a step of 1 in the exponent of a float's bits

// 2 ^ (x / ONE - 127) by the reverse of lg (Schraudolph, Neural Comput 11:853, 1999), held between 2^-100 and 2^most.
static inline V pow2(V x, float most) { return real(_mm512_cvtps_epi32(clamp(x, 27 * ONE, (127 + most) * ONE))); }

// Inclusive running sums over the 16 lanes.
static inline VI prefix(VI x) {
  const VI z = _mm512_setzero_si512();
#define SS_STEP(k) x = add(x, _mm512_alignr_epi32(x, z, 16 - k));
  SS_STEP(1)
  SS_STEP(2)
  SS_STEP(4)
  SS_STEP(8)
#undef SS_STEP
  return x;
}

static inline V prefix(V x) {
  const VI z = _mm512_setzero_si512();
#define SS_STEP(k) x += real(_mm512_alignr_epi32(bits(x), z, 16 - k));
  SS_STEP(1)
  SS_STEP(2)
  SS_STEP(4)
  SS_STEP(8)
#undef SS_STEP
  return x;
}

static inline V last(V x) { return _mm512_permutexvar_ps(is(15), x); }  // lane 15 in all lanes

static inline VI last(VI x) { return _mm512_permutexvar_epi32(is(15), x); }

// Lane k gets lane k - 1 of x; lane 0 gets lane 15 of was, the vector before x.
static inline V before(V x, V was) { return real(_mm512_alignr_epi32(bits(x), bits(was), 15)); }

static inline VI before(VI x, VI was) { return _mm512_alignr_epi32(x, was, 15); }

// SC: scale of the inner nodes; LOG2E: log2(e); EVEN: exponent bias 127 less the mean of log2(1 + f) - f.
const float SC = 65536, LOG2E = 1.44269504f, EVEN = 127 - .057f;

// The nets as they are run. Logarithmic inputs are the upper 16 bits of a float and are multiplied in pairs by integer
// weights; what is summed over bins or depends on one cut is combined before the units are evaluated. Results are
// exponents of two times ONE, as pow2() takes them.
struct Net {
  int pair[NL / 2][H], zero[H];  // pair: two 16-bit weights a word; zero: removes the exponent bias
  float c[H], W[NF][H], bias[H], out[H], b2;  // out, b2: last layer
  float B1[FB][HB], c1[HB], B2[HB][NG], c2[NG], L1[FL][HL], d1[HL], L2[HL], d2, hz[NZ + 1];

  explicit Net(const Model& M) {
    memcpy(hz, M.hz, sizeof hz);
    for (int j = 0; j < H; j++) {
      double b = M.b1[j];
      for (int u = 0; u < NF; u++) {
        W[u][j] = M.W1[u][j] * BY[u] * SC;
        // The offsets MID go into the bias, but for inputs that only hosts have (contacts with the insert, K0 on).
        if (u != X0 + 3 && u < K0) b -= (double)M.W1[u][j] * BY[u] * MID[u];
      }
      W[0][j] -= TILT * W[2][j];  // spread less TILT * log weight, moved into the weights
      uint32_t z = 0;
      for (int u = 0; u < NL; u += 2) {
        // The upper 16 bits of a float keep 7 bits of the mantissa, so 1 in log2 is 128 there; weights are held in 16
        // bits.
        const int p = (int)std::lrint(std::clamp(W[u][j] / 128, -32000.f, 32000.f)),
                  q = (int)std::lrint(std::clamp(W[u + 1][j] / 128, -32000.f, 32000.f));
        pair[u / 2][j] = (int)((uint32_t)(uint16_t)p | (uint32_t)(uint16_t)q << 16);
        z -= 127u * 128 * (uint32_t)(p + q);  // takes off the exponent bias 127, in steps of 1/128
      }
      bias[j] = (float)(b * SC);
      zero[j] = (int)z;
      c[j] = W[X0 + 1][j] + W[X0 + 2][j] - W[X0][j];
      out[j] = M.W2[j] * LOG2E / SC * ONE;
    }
    b2 = (M.b2 * LOG2E + EVEN) * ONE;
    memcpy(B1, M.B1, sizeof B1);
    memcpy(c1, M.c1, sizeof c1);
    memcpy(L1, M.L1, sizeof L1);
    memcpy(d1, M.d1, sizeof d1);
    for (int j = 0; j < HB; j++)
      for (int o = 0; o < NG; o++) B2[j][o] = M.B2[j][o] * LOG2E * ONE;
    // EVEN is left out of the last output, the test for keeping a cut
    for (int o = 0; o < NG; o++) c2[o] = (M.c2[o] * LOG2E + (o < NG - 1 ? EVEN : 0)) * ONE;
    for (int j = 0; j < HL; j++) L2[j] = M.L2[j] * LOG2E;
    d2 = M.d2 * LOG2E;
  }
};

// A stretch that may be an insert.
struct Ins {
  int c, d;  // the cuts at its start and end
  float score;  // log odds
};

// Rows of Prep::row. R_ rows are indexed by all cuts (0 .. n0), K_ rows by the kept cuts (0 .. n). What is said of a
// bin stands at the number of the cut behind it.
enum {
  R_X,  // R_X, R_Y, R_Z: the point of the bin
  R_Y,
  R_Z,
  R_W,  // weight of the bin
  R_M,  // residues of the bin
  R_U,  // sum of u (see cuts()) over the bin, scaled
  R_UU,  // sum of u squared, scaled
  R_HYD,  // apolar residues
  R_CYS,  // Cys residues
  R_SURE,  // residues weighed by confidence
  R_TWO,  // contact with the bin two before
  R_NEAR,  // contact with the next bin
  R_FAR,  // far contacts a residue
  R_CUT,  // packed word of the cut (int; fields in cuts())
  R_D,  // diagonal of C0: far contacts before the cut
  R_R,  // last row of C0: far contacts with a bin before the cut
  R_PM,  // NM rows: running sums of the moments
  R_END = R_PM + NM,
  K_PM = R_END,  // from here on by kept cuts
  K_D = K_PM + NM,
  K_R,
  K_Q,  // NQ rows: running sums read by the net of units
  K_FOLD = K_Q + NQ,  // running sum of folded residues
  K_NEAR,
  K_G,
  K_LAM = K_G + 3,
  K_AT,
  K_POS,  // residue behind a kept cut (int; Prep::pos)
  K_END
};

// What is prepared of one chain before the units are scored. The pointers lead into the buffers of Scratch.
struct Prep {
  int L, n0, n, NP, K;  // residues, bins, stretches between kept cuts, row length, inserts
  bool pred, full;  // full: more stretches that may be inserts than are tried
  int *pos0, *pos;  // residue behind each cut, each kept cut
  float* row;  // row[k * NP + x], k from the enum above
  // C[b * NP + a]: contacts between a bin before cut a and a later one before cut b. C0: all cuts; C: kept cuts.
  float *C0, *C;
  Ins ins[KMAX];
  __mmask16 fine[MAXRES / BIN / 16 + 2];  // the cuts at which an insert may start or end

  float* r(int k) const { return row + k * NP; }
};

// The scratch buffers of one parse.
struct Scratch {
  Buf res, bin, band, cand, net, dp, act;
};

// Makes running sums over the residues (weighted coordinates; counts packed in bit fields), a word that describes a cut
// before each residue, and the cuts P.pos0: one in every window of BIN residues, at the cheapest place. u: log of the
// squared distance of the residues two before and two behind; bend: how much u changes round the cut; reach: the same
// log over ten residues. PRED: the chain carries a confidence. Returns the sums in sum, in rows of LP ints.
template <bool PRED> static inline void cuts(const Chain& c, Prep& P, Scratch& S, int*& sum, int& LP) {
  const int L = c.L;
  LP = (L + 95) & ~63;
  // Rows of sum: 0 .. 2 weighted x, y, z (bits of floats); 3 packed counts; 4 confidence (PRED); 5 (word) the cut
  // before each residue. Behind them price (16 bits a residue) and oily (a byte a residue).
  sum = S.res.get<int>(LP * 7 + 64) + 16;
  int* word = sum + 5 * LP;
  uint16_t* price = (uint16_t*)(word + LP);
  uint8_t* oily = (uint8_t*)(price + LP);

  enum { HYD = 1, CYS = 1 << 5 };  // C F I L M V W Y count as apolar

  // Tables by letter (index in AA1): ta0, ta1 give the count bits, oil what an apolar neighbour adds to the price of a
  // cut.
  const VI ta0 = _mm512_set_epi32(0, 0, 0, 0, 0, HYD, HYD, 0, HYD, 0, 0, HYD, 0, 0, HYD | CYS, 0),
           ta1 = _mm512_set_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, HYD, HYD, HYD, 0),
           oil = _mm512_castsi256_si512(_mm256_setr_epi8(0, 25, 0, 0, 25, 0, 0, 25, 0, 25, 25, 0, 0, 0, 0, 0, 0, 25, 25,
                                                         25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  for (int i = 0; i < L; i += 64) {  // apolar residues among the four round a cut
    auto at = [&](int o) {
      const __mmask64 k = (L - i - o >= 64  ? ~0ull
                           : L - i - o <= 0 ? 0
                                            : (1ull << (L - i - o)) - 1) &
                          (i + o < 0 ? ~0ull << -o : ~0ull);
      return _mm512_maskz_permutexvar_epi8(k, _mm512_maskz_loadu_epi8(k, c.aa + i + o), oil);
    };
    _mm512_storeu_si512(oily + i, _mm512_add_epi8(_mm512_add_epi8(at(-2), at(-1)), _mm512_add_epi8(at(0), at(1))));
  }
  const float *ax = c.x[A_CA], *ay = c.y[A_CA], *az = c.z[A_CA];
  const V ox = vs(ax[L / 2]), oy = vs(ay[L / 2]), oz = vs(az[L / 2]);  // origin: C-alpha of the middle residue
  V sx = vs(0), sy = sx, sz = sx;
  VI s1 = is(0), s2 = s1, uo = s1, eo = s1;
  // Residues i .. i + 15. edge: the masked form for the ends of the chain.
  auto sixteen = [&](int i, auto edge) __attribute__((always_inline)) {
    const __mmask16 in = edge ? first(L - i) : 0xffff, prev = edge && !i ? in & 0xfffe : in;
    // Coordinates o residues before (lo) or behind (hi); past an end of the chain the first or last residue stands in.
    auto lo = [&](const float* p, int o) {
      return edge ? _mm512_mask_loadu_ps(vs(p[0]), ~first(o - i), p + i - o) : vl(p + i - o);
    };
    auto hi = [&](const float* p, int o) {
      return edge ? _mm512_mask_loadu_ps(vs(p[L - 1]), first(L - o - i), p + i + o) : vl(p + i + o);
    };
    // Fixed-point log2 from the bits of a float: shifted right by `by`, less `from`, held in 0 .. most.
    auto log = [](V v, int by, int from, int most) {
      return _mm512_min_epi32(_mm512_max_epi32(sub(_mm512_srli_epi32(bits(v), by), is(from)), is(0)), is(most));
    };
    const V X = vl(ax + i), Y = vl(ay + i), Z = vl(az + i), x1 = lo(ax, 1), y1 = lo(ay, 1), z1 = lo(az, 1);
    // A step of over 4.4 A from the previous C-alpha is a break.
    const __mmask16 brk = over(prev, len2(X - x1, Y - y1, Z - z1), vs(19.4f));
    const VI reach = log(len2(lo(ax, 5) - hi(ax, 4), lo(ay, 5) - hi(ay, 4), lo(az, 5) - hi(az, 4)), 17, 131 << 6, 511),
             // un: u of the residue behind
             un = log(len2(x1 - hi(ax, 3), y1 - hi(ay, 3), z1 - hi(az, 3)), 19, 131 << 4, 63);
    if (edge && !i) uo = _mm512_permutexvar_epi32(is(0), un);
    // um: u of the residues on both sides of the cut. w1 packs what is summed: apolar from bit 0, Cys from 5, u from
    // 10, u * u / 64 from 21.
    const VI u = before(un, uo), en = _mm512_abs_epi32(sub(un, u)),
             bend = add(add(en, before(en, eo)), _mm512_alignr_epi32(en, eo, 14)),
             um = add(u, _mm512_alignr_epi32(un, uo, 14)), aa = _mm512_permutex2var_epi32(ta0, bytes(c.aa + i), ta1),
             w1 =
                 _mm512_ternarylogic_epi32(aa, _mm512_slli_epi32(u, 10),
                                           _mm512_slli_epi32(_mm512_srli_epi32(_mm512_mullo_epi16(u, u), 6), 21), 0xfe);
    uo = un;
    eo = en;
    // Word of the cut: bit 0 break, 1-7 um, 8-15 bend, 16-24 reach, 25-31 doubt (PRED).
    VI cw = _mm512_ternarylogic_epi32(_mm512_slli_epi32(um, 1), _mm512_slli_epi32(bend, 8),
                                      _mm512_slli_epi32(reach, 16), 0xfe);
    if (PRED) {
      // q: pLDDT above 40. Running sums of min(q, 30) from bit 0 and of q from bit 10. Doubt: 100 less the lower pLDDT
      // beside the cut.
      const VI p = _mm512_min_epi32(bytes(c.plddt + i), is(100)), q = _mm512_max_epi32(sub(p, is(40)), is(0)),
               pm = _mm512_cvtepu8_epi32(_mm_mask_loadu_epi8(_mm_set1_epi8(100), prev, c.plddt + i - 1)),
               p2 = add(prefix(_mm512_or_si512(_mm512_min_epi32(q, is(30)), _mm512_slli_epi32(q, 10))), s2);
      cw = _mm512_or_si512(cw, _mm512_slli_epi32(sub(is(100), _mm512_min_epi32(p, pm)), 25));
      ist(sum + 4 * LP + i, p2);
      s2 = last(p2);
    }
    ist(word + i, _mm512_mask_or_epi32(cw, brk, cw, is(1)));
    // Price of a cut before the residue: higher among apolar residues, lower where reach and bend are large and at a
    // break. Its low four bits stay free for the place in the window. No cut before the last two residues (0xffff).
    VI pr = sub(_mm512_slli_epi32(sub(add(bytes(oily + i), is(850)), add(reach, bend)), 2), bend);
    pr = _mm512_slli_epi32(_mm512_max_epi32(_mm512_mask_sub_epi32(pr, brk, pr, is(768)), is(0)), 4);
    _mm256_storeu_si256((__m256i*)(price + i),
                        _mm512_cvtepi32_epi16(edge ? _mm512_mask_mov_epi32(is(0xffff), first(L - 2 - i), pr) : pr));
    // Weight of a residue in the point of its bin: 1 if apolar, else 0.15.
    const V w = _mm512_mask_mov_ps(_mm512_maskz_mov_ps(in, vs(.15f)), _mm512_mask_test_epi32_mask(in, aa, aa), vs(1));
    const V px = prefix((X - ox) * w) + sx, py = prefix((Y - oy) * w) + sy, pz = prefix((Z - oz) * w) + sz;
    const VI p1 = add(prefix(w1), s1);
    ist(sum + i, bits(px));
    ist(sum + LP + i, bits(py));
    ist(sum + 2 * LP + i, bits(pz));
    ist(sum + 3 * LP + i, p1);
    sx = last(px);
    sy = last(py);
    sz = last(pz);
    s1 = last(p1);
  };
  int i = 16;
  sixteen(0, std::true_type());
  // The unmasked form reads residues i - 5 .. i + 19.
  for (; i + 20 <= L; i += 16) sixteen(i, std::false_type());
  for (; i < L; i += 16) sixteen(i, std::true_type());
  _mm256_storeu_si256((__m256i*)(price + i), _mm256_set1_epi8(-1));
  const int NP = P.NP = (L / BIN + 4 + 31) & ~15;  // length of a row, a multiple of 16
  P.pos0 = S.bin.get<int>(NP * (K_END + 1) + 48) + 16;
  P.row = (float*)(P.pos0 + NP);
  P.pos = (int*)P.r(K_POS);
  // Added to the prices of a window: the lane number in the low four bits and a little more away from the middle, so
  // that ties go to the middle; lanes 12 .. 15 lie outside the window and saturate to 0xffff.
  const __m256i tie = _mm256_setr_epi16(112, 97, 82, 51, 36, 21, 6, 39, 56, 73, 90, 123, -1, -1, -1, -1),
                lane = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  auto least = [](__m256i v) {  // least of 16 unsigned words
    return _mm_cvtsi128_si32(
               _mm_minpos_epu16(_mm_min_epu16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)))) &
           0xffff;
  };
  int n = 0, *pos = P.pos0;
  pos[-1] = pos[0] = 0;
  // One cut a window. A bin has three residues or more: places nearer to the last cut are masked and the least is taken
  // again; a window without a place (0xffff) gets no cut.
  for (int a = BIN - 4; a + 2 < L; a += BIN) {
    const __m256i v = _mm256_adds_epu16(_mm256_loadu_si256((const __m256i*)(price + a)), tie);
    int m = least(v);
    if (a + (m & 15) < pos[n] + 3)
      m = least(_mm256_or_si256(v, _mm256_cmpgt_epi16(_mm256_set1_epi16(pos[n] + 3 - a), lane)));
    pos[n + 1] = a + (m & 15);
    n += m != 0xffff;
  }
  pos[++n] = L;  // the last cut lies behind the chain
  P.n0 = n;
  for (int x = n + 1; x < NP; x += 16) _mm512_mask_storeu_epi32(pos + x, first(NP - x), is(L));
}

// Contact of two points at squared distance d2 (A^2): 0.25 wa wb up to 8 A, falling linearly in d2 to none at 16 A.
static inline V touch(V d2, V wa, V wb) {
  return vmin(vmax(fms_(d2, wb * vs(.25f / 192), wb * vs(.25f * 256 / 192)), vs(0)), wb * vs(.25f)) * wa;
}

// Fills the rows R_X .. R_NEAR, R_CUT and R_PM: points, weights and counts of the bins, contacts of near bins, the
// words of the cuts, and running sums of the moments. sum, LP: from cuts().
static inline void bins(Prep& P, const int* sum, int LP) {
  const int n = P.n0;
  V run[NM], was[4];
  VI old[5];
  for (auto& v : run) v = vs(0);
  for (auto& v : was) v = vs(0);
  for (auto& v : old) v = is(0);
  for (int x = 0; x <= n; x += 16) {
    const VI p1 = il(P.pos0 + x), at = sub(p1, is(1));
    VI g[5];
    const __mmask16 in = first(n + 1 - x) & (x ? 0xffff : 0xfffe);  // cut 0 has no bin before it
    // Each bin: the running sum at its last residue less that of the bin before.
    for (int u = 0; u < 4 + P.pred; u++) {
      const VI t = _mm512_mask_i32gather_epi32(is(0), in, at, sum + u * LP, 4), b = before(t, old[u]);
      old[u] = t;
      g[u] = u < 3 ? bits(real(t) - real(b)) : _mm512_maskz_sub_epi32(in, t, b);
    }
    ist((int*)P.r(R_CUT) + x, _mm512_mask_i32gather_epi32(is(0), in & first(n - x), p1, sum + 5 * LP, 4));
    // m: residues; k: 1 / sum of the residue weights, so that X, Y, Z is their weighted mean; w: weight of the bin, its
    // residues, in chains with a confidence each counted by pLDDT (0 at 40, 1 from 70 on) with a small floor.
    const V m = flt(sub(p1, il(P.pos0 + x - 1))), hyd = field<0, 5>(g[3]),
            k = _mm512_maskz_div_ps(in, vs(1), fma_(hyd, vs(.85f), m * vs(.15f))), X = real(g[0]) * k,
            Y = real(g[1]) * k, Z = real(g[2]) * k,
            w = P.pred ? fma_(field<0, 10>(g[4]), vs(1 / 30.f), m * vs(1e-3f)) : m;
    auto put = [&](int u, V v) { vst(P.r(u) + x, v); };
    put(R_X, X);
    put(R_Y, Y);
    put(R_Z, Z);
    put(R_W, w);
    put(R_M, m);
    put(R_HYD, hyd);
    put(R_CYS, field<5, 5>(g[3]));
    put(R_U, field<10, 11>(g[3]) * vs(1 / 64.f));
    put(R_UU, field<21, 11>(g[3]) * vs(1 / 64.f));
    put(R_SURE, P.pred ? field<10, 11>(g[4]) * vs(1 / 60.f) : m);
    auto two = [](V v, V o) { return real(_mm512_alignr_epi32(bits(v), bits(o), 14)); };
    // R_NEAR[x]: contact of bins x and x + 1, hence stored one place back. R_TWO[x]: contact of bins x and x - 2.
    vst(P.r(R_NEAR) + x - 1,
        touch(len2(X - before(X, was[0]), Y - before(Y, was[1]), Z - before(Z, was[2])), w, before(w, was[3])));
    put(R_TWO, touch(len2(X - two(X, was[0]), Y - two(Y, was[1]), Z - two(Z, was[2])), w, two(w, was[3])));
    was[0] = X;
    was[1] = Y;
    was[2] = Z;
    was[3] = w;
    // Moments: weight, first and second order; a bin has a spread of 0.3 A^2 an axis round its point.
    const V wx = w * X, wy = w * Y, wz = w * Z, s = w * vs(.3f),
            t[NM] = {w, wx, wy, wz, fma_(wx, X, s), fma_(wy, Y, s), fma_(wz, Z, s), wx * Y, wx * Z, wy * Z};
    for (int u = 0; u < NM; u++) {
      const V v = prefix(t[u]) + run[u];
      put(R_PM + u, v);
      run[u] = last(v);
    }
  }
  P.r(R_NEAR)[n] = 0;
  // cut_inputs() reads up to two entries past n; they are zeroed where the loop above has not written them.
  if ((n & 15) >= 14)
    for (int u = R_X; u <= R_TWO; u++) P.r(u)[n + 1] = P.r(u)[n + 2] = 0;
}

// Fills C0 from the contacts of bins two or more apart, its diagonal R_D and last row R_R, and R_FAR, the far contacts
// of a bin per residue. Also reserves the room of P.C.
static inline void band(Prep& P, Scratch& S) {
  const int n = P.n0, NP = P.NP;
  float* C = P.C0 = S.band.get<float>((size_t)(2 * n + 4) * NP);
  P.C = C + (n + 1) * NP;
  const float *cx = P.r(R_X), *cy = P.r(R_Y), *cz = P.r(R_Z), *cw = P.r(R_W);
  float* D = P.r(R_D);
  V tot = vs(0);
  for (int b = 0; b < 3; b++) vst(C + b * NP, tot), D[b] = 0;
  for (int b = 3; b <= n; b++) {
    float* o = C + b * NP;
    const int top = b & ~15;
    // A new group of 16 lanes begins: the row above gets its total there, its value for every a past its end.
    if (b == top) vst(o - NP + b, tot);
    const V x = vs(cx[b]), y = vs(cy[b]), z = vs(cz[b]), w = vs(cw[b]);
    V run = vs(0);
    for (int a = 0; a <= top; a += 16) {
      const V t = _mm512_maskz_mov_ps(first(b - 1 - a),
                                      touch(len2(vl(cx + a) - x, vl(cy + a) - y, vl(cz + a) - z), vl(cw + a), w)),
              v = prefix(t) + run;
      run = last(v);
      vst(o + a, v + vl(o - NP + a));
    }
    tot += run;
    D[b] = tot[0];
  }
  V r0 = vs(0), d0 = r0;
  for (int x = 0; x <= n; x += 16) {
    const __mmask16 in = first(n + 1 - x) & (x ? 0xffff : 0xfffe);
    const V R = vl(C + n * NP + x), E = vl(D + x);
    vst(P.r(R_R) + x, R);
    // Far contacts of a bin with later bins (step of R) and with earlier ones (step of D), over its residues.
    vst(P.r(R_FAR) + x, _mm512_maskz_div_ps(in, R - before(R, r0) + (E - before(E, d0)), vl(P.r(R_M) + x)));
    r0 = R;
    d0 = E;
  }
  if ((n & 15) == 15) P.r(R_FAR)[n + 1] = 0;
}

// The FB inputs f of the cuts x .. x + 15 and the FL inputs g of the bins before them, scaled to about unit range.
static inline void cut_inputs(const Prep& P, int x, V* f, V* g) {
  auto r = [&](int u, int o = 0) { return vl(P.r(u) + x + o); };
  const VI cw = il((const int*)P.r(R_CUT) + x);
  const V m = r(R_M), k = rcp(vmax(m, vs(1))), k1 = rcp(vmax(r(R_M, 1), vs(1))), pos = flt(il(P.pos0 + x)),
          rest = vs(P.L) - pos, far = r(R_FAR), next = r(R_FAR, 1), hyd = r(R_HYD) * k;
  f[0] = fma_(field<1, 7>(cw), vs(.03f), vs(-2));  // u on both sides of the cut
  f[1] = fma_(field<8, 8>(cw), vs(.04f), vs(-1));  // bend
  f[2] = fma_(field<16, 9>(cw), vs(.0125f), vs(-3.5f));  // reach
  f[3] = field<0, 1>(cw);  // break
  f[4] = field<25, 7>(cw) * vs(.03f);  // doubt
  // contacts across of the bins beside the cut
  f[5] = fma_(lg1(r(R_NEAR) + r(R_TWO, 1) + r(R_TWO, 2)), vs(.7f), vs(-1.5f));
  f[6] = fma_(lg1(r(R_R) - r(R_D)), vs(.35f), vs(-2));  // far contacts across the cut
  f[7] = fma_(lg1(r(R_D)), vs(.3f), vs(-2));  // far contacts before it
  f[8] = fma_(lg1(vs(P.r(R_D)[P.n0]) - r(R_R)), vs(.3f), vs(-2));  // far contacts behind it
  f[9] = fma_(vmin(far, next), vs(.4f), vs(-1));  // far contacts a residue, the looser side
  f[10] = fma_(lg1(vmin(pos, rest)), vs(.5f), vs(-3));  // residues to the nearer end of the chain
  f[11] = fma_(fma_(r(R_HYD, 1), k1, hyd), vs(3), vs(-2));  // apolar shares of the two bins beside the cut
  f[12] = fma_(fma_(r(R_U), k, r(R_U, 1) * k1), vs(2), vs(-2));  // mean u of the two bins
  f[13] = fma_(vmax(far, next), vs(.3f), vs(-1.5f));  // far contacts a residue, the tighter side
  g[0] = m * vs(.08f);  // residues of the bin
  g[1] = fms_(r(R_SURE) * k, vs(1.8f), vs(1.8f));  // lack of confidence
  g[2] = far * vs(.4f);  // far contacts a residue
  g[3] = hyd * vs(3);  // apolar share
  // far contacts of the bins beside it
  g[4] = (_mm512_maskz_loadu_ps(x ? 0xffff : 0xfffe, P.r(R_FAR) + x - 1) + next) * vs(.2f);
  g[5] = lg1(vmin(pos - m, rest)) * vs(.17f);  // residues from the bin to the nearer end of the chain
}

// A net with one inner layer of NH rectified nodes, run on 16 lanes at once: NI inputs x, NO outputs out. W2 is laid
// out as [NH][NO].
template <int NI, int NH, int NO> static inline void small_net(const V* x, const float (*W1)[NH], const float* b1,
                                                               const float* W2, const float* b2, V* out) {
  V h[NH];
  for (int j = 0; j < NH; j++) h[j] = vs(b1[j]);
  for (int u = 0; u < NI; u++)
    for (int j = 0; j < NH; j++) h[j] = fma_(x[u], vs(W1[u][j]), h[j]);
  for (int o = 0; o < NO; o++) out[o] = vs(b2[o]);
  for (int j = 0; j < NH; j++) {
    const V t = vmax(h[j], vs(0));
    for (int o = 0; o < NO; o++) out[o] = fma_(t, vs(W2[j * NO + o]), out[o]);
  }
}

// Runs the nets of cuts and linker bins, keeps the cuts whose last output is over bar (log odds) and both chain ends,
// and compacts to the kept cuts what the units read: running sums of u, its square, apolar residues, Cys, residues with
// many far contacts (K_Q), of folded residues, and of the logs of the linker potentials. Units lie between the kept
// cuts; inserts may lie between all cuts that P.fine allows.
static inline void thin(Prep& P, const Net& N, float bar) {
  const int n0 = P.n0, NP = P.NP;
  int n = 0;
  V run[NQ + 2];
  __mmask16 keep[MAXRES / BIN / 16 + 2];
  for (auto& v : run) v = vs(0);
  for (int x = 0; x <= n0; x += 16) {
    V f[FB], l[FL], g[NG], lam;
    cut_inputs(P, x, f, l);
    small_net<FB, HB, NG>(f, N.B1, N.c1, &N.B2[0][0], N.c2, g);
    small_net<FL, HL, 1>(l, N.L1, N.d1, N.L2, &N.d2, &lam);
    // Kept: last output over bar (scaled to log2 x ONE); the first cut and the last cut n0 always stay.
    const __mmask16 k = keep[x >> 4] =
        over(first(n0 - x), g[NG - 1], vs(bar * LOG2E * ONE)) | (x == 0) | (n0 - x < 16 ? 1 << (n0 - x) : 0);
    // Cuts that may bound an insert: MINPART or more residues from either chain end, last output over 0.
    P.fine[x >> 4] =
        over(_mm512_cmple_epu32_mask(sub(il(P.pos0 + x), is(MINPART)), is(P.L - 2 * MINPART)), g[NG - 1], vs(0));
    auto r = [&](int u) { return vl(P.r(u) + x); };
    auto put = [&](int u, V v) { vst(P.r(u) + n, _mm512_maskz_compress_ps(k, v)); };
    // Terms of the running sums, one per bin. The log of a linker potential is at least -20; cut 0 has no bin before
    // it.
    const V m = r(R_M), far = r(R_FAR) * m,
            t[NQ + 2] = {r(R_U),
                         r(R_UU),
                         r(R_HYD),
                         r(R_CYS),
                         vmin(far * vs(.25f), m),
                         vmin(far, m),
                         _mm512_maskz_max_ps(x ? 0xffff : 0xfffe, lam, vs(-20))};
    for (int u = 0; u < NQ + 2; u++) {
      const V v = prefix(t[u]) + run[u];
      put(u <= NQ ? K_Q + u : K_LAM, v);
      run[u] = last(v);
    }
    for (int u = 0; u < NM; u++) put(K_PM + u, r(R_PM + u));
    for (int u = 0; u < 3; u++) put(K_G + u, pow2(g[u], 8));  // potentials of the cut, at most 2^8
    put(K_D, r(R_D));
    put(K_R, r(R_R));
    put(K_NEAR, f[5]);
    put(K_AT, real(add(iota(), is(x))));
    put(K_POS, real(il(P.pos0 + x)));
    n += __builtin_popcount(k);
  }
  P.n = --n;  // number of the last kept cut
  ist(P.pos + n + 1, is(P.L));
  const int* at = (const int*)P.r(K_AT);
  // The contact table C0, reduced to the rows and lanes of the kept cuts, becomes C.
  for (int b = 0; b <= n; b++) {
    const float* s = P.C0 + at[b] * NP;
    float* o = P.C + b * NP;
    for (int a = 0; a <= at[b]; a += 16)
      vst(o, _mm512_maskz_compress_ps(keep[a >> 4], vl(s + a))), o += __builtin_popcount(keep[a >> 4]);
  }
  V was = vs(0);
  // The running sums of logs become the linker potential between neighbouring kept cuts, at most 2^16.
  for (int x = 0; x <= n; x += 16) {
    const V v = vl(P.r(K_LAM) + x);
    vst(P.r(K_LAM) + x, pow2(fma_(v - before(v, was), vs(ONE), vs(EVEN * ONE)), 16));
    was = v;
  }
}

// Tests the stretches (c .. c + 15, d) as inserts: the bins on either side lie near each other (under 625 A^2) and more
// than 3 contacts jump over the stretch. f: logs of its contacts with the rest, of those inside, of the lesser of
// inside and jumping. Returns the lanes that pass. c, d number all cuts.
static inline __mmask16 hole(const Prep& P, int c, int d, V* f) {
  const float *D = P.r(R_D), *R = P.r(R_R), *X = P.r(R_X) + c;
  const VI p = il(P.pos0 + c);
  const int x = d + 1;
  const V C = vl(P.C0 + d * P.NP + c), Rc = vl(R + c), jump = Rc - C, in = vs(D[d]) - C,
          e = len2(vl(X) - vs(P.r(R_X)[x]), vl(X + P.NP) - vs(P.r(R_Y)[x]), vl(X + 2 * P.NP) - vs(P.r(R_Z)[x]));
  // One unsigned compare: the stretch has MININS to MAXSEG - MINHOST residues.
  const __mmask16 k =
      _mm512_mask_cmple_epu32_mask(P.fine[c >> 4], sub(is(P.pos0[d] - MININS), p), is(MAXSEG - MINHOST - MININS));
  f[0] = lg(vmax(C + C - vl(D + c) - Rc + vs(R[d] - D[d] + 3), vs(3)));
  f[1] = lg(vmax(in, vs(0)) + vs(5));
  f[2] = lg(vmax(vmin(in, jump), vs(0)) + vs(5));
  return over(over(_mm512_mask_cmpge_epi32_mask(k, p, is(MINPART)), jump, vs(3)), vs(625), e);
}

// Fills P.ins with the likeliest inserts, at most min(1 + L / KPER, KMAX). The score is the log odds that the stretch
// is an insert of a domain, linear in the inputs of hole() with weights N.hz; it must be over bar.
static inline void inserts(Prep& P, const Net& N, Scratch& S, float bar) {
  // room: most candidates that are collected
  const int L = P.L, n = P.n0, *pos = P.pos0, room = 8 * CAP;
  P.K = 0;
  if (L < MININS + MINHOST) return;
  float* sc = S.cand.get<float>(3 * (room + 16));
  int *ca = (int*)sc + room + 16, *cd = ca + room + 16, m = 0;
  // Appends the candidates (c .., d) of one last cut d: score sc, first cut ca, last cut cd.
  auto row = [&](int d, int c) {
    for (; c < d; c += 16) {
      V f[NZ];
      __mmask16 k = hole(P, c, d, f);
      const V e = fma_(f[0], vs(N.hz[0]), fma_(f[1], vs(N.hz[1]), fma_(f[2], vs(N.hz[2]), vs(N.hz[3]))));
      k = over(k, e, vs(bar));
      vst(sc + m, _mm512_maskz_compress_ps(k, e));
      ist(ca + m, _mm512_maskz_compress_epi32(k, add(iota(), is(c))));
      ist(cd + m, is(d));
      m = std::min<int>(m + __builtin_popcount(mask_bits(k)), room);
    }
  };
  for (int x = 0, lo = 0; x < n; x += 16)
    for (unsigned q = mask_bits(_mm512_mask_cmpge_epi32_mask(P.fine[x >> 4], il(pos + x), is(MINPART + MININS))); q;
         q &= q - 1) {
      const int d = x + __builtin_ctz(q);
      // lo: the first group of sixteen lanes that holds a cut within MAXSEG - MINHOST residues of d.
      while (pos[d] - pos[lo + 15] > MAXSEG - MINHOST) lo += 16;
      row(d, lo);
    }
  if (m == room) limit_note("room", "% chains had more likely inserts than dom2.h looks at");
  P.full = m == room;
  // Take the best candidate in turn; candidates with both ends within 18 residues of its ends count as the same and go.
  for (const int most = std::min<int>(1 + L / KPER, KMAX); m;) {
    int at = 0;
    for (int k = 1; k < m; k++)
      if (sc[k] > sc[at]) at = k;
    const int c = ca[at], d = cd[at];
    P.ins[P.K++] = {c, d, sc[at]};
    if (P.K == most) break;
    int o = 0;
    for (int k = 0; k < m; k++) {
      sc[o] = sc[k];
      ca[o] = ca[k];
      cd[o] = cd[k];
      o += std::abs(pos[ca[k]] - pos[c]) > 18 || std::abs(pos[cd[k]] - pos[d]) > 18;
    }
    m = o;
  }
}

// All steps before the sums over parses: cuts, bins, contacts, kept cuts, inserts. Needs MINSEG <= c.L <= MAXRES. bar:
// least log odds of a kept cut; hole: least log odds of an insert. Predicted and solved chains both get inserts.
static inline void prepare(const Chain& c, const Net& N, Prep& P, Scratch& S, float bar, float hole) {
  int *sum, LP;
  P.L = c.L;
  P.pred = c.predicted;
  P.full = false;
  if (c.predicted) cuts<true>(c, P, S, sum, LP);
  else cuts<false>(c, P, S, sum, LP);
  bins(P, sum, LP);
  band(P, S);
  thin(P, N, bar);
  inserts(P, N, S, hole);
}

// What units() reads of one side of a unit: once by first cut (a lane) and once by last cut (the row).
struct Side {
  const float *pm, *O, *Q;  // moment sums (NM rows of NP); contact term; H rows of NP
  const int* A;  // whole-number parts of the hidden nodes, H rows of NP
};

// Writes the potentials of the units (a .. a + 15, b) and (a .. a + 15, b + 1) to T[off[b] + a] and T[off[b + 1] + a].
// f: tables by first cut, l: by last cut. Units with fewer than MINSEG or more than MAXSEG residues between their cuts
// get 0.
static inline __attribute__((always_inline)) void units(const Prep& P, const Net& N, const Side& f, const Side& l,
                                                        int a, int b, float* T, const int* off) {
  const int NP = P.NP;
  VI p[2][NL / 2];
  V C[2], iw[2], o[2];
  // two(x, y) puts the upper 16 bits of the floats x (low half) and y (high half) into each lane: a pair of coarse
  // logarithms for one 16-bit dot-product step.
  const VI hi = _mm512_set_epi16(63, 31, 61, 29, 59, 27, 57, 25, 55, 23, 53, 21, 51, 19, 49, 17, 47, 15, 45, 13, 43, 11,
                                 41, 9, 39, 7, 37, 5, 35, 3, 33, 1);
  auto two = [&](V x, V y) { return _mm512_permutex2var_epi16(bits(x), hi, bits(y)); };
  // Per row: weight W, contacts with the rest O, spread i1 (trace of the second moments about the centre) and roundness
  // 4 + i3 (ROUND / i1)^3, where i3 is their determinant.
  for (int r = 0; r < 2; r++) {
    auto s = [&](int u) { return vs(l.pm[u * NP + b + r]) - vl(f.pm + u * NP + a); };
    const V W = vmax(s(0), vs(1)), k = iw[r] = rcp(W), c = C[r] = vl(P.C + (b + r) * NP + a),
            O = vmax(fma_(c, vs(2), vl(f.O + a) + vs(l.O[b + r])), vs(1)), x = s(1), y = s(2), z = s(3), mx = x * k,
            my = y * k, mz = z * k, xx = fms_(x, mx, s(4)), yy = fms_(y, my, s(5)), zz = fms_(z, mz, s(6)),
            xy = fms_(x, my, s(7)), xz = fms_(x, mz, s(8)), yz = fms_(y, mz, s(9)), i1 = xx + yy + zz,
            i3 = fma_(xy + xy, xz * yz, fms_(yy, xz * xz, fms_(xx, yz * yz, zz * fms_(xy, xy, xx * yy)))),
            j = vs(ROUND) / i1;
    p[r][0] = two(W, O);
    p[r][1] = two(i1, fma_(i3 * j, j * j, vs(4)));
    o[r] = vs(N.b2);
  }
  // Hidden nodes: the logarithms times whole weights plus the whole parts of both cuts, plus the sums over the bins
  // divided by the weight; negative values become 0, then the output weight.
  for (int j = 0; j < H; j++) {
    const V q = vl(f.Q + j * NP + a), w = vs(N.c[j]), w2 = vs(N.out[j]);
    const VI g = il(f.A + j * NP + a), t0 = is(N.pair[0][j]), t1 = is(N.pair[1][j]);
    for (int r = 0; r < 2; r++) {
      const VI s = _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(add(g, is(l.A[j * NP + b + r])), p[r][0], t0), p[r][1], t1);
      o[r] = fma_(vmax(fma_(fma_(C[r], w, vs(l.Q[j * NP + b + r]) - q), iw[r], flt(s)), vs(0)), w2, o[r]);
    }
  }
  const VI pa = il(P.pos + a);
  // One unsigned compare checks the span; a potential is at most 2^40.
  for (int r = 0; r < 2; r++)
    vst(T + off[b + r] + a,
        _mm512_maskz_mov_ps(_mm512_cmple_epu32_mask(sub(is(P.pos[b + r] - MINSEG), pa), is(MAXSEG - MINSEG)),
                            pow2(o[r], 40)));
}

// A unit between the cuts a and b with probability p.
struct Unit {
  int a : 16, b : 16;
  float p;
};

// Result of posterior(): m units, which lie in its Scratch.
struct Post {
  int m;
  Unit* u;
};

// Probabilities of all units. Sums over the parses of what lies behind each cut are carried back row by row (one for "a
// unit has just ended", one for "a linker has") and rescaled when they grow or shrink; their shares are the chances of
// steps, which carry probabilities forward. thr: least probability of a unit that is listed.
static Post posterior(const Prep& P, const Net& N, Scratch& S, float thr) {
  const int n = P.n, NP = P.NP;
  float* w = S.net.get<float>(NP * (4 * H + 10));
  float *Qa = w, *Qb = Qa + H * NP;
  int *Aa = (int*)Qb + H * NP, *Ab = Aa + H * NP, *low = Ab + H * NP;
  // end: probability that a unit ends at a cut. Backward sums by cut: out, outL: a unit, a linker starts at the cut;
  // sD: a unit has ended there; ex: the power of two that was taken out of the sums of that row.
  float *Oa = (float*)low + NP, *Ob = Oa + NP, *acc = Ob + NP, *end = acc + NP, *out = end + NP, *outL = out + NP,
        *sD = outL + NP;
  int *ex = (int*)sD + NP, *off = ex + NP, wide = 16;  // wide: floats per row of T, what is within reach
  const float *g0 = P.r(K_G), *g1 = g0 + NP, *g2 = g1 + NP, *lam = P.r(K_LAM), *D = P.r(K_D), *R = P.r(K_R),
              *W = P.r(K_PM);
  // What each hidden node gets from one cut alone, as first cut (Qa, Aa, Oa) and as last cut (Qb, Ab, Ob): Q is divided
  // by the weight of the unit later, A is a whole number added as it is, O enters the contacts with the rest.
  for (int x = 0; x <= n + 1; x += 16) {
    V q[NQ];
    for (int k = 0; k < NQ; k++) q[k] = vl(P.r(K_Q + k) + x);
    // near: the scale and the middle of input 5 of cut_inputs() are undone.
    const V d = vl(D + x), r = vl(R + x), f = vl(P.r(K_FOLD) + x),
            near = fma_(vl(P.r(K_NEAR) + x), vs(1 / .7f), vs(1.5f / .7f)), fa[NA] = {lg1(f), one(x == 0), near},
            fb[NA] = {lg1(vs(P.r(K_FOLD)[n]) - f), one((unsigned)(n - x) < 16 ? 1u << (n - x) : 0), near};
    for (int j = 0; j < H; j++) {
      V z = r * vs(N.W[X0 + 2][j]), u = vs(N.bias[j]), t = vs(0);
      for (int k = 0; k < NQ; k++) z = fma_(q[k], vs(N.W[Q0 + k][j]), z);
      vst(Qa + j * NP + x, fma_(d, vs(N.W[X0 + 1][j]), z));
      vst(Qb + j * NP + x, fma_(d, vs(N.W[X0][j] - N.W[X0 + 2][j]), z + vs(N.W[X0 + 4][j])));
      for (int k = 0; k < NA; k++) u = fma_(fa[k], vs(N.W[A0 + k][j]), u), t = fma_(fb[k], vs(N.W[B0 + k][j]), t);
      ist(Aa + j * NP + x, add(_mm512_cvtps_epi32(u), is(N.zero[j])));
      ist(Ab + j * NP + x, _mm512_cvtps_epi32(t));
    }
    vst(Oa + x, vs(2) - d - r);
    vst(Ob + x, r - d);
    vst(end + x, vs(0));
  }
  const Side fa{W, Oa, Qa, Aa}, fb{W, Ob, Qb, Ab};
  // low[b]: first group of sixteen first cuts within MAXSEG residues of cut b; rows are made in pairs that share it.
  for (int b = 1, lo = 0; b <= n; b += 2) {
    while (P.pos[b] - P.pos[lo + 15] > MAXSEG) lo += 16;
    low[b] = low[b + 1] = lo;
    wide = std::max(wide, (b | 15) + 1 - lo);
  }
  // The unit (a, b) lies at T[off[b] + a].
  for (int b = 1; b <= n; b += 2) off[b + 1] = (off[b] = b * wide - low[b]) + wide;

  float* const T = S.dp.get<float>((size_t)(n + 2) * wide);
  for (int b = 1; b <= n; b += 2)
    for (int a = low[b]; a <= b; a += 16) units(P, N, fa, fb, a, b, T, off);

  const float tiny = 1e-37f;
  // Backward pass. cur: the sixteen lanes of acc that hold cut b - 1, kept in a register.
  for (int a = 0; a < n; a += 16) vst(acc + a, vs(0));
  V bD = vs(1), bL = vs(1), cur = vs(0);
  for (int b = n, scale = 0; b > 0; b--) {
    const int top = (b - 1) & ~15, from = low[b];
    if (b - 16 == top) cur = vl(acc + top);
    V big = vmax(_mm512_maskz_mov_ps(first(b - top), cur), vmax(bD, bL));
    // Outside 1e-9 .. 1e9 all sums are scaled by a power of two, taken from the exponent bits of a double.
    if (over(0xffff, big, vs(1e9f)) || !over(0xffff, big, vs(1e-9f))) {
      for (int a = from; a < top; a += 16) big = vmax(big, vl(acc + a));
      const int e = int(dm::bits(_mm512_reduce_max_ps(big) + tiny) >> 52) - 1023;
      const V k = vs(dm::two(-e));
      for (int a = from; a < top; a += 16) vst(acc + a, vl(acc + a) * k);
      cur *= k;
      bD *= k;
      bL *= k;
      scale += e;
    }
    sD[b] = bD[0];
    ex[b] = scale;
    cur = fma_(vl(T + off[b] + top), bD, cur);
    for (int a = from; a < top; a += 16) vst(acc + a, fma_(vl(T + off[b] + a), bD, vl(acc + a)));
    const V o = _mm512_permutexvar_ps(is(b - 1), cur), oL = bL * vs(lam[b]);
    out[b - 1] = o[0];
    outL[b - 1] = oL[0];
    bD = fma_(o, vs(g0[b - 1]), oL * vs(g1[b - 1]));
    bL = fma_(o, vs(g2[b - 1]), oL);
  }

  Post Q;
  Q.u = S.act.get<Unit>(2 * CAP + 64);
  float* up = (float*)(Q.u + CAP + 16);
  int *uc = (int*)up + CAP + 16, m = 0;
  // Forward pass. s0, s1: chance of a unit after a unit, after a linker.
  float *s0 = Oa, *s1 = Ob, *by = acc;
  for (int a = 0; a < n; a += 16) {
    const V o = vl(out + a), oL = vl(outL + a), u = o * vl(g0 + a), v = o * vl(g2 + a);
    vst(s0 + a, u / (fma_(oL, vl(g1 + a), u) + vs(tiny)));
    vst(s1 + a, v / (v + oL + vs(tiny)));
    vst(by + a, vs(1) / (o + vs(tiny)));
  }
  s0[0] = out[0] / (out[0] + outL[0] + tiny);
  end[0] = 1;
  V l = vs(0);
  cur = vl(end);
  for (int a = 0; a < n; a++) {
    const int top = a & ~15;
    const V e = _mm512_permutexvar_ps(is(a), cur), go = fma_(e, vs(s0[a]), l * vs(s1[a])), f = go * vs(by[a]);
    l += e - go;
    // Probabilities of sixteen units, added to `to`; those over thr are appended, CAP at most.
    auto row = [&](int b, V to) {
      const VI at = add(iota(), is(b)), code = _mm512_or_si512(_mm512_slli_epi32(at, 16), is(a));  // a and b of Unit
      const __mmask16 ok =
          _mm512_mask_cmple_epi32_mask(first(n + 1 - b) & ~first(a + 1 - b), il(P.pos + b), is(P.pos[a] + MAXSEG));
      // t: the backward sums at the last cuts, brought to the scale of row a + 1.
      const V t = _mm512_maskz_scalef_ps(ok, vl(sD + b), flt(sub(il(ex + b), is(ex[a + 1])))),
              v = vmin(_mm512_mask_i32gather_ps(vs(0), ok, il(off + b), T + a, 4) * t * f, vs(1));
      const __mmask16 q = over(0xffff, v, vs(thr));
      vst(up + m, _mm512_maskz_compress_ps(q, v));
      ist(uc + m, _mm512_maskz_compress_epi32(q, code));
      m = std::min<int>(m + __builtin_popcount(mask_bits(q)), CAP);
      return to + v;
    };
    // Starts at or below thr are not followed.
    if (n < 16 || go[0] > thr) {
      cur = row(top, cur);
      for (int b = top + 16; b <= n && P.pos[b] - P.pos[a] <= MAXSEG; b += 16) vst(end + b, row(b, vl(end + b)));
    }
    if ((a & 15) == 15) cur = vl(end + top + 16);
  }
  // Codes and probabilities are interleaved into Unit records, eight at a time.
  const VI mix = _mm512_set_epi32(23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
  for (int j = 0; j < m; j += 8) ist((int*)(Q.u + j), _mm512_permutex2var_epi32(il(uc + j), mix, bits(vl(up + j))));
  if ((Q.m = m) == CAP) limit_note("room", "% chains had more likely units than dom2.h keeps");
  return Q;
}

// Calls put(from, to, chance) in residues, the likeliest unit first. The chance of a unit is the summed
// probability of those that overlap it by more than .8 (at most 1); once reported it removes those that overlap by more
// than .7.
template <class F> static inline void likely(const Prep& P, const Post& Q, Scratch& S, F put) {
  const int m = Q.m, CP = (m + 31) & ~15;
  float *s = S.cand.get<float>(CP * 5), *e = s + CP, *p = e + CP, *mass = p + CP;
  int* key = (int*)mass + CP;
  for (int u = 0; u < m; u++) s[u] = P.pos[Q.u[u].a], e[u] = P.pos[Q.u[u].b], p[u] = Q.u[u].p;
  vst(s + m, vs(0));
  vst(e + m, vs(0));
  vst(p + m, vs(0));
  ist(key + m, is(0));
  // Lanes v .. v + 15 whose shared residues with u are more than `by` of the joint residues.
  auto like = [&](int u, int v, float by) {
    const V a = vl(s + v), b = vl(e + v), c = vs(s[u]), d = vs(e[u]);
    return over(0xffff, vmin(b, d) - vmax(a, c), (vmax(b, d) - vmin(a, c)) * vs(by));
  };
  for (int u = 0; u < m; u++) {
    V w = vs(0);
    for (int v = 0; v < m; v += 16) w = _mm512_mask_add_ps(w, like(u, v, .8f), w, vl(p + v));
    // Sort key: the bits of the positive float chance + .001 p, its low nine bits replaced by 511 - u, so that a
    // whole-number maximum finds the best unit and its index; 0 marks a unit that is gone.
    const float x = (mass[u] = std::min(1.f, _mm512_reduce_add_ps(w))) + 1e-3f * p[u];
    memcpy(key + u, &x, 4);
    key[u] = (key[u] | 511) - u;
  }
  for (;;) {
    VI t = il(key);
    for (int v = 16; v < m; v += 16) t = _mm512_max_epi32(t, il(key + v));
    const int top = _mm512_reduce_max_epi32(t), u = ~top & 511;
    if (!top) return;
    put((int)s[u], (int)e[u], mass[u]);
    for (int v = 0; v < m; v += 16) _mm512_mask_storeu_epi32(key + v, like(u, v, .7f), is(0));
  }
}
}  // namespace d2

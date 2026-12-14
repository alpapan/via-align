// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// parse.cpp: turns the residues of one chain, as they are handed over (handed.h), into a Chain: coordinates in the
// chain's own frame, residue letters, B column. It also decides whether the B column of a predicted model is a
// confidence.
// Numbers are taken as the columns of a PDB file would hold them. A regular chain (see regular()) gets CA first, and C
// and N only for the residues that the mask leaves; any other chain gets all three at once.

#include "parse.h"
#include "frame.h"

typedef Handed::Residue Residue;

enum { R_N, R_CA, R_C, R_O };  // atoms of a Residue

static const float MILLI = 0.001f;  // 1/1000 A to Angstrom
static const float TINY = 1e-12f;  // floor on a squared length: a zero vector gives no NaN
static const int32_t LOW = -999999, HIGH = 9999999;  // what the columns of a coordinate hold, 1/1000 A
static const int SOLVED_B = 10000;  // B of a solved chain, and the largest B, in hundredths

// Index in AA1 by residue letter: pyrrolysine counts as Lys, selenocysteine as Cys, all else is unknown.
static const struct Codes {
  uint8_t of[256];

  Codes() {
    memset(of, AA_X, sizeof of);
    for (int a = 0; a < 20; a++) of[(uint8_t)AA1[a]] = a;
    of['O'] = of['K'];
    of['U'] = of['C'];
  }
} AA;

// The chain in hand, one per thread.
static thread_local struct {
  const Residue* r;
  int64_t shift[3];  // moves a chain that lies far out into the range of the columns
  fr::Frame frame;  // the chain's own frame (frame.h)
  float* x;  // coordinate arrays that parse_rest() has to fill, or null
  long stride;  // floats from one array to the next: x, y, z of each atom

  int32_t at(int i, int atom, int k) const { return std::clamp<int64_t>(r[i].at[atom][k] + shift[k], LOW, HIGH); }

  // Atom `atom` of residue `from`, less o, goes to atom a of residue i of c, in Angstrom.
  void put(Chain& c, int a, int i, int from, int atom, const int32_t* o) const {
    c.x[a][i] = MILLI * (at(from, atom, 0) - o[0]);
    c.y[a][i] = MILLI * (at(from, atom, 1) - o[1]);
    c.z[a][i] = MILLI * (at(from, atom, 2) - o[2]);
  }
} T;

static const int32_t NO_SHIFT[3] = {};

// Unaligned load of eight floats.
static inline fr::V eight(const float* p) {
  fr::V v;
  memcpy(&v, p, sizeof v);
  return v;
}

// True if two consecutive C-alphas lie more than 7 A apart. Reads whole vectors of eight, so the arrays must be padded.
static bool broken(const Chain& c) {
  const float *x = c.x[A_CA], *y = c.y[A_CA], *z = c.z[A_CA];
  fr::I any = {}, at = {1, 2, 3, 4, 5, 6, 7, 8};  // at: index of the second C-alpha in each lane
  for (int i = 0; i < c.L; i += 8, at += 8) {
    const fr::V a = eight(x + i + 1) - eight(x + i), b = eight(y + i + 1) - eight(y + i),
                d = eight(z + i + 1) - eight(z + i);
    any |= (a * a + b * b + d * d > 7 * 7) & (at < c.L);
  }
  int s = 0;
  for (int k = 0; k < 8; k++) s |= any[k];
  return s;
}

// Temperature factors are low where a chain is packed (Halle, PNAS 99:1274, 2002); the confidence of a model is high
// there. At about `most` residues, evenly spread, B is correlated with the number of C-alphas within 10 A that are 6 or
// more residues away. True if the correlation is below a threshold based on `bar`.
static bool low_inside(const Chain& c, int most, double bar) {
  const float *x = c.x[A_CA], *y = c.y[A_CA], *z = c.z[A_CA];
  double m = 0, sb = 0, sn = 0, sbn = 0, sbb = 0, snn = 0;
  for (int i = 0, step = (c.L + most - 1) / most; i < c.L; i += step, m++) {
    const float u = x[i], v = y[i], w = z[i];
    const int p = c.plddt[i], from = std::max(i - 5, 0);
    fr::I k = {};
    int n = 0;
    auto near = [&](int j) {
      const fr::V a = eight(x + j) - u, b = eight(y + j) - v, d = eight(z + j) - w;
      return a * a + b * b + d * d < 10 * 10;
    };
    // A true comparison is -1 in its lane. All near C-alphas are counted (the padding lies far away), then those at
    // positions i-5 to i+5 are taken out again.
    for (int j = 0; j < c.L; j += 8) k -= near(j);
    for (int j : {from, from + 8}) k += near(j) & (fr::I{0, 1, 2, 3, 4, 5, 6, 7} + j < i + 6);
    for (int j = 0; j < 8; j++) n += k[j];
    sb += p;
    sn += n;
    sbn += p * n;
    sbb += p * p;
    snn += n * n;
  }
  // Correlation test without division. The threshold is lower for a chain with few neighbours a residue, and lower
  // where the neighbour-weighted mean of B is high.
  return m * sbn - sb * sn <
         (bar + 0.04 * sn / m - 0.0125 * sbn / std::max(sn, 1.)) * std::sqrt((m * sbb - sb * sb) * (m * snn - sn * sn));
}

// Decides whether the B column of a predicted model is a confidence. c.predicted comes in as true if some B is not
// 100.00; it stays if nothing speaks against it, else plddt becomes 100 throughout and c.solved tells why.
static void model_or_solved(Chain& c) {
  c.solved = 0;
  if (!c.predicted || !c.L) return;
  int lo = 255, hi = 0;
  long sum = 0;
  for (int i = 0; i < c.L; i++) lo = std::min<int>(lo, c.plddt[i]), hi = std::max<int>(hi, c.plddt[i]), sum += c.plddt[i];
  // The packing test looks at 32 residues, and only where the mean B is under 65.
  c.solved = SET.mask == MASK_OFF                          ? 1
             : hi < 30 || lo < 5 || lo == hi               ? 2
             : broken(c)                                   ? 3
             : sum < 65l * c.L && low_inside(c, 32, -0.15) ? 4
                                                           : 0;
  if (c.solved) memset(c.plddt, 100, c.L), c.predicted = false;
}

void solved_note(const Chain& c) {
  static const char* const WHY[SOLVED] = {
      nullptr, "% chains were read as solved, as the mask is off: their B column is not read; the first: $",
      "% chains were read as solved, their B column being no confidence of 0 to 100 a residue; the first: $",
      "% chains were read as solved, as they have breaks; the first: $",
      "% chains were read as solved, their B column being low where they are packed; the first: $"};
  if (c.solved) info_note("mask", WHY[c.solved], 1, 0, c.id);
}

// N is built from C' and CA' of the residue before and CA and C of its own, where the two CA lie as in a trans peptide:
// N = C' + N1 e1 + N2 e2 + c (N3 + N4 a + N5 b) e3. e1 points from C' to CA, e2 is perpendicular to it towards CA', e3
// = e1 x e2; a, b, c are the components of C - CA along e1, e2, e3.
static const float N1 = 1.151f, N2 = 0.663f, N3 = -0.327f, N4 = 0.522f, N5 = -0.262f;

// The formula is used where the CA-CA distance lies between TRANS0 and TRANS1 and C'-CA is under LINK (Angstrom).
static const float TRANS0 = 3.6f, TRANS1 = 4.0f, LINK = 3.0f;
#if SS_V3
// Eight points as three vectors of 256 bits, with the helpers shared by build_n and build_atoms: load and store of atom
// a from residue i on, vector algebra, lane-wise choice and comparison.
struct V3 {
  __m256 x, y, z;
};

static inline __m256 bc(float f) { return _mm256_set1_ps(f); }

static inline V3 ld(const Chain& c, int a, int i) {
  return V3{_mm256_loadu_ps(c.x[a] + i), _mm256_loadu_ps(c.y[a] + i), _mm256_loadu_ps(c.z[a] + i)};
}

static inline void st(Chain& c, int a, int i, V3 v) {
  _mm256_storeu_ps(c.x[a] + i, v.x);
  _mm256_storeu_ps(c.y[a] + i, v.y);
  _mm256_storeu_ps(c.z[a] + i, v.z);
}

static inline V3 sub(V3 a, V3 b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; }

static inline __m256 dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Normalises each point; TINY keeps a zero vector from becoming NaN.
static inline V3 unit(V3 a) {
  const __m256 r = _mm256_div_ps(bc(1), _mm256_sqrt_ps(dot(a, a) + bc(TINY)));
  return V3{a.x * r, a.y * r, a.z * r};
}

static inline V3 cross(V3 a, V3 b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

static inline V3 pick(__m256 m, V3 no, V3 yes) {
  return V3{_mm256_blendv_ps(no.x, yes.x, m), _mm256_blendv_ps(no.y, yes.y, m), _mm256_blendv_ps(no.z, yes.z, m)};
}

static inline __m256 less(__m256 a, __m256 b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
#endif
// Writes N by the formula above from CA and C, which must be filled and padded. keep = true: N is replaced only where
// the geometry test holds, and `other` is not called. keep = false: every N is written, and other(i) is called for each
// residue i < L that fails the test.
template <bool keep, class F> static inline void build_n(Chain& c, F other) {
#if SS_V3
  typedef __m256 V;
  // Shifts the lanes of a up by one; the last lane of the previous vector w enters lane 0 (the residue before).
  auto back1 = [](V a, V w) {
    return _mm256_castsi256_ps(
        _mm256_alignr_epi8(_mm256_castps_si256(a), _mm256_castps_si256(_mm256_permute2f128_ps(w, a, 0x21)), 12));
  };
  auto back = [&](V3 a, V3 w) { return V3{back1(a.x, w.x), back1(a.y, w.y), back1(a.z, w.z)}; };
  // The residue before the first has its CA at FARPAD, so residue 0 fails the test.
  V3 wa = {bc(FARPAD), bc(0), bc(0)}, wc = {bc(0), bc(0), bc(0)};
  for (int i = 0; i < c.L; i += 8) {
    // a, d: CA and C; a0, o: CA and C of the residue before; s = CA - CA', v = CA' - C', t = C - CA, u = CA - C'.
    const V3 a = ld(c, A_CA, i), d = ld(c, A_C, i), a0 = back(a, wa), o = back(d, wc), s = sub(a, a0), v = sub(a0, o),
             t = sub(d, a);
    wa = a;
    wc = d;
    const V3 u = sub(a, o), e1 = unit(u);
    const V r = dot(v, e1), ss = dot(s, s);
    const V3 e2 = unit({v.x - r * e1.x, v.y - r * e1.y, v.z - r * e1.z}), e3 = cross(e1, e2);
    const V h = dot(t, e3) * (bc(N3) + bc(N4) * dot(t, e1) + bc(N5) * dot(t, e2)),
            ok = _mm256_and_ps(_mm256_and_ps(less(bc(TRANS0 * TRANS0), ss), less(ss, bc(TRANS1 * TRANS1))),
                               less(dot(u, u), bc(LINK * LINK)));
    const V3 n = {o.x + bc(N1) * e1.x + bc(N2) * e2.x + h * e3.x, o.y + bc(N1) * e1.y + bc(N2) * e2.y + h * e3.y,
                  o.z + bc(N1) * e1.z + bc(N2) * e2.z + h * e3.z};
    st(c, A_N, i, keep ? pick(ok, ld(c, A_N, i), n) : n);  // ok is false in the padding, where successive CA coincide
    if (!keep)
      for (unsigned m = ~_mm256_movemask_ps(ok) & (c.L - i >= 8 ? 255 : (1u << (c.L - i)) - 1); m; m &= m - 1)
        other(i + __builtin_ctz(m));
  }
#else
  typedef __m512 V;

  struct V3 {
    V x, y, z;
  };

  auto bc = [](float f) { return _mm512_set1_ps(f); };
  auto ld = [&](int a, int i) {
    return V3{_mm512_loadu_ps(c.x[a] + i), _mm512_loadu_ps(c.y[a] + i), _mm512_loadu_ps(c.z[a] + i)};
  };
  auto sub = [](V3 a, V3 b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; };
  auto dot = [](V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
  auto unit = [&](V3 a) {
    const V r = ss_rsq(dot(a, a) + bc(TINY));
    return V3{a.x * r, a.y * r, a.z * r};
  };
  // Shifts the lanes of a up by one; the last lane of the previous vector w enters lane 0 (the residue before).
  auto back1 = [](V a, V w) {
    return _mm512_castsi512_ps(_mm512_alignr_epi32(_mm512_castps_si512(a), _mm512_castps_si512(w), 15));
  };
  auto back = [&](V3 a, V3 w) { return V3{back1(a.x, w.x), back1(a.y, w.y), back1(a.z, w.z)}; };
  // The residue before the first has its CA at FARPAD, so residue 0 fails the test.
  V3 wa = {bc(FARPAD), bc(0), bc(0)}, wc = {bc(0), bc(0), bc(0)};
  for (int i = 0; i < c.L; i += 16) {
    const V3 a = ld(A_CA, i), d = ld(A_C, i), a0 = back(a, wa), o = back(d, wc), s = sub(a, a0), v = sub(a0, o),
             t = sub(d, a);
    wa = a;
    wc = d;
    const V3 u = sub(a, o), e1 = unit(u);
    const V r = dot(v, e1), ss = dot(s, s);
    const V3 e2 = unit({v.x - r * e1.x, v.y - r * e1.y, v.z - r * e1.z});
    const V3 e3 = {e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
    const V h = dot(t, e3) * (bc(N3) + bc(N4) * dot(t, e1) + bc(N5) * dot(t, e2));
    const __mmask16 ok = _mm512_cmp_ps_mask(ss, bc(TRANS0 * TRANS0), _CMP_GT_OQ) &
                         _mm512_cmp_ps_mask(ss, bc(TRANS1 * TRANS1), _CMP_LT_OQ) &
                         _mm512_cmp_ps_mask(dot(u, u), bc(LINK * LINK), _CMP_LT_OQ),
                    // in: lanes below L; put: lanes that are stored
                    in = c.L - i >= 16 ? 0xffff : (1u << (c.L - i)) - 1, put = keep ? ok & in : 0xffff;
    _mm512_mask_storeu_ps(c.x[A_N] + i, put, o.x + N1 * e1.x + N2 * e2.x + h * e3.x);
    _mm512_mask_storeu_ps(c.y[A_N] + i, put, o.y + N1 * e1.y + N2 * e2.y + h * e3.y);
    _mm512_mask_storeu_ps(c.z[A_N] + i, put, o.z + N1 * e1.z + N2 * e2.z + h * e3.z);
    if (!keep)
      for (unsigned m = mask_bits((__mmask16)(in & ~ok)); m; m &= m - 1) other(i + __builtin_ctz(m));
  }
#endif
}

// True for a chain of the common kind. The limits are those of a reader that went through the chain's PDB file (a
// line for each atom; title and OXT for a model; TER, END) in up to 32 parts, jumping from one CA line to the next by
// the size of the whole residue and looking up to ten lines back: 64 lines or more, at most 4,096 residues, four atom
// lines a residue, a C in every residue and at most 32 residues that had to be looked up line by line. missing: atoms
// among N, C and O that the chain lacks; unknown: residues of unknown kind.
static bool regular(const Handed::Chain& in, size_t missing, size_t unknown) {
  const size_t n = in.n, lines = 4 * n - missing + 2 * in.predicted + 2, ODD = 32;
  if (n > 4096 || missing > in.predicted || lines < 64 || unknown > ODD) return false;
  if (!missing) return true;
  // A model that lacks one atom, of residue m: its line is made up for by OXT.
  size_t m = 0;
  while ((in.residue[m].present & 13) == 13) m++;
  const bool no_n = !(in.residue[m].present >> R_N & 1);
  if (!(in.residue[m].present >> R_C & 1)) return false;
  if (unknown < ODD) return true;
  // One more look-up: at a first residue without N, or at residue j if the jump from a Trp went eleven lines too far.
  const size_t j = m + !no_n, parts = std::min<size_t>(lines / 32, 32), gap = (lines - 4) / parts;
  if (j >= n || AA.of[(uint8_t)in.residue[j].letter] == AA_X) return true;
  if (!j) return false;
  if (in.residue[j - 1].letter != 'W' || j + 4 > n) return true;
  // A part begins at the residue of line 7 + gap * k, without a jump.
  for (size_t k = 1; k < parts; k++)
    if (const size_t atom = 6 + gap * k; (atom + (atom >= 4 * m + 3 * !no_n)) / 4 == j) return true;
  return false;
}

void parse(Chain& c, const Handed::Chain& in) {
  const Residue* const r = T.r = in.residue;
  int L = std::min<size_t>(in.n, MAXL);
  if (in.n > MAXL)
    limit_note("residues", "% chains lost their last % residues, which positions cannot hold; the first: $", 1,
               in.n - MAXL, c.id);
  chain_alloc(c, L);
  int32_t low[3] = {INT32_MAX, INT32_MAX, INT32_MAX}, high[3] = {INT32_MIN, INT32_MIN, INT32_MIN};
  size_t missing = 0, unknown = 0;
  bool whole = true;  // no atom is missing among the first L residues
  c.predicted = false;
  for (size_t i = 0; i < in.n; i++) {
    const int b = in.predicted ? std::min<int>(r[i].b, SOLVED_B) : SOLVED_B;
    for (int k = 0; k < 3; k++) low[k] = std::min(low[k], r[i].at[R_CA][k]), high[k] = std::max(high[k], r[i].at[R_CA][k]);
    c.predicted |= b != SOLVED_B;
    if (i >= MAXL) continue;
    if ((r[i].present & 13) != 13) missing += 3 - __builtin_popcount(r[i].present & 13), whole = false;
    unknown += (c.aa[i] = AA.of[(uint8_t)r[i].letter]) == AA_X;
    c.plddt[i] = (b + 50) / 100;
  }
  bool near = true;  // every CA has at most three digits before the point
  for (int k = 0; k < 3; k++) {
    T.shift[k] = low[k] < LOW + 10000 || high[k] > HIGH - 10000 ? -(int64_t)low[k] / 1000 * 1000 : 0;
    near &= high[k] + T.shift[k] < 1000000;
  }
  float* const x = c.x[0];
  const long stride = c.y[0] - c.x[0];
  T.x = nullptr;
  if (near && regular(in, missing, unknown)) {
    for (int i = 0; i < L; i++) T.put(c, A_CA, i, i, R_CA, NO_SHIFT);
    for (int a : {A_N, A_C}) c.x[a] = c.y[a] = c.z[a] = nullptr;
    chain_pad(c);
    fr::find(T.frame, c);
    fr::turn<true>(T.frame, c, A_CA);
    chain_pad(c, 1 << A_CA);
    T.x = x;
    T.stride = stride;
    c.ca_only = false;
    model_or_solved(c);
  } else {
    // Coordinates are taken relative to the first CA. A missing N or C takes the place of CA; catrace() rebuilds it.
    const int32_t o[3] = {L ? T.at(0, R_CA, 0) : 0, L ? T.at(0, R_CA, 1) : 0, L ? T.at(0, R_CA, 2) : 0};
    for (int i = 0; i < L; i++) {
      T.put(c, A_CA, i, i, R_CA, o);
      T.put(c, A_N, i, i, r[i].present >> R_N & 1 ? R_N : R_CA, o);
      T.put(c, A_C, i, i, r[i].present >> R_C & 1 ? R_C : R_CA, o);
    }
    chain_pad(c);
    fr::find(T.frame, c);
    for (int a : {A_N, A_CA, A_C}) fr::turn<false>(T.frame, c, a);
    chain_pad(c);
    c.ca_only = !whole;
    model_or_solved(c);
    // N is built wherever the peptide is trans; the other N stay as they are.
    if (whole) build_n<true>(c, [](int) {});
  }
}

// Fills C and N of a regular chain, for the residues that mask() left: C is taken over, N is built or, where the
// geometry does not allow that, taken over too. Does nothing for other chains.
void parse_rest(Chain& c) {
  if (!T.x) return;
  const int L = c.L;
  for (int a : {A_N, A_C}) c.x[a] = T.x + 3 * a * T.stride, c.y[a] = c.x[a] + T.stride, c.z[a] = c.y[a] + T.stride;
  T.x = nullptr;
  for (int i = 0; i < L; i++) T.put(c, A_C, i, c.orig ? c.orig[i] : i, R_C, NO_SHIFT);
  chain_pad(c, 1 << A_C);
  fr::turn<true>(T.frame, c, A_C);
  static thread_local Buf b;
  uint16_t* const odd = b.get<uint16_t>(L);
  int no = 0;
  build_n<false>(c, [&](int i) { odd[no++] = i; });
  chain_pad(c, 1 << A_N | 1 << A_C);
  for (int k = 0; k < no; k++)
    if (const int i = odd[k], from = c.orig ? c.orig[i] : i; T.r[from].present >> R_N & 1)
      T.put(c, A_N, i, from, R_N, NO_SHIFT), fr::turn<true>(T.frame, c.x[A_N][i], c.y[A_N][i], c.z[A_N][i]);
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// catrace.h: rebuilds N and C of every residue from a C-alpha trace: features, net, placing of the atoms.
// For residue i a small net reads the C-alpha positions of i-4 .. i+5 in a local frame of i, and the amino acids of i-2
// .. i+3. It gives the atoms of i and the N of i+1 in that frame. No secondary-structure label is read or made.
// Residues are processed NB at a time, side by side: features and activations are stored as [row][NB].
// Per-residue arrays have zeroed spare entries at both ends, so that windows and the last batch may run past the chain.

#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace cat {

// Sizes of the net. WLO..WHI: offsets of the C-alpha window; DX: numeric inputs per residue; NAP: amino-acid inputs, at
// offsets from ALO on; NA: amino-acid codes (0..19, 20 unknown, 21 outside the unbroken stretch); NOUT: outputs in the
// model file (six points x 3); OUTP: columns of the output matrix in memory, padded.
enum { WLO = -4, WHI = 5, DX = 64, NAP = 6, ALO = -2, NA = 22, NOUT = 18, OUTP = 32 };

// NB: residues per batch; PAD: spare entries at each end of a per-residue array; TAB: entries of one amino-acid look-up
// table (two vectors of 16 floats).
enum { NB = 48, PAD = 16, TAB = 32 };

constexpr float LINK_MAX = 4.3f;  // longest C-alpha step (A) of two residues taken as linked
constexpr float STEP = 3.8f;  // mean C-alpha step (A), the zero of the step feature

// The points that are taken from the net, its first outputs; O_NN is the N of the next residue.
enum { O_N, O_C, O_NN, NPT };

struct V3 {
  float x, y, z;
};

static inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }

static inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }

static inline V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }

static inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

static inline float len(V3 a) { return std::sqrt(dot(a, a)); }

// The unit vector along a, or the zero vector if a is (nearly) zero.
static inline V3 unit0(V3 a) {
  float n = len(a);
  return n > 1e-4f ? (1.f / n) * a : V3{0, 0, 0};
}

// Unit vector perpendicular to the unit vector e, in the plane of a and e, on the side of a. If a is parallel to e or
// zero, an arbitrary perpendicular is returned.
static inline V3 perp(V3 a, V3 e) {
  V3 r = unit0(a - dot(a, e) * e);
  if (dot(r, r) == 0) {
    V3 t = std::fabs(e.x) < 0.6f ? V3{1, 0, 0} : V3{0, 1, 0};
    r = unit0(t - dot(t, e) * e);
  }
  return r;
}

// The input chain: L residues, C-alpha coordinates (A), aa 0..19 (20 = unknown), pLDDT 0..100; pred: input flag of the
// net, the chain is a predicted model.
struct In {
  int L;
  const float *x, *y, *z;
  const uint8_t *aa, *plddt;
  bool pred;
};

// Local frame of a residue: origin o (its C-alpha) and orthonormal axes e1, e2, e3. type: 0 inside an unbroken stretch,
// 1 its first residue, 2 its last, 3 a residue alone.
struct Frame {
  V3 o, e1, e2, e3;
  int type;
};

// Array of n entries, zero at first, with PAD spare entries before index 0 and NB + PAD behind index n - 1.
template <class T> struct Arr {
  std::vector<T> v;
  T* p;

  void make(int n) {
    v.assign(n + NB + 2 * PAD, 0);
    p = v.data() + PAD;
  }

  T& operator[](int i) const { return p[i]; }
};

// Three such arrays holding the x, y, z of one vector per residue.
struct Arr3 {
  Arr<float> x, y, z;

  void make(int n) {
    x.make(n);
    y.make(n);
    z.make(n);
  }

  V3 operator[](int i) const { return {x[i], y[i], z[i]}; }

  void set(int i, V3 a) {
    x[i] = a.x;
    y[i] = a.y;
    z[i] = a.z;
  }
};

// Geometry of one trace. An unbroken stretch is a run of residues in which each is linked to the next.
struct Geo {
  int L = 0;
  Arr3 p, u, n, e[3];  // C-alpha; unit step i to i+1 (0: no link); normal at i; axes
  // d: length of step i to i+1 (A); cang: dot product of the unit steps into and out of i; ccos, csin: cosine and sine
  // of the dihedral i-1, i, i+1, i+2; pl: scaled pLDDT.
  Arr<float> d, cang, ccos, csin, pl;
  // lo, hi: first and last residue of the stretch of i; link[i]: 1 if i and i+1 are linked; aa: 0..20; type: as in
  // Frame.
  Arr<int> lo, hi, link, aa, type;
};

// Loop over [a, b) whose iterations are declared independent, so that the compiler may vectorise it.
#define CAT_FOR(i, a, b) _Pragma("GCC ivdep") for (int i = a; i < b; i++)

// General form of the frame at residue i: e1 points to the next C-alpha (at the end of a stretch: from the previous one
// to i), e2 is perpendicular to it in the plane of a third C-alpha. Degenerate cases get fixed default axes.
static inline Frame frame_of(const Geo& g, int i) {
  const int L = g.L;
  const bool a = g.link[i - 1], b = g.link[i];
  Frame f;
  f.o = g.p[i];
  f.type = !a + 2 * !b;
  V3 ax{1, 0, 0}, ref{0, 1, 0};
  if (b || (!a && i + 1 < L)) {
    ax = g.p[i + 1] - f.o;
    if (i > 0 && (a || !b || i + 2 >= L)) ref = g.p[i - 1] - f.o;
    else if (i + 2 < L) ref = g.p[i + 2] - g.p[i + 1];
  } else if (i > 0) {
    ax = f.o - g.p[i - 1];
    if (i > 1) ref = g.p[i - 2] - g.p[i - 1];
    else if (i + 1 < L) ref = g.p[i + 1] - f.o;
  }
  f.e1 = unit0(ax);
  if (dot(f.e1, f.e1) == 0) f.e1 = {1, 0, 0};
  f.e2 = perp(ref, f.e1);
  f.e3 = cross(f.e1, f.e2);
  return f;
}

// Fills g from the trace: steps, links, unbroken stretches, angles, dihedrals and the axes of every residue.
static inline void chain_geo(const In& in, Geo& g) {
  const int L = g.L = in.L;
  for (Arr3* a : {&g.p, &g.u, &g.n, g.e, g.e + 1, g.e + 2}) a->make(L);
  for (Arr<float>* a : {&g.d, &g.cang, &g.ccos, &g.csin, &g.pl}) a->make(L);
  for (Arr<int>* a : {&g.lo, &g.hi, &g.link, &g.aa, &g.type}) a->make(L);
  memcpy(g.p.x.p, in.x, 4 * L);
  memcpy(g.p.y.p, in.y, 4 * L);
  memcpy(g.p.z.p, in.z, 4 * L);
  // pLDDT 0..100 becomes -1.5..0.5, near unit size; amino-acid codes above 20 become 20 (unknown).
  CAT_FOR (i, 0, L) {
    g.pl[i] = 0.02f * in.plddt[i] - 1.5f;
    g.aa[i] = std::min<int>(in.aa[i], NA - 2);
  }
  CAT_FOR (i, 0, L - 1) {
    const V3 s = g.p[i + 1] - g.p[i];
    const float d = len(s);
    const bool k = (d <= LINK_MAX) & (d > 0.5f);  // linked: step over 0.5 A, at most LINK_MAX
    g.d[i] = d;
    g.link[i] = k;
    g.u.set(i, (k ? 1.f / d : 0.f) * s);
  }
  for (int i = 0; i < L; i++) g.lo[i] = g.link[i - 1] ? g.lo[i - 1] : i;
  for (int i = L - 1; i >= 0; i--) g.hi[i] = g.link[i] ? g.hi[i + 1] : i;
  // Angle, normal, type and axes at i. The axes equal those of frame_of() inside a stretch.
  CAT_FOR (i, 0, L) {
    const V3 u = g.u[i - 1], v = g.u[i], n = unit0(cross(u, v));
    g.cang[i] = dot(u, v);
    g.n.set(i, n);
    g.type[i] = 3 - g.link[i - 1] - 2 * g.link[i];
    g.e[0].set(i, v);
    g.e[1].set(i, cross(n, v));
    g.e[2].set(i, n);
  }
  CAT_FOR (i, 0, L) {  // dihedral of i-1, i, i+1, i+2
    const V3 a = g.n[i], b = g.n[i + 1];
    g.ccos[i] = dot(a, b);
    g.csin[i] = dot(cross(a, b), g.u[i]);
  }
  // Ends of stretches and residues whose two steps are collinear (no normal) take the general form.
  for (int i = 0; i < L; i++)
    if (g.type[i] || dot(g.n[i], g.n[i]) == 0) {
      const Frame f = frame_of(g, i);
      g.e[0].set(i, f.e1);
      g.e[1].set(i, f.e2);
      g.e[2].set(i, f.e3);
    }
}

// Inputs of the net for residues s .. s + NB - 1: numeric features x[DX][NB] and amino-acid codes ia[NAP][NB]. The
// scale factors only bring the inputs near unit size.
static inline void features(const Geo& g, bool pred, int s, float* __restrict x, int* __restrict ia) {
  const int *lo = &g.lo[s], *hi = &g.hi[s];
  // Four rows per window offset j: the C-alpha of i + j in the frame of i (times 0.2), and a flag that is 1 where i + j
  // lies outside the stretch of i (the coordinates are then 0).
  for (int j = WLO; j <= WHI; j++) {
    if (!j) continue;
    CAT_FOR (b, 0, NB) {
      const int i = s + b;
      const bool ok = (i + j >= lo[b]) & (i + j <= hi[b]);
      const V3 v = (ok ? 0.2f : 0.f) * (g.p[i + j] - g.p[i]);
      x[b] = dot(v, g.e[0][i]);
      x[NB + b] = dot(v, g.e[1][i]);
      x[2 * NB + b] = dot(v, g.e[2][i]);
      x[3 * NB + b] = ok ? 0.f : 1.f;
    }
    x += 4 * NB;
  }
  // One row: scale * (a[i + j] - zero) where i + j - in .. i + j + out lies within the stretch of i, else 0.
  auto row = [&](const Arr<float>& a, int j, int in, int out, float scale, float zero) {
    CAT_FOR (b, 0, NB) {
      const int i = s + b + j;
      x[b] = (i - in >= lo[b]) & (i + out <= hi[b]) ? scale * (a[i] - zero) : 0.f;
    }
    x += NB;
  };
  for (int j = -2; j <= 2; j++) row(g.d, j, 0, 1, 2.5f, STEP), row(g.ccos, j, 1, 2, 1, 0), row(g.csin, j, 1, 2, 1, 0);
  for (int j = -2; j <= 3; j++) row(g.cang, j, 1, 1, 2, 0);
  // Last seven rows: pLDDT of i, and of i + 1 (of i at the end of a stretch), the predicted flag, three flags for the
  // type, and a constant 1 that serves as the bias of the first layer.
  CAT_FOR (b, 0, NB) {
    const int i = s + b, t = g.type[i];
    x[b] = g.pl[i];
    x[NB + b] = t & 2 ? g.pl[i] : g.pl[i + 1];
    x[2 * NB + b] = pred;
    x[3 * NB + b] = t == 1;
    x[4 * NB + b] = t == 2;
    x[5 * NB + b] = t == 3;
    x[6 * NB + b] = 1;
  }
  // Amino-acid codes of i + ALO .. i + ALO + NAP - 1; NA - 1 outside the stretch of i.
  for (int o = 0; o < NAP; o++)
    CAT_FOR (b, 0, NB) {
      const int j = s + b + ALO + o, a = g.aa[j];
      ia[o * NB + b] = (j < lo[b]) | (j > hi[b]) ? NA - 1 : a;
    }
}

// Vector of 16 floats that may be loaded from and stored to any float address.
typedef float v16 __attribute__((vector_size(64), aligned(4), may_alias));

// One register tile of the product: MR rows by NV vectors of C = A B over K terms. A(r, k) = A[r*rs + k*cs]; ldb, ldc:
// row strides of B and C.
template <int MR, int NV>
static inline void tile(const float* A, long rs, long cs, const float* B, long ldb, long K, float* C, long ldc) {
  v16 acc[MR][NV];
#pragma GCC unroll 16
  for (int r = 0; r < MR; r++)
#pragma GCC unroll 4
    for (int v = 0; v < NV; v++) acc[r][v] = v16{};
  for (long k = 0; k < K; k++) {
    v16 b[NV];
#pragma GCC unroll 4
    for (int v = 0; v < NV; v++) b[v] = *(const v16*)(B + k * ldb + v * 16);
#pragma GCC unroll 16
    for (int r = 0; r < MR; r++) {
      float a = A[r * rs + k * cs];
#pragma GCC unroll 4
      for (int v = 0; v < NV; v++) acc[r][v] += a * b[v];
    }
  }
#pragma GCC unroll 16
  for (int r = 0; r < MR; r++)
#pragma GCC unroll 4
    for (int v = 0; v < NV; v++) *(v16*)(C + r * ldc + v * 16) = acc[r][v];
}

// All M rows of a strip of NV vectors of columns, in tiles of M1 rows, then M2, then single rows.
template <int NV, int M1, int M2> static inline void strip(const float* A, long rs, long cs, const float* B, long ldb,
                                                           long M, long K, float* C, long ldc) {
  long m = 0;
  for (; m + M1 <= M; m += M1) tile<M1, NV>(A + m * rs, rs, cs, B, ldb, K, C + m * ldc, ldc);
  for (; m + M2 <= M; m += M2) tile<M2, NV>(A + m * rs, rs, cs, B, ldb, K, C + m * ldc, ldc);
  for (; m < M; m++) tile<1, NV>(A + m * rs, rs, cs, B, ldb, K, C + m * ldc, ldc);
}

// C[M x N] = A B, with A(r, k) = A[r*rs + k*cs], B[K x N] and C row-major. N must be a multiple of 32 or of 48.
static inline void matmul(const float* A, long rs, long cs, const float* B, long M, long K, long N, float* C) {
  long n = 0;
  if (N % 64 && N % 48 == 0)
    for (; n < N; n += 48) strip<3, 8, 2>(A, rs, cs, B + n, N, M, K, C + n, N);
  for (; n + 64 <= N; n += 64) strip<4, 6, 2>(A, rs, cs, B + n, N, M, K, C + n, N);
  for (; n < N; n += 32) strip<2, 12, 4>(A, rs, cs, B + n, N, M, K, C + n, N);
}

// Indices into Net::shape, the mean geometry: bond lengths N-CA and CA-C (A), and the cosine of the angle N-CA-C. The
// model file holds NSHAPE values.
enum { S_NCA = 0, S_CAC = 1, S_COS_NCAC = 4, NSHAPE = 9 };

// The net: h1 = relu(x W1 + sum over positions of A1[position][aa]); h2 = relu(h1 W2 + b2); y = h2 Wo + bo. H: width of
// both hidden layers. W1 .. bo are offsets into w, n its size; matrices are row-major, inputs by outputs.
struct Net {
  int H = 0;
  long W1, A1, W2, b2, Wo, bo, n;
  float shape[NSHAPE];
  std::vector<float> w, at;  // at: A1 transposed, [position][hidden unit][TAB]

  // Sets the width to h, lays out the offsets and zeroes the weights.
  void layout(int h) {
    H = h;
    n = 0;
    auto t = [&](long k) {
      long r = n;
      n += k;
      return r;
    };
    W1 = t(DX * H);
    A1 = t(NAP * NA * H);
    W2 = t(H * H);
    b2 = t(H);
    Wo = t(H * OUTP);
    bo = t(OUTP);
    w.assign(n, 0.f);
  }

  // Builds `at` from A1, so that forward() finds the NA values of one hidden unit in one table of TAB floats.
  void turn() {
    at.assign(NAP * H * TAB, 0.f);
    for (int p = 0; p < NAP; p++)
      for (int a = 0; a < NA; a++)
        for (int u = 0; u < H; u++) at[(p * H + u) * TAB + a] = w[A1 + (p * NA + a) * H + u];
  }
};

// Runs the net on one batch from features(): the first `out` outputs, without the bias bo, into y[out][NB]. h: scratch
// for 2 * H * NB floats.
static inline void forward(const Net& N, const float* x, const int* ia, float* h, int out, float* y) {
  typedef int i16 __attribute__((vector_size(64), aligned(4), may_alias));
  const int H = N.H;
  const float* W = N.w.data();
  float* h2 = h + H * NB;
  matmul(W + N.W1, 1, H, x, H, DX, NB, h);
  // Adds the amino-acid terms, 16 residues at a time: the codes index a table of 32 floats held in two vectors.
  for (int u = 0; u < H; u++)
    for (int b = 0; b < NB; b += 16) {
      v16 v = *(v16*)&h[u * NB + b];
      for (int p = 0; p < NAP; p++) {
        const v16* t = (const v16*)&N.at[(p * H + u) * TAB];
        v += __builtin_shuffle(t[0], t[1], *(const i16*)&ia[p * NB + b]);
      }
      *(v16*)&h[u * NB + b] = v > 0 ? v : v16{};
    }
  matmul(W + N.W2, 1, H, h, H, H, NB, h2);
  for (int u = 0; u < H; u++)
    CAT_FOR (b, 0, NB) h2[u * NB + b] = std::max(0.f, h2[u * NB + b] + W[N.b2 + u]);
  matmul(W + N.Wo, 1, OUTP, h2, out, H, NB, y);
}

// The point at distance r from o whose angle (back, o, point) has the cosine c, on the side of guess.
static inline V3 on_cone(V3 back, V3 o, V3 guess, float r, float c) {
  V3 e = unit0(back - o);
  if (dot(e, e) == 0) e = {1, 0, 0};
  return o + r * (c * e + std::sqrt(1 - c * c) * perp(guess - o, e));
}

// Scratch for one chain. raw: the points as the net gives them; at: the atoms as placed; both in the coordinates of the
// input, indexed by O_*. h, x, y, ia: buffers of one batch.
struct Work {
  Geo g;
  Arr3 raw[NPT], at[NPT];
  std::vector<float> h;
  float x[DX * NB], y[3 * NPT * NB];
  int ia[NAP * NB];
};

// Turns the net's points (w.raw) into atoms (w.at). Bond lengths are set to their means; at the ends of a stretch,
// where the net can only give an average of many possible positions, the bond angle too.
static inline void place(const Net& N, Work& w) {
  const Geo& g = w.g;
  const float* S = N.shape;
  const Arr3* r = w.raw;
  Arr3* a = w.at;
  // The direction of N is the sum of the net's N of i and its O_NN of i - 1 (not for the first residue of a stretch).
  CAT_FOR (i, 0, g.L) {
    const V3 o = g.p[i], m = r[O_N][i] - o, before = r[O_NN][i - 1] - o;
    a[O_N].set(i, o + S[S_NCA] * unit0(m + (g.type[i] & 1 ? 0.f : 1.f) * before));
    a[O_C].set(i, o + S[S_CAC] * unit0(r[O_C][i] - o));
  }
  // Ends of stretches: C (last or lone residue) or N (first) takes the mean angle N-CA-C.
  for (int i = 0; i < g.L; i++) {
    const int type = g.type[i];
    if (!type) continue;
    const V3 o = g.p[i];
    if (type & 2) a[O_C].set(i, on_cone(a[O_N][i], o, r[O_C][i], S[S_CAC], S[S_COS_NCAC]));
    else a[O_N].set(i, on_cone(a[O_C][i], o, r[O_N][i], S[S_NCA], S[S_COS_NCAC]));
  }
}

// Rebuilds N and C of a chain into w.at.
static inline void rebuild(const Net& N, const In& in, Work& w) {
  const Geo& g = w.g;
  chain_geo(in, w.g);
  for (int k = 0; k < NPT; k++) w.raw[k].make(in.L), w.at[k].make(in.L);
  w.h.resize(2 * N.H * NB);
  for (int s = 0; s < in.L; s += NB) {
    features(g, in.pred, s, w.x, w.ia);
    forward(N, w.x, w.ia, w.h.data(), 3 * NPT, w.y);
    // Adds the output bias and takes each point from the frame of its residue to the coordinates of the input.
    for (int k = 0; k < NPT; k++) {
      const float *y = w.y + 3 * k * NB, *o = &N.w[N.bo + 3 * k];
      CAT_FOR (b, 0, NB) {
        const int i = s + b;
        w.raw[k].set(i, g.p[i] + ((y[b] + o[0]) * g.e[0][i] + (y[NB + b] + o[1]) * g.e[1][i] +
                                  (y[2 * NB + b] + o[2]) * g.e[2][i]));
      }
    }
  }
  place(N, w);
}

// Reads weights/catrace.bin: int32 H; float shape[NSHAPE]; then W1, A1, W2, b2, Wo, bo. A matrix is stored as float
// scale[columns] and int8 rows x columns (Wo with NOUT columns); b2 and bo as floats. Returns false if H is not a
// multiple of 32 in 32..512 or the size does not match exactly.
static inline bool read_net(Net& N, const uint8_t* p, size_t bytes) {
  int32_t h;
  if (!p || bytes < sizeof h + sizeof N.shape) return false;
  memcpy(&h, p, sizeof h);
  if (h < 32 || h > 512 || h % 32) return false;
  N.layout(h);
  const uint8_t* e = p + bytes;
  p += sizeof h;
  memcpy(N.shape, p, sizeof N.shape);
  p += sizeof N.shape;
  bool ok = true;
  // Reads one int8 matrix with its column scales into w at offset `at`, with row stride ld.
  auto mat = [&](long at, int rows, int cols, int ld) {
    if ((size_t)(e - p) < (size_t)cols * (sizeof(float) + rows)) {
      ok = false;
      return;
    }
    const int8_t* q = (const int8_t*)p + cols * sizeof(float);
    for (int c = 0; c < cols; c++) {
      float s;
      memcpy(&s, p + c * sizeof s, sizeof s);
      for (int r = 0; r < rows; r++) N.w[at + r * ld + c] = s * q[r * cols + c];
    }
    p += cols * (sizeof(float) + rows);
  };
  // Reads k floats into w at offset `at`.
  auto vec = [&](long at, int k) {
    if ((size_t)(e - p) < k * sizeof(float)) {
      ok = false;
      return;
    }
    memcpy(&N.w[at], p, k * sizeof(float));
    p += k * sizeof(float);
  };
  mat(N.W1, DX, N.H, N.H);
  mat(N.A1, NAP * NA, N.H, N.H);
  mat(N.W2, N.H, N.H, N.H);
  vec(N.b2, N.H);
  mat(N.Wo, N.H, NOUT, OUTP);
  vec(N.bo, NOUT);
  N.turn();
  return ok && p == e;
}

}

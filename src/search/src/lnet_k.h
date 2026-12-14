// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lnet_k.h: the layout of a layer of byte weights, and a register-tiled kernel for it (AVX-512 VNNI; lookk.h). A tile is
// R vectors of 16 residues by C columns, with its 32-bit sums in zmm registers 0 .. R*C-1.
// In a triple of groups of four inputs, two groups are multiplied as a pair (Winograd, IEEE Trans Comput C-17:693,
// 1968, eq. 2): x0 w0 + x1 w1 = (x0 + w1 + 64)(x1 + w0 - 64) - (x0 + 64)(x1 - 64) - (a constant of the column), which
// trades one dot product for two byte additions. The middle term is the same for all columns: the first tile of a block
// of residues sums it.

#pragma once
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace lk {
// A run of input groups (a group: four unsigned bytes a residue, 64 bytes a vector). Either ns plain groups from byte
// offset o0 on, or, if ns is 0, nt triples of groups at o0, o0 + d1, o0 + d2; the next one lies step bytes further.
struct Seg {
  long o0, d1, d2, step;
  int ns, nt;
};

// Arguments of run(): one layer over nb blocks of residues and nt tiles of columns.
struct Call {
  const char* x;  // input: groups of 4 unsigned bytes a residue
  const Seg* seg;  // the input groups, in the order of their weights
  int nseg;
  // A weight tile holds 8 columns: 8 int32 starting sums | 8 dwords for each plain group, 8 x 3 dwords for each triple
  // | int16 factors (8 x 8 bytes).
  const char* w;
  long wsz;  // bytes of a weight tile of 8 columns
  int nt;  // number of tiles of C columns
  char* o;  // result, in planes of 4 byte columns
  long ld;  // bytes from one plane to the next
  int nb;  // blocks of R vectors of 16 residues
  const char* k;  // block of constants()
  const char* ask;  // memory that a later step writes, prefetched here
  long far;  // byte offset from ask to a second such stretch
  int lines;  // cache lines of each stretch prefetched per tile
};

// Fills the constant block Call::k (128 bytes): 0..63 the byte 64; 64..127 the vpshufb order that transposes 4 x 4
// bytes in each 16-byte lane.
inline void constants(char* k) {
  for (int i = 0; i < 64; i++) k[i] = 64, k[64 + i] = (char)(i % 4 * 4 + i / 4 % 4);
}
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
// The asm statements below name zmm registers by number and do not declare them; general-regs-only keeps the compiler
// from using vector registers of its own in these functions.
#define LK_T target("general-regs-only")
#define LK_I static inline __attribute__((always_inline, LK_T))
#define LK_L(x) [&](auto x) __attribute__((always_inline, LK_T))

// Calls f with the compile-time constants 0 .. N-1, in this order.
template <int N, class F> LK_I void rep(F&& f) {
  if constexpr (N > 0) {
    rep<N - 1>(f);
    f(std::integral_constant<int, N - 1>());
  }
}

// Defines name<D, A, B>(): zmmD = ins(zmmA, zmmB) on fixed register numbers. For dp, zmmD is also the running sum, the
// bytes of A are read as unsigned and those of B as signed.
#define LK_3(name, ins)                                                       \
  template <int D, int A, int B> LK_I void name() {                           \
    asm volatile(ins " %%zmm%c0,%%zmm%c1,%%zmm%c2" ::"i"(B), "i"(A), "i"(D)); \
  }
LK_3(addb, "vpaddb")
LK_3(subb, "vpsubb")
LK_3(addd, "vpaddd")
LK_3(dp, "vpdpbusd")
LK_3(xr, "vpxord")
LK_3(pkd, "vpackssdw")
LK_3(pks, "vpacksswb")
LK_3(mulr, "vpmulhrsw")
LK_3(shuf, "vpshufb")

// Defines name<D, O>(p): loads or broadcasts the memory at p + O into zmmD.
#define LK_M(name, ins)                                             \
  template <int D, int O> LK_I void name(const void* p) {           \
    asm volatile(ins " %c1(%0),%%zmm%c2" ::"r"(p), "i"(O), "i"(D)); \
  }
LK_M(ld, "vmovdqu64")
LK_M(bc, "vpbroadcastd")
LK_M(bc16, "vbroadcasti32x4")

// Loads 64 bytes at p + x + O into zmmD.
template <int D, int O> LK_I void ldx(const void* p, long x) {
  asm volatile("vmovdqu64 %c1(%0,%3),%%zmm%c2" ::"r"(p), "i"(O), "i"(D), "r"(x));
}

// zmmD = zmmA + the dword at p + O, broadcast to all 16 lanes.
template <int D, int A, int O> LK_I void addm(const void* p) {
  asm volatile("vpaddd %c1(%0)%{1to16%},%%zmm%c3,%%zmm%c2" ::"r"(p), "i"(O), "i"(D), "i"(A));
}

// Stores zmmS at p + O.
template <int S, int O> LK_I void st(void* p) {
  asm volatile("vmovdqu64 %%zmm%c2,%c1(%0)" ::"r"(p), "i"(O), "i"(S) : "memory");
}

// Register numbers behind the R*C sums: X0, X1, X2 (R each) inputs; W0..W2 broadcast weights; T..T+3 temporaries; NR (R
// registers) minus the middle term of the pair formula, summed per residue; K the bytes 64.
template <int R, int C> struct Reg {
  enum { X0 = R * C, X1 = X0 + R, X2 = X1 + R, W0 = X2 + R, W1, W2, T, NR = T + 4, K = NR + R };

  static_assert(K < 32, "registers");
};

// Adds k triples of groups to the sums of a tile. p: the first group; v: the weights of the tile's columns, 12 bytes a
// column: the bytes added to x1, the bytes added to x0, the plain weights of the third group. The additions are in
// bytes; x0 + weight is read as unsigned, x1 + weight as signed. FIRST: also sums the middle term into NR (needs R <=
// C).
template <int R, int C, bool FIRST> LK_I void threes(const char* p, const char* v, long d1, long d2, long step, int k) {
  typedef Reg<R, C> G;
  do {
    rep<R>(LK_L(r) {
      ld<G::X0 + r, 64 * r>(p);
      ldx<G::X1 + r, 64 * r>(p, d1);
      ldx<G::X2 + r, 64 * r>(p, d2);
    });
    rep<C>(LK_L(c) {
      // The plain product of the third group is taken for column c2, half a tile away, so that the two dot products of
      // a step go to different sums.
      constexpr int c2 = (c + C / 2) % C;
      bc<G::W0, 12 * c>(v);
      bc<G::W1, 12 * c + 4>(v);
      bc<G::W2, 12 * c2 + 8>(v);
      rep<R>(LK_L(r) {
        constexpr int t = G::T + 2 * ((c * R + r) & 1);  // the two pairs of temporaries take turns
        dp<c2 * R + r, G::X2 + r, G::W2>();
        addb<t, G::X0 + r, G::W1>();
        addb<t + 1, G::X1 + r, G::W0>();
        dp<c * R + r, t, t + 1>();
      });
      // NR += (x0 + 64)(64 - x1), one vector of residues in each of the first R columns.
      if constexpr (FIRST && c < R) {
        constexpr int t = G::T + 2 * ((c * R + R) & 1);
        addb<t, G::X0 + c, G::K>();
        subb<t + 1, G::K, G::X1 + c>();
        dp<G::NR + c, t, t + 1>();
      }
    });
    p += step;
    v += 96;
  } while (--k);
}

// Turns the 32-bit sums of a tile into bytes and stores them from plane o on: four columns are packed to int16 with
// saturation, multiplied by the factors at w (rounded, over 32768), packed to int8 and laid side by side by residue.
template <int R, int C> LK_I void ending(const Call& g, const char* w, char* o) {
  typedef Reg<R, C> G;
  ld<G::T + 1, 64>(g.k);
  rep<C / 4>(LK_L(q) {
    bc16<G::W0, 32 * q>(w);
    bc16<G::W1, 32 * q + 16>(w);
    rep<R>(LK_L(r) {
      constexpr int a = 4 * q * R + r;
      pkd<a, a, a + R>();
      pkd<a + 2 * R, a + 2 * R, a + 3 * R>();
      mulr<a, a, G::W0>();
      mulr<a + 2 * R, a + 2 * R, G::W1>();
      pks<a, a, a + 2 * R>();
      shuf<a, a, G::T + 1>();
      st<a, 64 * r>(o);
    });
    o += g.ld;
  });
}

// One tile: R vectors of residues at x by C columns, over all segments, then the ending into o. first: the first tile
// of this block of residues, which also sums the middle term into NR.
template <int R, int C> LK_I void tile(const Call& g, const char* x, const char* w, char* o, bool first) {
  typedef Reg<R, C> G;
  // Every sum starts from the starting value of its column plus NR (still zero in the first tile).
  rep<C>(LK_L(c) { rep<R>(LK_L(r) { addm<c * R + r, G::NR + r, 4 * c>(w); }); });
  w += 32;
  const Seg* s = g.seg;
  for (int n = g.nseg; n > 0; n--, s++) {
    const char* p = x + s->o0;
    const long step = s->step;
    // Plain groups: one dot product for each vector and column.
    if (int k = s->ns) {
      const char* v = w;
      w += 32L * k;
      do {
        rep<R>(LK_L(r) { ld<G::X0 + r, 64 * r>(p); });
        rep<C>(LK_L(c) {
          bc<G::W0 + c % 3, 4 * c>(v);
          rep<R>(LK_L(r) { dp<c * R + r, G::X0 + r, G::W0 + c % 3>(); });
        });
        p += step;
        v += 32;
      } while (--k);
      continue;
    }
    const char* v = w;
    w += 96L * s->nt;
    if (first) threes<R, C, true>(p, v, s->d1, s->d2, step, s->nt);
    else threes<R, C, false>(p, v, s->d1, s->d2, step, s->nt);
  }
  // The first tile has summed the middle term only now, and adds it here.
  if (first) rep<C>(LK_L(c) { rep<R>(LK_L(r) { addd<c * R + r, c * R + r, G::NR + r>(); }); });
  ending<R, C>(g, w, o);
}

// A whole layer as g describes it: for each block of R = 2 vectors of residues, all tiles of C = 8 columns.
__attribute__((noipa, LK_T)) inline void run(const Call& g) {
  enum { R = 2, C = 8 };

  const char *x = g.x, *a = g.ask;
  char* o = g.o;
  const long os = g.ld * (C / 4);  // output bytes a tile
  // Prefetches for writing the next g.lines cache lines of both stretches.
  auto ask = [&]() __attribute__((always_inline, LK_T)) {
    for (int k = g.lines; k > 0; k--, a += 64) asm volatile("prefetchw (%0); prefetchw (%0,%1)" ::"r"(a), "r"(g.far));
  };
  ld<Reg<R, C>::K, 0>(g.k);
  for (int b = g.nb; b > 0; b--, x += 64 * R, o += 64 * R) {
    // The middle term is summed anew for each block of residues.
    rep<R>(LK_L(r) { xr<Reg<R, C>::NR + r, Reg<R, C>::NR + r, Reg<R, C>::NR + r>(); });
    const char* w = g.w;
    char* y = o;
    for (long t = 0; t < g.nt; t++, y += os, w += g.wsz) {
      ask();
      tile<R, C>(g, x, w, y, !t);
    }
  }
  asm volatile("vzeroupper");
}
#endif
}

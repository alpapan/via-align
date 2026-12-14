// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// aln_k.cpp: the vector kernel of the gapped local alignment. The match scores of six rows are made by dot products
// (tiles), and the dynamic programming steps of the six rows before are interleaved with them.
// Cells are unsigned 16-bit words, LN to a vector of 64 bytes (a segment). A row has n segments, and lane l of segment
// s holds column l * n + s, so each lane covers n consecutive columns.
// All values stand over a floor Z that rises by the gap extension P.ge a column and a row. An open gap is therefore
// carried on unchanged, and the floor is lowered again before the words overflow.
// A gap along the row that leaves a lane enters the later lanes through a prefix maximum over the lanes, taken between
// two rows.

#define ALN_KERNEL
#include "aln_dp.h"

// The sums of 6 rows x 32 columns and the DP state are held in fixed vector registers (REG), as the compiler spills
// them otherwise. Other builds, and builds with sanitizers, use thread-local variables and intrinsics.
#if SS_NATIVE && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#define REG(x, r) register V x asm(r)

// c += dot products of 4 bytes (a unsigned, b signed)
#define DOT(c, a, b) asm volatile("vpdpbusd %2, %1, %0" : "+v"(c) : "v"(a), "v"(b))

// a = the bytes of a and b named by the index vector pick
#define PICK(a, b) asm volatile("vpermt2b %2, %1, %0" : "+v"(a) : "v"(pick), "v"(b))
#define AT(T, x, r) register T x##_ asm(r) = w.x  // field x of Walk w, held in general register r
#define JOIN asm volatile("jmp 1f\n1:")  // jump to the next instruction: what follows is held once in the op cache
#else
#define REG(x, r) static thread_local V x
#define DOT(c, a, b) c = _mm512_dpbusd_epi32(c, a, b)
#define PICK(a, b) a = _mm512_permutex2var_epi8(a, pick, b)
#define JOIN
#endif
// DP state: wC = gap that enters the lanes, of the row above; wD = diagonal cells; wE = gap along the row; wM = largest
// gap that left a lane in this group of rows, over the floor; wZ = floor of the diagonal cells of the next step.
// Between two rows wE and wC hold the two parts of the prefix maximum, wD the last cells one lane on.
#include "aln_reg.h"
#if SS_V3
#include "v8.h"

// 256-bit form of a tile: three rows at q times sixteen columns at tl (layout of stripe()). c: start values of the
// sums; S: output, d bytes a row, bits 8 to 23 of each sum as a 16-bit score, in column order. The bytes of the planes
// are under 128, so that the sum of two products fits a 16-bit word.
INL void tile2(cp tl, cp q, const int32_t* c, char* S, ptrdiff_t d) {
  using v8::Y;
  Y s[3][2];
  const Y one = v8::all16(1), two = _mm256_set1_epi64x(0x0e0d0a0906050201);
  V8_ALL (r, 3) s[r][0] = s[r][1] = v8::bc(c + r);
  V8_ALL (g, NG) {
    const Y x = v8::ld(tl + 128 * g), y = v8::ld(tl + 128 * g + 32);
    V8_ALL (r, 3) {
      const Y v = v8::bc(q + 4 * (KG * g + r));
      V8_ALL (h, 2) s[r][h] = v8::here(v8::add(s[r][h], _mm256_madd_epi16(_mm256_maddubs_epi16(v, h ? y : x), one)));
    }
  }
  V8_ALL (r, 3)
    v8::st(S + r * d,
           _mm256_permute4x64_epi64(
               _mm256_blend_epi32(_mm256_shuffle_epi8(s[r][0], two), _mm256_shuffle_epi8(s[r][1], two), 0xcc), 0xd8));
}
#endif
#define SIX(f) f(0) f(1) f(2) f(3) f(4) f(5)  // applies f to the six rows of a group

// Adds to the sums a0..a5 (columns 0 to 15) and b0..b5 (16 to 31) the products of byte groups G0..G1-1 of the six rows
// at q with the 32 columns at tl. A group is four bytes of a row; the columns lie as stripe() lays them.
template <int G0, int G1> INL void tile_add(cp tl, cp q) {
#pragma GCC unroll 16
  for (int g = G0; g < G1; g++) {
    const V x = ld(tl + 128 * g), y = ld(tl + 128 * g + 64);
#define ROW(r)                                                              \
  {                                                                         \
    const V v = _mm512_set1_epi32(*(const int32_t*)(q + 4 * (KG * g + r))); \
    DOT(a##r, v, x);                                                        \
    DOT(b##r, v, y);                                                        \
  }
    SIX(ROW)
  }
}

// Position of the DP in the cells; it advances one segment a step. Each pointer stands at the last segment of its row,
// and o (bytes, zero or less) leads from there to the segment in hand.
struct Walk {
  char *F, *Hc;  // F: gaps down the rows; Hc: cells of this row
  cp S, P, Hp;  // row's sums; scores of its letter; cells of the row above
  ptrdiff_t o;
};

// Constant vectors in Far::k. LANE_BEFORE: index lane - 1; HALF_TOP: byte shuffle, word 3 of every 8 into words 4 to 7;
// BACK_8, 16, 24: index of the last lane of the group of eight lanes one, two, three before; Z_BACK: (n - 1) * ge;
// MOST: P.T, the most that a gap may stand over the floor; ALL: the largest wM of all groups of rows so far.
enum { LANE_BEFORE, HALF_TOP, BACK_8, BACK_16, BACK_24, Z_BACK, MOST, ALL, NCONST };

// What is needed only at the end of a row or of a tile. It is kept in memory, so that registers stay free.
struct Far {
  alignas(64) uint16_t k[NCONST][LN];  // constant vectors, indexed by the enum above
  cp end;  // value of Walk::S at the row after the group of six
  cp tle;  // end of the columns (J.tl)
  ptrdiff_t o0, lds, ldh;  // o of the first segment; bytes a row of scores, of cells
  cp prof;  // scores of the columns by letter
  const int32_t* let;  // byte offsets into prof, one a row; points at the next row's

  // An insert in the rows, as two events. Due when Walk::Hc equals row. from null: F is copied to kept; else (from =
  // the row of that copy) F becomes the maximum of F and kept + gain.
  struct Ev {
    cp row, from;
    char* kept;
    int gain;
  } ev[2 * MAXJ + 1], *next;  // sorted by row, ended by row = null; next: first one not done

  // An insert in the columns. The gap along the row is read in lane `in` (mask) before segment `from`, counts if it
  // lies more than `least` over Z, and lands, raised by `gain`, in lane `out` (mask) from segment `to` on. lane: index
  // of the lane read; got: what landed in this row, else 0; later: lanes after out; after: the inserts that end before
  // this one.
  struct alignas(64) Col {
    uint16_t least[LN], gain[LN], lane[LN], got[LN];
    ptrdiff_t from, to;
    uint32_t in, out, later, after;
  } col[MAXJ];

  int ncol;
};
#ifdef AT
// Holds the fields of w in fixed general registers at this point; does nothing where AT is not defined.
INL void pin(Walk& w) {
  AT(char*, F, "r8");
  AT(char*, Hc, "r9");
  AT(cp, S, "r10");
  AT(cp, P, "rsi");
  AT(cp, Hp, "r11");
  AT(ptrdiff_t, o, "rcx");
  asm volatile("" : "+r"(F_), "+r"(Hc_), "+r"(S_), "+r"(P_), "+r"(Hp_), "+r"(o_));
  w = Walk{F_, Hc_, S_, P_, Hp_, o_};
}
#else
INL void pin(Walk&) {}
#endif
// Match scores of the segment at offset o: the dot products plus the scores of the row's letter.
INL V score(const Walk& w, ptrdiff_t o) { return vadd(ld(w.S + o), ld(w.P + o)); }

// Diagonal cells of the next segment: the cells of the row above at this segment, at least wC and the floor. The floor
// then rises by one gap extension.
INL void next_d(Walk& w) {
  wD = vmax(vmax(wC, wZ), ld(w.Hp + w.o));
  wZ = vadd(wZ, vge);
}

// A segment that is neither the first nor the last of its row. A gap down the rows opens from Ht only: two gaps that
// touch cost the same in either order, so one order is enough.
INL void step_mid(Walk& w) {
  const V f = ld(w.F + w.o), Ht = vmax(vadd(vadd(wD, ld(w.S + w.o)), ld(w.P + w.o)), f), open = vsub(Ht, vo);
  st(w.Hc + w.o, vmax(Ht, wE));
  wE = vmax(wE, open);
  st(w.F + w.o, vmax(f, open));
  next_d(w);
}

// End of a row. x: the gaps that leave the lanes; last: the last cells. Takes the maxima over the lanes before, within
// 4 and within 8 lanes (wE with the lane itself, wC without); row_in() completes them over the groups of eight lanes.
// Also sets the floor back to the first segment, moves S to the next row and updates wM.
INL void row_out(Walk& w, Far& e, V x, V last) {
  const V a = vmax(_mm512_slli_epi64(x, 16), _mm512_slli_epi64(x, 32)), b = _mm512_slli_epi64(x, 48);
  const V t = vmax(a, vmax(b, x)), u = _mm512_shuffle_epi8(t, ld((cp)e.k[HALF_TOP]));
  wZ = vsub(wZ, ld((cp)e.k[Z_BACK]));
  wE = vmax(t, u);
  wC = vmax(vmax(vmax(a, b), wZ), u);
  w.S += e.lds;
  wD = _mm512_mask_permutexvar_epi16(wZ, 0xfffffffeu, ld((cp)e.k[LANE_BEFORE]), last);
  wM = _mm512_max_epi16(wM, vsub(x, wZ));
}

// The last segment of a row (o = 0). The empty asm makes the compiler read e from memory instead of keeping it.
INL void step_last(Walk& w, Far& e) {
  asm volatile("" : "+m"(e));
  const V f = ld(w.F), Ht = vmax(vadd(wD, score(w, 0)), f), open = vsub(Ht, vo), last = vmax(Ht, wE);
  st(w.Hc, last);
  st(w.F, vmax(f, open));
  row_out(w, e, vmax(wE, open), last);
}

// Inserts in the rows: the gaps down the rows are kept at the first row of an insert and taken up again at its last. A
// negative gain is subtracted with saturation.
INL void row_jumps(Walk& w, Far& e) {
  for (; e.next->row == w.Hc; e.next++) {
    char* u = e.next->kept;
    const V up = all16(std::max(e.next->gain, 0)), dn = all16(std::clamp(-e.next->gain, 0, 65535));
    if (!e.next->from)
      for (ptrdiff_t o = e.o0; o <= 0; o += 64) {
        asm("" : "+r"(o));  // keeps the compiler from calling memcpy
        st(u + o, ld(w.F + o));
      }
    else
      for (ptrdiff_t o = e.o0; o <= 0; o += 64)
        st(w.F + o, vmax(ld(w.F + o), _mm512_subs_epu16(vadd(ld(u + o), up), dn)));
  }
}

// Inserts in the columns, applied to the row just finished: the gap along the row that stands at the first column of an
// insert goes on at its last. Inserts are taken from left to right, as a gap may step over several.
INL void col_jumps(Walk& w, Far& e) {
  for (int k = 0; k < e.ncol; k++) {
    Far::Col* q = e.col + k;
    V x = _mm512_setzero_si512();
    // The gap at the insert: opened from any cell of the lane before `from`, entered from earlier lanes, or landed
    // there.
    for (ptrdiff_t o = e.o0; o < q->from; o += 64) x = vmax(x, ld(w.Hc + o));
    x = vmax(_mm512_subs_epu16(x, vo), wC);
    for (int y = 0; y < k; y++)
      if (q->after >> y & 1) x = vmax(x, ld((cp)e.col[y].got));
    st((char*)q->got, _mm512_setzero_si512());
    if (__builtin_expect(!_mm512_mask_cmpgt_epu16_mask(q->in, x, vadd(wZ, ld((cp)q->least))), 1)) continue;
    const V v = vadd(_mm512_permutexvar_epi16(ld((cp)q->lane), x), ld((cp)q->gain));
    st((char*)q->got, v);
    // The landed gap enters all later lanes and raises the cells of lane `out` from segment `to` on.
    wC = _mm512_mask_max_epu16(wC, q->later, wC, v);
    for (ptrdiff_t o = q->to; o <= 0; o += 64) {
      const V h = ld(w.Hc + o);
      st(w.Hc + o, _mm512_mask_max_epu16(h, q->out, h, v));
    }
  }
}

// Start of a row: serves the inserts, completes in wC the gap that enters the lanes of the row above (maxima over the
// groups of eight lanes before), stores wC behind that row's cells, and sets the pointers to the new row.
INL void row_in(Walk& w, Far& e) {
  asm volatile("" : "+m"(e));
  if (__builtin_expect(w.Hc == e.next->row, 0)) row_jumps(w, e);
  const V* k = (const V*)e.k;
  wC = vmax(vmax(wC, _mm512_maskz_permutexvar_epi16(0xffffff00u, k[BACK_8], wE)),
            vmax(_mm512_maskz_permutexvar_epi16(0xffff0000u, k[BACK_16], wE),
                 _mm512_maskz_permutexvar_epi16(0xff000000u, k[BACK_24], wE)));
  if (__builtin_expect(e.ncol, 0)) col_jumps(w, e);
  w.o = e.o0;
  w.P = e.prof + *e.let++;
  st(w.Hc + 64, wC);
  w.Hp = w.Hc;
  w.Hc += e.ldh;
}

// The first segment of a row: a match may follow the last cell of the lane before (wD) or the entering gap (wC). In a
// row of one segment it also ends the row.
INL void step_first(Walk& w, Far& e) {
  const V s = score(w, w.o), f = ld(w.F + w.o), Ht = vmax(vmax(vadd(wD, s), f), vadd(wC, s));
  wZ = vadd(wZ, vge);
  wE = vsub(Ht, vo);
  st(w.Hc + w.o, Ht);
  st(w.F + w.o, vmax(f, wE));
  if (__builtin_expect(!w.o, 0)) row_out(w, e, wE, Ht);
  else next_d(w);
}

// Advances to the next segment and computes it. END: the step may fall after the last row that has scores, and is then
// left out.
template <bool END> INL void step(Walk& w, Far& e) {
  pin(w);
  if (__builtin_expect((w.o += 64) < 0, 1)) {
    step_mid(w);
    pin(w);
    JOIN;
  } else if (!w.o) step_last(w, e);
  else if (!END || w.S != e.end) {
    row_in(w, e);
    step_first(w, e);
  }
  pin(w);
}

// Scores all segments of the six rows at q into S (c: start values of the sums), and moves q to the next six rows. With
// DP, six steps of w are made for each segment, in the six rows before, between the parts of the tile.
template <bool DP> INL void tiles(const Job& J, Far& e, cp& q, const int32_t* c, char* S, Walk& w) {
  for (cp tl = J.tl; tl != e.tle; tl += SEG, S += 64) {
    asm volatile("" : "+r"(q), "+r"(c), "+m"(e));  // the rows are read from memory, not held in registers
#if SS_V3
    const ptrdiff_t d = e.lds;
    for (int h = 0; h < 2; h++) {
      tile2(tl + 64 * h, q, c, S + 32 * h, d);
      if (DP) step<false>(w, e);
      tile2(tl + 64 * h, q + 12, c + 3, S + 32 * h + 3 * d, d);
      if (DP) step<false>(w, e), h ? step<true>(w, e) : step<false>(w, e);
    }
#else
#define INIT(r) a##r = b##r = _mm512_set1_epi32(c[r]);
    SIX(INIT)
    if (DP) {
      constexpr auto at = [](int k) { return (k * NG + 4) / 6; };  // splits the NG byte groups into six parts
      tile_add<0, at(1)>(tl, q);
      step<false>(w, e);
      tile_add<at(1), at(2)>(tl, q);
      step<false>(w, e);
      tile_add<at(2), at(3)>(tl, q);
      step<false>(w, e);
      tile_add<at(3), at(4)>(tl, q);
      step<false>(w, e);
      tile_add<at(4), at(5)>(tl, q);
      step<false>(w, e);
      tile_add<at(5), NG>(tl, q);
      step<true>(w, e);
    } else tile_add<0, NG>(tl, q);
    asm volatile("" : "+m"(e));
    const ptrdiff_t d = e.lds;
    char* S3 = S + 3 * d;
// Bits 8 to 23 of the 32 sums of row r become its 16-bit scores.
#define END(r)      \
  PICK(a##r, b##r); \
  st((r < 3 ? S : S3) + r % 3 * d, a##r);
    SIX(END)
#endif
  }
  q += QB;
}

// Runs the whole matrix of job J: fills the cells J.H, the largest leaving gap of each group of six rows J.G and, by
// group, J.low (by how much cells were lowered so far) and J.Z (by how much the floor rose). rose_: cells were lowered;
// J.low and J.Z are complete only then. Returns the largest gap that left a lane.
int dp_simd(const Job& J, bool& rose_) {
  const int n = J.n, nr = J.nr;
  const IPar& P = J.P;
  const V zero = _mm512_setzero_si512(), lane = lanes();
  vge = all16(P.ge);
  vo = all16(P.o);
  Far e;
  V* k = (V*)e.k;
  k[LANE_BEFORE] = vsub(lane, all16(1));
  k[HALF_TOP] = _mm512_set4_epi32(0x07060706, 0x07060706, -1, -1);
  k[BACK_8] = vsub(_mm512_or_si512(lane, all16(7)), all16(8));
  k[BACK_16] = vsub(k[BACK_8], all16(8));
  k[BACK_24] = all16(7);
  k[Z_BACK] = all16((n - 1) * P.ge);
  k[MOST] = all16(P.T);
  pick = vadd(_mm512_mullo_epi16(lane, all16(0x404)), all16(0x201));  // byte indices 4l + 1, 4l + 2 for word l
  const ptrdiff_t oend = (ptrdiff_t)n * 64;
  e.lds = J.lds;
  e.ldh = (ptrdiff_t)J.ld * 64;
  e.o0 = 64 - oend;
  // Layout of the work space J.W, in rows of lds bytes: F, the lowered row, two buffers of KG rows of scores, then one
  // kept copy of F for each insert in the rows.
  char *H = (char*)J.H, *F = (char*)J.W, *low = F + e.lds, *Sa = low + e.lds, *Sb = Sa + KG * e.lds,
       *kept = Sb + KG * e.lds;
  e.prof = J.prof - e.o0;
  e.let = J.let;
  const int32_t* rc = J.rc;
  for (ptrdiff_t o = 0; o < oend; o += 64) {
    asm("" : "+r"(o));
    st(H + o, zero);
    st(F + o, zero);
  }
  {
    int m = 0;
    // Inserts an event so that the list is sorted by row; within one row, taking up comes before keeping.
    auto put = [&](Far::Ev x) {
      int y = m++;
      for (; y && (e.ev[y - 1].row > x.row || (e.ev[y - 1].row == x.row && x.from && !e.ev[y - 1].from)); y--)
        e.ev[y] = e.ev[y - 1];
      e.ev[y] = x;
    };
    for (int x = 0; x < J.nrj; x++) {
      const Step& u = J.rj[x];
      char* p = kept + x * e.lds - e.o0;
      cp from = H - e.o0 + u.c * e.ldh;
      put({from, nullptr, p, 0});
      // gain: rise of the floor over the rows less the price
      put({H - e.o0 + u.e * e.ldh, from, p, (u.e - u.c) * P.ge - u.price});
    }
    e.ev[m].row = nullptr;
    e.next = e.ev;
  }
  // Inserts in the columns: first and last column are split into lane and segment.
  for (int x = e.ncol = 0; x < J.ncj; x++, e.ncol++) {
    const Step& u = J.cj[x];
    Far::Col& q = e.col[x];
    const int wc = u.c / n, sc = u.c - wc * n, we = u.e / n, se = u.e - we * n;
    q.from = e.o0 + 64 * sc;
    q.to = e.o0 + 64 * se;
    q.in = 1u << wc;
    q.out = 1u << we;
    q.later = -2u << we;
    q.after = 0;
    for (int y = 0; y < x; y++) q.after |= (J.cj[y].e <= u.c) << y;
    st((char*)q.least, all16((sc + 1) * P.ge + u.price));
    st((char*)q.gain, all16((u.e - u.c) * P.ge - u.price));
    st((char*)q.lane, all16(wc));
  }
  e.tle = J.tl + (size_t)n * SEG;
  cp q = J.q;
  // The floor at the start: each lane stands n gap extensions over the lane before.
  wC = wD = wZ = vadd(_mm512_mullo_epi16(lane, all16(n * P.ge)), all16(P.base - 2 * P.ge));
  wE = zero;
  wM = k[ALL] = all16(-P.o);
  Walk w{F - e.o0, H - e.o0, nullptr, nullptr, nullptr, 0};
  // The scores of the first six rows, with no DP steps in between.
  tiles<false>(J, e, q, rc, Sa, w);
  char* G = (char*)J.G;
  int since = 0, g = 0;  // since: row at which the floor last started; g: last group in low, Z
  J.low[0] = J.Z[0] = 0;
  bool rose = false;
  // One round for each group of KG rows: its DP steps run while the scores of the next group are made.
  for (int i = 0;; i += KG) {
    w.S = Sa - e.o0;
    e.end = w.S + KG * e.lds;
    st(G, wM);
    G += 64;
    k[ALL] = _mm512_max_epi16(wM, k[ALL]);
    wM = vsub(zero, vo);
    // A gap stands more than P.T over the floor, or the floor has risen for more than P.most rows: the floor starts
    // anew, and the row above (as a copy in low), the open gaps and the kept gaps are lowered with saturation.
    if (__builtin_expect(mask_bits32(_mm512_cmpgt_epi16_mask(k[ALL], k[MOST])) || i - since > P.most, 0)) {
      row_in(w, e);
      // up: excess over P.T; back: rise of the floor since it started
      const int up = std::max(top16(vadd(k[ALL], vo)) - P.o - P.T, 0), back = (i - since) * P.ge;
      const V d = all16(up + back);
      for (ptrdiff_t o = 0; o < oend; o += 64) {
        st(low + o, _mm512_subs_epu16(ld(w.Hp + e.o0 + o), d));
        st(F + o, _mm512_subs_epu16(ld(F + o), d));
      }
      // Gaps that were kept before the lowering are taken up lower by the same amount.
      for (Far::Ev* x = e.next; x->row; x++)
        if (x->from && x->from <= w.Hp) x->gain -= up + back;
      w.Hp = low - e.o0;
      wZ = vsub(wZ, all16(back));
      k[ALL] = _mm512_max_epi16(vsub(k[ALL], all16(up)), wM);
      wC = vmax(_mm512_subs_epu16(wC, d), wZ);
      wD = vmax(_mm512_subs_epu16(wD, d), wZ);
      for (; g + 1 < i / KG; g++) J.low[g + 1] = J.low[g], J.Z[g + 1] = J.Z[g];
      J.low[g + 1] = J.low[g] + up + back;
      J.Z[g + 1] = J.Z[g] + up;
      g++;
      since = i;
      rose = true;
      step_first(w, e);
    }
    // The last group: the remaining rows are finished without further tiles.
    if (i + KG >= nr) {
      for (const cp end = Sa - e.o0 + (nr - i) * e.lds; w.S != end;) step<false>(w, e);
      row_in(w, e);
      break;
    }
    std::swap(Sa, Sb);  // the two score buffers change roles
    tiles<true>(J, e, q, rc + i + KG, Sa, w);
  }
  if ((rose_ = rose))
    for (; g <= nr / KG; g++) J.low[g + 1] = J.low[g], J.Z[g + 1] = J.Z[g];
  st(G, wM);
  return top16(vadd(_mm512_max_epi16(wM, k[ALL]), vo)) - P.o;
}

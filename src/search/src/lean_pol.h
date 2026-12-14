// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_pol.h: part of lean.cpp; polish (refinement of an alignment on the coordinates) of rows Ln in batches.
// A batch of up to RUN rows goes through the steps of pol2.h and gate.h one step at a time, so that the code and the
// scratch of a step stay in the first caches. The input of a row is its working line w, the result becomes its written
// line o.
// A tier is a small number (four bits) that names a set of steps: TI[tier] is a mask of the step bits of pol2.h and
// gate.h.
// While a batch is worked on, the data of the rows that follow it in the list are prefetched.

#pragma once
#include "lean.h"
#include "lean_aln.h"
#include "lean_fit.h"
#include "pol2.h"
#include "sift.h"
#include "gate.h"

namespace {
using pol2::FAR;
using pol2::HOP;
using pol2::SWEEP;
using pol2::GROW;

// Two tiers behind those of gate.h: for lines filled in lean_fill.h and for further parts added in lean_more.h.
enum { FILLED = gate::NO, PART2 };

// Step mask of each tier: first the choices of gate.h except its first one (no polish), then FILLED and PART2. Sixteen
// entries, because polish_all() packs a tier into four bits.
int TI[16];
using Pts = pol2::Pts;
pol2::Par PP;  // settings of the polish steps
sift::Par SP;  // settings of the test of aligned pairs (sift.h)
gate::Par GT;  // settings and nets that choose steps (gate.h)
thread_local pol2::Work PW;  // work area of the thread for all steps
Pts* PT;  // by chain number: the packed points that pol2 reads
// KV, KC: weights of what the written line itself says for its pair: ln(1 + fitting pairs x lDDT), see got_of(), and
// its pairs as a share of the longer chain. SWEPT, GATED: added to that logarithm after a sweep and after the gated
// steps.
float KV, KC, SWEPT, GATED;

// HOPS[Ln::src]: bits flipped in a step mask that holds FAR, which replaces the jump by a hop (hop.h); only src 1
// hops. REACH[1]: residues past the ends of such a row that are prefetched. AHEAD: rows prefetched ahead of a hop.
int HOPS[2], REACH[2], AHEAD;

enum { GOT = 30 };  // steps of the byte Ln::got per unit of the logarithm

// Slope and offset of the estimate that got_of() makes from the rigid fit where a row has no count.
constexpr float RAW1 = 1.4f, RAW0 = 2;

// The logarithm kept in Ln::got (0 = none, else 1 + GOT x value). Without one it is estimated from the column F_QT3 of
// the rigid fit, decoded from its byte, and is never below 0.
inline float got_of(const Ln& l) {
  return l.got ? (l.got - 1.f) / GOT : std::max(0.f, RAW1 * (FLO[F_QT3] + FSTEP[F_QT3] * (l.w.q() & 255)) - RAW0);
}

// The same for sixteen rows: got = their bytes Ln::got, qt3 = their decoded columns F_QT3.
inline VF got_of(VI got, VF qt3) {
  return _mm512_mask_mov_ps(greater(vf(0), vf(RAW1) * qt3 - vf(RAW0)), _mm512_test_epi32_mask(got, got),
                            (vf(got) - vf(1)) * vf(1.f / GOT));
}

// Fills PT with the packed points of all NC chains.
void pol_chains() {
  PT = (Pts*)big_alloc(sizeof(Pts) * NC);
  for (int i = 0; i < NC; i++) PT[i] = pol2::pack(C[i].L, C[i].p, C[i].r, C[i].un);
}

// Reads the settings of the polish, loads gate.bin (the run fails without it), fills TI and packs the chains. Runs
// once, before the first polish().
void pol_init() {
  KV = P("rank.v", 1.5);  // weight of the logarithm of got_of()
  KC = P("rank.c", 2.5);  // weight of the share of the longer chain
  SWEPT = P("rank.swept", .2);
  GATED = P("rank.gated", .05);
  // Rows of src 1 take HOP in place of FAR.
  HOPS[1] = FAR | HOP;
  AHEAD = P("o.rows", 4);
  REACH[1] = P("o.ahead", 64);
  PP.read();
  SP.read();
  SP.cuts();
  GT.read();
  if (const Blob b = model_file("gate.bin"); !GT.load(b.p, b.n)) run_fail("model", "gate.bin cannot be read");
  for (int k = 1; k < GT.net->n; k++) TI[k - 1] = GT.net->how[k];
  TI[FILLED] = P("fl.how", SWEEP | GROW);  // steps for filled lines
  TI[PART2] = P("mo.how", SWEEP);  // steps for further parts of a line
  pol_chains();
}

enum { GUESS = 1 << 15 };  // flag bit in fit_of(): the count is an estimate

// From the last test on, the first 16 bits of Ln::pose are reused for the number of pairs that fit; with the bit GUESS
// set it is the number that the rigid fit lets expect.
inline uint16_t& fit_of(const Ln& l) { return *(uint16_t*)&l.pose; }

enum { RUN = 64 };  // most rows of a batch: one bit each in a 64-bit mask

// Sets a0, b0, a1, b1 (start and end, exclusive, in both chains) and len (aligned pairs) of a row from its working line
// w. Needs nw >= 1.
inline void spans(Ln& l) {
  const Blk &x = l.w[0], &y = l.w[l.nw - 1];
  VI s = vi(0);
  l.a0 = x.a;
  l.b0 = x.b;
  l.a1 = y.a + y.n;
  l.b1 = y.b + y.n;
  // A block is three 16-bit words, so a vector holds ten blocks; the mask loads every third word, the lengths n.
  for (int k = 0; k < l.nw; k += 10)
    s = _mm512_add_epi16(s, _mm512_maskz_loadu_epi16(0x24924924 & _bzhi_u32(~0u, 3 * std::min(l.nw - k, 10)), l.w + k));
  l.len = _mm512_reduce_add_epi32(add(vlow(s), vhigh(s)));
}

// Encodes what a row may pay, in microseconds, as a byte: 16 ln(us) + 64, limited to 0..255 (about .018 to 150,000).
// The 16-bit pay of a row holds two such bytes: low, for a line that is sure to come to cover half of the shared domain
// with pairs that fit; high, for a unit of its value.
inline VI pay_byte(VF us) {
  return _mm512_cvtps_epi32(lesser(greater(vf(16) * vln(greater(us, vf(1e-9f))) + vf(64), vf(0)), vf(255)));
}

// Inverse of pay_byte(): microseconds from the byte.
inline VF paid(VI b) { return vexp((vf(b) - vf(64)) * vf(1.f / 16)); }

bool early;  // polish before the walk: the result also becomes w

// What the hops of its batch have made of a row: its blocks, and whether it is left to the plain jump.
struct Hopped {
  const Blk* b;
  int nb;
  bool left;
};

// Polishes the rows LN[u[0 .. n)], n <= RUN, row k by the steps of tier t[k], one step at a time over all rows. u and t
// must be readable up to index 2n - 1: the entries from n on are the rows to come, which are only prefetched; u[have]
// is the last entry that may be read beyond that. pay[k] (two bytes of pay_byte(), read sixteen at a time) is needed
// where a tier holds gate::GATE. A line that changed is stored with renew(); Ln::got is set for every row. put_by: only
// the hops are made, and noted there; made: they are taken from there.
void polish(const int32_t* u, const uint8_t* t, int n, const uint16_t* pay = nullptr, int have = 0,
            Hopped* put_by = nullptr, const Hopped* made = nullptr) {
  static thread_local pol2::Line h[RUN];  // the lines as the steps leave them
  static thread_local void* bf;  // buffer for the new blocks, cap bytes
  static thread_local size_t cap;
  static thread_local int was = -1;  // second chain of the last prefetch
  static thread_local const int32_t* next;  // first row whose points are not yet prefetched
  size_t need = tri::CAP;  // blocks that the buffer must hold
  alignas(64) float got[RUN] = {};  // value for Ln::got, as got_of()
  alignas(64) uint16_t how[RUN] = {};  // steps that the row still takes, as a bit mask
  alignas(64) uint8_t by[RUN];
  // Set up each row: its steps, its working line as the start, and the expected logarithm after a sweep.
  for (int k = 0; k < n; k++) {
    const Ln& l = LN[u[k]];
    need += pol2::room(PT[l.a], l.nw);
    how[k] = TI[t[k]];
    if (how[k] & FAR) how[k] ^= HOPS[l.src];
    h[k].b = l.w;
    h[k].nb = l.nw;
    h[k].pose = &l.pose;
    h[k].i.core = 0;
    h[k].tot.n1 = 0;
    h[k].per = 0;
    got[k] = got_of(l) + SWEPT;
  }
  // loose bound: pages come when first touched
  if (need * sizeof(Blk) > cap) bf = ::room(bf, cap, need * sizeof(Blk));
  Blk* o = (Blk*)bf;
  PW.open();
  // Bit k of the result is set if row k takes any of the steps s.
  auto rows = [&](int s) {
    return _cvtmask32_u32(_mm512_test_epi16_mask(vi(how), _mm512_set1_epi16(s))) |
           (uint64_t)_cvtmask32_u32(_mm512_test_epi16_mask(vi(how + 32), _mm512_set1_epi16(s))) << 32;
  };
  // Asks for the points of the rows up to u[to]: of the first chain the stretch of the line with a margin r (at most
  // 512 residues from a0), of the second chain the first 1024 residues unless it is that of the row before. Each
  // request first ends the one before it; the last is left to the next jump.
  auto ahead = [&](int to) {
    for (; next <= u + to; next++) {
      const Ln& y = LN[*next];
      const Pts &A = PT[y.a], &B = PT[y.b];
      const int r = TI[t[next - u]] & FAR ? HOPS[y.src] ? line_ahead(A.c.mids() + (y.a0 >> 4)),
                line_ahead(A.c.mids() + cpl::mids(A.f.L) + (y.a0 >> 4)), REACH[y.src] : PP.f.reach : 16;
      PW.ah.rest();
      PW.ah = {(char*)(A.c.xy + (std::max(0, y.a0 - r) & ~15)),
               (char*)(A.c.xy + std::min({A.f.L, y.a1 + r, y.a0 + 512})),
               (char*)B.c.xy,
               (char*)(B.c.xy + (y.b != was ? std::min(B.f.L, 1024) : 0)),
               (char*)A.c.zw - (char*)A.c.xy,
               (char*)B.c.zw - (char*)B.c.xy};
      was = y.b;
    }
  };
// Runs step s on every row that takes it, in rising order; `also` is code run before each step.
#define EACH(s, also)                                            \
  for (uint64_t x = rows(pol2::s); x;) {                         \
    const int k = _tzcnt_u64(x);                                 \
    const Ln& l = LN[u[k]];                                      \
    x &= x - 1;                                                  \
    also pol2::step<pol2::s>(PW, PP, PT[l.a], PT[l.b], h[k], o); \
  }
  // The call before may have prefetched into this batch; otherwise start at its first row.
  if (next < u || next > u + n) next = u;
  // The two chains of row k for hops(), with the points of the next AHEAD rows asked for.
  auto ends = [&](int k) {
    ahead(std::min(k + AHEAD, n - 1));
    PW.ah.rest();
    return pol2::Ends{PT[LN[u[k]].a], PT[LN[u[k]].b], true};
  };
  // Hops first; the rows that hops() returns take the plain jump FAR instead.
  uint64_t left = 0;
  if (made)
    for (uint64_t x = rows(HOP); x; x &= x - 1) {
      const int k = _tzcnt_u64(x);
      h[k].b = made[k].b, h[k].nb = made[k].nb, h[k].i = pol2::HOPPED, left |= uint64_t(made[k].left) << k;
    }
  else {
    if (const uint64_t on = rows(HOP)) left = pol2::hops(PW, PP, on, ends, h, o);
  }
  if (put_by) {
    for (uint64_t x = rows(HOP); x; x &= x - 1) {
      const int k = _tzcnt_u64(x);
      put_by[k] = {h[k].b == LN[u[k]].w ? h[k].b : keep(h[k].b, h[k].nb), h[k].nb, bool(left >> k & 1)};
    }
    PW.busy = false;
    return;
  }
  for (; left; left &= left - 1) how[_tzcnt_u64(left)] |= FAR;
  EACH(FAR, ahead(x ? _tzcnt_u64(x) : n - 1);)  // prefetch runs one jump ahead
  ahead(n - 1);
  PW.ah.rest();
  // What the next rows need is prefetched in bursts, so that their page look-ups overlap: the records of the batch
  // after the next, then the chain records and blocks of the next batch.
  for (int k = 0; k < n; k++) line_ahead(LN + u[std::min(2 * n + k, have)]);
  for (int k = n; k < 2 * n; k++) {
    const Ln& x = LN[u[k]];
    line_ahead(PT + x.a);
    line_ahead(PT + x.b);
    line_ahead(x.w);
    line_ahead((char*)&x.w[0] + 63);
    line_ahead((char*)&x.w[0] + (x.nw > 10) * 127);
    line_ahead(x.w + x.nw - 1);
  }
  // The sweep sees all rows; the flag in Ends says which of them take it.
  pol2::sweep(
      PW, PP, n,
      [&](int k) {
        const Ln& l = LN[u[k]];
        return pol2::Ends{PT[l.a], PT[l.b], bool(how[k] & SWEEP)};
      },
      h, o);
  // A line that is no longer sound for the lengths of its chains goes back to the working line.
  for (int k = 0; k < n; k++)
    if (const Ln& l = LN[u[k]]; !pol2::sound(h[k], PT[l.a].f.L, PT[l.b].f.L)) h[k].b = l.w, h[k].nb = l.nw;
  // Second burst for the next batch: likely domains, points and per-residue data at the ends of its lines.
  for (int k = n; k < 2 * n; k++) {
    const Ln& x = LN[u[k]];
    const Pts &A = PT[x.a], &B = PT[x.b];
    line_ahead(A.un);
    line_ahead(B.un);
    line_ahead(A.c.xy + x.a0);
    line_ahead(A.c.zw + x.a0);
    line_ahead(A.c.zw + x.a1);
    line_ahead(A.r + x.a0);
    line_ahead(A.r + x.a1);
    line_ahead(B.c.xy + x.b0);
    line_ahead(B.c.zw + x.b1);
    line_ahead(B.r + x.b0);
  }
  // Exact steps for the rows whose tier holds GROW.
  if (const uint64_t on = rows(GROW)) {
    gx::Sizes sz;
    for (uint64_t x = on; x; x &= x - 1) {
      const int k = _tzcnt_u64(x);
      sz.add(k, h[k].b, h[k].nb);
    }
    pol2::exact(
        PW, [](int) { return &PP.y; }, sz.list(on, by), by,
        [&](int k) { return pol2::Ends{PT[LN[u[k]].a], PT[LN[u[k]].b], true}; }, h, o, [](int) { return false; },
        [](int, int*) {});
  }
  // Gated rows: the nets of gate.h predict what each choice of further steps gives, and the row takes the choice that
  // earns most beyond its cost at the pay of the row; how[] is replaced by the steps of that choice.
  if (const uint64_t on = rows(gate::GATE)) {
    alignas(64) float fit[RUN] = {}, us[2][RUN];  // fit: counts from gate::run; us: the two pays
    // Decode the two bytes of pay into microseconds, sixteen rows at a time.
    for (int k = 0; k < n; k += 16) {
      const VI x = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(pay + k)));
      put(us[0] + k, paid(_mm512_and_si512(x, vi(255))));
      put(us[1] + k, paid(_mm512_srli_epi32(x, 8)));
    }
    gate::run(
        PW, PP, GT, on, how, h, fit, o,
        [&](int k) {
          const Ln& l = LN[u[k]];
          return gate::Row{PT[l.a], PT[l.b], l.s, (float)l.src, FLO[F_ID] + FSTEP[F_ID] * (l.o.q() & 255)};
        },
        [&](int m, const int* k, int net, const VF* x0, const VF* x1, const float* pairs) {
          const gate::Net& N = GT.net[net];
#ifdef S128_SSE2
          for (int i = 0; i < m; i++)
            how[k[i]] = N.how[gate::best(N, x0[i], x1[i], us[0][k[i]], us[1][k[i]], pairs[i])];
#else
          VF z[4];
          gate::eval(N, x0, x1, z);
          // Two rows a vector: row i in lanes 0-7, row o in lanes 8-15; bits 0-7 and 8-15 of c mark their choices. With
          // m odd the last row stands in both halves.
          for (int i = 0; i < m; i += 2) {
            const int o = std::min(i + 1, m - 1);
            auto two = [](float a, float b) { return _mm512_mask_mov_ps(vf(a), 0xff00, vf(b)); };
            const unsigned c = gate::best(N, z + i, two(us[0][k[i]], us[0][k[o]]), two(us[1][k[i]], us[1][k[o]]),
                                          two(pairs[i], pairs[o]));
            how[k[o]] = N.how[_tzcnt_u32(c >> 8)];
            how[k[i]] = N.how[_tzcnt_u32(c)];
          }
#endif
        });
    // Where the gate has counted, the logarithm follows the count in place of the estimate.
    for (int k = 0; k < n; k++)
      if (fit[k] > 0) got[k] = ln(1 + fit[k]) + GATED;
  }
  // Start the prefetch for the first row of the next batch that takes a jump.
  for (int k = n; k < 2 * n; k++)
    if (TI[t[k]] & FAR) {
      ahead(k);
      PW.ah.rest();
      break;
    }
  EACH(WIDE, )
  EACH(TWO, )
#undef EACH
  for (uint64_t x = rows(pol2::FINE); x; x &= x - 1) {
    const int k = _tzcnt_u64(x);
    pol2::fine(PW, PP, PT[LN[u[k]].a], PT[LN[u[k]].b], h[k], o);
  }
  // Encode got as the byte of Ln::got: 1 + GOT x got, rounded to nearest.
  for (int k = 0; k < n; k += 16)
    _mm_store_si128((__m128i*)(by + k), _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(vf(1.5f) + vf(GOT) * vf(got + k))));
  for (int k = 0; k < n; k++) {
    Ln& l = LN[u[k]];
    l.got = by[k];
    if (h[k].b == l.w) continue;  // no step changed the line
    renew(l, h[k].b, h[k].nb);
    if (early) l.w = l.o, l.nw = l.no, spans(l);
  }
  PW.busy = false;
}

// The same with one tier for all rows; the tier must not hold gate::GATE, as there is no pay. u must be readable up to
// index 2n - 1.
void polish(const int32_t* u, int n, int tier) {
  uint8_t t[2 * RUN];
  memset(t, tier, sizeof t);
  polish(u, t, n);
}

// Polishes the n rows `which` on all threads in batches of RUN, sorted by their second chain so that neighbours share
// it in the cache. by[i] = second chain << 4 | tier; pay[i] = the two bytes of pay_byte() in its low 16 bits.
void polish_all(const int32_t* which, const uint32_t* by, const uint32_t* pay, int64_t n) {
  std::vector<uint32_t> at(NC + 1);
  std::vector<int32_t> u(n + RUN + 8, n ? which[0] : 0);  // padded with a valid row, as polish() reads ahead
  std::vector<uint8_t> t(u.size());
  std::vector<uint16_t> v(u.size());
  // Counting sort by the second chain.
  for (int64_t i = 0; i < n; i++) at[(by[i] >> 4) + 1]++;
  for (int i = 0; i < NC; i++) at[i + 1] += at[i];
  for (int64_t i = 0; i < n; i++) {
    const uint32_t j = at[by[i] >> 4]++;
    u[j] = which[i];
    t[j] = by[i] & 15;
    v[j] = pay[i];
  }
  // The rows from `late` on are shared out in smaller pieces, so that the threads end together. Since the end of a batch
  // decides which lines hop.h refuses, their hops are made first, batch by batch, by the threads that wait for them.
  const int64_t late = G.nthreads > 1 ? std::max<int64_t>((n - 1) / RUN - 2 * G.nthreads + 1, 0) * RUN : n;
  std::vector<Hopped> made(n - late);
  std::vector<std::atomic<bool>> ready((n - late + RUN - 1) / RUN);
  std::atomic<int64_t> next{late};
  auto batch = [&](int64_t lo, int64_t hi, Hopped* put_by, const Hopped* made) {
    polish(&u[lo], &t[lo], std::min(hi, n) - lo, &v[lo], std::min<int64_t>(3 * RUN, n - lo), put_by, made);
  };
  // False if a fault may have dropped the hops of the batch of row i.
  auto hopped = [&](int64_t i) {
    for (int k = 0; !ready[(i - late) / RUN].load(std::memory_order_acquire); k++)
      if (next.load(std::memory_order_relaxed) < n) {
        if (const int64_t at = next.fetch_add(RUN); at < n)
          batch(at, at + RUN, &made[at - late], nullptr), ready[(at - late) / RUN].store(true, std::memory_order_release);
      } else if (lost_n) return false;
      else if (k < 1000) spin_hint();
      else sched_yield();
    return true;
  };
  parallel(n, 8, 4 * RUN, [&](int64_t lo, int64_t hi, int) {
    for (int64_t at = (lo + RUN - 1) / RUN * RUN; at < std::min(hi, late); at += RUN) batch(at, at + RUN, nullptr, nullptr);
    for (int64_t at = std::max(lo, late), e; at < hi; at = e)
      if (e = std::min(hi, at / RUN * RUN + RUN); hopped(at)) batch(at, e, nullptr, &made[at - late]);
  });
}
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// mask.cpp: cuts the disordered stretches out of predicted chains, before encoding and search.
// Such stretches carry no fold, cost time and cause chance hits. That stretches of low confidence are to be ignored:
// Holm, Nucleic Acids Res 50:W210, 2022, introduction.
// Method: two states, keep and drop, and the best path through the chain (Viterbi, IEEE Trans Inf Theory 13:260, 1967).
// A kept residue earns min(UP (pLDDT - T), CAP) above T and max(pLDDT - T, -LO) below; a dropped one earns 0. A change
// of state costs SWITCH; the state at either end of the chain is free. Kept runs are then widened by MARGIN residues.
// mask() lowers T where too little of a chain would be left.

#include "stages.h"

namespace {
// Settings of the mask. T: pLDDT threshold; UP, CAP, LO, SWITCH, MARGIN: see the head of the file. LEAST: chains of at
// most this length are not cut, and the fewest residues that a cut chain may keep. ENOUGH: upper limit on the number of
// kept residues that is required once T has been lowered (see mask()).
struct Par {
  int T, LO, CAP, SWITCH, UP, MARGIN, LEAST, ENOUGH;
};

// Reads the settings once, at the first call.
const Par& par() {
  static const Par p = {(int)P("mask.t", 62),       (int)P("mask.lo", 25),     (int)P("mask.cap", 30),
                        // With these defaults 25 residues at pLDDT 70, the level of a good backbone in Holm 2022 (see
                        // the head), earn 25 x 3 x 8 = 600, the cost of both changes of state around a kept run in a
                        // disordered chain.
                        (int)P("mask.switch", 300), (int)P("mask.up", 3),      (int)P("mask.margin", 3),
                        (int)P("mask.min", 40),     (int)P("mask.enough", 100)};
  return p;
}

// Finds the kept runs of a chain with confidences pl[0..L): run k is [run[2k], run[2k + 1]); returns their number. run
// needs room for L + 2 ints; up to 31 bytes behind pl[L - 1] are read (within PADL). d = score of the best path that
// ends in keep less that of the best path that ends in drop. It is clamped to +-SWITCH before each step, and the state
// changes at the last place where d was clamped on the side of the old state. 32 residues, one per 16-bit lane, are
// handled at a time.
int kept_runs(const uint8_t* pl, int L, int* run, const Par& p) {
  typedef __m512i I;
  auto w = [](int x) { return _mm512_set1_epi16(x); };
  const I S = w(p.SWITCH), Z = w(0),
          // back: lane indices that shift a vector up by one 16-bit lane.
          back = _mm512_set_epi16(30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9,
                                  8, 7, 6, 5, 4, 3, 2, 1, 0, 0);
  auto add = [](I a, I b) { return _mm512_add_epi16(a, b); };
  auto most = [](I a, I b) { return _mm512_max_epi16(a, b); };
  // Inclusive prefix scan of the 32 lanes under f (sum or maximum): shifts by 1, 2, 4, 8 and 16 lanes, zeros moving in.
  auto scan = [&](I x, auto f) {
    x = f(x, _mm512_maskz_permutexvar_epi16(~1u, back, x));
    x = f(x, _mm512_alignr_epi32(x, Z, 15));
    x = f(x, _mm512_alignr_epi32(x, Z, 14));
    x = f(x, _mm512_alignr_epi32(x, Z, 12));
    return f(x, _mm512_alignr_epi32(x, Z, 8));
  };
  // What keeping each of the residues i .. i + 31 earns.
  auto earn = [&](int i) {
    const I x = _mm512_sub_epi16(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(pl + i))), w(p.T));
    return most(_mm512_min_epi16(most(x, _mm512_mullo_epi16(x, w(p.UP))), w(p.CAP)), w(-p.LO));
  };
  alignas(64) int16_t e[32];
  int d = 0, i = 0, nr = 0, from = 0;  // from: start of the kept run that is open; nr: entries in run
  // Ends a loop at the first lane set in out, or at the last residue of the chain: sets d to the value of x there and
  // returns the number of lanes consumed; -1 if the loop goes on with the next 32 residues.
  auto leave = [&](I x, unsigned out) {
    if (!out && L - i > 32) return -1;
    const int k = std::min<int>(_tzcnt_u32(out), L - i - 1);
    _mm512_store_si512(e, x);
    d = e[k];
    return k + 1;
  };
  // The first state is free: d is the plain running sum until it passes +-SWITCH or the chain ends. The last lane of x
  // carries the sum into the next 32 residues.
  for (I x = Z;; i += 32, x = _mm512_permutexvar_epi16(w(31), x)) {
    x = add(scan(earn(i), add), x);
    if (const int k = leave(x, _mm512_cmpgt_epi16_mask(_mm512_abs_epi16(x), S)); k > 0) {
      i += k;
      break;
    }
  }
  bool keep = i < L ? d > 0 : d >= 0;
  // One round per state. Here d has the sign of the current state: positive speaks for staying in it.
  for (d = keep ? d : -d; i < L; d = -d) {
    int at = i;  // where the state changes, if it does
    for (I x = w(d);; i += 32, x = _mm512_permutexvar_epi16(w(31), x)) {
      // t: earnings with the sign of the state; q: their running sums. The clamped recurrence in closed form: d = q +
      // min(d before, SWITCH - the largest running sum so far); q - t are the sums before each lane.
      const I s = earn(i), t = _mm512_mask_sub_epi16(s, keep - 1u, Z, s), q = scan(t, add);
      x = add(q, _mm512_min_epi16(x, _mm512_sub_epi16(S, scan(_mm512_sub_epi16(q, t), most))));
      // The state is left where d falls under -SWITCH; held marks the lanes where d will be clamped at +SWITCH.
      const int k = leave(x, _mm512_cmplt_epi16_mask(add(x, S), Z));
      unsigned held = _mm512_cmpgt_epi16_mask(x, S);
      if (k > 0) held = _bzhi_u32(held, std::min(k, L - i - 1));
      at = held ? i + 32 - __builtin_clz(held) : at;
      if (k > 0) {
        i += k;
        break;
      }
    }
    // At the end of the chain the state stays unless the other one is better; a tie goes to keep.
    if (i == L && d >= !keep) break;
    if (keep) run[nr++] = from, run[nr++] = at;
    else from = at;
    keep = !keep;
  }
  if (keep) {
    run[nr++] = from;
    run[nr++] = L;
  }
  // Widen each run by MARGIN on both sides and merge runs that then touch or overlap.
  int m = 0;
  for (int k = 0; k < nr; k += 2) {
    const int a = std::max(run[k] - p.MARGIN, 0), e = std::min(run[k + 1] + p.MARGIN, L);
    if (m && a <= run[m - 1]) run[m - 1] = e;
    else run[m++] = a, run[m++] = e;
  }
  return m / 2;
}
}

// Cuts the disordered stretches out of c, in place. c.full then points to a copy that keeps the letters of the chain as
// read, and c.orig[i] is the residue of c.full behind residue i of c. Chains that are not predicted, short chains and
// chains of which nothing is cut stay as they are.
void mask(Chain& c) {
  Par p = par();
  if (!c.predicted || c.L <= p.LEAST || SET.mask == MASK_OFF) return;
  static thread_local Buf kb;
  int* run = kb.get<int>(c.L + 2);
  // Where fewer than LEAST residues would be left, the threshold is lowered step by step until half of the chain is
  // kept (at least LEAST, and ENOUGH suffice). This ends at the latest when T lies under all values.
  int nr, n;  // number of kept runs; residues in them
  for (int need = p.LEAST;; p.T--, need = std::clamp(c.L / 2, p.LEAST, p.ENOUGH)) {
    nr = kept_runs(c.plddt, c.L, run, p);
    n = 0;
    for (int k = 0; k < nr; k++) n += run[2 * k + 1] - run[2 * k];
    if (n >= need) break;
  }
  if (n == c.L) return;
  Chain* f = tl_new<Chain>(1);
  *f = c;
  f->full = f;
  chain_keep(*f);  // all that is read later of the chain as in the file
  for (int a = 0; a < NATOM; a++) f->x[a] = f->y[a] = f->z[a] = nullptr;
  f->plddt = nullptr;
  uint16_t* orig = tl_new<uint16_t>(n + PADL, 64);
  // Move the kept runs together at the start of every per-residue array; k = residues placed so far.
  for (int r = 0, k = 0; r < nr; r++) {
    const int i = run[2 * r], m = run[2 * r + 1] - i;
    if (i > k) {
      for (int a = 0; a < NATOM; a++)
        if (c.x[a])
          for (float* p : {c.x[a], c.y[a], c.z[a]}) memmove(p + k, p + i, m * sizeof(float));
      for (uint8_t* p : {c.aa, c.plddt}) memmove(p + k, p + i, m);
    }
    for (int t = 0; t < m; t++) orig[k + t] = (uint16_t)(i + t);
    k += m;
  }
  for (int t = 0; t < PADL; t++) orig[n + t] = (uint16_t)(f->L - 1);  // the padding points to the last residue of full
  c.full = f;
  c.orig = orig;
  c.L = n;
  chain_pad(c);
}

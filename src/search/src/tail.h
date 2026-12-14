// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// tail.h: part of lean.cpp, the tail of the list. Pairs without a line of their own get a short line (stub): a tested
// core of two blocks at their anchor, a place where the two chains are expected to match (anch.h).
// The file also replaces full lines that keep few fitting pairs by such a core or by one of their diagonals (mend),
// cuts lines down where the output file is full (cut) and writes the short lines (write).
// Packed words used throughout: an anchor or block start holds the position in the first chain in its low 16 bits and
// that in the second chain in its high 16 bits; a length word holds the pairs of the first block in its low byte, those
// of the second above it.

#pragma once
#include "tail_src.h"
#include "anch.h"

namespace {
namespace tail {
// Own score of a short line of so many pairs. A core shows a place, not kinship, so it stands under all full lines:
// LOWEST (lean_link.h), plus a tenth for each pair beyond the minimum of eight.
inline float short_own(int pairs) { return LOWEST + .1f * (pairs - 8); }

// Number of pairs in both blocks of a core, from its packed length word.
inline int sum(uint32_t n) { return int(n & 255) + int(n >> 8); }

// Writes the first m cores of f as short lines of text into the output buffer. The wide form takes eight lines at a
// time: their 32 positions become four decimal digits each, leading zeros stay zero bytes, each line is laid into a
// 64-byte template and its zero bytes are squeezed out. Division by multiplication with reciprocals: Granlund &
// Montgomery, PLDI 1994, section 4.
inline void text(const Work& W, const Last& last, const anch::Found& f, int m) {
  // Constant tables of the template: bytes 0-15 the two ids, 16-39 the two blocks "a-b:n,a-b:n<TAB>", 40-47 the score
  // and a tab, 48-63 the own score and the end of the line.
  struct Form {
    alignas(64) uint8_t at[8][64], sign[64];  // at[l]: byte shuffle for line l of eight; sign: the punctuation
    char own[17][16];  // own[n]: text "stub:" + short_own(n) + newline, n pairs

    constexpr Form() : at(), sign(), own() {
      for (int n = 0; n < 17; n++) {
        const int x = 10 * -LOWEST + 8 - n;  // -short_own(n) in tenths
        const char t[] = {
            's', 't', 'u', 'b', ':', '-', char('0' + x / 100), char('0' + x / 10 % 10), '.', char('0' + x % 10), '\n'};
        for (int c = 0; c < 11; c++) own[n][c] = t[c];
      }
      const int to[4] = {16, 21, 28, 33};
      for (int l = 0; l < 8; l++) {
        for (int q = 0; q < 4; q++)
          // Digit c of position q (16-bit word 4l + q): index bit 6 picks the second source, which holds tens and
          // units.
          for (int c = 0; c < 4; c++) at[l][to[q] + c] = 2 * (4 * l + q) + (c & 1) + (c & 2) * 32;
        at[l][26] = 4 * l;  // the two block lengths, one digit each, from the length words
        at[l][38] = 4 * l + 1;
      }
      for (int h : {0, 12}) sign[20 + h] = '-', sign[25 + h] = ':', sign[27 + h] = h ? '\t' : ',';
    }
  };

  static constexpr Form form;
  // The printed score of every job, at most W.top, as text in a word of 8 bytes; its first five bytes are written.
  alignas(64) uint64_t score[anch::ROOM];
  for (int g = 0; g < m; g += 16)
    scores(lesser(_mm512_mask_i32gather_ps(vf(0), first(std::min(m - g, 16)), vi(f.job + g), W.s.data(), 4), vf(W.top)),
           score + g);
  char* p = out_at();
  const Name* const nm = last.nm;
  const bool far = last.big;
  // General path for line i, through out_line(); taken where the top bit of Name::l is set for either chain.
  auto odd = [&](int i) {
    const uint32_t j = f.job[i], u = f.u[i], t = f.v[i], n = f.n[i];
    Blk k[2] = {{uint16_t(u), uint16_t(u >> 16), uint16_t(n & 255)},
                {uint16_t(t), uint16_t(t >> 16), uint16_t(n >> 8)}};
    out_took(p);
    out_line(C[W.x[j]].u0, C[W.y[j]].u0, {k, 2}, std::min(W.s[j], W.top), short_own(sum(n)), true);
    p = out_at();
  };
#if SS_V3
  // Scalar form, one line at a time; it writes the same bytes as the vector form below.
  for (int i = 0; i < m; i++) {
    const uint32_t j = f.job[i], n = f.n[i];
    const Name &a = nm[W.x[j]], &b = nm[W.y[j]];
    if (__builtin_expect((a.l | b.l) >> 31, 0)) {
      odd(i);
      continue;
    }
    // last.big: the ids are written by last.name(). Otherwise an id lies in the 8 bytes of Name::id, and bits 16-19 of
    // Name::l say how many bytes it takes in the line.
    if (__builtin_expect(far, 0)) p = last.name(last.name(p, W.x[j]), W.y[j]);
    else
      for (const Name& x : {a, b}) memcpy(p, &x.id, 8), p += x.l >> 16 & 15;
    // One block as "a-b:n" (1-based positions, one digit of length), followed by the character `then`.
    auto block = [](char* p, uint32_t u, char n, char then) {
      p = number(number(p, (u & 0xffff) + 1, '-'), (u >> 16) + 1, ':');
      p[0] = '0' + n;
      p[1] = then;
      return p + 2;
    };
    p = block(block(p, f.u[i], n, ','), f.v[i], n >> 8, '\t');
    memcpy(p, score + i, 8);
    p[5] = '\t';
    memcpy(p + 6, form.own[sum(n)], 16);
    p += 17;  // 5 bytes of score, a tab, 11 bytes of own score and newline
  }
#else
  const uint64_t digits = 0x1ef1efull << 16;  // bytes of the template that hold digits of positions
  // Lane order that interleaves f.u and f.v, so that the four positions of line l are the 16-bit words 4l to 4l + 3.
  const VI zip = _mm512_or_si512(_mm512_srli_epi32(LANE, 1), _mm512_slli_epi32(_mm512_and_si512(LANE, vi(1)), 4));
  for (int g = 0; g < m; g += 8) {
    auto w = [](int x) { return _mm512_set1_epi16(x); };
    // A number under 100 in each 16-bit word becomes two digits: tens in the low byte, units in the high byte.
    auto two = [&](VI x) {
      return _mm512_sub_epi16(_mm512_slli_epi16(x, 8),
                              _mm512_mullo_epi16(_mm512_mulhi_epu16(x, w((1 << 16) / 10 + 1)), w(2560 - 1)));
    };
    // v: the 1-based positions; hi: v / 100; len: both block lengths as ASCII digits.
    const VI v = _mm512_add_epi16(_mm512_permutex2var_epi32(vi(f.u + g), zip, vi(f.v + g)), w(1)),
             hi = _mm512_srli_epi16(_mm512_mulhi_epu16(v, w((1 << 19) / 100 + 1)), 3),
             len = add(vi(f.n + g), vi('0' | '0' << 8));
    // Adds the ASCII '0' to a digit only where the number reaches `least`, so that leading zeros stay zero bytes.
    auto from = [&](VI x, int least, int add) {
      return _mm512_mask_add_epi16(x, _mm512_cmpge_epu16_mask(v, w(least)), x, w(add));
    };
    // x: thousands and hundreds; y: tens and units (the units digit is always written).
    const VI x = from(from(two(hi), 1000, '0'), 100, '0' << 8),
             y = from(_mm512_add_epi16(two(_mm512_sub_epi16(v, _mm512_mullo_epi16(hi, w(100)))), w('0' << 8)), 10, '0');
    for (int l = 0, e = std::min(m - g, 8); l < e; l++) {
      const uint32_t j = f.job[g + l];
      const Name &a = nm[W.x[j]], &b = nm[W.y[j]];
      if (__builtin_expect((a.l | b.l) >> 31, 0)) {
        odd(g + l);
        continue;
      }
      VI t = _mm512_mask_permutexvar_epi8(
          _mm512_or_si512(_mm512_maskz_permutex2var_epi8(digits, x, vi(form.at[l]), y), vi(form.sign)),
          1ull << 26 | 1ull << 38, vi(form.at[l]), len);
      if (__builtin_expect(!far, 1)) t = _mm512_mask_set1_epi64(_mm512_mask_set1_epi64(t, 1, a.id), 2, b.id);
      else p = last.name(last.name(p, W.x[j]), W.y[j]);
      t = _mm512_inserti32x4(_mm512_mask_set1_epi64(t, 32, score[g + l] & 0xffffffffffull | (uint64_t)'\t' << 56),
                             _mm_load_si128((const __m128i*)form.own[sum(f.n[g + l])]), 3);
      // Only the non-zero bytes of the template are stored.
      const __mmask64 on = _mm512_test_epi8_mask(t, t);
      put(p, _mm512_maskz_compress_epi8(on, t));
      p += __builtin_popcountll(on);
    }
  }
#endif
  out_took(p);
}

// The same count of pairs for sixteen packed length words.
inline VI sum(VI n) { return add(_mm512_and_si512(n, vi(255)), _mm512_srli_epi32(n, 8)); }

// Searches a core for every job of W (chains x, y, anchors one, two, score s) and hands the cores to write() in batches
// (anch::Found). A job whose score reaches W.again[] and whose anchor gives fewer than par.enough pairs is tried again:
// with its other anchor, then further along the diagonal; the best core found is written at the end. name is the stage
// name. W is changed: the jobs that are tried again move to its front. Of equally long cores of a job the first stays,
// which depends on the other jobs; with `watch` the result tells whether that happened.
template <class Fn> bool cores(Work& W, const char* name, Fn write, bool watch = false) {
  anch::Par par;
  bool tied = false;

  enum { CHAINS = 64 };  // chains in a chunk of parallel work

  anch::Sites S;
  S.open(C, G.nchain);
  static anch::Run& R = *new anch::Run;  // working buffers of anch::lines, made once and kept
  par.tries = P("tail.tries", par.tries);
  par.enough = P("tail.enough", par.enough);
  par.gap = P("tail.gap", par.gap);
  par.unlike = P("tail.unlike", par.unlike);
  // residues moved along the diagonal; rounds, 3 at most
  const int step = P("tail.step", 5), rounds = std::min<int>(P("tail.rounds", 3), 3);
  // One round over the jobs J: marks the sites that they need, fills these in parallel, then searches the cores in
  // portions of LOT jobs and passes the results to emit.
  auto round = [&](const anch::Jobs& J, bool stay, auto emit) {
    S.mark(J);
    parallel((G.nchain + CHAINS - 1) / CHAINS, 1, [&](int64_t k, int64_t, int) {
      static thread_local anch::Lists* L = new anch::Lists();
      S.fill(C, k * CHAINS, std::min<int>(G.nchain, (k + 1) * CHAINS), par, *L);
    });
    enum { LOT = 1 << 14 };
    for (size_t at = 0; at < J.n; at += LOT) anch::lines(S, J, at, std::min<size_t>(J.n, at + LOT), par, R, emit);
    S.spent(stay);
  };
  // u, v, n: the best core so far (two block starts, lengths) of each job that is tried again, indexed as the front of
  // W; open: the number of these jobs.
  Lazy<uint32_t> u(W.n + 16), v(W.n + 16), n(W.n + 16);
  size_t open = 0;
  // the five columns of W, which move together
  uint32_t* const of[5] = {W.x.data(), W.y.data(), W.one.data(), W.two.data(), (uint32_t*)W.s.data()};
  stage(name);
  stage_items(W.n);
  // First round, at the first anchor. Of the batch g, jobs whose score reaches W.again[0] are held back for further
  // rounds; the others that found a core are appended to the batch f, which is written.
  round({W.x.data(), W.y.data(), W.one.data(), W.n}, rounds > 1, [&](anch::Found f, const anch::Found& g) {
    VI t[anch::RUN / 16][5];  // the columns of W for the jobs of g
    __mmask16 on[anch::RUN / 16];  // lanes that are held back
    size_t to = open;
    for (int k = 0; k < g.m; k += 16) {
      const __mmask16 in = first(std::min(g.m - k, 16));
      const VI j = _mm512_maskz_loadu_epi32(in, g.job + k), a = vi(g.u + k), b = vi(g.v + k), c = vi(g.n + k);
      for (int q = 0; q < 5; q++) t[k / 16][q] = pick(of[q], j);
      const __mmask16 m = on[k / 16] = from_on(in, as_f(t[k / 16][4]), W.again[0]),
                      out = _mm512_mask_test_epi32_mask(in & ~m, c, c);
      for (auto* z : {&u, &v, &n}) z->upto(to + 16);
      squeeze(&u[to], m, a);
      squeeze(&v[to], m, b);
      squeeze(&n[to], m, c);
      to += __builtin_popcount(m);
      squeeze(f.job + f.m, out, j);
      squeeze(f.u + f.m, out, a);
      squeeze(f.v + f.m, out, b);
      squeeze(f.n + f.m, out, c);
      f.m += __builtin_popcount(out);
    }
    write(f);
    // The held jobs move to the front of W only now, after write(), which is given the old job numbers.
    for (int k = 0; k < g.m; k += 16) {
      const int m = __builtin_popcount(on[k / 16]);
      for (int q = 0; q < 5; q++)
        _mm512_mask_storeu_epi32(of[q] + open, first(m), _mm512_maskz_compress_epi32(on[k / 16], t[k / 16][q]));
      open += m;
    }
  });
  for (int r = 2; r <= rounds; r++) {
    Lazy<uint32_t> J[4];  // new jobs: x, y, the anchor, the index in W
    size_t jobs = 0;
    // Round 2 makes at most two new jobs for a held job, round 3 at most four.
    for (auto& z : J) z.start((2 << r - 2) * open + 16), z.upto(16);
    for (size_t k = 0; k < open; k += 16) {
      // go: held jobs that still have fewer than par.enough pairs and whose score reaches the threshold of this round.
      const __mmask16 go =
          from_on(_mm512_mask_cmplt_epi32_mask(first(std::min<size_t>(open - k, 16)), sum(vi(&n[k])), vi(par.enough)),
                  vf(&W.s[k]), W.again[r - 2]);
      auto len = [&](VI c) { return _mm512_mask_i32gather_epi32(vi(0), go, c, &S.of->L, 8); };
      // up, down: residues by which the first anchor may move along its diagonal towards the ends and the starts of
      // both chains, less the margins anch::END and anch::UP.
      const VI x = vi(&W.x[k]), y = vi(&W.y[k]), a = vi(&W.one[k]), b = vi(&W.two[k]),
               up = sub(lesser(sub(len(x), vlow(a)), sub(len(y), vhigh(a))), vi(anch::END)),
               down = sub(lesser(vlow(a), vhigh(a)), vi(anch::UP));
      auto job = [&](__mmask16 m, VI at) {
        const VI z[4] = {x, y, at, add(vi(k), LANE)};
        for (int q = 0; q < 4; q++) squeeze(&J[q][jobs], m, z[q]);
        jobs += __builtin_popcount(m);
      };
      // New jobs at the first anchor moved both ways by far + step residues, or by the room if that is less, where the
      // room exceeds far + 1. The factor 0x10001 moves both halves of the packed anchor.
      auto along = [&](__mmask16 m, int far) {
        auto by = [&](VI room) { return _mm512_mullo_epi32(lesser(room, vi(far + step)), vi(0x10001)); };
        job(_mm512_mask_cmpgt_epi32_mask(m, up, vi(far + 1)), add(a, by(up)));
        job(_mm512_mask_cmpgt_epi32_mask(m, down, vi(far + 1)), sub(a, by(down)));
      };
      const __mmask16 other = _mm512_mask_cmpneq_epi32_mask(go, a, b);
      for (auto& z : J) z.upto(jobs + 5 * 16);
      // Round 2: the other anchor where it differs, else one step along the diagonal. Round 3: one step for the jobs
      // that took their other anchor in round 2, and two steps for all.
      if (r == 2) job(other, b), along(go & ~other, 0);
      else along(other, 0), along(go, step);
    }
    // A core with more pairs than the job holds replaces it. The scalar test is repeated because several results in one
    // vector may belong to the same job.
    std::vector<bool> now(watch ? open : 0);  // jobs whose core was found in this round
    auto keep = [&](const anch::Found& f) {
      for (int k = 0; watch && k < f.m; k++)
        if (const int t = J[3][f.job[k]]; sum(f.n[k]) > sum(n[t])) u[t] = f.u[k], v[t] = f.v[k], n[t] = f.n[k], now[t] = 1;
        else tied |= now[t] && sum(f.n[k]) == sum(n[t]) && (u[t] != f.u[k] || v[t] != f.v[k] || n[t] != f.n[k]);
      for (int k = 0; k < f.m; k += 16) {
        const __mmask16 in = first(std::min(f.m - k, 16));
        const VI e = _mm512_mask_i32gather_epi32(vi(0), in, vi(f.job + k), J[3].p, 4);
        alignas(64) uint32_t at[16];
        put(at, e);
        for (uint32_t y = _mm512_mask_cmpgt_epi32_mask(in, sum(vi(f.n + k)), sum(pick(n.p, e))); y; y &= y - 1)
          if (const int q = __builtin_ctz(y), t = at[q]; sum(f.n[k + q]) > sum(n[t]))
            u[t] = f.u[k + q], v[t] = f.v[k + q], n[t] = f.n[k + q];
      }
    };
    round({J[0].p, J[1].p, J[2].p, jobs}, false, [&](const anch::Found& f, const anch::Found& g) {
      keep(f);
      keep(g);
    });
  }
  // The held jobs that have a core are written, in batches of anch::RUN, through the buffers of R.
  for (size_t k = 0; k < open;) {
    anch::Found f{R.f[0][0], R.f[0][1], R.f[0][2], R.f[0][3], 0};
    for (const size_t to = std::min<size_t>(open, k + anch::RUN); k < to; k += 16) {
      const VI c = vi(&n[k]);
      const __mmask16 m = _mm512_mask_test_epi32_mask(first(std::min<size_t>(to - k, 16)), c, c);
      squeeze(f.job + f.m, m, add(vi(k), LANE));
      squeeze(f.u + f.m, m, vi(&u[k]));
      squeeze(f.v + f.m, m, vi(&v[k]));
      squeeze(f.n + f.m, m, c);
      f.m += __builtin_popcount(m);
    }
    write(f);
  }
  S.close();
  return tied;
}

// Stage "thin". Rows whose line keeps few pairs that fit get a core that holds more, or one of their diagonals as the
// full test leaves it; such rows are marked STUB. Their scores stay, and lines that score sure_score() or more are not
// touched.
void mend() {
  // thin.from: score from which lines are counted and their diagonals tried; thin.wide: residues taken beyond the
  // line's former spans; thin.reach: neighbouring diagonals tried to either side.
  const float sure = sure_score(), from = P("thin.from", -4);
  const int enough = anch::Par().enough, wide = P("thin.wide", 24), reach = P("thin.reach", 1);
  Work W;
  size_t m = 0;
  using anch::BRIEF;
  // pairs of these blocks that fit
  auto fits = [](const Ln& l, const Blk* b, int nb) { return anch::fits(C[l.a].r, C[l.b].r, b, nb); };
  // Prefetches the blocks of a row and up to 64 residues of its span in each chain (eight residues a cache line).
  auto ahead = [](const Ln& z) {
    line_ahead(z.o);
    for (int h : {0, 1})
      for (int q = (&z.a0)[2 * h], e = std::min<int>((&z.a0)[2 * h + 1], q + 64); q < e + 8; q += 8)
        line_ahead(C[(&z.a)[h]].r + q);
  };
  auto likely = [&](const Ln& l) { return l.no && l.s >= from && l.s < sure && l.len <= BRIEF; };
  stage("thin");
  // 16 entries of padding for the reads ahead
  if (unsure) UNSURE.upto(unsure + 16), std::fill_n(&UNSURE[unsure], 16, 0);
  // Candidate rows whose fit_of() carries the flag GUESS are counted; those with fewer than `enough` fitting pairs
  // enter THIN.
  for (int64_t k = 0; k < unsure; k++) {
    const Ln &l = LN[UNSURE[k]], &y = LN[UNSURE[k + 8]];
    line_ahead(LN + UNSURE[k + 12]);
    line_ahead(C + y.a);
    line_ahead(C + y.b);
    ahead(LN[UNSURE[k + 4]]);
    if (likely(l) && fit_of(l) & GUESS)
      if (const int f = fits(l, l.o, l.no); f < enough) thin(l, f, ends_of(l)), THIN.back().has = f;
  }
  UNSURE.drop();
  const size_t n = THIN.size();
  if (!n) return;
  // own::rows() runs now, on the blocks that may be replaced.
  own::rows(n, false, [](int64_t k) { return THIN[k].row; });
  W.size(n);
  for (uint32_t k = 0; k < n; k++) {
    const Thin& t = THIN[k];
    line_ahead(LN + THIN[std::min<size_t>(k + 16, n - 1)].row);
    W.x[k] = LN[t.row].a;
    W.y[k] = LN[t.row].b;
    W.one[k] = t.one;
    W.two[k] = t.two;
    memcpy(&W.s[k], &k, 4);  // in place of a score: the index in THIN, as raw bits
  }
  // Replaces the line of a row, the written and the working one, by these blocks and marks the row as a stub.
  auto lay = [](Ln& l, const Blk* b, int nb) {
    renew(l, b, nb);
    l.w = l.o;
    l.nw = l.no;
    spans(l);
    OWN[&l - LN] |= STUB;
  };
  auto core = [&](Ln& l, uint32_t u, uint32_t v, uint32_t n) {
    const Blk b[11] = {{uint16_t(u), uint16_t(u >> 16), uint16_t(n & 255)},  // 11 entries: a whole vector of blocks
                       {uint16_t(v), uint16_t(v >> 16), uint16_t(n >> 8)}};
    lay(l, b, 2);
  };
  // A core replaces the line if it holds more pairs than Thin::fit and the row still has a line, of the same length,
  // that scores under `sure`.
  cores(W, "thin", [&](const anch::Found& f) {
    auto of = [&](int k) -> Thin& {
      uint32_t i;
      memcpy(&i, &W.s[f.job[k]], 4);
      return THIN[i];
    };
    for (int k = 0; k < f.m; k++) line_ahead(LN + of(k).row);
    for (int k = 0; k < f.m; k++) line_ahead(LN[of(k).row].o);
    for (int k = 0; k < f.m; k++)
      if (Thin& t = of(k); sum(f.n[k]) > t.fit && LN[t.row].len == t.len && LN[t.row].no && LN[t.row].s < sure)
        core(LN[t.row], f.u[k], f.v[k], f.n[k]), t.has = sum(f.n[k]);
  });
  // Candidate rows that still hold few fitting pairs: the diagonals of their anchors, and a few beside them, are taken
  // whole through the full test (sift.h).
  trim3::Work& tw = *PW.t;
  // these rows move to the front of THIN; m counts them
  for (const Thin& t : THIN) THIN[m] = t, m += t.has < enough && likely(LN[t.row]);
  for (uint32_t k = 0; k < m; k++) {
    ahead(LN[THIN[std::min<size_t>(k + 4, m - 1)].row]);
    const Thin& t = THIN[k];
    Ln& l = LN[t.row];
    const Ch &A = C[l.a], &B = C[l.b];
    int has = t.has < 0 ? fits(l, l.o, l.no) : t.has;  // negative: not counted yet
    auto off = [](uint32_t x) { return int(x >> 16) - int(x & 0xffff); };  // diagonal (b - a) of a packed anchor
    // Offsets 0, +1, -1, +2, ... up to `reach`; where the two anchors lie on different diagonals (two = 1) they take
    // turns.
    for (int i = 0, two = off(t.one) != off(t.two); i <= (2 * reach << two) + two && has < enough; i++) {
      const int j = i >> two, d = off(i & two ? t.two : t.one) + (j & 1 ? j + 1 : -j) / 2,
                // [a0, a1): the stretch of A on diagonal d: the former spans in both chains widened by `wide`, within
                // both chains, at most BRIEF pairs.
                a0 = std::max({t.was[0] - wide, t.was[2] - wide - d, -d, 0}),
                a1 = std::min({t.was[1] + wide, t.was[3] + wide - d, A.L, B.L - d, a0 + BRIEF});
      if (a1 - a0 < enough) continue;
      Blk b[BRIEF / 4 + 16] = {{uint16_t(a0), uint16_t(a0 + d), uint16_t(a1 - a0)}}, *o = room(sift::room(A.L));
      const sift::Got g = sift::run(tw, SP, A.p, B.p, b, 1, o);
      // The tested diagonal is laid only if more of its pairs fit than the row has; g.all: the test removed nothing.
      if (g.fit <= has) continue;
      if (!g.all) std::copy_n(o, g.nb, b);
      if (const int f = fits(l, b, g.nb); f > has) lay(l, b, g.nb), has = f;
    }
  }
}

// Cuts the given rows down to a short line (stub): two windows of at most WIDE pairs, taken from the row's own blocks,
// whose middles lie near one another in both chains, as far as the test of anch.h on their tile (the couples between
// the two windows) passes. A row that gets a core is marked STUB and passed to took(); the others stay as they are.
template <class Fn> void cut(const std::vector<int32_t>& rows, Fn took) {
  using anch::RUN;

  enum { WIDE = 8, SEATS = 64 };  // pairs a window; windows listed a row

  const anch::Par par;
  anch::Run& R = *new anch::Run;  // buffers of the tile test for RUN rows
  // cut.step: residues from one window start to the next; cut.tries: couples of windows tested per row at most.
  const int step = P("cut.step", 5), tries = P("cut.tries", 5);
  // Terms of the ranking key, in stored coordinate units (unit = units per A): cut.unlike weighs the difference of the
  // two chains' distances, cut.pair (A) each pair missing from full windows; cut.far (A): farthest middles.
  const float unit = sqrtf(cpl::UNIT2), unlike = P("cut.unlike", 4), pair = P("cut.pair", 3) * unit,
              far = P("cut.far", 20) * unit;

  // State of one row: 16 windows (at = start in A | start in B << 16; n = pairs, 0 = unused lane); key[j] = best
  // untested partner of window j (key << 4 | partner, ~0 = none); u, v, got = best core so far (got: pairs, a byte
  // each).
  struct alignas(64) Row {
    uint32_t at[16], n[16], key[16], u, v, got;
  };

  static Row S[RUN];
  stage("cut");
  stage_items(rows.size());
  for (size_t from = 0; from < rows.size(); from += RUN) {
    const int32_t* row = &rows[from];
    int m = std::min<size_t>(RUN, rows.size() - from);
    const int all = m, more = std::min<size_t>(RUN, rows.size() - from - m);
    // Step 1: list windows along every block of at least cpl::MINB pairs, thin them evenly to 16, prefetch coordinates.
    for (int k = 0; k < m; k++) {
      const Ln& l = LN[row[k]];
      const int by = std::max(step, l.len / 16);  // window spacing; grows with the length of the line
      uint32_t at[SEATS], n[SEATS];
      int c = at[0] = 0;
      if (k < more) line_ahead(LN + row[m + k]);
      for (const Blk *b = l.o, *e = b + l.no; b < e; b++)
        for (int over = std::max(b->n - WIDE, 0), t = 0; t < over + by && c < SEATS && b->n >= cpl::MINB; t += by)
          // 0x10001 moves the start in both chains at once; the last window of a block ends at the block's end.
          at[c] = (b->a | b->b << 16) + std::min(t, over) * 0x10001, n[c++] = std::min<int>(b->n, WIDE);
      for (int j = 0; j < 16; j++) {
        const int s = c > 16 ? j * c / 16 : j < c ? j : 0;
        S[k].at[j] = at[s];
        S[k].n[j] = j < c ? n[s] : 0;
      }
      for (int i = l.a0; i < l.a1 + 16; i += 16) line_ahead(C[l.a].p.xy + i), line_ahead(C[l.a].p.zw + i);
      for (int i = l.b0; i < l.b1 + 16; i += 16) line_ahead(C[l.b].p.xy + i), line_ahead(C[l.b].p.zw + i);
    }
    // Step 2: for each window j find the best earlier window i, from the distances between the window middles in both
    // chains.
    for (int k = 0; k < m; k++) {
      const Ln& l = LN[row[k]];
      Row& r = S[k];
      const VI n = vi(r.n), mid = add(vi(r.at), _mm512_mullo_epi32(_mm512_srli_epi32(n, 1), vi(0x10001)));
      const __mmask16 on = _mm512_test_epi32_mask(n, n);
      const VI p[5] = {pick(C[l.a].p.xy, vlow(mid)), pick(C[l.a].p.zw, vlow(mid)), pick(C[l.b].p.xy, vhigh(mid)),
                       pick(C[l.b].p.zw, vhigh(mid)), mid};
      alignas(64) int32_t q[5][16];
      VI best = vi(-1);
      for (int h = 0; h < 5; h++) put(q[h], p[h]);
      if (k < more) line_ahead(LN[row[m + k]].o), line_ahead(C + LN[row[m + k]].a), line_ahead(C + LN[row[m + k]].b);
      for (int i = 0, e = __builtin_popcount(on) - 1; i < e; i++) {
        // Distance from middle i to all 16 middles in one chain (h = 0: A, h = 2: B), from 16-bit coordinates; of the
        // zw words only the low halves are counted.
        auto away = [&](int h) {
          const VI x = _mm512_subs_epi16(p[h], vi(q[h][i])),
                   z = _mm512_maskz_subs_epi16(0x55555555, p[h + 1], vi(q[h + 1][i]));
          const VF s = _mm512_cvtepu32_ps(add(_mm512_madd_epi16(x, x), _mm512_madd_epi16(z, z))) + vf(1);
          return _mm512_sqrt_ps(s);
        };
        const VF a = away(0), b = away(2);
        const VI d = _mm512_sub_epi16(mid, vi(q[4][i]));
        // Allowed: window j lies at least cpl::SEP residues behind i in both chains, and both distances are under far.
        const __mmask16 may = _mm512_mask_cmp_ps_mask(
            _mm512_mask_cmpge_epi32_mask(on, _mm512_srai_epi32(_mm512_min_epi16(d, anch::swap(d)), 16), vi(cpl::SEP)),
            greater(a, b), vf(far), _CMP_LT_OQ);
        // Smaller is better: sum of the two distances, their difference, and the pairs missing from two full windows.
        const VF key = a + b + vf(unlike) * _mm512_abs_ps(a - b) + vf(pair) * vf(sub(vi(2 * WIDE - r.n[i]), n));
        // The partner index sits in the low four bits, so an unsigned minimum keeps both key and partner.
        best = _mm512_mask_min_epu32(best, may, best,
                                     _mm512_or_si512(_mm512_slli_epi32(_mm512_cvttps_epi32(key), 4), vi(i)));
      }
      put(r.key, best);
      r.got = 0;
      R.k[k] = k;
    }
    // Step 3: up to `tries` rounds; each takes the best untested couple of windows of every open row, tests its tile,
    // and keeps the largest core found. R.k[0..m) holds the rows that are still open.
    for (int t = 0; t < tries && m; t++) {
      int c = 0;
      uint64_t in[RUN];
      for (int q = 0; q < m; q++) {
        const int k = R.k[q];
        Row& r = S[k];
        const uint32_t least = _mm512_reduce_min_epu32(vi(r.key));
        if (least == ~0u) continue;
        const int i = least & 15, j = __builtin_ctz(mask_bits(_mm512_cmpeq_epi32_mask(vi(r.key), vi(least))));
        const uint32_t u = R.u[c] = r.at[i], v = R.v[c] = r.at[j];
        r.key[j] = -1;  // this couple is not tried again
        const fit16::Res *x = C[LN[row[k]].a].r, *y = C[LN[row[k]].b].r,
                         *p[4] = {x + (u & 0xffff), y + (u >> 16), x + (v & 0xffff), y + (v >> 16)};
        for (int z = 0; z < 4; z++) R.p[c][z] = p[z], line_ahead(p[z]), line_ahead(p[z] + 7);
        // lesser start offset of the two chains less 2, at most 15
        R.g[c] = std::min({(v - u & 0xffff) - 2, (v - u >> 16) - 2, 15u});
        // Mask of valid tile cells, one byte per pair of window i with one bit per pair of window j.
        in[c] = _bzhi_u64(_bzhi_u64(255, r.n[j]) * 0x0101010101010101, 8 * r.n[i]);
        R.k[c++] = k;
      }
#if SS_NARROW
      anch::tiles(R, c, par, in);
#else
      for (int q = 0; q < c; q++)
        R.m[q] = _mm512_maskz_mov_epi8(anch::mask(in + q), anch::cells(R.p[q], anch::mask(anch::TB.sep + R.g[q])));
      for (int q = 0; q < c; q++) anch::test(R.m[q], par, R, q);
#endif
      // Read the passing part of each tile: new starts of both windows, their pair counts packed as bytes, the total.
      for (int q = 0; q < c; q += 16) {
        const auto w = anch::window(R, q);
        put(R.bu + q, add(vi(R.u + q), w.du));
        put(R.bv + q, add(vi(R.v + q), w.dv));
        put(R.one + q, _mm512_or_si512(w.rows, _mm512_slli_epi32(sub(w.sum, w.rows), 8)));
        put(R.g + q, w.sum);
      }
      m = 0;
      for (int q = 0; q < c; q++) {
        Row& r = S[R.k[q]];
        // A core needs at least WIDE pairs and must beat the one held; a row closes once it holds par.enough pairs.
        if (R.g[q] >= WIDE && (int)R.g[q] > sum(r.got)) r.u = R.bu[q], r.v = R.bv[q], r.got = R.one[q];
        R.k[m] = R.k[q];
        m += sum(r.got) < par.enough;
      }
    }
    // Step 4: the two blocks of the core replace both the written and the working line of the row.
    for (int k = 0; k < all; k++)
      if (const Row& r = S[k]; r.got) {
        Ln& l = LN[row[k]];
        const Blk b[11] = {{uint16_t(r.u), uint16_t(r.u >> 16), uint16_t(r.got & 255)},
                           {uint16_t(r.v), uint16_t(r.v >> 16), uint16_t(r.got >> 8)}};
        renew(l, b, 2);
        l.w = l.o;
        l.nw = l.no;
        spans(l);
        OWN[row[k]] |= STUB;
        took(row[k]);
      }
  }
  delete &R;
  stage("write");
}

// Writes short lines for the waiting pairs (SHORT), the likeliest first, as many as the limit on output bytes
// allows. Where bytes bind, a first batch is written and the bytes it took per tried pair tell how many more fit.
void write(const Last& last) {
  if (!SHORT.n && !SHORT.lost) return;
  // No short line could pass SS_FROM_SCORE: tail.top bounds its printed score.
  if (sieve_now() && SET.from > P("tail.top", 0)) return UNTRIED.none();
  double wide = short_bytes(), lines = last.lines;  // estimated output bytes a tried pair; lines written so far
  const char* by;  // name of the limit that binds
  bool sure;  // false: the limit rests on the estimate `wide`
  Shorts* S = &SHORT;
  // Number of pairs of *S that may be tried under all limits; sets by and sure.
  auto fit = [&] {
    double room = S->n;
    auto most = [&](double m, const char* w, bool s) {
      if (m < room) room = std::max(m, 0.), by = w, sure = s;
    };
    by = "tail";
    sure = true;
    if (room * LONG_LINE > out_left()) most(out_left() / wide, "bytes", false);
    return room;
  };
  // Finds the cores of W and writes them as text; a trial writes nothing.
  auto find = [&](Work& W, bool trial) {
    return cores(W, "tail", [&](const anch::Found& f) {
      if (!trial) text(W, last, f, f.m), lines += f.m;
    }, trial);
  };
  // One batch: places the pairs of *S and writes their lines. more: another batch follows, so STEPS is kept.
  auto lot = [&](float low, bool more) {
    stage("place");
    Work W;
    places(W, *S, low);
    if (!more) STEPS.drop();
    if (NL) NL = 0, g_ln.done(LN);  // the rows are already written; their memory is reused
    find(W, false);
  };
  double room = fit();
  float low = 0;
  // First batch, only where the byte limit is an estimate and more than 65536 pairs fit.
  if (!sure && room > 1 << 16) {
    const double had = out_left();
    const float least = SHORT.low;
    static Shorts next;
    S->best(room, &next);  // the best `room` pairs stay in *S, the others go to next
    const double n = S->n;
    low = S->low;
    // New estimate: bytes taken per tried pair plus 2 percent, never under half the old estimate.
    if (n) lot(least, true), out_whole(), wide = std::max(wide / 2, 1.02 * (had - out_left()) / n);
    S = &next;
    if ((room = fit()) < std::min<double>(n / 16, S->n)) room = 0;  // no second batch under a sixteenth of the first
  }
  if (room < S->n) S->best(room);
  if (S->lost)
    limit_note(by, "% pairs were not tried for a short line: the likelier ones filled the room", S->lost),
        work_left(S->lost / (lines - last.lines + S->lost + S->n), "tail");
  if (IN->full) return;
  low = std::max(low, S->low);
  // Pairs that SS_FROM_SCORE would remove are left out if neither their bytes nor the order of the lines count, and if a
  // trial shows that the cores of the others don't depend on them.
  if (IN->brief && sieve_now()) {
    const float s0 = P("tail.s0", -9.5), sm = P("tail.sm", 4), under = SET.from - .02;
    auto passes = [&](const Short& s) { return s.e < 0 || s0 + sm * s.e >= under; };
    static Shorts few;
    if (!(few.n = std::count_if(S->p, S->p + S->n, passes))) return;
    if (few.n <= S->n / 8) {
      few.start(few.n + 64), few.upto(few.n);
      std::copy_if(S->p, S->p + S->n, few.p, passes);
      Work W;
      places(W, few, low);
      if (Work copy = W; !find(copy, true)) return (void)find(W, false);
    }
  }
  if (S->n) lot(low, false);
}
}
}

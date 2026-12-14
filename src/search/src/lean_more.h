// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_more.h: part of lean.cpp, the stage that adds further shared parts to likely lines.
// A "room" is a region that a line leaves unaligned in both chains: before its first block, between two blocks or
// behind its last. For each room the path through a third chain that promises most pairs there (transitive alignment,
// Holm et al., Bioinformatics 24:2780, 2008, section 2.3) is composed into a line of its own.
// That line is fitted, polished, clipped to the room and tested (sift.h) like any row; if enough of its pairs fit, its
// blocks are inserted into the row. The scores were made earlier and are not changed.
// Stretches of a chain are packed as from | to << 16, half open. A "step" is an existing line seen from one of its
// chains; a path is two steps that meet in a middle chain.

#pragma once
#include "lean_fill.h"

namespace {
// Setting mo.from: the printed score from which a line may serve as a step of a path through a third chain.
float more_from() { return P("mo.from", -.5); }

// Looks for rooms in the rows live[0..many) (the rows that score more_from() or more), finds for each room the most
// promising path of two steps through a third chain, and inserts the tested blocks of that path into the row. live is
// released on the way. Temporary rows are built behind the NL rows of LN.
void more_parts(Lazy<int32_t>& live, int64_t many) {
  // A line may grow if its score is at least mo.grow, or if it already holds the share mo.cover of the shorter chain.
  const float grow = P("mo.grow", 1), cover = P("mo.cover", .4);
  // wide: least free residues of a room in either chain; need: pairs that a path must lay into it; gaps: unpaired
  // residues beyond wide from which the blocks of a line are inspected; firm: least byte of the fit for a path to be
  // polished; fit: pairs that must fit; guess: least estimate from the stretches; share: of the pairs in the room.
  const int wide = P("mo.room", 40), need = P("mo.need", 28), gaps = P("mo.gaps", 16), firm = P("mo.qt", 105),
            fit = P("mo.fit", 20);
  const float guess = need * P("mo.guess", .75), share = P("mo.share", .6);
  // most: steps kept for a chain; look: steps looked through for a room; some: steps reaching into a room that suffice.
  const uint32_t most = P("mo.most", 256), look = P("mo.look", 128), some = P("mo.some", 16);

  // YB: bits of a chain number in Step::to; MOST: largest pair count in the other bits; WAIT: paths gathered before a
  // batch is handled; AHEAD: prefetch distance in rows.
  enum { YB = 20, MOST = (1 << 32 - YB) - 1, WAIT = 512, AHEAD = 12 };

  if (!many) return;
  if (NC >> YB) return limit_note("chains", "no further parts through third chains: more chains than its numbers hold");

  // A line as seen from one of its chains, stored in the list of that chain.
  struct Step {
    // to: other chain | pairs << YB; sp, ot: stretch of the line on this chain and on the other; id: row << 1 | 1 if
    // this chain is the row's b.
    uint32_t to, sp, ot, id;
  };

  // A region that is free in both chains of a row, stored under the chain that has more steps.
  struct Room {
    // x: stretch on that chain; y: stretch on the other; row: row << 1 | 1 if the first chain is the row's b; to: the
    // other chain.
    uint32_t x, y, row, to;
  };

  // Column buffers. R (steps): a, b, stretch on a, stretch on b, pairs << YB, row << 1. got (rooms): stretch on a,
  // stretch on b, row << 1, a, b. holes: rows whose blocks are inspected for rooms between them.
  Lazy<uint32_t> R[6], got[5], holes(many + 16, true);
  std::vector<uint32_t> at(NC + 2), rat(NC + 2);  // by chain: offsets of its steps, of its rooms
  size_t n = 0, nr = 0, nh = 0;  // counts of step rows, rooms, entries of holes
  for (auto& x : R) x.start(many + 16, true);
  for (auto& x : got) x.start(2 * many + 32, true);
  // Pad live with its last entry, so that the vector loads and prefetches below read valid row numbers.
  live.wider(many + 4 * AHEAD, many);
  std::fill_n(&live[many], 4 * AHEAD, live[many - 1]);
  // Sixteen rows at a time: their heads are transposed into columns. Rows of at least need pairs become steps; rows
  // that may grow give the rooms before the first and behind the last block, and go to holes where both chains have at
  // least wide + gaps unpaired residues within the span of the line.
  for (int64_t k = 0; k < many; k += 16) {
    VI r[16], h[16];
    for (int j = 0; j < 16; j++) r[j] = vi(LN + live[k + j]), line_ahead(LN + live[k + j + 32]);
    turn(r, [&](int g, VI v) { h[g] = v; });
    const __mmask16 in = first(std::min<int64_t>(many - k, 16));
    const VI a = h[HEAD_AT(a)], b = h[HEAD_AT(b)], sa = h[HEAD_AT(a0)], sb = h[HEAD_AT(b0)],
             len = vhigh(h[HEAD_AT(len)]), row = vi(&live[k]), id = add(row, row);
    const VF fa = pick(D.L, a), fb = pick(D.L, b);
    const VI la = _mm512_cvttps_epi32(fa), lb = _mm512_cvttps_epi32(fb);
    const __mmask16 may = (from_on(in, as_f(h[HEAD_AT(s)]), grow) |
                           _mm512_mask_cmp_ps_mask(in, vf(len), vf(cover) * lesser(fa, fb), _CMP_GE_OQ)) &
                          across(a, b);
    // far: lanes of rows that may grow in which both x and y are at least by.
    auto far = [&](VI x, VI y, int by) { return _mm512_mask_cmpge_epi32_mask(may, lesser(x, y), vi(by)); };
    // keep: appends the lanes of mask on, one column for each vector of v, and advances the count c.
    auto keep = [&](auto* to, size_t& c, __mmask16 on, std::initializer_list<VI> v) {
      for (VI x : v) to->upto(c + 16), squeeze(to++->p + c, on, x);
      c += __builtin_popcount(mask_bits(on));
    };
    keep(R, n, _mm512_mask_cmpge_epi32_mask(in, len, vi(need)),
         {a, b, sa, sb, _mm512_slli_epi32(lesser(len, vi(MOST)), YB), id});
    keep(got, nr, far(vlow(sa), vlow(sb), wide), {_mm512_slli_epi32(sa, 16), _mm512_slli_epi32(sb, 16), id, a, b});
    keep(got, nr, far(sub(la, vhigh(sa)), sub(lb, vhigh(sb)), wide),
         {add(vhigh(sa), _mm512_slli_epi32(la, 16)), add(vhigh(sb), _mm512_slli_epi32(lb, 16)), id, a, b});
    keep(&holes, nh, far(sub(span(sa), len), sub(span(sb), len), wide + gaps), {row});
  }
  live.drop();
  // The rooms between successive blocks: at least wide free residues in both chains.
  for (size_t i = 0; i < nh; i++) {
    const Ln& l = LN[holes[i]];
    const Blk* o = l.o;
    for (auto& x : got) x.wider((nr + l.no) * (nr + l.no > x.most ? 2 : 1), nr);
    {
      // Prefetch the rows and the blocks that are read a few iterations later.
      line_ahead(LN + holes[std::min(i + 2 * AHEAD, nh - 1)]);
      const Ln& y = LN[holes[std::min(i + AHEAD, nh - 1)]];
      line_ahead(y.o);
      line_ahead(y.o + 10);
      line_ahead(y.o + 20);
    }
    for (int k = 1; k < l.no; k++)
      if (const uint32_t a = o[k - 1].a + o[k - 1].n, b = o[k - 1].b + o[k - 1].n;
          __builtin_expect((int)std::min(o[k].a - a, o[k].b - b) >= wide, 0))
        got[0][nr] = a | o[k].a << 16, got[1][nr] = b | o[k].b << 16, got[2][nr] = holes[i] << 1, got[3][nr] = l.a,
        got[4][nr++] = l.b;
  }
  // by[chain], over the rooms of the chain: least (from + need) | greatest (to - need + 1) << 16. A step can only reach
  // need residues into a room if it begins before the second or ends at or behind the first. A room at the start of the
  // chain sets only the second bound, one at its end only the first.
  std::vector<uint32_t> by(NC + 1, 0xffff);
  size_t left = 0, cut = 0;
  Lazy<uint16_t> use(n / 8 + 2);  // per 16 step rows and side: mask of the steps that are kept
  for (size_t i = 0; i < nr; i++)
    for (int h : {0, 1}) {
      uint32_t& z = by[got[3 + h][i]];
      const uint32_t x = got[h][i], head = !(x & 0xffff), tail = x >> 16 == (uint32_t)D.L[got[3 + h][i]];
      z = std::min(z & 0xffff, head & !tail ? 0xffff : (x & 0xffff) + need) |
          std::max(z >> 16, tail & !head ? 0 : (x >> 16) - need + 1) << 16;
    }
  use.upto(n / 8 + 2);
  // Mark the steps that pass this bound, for both chains of each line, and count them by chain in at[chain + 2].
  for (size_t i = 0; i < n; i += 16)
    for (int h : {0, 1}) {
      const __mmask16 in = first(std::min<size_t>(n - i, 16));
      const VI c = _mm512_maskz_loadu_epi32(in, &R[h][i]), z = pick(by.data(), c), x = vi(&R[2 + h][i]);
      alignas(64) uint32_t t[16];
      const __mmask16 on =
          _mm512_mask_cmplt_epi32_mask(in, vlow(x), vhigh(z)) | _mm512_mask_cmpge_epi32_mask(in, vhigh(x), vlow(z));
      squeeze(t, on, c);
      for (int k = 0, e = __builtin_popcount(use[i / 8 + h] = mask_bits(on)); k < e; k++) at[t[k] + 2]++;
    }
  // Turn each room so that its first chain is the one with more steps, and count the rooms by that chain.
  for (size_t i = 0; i < nr; i++) {
    if (at[got[4][i] + 2] > at[got[3][i] + 2])
      std::swap(got[0][i], got[1][i]), std::swap(got[3][i], got[4][i]), got[2][i] |= 1;
    rat[got[3][i] + 2]++;
  }
  // Prefix sums: at[c] .. at[c + 1] are the steps of chain c, at most `most` of them; by[c] becomes the write position.
  for (int c = 0; c < NC; c++) {
    const uint32_t all = at[c + 2], k = std::min(all, most);
    left += all - k;
    at[c + 1] = at[c] + k;
    rat[c + 2] += rat[c + 1];
    by[c] = at[c];
  }
  const uint32_t none = at[NC];  // spare slot behind all lists, for steps over the limit
  std::vector<Room, Raw<Room>> rm(nr + AHEAD);
  std::vector<Step, Raw<Step>> S(none + 16);
  // Sort the rooms by their first chain; afterwards rat[c] .. rat[c + 1] are the rooms of chain c.
  for (size_t i = 0; i < nr; i++) rm[rat[got[3][i] + 1]++] = {got[0][i], got[1][i], got[2][i], got[4][i]};
  std::fill_n(&rm[nr], +AHEAD, Room{});
  // Fill the lists of steps from the marked lanes; a step beyond the limit of its chain lands in the spare slot.
  for (size_t j = 0; j < n; j += 16)
    for (int h : {0, 1})
      for (uint32_t on = use[j / 8 + h]; on; on &= on - 1) {
        const size_t i = j + __builtin_ctz(on);
        const uint32_t c = R[h][i], k = by[c];
        const bool in = k < at[c + 1];
        S[in ? k : none] = {R[!h][i] | R[4][i], R[2 + h][i], R[3 - h][i], R[5][i] | h};
        by[c] = k + in;
      }
  if (left) limit_note("paths", "% steps to further parts were left out: their chain had its most (mo.most)", left);

  // The best path of a room: g = index of the room, p, q = indices in S of the steps from its first and its second
  // chain to the middle chain, in = estimated pairs that the path lays into the room.
  struct Way {
    uint32_t g, p, q;
    float in;
  };

  std::vector<Way> way;
  // From here on by[chain] is the index of the step from the current first chain to that chain.
  std::fill(by.begin(), by.end(), -1);
  // Three batches of columns, W entries each. a (am middle chain, ak step, ag room): steps of the second chain that
  // reach into their room. b (bj, bk steps, bg room): those whose middle chain the first chain reaches too. c (cg room,
  // cp, cq steps, cn estimate): those that promise enough.
  const size_t W = look + WAIT + 32;
  std::vector<uint32_t, Raw<uint32_t>> mem(10 * W);
  uint32_t *am = mem.data(), *ak = am + W, *ag = ak + W, *bj = ag + W, *bk = bj + W, *bg = bk + W, *cg = bg + W,
           *cp = cg + W, *cq = cp + W;
  float* cn = (float*)(cq + W);
  size_t na = 0, nb = 0, all = 0;
  // Estimates from the stretches alone how many pairs each path of batch b lays into its room, moves those of at least
  // `guess` to batch c and keeps the best path of each room in way. Rooms arrive in rising order of g.
  auto rate = [&] {
    size_t nc = 0;
    put(bj + nb, vi(0));
    put(bk + nb, vi(0));
    put(bg + nb, vi(0));
    for (size_t i = 0; i < nb; i += 16) {
      VI p[4], q[4], g[4];
      four(S.data(), bj + i, p);
      four(S.data(), bk + i, q);
      four(rm.data(), bg + i, g);
      VF lo = vf(0), hi = vf(MAXL), held = vf(1);
      // Maps the part of the room under step s linearly onto the middle chain and narrows [lo, hi] to it; held gathers
      // the share of the step's stretch on the middle chain that is aligned.
      auto carry = [&](const VI* s, VI room) {
        const VI x = common(s[1], room), f = vlow(s[1]);
        const VF ot = vf(span(s[2])), r = ot / vf(span(s[1])), o = vf(vlow(s[2]));
        lo = greater(lo, _mm512_fmadd_ps(vf(sub(vlow(x), f)), r, o));
        hi = lesser(hi, _mm512_fmadd_ps(vf(sub(vhigh(x), f)), r, o));
        held = held * vf(_mm512_srli_epi32(s[0], YB)) / ot;
      };
      carry(p, g[0]);
      carry(q, g[1]);
      const VF in = (hi - lo) * held;
      const __mmask16 m =
          from_on(_mm512_mask_cmpge_epi32_mask(first(std::min<size_t>(nb - i, 16)), span(common(p[1], g[0])), vi(need)),
                  in, guess);
      squeeze(cg + nc, m, vi(bg + i));
      squeeze(cp + nc, m, vi(bj + i));
      squeeze(cq + nc, m, vi(bk + i));
      squeeze(cn + nc, m, in);
      nc += __builtin_popcount(m);
    }
    nb = 0;
    all += nc;
    // Keep the path with the highest estimate of each room.
    for (size_t i = 0; i < nc; i++) {
      const Way w{cg[i], cp[i], cq[i], cn[i]};
      if (way.empty() || way.back().g != w.g) way.push_back(w);
      else if (w.in > way.back().in) way.back() = w;
    }
  };
  // Permutation that takes the first two dwords (to, sp) of eight Steps: eight `to` in the low half, eight `sp` above.
  const VI two = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
  // For each chain x that has rooms: pair the steps of x with the steps of the other chain of every room.
  for (int x = 0; x < NC; x++) {
    if (rat[x] == rat[x + 1]) continue;
    // Entries of by left from earlier chains are not cleared: meet() rejects any index outside at[x] .. at[x + 1].
    for (uint32_t k = at[x]; k < at[x + 1]; k++) by[_bzhi_u32(S[k].to, YB)] = k;
    // Moves from batch a to batch b the steps whose middle chain is also reached by a step of x.
    auto meet = [&] {
      for (size_t i = 0; i < na; i += 16) {
        const __mmask16 in = first(std::min<size_t>(na - i, 16));
        const VI j = _mm512_mask_i32gather_epi32(vi(-1), in, vi(am + i), by.data(), 4);
        const __mmask16 m = _mm512_mask_cmplt_epu32_mask(in, sub(j, vi(at[x])), vi(at[x + 1] - at[x]));
        squeeze(bj + nb, m, j);
        squeeze(bk + nb, m, vi(ak + i));
        squeeze(bg + nb, m, vi(ag + i));
        nb += __builtin_popcount(m);
        if (nb >= WAIT) rate();
      }
      na = 0;
    };
    for (uint32_t g = rat[x]; g < rat[x + 1]; g++) {
      const Room& r = rm[g];
      const VI room = vi(r.y);
      {
        // Prefetch the offsets and the first steps of the chains of later rooms.
        const int y = rm[g + AHEAD / 2].to;
        line_ahead(&at[rm[g + AHEAD].to]);
        for (const Step *s = &S[at[y]], *e = &S[std::min(at[y + 1], at[y] + 64)]; s < e; s += 4) line_ahead(s);
      }
      // Look through at most `look` steps of the other chain, sixteen at a time, until `some` of them overlap the room
      // on that chain by at least need residues.
      const size_t full = na + some;
      uint32_t k = at[r.to];
      for (const uint32_t e = std::min(at[r.to + 1], k + look); k < e && na < full; k += 16) {
        const Step* s = &S[k];
        const VI a = _mm512_permutex2var_epi32(vi(s), two, vi(s + 4)),
                 b = _mm512_permutex2var_epi32(vi(s + 8), two, vi(s + 12));
        const __mmask16 m = _mm512_mask_cmpge_epi32_mask(
            first(std::min(e - k, 16u)), span(common(_mm512_shuffle_i32x4(a, b, 0xee), room)), vi(need));
        squeeze(am + na, m, _mm512_and_si512(_mm512_shuffle_i32x4(a, b, 0x44), vi((1 << YB) - 1)));
        squeeze(ak + na, m, add(vi(k), LANE));
        put(ag + na, vi(g));
        na += __builtin_popcount(m);
      }
      cut += k < at[r.to + 1];  // rooms whose list was not looked through to its end
      if (na >= WAIT) meet();
    }
    meet();
  }
  rate();
  int32_t v[2 * RUN + 4];  // row numbers as polish() takes them
  const Room* of[RUN];  // the room of each temporary row
  int m = 0;  // temporary rows that wait
  static Buf bo;
  static Cols col[RUN + 1];
  // Room for RUN temporary rows behind the NL rows, and the state that polish() reads.
  g_ln.upto(LN + NL + RUN);
  FN = col;
  NW0 = 0;
  RING = NL;
  // Writes to o the parts of the blocks b[0..n) that lie within stretch x of the first and y of the second chain; swap
  // exchanges the two chains in the result. Returns the number of blocks, in = their pairs. o may be b.
  auto clip = [](const Blk* b, int n, uint32_t x, uint32_t y, bool swap, Blk* o, int& in) {
    int k = in = 0;
    for (int j = 0; j < n; j++) {
      const Blk t = b[j];
      const int lo = std::max({0, int(x & 0xffff) - t.a, int(y & 0xffff) - t.b}),
                hi = std::min({(int)t.n, int(x >> 16) - t.a, int(y >> 16) - t.b});
      const uint16_t u = t.a + lo, w = t.b + lo;
      o[k] = {swap ? w : u, swap ? u : w, uint16_t(hi - lo)};
      in += std::max(0, hi - lo);
      k += hi > lo;
    }
    return k;
  };
  // Handles the m temporary rows: rigid fit, those with a byte of at least firm are polished, clipped to their room and
  // tested; where enough pairs fit, the tested blocks are inserted into the row of the room.
  auto flush = [&] {
    fit_rows(NL, NL + m, M_CFIT);
    int c = 0;
    for (int k = 0; k < m; k++)
      if (Ln& z = LN[NL + k]; (int)(z.w.q() & 255) >= firm) spans(z), of[c] = of[k], LN[NL + c++] = z;
    if (!(m = c)) return;
    // The list is padded with its last row.
    for (int k = 0; k < 2 * RUN + 4; k++) v[k] = NL + std::min(k, m - 1);
    polish(v, m, PART2);
    for (int k = 0; k < m; k++) {
      const Room& g = *of[k];
      const Ln& z = LN[NL + k];
      Ln& l = LN[g.row >> 1];
      const Ch &A = C[l.a], &B = C[l.b];
      const uint32_t a = g.row & 1 ? g.y : g.x;  // the room on the row's chain a; x ^ y ^ a is that on b
      Blk* o = bo.get<Blk>(z.no + 1);
      int in, p = 0;
      const int no = clip(z.o, z.no, a, g.x ^ g.y ^ a, false, o, in);
      if (in < fit) continue;
      // p = number of blocks of the row that lie before the room.
      while (p < l.no && l.o[p].a < (a & 0xffff)) p++;
      Blk* x = room(sift::room(A.L) + l.no);
      // The full test of the pairs on the coordinates of both chains writes what it keeps at x + p.
      const sift::Got t = sift::run(*PW.t, SP, A.p, B.p, o, no, x + p, SP.cut(A.L, B.L));
      // At least `fit` pairs and the share `share` of the pairs in the room must fit.
      if (t.fit < std::max<float>(fit, share * in)) continue;
      if (t.all) std::copy_n(o, no, x + p);
      // The blocks of the row before and behind the room go round the new ones.
      std::copy_n(&l.o[0], p, x);
      std::copy_n(&l.o[p], l.no - p, x + p + t.nb);
      renew(l, x, l.no + t.nb, x);
      l.w = l.o;
      l.nw = l.no;
      spans(l);
      fit_of(l) += t.fit;
    }
    stage_items(m);
    m = 0;
  };
  const size_t nw = way.size();
  way.resize(nw + AHEAD, Way{});
  if (cut) limit_note("paths", "for % of % rooms not all steps were looked through (mo.look, mo.some)", cut, nr);
  if (all > nw)
    limit_note("paths", "% of % paths to further parts were not tried: their room had a better one", all - nw, all);
  // Compose each chosen path from the blocks of its two lines, clip it to the room in the orientation of the row, and
  // make it a temporary row, a copy of the row with these blocks; RUN rows are handled together.
  for (size_t i = 0; i < nw; i++) {
    {
      // Prefetch the rows of later paths, and the blocks of nearer ones.
      const Way &y = way[i + AHEAD / 2], &z = way[i + AHEAD];
      line_ahead(LN + (S[z.p].id >> 1));
      line_ahead(LN + (S[z.q].id >> 1));
      line_ahead(LN + (rm[z.g].row >> 1));
      for (const Blk* b : {(const Blk*)LN[S[y.p].id >> 1].o, (const Blk*)LN[S[y.q].id >> 1].o})
        line_ahead(b), line_ahead(b + 10), line_ahead(b + 20);
    }
    const Room& g = rm[way[i].g];
    const uint32_t s = S[way[i].p].id, r = S[way[i].q].id;
    Sure p, q;
    p.o = LN[s >> 1].o;
    p.no = LN[s >> 1].no;
    q.o = LN[r >> 1].o;
    q.no = LN[r >> 1].no;
    Blk* o = room(p.no + q.no + 1);
    int in;
    const int no = clip(o, through(p, s & 1, q, r & 1, o), g.x, g.y, g.row & 1, o, in);
    if (in < need) continue;  // too few pairs in the room
    took(no);
    Ln& z = LN[NL + m] = LN[g.row >> 1];
    z.got = 0;
    z.w = z.o = o;
    z.nw = z.no = no;
    spans(z);
    of[m++] = &g;
    if (m == RUN) flush();
  }
  if (m) flush();
}
}

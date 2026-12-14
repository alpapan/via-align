// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_fit.h: part of lean.cpp; rigid superposition of rows (candidate pairs with their alignments) as they stand.
// Rows are sorted by length and fitted sixteen at a time by the kernels of fit16.h. Each row gets its pose (the
// superposition found), the byte columns F_QT3 .. F_PL that describe the fit, and a new score from the model of the
// step.
// Composed rows (made by transitive alignment through a third chain) use a thinner search, and their blocks may grow
// under the fit (grow.h).
// Residues are held as 8-byte records fit16::Res, numbered as in the file, with spare records before and behind each
// chain.

#pragma once
#include "lean.h"
#include "grow.h"

namespace {
fit16::Par FP, FC;  // settings of the fit: FP direct rows, FC composed rows
grow::Par GP;  // settings for the growth of composed rows (grow.h)

// What a fit job takes from the chain record Ch (r, Lc, L), in 16 bytes so that one load fetches it. FAT is indexed by
// chain number.
struct alignas(16) Fat {
  const fit16::Res* r;
  uint16_t Lc, L;
}* FAT;

// fit16::pack sorts the span of a residue into seven equal levels u = 1..7; level u stands for SPAN_FROM + SPAN_STEP *
// u, in A.
constexpr float SPAN_FROM = 4.5f, SPAN_STEP = 1.3f;

// Packs the CA coordinates, letters and confidence of c into 8-byte records fit16::Res and returns the record of
// residue 0. Eight spare records lie before it, and 32 records behind the block may be read. The memory is never freed.
void* fit_chain(const Chain& c) {
  // pLDDT limit handed to fit16::pack. Holm, Nucleic Acids Res 50:W210 (2022), introduction and legend of Fig. 1:
  // residues with pLDDT above 70 are confidently modelled.
  static const int low = P("fit.low", 70);
  fit16::Res* r = (fit16::Res*)tl_alloc(8 * (c.L + 8), 64, 8 * 32) + 8;
  fit16::pack(c.x[A_CA], c.y[A_CA], c.z[A_CA], c.aa, c.plddt, low, c.L, SPAN_FROM, SPAN_STEP, r);
  return r;
}

// Model say.bin: how much an agreement at a residue says, as a linear form of its encoded planes. by = unit of the
// weights w of the planes, rest = weight of the last plane, one = constant.
struct Say {
  float by, rest, one;
  int32_t w[ZG];
};

// Evaluates Say for every residue of the encoded chain c and stores the value, 0..127, in the low seven bits of byte 7
// of the residue's 8-byte record at c.ext[EXT_EXACT] (file numbering, through c.orig); the top bit stays. Sixteen
// residues at a time.
void say(const Chain& c) {
  static const Say m = [] {
    const Blob b = model_file("say.bin");
    Say s{0, 0, fit16::MUTE};  // without a model every residue gets fit16::MUTE
    model_fits(b.n == sizeof s, "say.bin");
    if (b.n == sizeof s) memcpy(&s, b.p, b.n);
    return s;
  }();
  uint8_t* const r = (uint8_t*)c.ext[EXT_EXACT] + 7;
  for (int i = 0; i < c.L; i += 16) {
    VI t = vi(0);
    alignas(16) uint8_t u[16];
    const int n = std::min(c.L - i, 16);
    // A plane holds a dword per residue; its four unsigned bytes are multiplied by the four signed bytes packed in
    // w[g].
    for (int g = 0; g < ZG; g++) dpbusd(t, vi(c.zp + g * c.zld + 4 * i), vi(m.w[g]));
    // The last plane enters as a number without its low five bits.
    const VF y = _mm512_fmadd_ps(
        vf(t), vf(m.by),
        _mm512_fmadd_ps(vf(_mm512_andnot_si512(vi(31), vi(c.zp + ZG * c.zld + 4 * i))), vf(m.rest), vf(m.one)));
    _mm_store_si128((__m128i*)u, _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(lesser(greater(y, vf(0)), vf(127)))));
    for (int k = 0; k < n; k++) {
      uint8_t& z = r[8 * (c.orig ? c.orig[i + k] : i + k)];
      z = z & 128 | u[k];
    }
  }
}

// lean_rigid.h counts the place of a residue in a dword from the lowest record. Where the records of the chains span
// 2^31 places or more (memory of several threads, files of a database), they are copied side by side into one array.
void side_by_side() {
  const auto [lo, hi] = std::minmax_element(C, C + G.nchain, [](const Ch& x, const Ch& y) { return x.r < y.r; });
  if (!((hi->r + hi->L + 64 - lo->r) >> 31)) return;
  size_t all = 64;
  for (int i = 0; i < G.nchain; i++) all += C[i].L + 15 & ~7;  // at least 8 spare records, starts on 64 bytes
  if (all >> 31) run_fail("room", "more residues than the last test can count");
  fit16::Res* o = (fit16::Res*)full_alloc(8 * all) + 8;
  for (int i = 0; i < G.nchain; i++) {
    C[i].r = (fit16::Res*)memcpy(o, C[i].r, 8 * C[i].L);
    o += C[i].L + 15 & ~7;
  }
}

// Fills FAT from the chain records C[0..NC).
void fit_chains() {
  FAT = tl_new<Fat>(NC, 16);
  for (int i = 0; i < NC; i++) FAT[i] = {C[i].r, (uint16_t)C[i].Lc, (uint16_t)C[i].L};
}

// Runs once, on one thread, before the first fit_rows(): reads the settings and builds the tables of FP, FC and GP and
// the array FAT.
void fit_init() {
  side_by_side();
  // The defaults of these three settings are those of fit16::Par.
  FP.steps = P("fit.steps", FP.steps);
  FP.look = P("fit.look", FP.look);
  FP.d0 = P("fit.d0", FP.d0);
  FP.prep();
  // Two smooth weights of a span, each given by its centre and width in A: k = 0 is a Gaussian, k = 1 is max(0, 1 -
  // t^4).
  const double bump[2][2] = {{P("fit.p0", 7.0), P("fit.w0", .74)}, {P("fit.p1", 10.2), P("fit.w1", 3.3)}};
  for (int k = 0; k < 2; k++) {
    float w[8];
    for (int u = 1; u < 8; u++) {
      const float t = (SPAN_FROM + SPAN_STEP * u - bump[k][0]) / bump[k][1];
      w[u] = k ? std::max(0.f, 1 - t * t * t * t) : ex(-t * t / 2);
    }
    // Weight of a pair of levels (u, v): the product of their weights, in fixed point with 32000 for 1.
    for (int u = 1; u < 8; u++)
      for (int v = 1; v < 8; v++) FP.pw[k][8 * u + v] = lrintf(32000 * w[u] * w[v]);
  }
  if (!FP.ready()) run_fail("setting", "fit.d0, fit.p0 .. fit.w1 lie out of what the tables of fit16_v3.h hold");
  // Composed rows get a thinner search: their own numbers of steps and starts, and their own Par::most.
  FC = FP;
  FC.steps = P("cfit.steps", 1);
  FC.most = P("cfit.most", 16);
  FC.starts = P("cfit.starts", 1);
  // Kinds are the classes of line length whose rows share batches; with the first value at 362 a kind spans half an
  // octave of length.
  FP.kinds(P("fit.grow", 362), P("fit.slack", .8));
  FC.kinds(P("cfit.grow", 362), P("cfit.slack", 0));
  GP.prep(FC, P("gr.thr", .3));  // gr.thr: threshold for a pair that a composed row gains
  fit_chains();
}

// Fits the rows LN[from, to) and scores them with the model MD[model]. With M_CFIT the rows are composed ones: they
// take the settings FC and their blocks may grow. Parts of PART rows are sorted by line length and cut into batches of
// LANES rows, which the threads share out. Each row gets its Q columns, pose, score and column F_S0, and if it has
// grown its new blocks and length.
void fit_rows(int64_t from, int64_t to, int model) {
  using namespace fit16;

  // PART: rows sorted by length together. BINS: bins of that sort, FINE of them one per two aligned pairs, then one per
  // kind for longer lines. NQ: columns written here; Q0: place of the first within its sixteen bytes.
  enum { PART = 4096, BINS = 256, FINE = BINS - Par::KINDS, NQ = F_PL + 1 - F_QT3, Q0 = F_QT3 % 16 };

  // AHEAD: rows prefetched ahead while jobs are built. ROOM: places of a part with fillers, a gap per kind and LANES
  // past the end.
  enum { AHEAD = 24, ROOM = PART + LANES * (Par::KINDS + 1) };

  // Byte offsets in Ln and column numbers on which the permutes and masked stores below rely.
  static_assert(offsetof(Ln, pose) == 46 && offsetof(Ln, s) == 36 && offsetof(Ln, len) == 42 &&
                    offsetof(Ln, nw) == 24 && F_QT3 == 34 && F_QTS == 39 && F_ID == 45 && F_PL == 46 && F_S0 == 7,
                "as the permutes take them");
  stage_items(to - from);
  const bool more = model == M_CFIT;
  const Par& par = more ? FC : FP;
  const int64_t parts = (to - from + PART - 1) / PART;
  // sorted: by part, the byte offsets of its rows in sorted order; bit 0 marks a filler. places: their number, by part;
  // first: the number of the first batch of each part.
  static Buf order;
  uint32_t* const sorted = order.get<uint32_t>(parts * ROOM);
  std::vector<int> places(parts);
  std::vector<int64_t> first(parts + 1);
  parallel(parts, 1, [&](int64_t part, int64_t, int) {
    const int64_t at = from + part * PART;
    const int n = std::min<int64_t>(PART, to - at);
    uint32_t* const row = sorted + part * ROOM;
    uint8_t bin[PART];
    int cnt[BINS] = {}, gap[BINS], gaps = 0, m = 0;
    // Counting sort by half the line length; long lines fall into the bin of their kind.
    for (int i = 0; i < n; i++) {
      const int t = LN[at + i].len + 1 >> 1;
      cnt[bin[i] = __builtin_expect(t < FINE, 1) ? t : FINE + par.of[std::min(t, MOST / 2 + 1)]]++,
          line_ahead(LN + at + i + 64);
    }
    // Counts become start places. Each kind begins on a batch boundary; the gap before it is noted, to be filled with
    // the last row of the kind before.
    for (int i = 0, was = 0; i < BINS; i++) {
      const int kind = i < FINE ? par.of[i] : std::max(i - FINE, was), c = cnt[i];
      if (kind != was && m % LANES) gap[gaps++] = m, m = m + LANES - 1 & -LANES;
      cnt[i] = m;
      m += c;
      was = kind;
    }
    for (int i = 0; i < n; i++) row[cnt[bin[i]]++] = 64 * i;
    for (int g = 0; g < gaps; g++) std::fill_n(row + gap[g], -gap[g] & LANES - 1, row[gap[g] - 1] | 1);
    places[part] = m;
  });
  for (int64_t k = 0; k < parts; k++) first[k + 1] = first[k] + (places[k] + LANES - 1) / LANES;
  // Fits the m places from `place` on of the part that begins at row `at`; last: they end the part.
  auto fit = [&](int64_t at, const uint32_t* place, int m, bool last) {
    static thread_local fit16::Work& w = *new fit16::Work();
    static thread_local grow::Work gw;
    static thread_local Buf b;
    const int most = m + 2 * LANES & -LANES;
    Job* job = b.get<Job>(most + most / 2);
    // row: byte offset of a row within the part; lc, lim: Lc and L of both chains, a in the low and b in the high 16
    // bits.
    uint32_t *row = (uint32_t*)(job + most), *lc = row + most, *lim = lc + most;
    char *const ln = (char*)(LN + at), *const fn = (char*)unfit(at);  // the rows of the part, and their 64 byte columns
    for (int j = 0; j < m; j++) row[j] = place[j] & ~1u;
    std::fill_n(row + m, +LANES, row[m - 1]);  // entries past the end repeat the last row
    // A job has 32 bytes: the residue pointers of both chains from FAT, then bytes 8..13 of the row (pointer to its
    // blocks), nw (number of blocks) and len.
    for (int j = 0; j < m + LANES; j++) {
      const Ln& l = *(Ln*)(ln + row[j]);
      line_ahead(ln + row[std::min<int>(j + AHEAD, m)]);
      const __m128i u = _mm_load_si128((const __m128i*)(FAT + l.a)), v = _mm_load_si128((const __m128i*)(FAT + l.b)),
                    t = _mm_unpackhi_epi16(u, v);
      const I x = _mm512_maskz_permutexvar_epi8(
          0x333f0000, _mm512_set4_epi32(42 | 43 << 8, 24 | 25 << 8, 0x0d0c, 0x0b0a0908), ld(&l));
      _mm256_storeu_si256((__m256i*)(job + j), _mm512_castsi512_si256(_mm512_mask_mov_epi32(
                                                   x, 15, _mm512_castsi128_si512(_mm_unpacklo_epi64(u, v)))));
      lc[j] = _mm_cvtsi128_si32(t);
      lim[j] = _mm_extract_epi32(t, 1);
    }
    for (int j = 0; j < m; j++) lim[j] &= (place[j] & 1) - 1;  // fillers of gaps get the limit 0
    // Lines of more than MOST pairs are fitted on a copy of their blocks: the middle block is cut evenly at both ends
    // to MOST pairs, and going outwards a block stays whole while the total allows it, else it is emptied. Limit 0 here
    // too.
    for (int j = 0; j < m + LANES; j++)
      if (Job& q = job[j]; q.n > MOST) {
        B3* o = (B3*)memcpy(tl_new<B3>(q.nb), q.blk, sizeof(B3) * q.nb);
        const int h = q.nb >> 1, d = std::max(0, (o[h].n - MOST + 1) >> 1);
        o[h].a += d;
        o[h].b += d;
        int n = o[h].n -= 2 * d;
        for (int k = 1; k <= h; k++)
          for (int u : {h - k, h + k})
            if (u < q.nb) n += o[u].n = n + o[u].n > MOST ? 0 : o[u].n;
        q.blk = o;
        q.n = MOST;
        lim[j] = 0;
        if (j < m || last) limit_note("room", "% lines were fitted by their middle part alone (fit16.h)");
      }
    // Composed rows: the growth of the first batch is prepared before the fit starts.
    if (more)
      grow::room(gw, job, m), grow::take(GP, gw, job, lim, std::min<int>(LANES, m)), grow::form(gw),
          grow::point(gw, job);
    // fit16::run fits the m jobs batch by batch. The first callback receives a fitted batch (its first place, its
    // number of rows), the second prefetches row j.
    run(
        par, w, job, m, true,
        [=](int first, int) {
          const int next = first + LANES;
          // on: a further batch follows. The steps of grow.h for this batch and the next are spread over the callback,
          // so that their loads do not come close behind stores that are still under way; this affects speed only.
          const bool on = more && next < m;
          if (more) grow::gains(GP, gw, w.mid, w.h[0]);
          int fours = 4, many = SAME + 1;
          asm("" : "+r"(fours), "+r"(many));  // hides the constants, so that the loops are not unrolled
          auto col = [&](int c) { return _mm512_load_ps(w.f[c]); };
          // Where a chain of the row has no letters (Chain::bare) the share of equal letters is unknown: the sums NID
          // and SAME are set to 0.2 of NP and TM3.
          if (nameless) {
            __mmask16 m = 0;
            for (int j = 0; j < LANES; j++) {
              const Ln& l = *(Ln*)(ln + row[first + j]);
              m |= (G.ch[C[l.a].u0].bare | G.ch[C[l.b].u0].bare) << j;
            }
            for (auto [c, of] : {std::pair{NID, NP}, {SAME, TM3}}) _mm512_mask_store_ps(w.f[c], m, col(of) * bc(.2f));
          }
          // in: 1 / max(NP, 1); per: 1 / (500 * the smaller Lc of the two chains).
          const V in = ss_rcp(sup::vmax(col(NP), bc(1))),
                  per = bc(1) / (bc(500) * vf(lesser(vlow(vi(lc + first)), vhigh(vi(lc + first)))));
          // Lower bound and reciprocal step of the byte scale of the logarithmic columns; the column numbers skip place
          // GA.
          static constexpr struct By {
            float lo[SAME + 1] = {}, x[SAME + 1] = {};
            constexpr By() {
              for (int c = 0; c <= SAME; c++)
                lo[c] = FLO[F_QT3 + c + (c >= GA)], x[c] = 1 / FSTEP[F_QT3 + c + (c >= GA)];
            }
          } of;
          // Sums 0..SAME become ln(1 + x / 500), in steps of their byte scale.
#pragma GCC unroll 1
          for (int c = 0; c < many; c++)
            st(w.f[c], _mm512_cvtps_epi32((vln(sup::fma_(col(c), bc(1 / 500.f), bc(1))) - bc(of.lo[c])) * bc(of.x[c])));
          // The four ratio columns: TM4 * per, SAY * in, NID * in, and 1 - LOW * in (at least 0).
          const V v[4] = {col(TM4) * per, col(SAY) * in, col(NID) * in, sup::vmax(bc(1) - col(LOW) * in, bc(0))};
          // Byte k of the sixteen that hold the Q columns, as dwords with one lane per row: a logarithmic column, a
          // ratio of v on its byte scale (v[0] stands at place GA), or zero outside F_QT3 .. F_PL.
          auto x = [&](int k) {
            k -= Q0;
            return k < 0 || k >= NQ           ? zero()
                   : k != GA && k <= SAME + 1 ? ld(w.f[k - (k > GA)])
                                              : _mm512_cvtps_epi32((v[std::max(0, k - SAME - 1)] - bc(FLO[F_QT3 + k])) *
                                                                   bc(1 / FSTEP[F_QT3 + k]));
          };
          I d[4];
          alignas(64) __m128i r[4][4], z[4][4], u[4][4], o[4][4];  // 16 bytes per row j, at [j & 3][j >> 2]
          alignas(64) uint32_t keep[LANES];
          // The values are saturated to bytes, four columns per dword; rows() then transposes them to sixteen bytes per
          // row.
          for (int g = 0; g < 16; g += 4)
            d[g >> 2] = _mm512_shuffle_epi8(
                _mm512_packus_epi16(_mm512_packs_epi32(x(g), x(g + 1)), _mm512_packs_epi32(x(g + 2), x(g + 3))),
                _mm512_set4_epi32(0x0f0b0703, 0x0e0a0602, 0x0d090501, 0x0c080400));
          rows(d, r);
          const uint32_t* i = row + first;
          const Model& M = MD[model];
          const I lo = ld(M.lo), hi = ld(M.hi), even = ld(M.w), odd = ld(M.w + 32);
          // Puts the Q columns into the feature row of lane j, stores it and evaluates the model: each byte is clamped
          // to [lo, hi], even and odd bytes are multiplied by 16-bit weights. Returns partial sums, which are added
          // below.
          auto one = [&](int j) __attribute__((always_inline)) {
            const I f = _mm512_mask_mov_epi8(ld(fn + i[j]), ((1ull << NQ) - 1) << F_QT3,
                                             _mm512_broadcast_i32x4(r[j & 3][j >> 2])),
                    y = _mm512_min_epu8(_mm512_max_epu8(f, lo), hi);
            I s = _mm512_madd_epi16(_mm512_and_si512(y, w16(255)), even);
            dpwssd(s, _mm512_srli_epi16(y, 8), odd);
            st(fn + i[j], f);
            return s;
          };
          // two, four and fold add the partial sums of sixteen rows while transposing them: lane j ends with the sum of
          // row j.
          auto sum = [](I p, I q) { return _mm512_add_epi32(p, q); };
          auto two = [&](int j) __attribute__((always_inline)) {
            const I p = one(j), q = one(j + 1);
            return sum(_mm512_unpacklo_epi32(p, q), _mm512_unpackhi_epi32(p, q));
          };
          auto four = [&](int j) __attribute__((always_inline)) {
            const I p = two(j), q = two(j + 2);
            return sum(_mm512_unpacklo_epi64(p, q), _mm512_unpackhi_epi64(p, q));
          };
          auto fold = [&](I p, I q) { return sum(_mm512_shuffle_i32x4(p, q, 0x88), _mm512_shuffle_i32x4(p, q, 0xdd)); };
          I s[4];
#pragma GCC unroll 1
          for (int g = 0; g < fours; g++) s[g] = four(4 * g);
          // Score = unit * sum + bias; without a model the rows keep their score (Ln::s at byte 36).
          const V y = M.have ? sup::fma_(bc(M.unit), vf(fold(fold(s[0], s[1]), fold(s[2], s[3]))), bc(M.bias))
                             : _mm512_i32gather_ps(vi(i), ln + 36, 1);
          I grown = zero();  // per row: new len | new nw << 16, 0 if not grown
          if (more) grow::join(GP, gw);
          if (on) grow::take(GP, gw, job + next, lim + next, std::min<int>(LANES, m - next));
          if (more) grown = grow::give(GP, gw, job + first, o);
          if (on) grow::form(gw);
          if (more) grow::shift(GP, gw, w.mid, w.h[0], o, grown);
          if (on) grow::point(gw, job + next);
          const I* q = w.h[0].q;
          auto mix = [](I a, I c) { return _mm512_mask_blend_epi16(HI, a, c); };
          // h gives bytes 48..63 of a row (the pose from its second byte pair on). e gives the other fields: new length
          // and number of blocks, score, the first two bytes of the pose, F_S0 and the columns of which the row keeps a
          // copy (bytes 14 and 22).
          const I h[4] = {mix(q[10], q[11]), mix(q[0], q[1]), mix(q[2], q[3]), mix(q[4], q[5])},
                  e[4] = {mix(grown, _mm512_mask_mov_epi8(d[0], 0x8888888888888888ull, d[1])), as_i(y),
                          mix(q[9], _mm512_slli_epi32(d[3], 8)), mix(_mm512_slli_epi32(to_bytes(F_S0, y), 8), grown)};
          rows(h, z);
          rows(e, u);
#if SS_NARROW
          alignas(64) char none[64];
          st(keep, grown);
          // The same stores as in the other branch, field by field. Of a row that has not grown, len, nw, its twin and
          // the 8 bytes from o go to the dummy buffer none. Lanes run downwards, so that a real row is written after
          // the fillers that repeat it.
          for (int j = LANES - 1; j >= 0; j--) {
            const uint16_t* t = (const uint16_t*)&u[j & 3][j >> 2];
            char *p = ln + i[j], *g = keep[j] ? p : none;
            asm("" : "+r"(g));
            memcpy(p + 48, &z[j & 3][j >> 2], 16);
            memcpy(p + 46, t + 4, 2);
            memcpy(p + 36, t + 2, 4);
            memcpy(p + 22, t + 5, 2);
            memcpy(p + 14, t + 1, 2);
            fn[i[j] + F_S0] = t[6] >> 8;
            memcpy(g + 42, t, 2);
            memcpy(g + 28, &o[j & 3][j >> 2], 8);
            memcpy(g + 26, t + 7, 2);
            memcpy(g + 24, t + 7, 2);
          }
#else
      // keep: mask of the 16-bit words of Ln that are stored; a row that has grown also gets words 12..17 and 21 (nw,
      // its twin, the 8 bytes from o, len).
      st(keep, _mm512_mask_blend_epi32(_mm512_test_epi32_mask(grown, grown), vi(0xff8c0880), vi(0xffaff880)));
      // by: for each word of Ln, the word of u, z or o to take, for the last group of four rows; 8 less for each group
      // before.
      I by = _mm512_set_epi16(63, 62, 61, 60, 59, 58, 57, 56, 28, 0, 24, 0, 27, 26, 27, 26, 25, 24, 31, 31, 29, 0, 0, 0, 25, 0, 0, 0, 30, 0, 0, 0);
#pragma GCC unroll 1
      for (int g = 4 * fours - 4; g >= 0; g -= 4, by = _mm512_sub_epi16(by, w16(8)))
        // One masked store writes the pose, the score, the copied columns and what has grown; a second writes F_S0.
        // Lanes run downwards, so that a real row is written after the fillers that repeat it.
#pragma GCC unroll 4
        for (int k = 3; k >= 0; k--) {
          const I t = _mm512_mask_permutexvar_epi16(_mm512_permutex2var_epi16(ld(u[k]), by, ld(z[k])), 0x3c000, by, ld(o[k])); const uint32_t at = i[g + k];
          _mm512_mask_storeu_epi16(ln + at, keep[g + k], t); _mm_mask_storeu_epi8(fn + at, 1 << F_S0, _mm512_castsi512_si128(t));
        }
#endif
        },
        [=](int j) {
          line_ahead(fn + row[j]);
          line_ahead(ln + row[j]);
        });
  };
  parallel(first[parts], 4, PART / LANES, [&](int64_t lo, int64_t hi, int) {
    for (int64_t k = std::upper_bound(first.begin(), first.end(), lo) - first.begin() - 1; lo < hi; lo = first[++k]) {
      const int a = (lo - first[k]) * LANES, e = std::min<int64_t>((hi - first[k]) * LANES, places[k]);
      fit(from + k * PART, sorted + k * ROOM + a, e - a, e == places[k]);
    }
  });
}
}

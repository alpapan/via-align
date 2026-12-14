// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_evid.h: part of lean.cpp, the stage that rescores each row from what its neighbours in the graph of rows say.
// evid.h builds the graph and gives each row an evidence value and each node two numbers (size, noise). These are
// written as bytes into six adjacent feature columns, and the model M_LAST + src gives the row its new score. kin.h
// then takes a mean over the partners of both ends on the new scores; it is stored as one byte per row in KIN.

#pragma once
#include "lean.h"
#include "evid.h"
#include "kin.h"
#include "lean_worth.h"

namespace {
void db_sides(const evid::Graph& g, uint8_t (*nd)[2]);  // defined in lean_db.h; gets the (size, noise) bytes per node

// Runs the neighbour graph over the rows, replaces Ln::s of each row in the graph by the score of model M_LAST + src,
// then fills KIN (one byte per row) with the scaled log of the kin.h mean on these scores. Rows of pairs that are not
// searched (G.within) keep their score.
void evidence() {
  // Settings of the evidence graph, in the field order of evid::Par; ev.top also sets the size of the table ca below.
  const evid::Par p = {(float)P("ev.low", -4.5), (float)P("ev.top", 8.5),  (float)P("ev.from", 1.5),
                       (float)P("ev.full", 3.5), (float)P("ev.join", 0.5), (float)P("ev.lone", 1.5)};
  evid::Graph g;
  g.run(p);

  enum { FINE = 64 };  // table steps per unit of evidence

  // Per graph node: log size and noise as feature bytes (scales of columns F_DL and F_ZL).
  struct Two {
    uint8_t size, noise;
  }* nd = g.take<Two>(g.N);

  // ca[k]: byte for column F_CA at evidence k / FINE, made from the table difference LG[FINE + k] - LG[FINE].
  uint8_t* ca = g.take<uint8_t>(FINE * p.top + 2);
  for (int u = 0; u < g.N; u++) nd[u] = {to_byte(F_DL, g.D[u].lsize), to_byte(F_ZL, g.D[u].noise)};
  if (G.db) db_sides(g, (uint8_t(*)[2])nd);
  for (int k = 0; k < FINE * p.top + 2; k++) ca[k] = to_byte(F_CA, LG[FINE + k] - LG[FINE]);
  // The six columns S1 CA DL DH ZL ZH must be adjacent: the loop below writes them as six bytes of one vector.
  static_assert(F_ZH == F_S1 + 5 && NF == 64, "S1 CA DL DH ZL ZH");

  enum { AHEAD = 64 };  // prefetch distance, in rows

  // The last models read only the columns in HELD and the six written here, so held(l) is enough.
  for (int64_t k = 0; k < g.m; k++) {
    Ln& l = LN[g.row[k]];
    line_ahead(&l + AHEAD);
    // A pair that is not searched keeps its score; g.q is reused as floats, the score of each link for kin::run.
    if (G.some() && G.within(l.a, l.b)) {
      ((float*)g.q)[k] = l.s;
      continue;
    }
    // Pack six bytes: score, evidence, then lesser and greater size and lesser and greater noise of the two end nodes
    // (DL DH ZL ZH, from interleaving the bytewise min and max).
    const __m128i a = _mm_loadu_si32(nd + g.uv[k].u), b = _mm_loadu_si32(nd + g.uv[k].v);
    const uint64_t x = to_byte(F_S1, l.s) | ca[(int)(FINE * g.e[k] + .5f)] << 8 |
                       (uint64_t)_mm_cvtsi128_si64(_mm_unpacklo_epi8(_mm_min_epu8(a, b), _mm_max_epu8(a, b))) << 16;
    Cols f;
    // Rotate the six bytes to the offset of F_S1 within a 64-bit word, broadcast, and merge them in under the byte
    // mask.
    put(f.q, _mm512_mask_mov_epi8(held(l), 63ull << F_S1,
                                  _mm512_set1_epi64(__rolq(x, F_S1 % 8 * 8))));
    ((float*)g.q)[k] = l.s = eval(M_LAST + l.src, f);
  }
  // Second pass on the new scores and over all links (kin.h), because the lists of evid.h are short for wide families.
  // Its result steers the last polish only. Settings in the field order of kin::Par.
  const kin::Par kp = {(float)P("ek.zero", -2.5), (float)P("ek.top", 6), (float)P("ek.mid", 1),
                       (float)P("ek.wide", 1.5), (float)P("ek.brief", -99)};
  while (g.all.size() > g.knitted) g.all.pop_back();
  float* e = g.take<float>(g.m);
  Lazy<kin::List> lists;
  kin::run(g.m, (kin::Link*)g.uv, (float*)g.q, g.N, kp, e, nullptr, 0, lists,
           [&](size_t n) { return g.take<char>(n); });
  KIN = (uint8_t*)big_alloc(NL + 16);  // zeroed, with 16 spare bytes
  // KIN byte = round(KINS * ln(1 + e)), converted in place 16 lanes at a time; the last vector may pass g.m.
  for (int64_t k = 0; k < g.m; k += 16) put((int32_t*)e + k, _mm512_cvtps_epi32(vf(KINS) * vln(vf(1) + vf(e + k))));
  for (int64_t k = 0; k < g.m; k++) KIN[g.row[k]] = ((int32_t*)e)[k];
}
}

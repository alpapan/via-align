// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_head.h: part of lean.cpp. Builds, for every chain, the per-residue int8 rows defined in head2.h (model h2.bin),
// and packs the jobs that sum these rows along the blocks of a line.
// The rows are made from the encoder planes (Chain::zp), so they must be built while the planes are still in memory.
// Rows are indexed by residue as numbered in the file, h2::M.h.D bytes a residue.

#pragma once
#include "lean.h"
#include "head2.h"

namespace {
int8_t** HR;  // head2.h rows by chain; residues numbered as in the file

// Allocates HR and fills it for all chains of the folder. Must run while the encoder planes (Chain::zp) exist.
// Beside a database (G.known) all entries stay null and head_of() fills them on demand. The run
// fails if h2.bin does not match the encoder.
void head_rows() {
  const Blob b = model_file("h2.bin");
  HR = tl_new<int8_t*>(NC);
  if (!h2::init(b.p, b.n, G.xq[G.dz + 1], G.maxL)) run_fail("model", "h2.bin is of another encoder");
  if (G.known) return (void)std::fill_n(HR, NC, nullptr);
  parallel(G.nchain, 4, 64, [](int64_t lo, int64_t hi, int) {
    static thread_local Pool rows;
    for (int64_t i = lo; i < hi; i++) {
      // of(k): first unit of the chain k places ahead, clamped to this chunk; used to prefetch the records of the next
      // chains.
      auto of = [&](int k) -> const Chain& { return G.ch[C[std::min(i + k, hi - 1)].u0]; };
      const Chain &c = G.ch[of(0).top], &x = G.ch[of(1).top], &y = G.ch[of(2).top];
      line_ahead(&of(3).top);
      line_ahead(&y.L);
      line_ahead(&y.zp);
      line_ahead(x.orig);
      // The rows come from the planes of the whole chain (top); the last two arguments give the span of the next
      // chain's planes.
      h2::make(c.zp, c.zld, c.L, c.orig, C[i].L, HR[i] = (int8_t*)rows.get(C[i].L * h2::M.h.D, h2::SLACK),
               (const char*)x.zp, (const char*)x.zp + (ZG + 1) * x.zld);
    }
  });
}

int8_t* db_head(int c);  // defined in lean_db.h: the rows of a database chain

// Beside a database: returns the rows of chain k and makes them at first use. Queries (k < G.n0) are computed from
// their planes, other chains come from db_head(). Uses one shared static Pool, so it is not safe to call from several
// threads.
int8_t* head_of(int k) {
  static Pool rows;
  if (HR[k] || k >= G.n0) return HR[k] = HR[k] ?: db_head(k);
  const Chain& c = G.ch[G.ch[C[k].u0].top];
  h2::make(c.zp, c.zld, c.L, c.orig, C[k].L, HR[k] = (int8_t*)rows.get(C[k].L * h2::M.h.D, h2::SLACK),
           (const char*)c.zp, (const char*)c.zp);
  return HR[k];
}

// Beside a database: prepares the rows of both chains of every row LN[from, to) that has blocks to write and whose pair
// is not excluded by G.within().
void heads_for(int64_t from, int64_t to) {
  for (int64_t i = from; i < to; i++)
    if (const Ln& l = LN[i]; l.no && !G.within(l.a, l.b)) head_of(l.a), head_of(l.b);
}

// The head2.h job for row l: the rows of its two chains, its blocks l.o (l.no of them) and the place `two` for the
// result.
inline h2::Job head_job(const Ln& l, float* two) { return {HR[l.a], HR[l.b], l.o, l.no, two}; }

// Prefetches the rows of the sixteen residues of chain c that start at residue q.
inline void head_ahead(int c, int q) {
  for (const int8_t *p = HR[c] + h2::M.h.D * q, *e = p + 16 * h2::M.h.D; p < e; p += 128)
    line_ahead(p), line_ahead(p + 64);
}
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// catrace.cpp: rebuilds N and C of residues that lack one of them in the file.
// The positions are predicted by a small net read from weights/catrace.bin; catrace.h describes the method.
// The file also detects chains whose sequence is unknown because one residue name is used throughout.

#include "stages.h"
#include "catrace.h"
#include <mutex>

std::atomic<int> nameless;  // number of chains found to have no usable sequence

// Sets c.bare if one residue letter fills more than 0.9 of the chain. The letters of such a chain are then all set to
// AA_X (unknown).
void check_names(Chain& c) {
  int n[2] = {};  // counts of the letters at positions L/2 and L/3
  // A letter that fills over 0.9 of the chain is expected at one of the two probed positions. 64 letters are compared
  // per step; the mask leaves out the bytes behind c.L.
  for (int i = 0; i < c.L; i += 64)
    for (int k : {0, 1})
      n[k] += __builtin_popcountll(_mm512_mask_cmpeq_epi8_mask(_bzhi_u64(~0ull, std::min(c.L - i, 64)),
                                                               _mm512_loadu_si512(c.aa + i),
                                                               _mm512_set1_epi8(c.aa[c.L / (2 + k)])));
  c.bare = std::max(n[0], n[1]) > 0.9 * c.L;
  if (c.bare) memset(c.aa, AA_X, c.L);
}

// Rebuilds missing backbone atoms of c from its C-alpha trace, letters and pLDDT. Only residues that lacked N or C in
// the file are changed. The net is loaded once, under call_once; each thread has its own work space. The run fails if
// catrace.bin cannot be read.
void catrace(Chain& c) {
  static cat::Net net;
  static bool ok;
  static std::once_flag once;
  std::call_once(once, [] {
    Blob b = model_file("catrace.bin");
    ok = cat::read_net(net, b.p, b.n);
  });
  if (c.L < 1) return;
  if (!ok) run_fail("model", "no net for C-alpha traces (catrace.bin)");
  static thread_local cat::Work* w = new cat::Work;
  cat::In in{c.L, c.x[A_CA], c.y[A_CA], c.z[A_CA], c.aa, c.plddt, true};
  cat::rebuild(net, in, *w);
  auto put = [&](int k, int i, cat::V3 v) {
    c.x[k][i] = v.x;
    c.y[k][i] = v.y;
    c.z[k][i] = v.z;
  };
  // True if atoms k and m of residue i have identical coordinates, which marks a missing atom (see below).
  auto same = [&](int k, int m, int i) {
    return c.x[k][i] == c.x[m][i] && c.y[k][i] == c.y[m][i] && c.z[k][i] == c.z[m][i];
  };
  const cat::Arr3* a = w->at;
  // load() puts a missing N or C on CA; then both are taken from the net.
  for (int i = 0; i < c.L; i++)
    if (same(A_N, A_CA, i) || same(A_C, A_CA, i)) {
      put(A_N, i, a[cat::O_N][i]);
      put(A_C, i, a[cat::O_C][i]);
    }
}

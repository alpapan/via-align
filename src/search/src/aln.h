// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// aln.h: interface to the gapped local alignment of two chains on the encoder's planes (Chain::zp).
// Scores and gap costs are in DP units: a match scores G.escale * dot product of the two encoded residues + G.eoff.
// Positions are 0-based.

#pragma once
#include "common.h"

// Alignment parameters, all in DP units (G.escale * dot + G.eoff).
struct AlnPar {
  float go = 0;  // cost of the first residue of a gap
  float ge = 0;  // cost of each further residue of a gap
  float off = 0;  // added to every match score, on top of G.eoff
};

// Search window: residues [a0,a1) of chain A against residues [b0,b1) of chain B.
struct AlnWin {
  int a0, a1, b0, b1;
};

// Result of aln_pair(). blk points into scratch memory of the calling thread and is valid only until that thread's next
// call of aln_pair().
struct AlnHit {
  float sw;  // score of the hit
  const Blk* blk;  // its blocks (gapless runs of aligned pairs)
  int nb, nj;  // nb: number of blocks; nj: steps over likely inserts
};

extern AlnPar ALN;  // the parameters in use, set by align_init()

// Finds the best local alignment of G.ch[A] and G.ch[B] within window w and stores it in out.
bool aln_pair(int A, int B, AlnWin w, AlnHit& out);

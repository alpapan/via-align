// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// units.cpp: turns G.ch from the list of chains into the list of search units.
// A long chain is searched piece by piece: each piece becomes a unit of its own, and a chain without pieces is one
// unit.
// A unit of a piece is a copy of the chain's record with its length, offset, orig and aa moved to the piece, so no
// residue data are copied.
// Afterwards G.ch[0, G.n) holds the units, those of one chain side by side, and G.ch[G.n, G.nall) the whole chains that
// were cut into pieces. Chain::top of every unit is the index of its whole chain.

#include "stages.h"

// Residue range [a, e) of piece k of chain c: its first segment widened by a margin on both sides and clipped to the
// chain. A chain without pieces gives the whole chain, [0, c.L).
void piece_span(const Chain& c, int k, int& a, int& e) {
  static const int pad = P("pc.pad", 6);  // margin in residues on either side of a piece
  a = c.npc ? std::max(0, c.piece[k].s[0] - pad) : 0;
  e = c.npc ? std::min(c.L, c.piece[k].e[0] + pad) : c.L;
}

// Builds the new G.ch as described in the head, updates G.n and G.nall and sorts by length again. Does nothing if no
// chain has pieces.
static void view_units() {
  size_t n = 0, end = 0;  // n: chains with pieces; end: units in all
  for (int i = 0; i < G.n; i++) end += std::max(G.ch[i].npc, 1), n += G.ch[i].npc > 0;
  if (!n) return;
  // Room for all units and, behind them, one record for each chain that has pieces.
  Chain* ch = G.known ? db_room(end + n) : (Chain*)full_alloc(sizeof(Chain) * (end + n + 1));
  const size_t units = end;
  n = 0;
  // Identity map, used as orig for the pieces of chains from which the mask cut nothing (orig is null there).
  uint16_t* self = tl_new<uint16_t>(G.maxL + PADL);
  for (int i = 0; i < G.maxL + PADL; i++) self[i] = i;
  // From here on n is the next free unit slot and end the next free slot for a whole chain.
  for (int x = 0; x < G.n; x++) {
    Chain& c = G.ch[x];
    // A chain that is its own full chain must point to the place where its whole record will lie in the new array.
    if (c.full == &c) c.full = ch + (c.npc ? end : n);
    if (!c.npc) {
      ch[n] = c;
      ch[n].top = n;
      n++;
      continue;
    }
    // The whole chain goes behind the units; its npc is set to 0 there.
    Chain& t = ch[end] = c;
    t.top = end++;
    t.npc = 0;
    for (int k = 0; k < c.npc; k++) {
      int a, e;
      piece_span(c, k, a, e);
      // The unit of piece k: a copy of the chain's record; only L, off, piece, top, orig and aa change.
      Chain& u = ch[n++] = c;
      u.L = e - a;
      u.off = a;
      u.piece = c.piece + k;  // piece[0] of the unit is its own piece
      u.top = end - 1;
      u.orig = (c.orig ? c.orig : self) + a;  // residue i of the unit to residue of c.full
      u.aa += a;
    }
  }
  // The old array is handed back for reuse, rounded down to whole 64-byte cache lines.
  mem_give(G.ch, sizeof(Chain) * G.n & ~(size_t)63);
  G.ch = ch;
  G.n = units;
  G.nall = end;
  sort_by_length();
}

// Stage entry: numbers the chains as loaded (parent, top), computes the seed keys of chains that have none yet (not
// when G.known is set), records the chain count in G.nchain, then replaces G.ch by the list of units.
void make_units() {
  for (int i = 0; i < G.n; i++) {
    Chain& c = G.ch[i];
    c.parent = c.top = i;
    if (!c.ext[EXT_SEED] && !G.known) seed_chain(c);
  }
  G.nchain = G.nall = G.n;
  view_units();
}

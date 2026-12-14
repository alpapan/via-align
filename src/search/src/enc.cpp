// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// enc.cpp: the encoding stage. The net of ge.cpp gives each residue two int8 rows, emb and embt; the match score of two
// residues is G.escale * dot(emb, embt) + G.eoff.
// Model files: enc.ssn, with enc.seed for the seed search.
// .ssn layout: "SSN1", u32 length of the text, text, zeros up to a multiple of 64, blob. Text lines: "spec" = the
// features; "ge" = where the net lies in the blob; "escale", "eoff"; "par name=value,..." = defaults of P() for this
// model; "dim dz bias".
// A row has dim bytes: dz net columns z, then, with the next net column a and c = bias, emb = (z, a, c, xq[aa]) and
// embt = (z, c, a, xt[aa]), where xq, xt are columns by amino acid.
// The search keeps planes instead of rows (dz <= 4 ZG, planes.h): byte k of word i of plane g < ZG is u = (z[4 g + k] + 128)
// / 2, valid as u8 and as s8.
// Word i of plane ZG = letter | the rest of the dot product of halves, (c a + ZREST - 255 sum(u)) / 4 without its last
// 5 bits.

#include "stages.h"
#include "ge.h"

namespace {
// Ends the run with a failure note about the model file.
[[noreturn]] void bad(const char* what) { run_fail("model", what); }

thread_local Pool plane;  // per-thread memory of the planes

const Ge* ge;  // the parsed net, set by encode_init()
thread_local GeWork* gw;  // this thread's scratch for ge_run()
}

// Loads the encoder and sets G.xq, xt and dz. The run fails if there is no encoder.
void encode_net() {
  if (ge) return;
  const Blob mf = model_file("enc.ssn");
  if (!(ge = mf.p ? ge_parse(mf.p, mf.n) : nullptr)) bad("no encoder");
  G.xt = ge_letters(ge, G.dz, true);
  G.xq = ge_letters(ge, G.dz, false);
}

// The same, with escale and eoff; hands the model to the seed search.
void encode_init() {
  encode_net();
  // The model's own defaults for P() must be set before the settings below are read.
  if (const char* m = ge_meta(ge, "par")) P_defaults(std::string(m, strchr(m, '\n')).c_str());
  G.escale = P("enc.escale", atof(ge_meta(ge, "escale")));
  G.eoff = P("enc.eoff", atof(ge_meta(ge, "eoff")));
  const Blob mf = model_file("enc.ssn");
  seed_model("enc", mf.p, mf.n);
}

// Releases this thread's planes.
void encode_done() { plane.drop(); }

void encode_again() { plane.again(); }

// No more chains come: releases this thread's scratch of the net.
void encode_rest() {
  if (gw) ge_drop(gw);
}

// Encodes one chain into the planes c.zp (c.zld bytes apart). May run on several threads at once, on different chains.
void encode_chain(Chain& c) {
  const int L = c.L;
  // The plane layout of this build is fixed: four columns per word, ZG planes.
  if (G.dz > 4 * ZG) bad("rows that do not suit this build (planes.h)");
  // Planes lie an odd number of 64-byte lines apart. The first call reserves 4 * PADL bytes, so that the PADL words
  // before the first plane may be read.
  if (!plane.base) plane.get(4 * PADL);
  c.zp = (uint8_t*)plane.get((ZG + 1) * (c.zld = 64 * ((L + 15) / 16 | 1)), 8 * PADL);
  if (L < 1) return;
  // The net is told whether c.plddt is the confidence of a predicted model.
  GeIn in{L, c.predicted, {}, c.aa, c.plddt};
  for (int a : {A_N, A_CA, A_C}) {
    const int u = c.x[a] ? a : A_CA;  // where N or C is absent, CA stands in
    in.p[a][0] = c.x[u];
    in.p[a][1] = c.y[u];
    in.p[a][2] = c.z[u];
  }
  if (!gw) gw = ge_work();
  ge_run(ge, gw, in, c.zp, c.zld);
  // band.h needs the first column of z to be zero, which is stored as byte 64.
  if (*c.zp != 64) bad("the first column of z is not zero (band.h)");
  if (ge_crowded)
    limit_note("neighbours", "% chains are so dense that neighbours in space were left out; the first: $",
               std::exchange(ge_crowded, 0), 0, c.id);
}

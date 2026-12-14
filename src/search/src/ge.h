// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// ge.h: interface of the residue encoder. A model file (format: ge.cpp) is parsed into a Ge, which is read-only after
// loading; each thread runs it on one chain at a time with its own GeWork scratch.

#pragma once
#include <cstdint>
#include <cstddef>
struct Ge;  // a parsed encoder model
struct GeWork;  // scratch memory of one thread

// Input of one run of the encoder: one chain.
struct GeIn {
  int L, pred;  // L: number of residues
  const float* p[3][3];  // x, y, z coordinate arrays of N, CA, C
  const uint8_t *aa, *plddt;  // aa 0..19, 20 = unknown; plddt 0..100
};

// Parses an encoder model of n bytes at a 64-byte aligned address; returns nullptr if data is not such a file. The
// result points into data, which must stay valid. To be called once.
Ge* ge_parse(const void* data, size_t n);
const char* ge_meta(const Ge*, const char* key);  // text after "meta KEY " in the model, nullptr if none
// Per-letter table of the query side (xq) or, with target, of the target side (xt), 64 bytes per letter; see Ctx::xq,
// xt and dz in common.h.
const int8_t* ge_letters(const Ge*, int& dz, bool target);
GeWork* ge_work();
void ge_drop(GeWork* w);

// Encodes one chain into planes that lie ld bytes apart (enc.cpp).
void ge_run(const Ge*, GeWork*, const GeIn& in, uint8_t* planes, long ld);
extern thread_local int ge_crowded;  // the thread's runs with more spatial neighbours than there was room for

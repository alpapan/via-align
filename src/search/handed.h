// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// handed.h: how the front end runs the search engine in a forked child of its own process. The chains are handed over
// in memory; the lines and the report of the run come back through open descriptors.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

struct Handed {
  // A residue with a C-alpha atom. present: a bit for each of N, CA, C, O; b: the B column of CA in hundredths; at: the
  // four atoms in thousandths of an Angstrom.
  struct Residue {
    uint32_t number;
    char letter;
    uint8_t present;
    uint16_t b;
    int32_t at[4][3];
  };

  struct Chain {
    const Residue* residue;
    size_t n;
    bool predicted;  // the B column holds pLDDT
  };

  // What search_front() made of a chain of n residues; bytes is 0 if there is no record.
  struct Stored {
    const void* record;
    size_t bytes, n;
    bool predicted;
  };

  // n chains, in any order. two: the first n0 of them are searched against the others.
  size_t n = 0, n0 = 0;
  bool two = false;
  const char* const* id = nullptr;  // the name of each chain in the lines
  const uint32_t* item = nullptr;   // the number by which chain() is asked for it
  const bool* query = nullptr;      // if given, only the lines of these chains are written
  // Called from the engine's threads; the residues must last until the thread's next call.
  Chain (*chain)(const void* self, uint32_t item) = nullptr;
  // The same for the record of a chain, which is asked for first and must last.
  Stored (*stored)(const void* self, uint32_t item) = nullptr;
  const void* self = nullptr;
  // Where the lines and the report go; lines -1: to the output file of the command line.
  int lines = -1, status = -1;
  bool brief = false;  // the lines may come in any order; the report leaves out the list of masked chains
  bool timed = false;  // the report tells the time of each stage
  bool full = false;   // full lines will do: pairs that have none need no short line
  // Up to so many lines between a hit and other hits are appended to the file `among` (lean_links.h). Hits: the best
  // `listed` of a query, from the sum of the scores `listed_from` on.
  const char* among = nullptr;
  size_t links = 0, listed = 0;
  float listed_from = 0;
};

extern "C" {
// Runs the engine on handed chains; reads its settings from the environment.
[[noreturn]] void search_handed(const Handed& h, int argc, char** argv);
// Prepares a chain for later runs; for any thread of the front end. Returns the size of the record, a multiple of 64 (0:
// none), which lasts until the thread's next call. A run reads it in place if it lies at a multiple of 64.
size_t search_front(const Handed::Chain& chain, const void** record);
// Reads a part of an index from the disk into the system's cache, in the order in which a query needs it, unless it has
// more than `most` bytes. For any thread of the front end; returns early once `stop` is set. Returns the bytes of the file.
size_t search_fetch(const char* path, size_t most, const std::atomic<bool>& stop);
// The version word of the scale of the scores.
const char* search_version_word();
}

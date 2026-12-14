// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// main.cpp: parses the command line, picks the mode and calls the stages in order; plan.cpp fixes how much work each
// stage does.
// Modes: all against all in one folder, one folder against a second, db-build and db-query.
// Each chain passes through front() as it is read; then units are made, candidates are found by seeds and selected, and
// lean_back() does everything after that and ends the run.

#include "stages.h"
#include <unistd.h>

typedef std::vector<Cand*> List;

// Ends a run in which no line may be written.
[[noreturn]] static void finish_empty() {
  stage("write");
  out_open();
  out_close();
  stage_report();
  run_end();
}

// Callback G.listed: load() calls it once the number of chains is known, before the first chain is read. Picks the
// threads and prepares the encoder.
static void listed() {
  pick_threads();
  mem_try(G.n * P("mem.ahead", 40e3));  // bytes that a chain takes, about
  encode_init();
  mask_room(G.n);
}

static bool asking;  // db-query mode

// Stage front: reads all chains through front(), adds the chains of a database and the lines of earlier
// runs, sets the limits on output lines and finishes the seed keys and the encoder.
static void read_chains() {
  stage("front");
  load();
  if (asking) db_load();
  told_read();
  line_caps(G.max_lines);
  stage_items(G.residues);
  seed_rest();
  each_thread([] { encode_rest(), Buf::drop(); });  // frees the scratch for the next stages
}

// Two folders: seed records of two chains of the same folder serve only as steps of the walk (transitive alignment
// through third chains) and as evidence, so only the strong ones stay. Compacts G.pl in place, 16 records at a time.
static void thin_within() {
  PreList& R = G.pl;
  // x.bar: least seed score in nats; here in steps of R.unit
  const uint32_t bar = std::min(65536.0, P("x.bar", 10) / R.unit);
  size_t m = 0;
  // side[rank] = 1 for a unit of the first folder. The gathers below read a dword at a byte offset, hence the slack of
  // 64 bytes; only bit 0 of the xor is tested.
  uint8_t* side = (uint8_t*)pre_room.get(G.n, 64);
  for (int r = 0; r < G.n; r++) side[r] = R.of[r].kin < G.n0;
  for (size_t i = 0; i < R.n; i += 16) {
    const __mmask16 in = _bzhi_u32(0xffff, std::min<size_t>(R.n - i, 16));
    auto row = [&](const uint32_t* p) { return _mm512_maskz_loadu_epi32(in, p + i); };
    const __m512i x =
        _mm512_xor_si512(_mm512_i32gather_epi32(row(R.a), side, 1), _mm512_i32gather_epi32(row(R.b), side, 1));
    // A record stays if its chains lie in different folders or its score (low 16 bits of s) reaches the threshold.
    const __mmask16 on =
        _mm512_mask_test_epi32_mask(in, x, _mm512_set1_epi32(1)) |
        _mm512_mask_cmpge_epu32_mask(in, _mm512_and_si512(row(R.s), _mm512_set1_epi32(0xffff)), _mm512_set1_epi32(bar));
    // Compressed stores at m <= i never overrun records that are still to be read; line_ahead prefetches 256 records
    // ahead.
    for (uint32_t* p : {R.a, R.b, R.s, R.first, R.last})
      line_ahead(p + i + 256), _mm512_storeu_si512(p + m, _mm512_maskz_compress_epi32(on, row(p)));
    m += __builtin_popcount(mask_bits(on));
  }
  R.n = m;
  seed_fewer();
}

// Stages pre and select: the seed search fills G.pl, then the best pairs become the candidates in v, best first.
static void candidates(List& v) {
  stage("pre");
  if (!prefilter_seed()) run_fail("model", "no seeds for this encoder or build");
  stage("select");
  if (G.dir2) thin_within();
  select_records(v);
  pre_room.drop();
  seed_done();
  stage_items(v.size());
}

extern "C" int search_main(int argc, char** argv) {
  ss_own_memory = true;
  // db-build and db-query: note the database in G.db and shift argv to the form <setting> <chains_dir> <out_file>. A
  // build writes no list.
  if (argc == 5 && !strcmp(argv[1], "db-build")) G.db = argv[4], argv++;
  else if (argc == 6 && !strcmp(argv[1], "db-query"))
    G.db = argv[3], asking = G.known = true, argv[3] = argv[2], argv += 2;
  G.dir = argv[2];
  G.out = argv[3];
  G.dir2 = IN->two ? G.dir : nullptr;
  status_open();
  settings_read();
  if (G.db) db_parts();  // forks for the parts of a database
  G.fuse = asking;
  if (!G.db || asking) out_make();
  plan_class();
  G.listed = listed;
  guard_init();
  read_chains();
  if (G.db && !asking) db_save();
  if (G.max_lines < 1 && !G.db) finish_empty();  // a database still gets its files
  stage("units");
  make_units();
  stage_items(G.n);
  plan_work();
  List v;
  candidates(v);
  lean_back(v);
}

extern "C" void search_handed(const Handed& h, int argc, char** argv) {
  IN = &h;
  _exit(search_main(argc, argv));
}

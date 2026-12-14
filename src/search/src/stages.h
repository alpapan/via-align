// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// stages.h: declares the entry points of the stages, roughly in the order in which main.cpp calls them.
// Batch functions that take an array of candidates are called from many threads at once on disjoint candidates, about 8
// to 64 per call, best first. They keep scratch in `static thread_local Buf` and allocate results with tl_alloc.
// Each *_init() runs once, on one thread, before the first batch; settings (P()) should be read there, and it may call
// parallel().

#pragma once
#include "common.h"
#include "../handed.h"

// io.cpp. IN: the chains and descriptors that the front end has handed over; null outside a run.
extern const Handed* IN;
// Reads the chains; fills G.ch, n, n_folder, n0, residues, maxL, bylen, rank and max_lines. Every chain is read into
// scratch arrays and passed to front() at once, unless it comes with a record.
void load();
std::vector<std::string> chain_ids();  // the ids of the first set of chains, sorted

// Bytes of a short line (stub), and an upper bound on the mean length in bytes of the lines of a list.
enum { SHORT_LINE = 67, LONG_LINE = 400 };

void out_make();  // at the start of a run: creates the output file, empty
// Output line by line: out_open(), out_line() for each line, out_close().
void out_open();

// Writes one line. al is numbered by Chain::full; own: the pair's own score; stub: a short line; pair: the
// last three digits of the printed score.
void out_line(int a, int b, Aln al, float score, float own, bool stub, int pair = -1);
void out_close();

// sieve.cpp: applies SS_FROM_SCORE to whole lines of text in memory [p, end) and returns their new end.
char* sieve_lines(char* p, char* end);

// sieve_file: called once the list is written.
void sieve_file(), db_parts();
std::string fuse_lines(const char* text, const char* end);  // db_fuse.h

// True if SS_FROM_SCORE is given; it is applied as lines are written.
inline bool sieve_now() { return SET.from > -HUGE_VAL; }

// out_at() returns room in the output buffer for 60,000 bytes of whole lines; out_took() reports where the text written
// there ends.
char* out_at();
void out_took(char* end);
extern uint64_t T_num[];  // out.cpp: table of numbers as text
// For two files of nearly the same sequence: returns the line extended by matching residue letters.
Aln out_twins(int a, int b, Aln al);

// front.cpp. front: all that is done for one chain alone, after parse(). front_take: the same from a stored record;
// false if that can't serve.
void front(Chain& c);
bool front_take(Chain& c, const Handed::Stored& in);

// catrace.cpp: rebuilds the missing N and C of a chain with ca_only set.
void catrace(Chain& c);
void check_names(Chain& c);  // sets Chain::bare
extern std::atomic<int> nameless;  // number of chains whose sequence is unknown
// mask.cpp: cuts disordered stretches out of c (see Chain::full).
void mask(Chain& c);

// parse.cpp: fills the atoms other than CA for the residues that mask() left.
void parse_rest(Chain& c);

// enc.cpp (with ge.cpp): encode_init() sets G.escale and G.eoff; encode_net() is the part of it that encode_chain()
// needs, which fills the planes Chain::zp.
void encode_init(), encode_net();
void encode_chain(Chain& c);
void encode_done();  // the planes (zp) are no longer read
void encode_again();  // the same, and their room serves the thread's next chains
void encode_rest();  // no more chains will come
// dom.cpp: the pieces into which a long chain is cut, and its likely inserts.
void cut_chain(Chain& c);
uint32_t likely_hole(const Chain& c);
void domain_chain(Chain& c);
// units.cpp: turns G.ch into the list of search units.
void make_units();
void piece_span(const Chain& c, int k, int& a, int& e);  // a, e: the residues of piece k with their margin
// preseed.cpp: the seed search, available if the encoder has a file <name>.seed; it fills G.pl.
bool seed_model(const char* name, const uint8_t* net, size_t bytes);

// seed_chain: makes the keys of a chain or of its pieces while its encoded rows are in the cache; seed_rest: does so
// for the chains that still wait.
void seed_chain(Chain& c), seed_rest();
bool prefilter_seed();

// seed_done: called after the selection. seed_fewer: the memory of records that were dropped is reused.
void seed_done(), seed_fewer();
uint32_t net_sum(const uint8_t* net, size_t bytes);  // checksum of an encoder's weights
extern Pool pre_room;  // scratch memory of the selection
// selrec.cpp: turns the best records of G.pl into G.cand, PL.aln candidates at most. v receives them best first.
void select_records(std::vector<Cand*>& v);

// preext.cpp: gives the first m records of G.pl the score and the ends of an extension of their seeds.
void extend_records(size_t m, uint32_t* score);

// aln.cpp
void align_init(), align_numbers();

// Aligns n candidates: fills nhit, sw and aln; the blocks are valid until the thread's next call. more:
// number of candidates behind these that the next call is likely to get.
void align(Cand* const* c, int n, int more);
void align_done();  // the memory of the band is released for later stages
int align_column(const Cand& c);  // the chain that align() lays along the columns

// plan.cpp: the amount of work planned for the steps.
struct Work {
  int64_t aln;  // candidates to select and align
  // res: residues searched times `more` (factor from k.caps), the base of the caps on work; own:
  // residues that are the base of the allowances.
  double res, more, own;
};

extern Work PL;
void plan_class();  // called first of all: the defaults of the settings
void plan_work();  // call after make_units()

// lean.cpp: the back end. lean_chain, called before mask(), keeps what later steps read of the chain as it
// is in its file.
void lean_chain(Chain& c);
void lean_say(const Chain& c);  // call after encode_chain(): stores a number derived from its rows
[[noreturn]] void lean_back(std::vector<Cand*>& v);  // runs the back end on the candidates v and ends the run

// lean_link.h: the score that a list prints for a pair with this own score and no evidence from third chains.
float score_alone(float own);

// join.cpp: merges the lines of several lists into G.out, each pair once, with the families rebuilt over all lines.
void join_lists(int n, char** in);

// told.cpp: SS_KNOWN fills G.told.
void told_read();

// seed_db.h: returns the chains of the database with which the queries share seeds.
void seeds_ask(std::vector<uint32_t>& chains);

// seed_db.h: the wide look rows, which a database keeps. row: bytes of a row; pad: bytes of padding before and behind
// the rows of a unit; fill: the padding, pad + 64 bytes. wide_rows: those of piece k of chain c, until seed_done().
struct Wide {
  size_t row, pad;
  const uint8_t* fill;
};

Wide wide_form();
const uint8_t* wide_rows(const Chain& c, int k);

// aln.cpp, out.cpp: tell these files that G.ch has grown, from index `from` on.
void align_more(int from), out_more(int from);
Chain* db_room(size_t n);  // lean_db.h: memory for a G.ch that can grow
// lean_db.h. db_save: writes the chains into a database; db_load: adds the chains of a database to the queries.
void db_save(), db_load();

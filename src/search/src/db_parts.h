// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// db_parts.h: part of sieve.cpp; a database may come in parts: a folder of files that are each a database and are
// queried separately.
// A part built with SS_KNOWN keeps the best of those lines for each of its chains, wherever the other chain lies, in
// DB_TABLE. When queried it lends the lines of its hits (<out>.heard).
// The link step (join_lists) then makes the scores anew over the answers of all parts and the lent lines, so families
// are heard whole however the chains were split into parts.

#pragma once
#include "db.h"
#include <dirent.h>
#include <sys/stat.h>

namespace {
typedef std::string Text;
typedef std::string_view Word;

// The files in folder dir, sorted bytewise, but for reports (.status) and names that start with a dot; none if dir is no
// folder.
std::vector<Text> parts_in(const char* dir) {
  std::vector<Text> v;
  DIR* d = opendir(dir);
  while (const dirent* e = d ? readdir(d) : nullptr)
    if (const Word s = e->d_name; s[0] != '.' && (s.size() < 7 || s.substr(s.size() - 7) != ".status")) v.emplace_back(s);
  if (d) closedir(d);
  std::sort(v.begin(), v.end());
  return v;
}

// Index of s in the sorted vector v, or -1 if it is not there.
int place(const std::vector<Text>& v, Word s) {
  const auto x = std::lower_bound(v.begin(), v.end(), s);
  return x < v.end() && *x == s ? x - v.begin() : -1;
}

// True if the output line [p, e) is a full line: at least four tab-separated fields, and the last one does not start
// with 's' (a short line is marked stub:).
bool whole(const char* p, const char* e) {
  const char* t = (const char*)memrchr(p, '\t', e - p);
  return t && t[1] != 's' && std::count(p, e, '\t') > 2;
}

// Build: writes DB_TABLE from the lines of SS_KNOWN, if that is set. Layout: counts (chains, bytes of ids, bytes of
// text), end offsets of the ids, end offsets of each chain's text, the ids in
// sorted order, then per chain the text of its kept lines, best own score first, padded to DB_LINE. The content depends
// only on the set of lines, not on their order in the file.
void table_save() {
  if (!SET.known) return;
  stage("table");
  const size_t most = P("tb.most", 256);  // lines kept for a chain
  const double low = P("tb.low", -6);  // least own score of a kept line
  const auto id = chain_ids();
  std::vector<std::vector<double>> best(id.size());  // per chain, the best `most` own scores

  // One kept line, as seen from one of its chains that lies in the folder.
  struct Kept {
    int c;  // index of that chain in id
    double own;
    Word other, all;  // id of the other chain; whole line with newline
  };

  std::vector<Kept> v;
  int64_t over = 0;  // lines dropped because of tb.most
  // The file is read twice: pass 0 finds for each chain the threshold of its best `most` own scores, pass 1 copies the
  // lines that reach it.
  for (int pass : {0, 1}) {
    FILE* f = fopen(SET.known, "r");
    char* t = nullptr;
    size_t cap = 0;
    if (!f) run_fail("read", "cannot open $", SET.known, EXIT_START);
    for (ssize_t n; (n = getline(&t, &cap, f)) > 0;) {
      while (n && (t[n - 1] == '\n' || t[n - 1] == '\r')) n--;
      if (!whole(t, t + n)) continue;
      const Line l(t, t + n, true);
      if (l.own >= low && l.a != l.b)
        for (int b : {0, 1})
          if (const int c = place(id, b ? l.b : l.a); c >= 0) {
            auto& h = best[c];  // min-heap; lines that tie with its top are kept too
            if (pass) {
              if (h.size() < most || l.own >= h[0]) {
                char* x = (char*)memcpy(tl_new<char>(n + 1, 1), t, n);
                x[n] = '\n';
                v.push_back({c, l.own, {x + ((b ? l.a : l.b).data() - t), (b ? l.a : l.b).size()}, {x, size_t(n + 1)}});
              } else over++;
            } else if (h.size() < most) h.push_back(l.own), std::push_heap(h.begin(), h.end(), std::greater<>());
            else if (l.own > h[0])
              std::pop_heap(h.begin(), h.end(), std::greater<>()), h.back() = l.own,
                                                                   std::push_heap(h.begin(), h.end(), std::greater<>());
          }
    }
    if (ferror(f)) run_fail("device", "cannot read $", SET.known);
    fclose(f);
    free(t);
  }
  // Of several lines for one chain and one partner, keep the one with the best own score; then order each chain's lines
  // by falling own score, ties by their text.
  std::sort(v.begin(), v.end(), [](auto& x, auto& y) {
    return std::tie(x.c, x.other, y.own, x.all) < std::tie(y.c, y.other, x.own, y.all);
  });
  v.erase(std::unique(v.begin(), v.end(), [](auto& x, auto& y) { return x.c == y.c && x.other == y.other; }), v.end());
  std::sort(v.begin(), v.end(),
            [](auto& x, auto& y) { return std::tie(x.c, y.own, x.all) < std::tie(y.c, x.own, y.all); });
  // at[0..n]: offsets of the ids in `ids`; to[0..n]: offsets of each chain's lines in the text.
  std::vector<uint64_t> at(2 * id.size() + 2);
  uint64_t* const to = &at[id.size() + 1];
  Text ids;
  for (size_t c = 0; c < id.size(); c++) at[c + 1] = (ids += id[c]).size();
  for (const Kept& x : v) to[x.c + 1] += x.all.size();
  std::partial_sum(to, to + id.size() + 1, to);
  DbOut o(DB_TABLE);
  const int64_t h[] = {(int64_t)id.size(), (int64_t)ids.size(), (int64_t)at.back()};
  o.put(h, sizeof h);
  o.put(at);
  o.put(ids.data(), ids.size());
  for (const Kept& x : v) o.raw(x.all.data(), x.all.size());
  info_note("table", "% lines of SS_KNOWN are kept for the % chains, to be lent to queries", v.size(), id.size());
  if (over)
    limit_note("table", "% lines of SS_KNOWN are not kept for a chain that has % better ones (tb.most)", over, most);
}

// Query: G.out holds the answer of a database that has a table and `lends`. Writes the table lines of
// the chains that were hit to <out>.heard. What a hit lends depends on its own score alone, so the parts lend the same
// however they are queried. Lines that name a query are left out: a query's lines are those of this run.
void table_lend() {
  if (!std::exchange(lends, false)) return;
  stage("lend");
  // tb.hit: least own score at which a hit lends lines; tb.all: own score from which it lends all of its lines; tb.few:
  // how many of its best lines a hit below tb.all lends.
  const double low = P("tb.hit", -2), all = P("tb.all", 0);
  const int few = P("tb.few", 32);
  DbIn t(DB_TABLE);
  const int64_t n = t.n[0];
  const uint64_t *at = t.take<uint64_t>(2 * n + 2), *to = at + n + 1;
  const char *ids = t.take<char>(t.n[1]), *text = t.take<char>(t.n[2]);
  const auto asks = chain_ids();  // sorted ids of the queries
  std::vector<std::pair<int64_t, bool>> hit;  // index in the table; own score under tb.all
  const int f = opened(G.out, O_RDONLY);
  int64_t lent = 0, less = 0;
  // Collect the database chain of every full answer line that scores at least tb.hit, found in the sorted ids.
  lines(f, [&](char* p, char* e) {
    if (const Line l(p, e, true); l.own >= low && whole(p, e)) {
      const Word s = place(asks, l.a) < 0 ? l.a : l.b;
      const uint64_t* x =
          std::partition_point(at, at + n, [&](const uint64_t& a) { return Word(ids + a, (&a)[1] - a) < s; });
      if (x < at + n && Word(ids + *x, x[1] - *x) == s) hit.push_back({x - at, l.own < all});
    }
    return false;
  });
  close(f);
  // After sorting, the first entry of a chain is its strong one (false) if it has any; only that entry is used.
  std::sort(hit.begin(), hit.end());
  FILE* o = fopen((G.out + Text(".heard")).c_str(), "w");
  for (size_t i = 0; o && i < hit.size(); i++)
    if (const auto [c, weak] = hit[i]; !i || hit[i - 1].first != c) {
      int left = weak ? few : INT32_MAX;
      for (const char *p = text + to[c], *z = text + to[c + 1], *e; p < z; p = e + 1) {
        if (!left--) {
          less++;
          break;
        }
        if (const Line l(p, e = (const char*)memchr(p, '\n', z - p), true);
            place(asks, l.a) < 0 && place(asks, l.b) < 0)
          fwrite(p, 1, e + 1 - p, o), lent++;
      }
    }
  if (!o || ferror(o) | fclose(o)) run_fail("write", "cannot write beside $", G.out);
  info_note("heard", "% lines of the table of the database were lent by % hits: <out>.heard", lent,
            hit.size());
  if (less) limit_note("heard", "% weak hits lent their best % lines alone (tb.few)", less, few);
}
}

// Entry for a database build or query. Returns in the process that builds or queries one database: this process, or a
// fork for each part. With parts, the parent collects the answers, scores them over all parts and ends the run. At a
// build it makes the file and writes the table.
void db_parts() {
  const Text db = G.db;
  if (!G.known) return db_make(), table_save();
  static const auto part = parts_in(G.db);
  const int n = part.size();
  int tables = 0;
  // Lines that are handed to the front end have no file beside which lent lines could lie.
  if (IN->lines < 0) unlink((G.out + Text(".heard")).c_str());
  if (!n) return void(lends = IN->lines < 0 && db_check(G.db).part[DB_TABLE].size);
  for (const Text& x : part) {
    const DbHead h = db_check((db + "/" + x).c_str());
    tables += h.part[DB_TABLE].size > 0;
    db_all += h.bytes;
  }
  // Parts queried side by side: SS_WORKERS, between 1 and the lesser of the number of parts and SIDE.
  const char* w = getenv("SS_WORKERS");
  const int side = std::clamp<double>(atoi(w), 1, std::min<int>(n, SIDE));
  const bool links = tables == n;  // every part has a table: scores are made anew
  const pid_t self = getpid();
  out_make();
  // path[0..2]: all answer lines, all lent lines, the ids of the queries. Then three files for each concurrent worker:
  // its answer, its status file, its lent lines.
  Text* const slot = path + 3;
  for (int k = 0; k < 3; k++) path[k] = G.out + Text(k ? k > 1 ? ".ids" : ".lent" : ".parts");
  for (int k = 0; k < 3 * side; k++)
    slot[k] = path[0] + std::to_string(k / 3) + (k % 3 ? k % 3 > 1 ? ".heard" : ".status" : "");
  const int all[2] = {opened(path[0].c_str(), O_WRONLY | O_CREAT | O_TRUNC),
                      opened(path[1].c_str(), O_WRONLY | O_CREAT | O_TRUNC)};
  size_t put[2] = {};
  guard_init();
  stage("parts");
  // Parts are awaited in order while up to `side` forks run; worker slot k % side is used again once part k has ended.
  for (int k = 0, next = 0; k < n; k++) {
    for (; next < std::min(n, k + side); next++)
      // The child takes its part as G.db and its slot as output, then returns to run as a query of one database.
      if (!(part_at[next % side] = fork())) {
        static Text at;
        as_child(self, slot[3 * (next % side)]);
        G.db = (at = db + "/" + part[next]).c_str();
        G.side = side;
        lends = links;
        if (side > 1) setenv("SS_WORKERS", "1", 1);
        return;
      }
    const Text* x = slot + 3 * (k % side);
    const int how = ended(part_at[k % side]);
    part_at[k % side] = 0;
    status_carry(x[1].c_str(), ("part " + part[k] + ", ").c_str(), n, !k);
    if (how) run_fail("part", "the part $ of the database has failed", part[k].c_str(), how);
    // Append the answer of the part, and with tables its lent lines, to the joint files.
    for (int h = 0; h <= links; h++) {
      const int f = opened(x[2 * h].c_str(), O_RDONLY);
      lines(f, [](char*, char*) { return true; }, all[h], put + h);
      close(f);
      unlink(x[2 * h].c_str());
    }
  }
  if (close(all[0]) | close(all[1])) run_fail("write", "cannot write beside $", G.out);
  path_note("parts", "% parts of the database were asked, % side by side (SS_WORKERS)",
            n, side);
  // With tables in all parts, the link step runs over the answers and the lent lines and prints only the lines of the
  // queries, whose ids are written to the file named in SET.queries. Else the scores of the parts stay.
  if (links) {
    FILE* o = fopen(SET.queries = path[2].c_str(), "w");
    if (o)
      for (const Text& x : chain_ids()) fprintf(o, "%s\n", x.c_str());
    if (!o || ferror(o) | fclose(o)) run_fail("write", "cannot write beside $", G.out);
    char* in[2] = {path[0].data(), path[1].data()};
    join_lists(2, in);
    info_note("parts", "the scores were made anew over the answers of all parts and the lines that their tables lent");
  } else {
    best_lines(path[0].c_str());
    info_note(
        "parts",
        "% of % parts have no table (SS_KNOWN at the build): each score has heard the families of its part alone; own scores compare in any case",
        n - tables, n);
  }
  stage_report();
  run_end();
}

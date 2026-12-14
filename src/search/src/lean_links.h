// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// lean_links.h: part of lean.cpp; hands the front end the lines that the run holds between the hits of its queries, so that
// the alignment stage can take ways through third chains. No row changes.
// A link is a line: the id of the chain that hands it over and that of the other, each before a tab, the sum of its two
// scores in hundredths, a space and the blocks.

#pragma once
#include "lean_db.h"
#include <charconv>

// Hits are the best `listed` chains of each query, from a sum of `from` on. Each hit hands over its best `most` lines with
// other hits, from a sum of -2 on; ties go by the id of the other chain. A query's twin, the best hit of its length that
// is aligned with it residue by residue, hands over all. A run on an index has one query, so there a line counts as a
// way: no higher than the other chain's sum with the twin or, if the hit has no line with a twin, with the query.
static void hand_links(size_t most, size_t listed, float from) {
  constexpr int LEAST = -200;
  auto asks = [](int c) { return G.dir2 ? c < G.n0 : G.ch[C[c].u0].query; };
  auto sum = [](int64_t i) {
    const Ln& l = LN[i];
    if (!l.no || l.s < -1e8f) return INT32_MIN;
    if (G.known && G.within(l.a, l.b)) return (known(l).said + known(l).own) * 100 / KNOWN;
    return OWN[i] & STUB ? INT32_MIN : (int)lrintf(100 * (l.s + own_of(i)));
  };
  using End = std::array<int32_t, 4>;  // the rank negated, the place of the other chain's id, that chain, the row
  using Heap = std::vector<End>;
  std::vector<Heap> best(NC), hits(NC), twin(NC);
  auto offer = [&](Heap& heap, int other, int64_t i, size_t room, int most = INT32_MAX) {
    const End e{-std::min(sum(i), most), G.known ? DB_OF[other] : C[other].u0, other, int32_t(i)};
    if (heap.size() == room && heap[0] < e) return;
    heap.push_back(e), std::push_heap(heap.begin(), heap.end());
    if (heap.size() > room) std::pop_heap(heap.begin(), heap.end()), heap.pop_back();
  };
  std::vector<size_t> room(NC);
  std::vector<std::array<int, 2>> near(NC, {INT32_MAX, LEAST - 1});  // the sum with the query, and with its twin
  for (int64_t i = 0; i < NL; i++)
    if (const Ln& l = LN[i]; asks(l.a) != asks(l.b) && sum(i) >= lrintf(100 * from)) {
      const auto [query, target] = asks(l.a) ? std::pair(l.a, l.b) : std::pair(l.b, l.a);
      if (C[l.a].L == C[l.b].L && std::all_of(+l.o, l.o + l.no, [](const Blk& b) { return b.n < cpl::MINB || b.a == b.b; }))
        offer(twin[query], target, i, 1);
      if (listed < NC) offer(hits[query], target, i, listed);
      else room[target] = most;
      if (G.known) near[target][0] = sum(i);
    }
  for (const Heap& heap : hits)
    for (const End& e : heap) room[e[2]] = most;
  for (const Heap& heap : twin)
    for (const End& e : heap) room[e[2]] = SIZE_MAX;
  hits = {};
  for (int64_t i = 0; i < NL && G.known; i++)
    if (const Ln& l = LN[i]; std::max(room[l.a], room[l.b]) == SIZE_MAX)
      near[room[l.a] == SIZE_MAX ? l.b : l.a][1] = std::max(sum(i), LEAST - 1);
  for (int64_t i = 0; i < NL; i++)
    if (const Ln& l = LN[i]; room[l.a] && room[l.b] && sum(i) >= LEAST)
      for (auto [one, other] : {std::pair(l.a, l.b), std::pair(l.b, l.a)})
        offer(best[one], other, i, room[one], near[other][near[one][1] >= LEAST]);
  std::string text;
  const int file = open(IN->among, O_WRONLY | O_CREAT | O_APPEND, 0644);  // the parts of an index write side by side
  auto hand = [&] {
    if (write(file, text.data(), text.size()) != (ssize_t)text.size()) run_fail("write", "cannot write $", IN->among);
    text.clear();
  };
  auto put = [&](int x, char then) {
    char t[12];
    text.append(t, std::to_chars(t, t + sizeof t, x).ptr) += then;
  };
  for (int one = 0; one < NC; one++) {
    std::sort_heap(best[one].begin(), best[one].end());
    for (const End& e : best[one]) {
      const Ln& l = LN[e[3]];
      for (int c : {one, e[2]}) text.append(G.ch[C[c].u0].id, G.ch[C[c].u0].idlen) += '\t';
      put(sum(e[3]), ' ');
      for (const Blk *b = l.o, *end = b + l.no; b < end; b++)
        if (b->n >= cpl::MINB) put((l.a == one ? b->a : b->b) + 1, '-'), put((l.a == one ? b->b : b->a) + 1, ':'), put(b->n, ',');
      text.back() = '\n';
      if (text.size() >> 20) hand();
    }
  }
  hand();
  close(file);
}

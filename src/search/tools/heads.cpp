// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// heads.cpp: a build tool, run as heads in.s out.s, that copies the assembly written by gcc and adds jumps to the next
// instruction.
// The jumps serve the op cache of Zen processors. One is put before the aligned head of a loop, so that the loop is
// held there once; others are put into long straight code, so that a miss ends there.
// The added jumps affect speed only; what the program computes stays the same.

#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

int main(int, char** v) {
  const int LOOP = 8, RUN = 64;  // in instructions: least loop body, longest run without a branch
  std::vector<std::string> L;
  std::ifstream in(v[1]);
  std::ofstream out(v[2]);
  for (std::string s; getline(in, s);) L.push_back(s);
  const int n = L.size();
  // sum[i]: instructions before line i. into[i]: line of the label to which a jump is written above line i; -1 none, -2
  // never (a loop shorter than LOOP starts at the label below the padding).
  std::vector<int> sum(n + 1), into(n, -1);
  std::vector<char> kind(n);  // 0 other line, 1 instruction, 2 jump, call or ret
  std::unordered_map<std::string, int> at;  // line of each local label (.name:) seen so far
  // True if line i, after leading blanks, starts with s.
  auto is = [&](int i, const char* s) {
    const size_t a = L[i].find_first_not_of(" \t");
    return a != L[i].npos && !L[i].compare(a, std::string(s).size(), s);
  };
  // First pass: classify the lines, count the instructions, note the labels and find the loop heads.
  for (int i = 0; i < n; i++) {
    const std::string& s = L[i];
    const size_t a = s.find_first_not_of(" \t");
    if (a != s.npos && s[a] != '.' && s[a] != '#' && s.back() != ':')
      kind[i] = 1 + (s[a] == 'j' || is(i, "call") || is(i, "ret"));
    else if (!a && s[0] == '.' && s.back() == ':') at[s.substr(0, s.size() - 1)] = i;
    sum[i + 1] = sum[i] + !!kind[i];
    // Only a conditional jump to a label that was already seen, that is a backward branch closing a loop, goes on.
    if (kind[i] != 2 || s[a] != 'j' || is(i, "jmp")) continue;
    const auto h = at.find(s.substr(s.find_last_of(" \t") + 1));
    if (h == at.end()) continue;
    int j = h->second, pad = -1;
    // Go up from the label over lines that are not instructions, within the section; pad = the topmost .p2align met.
    while (--j > 0 && !kind[j] && !is(j, ".section") && !is(j, ".text"))
      if (is(j, ".p2align")) pad = j;
    // The head must be aligned and entered by falling through from an instruction. The jump goes above the padding.
    if (pad > 0 && kind[j] && !is(j, "jmp") && !is(j, "ret") && into[pad] != -2)
      into[pad] = sum[i] - sum[h->second] < LOOP ? -2 : h->second;
  }
  // Second pass: write the lines with the added jumps. run = instructions since the last branch, k numbers the new
  // labels.
  for (int i = 0, run = 0, app = 0, k = 0; i < n; i++) {
    if (into[i] >= 0) out << "\tjmp\t" << L[into[i]].substr(0, L[into[i]].size() - 1) << '\n', run = 0;
    out << L[i] << '\n';
    app = L[i] == "#APP" || (app && L[i] != "#NO_APP");  // app: inside inline assembly (#APP to #NO_APP)
    run = kind[i] == 2 ? 0 : run + kind[i];
    // A long run is broken only behind an instruction that starts with v or, in inline assembly, at the marker # 0 ""
    // 2.
    if (run < RUN || !(app ? L[i] == "# 0 \"\" 2" : is(i, "v"))) continue;
    int j = i + 1;
    // Break only if RUN / 2 instructions from line i on come before a branch.
    while (j < n && kind[j] != 2 && sum[j] - sum[i] < RUN / 2) j++;
    if (j < n && kind[j] != 2) out << "\tjmp\t.LJ" << k << "\n.LJ" << k << ":\n", k++, run = 0;
  }
  return !out;
}

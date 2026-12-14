// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Reads PDB and mmCIF files and cuts them into the one-chain files that the alignment engine and mkdssp read.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

enum class Kind { automatic, predicted, solved };

// One residue of a chain: an amino acid with a C-alpha atom.
struct Residue {
    enum { N, CA, C, O };
    uint32_t number = 0;     // in the alignment engine's count, which takes in every residue of the file
    char letter = 'X';       // for a modified residue the letter of its parent, if known
    uint8_t present = 0;     // a bit for each of N, CA, C, O
    uint16_t b = 0;          // the B column of the C-alpha atom, in hundredths
    int32_t at[4][3] = {};   // in thousandths of an Angstrom
    bool has(int atom) const { return present >> atom & 1; }
};
using Backbone = std::vector<Residue>;

// The authors' numbers of a chain's residues, with insertion codes. A residue that isn't listed has the number after that of the residue before it; the first has 1.
class Labels {
public:
    struct Listed { uint32_t residue; std::string text; };
    void add(std::string_view label);              // of the next residue
    std::string operator[](size_t residue) const;
    std::vector<Listed> listed;                    // by rising residue
private:
    uint32_t count_ = 0;
    uint64_t expected_ = 1;
};

struct CutChain {
    std::string id;          // the author's chain identifier
    std::string cif;         // the file for the alignment engine
    std::string for_dssp;    // the file for mkdssp
    Backbone backbone;
    Labels labels;
    int residues = 0;        // residues with N, CA, C and O
    size_t with_ca = 0;      // residues with a C-alpha atom
    bool no_side_chains = false;
    bool predicted = false;  // the B column holds pLDDT, and the file is marked so that the alignment engine knows it
};

struct CutFile {
    std::vector<CutChain> chains;
    std::vector<std::string> notes;   // what the user should know, such as chains that were left out
    std::vector<std::string> errors;  // chains that could not be read
    std::string ends_early;           // what shows that the file may be cut short
    int protein_chains = 0;           // those left out included
    bool lacks_backbone = false;      // a chain was left out because it has little more than C-alpha atoms
    bool more_models = false;         // only the first was read
    bool may_be_model = false;        // read as solved, but the B column looks like pLDDT and no method is named
};

// Cuts the first model of a file into its protein chains. Throws Error if the text is neither PDB nor mmCIF, or is damaged.
// texts: make the two files of each chain, not only its backbone. only: cut this chain alone.
CutFile cut_chains(std::string_view text, Kind kind, int min_length, bool texts = true, std::string_view only = {});

// The name of a chain's molecule, else the title of the file, else "". It is one line of plain ASCII.
std::string title_of(std::string_view text, std::string_view chain);

// The atoms other than hydrogen of the file that cut_chains made for the alignment engine, one place for each.
struct PlainAtom {
    std::string name, element, residue, number;
    char insertion = ' ';
    bool hetero = false;
    double at[3] = {0, 0, 0}, b = 0;
};
std::vector<PlainAtom> read_atoms(std::string_view cif);

// The part of mkdssp's mmCIF output that the alignment engine reads, and the number of residues listed there.
std::string_view dssp_head(std::string_view output, int& residues);

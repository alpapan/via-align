// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "atoms.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <strings.h>

const char* const ITEM_NAMES[ITEMS] = {"group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
    "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy", "B_iso_or_equiv", "pdbx_formal_charge",
    "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num"};

bool to_double(View v, double& out) {
    if (!v.empty() && v[0] == '+') v.remove_prefix(1);
    const auto r = std::from_chars(v.data(), v.data() + v.size(), out);
    return r.ec == std::errc() && r.ptr == v.data() + v.size() && std::isfinite(out);
}

bool names_experiment(View text) {
    const std::string t = lower(text);
    for (const char* method : {"diffraction", "nmr", "microscopy", "crystallography", "scattering", "epr", "fluorescence", "infrared"})
        if (t.find(method) != std::string::npos) return true;
    return false;
}

namespace {
constexpr Known NAMES[] = {
    {"ALA", 'A', 'A', ""}, {"ARG", 'R', 'R', ""}, {"ASN", 'N', 'N', ""}, {"ASP", 'D', 'D', ""}, {"CYS", 'C', 'C', ""}, {"GLN", 'Q', 'Q', ""}, {"GLU", 'E', 'E', ""},
    {"GLY", 'G', 'G', ""}, {"HIS", 'H', 'H', ""}, {"ILE", 'I', 'I', ""}, {"LEU", 'L', 'L', ""}, {"LYS", 'K', 'K', ""}, {"MET", 'M', 'M', ""}, {"PHE", 'F', 'F', ""},
    {"PRO", 'P', 'P', ""}, {"SER", 'S', 'S', ""}, {"THR", 'T', 'T', ""}, {"TRP", 'W', 'W', ""}, {"TYR", 'Y', 'Y', ""}, {"VAL", 'V', 'V', ""}, {"MSE", 'M', 'M', ""},
    {"SEC", 'U', 'U', ""}, {"PYL", 'O', 'O', ""},
    {"SEP", 'X', 'S', ""}, {"TPO", 'X', 'T', ""}, {"PTR", 'X', 'Y', ""}, {"TYS", 'X', 'Y', ""}, {"HYP", 'X', 'P', ""}, {"MLY", 'X', 'K', ""}, {"MLZ", 'X', 'K', ""},
    {"M3L", 'X', 'K', ""}, {"ALY", 'X', 'K', ""}, {"KCX", 'X', 'K', ""}, {"LLP", 'X', 'K', ""}, {"CSO", 'X', 'C', ""}, {"CSD", 'X', 'C', ""}, {"CSX", 'X', 'C', ""},
    {"CSS", 'X', 'C', ""}, {"CME", 'X', 'C', ""}, {"OCS", 'X', 'C', ""}, {"CAS", 'X', 'C', ""}, {"SMC", 'X', 'C', ""}, {"FME", 'X', 'M', ""}, {"MHO", 'X', 'M', ""},
    {"PCA", 'X', 'Q', ""}, {"CGU", 'X', 'E', ""}, {"NEP", 'X', 'H', ""}, {"HIC", 'X', 'H', ""},
    {"HID", 'X', 'X', "HIS"}, {"HIE", 'X', 'X', "HIS"}, {"HIP", 'X', 'X', "HIS"}, {"HSD", 'X', 'X', "HIS"}, {"HSE", 'X', 'X', "HIS"}, {"HSP", 'X', 'X', "HIS"},
    {"CYX", 'X', 'X', "CYS"}, {"CYM", 'X', 'X', "CYS"}, {"ASH", 'X', 'X', "ASP"}, {"GLH", 'X', 'X', "GLU"}, {"LYN", 'X', 'X', "LYS"},
    {"HISA", 'X', 'X', "HIS"}, {"HISB", 'X', 'X', "HIS"}, {"HISD", 'X', 'X', "HIS"}, {"HISE", 'X', 'X', "HIS"}, {"HISH", 'X', 'X', "HIS"}, {"HISP", 'X', 'X', "HIS"},
    {"HIS1", 'X', 'X', "HIS"}, {"HIS2", 'X', 'X', "HIS"}, {"LYSH", 'X', 'X', "LYS"}, {"LYSN", 'X', 'X', "LYS"}, {"CYSH", 'X', 'X', "CYS"}, {"CYS1", 'X', 'X', "CYS"},
    {"CYS2", 'X', 'X', "CYS"}, {"ASPH", 'X', 'X', "ASP"}, {"ASPP", 'X', 'X', "ASP"}, {"GLUH", 'X', 'X', "GLU"}, {"GLUP", 'X', 'X', "GLU"}, {"ARGH", 'X', 'X', "ARG"},
    {"ARGN", 'X', 'X', "ARG"}};
constexpr size_t SLOTS = 256;
constexpr size_t slot_of(Word name) { return name.bits * 0x9e3779b97f4a7c15 >> 56; }
constexpr auto BY_SLOT = [] {   // places in NAMES, from 1
    std::array<uint8_t, SLOTS> table{};
    for (size_t k = 0; k < std::size(NAMES); ++k) {
        size_t slot = slot_of(NAMES[k].name);
        while (table[slot]) slot = (slot + 1) % SLOTS;
        table[slot] = uint8_t(k + 1);
    }
    return table;
}();
}  // namespace

const Known& known(Word name) {
    static constexpr Known UNKNOWN{"", 'X', 'X', ""};
    for (size_t slot = slot_of(name); BY_SLOT[slot]; slot = (slot + 1) % SLOTS) if (NAMES[BY_SLOT[slot] - 1].name == name) return NAMES[BY_SLOT[slot] - 1];
    return UNKNOWN;
}

uint8_t faults(View v) {
    uint8_t found = v.size() > VALUE_MAX || std::any_of(v.begin(), v.end(), [](char c) { return (unsigned char)c < ' ' || c == 127; }) ? Atom::BAD : 0;
    if (v.empty()) return found;
    if (!quote(v[0])) return v.find(' ') == View::npos ? found : found | Atom::ODD;
    if (v.size() < 2 || v.back() != v[0]) return found | Atom::ODD;
    for (size_t k = 1; k + 1 < v.size(); ++k) if (v[k] == v[0] && blank(v[k + 1])) found |= Atom::ODD;
    return found;
}

void Chain::start(bool with_all_atoms) {
    constexpr size_t MOST_KEPT = 100000;   // atoms for which the memory is kept from chain to chain
    if (atoms.capacity() > MOST_KEPT) *this = Chain();
    atoms.clear(); runs.clear(); longs_.clear(); kept_.clear();
    if (!place_of_.empty()) place_of_.clear();
    all_atoms = with_all_atoms;
    skipped = 0;
    mended = can_copy = false;
}

Word Chain::word(View v, bool comparable) {
    Word w;
    if (v.size() <= 8 && (v.empty() || !blank(v.back()))) { v.copy(reinterpret_cast<char*>(&w.bits), 8); return w; }
    uint64_t place = longs_.size();
    if (comparable) place = place_of_.try_emplace(v, place).first->second;
    if (place == longs_.size()) longs_.push_back(v);
    return Word(place << 8 | uint8_t(v[0]));
}

Word Chain::keep(const std::string& v) { return word(v.size() <= 8 && !blank(v.back()) ? View(v) : View(kept_.emplace_back(v))); }

void Chain::open(Run run) {
    const Known& name = known(quote(run.comp.first()) ? small_word(bare(run.comp)) : run.comp);
    run.letter = name.letter;
    run.parent = name.parent;
    run.begin = run.end = uint32_t(atoms.size());
    runs.push_back(run);
}

uint8_t Chain::rank_b(const Word& b) const {
    if (uint32_t whole; hundredths(b, whole)) return uint8_t((whole > 0) + (whole > 100));
    double value;
    return to_double(text(b), value) ? uint8_t((value > 0) + (value > 1)) : 0;
}

void Chain::check_place(Atom& a) const {
    double value;
    for (const Word& w : a.at) if (!to_double(text(w), value)) a.flags |= Atom::NO_NUMBER;
}

// Puts the element into the form that the alignment engine expects, taking it from the atom's name where it is missing or plainly wrong.
void Chain::mend_element(Atom& a, const Run& run) {
    const View given = bare(a.element);
    View name = bare(a.name);
    const bool letters = !given.empty() && std::all_of(given.begin(), given.end(), [](char c) { return std::isalpha((unsigned char)c); });
    const bool calcium_by_mistake = name == "CA" && given.size() == 2 && bare(run.comp) != "CA";
    if (letters && !calcium_by_mistake) {
        std::string upper(given);
        for (char& c : upper) c = char(std::toupper((unsigned char)c));
        if (upper != text(a.element)) { a.element = keep(upper); mended = true; }
    } else {
        while (!name.empty() && !std::isalpha((unsigned char)name[0])) name.remove_prefix(1);
        const bool whole_name = name == "SE" || name == bare(run.comp);   // selenium, or an ion
        a.element = name.empty() ? Word("X") : keep(std::string(whole_name ? name : name.substr(0, 1)));
        mended = true;
    }
    a.flags |= faults(a.element);
}

namespace {
bool to_int(View v, int& out) {
    const auto r = std::from_chars(v.data(), v.data() + v.size(), out);
    return r.ec == std::errc() && r.ptr == v.data() + v.size();
}

Word whole_number(uint64_t v) {   // below 10^8
    char text[9] = "        ";
    std::to_chars(text, text + 8, v);
    return Word(load<uint64_t>(text));
}

int32_t scaled(View text, double scale, double most) {
    double v = 0;
    to_double(text, v);
    return int32_t(std::lround(std::clamp(v * scale, -most, most)));
}

// Runs that belong to one residue.
struct Span {
    uint32_t begin, end;
    int32_t first[4];   // the first atom of each role
    bool has(int role) const { return first[role] >= 0; }
    bool backbone() const { return has(Residue::N) && has(Residue::CA) && has(Residue::C) && has(Residue::O); }
};
using Spans = std::vector<Span>;

// A new residue begins wherever the authors' number, the insertion code or the name changes, or, by_labels, label_asym_id or label_seq_id.
Spans residues_of(const Chain& chain, bool by_labels) {
    Spans spans;
    spans.reserve(chain.runs.size());
    for (uint32_t k = 0; k < chain.runs.size(); ++k) {
        const Run &r = chain.runs[k], &before = chain.runs[k ? k - 1 : 0];
        if (!k || r.number != before.number || r.ins != before.ins || r.comp != before.comp || (by_labels && (r.seq != before.seq || r.asym != before.asym))) {
            spans.push_back({k, k + 1, {r.first[0], r.first[1], r.first[2], r.first[3]}});
            continue;
        }
        Span& s = spans.back();
        s.end = k + 1;
        for (int role = 0; role < 4; ++role) if (!s.has(role)) s.first[role] = r.first[role];
    }
    return spans;
}

bool is_water(Word comp) { return comp == "HOH" || comp == "DOD" || comp == "WAT" || comp == "H2O"; }

// Whether two backbone atoms are nearer to each other than "limit" thousandths of an Angstrom.
bool near(const Chain& chain, int32_t first, int32_t second, int64_t limit) {
    const Atom &a = chain.atoms[size_t(first)], &b = chain.atoms[size_t(second)];
    if (a.flags & b.flags & Atom::PLAIN) {
        int64_t whole = 0;
        for (int d = 0; d < 3; ++d) whole += int64_t(a.place[d] - b.place[d]) * (a.place[d] - b.place[d]);
        if (whole != limit * limit) return whole < limit * limit;
    }
    double sum = 0;
    for (int d = 0; d < 3; ++d) { double p = 0, q = 0; to_double(chain.text(a.at[d]), p); to_double(chain.text(b.at[d]), q); sum += (p - q) * (p - q); }
    return std::sqrt(sum) < double(limit) / 1000;
}

bool bonded(const Chain& chain, const Span& a, const Span& b) {
    if (a.has(Residue::C) && b.has(Residue::N)) return near(chain, a.first[Residue::C], b.first[Residue::N], 2000);
    return a.has(Residue::CA) && b.has(Residue::CA) && near(chain, a.first[Residue::CA], b.first[Residue::CA], 4200);
}

bool joined_to_neighbour(const Chain& chain, const Spans& spans, size_t k) {
    return (k && bonded(chain, spans[k - 1], spans[k])) || (k + 1 < spans.size() && bonded(chain, spans[k], spans[k + 1]));
}

// Whether the label items can be used as they are: label_seq_id rises along each polymer and is "." for ligands and water. Many programs write them otherwise.
bool labels_are_sound(const Chain& chain) {
    const Spans spans = residues_of(chain, true);
    struct Asym { int members = 0, seq = 0; const Run* last = nullptr; };
    std::map<uint64_t, Asym> asyms;
    for (const Span& s : spans) ++asyms[chain.runs[s.begin].asym.bits].members;
    for (const Span& s : spans) {
        const Run& r = chain.runs[s.begin];
        if (r.asym.missing() || chain.text(r.asym).size() > NAME_MAX_WIDTH || r.entity.missing() || r.seq.empty()) return false;
        Asym& asym = asyms[r.asym.bits];
        int seq = INT_MIN;
        if (r.seq == ".") { if (r.group == "ATOM" && s.has(Residue::CA)) return false; }
        else if (!to_int(chain.text(r.seq), seq) || seq < 1 || is_water(r.comp) || (r.group == "HETATM" && asym.members == 1)) return false;
        if (const Run* before = asym.last) {
            if (before->entity != r.entity || seq < asym.seq || (seq == INT_MIN) != (asym.seq == INT_MIN)) return false;
            if (seq == asym.seq && seq != INT_MIN && (before->number != r.number || before->ins != r.ins)) return false;
        }
        asym.seq = seq;
        asym.last = &r;
    }
    // A HETATM residue behind the last amino acid that isn't bonded to it is a ligand.
    for (size_t k = spans.size(); k-- > 1;) {
        const Run& r = chain.runs[spans[k].begin];
        if (r.seq == ".") continue;
        return r.group != "HETATM" || joined_to_neighbour(chain, spans, k) || r.letter != 'X';
    }
    return true;
}

// Keeps the residues of the polypeptide and numbers them along the chain, leaving a gap where residues are missing.
void assign_labels(Chain& chain) {
    const Spans spans = residues_of(chain, false);
    const auto has_alt = [&](const Span& s) { return !chain.atoms[chain.runs[s.begin].begin].alt.missing(); };
    const bool any_alt = std::any_of(spans.begin(), spans.end(), has_alt);
    size_t last_amino_acid = 0;
    for (size_t k = 0; k < spans.size(); ++k) if (chain.runs[spans[k].begin].group != "HETATM" && spans[k].has(Residue::CA)) last_amino_acid = k;
    std::map<std::pair<uint64_t, uint64_t>, size_t> place;   // number and insertion code -> last span with them
    std::vector<Run> kept;
    kept.reserve(chain.runs.size());
    const Span* before = nullptr;
    int seq = 0;
    for (size_t k = 0; k < spans.size(); ++k) {
        const Span& s = spans[k];
        const Run& r = chain.runs[s.begin];
        const bool amino_acid = r.group != "HETATM" && (s.has(Residue::CA) || r.letter != 'X');
        const bool modified = s.has(Residue::CA) && r.before_ter && (k < last_amino_acid || r.letter != 'X');
        if (is_water(r.comp) || !(amino_acid || modified || joined_to_neighbour(chain, spans, k))) continue;
        if (any_alt) {
            const auto [at, fresh] = place.try_emplace({r.number.bits, r.ins.bits}, k);
            if (!fresh && at->second + 1 < k && has_alt(s)) continue;   // a second conformation written as a block of its own
            at->second = k;
        }
        int step = 1, from = 0, to = 0;
        if (before) {
            const Run& p = chain.runs[before->begin];
            if (p.number == r.number && p.ins == r.ins) step = 0;   // two residue types at one place
            else if (bonded(chain, *before, s)) step = 1;
            else if (to_int(chain.text(p.number), from) && to_int(chain.text(r.number), to) && to >= from) step = int(std::clamp(long(to) - from, 1L, 1000L));
            else step = 2;
        }
        before = &s;
        seq += step;
        const Word label = seq < 100000000 ? whole_number(uint64_t(seq)) : chain.keep(std::to_string(seq));
        for (uint32_t i = s.begin; i < s.end; ++i) {
            Run& run = kept.emplace_back(chain.runs[i]);
            run.asym = "A"; run.entity = "1"; run.seq = label;
        }
    }
    chain.runs.swap(kept);
}

// Where two residue types share a place and their atoms alternate, puts each type's atoms together. True if the order was changed.
bool group_residue_types(Chain& chain) {
    bool changed = false;
    std::vector<Run>& runs = chain.runs;
    for (auto from = runs.begin(), to = from; from != runs.end(); from = to) {
        while (to != runs.end() && to->number == from->number && to->ins == from->ins && to->asym == from->asym) ++to;
        if (to - from < 3) continue;
        std::map<uint64_t, size_t> rank;   // of each type, by its first atom
        for (auto r = from; r != to; ++r) rank.try_emplace(r->comp.bits, rank.size());
        const auto earlier = [&](const Run& a, const Run& b) { return rank.at(a.comp.bits) < rank.at(b.comp.bits); };
        if (std::is_sorted(from, to, earlier)) continue;
        std::stable_sort(from, to, earlier);
        changed = true;
    }
    return changed;
}

bool is_plddt(const Chain& chain, const Word& b, double& value) { return to_double(chain.text(b), value) && value >= 0 && value <= 100; }

bool one_b_per_residue(const Chain& chain, const Spans& spans) {
    for (const Span& s : spans) {
        const Word b = chain.atoms[chain.runs[s.begin].begin].b;
        if (double value; !is_plddt(chain, b, value)) return false;
        for (uint32_t i = s.begin; i < s.end; ++i) if (!chain.runs[i].one_b || chain.atoms[chain.runs[i].begin].b != b) return false;
    }
    return true;
}

bool b_varies(const Chain& chain) {
    return std::any_of(chain.runs.begin(), chain.runs.end(), [&](const Run& r) { return chain.atoms[r.begin].b != chain.atoms[chain.runs[0].begin].b; });
}

int top_b(const Chain& chain) {
    int top = 0;
    for (const Run& r : chain.runs) top = std::max<int>(top, r.top_b);
    return top;
}

// Gives every atom the pLDDT of its residue's C-alpha, on the scale 0 to 100. False if the B column can't hold pLDDT.
bool spread_plddt(Chain& chain, const Spans& spans) {
    const int top = top_b(chain);
    std::vector<Word> values;
    values.reserve(spans.size());
    for (const Span& s : spans) {
        const Word b = chain.atoms[s.has(Residue::CA) ? size_t(s.first[Residue::CA]) : chain.runs[s.begin].begin].b;
        char text[16] = "        ";
        if (uint32_t whole; hundredths(b, whole)) {
            if (whole > 10000) return false;
            if (top > 1 && b.first() != '0') { values.push_back(b); continue; }
            if (top == 1) whole *= 100;
            char* point = std::to_chars(text, text + 8, whole / 100).ptr;
            point[0] = '.'; point[1] = char('0' + whole / 10 % 10); point[2] = char('0' + whole % 10);
            values.push_back(Word(load<uint64_t>(text)));
        } else if (double value; is_plddt(chain, b, value)) {
            std::snprintf(text, sizeof text, "%.2f", value * (top <= 1 ? 100 : 1));
            values.push_back(chain.keep(text));
        } else {
            return false;
        }
    }
    if (!top) return false;
    for (size_t k = 0; k < spans.size(); ++k)
        for (uint32_t r = spans[k].begin; r < spans[k].end; ++r)
            for (uint32_t i = chain.runs[r].begin; i < chain.runs[r].end; ++i) chain.atoms[i].b = values[k];
    return true;
}

// A number as it is written into a file of ours. Very long numbers would make the rows too long. A plus sign is dropped: mkdssp 4.6.1 refuses
// the file for it, and the alignment engine takes the number for none and so leaves out the residue.
Word as_written(Chain& chain, Word w, Word if_none) {
    double value = 0;
    if (uint32_t whole; hundredths(w, whole)) return w;
    if (!to_double(chain.text(w), value)) return if_none;
    if (w.first() == '+') w = chain.keep(std::string(chain.text(w).substr(1)));
    if (chain.text(w).size() <= 12) return w;
    char text[32];
    std::snprintf(text, sizeof text, "%.3f", std::clamp(value, -1e6, 1e6));
    return chain.keep(text);
}

// Fills in what is missing. After this the atoms can be written.
void complete(Chain& chain) {
    for (Run& r : chain.runs) {
        if (r.group.missing()) r.group = "ATOM";
        Word occ = "1.00", b = "0.00";   // the last ones that are known to be in order
        for (uint32_t i = r.begin; i < r.end; ++i) {
            Atom& a = chain.atoms[i];
            if (a.alt.missing()) a.alt = ".";
            if (a.charge.missing()) a.charge = "?"; else if (a.charge.first() == '+') a.charge = as_written(chain, a.charge, "?");
            if (a.occ != occ) occ = a.occ = as_written(chain, a.occ, "1.00");
            if (a.b != b) b = a.b = as_written(chain, a.b, "0.00");
            if (!(a.flags & Atom::PLAIN)) for (Word& w : a.at) w = as_written(chain, w, w);
        }
    }
}

void copy_loop(const CifFile& f, const Chain& chain, std::string& out) {
    out.reserve(out.size() + 64 * f.items.size() + chain.atoms.size() * (chain.atoms[0].row.size() + 1));
    out += "loop_\n";
    for (View item : f.items) out.append("_atom_site.").append(item).append("\n");
    for (const Atom& a : chain.atoms) out.append(a.row).append("\n");
    out += "#\n";
}

// The authors' residue number as mkdssp gets it. mkdssp 4.6.1 refuses a whole number with a plus sign or beyond 64 bits, so one that is no int
// gives way to label_seq_id, which is one. Nothing reads the number back: the residues of mkdssp's output are found by their label items.
Word number_for_dssp(const Chain& chain, const Run& r) {
    int number;
    return to_int(chain.bare(r.number), number) ? r.number : r.seq;
}

// Appends the atom_site loop in the wwPDB's items, every value in a column of its own: all atoms of the given runs, or, for mkdssp, those of the
// backbone. held: no value has more than eight characters.
template <bool held>
void write_rows(const Chain& chain, const std::vector<const Run*>& runs, bool backbone, bool predicted, std::string& out) {
    uint64_t filled[ITEMS] = {};   // the bits in which any value differs from blanks
    size_t width[ITEMS] = {}, rows = 0;
    const auto measure = [&](Item k, const Word& w) { if (held) filled[k] |= w.bits ^ Word::BLANKS; else width[k] = std::max(width[k], chain.text(w).size()); };
    for (const Run* r : runs) {
        const size_t before = rows;
        for (const Atom *a = &chain.atoms[r->begin], *end = a + (r->end - r->begin); a < end; ++a) {
            if (backbone && a->role == Atom::OTHER) continue;
            ++rows;
            measure(ELEMENT, a->element); measure(NAME, a->name); measure(ALT, a->alt); measure(X, a->at[0]); measure(Y, a->at[1]); measure(Z, a->at[2]);
            measure(OCC, a->occ); measure(B, a->b); measure(CHARGE, a->charge);
        }
        if (rows == before) continue;
        measure(GROUP, r->group); measure(COMP, r->comp); measure(ASYM, r->asym); measure(ENTITY, r->entity); measure(SEQ, r->seq); measure(INS, r->ins);
        measure(AUTH_SEQ, backbone ? number_for_dssp(chain, *r) : r->number);
    }
    if (held) for (size_t k = 0; k < ITEMS; ++k) width[k] = Word(filled[k] ^ Word::BLANKS).held_size();
    if (rows >= 100000000) throw Error("too many atoms");
    width[ID] = whole_number(rows).held_size();
    width[INS] = std::max<size_t>(width[INS], 1);
    width[AUTH_COMP] = width[COMP]; width[CHAIN] = chain.text(chain.id).size(); width[AUTH_NAME] = width[NAME]; width[MODEL] = 1;
    size_t at[ITEMS + 1] = {};
    for (size_t k = 0; k < ITEMS; ++k) at[k + 1] = at[k] + width[k] + 1;
    const size_t tail = predicted ? 3 : 1;
    if (const size_t row = at[ITEMS] + tail; row < ROW_MIN) for (size_t k = 1; k <= ITEMS; ++k) at[k] += ROW_MIN - row;
    const size_t start = out.size(), row = at[ITEMS] + tail;
    out.resize(start + rows * row + 8, ' ');
    char* p = out.data() + start;
    // Eight characters are stored at once; what goes beyond the column is blank, and the next value is stored after it.
    const auto put = [&](Item k, const Word& w) { if (held || w.held()) std::memcpy(p + at[k], &w, 8); else chain.text(w).copy(p + at[k], VALUE_MAX); };
    const Word end = predicted ? Word("1 ? \n") : Word("1 \n");
    Word id = "0";
    uint64_t count = 0, one = 1;   // one: what counts the last digit up
    for (const Run* r : runs) {
        const Word ins = r->ins.missing() ? Word("?") : r->ins, number = backbone ? number_for_dssp(chain, *r) : r->number;
        for (const Atom *a = &chain.atoms[r->begin], *stop = a + (r->end - r->begin); a < stop; ++a) {
            if (backbone && a->role == Atom::OTHER) continue;
            if (++count % 10) id.bits += one; else one <<= 8 * ((id = whole_number(count)).held_size() - 1) - unsigned(__builtin_ctzll(one));
            put(GROUP, r->group); put(ID, id); put(ELEMENT, a->element); put(NAME, a->name); put(ALT, a->alt); put(COMP, r->comp); put(ASYM, r->asym); put(ENTITY, r->entity); put(SEQ, r->seq);
            put(INS, ins); put(X, a->at[0]); put(Y, a->at[1]); put(Z, a->at[2]); put(OCC, a->occ); put(B, a->b); put(CHARGE, a->charge);
            put(AUTH_SEQ, number); put(AUTH_COMP, r->comp); put(CHAIN, chain.id); put(AUTH_NAME, a->name); put(MODEL, end);
            p += row;
        }
    }
    out.resize(start + rows * row);
}

void write_loop(const Chain& chain, const std::vector<const Run*>& runs, bool backbone, bool predicted, std::string& out) {
    out += "loop_\n";
    for (const char* item : ITEM_NAMES) out.append("_atom_site.").append(item).append("\n");
    if (predicted) out.append("_atom_site.").append(MARKER).append("\n");
    (chain.all_held() ? write_rows<true> : write_rows<false>)(chain, runs, backbone, predicted, out);
    out += "#\n";
}

// The distinct words in the order of their texts.
std::vector<Word> sorted(const Chain& chain, std::vector<Word> words) {
    std::sort(words.begin(), words.end(), [](Word a, Word b) { return a.bits < b.bits; });
    words.erase(std::unique(words.begin(), words.end()), words.end());
    std::sort(words.begin(), words.end(), [&](const Word& a, const Word& b) { return chain.text(a) < chain.text(b); });
    return words;
}

// The file for mkdssp: the backbone atoms, which alone decide the secondary structure and the hydrogen bonds, and the categories that describe
// the sequence. mkdssp 4.5.0 lists no residues without pdbx_poly_seq_scheme, and can't write mmCIF without audit_conform.
std::string dssp_input(const Chain& chain, const Spans& spans, View block) {
    std::map<View, std::string> letters;   // by entity
    std::map<View, View> entity_of;        // by label_asym_id
    std::set<uint64_t> peptides;           // a nucleic acid may share the authors' identifier
    std::set<std::array<uint64_t, 3>> seen;
    std::vector<Word> comps, elements;
    std::vector<const Run*> runs;
    std::string sequence, scheme;
    Word asym;
    for (const Span& s : spans) if (const Run& r = chain.runs[s.begin]; s.has(Residue::CA) && r.asym != asym) peptides.insert((asym = r.asym).bits);
    // In one polymer no residue comes twice unless two in a row share their place.
    bool may_repeat = peptides.size() > 1;
    const Run* last = nullptr;
    for (const Span& s : spans) {
        const Run& r = chain.runs[s.begin];
        if (r.seq == "." || (peptides.size() == 1 && r.asym != asym)) continue;
        may_repeat |= last && last->number == r.number && last->ins == r.ins;
        last = &r;
    }
    const auto add = [&](std::string& text, std::initializer_list<Word> words) {
        char line[12 * (VALUE_MAX + 1) + 1], *p = line;
        for (const Word& w : words) {
            if (w.held()) { std::memcpy(p, &w, 8); p += w.held_size(); } else p += chain.text(w).copy(p, VALUE_MAX);
            *p++ = ' ';
        }
        *p++ = '\n';
        text.append(line, p);
    };
    sequence.reserve(20 * spans.size());
    scheme.reserve(60 * spans.size());
    std::string* own = nullptr;
    last = nullptr;
    for (size_t k = 0; k < spans.size(); ++k) {
        const Run& r = chain.runs[spans[k].begin];
        if (r.seq == "." || !peptides.count(r.asym.bits)) continue;
        const auto same_place = [&](size_t other) { const Run& b = chain.runs[spans[other].begin]; return b.seq == r.seq && b.asym == r.asym; };
        const Word hetero = (k && same_place(k - 1)) || (k + 1 < spans.size() && same_place(k + 1)) ? Word("y") : Word("n");
        if (!last || last->asym != r.asym || last->entity != r.entity) { entity_of[chain.text(r.asym)] = chain.text(r.entity); own = nullptr; }
        last = &r;
        comps.push_back(r.comp);
        if (!may_repeat || seen.insert({r.entity.bits, r.seq.bits, r.comp.bits}).second) {
            add(sequence, {r.entity, r.seq, r.comp, hetero});
            if (!own) own = &letters[chain.text(r.entity)];
            *own += r.letter;
        }
        const Word number = number_for_dssp(chain, r);
        add(scheme, {r.asym, r.entity, r.seq, r.comp, r.seq, number, number, r.comp, r.comp, chain.id, r.ins.missing() ? Word(".") : r.ins, hetero});
        for (uint32_t i = spans[k].begin; i < spans[k].end; ++i) runs.push_back(&chain.runs[i]);
    }
    uint32_t common = 0;   // elements of one letter
    for (const Run* r : runs)
        for (uint32_t i = r->begin; i < r->end; ++i) {
            const Atom& a = chain.atoms[i];
            if (a.role == Atom::OTHER) continue;
            const uint64_t letter = a.element.bits - Word("A").bits;
            if (letter >= 26 || !(common >> letter & 1)) elements.push_back(a.element);
            if (letter < 26) common |= 1u << letter;
        }
    std::string out;
    out.reserve(sequence.size() + scheme.size() + 420 * spans.size() + 4000);
    const auto loop = [&](const char* category, std::initializer_list<const char*> items) {
        out += "#\nloop_\n";
        for (const char* item : items) out.append("_").append(category).append(".").append(item).append("\n");
    };
    out.append("data_").append(block).append("\n#\n_entry.id ").append(block).append("\n#\n"
        "_audit_conform.dict_name mmcif_pdbx.dic\n_audit_conform.dict_version 5.397\n"
        "_audit_conform.dict_location http://mmcif.pdb.org/dictionaries/ascii/mmcif_pdbx.dic\n");
    loop("entity", {"id", "type"});
    for (const auto& [entity, text] : letters) out.append(entity).append(" polymer\n");
    loop("entity_poly", {"entity_id", "type", "nstd_linkage", "nstd_monomer", "pdbx_seq_one_letter_code", "pdbx_seq_one_letter_code_can", "pdbx_strand_id"});
    for (const auto& [entity, text] : letters)
        out.append(entity).append(" polypeptide(L) no no\n;").append(text).append("\n;\n;").append(text).append("\n;\n").append(chain.text(chain.id)).append("\n");
    loop("entity_poly_seq", {"entity_id", "num", "mon_id", "hetero"});
    out += sequence;
    loop("struct_asym", {"id", "entity_id"});
    for (const auto& [name, entity] : entity_of) out.append(name).append(" ").append(entity).append("\n");
    loop("pdbx_poly_seq_scheme", {"asym_id", "entity_id", "seq_id", "mon_id", "ndb_seq_num", "pdb_seq_num", "auth_seq_num", "pdb_mon_id",
                                  "auth_mon_id", "pdb_strand_id", "pdb_ins_code", "hetero"});
    out += scheme;
    loop("chem_comp", {"id", "type"});
    for (const Word& c : sorted(chain, std::move(comps))) out.append(chain.text(c)).append(c == "GLY" ? " 'peptide linking'\n" : " 'L-peptide linking'\n");
    loop("atom_type", {"symbol"});
    for (const Word& e : sorted(chain, std::move(elements))) out.append(chain.text(e)).append("\n");
    out += "#\n";
    write_loop(chain, runs, true, false, out);
    return out;
}

// Hands every atom of the polypeptide to take(value, number, first): value(item) gives an item of the row, number is the residue's number in the
// alignment engine's count (all residues of the file, from 1), first tells the first row of a residue. A second residue type at one place is passed over.
template <class F>
void scan_chain(View cif, F take) {
    std::array<View, 5> before;
    uint32_t number = 0;
    bool skip = false;
    CifFile f;
    f.scan(cif, [&](const std::vector<View>& tokens, View) {
        const auto value = [&](Item k) { return f.value(tokens, k, k == AUTH_SEQ ? SEQ : k); };
        const std::array<View, 5> key = {value(ASYM), value(SEQ), f.value(tokens, AUTH_SEQ, AUTH_SEQ), value(INS), value(COMP)};
        const bool first = !number || key != before;
        if (first) {
            skip = key[1] == "." || (number && key[0] == before[0] && key[1] == before[1]);
            before = key;
            ++number;
        }
        if (!skip) take(value, number, first);
    });
}

// The backbone as it is read from the file for the alignment engine. Needed only where odd values don't come back as they were written.
void read_backbone(View cif, CutChain& out) {
    Backbone& chain = out.backbone;
    std::string label;
    const auto close = [&] {
        if (chain.empty()) return;
        if (chain.back().has(Residue::CA)) out.labels.add(label); else chain.pop_back();
    };
    scan_chain(cif, [&](const auto& value, uint32_t number, bool first) {
        if (first) {
            close();
            Residue& r = chain.emplace_back();
            r.number = number;
            label = std::string(unquote(value(AUTH_SEQ))) + std::string(value(INS) == "." || value(INS) == "?" ? View() : unquote(value(INS)));
            r.letter = known(small_word(unquote(value(COMP)))).parent;
        }
        const View name = unquote(value(NAME));
        const int k = name == "N" ? Residue::N : name == "CA" && value(ELEMENT) == "C" ? Residue::CA : name == "C" ? Residue::C : name == "O" ? Residue::O : -1;
        Residue& r = chain.back();
        if (k < 0 || r.has(k)) return;
        r.present |= uint8_t(1 << k);
        for (int d = 0; d < 3; ++d) r.at[k][d] = scaled(value(Item(X + d)), 1000, 1e9);
        if (k == Residue::CA) r.b = uint16_t(std::max(0, scaled(value(B), 100, 65535)));
    });
    close();
}

// Whether a span is a residue of the polypeptide, and not a second type at the place of the one before.
bool counts(const Chain& chain, const Spans& spans, size_t k) {
    const Run &r = chain.runs[spans[k].begin], &before = chain.runs[spans[k ? k - 1 : 0].begin];
    return r.seq != "." && !(k && r.seq == before.seq && r.asym == before.asym);
}

// The same from the atoms themselves.
void take_backbone(const Chain& chain, const Spans& spans, CutChain& out) {
    out.backbone.reserve(spans.size());
    std::string label;
    for (size_t k = 0; k < spans.size(); ++k) {
        const Span& s = spans[k];
        if (!s.has(Residue::CA) || !counts(chain, spans, k)) continue;
        const Run& run = chain.runs[s.begin];
        Residue& r = out.backbone.emplace_back();
        r.number = uint32_t(k + 1);
        r.letter = run.parent;
        for (int role = 0; role < 4; ++role) {
            if (!s.has(role)) continue;
            const Atom& a = chain.atoms[size_t(s.first[role])];
            r.present |= uint8_t(1 << role);
            for (int d = 0; d < 3; ++d) r.at[role][d] = a.flags & Atom::PLAIN ? a.place[d] : scaled(chain.text(a.at[d]), 1000, 1e9);
        }
        const Word& b = chain.atoms[size_t(s.first[Residue::CA])].b;
        uint32_t whole;
        r.b = uint16_t(hundredths(b, whole) ? std::min(whole, 65535u) : uint32_t(std::max(0, scaled(chain.text(b), 100, 65535))));
        if (run.ins.missing()) out.labels.add(chain.bare(run.number));
        else out.labels.add(label.assign(chain.bare(run.number)).append(chain.bare(run.ins)));
    }
}

// Why the chain can't be used, or "". odd: a value wouldn't be read back as it was written.
std::string fault_of(const Chain& chain, bool& odd) {
    const char* const bad_value = "an atom has a value that is too long or holds a control character";
    uint8_t found = chain.faults(chain.id);
    for (const Run& r : chain.runs) {
        if (!r.group.missing() && r.group != "ATOM" && r.group != "HETATM") return "an atom's group is neither ATOM nor HETATM";
        for (const Word& w : {r.comp, r.asym, r.entity, r.seq, r.ins, r.number}) {
            const uint64_t low = (w.bits - Word::BLANKS) & ~w.bits, high = w.bits + Word::ONES;   // top bits: characters below 32; from 127 on
            if (((low | high | w.bits) & Word::TOPS) || quote(w.first())) found |= chain.faults(w);
        }
        if (found & Atom::BAD) return bad_value;
        found |= r.flags & Atom::ODD;
        const bool placed = r.seq != ".";
        for (uint32_t i = r.begin; i < r.end; ++i) {
            const Atom& a = chain.atoms[i];
            if (a.flags & Atom::BAD) return bad_value;
            double value;
            if (placed && a.flags & Atom::NO_NUMBER)
                for (const Word& w : a.at)
                    if (!to_double(chain.text(w), value)) return "the co-ordinate \"" + std::string(chain.text(w)) + "\" of residue " + std::string(chain.text(r.number)) + " is not a number";
            if (placed && r.number.missing()) return "an atom has no residue number";
            if (!(r.flags & (Atom::BAD | Atom::NO_NUMBER))) break;
        }
    }
    odd = found & Atom::ODD;
    return "";
}

// Cuts one chain, which read(chain) fills in. "f" is null for a PDB file.
template <class Read>
void cut_one(Read read, const CifFile* f, View block, bool says_plddt, bool says_solved, Kind kind, int min_length, bool texts, CutFile& out) {
    thread_local Chain chain;
    chain.start(texts);
    read(chain);
    const std::string id(chain.bare(chain.id));
    bool rewrite = group_residue_types(chain) || chain.mended;
    if (!f || !labels_are_sound(chain)) { assign_labels(chain); rewrite = true; }
    Spans spans = residues_of(chain, true);
    int whole = 0, with_ca = 0;
    for (size_t k = 0; k < spans.size(); ++k) {
        if (!counts(chain, spans, k)) continue;
        whole += spans[k].backbone();
        with_ca += spans[k].has(Residue::CA);
    }
    bool odd = false;
    const std::string fault = whole < min_length ? "" : id.size() > NAME_MAX_WIDTH ? "its identifier has more than " + std::to_string(NAME_MAX_WIDTH) + " characters" : fault_of(chain, odd);
    if (odd && !texts) {
        cut_one(read, f, block, says_plddt, says_solved, kind, min_length, true, out);
        out.chains.back().cif.clear();
        out.chains.back().for_dssp.clear();
        return;
    }
    out.protein_chains += with_ca > 0;
    if (whole < min_length) {
        out.lacks_backbone = out.lacks_backbone || with_ca >= min_length;
        if (with_ca >= min_length) out.notes.push_back("chain " + id + " left out: only " + std::to_string(whole) + " of its " + std::to_string(with_ca) + " residues have N, CA, C and O");
        else if (with_ca) out.notes.push_back("chain " + id + " left out: shorter than --min-length (" + count_of(size_t(with_ca), "residue") + ")");
        return;
    }
    if (!fault.empty()) return out.errors.push_back("chain " + id.substr(0, 20) + " left out: " + fault);
    CutChain& c = out.chains.emplace_back();
    c.id = id;
    c.residues = whole;
    c.with_ca = size_t(with_ca);
    c.no_side_chains = chain.atoms.size() + chain.skipped <= 5 * c.with_ca + 1;   // N, CA, C, O, CB, and OXT at the end
    const bool marked_like_a_model = f && f->marker && one_b_per_residue(chain, spans);
    c.predicted = kind == Kind::predicted || (kind == Kind::automatic && (says_plddt || (marked_like_a_model && !says_solved)));
    if (kind == Kind::automatic && !c.predicted && !says_solved && one_b_per_residue(chain, spans) && b_varies(chain)) out.may_be_model = true;
    rewrite = rewrite || f->marker != c.predicted || (c.predicted && (!marked_like_a_model || top_b(chain) <= 1)) || !chain.can_copy;
    if (rewrite) {
        const auto unplaced = std::remove_if(chain.runs.begin(), chain.runs.end(), [](const Run& r) { return r.seq == "."; });
        if (unplaced != chain.runs.end()) { chain.runs.erase(unplaced, chain.runs.end()); spans = residues_of(chain, true); }
        if (c.predicted && !spread_plddt(chain, spans)) {
            c.predicted = false;
            out.notes.push_back("chain " + id + ": the B column holds no pLDDT values, so the pLDDT filter won't act on it");
        }
        complete(chain);
    }
    if (!rewrite || !odd) take_backbone(chain, spans, c);
    if (!texts) return;
    c.cif.reserve(2000 + 100 * chain.atoms.size());
    c.cif.append("data_").append(block).append("\n#\n");
    if (rewrite) {
        std::vector<const Run*> runs;
        for (const Run& r : chain.runs) runs.push_back(&r);
        write_loop(chain, runs, false, c.predicted, c.cif);
        if (odd) try { read_backbone(c.cif, c); } catch (const Error&) { c.backbone.clear(); }
    } else {
        copy_loop(*f, chain, c.cif);
        complete(chain);
    }
    c.for_dssp = dssp_input(chain, spans, block);
}
}  // namespace

void Labels::add(std::string_view label) {
    char text[24];
    const bool follows = label == View(text, size_t(std::to_chars(text, text + sizeof text, int64_t(expected_)).ptr - text));
    if (!follows) expected_ = uint64_t(std::atol(std::string(label).c_str()));
    if (!follows && !label.empty()) listed.push_back({count_, std::string(label)});
    ++expected_;
    ++count_;
}

std::string Labels::operator[](size_t residue) const {
    const auto after = std::upper_bound(listed.begin(), listed.end(), residue, [](size_t k, const Listed& l) { return k < l.residue; });
    if (after == listed.begin()) return std::to_string(residue + 1);
    const Listed& last = after[-1];
    return last.residue == residue ? last.text : std::to_string(int64_t(uint64_t(std::atol(last.text.c_str())) + (residue - last.residue)));
}

CutFile cut_chains(std::string_view text, Kind kind, int min_length, bool texts, std::string_view only) {
    if (starts_with(text, "\xEF\xBB\xBF")) text.remove_prefix(3);   // byte order mark
    if (trim(text).empty()) throw Error("the file is empty");
    bool is_cif = false;
    Lines lines{text};
    for (View line; lines.next(line);) {
        const View word = trim(line);
        if (word.empty() || word[0] == '#') continue;
        is_cif = word.size() >= 5 && strncasecmp(word.data(), "data_", 5) == 0;
        break;
    }
    CutFile out;
    if (is_cif) {
        CifFile f;
        const std::vector<CifFile::Part> parts = f.first_model(text);
        out.more_models = f.more_models;
        if (f.ruled && !f.closed) out.ends_early = "the atom table has no closing # line, so the file may be cut short; it was read as far as it goes";
        for (const CifFile::Part& part : parts)
            if (only.empty() || unquote(part.id) == only)
                cut_one([&](Chain& chain) { f.read(part, chain); }, &f, f.block.empty() ? View("model") : f.block, f.plddt && !f.solved, f.solved, kind, min_length, texts, out);
    } else {
        const PdbFile f(text);
        out.more_models = f.more_models;
        if (f.more_after_end) out.notes.push_back("the atoms after the first END record were not read");
        const bool plain_code = f.code.size() == 4 && std::all_of(f.code.begin(), f.code.end(), [](char c) { return std::isalnum((unsigned char)c); });
        if (!f.closed) out.ends_early = "has no END record. Some programs write none, but the file may be cut short; it was read as far as it goes";
        for (size_t k = 0; k < f.size(); ++k) {
            if (!only.empty() && f.id(k) != only) continue;
            const size_t before = out.chains.size();
            cut_one([&](Chain& chain) { f.read(k, chain); }, nullptr, plain_code ? f.code : View("model"), f.plddt, f.solved, kind, min_length, texts, out);
            if (out.chains.size() > before && f.named_by_us(k) && f.size() > 1)
                out.notes.push_back("a chain whose identifier is blank or used twice is called " + out.chains.back().id);
        }
    }
    return out;
}

std::string title_of(std::string_view text, std::string_view chain) {
    std::string title = text.find("\n_atom_site.") != View::npos ? cif_title(text, chain) : pdb_title(text, chain);
    for (char& c : title) if (is_control(c)) c = ' '; else if ((unsigned char)c > 127) c = '?';
    return std::string(trim(title));
}

std::vector<PlainAtom> read_atoms(std::string_view cif) {
    std::vector<PlainAtom> out;
    std::set<View> names;   // of the residue
    scan_chain(cif, [&](const auto& value, uint32_t, bool first) {
        if (first) names.clear();
        const View name = unquote(value(NAME)), element = value(ELEMENT), insertion = value(INS);
        if (element == "H" || element == "D" || !names.insert(name).second) return;   // or a second place of the same atom
        PlainAtom& a = out.emplace_back();
        a.name = name; a.element = element; a.residue = unquote(value(COMP)); a.number = unquote(value(AUTH_SEQ));
        a.insertion = insertion.empty() || insertion == "." || insertion == "?" ? ' ' : *unquote(insertion).data();
        a.hetero = value(GROUP) == "HETATM";
        for (int d = 0; d < 3; ++d) to_double(value(Item(X + d)), a.at[d]);
        to_double(value(B), a.b);
    });
    return out;
}

std::string_view dssp_head(std::string_view output, int& residues) {
    residues = 0;
    const size_t summary = output.find("\n_dssp_struct_summary."), pairs = output.find("\n_dssp_struct_bridge_pairs.");
    if (summary == View::npos || pairs == View::npos) return {};
    Lines lines{output, summary + 1};
    for (View line; lines.next(line) && !starts_with(line, "#");) residues += !starts_with(line, "_");
    // The alignment engine doesn't read the copy of the atoms that mkdssp appends.
    const size_t atoms = output.find("\nloop_\n_atom_site.");
    const size_t ladder = output.find("\n_dssp_struct_ladder.");
    const bool atoms_last = atoms != View::npos && atoms > summary && atoms > pairs && (ladder == View::npos || atoms > ladder);
    return atoms_last ? output.substr(0, atoms + 1) : output;
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Writes made-up protein chains for the self-test: families of helices and hairpins whose members differ by noise, other letters and cut ends.
// Call: make_chains FOLDER. Uses the four basic operations and square roots alone, so that every machine writes the same files.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
using V = std::array<double, 3>;
V operator+(V a, V b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
V operator-(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V operator*(double f, V a) { return {f * a[0], f * a[1], f * a[2]}; }
V cross(V a, V b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
double length(V a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }
V unit(V a) { return (1 / length(a)) * a; }

double sine(double degrees) {
    while (degrees > 180) degrees -= 360;
    while (degrees < -180) degrees += 360;
    const double x = degrees * 3.14159265358979323846 / 180;
    double term = x, sum = x;
    for (int k = 1; k < 16; ++k) { term *= -x * x / ((2 * k) * (2 * k + 1)); sum += term; }
    return sum;
}
double cosine(double degrees) { return sine(degrees + 90); }

struct Random {
    uint64_t state;
    uint32_t below(uint32_t n) { state = state * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(state >> 33) % n; }
    double around(double width) { return width * (below(2001) / 1000.0 - 1); }
};

// The atom bonded to c at this distance, with the angle b-c-d and the torsion a-b-c-d.
V place(V a, V b, V c, double bond, double angle, double torsion) {
    const V along = unit(c - b), normal = unit(cross(b - a, along)), side = cross(normal, along);
    return c + (-bond * cosine(angle)) * along + (bond * sine(angle) * cosine(torsion)) * side + (bond * sine(angle) * sine(torsion)) * normal;
}

struct Angles { double phi, psi; };
struct Residue { V n, ca, c, o, cb; };

std::vector<Residue> build(const std::vector<Angles>& angles) {
    std::vector<Residue> chain;
    for (size_t k = 0; k < angles.size(); ++k) {
        Residue r;
        if (!k) {
            r.n = {0, 0, 0}; r.ca = {1.458, 0, 0}; r.c = place({0, 1, 0}, r.n, r.ca, 1.525, 111, angles[k].phi);
        } else {
            const Residue& p = chain.back();
            r.n = place(p.n, p.ca, p.c, 1.329, 116.2, angles[k - 1].psi);
            r.ca = place(p.ca, p.c, r.n, 1.458, 121.7, 180);
            r.c = place(p.c, r.n, r.ca, 1.525, 111, angles[k].phi);
        }
        r.o = place(r.n, r.ca, r.c, 1.231, 120.5, angles[k].psi + 180);
        r.cb = place(r.c, r.n, r.ca, 1.53, 110.5, -122.5);
        chain.push_back(r);
    }
    return chain;
}

// Contacts of the residues from "from" on with those before; negative if atoms clash.
int contacts(const std::vector<Residue>& chain, size_t from) {
    int count = 0;
    for (size_t j = from; j < chain.size(); ++j)
        for (size_t i = 0; i < from && i + 3 < j; ++i) {
            const double d = length(chain[i].ca - chain[j].ca);
            if (d < 4.5) return -1;
            count += d < 10;
        }
    return count;
}

// A fold: each helix or hairpin is joined on by the loop, of many tried, that packs it best.
std::vector<Angles> fold(Random& random, int elements) {
    const Angles HELIX{-63, -42}, STRAND{-120, 120}, LOOP[] = {{-63, -42}, {-118, 135}, {-70, 145}, {-90, 0}, {60, 35}, {85, 5}};
    std::vector<Angles> angles;
    for (int e = 0; e < elements; ++e) {
        std::vector<Angles> element;
        if (random.below(3)) {
            element.assign(12 + random.below(8), HELIX);
        } else {
            const size_t arm = 5 + random.below(3);
            element.assign(arm, STRAND);
            element.insert(element.end(), {{60, -120}, {-100, 20}});
            element.insert(element.end(), arm, STRAND);
        }
        std::vector<Angles> best;
        int most = -1;
        for (int attempt = 0; attempt < 400; ++attempt) {
            std::vector<Angles> trial = angles;
            for (uint32_t k = e ? 3 + random.below(3) : 0; k; --k) trial.push_back(LOOP[random.below(6)]);
            trial.insert(trial.end(), element.begin(), element.end());
            if (const int count = contacts(build(trial), angles.size()); count > most) { most = count; best = trial; }
        }
        if (most < 0) return fold(random, elements);   // a dead end
        angles = best;
    }
    return angles;
}

enum Form { SOLVED_PDB, MODEL_PDB, SOLVED_CIF };

void write(const std::string& path, const std::vector<Residue>& chain, const std::vector<int>& letters, size_t loose, Form form) {
    static const char* const NAMES[] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) { std::perror(path.c_str()); std::exit(1); }
    if (form == MODEL_PDB) std::fputs("TITLE     MADE-UP CHAIN IN THE FORM OF AN ALPHAFOLD PREDICTION\n", f);
    if (form == SOLVED_CIF) {
        std::fputs("data_made\nloop_\n", f);
        for (const char* item : {"group_PDB", "id", "type_symbol", "label_atom_id", "label_comp_id", "label_asym_id", "auth_seq_id", "Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv"})
            std::fprintf(f, "_atom_site.%s\n", item);
    }
    int serial = 0;
    for (size_t k = 0; k < chain.size(); ++k) {
        const Residue& r = chain[k];
        const double b = form != MODEL_PDB ? 20.0 + double(k % 7) : k + loose >= chain.size() ? 30.0 + double(k % 5) : 90.0 + double(k % 5);
        const std::pair<const char*, V> atoms[] = {{"N", r.n}, {"CA", r.ca}, {"C", r.c}, {"O", r.o}, {"CB", r.cb}};
        for (const auto& [name, at] : atoms) {
            if (name[1] == 'B' && letters[k] == 7) continue;
            if (form == SOLVED_CIF) std::fprintf(f, "ATOM %d %c %s %s A %zu %.3f %.3f %.3f %.2f\n", ++serial, name[0], name, NAMES[letters[k]], k + 5, at[0], at[1], at[2], b);
            else std::fprintf(f, "ATOM  %5d  %-3s %s A%4zu    %8.3f%8.3f%8.3f  1.00%6.2f           %c\n", ++serial, name, NAMES[letters[k]], k + 1, at[0], at[1], at[2], b, name[0]);
        }
    }
    if (form != SOLVED_CIF) std::fputs("TER\nEND\n", f);
    std::fclose(f);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fputs("call: make_chains FOLDER\n", stderr); return 2; }
    Random random{20240229};
    for (int family = 0; family < 6; ++family) {
        const std::vector<Angles> ideal = fold(random, 4 + family % 4);
        std::vector<int> letters;
        for (size_t k = 0; k < ideal.size(); ++k) letters.push_back(int(random.below(20)));
        for (int member = 0; member < 4; ++member) {
            const Form form = Form(member % 3);
            std::vector<Angles> angles(ideal.begin() + 2 * member, ideal.end());
            std::vector<int> own(letters.begin() + 2 * member, letters.end());
            for (Angles& a : angles) { a.phi += random.around(1.5); a.psi += random.around(1.5); }
            for (int& letter : own) if (random.below(2)) letter = int(random.below(20));
            const size_t loose = form == MODEL_PDB ? 40 : 0;   // a tail of low confidence
            for (size_t k = 0; k < loose; ++k) { angles.push_back({-75 + random.around(15), 145 + random.around(15)}); own.push_back(int(random.below(20))); }
            write(std::string(argv[1]) + "/fold" + char('A' + family) + char('1' + member) + (form == SOLVED_CIF ? ".cif" : ".pdb"), build(angles), own, loose, form);
        }
    }
}

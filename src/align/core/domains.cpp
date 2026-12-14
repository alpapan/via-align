// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Domain parser: splits a chain recursively into two compact parts at a time and decides which splits are accepted. A
// sparse residue contact matrix is bisected along its leading non-trivial eigenvector, found by a Lanczos iteration.
// All working buffers live in the caller's DomainScratch, so one scratch object must not be shared between threads.

#include "domains.hpp"
#include "options.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace {

// Sturm count: number of eigenvalues below lambda of the symmetric tridiagonal matrix with diagonal al[0..m) and
// off-diagonal be[0..m-1).
// References: Lanczos iteration, C. Lanczos, J. Res. Nat. Bur. Stand. 45 (1950) 255; G. H. Golub and C. F. Van Loan,
// Matrix Computations. Eigenvalues of the tridiagonal matrix by Sturm bisection (W. Givens, 1954), its eigenvector by
// inverse iteration (H. Wielandt, 1944).
int sturm_below(int m, const double* al, const double* be, double lambda) {
    int count = 0;
    double q = al[0] - lambda;
    if (q < 0) ++count;
    for (int i = 1; i < m; ++i) {
        if (q == 0) q = 1e-300;  // avoids division by zero
        q = al[i] - lambda - be[i - 1] * be[i - 1] / q;
        if (q < 0) ++count;
    }
    return count;
}

// Largest (top) or smallest eigenvalue of the tridiagonal matrix, by bisection on the Sturm count. The starting bracket
// comes from Gershgorin discs.
double extreme_eigenvalue(int m, const double* al, const double* be, bool top) {
    double lo = al[0], hi = al[0];
    for (int i = 0; i < m; ++i) {
        double rad = (i > 0 ? std::fabs(be[i - 1]) : 0) + (i + 1 < m ? std::fabs(be[i]) : 0);
        lo = std::min(lo, al[i] - rad);
        hi = std::max(hi, al[i] + rad);
    }
    double pad = 1e-12 * (std::fabs(lo) + std::fabs(hi) + 1);
    lo -= pad;
    hi += pad;
    const int want = top ? m : 1;  // Sturm count reached just above the wanted eigenvalue
    for (int it = 0; it < 200 && hi - lo > 1e-15 * (std::fabs(lo) + std::fabs(hi)); ++it) {
        double mid = 0.5 * (lo + hi);
        if (sturm_below(m, al, be, mid) >= want) hi = mid;
        else lo = mid;
    }
    return 0.5 * (lo + hi);
}

// Unit eigenvector of the tridiagonal matrix for the eigenvalue theta, by three rounds of inverse iteration. The result
// is left in s.s.
void tridiagonal_vector(int m, const double* al, const double* be, double theta, DomainScratch& s) {
    auto &u0 = s.t0, &u1 = s.t1, &u2 = s.t2, &b = s.rhs, &v = s.s;
    u0.resize(m);
    u1.resize(m);
    u2.resize(m);
    b.resize(m);
    v.assign(m, 1.0);
    // Uneven start vector, so that it is unlikely to be orthogonal to the wanted eigenvector.
    for (int i = 0; i < m; ++i) v[i] = 1.0 + 0.01 * (i % 7);
    const double tiny = 1e-300;
    for (int round = 0; round < 3; ++round) {
        b = v;
        // Gaussian elimination with row pivoting; u0, u1, u2 hold the three upper diagonals that pivoting can fill. p
        // and q are the diagonal entry and the entry to its right in the row being eliminated.
        double p = al[0] - theta, q = m > 1 ? be[0] : 0;
        for (int i = 0; i + 1 < m; ++i) {
            double sub = be[i], d = al[i + 1] - theta, e = i + 2 < m ? be[i + 1] : 0;
            if (std::fabs(sub) > std::fabs(p)) {
                u0[i] = sub;
                u1[i] = d;
                u2[i] = e;
                double f = p / sub;
                std::swap(b[i], b[i + 1]);
                b[i + 1] -= f * b[i];
                p = q - f * d;
                q = -f * e;
            } else {
                if (p == 0) p = tiny;
                u0[i] = p;
                u1[i] = q;
                u2[i] = 0;
                double f = sub / p;
                b[i + 1] -= f * b[i];
                p = d - f * q;
                q = e;
            }
        }
        // The shifted matrix is nearly singular by design; a tiny last pivot is clamped, not treated as an error.
        if (std::fabs(p) < 1e-290) p = 1e-290;
        u0[m - 1] = p;
        u1[m - 1] = 0;
        u2[m - 1] = 0;
        double big = 0;
        // Back substitution. The solved part and the remaining right-hand side are scaled down together to prevent
        // overflow.
        for (int i = m - 1; i >= 0; --i) {
            double t = b[i];
            if (i + 1 < m) t -= u1[i] * v[i + 1];
            if (i + 2 < m) t -= u2[i] * v[i + 2];
            v[i] = t / u0[i];
            if (!std::isfinite(v[i])) v[i] = 0;
            big = std::max(big, std::fabs(v[i]));
            if (big > 1e200) {
                for (int k = i; k < m; ++k) v[k] *= 1e-200;
                for (int k = 0; k < i; ++k) b[k] *= 1e-200;
                big *= 1e-200;
            }
        }
        double norm = 0;
        for (int i = 0; i < m; ++i) norm += v[i] * v[i];
        norm = std::sqrt(norm);
        if (norm == 0) {
            v.assign(m, 0.0);
            v[0] = 1;
            norm = 1;
        }
        for (int i = 0; i < m; ++i) v[i] /= norm;
    }
}

// Lanczos iteration on D^-1/2 A D^-1/2, where A is the symmetric matrix in row-pointer form (ptr, col, a off the
// diagonal) plus diag, and D holds its row sums. Every row sum must be positive and the matrix connected (see
// scores_of_pieces). Returns the leading eigenvalue after the trivial one and fills x with its vector scaled by D^-1/2;
// the eigenvalue of largest magnitude wins, either sign.
double first_nontrivial(int n, const int32_t* ptr, const int32_t* col, const double* a, const double* diag,
                        DomainScratch& s, std::vector<double>& x) {
    x.assign(n, 0.0);
    if (n < 2) return 0;
    auto &r = s.r, &y0 = s.y0, &V = s.V, &al = s.alpha, &be = s.beta, &w = s.w;
    r.resize(n);
    y0.resize(n);
    w.resize(n);
    double total = 0;
    // y0 becomes the trivial eigenvector (square roots of the row sums, normalised); r holds D^-1/2.
    for (int i = 0; i < n; ++i) {
        double t = diag[i];
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) t += a[k];
        total += t;
        y0[i] = std::sqrt(t);
        r[i] = 1.0 / y0[i];
    }
    {
        double t = 1.0 / std::sqrt(total);
        for (int i = 0; i < n; ++i) y0[i] *= t;
    }

    // References: C. C. Paige, J. Inst. Math. Appl. 10 (1972) 373 and 18 (1976) 341 (the extreme pairs stay good though
    // orthogonality is lost); J. K. Cullum and R. A. Willoughby, Lanczos Algorithms for Large Symmetric Eigenvalue
    // Computations (1985).
    const int mmax = 1500;  // most Lanczos steps per restart
    // Only four vectors are stored: the start, the previous and current Lanczos vectors, and the accumulated result.
    // There is no reorthogonalisation against earlier Lanczos vectors; the extreme eigenpairs stay accurate without it.
    V.resize(size_t(4) * n);
    al.resize(mmax);
    be.resize(mmax);
    double *start = V.data(), *vp = start + n, *vc = vp + n, *sum = vc + n;
    // Fixed seed, so results are reproducible. The start entries are uniform in [-0.5, 0.5).
    std::mt19937_64 rng(20261107);
    for (int i = 0; i < n; ++i) start[i] = double(rng() >> 11) * (1.0 / 9007199254740992.0) - 0.5;
    // Removes the component along the trivial eigenvector.
    auto clean = [&](double* v) {
        double c = 0;
        for (int i = 0; i < n; ++i) c += y0[i] * v[i];
        for (int i = 0; i < n; ++i) v[i] -= c * y0[i];
    };

    // out = D^-1/2 A D^-1/2 v.
    auto times = [&](const double* v, double* out) {
        for (int i = 0; i < n; ++i) {
            double t = diag[i] * r[i] * v[i];
            for (int k = ptr[i]; k < ptr[i + 1]; ++k) t += a[k] * r[col[k]] * v[col[k]];
            out[i] = t * r[i];
        }
    };
    double theta = 0;
    bool watch_low = false;  // the negative end of the spectrum may win
    for (int restart = 0; restart < 40; ++restart) {
        clean(start);
        double norm = 0;
        for (int i = 0; i < n; ++i) norm += start[i] * start[i];
        norm = std::sqrt(norm);
        if (norm < 1e-300) {
            for (int i = 0; i < n; ++i) start[i] = double(rng() >> 11) * (1.0 / 9007199254740992.0) - 0.5;
            continue;
        }
        for (int i = 0; i < n; ++i) start[i] /= norm;
        int m = 0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < n; ++i) {
                vc[i] = start[i];
                vp[i] = 0;
                sum[i] = 0;
            }
            const int steps = pass ? m : mmax;
            int next_check = 8;
            for (int j = 0; j < steps; ++j) {
                if (pass) {
                    double c = s.s[j];
                    for (int i = 0; i < n; ++i) sum[i] += c * vc[i];
                    if (j + 1 == steps) break;
                }
                times(vc, w.data());
                double aj = 0;
                for (int i = 0; i < n; ++i) aj += vc[i] * w[i];
                double bp = j ? be[j - 1] : 0;
                for (int i = 0; i < n; ++i) w[i] -= aj * vc[i] + bp * vp[i];
                // Rounding lets the trivial eigenvector creep back in, so it is removed at every step.
                clean(w.data());
                double bj = 0;
                for (int i = 0; i < n; ++i) bj += w[i] * w[i];
                bj = std::sqrt(bj);
                if (!pass) {
                    al[j] = aj;
                    be[j] = bj;
                    m = j + 1;
                    bool last = m == mmax || bj < 1e-12;
                    // Convergence is checked only at growing intervals, because each check costs a bisection and an
                    // inverse iteration.
                    if (last || m == next_check) {
                        next_check += std::max(4, m / 8);
                        theta = extreme_eigenvalue(m, al.data(), be.data(), true);
                        if (watch_low) {
                            double low = extreme_eigenvalue(m, al.data(), be.data(), false);
                            if (-low > theta) theta = low;
                        }
                        tridiagonal_vector(m, al.data(), be.data(), theta, s);
                        // bj times the last component of the tridiagonal eigenvector is the residual norm of the
                        // current estimate.
                        bool done = last || bj * std::fabs(s.s[m - 1]) < 1e-9;
                        // Before stopping, check whether the lowest eigenvalue, with its error bound, could exceed
                        // theta in magnitude; if so, keep iterating and track both ends.
                        if (done && !watch_low) {
                            double low = extreme_eigenvalue(m, al.data(), be.data(), false);
                            tridiagonal_vector(m, al.data(), be.data(), low, s);
                            if (-low + bj * std::fabs(s.s[m - 1]) > theta) {
                                watch_low = true;
                                done = last;
                                if (-low > theta) theta = low;
                            }
                            tridiagonal_vector(m, al.data(), be.data(), theta, s);
                        }
                        if (done) break;
                    }
                }
                for (int i = 0; i < n; ++i) {
                    vp[i] = vc[i];
                    vc[i] = w[i] / bj;
                }
            }
        }
        clean(sum);
        double len = 0;
        for (int i = 0; i < n; ++i) len += sum[i] * sum[i];
        len = std::sqrt(len);
        if (len > 0)
            for (int i = 0; i < n; ++i) sum[i] /= len;
        // True residual of the assembled vector; if it is too large, restart from this vector.
        times(sum, w.data());
        double res = 0;
        for (int i = 0; i < n; ++i) {
            double t = w[i] - theta * sum[i];
            res += t * t;
        }
        for (int i = 0; i < n; ++i) w[i] = sum[i];
        if (std::sqrt(res) < 1e-8) break;
        for (int i = 0; i < n; ++i) start[i] = sum[i];
    }
    for (int i = 0; i < n; ++i) x[i] = w[i] * r[i];
    return theta;
}

// Deuterium counts as hydrogen; only the element symbol is tested.
bool is_hydrogen(const Atom& a) {
    std::string_view e = a.element.view();
    return e.size() == 1 && (e[0] == 'H' || e[0] == 'D' || e[0] == 'h' || e[0] == 'd');
}

// Collects the non-hydrogen atoms of each residue into s.xyz, with s.atom_ptr and s.natoms as the index. Atoms of one
// residue with the same name are alternate locations; the first is kept.
void gather_atoms(const Chain& c, DomainScratch& s) {
    const int L = int(c.sites.size());
    s.xyz.clear();
    s.atom_ptr.assign(L + 1, 0);
    s.natoms.assign(L, 0);
    std::vector<int32_t>& pick = s.order;  // atom indices kept for the current residue
    for (int i = 0; i < L; ++i) {
        const Site& t = c.sites[i];
        pick.clear();
        for (int k = t.atom_beg; k < t.atom_end; ++k) {
            const Atom& a = c.atoms[k];
            if (is_hydrogen(a)) continue;
            int same = -1;
            for (size_t q = 0; q < pick.size(); ++q)
                if (c.atoms[pick[q]].name == a.name) {
                    same = int(q);
                    break;
                }
            if (same < 0) pick.push_back(k);
        }
        for (int k : pick) {
            // Coordinates are stored as integers in units of 0.001 A, so distance comparisons at the limit are exact.
            s.xyz.push_back(int32_t(std::lround(double(c.atoms[k].x) * 1000)));
            s.xyz.push_back(int32_t(std::lround(double(c.atoms[k].y) * 1000)));
            s.xyz.push_back(int32_t(std::lround(double(c.atoms[k].z) * 1000)));
        }
        s.natoms[i] = int(pick.size());
        s.atom_ptr[i + 1] = s.atom_ptr[i] + int(pick.size());
    }
}

// Number of atom pairs between residues i and j within o.d_c. With i == j each pair inside the residue is counted once.
int count_contacts(const DomainScratch& s, const DomainOptions& o, int i, int j) {
    const int64_t dc = std::llround(o.d_c * 1000);
    // Squared limit in integer units.
    const int64_t lim = dc * dc;
    int n = 0;
    for (int p = s.atom_ptr[i]; p < s.atom_ptr[i + 1]; ++p) {
        const int32_t* a = &s.xyz[size_t(p) * 3];
        for (int q = (i == j ? p + 1 : s.atom_ptr[j]); q < s.atom_ptr[j + 1]; ++q) {
            const int32_t* b = &s.xyz[size_t(q) * 3];
            const int64_t dx = int64_t(a[0]) - b[0], dy = int64_t(a[1]) - b[1], dz = int64_t(a[2]) - b[2],
                          d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > lim) continue;
            ++n;
        }
    }
    return n;
}

// Whether a hydrogen bond between these two residues counts as a beta-sheet bond: both have DSSP state E or B.
bool in_sheet(const DsspRow& a, const DsspRow& b) {
    return (a.secondary_structure == 'E' || a.secondary_structure == 'B') &&
           (b.secondary_structure == 'E' || b.secondary_structure == 'B');
}

// Sets s.brk[i] = 1 where the chain is broken between residues i-1 and i: C-alpha distance above o.d_gap, or a change
// of asym id.
void find_breaks(const Chain& c, const DomainOptions& o, DomainScratch& s) {
    const int L = int(c.sites.size());
    s.brk.assign(L + 1, 0);
    for (int i = 1; i < L; ++i) {
        const Site &a = c.sites[i - 1], &b = c.sites[i];
        double dx = a.ca[0] - b.ca[0], dy = a.ca[1] - b.ca[1], dz = a.ca[2] - b.ca[2];
        if (dx * dx + dy * dy + dz * dz > o.d_gap * o.d_gap || a.asym != b.asym) s.brk[i] = 1;
    }
}

// Builds the residue contact matrix of the whole chain: s.diag plus the symmetric off-diagonal entries in s.row_ptr and
// s.entries. An entry is the atom contact count plus o.w_H per counted hydrogen bond.
void build_matrix(const Chain& c, const DomainOptions& o, DomainScratch& s) {
    const int L = int(c.sites.size());
    gather_atoms(c, s);
    find_breaks(c, o, s);
    // Bounding sphere per residue: centre x, y, z and radius in A, used to skip distant residue pairs.
    s.centre.assign(size_t(L) * 4, 0.f);
    for (int i = 0; i < L; ++i) {
        int n = s.natoms[i];
        if (!n) continue;
        double m[3] = {0, 0, 0};
        for (int p = s.atom_ptr[i]; p < s.atom_ptr[i + 1]; ++p)
            for (int k = 0; k < 3; ++k) m[k] += s.xyz[size_t(p) * 3 + k] * 0.001;
        for (int k = 0; k < 3; ++k) m[k] /= n;
        double far = 0;  // largest squared atom distance from the centre
        for (int p = s.atom_ptr[i]; p < s.atom_ptr[i + 1]; ++p) {
            double d = 0;
            for (int k = 0; k < 3; ++k) {
                double t = s.xyz[size_t(p) * 3 + k] * 0.001 - m[k];
                d += t * t;
            }
            far = std::max(far, d);
        }
        for (int k = 0; k < 3; ++k) s.centre[size_t(i) * 4 + k] = float(m[k]);
        s.centre[size_t(i) * 4 + 3] = float(std::sqrt(far) + 1e-3);  // small margin covers float rounding
    }
    s.triples.clear();
    s.diag.assign(L, 0.0);
    // Diagonal values and atom contacts for every residue pair whose spheres come within o.d_c.
    for (int i = 0; i < L; ++i) {
        if (!s.natoms[i]) continue;
        const float* a = &s.centre[size_t(i) * 4];
        s.diag[i] = count_contacts(s, o, i, i);
        for (int j = i + 1; j < L; ++j) {
            if (!s.natoms[j]) continue;
            const float* b = &s.centre[size_t(j) * 4];
            double reach = double(a[3]) + b[3] + o.d_c, dx = double(a[0]) - b[0], dy = double(a[1]) - b[1],
                   dz = double(a[2]) - b[2];
            if (dx * dx + dy * dy + dz * dz > reach * reach) continue;
            int n = count_contacts(s, o, i, j);
            if (n) s.triples.push_back({i, j, float(n), 0});
        }
    }
    s.bonds.clear();
    // Hydrogen bonds with energy below o.bond_limit, as keys with the N-H donor residue in the high and the acceptor
    // residue in the low 32 bits. A bond listed in the rows of both residues gives the same key, so duplicates drop out
    // below.
    for (const DsspRow& row : c.dssp) {
        if (row.site < 0) continue;
        const Bond* four[4] = {&row.acceptor_1, &row.acceptor_2, &row.donor_1, &row.donor_2};
        for (int k = 0; k < 4; ++k) {
            const Bond& b = *four[k];
            if (b.partner < 0 || !(b.energy < o.bond_limit)) continue;
            int other = c.dssp[b.partner].site;
            if (other < 0 || other == row.site) continue;
            // k < 2: the row's residue donates N-H to its acceptor.
            int64_t giver = k < 2 ? row.site : other, taker = k < 2 ? other : row.site;
            s.bonds.push_back((giver << 32) | taker);
        }
    }
    std::sort(s.bonds.begin(), s.bonds.end());
    s.bonds.erase(std::unique(s.bonds.begin(), s.bonds.end()), s.bonds.end());
    // Each bond becomes a triple without contacts; it is merged with the contact triple of the same residue pair below.
    for (int64_t key : s.bonds) {
        int g = int(key >> 32), t = int(key & 0xffffffff), i = std::min(g, t), j = std::max(g, t);
        bool sheet = in_sheet(c.dssp[c.sites[i].dssp], c.dssp[c.sites[j].dssp]);
        s.triples.push_back({i, j, 0.f, uint8_t(sheet)});
    }
    std::sort(s.triples.begin(), s.triples.end(), [](const DomainScratch::Triple& a, const DomainScratch::Triple& b) {
        return a.i != b.i ? a.i < b.i : a.j < b.j;
    });
    size_t out = 0;
    // Merge sorted triples of the same pair (i, j) in place, summing contacts and bond counts.
    for (size_t k = 0; k < s.triples.size(); ++k) {
        if (out && s.triples[out - 1].i == s.triples[k].i && s.triples[out - 1].j == s.triples[k].j) {
            s.triples[out - 1].contacts += s.triples[k].contacts;
            s.triples[out - 1].sheet += s.triples[k].sheet;
        } else s.triples[out++] = s.triples[k];
    }
    s.triples.resize(out);
    // Counting sort of the triples into row-pointer form; every triple is stored in both rows i and j.
    s.row_ptr.assign(L + 1, 0);
    for (const auto& t : s.triples) {
        ++s.row_ptr[t.i + 1];
        ++s.row_ptr[t.j + 1];
    }
    for (int i = 0; i < L; ++i) s.row_ptr[i + 1] += s.row_ptr[i];
    s.entries.resize(s.triples.size() * 2);
    std::vector<int32_t>& fill = s.stack;  // next free slot of each row
    fill.assign(s.row_ptr.begin(), s.row_ptr.end() - 1);
    for (const auto& t : s.triples) {
        int nb = t.sheet;
        float a = float(t.contacts + o.w_H * nb);
        s.entries[fill[t.i]++] = {t.j, a, t.sheet};
        s.entries[fill[t.j]++] = {t.i, a, t.sheet};
    }
}

// Constraints on where one unit may be cut. Border b lies between local positions b - 1 and b, so each flag array has n
// + 1 entries.
struct Borders {
    // gap: cuts must stay l_min away from this border. split: a run of equal labels always ends here.
    const uint8_t *gap, *split;
    const int32_t* frag;  // 0, every inner gap border, then n, ascending
    int nfrag;
};

// First marked border after b. bnd[n] is always 1, so the search cannot fail.
inline int next_end(const uint8_t* bnd, int b, int n) {
    return int(static_cast<const uint8_t*>(std::memchr(bnd + b + 1, 1, size_t(n - b))) - bnd);
}

// Last marked border before e. bnd[0] is always 1, so the search cannot fail. memrchr is a glibc extension.
inline int prev_end(const uint8_t* bnd, int e) {
    return int(static_cast<const uint8_t*>(::memrchr(bnd, 1, size_t(e))) - bnd);
}

// Marks in bnd the ends of all runs: both unit ends, every label change and every forced split.
void mark_ends(int n, const uint8_t* lab, const uint8_t* split, uint8_t* bnd) {
    bnd[0] = bnd[n] = 1;
    for (int b = 1; b < n; ++b) bnd[b] = split[b] | (lab[b - 1] != lab[b]);
}

// Flips every run shorter than l_min whose two ends are label changes (not a unit end or a forced split), so a short
// excursion joins the part around it. Returns true if a label changed.
bool give_back_loops(int n, uint8_t* lab, uint8_t* bnd, const Borders& B, const DomainOptions& o) {
    bool moved = false;
    for (int b = 0; b < n;) {
        int e = next_end(bnd, b, n);
        if (e - b < o.l_min && b > 0 && !B.split[b] && e < n && !B.split[e]) {
            for (int p = b; p < e; ++p) lab[p] ^= 1;
            bnd[b] = bnd[e] = 0;
            moved = true;
            // Skip to the end of the merged run, so the flip affects the runs that follow at once.
            e = next_end(bnd, e, n);
        }
        b = e;
    }
    return moved;
}

// Removes label changes closer than l_min to a gap by giving the residues between gap and cut the label beyond the cut.
// Returns 1 if labels changed, 0 if not.
int keep_off_gaps(int n, uint8_t* lab, uint8_t* bnd, const Borders& B, const DomainOptions& o) {
    int moved = 0;
    for (int f = 0; f + 1 < B.nfrag; ++f) {
        const int g = B.frag[f], h = B.frag[f + 1];
        if (B.gap[g])
            for (;;) {
                int c = g;
                // Pass over forced splits that carry no label change.
                do c = next_end(bnd, c, n);
                while (c < h && lab[c - 1] == lab[c]);
                if (c >= h || c - g >= o.l_min) break;
                for (int p = g; p < c; ++p) lab[p] = lab[c];
                bnd[c] = B.split[c];  // the border stays only as a forced split
                moved = 1;
            }
        if (B.gap[h])
            for (;;) {
                int c = h;
                do c = prev_end(bnd, c);
                while (c > g && lab[c - 1] == lab[c]);
                if (c <= g || h - c >= o.l_min) break;
                for (int p = c; p < h; ++p) lab[p] = lab[c - 1];
                bnd[c] = B.split[c];
                moved = 1;
            }
    }
    return moved;
}

// Applies give_back_loops and keep_off_gaps until nothing moves (the cap of 50 rounds is a safety guard). The sizes of
// the two parts are left to the caller.
void apply_rules(int n, uint8_t* lab, uint8_t* bnd, const Borders& B, const DomainOptions& o) {
    for (int round = 0; round < 50; ++round) {
        bool moved = false;
        moved |= give_back_loops(n, lab, bnd, B, o);
        int k = keep_off_gaps(n, lab, bnd, B, o);
        moved |= k > 0;
        if (!moved) break;
    }
}

// Fills the border flags for the unit with chain positions mem[0..n). brk[i] flags a chain break before residue i.
void make_borders(const int32_t* mem, int n, const uint8_t* brk,
                  std::vector<uint8_t>& gap, std::vector<uint8_t>& split,
                  std::vector<int32_t>& frag) {
    gap.assign(n + 1, 0);
    split.assign(n + 1, 0);
    // Both ends of a unit are gaps.
    gap[0] = true;
    gap[n] = true;
    for (int b = 1; b < n; ++b) {
        bool join = mem[b] != mem[b - 1] + 1;  // residues between were cut out higher up
        if (!join && brk[mem[b]]) {
            // A break is a gap and a forced run end: the two parts may meet at the break itself, but not within l_min
            // of it.
            gap[b] = split[b] = 1;
        }
    }
    frag.clear();
    frag.push_back(0);
    for (int b = 1; b < n; ++b)
        if (gap[b]) frag.push_back(b);
    frag.push_back(n);
}

// View of the contact matrix restricted to one unit, in compressed row form with local indices 0..n-1. Both triangles
// are stored; the diagonal is kept apart.
struct Block {
    int n = 0;
    const int32_t *ptr = nullptr, *col = nullptr, *ent = nullptr;  // row starts, columns, index into s.entries
    const double* a = nullptr;                                     // contact weights
    const int32_t* atoms = nullptr;                                // non-hydrogen atoms per residue
};

// tau^2 of a bisection: reduced mass N1*N2/(N1+N2) of the parts, in atoms, over the interface strength I. Infinite if
// two non-empty parts do not touch.
double tau_formula(double N1, double N2, double I) {
    double mass = N1 + N2 > 0 ? N1 * N2 / (N1 + N2) : 0;
    if (I <= 0) return mass > 0 ? std::numeric_limits<double>::infinity() : 0;
    return mass / I;
}

// Handles a unit whose contact graph is disconnected, where no single eigenvector orders all residues. Returns the
// number of connected sets, numbered by first appearance; if it exceeds 1, x holds the set number plus that set's own
// scaled eigenvector score (0 for a set of one residue).
int scores_of_pieces(const Block& K, const double* diag, DomainScratch& s,
                     std::vector<double>& x) {
    s.comp.assign(K.n, -1);
    int sets = 0;
    for (int p = 0; p < K.n; ++p) {
        if (s.comp[p] >= 0) continue;
        s.stack.clear();
        s.stack.push_back(p);
        s.comp[p] = sets;
        while (!s.stack.empty()) {
            int q = s.stack.back();
            s.stack.pop_back();
            for (int k = K.ptr[q]; k < K.ptr[q + 1]; ++k)
                if (K.a[k] > 0 && s.comp[K.col[k]] < 0) {
                    s.comp[K.col[k]] = sets;
                    s.stack.push_back(K.col[k]);
                }
        }
        ++sets;
    }
    if (sets == 1) return 1;  // x is left untouched; the caller solves
    x.assign(K.n, 0.0);
    s.order.resize(K.n);
    for (int p = 0; p < K.n; ++p) s.order[p] = p;
    // Group the positions by set, keeping chain order inside each set.
    std::stable_sort(s.order.begin(), s.order.end(), [&](int a, int b) { return s.comp[a] < s.comp[b]; });
    s.sub.assign(K.n, 0);
    for (int b = 0; b < K.n;) {
        int e = b;
        while (e < K.n && s.comp[s.order[e]] == s.comp[s.order[b]]) ++e;
        const int m = e - b, set = s.comp[s.order[b]];
        for (int i = 0; i < m; ++i) {
            s.sub[s.order[b + i]] = i;
            x[s.order[b + i]] = set;
        }
        if (m >= 2) {
            s.sptr.assign(m + 1, 0);
            s.scol.clear();
            s.sa.clear();
            s.sdiag.resize(m);
            for (int i = 0; i < m; ++i) {
                int p = s.order[b + i];
                for (int k = K.ptr[p]; k < K.ptr[p + 1]; ++k)
                    if (K.a[k] > 0) {
                        s.scol.push_back(s.sub[K.col[k]]);
                        s.sa.push_back(K.a[k]);
                    }
                s.sptr[i + 1] = int(s.scol.size());
                s.sdiag[i] = diag[p];
            }
            first_nontrivial(m, s.sptr.data(), s.scol.data(), s.sa.data(), s.sdiag.data(), s, s.xs);
            double big = 0;
            for (double v : s.xs) big = std::max(big, std::fabs(v));
            // Scaled to within 0.24 of the set number, so sorting by x never mixes two sets. The sign makes the first
            // member's score non-positive.
            double scale = big > 0 ? (s.xs[0] > 0 ? -0.24 : 0.24) / big : 0;
            for (int i = 0; i < m; ++i) x[s.order[b + i]] += scale * s.xs[i];
        }
        b = e;
    }
    return sets;
}

// Sorts the residues by eigenvector score, sweeps the cut point along that order and keeps the valid labelling of
// highest tau^2 in s.best. Returns false if no cut point gives a valid bisection.
bool best_bisection(const Block& K, const double* diag, const Borders& B, const DomainOptions& o, DomainScratch& s,
                    double& tau2) {
    const int n = K.n;
    if (scores_of_pieces(K, diag, s, s.x) == 1) first_nontrivial(n, K.ptr, K.col, K.a, diag, s, s.x);
    // An eigenvector's sign is arbitrary; fix it so that position 0 is on the low side.
    if (s.x[0] > 0)
        for (double& v : s.x) v = -v;
    s.order.resize(n);
    for (int p = 0; p < n; ++p) s.order[p] = p;
    // An eigenvector's sign is arbitrary; fix it so that the score of position 0 is not positive.
    std::stable_sort(s.order.begin(), s.order.end(), [&](int a, int b) { return s.x[a] < s.x[b]; });
    s.lab.resize(n);
    s.best.resize(n);
    s.bnd.resize(n + 1);
    const int first = std::max(1, o.sweep_margin), last = n - first;  // range of the count on the low side
    bool found = false;
    tau2 = 0;
    // tau^2 is taken after apply_rules. The unadjusted labelling and its run ends are updated by one residue per cut
    // point.
    s.rawlab.assign(n, 1);
    s.rawbnd.resize(n + 1);
    mark_ends(n, s.rawlab.data(), B.split, s.rawbnd.data());
    // cur is the labelling that I, N0 and count0 describe; they are updated only for positions that differ from it.
    s.cur.assign(n, 1);
    // Running interface strength, atoms and residues of part 0. With a whole-number w_H all weights are whole
    // numbers, so the incremental sums are exact.
    double I = 0, N0 = 0, Nall = 0;
    int count0 = 0;
    for (int p = 0; p < n; ++p) Nall += K.atoms[p];
    for (int k = 1; k <= last; ++k) {
        const int m = s.order[k - 1];
        // Move the next residue in score order to part 0 and refresh its two borders.
        s.rawlab[m] = 0;
        if (m > 0) s.rawbnd[m] = B.split[m] | (s.rawlab[m - 1] != 0);
        if (m + 1 < n) s.rawbnd[m + 1] = B.split[m + 1] | (s.rawlab[m + 1] != 0);
        if (k < first) continue;
        std::memcpy(s.lab.data(), s.rawlab.data(), size_t(n));
        std::memcpy(s.bnd.data(), s.rawbnd.data(), size_t(n) + 1);
        apply_rules(n, s.lab.data(), s.bnd.data(), B, o);
        bool changed = false;
        for (int p = 0; p < n;) {
            // Compare eight labels at a time to skip unchanged stretches.
            if (n - p >= 8) {
                uint64_t a, b;
                std::memcpy(&a, &s.lab[p], 8);
                std::memcpy(&b, &s.cur[p], 8);
                if (a == b) {
                    p += 8;
                    continue;
                }
            }
            const int stop = std::min(n, p + 8);
            for (; p < stop; ++p) {
                if (s.lab[p] == s.cur[p]) continue;
                const uint8_t was = s.cur[p];
                // Flipping p turns links to its own part into interface links and the reverse.
                for (int e = K.ptr[p]; e < K.ptr[p + 1]; ++e) I += s.cur[K.col[e]] == was ? K.a[e] : -K.a[e];
                s.cur[p] = was ^ 1;
                changed = true;
                if (was) {
                    N0 += K.atoms[p];
                    ++count0;
                } else {
                    N0 -= K.atoms[p];
                    --count0;
                }
            }
        }
        if (!changed && k > first) continue;  // same labelling as the one just scored
        if (count0 < o.l_min || n - count0 < o.l_min) continue;
        double t2 = tau_formula(N0, Nall - N0, I);
        if (!found || t2 > tau2) {  // on a tie the first cut point met wins
            found = true;
            tau2 = t2;
            s.best = s.cur;
        }
    }
    return found;
}

}  // namespace

// Builds the contact matrix once, then bisects units breadth first, recording every bisection found. apply_filters
// decides afterwards which bisections are accepted.
void parse_domains(const Chain& c, const DomainOptions& o, DomainTree& tree, DomainScratch& s) {
    tree.clear();
    const int L = int(c.sites.size());
    if (L == 0) return;
    // Without atoms no matrix can be built: the tree is the whole chain alone.
    if (c.atoms.empty()) {
        tree.nodes.emplace_back();
        tree.members.resize(L);
        for (int i = 0; i < L; ++i) tree.members[i] = i;
        tree.nodes[0].end = L;
        apply_filters(tree, o);
        return;
    }
    build_matrix(c, o, s);
    tree.nodes.emplace_back();
    tree.members.resize(L);
    for (int i = 0; i < L; ++i) tree.members[i] = i;
    tree.nodes[0].end = L;
    s.local.assign(L, -1);
    auto &gap = s.gap, &split = s.split;
    auto &lent = s.lent, &latoms = s.latoms, &frag = s.frag;
    // The node list doubles as the work queue: children are appended while the loop runs.
    for (size_t u = 0; u < tree.nodes.size(); ++u) {
        const int beg = tree.nodes[u].beg, n = tree.nodes[u].size();
        const int32_t* mem = tree.members.data() + beg;
        // s.local maps chain positions to positions in this unit, -1 outside it. It is used to extract the unit's block
        // of the matrix and is reset after that.
        for (int p = 0; p < n; ++p) s.local[mem[p]] = p;
        s.lptr.assign(n + 1, 0);
        s.lcol.clear();
        s.la.clear();
        lent.clear();
        latoms.resize(n);
        s.ldiag.resize(n);
        int atoms = 0;
        for (int p = 0; p < n; ++p) {
            int i = mem[p];
            for (int k = s.row_ptr[i]; k < s.row_ptr[i + 1]; ++k) {
                int q = s.local[s.entries[k].col];
                if (q >= 0) {
                    s.lcol.push_back(q);
                    s.la.push_back(s.entries[k].a);
                    lent.push_back(k);
                }
            }
            s.lptr[p + 1] = int(s.lcol.size());
            latoms[p] = s.natoms[i];
            atoms += s.natoms[i];
            s.ldiag[p] = s.diag[i];
        }
        for (int p = 0; p < n; ++p) s.local[mem[p]] = -1;
        Block K;
        K.n = n;
        K.ptr = s.lptr.data();
        K.col = s.lcol.data();
        K.ent = lent.data();
        K.a = s.la.data();
        K.atoms = latoms.data();
        // far: total strength of contacts between residues more than 3 apart along the sequence. gamma is this sum per
        // atom.
        double far = 0;
        for (int p = 0; p < n; ++p)
            for (int k = K.ptr[p]; k < K.ptr[p + 1]; ++k) {
                int q = K.col[k];
                if (q >= p) continue;
                long apart = mem[p] - mem[q];
                if (apart > 3) far += s.entries[K.ent[k]].a;
            }
        {
            // The reference is scoped because nodes grows further down, which would invalidate it.
            DomainNode& N = tree.nodes[u];
            N.gamma = atoms > 0 ? far / atoms : 0;
        }
        if (n < o.min_unit) continue;  // too small to bisect; stays a leaf
        make_borders(mem, n, s.brk.data(), gap, split, frag);
        Borders B{gap.data(), split.data(), frag.data(), int(frag.size())};
        double tau2;
        // Without an admissible cut the unit stays a leaf and its tau2 stays 0.
        if (!best_bisection(K, s.ldiag.data(), B, o, s, tau2)) continue;
        // Look for a residue bonded into both parts.
        bool both_sides = false;
        for (int p = 0; p < n; ++p) {
            bool own = false, other = false;
            for (int k = K.ptr[p]; k < K.ptr[p + 1]; ++k) {
                const DomainScratch::Entry& e = s.entries[K.ent[k]];
                int f = e.sheet;
                bool differ = s.best[K.col[k]] != s.best[p];
                if (f) (differ ? other : own) = true;
            }
            if (own && other) both_sides = true;
        }
        // Child 0 is the part that holds the unit's first residue.
        const uint8_t first_label = s.best[0];
        const int c1 = int(tree.nodes.size());
        tree.nodes.emplace_back();
        tree.nodes.emplace_back();
        // The reference is taken after both emplace_back calls, which may reallocate nodes.
        DomainNode& N = tree.nodes[u];
        N.has_bisection = true;
        N.tau2 = tau2;
        N.sheet_is_cut = both_sides;
        N.child[0] = c1;
        N.child[1] = c1 + 1;
        for (int part = 0; part < 2; ++part) {
            DomainNode& C = tree.nodes[c1 + part];
            C.parent = int(u);
            C.beg = int(tree.members.size());
            for (int p = 0; p < n; ++p)
                if ((s.best[p] == first_label) == (part == 0)) {
                    // Copy the value first: push_back may reallocate members, so mem is not used here.
                    int32_t site = tree.members[beg + p];
                    tree.members.push_back(site);
                }
            C.end = int(tree.members.size());
        }
    }
    apply_filters(tree, o);
}

// Children always have higher indices than their parent, so the backward loop decides children first and the forward
// loop spreads 'reached' from the root.
void apply_filters(DomainTree& tree, const DomainOptions& o) {
    const int n = int(tree.nodes.size());
    // Counts the uncut pieces larger than s_dom below node k, following accepted cuts.
    auto left = [&](auto&& self, int k) -> int {
        const DomainNode& N = tree.nodes[k];
        if (!N.accepted) return N.size() > o.s_dom ? 1 : 0;
        return self(self, N.child[0]) + self(self, N.child[1]);
    };
    for (int k = n - 1; k >= 0; --k) {
        DomainNode& N = tree.nodes[k];
        N.accepted = false;
        N.reached = N.structural_domain = false;
        if (!N.has_bisection) continue;
        const DomainNode &A = tree.nodes[N.child[0]], &Bn = tree.nodes[N.child[1]];
        // Filter 1: the unit is too small to be cut.
        if (N.size() < o.s_cut) continue;
        // Filter 2: a high tau2 accepts the cut outright.
        if (N.tau2 > o.tau2_cut) {
            N.accepted = true;
            continue;
        }
        // Filter 3: a cut through a sheet is refused.
        if (N.sheet_is_cut) continue;
        // Filter 4: the cut is accepted when both parts are compact.
        if (A.gamma > o.gamma_cut && Bn.gamma > o.gamma_cut) {
            N.accepted = true;
            continue;
        }
        // Filter 5: a part is small and not compact; the cut is accepted if the larger part holds two domains or more.
        auto small = [&](const DomainNode& P) {
            return P.size() < o.s_dom && !(P.gamma > o.gamma_cut);
        };
        int larger = -1;
        if (small(A) && small(Bn)) larger = A.size() >= Bn.size() ? 0 : 1;
        else if (small(A)) larger = 1;
        else if (small(Bn)) larger = 0;
        if (larger >= 0) {
            int m = N.child[larger];
            N.accepted = left(left, m) >= 2;
        }
        // Otherwise the cut is refused.
    }

    // Walk down the accepted cuts. A reached node that is not cut is a structural domain if larger than s_dom, else a
    // linker.
    if (n) tree.nodes[0].reached = true;
    for (int k = 0; k < n; ++k) {
        DomainNode& N = tree.nodes[k];
        if (!N.reached) continue;
        if (N.accepted) {
            tree.nodes[N.child[0]].reached = tree.nodes[N.child[1]].reached = true;
        } else {
            N.structural_domain = N.size() > o.s_dom;
        }
    }
}

// Converts the dense row-major matrix to sparse rows plus a diagonal and calls first_nontrivial.
double first_nontrivial_dense(int n, const std::vector<double>& A, std::vector<double>& x) {
    DomainScratch s;
    std::vector<int32_t> ptr(n + 1, 0), col;
    std::vector<double> a, diag(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j)
            if (j != i && A[size_t(i) * n + j] != 0) {
                col.push_back(j);
                a.push_back(A[size_t(i) * n + j]);
            }
        ptr[i + 1] = int(col.size());
        diag[i] = A[size_t(i) * n + i];
    }
    return first_nontrivial(n, ptr.data(), col.data(), a.data(), diag.data(), s, x);
}

// Reads the dom_* options over the struct defaults. d_c, w_H, d_gap, s_dom and s_cut have no option and keep their
// defaults.
DomainOptions DomainOptions::from_options() {
    DomainOptions o;
    o.bond_limit = options::number("dom_bond_limit", o.bond_limit);
    o.sweep_margin = int(options::number("dom_sweep_margin", o.sweep_margin));
    o.l_min = int(options::number("dom_l_min", o.l_min));
    o.min_unit = int(options::number("dom_min_unit", 2 * o.l_min));  // default: twice l_min as just read
    o.tau2_cut = options::number("dom_tau2_cut", o.tau2_cut);
    o.gamma_cut = options::number("dom_gamma_cut", o.gamma_cut);
    return o;
}

// Marks the whole chain and the reached nodes that are cut or are structural domains.
std::vector<char> possible_domains(const DomainTree& tree) {
    const int n = int(tree.nodes.size());
    std::vector<char> mark(n, 0);
    if (!n) return mark;
    for (int k = 0; k < n; ++k) {
        const DomainNode& N = tree.nodes[k];
        // A reached unit with an accepted cut is marked even if all its pieces turn out to be linkers.
        mark[k] = N.reached && (N.accepted || N.structural_domain);
    }
    mark[0] = 1;
    return mark;
}

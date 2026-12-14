// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast domain parser: splits a chain recursively into compact units by spectral bisection of its atom contact matrix.
// The matrix nodes are beads (runs of consecutive residues); weights are atom contacts plus hydrogen bond terms.
// Vectors are 16 lanes wide; work arrays are 64-byte aligned and padded so that full-width loads past the end are safe.
// Matrix entries hold a 16-bit column and a 15-bit weight, so L <= 65535 and weights above 30000 make the parse fail.

#include <utility>
#include <stddef.h>
#include <stdint.h>
#include <vector>
#include "io_dom.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <new>

// Dense eigenvector solver defined outside this file (A is n x n, row-major). Used as the exact fallback when the
// iterative solution leaves a split in doubt.
double first_nontrivial_dense(int n, const std::vector<double>& A, std::vector<double>& x);

namespace io {
namespace {

// Two atoms are in contact when their distance is at most D_C. The unit is that of the DomIn coordinates, thousandths
// of an Angstrom, so D_C is 4 A.
constexpr int D_C = 4000;

// GCC vector types of 16 lanes (64 bytes). The compiler splits them into narrower registers.
typedef float vf __attribute__((vector_size(64)));
typedef int32_t vi __attribute__((vector_size(64)));
typedef uint32_t vu __attribute__((vector_size(64)));

// For loads from addresses that are not 64-byte aligned.
typedef float vfu __attribute__((vector_size(64), aligned(4), may_alias));

// Reusable 64-byte aligned work array that only grows. The memory is never initialised.
template <class T>
struct Buf {
    T* p = nullptr;
    size_t room = 0;
    // Ensures room for n elements and returns the array. Growing discards the contents; throws std::bad_alloc on
    // failure.
    T* need(size_t n) {
        if (n > room) {
            std::free(p);
            room = n + n / 2 + 64;
            p = (T*)std::aligned_alloc(64, (room * sizeof(T) + 63) / 64 * 64);
            if (!p) {
                room = 0;
                throw std::bad_alloc();
            }
        }
        return p;
    }
    ~Buf() { std::free(p); }
    T& operator[](size_t i) { return p[i]; }
};

// Sparse matrix entry: column index in bits 0 to 15, weight in bits 16 to 30. e_col and e_a unpack the two parts.
inline uint32_t entry(uint32_t col, uint32_t a) { return col | a << 16; }
inline int e_col(uint32_t e) { return int(e & 0xffff); }
inline int e_a(uint32_t e) { return int(e >> 16 & 0x7fff); }

// Sum of the 16 lanes.
inline float total(vf v) {
    float t[16];
    std::memcpy(t, &v, 64);
    for (int h = 8; h; h >>= 1)
        for (int k = 0; k < h; ++k) t[k] += t[k + h];
    return t[0];
}

// Square root of each lane.
inline vf root(vf v) {
    for (int k = 0; k < 16; ++k) v[k] = std::sqrt(float(v[k]));
    return v;
}

// One operation of the sparse matrix-vector product: returns sum + weight * x[index] per lane. Each lane of e is a
// float weight (a whole number below 2^15, so its low mantissa bits are zero) with the index into the window x stored
// in the low 4 bits (16 floats). e must be 64-byte aligned.
inline vf step(vf sum, const int32_t* e, const float* x) {
    const __m256 lo = _mm256_loadu_ps(x), hi = _mm256_loadu_ps(x + 8);
    __m256 part[2];
    std::memcpy(part, &sum, 64);
    for (int h = 0; h < 2; ++h) {
        const __m256i v = _mm256_load_si256((const __m256i*)(e + 8 * h));
        // The permutes use index bits 0 to 2; the shift moves bit 3 into the sign bit, which selects the upper half of
        // the window.
        const __m256 t = _mm256_blendv_ps(_mm256_permutevar8x32_ps(lo, v), _mm256_permutevar8x32_ps(hi, v),
                                          (__m256)_mm256_slli_epi32(v, 28));
        part[h] = _mm256_fmadd_ps((__m256)_mm256_and_si256(v, _mm256_set1_epi32(~15)), t, part[h]);
    }
    std::memcpy(&sum, part, 64);
    return sum;
}
}  // namespace

// All work memory of the parser, kept between calls to avoid allocation. One instance must not be used by two threads
// at once.
struct DomScratch {
    Buf<float> at_cut;                       // cut quality (tau2) after each step of a sweep
    Buf<uint8_t> kept;                       // copy of best from the first of two sweeps
    bool in_doubt = false, counted = false;  // a split is unconfirmed; upper can be reused
    Buf<uint32_t> xy, zz;                    // atom coordinates cut to 16 bits: x | y << 16, and z
    Buf<float> cx, cy, cz, cr, fx, fy, fz;   // node centre, radius; atom coordinates as floats
    // cand: neighbour candidates of one residue; diag: diagonal weight per node; row: row starts in ent; natoms: atoms
    // per node.
    Buf<int32_t> cand, diag, row, fill, natoms;
    Buf<uint32_t> upper, ent;   // upper triangle by residue; full matrix by bead
    std::vector<int32_t> uptr;  // row starts in upper, L + 1 values
    // Sub-matrix of the unit being split and work arrays of the split. local maps a bead to its position in the unit
    // and is -1 outside.
    Buf<int32_t> local, ptr, ldiag, latoms, comp, stack, order, sub, sptr, sdiag;
    Buf<uint32_t> col, scol;
    // first: first residue of each bead (beads + 1 values); of: bead of each residue; bptr, bend: row starts and ends
    // in bupper.
    Buf<int32_t> first, of, bptr, bend;
    Buf<uint32_t> bupper;  // upper triangle merged over beads
    int beads = 0;         // number of beads (matrix nodes) of the chain
    // touch: bead has a matrix entry with the next bead; brk: chain break before the bead; side, bonded: per-residue
    // marks that are all zero between uses.
    Buf<uint8_t> touch, brk, side, bonded, cur, best, gap, zone;
    Buf<float> x, xs;            // ordering vector of a unit; of one connected part
    Buf<uint64_t> bits, keys2;   // bit sets of a sweep; sort keys of the ordering
    std::vector<int32_t> flips;  // positions whose side changed in a sweep, in order
    // Work arrays of the Lanczos iteration in first_nontrivial: V holds the basis vectors, idx, win and slice the
    // packed matrix operations, al and be the tridiagonal coefficients, b2 the reciprocals of be, s the eigenvector of
    // the tridiagonal matrix.
    Buf<float> dg, u, V, y0, r, w, start;
    Buf<int32_t> idx, win, slice;
    Buf<double> al, be, b2, s;
    std::vector<DomNode> nodes;           // tree under construction
    std::vector<int32_t> members, queue;  // bead indices of the nodes; breadth-first queue
};
DomScratch* new_dom_scratch() { return new DomScratch; }
void free_dom_scratch(DomScratch* s) { delete s; }

namespace {

// Counts atom pairs within D_C between the atoms a + k for each set bit k of which and the nb atoms starting at b.
// Valid only when all these atoms lie within 32767 units of each other (differences must fit in int16, squared
// distances in int32); loads run up to one vector past the last atom and are masked.
inline int contacts(const uint32_t* xy, const uint32_t* zz, int a, uint32_t which, int b, int nb) {
    int n = 0;
    const __m256i lim = _mm256_set1_epi32(D_C * D_C + 1);  // +1: only a greater-than compare is available
    for (int o = 0; o < nb; o += 8) {
        const uint32_t m = nb - o >= 8 ? 0xff : (1u << (nb - o)) - 1;
        const __m256i bx = _mm256_loadu_si256((const __m256i*)(xy + b + o)),
                      bz = _mm256_loadu_si256((const __m256i*)(zz + b + o));
        for (uint32_t w = which; w; w &= w - 1) {
            const int k = a + __builtin_ctz(w);
            const __m256i d = _mm256_sub_epi16(bx, _mm256_set1_epi32(int(xy[k]))),
                          e = _mm256_sub_epi16(bz, _mm256_set1_epi32(int(zz[k])));
            n += __builtin_popcount(m & uint32_t(_mm256_movemask_ps((__m256)_mm256_cmpgt_epi32(
                                            lim, _mm256_add_epi32(_mm256_madd_epi16(d, d), _mm256_madd_epi16(e, e))))));
        }
    }
    return n;
}

// Exact scalar count of atom contacts between residues i and j in 64-bit arithmetic, for residues too large for
// contacts().
int contacts_wide(const DomIn& in, int i, int j) {
    int n = 0;
    for (int p = in.beg[i]; p < in.end[i]; ++p)
        for (int q = in.beg[j]; q < in.end[j]; ++q) {
            const int64_t dx = int64_t(in.ax[p]) - in.ax[q], dy = int64_t(in.ay[p]) - in.ay[q],
                          dz = int64_t(in.az[p]) - in.az[q];
            n += dx * dx + dy * dy + dz * dz <= int64_t(D_C) * D_C;
        }
    return n;
}

// Bit k of the result is set when a[k] <= b[k].
inline uint32_t at_most(vf a, vf b) {
    uint32_t m = 0;
    const float *p = (const float*)&a, *q = (const float*)&b;
    for (int k = 0; k < 16; k += 4)
        m |= uint32_t(_mm_movemask_ps(_mm_cmple_ps(_mm_load_ps(p + k), _mm_load_ps(q + k)))) << k;
    return m;
}

// Builds the residue contact matrix: diag (atom pairs in contact inside a residue) and the upper triangle upper/uptr
// (atom contacts between residues i < j, plus W_H per hydrogen bond). Returns false for a residue without atoms or a
// weight that does not fit. in.bonds must be sorted by its high word.
bool count_contacts(const DomIn& in, int W_H, DomScratch& s) {
    const int L = in.L, A = in.end[L - 1], P = (L + 15) / 16 * 16;
    uint32_t *xy = s.xy.need(size_t(A) + 32), *zz = s.zz.need(size_t(A) + 32);
    float *fx = s.fx.need(size_t(A) + 32), *fy = s.fy.need(size_t(A) + 32), *fz = s.fz.need(size_t(A) + 32);
    const int32_t ox = in.ax[in.beg[0]], oy = in.ay[in.beg[0]], oz = in.az[in.beg[0]];
    // Reads 16 entries past the last atom, so the input coordinate arrays must be padded by that much. Floats are taken
    // relative to the first atom to keep them small.
    for (int k = 0; k < A + 16; ++k) {
        xy[k] = (uint32_t(in.ax[k]) & 0xffff) | uint32_t(in.ay[k]) << 16;
        zz[k] = uint32_t(in.az[k]) & 0xffff;
        fx[k] = float(in.ax[k] - ox);
        fy[k] = float(in.ay[k] - oy);
        fz[k] = float(in.az[k] - oz);
    }
    float *cx = s.cx.need(size_t(P) + 32), *cy = s.cy.need(size_t(P) + 32), *cz = s.cz.need(size_t(P) + 32),
          *cr = s.cr.need(size_t(P) + 32);
    int32_t *diag = s.diag.need(size_t(L)), *natoms = s.natoms.need(size_t(L));
    // Both in thousandths of an Angstrom. With both radii at most WIDE, atoms of a candidate pair differ by at most 4 *
    // WIDE + D_C, which fits in int16; SLACK is added to each radius to cover single-precision rounding.
    constexpr float WIDE = 7000.f, SLACK = 2.f;
    // Bounding sphere of each residue: the centre is the middle of its bounding box, the radius reaches its farthest
    // atom.
    for (int i = 0; i < L; ++i) {
        const int b = in.beg[i], n = in.end[i] - b;
        if (n < 1) return false;
        natoms[i] = n;
        float lo[3] = {fx[b], fy[b], fz[b]}, hi[3] = {fx[b], fy[b], fz[b]};
        for (int k = b + 1; k < b + n; ++k) {
            lo[0] = std::min(lo[0], fx[k]);
            hi[0] = std::max(hi[0], fx[k]);
            lo[1] = std::min(lo[1], fy[k]);
            hi[1] = std::max(hi[1], fy[k]);
            lo[2] = std::min(lo[2], fz[k]);
            hi[2] = std::max(hi[2], fz[k]);
        }
        const float mx = 0.5f * (lo[0] + hi[0]), my = 0.5f * (lo[1] + hi[1]), mz = 0.5f * (lo[2] + hi[2]);
        float far = 0;  // squared distance of the farthest atom from the centre
        for (int k = b; k < b + n; ++k)
            far =
                std::max(far, (fx[k] - mx) * (fx[k] - mx) + (fy[k] - my) * (fy[k] - my) + (fz[k] - mz) * (fz[k] - mz));
        cx[i] = mx;
        cy[i] = my;
        cz[i] = mz;
        cr[i] = std::sqrt(far) + SLACK;
        diag[i] = ((n <= 32 && cr[i] <= WIDE ? contacts(xy, zz, b, n == 32 ? ~0u : (1u << n) - 1, b, n)
                                             : contacts_wide(in, i, i)) -
                   n) /
                  2;
    }

    // Padding spheres lie far away, so the vector loop never selects them.
    for (int i = L; i < P + 16; ++i) {
        cx[i] = cy[i] = cz[i] = 1e12f;
        cr[i] = 0;
    }
    int32_t* cand = s.cand.need(size_t(L) + 32);
    s.uptr.resize(size_t(L) + 1);
    size_t used = 0;
    int nb = 0;
    s.upper.need(size_t(L) * 16 + 64);
    for (int i = 0; i < L; ++i) {
        int nc = 0;
        const float x = cx[i], y = cy[i], z = cz[i], reach = cr[i] + float(D_C);
        // Candidates are the later residues whose sphere comes within D_C of the sphere of i.
        for (int j = i + 1; j < L; j += 16) {
            const vf dx = *(const vfu*)(cx + j) - x, dy = *(const vfu*)(cy + j) - y, dz = *(const vfu*)(cz + j) - z,
                     t = *(const vfu*)(cr + j) + reach;
            const uint32_t near = at_most(dx * dx + dy * dy + dz * dz, t * t);
            for (uint32_t m = near; m; m &= m - 1) cand[nc++] = j + __builtin_ctz(m);
        }
        // Hydrogen bonds of residue i can each add one entry; count them before reserving room.
        size_t tied = 0;
        while (nb + int(tied) < in.n_bonds && int(in.bonds[size_t(nb) + tied] >> 32) == i) ++tied;
        // Buf::need discards on growth, so the entries written so far are saved and copied back.
        if (s.upper.room < used + size_t(nc) + tied + 16) {
            std::vector<uint32_t> keep(s.upper.p, s.upper.p + used);
            s.upper.need(2 * (used + size_t(nc) + tied) + 64);
            std::memcpy(s.upper.p, keep.data(), used * 4);
        }
        uint32_t* up = s.upper.p;
        s.uptr[size_t(i)] = int32_t(used);
        const int b = in.beg[i], n = natoms[i];
        // General path, one candidate at a time; plain means residue i qualifies for the 16-bit kernel.
        const bool plain = n <= 16 && cr[i] <= WIDE;
        const vf ax = *(const vfu*)(fx + b), ay = *(const vfu*)(fy + b), az = *(const vfu*)(fz + b);
        const uint32_t mine = plain ? (1u << n) - 1 : 0;
        for (int c = 0; c < nc; ++c) {
            const int j = cand[c];
            int k;
            if (__builtin_expect(plain && cr[j] <= WIDE, 1)) {
                const vf dx = ax - cx[j], dy = ay - cy[j], dz = az - cz[j];
                const float t = cr[j] + float(D_C);
                // Only the atoms of i within D_C of the sphere of j can be in contact with it.
                const uint32_t which = mine & at_most(dx * dx + dy * dy + dz * dz, vf{} + t * t);
                k = contacts(xy, zz, b, which, in.beg[j], natoms[j]);
            } else k = contacts_wide(in, i, j);
            if (k > 30000) return false;
            up[used] = entry(uint32_t(j), uint32_t(k));
            used += k != 0;
        }
        // Add W_H for each hydrogen bond of i (partner in the low word), inserting an entry in column order if the pair
        // has no contact.
        for (; nb < in.n_bonds && int(in.bonds[nb] >> 32) == i; ++nb) {
            const int j = int(in.bonds[nb] & 0xffffffff);
            size_t q = size_t(s.uptr[size_t(i)]);
            while (q < used && e_col(up[q]) < j) ++q;
            if (q == used || e_col(up[q]) != j) {
                std::memmove(up + q + 1, up + q, (used - q) * 4);
                up[q] = entry(uint32_t(j), 0);
                ++used;
            }
            up[q] += uint32_t(W_H) << 16;
        }
    }
    s.uptr[size_t(L)] = int32_t(used);
    return true;
}

// Groups residues into beads (runs of at most bead consecutive residues without a chain break, used as matrix nodes),
// merges the contact lists over beads and expands them to the full symmetric matrix row/ent. Returns false if a merged
// weight does not fit.
bool deal(const DomIn& in, int bead, int chain, DomScratch& s) {
    const int L = in.L;
    const size_t used = size_t(s.uptr[size_t(L)]);
    int32_t *row = s.row.need(size_t(L) + 2), *diag = s.diag.p, *natoms = s.natoms.p;
    float *cx = s.cx.p, *cy = s.cy.p, *cz = s.cz.p;
    std::memset(row, 0, sizeof(int32_t) * (size_t(L) + 2));
    uint8_t* touch = s.touch.need(size_t(L));
    // Extra weight chain on each entry between sequence neighbours that are not separated by a break. This changes
    // upper in place.
    if (chain)
        for (int i = 0; i + 1 < L; ++i) {
            const size_t q = size_t(s.uptr[size_t(i)]);
            if (!in.brk[i + 1] && int(q) < s.uptr[size_t(i) + 1] && e_col(s.upper[q]) == i + 1)
                s.upper[q] += uint32_t(chain) << 16;
        }
    int32_t *first = s.first.need(size_t(L) + 1), *of = s.of.need(size_t(L));
    uint8_t* brk = s.brk.need(size_t(L) + 1);
    int B = 0;
    // A bead starts at residue 0, after bead residues, and at every chain break.
    for (int i = 0, k = 0; i < L; ++i, ++k) {
        if (i == 0 || k == bead || in.brk[i]) {
            brk[B] = in.brk[i];
            first[B++] = i;
            k = 0;
        }
        of[i] = B - 1;
    }
    first[B] = L;
    brk[B] = 0;
    s.beads = B;
    const uint32_t* up = s.upper.p;
    const int32_t* uptr = s.uptr.data();
    // Merge rows and columns over beads. diag, natoms and the centres are overwritten in place, which is safe because
    // bead b never starts before residue b.
    if (B < L) {
        uint32_t* to = s.bupper.need(used + 16);
        int32_t *ptr = s.bptr.need(size_t(B) + 1), *sum = s.fill.need(size_t(L)), n = 0;
        std::memset(sum, 0, size_t(B) * 4);
        for (int b = 0; b < B; ++b) {
            ptr[b] = n;
            int d = 0, a = 0;
            for (int i = first[b]; i < first[b + 1]; ++i) {
                d += diag[i];
                a += natoms[i];
            }
            // Sum the weights per target bead; a column is appended to the row the first time it is met.
            for (int q = uptr[first[b]]; q < uptr[first[b + 1]]; ++q) {
                const int c = of[e_col(up[q])];
                to[n] = uint32_t(c);
                n += sum[c] == 0;
                sum[c] += e_a(up[q]);
            }
            // Insertion sort of the few distinct columns of this row.
            for (int k = ptr[b] + 1; k < n; ++k) {
                const uint32_t v = to[k];
                int j = k;
                for (; j > ptr[b] && to[j - 1] > v; --j) to[j] = to[j - 1];
                to[j] = v;
            }
            // Contacts inside the bead move to the diagonal, twice because both (i, j) and (j, i) fall there. Column b
            // sorts first, so advancing the row start drops it.
            if (sum[b]) {
                d += 2 * sum[b];
                sum[b] = 0;
                to[ptr[b]++] = 0;
            }
            for (int k = ptr[b]; k < n; ++k) {
                const uint32_t c = to[k];
                if (sum[c] > 30000) return false;
                to[k] = entry(c, uint32_t(sum[c]));
                sum[c] = 0;
            }
            // The position of a bead is the centre of its middle residue.
            const int mid = (first[b] + first[b + 1]) / 2;
            diag[b] = d;
            natoms[b] = a;
            cx[b] = cx[mid];
            cy[b] = cy[mid];
            cz[b] = cz[mid];
            s.bend.need(size_t(L))[b] = n;
        }
        up = to;
        uptr = ptr;
    }

    // Merged rows can have a dropped slot before their start, so their ends are stored separately.
    const int32_t* uend = B < L ? s.bend.p : uptr + 1;
    // Count the length of each full row: own upper entries plus the mirrored ones. The prefix sum below turns the
    // counts into row starts.
    for (int i = 0; i < B; ++i) {
        touch[i] = uend[i] > uptr[i] && e_col(up[uptr[i]]) == i + 1;
        row[i + 1] += uend[i] - uptr[i];
        for (int q = uptr[i]; q < uend[i]; ++q) ++row[e_col(up[q]) + 1];
    }
    for (int i = 0; i < B; ++i) row[i + 1] += row[i];
    uint32_t* ent = s.ent.need(2 * used + 16);
    int32_t* fill = s.fill.need(size_t(L));
    std::memcpy(fill, row, size_t(B) * 4);
    // Write each entry and its mirror image. Rows are visited in ascending order, so every full row ends up sorted by
    // column.
    for (int i = 0; i < B; ++i) {
        int f = fill[i];
        for (int q = uptr[i]; q < uend[i]; ++q) {
            const uint32_t e = up[q];
            ent[f++] = e;
            ent[fill[e_col(e)]++] = (e & 0xffff0000u) | uint32_t(i);
        }
    }

    // The per-residue marks start at zero; each use restores them to zero.
    std::memset(s.side.need(size_t(L)), 0, size_t(L));
    std::memset(s.bonded.need(size_t(L)), 0, size_t(L));
    return true;
}

// Extreme eigenvalue of the m by m symmetric tridiagonal matrix with diagonal al and off-diagonal be (ib = 1 / be),
// found by Laguerre's iteration from 'from', a point outside the spectrum. Fills v with the unit eigenvector; crowd
// gets |sum of 1 / (t - other eigenvalue)|, which is large when other eigenvalues lie close.
// References: Laguerre's iteration, J. H. Wilkinson, The Algebraic Eigenvalue Problem (1965), ch. 7; B. N. Parlett, The
// Symmetric Eigenvalue Problem (1980).
double extreme(int m, const double* al, const double* be, const double* ib, double from, double* v, double& crowd,
               double nearer = 2) {
    // For the upper end, try the closer starting point 'nearer' first.
    double t = from > 1 ? std::min(from, nearer) : from;
    for (int it = 0;; ++it) {
        // p, p1, p2: scaled characteristic polynomial and its first two derivatives; q, q1, q2: the same one row
        // earlier. The recurrence runs from the last row up, so the successive p are also the eigenvector components.
        double p = 1, p1 = 0, p2 = 0, q = 0, q1 = 0, q2 = 0, norm = 0, least = 1;
        for (int k = m - 1; k >= 0; --k) {
            v[k] = p;
            norm += p * p;
            const double i = k ? ib[k - 1] : 1.0, d = (t - al[k]) * i, b = be[k] * i;
            const double n = d * p - b * q, n1 = d * p1 + (i * p - b * q1), n2 = d * p2 + (2 * i * p1 - b * q2);
            q = p;
            q1 = p1;
            q2 = p2;
            p = n;
            p1 = n1;
            p2 = n2;
            least = std::min(least, p);
            // Rescale everything together to avoid overflow; ratios and the direction of v are unaffected.
            if (__builtin_expect(std::fabs(p) > 1e100, 0)) {
                p *= 1e-100;
                p1 *= 1e-100;
                p2 *= 1e-100;
                q *= 1e-100;
                q1 *= 1e-100;
                q2 *= 1e-100;
                norm *= 1e-200;
                for (int j = k; j < m; ++j) v[j] *= 1e-100;
            }
        }
        // A negative term means the closer start lies inside the spectrum: restart from the safe point.
        if (it == 0 && t != from && least < 0) {
            t = from;
            continue;
        }
        // Laguerre step for a polynomial of degree m.
        const double G = p1 / p, H = G * G - p2 / p,
                     step = m / (G + std::copysign(std::sqrt(std::max(0.0, (m - 1) * (m * H - G * G))), G));
        // Stop when the step is below 1e-12 (the negated test also catches NaN) or after 40 iterations; normalise v and
        // return.
        if (!(std::fabs(step) > 1e-12) || it == 40) {
            norm = 1 / std::sqrt(norm);
            for (int k = 0; k < m; ++k) v[k] *= norm;
            crowd = std::fabs(p2 / (2 * p1));
            return t;
        }
        t -= step;
    }
}

// Single-precision Lanczos solver, 16 rows at a time, for the leading non-trivial eigenvector of D^-1/2 A D^-1/2, where
// A is the sparse contact matrix (rows ptr/col plus diag) and D its row sums; mem and via map a row to its bead, whose
// centre feeds the start vector. Writes D^-1/2 times that vector to x (room for n rounded up to 16) and returns an
// error estimate for x as a share of its largest entry, scaled by K.doubt and capped at K.doubt_most, or 2 if x cannot
// be trusted.
float first_nontrivial(int n, const int32_t* ptr, const uint32_t* col, const int32_t* diag, const int32_t* mem,
                       const int32_t* via, const DomKnobs& K, DomScratch& s, float* x) {
    const int S = (n + 15) / 16, P = S * 16;  // S slices of 16 rows; P = n rounded up to 16
    float *r = s.r.need(size_t(P)), *y0 = s.y0.need(size_t(P)), *w = s.w.need(size_t(P)),
          *start = s.start.need(size_t(P)), *dg = s.dg.need(size_t(P)), *u = s.u.need(size_t(P) + 32);
    int32_t* slice = s.slice.need(size_t(S) + 1);
    long all = 0;
    float lowest = 0;  // Gershgorin bound on minus the lowest eigenvalue
    for (int i = 0; i < n; ++i) {
        int t = diag[i];
        for (int k = ptr[i]; k < ptr[i + 1]; ++k) t += e_a(col[k]);
        all += t;
        y0[i] = float(t);
        dg[i] = float(diag[i]);
    }

    // Padding is 1 during the vector loop below to avoid division by zero; it is cleared afterwards.
    for (int i = n; i < P; ++i) y0[i] = dg[i] = 1;
    {
        // r becomes 1 / sqrt(row sum); y0 becomes the unit trivial eigenvector sqrt(row sum / total).
        const float t = float(1.0 / std::sqrt(double(all)));
        vf low = {};
        for (int i = 0; i < P; i += 16) {
            const vf y = *(vf*)(y0 + i), q = root(y), l = (y - 2.0f * *(vf*)(dg + i)) / y;
            low = l > low ? l : low;
            *(vf*)(r + i) = 1.0f / q;
            *(vf*)(y0 + i) = q * t;
        }
        for (int l = 0; l < 16; ++l) lowest = std::max(lowest, float(low[l]));
    }
    for (int i = n; i < P; ++i) r[i] = y0[i] = dg[i] = 0;
    // Matrix packed for step(): one lane per row of a slice, each op holds one entry per lane whose column falls in a
    // window of u starting at win[op]. A lane is the weight as a float; weights are integers below 32768, so the low
    // mantissa bits are zero and carry the column offset in the window.
    int32_t* ops = s.idx.need((size_t(ptr[n]) + size_t(S)) * 16);
    int32_t* win = s.win.need(size_t(ptr[n]) + size_t(S));
    int n_ops = 0;
    for (int b = 0; b < S; ++b) {
        slice[b] = n_ops;
        alignas(64) int32_t at[16], to[16];
        for (int l = 0; l < 16; ++l) {
            const int i = std::min(b * 16 + l, n);
            at[l] = ptr[i];
            to[l] = ptr[std::min(i + 1, n)];
        }
        // The window spans 16 columns and starts at the lowest column left, so step() uses unaligned loads.
        for (;;) {
            int low = 1 << 30;
            for (int l = 0; l < 16; ++l)
                if (at[l] < to[l]) low = std::min(low, e_col(col[at[l]]));
            if (low == 1 << 30) break;
            int32_t* o = ops + size_t(n_ops) * 16;
            for (int l = 0; l < 16; ++l) {
                o[l] = 0;
                if (at[l] < to[l] && e_col(col[at[l]]) - low < 16) {
                    const float a = float(e_a(col[at[l]]));
                    std::memcpy(o + l, &a, 4);
                    o[l] |= e_col(col[at[l]]) - low;
                    ++at[l];
                }
            }
            win[n_ops++] = low;
        }
        // Pad each slice with an empty op to an even count; the product loop handles two ops per turn.
        if ((n_ops - slice[b]) & 1) {
            std::memset(ops + size_t(n_ops) * 16, 0, 64);
            win[n_ops++] = 0;
        }
    }
    slice[S] = n_ops;
    // Windows load past the last row; the 32 floats of padding after P are zeroed.
    std::memset(u + P, 0, 128);
    {
        // Build the start vector from the geometry; w, u and start hold the bead centres for the moment.
        float *px = w, *py = u, *pz = start;
        for (int i = 0; i < n; ++i) {
            const int q = mem[via ? via[i] : i];
            px[i] = s.cx[size_t(q)];
            py[i] = s.cy[size_t(q)];
            pz[i] = s.cz[size_t(q)];
        }
        for (int i = n; i < P; ++i) px[i] = py[i] = pz[i] = 0;
        vf a = {}, b = {}, d = {};
        for (int i = 0; i < P; i += 16) {
            a += *(vf*)(px + i);
            b += *(vf*)(py + i);
            d += *(vf*)(pz + i);
        }
        const float mx = total(a) / float(n), my = total(b) / float(n), mz = total(d) / float(n);
        // Padding set to the mean adds nothing to the covariance sums.
        for (int i = n; i < P; ++i) {
            px[i] = mx;
            py[i] = my;
            pz[i] = mz;
        }
        vf c0 = {}, c1 = {}, c2 = {}, c3 = {}, c4 = {}, c5 = {};
        for (int i = 0; i < P; i += 16) {
            a = *(vf*)(px + i) - mx;
            b = *(vf*)(py + i) - my;
            d = *(vf*)(pz + i) - mz;
            c0 += a * a;
            c1 += a * b;
            c2 += a * d;
            c3 += b * b;
            c4 += b * d;
            c5 += d * d;
        }
        // One power-iteration step on the covariance matrix from a fixed direction gives a rough longest axis (ux, uy,
        // uz).
        const double c[6] = {total(c0), total(c1), total(c2), total(c3), total(c4), total(c5)},
                     e[3] = {0.6, 0.55, 0.58};
        const double ux = c[0] * e[0] + c[1] * e[1] + c[2] * e[2], uy = c[1] * e[0] + c[3] * e[1] + c[4] * e[2],
                     uz = c[2] * e[0] + c[4] * e[1] + c[5] * e[2];
        const double scale =
            1 / (std::sqrt(ux * ux + uy * uy + uz * uz + 1e-30) * std::sqrt((c[0] + c[3] + c[5]) / n + 1e-30));
        const vi lane = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
        for (int i = 0; i < P; i += 16) {
            // Integer hash of the row index gives reproducible noise; golden is 2^32 divided by the golden ratio.
            const uint32_t golden = uint32_t(8589934592.0 / (1 + std::sqrt(5.0)));
            vu seed = ((vu)(lane + i) + 20261113u) * golden;
            seed ^= seed >> 16;
            seed *= 1664525u;
            seed ^= seed >> 15;
            seed *= golden;
            // Start vector: y0 times (position along the axis + a ramp along the row index + noise scaled by K.noise).
            *(vf*)(start + i) =
                *(vf*)(y0 + i) *
                ((*(vf*)(px + i) - mx) * float(ux * scale) + (*(vf*)(py + i) - my) * float(uy * scale) +
                 (*(vf*)(pz + i) - mz) * float(uz * scale) + __builtin_convertvector(lane + i, vf) * (0.5f / float(n)) -
                 0.25f + __builtin_convertvector((vi)seed, vf) * (K.noise / 2147483648.0f));
        }
    }
    for (int i = n; i < P; ++i) start[i] = 0;
    const int most = 1500;  // cap on the number of Lanczos steps
    s.al.need(most);
    s.be.need(most);
    s.b2.need(most);
    s.s.need(most);
    double *al = s.al.p, *be = s.be.p, *ib = s.b2.p;
    // Budget in floats for stored Lanczos vectors; kept is the number of vectors that fit.
    const size_t KEEP = size_t(1) << K.keep;
    const int kept = std::max<int>(3, int(KEEP / size_t(P)));
    float* V = s.V.need(std::max(KEEP, size_t(3) * P) + size_t(P));
    // Storage of Lanczos vector j: its own slot, or one of three reused slots in ring mode.
    auto vec = [&](int j, bool ring) { return V + size_t(ring ? j % 3 : j) * P; };
    {
        // Remove the trivial component from the start vector and normalise it.
        vf c = {};
        for (int i = 0; i < P; i += 16) c += *(vf*)(y0 + i) * *(vf*)(start + i);
        const float t = total(c);
        vf q = {};
        for (int i = 0; i < P; i += 16) {
            *(vf*)(start + i) -= t * *(vf*)(y0 + i);
            q += *(vf*)(start + i) * *(vf*)(start + i);
        }
        const float l = 1.0f / std::sqrt(total(q));
        for (int i = 0; i < P; i += 16) *(vf*)(start + i) *= l;
    }
    int m = 0;
    bool ring = false;
    double theta = 0, crowd = 0, other, doubt = 0;  // theta: eigenvalue chosen; other: discarded crowd output
    // Pass 0 runs Lanczos and solves the tridiagonal problem. Pass 1 happens only in ring mode: it repeats the same
    // recurrence and adds up x from the coefficients in s.s.
    for (int pass = 0; pass < 2; ++pass) {
        std::memcpy(vec(0, ring), start, size_t(P) * 4);
        for (int i = 0; i < P; i += 16) *(vf*)(u + i) = *(vf*)(start + i) * *(vf*)(r + i);
        if (pass) std::memset(x, 0, size_t(P) * 4);
        // next: step count of the coming convergence check; m0, res0: step count and residual at the previous check.
        int next = std::min(n - 1, K.first), m0 = 0;
        double bound = 1.0 + 1e-4, res0 = 1;  // bound: just above the top of the spectrum, 1
        for (int j = 0;; ++j) {
            // Storage is full: switch to ring mode and move the last two vectors to their ring slots, through w because
            // slots can overlap.
            if (!pass && !ring && j + 1 >= kept) {
                ring = true;
                std::memcpy(w, vec(j - 1, false), size_t(P) * 4);
                std::memmove(vec(j, true), vec(j, false), size_t(P) * 4);
                std::memcpy(vec(j - 1, true), w, size_t(P) * 4);
            }
            const float *v = vec(j, ring), *vp = j ? vec(j - 1, ring) : v;
            if (pass) {
                const float c = float(s.s[size_t(j)]);
                for (int i = 0; i < P; i += 16) *(vf*)(x + i) += c * *(const vf*)(v + i);
                if (j + 1 == m) break;
            }
            vf a = {};
            const float bp = j ? float(be[j - 1]) : 0.f;
            // w = M v - beta * previous v, slice by slice; u holds v * r, and two accumulators hide the FMA latency.
            for (int b = 0, k = 0; b < S; ++b) {
                const int to = slice[b + 1];
                vf t = *(const vf*)(dg + b * 16) * *(const vf*)(u + b * 16), t2 = {};
                for (; k < to; k += 2) {
                    t = step(t, ops + size_t(k) * 16, u + win[k]);
                    t2 = step(t2, ops + size_t(k) * 16 + 16, u + win[k + 1]);
                }
                t = (t + t2) * *(const vf*)(r + b * 16) - bp * *(const vf*)(vp + b * 16);
                *(vf*)(w + b * 16) = t;
                a += t * *(const vf*)(v + b * 16);
            }
            const float aj = total(a);
            vf c = {}, q = {};
            for (int i = 0; i < P; i += 16) {
                const vf t = *(vf*)(w + i) - aj * *(const vf*)(v + i);
                *(vf*)(w + i) = t;
                c += t * *(vf*)(y0 + i);
                q += t * t;
            }
            // The trivial component cj that rounding lets back in is removed at every step; bj is the norm after that
            // removal.
            const float cj = total(c), bj = std::sqrt(std::max(0.f, total(q) - cj * cj)), inv = 1.0f / bj;
            if (!pass) {
                al[j] = aj;
                be[j] = bj;
                ib[j] = 1.0 / double(bj);
                m = j + 1;
                // Forced stop: step cap reached (most, or 4 n), or the recurrence has broken down (tiny bj).
                const bool last = m == most || bj < 1e-5f || m >= 4 * n;
                if (last || m == next) {
                    theta = extreme(m, al, be, ib, bound, s.s.p, crowd, m0 ? theta + res0 : 2);
                    // Residual of the Ritz pair: beta times the last component of the tridiagonal eigenvector.
                    const double res = bj * std::fabs(s.s[size_t(m) - 1]), tol = K.tol;
                    if (last || res < tol) {
                        // Error estimate for the vector: residual (plus a float rounding floor) times the crowding of
                        // nearby eigenvalues.
                        doubt = std::min(K.doubt_most, K.doubt * (res + 2e-7) * crowd);
                        // The bound cannot exclude a negative eigenvalue of larger magnitude: report the result as
                        // untrusted.
                        if (lowest + 1e-4 >= theta) doubt = 2;
                        // Also look at the negative end and take the eigenvalue of larger magnitude; otherwise
                        // recompute s.s, which the extra call overwrote.
                        if (theta < 0.6) {
                            const double low = extreme(m, al, be, ib, -1.0 - 1e-4, s.s.p, other);
                            if (-low > theta) theta = low;
                            else extreme(m, al, be, ib, theta, s.s.p, other);
                        }
                        break;
                    }
                    // Predict from the decay rate of the residual how many more steps are needed, and schedule the next
                    // check at a share of that, within limits.
                    const double pace = std::log(res0 / res) / (m - m0);
                    const int ahead = pace > 1e-3 ? int(K.share * std::log(res / tol) / pace) + 1 : m;
                    next = m + std::max(2, std::min(ahead, std::max(3, K.most * m / (n + 40))));
                    m0 = m;
                    res0 = res;
                }
            }
            float* vn = vec(j + 1, ring);
            for (int i = 0; i < P; i += 16) {
                const vf t = (*(vf*)(w + i) - cj * *(vf*)(y0 + i)) * inv;
                *(vf*)(vn + i) = t;
                *(vf*)(u + i) = t * *(vf*)(r + i);
            }
        }
        // All vectors are still stored: combine them directly and skip the second pass.
        if (!ring) {
            for (int i = 0; i < P; i += 16) {
                vf t = {};
                for (int j = 0; j < m; ++j) t += float(s.s[size_t(j)]) * *(const vf*)(V + size_t(j) * P + i);
                *(vf*)(x + i) = t;
            }
            break;
        }
    }

    // Back from the symmetric form: multiply by D^-1/2.
    for (int i = 0; i < P; i += 16) *(vf*)(x + i) *= *(vf*)(r + i);
    return float(doubt);
}

// Handles a unit whose contact graph is disconnected; returns false and leaves xd unset if it is connected. Otherwise
// xd[p] = component number plus that component's own eigenvector scaled into (-0.25, 0.25), so sorting by xd keeps
// components apart; doubt is raised to the largest estimate over components.
bool pieces(int n, const int32_t* ptr, const uint32_t* col, const int32_t* diag, const int32_t* mem, const DomKnobs& K,
            DomScratch& s, double* xd, float& doubt) {
    int32_t *comp = s.comp.need(size_t(n)), *stack = s.stack.need(size_t(n));
    // Reference: joining of sets, B. A. Galler, M. J. Fischer (1964).
    int parts = 0;
    // Quick connectivity test: start from runs of consecutive touching beads and merge them by union-find, with stack
    // as the parent array.
    for (int p = 0; p < n; ++p) {
        parts += p == 0 || mem[p] != mem[p - 1] + 1 || !s.touch[size_t(mem[p - 1])];
        comp[p] = parts - 1;
    }
    for (int k = 0; k < parts; ++k) stack[k] = k;
    // Root of set k.
    auto head = [&](int k) {
        while (stack[k] != k) k = stack[k];
        return k;
    };
    for (int p = 0; p < n && parts > 1; ++p)
        for (int k = ptr[p]; k < ptr[p + 1]; ++k) {
            const int c = comp[e_col(col[k])];
            if (c != comp[p]) {
                const int a = head(c), b = head(comp[p]);
                if (a != b) {
                    stack[std::max(a, b)] = std::min(a, b);
                    --parts;
                }
            }
        }
    if (parts == 1) return false;
    // Label the connected components by depth-first search.
    std::memset(comp, -1, size_t(n) * 4);
    int sets = 0;
    for (int p = 0; p < n; ++p) {
        if (comp[p] >= 0) continue;
        int top = 0;
        stack[top++] = p;
        comp[p] = sets;
        while (top) {
            const int q = stack[--top];
            for (int k = ptr[q]; k < ptr[q + 1]; ++k) {
                const int c = e_col(col[k]);
                if (comp[c] < 0) {
                    comp[c] = sets;
                    stack[top++] = c;
                }
            }
        }
        ++sets;
    }

    // via: component row to unit row (reuses the search stack); sub: the reverse map; sptr, scol, sdiag: the
    // component's own matrix.
    int32_t *via = s.stack.p, *sub = s.sub.need(size_t(n)), *sptr = s.sptr.need(size_t(n) + 1),
            *sdiag = s.sdiag.need(size_t(n));
    uint32_t* scol = s.scol.need(size_t(ptr[n]) + 1);
    float* xs = s.xs.need(size_t(n) + 16);
    for (int set = 0; set < sets; ++set) {
        int m = 0;
        for (int p = 0; p < n; ++p)
            if (comp[p] == set) {
                sub[p] = m;
                via[m++] = p;
                xd[p] = set;
            }
        if (m < 2) continue;
        sptr[0] = 0;
        for (int i = 0, e = 0; i < m; ++i) {
            const int p = via[i];
            for (int k = ptr[p]; k < ptr[p + 1]; ++k) scol[e++] = (col[k] & 0xffff0000u) | uint32_t(sub[e_col(col[k])]);
            sptr[i + 1] = e;
            sdiag[i] = diag[p];
        }
        doubt = std::max(doubt, first_nontrivial(m, sptr, scol, sdiag, mem, via, K, s, xs));
        double big = 0;
        for (int i = 0; i < m; ++i) big = std::max(big, double(std::fabs(xs[i])));
        // Largest entry becomes 0.24 and the first member is made non-positive, which fixes the sign.
        const double scale = big > 0 ? (xs[0] > 0 ? -0.24 : 0.24) / big : 0;
        for (int i = 0; i < m; ++i) xd[via[i]] += scale * xs[i];
    }
    return true;
}

// Removes runs shorter than L_MIN from the 0/1 labels z[0..n), a stretch with no gap inside: a short inner run takes
// the label of its two neighbours; a short end run is absorbed only if a gap lies at that end (gap_lo, gap_hi). e is
// scratch for run ends and e[-1] must be writable.
inline void mend(uint8_t* z, int n, bool gap_lo, bool gap_hi, int32_t* e, int L_MIN) {
    int runs = 0;
    // e[k] is the end (exclusive) of run k; labels alternate, so only the first label is kept.
    for (int p = 1; p < n; ++p) {
        e[runs] = p;
        runs += z[p] != z[p - 1];
    }
    e[runs++] = n;
    if (runs == 1) return;
    uint8_t first = z[0];
    for (bool moved = true; moved;) {
        moved = false;
        int out = 0, k = 0;
        e[-1] = 0;
        int b = 0;
        while (k < runs) {
            const int end = e[k];
            // Short inner run: fuse it with the previous and the next run.
            if (end - b < L_MIN && b > 0 && end < n) {
                e[out - 1] = b = e[k + 1];
                k += 2;
                moved = true;
            } else {
                e[out++] = b = end;
                ++k;
            }
        }
        runs = out;
        int lo = 0;
        // A short run at an end that is a gap merges into the run next to it. The outer loop repeats all steps until
        // nothing moves.
        if (gap_lo)
            while (runs - lo > 1 && e[lo] < L_MIN) {
                ++lo;
                first ^= 1;
                moved = true;
            }
        if (gap_hi)
            while (runs - lo > 1 && n - e[runs - 2] < L_MIN) {
                --runs;
                e[runs - 1] = n;
                moved = true;
            }
        if (lo) {
            for (int q = lo; q < runs; ++q) e[q - lo] = e[q];
            runs -= lo;
        }
    }

    // Write the surviving runs back as labels.
    for (int k = 0, b = 0; k < runs; b = e[k++], first ^= 1) std::memset(z + b, first, size_t(e[k] - b));
}

// Moves the elements one by one, in the given order, from side 1 to side 0, mends the labels after each move so that no
// segment is shorter than L_MIN, and keeps the cut with the highest tau2 = N0 * (N - N0) / (N * I). Labels of the best
// cut go to s.best; returns false if no cut is valid. gap (n + 1 entries, both ends set) marks chain ends and breaks;
// at_cut, if given with at_cut[0] set, gets the value after each move.
template <int L_MIN>
bool sweep(int n, const int32_t* ptr, const uint32_t* col, const int32_t* atoms, const int32_t* order,
           const uint8_t* gap, DomScratch& s, double& tau2, float* at_cut = nullptr) {
    uint8_t *cur = s.cur.need(size_t(n) + 64), *best = s.best.need(size_t(n) + 64), *z = s.zone.need(size_t(n) + 64);
    // Offset by one because mend() writes e[-1].
    int32_t* e = s.comp.need(size_t(n) + 4) + 1;
    std::memset(cur, 1, size_t(n));
    const size_t words = size_t(n) / 64 + 4;
    // Bit arrays over positions: R raw labels, C mended labels, G gaps. Position p is bit p + 64, so windows that reach
    // below 0 or past n stay inside the arrays.
    uint64_t *R = s.bits.need(3 * words), *C = R + words, *G = C + words;
    std::memset(R, 255, 2 * words * 8);
    std::memset(G, 0, words * 8);
    for (int p = 0; p <= n; ++p) G[(p + 64) >> 6] |= uint64_t(gap[p]) << (p & 63);
    s.flips.clear();
    size_t best_at = 0;
    long I = 0, N0 = 0, N = 0;  // I: weight across the cut; N0, N: atoms on side 0, in all
    int count0 = 0;
    for (int p = 0; p < n; ++p) N += atoms[p];
    bool found = false;
    tau2 = 0;
    double best_mass = 0, best_I = 1;  // best cut as the fraction mass / I, for cheap tests
    // Toggles the mended label of p and updates I, N0 and count0. Every flip is logged so that the best labelling can
    // be replayed at the end.
    auto flip = [&](int p) {
        const uint8_t was = cur[p];
        int d = 0;
        for (int q = ptr[p]; q < ptr[p + 1]; ++q) {
            // Branch-free sign: +a for a neighbour on the side p leaves, -a for one on the other side.
            const int a = e_a(col[q]), other = -int(cur[e_col(col[q])] ^ was);
            d += (a ^ other) - other;
        }
        I += d;
        cur[p] = was ^ 1;
        N0 += was ? atoms[p] : -atoms[p];
        count0 += was ? 1 : -1;
        s.flips.push_back(p);
    };

    // After turn k the first k elements of the order have raw label 0.
    for (int k = 1; k <= n - 1; ++k) {
        const int m = order[k - 1];
        R[(m + 64) >> 6] &= ~(1ULL << (m & 63));
        const int at = m + 32, wd = at >> 6, sh = at & 63;
        // 64 bits of an array for positions m - 32 to m + 31; m itself is bit 32.
        auto window = [&](const uint64_t* B) { return uint64_t((((unsigned __int128)B[wd + 1] << 64) | B[wd]) >> sh); };
        const uint64_t w = window(R), g = window(G);
        // E: bit i set where the label at i differs from the label at i - 1 (a run edge).
        uint64_t E = w ^ (w << 1);
        const uint64_t same = ~(E | g);
        // a9: bit i set if bits i to i + L_MIN - 2 have neither edge nor gap, that is a run of L_MIN equal labels
        // starts at i - 1.
        uint64_t a9 = same;
        if (L_MIN == 10) {
            const uint64_t a2 = same & same >> 1, a4 = a2 & a2 >> 2;
            a9 = a4 & a4 >> 4 & same >> 8;
        } else
            for (int t = 1; t < L_MIN - 1; ++t) a9 &= same >> t;
        // Anchors that mending cannot change: a full-length run or a gap, wholly below m (below) or above m (above,
        // g_hi).
        const uint64_t below = ((a9 >> 1) & ((1ULL << (33 - L_MIN)) - 1)) | (g & 0x1ffffffffULL), g_hi = g >> 33 << 33,
                       above = (a9 >> 1) & (((1ULL << (32 - L_MIN)) - 1) << 33);
        const size_t before = s.flips.size();
        // Fast path: both anchors lie inside the window, so only bits lo to hi - 1 need mending and all work is done on
        // one word.
        if (__builtin_expect(below && (g_hi | above), 1)) {
            const int lo = 63 - __builtin_clzll(below), first_above = __builtin_ctzll(g_hi | above);
            const bool gap_lo = g >> lo & 1, gap_hi = g >> first_above & 1;
            const int hi = gap_hi ? first_above : first_above + L_MIN;
            // hi can be 64, for which the shift would be undefined.
            const uint64_t inside = (hi == 64 ? ~0ULL : (1ULL << hi) - 1) & ~((1ULL << lo) - 1);
            // Keep only the edges strictly inside the region.
            E &= inside & ~(1ULL << lo);
            uint64_t first = w >> lo & 1;
            // Same procedure as mend(), on edge bits: two edges closer than L_MIN enclose a short run and cancel each
            // other.
            for (bool moved = E != 0; moved;) {
                moved = false;
                // Walks the run boundaries in order. Two neighbours less than L_MIN apart enclose a short run, so both
                // are removed and the run joins its surroundings.
                for (uint64_t rest = E; rest & (rest - 1);) {
                    const uint64_t b = rest & -rest, c = (rest ^ b) & -(rest ^ b);
                    if (c < b << L_MIN || b >> (64 - L_MIN)) {
                        E ^= b | c;
                        rest ^= b | c;
                        moved = true;
                    } else rest ^= b;
                }
                // A short run that ends at a chain gap has only one neighbour and takes that neighbour's side.
                if (gap_lo)
                    while (E && __builtin_ctzll(E) - lo < L_MIN) {
                        E &= E - 1;
                        first ^= 1;
                        moved = true;
                    }
                if (gap_hi)
                    while (E && hi - (63 - __builtin_clzll(E)) < L_MIN) {
                        E ^= 1ULL << (63 - __builtin_clzll(E));
                        moved = true;
                    }
            }
            // Prefix XOR turns the boundary bits back into one side bit per position.
            E ^= E << 1;
            E ^= E << 2;
            E ^= E << 4;
            E ^= E << 8;
            E ^= E << 16;
            E ^= E << 32;
            // Only the positions whose mended side differs from the stored one (C) are flipped.
            uint64_t differ = (E ^ -first ^ window(C)) & inside;
            if (differ) {
                C[wd] ^= differ << sh;
                if (sh) C[wd + 1] ^= differ >> (64 - sh);
                for (; differ; differ &= differ - 1) flip(m - 32 + __builtin_ctzll(differ));
            }
        } else {
            // General path, for windows that do not fit in 64 bits.
            // raw(p) is the side of p before mending.
            auto raw = [&](int p) { return uint8_t(R[(p + 64) >> 6] >> (p & 63) & 1); };
            // Widens the window on each side up to a gap or a run of L_MIN equal raw sides, since mending cannot reach
            // past those.
            int lo = m, len = 0;
            while (!gap[lo] && len < L_MIN) {
                --lo;
                len = (len && raw(lo) == raw(lo + 1)) ? len + 1 : 1;
            }
            int hi = m + 1;
            len = 0;
            while (!gap[hi] && len < L_MIN) {
                len = (len && raw(hi) == raw(hi - 1)) ? len + 1 : 1;
                ++hi;
            }
            for (int p = lo; p < hi; ++p) z[p - lo] = raw(p);
            mend(z, hi - lo, gap[lo], gap[hi], e, L_MIN);
            for (int p = lo; p < hi; ++p)
                if (z[p - lo] != cur[p]) {
                    flip(p);
                    C[(p + 64) >> 6] ^= 1ULL << (p & 63);
                }
        }
        if (at_cut) at_cut[k] = at_cut[k - 1];
        // The mended partition did not change, so there is no new value to judge.
        if (s.flips.size() == before && k > 1) continue;
        if (count0 < L_MIN || n - count0 < L_MIN) {
            if (at_cut) at_cut[k] = 0;
            continue;
        }
        const double mass = double(N0) * double(N - N0);
        if (at_cut) at_cut[k] = float(mass) / (float(N) * float(I));
        // Compares mass / I with the best by cross multiplication; the divisions below run only for a tie or an
        // improvement.
        if (found && mass * best_I < best_mass * double(I) * (1 - 1e-9)) continue;
        // tau2 = N0 * N1 / (N * I), with atom counts N0, N1, N and I the contact weight across the cut.
        const double t2 = I <= 0 ? std::numeric_limits<double>::infinity() : mass / double(N) / double(I);
        if (!found || t2 > tau2) {
            found = true;
            tau2 = t2;
            best_at = s.flips.size();
            best_mass = mass;
            best_I = double(I);
        }
    }

    // Rebuilds the best partition by replaying the recorded flips up to the best point.
    std::memset(best, 1, size_t(n));
    for (size_t q = 0; q < best_at; ++q) best[s.flips[q]] ^= 1;
    return found;
}

// Sweep that checks whether the error of the approximate eigenvector can change the result. It swaps nearly tied
// neighbours in the order and sweeps again; on a different result it uses the dense solver or sets s.in_doubt. score
// holds the double keys from pieces() or is null; key holds the 24-bit keys.
bool sure_sweep(int n, const int32_t* ptr, const uint32_t* col, const int32_t* diag, const int32_t* atoms,
                const uint8_t* gap, DomScratch& s, double& tau2, const DomKnobs& K, const double* score,
                const uint32_t* key, float doubt) {
    float* at = s.at_cut.need(size_t(n) + 2);
    at[0] = at[n] = 0;
    int32_t* order = s.order.p;
    const bool found = sweep<10>(n, ptr, col, atoms, order, gap, s, tau2, at);
    const float near = float(tau2) * K.near;  // only cuts with tau2 this close to the best matter
    const double within = 0.24 * doubt;       // doubt on the scale of pieces(), largest value 0.24
    // Doubt on the 24-bit key scale, plus rounding.
    const uint32_t keys = uint32_t(std::min(doubt, 1.f) * 8388607.f) + 2;
    bool any = doubt > 1;  // doubt above 1: skip the check, solve exactly
    // Swaps neighbours in the order whose keys lie within the doubt and that sit next to a cut of nearly the best
    // value.
    for (int k = 1; k < n && doubt <= 1; ++k)
        if ((score ? score[order[k]] - score[order[k - 1]] <= within : key[order[k]] - key[order[k - 1]] <= keys) &&
            std::max(at[k], std::max(at[k - 1], at[k + 1])) >= near) {
            std::swap(order[k - 1], order[k]);
            ++k;
            any = true;
        }
    if (!any) return found;
    uint8_t* kept = s.kept.need(size_t(n));
    std::memcpy(kept, s.best.p, size_t(n));
    double again;
    if (doubt > 1 || sweep<10>(n, ptr, col, atoms, order, gap, s, again) != found ||
        std::memcmp(kept, s.best.p, size_t(n)) != 0) {
        // The dense solver is not used for graphs in several pieces or for large units; the caller is told through
        // in_doubt.
        if (score || n > 1500) {
            s.in_doubt = true;
            return found;
        }
        // Expands the sparse contact matrix to a dense one, solves it in double precision and sweeps in the resulting
        // order.
        std::vector<double> A(size_t(n) * size_t(n), 0.0), x;
        for (int p = 0; p < n; ++p) {
            A[size_t(p) * size_t(n) + size_t(p)] = diag[p];
            for (int k = ptr[p]; k < ptr[p + 1]; ++k) A[size_t(p) * size_t(n) + size_t(e_col(col[k]))] = e_a(col[k]);
        }
        first_nontrivial_dense(n, A, x);
        // Same sign convention as in bisect: member 0 is not positive.
        if (x[0] > 0)
            for (double& v : x) v = -v;
        for (int p = 0; p < n; ++p) order[p] = p;
        std::stable_sort(order, order + n, [&](int a, int b) { return x[size_t(a)] < x[size_t(b)]; });
        return sweep<10>(n, ptr, col, atoms, order, gap, s, tau2);
    }
    return found;
}

// Exhaustive search over all splits into one run of members [a, b) and the rest, needing no eigenvector. Writes the
// best split to s.best and its value to tau2; returns false when no split is allowed.
// Reference: cutting at one or two places, N. Alexandrov, I. Shindyalov, PDP, Bioinformatics 2003.
bool two_cuts(int n, const int32_t* ptr, const uint32_t* col, const int32_t* atoms, const uint8_t* gap, DomScratch& s,
              double& tau2, int l_min) {
    int32_t *step = s.stack.need(size_t(n) + 17), *mass = s.order.need(size_t(n) + 17);
    uint8_t* ok = s.zone.need(size_t(n) + 64);
    mass[0] = 0;
    for (int p = 0; p < n; ++p) {
        int r = 0;
        for (int k = ptr[p]; k < ptr[p + 1]; ++k) r += e_a(col[k]);
        step[p] = r;
        mass[p + 1] = mass[p] + atoms[p];
    }

    // ok[p]: a cut before member p is allowed if p is at a gap or at least l_min members from the nearest gap on both
    // sides.
    for (int p = 0, far = 0; p <= n; ++p) {
        far = gap[p] ? 0 : far + 1;
        ok[p] = far == 0 || far >= l_min;
    }
    for (int p = n, far = 0; p >= 0; --p) {
        far = gap[p] ? 0 : far + 1;
        ok[p] = ok[p] && (far == 0 || far >= l_min);
    }
    const float N = float(mass[n]);
    float bm = 0, bI = 1;
    int ba = -1, bb = -1;
    for (int a = n - 1; a >= 1; --a) {
        // Keeps step[t] equal to the row sum of t minus twice its contacts with members in [a, t), so the sum of step
        // over [a, b) is the contact weight leaving [a, b). Rows are sorted by column, so the scan starts at the end.
        for (int k = ptr[a + 1]; k-- > ptr[a] && e_col(col[k]) > a;) step[e_col(col[k])] -= 2 * e_a(col[k]);
        if (!ok[a] || a + l_min > n) continue;
        int I = 1;  // starts at 1, so the interface is never zero
        for (int t = a; t < a + l_min - 1; ++t) I += step[t];
        const int last = std::min(n, n - l_min + a);  // the rest keeps at least l_min members
        for (int b = a + l_min; b <= last; ++b) {
            I += step[b - 1];
            const float m = float(mass[b] - mass[a]), v = m * (N - m);
            if (__builtin_expect(v * bI > bm * float(I), 0) && ok[b]) {
                bm = v;
                bI = float(I);
                ba = a;
                bb = b;
            }
        }
    }
    if (ba < 0) return false;
    tau2 = double(bm) / double(N) / double(bI);
    uint8_t* best = s.best.need(size_t(n) + 64);
    for (int p = 0; p < n; ++p) best[p] = p >= ba && p < bb;
    return true;
}

// Stable radix sort of the indices 0..n-1 by key, in three passes of 8 bits. Keys must be below 2^24; other is scratch
// of n entries.
// Reference: radix sort, lowest digit first, D. E. Knuth, The Art of Computer Programming, vol. 3, 5.2.5.
void order_by(int n, const uint32_t* key, int32_t* order, int32_t* other) {
    uint32_t c[3][256];
    std::memset(c, 0, sizeof c);
    for (int p = 0; p < n; ++p) {
        ++c[0][key[p] & 255];
        ++c[1][key[p] >> 8 & 255];
        ++c[2][key[p] >> 16];
    }
    uint32_t a = 0, b = 0, d = 0;
    for (int k = 0; k < 256; ++k) {
        uint32_t t = c[0][k];
        c[0][k] = a;
        a += t;
        t = c[1][k];
        c[1][k] = b;
        b += t;
        t = c[2][k];
        c[2][k] = d;
        d += t;
    }
    for (int p = 0; p < n; ++p) order[c[0][key[p] & 255]++] = p;
    for (int k = 0; k < n; ++k) {
        const int p = order[k];
        other[c[1][key[p] >> 8 & 255]++] = p;
    }
    for (int k = 0; k < n; ++k) {
        const int p = other[k];
        order[c[2][key[p] >> 16]++] = p;
    }
}

// Tries to split node u in two. On success it appends two child nodes and their member lists and fills cut_sheet and
// the children's size and possible; otherwise u keeps child0 = -1.
void bisect(const DomIn& in, const DomKnobs& K, DomScratch& s, int u) {
    // n and L count beads; l_min is K.l_min converted from residues to beads, rounded.
    const int beg = s.nodes[size_t(u)].beg, n = s.nodes[size_t(u)].end - beg, L = s.beads,
              l_min = (K.l_min + K.bead / 2) / K.bead;
    if (s.nodes[size_t(u)].size < 2 * K.l_min || n < 2 * l_min) return;
    // Reserves room for the children first, so that mem stays valid when members grows below.
    if (s.members.capacity() < s.members.size() + size_t(n) + 1)
        s.members.reserve(2 * (s.members.size() + size_t(n)) + 1);
    const int32_t* mem = s.members.data() + beg;
    const int32_t *ptr = s.row.p, *diag = s.diag.p, *atoms = s.natoms.p;
    const uint32_t* col = s.ent.p;
    // Extracts the contact matrix of the members only, with columns renumbered to 0..n-1. s.local is -1 everywhere
    // outside this block.
    if (n < L) {
        int32_t *local = s.local.p, *lp = s.ptr.need(size_t(L) + 1), *ld = s.ldiag.need(size_t(L)),
                *la = s.latoms.need(size_t(L));
        uint32_t* lc = s.col.need(size_t(s.row[size_t(L)]) + 17);
        for (int p = 0; p < n; ++p) local[mem[p]] = p;
        int e = 0;
        lp[0] = 0;
        for (int p = 0; p < n; ++p) {
            const int i = mem[p];
            for (int k = ptr[i]; k < ptr[i + 1]; ++k) {
                const int q = local[e_col(col[k])];
                lc[e] = (col[k] & 0xffff0000u) | uint32_t(q & 0xffff);
                e += q >= 0;
            }
            lp[p + 1] = e;
            ld[p] = diag[i];
            la[p] = atoms[i];
        }
        for (int p = 0; p < n; ++p) local[mem[p]] = -1;
        ptr = lp;
        col = lc;
        diag = ld;
        atoms = la;
    }

    // gap[b] refers to the position before member b: set at both ends and at chain breaks between beads that follow
    // each other in the chain.
    uint8_t* gap = s.gap.need(size_t(n) + 1);
    gap[0] = gap[n] = 1;
    for (int b = 1; b < n; ++b) gap[b] = mem[b] == mem[b - 1] + 1 && s.brk[size_t(mem[b])];
    // One buffer holds either the double scores from pieces() or the 24-bit integer keys.
    double* xd = (double*)s.keys2.need(size_t(n));
    const bool by_cuts = K.cuts && n <= 3000;  // two_cuts is O(n^2); larger units use the sweep
    float doubt = 0;
    bool parts = false;
    if (by_cuts) {
    } else if ((parts = pieces(n, ptr, col, diag, mem, K, s, xd, doubt))) {
        // With by_cuts no order is built. Otherwise a contact graph in several pieces is ordered by the scores that
        // pieces() has filled in.
        int32_t* order = s.order.need(size_t(n));
        if (xd[0] > 0)
            for (int p = 0; p < n; ++p) xd[p] = -xd[p];
        for (int p = 0; p < n; ++p) order[p] = p;
        std::stable_sort(order, order + n, [&](int a, int b) { return xd[a] < xd[b]; });
    } else {
        // Connected graph: the eigenvector is quantised to 24-bit keys, with the sign chosen so that member 0 is not
        // positive.
        float* x = s.x.need(size_t(n) + 16);
        doubt = first_nontrivial(n, ptr, col, diag, mem, nullptr, K, s, x);
        float big = 0;
        for (int p = 0; p < n; ++p) big = std::max(big, std::fabs(x[p]));
        const float scale = big > 0 ? (x[0] > 0 ? -8388607.f : 8388607.f) / big : 0;
        uint32_t* key = (uint32_t*)xd;
        for (int p = 0; p < n; ++p) key[p] = uint32_t(std::min(std::max(int32_t(x[p] * scale) + 8388608, 0), 16777215));
        order_by(n, key, s.order.need(size_t(n)), s.stack.need(size_t(n)));
    }
    double tau2 = 0;
    // With K.doubt > 0 the checked sweep is used; it always works with a run length of 10 and needs s.order, which is
    // not built when by_cuts is set. Otherwise sweep is instantiated for the two run lengths in use: 10 (bead 1) and 3
    // (bead 3).
    const bool found = K.doubt > 0 ? sure_sweep(n, ptr, col, diag, atoms, gap, s, tau2, K, parts ? xd : nullptr,
                                                (const uint32_t*)xd, doubt)
                       : by_cuts   ? two_cuts(n, ptr, col, atoms, gap, s, tau2, l_min)
                                   : (l_min == 10  ? sweep<10>(n, ptr, col, atoms, s.order.p, gap, s, tau2)
                                                   : sweep<3>(n, ptr, col, atoms, s.order.p, gap, s, tau2));
    if (!found) return;
    const uint8_t* best = s.best.p;
    bool both = false;
    // Index 1 is the side of member 0, index 2 the other side; 0 means outside this unit. far: contact weight between
    // residues more than 3 apart in the chain, N: atoms, size: residues.
    long far[3] = {0, 0, 0}, N[3] = {0, 0, 0};
    int size[3] = {0, 0, 0};
    const bool flexible = tau2 > (K.cuts ? K.cuts_tau2 : K.tau2_cut);  // weak interface: the split is taken at once
    const int32_t* first = s.first.p;
    uint8_t *side = s.side.p, *bonded = s.bonded.p;
    for (int p = 0; p < n; ++p) {
        const uint8_t k = uint8_t(1 + (best[p] != best[0]));
        N[k] += atoms[p];
        size[k] += first[mem[p] + 1] - first[mem[p]];
        for (int i = first[mem[p]]; i < first[mem[p] + 1]; ++i) side[i] = k;
    }
    if (!flexible) {
        // both is set when some residue of the unit has bond partners on both sides of the cut. The second loop also
        // clears bonded for the next call.
        for (int b = 0; b < in.n_bonds; ++b) {
            const int i = int(in.bonds[b] >> 32), j = int(in.bonds[b] & 0xffffffff);
            bonded[i] |= side[i] ? side[j] : 0;
            bonded[j] |= side[j] ? side[i] : 0;
        }
        for (int b = 0; b < in.n_bonds; ++b) {
            const int i = int(in.bonds[b] >> 32), j = int(in.bonds[b] & 0xffffffff);
            both |= bonded[i] == 3 || bonded[j] == 3;
            bonded[i] = bonded[j] = 0;
        }
    }

    // Sums the same-side contacts at chain separation above 3. Rows of upper are sorted by column, so the scan runs
    // from the end and stops early.
    if (!flexible && !both)
        for (int p = 0; p < n; ++p)
            for (int i = first[mem[p]]; i < first[mem[p] + 1]; ++i) {
                int f = 0;
                for (int k = s.uptr[size_t(i) + 1]; k-- > s.uptr[size_t(i)];) {
                    const int j = e_col(s.upper[size_t(k)]);
                    if (j <= i + 3) break;
                    f += e_a(s.upper[size_t(k)]) & -int(side[j] == side[i]);
                }
                far[side[i]] += f;
            }
    for (int p = 0; p < n; ++p)
        for (int i = first[mem[p]]; i < first[mem[p] + 1]; ++i) side[i] = 0;
    const int c1 = int(s.nodes.size());
    s.nodes.emplace_back();
    s.nodes.emplace_back();
    DomNode& me = s.nodes[size_t(u)];
    me.cut_sheet = int8_t(both | flexible << 1);  // bit 0: both, bit 1: flexible
    me.child0 = c1;
    me.child1 = c1 + 1;
    const size_t base = s.members.size();
    // One spare slot, because the branch-free partition below may write one entry past the end.
    s.members.resize(base + size_t(n) + 1);
    int32_t* to = s.members.data() + base;
    int n0 = 0;
    for (int p = 0; p < n; ++p) {
        to[n0] = mem[p];
        n0 += best[p] == best[0];
    }
    for (int p = 0, k = n0; p < n; ++p) {
        to[k] = mem[p];
        k += best[p] != best[0];
    }
    s.members.pop_back();
    for (int part = 0; part < 2; ++part) {
        DomNode& c = s.nodes[size_t(c1 + part)];
        c.parent = u;
        c.beg = int(base) + (part ? n0 : 0);
        c.end = int(base) + (part ? n : n0);
        c.size = size[part + 1];
        const double g = double(far[part + 1]) / double(N[part + 1]);
        c.possible = g > K.gamma_cut;  // here: compact enough; parse() sets it again
    }
}

int left(const DomIn& in, const DomKnobs& K, DomScratch& s, int u);

// Decides whether the split of node u is accepted, bisecting u first. The answer is stored (judged, accepted).
bool accepted(const DomIn& in, const DomKnobs& K, DomScratch& s, int u) {
    if (s.nodes[size_t(u)].judged) return s.nodes[size_t(u)].accepted;
    s.nodes[size_t(u)].judged = 1;
    const int n = s.nodes[size_t(u)].size;
    if (n < K.s_cut) return false;
    bisect(in, K, s, u);

    // The reference is taken after bisect, which can reallocate s.nodes.
    DomNode& N = s.nodes[size_t(u)];
    if (N.child0 < 0) return false;
    if (N.cut_sheet & 2) {
        // tau2 above the cut-off: accepted
        N.accepted = 1;
        return true;
    }
    if (N.cut_sheet & 1) {
        // a residue is bonded to both sides: rejected
        return false;
    }
    const DomNode &A = s.nodes[size_t(N.child0)], &B = s.nodes[size_t(N.child1)];
    if (A.possible && B.possible) {
        // both children compact: accepted
        N.accepted = 1;
        return true;
    }
    const bool sa = A.size < K.s_dom && !A.possible, sb = B.size < K.s_dom && !B.possible;
    if (!sa && !sb) {
        // no small loose child to ignore: rejected
        return false;
    }

    // A small child that is not compact is ignored. The split is accepted if the other child (the larger one when both
    // are small) itself yields at least two domains.
    const int larger = sa && sb ? (A.size >= B.size ? N.child0 : N.child1) : sa ? N.child1 : N.child0;
    const bool yes = left(in, K, s, larger) >= 2;
    // Indexes again, because left() can grow s.nodes and invalidate N.
    s.nodes[size_t(u)].accepted = yes;
    return yes;
}

// Number of domains left under node u: final parts, reached through accepted splits, that have more than s_dom
// residues.
int left(const DomIn& in, const DomKnobs& K, DomScratch& s, int u) {
    if (!accepted(in, K, s, u)) return s.nodes[size_t(u)].size > K.s_dom;
    const int a = s.nodes[size_t(u)].child0, b = s.nodes[size_t(u)].child1;
    return left(in, K, s, a) + left(in, K, s, b);
}
}  // namespace

bool parse(const DomIn& in, const DomKnobs& K, DomTree& tree, DomScratch& s, bool again) {
    tree.nodes.clear();
    tree.members.clear();
    s.in_doubt = false;
    const int L = in.L;
    if (L == 0) return true;
    if (L > 65535) return false;  // matrix columns are stored in 16 bits
    if (!again) s.counted = false;
    s.nodes.clear();
    s.nodes.emplace_back();
    s.nodes[0].size = L;
    // A chain shorter than s_cut cannot be split and stays a single node without any contact counting.
    const bool cut = L >= K.s_cut;
    if (cut) {
        if (!(again && s.counted) && !count_contacts(in, K.w_h, s)) return false;
        // The counts can be reused by a call with again = true only if deal() leaves them unchanged, that is without
        // bead merging or chain weights.
        s.counted = K.bead == 1 && !K.cuts;
        if (!deal(in, K.bead, K.cuts ? K.cuts_chain : 0, s)) return false;
        std::memset(s.local.need(size_t(L)), -1, size_t(L) * 4);
        s.members.resize(size_t(s.beads));
        s.nodes[0].end = s.beads;
        for (int i = 0; i < s.beads; ++i) s.members[size_t(i)] = i;
        left(in, K, s, 0);
    }

    // Copies the nodes to the output in breadth-first order, renumbers parents and children, and expands beads to
    // residue indices.
    s.queue.assign(1, 0);
    s.nodes[0].reached = 1;
    for (size_t h = 0; h < s.queue.size(); ++h) {
        DomNode N = s.nodes[size_t(s.queue[h])];
        const int n = N.size, from = N.beg, to = N.end;
        const bool down = N.child0 >= 0 && N.accepted;
        if (down) {
            // reached: every split on the way from the root is accepted.
            s.nodes[size_t(N.child0)].reached = s.nodes[size_t(N.child1)].reached = N.reached && N.accepted;
            s.nodes[size_t(N.child0)].parent = s.nodes[size_t(N.child1)].parent = int(h);
            s.queue.push_back(N.child0);
            s.queue.push_back(N.child1);
            N.child0 = int(s.queue.size()) - 2;
            N.child1 = N.child0 + 1;
        } else N.child0 = N.child1 = -1;
        // Final meaning of possible: the whole chain, and every reached node that is split further or has more than
        // s_dom residues.
        N.possible = h == 0 || (N.reached && (N.accepted || n > K.s_dom));
        N.beg = int(tree.members.size());
        N.end = N.beg + n;
        tree.members.resize(size_t(N.end));
        int32_t* m = tree.members.data() + N.beg;
        if (h == 0)
            for (int i = 0; i < L; ++i) m[i] = i;
        else
            for (int k = from; k < to; ++k)
                for (int i = s.first[size_t(s.members[size_t(k)])]; i < s.first[size_t(s.members[size_t(k)]) + 1]; ++i)
                    *m++ = i;
        tree.nodes.push_back(N);
    }

    // The tree is filled in either case; false here means that some split could not be confirmed.
    return !s.in_doubt;
}
}  // namespace io

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Glue between the aligner and the weighing kernels: fills the cells of the dynamic programming matrices, where a cell
// scores one residue pair against a set of anchor pairs of the current alignment. Included only by align.cpp, inside
// namespace qa, after Knobs, Buf, Pairs, V and the kern headers are visible.

namespace {
// Cell weight given to a slot that holds no residue (padding and list entries of -1). It is passed to the kern::see
// routines.
constexpr int NO_RESIDUE = -300;

// Reusable buffers for the functions in this file. One instance per thread; contents do not carry over between calls.
struct CellRoom {
    kern::Seen a, b;    // anchor views of the row side and the column side
    Pairs sample;       // pairs struck() picks from m for kern::sample_net
    Buf<int32_t> list;  // column residues in striped order, -1 = empty
};

// C-alpha coordinates of up to 64 anchor residues of one chain, as separate x, y, z arrays aligned for SIMD loads.
struct Points {
    alignas(64) float x[64], y[64], z[64];
};

// Factor that turns score terms into int16 cell values. The cap 240 / T bounds a cell, which sums over T anchors,
// whatever T is; each unit of shift halves the factor, which keeps sums along long paths in range.
inline float scale_of(int T, int shift) { return std::min(kern::SCALE_MOST, 240.0f / T) / float(1 << shift); }

// Fills H with the cells of a band: R rows from residue i0 of A, 32 columns per row starting at residue j0[r] of B. H
// takes 32 values per row (the caller allocates R + 2 rows); a and b hold the T anchors.
inline void band_cells(const AChain& A, const AChain& B, const Points& a, const Points& b, int T, int i0, int R,
                       const int* j0, int shift, CellRoom& w, int16_t* H) {
    const float s = scale_of(T, shift);
    kern::see(*A.c, i0, R, a.x, a.y, a.z, T, s, 0, NO_RESIDUE, w.a);
    // One contiguous range of B covers all windows, from the first window's start to the last window's end. This
    // requires j0 to be non-decreasing.
    kern::see(*B.c, j0[0], j0[R - 1] + 32 - j0[0], b.x, b.y, b.z, T, s, 0, NO_RESIDUE, w.b);
    kern::weigh_band(w.a, R, w.b, j0, j0[0], H);
}

// Cell source for the full matrix over selected rows and columns. G picks the kern::Cells variant; the caller uses 1
// for T <= 8, 2 for T <= 16, and 0 for larger T.
template <int G>
struct AllCells {
    kern::Cells<G> cells;
    AllCells(const AChain& r, const AChain& c, const Points& pr, const Points& pc, int T, const int* rows, int nr,
             const int* cols, int nc, int S, int shift, CellRoom& w)
        : cells(seen(r, c, pr, pc, T, rows, nr, cols, nc, S, shift, w), w.b) {}

    // Fills w.a (rows) and w.b (columns) before the member cells is built from them; returns w.a. S is the number of
    // columns per SIMD lane, with S * 32 >= nc.
    static const kern::Seen& seen(const AChain& r, const AChain& c, const Points& pr, const Points& pc, int T,
                                  const int* rows, int nr, const int* cols, int nc, int S, int shift, CellRoom& w) {
        const float s = scale_of(T, shift);
        int32_t* list = w.list.need(size_t(S) * 32);
        // Striped layout: lane l of 32 holds the consecutive columns l * S to l * S + S - 1, so block t holds column t
        // of every lane. Slots past nc are -1.
        for (int l = 0, x = 0; l < 32; ++l)
            for (int t = 0; t < S; ++t, ++x) list[t * 32 + l] = x < nc ? cols[x] : -1;
        kern::see_list(*r.c, rows, nr, pr.x, pr.y, pr.z, T, s, 0, NO_RESIDUE, w.a);
        kern::see_blocks(*c.c, list, S * 32, pc.x, pc.y, pc.z, T, s, 0, NO_RESIDUE, w.b);
        return w.a;
    }
    __attribute__((always_inline)) void row(int k) { cells.row(k); }  // selects row k for the following at() calls
    // 32 cells of block s in the selected row.
    __attribute__((always_inline)) V at(int s) const { return cells.at(s * 32); }
};

// Strikes out sampled pairs that fit the rest of the sample badly. at[0..C) are indices into m (C <= 64); the indices
// that survive kern::sample_net go to keep, in order, and their number to kept.
inline void struck(const AChain& A, const AChain& B, const Pairs& m, const int* at, int C, CellRoom& w,
                   int* keep, int& kept) {
    w.sample.resize(size_t(C));
    for (int x = 0; x < C; ++x) w.sample[size_t(x)] = m[size_t(at[x])];
    kept = 0;
    // sample_net returns a bit mask of surviving samples; the loop visits its set bits from the lowest up.
    for (uint64_t left = kern::sample_net(*A.c, *B.c, w.sample.data(), C); left; left &= left - 1)
        keep[kept++] = at[__builtin_ctzll(left)];
}
}  // namespace

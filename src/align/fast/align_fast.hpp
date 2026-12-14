// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Dynamic-programming passes of the SIMD aligner: band windows around a list, the best path in a band, and the best
// path over all chosen rows and columns. Scores are int16 in the caller's scale. Code fragment without includes:
// included inside namespace qa, after align_pass.hpp, by each .cpp that uses it.

namespace {
// One aligned pair: residue of the first chain, residue of the second chain.
typedef std::pair<int32_t, int32_t> Two;

// For each residue i in [i0, i1] of the first chain, sets j0[i - i0] to the first column of a W-wide window of the
// second chain (nB residues) centred on the non-empty, order-keeping list m. Starts never decrease and lie in [0,
// max(0, nB - W)]; stores go in blocks of OWN ints, so j0 needs that much room past the last row.
template <int W>
void windows_of(const Pairs& m, int i0, int i1, int nB, int* j0) {
    const int L = int(m.size()), top = std::max(0, nB - W);
    int prev = 0;  // lower bound that keeps the starts non-decreasing
    j0 -= i0;
    const Two* p = m.data();
    const IW lane = iw(reinterpret_cast<const int32_t*>(&LANE16)), vtop = IW{} + top;
    // Stores OWN starts from residue i on (j0 is indexed by residue number here), clamped to [prev, top]. Values past
    // the end of a stretch are overwritten by the next stretch or fall in the padding.
    auto put = [&](int i, IW c) {
        const IW lo = IW{} + prev;
        c = c > lo ? c : lo;
        *reinterpret_cast<IWu*>(j0 + i) = c < vtop ? c : vtop;
    };

    // Windows for residues in [from, to), centred on the diagonal b - a = off.
    auto line = [&](int from, int to, int off) {
        off -= W / 2;
        for (int i = from; i < to; i += OWN) put(i, lane + (i + off));
        if (to > from) prev = std::min(top, std::max(prev, to - 1 + off));
    };
    int from = i0;
    for (int t = 0;;) {
        const int off = p[t].second - p[t].first;
        // Skips to the last pair on the same diagonal; gaps inside such a stretch need no special care.
        while (t + 1 < L && p[t + 1].second - p[t + 1].first == off) ++t;
        if (t + 1 == L) {
            line(from, i1 + 1, off);
            return;
        }
        const int a1 = p[t].first, b1 = p[t].second, a2 = p[t + 1].first, b2 = p[t + 1].second, apart = (b2 - a2) - off,
                  mid = (b1 + b2) / 2;
        line(from, a1 + 1, off);
        // Unaligned rows between two diagonals: the mean of both diagonals if they are at most 16 apart, otherwise the
        // left diagonal for the first half of the rows and the right one for the second half.
        if (a2 > a1 + 1) {
            const bool close = std::abs(apart) <= 16;
            // If the next diagonal is the lower one, both halves stop at the middle column mid, so the centres do not
            // run backwards.
            const IW most = IW{} + (apart > 0 ? 1 << 30 : mid), least = IW{} + (apart > 0 ? -(1 << 30) : mid);
            for (int i = a1 + 1; i < a2; i += OWN) {
                const IW at = lane + i, le = at + off, ri = le + apart, sum = le + ri;
                // Adding 1 to negative sums makes the shift round toward zero.
                put(i, (close               ? (sum + (sum < 0 ? IW{} + 1 : IW{})) >> 1
                        : 2 * at <= a1 + a2 ? (le < most ? le : most)
                                            : (ri > least ? ri : least)) -
                           W / 2);
            }
            prev = j0[a2 - 1];
        }
        from = a2;
        ++t;
    }
}

// Best order-keeping path through a band. On entry w.H holds R rows of W cell weights, row k covering columns j0[k] to
// j0[k] + W - 1; gaps are free, but every diagonal run must have at least RUN pairs (RUN is 4 or 1). Writes the pairs
// (i0 + row, column) to out, overwrites w.H with best-so-far scores and returns the path score.
template <int W, int RUN = 4>
int band_path(int i0, int R, const int* j0, PassRoom& w, Pairs& out) {
    typedef Row<W> Rw;
    typedef typename Rw::T T;
    int16_t* H = w.H.p;
    uint32_t* bits = w.bits.need(R);  // per row: cells where a run goes on, not starts
    const T none = Rw::all(NONE), zero = Rw::all(0);
    // Hp: best score up to each cell of the previous row. D1, D2, D3: scores of runs of exactly 1, 2, 3 pairs; M: runs
    // of at least RUN pairs, the only ones that may end.
    T Hp = zero, Hd = zero, M = none, D1 = none, D2 = none, D3 = none;
    int before = j0[0];
    for (int k = 0; k < R; ++k) {
        const int d = j0[k] - before;
        before = j0[k];
        const T x = Rw::get(H + size_t(k) * W);
        T Hu;
        // Brings the previous row into this row's lanes. If the window moved by one column, the diagonal neighbour sits
        // in the same lane and only the cell above (Hu) needs a shift.
        if (__builtin_expect(d == 1, 1)) {
            Hd = Hp;
            Hu = down1_held(Hp);
        } else {
            const typename Rw::M mv(std::min(d, W + 1));
            Hd = mv.diagonal_held(Hp, Rw::first(Hd));
            Hu = mv.above_held(Hp);
            M = mv.diagonal(M, none);
            D1 = mv.diagonal(D1, none);
            D2 = mv.diagonal(D2, none);
            D3 = mv.diagonal(D3, none);
        }
        // A full run either goes on (M) or is completed by this cell (a 3-pair run for RUN 4, any earlier best for RUN
        // 1).
        const T in = RUN == 4 ? D3 : Hd;
        bits[k] = gt16(M, in);
        M = add16(max16(M, in), x);
        D3 = add16(D2, x);
        D2 = add16(D1, x);
        D1 = add16(Hd, x);
        // Best over this cell, the cells to its left in this row and the cell above, never below zero.
        Hp = max16(running_max(max16(M, zero)), Hu);
        Rw::put(H + size_t(k) * W, Hp);
    }
    int k = R - 1, j;
    const int total = H[size_t(k) * W + W - 1];
    int v = total;
    // The pairs are written from the back into w.cols, whose 64-bit items have the size of a Two.
    Two* const end = reinterpret_cast<Two*>(w.cols.need(size_t(R) + 1)) + R;
    Two* to = end;
    j = j0[k] + W - 1;
    // Best score up to row k and column j. Moves k up to a row whose window starts at or before j; columns right of the
    // window read the last lane; 0 above the band.
    auto at = [&](int& k, int j) {
        while (k >= 0 && j < j0[k]) --k;
        return k < 0 ? 0 : int(H[size_t(k) * W + std::min(W - 1, j - j0[k])]);
    };

    // The last lane never decreases from row to row, so a binary search finds the first row that reaches the total.
    for (int lo = -1; k - lo > 1;) {
        const int mid = (k + lo) >> 1;
        if (H[size_t(mid) * W + W - 1] == v) k = mid;
        else lo = mid;
    }

    // Walk back: find the first row and leftmost lane that hold v, which is the end of a run, emit that run, then go on
    // from its diagonal predecessor.
    while (v > 0) {
        for (;;) {
            int k2 = k - 1;
            if (at(k2, j) != v) break;
            k = k2;
        }
        // Compare masks carry Rw::BIT bits per lane.
        j = j0[k] + __builtin_ctz(eq16(Rw::get(H + size_t(k) * W), Rw::all(v))) / Rw::BIT;
        const int off = j - k;
        int a = k;
        // Follows the diagonal while the run goes on; the cell where it was completed stands for RUN pairs.
        while (bits[k] >> ((k + off - j0[k]) * Rw::BIT) & 1) --k;
        for (k -= RUN; a > k; --a) *--to = {i0 + a, a + off};
        j = k + off;
        if (k < 0 || j < 0) break;
        v = at(k, j);
    }
    out.assign(to, end);
    return total;
}

// Best order-keeping path over nr chosen rows and nc chosen columns. rows and cols list residue numbers, with pad_r and
// pad_c as filler entries that are never written out; cells.row(i) prepares a row and cells.at(s) returns 32 weights.
// Each run of pairs costs open; turn means rows come from the second chain. With STEP 2 a cell stands for two
// successive pairs and a diagonal move is one row and two columns. Returns the path score.
// Reference: striped layout, M. Farrar, Bioinformatics 23 (2007) 156.
template <int STEP, class Cells>
int full_path(Cells cells, const int* rows, int nr, int pad_r, const int* cols, int nc, int pad_c, int open, bool turn,
              PassRoom& w, Pairs& out) {
    // Striped layout: column c sits in lane c / S of vector c % S, so the left neighbour is the same lane of the
    // previous vector.
    const int S = std::max(STEP, (nc + 31) / 32);
    // H: per row, best score within each lane's block of columns up to vector s (row 0 is zero). M: run scores of the
    // previous row. C: per row, best score over all lower lanes.
    int16_t *H = w.H.need(size_t(nr + 1) * S * 32), *M = w.M.need(size_t(S) * 32), *C = w.C.need(size_t(nr + 1) * 32);
    uint32_t* bits = w.bits.need(size_t(nr) * S);
    uint64_t* d = w.cols.need(size_t(nr) * STEP + 2);
    const V none = all16(NONE), zero = all16(0), vopen = all16(open);
    for (int s = 0; s < S; ++s) {
        st(H + s * 32, zero);
        st(M + s * 32, none);
    }
    st(C, zero);
    // State kept from the row just done. carry: best score left of each lane's block; last, before: run scores of its
    // last and last but one vector; inner: best score up to two columns before each lane's first column (STEP 2 only).
    V carry = zero, last = none, before = none, inner = zero;
    for (int i = 0; i < nr; ++i) {
        cells.row(i);
        const int16_t* Hp = H + size_t(i) * S * 32;
        int16_t* Hn = H + size_t(i + 1) * S * 32;
        uint32_t* b = bits + size_t(i) * S;
        // M1, H1 hold the previous row one column back, M2, H2 the previous row STEP columns back. At the start of a
        // row M comes from the previous row's last vector(s) moved up one lane, H from carry and inner.
        V M1 = up1(last, none), M2 = STEP == 2 ? up1(before, none) : M1, H1 = carry, H2 = STEP == 2 ? inner : carry,
          run = zero, run1 = zero;
        for (int s = 0; s < S; ++s) {
            const V x = cells.at(s);
            // A run either goes on from the diagonal cell (bit set) or opens after the best earlier score.
            const V o = sub16(H2, vopen);
            b[s] = gt16(M2, o);
            before = last;
            last = add16(max16(M2, o), x);
            if (STEP == 2) {
                M2 = M1;
                H2 = H1;
                run1 = run;
            }
            M1 = ld(M + s * 32);
            st(M + s * 32, last);
            H1 = max16(ld(Hp + s * 32), carry);
            run = max16(run, max16(last, H1));
            st(Hn + s * 32, run);
            if (STEP == 1) {
                M2 = M1;
                H2 = H1;
            }
        }
        // Lane l receives the best score of all lanes below l, that is of all columns left of its block.
        carry = running_max(up1(run, zero));
        // Same for a predecessor two columns back: best up to the last but one vector of the lane below.
        if (STEP == 2) inner = up1(max16(run1, carry), zero);
        st(C + size_t(i + 1) * 32, carry);
    }

    // Best score over rows up to i and columns up to lane l, vector s; i = -1 reads the zero row.
    auto at = [&](int i, int s, int l) {
        return int(std::max(H[(size_t(i + 1) * S + s) * 32 + l], C[size_t(i + 1) * 32 + l]));
    };
    int i = nr - 1, s = S - 1, l = 31;
    const int total = nr > 0 ? at(i, s, l) : 0;
    int v = total;
    Two* const end = reinterpret_cast<Two*>(d) + size_t(nr) * STEP + 1;
    Two* to = end;
    // Walk back: go to the first row, then the lowest lane and vector that hold v, emit the run ending there, and go on
    // from its predecessor.
    while (v > 0) {
        while (at(i - 1, s, l) == v) --i;
        while (C[size_t(i + 1) * 32 + l] == v) {
            --l;
            s = S - 1;
        }
        while (s > 0 && H[(size_t(i + 1) * S + s - 1) * 32 + l] == v) --s;
        int c = l * S + s;
        // Each pair is stored first and the pointer moves only if the pair is real, which avoids branches; the buffer
        // has one spare slot in front.
        for (bool on = true; on; c -= STEP) {
            on = bits[size_t(i) * S + s] >> l & 1;
            const int r = rows[i], q = c < nc ? cols[c] : pad_c;
            const bool real = r != pad_r && q != pad_c;
            if (STEP == 2) {
                // The second pair of a STEP 2 cell counts only if both next residues exist and the next column is
                // adjacent.
                to[-1] = turn ? Two(q + 1, r + 1) : Two(r + 1, q + 1);
                to -= real && r + 1 < pad_r && c + 1 < nc && cols[c + 1] == q + 1;
            }
            to[-1] = turn ? Two(q, r) : Two(r, q);
            to -= real;
            --i;
            s -= STEP;
            if (s < 0) {
                s += S;
                --l;
            }
        }
        if (i < 0 || l < 0) break;
        v = at(i, s, l);
    }
    out.assign(to, end);
    return total;
}

// Keeps, in place, the pad entries and the residues whose lowest bit equals that of parity. Returns the new count.
inline int thin(int* v, int n, int pad, int parity) {
    int o = 0;
    for (int k = 0; k < n; ++k) {
        const int x = v[k];
        v[o] = x;
        o += x == pad || ((x ^ parity) & 1) == 0;
    }
    return o;
}

// Doubles every pad entry in place, working from the back, for the two-column step of full_path<2>. v needs room for
// the added entries; returns the new count.
inline int twice(int* v, int n, int pad) {
    int m = 0;
    for (int k = 0; k < n; ++k) m += v[k] == pad;
    for (int k = n - 1, o = n + m - 1; o > k; --k) {
        v[o--] = v[k];
        if (v[k] == pad) v[o--] = pad;
    }
    return n + m;
}
}  // namespace

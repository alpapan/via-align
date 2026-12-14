// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Local alignment with traceback between two filter chains: table fills and path recovery. Included only at the end of
// filter_look.cpp, inside namespace qf; uses its helpers (place_of, doubled, COL).
// Tables hold 16-bit scores in units of 2^shift / UNIT (shift is 0 unless a fill saturated); SIMD
// buffers must be 64-byte aligned. Rows are residues of A sampled every 'step' residues; columns are all residues of B,
// so a match moves one row and 'step' columns.
// References: the outline follows the Foldseek (van Kempen et al., Nat. Biotechnol. 2024) and Reseek (Edgar,
// Bioinformatics 2024) papers; striped layout, M. Farrar, Bioinformatics 23 (2007) 156.

namespace {
// Number of bits by which cell scores are shifted right each time a fill saturates 16 bits and is repeated.
constexpr int COARSE = 3;

// Fill of the row-major tables T (best score ending at a cell) and G (gap state): m+1 rows of W words, row i at
// table row i + 1, column j at word 32 + j. The caller zeroes row 0, the 32 words left of each T row, the one word left
// of each G row, and tile, which keeps per TILE rows the highest match score of each column.
// It handles 16 columns per vector. B.lanes holds COL bytes per 16 columns: 8 vectors of byte pairs and one of 16-bit
// start values.
void fill_256(const FChain& A, const FChain& B, int step, int open, int ext, int add, int shift, int m, int blocks,
              size_t W, int16_t* T, int16_t* G, int16_t* tile) {
    alignas(32) int16_t ramp_[16];
    for (int l = 0; l < 16; ++l) ramp_[l] = int16_t(l * ext);
    // 'last' is a byte-shuffle mask that copies the top word of each 128-bit half to the whole half.
    const __m256i ramp = _mm256_load_si256(reinterpret_cast<const __m256i*>(ramp_)), last = _mm256_set1_epi16(0x0F0E),
                  vo = _mm256_set1_epi16(short(open)), ve = _mm256_set1_epi16(short(ext)),
                  v16 = _mm256_set1_epi16(short(16 * ext)), va = _mm256_set1_epi16(short(add));
    const __m128i sh = _mm_cvtsi32_si128(shift);
    auto ld = [](const int16_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    auto st = [](int16_t* p, __m256i v) { _mm256_store_si256(reinterpret_cast<__m256i*>(p), v); };
    for (int i = 0; i < m; ++i) {
        uint32_t a[8];
        doubled(&A.row[size_t(place_of(i, A.n, step)) * 16], a);
        int16_t *t = T + (i + 1) * W + 32, *g = G + (i + 1) * W + 32, *tl = tile + size_t(i / TILE) * blocks * 32;
        __m256i carry = _mm256_setzero_si256();
        for (int b = 0; b < 2 * blocks; ++b, t += 16, g += 16, tl += 16) {
            const __m256i* r = reinterpret_cast<const __m256i*>(B.lanes.p + size_t(b) * COL);
            __m256i s = _mm256_add_epi16(r[8], va);
            for (int k = 0; k < 8; ++k)
                s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_set1_epi32(int(a[k])), r[k]));
            const __m256i M = _mm256_adds_epi16(ld(t - W - step), _mm256_sra_epi16(s, sh));
            __m256i x = _mm256_add_epi16(_mm256_max_epi16(M, _mm256_subs_epu16(ld(g - W), ve)), ramp);
            // Prefix maximum of the ramped values inside each 128-bit half.
            x = _mm256_max_epu16(x, _mm256_slli_si256(x, 2));
            x = _mm256_max_epu16(x, _mm256_slli_si256(x, 4));
            x = _mm256_max_epu16(x, _mm256_slli_si256(x, 8));
            // The top word of the low half enters the high half; the carry of the previous block enters all lanes.
            __m256i e = _mm256_shuffle_epi8(x, last);
            x = _mm256_max_epu16(_mm256_max_epu16(x, _mm256_permute2x128_si256(e, e, 0x08)), carry);
            e = _mm256_shuffle_epi8(x, last);
            // The last lane, lowered by 16 * ext, is the ramped carry into the next block.
            carry = _mm256_subs_epu16(_mm256_permute2x128_si256(e, e, 0x11), v16);
            x = _mm256_sub_epi16(x, ramp);
            st(g, x);
            st(t, _mm256_max_epi16(M, _mm256_subs_epu16(x, vo)));
            st(tl, _mm256_max_epi16(ld(tl), M));
        }
    }
}

// Striped fill: B is cut into 32 runs of S columns, lane l of vector s is column l * S + s, and the 32 lanes are
// handled as two halves of 16 (index h). Fills rows from..m-1 (table rows from+1..m) of M (match, never below zero),
// G (gap, within a lane) and C (per row, the gap value that enters each lane from the lanes before it). tile has the
// layout and bias of M.
template <int SHIFT, int STEP>
__attribute__((noinline)) void fill_stripes(const FChain& A, const FChain& B, int open, int ext, int add, int from,
                                            int m, int S, int16_t* M, int16_t* G, int16_t* C, int16_t* ramp,
                                            int16_t* tile) {
    typedef __m256i Y;
    auto ld = [](const int16_t* p) { return _mm256_load_si256(reinterpret_cast<const Y*>(p)); };
    auto st = [](int16_t* p, Y v) { _mm256_store_si256(reinterpret_cast<Y*>(p), v); };
    auto all = [](int x) { return _mm256_set1_epi16(short(x)); };

    // Moves v up one lane; the top word of 'before' enters lane 0.
    auto up1 = [](Y v, Y before) { return _mm256_alignr_epi8(v, _mm256_permute2x128_si256(v, before, 0x03), 14); };
    // Stored values are biased by ramp[s] = (s - S) * ext, so the gap decay along a lane becomes a running maximum. A
    // true score of zero is stored as ramp[s].
    const int low = -S * ext;
    for (int s = 0; s < S; ++s) {
        st(ramp + s * 32, all(low + s * ext));
        st(ramp + s * 32 + 16, all(low + s * ext));
    }

    // fall_[l] is the drop of a biased value that moves l + 1 lanes up, capped at 32767.
    alignas(32) int16_t fall_[16];
    for (int l = 0; l < 16; ++l) fall_[l] = int16_t(std::min(32767, S * ext * (l + 1)));
    const Y none = all(-32768), vo = all(open), ve = all(ext), va = all(SHIFT ? add : add + STEP * ext),
            v2 = all(STEP * ext), f1 = all(S * ext), f2 = all(std::min(32767, 2 * S * ext)),
            f4 = all(std::min(32767, 4 * S * ext)), fall = ld(fall_),
            fall8 = _mm256_permute2x128_si256(fall, fall, 0x00), last = all(0x0F0E);
    const size_t W = size_t(S) * 32;
    if (!from) {
        std::memcpy(M, ramp, W * 2);
        std::memcpy(G, ramp, W * 2);
        st(C, none);
        st(C + 16, none);
    }
    for (int i = from; i < m; ++i) {
        uint32_t a[8];
        doubled(&A.row[size_t(place_of(i, A.n, STEP)) * 16], a);
        // A new tile row starts at biased zero.
        if (i % TILE == 0) std::memcpy(tile + size_t(i / TILE) * W, ramp, W * 2);
        Y back[2][4], ends[2];
        // T of the previous row k columns before the start of each lane, taken from stripe S - k of the lane below.
        // Lane 0 gets true zero.
        for (int k = 1; k <= STEP; ++k) {
            const int16_t *mp = M + i * W + (S - k) * 32, *gp = G + i * W + (S - k) * 32;
            Y t[2];
            for (int h = 0; h < 2; ++h)
                t[h] = _mm256_sub_epi16(
                    _mm256_max_epi16(ld(mp + 16 * h),
                                     _mm256_sub_epi16(_mm256_max_epi16(ld(gp + 16 * h), ld(C + i * 32 + 16 * h)), vo)),
                    f1);
            back[0][k - 1] = up1(t[0], all(low - k * ext));
            back[1][k - 1] = up1(t[1], t[0]);
        }
        // Main sweep over the stripes, one half of the lanes at a time.
        for (int h = 0; h < 2; ++h) {
            const int16_t *mp = M + i * W + 16 * h, *gp = G + i * W + 16 * h;
            int16_t *mn = M + (i + 1) * W + 16 * h, *gn = G + (i + 1) * W + 16 * h,
                    *tl = tile + size_t(i / TILE) * W + 16 * h;
            const Y carry = ld(C + i * 32 + 16 * h);
            Y t1 = back[h][0], t2 = back[h][1],
              run = none;
            const uint8_t* col = B.lanes.p + size_t(h) * COL;
            for (int s = 0; s < S; ++s, col += 2 * COL) {
                const Y* r = reinterpret_cast<const Y*>(col);
                // Two accumulators shorten the dependency chain of the eight multiply-adds.
                Y x = _mm256_add_epi16(r[8], va), y = _mm256_maddubs_epi16(_mm256_set1_epi32(int(a[0])), r[0]);
                for (int k = 1; k < 8; k += 2) {
                    x = _mm256_add_epi16(x, _mm256_maddubs_epi16(_mm256_set1_epi32(int(a[k])), r[k]));
                    if (k < 7)
                        y = _mm256_add_epi16(y, _mm256_maddubs_epi16(_mm256_set1_epi32(int(a[k + 1])), r[k + 1]));
                }
                x = _mm256_add_epi16(x, y);
                if (SHIFT) x = _mm256_add_epi16(_mm256_srai_epi16(x, SHIFT), v2);
                const Y mm = _mm256_max_epi16(_mm256_adds_epi16(t2, x),
                                              ld(ramp + s * 32)),
                        up = _mm256_max_epi16(ld(gp + s * 32), carry);
                t2 = t1;
                t1 = _mm256_max_epi16(ld(mp + s * 32), _mm256_sub_epi16(up, vo));
                run = _mm256_max_epi16(run, _mm256_max_epi16(mm, _mm256_sub_epi16(up, ve)));
                st(mn + s * 32, mm);
                st(gn + s * 32, run);
                st(tl + s * 32, _mm256_max_epi16(ld(tl + s * 32), mm));
            }
            ends[h] = run;
        }
        // Carry for the next row: lane-end gap values move one lane up, then a prefix maximum over all 32 lanes with
        // the drop per lane.
        Y c[2] = {_mm256_subs_epi16(up1(ends[0], none), f1), _mm256_subs_epi16(up1(ends[1], ends[0]), f1)};
        for (int h = 0; h < 2; ++h) {
            Y v = c[h];
            v = _mm256_max_epi16(v, _mm256_subs_epi16(_mm256_alignr_epi8(v, none, 14), f1));
            v = _mm256_max_epi16(v, _mm256_subs_epi16(_mm256_alignr_epi8(v, none, 12), f2));
            v = _mm256_max_epi16(v, _mm256_subs_epi16(_mm256_alignr_epi8(v, none, 8), f4));
            // The top word of the low 128 bits spreads over the high 128 bits.
            v = _mm256_max_epi16(
                v, _mm256_subs_epi16(_mm256_shuffle_epi8(_mm256_permute2x128_si256(v, none, 0x02), last), fall8));
            // The finished top lane of the first half spreads over the whole second half.
            if (h) {
                const Y e = _mm256_shuffle_epi8(c[0], last);
                v = _mm256_max_epi16(v, _mm256_subs_epi16(_mm256_permute2x128_si256(e, e, 0x11), fall));
            }
            c[h] = v;
            st(C + (i + 1) * 32 + 16 * h, v);
        }
    }
}
// Maps the run-time shift (0, COARSE or 2 * COARSE) to the matching fill_stripes instance.
template <int STEP>
void fill_by(int shift, const FChain& A, const FChain& B, int open, int ext, int add, int from, int m, int S,
             int16_t* M, int16_t* G, int16_t* C, int16_t* ramp, int16_t* tile) {
    (shift > COARSE ? fill_stripes<2 * COARSE, STEP>(A, B, open, ext, add, from, m, S, M, G, C, ramp, tile)
     : shift        ? fill_stripes<COARSE, STEP>(A, B, open, ext, add, from, m, S, M, G, C, ramp, tile)
                    : fill_stripes<0, STEP>(A, B, open, ext, add, from, m, S, M, G, C, ramp, tile));
}

// Fills rows from..from+s.part-1 (from a multiple of s.part, end capped at m) of the striped table into scratch that
// holds one part at a time. Without 'again' the parts must be filled in rising order, and the last row of the part
// before is saved in s.kept; with 'again' the part is recomputed from that saved row and its tile output goes to spare
// room behind the real tiles.
inline void fill_part(const FChain& A, const FChain& B, int m, int from, bool again, TraceScratch& s) {
    const int S = B.stripes, to = std::min(m, from + s.part);
    const ptrdiff_t V = ptrdiff_t(S) * 32;
    int16_t *M = reinterpret_cast<int16_t*>(s.T.p), *G = reinterpret_cast<int16_t*>(s.G.p),
            *C = reinterpret_cast<int16_t*>(s.C.p), *ramp = C + (m + 1) * 32,
            *tile = reinterpret_cast<int16_t*>(s.tile.p);
    // The last M and G rows of the previous part become row 0 of this part. They are saved in s.kept on the first pass
    // and restored from there on a refill.
    if (from) {
        int16_t* kept = reinterpret_cast<int16_t*>(s.kept.p) + from / s.part * 2 * V;
        if (!again) {
            std::memcpy(kept, M + s.part * V, V * 2);
            std::memcpy(kept + V, G + s.part * V, V * 2);
        }
        std::memcpy(M, kept, V * 2);
        std::memcpy(G, kept + V, V * 2);
    }

    // A refill writes its tile maxima into the spare area behind the real tile rows, which stay untouched.
    if (again) tile += ((m + TILE - 1) / TILE - from / TILE) * V;
    // M and G are moved back by 'from' rows so that the kernel can index them with absolute row numbers.
    fill_by<2>(s.shift, A, B, s.open, s.ext, s.add, from, to, S, M - from * V, G - from * V, C, ramp, tile);
    s.from = from;
}

// Read access to the row-major matrices for paths_back. Each row has W words, starts with 32 words of left padding, and
// row 0 is a zero border, so i and j may be -1.
struct Plain {
    const int16_t *T, *G, *tl;  // cell values, gap values, per-column tile maxima
    size_t W;
    int tile(int r, int blocks, int j) const { return tl[size_t(r) * blocks * 32 + j]; }
    int t(int i, int j) const { return T[(i + 1) * W + 32 + j]; }
    int g(int i, int j) const { return G[(i + 1) * W + 32 + j]; }
};

// Read access to the striped matrices with all rows in memory. Stored values carry the bias ramp[p], and the gap value
// also needs the per-row, per-lane carry in C; both are resolved here. W is the number of words per row.
struct Stripes {
    const int16_t *M, *G, *C, *tl, *ramp;
    const int32_t* at;  // column of B to word position within a row
    size_t W;
    int open;
    int tile(int r, int, int j) const { return tl[r * W + at[j]]; }
    int g(int i, int j) const {
        if (j < 0) return 0;
        const int p = at[j];
        return std::max(G[(i + 1) * W + p], C[(i + 1) * 32 + (p & 31)]) - ramp[p];
    }
    int t(int i, int j) const { return std::max(M[(i + 1) * W + at[j]] - ramp[at[j]], g(i, j) - open); }
};
// Like Stripes, but only s.part rows of M and G are in memory at a time. Rows outside the current part are computed
// again on demand.
struct Parts {
    Stripes x;
    const FChain &A, &B;
    int m;
    TraceScratch& s;
    // Makes sure that row i is in the buffers, refilling the part that holds it from the kept border rows.
    void have(int i) const {
        if (i + 1 < s.from || i >= s.from + s.part) fill_part(A, B, m, std::max(0, i) / s.part * s.part, true, s);
    }
    int tile(int r, int b, int j) const { return x.tile(r, b, j); }
    int g(int i, int j) const {
        if (j < 0) return 0;
        have(i);
        const int p = x.at[j];
        return std::max(x.G[(i + 1 - s.from) * x.W + p], x.C[(i + 1) * 32 + (p & 31)]) - x.ramp[p];
    }
    int t(int i, int j) const {
        const int v = g(i, j) - x.open;
        return std::max(x.M[(i + 1 - s.from) * x.W + x.at[j]] - x.ramp[x.at[j]], v);
    }
};

// Declared here for trace_more; defined at the end of the file. Cells is Plain, Stripes or Parts.
template <class Cells>
int paths_back(const Cells& X, const FChain& A, const FChain& B, int most, int step, int open, int ext, int shift,
               int m, int blocks, TraceScratch& s, std::vector<Path>& out);
}  // namespace

// Fills the local alignment matrices of every step-th residue of A against all residues of B in 16-bit words, then
// hands over to trace_more. A diagonal move is one sampled row and 'step' columns.
int trace(const FChain& A, const FChain& B, int most, TraceScratch& s, std::vector<Path>& out, int upto) {
    const int step = std::min(MOST_STEP, std::max(1, knobs.trace_step));
    int open = int(std::lround(knobs.trace_open * UNIT)),
        ext = std::max(1, int(std::lround(knobs.trace_extend * UNIT))), shift = 0;
    const int add = int(std::lround(knobs.trace_add * UNIT));
    if (A.n < 1 || B.n < 1 || most < 1) return 0;
    // m sampled rows, blocks of 32 columns; a tile is TILE rows by one block.
    const int m = s.m = rows_of(std::max(1, std::min(A.n, upto)), step), blocks = (B.n + 31) / 32,
              tiles = (m + TILE - 1) / TILE * blocks;
    const size_t W = size_t(blocks + 1) * 32;  // row width in words, with 32 words of left padding
    if (B.stripes) {
        const int S = B.stripes;
        const size_t V = size_t(S) * 32, rt = size_t((m + TILE - 1) / TILE);
        // All rows are kept (part = m + 1) if M and G fit in trace_room bytes. Otherwise a part is a multiple of TILE
        // rows that fits in half of that room.
        s.part = size_t(m) * V * 4 <= size_t(knobs.trace_room)
                     ? m + 1
                     : std::max(1, int(size_t(knobs.trace_room) / 2 / (V * 4 * TILE))) * TILE;
        // T has one row to spare.
        s.T.need((s.part + 2) * V * 2);
        s.G.need((s.part + 1) * V * 2);
        s.C.need((m + 1) * 64 + V * 2);                                // 32 carry words per row, then the ramp
        s.tile.need((rt + (s.part > m ? 0 : s.part / TILE)) * V * 2);  // tile rows plus the spare area for refills
        s.kept.need((m / s.part + 1) * V * 4);                         // one M and one G border row per part
        int16_t *ramp = reinterpret_cast<int16_t*>(s.C.p) + (m + 1) * 32, *ts = reinterpret_cast<int16_t*>(s.tile.p);
        s.tiles.resize(size_t(tiles));
        // Fill, and fill again on a coarser scale if a score saturated.
        for (;;) {
            s.open = open;
            s.ext = ext;
            s.add = add;
            s.shift = shift;
            for (int from = 0; from < m; from += s.part) fill_part(A, B, m, from, false, s);
            int top = 0;
            // Removes the ramp bias from the per-column maxima in place and reduces them to one maximum per tile.
            // Within 32 stripes a lane touches two column blocks; the bits of B.next[x] send a lane's value to the
            // second one (hi) instead of the first (lo).
            for (size_t r = 0; r < rt; ++r) {
                int16_t* from = ts + r * V;
                int32_t* best = s.tiles.data() + r * blocks;
                std::fill(best, best + blocks, 0);
                for (int s0 = 0; s0 < S; s0 += 32) {
                    alignas(32) int16_t w[64];
                    const __m256i bit =
                        _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
                    for (int h = 0; h < 2; ++h) {
                        __m256i lo = _mm256_setzero_si256(), hi = lo;
                        for (int x = s0; x < std::min(S, s0 + 32); ++x) {
                            __m256i* p = reinterpret_cast<__m256i*>(from + x * 32 + 16 * h);
                            const __m256i v = _mm256_subs_epi16(*p, *reinterpret_cast<const __m256i*>(ramp + x * 32)),
                                          next = _mm256_cmpeq_epi16(
                                              _mm256_and_si256(_mm256_set1_epi16(short(B.next[size_t(x)] >> (16 * h))),
                                                               bit),
                                              bit);
                            *p = v;
                            lo = _mm256_max_epi16(lo, _mm256_andnot_si256(next, v));
                            hi = _mm256_max_epi16(hi, _mm256_and_si256(next, v));
                        }
                        *reinterpret_cast<__m256i*>(w + 16 * h) = lo;
                        *reinterpret_cast<__m256i*>(w + 32 + 16 * h) = hi;
                    }
                    // Lane l starts at column l * S + s0; lo goes to that column's block and hi to the following block.
                    for (int l = 0; l < 32; ++l) {
                        const int b = std::min(blocks - 1, (l * S + s0) >> 5), b1 = std::min(blocks - 1, b + 1);
                        best[b] = std::max(best[b], int32_t(w[l]));
                        best[b1] = std::max(best[b1], int32_t(w[32 + l]));
                    }
                }
                for (int b = 0; b < blocks; ++b) top = std::max(top, int(best[b]));
            }
            // A top value of 32767 means saturation. Scores and gap costs are then divided by 2^COARSE, at most twice.
            if (top < 32767 || shift > COARSE) break;
            shift += COARSE;
            open >>= COARSE;
            ext = std::max(1, ext >> COARSE);
        }
        s.open = open;
        s.ext = ext;
        s.shift = shift;
        s.found = s.marks = s.best = s.tries = 0;
        return trace_more(A, B, most, s, out);
    }
    // Row-major layout, used when B has no striped columns.
    s.T.need((m + 1) * W * 2);
    s.G.need((m + 1) * W * 2);
    s.tile.need(size_t(tiles) * 64);
    int16_t *T = reinterpret_cast<int16_t*>(s.T.p), *G = reinterpret_cast<int16_t*>(s.G.p),
            *tile = reinterpret_cast<int16_t*>(s.tile.p);
    // Zero borders: row 0, the left padding of T that diagonal reads reach, and the G word left of column 0.
    std::memset(T, 0, W * 2);
    std::memset(G, 0, W * 2);
    for (int i = 1; i <= m; ++i) {
        std::memset(T + i * W, 0, 64);
        G[i * W + 31] = 0;
    }
    s.tiles.resize(size_t(tiles));
    for (;;) {
        std::memset(tile, 0, size_t(tiles) * 64);
        fill_256(A, B, step, open, ext, add, shift, m, blocks, W, T, G, tile);
        int top = 0;
        for (int k = 0; k < tiles; ++k) {
            int16_t v = 0;
            for (int l = 0; l < 32; ++l) v = std::max(v, tile[size_t(k) * 32 + l]);
            s.tiles[size_t(k)] = v;
            top = std::max(top, int(v));
        }
        if (top < 32767 || shift > COARSE) break;
        shift += COARSE;
        open >>= COARSE;
        ext = std::max(1, ext >> COARSE);
    }
    s.open = open;
    s.ext = ext;
    s.shift = shift;
    s.found = s.marks = s.best = s.tries = 0;
    return trace_more(A, B, most, s, out);
}

// Continues the search for paths on the matrices and the search state that trace left in s, choosing the view that fits
// their layout.
int trace_more(const FChain& A, const FChain& B, int most, TraceScratch& s, std::vector<Path>& out) {
    if (A.n < 1 || B.n < 1 || most < 1) return 0;
    const int step = std::min(MOST_STEP, std::max(1, knobs.trace_step)), m = s.m, blocks = (B.n + 31) / 32;
    const int16_t *T = reinterpret_cast<int16_t*>(s.T.p), *G = reinterpret_cast<int16_t*>(s.G.p),
                  *tile = reinterpret_cast<int16_t*>(s.tile.p);
    if (B.stripes) {
        const int16_t* C = reinterpret_cast<int16_t*>(s.C.p);
        const Stripes x{T, G, C, tile, C + (m + 1) * 32, B.at.data(), size_t(B.stripes) * 32, s.open};
        return s.part > m ? paths_back(x, A, B, most, step, s.open, s.ext, s.shift, m, blocks, s, out)
                          : paths_back(Parts{x, A, B, m, s}, A, B, most, step, s.open, s.ext, s.shift, m, blocks,
                                       s, out);
    }
    return paths_back(Plain{T, G, tile, size_t(blocks + 1) * 32}, A, B, most, step, s.open, s.ext, s.shift, m, blocks,
                      s, out);
}
namespace {
// Takes the tile with the highest remaining maximum, finds the cell with that value and walks back to the start of its
// alignment. Repeats until 'most' paths are found or the remaining scores are too low.
template <class Cells>
int paths_back(const Cells& X, const FChain& A, const FChain& B, int most, int step, int open, int ext, int shift,
               int m, int blocks, TraceScratch& s, std::vector<Path>& out) {
    if (int(out.size()) < most) out.resize(size_t(most));
    // MARKS: most walks remembered, one column per row and walk. TRIES: attempts allowed for each path after the first.
    constexpr int MARKS = 8, TRIES = 4;
    int &found = s.found, &marks = s.marks, &best = s.best, &tries = s.tries;
    // The mark table is set up only when a second path is wanted. A single earlier walk is entered from s.cells into
    // slot 0.
    if (most > 1 && marks <= 1) {
        s.mark.assign(size_t(m) * MARKS, -1);
        for (int x = 0; marks && x < s.first; ++x)
            s.mark[size_t(s.cells[size_t(x)].first) * MARKS] = s.cells[size_t(x)].second;
    }
    for (; found < most && marks < MARKS && tries < 1 + TRIES * (most - 1); ++tries) {
        // Highest remaining tile; stop if it is below the share other_share of the best path.
        int v = 0;
        for (const int32_t x : s.tiles) v = std::max(v, int(x));
        const int k = int(std::find(s.tiles.begin(), s.tiles.end(), v) - s.tiles.begin());
        if (v <= 0 || v < knobs.other_share * best) break;
        s.tiles[size_t(k)] = 0;
        // Finds the column from the per-column maxima, then the row within the tile.
        int j = k % blocks * 32;
        while (X.tile(k / blocks, blocks, j) != v) ++j;
        int i = k / blocks * TILE;
        const int end = std::min(m, i + TILE);
        while (i < end && X.t(i, j) != v) ++i;
        if (i == end) continue;
        s.cells.resize(size_t(i) + 1);
        auto* cell_ = s.cells.data();
        int n = 0, from = 0;
        bool met = false;
        for (;;) {
            // Compares j with all 8 marks of row i in two SSE compares.
            if (marks) {
                const __m128i *p = reinterpret_cast<const __m128i*>(&s.mark[size_t(i) * MARKS]), jj = _mm_set1_epi32(j);
                met = _mm_movemask_epi8(_mm_or_si128(_mm_cmpeq_epi32(_mm_loadu_si128(p), jj),
                                                     _mm_cmpeq_epi32(_mm_loadu_si128(p + 1), jj))) != 0;
            }
            // The walk ran into an earlier one; only the score gained after that cell counts.
            if (met) {
                from = X.t(i, j);
                break;
            }
            cell_[n++] = {i, j};
            --i;
            j -= step;
            if (i < 0 || j < 0) break;
            const int t = X.t(i, j);
            if (t <= 0) break;
            int g = X.g(i, j);
            // The value came from a gap: follow the gap up or left, one extension cost per move, to the cell that
            // opened it.
            if (t == g - open)
                for (;; g += ext) {
                    if (X.g(i - 1, j) - ext == g) --i;
                    else if (X.g(i, j - 1) - ext == g) --j;
                    else break;
                }
        }
        // Tiles crossed by the walk give no further end points, and its cells are marked for later walks.
        for (int x = 0; x < n; ++x) {
            const auto& c = cell_[x];
            s.tiles[size_t(c.first / TILE * blocks + (c.second >> 5))] = 0;
            if (most > 1) s.mark[size_t(c.first) * MARKS + marks] = c.second;
        }
        s.first = n;
        ++marks;
        if (!found) best = v;
        // A later path that gains too little on its own is dropped, but its marks stay.
        if (!n || (found && v - from < knobs.other_share * best)) continue;
        Path& o = out[size_t(found++)];
        o.score = (v - from) << shift;  // back on the unshifted scale
        o.m.resize(size_t(n) * step);
        auto* to = o.m.data();
        int la = -1, lb = -1;
        // Cells are stored end first. Each becomes up to 'step' residue pairs around the sampled residue, kept strictly
        // increasing in both chains.
        for (int c = n; c-- > 0;) {
            const int a = place_of(cell_[c].first, A.n, step), b = cell_[c].second;
            for (int d = -(step / 2); d < step - step / 2; ++d)
                if (a + d > la && b + d > lb && a + d < A.n && b + d < B.n) {
                    la = a + d;
                    lb = b + d;
                    *to++ = {la, lb};
                }
        }
        o.m.resize(size_t(to - o.m.data()));
    }
    return found;
}
}  // namespace

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Polishing of a finished alignment: weighs the cells in a 32-column band around the list against a sample of its own
// pairs, takes the best order-keeping path through the band and keeps it only if the trimmed score S rises. All band
// rows are 32 int16 cells wide and 64-byte aligned; scores are scaled to stay inside int16.

#include <stddef.h>
#include <stdint.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include "polish.hpp"
#include "align.hpp"
#include "align_half.hpp"
#include "options.hpp"
#include "weigh.hpp"
namespace qa {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"

// These two headers hold anonymous-namespace helpers and are included inside namespace qa; not all of them are used
// here.
#include "align_pass.hpp"
#include "align_fast.hpp"
#pragma GCC diagnostic pop

// Number of int16 lanes in one 256-bit register.
constexpr int WORDS = 16;

// Vector of WORDS int16 lanes; WordsU is the same type for loads at any 2-byte aligned address.
typedef int16_t Words __attribute__((vector_size(2 * WORDS), may_alias));
typedef int16_t WordsU __attribute__((vector_size(2 * WORDS), aligned(2), may_alias));

// Reusable buffers of polish(), hidden behind PolishRoom. One instance serves one thread at a time.
struct PolishWork {
    PassRoom pass;            // band cells, traceback bits, output pairs
    Buf<int> j0;              // first column of B in the band, per row
    Buf<int16_t> mark;        // unit flags per residue of B
    kern::Seen a, b;          // work space of kern::list_weights
    kern::Scratch kern;
    kern::Pairs next;  // candidate list of the current pass
};
PolishRoom::PolishRoom() : w(new PolishWork) {}
PolishRoom::~PolishRoom() = default;
PolishKnobs PolishKnobs::from_options() {
    PolishKnobs k;
    k.anchors = int(options::number("q_polish_anchors", k.anchors));
    k.beyond = int(options::number("q_polish_beyond", k.beyond));
    k.rise = float(options::number("q_polish_rise", k.rise));
    k.share = float(options::number("q_polish_share", k.share));
    k.least = int(options::number("q_polish_least", k.least));
    k.lone = float(options::number("q_polish_lone", 0));
    k.brief = float(options::number("q_polish_brief", 0));
    k.open = float(options::number("q_polish_open", 0));
    k.add = float(options::number("q_polish_add", 0));
    k.bar = float(options::number("q_written_bar", 0));  // shared option, not a q_polish_ one
    k.passes = int(options::number("q_polish_passes", k.passes));
    return k;
}

namespace {
// Best path through the band in w.H (R rows of 32 cells, row k starting at column j0[k]) with charges on short runs.
// Every run pays c0 to open; a run that ends after 1, 2 or 3 pairs also pays c1, c2 or c3. All charges are in cell
// units. H is overwritten.
void path_by_runs(int i0, int R, const int* j0, int c0, int c1, int c2, int c3, PassRoom& w, kern::Pairs& out) {
    int16_t* H = w.H.p;
    // Four lane masks per row: [0] a long run continues, [1..3] the best run ending here has length 1, 2 or 3.
    uint32_t* bits = w.bits.need(4 * size_t(R));
    // Cells are floored at -3000 and charges capped at 2000 so that the unsaturated int16 sums cannot wrap.
    const V none = all16(NONE), zero = all16(0), low = all16(-3000), p0 = all16(std::min(c0, 2000)),
            p1 = all16(std::min(c1, 2000)), p2 = all16(std::min(c2, 2000)), p3 = all16(std::min(c3, 2000));
    // Hp: best score up to the previous row. M: open run of 4 or more pairs. D1..D3: open run of exactly 1..3 pairs.
    V Hp = zero, Hd = zero, M = none, D1 = none, D2 = none, D3 = none;
    int before = j0[0];
    for (int k = 0; k < R; ++k) {
        const int d = j0[k] - before;
        before = j0[k];
        const V x = max16(ld(H + size_t(k) * 32), low);
        V Hu;
        uint32_t* b = bits + 4 * size_t(k);
        // A window that moves by one column keeps diagonals in the same lane; any other shift realigns all state
        // vectors.
        if (__builtin_expect(d == 1, 1)) {
            Hd = Hp;
            Hu = down1_held(Hp);
        } else {
            const Move mv(std::min(d, 33));
            Hd = mv.diagonal_held(Hp, word0(Hd));
            Hu = mv.above_held(Hp);
            M = mv.diagonal(M, none);
            D1 = mv.diagonal(D1, none);
            D2 = mv.diagonal(D2, none);
            D3 = mv.diagonal(D3, none);
        }
        b[0] = gt16(M, D3);
        // The clamp at NONE stops the sentinel from drifting down and wrapping over many rows.
        M = max16(add16(max16(M, D3), x), none);
        D3 = add16(D2, x);
        D2 = add16(D1, x);
        D1 = add16(sub16(Hd, p0), x);
        // E is the best run ending in this cell over all lengths; a later set bit overrides the earlier ones, so the
        // traceback reads [1], [2], [3] in that order.
        V e = sub16(D3, p3), E = max16(M, e);
        b[3] = gt16(e, M);
        e = sub16(D2, p2);
        b[2] = gt16(e, E);
        E = max16(E, e);
        e = sub16(D1, p1);
        b[1] = gt16(e, E);
        E = max16(E, e);
        // Prefix maximum along the row and the value from the row above stand for free gaps in either chain.
        Hp = max16(running_max(max16(E, zero)), Hu);
        st(H + size_t(k) * 32, Hp);
    }
    int k = R - 1, j = j0[k] + 31, v = H[size_t(k) * 32 + 31];
    // The traceback fills the pair buffer from its end backwards, so the pairs come out in ascending order.
    Two* const end = reinterpret_cast<Two*>(w.cols.need(size_t(R) + 1)) + R;
    Two* to = end;
    // Best score at or before row r and column c. Lowers r to the last row whose window starts at or before column c,
    // reads the last lane if c lies past the window, and gives 0 above the band.
    const auto at = [&](int& r, int c) {
        while (r >= 0 && c < j0[r]) --r;
        return r < 0 ? 0 : int(H[size_t(r) * 32 + size_t(std::min(31, c - j0[r]))]);
    };
    while (v > 0) {
        // Climbs to the first row, then the first lane, that holds v: the cell where the last run ends.
        for (;;) {
            int k2 = k - 1;
            if (at(k2, j) != v) break;
            k = k2;
        }
        const int l = __builtin_ctz(eq16(ld(H + size_t(k) * 32), all16(v)));
        j = j0[k] + l;
        const int off = j - k;
        int a = k;
        const uint32_t* b = bits + 4 * size_t(k);
        // Reads the length of the run; a long run is followed along its diagonal while its lane in mask [0] is set,
        // plus its first four pairs.
        if (b[1] >> l & 1) k -= 1;
        else if (b[2] >> l & 1) k -= 2;
        else if (b[3] >> l & 1) k -= 3;
        else {
            while (bits[4 * size_t(k)] >> (k + off - j0[k]) & 1) --k;
            k -= 4;
        }
        for (; a > k; --a) *--to = {i0 + a, a + off};
        j = k + off;
        if (k < 0 || j < 0) break;
        v = at(k, j);
    }
    out.assign(to, end);
}
}  // namespace
void polish(const flat::Chain& A, const flat::Chain& B, kern::Pairs& m, float& S, std::vector<float>& net,
            const char* ia, const char* ib, int passes, const PolishKnobs& k, PolishRoom& room) {
    // Lane numbers 0, 1, 2 and so on, used to find the lane of a row's current partner.
    Words COUNT;
    for (int l = 0; l < WORDS; ++l) COUNT[l] = int16_t(l);
    constexpr int16_t BARRED = -2000;  // 'none' cell value passed to list_weights
    PolishWork& w = *room.w;
    int16_t* mark = nullptr;
    if (m.size() < 8 || net.size() < m.size() || !(S > 0)) return;
    // ia and ib hold one flag byte per node of each chain's unit tree. Node 0 is the whole chain, so nothing is barred
    // when the two root flags share a set bit. mark holds the flag of the deepest unit of each residue of B, with 64
    // zero words on each side for unaligned vector reads.
    if (ia && ib && !(ia[0] & ib[0])) {
        mark = w.mark.need(size_t(B.n) + 128) + 64;
        std::memset(mark - 64, 0, 2 * (size_t(B.n) + 128));
        for (int j = 0; j < B.n; ++j) mark[j] = ib[B.t_deepest[size_t(j)]];
    }
    for (int pass = 0; pass < passes && m.size() >= 8; ++pass) {
        // The band covers the rows of the list plus k.beyond residues of A at each end.
        const int L = int(m.size()), i0 = std::max(0, m[0].first - k.beyond),
                  i1 = std::min(A.n - 1, m.back().first + k.beyond), R = i1 - i0 + 1;
        // windows_of stores whole vectors, so the buffer has spare room past the last row.
        int* j0 = w.j0.need(size_t(A.n) + 17);
        windows_of<32>(m, i0, i1, B.n, j0);
        int16_t* H = w.pass.H.need(size_t(R + 2) * 32);
        // Number of sampled pairs: the share of L rounded up to a multiple of 8, at least k.least, at most k.anchors
        // and L.
        const int T = std::min({L, k.anchors, std::max(k.least, (int(float(L) * k.share) + 7) & ~7)});
        // Fills H with the cell weights; the requested scale shrinks with S so a whole path fits in int16. The return
        // value is used as cell units per unit of S.
        float scale =
            kern::list_weights(A, B, m.data(), L, i0, R, j0, T, pass, std::min(16.0f, 11000.0f / (S + 50)), BARRED, w.a,
                               w.b, H);
        constexpr int16_t pay = 4000;      // charge on a cell outside the flagged units
        long most = 0;
        const int16_t add = int16_t(std::min(1000.0f, k.add * scale));
        // Adds the bonus per pair, charges cells outside the flagged units, and sums the row maxima as an upper bound
        // on any path score.
        for (int r = 0, x = 0; r < R; ++r) {
            Words high{};
            const int i = i0 + r;
            int16_t* h = H + 32 * size_t(r);
            int own = -1;
            int16_t in = 0;
            if (mark) {
                in = ia[A.t_deepest[size_t(i)]];
                while (x < L && m[x].first < i) ++x;
                if (x < L && m[x].first == i) own = m[x].second - j0[r];  // lane of the pair already in the list
            }
            for (int e = 0; e < 32; e += WORDS) {
                Words v = *(const Words*)(h + e) + add;
                if (mark)
                    // Vector comparisons give all-ones masks. A cell pays unless the flags of its two residues share a
                    // set bit or it is the row's current pair.
                    v -= pay & ((*(const WordsU*)(mark + j0[r] + e) & in) == 0) & (COUNT + int16_t(e) != int16_t(own));
                *(Words*)(h + e) = v;
                high = v > high ? v : high;
            }
            int16_t t = 0;
            for (int l = 0; l < WORDS; ++l) t = std::max(t, int16_t(high[l]));
            most += t;
        }
        // Halves all cells until the bound fits in int16, and keeps scale consistent.
        if (most > 32000) {
            int sh = 1;
            while ((most >> sh) > 32000) ++sh;
            for (int x = 0; x < R * 32; ++x) H[x] = int16_t(H[x] >> sh);
            scale /= float(1 << sh);
        }
        path_by_runs(i0, R, j0, int(k.open * scale), int((k.lone + k.brief) * scale), int(2 * k.brief * scale),
                     int(3 * k.brief * scale), w.pass, w.next);
        if (w.next.size() < 4 || w.next == m) break;
        // Trims the new list, reusing the net values of the pairs kept from m, and gives its S.
        const float now = kern::trim_from(A, B, w.next, m, net.data(), w.kern, k.bar);
        if (!(now > S)) break;
        const bool last = now < S * (1 + k.rise);  // gain too small to justify another pass
        S = now;
        m.swap(w.next);
        // The per-pair net values of the accepted list are read from the scratch vector f.
        net.assign(w.kern.f.begin(), w.kern.f.begin() + long(m.size()));
        if (last) break;
    }
}
}  // namespace qa

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Seeds for the SIMD aligner from local frames of secondary-structure elements: builds the frames of one chain, matches
// the frames of two chains and turns the best matches into starting alignments. Included only by align.cpp, inside
// namespace qa, after the SIMD helper headers. Frame descriptors are 8 bytes per neighbour element, at most 16
// neighbours per frame; unused slots are zero.

namespace {
// Cheap stand-in for exp(-x): (1 - x/8)^8, clamped to 0 for x >= 8.
inline float fall(float x) {
    float e = std::max(0.0f, 1.0f - x * 0.125f);
    e *= e;
    e *= e;
    return e * e;
}

// Turns 16 floats into byte codes centred on 128, rounded and clamped to 1..255. Code 0 stays free for empty slots.
// Works in slices of OWN lanes.
QA_INLINE I16 bytes_of(F16 v) {
    I16 o;
    for (int h = 0; h < 64; h += 4 * OWN) {
        FW u;
        std::memcpy(&u, reinterpret_cast<const char*>(&v) + h, sizeof u);
        const IW x = __builtin_convertvector(128.5f + u, IW), y = x < 255 ? x : IW{} + 255, z = y > 1 ? y : IW{} + 1;
        std::memcpy(reinterpret_cast<char*>(&o) + h, &z, sizeof z);
    }
    return o;
}

// Keeps the first 'left' lanes of v and sets the other lanes to 1e30, so that they never win a minimum search.
QA_INLINE F16 first_so_many(F16 v, int left) {
    for (int h = 0; h < 16; h += OWN) {
        FW u;
        IW l;
        std::memcpy(&u, reinterpret_cast<const char*>(&v) + 4 * h, sizeof u);
        std::memcpy(&l, reinterpret_cast<const char*>(&LANE16) + 4 * h, sizeof l);
        u = l < left ? u : FW{} + 1e30f;
        std::memcpy(reinterpret_cast<char*>(&v) + 4 * h, &u, sizeof u);
    }
    return v;
}

// Builds all frames of chain c into o. A frame is a coordinate system on an element a, oriented by a close partner
// element b, with a byte description of the elements around its origin. Needs o.beg, o.end, o.in, o.el and o.unit
// filled.
void make_frames(const q::Chain& c, AChain& o) {
    const Knobs& k = knobs;
    const int n = c.n, E = int(c.elements.size());
    const float *x = c.x.data(), *y = c.y.data(), *z = c.z.data();
    // Work buffers are thread_local so that they are reused between calls and chains can be prepared in parallel.
    static thread_local std::vector<float> u, ball, dm;
    static thread_local std::vector<Frame> made[2];       // frames by type of element a: 0 helix, 1 the other type
    static thread_local std::vector<uint64_t> second[2];  // 8-byte code of partner b for each frame
    // Element arrays are padded to a multiple of 16, and the q arrays by 16 floats each, so that 16-wide loads may run
    // past the end.
    const int E16 = (E + 15) & ~15;
    u.assign(size_t(6) * n + 64, 0.0f);
    ball.assign(size_t(4) * E16, 0.0f);
    // u: local axis direction per residue. q: smoothed axis point per residue. b: bounding ball of each element (centre
    // and radius).
    float *ux = u.data(), *uy = ux + n, *uz = uy + n, *qx = uz + n, *qy = qx + n + 16, *qz = qy + n + 16,
          *bx = ball.data(), *by = bx + E16, *bz = by + E16, *br = bz + E16;
    for (int e = 0; e < E; ++e) {
        const int b = o.beg[e], f = o.end[e];
        const bool helix = c.elements[e].type == 1;
        for (int r = b; r <= f; ++r) {
            // Axis point: weighted mean of C-alpha positions, over five residues in a helix and three otherwise. The
            // window may reach beyond the element but not beyond the chain.
            float s[3] = {0, 0, 0}, W = 0;
            for (int d = -2; d <= 2; ++d) {
                const int i = r + d;
                const float w = helix               ? (d == -2 || d == 2 ? 0.4f : 1.0f)
                                : d == 0            ? 1.0f
                                : d == -1 || d == 1 ? 0.5f
                                                    : 0.0f;
                if (i < 0 || i >= n) continue;
                s[0] += w * x[i];
                s[1] += w * y[i];
                s[2] += w * z[i];
                W += w;
            }
            qx[r] = s[0] / W;
            qy[r] = s[1] / W;
            qz[r] = s[2] / W;
        }
        const int h = helix ? 4 : 2;
        for (int r = b; r <= f; ++r) {
            // Axis direction: chord between axis points h residues to each side. Near an element end the window slides
            // inwards to keep its full length where the element allows.
            int lo = std::max(b, r - h), hi = std::min(f, r + h);
            while (hi - lo < 2 * h && (lo > b || hi < f)) {
                if (lo > b) --lo;
                else ++hi;
            }
            if (helix && hi - lo >= 5) {
                ++lo;
                --hi;
            }
            const float v0 = qx[hi] - qx[lo], v1 = qy[hi] - qy[lo], v2 = qz[hi] - qz[lo],
                        l = 1 / std::sqrt(v0 * v0 + v1 * v1 + v2 * v2 + 1e-9f);
            ux[r] = v0 * l;
            uy[r] = v1 * l;
            uz[r] = v2 * l;
        }
        // Bounding ball: centred on the middle axis point, radius to the farthest axis point of the element.
        const int m = (b + f) / 2;
        float far = 0;
        for (int r = b; r <= f; ++r)
            far = std::max(far, (qx[r] - qx[m]) * (qx[r] - qx[m]) + (qy[r] - qy[m]) * (qy[r] - qy[m]) +
                                    (qz[r] - qz[m]) * (qz[r] - qz[m]));
        bx[e] = qx[m];
        by[e] = qy[m];
        bz[e] = qz[m];
        br[e] = std::sqrt(far);
    }

    // Bit mask of the elements e to e+15 whose bounding ball comes within r of point p. Bits past the last element are
    // cleared.
    auto within = [&](int e, float px, float py, float pz, float r) {
        const F16 a = f16(bx + e) - px, b = f16(by + e) - py, d = f16(bz + e) - pz, s = f16(br + e) + r;
        return under(a * a + b * b + d * d, s * s) & (E - e >= 16 ? 0xFFFFu : (1u << (E - e)) - 1);
    };

    // Returns the residue of element t whose axis point is closest to p; best receives the squared distance.
    auto nearest = [&](int t, const float* p, float& best) {
        int r = o.beg[t];
        best = 1e30f;
        for (int i = o.beg[t], left = o.end[t] + 1 - i; left > 0; i += 16, left -= 16) {
            const F16 a = f16(qx + i) - p[0], b = f16(qy + i) - p[1], d = f16(qz + i) - p[2],
                      s = first_so_many(a * a + b * b + d * d, left);
            const float m = least(s);
            if (m < best) {
                best = m;
                r = i + first_of(s, m);
            }
        }
        return r;
    };

    // A candidate partner element b of the current element a.
    struct Near {
        float contact, least;  // summed contact weight; least squared distance
        int b, at;             // partner element; offset of its distances in dm
    };
    static thread_local std::vector<Near> near;
    // An element in the surroundings of a frame origin.
    struct Seen {
        float d;   // squared distance from the origin
        int e, r;  // element; its residue closest to the origin
    };
    static thread_local std::vector<Seen> seen;
    for (int t = 0; t < 2; ++t) {
        made[t].clear();
        second[t].clear();
    }

    for (int a = 0; a < E; ++a) {
        const int a0 = o.beg[a], len = o.end[a] - a0 + 1, T = c.elements[a].type - 1;
        near.clear();
        int used = 0;
        // Score factor of the frames on a, from the mean score for the size of the deepest unit (highest set bit of
        // o.in) that holds a, with the size capped at norm_cap.
        const float norm = std::pow(kern::mean_score(std::min(k.norm_cap, o.unit[31 - __builtin_clz(o.in[a])])) * 0.01f,
                                    -0.5f * k.norm1);
        // Collects the partners: elements that come within k.limit of a, prefiltered by bounding balls.
        for (int e0 = 0; e0 < E; e0 += 16)
            for (uint32_t in = within(e0, bx[a], by[a], bz[a], k.limit + br[a]); in; in &= in - 1) {
                const int b = e0 + __builtin_ctz(in);
                if (b == a) continue;
                const int at = used;
                // dm may be reallocated here, so Near records offsets into it, not pointers.
                if (dm.size() < size_t(at) + len + 16) dm.resize(2 * (size_t(at) + len + 16));
                float* d = dm.data() + at;
                float m = 1e30f;
                // d[i] is the squared distance from residue i of a to the closest axis point of b. Lanes past len hold
                // unused values; dm has room for them.
                for (int i = 0; i < len; i += OWN) {
                    const FW X = fw(qx + a0 + i), Y = fw(qy + a0 + i), Z = fw(qz + a0 + i);
                    FW v = FW{} + 1e30f;
                    for (int r = o.beg[b]; r <= o.end[b]; ++r) {
                        const FW p = X - qx[r], s = Y - qy[r], t = Z - qz[r], e = p * p + s * s + t * t;
                        v = e < v ? e : v;
                    }
                    *reinterpret_cast<FWu*>(d + i) = v;
                }
                for (int i = 0; i < len; ++i) m = std::min(m, d[i]);
                if (m < k.limit * k.limit) {
                    float cw = 0;
                    // Contact weight: each residue of a counts exp(-(distance / 10 A)^2), approximately.
                    for (int i = 0; i < len; ++i) cw += fall(d[i] * 0.01f);
                    near.push_back({cw, m, b, at});
                    used += len;
                }
            }
        // Strongest contact first, at most per_b partners. The element index breaks ties to keep the order
        // deterministic.
        std::sort(near.begin(), near.end(), [](const Near& p, const Near& s) {
            return p.contact != s.contact ? p.contact > s.contact : p.b < s.b;
        });
        for (int t = 0; t < int(near.size()) && t < k.per_b; ++t) {
            const int b = near[t].b;
            const float* d = dm.data() + near[t].at;
            float W = 0, R = 0;
            // Origin O: the point on the axis of a at the weighted mean position R of the residues closest to b,
            // interpolated between two axis points.
            for (int i = 0; i < len; ++i) {
                const float w = fall((d[i] - near[t].least) / (k.sigma * k.sigma));
                W += w;
                R += w * i;
            }
            R /= W;
            const int ra = a0 + int(R + 0.5f), r0 = a0 + int(R), r1 = std::min(int(o.end[a]), r0 + 1);
            const float f = R - int(R), O[3] = {qx[r0] + f * (qx[r1] - qx[r0]), qy[r0] + f * (qy[r1] - qy[r0]),
                                                qz[r0] + f * (qz[r1] - qz[r0])};
            float db;
            const int rb = nearest(b, O, db);
            // Axes: ey along the axis of a, ez towards the closest point of b made perpendicular to ey, ex = ey x ez.
            // The frame is dropped when b lies on the axis line.
            const float ey[3] = {ux[ra], uy[ra], uz[ra]};
            float ez[3] = {qx[rb] - O[0], qy[rb] - O[1], qz[rb] - O[2]};
            const float along = ez[0] * ey[0] + ez[1] * ey[1] + ez[2] * ey[2];
            for (int s = 0; s < 3; ++s) ez[s] -= along * ey[s];
            float l = ez[0] * ez[0] + ez[1] * ez[1] + ez[2] * ez[2];
            if (l < 1e-4f) continue;
            l = 1 / std::sqrt(l);
            for (float& s : ez) s *= l;
            const float ex[3] = {ey[1] * ez[2] - ey[2] * ez[1], ey[2] * ez[0] - ey[0] * ez[2],
                                 ey[0] * ez[1] - ey[1] * ez[0]};
            seen.clear();
            // Lists the elements within k.reach of the origin, in element order. The partner b is always listed and a
            // itself never.
            for (int e0 = 0; e0 < E; e0 += 16)
                for (uint32_t in =
                         within(e0, O[0], O[1], O[2], k.reach) | (b >= e0 && b < e0 + 16 ? 1u << (b - e0) : 0u);
                     in; in &= in - 1) {
                    const int s = e0 + __builtin_ctz(in);
                    if (s == a) continue;
                    if (s == b) {
                        seen.push_back({db, b, rb});
                        continue;
                    }
                    float e;
                    const int r = nearest(s, O, e);
                    if (e < k.reach * k.reach) seen.push_back({e, s, r});
                }
            // Keeps b and the closest others up to 16 entries, then restores element order.
            if (seen.size() > 16) {
                std::sort(seen.begin(), seen.end(), [b](const Seen& p, const Seen& s) {
                    return (p.e == b) != (s.e == b) ? p.e == b : p.d != s.d ? p.d < s.d : p.e < s.e;
                });
                seen.resize(16);
                std::sort(seen.begin(), seen.end(), [](const Seen& p, const Seen& s) { return p.e < s.e; });
            }
            made[T].emplace_back();
            Frame& F = made[T].back();
            std::memset(&F, 0, sizeof F);
            // Element and residue numbers fit int16_t because prepare() skips chains of 32000 residues or more.
            F.a = int16_t(a);
            F.ra = int16_t(ra);
            F.k = int16_t(seen.size());
            F.rank = int16_t(t);
            F.norm = norm;
            I16 at = {}, kind = {};
            F16 dd = {};
            for (int s = 0; s < F.k; ++s) {
                const int e = seen[s].e;
                at[s] = seen[s].r;
                dd[s] = seen[s].d;
                // Type of e and whether it follows a: 0, 85, 170, 255.
                kind[s] = 85 * ((c.elements[e].type - 1) * 2 + (e > a));
                // Weight: element length, capped at k.longest.
                F.w[s] = uint8_t(std::min(o.end[e] - o.beg[e] + 1, k.longest));
                F.res[s] = int16_t(seen[s].r);
                // Two bits per entry: how far the element index looked up from the residue (o.el) lies above e, capped
                // at 3.
                F.back |= uint32_t(std::min(3, o.el[size_t(seen[s].r)] - e)) << (2 * s);
            }
            // Position and axis direction of each listed element. The scale sc shrinks positions with distance, so that
            // far elements are compared more loosely.
            const F16 px = gather(qx, at) - O[0], py = gather(qy, at) - O[1], pz = gather(qz, at) - O[2],
                      vx = gather(ux, at), vy = gather(uy, at), vz = gather(uz, at),
                      sc = k.xs * k.r0 / (k.r0 + root(dd));
            // live is all ones in the first F.k lanes. w0 packs position x, y, z and direction x in frame axes as
            // bytes; w1 packs direction y, z and the kind; the top byte stays 0.
            const I16 live = (LANE16 - F.k) >> 31,
                      w0 = (bytes_of(sc * (px * ex[0] + py * ex[1] + pz * ex[2])) |
                            bytes_of(sc * k.ys * (px * ey[0] + py * ey[1] + pz * ey[2])) << 8 |
                            bytes_of(sc * (px * ez[0] + py * ez[1] + pz * ez[2])) << 16 |
                            bytes_of(k.ds * (vx * ex[0] + vy * ex[1] + vz * ex[2])) << 24) &
                           live,
                      w1 = (bytes_of(k.ds * (vx * ey[0] + vy * ey[1] + vz * ey[2])) |
                            bytes_of(k.ds * (vx * ez[0] + vy * ez[1] + vz * ez[2])) << 8 | kind << 16) &
                           live;
            // Interleaves w0 and w1 so that each entry is 8 consecutive bytes of F.e.
            const I16 lo = __builtin_shuffle(w0, w1, I16{0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23}),
                      hi = __builtin_shuffle(w0, w1, I16{8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31});
            std::memcpy(F.e, &lo, 64);
            std::memcpy(F.e + 64, &hi, 64);
            // Copies the code of partner b to a dense array, used as a fast first test between frames.
            for (int s = 0; s < F.k; ++s)
                if (seen[s].e == b) {
                    uint64_t g;
                    std::memcpy(&g, F.e + 8 * s, 8);
                    second[T].push_back(g);
                }
        }
    }

    // Stores the frames in o, type 0 then type 1; o.from holds the limits of the two groups.
    const size_t h = made[0].size(), s = made[1].size();
    o.from[0] = 0;
    o.from[1] = int(h);
    o.from[2] = int(h + s);
    o.second_at[0] = 0;
    o.second_at[1] = int((h + 7) & ~size_t(7));  // each group starts at a multiple of 8 entries
    if (h + s) {
        Frame* F = o.frame.need(h + s, true);
        std::copy(made[0].begin(), made[0].end(), F);
        std::copy(made[1].begin(), made[1].end(), F + h);
        // Eight spare zeroed entries allow loads of 8 codes at the end of the array.
        uint64_t* g = o.second.need(o.second_at[1] + s + 8, true);
        std::memset(g, 0, o.second.n * 8);
        std::copy(second[0].begin(), second[0].end(), g);
        std::copy(second[1].begin(), second[1].end(), g + o.second_at[1]);
        o.rank.resize(h + s);
        // Low 7 bits: rank of the partner by contact. Bit 7: the frame has more than 8 entries.
        for (size_t x = 0; x < h + s; ++x) o.rank[x] = uint8_t(F[x].rank | (F[x].k > 8 ? 128 : 0));
    }
}

// One matched pair of secondary-structure elements, with the residue of each that is aligned to the other.
struct Match {
    int16_t q, t, ra, rb;  // elements in A and B, then their anchor residues
    int v;                 // score this match adds to its chain of matches
};

// A seed alignment from one pair of frames: an ordered chain of element matches and its score.
struct Start {
    float score;
    int n;
    Match m[17];  // n matches, ascending in both chains; at most 16 + 1
};

// Frame pairs that pass the first filter are collected and scored in batches of about this size.
constexpr int TESTS = 256;

// Reusable working memory of frame_starts; start and order also carry its result.
struct FrameRoom {
    // A pair of frames (indices into A.frame and B.frame) and its set-comparison score.
    struct Hit {
        int score, fa, fb;
    };
    Hit test[TESTS + 64];                          // current batch; one 64-frame block may overshoot
    int16_t small[TESTS + 65], large[TESTS + 65];  // batch indices: B frame has <= 8 or > 8 entries
    std::vector<int32_t> rows;                     // frames of A that take part
    std::vector<Hit> hit;                          // best pairs so far, descending score
    std::vector<Start> start;                      // one seed per entry of hit
    std::vector<int> order;                        // indices into start, best first
};

// Compares the frames of A and B and builds seeds. Returns the count of distinct seeds, at most want; they are
// w.start[w.order[0..count)], best first. tests is increased by the number of frame pairs scored.
int frame_starts(const AChain& A, const AChain& B, int want, int best_of, int per_a, FrameRoom& w, long& tests) {
    const Knobs& k = knobs;
    w.hit.clear();
    // Score a pair must exceed to enter w.hit; rises once best_of pairs are held.
    int bar = -1000000;
    const V first = all64(k.first), wide = all64(k.match + k.miss), miss = all64(k.miss);
    // Total order on frame pairs; breaks ties between seeds of equal score so that the ranking is deterministic.
    auto better = [](const FrameRoom::Hit& x, const FrameRoom::Hit& y) {
        return x.score != y.score ? x.score > y.score : x.fa != y.fa ? x.fa < y.fa : x.fb < y.fb;
    };

    // Warms the cache for the element and unit tables that the seed-building stage further down reads.
    __builtin_prefetch(A.beg.data());
    __builtin_prefetch(A.end.data());
    __builtin_prefetch(B.beg.data());
    __builtin_prefetch(B.end.data());
    __builtin_prefetch(A.in.data());
    __builtin_prefetch(B.in.data());
    __builtin_prefetch(A.unit.data() + 32);
    __builtin_prefetch(B.unit.data() + 32);
    int listed = 0, smalls = 0, larges = 0;
    w.hit.reserve(size_t(best_of) + 1);
    // Scores the batch. Each entry of the B frame takes its smallest byte distance (sum of absolute differences over 8
    // bytes) to any entry of the A frame; the result is weighted by element length.
    auto score_listed = [&] {
        tests += listed;
        for (int x = 0; x < smalls; ++x) {
            FrameRoom::Hit& t = w.test[w.small[x]];
            const Frame &F = A.frame.p[t.fa], &G = B.frame.p[t.fb];
            const uint64_t* e = reinterpret_cast<const uint64_t*>(F.e);
            const V b0 = ld(G.e);
            V m0 = sad(b0, all64(e[0]));
            for (int r = 1; r < F.k; ++r) m0 = min16(m0, sad(b0, all64(e[r])));
            const V w0 = bytes_to64(G.w);
            // The saturating subtraction caps the penalty of an unmatched entry at k.miss per unit of weight.
            t.score = int((sum64(madd16(subu16(wide, m0), w0)) - sum64(madd16(miss, w0))) * F.norm * G.norm);
        }
        for (int x = 0; x < larges; ++x) {
            FrameRoom::Hit& t = w.test[w.large[x]];
            const Frame &F = A.frame.p[t.fa], &G = B.frame.p[t.fb];
            const uint64_t* e = reinterpret_cast<const uint64_t*>(F.e);
            const V b0 = ld(G.e), b1 = ld(G.e + 64);
            V a = all64(e[0]), m0 = sad(b0, a), m1 = sad(b1, a);
            for (int r = 1; r < F.k; ++r) {
                a = all64(e[r]);
                m0 = min16(m0, sad(b0, a));
                m1 = min16(m1, sad(b1, a));
            }
            const V w0 = bytes_to64(G.w), w1 = bytes_to64(G.w + 8);
            t.score = int((sum64(add16(madd16(subu16(wide, m0), w0), madd16(subu16(wide, m1), w1))) -
                           sum64(madd16(miss, add16(w0, w1)))) *
                          F.norm * G.norm);
        }
        // Insertion into the sorted list of the best_of highest scores; equal scores keep their order of arrival.
        for (int x = 0; x < listed; ++x)
            if (w.test[x].score > bar) {
                w.hit.push_back(w.test[x]);
                int p = int(w.hit.size()) - 1;
                for (; p > 0 && w.hit[p - 1].score < w.test[x].score; --p) w.hit[p] = w.hit[p - 1];
                w.hit[p] = w.test[x];
                if (int(w.hit.size()) > best_of) w.hit.pop_back();
                if (int(w.hit.size()) == best_of) bar = w.hit.back().score;
            }
        listed = smalls = larges = 0;
    };

    // Only frames whose central elements have the same type are compared.
    for (int T = 0; T < 2; ++T) {
        const int nb = B.from[T + 1] - B.from[T], b0 = B.from[T];
        if (!nb) continue;
        // sa is offset so that it can be indexed by the global frame number of A.
        const uint64_t *sb = B.second.p + B.second_at[T], *sa = A.second.p + A.second_at[T] - A.from[T];
        const uint8_t* rb = B.rank.data();
        int taken = 0;
        if (int(w.rows.size()) < A.from[2]) w.rows.resize(size_t(A.from[2]));
        int32_t* rows = w.rows.data();
        // Branch-free selection of the frames of A whose rank is below per_a.
        for (int fa = A.from[T]; fa < A.from[T + 1]; ++fa) {
            rows[taken] = fa;
            taken += (A.rank[fa] & 127) < per_a;
        }
        for (int x = 0; x < taken; ++x) {
            const int fa = rows[x];
            const V a0 = all64(sa[fa]);
            const uint8_t* pa = A.frame.p[fa].e;
            __builtin_prefetch(pa);
            __builtin_prefetch(pa + 64);
            __builtin_prefetch(pa + 128);
            for (int g = 0; g < nb; g += 64) {
                uint64_t m = 0;
                const int left = std::min(64, nb - g);
                // First filter: the 8-byte descriptions of the two defining second elements must be closer than
                // k.first. Eight B frames per step; the zero padding of B.second makes the overrun safe.
                for (int y = 0; y < left; y += 8) m |= uint64_t(lt64(sad(ld(sb + g + y), a0), first)) << y;
                if (left < 64) m &= (1ull << left) - 1;
                for (; m; m &= m - 1) {
                    const int fb = b0 + g + __builtin_ctzll(m), big = rb[fb] >> 7;
                    const uint8_t* p = B.frame.p[fb].e;
                    __builtin_prefetch(p);
                    __builtin_prefetch(p + 64 * big);
                    __builtin_prefetch(p + 128);
                    // Written to both lists; only the counter of the right list advances.
                    w.small[smalls] = w.large[larges] = int16_t(listed);
                    smalls += 1 - big;
                    larges += big;
                    w.test[listed++] = {0, fa, fb};
                }
                if (listed >= TESTS) score_listed();
            }
        }
    }
    score_listed();
    const int N = int(w.hit.size());
    if (int(w.start.size()) < N) w.start.resize(N);
    // Upper limit on candidate element matches per frame pair.
    constexpr int MOST = 64;
    Match mt[MOST];
    alignas(64) int sum[MOST], mq[MOST], mtt[MOST], dx[MOST], dy[MOST], dz[MOST], mw[MOST];
    const V over = all64(k.match + k.over);
    int from[MOST];
    for (int h = 0; h < N; ++h) {
        __builtin_prefetch(A.frame.p[w.hit[h].fa].res);
        __builtin_prefetch(B.frame.p[w.hit[h].fb].res);
    }
    alignas(64) uint64_t sd[16];
    // For each kept frame pair: list candidate element matches, then find the best order-preserving chain of them.
    for (int h = 0; h < N; ++h) {
        const Frame &F = A.frame.p[w.hit[h].fa], &G = B.frame.p[w.hit[h].fb];
        const V b0 = ld(G.e), b1 = ld(G.e + 64);
        int n = 0, lead = -1;
        for (int r = 0; r <= F.k; ++r) {
            // The match of the two central elements is inserted at its place in chain order of A.
            if (lead < 0 && (r == F.k || A.element(F, r) > F.a)) {
                lead = n;
                dx[n] = dy[n] = dz[n] = 0;
                mw[n] = std::min({A.end[F.a] - A.beg[F.a] + 1, B.end[G.a] - B.beg[G.a] + 1, k.longest});
                mt[n++] = {F.a, G.a, F.ra, G.ra, k.match / 2 * mw[lead]};
            }
            if (r == F.k) break;
            const V a = all64(reinterpret_cast<const uint64_t*>(F.e)[r]), s0 = sad(b0, a), s1 = sad(b1, a);
            // Bit s is set when entry s of G lies within k.match + k.over of entry r of F.
            unsigned m = (lt64(s0, over) | lt64(s1, over) << 8) & ((1u << G.k) - 1);
            if (!m) continue;
            st(sd, s0);
            st(sd + 8, s1);
            // One slot stays free for the match of the central elements.
            for (; m && n < MOST - 1; m &= m - 1) {
                const int s = __builtin_ctz(m);
                // Position mismatch of this match in byte units, used to judge agreement between linked matches.
                dx[n] = F.e[8 * r] - G.e[8 * s];
                dy[n] = F.e[8 * r + 1] - G.e[8 * s + 1];
                dz[n] = F.e[8 * r + 2] - G.e[8 * s + 2];
                mw[n] = std::min(F.w[r], G.w[s]);
                // Value of a match: k.match minus the byte distance, per unit of the smaller weight, plus the miss
                // penalty of both entries taken back. It is negative for distances well beyond k.match.
                mt[n++] = {A.element(F, r), B.element(G, s), F.res[r], G.res[s],
                           (k.match - int(sd[s])) * std::min(F.w[r], G.w[s]) + k.miss * (F.w[r] + G.w[s]) / 2};
            }
        }
        for (int i = 0; i < n; ++i) {
            mq[i] = mt[i].q;
            mtt[i] = mt[i].t;
            sum[i] = 0;
        }
        // Padding to a multiple of 16 lanes; element number 32767 fails the order test.
        for (int i = n; i < ((n + 15) & ~15); ++i) {
            mq[i] = mtt[i] = 32767;
            dx[i] = dy[i] = dz[i] = mw[i] = sum[i] = 0;
        }
        int best = 0;
        // Dynamic programming over matches: the best predecessor j comes earlier in both chains. The link term is
        // positive while the position mismatches of the two matches differ by less than k.step and negative beyond; a
        // predecessor is taken only if its total is positive.
        for (int i = 0; i < n; ++i) {
            int top = 0, who = -1;
            // Sixteen candidates per step. Lanes at or beyond i are read too; matches are sorted by element of A, so
            // those lanes fail the order test and give zero.
            for (int j = 0; j < i; j += 16) {
                auto size = [](IW x) { return x < 0 ? -x : x; };
                I16 v;
                for (int h = 0; h < 16; h += OWN) {
                    auto at = [&](const int* p) { return iw(p + j + h); };
                    const IW wj = at(mw),
                             u = (at(sum) +
                                  ((k.step - size(at(dx) - dx[i]) - size(at(dy) - dy[i]) - size(at(dz) - dz[i])) *
                                       (wj < mw[i] ? wj : mw[i] + IW{}) * k.link >>
                                   2)) &
                                 (at(mq) < mq[i]) & (at(mtt) < mtt[i]);
                    std::memcpy(reinterpret_cast<char*>(&v) + 4 * h, &u, sizeof u);
                }
                const int m = greatest(v);
                if (m > top) {
                    top = m;
                    who = j + first_of(v, m);
                }
            }
            sum[i] = top + mt[i].v;
            from[i] = who;
            if (sum[i] > sum[best]) best = i;
        }
        Start& s = w.start[h];
        s.n = 0;
        // Traceback; v becomes the increment of each match, link term included.
        for (int i = best; i >= 0; i = from[i]) {
            s.m[s.n] = mt[i];
            s.m[s.n++].v = sum[i] - (from[i] < 0 ? 0 : sum[from[i]]);
        }
        std::reverse(s.m, s.m + s.n);
        s.score = float(sum[best]);
        // Half of k.miss per unit of weight for every entry of F inside unit u of A and every entry of G inside unit v
        // of B. The value of a match contains the same amount with the opposite sign, so only unmatched entries lower
        // the score.
        auto left = [&](int u, int v) {
            int t = 0;
            for (int r = 0; r < F.k; ++r) t += F.w[r] & -int(A.in[A.element(F, r)] >> u & 1);
            for (int r = 0; r < G.k; ++r) t += G.w[r] & -int(B.in[B.element(G, r)] >> v & 1);
            return t * k.miss / 2;
        };
        s.score -= left(0, 0);
        // Best size-normalised score over all pairs of units that contain the two central elements, counting only
        // matches inside both units.
        if (k.norm2 > 0) {
            s.score = -1e9f;
            uint32_t ia[17], ib[17];
            for (int z = 0; z < s.n; ++z) {
                ia[z] = A.in[s.m[z].q];
                ib[z] = B.in[s.m[z].t];
            }
            for (uint32_t x = A.in [F.a]; x; x &= x - 1)
                for (uint32_t y = B.in [G.a]; y; y &= y - 1) {
                    const int u = __builtin_ctz(x), v = __builtin_ctz(y);
                    int t = 0;
                    for (int z = 0; z < s.n; ++z) t += s.m[z].v & -int(ia[z] >> u & ib[z] >> v & 1);
                    s.score = std::max(s.score, (t - left(u, v)) * A.unit[32 + u] * B.unit[32 + v]);
                }
        }
    }
    w.order.resize(N);
    for (int h = 0; h < N; ++h) w.order[h] = h;
    std::sort(w.order.begin(), w.order.end(), [&](int x, int y) {
        return w.start[x].score != w.start[y].score ? w.start[x].score > w.start[y].score : better(w.hit[x], w.hit[y]);
    });
    int out = 0;
    // Drops twins: seeds that share more than the fraction k.overlap of their matches with a better seed already kept.
    for (int h = 0; h < N && out < want; ++h) {
        const Start& s = w.start[w.order[h]];
        bool twin = false;
        for (int d = 0; d < out && !twin; ++d) {
            const Start& t = w.start[w.order[d]];
            int shared = 0;
            for (int x = 0, y = 0; x < s.n && y < t.n;) {
                if (s.m[x].q == t.m[y].q) {
                    shared += s.m[x].t == t.m[y].t;
                    ++x;
                    ++y;
                } else if (s.m[x].q < t.m[y].q) ++x;
                else ++y;
            }
            twin = shared > k.overlap * s.n;
        }
        if (!twin) w.order[out++] = w.order[h];
    }
    return out;
}

// Turns a seed into residue pairs: each match gives an ungapped run of up to knobs.arm residues on either side of its
// anchor residues, inside both elements. Pairs that would break the order are skipped.
inline void skeleton(const AChain& A, const AChain& B, const Start& s, Pairs& out) {
    out.clear();
    for (int x = 0; x < s.n; ++x) {
        const Match& t = s.m[x];
        const int lo = std::min({knobs.arm, t.ra - A.beg[t.q], t.rb - B.beg[t.t]}),
                  hi = std::min({knobs.arm, A.end[t.q] - t.ra, B.end[t.t] - t.rb});
        for (int d = -lo; d <= hi; ++d)
            if (out.empty() || (t.ra + d > out.back().first && t.rb + d > out.back().second))
                out.emplace_back(t.ra + d, t.rb + d);
    }
}
}  // namespace

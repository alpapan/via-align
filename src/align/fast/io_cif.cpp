// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast reader for the _atom_site table of an mmCIF file whose rows all have the same fixed width. Short fields are
// handled as 8-byte little-endian words (first character in the low byte) and rows as 64-bit byte masks. Any file that
// does not fit this layout makes read_cif return false. Loads of 8 and 64 bytes run past field ends, so the text buffer
// keeps spare room on both sides.

#include <stddef.h>
#include <stdint.h>
#include <vector>
#include <system_error>
#include "io_cif.hpp"
#include <charconv>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <cerrno>
#include <initializer_list>

namespace io {
namespace {

// Bit set with one bit per byte of a table row.
typedef unsigned __int128 u128;
constexpr int PAGE = 4096;      // bytes; buffer alignment that O_DIRECT reads need
constexpr int CHUNK = 1 << 17;  // bytes read per step; the buffer stays in CPU cache
constexpr int WIDEST = 128;     // row width in bytes, newline included, stays below this

// Unaligned load of 8 characters; p[0] ends up in the low byte.
inline uint64_t load8(const char* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// blank64: bit k is set when the unsigned byte p[k] is at most top, for k in 0..63. differ64: bit k is set when p[k] !=
// q[k].
inline uint64_t blank64(const char* p, char top = ' ') {
    const __m256i s = _mm256_set1_epi8(top), a = _mm256_loadu_si256((const __m256i*)p),
                  b = _mm256_loadu_si256((const __m256i*)(p + 32));
    // There is no unsigned byte compare here, so max(x, top) == top stands for x <= top.
    return uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(a, s), s)))) |
           uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_max_epu8(b, s), s)))) << 32;
}
inline uint64_t differ64(const char* p, const char* q) {
    return ~(uint64_t(uint32_t(_mm256_movemask_epi8(
                 _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)p), _mm256_loadu_si256((const __m256i*)q))))) |
             uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i*)(p + 32)),
                                                                      _mm256_loadu_si256((const __m256i*)(q + 32))))))
                 << 32);
}

// Eight space characters and eight '0' characters as words.
constexpr uint64_t BLANKS = 0x2020202020202020ULL, NOUGHTS = 0x3030303030303030ULL;

// Parses an unsigned number with 1 to 4 integer digits and exactly 3 decimals, left-justified and blank-padded in w,
// and returns it times 1000. Makes bad non-zero if the text has any other form.
inline int32_t thousandths(uint64_t w, uint64_t& bad) {
    // Zero-byte search on w xor '.'; the lowest flagged byte is exact, and k is its index (7 if there is no point).
    const uint64_t p = w ^ 0x2e2e2e2e2e2e2e2eULL, point = (p - 0x0101010101010101ULL) & ~p & 0x8080808080808080ULL;
    const unsigned k = unsigned(__builtin_ctzll(point | 1ULL << 63)) >> 3;
    if (k - 1 > 3) {
        bad |= 1;
        return 0;
    }

    // Everything after the third decimal must be blank.
    if (k < 4) bad |= (w ^ BLANKS) >> (8 * (k + 4));
    // Shift the point to byte 4 and fill the freed low bytes with '0'.
    w = w << (32 - 8 * k) | NOUGHTS >> 32 >> (8 * k);
    // Squeeze the point out, put a '0' in the freed low byte, and turn the eight characters into digit values.
    w = ((w & 0xFFFFFF0000000000ULL) | (w & 0xFFFFFFFFULL) << 8 | 0x30) ^ NOUGHTS;
    // Adding 0x76 carries into the top bit of any byte above 9.
    bad |= ((w + 0x7676767676767676ULL) | w) & 0x8080808080808080ULL;
    // Combine the eight digits pairwise: by 10, then by 100, then by 10000.
    w = (w * 2561) >> 8;
    w = ((w & 0x00FF00FF00FF00FFULL) * 6553601) >> 16;
    return int32_t(((w & 0x0000FFFF0000FFFFULL) * 42949672960001ULL) >> 32);
}

// Converts n coordinate words, each with an optional leading '-', to signed thousandths. Returns false if any word is
// not in the form thousandths() accepts.
bool numbers(const uint64_t* w, int32_t* out, size_t n) {
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        const int neg = (w[i] & 255) == '-';
        // (x ^ -neg) + neg negates x when neg is 1, without a branch.
        out[i] = (thousandths(neg ? w[i] >> 8 | 0x20ULL << 56 : w[i], bad) ^ -neg) + neg;
    }
    return !bad;
}

// Returns the field at p, limited by mask, with every byte at or below ' ' set to zero. This is the form stored in Key.
inline uint64_t item(const char* p, uint64_t mask) {
    const uint64_t w = load8(p) & mask, solid = ((w & 0x7f7f7f7f7f7f7f7fULL) + 0x5f5f5f5f5f5f5f5fULL) | w;
    return w & (((solid & 0x8080808080808080ULL) >> 7) * 255);
}

// Non-zero when w contains a single or double quote character.
inline uint64_t quoted(uint64_t w) {
    const uint64_t a = w ^ 0x2222222222222222ULL, b = w ^ 0x2727272727272727ULL;
    return (((a - 0x0101010101010101ULL) & ~a) | ((b - 0x0101010101010101ULL) & ~b)) & 0x8080808080808080ULL;
}

// Slow path for atom names: strips a matching pair of quotes and returns the first five characters, blank-padded.
inline uint64_t odd_name(const char* p) {
    int n = 0;
    while ((unsigned char)p[n] > ' ') ++n;
    if (n >= 2 && (p[0] == '\'' || p[0] == '"') && p[n - 1] == p[0]) {
        ++p;
        n -= 2;
    }
    char b[8];
    std::memset(b, ' ', 8);
    std::memcpy(b, p, size_t(n < 5 ? n : 5));
    return load8(b);
}

// Compile-time blank-padded word of a short string, the form in which atom names are compared.
constexpr uint64_t word(const char* s) {
    uint64_t v = 0x2020202020202020ULL;
    for (int i = 0; s[i]; ++i) v = (v & ~(0xFFULL << (8 * i))) | uint64_t(s[i]) << (8 * i);
    return v;
}

}  // namespace

// Works on c.sure, the per-residue confidence of a predicted model; when it is empty nothing is removed. Keys of
// removed residues stay in c.keys with site = -1.
// References: meaning of the confidence column, Jumper et al. 2021 and Varadi et al. 2022; leaving out residues under a
// confidence threshold as in Foldseek's manual.
bool drop_loose(Cif& c, float under, int run, int edge, int least) {
    const int n = int(c.sure.size());
    std::vector<char> out(size_t(n), 0);
    int gone = 0;
    // Walk over maximal runs [b, e) on the same side of the threshold. Long low runs are marked, but edge residues stay
    // next to each neighbouring kept run.
    for (int b = 0, e; b < n; b = e) {
        for (e = b + 1; e < n && (c.sure[size_t(e)] < under) == (c.sure[size_t(b)] < under);) ++e;
        if (c.sure[size_t(b)] < under && e - b >= run)
            for (int k = b + (b ? edge : 0); k < e - (e < n ? edge : 0); ++k) {
                out[size_t(k)] = 1;
                ++gone;
            }
    }

    // The structure is left untouched when nothing is marked or too few residues would remain.
    if (!gone || n - gone < least) return false;
    int32_t to = 0, atoms = 0;
    // Compact all per-residue and per-atom arrays in place; source and target ranges can overlap, hence memmove.
    for (int i = 0; i < n; ++i) {
        const size_t u = size_t(i), v = size_t(to);
        const int32_t b = c.beg[u], m = c.beg[u + 1] - b;
        if (out[u]) {
            c.keys[size_t(c.key_of[u])].site = -1;
            continue;
        }
        c.keys[size_t(c.key_of[u])].site = to;
        c.key_of[v] = c.key_of[u];
        c.sure[v] = c.sure[u];
        for (size_t d = 0; d < 3; ++d) c.ca[3 * v + d] = c.ca[3 * u + d];
        for (auto* x : {&c.ax, &c.ay, &c.az}) std::memmove(x->data() + atoms, x->data() + b, size_t(m) * 4);
        if (!c.exact.empty())
            std::memmove(c.exact.data() + 3 * size_t(atoms), c.exact.data() + 3 * size_t(b), size_t(m) * 24);
        c.beg[v] = atoms;
        atoms += m;
        ++to;
    }
    c.sites = to;
    c.atoms = atoms;
    c.key_of.resize(size_t(to));
    c.sure.resize(size_t(to));
    c.ca.resize(3 * size_t(to));
    c.beg.resize(size_t(to) + 1);
    c.beg[size_t(to)] = atoms;
    return true;
}

// When set, read_cif keeps file data out of the page cache (O_DIRECT, or dropping the pages on close).
bool cold = false;

// Probes whether the first page of the file is in the page cache without triggering disk reads. A file that cannot be
// opened or probed counts as cached.
bool cached(const char* path) {
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return true;
    char b;
    iovec v{&b, 1};
    unsigned char in = 1;
    // Switch off read-ahead so that the probe itself does not pull pages in.
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    // RWF_NOWAIT fails with EAGAIN when the page is absent; on any other error mincore on a mapping is asked instead.
    if (::preadv2(fd, &v, 1, 0, RWF_NOWAIT) < 0) {
        if (errno == EAGAIN) in = 0;
        else if (void* m = ::mmap(nullptr, PAGE, PROT_READ, MAP_SHARED, fd, 0); m != MAP_FAILED) {
            if (::mincore(m, PAGE, &in) != 0) in = 1;
            ::munmap(m, PAGE);
        }
    }
    ::close(fd);
    return in & 1;
}

// Takes the column positions from the first data row and checks with byte masks that every later row has the same
// layout. Coordinates are collected as words and converted in batches; with general set they are parsed one by one as
// doubles.
bool read_cif(const char* path, Cif& c, bool general) {
    c.keys.clear();
    c.sites = 0;
    c.atoms = 0;
    c.key_of.clear();
    c.ca.clear();
    c.ca_atom.clear();
    c.beg.clear();
    c.exact.clear();
    c.sure.clear();
    const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    // Closes fd on every exit path. In cold mode without O_DIRECT it first asks the kernel to drop the file's cached
    // pages.
    struct Closer {
        int fd;
        bool direct;  // O_DIRECT is in force on fd
        ~Closer() {
            if (cold && !direct) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            ::close(fd);
        }
    } closer{fd, cold && ::fcntl(fd, F_SETFL, O_DIRECT) == 0};

    // One chunk plus three pages: room for page alignment, for the rows carried over in front of the chunk, and for
    // wide loads past its end.
    if (c.text.size() < size_t(CHUNK + 3 * PAGE)) c.text.assign(size_t(CHUNK + 3 * PAGE), ' ');
    // Reads until CHUNK bytes are in or the file ends. Returns the byte count, or -1 on a read error.
    auto chunk = [&](char* to) -> ssize_t {
        ssize_t have = 0;
        while (have < CHUNK) {
            const ssize_t r = ::read(fd, to + have, size_t(CHUNK - have));
            // A failed direct read switches fd back to buffered mode and tries again.
            if (r < 0 && closer.direct) {
                closer.direct = false;
                ::fcntl(fd, F_SETFL, 0);
                continue;
            }
            if (r < 0) return -1;
            if (r == 0) break;
            have += r;
        }
        return have;
    };

    // Page-aligned read target, as O_DIRECT needs. At least one page lies in front of it for carried-over rows, and one
    // after the chunk for wide loads.
    char* const buf = c.text.data() + 2 * PAGE - uintptr_t(c.text.data()) % PAGE;
    ssize_t got = chunk(buf);
    if (got <= 0) return false;
    bool last = got < CHUNK;
    const char *p = buf, *end = buf + got;
    // The _atom_site items the reader looks for; col[k] is the position of item k in the loop header, -1 if absent.
    enum { GROUP, TYPE, ATOM, COMP, ASYM, SEQ, INS, X, Y, Z, AUTH_SEQ, ITEMS };
    static const char* const names[ITEMS] = {"group_PDB",     "type_symbol",  "label_atom_id",     "label_comp_id",
                                             "label_asym_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x",
                                             "Cartn_y",       "Cartn_z",      "auth_seq_id"};
    int col[ITEMS];
    for (int& k : col) k = -1;
    int items = 0, col_b = -1;  // header items counted; position of B_iso_or_equiv
    bool loop = false, model = false;
    // Header: only blank lines, comments, a data_ line, one loop_ and _atom_site names are accepted. It must fit in the
    // first chunk.
    for (;;) {
        const char* e = (const char*)std::memchr(p, '\n', size_t(end - p));
        if (!e) return false;
        size_t n = size_t(e - p);
        while (n && (unsigned char)p[n - 1] <= ' ') --n;
        if (n == 0 || p[0] == '#' || (!loop && n >= 5 && !std::memcmp(p, "data_", 5))) {
            p = e + 1;
            continue;
        }
        if (!loop) {
            if (n != 5 || std::memcmp(p, "loop_", 5)) return false;
            loop = true;
            p = e + 1;
            continue;
        }
        if (p[0] != '_') break;
        if (n < 12 || std::memcmp(p, "_atom_site.", 11)) return false;
        for (int k = 0; k < ITEMS; ++k)
            if (col[k] < 0 && std::strlen(names[k]) == n - 11 && !std::memcmp(p + 11, names[k], n - 11)) col[k] = items;
        if (n == 25 && col_b < 0 && !std::memcmp(p + 11, "B_iso_or_equiv", 14)) col_b = items;
        // The B column is read as the per-residue value 'sure' only in files that carry this item.
        if (n == 33 && !std::memcmp(p + 11, "pdbx_sifts_xref_db_acc", 22)) model = true;
        ++items;
        p = e + 1;
    }

    // Every item except group_PDB is required.
    for (int k = 1; k < ITEMS; ++k)
        if (col[k] < 0) return false;
    if (!model) col_b = -1;
    // The first row fixes the layout: all rows must have the same width and the same field starts.
    const char* e = (const char*)std::memchr(p, '\n', size_t(end - p));
    if (!e || e - p + 1 >= WIDEST || e - p + 1 < 64) return false;
    // W is the row width with its newline (64 to 127). Two overlapping 64-byte windows, at offsets 0 and W2, cover a
    // row.
    const int W = int(e - p + 1), W2 = W - 64;
    int at[WIDEST + 1], n_at = 0;  // byte offset of each field start; at[n_at] = W
    for (int k = 0; k < W; ++k)
        if ((unsigned char)p[k] > ' ' && (k == 0 || (unsigned char)p[k - 1] <= ' ')) at[n_at++] = k;
    if (n_at != items || at[0] != 0) return false;
    at[n_at] = W;
    // One bit per byte of the row: 'starts' marks field starts, 'keys' marks the bytes of the fields that identify a
    // residue.
    u128 starts = 0, keys = 0;
    for (int k = 0; k < n_at; ++k) starts |= u128(1) << at[k];
    for (int k : {COMP, ASYM, SEQ, INS, AUTH_SEQ})
        for (int b = at[col[k]]; b < at[col[k] + 1]; ++b) keys |= u128(1) << b;
    // The same masks cut into the two windows. Bit 0 of s_hi is cleared because the high window cannot see the byte
    // before it.
    const uint64_t s_lo = uint64_t(starts), s_hi = uint64_t(starts >> W2) & ~1ULL, k_lo = uint64_t(keys),
                   k_hi = uint64_t(keys >> W2);
    // Hides the newline from the control-character check when it falls in the low window (W = 64).
    const uint64_t not_end = W > 64 ? ~0ULL : ~0ULL >> 1;
    // Width of field k in bytes, padding included, without one separating blank.
    auto wide = [&](int k) { return at[col[k] + 1] - at[col[k]] - 1; };

    // Mask that keeps the bytes of field k in an 8-byte load taken at its start.
    auto mask = [&](int k) {
        const int w = wide(k);
        return w >= 8 ? ~0ULL : (1ULL << (8 * w)) - 1;
    };
    for (int k : {ATOM, COMP, ASYM, SEQ, INS, AUTH_SEQ})
        if (wide(k) > 8) return false;
    // Coordinates that do not fit in 8 bytes are parsed one by one with from_chars.
    general = general || wide(X) > 8 || wide(Y) > 8 || wide(Z) > 8;
    const int a_type = at[col[TYPE]], a_atom = at[col[ATOM]], a_x = at[col[X]], a_y = at[col[Y]], a_z = at[col[Z]],
              a_seq = at[col[SEQ]], a_asym = at[col[ASYM]], a_comp = at[col[COMP]], a_ins = at[col[INS]],
              a_auth = at[col[AUTH_SEQ]];
    const uint64_t m_atom = mask(ATOM), m_x = mask(X), m_y = mask(Y), m_z = mask(Z), m_seq = mask(SEQ),
                   m_asym = mask(ASYM), m_comp = mask(COMP), m_ins = mask(INS), m_auth = mask(AUTH_SEQ);
    const bool long_names = wide(ATOM) > 5;  // heavy-atom names then all go through odd_name

    // atoms: atoms kept so far; first: first atom of the open residue; done: atoms whose coordinates are already
    // converted.
    int32_t atoms = 0, first = 0, done = 0;
    // seen1 and seen2 form a small Bloom filter over the atom names of the open residue; held lists those names in
    // order.
    uint64_t seen1 = 0, seen2 = 0, held[64 + 8];
    uint64_t bad = 0;
    int ca_at = -1;  // atom index of the open residue's CA, -1 if none yet
    float sure = 0;
    bool any = false, outside = false;                     // a row was read; open residue has seq id '.'
    uint64_t *tx = nullptr, *ty = nullptr, *tz = nullptr;  // raw 8-byte coordinate texts awaiting conversion
    // Finishes the open residue. Without a CA its atoms are discarded; otherwise it becomes a site.
    auto close = [&]() {
        if (ca_at < 0) {
            atoms = first;
            return;
        }
        c.keys.back().site = c.sites++;
        if (col_b >= 0) c.sure.push_back(sure);
        c.key_of.push_back(int32_t(c.keys.size()) - 1);
        c.beg.push_back(first);
        c.ca_atom.push_back(ca_at);
    };

    // General path for one row: parses x, y, z as doubles into c.exact and also fills the integer thousandths from the
    // float-rounded value. Returns false on a malformed or huge number.
    auto exactly = [&](const char* row) {
        const char* v[3] = {row + a_x, row + a_y, row + a_z};
        int32_t* to[3] = {&c.ax[size_t(atoms)], &c.ay[size_t(atoms)], &c.az[size_t(atoms)]};
        c.exact.resize(3 * size_t(atoms) + 3);
        for (int d = 0; d < 3; ++d) {
            const char* e = v[d];
            while ((unsigned char)*e > ' ') ++e;
            double& x = c.exact[3 * size_t(atoms) + size_t(d)];
            const auto r = std::from_chars(v[d], e, x);
            if (r.ec != std::errc() || r.ptr != e || !(std::fabs(x) < 1e6)) return false;
            *to[d] = int32_t(std::lround(double(float(x)) * 1000));
        }
        return true;
    };

    // One pass per chunk: make room, scan the whole rows in the buffer, convert coordinates, then refill.
    for (;;) {
        // The 72 spare rows cover the open residue carried over from the previous chunk (at most 64 atoms).
        const size_t rows = size_t((end - p) / W) + 72, room = size_t(atoms) + rows;
        if (c.ax.size() < room) {
            const size_t m = room + room / 2;
            c.ax.resize(m);
            c.ay.resize(m);
            c.az.resize(m);
        }
        // Growing the three text arrays keeps the words that are not converted yet.
        if (c.words.size() < 3 * rows) {
            std::vector<uint64_t> more(3 * rows);
            for (size_t d = 0; d < 3 && !general && atoms > done; ++d)
                std::memcpy(more.data() + d * rows, c.words.data() + d * (c.words.size() / 3),
                            size_t(atoms - done) * 8);
            c.words.swap(more);
        }
        {
            const size_t third = c.words.size() / 3;
            tx = c.words.data();
            ty = tx + third;
            tz = ty + third;
        }
        for (; p + W <= end; p += W) {
            const uint64_t b_lo = blank64(p), b_hi = blank64(p + W2);
            // Non-zero if the field starts differ from the first row, the row lacks its newline, starts with '#', or
            // holds a control character. Such a row ends the table.
            const uint64_t off = ((~b_lo & (b_lo << 1 | 1)) ^ s_lo) | ((~b_hi & (b_hi << 1)) ^ s_hi) |
                                 uint64_t(p[W - 1] != '\n') | uint64_t(p[0] == '#') | (blank64(p, 31) & not_end) |
                                 blank64(p + W2, 31) << 1;
            if (__builtin_expect(off != 0, 0)) break;
            // A residue starts when any key byte differs from the previous row. The bytes at p - W are always readable,
            // also after a refill.
            if (((differ64(p, p - W) & k_lo) | (differ64(p + W2, p + W2 - W) & k_hi)) || !any) {
                close();
                any = true;
                first = atoms;
                ca_at = -1;
                seen1 = seen2 = 0;
                Key k;
                k.site = -1;
                k.asym = item(p + a_asym, m_asym);
                k.seq = item(p + a_seq, m_seq);
                k.comp = item(p + a_comp, m_comp);
                // A quote character in any key field is not handled: 'bad' rejects the file once the chunk is scanned.
                bad |= quoted(k.asym) | quoted(k.seq) | quoted(k.comp) | quoted(load8(p + a_ins) & m_ins) |
                       quoted(load8(p + a_auth) & m_auth);
                c.keys.push_back(k);
                outside = k.seq == uint64_t('.');  // '.' (water, ions, ligands): key kept, atoms skipped
                if (col_b >= 0) {
                    double v = -1;
                    std::from_chars(p + at[col_b], p + at[col_b + 1], v);
                    sure = float(v);
                    // The 'sure' values are dropped for the whole file if one lies outside 0 to 100 or varies within a
                    // residue.
                    model = model && v >= 0 && v <= 100;
                }
            } else if (col_b >= 0)
                model = model && !std::memcmp(p + at[col_b], p - W + at[col_b], size_t(at[col_b + 1] - at[col_b]));
            if (outside) continue;
            const unsigned t0 = (unsigned char)p[a_type], t1 = (unsigned char)p[a_type + 1];
            uint64_t name = (load8(p + a_atom) & m_atom) | (BLANKS & ~m_atom);
            // Hydrogen and deuterium are skipped. The file is rejected if one is named N, C, O or CB or has a
            // lower-case symbol. The (x | 5) compare matches both quote characters (and '#' and '&', for which odd_name
            // is harmless).
            if (t1 <= ' ' && ((t0 | 32) == 'h' || (t0 | 32) == 'd')) {
                if (((name | 5) & 255) == '\'') name = odd_name(p + a_atom);
                bad |= uint64_t(name == word("N")) | uint64_t(name == word("C")) | uint64_t(name == word("O")) |
                       uint64_t(name == word("CB")) | uint64_t(t0 >= 'a');
                continue;
            }
            // Quoted or long atom names take the slow route; a quoted element symbol is rejected.
            if (__builtin_expect(long_names || ((name | 5) & 255) == '\'' || (t0 | 5) == '\'', 0)) {
                if (t0 == '"' || t0 == '\'') return false;
                name = odd_name(p + a_atom);
            }
            // Only the first atom of each name in a residue is kept, so the first listed alternate location is used.
            // The exact search through held runs only when both filter bits are set; a residue with more than 64 kept
            // atoms rejects the file.
            const uint64_t h = name * 0x9E3779B97F4A7C15ULL, m1 = 1ULL << (h >> 58), m2 = 1ULL << ((h >> 52) & 63);
            const int k = atoms - first;
            if (__builtin_expect(((seen1 & m1) && (seen2 & m2)) || k >= 64, 0)) {
                if (k >= 64) return false;
                bool twice = false;
                for (int q = 0; q < k; ++q) twice |= held[q] == name;
                if (twice) {
                    // The earlier atom named CA was not a carbon, so the residue is ambiguous.
                    if (name == word("CA") && ca_at < 0) return false;
                    continue;
                }
            }
            seen1 |= m1;
            seen2 |= m2;
            held[k] = name;
            // The name CA counts only with element symbol C, which excludes a calcium atom of the same name.
            ca_at = (name == word("CA") && t0 == 'C' && t1 <= ' ') ? atoms : ca_at;
            if (__builtin_expect(general, 0)) {
                if (!exactly(p)) return false;
            } else {
                // Store the field text padded with blanks; numbers() converts these in bulk.
                tx[atoms - done] = (load8(p + a_x) & m_x) | (BLANKS & ~m_x);
                ty[atoms - done] = (load8(p + a_y) & m_y) | (BLANKS & ~m_y);
                tz[atoms - done] = (load8(p + a_z) & m_z) | (BLANKS & ~m_z);
            }
            ++atoms;
        }
        if (bad) return false;
        const bool over = p + W <= end || last;  // a row broke the layout, or the file is used up
        if (over) close();
        // Only closed residues are converted, since close() may still discard the open one.
        const int32_t upto = over ? atoms : first;
        if (!general && upto > done) {
            const size_t n = size_t(upto - done);
            // If numbers() rejects a text (it takes an optional minus, 1 to 4 digits, a point and exactly 3 decimals),
            // the whole file is read again on the general path.
            if (!numbers(tx, &c.ax[size_t(done)], n) || !numbers(ty, &c.ay[size_t(done)], n) ||
                !numbers(tz, &c.az[size_t(done)], n))
                return read_cif(path, c, true);
            if (atoms > upto) {
                std::memmove(tx, tx + n, size_t(atoms - upto) * 8);
                std::memmove(ty, ty + n, size_t(atoms - upto) * 8);
                std::memmove(tz, tz + n, size_t(atoms - upto) * 8);
            }
            done = upto;
        }
        if (over) break;
        // Move the partial row and the full row before it to just in front of buf, so the next read stays page-aligned
        // and p - W stays valid.
        const size_t piece = size_t(end - p);
        std::memmove(buf - piece - W, p - W, piece + size_t(W));
        p = buf - piece;
        got = chunk(buf);
        if (got < 0) return false;
        last = got < CHUNK;
        end = buf + got;
    }

    // The table ended inside a full chunk: the file must end exactly at the chunk end with a short tail. The 1-byte
    // probe is unaligned, so O_DIRECT is switched off first.
    if (!last) {
        if (closer.direct) {
            closer.direct = false;
            ::fcntl(fd, F_SETFL, 0);
        }
        if (end - p > WIDEST || ::read(fd, buf + (end - buf), 1) != 0) return false;
    }

    // After the table only blank lines and comments are allowed.
    while (p < end) {
        const char* q = (const char*)std::memchr(p, '\n', size_t(end - p));
        if (!q) q = end;
        while (p < q && (unsigned char)*p <= ' ') ++p;
        if (p < q && *p != '#') return false;
        p = q + 1;
    }
    c.atoms = atoms;
    c.beg.push_back(atoms);
    if (!model) c.sure.clear();
    c.ca.resize(3 * size_t(c.sites));
    for (size_t i = 0; i < size_t(c.sites); ++i) {
        const size_t a = size_t(c.ca_atom[i]);
        c.place(a, &c.ca[3 * i]);
    }
    return any;
}

}  // namespace io

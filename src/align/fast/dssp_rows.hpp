// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Fast reader for mkdssp output: NAME.dssp.mmcif (summary and bridge-pair loops).
// Accepts only the layout it expects (fixed tag lists, rows of equal length, aligned columns) and returns
// false on anything else, so that the caller can fall back to a general reader. Not checked: that neither loop occurs a
// second time later in the file. Assumes a little-endian machine and Linux file calls (O_DIRECT). Each thread needs its
// own Scratch.

#pragma once
#include <stddef.h>
#include <system_error>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <immintrin.h>

namespace rows {

// One residue of the summary loop. Partners are indexes into Scratch::row, not residue numbers.
struct Row {
    int32_t site = -1;                                      // site of the matching key, -1 if no key matches
    int32_t partner[4] = {-1, -1, -1, -1};                  // rows: acceptor 1, 2, donor 1, 2; -1 if none
    float energy[4] = {0, 0, 0, 0};                         // bond energies as written, same order as partner
    char state = ' ';                                       // secondary structure letter, ' ' if none
};

// Identity of a residue: label_asym_id, label_seq_id and label_comp_id, each as text of at most 8 characters packed
// into a word with the first character in the low byte.
struct Name {
    uint64_t asym, seq, comp;
};

// Result and reusable buffers of one reader. After a successful read, row[0..n) and name[0..n) are valid; the vectors
// may be longer than n.
struct Scratch {
    size_t n = 0;  // number of rows of the last read
    std::vector<Row> row;
    std::vector<Name> name;
    char* text = nullptr;                      // file bytes start at text + PAD
    size_t cap = 0, have = 0;                  // room counted from text; file bytes read so far
    int fd = -1;                               // open file, -1 outside a read
    bool ended = false;                        // end of file has been reached
    char* block = nullptr;                     // the allocation that holds text; owned
    bool cold = false;                         // set by the caller: keep the file out of the page cache
    bool direct = false, refused = false;      // fd uses O_DIRECT; O_DIRECT failed, do not retry
    std::vector<uint64_t> bits;                // per row, bit masks of its non-blank bytes
    std::vector<int32_t> slot;                 // hash (asym, seq) to row
    std::string path;
    Scratch() = default;
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    ~Scratch() { std::free(block); }
};

namespace inner {

// Zero bytes kept before and after the file text, so that wide loads may run past either end and a zero byte marks the
// end of the data.
constexpr size_t PAD = 320;
constexpr size_t STEP = 8192;               // smallest read request, bytes
constexpr size_t PAGE = 4096;               // alignment of buffer and sizes for O_DIRECT
constexpr size_t FIRST = 4600, EACH = 225;  // size estimate: fixed bytes, bytes per residue
constexpr int WORDS = 4;                    // longest accepted row, in units of 64 bytes

// Eight ' ', eight '0', top bit of each byte.
constexpr uint64_t BLANKS = 0x2020202020202020ull, NOUGHTS = 0x3030303030303030ull, HIGH = 0x8080808080808080ull;

// Reads until at least 'upto' bytes of the file are in the buffer or the file has ended. Returns false on a read or
// allocation failure; may move s.text.
inline bool need(Scratch& s, size_t upto) {
    while (s.have < upto && !s.ended) {
        size_t ask = upto - s.have < STEP ? STEP : upto - s.have;
        // O_DIRECT needs whole pages. s.have stays a multiple of PAGE in this mode, since a short read ends it.
        if (s.direct) ask = (ask + PAGE - 1) / PAGE * PAGE;
        if (s.cap < s.have + ask + 2 * PAD) {
            const size_t c = (s.have + ask) * 3 / 2 + 2 * PAD;
            void* b = nullptr;
            if (posix_memalign(&b, PAGE, c + PAGE) != 0) return false;
            // Places t + PAD, the first file byte, on a page boundary.
            char* t = static_cast<char*>(b) + PAGE - PAD;
            std::memset(t, 0, PAD);
            if (s.have) std::memcpy(t + PAD, s.text + PAD, s.have);
            std::free(s.block);
            s.block = static_cast<char*>(b);
            s.text = t;
            s.cap = c;
        }
        const ssize_t r = ::read(s.fd, s.text + PAD + s.have, ask);
        // A short or failed direct read (end of file or refusal): switch the descriptor to buffered reads. A failed
        // read is marked as a refusal and repeated from the same offset.
        if (s.direct && r != ssize_t(ask)) {
            if (::fcntl(s.fd, F_SETFL, 0) != 0) return false;
            s.direct = false;
            if (r < 0) {
                s.refused = true;
                continue;
            }
        }
        if (r < 0) return false;
        if (r == 0) s.ended = true;
        s.have += size_t(r);
        // Keeps the padding behind the data zero.
        std::memset(s.text + PAD + s.have, 0, PAD);
    }
    return true;
}

// Opens stem + ending into s.fd for the lifetime of the object and resets the read state; s.fd < 0 means failure. With
// s.cold it tries O_DIRECT; if that is not available it turns off read-ahead and drops the cached pages on close.
struct Open {
    Scratch& s;
    Open(Scratch& s_, const char* stem, size_t len, const char* ending) : s(s_) {
        s.path.assign(stem, len);
        s.path += ending;
        s.have = 0;
        s.ended = false;
        s.direct = s.cold && !s.refused;
        s.fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC | (s.direct ? O_DIRECT : 0));
        if (s.fd < 0 && s.direct) {
            s.direct = false;
            s.fd = ::open(s.path.c_str(), O_RDONLY | O_CLOEXEC);
            // Only a file that opens without O_DIRECT shows that the flag was the cause of the failure.
            s.refused = s.fd >= 0;
        }
        if (s.fd >= 0 && s.cold && !s.direct) ::posix_fadvise(s.fd, 0, 0, POSIX_FADV_RANDOM);
    }
    ~Open() {
        if (s.fd >= 0 && s.cold && !s.direct) ::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
        if (s.fd >= 0) ::close(s.fd);
        s.fd = -1;
    }
};

// Unaligned load of 8 bytes; the first byte lands in the low byte.
inline uint64_t load8(const char* p) {
    uint64_t x;
    std::memcpy(&x, p, 8);
    return x;
}

// Classifies 64 bytes at p, one bit per byte. solid: not a blank. odd: below '(' as a signed char (controls, blank,
// quotes, '#', non-ASCII), ';' or '_', which a plain unquoted value does not hold here.
inline void look64(const char* p, uint64_t& solid, uint64_t& odd) {
    uint64_t b = 0, o = 0;
    for (int k = 0; k < 2; ++k) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 32 * k));
        b |= uint64_t(uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(' '))))) << (32 * k);
        const __m256i w = _mm256_or_si256(
            _mm256_cmpgt_epi8(_mm256_set1_epi8('('), v),
            _mm256_or_si256(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(';')), _mm256_cmpeq_epi8(v, _mm256_set1_epi8('_'))));
        o |= uint64_t(uint32_t(_mm256_movemask_epi8(w))) << (32 * k);
    }
    solid = ~b;
    odd = o;
}

// One column of a fixed-width loop.
struct Span {
    int from, to;        // byte offsets within a row, half-open
    uint64_t low, high;  // masks of the column's bytes in load8(from), load8(to - 8)
};

// Checks that the loop body at file offset 'at' is n rows of exactly len bytes (at most 64 * W) with 'items' aligned
// columns, one plain token per column in every row, and fills span. 'guess' is the expected row count and only sizes
// the reads.
template <int W>
inline bool rows_of_length(Scratch& s, size_t at, size_t len, int items, size_t guess, size_t& n, Span* span) {
    uint64_t within[W], all[W];
    // within: the bytes of a row before its newline. all: union of the non-blank masks of all rows.
    for (int w = 0; w < W; ++w) {
        const size_t left = len - 1 > size_t(64 * w) ? len - 1 - size_t(64 * w) : 0;
        within[w] = left >= 64 ? ~0ull : (1ull << left) - 1;
        all[w] = 0;
    }
    uint64_t bad = 0;
    n = 0;
    for (;;) {
        // The 16 extra bytes bring in the closing '#' line that is compared below.
        if (!need(s, at + guess * len + 16)) return false;
        if (s.bits.size() < guess * W) s.bits.resize(guess * W);
        const char* p = s.text + PAD + at + n * len;
        uint64_t* b = s.bits.data() + n * W;
        // Stores the non-blank mask of each row until a '#' line or the zero padding.
        while (n < guess && *p != '#' && *p) {
            for (int w = 0; w < W; ++w) {
                uint64_t solid, odd;
                look64(p + 64 * w, solid, odd);
                solid &= within[w];
                b[w] = solid;
                all[w] |= solid;
                bad |= solid & odd;
            }
            if (bad || p[len - 1] != '\n') return false;
            p += len;
            b += W;
            ++n;
        }
        // The loop must be closed by a '#' line that is followed by another loop or tag.
        if (*p == '#') {
            if (std::memcmp(p, "# \nloop_\n", 9) != 0 && std::memcmp(p, "# \n_", 4) != 0) return false;
            break;
        }
        if (n < guess) return false;
        // More rows than expected: read further and go on.
        guess += guess / 2 + 16;
    }
    if (n == 0) return false;
    // Columns are the runs of set bits in 'all'; the bits of moved ^ all mark, in turn, the start of a run and the
    // position just behind it.
    uint64_t behind[W], carry = 0;
    int k = 0, open = -1;
    for (int w = 0; w < W; ++w) {
        const uint64_t moved = (all[w] << 1) | carry;
        carry = all[w] >> 63;
        behind[w] = moved & ~all[w];
        for (uint64_t e = moved ^ all[w]; e; e &= e - 1) {
            const int q = 64 * w + __builtin_ctzll(e);
            if (open < 0) {
                open = q;
                continue;
            }
            if (k == items) return false;
            const int wide = q - open;
            span[k++] = {open, q, wide >= 8 ? ~0ull : (1ull << (8 * wide)) - 1,
                         wide >= 8 ? ~0ull : ~(~0ull >> (8 * wide))};
            open = -1;
        }
    }
    if (k != items || open >= 0) return false;
    // Adding a row mask to 'all' carries into the bit behind a column exactly when the row has a non-blank byte in it.
    // With the count of token starts equal to 'items', each column holds exactly one token.
    const uint64_t* b = s.bits.data();
    uint64_t missing = 0;
    int other = 0;
    for (size_t r = 0; r < n; ++r, b += W) {
        uint64_t c = 0, before = 0;
        int count = 0;
        for (int w = 0; w < W; ++w) {
            const unsigned __int128 sum = (unsigned __int128)b[w] + all[w] + c;
            c = uint64_t(sum >> 64);
            missing |= behind[w] & ~uint64_t(sum);
            count += __builtin_popcountll(b[w] & ~((b[w] << 1) | before));
            before = b[w] >> 63;
        }
        other |= count ^ items;
    }
    return !missing && !other;
}

// Takes the row length from the first line at offset 'at' and checks the whole loop with rows_of_length. Fails if that
// line is longer than 64 * WORDS bytes.
inline bool loop_rows(Scratch& s, size_t at, int items, size_t guess, size_t& len, size_t& n, Span* span) {
    if (!need(s, at + 64 * WORDS) || at >= s.have) return false;
    const char* p = s.text + PAD + at;
    const char* e = static_cast<const char*>(std::memchr(p, '\n', 64 * WORDS));
    if (!e) return false;
    len = size_t(e - p) + 1;
    switch ((len + 63) / 64) {
    case 1:
    case 2: return rows_of_length<2>(s, at, len, items, guess, n, span);
    case 3: return rows_of_length<3>(s, at, len, items, guess, n, span);
    default: return rows_of_length<4>(s, at, len, items, guess, n, span);
    }
}

// The token of a column, blanks stripped, packed with its first character in the low byte. The column must be at most 8
// bytes wide and not blank.
inline uint64_t word(const char* row, const Span& a) {
    const uint64_t x = load8(row + a.from), t = (x ^ BLANKS) & a.low;
    const int lead = __builtin_ctzll(t) & ~7, trail = __builtin_clzll(t) & ~7;
    return (x & (~0ull >> trail)) >> lead;
}

// General number parser for a non-blank column; NaN if the token is not a number.
inline float any_number(const char* row, const Span& a) {
    const char *p = row + a.from, *e = row + a.to;
    while (*p == ' ') ++p;
    while (e[-1] == ' ') --e;
    double x;
    const auto r = std::from_chars(p, e, x);
    return (r.ec == std::errc() && r.ptr == e) ? float(x) : std::nanf("");
}

// Turns eight bytes with values 0 to 9, most significant digit in the low byte, into an integer by merging neighbours
// in three steps.
inline uint32_t eight_digits(uint64_t d) {
    d = (d * 10 + (d >> 8)) & 0x00ff00ff00ff00ffull;
    d = (d * 100 + (d >> 16)) & 0x0000ffff0000ffffull;
    return uint32_t(d * 10000 + (d >> 32));
}

// Number in a column. The quick path takes a right-aligned value with one decimal in at most 8 bytes; all else goes to
// any_number. The load may start before the row, which PAD covers.
inline float number(const char* row, const Span& a) {
    const uint64_t x = load8(row + a.to - 8);
    if (a.to - a.from <= 8 && ((x >> 48) & 0xff) == '.') {
        const uint64_t y = (x & a.high) | (BLANKS & ~a.high);
        // Removes the point: the last digit stays, the bytes before the point move up by one, and a blank fills the low
        // byte.
        const uint64_t v = (y & 0xff00000000000000ull) | ((y << 8) & 0x00ffffffffffff00ull) | ' ';
        // The forced top bit keeps the count of trailing zeros defined when every byte is blank.
        int lead = __builtin_ctzll((v ^ BLANKS) | (1ull << 63)) & ~7;
        const bool minus = ((v >> lead) & 0xff) == '-';
        lead += minus ? 8 : 0;
        // At least one digit on each side of the point is required.
        if (lead <= 48 && a.to - a.from >= 3) {
            const uint64_t m = ~0ull << lead, d = (v & m) - (NOUGHTS & m);
            // Adding 0x76 sets the top bit of any byte above 9, so this accepts digits only.
            if (!(((d + 0x7676767676767676ull) | d) & HIGH)) {
                // An exact integer divided by 10 in double is correctly rounded, so it equals what from_chars gives.
                const double q = double(eight_digits(d)) / 10.0;
                return float(minus ? -q : q);
            }
        }
    }
    return any_number(row, a);
}

// Parses four fixed columns of one row at once, each a number with exactly one decimal, in the four 64-bit lanes of an
// AVX2 register.
struct Four {
    int end[4];  // row offset of the 8 bytes that end each column
    __m256i high;        // per lane: byte mask of the column (Span::high)
    bool narrow = true;  // all four columns are at most 8 characters wide
    explicit Four(const Span* const a[4]) {
        for (int k = 0; k < 4; ++k) {
            end[k] = a[k]->to - 8;
            narrow = narrow && a[k]->to - a[k]->from <= 8;
        }
        high = _mm256_set_epi64x(int64_t(a[3]->high), int64_t(a[2]->high), int64_t(a[1]->high), int64_t(a[0]->high));
    }

    // Returns a 4-bit mask; bit k set means out[k] holds the value of column k, identical to what number() gives.
    // Entries with a clear bit must not be used; if a column is wider than 8 characters, out is not written at all.
    unsigned get(const char* row, float* out) const {
        if (!narrow) return 0;
        const __m256i blank = _mm256_set1_epi8(' ');
        const __m256i x = _mm256_set_epi64x(int64_t(load8(row + end[3])), int64_t(load8(row + end[2])),
                                            int64_t(load8(row + end[1])), int64_t(load8(row + end[0])));
        // Keep the bytes of the column and blank out the neighbouring text.
        const __m256i y = _mm256_blendv_epi8(blank, x, high);
        const __m256i top = _mm256_set1_epi64x(int64_t(0xff00000000000000ull));
        // Squeeze out the decimal point (byte 6): the bytes below it move up by one, the last digit stays, a blank
        // fills byte 0.
        const __m256i v = _mm256_blendv_epi8(_mm256_or_si256(_mm256_slli_epi64(y, 8), _mm256_set1_epi64x(' ')), y, top);
        const __m256i d = _mm256_sub_epi8(v, _mm256_set1_epi8('0'));
        const __m256i digit = _mm256_cmpeq_epi8(_mm256_min_epu8(d, _mm256_set1_epi8(9)), d),
                      space = _mm256_cmpeq_epi8(v, blank), minus = _mm256_cmpeq_epi8(v, _mm256_set1_epi8('-'));
        const __m256i front = _mm256_set1_epi64x(0x0000ffffffffffffll);
        // A lane is valid if its last two bytes are digits, every other byte is a digit, a blank or a minus that
        // follows a blank, and byte 6 of y is the point. Each column holds exactly one token, so blanks can stand only
        // in front of it.
        __m256i good = _mm256_or_si256(
            digit,
            _mm256_and_si256(front, _mm256_or_si256(space, _mm256_and_si256(minus, _mm256_slli_epi64(space, 8)))));
        good = _mm256_and_si256(good, _mm256_or_si256(_mm256_cmpeq_epi8(y, _mm256_set1_epi8('.')),
                                                      _mm256_set1_epi64x(int64_t(0xff00ffffffffffffull))));
        const unsigned ok =
            unsigned(_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(good, _mm256_set1_epi8(-1)))));
        // Combine the eight digits pairwise: by 10, by 100, then by 10000. Non-digit bytes count as zero.
        __m256i w = _mm256_maddubs_epi16(_mm256_and_si256(d, digit), _mm256_set1_epi16(0x010a));
        w = _mm256_madd_epi16(w, _mm256_set1_epi32(0x00010064));
        w = _mm256_add_epi32(_mm256_mul_epu32(w, _mm256_set1_epi64x(10000)), _mm256_srli_epi64(w, 32));
        const __m128i whole =
            _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(w, _mm256_set_epi32(0, 0, 0, 0, 6, 4, 2, 0)));
        // Divide in double and round to float, as number() does, so both paths give the same bits.
        const __m256d q = _mm256_div_pd(_mm256_cvtepi32_pd(whole), _mm256_set1_pd(10.0));
        const __m256i sign = _mm256_andnot_si256(_mm256_cmpeq_epi64(minus, _mm256_setzero_si256()),
                                                 _mm256_set1_epi64x(int64_t(0x8000000000000000ull)));
        _mm_storeu_ps(out, _mm256_cvtpd_ps(_mm256_or_pd(q, _mm256_castsi256_pd(sign))));
        return ok;
    }
};

// True if a packed token (see word()) is one of the mmCIF placeholders for a missing value.
inline bool none(uint64_t w) { return w == '.' || w == '?'; }

// True if the exact text head starts at offset q of t, right after a "# " separator line, and the line before the
// separator ends in a value (not an item name) and holds no '#'. This guards against a header that is part of an
// unfinished category or a comment.
inline bool head_at(const char* t, size_t q, size_t have, const char* head, size_t len) {
    if (q < 5 || q + len > have || std::memcmp(t + q - 4, "\n# \n", 4) != 0 || std::memcmp(t + q, head, len) != 0)
        return false;
    size_t e = q - 4;
    while (e > 0 && (t[e - 1] == ' ' || t[e - 1] == '\t' || t[e - 1] == '\r')) --e;
    size_t b = e;
    while (b > 0 && t[b - 1] != ' ' && t[b - 1] != '\t' && t[b - 1] != '\n') --b;
    if (b == e || t[b] == '_') return false;
    while (e > 0 && t[e - 1] != '\n')
        if (t[--e] == '#') return false;
    return true;
}

// Each of ROWS_S and ROWS_P spells one item line of a loop header; ROWS_Q spells the seven item lines of one bond
// partner.
#define ROWS_S(x) "_dssp_struct_summary." x " \n"
#define ROWS_P(x) "_dssp_struct_bridge_pairs." x " \n"
#define ROWS_Q(x)                                                                                                \
    ROWS_P(x "_label_comp_id")                                                                                   \
    ROWS_P(x "_label_seq_id")                                                                                    \
    ROWS_P(x "_label_asym_id") ROWS_P(x "_auth_seq_id") ROWS_P(x "_auth_asym_id") ROWS_P(x "_pdbx_PDB_ins_code") \
        ROWS_P(x "_energy")

// Exact header of the per-residue summary loop as mkdssp writes it. A file with other items or another order is
// refused.
inline constexpr char SUMMARY[] = "loop_\n" ROWS_S("entry_id") ROWS_S("label_asym_id") ROWS_S("label_seq_id")
    ROWS_S("label_comp_id") ROWS_S("secondary_structure") ROWS_S("ss_bridge") ROWS_S("helix_3_10") ROWS_S("helix_alpha")
        ROWS_S("helix_pi") ROWS_S("helix_pp") ROWS_S("bend") ROWS_S("chirality") ROWS_S("sheet") ROWS_S("strand")
            ROWS_S("ladder_1") ROWS_S("ladder_2") ROWS_S("accessibility") ROWS_S("TCO") ROWS_S("kappa") ROWS_S("alpha")
                ROWS_S("phi") ROWS_S("psi") ROWS_S("x_ca") ROWS_S("y_ca") ROWS_S("z_ca");

// Exact header of the hydrogen-bond loop: seven items for the residue, then seven for each of acceptor_1, acceptor_2,
// donor_1, donor_2.
inline constexpr char PAIRS[] = "loop_\n" ROWS_P("id") ROWS_P("label_comp_id") ROWS_P("label_seq_id")
    ROWS_P("label_asym_id") ROWS_P("auth_seq_id") ROWS_P("auth_asym_id") ROWS_P("pdbx_PDB_ins_code")
        ROWS_Q("acceptor_1") ROWS_Q("acceptor_2") ROWS_Q("donor_1") ROWS_Q("donor_2");
#undef ROWS_S
#undef ROWS_P
#undef ROWS_Q

// Column indices in the SUMMARY loop; S_ITEMS is the number of columns.
enum { S_ASYM = 1, S_SEQ = 2, S_COMP = 3, S_STATE = 4, S_ITEMS = 25 };

// Column indices in the PAIRS loop; P_ITEMS is the number of columns.
enum {
    P_SEQ = 2,
    P_ASYM = 3,
    P_FIRST = 7,     // first column of the first partner group
    P_EACH = 7,      // columns per partner group
    P_PART_SEQ = 1,  // P_PART_*: offset inside a partner group
    P_PART_ASYM = 2,
    P_PART_ENERGY = 6,
    P_ITEMS = 35
};

// Hash of a residue name: the decimal value of the packed seq token plus a multiplicative hash of the chain label, so
// consecutive residues fall in consecutive slots. seq must not be zero.
inline size_t slot_of(uint64_t asym, uint64_t seq) {
    return size_t(eight_digits((seq << (__builtin_clzll(seq) & ~7)) & 0x0f0f0f0f0f0f0f0full)) +
           size_t((asym * 0x9e3779b97f4a7c15ull) >> 40);
}

// Reads stem.dssp.mmcif into s.row, s.name and s.n. It accepts only the fixed-width layout checked by loop_rows and
// returns false on anything else.
template <class Key>
inline bool read_mmcif(const char* stem, size_t stem_len, const Key* keys, size_t nkeys, Scratch& s) {
    Open file(s, stem, stem_len, ".dssp.mmcif");
    if (s.fd < 0) return false;
    // Expected number of rows: one more than the last valid site among the keys.
    size_t guess = 0;
    for (size_t i = nkeys; i-- > 0;)
        if (keys[i].site >= 0) {
            guess = size_t(keys[i].site) + 1;
            break;
        }

    // For uncached files, fetch the estimated size in one request.
    if (s.cold && !need(s, (FIRST + EACH * guess))) return false;
    size_t q = 0;
    // Find the first DSSP category within the first 16 * STEP bytes; it must be the summary loop, whose "loop_\n"
    // starts 6 bytes earlier.
    for (size_t upto = STEP;; upto *= 2) {
        if (!need(s, upto)) return false;
        const char* t = s.text + PAD;
        const char* hit = static_cast<const char*>(memmem(t, s.have, "_dssp_struct_", 13));
        if (hit) {
            q = size_t(hit - t);
            break;
        }
        if (s.ended || upto >= 16 * STEP) return false;
    }
    if (q < 6) return false;
    q -= 6;
    if (!need(s, q + sizeof SUMMARY) || !head_at(s.text + PAD, q, s.have, SUMMARY, sizeof SUMMARY - 1)) return false;
    {
        const char *t = s.text + PAD, *p = t, *e = t + q;
        // An odd number of line-initial ';' before the header means the header lies inside a multi-line text value.
        unsigned marks = 0;
        while ((p = static_cast<const char*>(std::memchr(p, ';', size_t(e - p))))) {
            marks += p == t || p[-1] == '\n';
            ++p;
        }
        if (marks & 1) return false;
    }
    q += sizeof SUMMARY - 1;
    Span a[P_ITEMS];
    size_t len, n;
    if (!loop_rows(s, q, S_ITEMS, guess, len, n, a)) return false;
    // The name and state columns must fit in the 8 bytes that word() packs.
    for (int k : {S_ASYM, S_SEQ, S_COMP, S_STATE})
        if (a[k].to - a[k].from > 8) return false;
    if (s.row.size() < n) s.row.resize(n);
    if (s.name.size() < n) s.name.resize(n);
    s.n = n;
    {
        const char* p = s.text + PAD + q;
        size_t at = 0;
        for (size_t r = 0; r < n; ++r, p += len) {
            Row& d = s.row[r];
            d = Row();
            const Name m{word(p, a[S_ASYM]), word(p, a[S_SEQ]), word(p, a[S_COMP])};
            // A row without a sequence number cannot be matched to a key by name, so the whole file is refused.
            if (none(m.seq)) return false;
            s.name[r] = m;
            // The search resumes at the last match and wraps around, so keys in file order are found within a step or
            // two.
            for (size_t k = 0, i = at; k < nkeys; ++k) {
                const Key& x = keys[i];
                if (x.seq == m.seq && x.asym == m.asym && x.comp == m.comp && x.site >= 0) {
                    at = i;
                    d.site = x.site;
                    break;
                }
                if (++i == nkeys) i = 0;
            }
            const uint64_t st = word(p, a[S_STATE]);
            d.state = none(st) ? ' ' : char(st & 0xff);
        }
    }
    // Skip the rows and the "# \n" separator that rows_of_length has verified.
    q += n * len + 3;
    if (!need(s, q + sizeof PAIRS)) return false;
    // An optional ladder category may come first; skip it up to the next '#', reading more of the file as needed.
    if (std::memcmp(s.text + PAD + q, "loop_\n_dssp_struct_ladder.", 26) == 0 ||
        std::memcmp(s.text + PAD + q, "_dssp_struct_ladder.", 20) == 0) {
        const size_t from = q;
        for (;;) {
            const char* t = s.text + PAD;
            const char* hit = static_cast<const char*>(std::memchr(t + q, '#', s.have - q));
            if (hit) {
                q = size_t(hit - t) + 3;
                break;
            }
            if (s.ended) return false;
            q = s.have;
            if (!need(s, s.have + 1)) return false;
        }
        // A ';' in the skipped part could start a text value that hides a '#', so such files are refused.
        if (!need(s, q + sizeof PAIRS) || std::memchr(s.text + PAD + from, ';', q - 3 - from)) return false;
    }
    if (!head_at(s.text + PAD, q, s.have, PAIRS, sizeof PAIRS - 1)) return false;
    q += sizeof PAIRS - 1;
    size_t np;
    if (!loop_rows(s, q, P_ITEMS, n, len, np, a)) return false;
    // The seq and asym columns of the residue (k = 0) and of its four partners must fit in 8 bytes.
    for (int k = 0; k < 5; ++k) {
        const int b = k * P_EACH + (k ? P_PART_SEQ : P_SEQ);
        if (a[b].to - a[b].from > 8 || a[b + 1].to - a[b + 1].from > 8) return false;
    }

    // Open-addressing table from (asym, seq) to summary row, a power of two larger than 2n; the first row with a name
    // wins.
    size_t mask = 63;
    while (mask < 2 * n) mask = 2 * mask + 1;
    s.slot.assign(mask + 1, -1);
    int32_t* slot = s.slot.data();
    const Name* name = s.name.data();
    // Returns the slot that holds the named row, or the empty slot (-1) where it would be inserted.
    auto find = [&](uint64_t asym, uint64_t seq) -> int32_t& {
        size_t h = slot_of(asym, seq) & mask;
        while (slot[h] >= 0 && (name[slot[h]].seq != seq || name[slot[h]].asym != asym)) h = (h + 1) & mask;
        return slot[h];
    };
    for (size_t r = 0; r < n; ++r) {
        int32_t& x = find(name[r].asym, name[r].seq);
        if (x < 0) x = int32_t(r);
    }
    const Span* const e[4] = {a + P_FIRST + P_PART_ENERGY, a + P_FIRST + P_EACH + P_PART_ENERGY,
                              a + P_FIRST + 2 * P_EACH + P_PART_ENERGY, a + P_FIRST + 3 * P_EACH + P_PART_ENERGY};
    const Four four(e);
    const char* p = s.text + PAD + q;
    for (size_t r = 0; r < np; ++r, p += len) {
        const int32_t me = find(word(p, a[P_ASYM]), word(p, a[P_SEQ]));
        if (me < 0) continue;
        Row& d = s.row[size_t(me)];
        float x[4];
        const unsigned ok = four.get(p, x);
        for (int k = 0; k < 4; ++k) {
            const Span* b = a + P_FIRST + k * P_EACH;
            const uint64_t seq = word(p, b[P_PART_SEQ]);
            if (none(seq)) continue;
            // The partner stays -1 if the named residue has no summary row; the energy is stored all the same.
            d.partner[k] = find(word(p, b[P_PART_ASYM]), seq);
            d.energy[k] = (ok >> k & 1) ? x[k] : number(p, *e[k]);
        }
    }
    return true;
}

}  // namespace inner

// Reads the mkdssp output for one chain. stem (stem_len characters) is the path without ".dssp.mmcif"; Key needs asym,
// seq, comp (tokens packed as by inner::word) and site (keys with site < 0 are ignored). On success s.row[0 .. s.n)
// holds one Row per summary line, with site from the matching key or -1; false means an I/O error or an unexpected
// layout, and s then holds no usable result.
template <class Key>
inline bool read(const char* stem, size_t stem_len, const Key* keys, size_t nkeys, Scratch& s) {
    s.n = 0;
    return inner::read_mmcif(stem, stem_len, keys, nkeys, s);
}

}  // namespace rows

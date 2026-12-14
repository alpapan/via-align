// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// pack_table and unpack_table (util.hpp): text whose tables have lines of one length is stored column by column.
//
// A record is: the size of the text, the size of "codes", codes, "rest" packed by zlib, and a check number.
// rest holds, for each table, the lines before it, its shape, its first row, and how each field of the further rows is coded; codes holds these rows, in few bits a value.
// A field is a stretch of up to eight columns between blank ones that isn't the same in all rows. It is a COPY of an earlier field, a NUMBER (the step from the row before,
// or the distance from the least value), a NAME out of a list, or PLAIN text. Fields that seldom change are stored only for the rows in which one of them does.
#include "atoms.hpp"
#include <algorithm>
#include <memory>

namespace {
constexpr size_t FEWEST_ROWS = 8, MOST_ROWS = 4096, WIDEST = 255, MOST_NAMES = 256;
enum Way { COPY, NUMBER, NAME_LIST, PLAIN };
enum { LEFT = 4, STEPS = 8, SELDOM = 16 };   // with the way: flush left; steps between rows; only in marked rows
constexpr uint64_t ZEROS = 0x3030303030303030;

[[noreturn]] void damaged() { throw Error("a stored record is damaged"); }
uint64_t low_bytes(size_t n) { return n < 8 ? (uint64_t(1) << 8 * n) - 1 : ~uint64_t(0); }
unsigned bits_for(uint64_t v) { return v ? 64 - unsigned(__builtin_clzll(v)) : 0; }
uint32_t folded(int32_t v) { return uint32_t(v) << 1 ^ uint32_t(v >> 31); }
int32_t unfolded(uint32_t v) { return int32_t(v >> 1 ^ -(v & 1)); }

// How the numbers of a field are written. A negative number -v is held as ~v, so that -0.0 has a value of its own.
struct Shape {
    unsigned width, decimals;
    bool left;
    // False if the word isn't what text() makes of a value.
    bool value(uint64_t word, int32_t& out) const {
        if (word == Word::BLANKS || char(word >> (left ? 0 : 8 * width - 8)) == ' ') return false;
        uint64_t x = left ? Word(word).flush_right() : turn_down(word, 8 * width);
        const unsigned units = 7 - decimals;   // the place of the last digit before the point, once the point is gone
        if (decimals) {
            if (char(x >> 8 * units) != '.') return false;
            x = (x & low_bytes(units)) << 8 | ' ' | (x & ~low_bytes(units + 1));
        }
        const unsigned lead = unsigned(__builtin_ctzll(x ^ Word::BLANKS)) & 56, minus = char(x >> lead) == '-', first = lead / 8 + minus;
        const uint64_t digits = x ^ ZEROS, others = (((digits & ~Word::TOPS) + 0x7676767676767676) | digits) & Word::TOPS;
        if (first > units || others != (Word::TOPS & low_bytes(first)) || (first < units && !char(digits >> 8 * first))) return false;
        out = int32_t(eight_digits(digits & ~low_bytes(first)) ^ -minus);
        return true;
    }
    uint64_t text(int32_t v) const {
        const uint32_t size = uint32_t(v ^ v >> 31);
        uint64_t x = size / 10000 % 10000 | uint64_t(size % 10000) << 32, high = x * 5243 >> 19 & 0x0000007f0000007f;   // 5243 / 2^19 and 103 / 2^10 divide by 100 and 10
        x = high | (x - 100 * high) << 16;
        high = x * 103 >> 10 & 0x000f000f000f000f;
        x = high | (x - 10 * high) << 8;
        unsigned first = unsigned(__builtin_ctzll(x | uint64_t(1) << 8 * (7 - decimals))) / 8;
        x = (x ^ ZEROS) & ~low_bytes(first);
        if (decimals) { x = (x & low_bytes(8 - decimals)) >> 8 | uint64_t('.') << 8 * (7 - decimals) | (x & ~low_bytes(8 - decimals)); first -= first > 0; }
        x |= Word::BLANKS & low_bytes(first);
        if (v < 0 && first) x ^= uint64_t(' ' ^ '-') << 8 * --first;
        return turn_down(x, left ? 8 * first : 64 - 8 * width);
    }
};

class BitsOut {
public:
    void room(size_t bits) { bytes_.resize(std::max(bytes_.size(), at_ + bits / 8 + 16)); }
    void put(uint64_t code, unsigned bits) {
        held_ |= code << count_;
        std::memcpy(&bytes_[at_], &held_, 8);
        count_ += bits;
        at_ += count_ / 8;
        held_ >>= count_ & 56;
        count_ &= 7;
    }
    View all() const { return {bytes_.data(), at_ + (count_ > 0)}; }
    void clear() { at_ = count_ = 0; held_ = 0; }
private:
    std::string bytes_;
    size_t at_ = 0;
    uint64_t held_ = 0;
    unsigned count_ = 0;
};

// At least eight readable bytes follow the codes.
struct BitsIn {
    View bytes;
    uint64_t at = 0;
    void need(uint64_t bits) const { if (bits > 8 * bytes.size() - at) damaged(); }
    uint32_t get(unsigned bits) { const uint64_t v = load<uint64_t>(bytes.data() + at / 8) >> at % 8; at += bits; return uint32_t(v & ((uint64_t(1) << bits) - 1)); }
};

void put_word(std::string& out, uint64_t word, size_t width) { out.append(reinterpret_cast<const char*>(&word), width); }

View take(View& rest, uint64_t size) {
    if (size > rest.size()) damaged();
    const View front = rest.substr(0, size);
    rest.remove_prefix(size);
    return front;
}
uint64_t take_word(View& rest, size_t width) { uint64_t word = Word::BLANKS; std::memcpy(&word, take(rest, width).data(), width); return word; }

struct Packer {
    std::string rest;
    BitsOut codes;
    std::vector<uint64_t> words;
    uint32_t code[2][MOST_ROWS];
    uint16_t marked[MOST_ROWS];

    // Stores words[1..n) in the way that takes the least room; words[0] is known to the reader. how: SELDOM and LEFT.
    void put_field(const uint64_t* word, size_t n, unsigned width, int how) {
        constexpr uint32_t ODD = ~0u;   // no number
        size_t sample = n / 2;
        for (size_t r : {n / 4, n - 1 - n / 4}) if (const char last = char(Word(word[sample]).flush_right() >> 56); last < '0' || last > '9') sample = r;
        unsigned decimals = 0;
        for (unsigned d = 1; d < 7; ++d) if (char(Word(word[sample]).flush_right() >> 8 * (7 - d)) == '.') decimals = d;
        const Shape shape{width, decimals, (how & LEFT) != 0};
        // Bits of the best coding as numbers: by steps (0) or from the least value (1). The highest code stands for a word in "rest".
        uint64_t best = 8 * width * n;
        unsigned bits = 0, kind = 2;
        int32_t before = 0, least = INT32_MAX, value, ones = 0;
        if (shape.value(word[sample], value)) {
            shape.value(word[0], before);
            const int32_t start = before;
            for (size_t r = 1; r < n; ++r) {
                if (!shape.value(word[r], value)) { code[1][r] = ODD; continue; }
                code[1][r] = uint32_t(value);
                ones += value - before == 1;
                least = std::min(least, before = value);
            }
            const int32_t step = size_t(ones) > n / 2;
            uint32_t sizes[2][34] = {};
            before = start;
            for (size_t r = 1; r < n; ++r) {
                const uint32_t v = code[1][r];
                const bool odd = v == ODD && !shape.value(word[r], value);
                code[0][r] = odd ? ODD : folded(int32_t(v) - before - step);
                code[1][r] = odd ? ODD : v - uint32_t(least);
                if (!odd) before = int32_t(v);
                for (int k = 0; k < 2; ++k) ++sizes[k][bits_for(uint64_t(code[k][r]) + 1)];
            }
            for (unsigned k = 0; k < 2; ++k) {
                size_t left_out = n - 1;
                for (unsigned b = 1; b <= 28; ++b) {
                    left_out -= sizes[k][b];
                    const unsigned used = b == 1 && !left_out ? 0 : b;
                    if (const uint64_t cost = used * n + 8 * width * left_out; cost < best) { best = cost; bits = used; kind = k; }
                }
            }
            before = step;
        }
        uint64_t names[MOST_NAMES];
        if (const size_t count = best > 2 * n ? list_names(word, n, names) : 0; count && bits_for(count - 1) * n + 8 * width * count < best) {
            rest += char(NAME_LIST | how);
            rest += char(count - 1);
            for (size_t k = 0; k < count; ++k) put_word(rest, names[k], width);
            bits = bits_for(count - 1);
            codes.room(n * bits);
            for (size_t r = 1; r < n; ++r) codes.put(place_[r], bits);
        } else if (kind < 2) {
            rest += char(NUMBER | how | (kind ? 0 : STEPS));
            rest += char(decimals);
            rest += char(bits);
            put_number(rest, folded(kind ? least : before));
            codes.room(n * bits);
            const uint32_t top = (1u << bits) - 1;
            for (size_t r = 1; bits && r < n; ++r) {
                codes.put(std::min(code[kind][r], top), bits);
                if (code[kind][r] >= top) put_word(rest, word[r], width);
            }
        } else {
            rest += char(PLAIN | how);
            for (size_t r = 1; r < n; ++r) put_word(rest, word[r], width);
        }
    }

    void put_table(const char* text, size_t rows, size_t width, const char* end) {
        put_number(rest, rows);
        put_number(rest, width);
        rest.append(text, width);
        char differs[WIDEST + 8] = {};
        for (size_t at = 0; at < width; at += 8) {
            const size_t from = std::min(at, width - 8);
            uint64_t any = 0;
            for (const char *p = text + from, *stop = p + rows * width; p < stop; p += width) any |= load<uint64_t>(p) ^ load<uint64_t>(text + from);
            std::memcpy(differs + from, &any, 8);
        }
        struct Field { size_t at, width, changes; uint64_t sum; size_t copy_of; bool left; };
        std::vector<Field> fields;
        for (size_t at = 0, to; at + 1 < width; at = to) {
            bool varies = false;
            for (to = at; to + 1 < width && to < at + 8 && (differs[to] || text[to] != ' '); ++to) varies |= differs[to] != 0;
            if (varies) fields.push_back({at, to - at, 0, 0, 0, false});
            to += to == at;
        }
        words.resize(std::max(words.size(), fields.size() * rows));
        bool mark[MOST_ROWS] = {};
        for (size_t f = 0; f < fields.size(); ++f) {
            Field& x = fields[f];
            uint64_t *word = &words[f * rows], keep = low_bytes(x.width), before = 0;
            const char* p = text + x.at;
            for (size_t r = 0; r < rows; ++r, p += width) {
                uint64_t w = 0;
                if (end - p >= 8) w = load<uint64_t>(p); else std::memcpy(&w, p, x.width);
                word[r] = w = (w & keep) | (Word::BLANKS & ~keep);
                x.changes += w != before;
                x.left |= p[x.width - 1] == ' ';
                x.sum = (x.sum + w) * 0x9e3779b97f4a7c15;
                before = w;
            }
            for (x.copy_of = 0; x.copy_of < f; ++x.copy_of)
                if (const Field& y = fields[x.copy_of]; y.sum == x.sum && y.width == x.width && std::equal(word, word + rows, &words[x.copy_of * rows])) break;
            if (x.copy_of == f && x.changes <= rows / 4) for (size_t r = 1; r < rows; ++r) mark[r] |= word[r] != word[r - 1];
        }
        size_t count = 1;
        marked[0] = 0;
        for (size_t r = 1; r < rows; ++r) { marked[count] = uint16_t(r); count += mark[r]; }
        const bool marks = count > 1 && count <= rows / 2;
        rest += char(marks);
        codes.room(rows);
        for (size_t r = 1; marks && r < rows; ++r) codes.put(mark[r], 1);
        rest += char(fields.size());
        for (size_t f = 0; f < fields.size(); ++f) {
            const Field& x = fields[f];
            uint64_t* word = &words[f * rows];
            rest += char(x.at);
            rest += char(x.width);
            if (x.copy_of < f) { rest += char(COPY); rest += char(fields[x.copy_of].at); continue; }
            const bool seldom = marks && x.changes <= rows / 4;
            if (seldom) for (size_t k = 0; k < count; ++k) word[k] = word[marked[k]];
            put_field(word, seldom ? count : rows, unsigned(x.width), (seldom ? SELDOM : 0) | (x.left ? LEFT : 0));
        }
    }

private:
    // Lists the distinct words and notes the place of each in place_. 0 if there are too many.
    size_t list_names(const uint64_t* word, size_t n, uint64_t* names) {
        uint16_t slot[2 * MOST_NAMES] = {};
        size_t count = 0;
        for (size_t r = 1; r < n; ++r) {
            size_t at = word[r] * 0x9e3779b97f4a7c15 >> 55;
            while (slot[at] && names[slot[at] - 1] != word[r]) at = (at + 1) % (2 * MOST_NAMES);
            if (!slot[at]) {
                if (count == MOST_NAMES) return 0;
                names[count] = word[r];
                slot[at] = uint16_t(++count);
            }
            place_[r] = uint8_t(slot[at] - 1);
        }
        return count;
    }
    uint8_t place_[MOST_ROWS];
};

// Fills word[1..n).
void get_field(int how, unsigned width, uint64_t* word, size_t n, View& rest, BitsIn& codes) {
    if ((how & 3) == PLAIN) {
        for (size_t r = 1; r < n; ++r) word[r] = take_word(rest, width);
    } else if ((how & 3) == NAME_LIST) {
        uint64_t names[MOST_NAMES] = {};
        const size_t count = size_t(uint8_t(take(rest, 1)[0])) + 1;
        for (size_t k = 0; k < count; ++k) names[k] = take_word(rest, width);
        const unsigned bits = bits_for(count - 1);
        codes.need(bits * (n - 1));
        for (size_t r = 1; r < n; ++r) word[r] = names[codes.get(bits)];
    } else {
        const View head = take(rest, 2);
        const unsigned decimals = uint8_t(head[0]), bits = uint8_t(head[1]);
        if (decimals > 6 || bits > 28) damaged();
        const Shape shape{width, decimals, (how & LEFT) != 0};
        const uint32_t base = uint32_t(unfolded(uint32_t(get_number(rest)))), top = bits ? (1u << bits) - 1 : 1;
        int32_t value = 0;
        shape.value(word[0], value);
        codes.need(bits * (n - 1));
        for (size_t r = 1; r < n; ++r) {
            const uint32_t code = codes.get(bits);
            if (code == top) { shape.value(word[r] = take_word(rest, width), value); continue; }
            value = int32_t(how & STEPS ? uint32_t(value) + base + uint32_t(unfolded(code)) : base + code);
            word[r] = shape.text(value);
        }
    }
}

// Eight bytes may be written behind the table.
void get_table(char* text, size_t rows, size_t width, View& rest, BitsIn& codes) {
    const View first = take(rest, width);
    for (size_t r = 0; r < rows; ++r) std::memcpy(text + r * width, first.data(), width);
    uint16_t group[MOST_ROWS] = {};
    if (take(rest, 1)[0]) {
        codes.need(rows - 1);
        for (size_t r = 1; r < rows; ++r) group[r] = uint16_t(group[r - 1] + codes.get(1));
    }
    uint64_t word[MOST_ROWS];
    for (size_t fields = uint8_t(take(rest, 1)[0]); fields; --fields) {
        const View head = take(rest, 3);
        const size_t at = uint8_t(head[0]), size = uint8_t(head[1]);
        const int how = head[2];
        if (!size || size > 8 || at + size > width) damaged();
        const uint64_t keep = low_bytes(size);
        const auto set = [&](size_t r, uint64_t w) { char* p = text + r * width + at; w = (w & keep) | (load<uint64_t>(p) & ~keep); std::memcpy(p, &w, 8); };
        if ((how & 3) == COPY) {
            const size_t from = uint8_t(take(rest, 1)[0]);
            if (from >= at) damaged();
            for (size_t r = 1; r < rows; ++r) set(r, load<uint64_t>(text + r * width + from));
            continue;
        }
        word[0] = (load<uint64_t>(text + at) & keep) | (Word::BLANKS & ~keep);
        get_field(how, unsigned(size), word, how & SELDOM ? group[rows - 1] + size_t(1) : rows, rest, codes);
        if (how & SELDOM) for (size_t r = 1; r < rows; ++r) set(r, word[group[r]]);
        else for (size_t r = 1; r < rows; ++r) set(r, word[r]);
    }
}
}  // namespace

std::string pack_table(std::string_view text) {
    thread_local const std::unique_ptr<Packer> kept = std::make_unique<Packer>();
    Packer& packer = *kept;
    packer.rest.clear();
    packer.codes.clear();
    const char* const end = text.data() + text.size();
    size_t loose = 0;   // where the lines begin that belong to no table
    for (size_t at = 0; at < text.size();) {
        const size_t width = std::min(text.find('\n', at), text.size() - 1) + 1 - at;
        size_t rows = 1;
        while (rows < MOST_ROWS && at + (rows + 1) * width <= text.size() && text[at + (rows + 1) * width - 1] == '\n') ++rows;
        if (rows < FEWEST_ROWS || width < 8 || width > WIDEST) { at += width; continue; }
        put_number(packer.rest, at - loose);
        packer.rest.append(text, loose, at - loose);
        packer.put_table(text.data() + at, rows, width, end);
        loose = at += rows * width;
    }
    put_number(packer.rest, text.size() - loose);
    packer.rest.append(text, loose);
    std::string out;
    put_number(out, text.size());
    put_number(out, packer.codes.all().size());
    out.append(packer.codes.all()).append(deflate_text(packer.rest, 1));
    add_check(out);
    if (packer.rest.capacity() > 1 << 24) std::string().swap(packer.rest);
    return out;
}

std::string unpack_table(std::string_view packed) {
    packed = checked(packed);
    const uint64_t size = get_number(packed), coded = get_number(packed);
    BitsIn codes{take(packed, coded)};
    if (size > uint64_t(1) << 30 || packed.size() < 4) damaged();   // four bytes and the check number follow the codes
    const std::string all = inflate_text(packed);
    View rest = all;
    std::string out;
    out.reserve(size + 8);
    for (size_t at = 0;;) {
        const View loose = take(rest, get_number(rest));
        if (loose.size() > size - at) damaged();
        out.resize(at);
        out += loose;
        if ((at += loose.size()) == size) return out;
        const uint64_t rows = get_number(rest), width = get_number(rest);
        if (!rows || rows > MOST_ROWS || !width || width > WIDEST || rows * width > size - at) damaged();
        out.resize(at + rows * width + 8);
        get_table(&out[at], rows, width, rest, codes);
        at += rows * width;
    }
}

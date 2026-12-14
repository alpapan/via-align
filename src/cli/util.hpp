// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Files, child processes and threads.
#pragma once
#include "crew.hpp"
#include "messages.hpp"
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// A fault that can be shown to the user as it stands.
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };

// A fault of the machine (memory, disk, open files), which must end the run and not be blamed on an input.
struct MachineError : std::runtime_error { using std::runtime_error::runtime_error; };

// The reader of standard output has gone, as with "| head".
struct ReaderGone {};

// Reads a whole file, plain or gzip-compressed.
std::string read_file(const std::string& path);
// The same into a buffer of the calling thread, which its next call uses again. trailing: set if bytes that aren't gzip follow the compressed data.
std::string_view read_structure(const std::string& path, bool* trailing = nullptr);
// Asks the system to fetch the start of a file from the disk, without waiting for it.
void prefetch_file(const std::string& path);
// Whether the file lies in the system's cache, as far as samples show.
enum class Cached { yes, no, unknown };
Cached is_cached(const std::string& path);
// Tells the system that it may drop the file from its cache.
void forget_file(const std::string& path);
void write_file(const std::string& path, std::string_view text);
// Appends the pieces to a file; does nothing if all are empty.
void append_to(const std::string& path, const std::vector<std::string_view>& pieces);

bool is_folder(const std::string& path);
bool is_file(const std::string& path);
bool is_link(const std::string& path);
bool is_standard_output(const std::string& path);
inline bool ends_with(std::string_view text, std::string_view end) { return text.size() >= end.size() && text.substr(text.size() - end.size()) == end; }
inline bool starts_with(std::string_view text, std::string_view start) { return text.size() >= start.size() && text.substr(0, start.size()) == start; }
inline std::string_view trim(std::string_view text) {
    while (!text.empty() && (unsigned char)text.front() <= ' ') text.remove_prefix(1);
    while (!text.empty() && (unsigned char)text.back() <= ' ') text.remove_suffix(1);
    return text;
}
inline bool is_control(char c) { return (unsigned char)c < ' ' || c == 127; }
inline bool has_control(std::string_view text) { bool any = false; for (const char c : text) any |= is_control(c); return any; }
std::string lower(std::string_view text);
// "1 chain", "2 chains".
std::string count_of(size_t n, const std::string& thing);
std::string base_name(const std::string& path);
std::string absolute(const std::string& path);
// The names in a folder, sorted, without "." and "..".
std::vector<std::string> list_folder(const std::string& path);
void make_folder(const std::string& path);
// A folder of this user that not everyone can write to (group: nor its group); a link counts only if it is this user's too.
bool is_own_folder(const std::string& path, bool group = false);
// Gives a folder the rights that a new one gets.
void open_folder(const std::string& path);

// Finds a program on PATH; a name with a slash is taken as a path. Empty if there is none.
std::string find_program(const std::string& name);

// What a child process used.
struct Usage { double cpu_seconds = 0; long peak_kb = 0; };

// A child process. If it still runs when the object goes out of scope, it is stopped.
class Child {
public:
    // The descriptor that the child gets as 1 and 2; -1 for none. Its standard input is empty.
    struct Files { int log = -1; };
    Child() = default;
    // Starts argv[0] in "folder". most_seconds: a limit of CPU time, at which SIGXCPU ends the child; 0 for none.
    Child(char* const* argv, char* const* env, const char* folder, Files files, unsigned most_seconds = 0);
    ~Child();
    Child(Child&& other) noexcept { *this = std::move(other); }
    Child& operator=(Child&& other) noexcept { std::swap(id_, other.id_); return *this; }
    // Returns the exit code, or 128 + the signal that ended the child.
    int wait();
    bool running() const { return id_; }   // not yet waited for
private:
    int id_ = 0;
};

// Returns a descriptor of the same file that lies above those which a Child is given, and closes on exec. Takes over "fd"; passes -1 on.
int out_of_the_way(int fd);

// Runs a program in "folder" with its standard output and error sent to "log", and waits for it.
// env: its whole environment as NAME=value; null passes ours on. Returns its exit code, or 128 + the signal that ended it.
int run_program(const std::vector<std::string>& argv, const std::string& folder, const std::string& log,
                const std::vector<std::string>* env = nullptr);

// From here on the child process is stopped when this process is interrupted.
void watch_child(int child);
// Waits for the end of a watched child. Returns as run_program does.
int wait_for_child(int child, Usage* usage = nullptr);

// The environment for an engine: the C locale and the variables that locate libraries.
std::vector<std::string> plain_environment();
// Our whole environment, with the C locale.
std::vector<std::string> whole_environment();

// The last line of a log file, in plain words.
std::string last_line(const std::string& log);

// A folder below the one named by the variable, else below $HOME; empty if neither is set.
std::string home_folder(const char* variable, const char* under_variable, const char* under_home);
// The path of this program's executable file.
std::string own_path();
unsigned cores();
uint64_t free_disk(const std::string& folder);
uint64_t given_memory();   // $VIA_ALIGN_MEMORY (gigabytes) in bytes; 0 if it isn't set. Throws Error if it is no number.
uint64_t free_memory();    // at most that
void remove_all(const std::string& path);
void sync_file(const std::string& path);
// Writes the file unless it exists, safely against other processes. True if it then holds this text.
bool claim(const std::string& path, const std::string& text, bool durable = true);
void rename_file(const std::string& from, const std::string& to, bool durable = true);   // durable: the file is put on the disk first

// Splits at every separator; the pieces point into "text".
std::vector<std::string_view> split_at(std::string_view text, char separator);

// Calls take(line) for every line of a file, without the line end. The file is read in pieces.
void for_each_line(const std::string& path, const std::function<void(std::string_view)>& take);

// A 64-bit hash that is the same on every machine.
uint64_t hash_text(std::string_view text, uint64_t seed);

// zlib, with the plain size in front. inflate_text throws Error on damaged input.
std::string deflate_text(std::string_view text, int level = 6);
std::string inflate_text(std::string_view packed);

// add_check appends four bytes by which damage is seen. checked returns the record without them, or throws Error if they don't fit.
void add_check(std::string& record);
std::string_view checked(std::string_view record);

// Packs text that holds tables with lines of one length, such as mmCIF (columns.cpp). unpack_table throws Error on damaged input.
std::string pack_table(std::string_view text);
std::string unpack_table(std::string_view packed);

// Whole numbers in one to ten bytes. get_number throws Error at the end of the text.
void put_number(std::string& out, uint64_t v);
uint64_t get_number(std::string_view& text);

// A file mapped into memory, read-only.
class Mapped {
public:
    Mapped() = default;
    explicit Mapped(const std::string& path);
    ~Mapped();
    Mapped(Mapped&& other) noexcept : text_(other.text_) { other.text_ = {}; }
    Mapped& operator=(Mapped&& other) noexcept { std::swap(text_, other.text_); asked_to_ = other.asked_to_ = 0; return *this; }
    std::string_view text() const { return text_; }
    // Has the bytes [from, to) fetched from the disk, without waiting for them.
    void prefetch(uint64_t from, uint64_t to) const;
private:
    std::string_view text_;
    mutable uint64_t asked_from_ = 0, asked_to_ = 0;   // the last long stretch
};

// An output file. A plain file is written under another name and renamed by finish(), so that a failed run leaves no half file. "-" is standard output.
// durable: finish() waits until the file is on the disk. append: the text goes straight behind what the file holds.
// follow: a link or a pipe at this path is written through; otherwise it is replaced (append: refused).
class Output {
public:
    explicit Output(const std::string& path, bool durable = true, bool append = false, bool follow = false);
    ~Output();
    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;
    void write(std::string_view text);
    uint64_t size() const { return size_; }
    void finish();
private:
    std::string path_, draft_;
    FILE* file_ = nullptr;
    uint64_t size_ = 0;
    bool durable_;
};

// A new folder that is removed, with all it holds, when the object goes out of scope.
class TempFolder {
public:
    explicit TempFolder(const std::string& parent);
    ~TempFolder();
    TempFolder(const TempFolder&) = delete;
    TempFolder& operator=(const TempFolder&) = delete;
    const std::string& path() const { return path_; }
    // A folder for temporary files: the given one, else $TMPDIR, else /dev/shm if it has room, else /tmp.
    static std::string parent(const std::string& given);
    static bool is_named_like_one(const std::string& path);
    // Renames the folder to "name", which must not exist yet, and keeps it. durable: its files are put on the disk first.
    void keep_as(const std::string& name, bool durable = true);
private:
    std::string path_;
};

// After this call SIGINT, SIGTERM or SIGHUP is passed to the child processes and makes stop_if_interrupted() throw,
// so that temporary folders are cleared. A further signal some seconds later ends the program at once and leaves them.
// Signals that are ignored already (nohup) stay ignored.
void catch_interrupts();
void stop_if_interrupted();

// CPU seconds of this process and of the child processes it has waited for, and wall-clock seconds.
struct Clock {
    double cpu, wall;
    static Clock now();
};

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "util.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <mutex>
#include <thread>
#include <utility>
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>
#include <zlib.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif
#ifdef __linux__
#include <sys/syscall.h>
#endif

extern "C" char** environ;

static std::string reason() { return std::strerror(errno); }

constexpr size_t MOST_BYTES = size_t(1) << 30;   // of one file or record, unpacked

static mode_t read_mask() { const mode_t mask = ::umask(0); ::umask(mask); return mask; }
static const mode_t MASK = read_mask();

static std::atomic<bool> interrupted{false};
static std::atomic<pid_t> children[1024];   // running child processes; 0 marks a free place

namespace {
// Room for a file's text. It is not cleared, and a few bytes beyond the text may be read.
struct Room {
    char* at = nullptr;
    size_t size = 0;
    ~Room() { std::free(at); }
    void need(size_t bytes) {
        if (bytes <= size) return;
        bytes = std::max(bytes, std::min(size + size / 2, MOST_BYTES));
        char* more = static_cast<char*>(std::realloc(at, bytes + 64));
        if (!more) throw std::bad_alloc();
        at = more;
        size = bytes;
    }
};

constexpr size_t MOST_TEXT = MOST_BYTES - (1u << 16);

size_t read_whole(const std::string& path, Room& room) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0 && errno != ENOENT && errno != EACCES && errno != EISDIR && errno != ELOOP) throw MachineError(path + " can't be opened: " + reason());
    if (fd < 0) throw Error("can't be opened: " + reason());
    const struct Close { int fd; ~Close() { ::close(fd); } } close{fd};
    struct stat s;
    const size_t expected = ::fstat(fd, &s) == 0 && S_ISREG(s.st_mode) ? size_t(s.st_size) : 0;
    for (size_t have = 0;;) {
        if (have > MOST_BYTES) return have;
        if (have >= room.size || room.size <= expected) room.need(std::min(std::max({expected + 1, 2 * have, size_t(1) << 16}), MOST_BYTES + 1));
        const ssize_t got = ::read(fd, room.at + have, room.size - have);
        if (got < 0 && errno == EINTR) continue;
        if (got < 0) throw MachineError(path + " can't be read: " + reason());
        have += size_t(got);
        if (!got || (expected && have == expected)) return have;
    }
}

bool is_gzip(const char* at, size_t size) { return size > 1 && at[0] == '\x1f' && at[1] == '\x8b'; }

// Unpacks gzip members that follow each other. Other bytes after a member are passed over.
size_t unzip(const char* at, size_t size, Room& room, bool* trailing) {
    struct Stream : z_stream { ~Stream() { inflateEnd(this); } } z{};
    if (inflateInit2(&z, 15 + 16) != Z_OK) throw std::bad_alloc();
    size_t have = 0;
    room.need(std::min(std::max(5 * size, size_t(1) << 16), MOST_BYTES));
    for (;;) {
        if (have == room.size) room.need(std::min(2 * have, MOST_BYTES));
        z.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(at));
        z.avail_in = uInt(size);
        z.next_out = reinterpret_cast<Bytef*>(room.at + have);
        z.avail_out = uInt(std::min(room.size, MOST_BYTES) - have);
        const int code = inflate(&z, Z_NO_FLUSH);
        have = size_t(reinterpret_cast<char*>(z.next_out) - room.at);
        at += size - z.avail_in;
        size = z.avail_in;
        if (have > MOST_TEXT) throw Error("holds more than 1 GB of text");
        if (code == Z_MEM_ERROR) throw std::bad_alloc();
        if (code != Z_OK && code != Z_STREAM_END && code != Z_BUF_ERROR) throw Error(std::string("can't be read: ") + (z.msg ? z.msg : "compressed data error"));
        if (code != Z_STREAM_END) { if (z.avail_out) throw Error("the compressed file is cut short"); continue; }
        if (!is_gzip(at, size)) break;
        inflateReset(&z);
    }
    if (trailing) *trailing = size;
    return have;
}

std::string_view read_into(const std::string& path, Room& plain, Room& packed, bool* trailing) {
    size_t size = read_whole(path, plain);
    if (is_gzip(plain.at, size)) {
        std::swap(plain.at, packed.at);
        std::swap(plain.size, packed.size);
        size = unzip(packed.at, size, plain, trailing);
    }
    if (size > MOST_TEXT) throw Error("holds more than 1 GB of text");
    return {plain.at, size};
}
}  // namespace

std::string read_file(const std::string& path) {
    Room plain, packed;
    return std::string(read_into(path, plain, packed, nullptr));
}

std::string_view read_structure(const std::string& path, bool* trailing) {
    constexpr size_t MOST_KEPT = size_t(1) << 24;   // bytes that stay allocated between calls
    static thread_local Room plain, packed;
    for (Room* r : {&plain, &packed}) if (r->size > MOST_KEPT) { std::free(r->at); r->at = nullptr; r->size = 0; }
    return read_into(path, plain, packed, trailing);
}

void prefetch_file([[maybe_unused]] const std::string& path) {
#ifdef POSIX_FADV_WILLNEED
    constexpr off_t MOST = 1 << 20;
    if (const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK); fd >= 0) { ::posix_fadvise(fd, 0, MOST, POSIX_FADV_WILLNEED); ::close(fd); }
#endif
}

Cached is_cached([[maybe_unused]] const std::string& path) {
    Cached cached = Cached::unknown;
#ifdef RWF_NOWAIT
    constexpr off_t SAMPLES = 16;
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return cached;
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
    // A sample that misses is fetched, so each call looks at other places.
    const off_t step = std::max<off_t>(::lseek(fd, 0, SEEK_END) / SAMPLES, 1), shift = off_t(uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()) % uint64_t(step));
    cached = Cached::yes;
    for (off_t k = 0; k < SAMPLES && cached == Cached::yes; ++k) {
        char one;
        const iovec to = {&one, 1};
        if (::preadv2(fd, &to, 1, step * k + shift, RWF_NOWAIT) < 0) cached = errno == EAGAIN ? Cached::no : Cached::unknown;
    }
    ::close(fd);
#endif
    return cached;
}

void forget_file([[maybe_unused]] const std::string& path) {
#ifdef POSIX_FADV_DONTNEED
    if (const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) { ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED); ::close(fd); }
#endif
}

void append_to(const std::string& path, const std::vector<std::string_view>& pieces) {
    constexpr size_t AT_ONCE = 512;
    int fd = -1;
    const struct Close { int& fd; ~Close() { if (fd >= 0) ::close(fd); } } close{fd};
    iovec list[AT_ONCE];
    for (size_t k = 0, skip = 0; k < pieces.size();) {   // skip: bytes of piece k that are written
        size_t count = 0;
        for (size_t j = k; j < pieces.size() && count < AT_ONCE; ++j)
            if (const size_t from = j == k ? skip : 0; pieces[j].size() > from) list[count++] = {const_cast<char*>(pieces[j].data()) + from, pieces[j].size() - from};
        if (!count) break;
        if (fd < 0 && (fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0666)) < 0) throw Error(path + " can't be written: " + reason());
        const ssize_t done = ::writev(fd, list, int(count));
        if (done < 0 && errno == EINTR) continue;
        if (done < 0) throw Error(path + " can't be written: " + reason());
        for (skip += size_t(done); k < pieces.size() && skip >= pieces[k].size(); ++k) skip -= pieces[k].size();
    }
    if (fd >= 0 && ::close(std::exchange(fd, -1)) != 0) throw Error(path + " can't be written: " + reason());
}

void write_file(const std::string& path, std::string_view text) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0666);
    if (fd < 0) throw Error(path + " can't be written: " + reason());
    while (!text.empty()) {
        const ssize_t done = ::write(fd, text.data(), text.size());
        if (done < 0 && errno == EINTR) continue;
        if (done < 0) { const std::string why = reason(); ::close(fd); throw Error(path + " can't be written: " + why); }
        text.remove_prefix(size_t(done));
    }
    if (::close(fd) != 0) throw Error(path + " can't be written: " + reason());
}

bool is_folder(const std::string& path) { struct stat s; return ::stat(path.c_str(), &s) == 0 && S_ISDIR(s.st_mode); }
bool is_file(const std::string& path) { struct stat s; return ::stat(path.c_str(), &s) == 0 && S_ISREG(s.st_mode); }
bool is_link(const std::string& path) { struct stat s; return ::lstat(path.c_str(), &s) == 0 && S_ISLNK(s.st_mode); }
bool is_standard_output(const std::string& path) {
    struct stat a, b;
    return ::stat(path.c_str(), &a) == 0 && ::fstat(1, &b) == 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}
std::string lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return out;
}

std::string count_of(size_t n, const std::string& thing) {
    return std::to_string(n) + " " + (n == 1 ? thing : thing == "query" ? "queries" : thing + "s");
}

std::string base_name(const std::string& path) { return path.substr(path.rfind('/') + 1); }

std::string absolute(const std::string& path) {
    char buffer[PATH_MAX];
    if (!::realpath(path.c_str(), buffer)) throw Error(path + ": " + reason());
    return buffer;
}

std::vector<std::string> list_folder(const std::string& path) {
    DIR* d = ::opendir(path.c_str());
    if (!d) throw Error(path + " can't be read: " + reason());
    std::vector<std::string> names;
    while (dirent* e = ::readdir(d))
        if (std::strcmp(e->d_name, ".") && std::strcmp(e->d_name, "..")) names.emplace_back(e->d_name);
    ::closedir(d);
    std::sort(names.begin(), names.end());
    return names;
}

void make_folder(const std::string& path) {
    std::error_code fault;
    std::filesystem::create_directories(path, fault);
    if (fault) throw Error("the folder " + path + " can't be made: " + fault.message());
}

bool is_own_folder(const std::string& path, bool group) {
    struct stat link, s;
    return ::lstat(path.c_str(), &link) == 0 && ::stat(path.c_str(), &s) == 0 && S_ISDIR(s.st_mode) && link.st_uid == ::geteuid() && s.st_uid == ::geteuid() && !(s.st_mode & (group ? S_IWOTH | S_IWGRP : S_IWOTH));
}

void open_folder(const std::string& path) { ::chmod(path.c_str(), 0777 & ~MASK); }

std::string find_program(const std::string& name) {
    const auto usable = [](const std::string& p) { return is_file(p) && ::access(p.c_str(), X_OK) == 0; };
    if (name.find('/') != std::string::npos) return usable(name) ? absolute(name) : "";
    const char* env = std::getenv("PATH");
    std::string_view rest = env ? env : "";
    while (!rest.empty()) {
        const size_t colon = std::min(rest.find(':'), rest.size());
        const std::string candidate = (colon ? std::string(rest.substr(0, colon)) : ".") + "/" + name;
        if (usable(candidate)) return absolute(candidate);
        rest.remove_prefix(std::min(colon + 1, rest.size()));
    }
    return "";
}

void watch_child(int child) {
    for (auto& c : children) { pid_t none = 0; if (!c && c.compare_exchange_strong(none, child)) break; }
    if (interrupted) ::kill(child, SIGTERM);
}

// The child stays unreaped until it is off the list, so that a signal can't hit another process with the same number.
static bool reap(pid_t child, int& status, rusage& used) {
    siginfo_t ended;
    while (::waitid(P_PID, id_t(child), &ended, WEXITED | WNOWAIT) < 0 && errno == EINTR) {}
    for (auto& c : children) if (c == child) { c = 0; break; }
    while (::wait4(child, &status, 0, &used) < 0) if (errno != EINTR) return false;
    return true;
}

int wait_for_child(int child, Usage* usage) {
    int status = 0;
    rusage used {};
    if (!reap(child, status, used)) throw Error("waiting for a child process failed: " + reason());
#ifdef __APPLE__
    used.ru_maxrss /= 1024;   // macOS counts bytes
#endif
    if (usage) *usage = {double(used.ru_utime.tv_sec + used.ru_stime.tv_sec) + 1e-6 * double(used.ru_utime.tv_usec + used.ru_stime.tv_usec), used.ru_maxrss};
    if (WIFSIGNALED(status)) ::usleep(20000);   // Ctrl-C may reach the child before this process
    stop_if_interrupted();
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
}

int out_of_the_way(int fd) {
    if (fd < 0 || fd > 4) return fd;
    const int higher = ::fcntl(fd, F_DUPFD_CLOEXEC, 5);
    ::close(fd);
    return higher;
}

// Between vfork and exec the child shares our memory, so it makes nothing but system calls. Returns the child's number; "fault" is set if it couldn't start.
static pid_t __attribute__((noinline)) spawn(char* const* argv, char* const* env, const char* folder, const int (&from)[3], const rlimit* cpu, volatile int& fault) {
    sigset_t all, none, before;
    sigfillset(&all);
    sigemptyset(&none);
    struct sigaction usual {};
    usual.sa_handler = SIG_DFL;
    ::pthread_sigmask(SIG_SETMASK, &all, &before);
#ifdef __linux__
    const pid_t child = ::vfork();
#else
    const pid_t child = ::fork();
#endif
    if (child == 0) {
        bool ready = ::chdir(folder) == 0;
        for (int fd = 0; fd < 3; ++fd) ready = ready && (from[fd] < 0 || ::dup2(from[fd], fd) == fd);
        if (cpu) {
            const rlimit no_core = {0, 0};
            ::setrlimit(RLIMIT_CORE, &no_core);
            ::setrlimit(RLIMIT_CPU, cpu);
        }
        if (ready) {
            ::sigaction(SIGPIPE, &usual, nullptr);
            ::sigprocmask(SIG_SETMASK, &none, nullptr);
            ::execve(argv[0], argv, env);
        }
        fault = errno;
        ::_exit(127);
    }
    if (child < 0) fault = errno;
    ::pthread_sigmask(SIG_SETMASK, &before, nullptr);
    return child;
}

Child::Child(char* const* argv, char* const* env, const char* folder, Files files, unsigned most_seconds) {
    stop_if_interrupted();
    static const int nothing = out_of_the_way(::open("/dev/null", O_RDWR | O_CLOEXEC));
    static const rlimit granted = [] { rlimit r = {RLIM_INFINITY, RLIM_INFINITY}; ::getrlimit(RLIMIT_CPU, &r); return r; }();
    const rlimit cpu = {std::min<rlim_t>(most_seconds, granted.rlim_cur), granted.rlim_max};
    const int log = files.log >= 0 ? files.log : nothing;
    volatile int fault = 0;
    const pid_t child = spawn(argv, env, folder, {nothing, log, log}, most_seconds ? &cpu : nullptr, fault);
    if (fault) {
        if (child > 0) while (::waitpid(child, nullptr, 0) < 0 && errno == EINTR) {}
        throw Error(std::string(argv[0]) + " can't be started: " + std::strerror(fault));
    }
    watch_child(id_ = child);
}

Child::~Child() {
    if (!id_) return;
    ::kill(id_, SIGKILL);
    int status;
    rusage used;
    reap(id_, status, used);
}

int Child::wait() {
    return wait_for_child(std::exchange(id_, 0));
}

int run_program(const std::vector<std::string>& argv, const std::string& folder, const std::string& log,
                const std::vector<std::string>* env) {
    std::vector<char*> args, vars;
    for (const std::string& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    if (env) for (const std::string& v : *env) vars.push_back(const_cast<char*>(v.c_str()));
    vars.push_back(nullptr);
    const struct File { int fd; ~File() { if (fd >= 0) ::close(fd); } } said{out_of_the_way(::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | (log == "/dev/stderr" ? 0 : O_NOFOLLOW), 0666))};
    if (said.fd < 0) throw Error(log + " can't be written: " + reason());
    return Child(args.data(), env ? vars.data() : environ, folder.c_str(), {said.fd}).wait();
}

std::vector<std::string> plain_environment() {
    std::vector<std::string> env = {"LC_ALL=C"};
    for (const char* name : {"LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"})
        if (const char* value = std::getenv(name)) env.push_back(std::string(name) + "=" + value);
    return env;
}

std::vector<std::string> whole_environment() {
    std::vector<std::string> env = {"LC_ALL=C"};
    for (char** v = environ; *v; ++v) if (!starts_with(*v, "LC_ALL=")) env.emplace_back(*v);
    return env;
}

std::string last_line(const std::string& log) {
    const std::string text(trim(read_file(log)));
    return plain_words(std::string_view(text).substr(text.rfind('\n') + 1, 300));
}

std::string home_folder(const char* variable, const char* under_variable, const char* under_home) {
    if (const char* v = std::getenv(variable); v && *v) return std::string(v) + under_variable;
    const char* home = std::getenv("HOME");
    return home && *home ? std::string(home) + under_home : "";
}

std::string own_path() {
#ifdef __APPLE__
    char buffer[PATH_MAX];
    uint32_t size = sizeof buffer;
    if (_NSGetExecutablePath(buffer, &size) != 0) throw Error("the path of this program is too long");
    return absolute(buffer);
#else
    return absolute("/proc/self/exe");
#endif
}

unsigned cores() {
#ifdef __linux__
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) return unsigned(std::clamp(CPU_COUNT(&set), 1, 512));
#endif
    return std::max(1u, std::thread::hardware_concurrency());
}

uint64_t free_disk(const std::string& folder) {
    struct statvfs s;
    return ::statvfs(folder.c_str(), &s) == 0 ? uint64_t(s.f_bavail) * s.f_frsize : 0;
}

uint64_t given_memory() {
    const char* given = std::getenv("VIA_ALIGN_MEMORY");
    if (!given || !*given) return 0;
    char* end = nullptr;
    const double gigabytes = std::strtod(given, &end);
    if (*end || !(gigabytes >= 1e-6 && gigabytes <= 1e6)) throw Error("VIA_ALIGN_MEMORY takes a number of gigabytes, such as 32, not \"" + std::string(given) + "\"");
    return uint64_t(gigabytes * 1e9);
}

uint64_t free_memory() {
    uint64_t bytes = uint64_t(::sysconf(_SC_PHYS_PAGES)) * uint64_t(::sysconf(_SC_PAGESIZE)) / 2;
    const auto number_after = [](const char* path, const char* word, uint64_t& value) {
        FILE* f = std::fopen(path, "r");
        if (!f) return false;
        bool found = false;
        char line[256];
        while (!found && std::fgets(line, sizeof line, f)) {
            unsigned long long v = 0;
            found = starts_with(line, word) && std::sscanf(line + std::strlen(word), "%llu", &v) == 1;
            if (found) value = v;
        }
        std::fclose(f);
        return found;
    };
    uint64_t a = 0, b = 0;
    if (number_after("/proc/meminfo", "MemAvailable:", a)) bytes = a * 1024;
    if (number_after("/sys/fs/cgroup/memory.max", "", a) && number_after("/sys/fs/cgroup/memory.current", "", b) && a > b) bytes = std::min(bytes, a - b);
    return given_memory() ? std::min(bytes, given_memory()) : bytes;
}

void remove_all(const std::string& path) {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
}

void sync_file(const std::string& path) {
    if (const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); fd >= 0) { ::fsync(fd); ::close(fd); }
}

bool claim(const std::string& path, const std::string& text, bool durable) {
    if (!is_file(path)) {
        const TempFolder draft(path.substr(0, path.rfind('/')));
        write_file(draft.path() + "/text", text);
        if (durable) sync_file(draft.path() + "/text");
        if (::link((draft.path() + "/text").c_str(), path.c_str()) != 0 && errno != EEXIST) rename_file(draft.path() + "/text", path);   // no hard links here
    }
    return read_file(path) == text;
}

void rename_file(const std::string& from, const std::string& to, bool durable) {
    if (durable) sync_file(from);
    if (std::rename(from.c_str(), to.c_str()) != 0) throw Error(to + " can't be written: " + reason());
}

std::vector<std::string_view> split_at(std::string_view text, char separator) {
    std::vector<std::string_view> pieces;
    for (size_t end; (end = text.find(separator)) != std::string_view::npos; text.remove_prefix(end + 1)) pieces.push_back(text.substr(0, end));
    pieces.push_back(text);
    return pieces;
}

void for_each_line(const std::string& path, const std::function<void(std::string_view)>& take) {
    gzFile f = gzopen(path.c_str(), "rb");
    if (!f) throw Error(path + " can't be opened: " + reason());
    const struct Close { gzFile f; ~Close() { gzclose(f); } } close{f};
    gzbuffer(f, 1u << 18);
    std::string buffer(1u << 20, '\0');
    size_t have = 0;
    for (bool more = true; more;) {
        if (have == buffer.size()) {
            if (have >= (1u << 28)) throw Error(path + " holds a line that is too long");
            buffer.resize(2 * have);
        }
        const int got = gzread(f, buffer.data() + have, unsigned(buffer.size() - have));
        int code = Z_OK;
        if (got < 0 || (got == 0 && (gzerror(f, &code), code != Z_OK))) throw Error(path + " can't be read to its end");
        more = got > 0;
        have += size_t(got);
        std::string_view rest(buffer.data(), have);
        for (size_t end; (end = rest.find('\n')) != std::string_view::npos; rest.remove_prefix(end + 1))
            take(rest.substr(0, end && rest[end - 1] == '\r' ? end - 1 : end));
        if (!more && !rest.empty()) take(rest);
        std::memmove(buffer.data(), rest.data(), rest.size());
        have = rest.size();
        stop_if_interrupted();
    }
}

uint64_t hash_text(std::string_view text, uint64_t seed) {
    uint64_t h = 0xcbf29ce484222325ull ^ seed;   // FNV-1a, then the final mix of SplitMix64
    for (unsigned char c : text) h = (h ^ c) * 0x100000001b3ull;
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

static uint32_t check_number(std::string_view bytes) {
    constexpr uint64_t ODD = 0x9e3779b97f4a7c15;
    const auto mixed = [](uint64_t sum, uint64_t word) { sum += word; return (sum << 29 | sum >> 35) * ODD; };
    uint64_t sum[4] = {bytes.size(), 1, 2, 3}, word[4];
    for (; bytes.size() >= sizeof word; bytes.remove_prefix(sizeof word)) {
        std::memcpy(word, bytes.data(), sizeof word);
        for (int k = 0; k < 4; ++k) sum[k] = mixed(sum[k], word[k]);
    }
    std::memset(word, 0, sizeof word);
    bytes.copy(reinterpret_cast<char*>(word), sizeof word);
    uint64_t all = 0;
    for (int k = 0; k < 4; ++k) all = mixed(all, mixed(sum[k], word[k]));
    return uint32_t(all >> 32);
}

void add_check(std::string& record) {
    const uint32_t sum = check_number(record);
    record.append(reinterpret_cast<const char*>(&sum), sizeof sum);
}

std::string_view checked(std::string_view record) {
    uint32_t sum = 0;
    if (record.size() >= sizeof sum) { std::memcpy(&sum, record.data() + record.size() - sizeof sum, sizeof sum); record.remove_suffix(sizeof sum); }
    if (sum != check_number(record)) throw Error("a stored record is damaged");
    return record;
}

void put_number(std::string& out, uint64_t v) {
    for (; v > 127; v >>= 7) out += char(v | 128);
    out += char(v);
}

uint64_t get_number(std::string_view& text) {
    uint64_t v = 0;
    for (int shift = 0; shift < 64 && !text.empty(); shift += 7) {
        const unsigned char c = (unsigned char)text[0];
        text.remove_prefix(1);
        v |= uint64_t(c & 127) << shift;
        if (c < 128) return v;
    }
    throw Error("a stored record is damaged");
}

std::string deflate_text(std::string_view text, int level) {
    std::string out;
    put_number(out, text.size());
    const size_t head = out.size();
    uLongf size = compressBound(uLong(text.size()));
    out.resize(head + size);
    if (compress2(reinterpret_cast<Bytef*>(out.data() + head), &size, reinterpret_cast<const Bytef*>(text.data()), uLong(text.size()), level) != Z_OK) throw std::bad_alloc();
    out.resize(head + size);
    return out;
}

std::string inflate_text(std::string_view packed) {
    const uint64_t plain = get_number(packed);
    if (plain > MOST_BYTES || plain > 1100 * (packed.size() + 16)) throw Error("a stored record is damaged");   // zlib packs 1,032 to 1 at best
    std::string out(plain, '\0');
    uLongf size = uLongf(plain);
    if (uncompress(reinterpret_cast<Bytef*>(out.data()), &size, reinterpret_cast<const Bytef*>(packed.data()), uLong(packed.size())) != Z_OK || size != plain)
        throw Error("a stored record is damaged");
    return out;
}

namespace {
constexpr size_t LARGE = size_t(2) << 20;   // bytes of a large page

size_t page() { static const size_t bytes = size_t(::sysconf(_SC_PAGESIZE)); return bytes; }

// The system takes no more than some hundred kilobytes from a call.
void ask_for(char* at, size_t bytes) { for (size_t k = 0, step = LARGE / 4; k < bytes; k += step) ::madvise(at + k, std::min(step, bytes - k), MADV_WILLNEED); }

// At an address that lets the system map large pages of the file whole.
void* map_file(int fd, size_t bytes) {
    if (bytes < LARGE) return ::mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
    char* room = static_cast<char*>(::mmap(nullptr, bytes + LARGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (room == MAP_FAILED) return room;
    char* at = room + (-uintptr_t(room) & (LARGE - 1));
    if (::mmap(at, bytes, PROT_READ, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED) { const int why = errno; ::munmap(room, bytes + LARGE); errno = why; return MAP_FAILED; }
    char* end = at + (bytes + page() - 1) / page() * page();
    if (at > room) ::munmap(room, size_t(at - room));
    if (end < room + bytes + LARGE) ::munmap(end, size_t(room + bytes + LARGE - end));
    return at;
}

#ifdef __linux__
// Long stretches are read in large pages, which costs less than half. The system does so only for one who waits, so a thread waits for
// the stretches in turn. Each is a second mapping of its file.
constexpr int POPULATE_READ = 22;   // code of madvise, from Linux 5.14 on
std::mutex fetch_lock;
std::deque<std::pair<char*, size_t>>* waiting;   // null: no thread is at work

void* fetch_waiting(void*) {
    constexpr size_t MOST_MAPPED = 16 * LARGE;
    for (;;) {
        fetch_lock.lock();
        if (waiting->empty()) { delete std::exchange(waiting, nullptr); fetch_lock.unlock(); return nullptr; }
        auto [at, left] = waiting->front();
        waiting->pop_front();
        fetch_lock.unlock();
        for (size_t some; left; at += some, left -= some) {
            some = std::min(left, MOST_MAPPED);
            for (size_t k = 0; k < some; k += LARGE) {
                const size_t piece = std::min(LARGE, some - k);
                unsigned char whole = 0;   // systems before Linux 5.18 read a part only
                if (::madvise(at + k, 1, POPULATE_READ) || ::mincore(at + k + (piece - 1) / page() * page(), 1, &whole) || !(whole & 1)) ask_for(at + k, piece);
            }
            ::munmap(at, some);
        }
    }
}

// Called with fetch_lock held.
bool fetch_large(char* at, size_t bytes) {
    if (::madvise(at, bytes, MADV_HUGEPAGE)) return false;
    void* twin = ::mremap(at, 0, bytes, MREMAP_MAYMOVE);
    if (twin == MAP_FAILED) return false;
    if (!waiting) {
        sigset_t all, before;
        pthread_attr_t how;
        pthread_t thread;
        sigfillset(&all);
        ::pthread_sigmask(SIG_BLOCK, &all, &before);
        pthread_attr_init(&how);
        pthread_attr_setdetachstate(&how, PTHREAD_CREATE_DETACHED);
        const bool started = !pthread_create(&thread, &how, fetch_waiting, nullptr);
        pthread_attr_destroy(&how);
        ::pthread_sigmask(SIG_SETMASK, &before, nullptr);
        if (!started) { ::munmap(twin, bytes); return false; }
        waiting = new std::deque<std::pair<char*, size_t>>;
    }
    waiting->emplace_back(static_cast<char*>(twin), bytes);
    return true;
}
#endif
}  // namespace

Mapped::Mapped(const std::string& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    struct stat s;
    if (fd < 0 || ::fstat(fd, &s) != 0) { const std::string why = reason(); if (fd >= 0) ::close(fd); throw Error(path + " can't be opened: " + why); }
    void* at = s.st_size ? map_file(fd, size_t(s.st_size)) : nullptr;
    ::close(fd);
    if (at == MAP_FAILED) throw Error(path + " can't be read: " + reason());
    text_ = {static_cast<const char*>(at), size_t(s.st_size)};
}

void Mapped::prefetch(uint64_t from, uint64_t to) const {
    char* const file = const_cast<char*>(text_.data());
    to = std::min<uint64_t>(to, text_.size());
    if (from >= to) return;
#ifdef __linux__
    {
        std::lock_guard<std::mutex> hold(fetch_lock);
        if (from >= asked_from_ && to <= asked_to_) return;
        const uint64_t first = from / LARGE * LARGE, end = std::min<uint64_t>((to + LARGE - 1) / LARGE * LARGE, text_.size());
        if (to - from >= std::min<uint64_t>(LARGE, text_.size() / 2) && fetch_large(file + first, end - first)) { asked_from_ = first; asked_to_ = end; return; }
    }
#endif
    from -= from % page();
    ask_for(file + from, to - from);
}

Mapped::~Mapped() { if (!text_.empty()) ::munmap(const_cast<char*>(text_.data()), text_.size()); }

Output::Output(const std::string& path, bool durable, bool append, bool follow) : path_(path), durable_(durable) {
    if (path == "-" || (follow && is_standard_output(path))) { file_ = stdout; return; }
    if (append) {
        if (const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC | O_NOFOLLOW, 0666); fd >= 0) file_ = ::fdopen(fd, "ab");
    } else if (follow && (is_link(path) || (::access(path.c_str(), F_OK) == 0 && !is_file(path)))) {
        file_ = std::fopen(path.c_str(), "wb");
    } else if (const int fd = ::mkstemp((draft_ = path + ".part.XXXXXX").data()); fd >= 0) {
        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        ::fchmod(fd, 0666 & ~MASK);
        file_ = ::fdopen(fd, "wb");
    }
    if (!file_) { draft_.clear(); throw Error(path + " can't be written: " + reason()); }
}

Output::~Output() {
    if (file_ && file_ != stdout) std::fclose(file_);
    if (!draft_.empty()) ::unlink(draft_.c_str());
}

void Output::write(std::string_view text) {
    if (text.empty()) return;
    if (std::fwrite(text.data(), 1, text.size(), file_) != text.size()) {
        if (errno == EPIPE) throw ReaderGone();
        throw Error(path_ + " can't be written: " + reason());
    }
    size_ += text.size();
}

void Output::finish() {
    FILE* f = file_;
    file_ = nullptr;
    const bool flushed = std::fflush(f) == 0 && (draft_.empty() || !durable_ || ::fsync(::fileno(f)) == 0);
    const int why = errno;
    if (const bool closed = f == stdout || std::fclose(f) == 0; !flushed || !closed) {
        if (!flushed && why == EPIPE) throw ReaderGone();
        throw Error(path_ + " can't be written: " + std::strerror(flushed ? errno : why));
    }
    if (!draft_.empty()) rename_file(draft_, path_, false);
    draft_.clear();
}

TempFolder::TempFolder(const std::string& parent) {
    make_folder(parent);
    std::string pattern = absolute(parent) + "/via-align.XXXXXX";
    if (!::mkdtemp(pattern.data())) throw Error("no temporary folder can be made in " + parent + ": " + reason());
    path_ = pattern;
}

TempFolder::~TempFolder() {
    std::error_code ignored;
    if (!path_.empty()) std::filesystem::remove_all(path_, ignored);
}

std::string TempFolder::parent(const std::string& given) {
    if (!given.empty()) return given;
    if (const char* env = std::getenv("TMPDIR"); env && *env) return env;
    constexpr uint64_t ROOM = uint64_t(4) << 30;
    return ::access("/dev/shm", W_OK) == 0 && std::min(free_disk("/dev/shm"), free_memory() / 2) >= ROOM ? "/dev/shm" : "/tmp";
}

bool TempFolder::is_named_like_one(const std::string& path) {
    const std::string name = base_name(path);
    return name.size() == 16 && starts_with(name, "via-align.");
}

void TempFolder::keep_as(const std::string& name, bool durable) {
    open_folder(path_);
    if (durable) for (const std::string& file : list_folder(path_)) sync_file(path_ + "/" + file);
    if (::rename(path_.c_str(), name.c_str()) != 0) throw Error("the folder " + name + " can't be made: " + reason());
    path_.clear();
}

void catch_interrupts() {
    struct sigaction act {};
    act.sa_handler = [](int) {
        static std::atomic<time_t> first{0};
        const time_t now = ::time(nullptr);
        if (interrupted && now > first + 2) ::_exit(2);   // asked again: end at once
        if (!interrupted) first = now;
        interrupted = true;
        for (auto& c : children) if (const pid_t child = c) ::kill(child, SIGTERM);
    };
    act.sa_flags = SA_RESTART;
    for (int s : {SIGINT, SIGTERM, SIGHUP}) {
        struct sigaction old {};
        if (::sigaction(s, nullptr, &old) == 0 && old.sa_handler != SIG_IGN) ::sigaction(s, &act, nullptr);
    }
    ::signal(SIGPIPE, SIG_IGN);
}

void stop_if_interrupted() { if (interrupted) throw Error("interrupted; the work is not complete"); }

Clock Clock::now() {
    double cpu = 0;
    for (int who : {RUSAGE_SELF, RUSAGE_CHILDREN}) {
        rusage r;
        ::getrusage(who, &r);
        cpu += double(r.ru_utime.tv_sec + r.ru_stime.tv_sec) + 1e-6 * double(r.ru_utime.tv_usec + r.ru_stime.tv_usec);
    }
    return {cpu, std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()};
}

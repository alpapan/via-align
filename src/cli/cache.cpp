// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "cache.hpp"
#include "engines.hpp"
#include "mkdssp.hpp"
#include <cerrno>
#include <ctime>
#include <filesystem>
#include <utility>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
constexpr time_t DAY = 24 * 3600;
std::string in_use, made_of;   // the cached database of this call, and its folder of files

// The file DB.lock beside a database. Calls that use the database share the lock; one that makes or removes it holds it alone. The file's time is that of the last use.
class CacheLock {
public:
    explicit CacheLock(const std::string& db) : path_(db + ".lock") {}
    ~CacheLock() { drop(); }
    // False if another call stands in the way. Where the file system has no locks, it is true.
    bool take(int how) {
        for (struct stat s;; drop()) {
            if (fd_ < 0 && (fd_ = ::open(path_.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0666)) < 0) return true;
            if (::flock(fd_, how | LOCK_NB) != 0 && errno == EWOULDBLOCK) return false;
            if (::fstat(fd_, &s) != 0 || s.st_nlink) return true;   // else it was removed meanwhile
        }
    }
    void release() { if (fd_ >= 0) ::flock(fd_, LOCK_UN); }
    void keep() { if (fd_ >= 0) ::futimens(std::exchange(fd_, -1), nullptr); }   // until the program ends
    void remove() { ::unlink(path_.c_str()); }
private:
    void drop() { if (fd_ >= 0) ::close(std::exchange(fd_, -1)); }
    std::string path_;
    int fd_ = -1;
};

// Removes what is not in use and was made of an earlier state of the folder, or by other programs and unused for a day, or unused for 30 days.
void trim_cache(const std::string& root, const std::string& family, const std::string& state, const std::string& own) {
    for (std::string name : list_folder(root)) {
        if (ends_with(name, ".lock") && !is_folder(root + "/" + name.substr(0, name.size() - 5))) name.resize(name.size() - 5);   // left by a call that was stopped
        const std::string path = root + "/" + name;
        const bool draft = TempFolder::is_named_like_one(name);
        if (name == own || (!draft && name.find_first_not_of("0123456789-") != std::string::npos)) continue;
        struct stat used;
        if ((draft || ::stat((path + ".lock").c_str(), &used) != 0) && ::stat(path.c_str(), &used) != 0) continue;
        const time_t idle = ::time(nullptr) - used.st_mtime;
        if (idle < (!starts_with(name, family) ? 30 * DAY : ends_with(name, state) ? DAY : 0)) continue;
        CacheLock lock(path);
        if (!draft && !lock.take(LOCK_EX)) continue;
        remove_all(path);
        lock.remove();
    }
}

std::string size_and_time(const std::string& file) {
    std::error_code ignored;
    return file + " " + std::to_string(std::filesystem::file_size(file, ignored)) + " " + std::to_string(int64_t(std::filesystem::last_write_time(file, ignored).time_since_epoch().count())) + "\n";
}

// Changes when mkdssp or via-align is installed anew. It is the same for all kinds of processor.
std::string programs(const Settings& s) {
    const std::string folder = Engines(s.engines).folder;
    std::string all = size_and_time(find_mkdssp(s));
    for (const std::string& name : list_folder(folder)) if (starts_with(name, "via-align-")) all += size_and_time(folder + "/" + name);
    return std::to_string(hash_text(all, 0));
}

std::shared_ptr<const Database> opened_if_whole(const std::string& db) {
    try {
        const auto found = std::make_shared<const Database>(db);
        for (int p = 0; p < Database::PARTS; ++p) found->stored(found->size() - 1, Database::Part(p));   // throws if a file is cut short
        return found;
    } catch (const Error&) {
        return nullptr;
    }
}
}  // namespace

size_t repeat_errors(const std::string& db) {
    size_t count = 0;
    if (is_file(db + "/unusable")) for_each_line(db + "/unusable", [&](std::string_view line) { say(std::string(line)); ++count; });
    return count;
}

void drop_if_damaged(std::string_view message) {
    if (in_use.empty() || (message.find(in_use) == message.npos && message.find("damaged") == message.npos)) return;
    ::unlink((in_use + "/VERSION").c_str());
    say("note: the copy of " + made_of + " in the cache may be at fault; it has been dropped, so just call again");
}

std::shared_ptr<const Database> cached_database(const std::string& folder, const Settings& s, size_t& failed) {
    std::string root = home_folder("XDG_CACHE_HOME", "/via-align", "/.cache/via-align");
    std::error_code fault;
    if (root.empty() || (std::filesystem::create_directories(root, fault), fault) || ::access(root.c_str(), W_OK) != 0) return nullptr;
    if (!is_own_folder(root) || ::chmod(root.c_str(), 0700) != 0) { say("note: " + root + " isn't yours alone; going on without the cache"); return nullptr; }
    root = absolute(root);
    const std::string family = std::to_string(hash_text(absolute(folder) + " " + std::to_string(int(s.kind)) + " " + std::to_string(s.min_length), 0)) + "-";
    const std::string stamp = input_stamp({absolute(folder)}, s), name = family + programs(s) + "-" + stamp, db = root + "/" + name;
    CacheLock lock(db);
    in_use = db;
    made_of = folder;
    for (bool told = false;; ::usleep(100000), stop_if_interrupted()) {
        if (lock.take(LOCK_SH)) {
            if (auto found = opened_if_whole(db)) { lock.keep(); failed += repeat_errors(db); return found; }
            lock.release();
            if (lock.take(LOCK_EX) && !opened_if_whole(db)) break;
        } else if (!std::exchange(told, true)) {
            say("waiting for another call of via-align, which is reading " + folder);
        }
    }
    remove_all(db);
    trim_cache(root, family, "-" + stamp, name);
    say("reading " + folder + " (kept for later calls in " + root + ")");
    try {
        const size_t unusable = create_db({folder}, db, s, stamp);
        auto made = std::make_shared<const Database>(db);
        lock.take(LOCK_SH);
        lock.keep();
        failed += unusable;
        return made;
    } catch (const Error& e) {
        stop_if_interrupted();
        if (auto found = opened_if_whole(db)) { failed += is_file(db + "/unusable"); return found; }   // another call was quicker, where there are no locks
        lock.remove();
        in_use.clear();
        if (std::string_view(e.what()).find(root) == std::string_view::npos) throw;
        say(std::string("note: ") + e.what() + "; going on without the cache");
        return nullptr;
    }
}

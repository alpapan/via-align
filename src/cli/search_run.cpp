// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "search_run.hpp"
#include "../search/handed.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstring>
#include <memory>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

extern "C" char** environ;

namespace {
using View = std::string_view;

static_assert(sizeof(Residue) == sizeof(Handed::Residue) && offsetof(Residue, letter) == offsetof(Handed::Residue, letter) &&
              offsetof(Residue, present) == offsetof(Handed::Residue, present) && offsetof(Residue, b) == offsetof(Handed::Residue, b) &&
              offsetof(Residue, at) == offsetof(Handed::Residue, at), "the engine reads a Backbone as it lies");

constexpr size_t PIECE = size_t(1) << 17;   // bytes read from a pipe at a time
constexpr int PIPE_ROOM = 1 << 20;          // bytes that the pipe for the lines is asked to hold
constexpr int MOST_FILES = 4096;            // descriptors that a child closes one by one, where the system can't close a range

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Pipe {
    int end[2] = {-1, -1};
    void open() {
#ifdef __linux__
        if (::pipe2(end, O_CLOEXEC) == 0) return;
#else
        if (::pipe(end) == 0) { for (int fd : end) ::fcntl(fd, F_SETFD, FD_CLOEXEC); return; }
#endif
        throw MachineError(std::string("the search stage can't be started: ") + std::strerror(errno));
    }
    ~Pipe() { for (int fd : end) if (fd >= 0) ::close(fd); }
};

void close_files(int from, int to) {
    if (from > to) return;
#ifdef SYS_close_range
    if (::syscall(SYS_close_range, unsigned(from), unsigned(to), 0u) == 0) return;
#endif
    for (int fd = from; fd <= std::min(to, MOST_FILES); ++fd) ::close(fd);
}

int report_to = -1;   // in the child

// The engine's code lets no exception pass, so a fault of the front end's code ends the child at once.
[[noreturn]] void give_up() {
    std::string line = "failed\tmemory\tout of memory\n";
    try { throw; } catch (const std::bad_alloc&) {} catch (const std::exception& e) { line = "damaged\t" + std::string(View(e.what()).substr(0, 1000)) + "\n"; }
    if (::write(report_to, line.data(), line.size()) < 0) {}
    ::_exit(3);
}

Handed::Chain handed_form(const Backbone& chain, bool predicted) { return {reinterpret_cast<const Handed::Residue*>(chain.data()), chain.size(), predicted}; }

std::pair<const Database&, size_t> place_of(const void* self, uint32_t item) {
    const Order& order = *static_cast<const Order*>(self);
    const size_t first = order.sides[0].range.to - order.sides[0].range.from;
    const Order::Side& side = order.sides[item >= first];
    return side.set->at(side.range.from + item - (item >= first ? first : 0));
}

Handed::Chain chain_of(const void* self, uint32_t item) {
    static thread_local Backbone chain;
    try {
        const auto [db, k] = place_of(self, item);
        db.backbone(k, chain);
        return handed_form(chain, db.predicted(k));
    } catch (...) {
        give_up();
    }
}

// Without a record the engine asks for the chain itself.
Handed::Stored record_of(const void* self, uint32_t item) {
    try {
        const auto [db, k] = place_of(self, item);
        const View record = db.stored(k, Database::FRONT);
        return {record.data(), record.size(), db.residues(k), db.predicted(k)};
    } catch (...) {
        return {};
    }
}

[[noreturn]] void child(const Order& order, int lines, int status, const sigset_t& open_signals) {
    report_to = status;
    for (int s : {SIGINT, SIGTERM, SIGHUP}) {
        struct sigaction old {};
        if (::sigaction(s, nullptr, &old) == 0 && old.sa_handler != SIG_IGN) ::signal(s, SIG_DFL);
    }
    ::signal(SIGPIPE, SIG_DFL);
    ::sigprocmask(SIG_SETMASK, &open_signals, nullptr);
    if (const int nowhere = ::open("/dev/null", O_RDWR); nowhere >= 0) for (int fd : {0, 1, 2}) ::dup2(nowhere, fd);
    const int low = lines < 0 ? status : std::min(lines, status), high = std::max(lines, status);
    close_files(3, low - 1);
    close_files(low + 1, high - 1);
    close_files(high + 1, INT32_MAX);
    try {
        std::vector<std::string> ids, env = order.env;
        for (const Order::Side& side : order.sides) for (size_t k = side.range.from; k < side.range.to; ++k) ids.push_back(side.set->id(k));
        const size_t n = ids.size(), first = order.sides[0].range.to - order.sides[0].range.from;
        std::vector<const char*> id(n);
        std::vector<uint32_t> item(n);
        const std::unique_ptr<bool[]> query(new bool[n]);
        for (size_t k = 0; k < n; ++k) { id[k] = ids[k].c_str(); item[k] = uint32_t(k); query[k] = k < first; }
        env.push_back("SS_WORKERS=" + std::to_string(order.threads));
        std::vector<char*> argv = {const_cast<char*>("search")}, vars;
        for (const std::string& a : order.argv) argv.push_back(const_cast<char*>(a.c_str()));
        for (std::string& v : env) vars.push_back(v.data());
        argv.push_back(nullptr);
        vars.push_back(nullptr);
        environ = vars.data();
        Handed handed;
        handed.n = n; handed.n0 = first; handed.two = order.sides.size() > 1 && !order.joined;
        handed.id = id.data(); handed.item = item.data(); handed.query = order.joined ? query.get() : nullptr;
        handed.chain = chain_of; handed.stored = record_of; handed.self = &order;
        handed.lines = lines; handed.status = status; handed.brief = order.brief; handed.timed = order.timed; handed.full = order.full;
        handed.among = order.among.c_str(); handed.links = order.links; handed.listed = order.listed; handed.listed_from = order.listed_from;
        search_handed(handed, int(argv.size() - 1), argv.data());
    } catch (...) {
        give_up();
    }
}

// Has what the engine reads of the chains fetched from the disk.
void fetch(const Order& order) {
    const bool masked = std::find(order.env.begin(), order.env.end(), "SS_MASK=off") == order.env.end();
    for (const Order::Side& side : order.sides) {
        const auto [db, first] = side.set->at(side.range.from);
        db.prefetch(first, first + side.range.to - side.range.from, masked && db.has(Database::FRONT) ? Database::FRONT : Database::BACKBONE);
    }
}
}  // namespace

std::string front_record(const Backbone& chain, bool predicted) {
    const void* record = "";
    const size_t bytes = search_front(handed_form(chain, predicted), &record);
    return {static_cast<const char*>(record), bytes};
}

Status::Status(View report) {
    for (const View line : split_at(report, '\n')) {
        const std::vector<View> cell = split_at(line, '\t');
        if (cell.size() < 2) continue;
        if (cell[0] == "version") version = cell[1];
        else if (cell[0] == "run" && cell.size() > 2) { run = cell[1]; share = cell[2]; }
        else if (cell[0] == "limit" && limits.find(cell[1]) == std::string::npos) limits += (limits.empty() ? "" : ",") + std::string(cell[1]);
        else if (cell[0] == "failed" && failed.empty()) failed = line.substr(7);
        else if (cell[0] == "damaged" && damaged.empty()) damaged = line.substr(8);
        else if (cell[0] == "end") { ended = true; ok = cell[1] == "ok"; }
    }
}

SearchRuns::~SearchRuns() {
    for (const Child& c : running_) {
        ::kill(c.pid, SIGTERM);
        for (int fd : {c.lines, c.status}) if (fd >= 0) ::close(fd);
        leaving_.push_back(c.pid);
    }
    for (int pid : leaving_) try { wait_for_child(pid); } catch (const Error&) {}
}

void SearchRuns::start(size_t tag, Order order) {
    stop_if_interrupted();
    fetch(order);
    Pipe lines, status;
    status.open();
    if (order.take) {
        lines.open();
#ifdef F_SETPIPE_SZ
        ::fcntl(lines.end[0], F_SETPIPE_SZ, PIPE_ROOM);
#endif
    }
    for (size_t k = leaving_.size(); k--;) {
        siginfo_t gone {};
        if (::waitid(P_PID, id_t(leaving_[k]), &gone, WEXITED | WNOWAIT | WNOHANG) == 0 && !gone.si_pid) continue;
        const int pid = leaving_[k];
        leaving_.erase(leaving_.begin() + long(k));
        wait_for_child(pid);
    }
    leaving_.reserve(leaving_.size() + running_.size() + 1);
    Child& c = running_.emplace_back(Child{tag, -1, -1, -1, seconds(), order.take, {}, {}});
    // No signal is taken between the fork and the point where each side is ready for it.
    sigset_t all, open_signals;
    sigfillset(&all);
    ::pthread_sigmask(SIG_BLOCK, &all, &open_signals);
    const pid_t parent = ::getpid();
    if ((c.pid = ::fork()) == 0) {
#ifdef __linux__
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);
#endif
        if (::getppid() != parent) ::_exit(3);
        child(order, lines.end[1], status.end[1], open_signals);
    }
    const int fault = errno;
    if (c.pid > 0) watch_child(c.pid);
    ::pthread_sigmask(SIG_SETMASK, &open_signals, nullptr);
    if (c.pid < 0) {
        running_.pop_back();
        throw MachineError(std::string("the search stage can't be started: ") + std::strerror(fault));
    }
    std::swap(c.lines, lines.end[0]);
    std::swap(c.status, status.end[0]);
}

void SearchRuns::read_lines(Child& c) {
    if (!piece_) piece_.reset(new char[PIECE]);
    const ssize_t got = ::read(c.lines, piece_.get(), PIECE);
    if (got < 0 && errno == EINTR) return;
    if (got <= 0) { ::close(c.lines); c.lines = -1; return; }
    View piece(piece_.get(), size_t(got));
    if (!c.rest.empty()) {   // a line began in the piece before
        const size_t end = std::min(piece.find('\n'), piece.size() - 1) + 1;
        c.rest += piece.substr(0, end);
        piece.remove_prefix(end);
        if (c.rest.back() != '\n') return;
        c.take(c.rest);
    }
    const size_t whole = piece.rfind('\n') + 1;
    c.rest = piece.substr(whole);
    c.take(piece.substr(0, whole));
}

SearchRuns::Ended SearchRuns::next(bool wait) {
    std::vector<pollfd> open;
    for (;;) {
        open.clear();
        for (auto c = running_.begin(); c != running_.end(); ++c) {
            if (c->lines < 0 && c->status < 0) return end(c, wait);
            for (int fd : {c->lines, c->status}) open.push_back({fd, POLLIN, 0});
        }
        if (::poll(open.data(), nfds_t(open.size()), -1) < 0 && errno != EINTR) throw MachineError(std::string("waiting for the search stage failed: ") + std::strerror(errno));
        stop_if_interrupted();
        const pollfd* at = open.data();
        for (Child& c : running_) {
            if (at++->revents) read_lines(c);
            if (!at++->revents) continue;
            char piece[1 << 14];
            const ssize_t got = ::read(c.status, piece, sizeof piece);
            if (got > 0) c.report.append(piece, size_t(got));
            // The line "end" is the last; the child need not be waited for, which still hands back its memory.
            if (got == 0 || (got < 0 && errno != EINTR) || ends_with(c.report, "\nend\tok\n")) { ::close(c.status); c.status = -1; }
        }
    }
}

SearchRuns::Ended SearchRuns::end(std::list<Child>::iterator c, bool wait) {
    Ended ended{c->tag, std::move(c->report), seconds() - c->began, {}};
    const bool whole = c->rest.empty();
    const int pid = c->pid;
    running_.erase(c);
    const Status status(ended.report);
    const bool good = status.ok && status.run != "cut-by-machine";
    if (good && !wait) leaving_.push_back(pid);
    const int code = good && !wait ? 0 : wait_for_child(pid, &ended.used);
    if (good && !code) {
        if (!whole) throw Error("the output of the search stage is incomplete");
        return ended;
    }
    if (!status.damaged.empty()) throw Error(status.damaged);
    std::string why = code == 137 || status.run == "cut-by-machine" ? "memory or disk ran short; use fewer --threads or a smaller --block-size, or give another --tmp" :
                      !status.failed.empty() ? status.failed : "no message";
    std::replace(why.begin(), why.end(), '\t', ' ');
    throw Error("the search stage failed (code " + std::to_string(code) + "): " + why);
}

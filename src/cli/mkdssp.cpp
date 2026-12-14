// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "mkdssp.hpp"
#include "engines.hpp"
#include "structure.hpp"
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

// mkdssp spends most of a call on reading dictionaries, and looks for them in its working folder first.
//   SMALL  an extract of the wwPDB's dictionary and an empty list of compounds: for versions 4.5 and 4.6
//   FULL   mkdssp's own files

namespace {
const char ADVICE[] = "install DSSP 4.3 or later (conda install -c conda-forge dssp), or give its path with --mkdssp";
const char SMALL_DICTIONARY[] = "mmcif_pdbx_small.dic";
constexpr unsigned MOST_SECONDS = 3600;   // of CPU time for a call

// A file for the messages of a call.
struct Log {
    int fd;
    explicit Log(const std::string& path) : fd(out_of_the_way(::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0666))) {
        if (fd < 0) throw Error(path + " can't be written: " + std::strerror(errno));
    }
    ~Log() { ::close(fd); }
};
}  // namespace

std::string find_mkdssp(const Settings& s) {
    const std::string found = find_program(s.mkdssp);
    return !found.empty() || s.mkdssp != "mkdssp" ? found : find_program(Engines(s.engines).folder + "/../../bin/mkdssp");
}

Dssp::Dssp(const Settings& s) : path_(find_mkdssp(s)), tmp_(s.tmp), data_(Engines(s.engines).folder), env_(whole_environment()) {
    if (path_.empty()) throw Error("the program " + s.mkdssp + " was not found; " + ADVICE);
    for (std::string& v : env_) vars_.push_back(v.data());
    vars_.push_back(nullptr);
}

Dssp::~Dssp() = default;

Dssp::Call& Dssp::Call::operator=(Call&& other) noexcept {
    std::swap(input_, other.input_); std::swap(room_, other.room_); std::swap(way_, other.way_);
    child_ = std::move(other.child_);
    return *this;
}

Dssp::Call::~Call() {
    { const Child stopped = std::move(child_); }
    if (!room_.empty()) remove_all(room_);
}

std::string Dssp::new_room() const {
    {
        std::lock_guard<std::mutex> hold(lock_);
        if (!rooms_) rooms_ = std::make_unique<TempFolder>(TempFolder::parent(tmp_));
    }
    const std::string room = rooms_->path() + "/" + std::to_string(made_++);
    make_folder(room);
    return room;
}

// To be called under the lock.
void Dssp::learn(const std::string& version) const {
    version_ = version;
    small_ = (starts_with(version + ".", "4.5.") || starts_with(version + ".", "4.6.")) && is_file(data_ + "/" + SMALL_DICTIONARY);
    known_ = true;
}

void Dssp::confirm() const {
    if (known_) return;
    Call call;
    call.room_ = new_room();
    std::lock_guard<std::mutex> hold(lock_);
    if (known_) return;
    const int code = run_program({path_, "--version"}, call.room_, call.room_ + "/log", &env_);
    const std::string said = read_file(call.room_ + "/log");
    const size_t digit = said.find_first_of("0123456789", std::min(said.find("version"), said.size()));
    int major = 0, minor = 0;
    if (code != 0 || digit == std::string::npos || std::sscanf(said.c_str() + digit, "%d.%d", &major, &minor) != 2)
        throw Error(path_ + " doesn't tell its version; " + ADVICE);
    const std::string version = said.substr(digit, said.find_first_not_of("0123456789.", digit) - digit);
    if (major < 4 || (major == 4 && minor < 3)) throw Error(path_ + " is version " + version + "; " + ADVICE);
    learn(version);
}

Dssp::Call Dssp::start(std::string input) const {
    Call call;
    call.input_ = std::move(input);
    launch(call, SMALL);
    return call;
}

void Dssp::launch(Call& call, Way way) const {
    confirm();
    if (way == SMALL && !small_) way = FULL;
    call.way_ = way;
    const auto go = [&](std::initializer_list<const char*> argv, const std::string& folder, Child::Files files) {
        call.child_ = Child(const_cast<char**>(argv.begin()), vars_.data(), folder.c_str(), files, MOST_SECONDS);
    };
    const char* const program = path_.c_str();
    if (call.room_.empty()) call.room_ = new_room();
    const std::string in = call.room_ + "/in.cif", out = call.room_ + "/out.mmcif", compounds = call.room_ + "/components.cif";
    write_file(in, call.input_);
    std::remove(out.c_str());
    const Log log(call.room_ + "/log");
    if (way == SMALL) {
        write_file(compounds, "");
        return go({program, "--mmcif-dictionary", (data_ + "/" + SMALL_DICTIONARY).c_str(), "--output-format", "mmcif", "in.cif", "out.mmcif", nullptr}, call.room_, {log.fd});
    }
    std::remove(compounds.c_str());
    go({program, "--output-format", "mmcif", "in.cif", "out.mmcif", nullptr}, call.room_, {log.fd});
}

// Waits for the call. False if it gave nothing that can be used.
bool Dssp::settle(Call& call, std::string& head, int& listed, std::string& fault) const {
    listed = 0;
    const int code = call.child_.wait();
    if (code == 128 + SIGXCPU) { ++failed_; throw ChainError("mkdssp was stopped after " + std::to_string(MOST_SECONDS / 60) + " minutes"); }
    const bool crashed = code == 128 + SIGSEGV || code == 128 + SIGFPE || code == 128 + SIGILL || code == 128 + SIGABRT;
    if (code > 128 && !crashed) throw Error("mkdssp was stopped by signal " + std::to_string(code - 128) + ", perhaps for lack of memory");
    if (free_disk(call.room_) < (8u << 20)) throw Error("the disk that holds " + call.room_ + " is full; give another folder with --tmp");
    const std::string output = code != 0 ? "" : is_file(call.room_ + "/out.mmcif") ? read_file(call.room_ + "/out.mmcif") : "";
    if (output.empty()) {
        if (code != 0 && read_file(call.room_ + "/log").find("bad_alloc") != std::string::npos) throw Error("mkdssp ran out of memory");
        fault = "mkdssp " + (code ? "ended with code " + std::to_string(code) : "wrote no output") + " (" + last_line(call.room_ + "/log") + ")";
        return false;
    }
    head = dssp_head(output, listed);
    fault = "mkdssp listed no residues";
    return listed > 0;
}

std::string Dssp::finish(Call& call, int& listed) const {
    std::string head, fault;
    while (!settle(call, head, listed, fault)) {
        if (call.way_ == FULL) { ++failed_; throw ChainError(fault); }
        launch(call, Way(call.way_ + 1));
    }
    ++done_;
    return head;
}

// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

#include "download.hpp"
#include "database.hpp"
#include <algorithm>
#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>

namespace {
using View = std::string_view;

const char DEFAULT_ADDRESS[] = "";   // none yet
const char SUMS[] = "SHA256SUMS";
const char NO_ADDRESS[] = "no databases are offered yet: this version knows no address to fetch them from. If you have one, give it with --address URL or in the variable VIA_ALIGN_ADDRESS";
constexpr size_t MOST_FILES = 100000, MOST_DEPTH = 4, MOST_LINES = 200;

std::string address_of(const Settings& s) {
    const char* env = std::getenv("VIA_ALIGN_ADDRESS");
    std::string address = !s.address.empty() ? s.address : env && *env ? env : DEFAULT_ADDRESS;
    while (ends_with(address, "/")) address.pop_back();
    if (address.empty()) return address;
    for (const char* start : {"https://", "http://", "ftp://", "file://"}) if (starts_with(address, start)) return address;
    throw Error("the address " + address + " must begin with https://, http://, ftp:// or file://");
}

// Letters, digits, '.', '_' and '-', with a letter or digit in front: such a name stays inside its folder and can't be taken for an option.
bool plain_name(View name) {
    return !name.empty() && name.size() <= 100 && std::isalnum((unsigned char)name[0]) &&
           std::all_of(name.begin(), name.end(), [](char c) { return std::isalnum((unsigned char)c) || c == '.' || c == '_' || c == '-'; });
}

// Runs a program from PATH, in the root folder, so that it loads nothing from what was fetched. Its messages go to the terminal if "shown" and there is one, else to room/.log.
int run_tool(std::vector<std::string> argv, const std::string& room, bool shown) {
    argv.insert(argv.begin(), "/usr/bin/env");
    write_file(room + "/.log", "");
    return run_program(argv, "/", shown && ::isatty(2) ? "/dev/stderr" : room + "/.log");
}

// Fetches the URL into room/file, going on from what is there already. Returns the fault in words, or "".
std::string fetch(const std::string& url, const std::string& room, const std::string& file, bool shown) {
    std::vector<std::string> argv;
    if (!find_program("curl").empty())   // an https address may redirect to https only
        argv = {"curl", "--fail", "--location", "--proto-redir", starts_with(url, "https://") ? "=https" : "=https,http,ftp", "--retry", "3", "--connect-timeout", "15", "--continue-at", "-",
                shown && ::isatty(2) ? "--progress-bar" : "--silent", "--show-error", "--output", room + "/" + file, "--url", url};
    else if (!find_program("wget").empty())
        argv = {"wget", "-c", "-O", room + "/" + file, "--", url};
    else
        throw Error("downloading needs the program curl or wget; install one of them");
    const int code = run_tool(argv, room, shown);
    if (code == 0) return "";
    const std::string said = last_line(room + "/.log");
    return url + " could not be fetched (" + (said != "no message" ? said : argv[0] + " ended with code " + std::to_string(code)) + ")";
}

std::string sum_of(const std::string& room, const std::string& file) {
    std::vector<std::string> argv = {"sha256sum", room + "/" + file};
    if (find_program(argv[0]).empty()) argv = {"shasum", "-a", "256", room + "/" + file};
    if (find_program(argv[0]).empty()) throw Error("checking a download needs the program sha256sum or shasum; install one of them");
    if (run_tool(argv, room, false) != 0) throw Error(room + "/" + file + " can't be checked: " + last_line(room + "/.log"));
    const std::string said = read_file(room + "/.log");
    return said.substr(starts_with(said, "\\"), 64);   // the line begins with \ if the path holds one
}

struct Listed { std::string sum, path; };

// Lines as sha256sum writes them. Only plain names are taken, at most MOST_DEPTH folders deep.
std::vector<Listed> read_sums(const std::string& file, const std::string& url) {
    std::vector<Listed> listed;
    for_each_line(file, [&](View line) {
        if (trim(line).empty()) return;
        View path = line.substr(std::min<size_t>(66, line.size()));
        if (starts_with(path, "./")) path.remove_prefix(2);
        const std::vector<View> names = split_at(path, '/');
        if (line.size() < 67 || line.find_first_not_of("0123456789abcdef") != 64 || line[64] != ' ' || names.size() > MOST_DEPTH ||
            !std::all_of(names.begin(), names.end(), plain_name) || listed.size() >= MOST_FILES)
            throw Error(url + " is not a list of checksums and plain file names; check the address");
        if (path != SUMS) listed.push_back({std::string(line.substr(0, 64)), std::string(path)});
    });
    return listed;
}
}  // namespace

std::string data_folder() { return home_folder("VIA_ALIGN_DATA", "", "/.local/share/via-align"); }

std::vector<std::string> local_databases() {
    std::vector<std::string> names;
    if (const std::string folder = data_folder(); is_folder(folder))
        for (std::string& name : list_folder(folder)) if (name[0] != '.' && Database::is_one(folder + "/" + name)) names.push_back(std::move(name));
    return names;
}

void list_databases(const Settings& s) {
    const std::vector<std::string> here = local_databases();
    const std::string folder = data_folder();
    std::printf("Databases in %s, which can be given by name:%s\n", folder.empty() ? "$VIA_ALIGN_DATA" : folder.c_str(), here.empty() ? " none" : "");
    for (const std::string& name : here) std::printf("  %s\n", name.c_str());
    std::fflush(stdout);
    const std::string address = address_of(s);
    if (address.empty()) return say(std::string("note: ") + NO_ADDRESS);
    const TempFolder room(TempFolder::parent(s.tmp));
    if (const std::string fault = fetch(address + "/databases.txt", room.path(), "list", false); !fault.empty()) throw Error(fault);
    std::printf("Offered at %s:\n", address.c_str());
    size_t lines = 0;
    for_each_line(room.path() + "/list", [&](View line) {
        std::string text(line.substr(0, 200));
        for (char& c : text) if ((unsigned char)c < ' ' || c == 127) c = ' ';
        if (++lines <= MOST_LINES) std::printf("  %s\n", text.c_str());
    });
}

void download(const std::string& name, const std::string& folder, const Settings& s) {
    const std::string address = address_of(s);
    if (address.empty()) throw Error(std::string(NO_ADDRESS) + ". \"via-align createdb FOLDER DB\" makes a database of your own files");
    if (!plain_name(name)) throw Error(name + " can't be the name of a database; \"via-align download\" lists the names");
    if (folder.empty()) throw Error("give a folder for the database, or set the variable VIA_ALIGN_DATA");
    const std::string db = folder + "/" + name, from = address + "/" + name;
    if (Database::is_one(db)) return say(db + " is there already; remove it to fetch it anew");
    if (is_file(db) || (is_folder(db) && !list_folder(db).empty())) throw Error(db + " exists and is no database; give another folder");
    make_folder(folder);
    if (const std::string made = folder + "/." + name + ".download"; ::mkdir(made.c_str(), 0700) != 0 && (is_link(made) || !is_own_folder(made, true)))
        throw Error(made + " can't be made, or it is a link or not yours alone; remove it, or give another folder");
    const std::string draft = absolute(folder + "/." + name + ".download");   // it stays after a failure, so that the next call goes on
    ::unlink((draft + "/" + SUMS).c_str());
    if (const std::string fault = fetch(from + "/" + SUMS, draft, SUMS, false); !fault.empty()) {
        ::unlink((draft + "/.log").c_str());
        ::rmdir(draft.c_str());
        throw Error(fault + "; check the name and the address; \"via-align download\" lists the names");
    }
    const std::vector<Listed> files = read_sums(draft + "/" + SUMS, from + "/" + SUMS);
    for (size_t k = 0; k < files.size(); ++k) {
        const Listed& f = files[k];
        if (starts_with(f.path, "prepared/")) continue;   // made on this machine alone, by createindex
        const std::string path = draft + "/" + f.path;
        if (is_file(path) && sum_of(draft, f.path) == f.sum) continue;
        say("fetching " + f.path + " (" + std::to_string(k + 1) + " of " + std::to_string(files.size()) + ")");
        make_folder(path.substr(0, path.rfind('/')));
        for (bool anew = !is_file(path);; anew = true) {   // a file that was begun may belong to an older release, so it gets a second try from its start
            const std::string fault = fetch(from + "/" + f.path, draft, f.path, true);
            if (fault.empty() && sum_of(draft, f.path) == f.sum) break;
            if (anew && !fault.empty()) throw Error(fault + "; call again to go on");
            ::unlink(path.c_str());
            if (anew) throw Error(from + "/" + f.path + " arrived damaged (its checksum is wrong); call again");
        }
    }
    ::unlink((draft + "/.log").c_str());
    if (!Database::is_one(draft)) throw Error(from + " holds no database; remove " + draft);
    const size_t chains = Database(draft).size();
    ::rmdir(db.c_str());
    open_folder(draft);
    rename_file(draft, db);
    say(db + " is ready, with " + count_of(chains, "chain") + (folder == data_folder() ? "; search it with: via-align query.pdb " + name : ""));
}

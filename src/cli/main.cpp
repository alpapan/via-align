// Copyright 2026 Anthropic PBC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "cache.hpp"
#include "align_stage.hpp"
#include "commands.hpp"
#include "database.hpp"
#include "download.hpp"
#include "mkdssp.hpp"
#include "engines.hpp"
#include "report.hpp"
#include "search_stage.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <utility>
#include <sys/stat.h>

namespace {
std::string default_hits() { return max_hits({}) == SIZE_MAX ? "all" : std::to_string(max_hits({})); }
const char PROGRAM_VERSION[] = "0.3.1";

struct Command { const char* name; char letter; const char *arguments, *summary, *more; };
const Command COMMANDS[] = {
    {"search", 's', "QUERY... TARGET OUT", "find and align the relatives of structures",
     "QUERY and TARGET are structure files, folders of them, or databases. OUT is a file, or \"-\" for the screen.\nFILE:CHAIN takes one chain of a file. \"easy-search\" is another name for this command."},
    {"allvsall", 'v', "INPUT... OUT", "compare every chain with every other",
     "INPUT: structure files, folders of them, or databases."},
    {"align", 'a', "A B [OUT]  |  --pairs LIST INPUT [INPUT2] OUT", "align two structures, or a list of pairs",
     "A and B: FILE, FILE:CHAIN or DB:NAME. If they hold several chains, each of A is aligned with each of B.\n"
     "LIST holds two chain names a line (1abc will do for 1abc_A if it is the only chain); the second is looked up in INPUT2 if that is given.\nThere is no search stage, so the column score holds \"-\"."},
    {"lookup", 'l', "TABLE NAME...", "print the stored hits of chains from a table", "TABLE is a folder written by allvsall --table. --max-hits and --min-score are those of the table, not the defaults below, unless you narrow them.\n--superpose needs the database's file \"atoms\" in TABLE."},
    {"adjust", 'j', "DB TABLE LINES OUT", "let other chains adjust the alignments of a stored table",
     "TABLE: written by allvsall DB TABLE --table --adjust off. LINES: the --candidates file of that run, or the folder \"lists\" in its --work folder.\n"
     "OUT is a new folder. If TABLE was made with --whole, OUT is the table that allvsall writes with --adjust on; otherwise some rows can differ."},
    {"createdb", 'c', "INPUT... DB", "prepare structures once for many searches",
     "INPUT: structure files or folders of them. DB is a new folder."},
    {"createindex", 'i', "DB", "optional: speed up searches of a database with a few queries",
     "A database can be searched without this index. With it, scores shift a little and some weak hits may be missing."},
    {"createsubdb", 'b', "LIST DB... OUTDB", "copy the chains named in LIST into a new database", ""},
    {"extract", 'x', "DB FOLDER", "write the chains of a database as mmCIF files", "Each chain gives NAME.cif and, if mkdssp has been run on it, NAME.dssp.mmcif."},
    {"download", 'd', "[NAME [FOLDER]]", "fetch a prebuilt database (none is offered yet)",
     "No databases are offered yet: this version knows no address to fetch them from.\n"
     "The database NAME is fetched from the address (URL) given with --address or in the variable VIA_ALIGN_ADDRESS.\n"
     "It needs curl or wget. A download that was stopped goes on where it was.\n"
     "The database is put into FOLDER, by default $VIA_ALIGN_DATA, else ~/.local/share/via-align. From there it can be given by its name:\n"
     "    via-align query.pdb NAME\n"
     "Without NAME, the databases on this machine and those offered at the address are listed."},
    {"version", 'n', "", "print the versions of via-align and mkdssp", ""},
};

template <class T>
T whole(const std::string& option, const std::string& text, T least) {
    T v{};
    const auto r = std::from_chars(text.data(), text.data() + text.size(), v);
    if (r.ec != std::errc() || r.ptr != text.data() + text.size() || v < least) throw Error(option + " takes a whole number from " + std::to_string(least) + " up, not \"" + text + "\"");
    return v;
}

double real(const std::string& option, const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (*end || !std::isfinite(v)) throw Error(option + " takes a number, not \"" + text + "\"");
    return v;
}

size_t choice(const std::string& option, const std::string& text, const std::vector<std::string>& words) {
    std::string all;
    for (size_t k = 0; k < words.size(); ++k) { if (text == words[k]) return k; all += (k ? ", " : "") + words[k]; }
    throw Error(option + " takes one of " + all + ", not \"" + text + "\"");
}

using Text = const std::string&;
Kind kind_of(Text o, Text v) { return Kind(choice(o, v, {"auto", "predicted", "solved"})); }

// commands: the letters of those that take the option; a line without them is a heading of the help. value: its name in the help, empty for a switch.
struct Option { const char *name, *commands, *value; std::string help; std::function<void(Settings&, Text, Text)> set; };
const std::vector<Option> OPTIONS = {
    {"Input", "", "", "", {}},
    {"--pairs", "a", "LIST", "align the pairs named in this file", [](Settings& s, Text, Text v) { s.pairs = v; }},
    {"--input-kind", "cvsa", "KIND", "auto, predicted (the B column holds pLDDT) or solved [auto]", [](Settings& s, Text o, Text v) { s.kind = s.target_kind = kind_of(o, v); }},
    {"--query-kind", "sa", "KIND", "the same for the queries alone [auto]", [](Settings& s, Text o, Text v) { s.kind = kind_of(o, v); }},
    {"--target-kind", "sa", "KIND", "the same for the targets alone [auto]", [](Settings& s, Text o, Text v) { s.target_kind = kind_of(o, v); }},
    {"--plddt-filter", "svai", "on|off", "leave out long low-confidence stretches of predicted models [on]", [](Settings& s, Text o, Text v) { s.plddt_filter = !choice(o, v, {"on", "off"}); }},
    {"--min-length", "csva", "N", "leave out chains with fewer residues that have N, CA, C and O [10]", [](Settings& s, Text o, Text v) { s.min_length = whole<int>(o, v, 2); }},
    {"--chain-list", "cxl", "FILE", "take only the chains named in FILE, one a line", [](Settings& s, Text, Text v) { s.chain_list = v; }},
    {"--file-list", "c", "FILE", "read further inputs from FILE, one path a line", [](Settings& s, Text, Text v) { s.file_list = v; }},
    {"--strict", "c", "", "stop at the first file that can't be used", [](Settings& s, Text, Text) { s.strict = true; }},
    {"--no-cache", "o", "", "don't keep the database made of a target folder", [](Settings& s, Text, Text) { s.cache = false; }},
    {"Hits", "", "", "", {}},
    {"--max-hits", "svl", "N", "hits kept per query, the best by score, not score+z; 0: all [" + default_hits() + "]", [](Settings& s, Text o, Text v) { s.max_hits = whole<size_t>(o, v, 0); s.max_hits_given = true; }},
    {"--exhaustive", "s", "", "no search stage: align each query with every target and rank by Z (also for --max-hits); slow on large databases", [](Settings& s, Text, Text) { s.exhaustive = true; }},
    {"--min-score", "svl", "X", "lowest score of a hit [" + std::to_string(least_score({}) / 100000) + "]", [](Settings& s, Text o, Text v) { s.min_score = real(o, v); }},
    {"--keep-from", "svl", "X", "keep all hits from this score on, also beyond --max-hits", [](Settings& s, Text o, Text v) { s.keep_from = real(o, v); }},
    {"--min-z", "svl", "Z|off", "list just the hits from this Z on [off; " + std::to_string(int(EXHAUSTIVE_MIN_Z)) + " with --exhaustive]",
     [](Settings& s, Text o, Text v) { s.min_z_given = true; if (v != "off") s.min_z = real(o, v); }},
    {"--adjust", "sv", "on|off", "let the search's alignments, also through other chains, adjust a hit's alignment; off: align each pair alone [on, unless $VIA_ALIGN_ADJUST is off]",
     [](Settings& s, Text o, Text v) { s.adjust = !choice(o, v, {"on", "off"}); }},
    {"Output", "", "", "", {}},
    {"-o", "svalo", "FILE", "write the table to FILE", [](Settings& s, Text, Text v) { s.out = v; }},
    {"--alignment", "sval", "", "add the aligned sequences", [](Settings& s, Text, Text) { s.alignment = true; }},
    {"--residues", "sval", "", "add the aligned residue pairs in the authors' numbers, query:target", [](Settings& s, Text, Text) { s.residues = true; }},
    {"--matrix", "sval", "", "add the fit of --superpose: pairs, RMSD, rotation R (by rows), shift t; R x + t moves the target onto the query; slower on many hits", [](Settings& s, Text, Text) { s.matrix = true; }},
    {"--superpose", "sval", "FOLDER", "write a PDB file of each pair (chains A and B, no ligands), superposed on the part that fits within 4 Angstrom", [](Settings& s, Text, Text v) { s.superpose = v; }},
    {"--whole", "sval", "", "add the alignment as found, over all domains", [](Settings& s, Text, Text) { s.whole = true; }},
    {"--sort", "svl", "score|z|both", "order of a query's hits; both: by score + Z [" + std::string(SORT_NAMES[int(DEFAULT_SORT)]) + "]",
     [](Settings& s, Text o, Text v) { s.sort = Sort(choice(o, v, {std::begin(SORT_NAMES), std::end(SORT_NAMES)})); }},
    {"--pairs-once", "v", "", "one row for each pair that either chain keeps, under the first name", [](Settings& s, Text, Text) { s.pairs_once = true; }},
    {"--table", "v", "", "write OUT as a packed table for the command lookup", [](Settings& s, Text, Text) { s.table = true; }},
    {"--verify", "l", "", "read the whole table and check it; names may then be left out", [](Settings& s, Text, Text) { s.verify = true; }},
    {"--by-key", "x", "", "name the files by the first column of chains.tsv", [](Settings& s, Text, Text) { s.by_key = true; }},
    {"Database", "", "", "", {}},
    {"--skip-dssp", "c", "", "don't run mkdssp now; it then runs in each search, on the hits", [](Settings& s, Text, Text) { s.skip_dssp = true; }},
    {"--keep-order", "c", "", "keep the chains in the order of the input; it should be random", [](Settings& s, Text, Text) { s.keep_order = true; }},
    {"--seed", "c", "N", "seed of the order in which the chains are stored [1]", [](Settings& s, Text o, Text v) { s.seed = whole<uint64_t>(o, v, 0); }},
    {"--first-key", "c", "N", "number of the first chain; databases used together need different numbers [1]", [](Settings& s, Text o, Text v) { s.first_key = whole<uint32_t>(o, v, 1); }},
    {"--neighbours", "i", "FILE", "the --candidates file of allvsall on DB; improves the ranking", [](Settings& s, Text, Text v) { s.neighbours = v; }},
    {"Large runs", "", "", "", {}},
    {"--work", "svj", "FOLDER", "keep finished steps here, so that a stopped run can go on", [](Settings& s, Text, Text v) { s.work = v; }},
    {"--part", "svij", "I/N", "do the I-th of N shares of the work; repeat until all is done", [](Settings& s, Text o, Text v) {
         const size_t slash = std::min(v.find('/'), v.size() - 1);
         s.part = whole<size_t>(o, v.substr(0, slash), 1); s.parts = whole<size_t>(o, v.substr(slash + 1), s.part); }},
    {"--block-size", "svij", "N", "chains in a block of the search stage [chosen by size]", [](Settings& s, Text o, Text v) { s.block_size = whole<size_t>(o, v, 1); }},
    {"--runs", "sv", "FILE", "make only the search runs named in FILE (KEY-KEY, as in WORK/lists); no table", [](Settings& s, Text, Text v) { s.runs = v; s.join = false; }},
    {"--slow-disk", "s", "", "read a large index in order, from start to end; for network and spinning disks (Linux)", [](Settings& s, Text, Text) { s.slow_disk = true; }},
    {"--stage", "sv", "both|search", "search: stop before the alignment stage [both]", [](Settings& s, Text o, Text v) { s.search_only = choice(o, v, {"both", "search"}); }},
    {"--candidates", "sv", "FILE", "keep the search stage's own lines: two names, blocks, family score, own score; a lower --min-score gives more", [](Settings& s, Text, Text v) { s.candidates = v; }},
    {"Machine", "", "", "", {}},
    {"--threads", "csvaixlbj", "N", "cores to use; also -t N [all]", [](Settings& s, Text o, Text v) { s.threads = std::min(whole<unsigned>(o, v, 1), 512u); }},
    {"--tmp", "csvaij", "FOLDER", "for temporary files [$TMPDIR, else /dev/shm or /tmp]", [](Settings& s, Text, Text v) { s.tmp = v; }},
    {"--mkdssp", "csvanj", "PATH", "the DSSP program, version 4.3 or later [mkdssp]", [](Settings& s, Text, Text v) { s.mkdssp = v; }},
    {"--engines", "csvainj", "FOLDER", "where the programs for each processor are [../libexec/via-align]", [](Settings& s, Text, Text v) { s.engines = v; }},
    {"--address", "d", "URL", "where prebuilt databases are fetched from [$VIA_ALIGN_ADDRESS]", [](Settings& s, Text, Text v) { s.address = v; }},
    {"--verbose", "csvaixlbj", "", "report steps and times, and name each file that a note only counts", [](Settings& s, Text, Text) { s.verbose = true; }},
};

bool takes(const Option& o, const Command& c) { return std::string_view(o.commands).find(c.letter) != std::string_view::npos; }

void print_usage(FILE* to) {
    std::fprintf(to, "via-align: find and align similar protein structures\n\n"
               "Usage:\n"
               "  via-align a.pdb b.cif            align two structures\n"
               "  via-align query.pdb folder/      search a folder of structures, or a database\n"
               "  via-align folder/                compare all structures with each other\n\n"
               "Files are PDB or mmCIF, plain or .gz; FILE:B takes chain B alone.\n"
               "The table of hits goes to the screen, or tab-separated to a pipe or file. Its main columns:\n"
               "  score     how likely the chains are related; larger is better, no unit; \"-\" without a search\n"
               "  z         how good the alignment is; larger is better, and unrelated chains mostly stay under 2\n"
               "  aligned   aligned residue pairs; rmsd: their C-alpha RMSD in Angstrom; identity: per cent\n"
               "  score+z   the sum, which orders the hits (score_plus_z in files)\n"
               "  cover     aligned share of the longer chain, per cent; gaps inside the ranges don't count\n"
               "The screen adds the title, if the target's file has one.\n"
               "All hits of a search are listed, best first (50 a query on the screen). About 19 of 20 with score+z of 20 or more\n"
               "are of the same family or fold; the low end holds many chance hits. For a shorter list: --min-score, --min-z, --max-hits.\n\n"
               "Common options:\n"
               "  -o FILE              write the table to FILE\n"
               "  --alignment          add the aligned sequences\n"
               "  --residues           add the aligned residue pairs, in the authors' numbers\n"
               "  --superpose FOLDER   write a PDB file of each pair, superposed (--matrix: the rotation and shift)\n"
               "  --exhaustive         align the query with every target; slower, ranks by z and gives no score\n"
               "  --max-hits N         hits kept per query in a search, the best by score, not score+z [%s]\n"
               "  --sort score|z|both  order of a query's hits; both: by score + z [%s]\n"
               "  --min-z Z|off        list just the hits from this Z on [off; %d with --exhaustive]\n"
               "  --adjust on|off      let other chains adjust the alignment of a hit; off: align each pair alone [on]\n"
               "  --input-kind KIND    \"predicted\" if the B column of the files holds pLDDT [auto]\n"
               "  --threads N          cores to use [all]\n"
               "  --no-cache           don't keep the database made of a folder\n\n"
               "Commands for larger work (\"via-align COMMAND --help\" lists all options):\n", default_hits().c_str(), SORT_NAMES[int(DEFAULT_SORT)], int(EXHAUSTIVE_MIN_Z));
    for (const Command& c : COMMANDS) std::fprintf(to, "  %-12s %s\n", c.name, c.summary);
    std::fputs("\nvia-align needs the program mkdssp, version 4.3 or later (conda install -c conda-forge dssp).\n"
               "Exit code: 0 done; 1 done, but some inputs could not be used; 2 failed.\n", to);
}

void print_help(const Command& c) {
    std::printf("via-align %s: %s\n\nUsage: via-align %s %s [options]\n", c.name, c.summary, c.name, c.arguments);
    if (*c.more) std::printf("\n%s\n", c.more);
    const char* heading = nullptr;
    for (const Option& o : OPTIONS) {
        if (!*o.commands) heading = o.name;
        if (!takes(o, c)) continue;
        if (heading) std::printf("\n%s:\n", std::exchange(heading, nullptr));
        std::printf("  %-24s %s\n", (std::string(o.name) + " " + o.value).c_str(), o.help.c_str());
    }
}

void print_version(const Settings& s) {
    const Engines engines(s.engines);
    std::printf("via-align %s\nprogram for this processor: %s\nscore scale: %s\nchecksums of the sources: %s\n",
                PROGRAM_VERSION, base_name(engines.search()).c_str(), search_version().c_str(), engines.sources().c_str());
    try { std::printf("mkdssp: %s (%s)\n", Dssp(s).version().c_str(), find_mkdssp(s).c_str()); } catch (const Error& e) { std::printf("mkdssp: %s\n", e.what()); }
}

// The letters that must be added, dropped, changed or swapped with a neighbour to turn a into b.
size_t edits(std::string_view a, std::string_view b) {
    std::vector<std::vector<size_t>> d(a.size() + 1, std::vector<size_t>(b.size() + 1));
    for (size_t i = 0; i <= a.size(); ++i)
        for (size_t j = 0; j <= b.size(); ++j) {
            if (!i || !j) { d[i][j] = i + j; continue; }
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1])});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
        }
    return d[a.size()][b.size()];
}

// "; did you mean X?" with the word that was probably meant, or "" if none is close. Leading dashes and capitals don't count.
std::string did_you_mean(const std::string& typed, const std::vector<std::string>& words) {
    const auto core = [](const std::string& w) { return lower(w.substr(std::min(w.find_first_not_of('-'), w.size()), 64)); };
    const std::string given = core(typed);
    size_t best = std::min<size_t>((given.size() + 2) / 4, 3) + 1;
    std::string meant;
    for (const std::string& w : words) {
        const size_t d = given.size() >= 3 && starts_with(core(w), given) ? std::min<size_t>(edits(given, core(w)), 1) : edits(given, core(w));
        if (d < best) { best = d; meant = w; }
    }
    return meant.empty() ? "" : "; did you mean " + meant + "?";
}

bool exists(const std::string& p) {
    const std::string file = p.substr(0, p.rfind(':'));   // FILE:CHAIN, DB:NAME
    return is_file(p) || is_folder(p) || is_file(file) || is_folder(file);
}

Error unknown_option(const std::string& word, const std::string& name, const std::string& help) {
    if (exists(word)) return Error("unknown option " + word + "; if it is a file, write ./" + word + " or put -- before the file names");
    std::vector<std::string> names = {"--help", "--version"};
    for (const Option& o : OPTIONS) if (*o.commands) names.push_back(o.name);
    const std::string hint = did_you_mean(name, names);
    return Error("unknown option " + name + (hint.empty() ? "; see " + help : hint));
}

// The short form was given a word that is no path.
Error not_found(const std::string& word, bool first) {
    const size_t slash = word.rfind('/') + 1;   // 0 if there is none
    const std::string folder = word.substr(0, slash);
    std::vector<std::string> near;
    if (is_structure_name(word.substr(0, word.rfind(':'))) || slash) {
        try { near = list_folder(folder.empty() ? "." : folder); } catch (const Error&) {}
        near.resize(std::min<size_t>(near.size(), 10000));
        const std::string hint = did_you_mean(word.substr(slash), near);
        return Error(word + " was not found" + hint);
    }
    near = local_databases();
    if (first) for (const Command& c : COMMANDS) near.push_back(c.name);
    std::string hint = did_you_mean(word, near);
    if (hint.empty() && word.size() == 4 && std::isdigit((unsigned char)word[0]) && std::all_of(word.begin(), word.end(), [](unsigned char c) { return std::isalnum(c); }))
        hint = "; if it is a PDB entry, fetch it first: curl -O https://files.rcsb.org/download/" + lower(word) + ".cif";
    return Error(word + " is neither a command nor a file, folder or database" + (!hint.empty() ? hint : first ? "; see via-align --help" :
                 "; \"via-align download\" lists the databases that can be given by name"));
}

void say_ready(const std::string& db) { say(db + " is ready, with " + count_of(Database(db).size(), "chain") + "; search it with: via-align query.pdb " + db); }

void make_index(const std::string& db, const Settings& s) {
    const size_t missing = [&] { const Progress progress("indexing"); return create_index(db, s, Engines(s.engines)); }();
    if (s.parts == 1) Aligner::store_prepared(db, s);
    say(missing ? count_of(missing, "part") + " of the index still missing; run the other --part numbers, or wait for them" :
        "the index of " + db + " is ready; searches with a few queries" + (s.plddt_filter ? "" : " and --plddt-filter off") + " use it from now on");
}

int run(std::vector<std::string> args) {
    if (args.empty()) { print_usage(stderr); return 2; }
    if (args[0] == "help" && args.size() > 1 && args[1][0] != '-') { args[0] = args[1]; args[1] = "--help"; }
    if (args[0] == "-h" || args[0] == "--help" || args[0] == "help") { print_usage(stdout); return 0; }
    if (args[0] == "easy-search") args[0] = "search";
    if (const auto end = std::find(args.begin(), args.end(), "--"), at = std::find(args.begin(), end, "--version"); at != end && args[0][0] == '-') {
        args.erase(at);
        args.insert(args.begin(), "version");
    }
    const auto named = [](const std::string& name) { return std::find_if(std::begin(COMMANDS), std::end(COMMANDS), [&](const Command& c) { return name == c.name; }); };
    auto command = named(args[0]);
    const bool short_form = command == std::end(COMMANDS);   // no command word: the arguments tell what to do
    std::vector<std::string> plain;
    std::vector<std::pair<const Option*, std::string>> given;
    for (size_t k = !short_form; k < args.size(); ++k) {
        std::string a = args[k], value;
        if (a == "--") { plain.insert(plain.end(), args.begin() + long(k) + 1, args.end()); break; }   // what follows is no option
        if (a == "-h" || a == "--help") { if (short_form) print_usage(stdout); else print_help(*command); return 0; }
        if (a.size() < 2 || a[0] != '-') { plain.push_back(a); continue; }
        if (struct stat s; ::lstat(a.c_str(), &s) == 0) throw Error(a + " is the name of a file here; if the file is meant, write ./" + a + " or put -- before the file names");
        if (a == "-t") a = "--threads";
        const size_t equals = a.find('=');
        const bool has_value = equals != std::string::npos;
        if (has_value) { value = a.substr(equals + 1); a.resize(equals); }
        const auto option = std::find_if(OPTIONS.begin(), OPTIONS.end(), [&](const Option& o) { return a == o.name; });
        if (option == OPTIONS.end()) throw unknown_option(args[k], a, short_form ? "via-align --help" : std::string("via-align ") + command->name + " --help");
        if (!*option->value && has_value) throw Error(a + " takes no value");
        if (*option->value && !has_value && k + 1 < args.size()) value = args[++k];
        if (*option->value && value.empty()) throw Error(a + " needs a value");
        given.emplace_back(&*option, value);
    }
    // A name that is no path may be that of a downloaded database, alone or as NAME:CHAIN.
    for (std::string& p : plain)
        if ((short_form || command->letter != 'd') && p.find('/') == std::string::npos && !exists(p) && Database::is_one(data_folder() + "/" + p.substr(0, p.rfind(':'))))
            p = data_folder() + "/" + p;
    if (short_form) {
        for (const std::string& p : plain) if (!exists(p)) throw not_found(p, p == args[0]);
        if (plain.empty() || (plain.size() == 1 && !is_folder(plain[0]))) throw Error("give two structures, a query and a folder or database, or one folder; see via-align --help");
        command = named(plain.size() == 1 ? "allvsall" : is_folder(plain.back()) ? "search" : "align");
    }
    const std::string see = std::string("; see via-align ") + command->name + " --help";
    Settings s;
    s.threads = cores();
    s.cache = short_form;
    for (const auto& [option, value] : given) {
        if (!takes(*option, *command) && !(short_form && std::strchr(option->commands, 'o')))
            throw Error(short_form ? std::string(option->name) + " can't be used with these arguments" + see : std::string(command->name) + " has no option " + option->name + see);
        option->set(s, option->name, value);
    }
    if (short_form && command->letter == 'a' && plain.size() > 2 && s.pairs.empty())
        say("note: each file is aligned with the last one, " + plain.back() + "; to compare all with all: via-align allvsall FILE... OUT");
    if (!short_form && s.out != "-" && std::strchr("sv", command->letter) && plain.size() > 1 && !is_folder(plain.back()) && !is_structure_name(plain.back().substr(0, plain.back().rfind(':'))))
        throw Error("the output is given twice: as " + plain.back() + " and with -o");
    if (std::strchr("sva", command->letter) && (short_form || s.out != "-")) plain.push_back(s.out);
    if (!s.superpose.empty() && !s.max_hits && !s.keep_from && std::strchr("sv", command->letter)) {
        s.max_hits = SUPERPOSED_HITS;
        say("note: with --superpose the best " + std::to_string(SUPERPOSED_HITS) + " hits of each query are kept; give --max-hits for more");
    }
    if (s.exhaustive && (s.search_only || s.min_score || s.keep_from || !s.candidates.empty() || !s.work.empty() || s.block_size || s.slow_disk || s.sort != DEFAULT_SORT))
        throw Error("--exhaustive has no search stage, so it takes no --stage, --min-score, --keep-from, --candidates, --work, --block-size, --slow-disk or --sort");
    if (const char* adjust = std::getenv("VIA_ALIGN_ADJUST"); adjust && *adjust && choice("VIA_ALIGN_ADJUST", adjust, {"on", "off"})) s.adjust = false;
    s.links = s.adjust && (!s.search_only || !s.work.empty());   // a later call may go on with the work folder
    if (s.search_only || s.exhaustive) s.adjust = false;
    if (s.search_only && (std::isfinite(s.min_z) || s.asks_for_z_order())) throw Error("--min-z and --sort need the alignment stage");
    if ((s.parts > 1 || !s.runs.empty()) && s.work.empty() && command->letter != 'i') throw Error("--part and --runs need --work");
    const auto expect = [&](size_t least, size_t most) {
        if (plain.size() < least || plain.size() > most) throw Error(std::string("usage: via-align ") + command->name + " " + command->arguments + see);
    };
    const auto but_last = [&](long n) { return std::vector<std::string>(plain.begin(), plain.end() - n); };
    size_t failed = 0;
    switch (command->letter) {
    case 's': expect(3, SIZE_MAX); failed = search(but_last(2), plain[plain.size() - 2], plain.back(), s); break;
    case 'v': expect(2, SIZE_MAX); failed = all_vs_all(but_last(1), plain.back(), s); break;
    case 'a':
        expect(2, short_form ? SIZE_MAX : 3);
        if (s.pairs.empty() && plain.size() == 2) plain.push_back("-");
        failed = !s.pairs.empty() ? align_list(but_last(1), plain.back(), s) : align_two(but_last(2), plain[plain.size() - 2], plain.back(), s);
        break;
    case 'l': expect(s.chain_list.empty() && !s.verify ? 2 : 1, SIZE_MAX); failed = lookup(plain[0], {plain.begin() + 1, plain.end()}, s); break;
    case 'j': expect(4, 4); failed = adjust(plain[0], plain[1], plain[2], plain[3], s); break;
    case 'c':
        expect(s.file_list.empty() ? 2 : 1, SIZE_MAX);
        failed = create_db(but_last(1), plain.back(), s);
        Aligner::store_prepared(plain.back(), s);
        say_ready(plain.back());
        say("optional: \"via-align createindex " + plain.back() + "\" speeds up searches with a few queries");
        break;
    case 'i':
        expect(1, 1);
        make_index(plain[0], s);
        break;
    case 'b': expect(3, SIZE_MAX); failed = create_sub_db(plain[0], {plain.begin() + 1, plain.end() - 1}, plain.back()); Aligner::store_prepared(plain.back(), s); say_ready(plain.back()); break;
    case 'x': expect(2, 2); failed = extract(Database(plain[0]), plain[1], s); break;
    case 'd': expect(0, 2); if (plain.empty()) list_databases(s); else download(plain[0], plain.size() > 1 ? plain[1] : data_folder(), s); break;
    default: expect(0, 0); print_version(s);
    }
    tell_superposed(s);
    if (failed) say("ERROR: " + std::to_string(failed) + " of the files, chains or pairs could not be used (see above); the output covers the rest");
    return failed ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
    catch_interrupts();
    try {
        return run({argv + 1, argv + argc});
    } catch (const ReaderGone&) {
        return 0;
    } catch (const std::bad_alloc&) {
        say("ERROR: out of memory");
        return 2;
    } catch (const std::exception& e) {
        const bool ours = dynamic_cast<const Error*>(&e) || dynamic_cast<const MachineError*>(&e);
        say("ERROR: " + (ours ? e.what() : plain_words(e.what())));
        drop_if_damaged(e.what());
        return 2;
    }
}

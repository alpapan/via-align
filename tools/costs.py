#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""costs.py FOLDER [KIND [TURNS]]: measures time, peak memory and disk of each command form on a folder of structure files (Linux).

via-align and mkdssp must be on PATH. KIND is the --input-kind of the files (auto). Prints the Markdown table of README.md: medians of TURNS runs (1).
Memory is the sum over all processes of the command (proportional set size), disk what its temporary files and results take at most.
The forms with a search are also run with VIA_ALIGN_ADJUST=off, turn by turn.
"""
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


def family(pid):
    """The process and its descendants."""
    found, k = [pid], 0
    while k < len(found):
        try:
            for task in os.listdir("/proc/%d/task" % found[k]):
                found += map(int, open("/proc/%d/task/%s/children" % (found[k], task)).read().split())
        except OSError:
            pass
        k += 1
    return found


def memory(pid):
    total = 0
    for p in family(pid):
        try:
            total += next(int(x.split()[1]) for x in open("/proc/%d/smaps_rollup" % p) if x.startswith("Pss:")) * 1024
        except (OSError, StopIteration):
            pass
    return total


def disk(folder):
    total = 0
    for where, _, files in os.walk(folder):
        for f in files:
            try:
                total += os.lstat(os.path.join(where, f)).st_blocks * 512
            except OSError:
                pass
    return total


def measure(words, work, adjust="on"):
    """One run for the clock and one that is watched."""
    env = dict(os.environ, TMPDIR=work + "/tmp", XDG_CACHE_HOME=work + "/tmp/cache", VIA_ALIGN_ADJUST=adjust)
    seconds = cpu = most_memory = most_disk = 0
    for watched in (False, True):
        for name in ("tmp", "out"):
            shutil.rmtree(work + "/" + name, ignore_errors=True)
            os.mkdir(work + "/" + name)
        if words[0] == "createindex":
            shutil.copytree(work + "/db", work + "/out/db")
        before, began = disk(work + "/out"), time.time()
        child = subprocess.Popen(["via-align"] + words, cwd=work, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while watched and child.poll() is None:
            most_memory = max(most_memory, memory(child.pid))
            most_disk = max(most_disk, disk(work + "/tmp") + disk(work + "/out") - before)
            time.sleep(0.002)
        if watched:
            most_disk = max(most_disk, disk(work + "/tmp") + disk(work + "/out") - before)
            code = child.returncode
        else:
            _, status, used = os.wait4(child.pid, 0)
            child.returncode = code = os.waitstatus_to_exitcode(status)
            seconds, cpu, most_memory = time.time() - began, used.ru_utime + used.ru_stime, used.ru_maxrss * 1024
        if code > 1:
            sys.exit("failed: via-align " + " ".join(words))
    return seconds, cpu, most_memory, most_disk


def main():
    folder, kind = os.path.abspath(sys.argv[1]), ["--input-kind", sys.argv[2] if len(sys.argv) > 2 else "auto"]
    turns = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    files = sorted(os.listdir(folder))
    work = tempfile.mkdtemp(prefix="costs.")
    try:
        os.mkdir(work + "/queries")
        os.mkdir(work + "/targets")
        queries = files[len(files) // 20 - 1::len(files) // 20][:20]
        for f in files:
            os.symlink(folder + "/" + f, work + ("/queries/" if f in queries else "/targets/") + f)
        one, other, n = "queries/" + queries[0], "queries/" + queries[2], len(files) - len(queries)
        query_kind = ["--query-kind", kind[1]]

        def keep(name):
            shutil.move(work + "/out/" + name, work + "/" + name)

        def row(form, what, words):
            ways = ("off", "on") if words[0] in ("search", "allvsall") else ("on",)
            got = [[measure(words, work, way) for way in ways] for _ in range(turns)]
            off, on = ([statistics.median(turn[way][k] for turn in got) for k in range(4)] for way in (0, -1))
            other = "%.2f | %d" % (off[1], round(off[2] / 1e6)) if len(ways) > 1 else "|"
            print("| %s | %s | %.2f | %.2f | %d | %d | %s |" % (form, what, on[0], on[1], round(on[2] / 1e6), round(on[3] / 1e6), other), flush=True)

        print("| command | input | wall time (s) | CPU time (s) | peak memory (MB) | disk (MB) | CPU time, adjust off (s) | memory, adjust off (MB) |\n|---|---|---|---|---|---|---|---|")
        row("align", "2 files", ["align", one, other, "out/table"] + kind)
        row("search", "1 file against %d files" % n, ["search", one, "targets", "out/table"] + kind)
        row("createdb", "%d files" % n, ["createdb", "targets", "out/db"] + kind)
        keep("db")
        measure(["createdb", "queries", "out/qdb"] + kind, work)
        keep("qdb")
        row("search", "1 file against a database of %d chains" % n, ["search", one, "db", "out/table"] + query_kind)
        row("search", "20 queries against that database", ["search", "qdb", "db", "out/table"])
        row("allvsall", "the database against itself", ["allvsall", "db", "out/all.tsv"])
        keep("all.tsv")
        with open(work + "/all.tsv") as table, open(work + "/pairs", "w") as pairs:
            listed = ["\t".join(line.split("\t")[:2]) + "\n" for line in list(table)[1::23]]
            pairs.writelines(listed)
        row("allvsall", "the same in 3 blocks", ["allvsall", "db", "out/table", "--block-size", str(n // 3 + 1)])
        row("align --pairs", "%d pairs from the database" % len(listed), ["align", "--pairs", "pairs", "db", "out/table"])
        row("createindex", "the database", ["createindex", "out/db"])
        shutil.move(work + "/out/db", work + "/indexed")
        row("search", "1 file against the database with its index", ["search", one, "indexed", "out/table"] + query_kind)
        row("search", "20 queries against the database with its index", ["search", "qdb", "indexed", "out/table"])
        row("allvsall --table", "the database against itself", ["allvsall", "db", "out/packed", "--table"])
        keep("packed")
        row("lookup", "1 chain", ["lookup", "packed", listed[0].split("\t")[0]])
    finally:
        shutil.rmtree(work, ignore_errors=True)


main()

#!/usr/bin/env bash
# Lint this repository's own source. `pixi run lint` runs it; it takes no arguments.
#
#   shell   shellcheck, at warning level and above, over every *.sh git does not ignore
#   Python  ruff check with ruff's own default rules, over every *.py git does not ignore
#   C++     a build of the program in the forms plain, avx2 and wide, and of test/make_chains,
#           into build-pixi-lint/, with every compiler warning an error. scripts/lint_cxx.sh
#           says what that turns on for the search engine and what it leaves off. The programs
#           under test/portable/ are not compiled.
#
# LINT_CHECK_ONLY=1 makes ruff read-only; without it ruff fixes what it can. No other check writes
# a source file.
#
# The C++ check is the compiler's, so what it reports follows the host's g++. The build is
# incremental. A change of the compiler's version or of scripts/lint_cxx.sh starts a new folder
# under build-pixi-lint/, because make tracks neither.
#
# Exit status: 0 clean; 1 a finding; 64 arguments given; 69 no processor share, compiler or file list.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 69
if [ "$#" -gt 0 ]; then
    echo "lint: takes no arguments; it checks the whole repository" >&2
    exit 64
fi

share=$(scripts/cpu_share.sh) || exit 69
# ruff's thread pool spans every processor unless bounded.
export RAYON_NUM_THREADS="$share"

shell_list=$(git ls-files --cached --others --exclude-standard -- '*.sh') || exit 69
python_list=$(git ls-files --cached --others --exclude-standard -- '*.py') || exit 69
if [ -z "$shell_list" ] || [ -z "$python_list" ]; then
    echo "lint: git listed no shell script or no Python file, so the check would pass on nothing" >&2
    exit 69
fi
mapfile -t shell_files <<<"$shell_list"
mapfile -t python_files <<<"$python_list"

fix=(--fix)
[ "${LINT_CHECK_ONLY:-}" != 1 ] || fix=()

status=0
shellcheck --format=gcc --severity=warning "${shell_files[@]}" || status=1
# --isolated: the same rules inside and outside a parent checkout that carries its own ruff settings.
ruff check --isolated --no-cache "${fix[@]}" "${python_files[@]}" || status=1

version=$(g++ -dumpfullversion) || exit 69
key=$( { cat scripts/lint_cxx.sh && echo "$version"; } | cksum | tr ' ' -) || exit 69
build=build-pixi-lint/$key
make -k -j "$share" BUILD="$build" FORMS='plain avx2 wide' CXX=scripts/lint_cxx.sh \
    all "$build/test/make_chains" || status=1

if [ "$status" -eq 0 ]; then
    echo "lint: passed"
else
    echo "lint: FAILED" >&2
fi
exit "$status"

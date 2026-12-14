#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# run.sh [COMPILER [FLAGS ...]]: tests the portable layer on this machine. Exit code 0: pass.
set -u
here="$(cd "$(dirname "$0")" && pwd)"; dir="$here/../../src/align/portable"; cxx="${1:-c++}"; shift $(($# > 0))
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT; bad=0
flags="-std=c++17 -O2 -fno-fast-math -ffp-contract=off -fsigned-char -Wno-psabi -I$dir"
$cxx $flags "$@" "$here/test_math.cpp" -o "$tmp/math" && "$tmp/math" > "$tmp/math.txt" && grep -qx "checksum $(cat "$here/math.expected")" "$tmp/math.txt" \
  && echo "exp, log, pow: pass" || { echo "exp, log, pow: FAIL"; cat "$tmp/math.txt"; bad=1; }
for form in "" -DSTAND_IN_PLAIN; do
  $cxx $flags "$@" $form -include "$dir/portable.hpp" "$here/test_intrinsics.cpp" -o "$tmp/simd" && "$tmp/simd" > "$tmp/simd.txt" && diff "$tmp/simd.txt" "$here/intrinsics.expected" \
    && echo "intrinsics $form: pass" || { echo "intrinsics $form: FAIL"; bad=1; }
done
if [ "$(uname)" = Linux ]; then
  $cxx $flags "$@" "$here/test_macos.cpp" -o "$tmp/macos" && "$tmp/macos" > "$tmp/macos.txt" && echo "macOS number reader: pass" || { echo "macOS number reader: FAIL"; cat "$tmp/macos.txt"; bad=1; }
fi
exit $bad

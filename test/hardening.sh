#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Added for Curatorium to the fork of via-align 429759f5.

# The protection check: hardening.sh BUILD_FOLDER. Every form program in BUILD_FOLDER/libexec/via-align
# (via-align-FORM and align-FORM) must be position-independent (ELF type DYN) and must import __stack_chk_fail.
# The launcher BUILD_FOLDER/bin/via-align is not checked.
libexec="$1/libexec/via-align"
command -v readelf > /dev/null || { echo "the protection check needs readelf (apt install binutils)"; exit 2; }
found=0
failed=0
for program in "$libexec"/via-align-* "$libexec"/align-*; do
  [ -f "$program" ] || continue
  found=1
  name=$(basename "$program")
  if readelf -h "$program" | grep -q 'Type:[[:space:]]*DYN'; then
    echo "ok      $name is position-independent"
  else
    echo "FAILED  $name is not position-independent"
    failed=1
  fi
  if readelf --dyn-syms -W "$program" | grep -q '__stack_chk_fail'; then
    echo "ok      $name imports __stack_chk_fail"
  else
    echo "FAILED  $name does not import __stack_chk_fail"
    failed=1
  fi
done
[ $found = 1 ] || { echo "FAILED  no form program in $libexec; build first"; exit 1; }
[ $failed = 0 ] || { echo "protection check FAILED"; exit 1; }
echo "protection check passed"

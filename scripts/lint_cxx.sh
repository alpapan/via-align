#!/usr/bin/env bash
# The compiler the lint task builds with (scripts/lint.sh): the host's g++ with every warning an
# error. The Makefile and src/align/align.mk give their files their own warning flags, and those
# stand.
#
# src/search/search.mk gives the search engine -w, which silences every warning. Here -w becomes
# -Wall without the five warning types that code trips:
#
#   parentheses, sign-compare, subobject-linkage   the way the engine is written
#   maybe-uninitialized, stringop-overflow         reported from the optimiser's view of its
#                                                  vector code and of the compiler's own
#                                                  intrinsic headers
#
# search.mk is not edited for this: it is among the files whose checksum ties a search index to
# the program that reads it.
args=()
for arg in "$@"; do
    if [ "$arg" = -w ]; then
        args+=(-Wall -Wno-parentheses -Wno-sign-compare -Wno-subobject-linkage
            -Wno-maybe-uninitialized -Wno-stringop-overflow)
    else
        args+=("$arg")
    fi
done
exec g++ "${args[@]}" -Werror

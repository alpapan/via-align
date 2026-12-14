#!/bin/sh
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# The test on real structures: run_pdb.sh BUILD_FOLDER PDB_FOLDER. The folder holds the files named in test/pdb_files.sha256
# (https://files.rcsb.org/download/NAME). "keep" as third argument writes test/expected/pdb.tsv anew.
here=$(cd "$(dirname "$0")" && pwd); build=$(cd "$1" && pwd) || exit 2
[ -d "$2" ] || { echo "give the folder of PDB files: make test-pdb PDB=folder"; exit 2; }
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
mkdir "$work/in"
while read -r sum name; do
  gzip -dcf "$2/$name" > "$work/in/${name%.gz}" || exit 2
  echo "$sum  $work/in/${name%.gz}" | sha256sum -c --status || echo "note: $name has been revised since the expected table was made; rows may differ"
done < "$here/pdb_files.sha256"
"$build/bin/via-align" allvsall "$work/in" "$work/pdb.tsv" --max-hits 1000 --sort score --min-z off || exit 1
[ "$3" = keep ] && mkdir -p "$here/expected" && cp "$work/pdb.tsv" "$here/expected/"
cmp -s "$work/pdb.tsv" "$here/expected/pdb.tsv" && echo "test on PDB entries passed" || { echo "test on PDB entries FAILED"; diff "$work/pdb.tsv" "$here/expected/pdb.tsv" | head -n 6 | cut -c1-200; exit 1; }

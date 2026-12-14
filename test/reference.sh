#!/bin/bash
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# reference.sh FOLDER KIND OUT [THREADS]
# Runs every form of via-align on a folder of structure files (one chain a file, at least 200 files) and writes the tables
# and their checksums to the new folder OUT. KIND is auto, predicted or solved. via-align and mkdssp must be on PATH.
# Two builds agree if their files OUT/SHA256SUMS are equal.
set -euo pipefail
export LC_ALL=C
[ $# -ge 3 ] || { sed -n 5,8p "$0" >&2; exit 2; }
in=$(realpath "$1"); kind=$2; threads=${4:-$(nproc)}
mkdir "$3"; out=$(realpath "$3"); work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
export XDG_CACHE_HOME=$work/cache
cd "$work"
run() {   # run NAME ARGUMENTS...: exit code 1 (some inputs unusable) is recorded, not fatal
  local name=$1 code=0 t0=$SECONDS; shift
  via-align "$@" --threads "$threads" 2> "$out/log/$name.txt" || code=$?
  echo "$name $code" >> "$out/exit_codes.txt"; echo "$name $((SECONDS - t0)) s" >> "$out/log/seconds.txt"
  [ $code -le 1 ] || { echo "$name failed: $(tail -1 "$out/log/$name.txt")" >&2; exit 1; }
}
mkdir "$out/log" queries targets
# 20 files, evenly spread over the sorted names, are the queries; the rest are the targets.
find "$in" -maxdepth 1 \( -type f -o -type l \) -printf '%f\n' | sort > files
n=$(wc -l < files); step=$((n / 20))
awk -v s=$step 'NR % s == 0 && ++k <= 20' files > query_files
grep -vxFf query_files files > target_files
while read -r f; do ln -s "$in/$f" queries/; done < query_files
while read -r f; do ln -s "$in/$f" targets/; done < target_files
q1=queries/$(sed -n 1p query_files); q2=queries/$(sed -n 2p query_files); q3=queries/$(sed -n 3p query_files)
third=$((n / 3 + 1))

run createdb createdb targets db --input-kind "$kind"
run createdb_queries createdb queries qdb --input-kind "$kind"
cut -f1,2,4- db/chains.tsv > "$out/chains.tsv"

run all allvsall db "$out/all.tsv" --whole --alignment --candidates "$out/all.candidates.tsv"
run all_once allvsall db "$out/all_once.tsv" --pairs-once --sort z --min-z 4 --max-hits 50
run all_unfiltered allvsall db "$out/all_unfiltered.tsv" --plddt-filter off --max-hits 20
run all_keep allvsall db "$out/all_keep.tsv" --max-hits 3 --keep-from 4
run all_blocks allvsall db "$out/all_blocks.tsv" --block-size $third
for round in 1 2 3 4; do for part in 1 2 3; do
  run all_parts allvsall db "$out/all_parts.tsv" --block-size $third --work parts --part $part/3
done; done
cmp "$out/all_blocks.tsv" "$out/all_parts.tsv"
run table allvsall db table --table --whole
awk -F'\t' 'NR > 1 && NR % 37 == 0 { print $2 }' db/chains.tsv | head -50 > names
run lookup lookup table --chain-list names --whole > "$out/lookup.tsv"

run search_one search "$q1" db "$out/search_one.tsv" --query-kind "$kind" --alignment --superpose "$work/superposed"
( cd superposed && find . -type f | sort | xargs -r sha256sum ) > "$out/superposed.sums.txt"
run search_many search qdb db "$out/search_many.tsv" --min-z off --candidates "$out/search_many.candidates.tsv"
run search_best search qdb db "$out/search_best.tsv" --max-hits 1 --min-z off
# Names and scores alone: the alignment of a hit may depend on the other hits that are kept.
cmp <(cut -f1-3 "$out/search_best.tsv") <({ head -n 1 "$out/search_many.tsv"; tail -n +2 "$out/search_many.tsv" | sort -s -t$'\t' -k1,1 -k3,3gr -k2,2 | awk -F'\t' '!seen[$1]++'; } | cut -f1-3)
run search_folder search "$q2" targets "$out/search_folder.tsv" --query-kind "$kind" --target-kind "$kind" --max-hits 30
run search_database search "$q2" db "$out/search_database.tsv" --query-kind "$kind" --max-hits 30
cmp "$out/search_folder.tsv" "$out/search_database.tsv"
run search_blocks search qdb db "$out/search_blocks.tsv" --block-size $third

cp -r db db_index; cp -r db db_parts; cp -r db db_neighbours
run index createindex db_index
run index_parts createindex db_parts --block-size $third
run index_neighbours createindex db_neighbours --block-size $third --neighbours "$out/all.candidates.tsv"
for d in index parts neighbours; do
  run search_$d search qdb db_$d "$out/search_$d.tsv" --candidates "$out/search_$d.candidates.tsv"
  run search_one_$d search "$q1" db_$d "$out/search_one_$d.tsv" --query-kind "$kind"
  # With an index, a query's rows don't depend on the other queries.
  name=$(awk -F'\t' -v f="$q1" '$3 == f { print $2 }' qdb/chains.tsv)
  cmp <(tail -n +2 "$out/search_one_$d.tsv") <(awk -F'\t' -v n="$name" '$1 == n' "$out/search_$d.tsv")
done

run pair align "$q1" "$q2" "$out/pair.tsv" --query-kind "$kind" --target-kind "$kind" --whole --alignment
awk -F'\t' 'NR % 23 == 0 { print $1 "\t" $2 }' "$out/all.candidates.tsv" | head -20000 > pairs
run pairs align --pairs pairs db "$out/pairs.tsv" --whole
run pairs_unfiltered align --pairs pairs db "$out/pairs_unfiltered.tsv" --plddt-filter off

# The short form, without a command word.
run short_pair "$q1" "$q3" --query-kind "$kind" --target-kind "$kind" > "$out/short_pair.tsv"
run short_search "$q3" db --query-kind "$kind" > "$out/short_search.tsv"
run short_folder "$q3" targets --query-kind "$kind" --target-kind "$kind" > "$out/short_folder.tsv"
run short_folder_cached "$q3" targets --query-kind "$kind" --target-kind "$kind" > "$out/short_folder_cached.tsv"
cmp "$out/short_folder.tsv" "$out/short_folder_cached.tsv"
run short_all qdb > "$out/short_all.tsv"

cd "$out"; sha256sum -- *.tsv *.txt > SHA256SUMS
echo "done: $(wc -l < SHA256SUMS) files, sum of sums $(sha256sum < SHA256SUMS | cut -c1-16)"

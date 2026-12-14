#!/bin/sh
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# The self-test: run.sh BUILD_FOLDER. Runs each command on made-up chains and compares the tables with test/expected/.
# "run.sh BUILD_FOLDER keep" writes test/expected/ anew.
here=$(cd "$(dirname "$0")" && pwd); build=$(cd "$1" && pwd) || exit 2; keep=$2
via="$build/bin/via-align"
command -v mkdssp > /dev/null || { echo "the test needs mkdssp 4.3 or later on the PATH (conda install -c conda-forge dssp)"; exit 2; }
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT; cd "$work" || exit 2
export XDG_CACHE_HOME="$work/cache" VIA_ALIGN_DATA="$work/data"; unset VIA_ALIGN_ADDRESS VIA_ALIGN_MEMORY VIA_ALIGN_ADJUST
failed=0
run() { "$via" "$@" 2>> log || { echo "FAILED: via-align $*"; tail -n 3 log; exit 1; }; }
same() { if cmp -s "$2" "$3"; then echo "ok      $1"; else echo "FAILED  $1"; diff "$2" "$3" | head -n 6 | cut -c1-200; failed=1; fi; }
expected() { [ "$keep" = keep ] && mkdir -p "$here/expected" && cp "$1" "$here/expected/"; same "$1 is as expected" "$1" "$here/expected/$1"; }

# says WHAT CODE WORDS ARGUMENTS...: the call ends with this exit code, and its messages hold these words.
says() {
  what=$1; code=$2; words=$3; shift 3
  "$via" "$@" > said.out 2> said.err; got=$?
  if [ $got = "$code" ] && grep -q -e "$words" said.err; then echo "ok      $what"
  else echo "FAILED  $what (exit code $got)"; head -n 3 said.err | cut -c1-200; failed=1; fi
}

run "$here/../example/1mbo.cif" "$here/../example/1ash.cif" --alignment > example.tsv
expected example.tsv
[ $failed = 0 ] || { echo "self-test FAILED"; exit 1; }

mkdir chains query && "$build/test/make_chains" chains && sh "$here/odd_files.sh" chains odd bad && gzip chains/foldB1.pdb && mv chains/foldA2.pdb query/ || exit 2
run createdb chains db
run allvsall db allvsall.tsv --whole --candidates candidates.tsv
expected allvsall.tsv
run search query db search.tsv --alignment
expected search.tsv
run search query db unfiltered.tsv --plddt-filter off
expected unfiltered.tsv
run align chains/foldC1.pdb chains/foldC3.cif align.tsv --superpose superposed
expected align.tsv
cp superposed/foldC1+foldC3.pdb superposed.pdb
expected superposed.pdb
mkdir four; cp chains/foldB2.pdb chains/foldB4.pdb chains/foldE1.pdb chains/foldE2.pdb four/
run search four db best.tsv --max-hits 1 --stage search
run search four db all.tsv --max-hits 0 --stage search
awk -F'\t' '!seen[$1]++' all.tsv > first.tsv
same "--max-hits keeps the best hits" best.tsv first.tsv
run createindex db --neighbours candidates.tsv
cp chains/foldD1.pdb query/second.pdb
run search query db indexed.tsv
expected indexed.tsv

tail -n +2 db/chains.tsv | cut -f2 > all_names; run createsubdb all_names db parted; run createindex parted --block-size 8
for q in query four; do for how in "" "--max-hits 2" --slow-disk "--candidates lines"; do
  rm -f lines; run search $q parted roomy.tsv $how; cat lines >> roomy.tsv 2> /dev/null
  rm -f lines; VIA_ALIGN_MEMORY=0.0001 "$via" search $q parted tight.tsv $how 2>> log; cat lines >> tight.tsv 2> /dev/null
  same "an index larger than the memory gives the same hits ($q $how)" tight.tsv roomy.tsv; rm roomy.tsv tight.tsv
done; done
export VIA_ALIGN_MEMORY=0.0001
says "such an index is read in pieces" 0 "reads the pieces" search query parted - --verbose
says "or once for four queries" 0 "is read once" search four parted - --verbose
export VIA_ALIGN_MEMORY=32G; says "a memory that is no number is refused" 2 "takes a number of gigabytes" search four parted -
unset VIA_ALIGN_MEMORY

run allvsall chains one_thread.tsv --whole --threads 1
same "files or database, one thread or many: the same table" one_thread.tsv allvsall.tsv
run allvsall db blocks.tsv --block-size 8
for round in 1 2 3; do for part in 1 2; do run allvsall db parts.tsv --block-size 8 --work shared --part $part/2; done; done
same "work shared out in parts gives the same table" parts.tsv blocks.tsv
run allvsall db table --table --whole
cut -f1 allvsall.tsv | tail -n +2 | uniq > names
run lookup table --chain-list names --whole > lookup.tsv
same "lookup prints the rows of allvsall" lookup.tsv allvsall.tsv
run allvsall db old_table --table --whole --adjust off; run adjust db old_table candidates.tsv new_table
run lookup new_table --chain-list names --whole > adjusted.tsv
same "adjust gives a stored table the rows of allvsall" adjusted.tsv allvsall.tsv
run allvsall db old_blocks --table --whole --adjust off --block-size 8 --max-hits 3 --work old_work; run allvsall db new_blocks --table --whole --block-size 8 --max-hits 3
for round in 1 2 3 4; do for part in 1 2; do run adjust db old_blocks old_work/lists parted_blocks --work new_work --part $part/2; done; done
same "also in blocks and parts, from the lists of a work folder" parted_blocks/parts.tsv new_blocks/parts.tsv
says "a table isn't adjusted twice" 2 "adjusted already" adjust db new_table candidates.tsv twice
head -n 20 candidates.tsv > few.tsv; says "lines that don't fit the table are refused" 2 "doesn't hold the hits" adjust db old_table few.tsv lacking
run allvsall db unadjusted.tsv --whole --adjust off
expected unadjusted.tsv
for how in on off; do
  run allvsall db all.$how --min-z off --adjust $how; run search four parted found.$how --min-z off --adjust $how
  cut -f1-3 all.$how found.$how | sort > names.$how
done
same "the step changes no name and no score" names.on names.off
run allvsall db all.usual; same "all hits of the search are listed" all.usual all.on
: > none; : > wrong; for f in all found; do cmp -s $f.on $f.off && echo "no row of $f changed" >> wrong; done
same "but it changes alignments" wrong none
awk -F'\t' '{ n = split($14, b, /[-:,]/); turned = $4; for (k = 1; k + 2 <= n; k += 3) turned = turned "," b[k + 1] "-" b[k] ":" b[k + 2]
  if (n > 2) row[$1, $2] = $4 "," $14; if (($2, $1) in row && row[$2, $1] != turned) print }' all.on > wrong
same "a pair has one alignment and one Z" wrong none
run search four/foldE1.pdb parted alone.tsv --min-z off; awk -F'\t' 'NR == 1 || $1 == "foldE1"' found.on > among.tsv
same "with an index, the rows of a query don't depend on the other queries" alone.tsv among.tsv
export VIA_ALIGN_ADJUST=off; run allvsall db off.tsv --whole --adjust on
same "VIA_ALIGN_ADJUST=off does the same, whatever the option says" off.tsv unadjusted.tsv
says "adjust refuses to run with it" 2 "VIA_ALIGN_ADJUST is off" adjust db old_table candidates.tsv not_made
export VIA_ALIGN_ADJUST=no; says "another value of it is refused" 2 "takes one of on, off" allvsall db -
unset VIA_ALIGN_ADJUST
for round in 1 2 3; do run allvsall db parts.tsv --block-size 8 --work shared --adjust off; done; run allvsall db blocks.tsv --block-size 8 --adjust off
same "a work folder serves both settings of --adjust" parts.tsv blocks.tsv
run align --pairs unadjusted.tsv db pairs.tsv --whole
cut -f1,2,4-15,17 unadjusted.tsv > a; cut -f1,2,4-15,17 pairs.tsv > b
same "align --pairs gives the alignments of allvsall --adjust off" b a
run search four db four_off.tsv --adjust off --min-z off; run createdb four four_db; run align --pairs four_off.tsv four_db db four_pairs.tsv
cut -f1,2,4-14,16 four_off.tsv > a; cut -f1,2,4-14,16 four_pairs.tsv > b
same "and of search --adjust off" b a
run createsubdb names db copy
run extract db files1; run extract copy files2 --chain-list names
run search four db every.tsv --exhaustive --min-z off
run align --pairs every.tsv four_db db again.tsv
same "--exhaustive gives the rows of align --pairs" every.tsv again.tsv
run search four db every_cut.tsv --exhaustive; awk -F'\t' 'NR == 1 || $4 >= 2' every.tsv > a
same "--exhaustive lists the pairs from Z 2 on" every_cut.tsv a
same "createsubdb keeps the chains" files1/foldC1.cif files2/foldC1.cif
for engine in "$build"/libexec/via-align/align-*; do :; done   # the last match: align-plain if it was built, else align-avx2
aligner() { "$engine" --options "$build/libexec/via-align/options.txt" align "$1" "$1.out" 1 files1 2> "$1.err"; }
printf 'foldC1\tfoldC3\n' > unix; printf 'foldC1\tfoldC3\r\n' > dos; aligner unix || echo failed >> unix.out; aligner dos
same "the alignment engine reads lines that end in CR LF" dos.out unix.out
printf '#links\t%s/unix' "$work" > unended; aligner unended; echo "pairs: unended: a #links entry lacks its closing zero byte" > due
same "and refuses a list whose #links entry is cut short" unended.err due

run query/foldA2.pdb chains > short.tsv; run query/foldA2.pdb chains > cached.tsv; run search query/foldA2.pdb chains long.tsv
same "the short form gives the rows of search" short.tsv long.tsv
same "the cache changes no row" cached.tsv short.tsv
cp chains/foldC1.pdb chains/added.pdb; run query/foldA2.pdb chains > cached.tsv; rm chains/added.pdb; run query/foldA2.pdb chains > cached.tsv
same "the cache follows a changed folder" cached.tsv short.tsv
ls -d cache/via-align/*/ | wc -l | tr -d ' ' > count; echo 1 > one
same "the cache drops the older copy" count one
for f in cache/via-align/*/atoms; do : > "$f"; done; run query/foldA2.pdb chains > cached.tsv
same "a copy in the cache that is cut short is made anew" cached.tsv short.tsv
for f in cache/via-align/*/atoms; do tr '\000-\377' x < "$f" > spoilt; cp spoilt "$f"; done
says "a spoilt copy is dropped" 2 "call again" query/foldA2.pdb chains
run query/foldA2.pdb chains > cached.tsv
same "and made anew at the next call" cached.tsv short.tsv
cp chains/foldC1.pdb ./-c.pdb; run ./-c.pdb chains/foldC2.pdb > dot.tsv; run -- -c.pdb chains/foldC2.pdb > dashes.tsv
same "names that begin with - are taken after --" dashes.tsv dot.tsv
says "such a name without -- is explained" 2 "[.]/-c.pdb" -c.pdb chains/foldC2.pdb
says "a mistyped option is answered" 2 "did you mean --threads" chains --treads 2
says "a missing file is named" 2 "none.pdb" none.pdb chains
says "a missing mkdssp is explained" 2 "conda install" chains/foldC1.pdb chains/foldC2.pdb --mkdssp ./none
mkdir mixed; cp four/* mixed/; : > mixed/empty.pdb; head -c 500 chains/foldB1.pdb.gz > mixed/cut.pdb.gz; head -c 3000 "$via" > mixed/noise.cif
says "a search without a usable chain is refused" 2 "no usable protein chain" search mixed/empty.pdb db -
run four > good.tsv
says "damaged files are named" 1 "mixed/noise.cif" mixed
same "damaged files change no other row" said.out good.tsv
grep '^ATOM' chains/foldC1.pdb | head -n 300 > cut.pdb; gzip -c chains/foldC1.pdb > tail.pdb.gz; echo more >> tail.pdb.gz
says "a file that ends early is noted" 0 "cut.pdb.*cut short" cut.pdb chains/foldC2.pdb
says "bytes after the end of a gzip file are noted" 0 "tail.pdb.gz.*extra bytes" tail.pdb.gz chains/foldC2.pdb
mkdir noend; for f in four/*; do grep '^ATOM' "$f" > "noend/${f#four/}"; done
says "several such files are counted" 0 "4 files lack the END record" noend
says "a table that is written is told" 0 "the table is in told.tsv: [0-9]* hits for 4 queries" four -o told.tsv
says "a superposition is told" 0 "told/foldC1+foldC2.pdb" chains/foldC1.pdb chains/foldC2.pdb --superpose told
says "so is its fit" 0 "fit is on [0-9]* pairs (RMSD" chains/foldC1.pdb chains/foldC2.pdb --superpose told
says "a chain without side chains is noted" 0 "no side chains" chains/foldC1.pdb "$here/../example/1mbo.cif"
says "a second model is noted" 0 "models.pdb holds several models" odd/models.pdb chains/foldB2.pdb
says "a changed name is noted" 0 "is listed as with_blank" "odd/with blank.pdb" chains/foldF2.pdb
says "a query without hits is noted" 0 "no hits for foldA2" search query/foldA2.pdb db - --min-z 900
{ cat cut.pdb; printf 'ATOM    301  CA '; } > broken.pdb
says "a file cut in a line gets a way on" 2 "drop the broken line" broken.pdb chains/foldC2.pdb
run search query db more.tsv --alignment --residues --matrix; run search query db plain.tsv --alignment
cut -f1-14,20- more.tsv > less.tsv
same "--residues and --matrix change no other column" less.tsv plain.tsv
awk -F'\t' 'NR > 1 && $5 > 0 && (split($15, p, ",") != $5 || $16 > $5 || split($18, r, ",") != 9 || split($19, t, ",") != 3); END { if (NR < 2) print "no rows" }' more.tsv > wrong; : > none
same "they have a pair for each aligned residue, and a whole matrix" wrong none
cp -R db less; rm less/VERSION
says "a database that lacks a file is explained" 2 "VERSION is missing.*createdb" query/foldA2.pdb less
cp -R db spoilt_index; for f in spoilt_index/search-index/*; do head -c 1000 db/search-index/"${f##*/}" > "$f"; done
says "a damaged index is explained" 2 "is damaged.*createindex" query/foldA2.pdb spoilt_index
run search odd chains odd.tsv --max-hits 1 --alignment
expected odd.tsv
# A file of the wwPDB's shape, whose rows are else copied as they are: the sign takes the place of a blank, so the shape stays.
mkdir signed; sed -E '/^ATOM/ s/ ([0-9]+\.[0-9]{3})  / +\1 /g' "$here/../example/1mbo.cif" > signed/1mbo.cif
run signed/1mbo.cif "$here/../example/1ash.cif" --alignment > signed.tsv
same "a plus sign before a number changes no row" signed.tsv example.tsv
says "files made to trip a reader end in messages" 1 "bad/cut.pdb.gz" search bad chains bad.tsv --max-hits 2
expected bad.tsv
# Databases, names and folders from strangers.
echo kept > victim; cp victim kept; mkdir elsewhere; first=$(ls db/search-index)
run createdb four lazy --skip-dssp; : > lazy/source; cp -R lazy lazy2; mkdir lazy/dssp-cache
tail -n +2 lazy/chains.tsv | cut -f1 | while read -r key; do ln -s ../../victim "lazy/dssp-cache/$key"; done; ln -s ../elsewhere lazy2/dssp-cache
run lazy > lazy.tsv; run lazy2 > lazy2.tsv; ls elsewhere >> victim; find lazy/dssp-cache -type l >> victim
same "a search writes through no link in a database" victim kept
same "and gives the usual rows" lazy.tsv good.tsv
cp -R db linked; rm -r linked/search-index*; mkdir linked/search-index.work; ln -s ../../victim "linked/search-index.work/$first"; ln -s ../victim linked/search-index.done
run createindex linked
same "nor does createindex" victim kept
rm -r linked/search-index*; ln -s ../elsewhere linked/search-index.work
says "which refuses a link for its drafts" 2 "is a link" createindex linked
cp -R db nested; mv "nested/search-index/$first" part; mkdir "nested/search-index/$first"; mv part "nested/search-index/$first/"
says "a folder as part of an index is refused" 2 "regular file" query/foldA2.pdb nested
ln -s nowhere ./--engines=e.pdb; says "a file named like --engines is refused" 2 "name of a file" createdb --engines=e.pdb no_db
mkfifo ./--tmp=t.pdb; says "so is one named like another option" 2 "[.]/--tmp=t.pdb" createdb --tmp=t.pdb no_db
cat > twice << 'END'
#!/bin/sh
mkdssp "$@" || exit
[ ! -f out.mmcif ] || { awk '/^_dssp_struct_bridge_pairs[.]/ && !n++ { print "_dssp_struct_summary.label_seq_id\n1\nloop_" } 1' out.mmcif > more && mv more out.mmcif; }
END
chmod +x twice; run createdb four two_tables --mkdssp ./twice
says "a second table of residues in the DSSP text is refused" 1 "more than one table" align two_tables:foldB2 two_tables:foldB4 -
awk -F'\t' -v OFS='\t' '{ $3 = "16777216-1:5"; print }' candidates.tsv > huge.tsv
says "lines with huge residue numbers are refused" 2 "too large" adjust db old_table huge.tsv no_table
ls -ld cache/via-align | cut -c1-10 > mode; echo drwx------ > private
same "the cache is private" mode private
says "download asks for an address" 2 "VIA_ALIGN_ADDRESS" download some
mkdir fake; printf '#!/bin/sh\necho "$@" | grep -o -e "--proto-redir [^ ]*" > "%s/asked"; exit 22\n' "$work" > fake/curl; chmod +x fake/curl
PATH="$work/fake:$PATH" "$via" download some unmade --address https://host.invalid 2>> log; echo "--proto-redir =https" > due
same "curl may redirect from https to https only" asked due
if curl -s "file://$work/one" > /dev/null 2>&1; then
  mkdir offer; cp -R db offer/some
  (cd offer/some && find . -type f | sort | while read -r f; do sha256sum "$f" 2> /dev/null || shasum -a 256 "$f"; done > ../sums && mv ../sums SHA256SUMS)
  run download some --address "file://$work/offer"
  run search query some fetched.tsv
  same "a downloaded database is found by its name" fetched.tsv indexed.tsv
  run some:foldC1 some:foldC3 > named.tsv
  same "and so is one of its chains" named.tsv align.tsv
  mkdir tools; printf '#!/bin/sh\npwd >> "%s/places"\nexec "%s" "$@"\n' "$work" "$(command -v curl)" > tools/curl; chmod +x tools/curl
  PATH="$work/tools:$PATH" "$via" download some again --address "file://$work/offer" 2>> log; sort -u places > place; echo / > root
  same "download starts its tools outside the fetched folder" place root
  mkdir planted; ln -s ../elsewhere planted/.some.download
  says "and refuses a draft folder that is a link" 2 "is a link" download some planted --address "file://$work/offer"
  mkdir -p open/.some.download; chmod 777 open/.some.download
  says "or open to others" 2 "not yours alone" download some open --address "file://$work/offer"
  echo more >> offer/some/backbone
  says "a damaged download is refused" 2 "checksum" download some elsewhere --address "file://$work/offer"
fi

[ $failed = 0 ] && echo "self-test passed" || echo "self-test FAILED"
exit $failed

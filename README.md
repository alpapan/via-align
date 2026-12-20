# via-align

> Research artifact. Not maintained and not accepting contributions.

via-align finds and aligns similar protein structures. A **search** finds and ranks the hits of each query; an **alignment** then aligns every hit and gives it a Z-score.

    via-align a.pdb b.cif            # align two structures; a.pdb:B takes chain B alone
    via-align query.pdb folder/      # search a folder of structures, or a database
    via-align folder/                # compare all structures with each other

Files are PDB or mmCIF, plain or .gz; subfolders are read. All hits of the search are listed, best first (the screen shows 50 a query; `--superpose` keeps the best 100). The low end of a list holds many chance hits (How to read a hit). For a shorter list, at once or afterwards:

    via-align query.pdb folder/ -o hits.tsv --min-z 4      # also --min-score X, --max-hits N
    awk -F'\t' 'NR == 1 || $4 >= 8' hits.tsv > strong.tsv   # column 3 is the score, 4 is Z

## Install

- **To build:** Linux with glibc on x86-64 or ARM64, with g++ 11 or later (not clang), make and zlib's headers. Debian, Ubuntu: `apt install g++ make zlib1g-dev`. Fedora, RHEL: `dnf install gcc-c++ make zlib-devel libstdc++-static`. macOS has not been tried.
- **To run:** the program mkdssp 4.3 or later, on the PATH or beside via-align (tested: 4.5 and 4.6). `conda install -c conda-forge dssp` gives 4.6 (keep that environment active). The dssp of Debian 13, Ubuntu 26.04 and MacPorts is new enough but untried, and tables can differ slightly between versions; Ubuntu 24.04's (4.2) is too old.

Then:

    git clone https://github.com/anthropics/via-align.git && cd via-align
    make -j8 install PREFIX=$HOME/.local      # two to three minutes
    export PATH="$HOME/.local/bin:$PATH"      # put this line in ~/.bashrc too
    via-align version                         # is mkdssp found?

- Without PREFIX it goes to /usr/local, which needs root.
- The build fits the processor at hand. For a mixed cluster add `FORMS=all`; all forms print the same tables.
- `make test` checks the build (mkdssp on the PATH). All forms gave the same output with g++ 11.5, 12.4, 13.3 and 14.2 on x86-64 and with 14.2 on ARM64; run it if yours is another version. With g++ 11 its check of the macOS number reader fails, which is harmless on Linux; then run `sh test/run.sh build`. DEPENDENCIES.md lists all versions. `make uninstall PREFIX=...` uninstalls.
- There is no prebuilt program or published conda package. An untried recipe: `conda build -c conda-forge conda/ && conda install -c conda-forge --use-local via-align`

## A worked example

`example/` holds sperm whale myoglobin (PDB 1MBO) and *Ascaris* haemoglobin (1ASH). Work in the folder of the source, or: `cp -r ~/.local/share/via-align/example .`

**1. Are two proteins alike?**

```
$ via-align example/1mbo.cif example/1ash.cif --alignment --superpose superposed
query   target  score      z  score+z  aligned  cover  rmsd  identity  q_len  t_len  q_range  t_range  title
1mbo_A  1ash_A      -  17.45        -      139    91%  2.00      15.1    153    147  3..144   0..146   HEMOGLOBIN (OXY)

  1mbo_A     3 SEGEWQLVLHVWAKVEA----DVAGHGQDILIRLFKSHPETLEKFDRFKHLkTEAEMKAS 58
                     |                   | |     |   |     |       |
  1ash_A     0 ANKTRELCMKSLEHAKVdtsnEARQDGIDLYKHMFENYPPLRKYFKSREEY-TAEDVQND 58
  ...
the superposition is in superposed/1mbo_A+1ash_A.pdb: the query is chain A, the target chain B; ligands, water and hydrogens are left out
note: the fit is on 132 pairs (RMSD 1.67), while the column rmsd is over all aligned pairs; --matrix prints the fit
```

139 residues, 91% of the longer chain, align with an RMSD of 2.0 Angstrom, though only 15% are identical. Z = 17 is a clear match: of chains with different folds, nine pairs in ten stay under 2 (seven in ten if both are mainly helical). A pair needs no search, so its score is `-`. Capitals mark aligned residues, bars identical ones. `--residues` lists the aligned pairs by residue number, and `--matrix` gives the rotation and shift, to move the whole file with its ligands.

**2. Search a folder.** The query's own copy comes first.

```
$ via-align example/1mbo.cif example/
reading example/ (kept for later calls in /home/you/.cache/via-align)
search: 1 query against 2 targets
alignment of the hits
query   target  score      z  score+z  aligned  cover  rmsd  identity  q_len  t_len  q_range  t_range  title
1mbo_A  1mbo_A  38.58  31.61     70.2      153   100%  0.00     100.0    153    153  1..153   1..153   MYOGLOBIN
1mbo_A  1ash_A  27.27  17.45     44.7      139    91%  2.00      15.1    153    147  3..144   0..146   HEMOGLOBIN (OXY)
```

**3. All against all, into a file:** `via-align example/ -o hits.tsv`. To view it: `column -t -s$'\t' hits.tsv | less -S`

AlphaFold DB files need no option; for other models see below.

## How to read a hit

Larger is better for score and z, smaller for rmsd.

**score** asks: are the two chains related? It adds the pair's own score, a fitted log odds of common descent, to what related chains in the same search say. It is no E-value and levels off among close relatives. From about 4 on, chance hits are rare in small sets; among millions of chains they are commoner, above all for repeats and helices (Known limits). Weak hits often share a small motif rather than the fold. 12 is a stricter cut, about like score + z 20. Hits down to -2 are aligned because some are distant relatives.

**z** asks: how good is the alignment? It is the Z-score of a distance-matrix score, measured against the score expected for domains of that size (METHODS.md). It is no E-value either.

The two can disagree. Hits are shown in the order of score + z (`--sort score` or `z` for others):

| score + z | reading |
|---|---|
| 20 or more | same family or fold; about 1 in 20 hits that can be checked is not |
| 12 to 20 | often related; 1 in 5 to 7 is not, up to half from 150 aligned residues on. See the superposition |
| under 12 | among the first 1,000 hits more often wrong than right; leads to follow up |

Two files and `--exhaustive` give Z alone, so this table doesn't apply to them. Of search hits, 5% had another fold from Z 8 on, 16% at 4 to 8, half under 4. All shares were measured on 960 AlphaFold models against the domain labels of TED (Lau et al., Science 386:eadq4946, 2024), with `--adjust off`, among their first 562 hits by score in 9/16 of a database of 2.27 million (like the first 1,000 in all of it). The order and the bands were chosen on the same models, six of which are among those on which the search was fitted; 480 more gave similar shares among the first 1,000 at full size. The shares have not been measured again with adjusting on (below), which moves Z by +0.1 on average. Many hits share one domain only; cover, the aligned share of the longer chain, shows this.

**The low end of a list.** A search makes no cut on Z, since distant relatives can have a low Z; so unrelated chains are listed too. In whole lists (not only the first 1,000 hits) of 39 models against 2.27 million, with `--adjust off`, a sixth of the rows had Z under 2 and three quarters Z from 2 to 8 (median query). Of the hits with labels, 45% had no fold in common with the query under Z 2, 35% at 2 to 4, 18% at 4 to 8 and 2% from 8 on. Queries differ widely (middle half: 23 to 83% under Z 2, 0 to 20% from 8 on; for 5 of 27, over 80% even there). For the median query, a cut at score 4 left out 98% of the hits with another fold and 75% of those with a fold in common; a cut at Z 4, 77% and 50%.

**Other chains adjust the alignment.** This step is meant to bring distant relatives into register. Each hit is first aligned with its query alone; then alignments that lead through third chains which the search has found (query > third chain > hit) vote on which residues match. The voted alignments and the search's own are refined and mixed. The best replaces the first if it ranks higher by a sum of the alignment's figures and the votes, is better in at least one figure, and loses at most 1 in Z (in each of the two rounds of all against all). So a pair's alignment and Z depend on the other chains of the run, and can differ between a search, all against all and a named pair (Known limits). If the targets hold a copy of the query, the copy's alignments with other hits serve as the query's. `--adjust off`, or the variable `VIA_ALIGN_ADJUST=off`, turns the step off, if a row must not depend on the other chains. Two files, `align --pairs` and `--exhaustive` have no search, so their alignments depend on the two chains alone.

## The table

The screen shows a short form, cut to the window, with the target's title if its file is at hand. `-o FILE` or a pipe gives all rows, tab-separated, with score, z and these columns:

| column | meaning |
|---|---|
| query, target | the file's name, with `_CHAIN` added if the file has several chains or is named by a PDB code. Blanks, brackets and other unusual characters become `_` |
| aligned, rmsd, identity | aligned residue pairs, their C-alpha RMSD in Angstrom, per cent identical. rmsd is over all aligned pairs, while `--superpose` fits on the rigid core of pairs within 4 Angstrom, so a viewer may show another value (`--matrix` gives that of the core) |
| query_length, target_length | residues with a C-alpha atom |
| query_start ... target_end | first and last aligned residue, in the authors' numbering. Long stretches between them may be unaligned: aligned and cover tell how much matches |
| blocks | `a-b:n`: n residues from position a of the query are aligned with n from position b of the target, counting residues with a C-alpha atom from 1 |
| score_plus_z, cover | the last two columns: the sum, and the aligned share of the longer chain in per cent |

All hits from score -2 on (`--min-score`) are aligned and listed; `--min-z Z` lists just those from Z on and changes no row that stays. `--max-hits N` aligns only the best N by score, not by score + z (by Z with `--exhaustive`), which is quicker on large databases: `--max-hits 1` need not give the first row of the full table. `--min-score` and `--max-hits` also change which chains adjust an alignment, so a row can differ from that of the full table. The screen shows 50 hits a query, or with `-o` the first 20 rows. `--alignment` adds two columns with the aligned sequences, `--whole` the alignment as found, over all domains. Empty cells hold `-`. A query without hits has no row; a note says so.

`--residues` adds the column residues, with every aligned pair as query:target in the authors' numbers (`3:0,4:1,...`). `--matrix` adds fit_pairs, fit_rmsd, rotation and shift of the fit that `--superpose` writes: with the rotation R given row by row and the shift t, a point x of the target moves to R x + t. It costs time on tables of many hits.

## Larger work

`~/.cache/via-align` is safe to delete (`--no-cache` writes nothing there). For larger sets make a database:

    via-align createdb folder/ db          # 0.1 s of CPU time a chain with mkdssp 4.5 or 4.6
    via-align search queries/ db hits.tsv
    via-align allvsall db all.tsv
    via-align align --pairs list.tsv db pairs.tsv
    via-align allvsall db table --table    # a packed table,
    via-align lookup table NAME --min-z 4  # and the hits of one chain in it, cut as you like
    via-align adjust db old lines.tsv new  # for a table made with --adjust off --candidates lines.tsv

db/chains.tsv lists the chains as text (key, name, file, chain, residues, kind); db/index and the large files are binary, and `via-align extract db folder/` writes the chains out again. A database in `~/.local/share/via-align` can be given by its name. `via-align COMMAND --help` lists the options. METHODS.md covers the files of a database, stopped runs and clusters.

**Every chain aligned.** The search passes over many weak or partial matches: among AlphaFold models drawn at random, all against all found 14% of the pairs with Z from 4 on, 43% from 6 and 88% from 8; for the median chain 26, 88 and 100%, for helical chains 5, 24 and 68%. Those missed need not be relatives. `via-align search query.pdb db hits.tsv --exhaustive` aligns the query with every chain of db and lists those with Z from 2 on (`--min-z off`: all), best first, without a score (about 2 ms of CPU time a chain, at times on twice the `--threads`; make db with createdb first).

**createindex is optional.** `via-align createindex db` is worth it from some thousands of chains on, for searches with few queries (it is used for up to 200). It saves time and moves scores, alignments and Z a little. The file db/index, which every database has, is not this index. An index takes 35 to 42 kB a chain. If it is larger than half of the free memory, keep it on a solid-state disk and give four or more queries in one call, which then share one pass over it (not with `--work`). On a spinning or slow network disk try `--slow-disk` (Linux), which reads the whole index in order.

**Sizes.** Against 2.27 million AlphaFold DB models (METHODS.md names the data), search and alignment took about 10 s each on 16 threads with their files in memory (95 and 51 GB), and `--exhaustive` 5 to 6 minutes. That takes about 200 GB of memory. With 62 GiB of memory and a network disk, the search alone took 0.5 to 2 minutes a query, and the alignment takes longer too; with 8 processors, 64 GiB and the local disk of a cluster node a whole query took 1 to 2 minutes, and 20 queries in one call 4 minutes. These are times of versions 0.2 and 0.2.1, which were not released; with adjusting, a query took about a tenth more CPU time than in 0.2.1. A query has about 10,000 hits at the median, and some have over 100,000 (about 2 ms of CPU time and 200 bytes of table each); all against all needs `--max-hits` from about 100,000 chains on, or its use of memory is unlimited. A database takes about 60 kB a chain. A large search runs steps of 3 to 4 GB, as many at once as fit; createindex needs up to 7 GB.

No database is offered for `via-align download`; it fetches from an address that you give (METHODS.md, Offering a database).

## What it costs

Measured with `python3 tools/costs.py FOLDER predicted 3` on 1,500 AlphaFold models of 269 residues on average, on 8 threads of an Intel Xeon (2.6 GHz, AVX-512), with mkdssp 4.5. Memory: all processes together; disk: temporary files and results at their peak.

| command | input | wall time (s) | CPU time (s) | peak memory (MB) | disk (MB) | CPU time, adjust off (s) | memory, adjust off (MB) |
|---|---|---|---|---|---|---|---|
| align | 2 files | 0.26 | 0.27 | 15 | 1 | | |
| search | 1 file against 1480 files | 1.85 | 3.64 | 144 | 3 | 3.93 | 146 |
| createdb | 1480 files | 21.81 | 138.60 | 273 | 478 | | |
| search | 1 file against a database of 1480 chains | 0.42 | 1.53 | 116 | 1 | 1.52 | 115 |
| search | 20 queries against that database | 0.50 | 2.17 | 120 | 6 | 2.01 | 115 |
| allvsall | the database against itself | 2.27 | 15.36 | 114 | 3 | 10.51 | 112 |
| allvsall | the same in 3 blocks | 2.17 | 14.50 | 129 | 3 | 11.29 | 127 |
| align --pairs | 781 pairs from the database | 0.19 | 1.14 | 66 | 0 | | |
| createindex | the database | 1.46 | 8.76 | 135 | 43 | | |
| search | 1 file against the database with its index | 0.16 | 0.26 | 62 | 1 | 0.25 | 60 |
| search | 20 queries against the database with its index | 0.40 | 2.16 | 164 | 7 | 1.90 | 157 |
| allvsall --table | the database against itself | 2.38 | 15.67 | 113 | 12 | 11.42 | 112 |
| lookup | 1 chain | 0.01 | 0.01 | 18 | 0 | | |

## Predicted models

Long stretches of low pLDDT are neither searched nor aligned (`--plddt-filter off` keeps them). Files that declare pLDDT or have AlphaFold or ESMFold in a PDB TITLE count as models. Other models are read in full, with their unsure parts, which costs time and brings chance hits. If their B column holds pLDDT, give `--input-kind predicted`, or `--query-kind` or `--target-kind` for all files of one side. A database keeps the kind given to createdb. Keep the decimals of pLDDT: with truncated values the search leaves out a little more and scores a little differently.

## If something goes wrong

Exit code 0: done; 1: some inputs could not be used, the output covers the rest; 2: failed.

| message | what to do |
|---|---|
| mkdssp was not found, or is version 4.2 | see Install, or give its path with `--mkdssp` |
| a limited amount of work | nothing; weak hits may be missing. An index kept 99.5% of the hits from score 4 on, 94% from -1 on |
| may be cut short | check that no residues are missing. If the file is refused, drop the broken line; for the last line: `gzip -dcf cut.pdb \| sed '$d' > mended.pdb` |
| no usable protein chain | the file holds nucleic acids, C-alpha atoms alone, or chains under 10 residues |
| memory or disk ran short | fewer `--threads`, or another `--tmp` folder |
| damaged | make it again |

## Known limits

- Scores depend on the other chains searched together, and weak hits can appear or vanish. 1MBO against 1ASH scored 27.3 among 42 targets, 24.5 among 2,904, and 24.0 with an index. All against all ranks relatives a little better than a search does.
- So do alignments and Z, unless `--adjust off` is given. Among 1,500 models, of the rows that both a search and all against all listed, 63 to 76% had other blocks, 8 to 14% kept under half of their residue pairs, and 1 to 2% moved by more than 1 in Z. In a search, the rows of A with B and of B with A can differ (23% did with an index in one part, over half with four parts or without an index). `lookup` prints a table as it was made.
- Against the pair alone, adjusting changed 76 to 82% of the rows, and 24 to 29% kept under half of their pairs. The choice isn't by Z alone, so a third print a lower Z (about 7% by more than 0.5). Rows from Z 6 on grew by 5 to 9%, from Z 8 on by 7 to 12%; about two in three of those lifted over Z 6 have a score under 4, so check them. All against all of 2.27 million chains moved Z up by 1 or more in 7% of the rows and down by more than 1 in 0.5%.
- Adjusting added 30 to 50% to the CPU time of all against all and up to a quarter to a search (What it costs). It costs most where all chains are related.
- In a search, third chains come from the hit's own part of an index, or block of targets, so adjusting gains less on large databases. All against all takes them from all chains.
- The figures from here on were measured with `--adjust off`, and count rows with Z from 2 on or score from 4 on, unless said otherwise. Weak hits also depend on which chains share a part of the index: dividing 2.27 million chains differently swapped about 2 in 100 listed rows, none from Z 8 on. A search and all against all don't give the same score or the same list of hits (1 in 1,000 rows from Z 8 on was in one list only).
- Simple and repetitive shapes look alike without being related. Among models labelled with different folds, Z 6 was reached by 8 in 1,000 pairs of mainly helical chains, 6 in 1,000 of mainly beta chains (over half of them propellers) and 0.3 in 1,000 of mixed chains. Of 67 backbones read backwards and searched against 2.27 million chains, 28 had a hit from score 4 on; among their first 100 hits, 33 had one from Z 8 on and 4 one from score + z 20 on. Helical chains reach higher: of 175 models with at least 75% helix, 20 read backwards had a hit from Z 12.8 on over half of their length (74 read forwards), so about one such hit in four can be chance. Look at the superposition.
- Long helical membrane proteins can be missed or scored low. Of 91 pairs of models with Z from 10 on, picked by family (nearly all Prm1, tweety and prominin), all against all of 2.27 million chains missed 28. With 28 of their 36 chains as queries, a search missed the partner in 35 of 164 cases. A second search with `--query-kind solved` (query files only) finds other hits and loses some; 11 were missed by both. `--exhaustive` aligns every chain.
- Rotating a file, which rounds its co-ordinates anew, changes about one alignment in seven (10 to 13% under Z 4, 17 to 24% from Z 8), mostly at the ends of blocks; Z moves by 0.1 at the median of those, and a weak match may move to another place. Among 1,500 models it changed 35% of all rows with the step on and 5% without. It also changes the order in which chains are searched, and so the scores.
- Files with backbone atoms alone can be cut into other domains and so aligned differently (a note tells of them, unless they hold hydrogens or water): of 399,660 listed pairs with such a query, 36% got other blocks, and at Z 6 to 8 a quarter moved by more than 1 (from -7 to +5). Weak hits can multiply.
- Known faults, alike in all forms:
  - In choosing where to cut a chain of 600 kept residues or more into pieces for the search, up to 16 residues in every 256 count as lying at zero, so a cut can be misplaced. Mending it swapped about 1% of the hits from Z 8 on, as many gained as lost.
  - Where a residue of an experimental structure lacks N or C, the search rebuilds these atoms as for a predicted model. In two globins this shifted the rebuilt atoms by 0.02 Angstrom on average, and by up to 1.2 at the ends of a stretch.
  - With an index, adjusting ranks third chains as if a hit of the query's length that aligns with it residue for residue were a copy of the query, even if it isn't one. The effect was not measured.
  - If the longer chain of a pair has over 14,208 residues, each thread that aligns such a pair takes up to about 2 bytes times the product of the lengths (2.3 GB for two chains of 34,000), beyond the memory that via-align allows for. Give fewer `--threads`.
  - On a disk that ignores case in file names (usual on macOS, Windows and exFAT, also when mounted in Linux or a container), `extract` and `--superpose` write chains whose names differ only in case (1abc_A, 1abc_a) to one file, without a message. Write to a disk that keeps case apart, or give `extract --by-key`.
- Alignments keep the order of the residues. A missing hit doesn't prove that two chains are unrelated.
- Single chains of the first model are compared, not complexes; a note tells of further models.
- In a container or batch job with a limit on memory, cached files count as used memory, and a search of a large index can take three times as long.
- Don't preload another malloc (LD_PRELOAD): the search relies on that of glibc. A damaged index can make a query run without end; make it again.

## Security

There is no security response. This copy is changed for Curatorium from via-align 429759f5: the search engine, the alignment engine and the front end are built with the stack protector and FORTIFY, and the programs as PIE; make test-hardening checks the form programs. Run via-align on files from strangers only in a sandbox all the same. The same holds for databases, tables and work folders from strangers, downloaded ones too. Nothing in them is checked against forgery, tables included. Delete search-index* and prepared/ from such a database and run `createindex`. `download` takes http and ftp addresses too, and reads the checksums from the same address, so they show damage, not tampering. curl follows redirects from an https address to https only; wget, used if curl is missing, has no such limit. mkdssp is looked for on the PATH, where an empty entry means the current folder. The model files in src/search/weights (.seed, .look and others, built into the program) and the settings files (options.txt, presets/) are trusted input: use only those of this release. The vector code reads and writes a little beyond its data and relies on spare room around its buffers. A run goes on after a crash in one part of it.

## Licence, documents and outside code

This project is licensed under the Apache License 2.0. See LICENSE for the full text, and NOTICE for third-party notices. Copyright 2026 Anthropic PBC

METHODS.md describes both stages, cites the papers and gives the limits of the figures; DEPENDENCIES.md lists what it is built and run with. The program links zlib (zlib licence), libstdc++ and libgcc (GPL 3 with the GCC Runtime Library Exception) and the C library. It calls mkdssp (BSD-2-Clause), and curl or wget and sha256sum or shasum for `download`. The examples are PDB entries and share/ holds an extract of the wwPDB's dictionary (both CC0 1.0).

To cite via-align, give its version (0.3.1) and the address https://github.com/anthropics/via-align.

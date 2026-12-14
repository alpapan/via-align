# Methods

## Reading structures

The first model of each file is cut into its protein chains. Of several places of an atom the first counts. mkdssp assigns the secondary structure and the hydrogen bonds from the backbone atoms [1, 31]. A database keeps, for each chain, the atom table, mkdssp's result and a short form of the backbone. Chains are ordered by a seeded hash of their sequence and C-alpha co-ordinates, ties by name, so that any run of neighbours is a random mix and renaming files changes no score. A chain's key is its place in this order, from 1.

Whether a chain is a predicted model is decided once, when it is read, and both stages follow that decision. Unless `--input-kind` says otherwise, a file counts as a model if it names no experimental method and declares pLDDT (mmCIF), names AlphaFold or ESMFold in its title (PDB format), or has the atom table of an AlphaFold DB mmCIF file. The search engine makes one more check of its own: it doesn't read the B column as pLDDT [2, 3] if the values or the chain don't look like those of a model (highest value under 30, lowest under 5, a break of over 7 Angstrom between neighbouring C-alpha atoms, or low values where the chain is packed [4]).

## Stage 1: search

The search engine reads the atoms N, CA, C and O and the residue names.

1. **Mask.** In models, long stretches of low pLDDT [5] are cut out by a two-state path [6]: a kept residue earns min(3 (pLDDT - 62), 30) above 62 and max(pLDDT - 62, -25) below, and each change of state costs 300. pLDDT is first rounded to the nearest whole number. Kept runs grow by 3 residues a side. Chains of up to 40 residues are not cut. If under 40 would be kept, the 62 is lowered until half of the chain is (at least 40 residues; 100 are enough).
2. **Encoding.** Each chain is put into a frame of its own atoms and encoded residue by residue by a small integer network [7, 8, 9], which also reads pLDDT. Chains from 600 kept residues on are cut into pieces. The networks and settings of the search engine were fitted on a pool of 27,895 chains: 2,071 from the PDB [42] and 25,824 AlphaFold DB models [3]. Of these, 2,158 carry labels from ECOD [43], SCOPe [44], CATH [45] or Pfam [46]. A test on these chains or their families is not an independent test.
3. **Candidates.** The encodings of distinctive residues [10, 48] are entered in an index [11, 49]. Matches that rise along both chains are chained [12, 50], and the best candidate pairs are aligned on the encodings [13, 14, 15, 51]. Their number is one allowance for the whole run: 17.5 for every 185 kept residues in one set of moderate size, growing with the size of the set. Two sets against each other get less refinement than one set, and an index gets more candidates.
4. **Refinement.** Each alignment is superposed [16, 17, 52, 53] and scored [18], and those whose expected gain is worth the cost are refined on the co-ordinates [19, 20]. Further pairs are found by joining two alignments through a third chain and from families of partners [21, 22]. Every residue pair that stays has passed a test on the co-ordinates of both chains [23].
5. **Score.** The pair's own score s is a fitted log odds of common descent, from the two chains and their alignment alone. The family score adds what the other chains of the run say. With e the weighted mean of the own scores (counted from -3.5 upward) between the partners of the two chains, x = 0.22 s - 4.47 + 3.3 ln(1 + e). With "level" the value at which both join one family when stretches of chains are clustered by x [24, 54], the family score is x + 0.85 (level - x) + 5 max(x - 1.9, 0), and at least s - 1 + 2 max(s - 3.7, 0). The reported score is the sum of the family score and the own score. The own score still moves where the search finds another alignment: with the index divided differently, by over 0.01 in 12% of the hits from score 4 on, and by over 1 in 1.4%. Pairs for which the engine has no full alignment are left out.

The amount of work follows from the chains alone, never from a clock, the memory or the number of threads.

**Runs.** The hits and scores of a run depend on which chains it holds and on their order, so these rules are part of the method. Chains are handed to the engine in the order of their keys. Up to 17,850 chains are searched as one set. A larger database of N chains is cut into ceil(N / 17,850) blocks of consecutive chains, of equal size but for the last (`--block-size` sets the size). Several databases are taken in the order of their first keys, and no block spans two of them. Each block is searched by itself and against every later one, as first set against second, and a pair keeps the score of its run. If queries and targets together are at most 17,850 chains (one database each, no `--block-size`), they are searched as one set, queries after targets. Otherwise the queries, cut into blocks by the same rule, are searched against each block of targets, as first set against second. An index holds the encoded chains and their alignments with each other, in parts of at most 35,700 chains; it is asked one query at a time, with its own limits on work. With `--neighbours` each part also knows the best partners of its chains in other parts, as far as the given file holds them: it ends at the `--min-score` of the run that wrote it.

A query keeps its best hits by score, ties by name.

## Stage 2: alignment

Each pair is first aligned by itself; this result doesn't depend on other chains or on the order of the two, and amino acids are not compared. Aligned pairs keep their order in both chains, as in [28, 32, 33]; in [25] this is an option. A residue takes part if it has a C-alpha atom and mkdssp lists it. In models, a stretch of at least 10 residues with pLDDT under 60 is left out, except the 10 residues next to a confident one, unless fewer than 30 residues would remain. Residues left out still count in the sizes of domains behind the reported Z.

**Score** [25]. For two aligned residue pairs with C-alpha distances a and b in the two chains and mean d, the term is (0.2 - |a - b| / d) exp(-(d / 20 A)^2). S is the sum of the terms over all ordered couples of aligned pairs, plus 0.2 for each aligned pair.

**Domains** [26]. Each chain is split again and again into two parts on its matrix of atom contacts, by reciprocal averaging [26, 55], with extra weight for hydrogen bonds in sheets, and five filters decide which splits are accepted. The reported Z rests on this tree, which has the method and the constants of [26], another solver for its eigenvector, and further rules where the paper is silent or unclear (Sources of single steps and numbers). While it aligns, the engine uses a second tree, which cuts out one stretch of a part's residues at a time [27] and has other settings. In either tree the possible domains are the whole chain, the parts that are split and the final parts over 40 residues (30 in the second). [22, 32] don't print this rule; they say only that the parser of [26] determines them.

**Z** [28, 32]. For one possible domain of each chain, S is taken over the aligned pairs inside both, L is the geometric mean of the two sizes, and Z = (S - m(L)) / (0.5 m(L)). m(L) is interpolated in a table (22.2 at L = 20, 79.5 at 100, 145.3 at 200, 212.0 at 400, then 1 more for each residue), whose values agree with the first curve of Supplementary Figure 1 of [22], taken as Z = 2 though the legend begins at 0. [28, 32] print a polynomial for m(L), which is lower (127.6 at L = 400). A rounded form of Dali's formula, as printed in Supplementary Text 3 of [59], fits the table as well as the figure does. In one test the table met printed Z values of Dali better than the polynomial of [28, 32] (Fitted numbers and limits of the figures). Below L = 20 the first piece is extended. The slope above 400 is that of [32]. No source is given here for taking S from the pairs inside both domains. The highest Z over all pairs of possible domains is reported [22, 32].

**Finding the alignment.** The surroundings of each residue are coded in 16 bytes [56] (for the fitting see Fitted numbers and limits of the figures), and a local alignment of these codes gives a first path [29, 30, 15, 57, 58]. It is improved by repeated dynamic programming, with each cell weighted against the current pairs. The general idea is in [20], while [25] optimises S by a Monte Carlo search. A cell's weight is a fast stand-in for its gain in S, from a sample of these pairs. It departs from S: 22 A and 0.29 stand for 20 A and 0.2, and short distances count less. Further starts come from other paths, from matching local frames of helices and strands [33, 34] (lengthened to 8 and 6 residues as in [33]) and, for pairs under Z = 4, from the best pair of small domains not yet covered. The result is the whole alignment (`--whole`).

**The reported alignment** starts from the part of the whole one that lies in the best pair of domains. Further pairs of domains are added where they score by themselves, the list is polished towards more pairs in fewer runs (such weights with 0.28 for 0.29, 4 added for each pair and 7 taken for each run; a pass is kept only if S rises), gaps and ends are filled with a tolerance of 0.27 in place of 0.2, and runs of up to 6 pairs are dropped if what their pairs add to S sums to under -2.5. It need not be a part of the whole alignment, and it is not trimmed to the highest Z. Pairs that lower S can stay; [25] removes tetrapeptides that lower the score, and [32] says that at the maximum every aligned atom adds to it.

**Adjusting.** After a search, stage 1's alignments, of the pair and through other chains, can adjust this result. The row of a pair then depends on the other chains of the run, and through stage 1's alignments also on the amino acids. Stage 1's hits and scores stay, but Z moves, so the order of rows and the rows that pass `--min-z` can change. Two files, `align --pairs` and `--exhaustive` have no search and no such step. `--adjust off` or `VIA_ALIGN_ADJUST=off` turns it off (either is enough).

1. **Ways.** A link is stage 1's alignment of two chains, and its strength is their score + 3 (at least 0.01). Where both chains a and b of a pair have a link with a third chain, the two links lead from residues of a to residues of b. Such a way is as strong as its weaker link [21, 22]. Third chains are taken from the 32 strongest links of b (the hit; in all against all, the chain of the higher key), and the 16 strongest ways vote, each with its strength, for the residue pairs to which they lead [38].
2. **Lists to try.** These are the heaviest list of voted pairs that rises in both chains [39]; the pair's own link; and the heaviest list after the link and the reported alignment have voted too, each with twice the strength of the link. A list with under 4 pairs, or with over 95% of them in the whole alignment or an earlier list, is left out. The others are trimmed and improved as above by one pass near the list; the first may also grow by one pass over the whole matrix. In all against all, which has a second round, the third is only trimmed.
3. **Choice.** Lists are ranked by F = Z + (6 S + C) / m(L) + 2 V, with Z and L from the residues that take part in the two chains. C is the sum of the scores of the residue codes over the aligned pairs, negative ones x 0.15. V is the share of the ways' votes that go to pairs of the list, less half the share of those that give one of their residues another partner (counted once for each residue).
4. **Mixing.** One more list is the heaviest rising one among the pairs of all these lists, of the reported alignment and of the best list in F, which may be the whole alignment. Here a pair weighs what it adds to S beside the best list (estimated on 64 of its pairs), to C and to m(L) V, and a run costs 6.
5. **Keeping.** The mixed list, or else the best one, replaces the whole alignment if it beats this in F, and if what is reported of it beats the reported alignment in Z, S or C. It is reported as above, but not polished: filled with a tolerance of 0.33, mainly by prolonging its runs (a new run costs 25 in place of 5), or, if that can't be kept, filled as usual. Z may not fall by more than 1. If the step crashes or runs out of time on a pair, the pair is done again without it, with no note.
6. **Company.** All against all takes the links from its list of hits. In a search the third chains are the other hits that are kept, before `--min-z` acts. For each hit, stage 1 hands over alignments with them from score -2 on: the 32 best that the run has made or, out of those that it has read in an index, the 16 that make the strongest ways. None lead across parts of an index or blocks of targets. Without an index a hit's 32 are chosen among the hits of all queries of the run, so a query's rows can depend on the other queries.
7. **A copy of the query.** If a hit has the same backbone as the query, its links serve as the query's for each hit that has a link with it. The rows of A with B and of B with A then mostly agree when a database is searched with its own chains, as far as the copy lies in the hit's part or block. A query can therefore get other rows if its copy is among the targets.
8. **Second round** [24]. All against all goes through the steps once more. The links are now the reported alignments, and their strength is Z. The pair's own stands for its whole alignment too and votes once, and the lists are tried only if the last of them has 0.05 more of V than it. Step 5 holds for each round, so Z may fall by 2 in all.

For rounds through third chains see [21, 24, 36], for the joining of alignments [25, 35].

The search is heuristic: the best-scoring alignment is not guaranteed. A pair gets up to a day of CPU time, so that no row depends on the speed of the machine.

**The same numbers everywhere.** The engine computes exp, log and pow without the C library, uses exact divisions and square roots in place of the processors' estimates, and no contraction of floating-point operations. Every form therefore computes the same bits.

## The table

RMSD is that of the least-squares fit of all aligned C-alpha atoms [16, 17]. Common modified residues count as their parent amino acid. `--superpose` fits on the largest set of aligned pairs found that lie within 4 Angstrom of each other, or on all pairs if there is no such set. It starts from windows of the pairs and refits until the set stays, much as MaxSub and the TM-score do [40, 41]; `--matrix` gives this fit, with the number and the RMSD of its own pairs. The file holds the two chains as A and B, without ligands, water and hydrogens.

## Limits of size

The search reads up to 65,000 residues of a chain, guesses no domains beyond 4,400, and finds no hits for a chain that spans more than 3,400 Angstrom.

## Details of use

**Names.** Files of one name in different folders get the folders' names in front; in one folder (x.pdb, x.cif) the second is refused. Unusual characters become `_`. A note tells of changed names. A file whose name begins with `-` is given as `./-name.pdb`, or after `--`.

**Rows.** `--keep-from X` keeps all hits from score X on, also beyond `--max-hits`. `--min-z` and `--sort` act on the hits that were kept. A query's own copy among the targets is a hit, unless query and target are the same input. All against all aligns a pair once and prints it under each chain that keeps it. If nothing was aligned, "aligned" is 0; if the pair could not be computed, it is `-`. `--min-z Z` drops both kinds of rows. The title on the screen is the molecule's name, else the file's title, read from the target's file for the first 50 targets; it is blank if that file has moved or changed, and for tables and downloaded databases. In a narrow window the ranges, then the title, then the lengths are left out. `--whole` adds the column whole, `--residues` the column residues, `--matrix` fit_pairs, fit_rmsd, rotation and shift, in this order after blocks. `--alignment` adds query_alignment and target_alignment, which run from the first to the last aligned pair, with aligned residues in upper case and the others in lower case against a gap.

**Inputs that are left out.** Chains with under 10 complete residues (`--min-length`), nucleic acids and chains with C-alpha atoms alone get a note and don't change the exit code. A file, chain or pair that can't be used is reported, the work goes on, and the exit code is 1. Stretches of low pLDDT that are left out still count in the domain sizes behind Z.

**The cache.** Without a command word, the last folder given is packed into `~/.cache/via-align` (or under `$XDG_CACHE_HOME`) until its files change. The copy changes no row. Copies that are out of date, or unused for 30 days, are removed when the next one is made; `--no-cache` makes none. The folder is made private; one that isn't yours, or that all can write to, isn't used.

**The files of a database.**

| file | what it holds |
|---|---|
| VERSION | the format, and the version of mkdssp that was run |
| chains.tsv | key, name, source file, chain, residues and kind (predicted or solved) of each chain |
| backbone, atoms, dssp | the backbone, all atoms, and mkdssp's result |
| index | where each chain stands in these files |
| front | the chains ready for the search |
| prepared/ | the chains ready for aligning. It is about a quarter of the database and can be deleted; createindex makes it again, unless given `--part` or `--plddt-filter off` |
| search-index/, search-index.done, search-index.plan | the index that createindex makes (search-index-unfiltered... with `--plddt-filter off`); remove all three to make it anew |

A database in `$VIA_ALIGN_DATA` or `~/.local/share/via-align` can be given by its name, and one of its chains, for an alignment, as NAME:CHAIN.

**A large index.** If an index is larger than half of the free memory and doesn't lie in the system's cache, it is read from the disk in one of two ways, which give the same hits. Up to three queries, of under 1,000 residues together, read the pieces that they need, a tenth to a quarter of the index for a chain of 100 to 600 residues: the engine asks the disk ahead for them, and up to twice as many parts as `--threads` are asked at a time. Otherwise, or with `--slow-disk` (for spinning or slow network disks), the index is read once from start to end (Linux), some parts at a time, and all queries ask these parts before the next ones. With `--work`, or an index made with `--neighbours`, each query reads for itself, with `--slow-disk` the whole index. `VIA_ALIGN_MEMORY=32` makes via-align plan its steps for 32 gigabytes of free memory; it is no hard limit, and a value far below the true memory makes runs slow, since little then runs side by side. The index for the measurements at full size was made by an unreleased version; such indexes are the same and are accepted. Whether the index counts as cached changes the speed, never a hit. An index on tmpfs or NFS counts as not cached; on a very fast disk of a busy machine, one that isn't cached can be taken for cached.

**Measurements at full size.** The figures for 2.27 million chains come from 2,270,041 AlphaFold DB models (version 4 [3]), 2,266,888 of them representatives of the structure clusters of [37], with an index of 64 parts, on 16 virtual processors (Intel Ice Lake). They were made without the adjusting step, and count rows with Z from 2 on or score from 4 on, unless said otherwise.

- Times in memory: version 0.2, medians of 20 queries, summed from steps timed apart; for `--exhaustive` the range of four.
- Times from a network disk: the search alone, single runs in a virtual machine, 32 to 129 s a query (the 32 s probably helped by the host's cache); 8 queries in one call took 543 s on a crowded host. An alignment from that kind of disk took 88 s with version 0.2.
- Times from a local disk: version 0.2.1, 8 processors (AMD), single runs. With the adjusting step: user CPU time of 8 queries on 16 threads, 73 against 67 s a query of version 0.2.1, with a build that had three further limits on Z.
- Two ways of dividing the index were compared on 8 PDB chains.
- Search and all against all were compared on 10 queries: the search listed 3 to 58% more rows, and 1 in 6 rows from score + z 20 on fell under 20.
- Shares of pairs found: 300 models drawn at random, each aligned with 17,723 others; medians over the models with 5 or more such pairs.
- Whole lists: 40 models (one had no hit) drawn at random among those whose TED [47] domains all have a CATH topology, with all their hits in an all-against-all table (890,000 rows, 44% of them labelled in the same way); medians over the models with 20 or more labelled hits in a band. The shares are rough: a fold in common anywhere in two chains counts as a match, and relatives can hide in unlabelled parts or under other labels. Hits a query: these 39, and 129 models searched with the index (medians 10,100 and 10,800).
- Rates among different folds: 201 models and 1.14 million pairs whose TED domains share no CATH topology. They are upper bounds, since unlabelled parts hide relatives, and a few models hold most of the hits.
- Backbones read backwards: models of 67 animal proteins, searched with an earlier build. The highest hit (score 20) was a leucine-rich repeat.
- Helical chains: 175 models of giant-virus proteins, as backbone files. The band was chosen after the counts were seen, and the counts for reversed chains are lower bounds.
- Backbone files: 3,100 models drawn at random and searched against two blocks of about 18,000 others.

**Measurements of the adjusting step.** The 1,500 models of README's table of costs were run all against all and searched in lots of 188, among the targets (no index, or one in one or four parts) and, for two lots, held out of them (no index, or one part; these queries were also rotated). Each comparison counts the 3,600 to 26,900 rows that both tables hold. At full size, the step was applied to the 19.3 billion stored pairs of the 2.27 million chains by a separate driver of the alignment engine, which gave the rows of `allvsall` on 35,534 chains (4.8 million rows). Rows from Z 4 on went from 33.45 to 34.18% of all, those from Z 8 on from 6.05 to 6.66%.

**Stopped runs and clusters.** `--work FOLDER` keeps each finished step, so that a stopped run goes on where it was. To share the work on a database among N machines that see the same folder, run the same command on each with `--work FOLDER --part I/N`. A call that has to wait for other parts says so, writes no output and ends with exit code 0; repeat all N calls until the output exists (up to six rounds, five with `--adjust off`; more if pairs fail). createindex takes `--part` without `--work`. Many near copies of one chain need more memory than usual.

**Adjusting a stored table.** `via-align adjust DB TABLE LINES OUT` applies the adjusting step to a table that `allvsall DB TABLE --table --adjust off` wrote. It reads both stages' alignments and runs neither the search nor the alignment of the pairs alone, except for pairs that failed in TABLE or whose stored Z doesn't fit the chains. LINES is the `--candidates` file of that run, or the folder "lists" of its `--work` folder. If TABLE was made with `--whole`, OUT is the table that allvsall writes with the step on; else new lists are held against the reported alignment. It works through the groups of chains of allvsall, so memory grows with the hits of a chain, not with the table, and takes `--work` and `--part`. On tables of 1.3 and 3.5 million pairs it took 0.3 to 0.4 ms of CPU time a pair. The command has not been run on millions of chains.

**Offering a database.** `via-align download NAME` fetches from the address given with `--address URL` or in `VIA_ALIGN_ADDRESS`. To offer a database, copy its folder to URL/NAME and add its checksums there: `find . -type f | sort | xargs sha256sum > SHA256SUMS`. A file URL/databases.txt lists what is offered. The folder prepared/ is not fetched; `createindex` makes it on the user's machine.

**Builds.** `make` alone leaves the program in build/bin/via-align. With `FORMS=all`, via-align picks the fastest form when it runs; `VIA_ALIGN_FORCE` (avx512, wide, avx2, plain or neon) forces one. With the same version of mkdssp, all forms gave the same output on every real input tried. make stops if a compiler can't build the form avx512 safely; then name the other forms. `bash test/reference.sh` runs every command on a folder of structures and writes checksums of the tables, to compare two builds. A conda package that also brings in mkdssp can be built (not tried): `conda build -c conda-forge conda/ && conda install -c conda-forge --use-local via-align`.

## Fitted numbers and limits of the figures

NOTICE gives the versions and licences of the data. The programs that fitted these numbers and the lists of chains are not part of this release, and neither the fitting nor the tests below have been repeated or checked by others.

- **Search engine** (src/search/weights/, tuned settings of src/search). Fitted on the chains named under Encoding. Matching residues came from aligners that are not in the tree, further pairs from versions of the search itself. An influence of the results of other aligners outside the tree on pairs and settings can't be excluded.
- **16-byte code** (filter_table.hpp: means, 15 principal axes and their variances, 128 reference points with their shares). Principal components and k-means on every third residue (32,660) of 426 PDB chains, without labels, alignments or scores. Most weights, shells and cut-offs of the 160 terms (filter_desc.cpp) and the sizes 15 and 128 were tuned on four of the sets of the next item. The 20 A in the weight of a shell is that of the score.
- **Alignment engine** (presets/quick.txt, about 170 settings). Most were tuned on sets among 9,340 PDB chains, with SCOPe and ECOD labels, and on 502 predicted models; most trials ran on 500 chains. The measures were relatives found, borders of domains, S, Z, lDDT [23], numbers of pairs and runs, and CPU time.
- **Front end** (family + own score, least score -2, 17,850 and 35,700 chains). Chosen among 142,800 AlphaFold DB models, against TED labels. Z 2 with `--exhaustive` is the usual cut for Dali's Z-score.
- **Shares in README.md (How to read a hit).** Six of its 960 models are among those on which the search was fitted. None of the 960, and one of the 40 drawn for whole lists, is among the 142,800. The order by score + z and the bands 12 and 20 were chosen on the 960 and checked on 480 more.
- **Adjusting step.** About 20 numbers were set on 21,687 AlphaFold DB models with TED labels and on about 3,900 PDB chains and AlphaFold DB models grouped by ECOD, SCOPe, CATH and Pfam labels. One list of reference pairs came from a run of the alignment engine and is therefore kin to the program. Other reference pairs and measures came from programs that are not in the tree, with a distance scale and gap price after the TM-score [41] and TM-align (Zhang and Skolnick, Nucleic Acids Res 33:2302, 2005), or after [18].
- **Benchmarks.** The adjusting step was tuned for a test in part cut from SABmark, not on its data but on look-alike sets made from the chains above; the tolerance 0.33 and the rule on a copy of the query were chosen to suit that test. This version was picked with HOMSTRAD, SISYPHUS, CDD and other benchmarks in view. Figures on such benchmarks are not fully blind.
- **Domain parser and Z.** Of the 23 chains in Table II of [26], 19 get the printed number of domains (17 if neighbouring atoms don't count, 21 if one residue in state E or B suffices for a sheet bond). Open points were also weighed against the counts over 330 chains in [26] and 18 lines labelled P.DALI in a supplement of Tai et al., Proteins 79:853 (2011); no page says how these lines were made. Of 31 Z values printed for Dali ([22], supplement of [5], Fig. 5 of [28]), 14 are met; 13 with the next best rules for possible domains, 1 with the polynomial of [28, 32]. These tests served to choose among the readings, so they are not independent, and their report is not in the tree. Five constants of the fast solver were tuned so that its first tree equals that of domains.cpp on 8,176 chains; this is no proof (1 of 68,004 altered chains differed).
- **Polish.** Its values were picked while, in runs on many chains, lists under about Z 1 to 1.5 were left unpolished. In an earlier version, 6 to 8% of the pairs reported for related chains lowered S (four sets).
- **Approximate term.** 0.1169 in kterm.hpp (0.1146 by arithmetic) brings the mean error in Z to about 0 on 2,274 alignments.
- **Versions.** Versions before 0.3.1, named with some figures, were not released.
- **Instruction orders** (src/search/tools/orders.bin.gz). Fitted by timings; the file can't be made again from this tree.

## Sources of single steps and numbers

The tables say where a step or number is published. "Not in [n]" says only that this paper doesn't print it. Nothing in this document says that code was taken from, or written without, a work named. Where a page is given, it was compared with the code; most other works were not. Numbers that aren't listed, such as sizes of buffers and limits on work, have no published source given here.

### Domain parser

src/align/core/domains.cpp runs only for chains that the fast parser (fast/io_dom.cpp) declines, and its solver where the fast one is in doubt. The fast parser restates the constants, so the options dom_* act on domains.cpp alone.

| step or number | source |
|---|---|
| one matrix of contacts between residues, without hydrogens, water and ligands; splitting again and again | [26] p. 258 left, p. 259 right, p. 262 left |
| 4.0 A, 15, 10, 5.0 A, 3, 40, 80, 2.6, 0.80 (d_c, w_H, l_min, d_gap, the 3 in gamma, s_dom, s_cut, tau2_cut, gamma_cut) | [26] p. 258 (4.0; 15 for a hydrogen bond in a sheet, while the legend of Fig. 3a names all backbone bonds), p. 259 (10, 5.0), p. 260 (3, Eq. 4), p. 262 (40, 80, 2.6, 0.80). Right at 4.0, 80 and 2.6 the paper isn't uniform; the code follows its methods section. At 40, filter 5 follows the methods (under 40), the final parts the results (over 40) |
| order by the first non-trivial solution of reciprocal averaging; one cut swept along it; tau^2 = N1 N2 / (N1 + N2) / I12 | [26] p. 258 (Eq. 1, whose last line misprints N1 + N2; Eq. 2), p. 259 right; the method in [55]. The symmetric form is solved without the square that [26] takes |
| factor of Eq. 1 taken as 1 ps | [26] p. 258 gives about 10^-12 s, p. 262 gives 2.6 in ps^2; the full factor would make tau^2 1.13 times higher. By arithmetic, 6 of the 21 values of tau^2 in Table I are 1.9 to 4.4 times what Eq. 1 and 4 allow, so that table need not come out |
| gaps at chain ends and breaks; no cut closer than 10 to a gap; loops under 10 go to the part around them | [26] p. 259 right. Mending such a cut, the order of the rules and their repeats (at most 50) are not in [26]; one printed cut near a chain end (2sga, p. 267) can't come out |
| gamma; five filters and their order | [26] p. 260 right (Eq. 4), p. 262 left. Their details are readings of pp. 260 and 262 and Table II |
| bonded and neighbouring atoms count; the diagonal; a bond counts once | [26] p. 258 has no rule; p. 257 says "nonbonded"; Fig. 2 weights neighbours and fills the diagonal |
| missing atoms aren't rebuilt | departs from [26] p. 262 (MaxSprout) |
| a bond is in a sheet if both residues have state E or B; bond_limit -0.55 | [26] p. 258 says only that DSSP defined them. -0.55 is not in [26] and was tuned: in one count on 3,114 mkdssp files the totals of bonds fall between the counts at -0.6 and -0.5 |
| row sums and order anew in each part; filters from the whole chain down; only the best cut is judged; no choice by recurrence [28] | readings of the wording, Fig. 2 and Tables I and II of [26]; a cut at a break is not in [26] |
| min_unit 20; both parts need 10 residues; every cut is tried | [26] p. 259 gives a "lower limit (between 10 and 19 residues, see Table I)"; how far the sweep runs is not in [26], and its Fig. 3d can't settle it |
| random start; the trivial solution taken out; largest eigenvalue of either sign | [26] p. 259 right, p. 258 right. Generator: std::mt19937_64 |
| Lanczos iteration, Sturm bisection, Gershgorin's bounds, inverse iteration, in place of the iteration of [26] p. 259 | Lanczos 1950; Paige 1972, 1976; Cullum and Willoughby 1985; Givens 1954; Wielandt 1944; Golub and Van Loan, Matrix Computations |
| pieces that don't touch | [26] p. 258 right says that tau becomes infinite, not what is done then |
| possible domains from the parser of [26]; highest Z over their pairs | [22] supplement p. 3, [32] p. 139 left. Which units count is not in these papers |
| second tree: all cuts at one or two places, up to 3,000 beads; 1 added to I12 | the idea of PDP [27]; [26] p. 258 left credits such scans to Sander and to Wodak and Janin. All numbers depart from [26]. 42 contacts between chain neighbours, 1.8 for 2.6 and 30 for 40 were set on SCOPe and ECOD borders, with a rougher count of contacts, and found no more relatives; beads of 3 residues were tuned on relatives found, lDDT and time |
| fast solver: Lanczos in single precision, Laguerre's iteration, joining of sets, radix sort | Wilkinson 1965; Parlett 1980; Galler and Fischer 1964; Knuth, The Art of Computer Programming 3, 5.2.5; 1664525 from Numerical Recipes. The start along the long axis departs from [26] p. 259 |

### Cell weights, polish, frames and adjusting

| step or number | source |
|---|---|
| the term of S; 0.2, 20 A; 0.2 for a pair itself | [25] p. 125 left (Eq. 1), p. 126 left (Eq. 3); the half sum [28] p. 90 left, with a misprint. The code computes the term approximately, and the aligner's passes leave out the pair's own 0.2. The gain 0.2 + 2 x terms is arithmetic on Eq. 1 |
| cells weighted against the current pairs, best path, repeated | general idea: [20]; Leordeanu et al. 2009; related ideas are known as "frozen approximation" and "double dynamic programming". [25] p. 126 uses a Monte Carlo search; [33] p. 182 repeats dynamic programming after superposition |
| f(a) + f(b) - abs(psi(a) - psi(b)); at most 64 anchors; distances over 45 A coded as 45 | not in [25], which sums over all pairs; its 25 A (p. 126 right) stands in the rule on contact patterns and is read as applying there alone |
| 22 A, 0.29, 0.28; fade-in from 3 to 12 A | depart from [25] p. 126 left (20, 0.20, none); tuned on Z, S, lDDT and labels. With 22, 0.29 and the fade-in the share of relatives found moved within or near noise |
| pairs of negative net value are removed | [25] p. 127 left (tetrapeptides); [32] p. 130 left. Single pairs, worst first, values renewed: not in [25]. q_written_bar -99 lets no pair leave the reported list, which departs from both |
| root and power from the bits of a float | Mitchell, IRE Trans Electron Comput EC-11:512 (1962); Schraudolph, Neural Comput 11:853 (1999) |
| the polish | [25] p. 127 right and [32] p. 130 right refine by Monte Carlo. The best alignment has the largest S ([25] p. 125 right); [25] p. 126 right also takes steps down |
| pairs keep their order | [28] p. 90 left, [33] p. 180 left, [32] p. 133 right; an option in [25] pp. 126, 127 |
| best rising path in a band; stop if the list repeats; states for runs up to 4 | "standard dynamic programming algorithm", [33] p. 182 right; the stop also in [33] p. 184 left; the 4 from the tetrapeptides of [25]. Prices for runs and pairs are not in [25] and were tuned |
| three states from DSSP; helices lengthened to 8 residues, strands to 6, or dropped | [33] pp. 180-181. Which letters make a state (H, G; E, B) and how added residues are shared are not in [33] |
| a frame on one element, oriented by a second within 12 A | [33] p. 181 (Fig. 1), p. 182. Axis points, byte codes and scores differ |
| a way is as strong as its weaker link; second round | [21] section 2.3, [22] (walking), [24] (all against all) |
| votes for residue pairs; heaviest rising list | [38] (library extension); [39] |
| vector lanes that each hold another chain (filter_look.cpp) | the method of SWIPE [57] |
| first traceback ends behind the best local score (steps.cpp) | an idea of the SSW Library [58] |
| largest set of pairs within 4 A (geometry.cpp) | [40, 41]; the TM-score program also halves its windows and stops at 20 rounds |
| 15 A; 0.5, 1, 2, 4 A (cpl.h, cnt.h, xe.h, anch.h) | inclusion radius and thresholds of lDDT [23], here on C-alpha atoms |

### General methods and constants

| step or number | file | source |
|---|---|---|
| CPUID and XGETBV bits | launcher.cpp | Intel 64 and IA-32 Architectures Software Developer's Manual, vol. 2A and vol. 1, ch. 13 |
| size word before a block | mem.cpp | layout of a chunk in glibc's malloc (glibc wiki, MallocInternals) |
| 22, MADV_POPULATE_READ | db.cpp | Linux header asm-generic/mman-common.h |
| 0x1f 0x8b | util.cpp | RFC 1952, 2.3.1 |
| columns of ATOM and HETATM | read_pdb.cpp | wwPDB, Atomic Coordinate Entry Format Description, version 3.3 |
| two check sums | front.cpp | Fletcher, IEEE Trans Commun 30:247 (1982) |
| shrinking chunks of work | common.cpp, lean_*.h | Polychronopoulos and Kuck, IEEE Trans Comput C-36:1425 (1987) |
| bounds on rounding; rounding twice | gate.h, gate_sse2.h; fused_sse2.h, simd128_sse2.h | Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., 3.1; Boldo and Melquiond, IEEE Trans Comput 57:462 (2008) |
| fewer products for filters | head2_sse2.h, head2_fast.h, band*.h | Winograd, Arithmetic Complexity of Computations (SIAM 1980), ch. 5 |
| colour refinement | tools/order.cpp | Weisfeiler and Leman, Nauchno-Tekhn Inform 2(9):12 (1968) |
| 2^64 and 2^32 over the golden ratio | src/cli, src/align/fast, test/portable | Knuth, The Art of Computer Programming 3, 6.4 |
| writing eight digits within one word | columns.cpp | a widely known method; Abseil has it too |
| reading eight digits within one word or in vector lanes | io_cif.cpp, dssp_rows.hpp | a widely known method; simdjson has the same multipliers, masks and shifts as io_cif.cpp; D. Lemire, "Quickly parsing eight digits" (2018), shows both forms, the second after W. Mula |
| split of ln 2, form of the logarithm | exact_math.hpp | fdlibm (NOTICE) |
| 0xff51afd7ed558ccd | table.cpp | MurmurHash3, last mixing step |
| 0xcbf29ce484222325, 0x100000001b3 | util.cpp, prep.cpp, io_read.cpp, test/portable | 64-bit FNV-1a (Fowler, Noll, Vo and Eastlake, IETF draft-eastlake-fnv) |
| 0xbf58476d1ce4e5b9, 0x94d049bb133111eb; 30, 27, 31 | util.cpp | SplitMix64 (Steele, Lea and Flood, OOPSLA 2014): D. Stafford's Mix13 (2011), as in S. Vigna's splitmix64.c |
| Bloom filter | io_cif.cpp | Bloom, Commun ACM 13:422 (1970) |
| edits with swaps | main.cpp | Damerau, Commun ACM 7:171 (1964); Wagner and Fischer, J ACM 21:168 (1974) |
| bond lengths; placing an atom; random numbers | test/make_chains.cpp | Engh and Huber, Acta Cryst A47:392 (1991); Parsons et al., J Comput Chem 26:1063 (2005); Knuth's generator for MMIX |
| shifts 13, 7, 17; 88172645463325252 | test/portable | Marsaglia, J Stat Softw 8(14) (2003) |
| vector types, loads and stores, casts | simd128*.h, stand_in*.hpp | the GCC manual (Vector Extensions; Common Type Attributes); for GCC's and clang's headers see NOTICE |
| mask types, rotations, predicates and other constants; reductions of 512 bits | simd*.h, stand_in_avx2.hpp | Intel's manual, vol. 2 (transcription at felixcloutier.com/x86); Intel C++ Compiler Classic Developer Guide and Reference (2021.8, 2021.10); Intel Intrinsics Guide 3.6.9; C++20's std::rotl |

### Further works named in the comments of the source

As the comments give them; the pages were not compared with the code. Files are in src/search/src unless a folder is given.

| step | file | work |
|---|---|---|
| signal and noise in principal components | src/align/fast/filter_desc.cpp | Tipping and Bishop, J R Stat Soc B 61:611 (1999) |
| large neighbourhood search | src/align/fast/sweep.cpp | Shaw 1998 |
| leaving out residues of low confidence | src/align/fast/io_cif.cpp | Foldseek's manual |
| rotation from the largest root; weighted fits | sup.h, fit16.h | Markley, J Astronaut Sci 41:261 (1993); Hunter and Lange, Am Stat 58:30 (2004) |
| keypoints that repeat; tree of k-means; gain and gap cost in chaining | seedk.h | Revaud et al., NeurIPS 32 (2019); Nister and Stewenius, CVPR 2006; Li, Bioinformatics 34:3094 (2018) |
| ungapped extension; drop-off rule | lookk.h, extb.h | Altschul et al., J Mol Biol 215:403 (1990); Nucleic Acids Res 25:3389 (1997) |
| repeated matches; gaps by a prefix maximum; letter profile | aln.cpp | Durbin, Eddy, Krogh and Mitchison, Biological Sequence Analysis (1998), 2.3; Khajeh-Saeed, Poole and Perot, J Comput Phys 229:4247 (2010); Rognes and Seeberg, Bioinformatics 16:699 (2000) |
| alignment in a band | band.h | Chao, Pearson and Miller, CABIOS 8:481 (1992) |
| running sums and maxima over lanes | simd.h, band.h | Hillis and Steele, Commun ACM 29:1170 (1986); Sklansky, IRE Trans Electron Comput EC-9:226 (1960) |
| lists of cluster pairs; low-pass before thinning; slope below zero; layer normalisation | ge.cpp | Pall and Hess, Comput Phys Commun 184:2641 (2013); Zhang, ICML 2019; He et al., ICCV 2015; Ba, Kiros and Hinton, arXiv:1607.06450 (2016) |
| products in pairs; five taps over two residues | lnet_k.h, ge4.h, head2.h, head2_v3.h, seedk.h | Winograd, IEEE Trans Comput C-17:693 (1968); Mou and Duhamel, IEEE Trans Signal Process 39:1322 (1991) |
| guessing domains; cutting long chains | dom2.h, cut.h | Sarawagi and Cohen, NIPS 2004; Bellman, Commun ACM 4:284 (1961) |
| logarithm and power from the bits of a float | dom2.h, selrec.cpp, worth.h | Mitchell 1962; Schraudolph 1999 (above) |
| likeness of small parts of distance matrices | anch.h | [25] |
| block Gauss-Seidel | swp.h | Golub and Van Loan, Matrix Computations, 4th ed. (2013), 11.2 |
| consensus of clusterings; range minima; shuffling | link.h | Monti et al., Mach Learn 52:91 (2003); Bender and Farach-Colton, LATIN 2000; Durstenfeld, Commun ACM 7:420 (1964) |
| stars; union-find | kin.h, join.cpp | Aslam, Pelekhov and Rus, J Graph Algorithms Appl 8:95 (2004); Tarjan, J ACM 22:215 (1975) |
| sorting networks; radix sort and merging | lean_close.h, anch.h, seedk.h, spill.h | Batcher, Proc AFIPS SJCC 32:307 (1968); Knuth, The Art of Computer Programming 3, 5.2.2, 5.2.5, 5.4 |
| division by reciprocals | out.cpp, lean_out.h, tail.h | Granlund and Montgomery, PLDI 1994 |
| counting and swapping bits | simd_compat.h, simd128_sse2.h, simd_compat_v4.h | Mula, Kurz and Lemire, Comput J 61:111 (2018); Knuth, The Art of Computer Programming 4A, 7.1.3 |
| prefix codes | db_code.h | Huffman, Proc IRE 40:1098 (1952) |
| free lists | mem.cpp | Wilson, Johnstone, Neely and Boles, IWMM 1995, LNCS 986:1 |

## References

Each number marks a paper that prints or describes the step or a related idea. Some numbers and rules above are printed there, such as the score [25] and the domain parser [26]; others are not. The tables above tell which. From stage 2 on, [15, 20, 27, 29, 30] and [38] to [41] were not checked against the page, nor were all other references. [42] to [47] describe the data sources (NOTICE gives the versions and licences). [48] to [54] and [56] to [58] are named in the comments of the source; [48] to [54] and [56] were not compared with the code; [55] describes the method that [26] uses.

1. Kabsch W, Sander C. Dictionary of protein secondary structure. Biopolymers 22:2577 (1983).
2. Jumper J et al. Highly accurate protein structure prediction with AlphaFold. Nature 596:583 (2021).
3. Varadi M et al. AlphaFold Protein Structure Database. Nucleic Acids Res 50:D439 (2022).
4. Halle B. Flexibility and packing in proteins. PNAS 99:1274 (2002).
5. Holm L. Dali server: structural unification of protein families. Nucleic Acids Res 50:W210 (2022).
6. Viterbi AJ. Error bounds for convolutional codes. IEEE Trans Inf Theory 13:260 (1967).
7. Ingraham J et al. Generative models for graph-based protein design. NeurIPS 32 (2019).
8. Schuett KT et al. SchNet: a continuous-filter convolutional neural network. NeurIPS 30 (2017).
9. Jacob B et al. Quantization and training of neural networks for efficient integer-arithmetic-only inference. CVPR (2018).
10. Roberts M et al. Reducing storage requirements for biological sequence comparison. Bioinformatics 20:3363 (2004).
11. Jegou H, Douze M, Schmid C. Product quantization for nearest neighbor search. IEEE TPAMI 33:117 (2011).
12. Wilbur WJ, Lipman DJ. Rapid similarity searches of nucleic acid and protein data banks. PNAS 80:726 (1983).
13. Smith TF, Waterman MS. Identification of common molecular subsequences. J Mol Biol 147:195 (1981).
14. Gotoh O. An improved algorithm for matching biological sequences. J Mol Biol 162:705 (1982).
15. Farrar M. Striped Smith-Waterman speeds database searches. Bioinformatics 23:156 (2007).
16. Horn BKP. Closed-form solution of absolute orientation using unit quaternions. J Opt Soc Am A 4:629 (1987).
17. Theobald DL. Rapid calculation of RMSDs using a quaternion-based characteristic polynomial. Acta Cryst A61:478 (2005).
18. Levitt M, Gerstein M. A unified statistical framework for sequence comparison and structure comparison. PNAS 95:5913 (1998).
19. Gerstein M, Levitt M. Comprehensive assessment of automatic structural alignment against a manual standard. Protein Sci 7:445 (1998).
20. Frank M, Wolfe P. An algorithm for quadratic programming. Naval Res Logist Q 3:95 (1956).
21. Holm L, Kaariainen S, Rosenstrom P, Schenkel A. Searching protein structure databases with DaliLite v.3. Bioinformatics 24:2780 (2008).
22. Holm L, Rosenstrom P. Dali server: conservation mapping in 3D. Nucleic Acids Res 38:W545 (2010).
23. Mariani V et al. lDDT: a local superposition-free score. Bioinformatics 29:2722 (2013).
24. Holm L, Laakso LM. Dali server update. Nucleic Acids Res 44:W351 (2016).
25. Holm L, Sander C. Protein structure comparison by alignment of distance matrices. J Mol Biol 233:123 (1993).
26. Holm L, Sander C. Parser for protein folding units. Proteins 19:256 (1994).
27. Alexandrov N, Shindyalov I. PDP: protein domain parser. Bioinformatics 19:429 (2003).
28. Holm L, Sander C. Dictionary of recurrent domains in protein structures. Proteins 33:88 (1998).
29. van Kempen M et al. Fast and accurate protein structure search with Foldseek. Nat Biotechnol 42:243 (2024).
30. Edgar RC. Protein structure alignment by Reseek improves sensitivity to remote homologs. Bioinformatics 40:btae687 (2024).
31. Hekkelman ML et al. DSSP 4: FAIR annotation of protein secondary structure. Protein Sci 34:e70208 (2025).
32. Holm L. DALI and the persistence of protein shape. Protein Sci 29:128 (2020).
33. Holm L, Sander C. 3-D lookup: fast protein structure database searches at 90% reliability. Proc ISMB 3:179 (1995).
34. Holm L, Sander C. Mapping the protein universe. Science 273:595 (1996).
35. Holm L, Park J. DaliLite workbench for protein structure comparison. Bioinformatics 16:566 (2000).
36. Holm L. Benchmarking fold detection by DaliLite v.5. Bioinformatics 35:5326 (2019).
37. Barrio-Hernandez I et al. Clustering predicted structures at the scale of the known protein universe. Nature 622:637 (2023).
38. Notredame C, Higgins DG, Heringa J. T-Coffee: a novel method for fast and accurate multiple sequence alignment. J Mol Biol 302:205 (2000).
39. Jacobson G, Vo K-P. Heaviest increasing/common subsequence problems. Proc CPM 3, LNCS 644:52 (1992).
40. Siew N et al. MaxSub: an automated measure for the assessment of protein structure prediction quality. Bioinformatics 16:776 (2000).
41. Zhang Y, Skolnick J. Scoring function for automated assessment of protein structure template quality. Proteins 57:702 (2004).
42. wwPDB consortium. Protein Data Bank: the single global archive for 3D macromolecular structure data. Nucleic Acids Res 47:D520 (2019).
43. Cheng H et al. ECOD: an evolutionary classification of protein domains. PLoS Comput Biol 10:e1003926 (2014).
44. Chandonia J-M et al. SCOPe: improvements to the structural classification of proteins - extended database. Nucleic Acids Res 50:D553 (2022).
45. Waman VP et al. CATH v4.4: major expansion of CATH by experimental and predicted structural data. Nucleic Acids Res 53:D348 (2025).
46. Paysan-Lafosse T et al. The Pfam protein families database: embracing AI/ML. Nucleic Acids Res 53:D523 (2025).
47. Lau AM et al. Exploring structural diversity across the protein universe with The Encyclopedia of Domains. Science 386:eadq4946 (2024).
48. Revaud J et al. R2D2: reliable and repeatable detector and descriptor. NeurIPS 32 (2019).
49. Nister D, Stewenius H. Scalable recognition with a vocabulary tree. CVPR (2006).
50. Li H. Minimap2: pairwise alignment for nucleotide sequences. Bioinformatics 34:3094 (2018).
51. Chao K-M, Pearson WR, Miller W. Aligning two sequences within a specified diagonal band. CABIOS 8:481 (1992).
52. Markley FL. Attitude determination using vector observations: a fast optimal matrix algorithm. J Astronaut Sci 41:261 (1993).
53. Hunter DR, Lange K. A tutorial on MM algorithms. Am Stat 58:30 (2004).
54. Monti S, Tamayo P, Mesirov J, Golub T. Consensus clustering. Mach Learn 52:91 (2003).
55. Hill MO. Reciprocal averaging: an eigenvector method of ordination. J Ecol 61:237 (1973).
56. Tipping ME, Bishop CM. Probabilistic principal component analysis. J R Stat Soc B 61:611 (1999).
57. Rognes T. Faster Smith-Waterman database searches with inter-sequence SIMD parallelisation. BMC Bioinformatics 12:221 (2011).
58. Zhao M et al. SSW Library: an SIMD Smith-Waterman C/C++ library for use in genomic applications. PLoS ONE 8:e82138 (2013).
59. Zhang C, Shine M, Pyle AM, Zhang Y. US-align: universal structure alignments of proteins, nucleic acids, and macromolecular complexes. Nat Methods 19:1109 (2022).

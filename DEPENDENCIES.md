# Dependencies

via-align uses no package manager and downloads nothing while it is built. This list stands in for a lockfile. "Tested" names the versions that gave the same output. Licences are given as SPDX identifiers. None of the programs and libraries below is in this tree.

## To build

| what | least version | tested | licence | use | source |
|---|---|---|---|---|---|
| g++, with binutils | 11; clang can't build the search | 11.5.0, 12.4.0, 13.3.0, 14.2.0 (Ubuntu 24.04, x86-64); 14.2.0 (Debian 13, ARM64) | GPL-3.0-or-later | compiler | https://gcc.gnu.org, https://sourceware.org/binutils |
| libstdc++, libgcc | those of the compiler | as above | GPL-3.0-or-later WITH GCC-exception-3.1 | built into via-align where the static libraries are found; linked from the system by the alignment engine | https://gcc.gnu.org |
| glibc | no other C library on Linux | 2.39 (Ubuntu 24.04); that of Debian 13 | LGPL-2.1-or-later | linked from the system | https://sourceware.org/glibc |
| zlib, with headers | 1.2.3.5 | 1.3 (Ubuntu 24.04); that of Debian 13 | Zlib | linked from the system | https://zlib.net |
| GNU make, sh, sed, grep, gzip, coreutils, diffutils | - | those of the same systems | GPL-3.0-or-later (sh: as the system's) | build tools | https://www.gnu.org/software |

A program built on Ubuntu 24.04 needs glibc 2.38 and the libstdc++ of g++ 13.2, or later ones, where it runs.

## To run

| what | least version | tested | licence | use | source |
|---|---|---|---|---|---|
| mkdssp | 4.3 | 4.5.0 (with libcifpp 8.0.1) for all figures at full size; 4.6 | BSD-2-Clause (libcifpp too) | called as a program; tables can differ slightly between versions | https://github.com/PDB-REDO/dssp, https://github.com/PDB-REDO/libcifpp |
| curl or wget; sha256sum or shasum | - | - | curl; GPL-3.0-or-later; GPL-3.0-or-later; Artistic-1.0-Perl OR GPL-1.0-or-later | called as programs, by `download` alone | https://curl.se, https://www.gnu.org/software/wget, https://www.gnu.org/software/coreutils, https://www.perl.org |

## Data in the tree

| file | source | sha256 | licence |
|---|---|---|---|
| share/mmcif_pdbx_small.dic | extract of the wwPDB's mmcif_pdbx.dic, version 5.403, by tools/small_dictionary.py | b93546d484435cc95ef317a0d2894400f32229caee88850703925f649dc32310 | CC0-1.0 |
| example/1mbo.cif | PDB entry 1MBO | 74e4c55124cda768796f3f448a442365c2a111ddfa90dd052b3516b30898d496 | CC0-1.0 |
| example/1ash.cif | PDB entry 1ASH | cf4370653c997832eb0aab7365511d7d0f113de1b9f6b7f32698a58a0a74b6d6 | CC0-1.0 |

`make test` also needs bash, awk and find. The two scripts in tools/ need Python 3 and its standard library alone.

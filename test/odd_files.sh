#!/bin/sh
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

# Writes structure files of odd shape for the self-test: odd_files.sh CHAINS ODD BAD. CHAINS is the folder that make_chains wrote.
# The files in ODD can be read; those in BAD can't, or are made to trip a reader.
c=$1; odd=$2; bad=$3; mkdir -p "$odd" "$bad"
export LC_ALL=C

# pdb IN RULE: the awk rule sees each atom line in $0, its residue number in n, its atom name in a. put(from, text) overwrites columns.
pdb() {
  awk 'function put(from, text) { $0 = substr($0, 1, from - 1) text substr($0, from + length(text)) }
       function move(from, by) { put(from, sprintf("%8.3f", substr($0, from, 8) + by)) }
       !/^ATOM/ { print; next }
       { n = substr($0, 23, 4) + 0; a = substr($0, 14, 2); '"$2"'; print }' "$c/$1"
}
# cif IN RULE: the same for the rows of an mmCIF file, whose values are $1 to $11.
cif() { awk '!/^ATOM/ { print; next } { '"$2"'; print }' "$c/$1"; }
atoms() { grep '^ATOM' "$1"; }

pdb foldA1.pdb '$0 = $0 "\r"' > "$odd/crlf.pdb"
pdb foldA4.pdb '$0 = substr($0, 1, 54)' > "$odd/short_lines.pdb"
pdb foldB4.pdb '$0 = $0 "     more text after column 80"' > "$odd/long_lines.pdb"
pdb foldC4.pdb 'put(22, " ")' > "$odd/no_chain_letter.pdb"
pdb foldC4.pdb 'put(21, n < 50 ? "AA" : "AB")' > "$odd/two_letters.pdb"
pdb foldC4.pdb 'put(22, " "); put(73, n < 50 ? "SEGA" : "SEGB")' > "$odd/segments.pdb"
pdb foldD4.pdb 'if (n > 40 && n < 80) put(22, "B")' > "$odd/interleaved.pdb"
pdb foldD1.pdb 'if (n >= 30) put(23, n < 36 ? "  30" substr(" ABCDE", n - 29, 1) : sprintf("%4d", n - 5))' > "$odd/insertions.pdb"
pdb foldD1.pdb 'put(23, sprintf("%4d", n - 60)); move(31, 7)' > "$odd/negative_numbers.pdb"
pdb foldD1.pdb 'put(23, sprintf("%4d", 900 - n)); move(39, 7)' > "$odd/falling_numbers.pdb"
pdb foldD1.pdb 'put(23, sprintf("%4d", (9950 + n) % 10000)); move(47, 7)' > "$odd/numbers_wrap.pdb"
pdb foldE1.pdb 'put(23, "   7")' > "$odd/one_number.pdb"
pdb foldE1.pdb 'if (n > 30 && n < 40) next' > "$odd/gap.pdb"
pdb foldE4.pdb 'if (n % 9 == 0 && a == "O " || n % 13 == 0 && a == "CA" || n % 17 == 0 && a == "N ") next' > "$odd/lacks_atoms.pdb"
pdb foldE4.pdb 'if (n > 20 && n < 30) { put(17, "A"); print; put(17, "B"); move(31, 0.7) }' > "$odd/two_places.pdb"
pdb foldE4.pdb 'if (n > 20 && n < 30) put(17, "B"); move(31, 3)' > "$odd/place_b_only.pdb"
pdb foldE4.pdb 'if (n % 10 == 0) print; move(39, 0.2)' > "$odd/atoms_twice.pdb"
pdb foldF1.pdb 'r = substr($0, 18, 3); if (r == "MET" || r == "SER" || r == "PRO") { put(18, r == "MET" ? "MSE" : r == "SER" ? "SEP" : "HYP"); put(1, "HETATM") }' > "$odd/modified.pdb"
pdb foldF1.pdb 'if (n % 5 == 0) put(18, "UNK"); if (n % 11 == 0) put(18, "XYZ"); move(31, 2)' > "$odd/unknown_residues.pdb"
pdb foldF1.pdb 'if (substr($0, 18, 3) == "LYS") put(18, "LYSH"); put(22, " "); move(39, 2)' > "$odd/four_letters.pdb"
pdb foldF4.pdb '$0 = substr($0, 1, 66)' > "$odd/no_elements.pdb"
pdb foldF4.pdb 'if (a == "CB") { print; put(14, "HB"); put(78, "H"); move(31, 1) }' > "$odd/hydrogens.pdb"
pdb foldF4.pdb 'move(31, 9000); move(39, -900)' > "$odd/far_away.pdb"
pdb foldB4.pdb 'if (n > 40) move(31, 3500)' > "$odd/wide_span.pdb"
pdb foldB4.pdb 'put(31, sprintf("%8.3f", 50 - substr($0, 31, 8)))' > "$odd/mirror.pdb"
pdb foldA2.pdb 'put(61, sprintf("%6.2f", substr($0, 61, 6) / 100))' > "$odd/model_0_to_1.pdb"
pdb foldB2.pdb 'put(61, " 35.00")' > "$odd/model_all_low.pdb"
pdb foldC2.pdb 'if (n > 30 && n < 75) put(61, " 41.00")' > "$odd/model_low_middle.pdb"
pdb foldD2.pdb 'if (n == 20) put(61, " none ")' > "$odd/model_b_text.pdb"
pdb foldE2.pdb 'move(31, 1)' > "$odd/AF-Q00001-F1-model_v4.pdb"
pdb foldA1.pdb 'if (n > 10) next' > "$odd/ten_residues.pdb"
{ echo "HEADER    TEST                                    01-JAN-00   1ABC"; cat "$c/foldA4.pdb"; } > "$odd/pdb1abc.ent"
{ atoms "$c/foldA1.pdb"; echo TER; pdb foldC1.pdb 'put(22, "B"); move(31, 90)'; } > "$odd/two_chains.pdb"
{ atoms "$c/foldA4.pdb"; echo TER; pdb foldC4.pdb 'move(31, 90)'; } > "$odd/one_letter_twice.pdb"
{ echo "MODEL        1"; atoms "$c/foldB4.pdb"; echo ENDMDL; echo "MODEL        2"; atoms "$c/foldC4.pdb"; echo ENDMDL; } > "$odd/models.pdb"
{ cat "$c/foldD4.pdb"; atoms "$c/foldE4.pdb"; } > "$odd/after_end.pdb"
{ atoms "$c/foldC1.pdb"
  echo "HETATM 9001 CA    CA A 600       5.000   5.000   5.000  1.00 30.00          CA"
  echo "HETATM 9002  O   HOH A 601       9.000   5.000   5.000  1.00 30.00           O"
  echo "HETATM 9003  CA  HEM A 602       9.000   9.000   5.000  1.00 30.00           C"
  echo "ATOM   9004  P    DA B   1       1.000   9.000   9.000  1.00 30.00           P"; echo END; } > "$odd/ligands.pdb"
{ printf '\357\273\277'; cat "$c/foldE1.pdb"; } > "$odd/byte_order_mark.pdb"
cp "$c/foldF1.pdb" "$odd/with blank.pdb"; cp "$c/foldF1.pdb" "$odd/UPPER.PDB"; cp "$c/foldF1.pdb" "$odd/is_pdb.cif"; cp "$c/foldF3.cif" "$odd/is_cif.pdb"
cp "$c/foldF4.pdb" "$odd/not_packed.pdb.gz"; gzip -c "$c/foldD4.pdb" > "$odd/packed.pdb"
{ head -n 200 "$c/foldD1.pdb" | gzip; tail -n +201 "$c/foldD1.pdb" | gzip; } > "$odd/two_members.pdb.gz"

cif foldA3.cif 'gsub(/ /, "\t")' > "$odd/tabs.cif"
cif foldA3.cif '$4 = "\"" $4 "\""; $8 = sprintf("%.3f", $8 + 1)' > "$odd/quoted.cif"
cif foldB3.cif '$6 = $6 "\n"' > "$odd/wrapped.cif"
cif foldB3.cif 'if (NR % 7 == 0) $0 = $0 " # remark\n# line"; sub(/^/, "  ")' > "$odd/remarks.cif"
cif foldC3.cif '$8 = sprintf("%.5e", $8); $9 = sprintf("%+.3f", $9); $10 = $10 "5"' > "$odd/exponents.cif"
cif foldC3.cif '$6 = $7 < 50 ? "LONGNAME" : "c"' > "$odd/long_chain_name.cif"
cif foldD3.cif '$7 += 123456' > "$odd/big_numbers.cif"
cif foldD3.cif '$8 = sprintf("%.3f", $8 + 20000)' > "$odd/farther_away.cif"
cif foldE3.cif 'if ($5 == "LEU") $5 = "A1LEU"' > "$odd/long_residue_name.cif"
cif foldE3.cif '$11 = "?"' > "$odd/no_b.cif"
sed -e 's/_atom_site.Cartn/_ATOM_SITE.CARTN/' -e 's/loop_/LOOP_/' -e 's/data_/DATA_/' "$c/foldF3.cif" > "$odd/capitals.cif"
{ printf 'data_first\n_entry.id first\n#\n'; cat "$c/foldE3.cif" "$c/foldF3.cif"; } > "$odd/three_blocks.cif"
{ printf 'data_text\n_struct.title\n;A title\nloop_\n_atom_site.fake\ndata_x\n;\n'; tail -n +2 "$c/foldA3.cif"; } > "$odd/text_field.cif"

: > "$bad/empty.pdb"; gzip -c "$bad/empty.pdb" > "$bad/empty.pdb.gz"; echo TER > "$bad/only_ter.pdb"; mkdir -p "$bad/folder.pdb"; ln -s nowhere "$bad/broken_link.pdb"
gzip -c "$c/foldA1.pdb" | head -c 3000 > "$bad/cut.pdb.gz"; gzip -c "$c/foldA1.pdb" | head -c 5 > "$bad/cut_head.pdb.gz"
gzip -c "$c/foldA1.pdb" | gzip > "$bad/packed_twice.pdb.gz"
head -c 5000 "$c/foldA1.pdb" > "$bad/cut_in_a_line.pdb"; head -c 5000 "$c/foldA3.cif" > "$bad/cut_in_a_row.cif"; head -n 13 "$c/foldA3.cif" > "$bad/no_rows.cif"
tr A '\000' < "$c/foldA1.pdb" > "$bad/zero_bytes.pdb"; tr C '\377' < "$c/foldA1.pdb" > "$bad/high_bytes.pdb"; tr -d '\n' < "$c/foldA1.pdb" > "$bad/one_line.pdb"
pdb foldA1.pdb 'if (n > 9) next' > "$bad/nine_residues.pdb"
pdb foldA1.pdb 'if (a != "CA") next' > "$bad/only_ca.pdb"
pdb foldA1.pdb 'if (n == 30) put(31, "     nan")' > "$bad/not_a_number.pdb"
pdb foldA1.pdb 'if (n == 30) put(39, "********")' > "$bad/stars.pdb"
pdb foldA1.pdb 'put(31, "   1.000   2.000   3.000")' > "$bad/one_point.pdb"
pdb foldA1.pdb 'put(31, sprintf("%8.3f   0.000   0.000", NR * 0.9))' > "$bad/a_line.pdb"
pdb foldA1.pdb 'put(21, "/.")' > "$bad/slash_as_chain.pdb"
pdb foldA1.pdb 'put(22, "\""); put(27, n % 2 ? "\047" : ";")' > "$bad/quotes.pdb"
pdb foldA1.pdb 'if (n % 3 == 0) put(18, "   "); if (n % 7 == 0) put(13, "    ")' > "$bad/blank_names.pdb"
cif foldA3.cif '$6 = "../../x"' > "$bad/path_as_chain.cif"
cif foldA3.cif 'if ($7 == 20) $5 = "loop_"; if ($7 == 40) $5 = "data_x"' > "$bad/keywords.cif"
cif foldA3.cif 'if (NR == 100) $5 = "\"" $5' > "$bad/open_quote.cif"
cif foldA3.cif 'if (NR == 100) $0 = ";" $0' > "$bad/open_text.cif"
cif foldA3.cif 'if (NR == 100) $0 = $0 " more"' > "$bad/extra_value.cif"
cif foldA3.cif 'if (NR == 100) $8 = "inf"; if (NR == 200) $9 = "1e400"' > "$bad/endless.cif"
cif foldA3.cif '$7 = "9999999999999999999" $7' > "$bad/huge_numbers.cif"
cif foldA3.cif 'if (NR == 100) { w = "X"; for (k = 0; k < 17; k++) w = w w; $4 = w }' > "$bad/long_word.cif"
grep -v Cartn_x "$c/foldA3.cif" > "$bad/lacks_x.cif"

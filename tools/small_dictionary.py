#!/usr/bin/env python3
# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""small_dictionary.py mmcif_pdbx.dic OUT.dic

Writes a small copy of the wwPDB's PDBx/mmCIF dictionary for mkdssp's option --mmcif-dictionary.
mkdssp parses the dictionary at every start, which takes longer than its work on one chain.
The copy keeps the categories that mkdssp reads or writes for a file of backbone atoms, the
categories that these link to, and the value types they use. Descriptions and examples are left out.
"""
import re
import sys

CATEGORIES = set("""entry audit_conform entity entity_poly entity_poly_seq struct_asym pdbx_poly_seq_scheme chem_comp
atom_type atom_site struct_conf struct_conf_type software struct_conn struct_conn_type struct_sheet struct_sheet_range
struct_sheet_order pdbx_struct_sheet_hbond struct_mon_prot_cis cell symmetry pdbx_nonpoly_scheme pdbx_entity_nonpoly
pdbx_branch_scheme atom_sites atom_site_anisotrop struct exptl database_2 pdbx_database_status struct_keywords""".split())
# The value types that mkdssp's own dictionary, dssp-extension.dic, takes from this one.
DSSP_TYPES = set("code float int text ucode".split())
# The kinds of statement that are kept, and the items of prose within them that are not.
STATEMENTS = set("""_datablock _dictionary _item_type_list _pdbx_item_linked_group _pdbx_item_linked_group_list _category
_category_key _item _item_type _item_enumeration _item_default _item_linked _item_range _pdbx_item _pdbx_item_enumeration
_pdbx_item_range _item_type_conditions""".split())
PROSE = set("""_category.description _item_enumeration.detail _item_type_list.detail _pdbx_item_enumeration.detail
_datablock.description _item.description""".split())
# Items whose value names a category or an item. A row that names a dropped category is dropped.
NAMING = set("""_item.name _item_linked.child_name _item_linked.parent_name _pdbx_item_linked_group_list.child_name
_pdbx_item_linked_group_list.parent_name _pdbx_item_linked_group.category_id _item_type.name _item_enumeration.name
_pdbx_item.name _item_default.name _item_range.name _pdbx_item_enumeration.name _pdbx_item_range.name""".split())
WORD = re.compile(r"""#.*|'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")


def tokens(text):
    """Yields (kind, text); the kind is name, keyword or value."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            end = i + 1
            while not lines[end].startswith(";"):
                end += 1
            yield "value", "\n" + "\n".join(lines[i:end]) + "\n;\n"
            line, i = lines[end][1:], end
        for word in WORD.findall(line):
            if word[0] == "#":
                break
            yield "name" if word[0] == "_" else "keyword" if word == "loop_" or word.startswith(("save_", "data_")) else "value", word
        i += 1


def parse(text):
    """Returns the data_ line and the frames (name, statements). A statement is (is_loop, names, rows)."""
    head, frames, found, i = "", [("", [])], list(tokens(text)), 0
    while i < len(found):
        kind, word = found[i]
        i += 1
        if kind == "name":
            frames[-1][1].append((False, [word], [[found[i][1]]]))
            i += 1
        elif word == "loop_":
            names, values = [], []
            while found[i][0] == "name":
                names.append(found[i][1])
                i += 1
            while i < len(found) and found[i][0] == "value":
                values.append(found[i][1])
                i += 1
            frames[-1][1].append((True, names, [values[k:k + len(names)] for k in range(0, len(values), len(names))]))
        elif word.startswith("data_"):
            head = word
        elif word != "save_":
            frames.append((word[5:], []))
    return head, frames


def bare(value):
    return value.strip("'\"")


def category(value):
    return bare(value).lstrip("_").split(".")[0].lower()


def links(frames):
    """Yields (child category, parent category)."""
    for _, statements in frames:
        single = {names[0]: rows[0][0] for is_loop, names, rows in statements if not is_loop}
        tables = [(names, rows) for is_loop, names, rows in statements if is_loop] + [(list(single), [list(single.values())])]
        for names, rows in tables:
            for child, parent in (("_item_linked.child_name", "_item_linked.parent_name"),
                                  ("_pdbx_item_linked_group_list.child_category_id", "_pdbx_item_linked_group_list.parent_category_id")):
                if child in names:
                    yield from ((category(r[names.index(child)]), category(r[names.index(parent)])) for r in rows)


def main(source, target):
    with open(source) as f:
        head, frames = parse(f.read())
    kept, pairs = set(CATEGORIES), list(links(frames))
    while more := {parent for child, parent in pairs if child in kept} - kept:
        kept |= more
    frames = [(name, statements) for name, statements in frames if not name or category(name) in kept]
    types = DSSP_TYPES | {bare(r[names.index("_item_type.code")]) for _, statements in frames
                          for _, names, rows in statements if "_item_type.code" in names for r in rows}
    with open(target, "w") as out:
        out.write(head + "\n")
        for name, statements in frames:
            if name:
                out.write("save_" + name + "\n")
            dead_link = any(not is_loop and names[0].startswith("_item_linked.") and category(rows[0][0]) not in kept
                            for is_loop, names, rows in statements)
            for is_loop, names, rows in statements:
                kind = names[0].split(".")[0]
                columns = [k for k, item in enumerate(names) if item not in PROSE]
                if kind not in STATEMENTS or not columns:
                    continue
                if not is_loop:
                    if not (dead_link and kind == "_item_linked"):
                        out.write(names[0] + " " + rows[0][0] + "\n")
                    continue
                rows = [r for r in rows if all(category(r[k]) in kept for k in columns if names[k] in NAMING)]
                if kind == "_item_type_list":
                    rows = [r for r in rows if bare(r[0]) in types]
                if rows:
                    out.write("loop_\n" + "".join(names[k] + "\n" for k in columns))
                    out.writelines(" ".join(r[k] for k in columns).replace("\n ", "\n").lstrip(" ") + "\n" for r in rows)
            if name:
                out.write("save_\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])

#!/usr/bin/env python3
"""Negative controls, through Rattle itself, for what this folder adds to the proved crate and for the theorem that decoding
and verifying are the same. mutate.py CRATE OUT writes a copy with one thing broken to OUT/NN. 00 has nothing broken."""
import pathlib, shutil, sys

LIB, PLANS, WHOLE = "src/lib.rt", "specs/Plans.antt", "proofs/Whole.antt"
LENGTHS = "    if !are_lengths(to.len(), packed.len(), input.len(), panels, columns, groups) {\n        return false;\n    }\n"
MUTATIONS = [
    ("nothing (this one has to pass)", LIB, "", "", 0),
    ("add_product: no length is checked", LIB, LENGTHS + "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, choice);", "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, choice);", 1),
    ("add_product: true though nothing is added", LIB, "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, choice);\n    true", "    true", 1),
    ("are_lengths: the length of the inputs isn't compared", LIB, " && columns.checked_mul(input_row) == Some(input)\n", "\n", 1),
    ("are_packed: the length of the blocks isn't compared", LIB, " || panels.checked_mul(of_blocks) != Some(blocks.len())", "", 1),
    ("are_packed: true without a look", LIB, "    are_packed_avx512(blocks, packed, panels, groups)\n}", "    true\n}", 1),
    ("are_right_sums: the first column isn't looked at", LIB, "    let mut column = 0;\n    while column < columns {\n        if !are_sums(input, input_row, column, groups) {\n            return false;\n        }\n        column += 1;\n    }\n    true\n}\n\n/// The product of PTQ1_0", "    let mut column = 1;\n    while column < columns {\n        if !are_sums(input, input_row, column, groups) {\n            return false;\n        }\n        column += 1;\n    }\n    true\n}\n\n/// The product of PTQ1_0", 1),
    ("are_right_sums: every look is at the first column", LIB, "        if !are_sums(input, input_row, column, groups) {\n            return false;\n        }\n        column += 1;\n    }\n    true\n}\n\n/// The product of PTQ1_0", "        if !are_sums(input, input_row, 0, groups) {\n            return false;\n        }\n        column += 1;\n    }\n    true\n}\n\n/// The product of PTQ1_0", 1),
    ("multiply_checked: the packed weights aren't compared", LIB, " || !are_packed(blocks, packed, panels, groups) {", " {", 1),
    ("Tables::new: the tables aren't filled", LIB, "        fill_tables(&mut words);\n        Tables", "        Tables", 1),
    ("add_prompt_product: true though nothing is added", LIB, "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, Choice { main: kernel, narrow: kernel, run: 4, together: 1 });\n", "", 1),
    ("add_prompt_product: only 16 of a batch's tokens are read", LIB, "panels, columns, groups, groups * 40, Choice { main: kernel", "panels, 16, groups, groups * 40, Choice { main: kernel", 1),
    ("add_prompt_product: a batch of 20 counts as one of 24", LIB, "    if columns != 16 && columns != 24 {", "    if columns != 16 && columns != 24 && columns != 20 {", 1),
    ("add_prompt_product: no length is checked", LIB, LENGTHS + "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, Choice {", "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, Choice {", 1),
    ("add_prompt_product: some records of the last panels are left out", LIB, "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, groups, groups * 40, Choice {", "    add_panels_avx512(to, packed, input, &tables.words, panels, columns, if groups > 0 { groups - 1 } else { groups }, groups * 40, Choice {", 1),
    ("reading a prompt is decoding: also for another row", WHOLE, "≡ get_or new' (place avx512 1 panel 0 row) 0\nprompt_is_decode", "≡ get_or new' (place avx512 1 panel 0 0) 0\nprompt_is_decode", 1),
    ("dispatch: a kernel for four columns runs where three are wanted", LIB, "9 if columns == 4", "9 if columns == 3", 1),
    ("dispatch: the new kernel for five columns runs where six are wanted", LIB, "13 if columns == 5", "13 if columns == 6", 1),
    ("the new kernel for seven columns has the code of the one for six", LIB, "{ body (by_digits 7 1 true 1920) }", "{ body (by_digits 6 1 true 1920) }", 1),
    ("schedule: every column takes the first column's input", PLANS, "        read_input input_at column step\n", "        read_input input_at 0 step\n", 1),
    ("decode is verify: also if the inputs' scales differ", WHOLE, "group < groups → word < 40\n        → get_or input (column * input_row + (group * 40 + word)) 0 ≡ get_or input' (column'", "group < groups → word < 36\n        → get_or input (column * input_row + (group * 40 + word)) 0 ≡ get_or input' (column'", 1),
    ("decode is verify: also for another row", WHOLE, "≡ get_or new' (place tier columns' panel column' row) 0\ndecode_is_verify", "≡ get_or new' (place tier columns' panel column' 0) 0\ndecode_is_verify", 1),
]
crate, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
wrong = 0
for number, (name, file, old, new, times) in enumerate(MUTATIONS):
    folder = out / f"{number:02}"
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(crate, folder)
    text = (folder / file).read_text()
    if old and text.count(old) != times:
        wrong += 1
        print(f"{name}: the text to change occurs {text.count(old)} times")
    if old:
        (folder / file).write_text(text.replace(old, new))
    print(f"{number:02} {name}")
raise SystemExit(1 if wrong else 0)

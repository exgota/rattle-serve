#!/usr/bin/env python3
"""Negative controls, through Rattle itself: mutate.py CRATE OUT writes a copy of a proved crate with one thing broken to
OUT/NN. 00 has nothing broken. For `proved_ptq1` they break the contracts of its products and the theorem that decoding and
verifying are the same, and for `chat_protocol` the proof that it never panics. Six of the nine there would let a request
cause a panic. In 04, 08 and 09 none can, since the code around the changed line rules it out. Rattle refuses those because
the proof it finds by itself no longer goes through, so they show what the proof depends on, and not a bug that it caught."""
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
HTTP, JSON, RESPONSE = "src/http.rt", "src/json.rt", "src/response.rt"
PROTOCOL = [
    ("nothing (this one has to pass)", HTTP, "", "", 0),
    ("read_head: a header without a colon is read past its end", HTTP, "while colon < line.len() && line[colon] != 58 {", "while line[colon] != 58 {", 1),
    ("read_head: any byte counts as a digit of Content-Length", HTTP, "if byte < 48 || byte > 57 {", "if byte > 57 {", 1),
    ("is_bearer: the byte after the right one of the key is compared", HTTP, "byte ^ key[index]", "byte ^ key[index + 1]", 1),
    ("Chunks::read: the size of a chunk grows by plain arithmetic (no request overflows it, with 8 digits at most)", HTTP, "size.saturating_mul(16).saturating_add(value as usize)", "size * 16 + value as usize", 1),
    ("Reader::peek: the end of the body isn't noticed", JSON, "self.bytes.get(self.at).copied().unwrap_or(0)", "self.bytes[self.at]", 1),
    ("Reader::string: any code is the first half of a pair", JSON, "if code >= 0xd800 && code < 0xdc00 {", "if code < 0xdc00 {", 1),
    ("Reader::string: any code is the second half of a pair", JSON, "if low < 0xdc00 || low >= 0xe000 {", "if low >= 0xe000 {", 1),
    ("hexadecimal: the upper half of a byte isn't cut off (no request overflows it, since quote only gives it bytes under 32)", RESPONSE, "let digit = half % 16;", "let digit = half;", 1),
    ("digits: the loop has no check for room (no number overflows it, since a u64 has 20 digits at most)", RESPONSE, "while at > 0 && at <= 20 {", "while at <= 20 {", 1),
]
crate, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
wrong = 0
for number, (name, file, old, new, times) in enumerate(PROTOCOL if crate.name == "chat_protocol" else MUTATIONS):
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

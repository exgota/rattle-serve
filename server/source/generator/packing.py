"""Crates that pack one row of a file's block into a resident record, with the proof that nothing is lost.

The contract of `pack` uses the same `code` and `byte_of` as the kernels' specifications (record.py), so it says that
every code and every small integer that a kernel reads from the record is the one that the file holds. The other rows
of the record stay as they were, so 16 calls fill it."""
from record import LANES, NIBBLES, PAIRS, Q4, Q6, specification
from schedule import GROUPS, QUADS

TWOS = 0x03030303
BYTES = (1, 256, 65536, 16777216)


def digits(value, radix, below=1):
    """The binary32-sized word whose bytes keep `radix` values of `value`, in arithmetic."""
    parts = []
    for byte in BYTES:
        place = byte * below
        shifted = value if place == 1 else f"{value} / {place}"
        parts.append(f"{shifted} % {radix}" + ("" if place == 1 else f" * {place}"))
    return " + ".join(parts)


def layout(record):
    """Lines of 16 words: [codes, high bits, small integers, scales], and the size of a block."""
    return (32, 48, 52, 53, 210) if record.six else (32, 32, 36, 38, 144)


def specification_text(record):
    nibble_end, pair_end, rate_end, lines, size = layout(record)
    shared = specification(record)
    shared = shared[:shared.index("-- The multiplier (kind 0) or the bias (kind 1) of row `lane` in group g.")]
    names = ["bit_and"] + (["bit_or"] if record.six else [])
    text = [f"-- Packing of one row of a {'K6' if record.six else 'K4'} block of 256 weights.",
            f"from Prim.Native.Nat use {', '.join(names)}, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌",
            "from native.Bool use eqb, ltb", "from native.List use get_or, length",
            "from std.Bool use cond", "from std.List use List", "from std.Path use ◌≡◌", ""]
    text += ["-- ---- What a kernel reads from a record", ""] + shared
    text += ["-- ---- What the file says", "",
             "-- Four bytes of a block.", "abbrev pub file_word : List ℕ → (at : ℕ) → ℕ", "file_word block at =",
             "    get_or block at 0 + get_or block (at + 1) 0 * 256 + get_or block (at + 2) 0 * 65536",
             "    + get_or block (at + 3) 0 * 16777216", ""]
    if record.six:
        text += ["-- Four codes in a row, one in each byte: 4 bits from the first 128 bytes, 2 bits from the next 64.",
                 "abbrev pub low_shifted : List ℕ → (g quad : ℕ) → ℕ", "low_shifted block g quad =",
                 "    let word = file_word block (g / 4 * 64 + g % 2 * 32 + quad * 4) in",
                 "    cond (ltb (g % 4) 2) word (word / 16)", "",
                 "abbrev pub file_low : List ℕ → (g quad : ℕ) → ℕ",
                 f"file_low block g quad = bit_and (low_shifted block g quad) {NIBBLES}", "",
                 "abbrev pub high_shifted : List ℕ → (g quad : ℕ) → ℕ", "high_shifted block g quad =",
                 "    let word = file_word block (128 + g / 4 * 32 + quad * 4) in",
                 "    cond (eqb (g % 4) 0) word (cond (eqb (g % 4) 1) (word / 4)",
                 "      (cond (eqb (g % 4) 2) (word / 16) (word / 64)))", "",
                 "abbrev pub file_high : List ℕ → (g quad : ℕ) → ℕ",
                 f"file_high block g quad = bit_and (high_shifted block g quad) {TWOS}", "",
                 "abbrev pub file_code : List ℕ → (g quad : ℕ) → ℕ",
                 "file_code block g quad = file_low block g quad + file_high block g quad * 16", "",
                 "-- The multiplier of each half of a group, plus 128.",
                 "abbrev pub file_rate : List ℕ → (g kind : ℕ) → ℕ",
                 "file_rate block g kind = (get_or block (192 + g * 2 + kind) 0 + 128) % 256", ""]
        low = "file_low"
    else:
        text += ["-- Four codes in a row, one in each byte. Two groups share 32 bytes.",
                 "abbrev pub low_shifted : List ℕ → (g quad : ℕ) → ℕ", "low_shifted block g quad =",
                 "    let word = file_word block (16 + g / 2 * 32 + quad * 4) in",
                 "    cond (eqb (g % 2) 0) word (word / 16)", "",
                 "abbrev pub file_code : List ℕ → (g quad : ℕ) → ℕ",
                 f"file_code block g quad = bit_and (low_shifted block g quad) {NIBBLES}", "",
                 "-- The multiplier (kind 0) or the bias (kind 1) of a group: 6 bits, of which groups 4 to 7 have",
                 "-- the high two on top of those of groups 0 to 3.",
                 "abbrev pub file_rate : List ℕ → (g kind : ℕ) → ℕ", "file_rate block g kind =",
                 "    let pair = get_or block (8 + g) 0 in",
                 "    cond (ltb g 4) (get_or block (4 + kind * 4 + g) 0 % 64)",
                 "      (cond (eqb kind 0) (pair % 16) (pair / 16 % 16) + get_or block (kind * 4 + g) 0 / 64 % 4 * 16)", ""]
        low = "file_code"
    text += ["-- ---- The packed words", "",
             "unfoldable pub nibble_line : List ℕ → (line : ℕ) → ℕ",
             f"nibble_line block line = {low} block (line / 4) (line % 4) + {low} block (line / 4) (line % 4 + 4) * 16", ""]
    if record.six:
        text += ["unfoldable pub pair_line : List ℕ → (line : ℕ) → ℕ", "pair_line block line =",
                 "    file_high block (line / 2) (line % 2) + file_high block (line / 2) (line % 2 + 2) * 4",
                 "    + file_high block (line / 2) (line % 2 + 4) * 16 + file_high block (line / 2) (line % 2 + 6) * 64", ""]
    text += ["unfoldable pub rate_line : List ℕ → (line : ℕ) → ℕ", "rate_line block line =",
             "    file_rate block (line % 2 * 4) (line / 2) + file_rate block (line % 2 * 4 + 1) (line / 2) * 256",
             "    + file_rate block (line % 2 * 4 + 2) (line / 2) * 65536",
             "    + file_rate block (line % 2 * 4 + 3) (line / 2) * 16777216", "",
             "-- The word of one row in a line of 16 words.",
             "abbrev pub packed_word : List ℕ → (scale second_scale line : ℕ) → ℕ",
             "packed_word block scale second_scale line =",
             f"    cond (ltb line {nibble_end}) (nibble_line block line)"]
    if record.six:
        text += [f"      (cond (ltb line {pair_end}) (pair_line block (line - {nibble_end}))"]
    text += [f"      (cond (ltb line {rate_end}) (rate_line block (line - {pair_end}))",
             f"        (cond (eqb line {rate_end}) scale second_scale))" + (")" if record.six else ""), ""]
    text += ["-- ---- What packing promises", "",
             "abbrev pub word_at : List ℕ → ℕ → ℕ", "word_at packed at = get_or packed at 0", "",
             "-- Every code that a kernel reads from row `lane` is the file's.",
             "abbrev pub HoldsCodes : (packed block : List ℕ) → (lane : ℕ) → Type 0", "HoldsCodes packed block lane =",
             f"    (g quad : ℕ) → g < {GROUPS} → quad < {QUADS} → code packed g quad lane ≡ file_code block g quad", "",
             "-- And so is every small integer.",
             "abbrev pub HoldsRates : (packed block : List ℕ) → (lane : ℕ) → Type 0", "HoldsRates packed block lane =",
             f"    (g kind : ℕ) → g < {GROUPS} → kind < 2",
             f"    → byte_of (word_at packed ({record.rates_at} + kind * 32 + g / 4 * 16 + lane)) g ≡ file_rate block g kind", "",
             "abbrev pub KeepsOthers : (before after : List ℕ) → (lane : ℕ) → Type 0", "KeepsOthers before after lane =",
             f"    (i : ℕ) → i < {record.words} → ¬ (i % {LANES} ≡ lane) → word_at after i ≡ word_at before i", ""]
    return "\n".join(text)


def source_text(record):
    nibble_end, pair_end, rate_end, lines, size = layout(record)
    name, words = ("pack_q6", 848) if record.six else ("pack_q4", 608)
    scales = ("    ensures scale { specs.word_at record.new (832 + lane) ≡ scale }\n" if record.six else
              "    ensures scale { specs.word_at record.new (576 + lane) ≡ scale }\n"
              "    ensures second_scale { specs.word_at record.new (592 + lane) ≡ second_scale }\n")
    second = "" if record.six else "second_scale: u32, "
    second_name = "" if record.six else "second_scale, "
    second_value = "scale" if record.six else "second_scale"
    if record.six:
        low = """    let at = g / 4 * 64 + g % 2 * 32 + quad * 4;
    let word = file_word(block, at);
    let shifted = if g % 4 < 2 { word } else { word / 16 };"""
        low_name, rate = "file_low", """    let byte = block[192 + g * 2 + kind];
    byte.wrapping_add(128) as u32"""
        pairs = f"""
#[total]
#[inline(always)]
fn file_high(block: &[u8], g: usize, quad: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (g < {GROUPS}) × (quad < {QUADS}) }}
    ensures {{ result ≡ specs.file_high block.now g quad }}
{{
    let at = 128 + g / 4 * 32 + quad * 4;
    let word = file_word(block, at);
    let part = g % 4;
    let shifted = if part == 0 {{ word }} else if part == 1 {{ word / 4 }} else if part == 2 {{ word / 16 }} else {{ word / 64 }};
    shifted & {TWOS}
}}

#[total]
#[inline(always)]
fn pair_line(block: &[u8], line: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (line < 16) }}
    ensures {{ result ≡ specs.pair_line block.now line }}
{{
    let g = line / 2;
    let quad = line % 2;
    let first = file_high(block, g, quad);
    let second = file_high(block, g, quad + 2);
    let third = file_high(block, g, quad + 4);
    let fourth = file_high(block, g, quad + 6);
    first + second * 4 + third * 16 + fourth * 64
}}
"""
        pair_case = f"else if line < {pair_end} {{ pair_line(block, line - {nibble_end}) }} "
    else:
        low = """    let at = 16 + g / 2 * 32 + quad * 4;
    let word = file_word(block, at);
    let shifted = if g % 2 == 0 { word } else { word / 16 };"""
        low_name, rate = "file_code", """    if g < 4 { return (block[4 + kind * 4 + g] % 64) as u32; }
    let pair = block[8 + g];
    let low = if kind == 0 { pair % 16 } else { pair / 16 };
    let high = block[kind * 4 + g] / 64 * 16;
    low as u32 + high as u32"""
        pairs, pair_case = "", ""
    return f"""#![never_panics]
#![targets("x86_64-linux")]

// Written by the kernel generator (packing.py). Edit the generator, not this file.

/// Writes row `lane` of a record of 16 rows from the row's block in the file. `scale`{'' if record.six else ' and `second_scale`'} are the
/// bits of the block's scale{'' if record.six else 's'}. All codes and small integers that a kernel reads from the row are the file's.
#[total]
pub fn pack(record: &mut [u32], block: &[u8], scale: u32, {second}lane: usize)
    requires {{ (length record.old ≡ {words}) × (length block.now ≡ {size}) × (lane < {LANES}) }}
    ensures codes {{ specs.HoldsCodes record.new block.now lane }}
    ensures rates {{ specs.HoldsRates record.new block.now lane }}
{scales}    ensures others {{ specs.KeepsOthers record.old record.new lane }}
    ensures size {{ length record.new ≡ {words} }}
{{
    let mut line = 0usize;
    while line < {lines} {{
        let word = packed_word(block, scale, {second_name}line);
        record[line * {LANES} + lane] = word;
        line += 1;
    }}
}}

#[total]
#[inline(always)]
fn packed_word(block: &[u8], scale: u32, {second}line: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (line < {lines}) }}
    ensures {{ result ≡ specs.packed_word block.now scale {second_value} line }}
{{
    if line < {nibble_end} {{ nibble_line(block, line) }} {pair_case}else if line < {rate_end} {{ rate_line(block, line - {pair_end}) }} {'' if record.six else f'else if line == {rate_end} {{ scale }} '}else {{ {second_value} }}
}}

#[total]
#[inline(always)]
fn nibble_line(block: &[u8], line: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (line < 32) }}
    ensures {{ result ≡ specs.nibble_line block.now line }}
{{
    let g = line / 4;
    let quad = line % 4;
    let low = {low_name}(block, g, quad);
    let high = {low_name}(block, g, quad + 4);
    low + high * 16
}}

#[total]
#[inline(always)]
fn {low_name}(block: &[u8], g: usize, quad: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (g < {GROUPS}) × (quad < {QUADS}) }}
    ensures {{ result ≡ specs.{low_name} block.now g quad }}
{{
{low}
    shifted & {NIBBLES}
}}
{pairs}
#[total]
#[inline(always)]
fn rate_line(block: &[u8], line: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (line < 4) }}
    ensures {{ result ≡ specs.rate_line block.now line }}
{{
    let kind = line / 2;
    let g = line % 2 * 4;
    let first = file_rate(block, g, kind);
    let second = file_rate(block, g + 1, kind);
    let third = file_rate(block, g + 2, kind);
    let fourth = file_rate(block, g + 3, kind);
    first + second * 256 + third * 65536 + fourth * 16777216
}}

#[total]
#[inline(always)]
fn file_rate(block: &[u8], g: usize, kind: usize) -> u32
    requires {{ (length block.now ≡ {size}) × (g < {GROUPS}) × (kind < 2) }}
    ensures value {{ result ≡ specs.file_rate block.now g kind }}
    ensures small {{ result < 256 }}
{{
{rate}
}}

#[total]
#[inline(always)]
fn file_word(block: &[u8], at: usize) -> u32
    requires {{ at + 4 ≤ length block.now }}
    ensures {{ result ≡ specs.file_word block.now at }}
{{
    block[at] as u32 + block[at + 1] as u32 * 256 + block[at + 2] as u32 * 65536 + block[at + 3] as u32 * 16777216
}}
"""


def invariants_text(record):
    name, words = ("pack_q6", 848) if record.six else ("pack_q4", 608)
    lines = layout(record)[3]
    second = "now.args.scale" if record.six else "now.args.second_scale"
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use ℕ, ◌%◌, ◌-◌, ◌/◌, ◌<◌, ◌≤◌
from Rattle.{name}.crate.given use pack-given
from Rattle.{name}.specs use packed_word
from native.List use get_or, length
from std.Path use ◌≡◌

abbrev pub pack {{𝓁}} : pack-given {{𝓁, _}}
pack = record {{
  loop-line = λ now.
      let old = now.args.record.old in
      (now.record.new ≡ now.args.record.new)
      × (length now.record.old ≡ {words})
      × ((i : ℕ)
          → i / {LANES} < now.line
          → i % {LANES} ≡ now.args.lane
          → get_or now.record.old i 0 ≡ packed_word now.args.block.now now.args.scale {second} (i / {LANES}))
      × ((i : ℕ) → i < {words} → ¬ (i % {LANES} ≡ now.args.lane) → get_or now.record.old i 0 ≡ get_or old i 0);
  loop-line-measure = λ now. {lines} - now.line;
}}
"""


DIGITS = """-- What the masks keep of a word, in arithmetic, and that packed parts come out again.
mod Digits where
from Prim.Native.Nat use bit_and, bit_or, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌
from native.Bits use
    bit_and-div-two-pow, bit_and-mod-two-pow, bit_and-two-pow-sub-one, bit_and-zero, bit_and_assoc, bit_and_left_comm,
    bit_or-eq-add
from native.Nat use div-add-mod'
from std.Path use ap, ap₂, refl, sym, ◌∙◌, ◌≡◌

-- A mask works on the lowest byte and on the rest apart.
byte_step : (a m b : ℕ) → b < 256 → bit_and a (m * 256 + b) ≡ bit_and (a / 256) m * 256 + bit_and (a % 256) b
byte_step a m b small =
    sym (div-add-mod' (bit_and a (m * 256 + b)) (2 ^ 8))
    ∙ ap₂ (λ (x y : ℕ). x * 256 + y)
        (bit_and-div-two-pow 8 a (m * 256 + b) ∙ ap (bit_and (a / 256)) (omega small))
        (bit_and-mod-two-pow 8 a (m * 256 + b) ∙ ap (bit_and (a % 256)) (omega small))

abbrev pub bytes4 : (a b c d : ℕ) → ℕ
bytes4 a b c d = ((d * 256 + c) * 256 + b) * 256 + a

four_steps : (x b : ℕ) → b < 256
    → bit_and x (((b * 256 + b) * 256 + b) * 256 + b)
      ≡ bytes4 (bit_and (x % 256) b) (bit_and (x / 256 % 256) b) (bit_and (x / 256 / 256 % 256) b) (bit_and (x / 256 / 256 / 256) b)
four_steps x b small =
    byte_step x ((b * 256 + b) * 256 + b) b small
    ∙ ap (λ (t : ℕ). t * 256 + bit_and (x % 256) b) (
        byte_step (x / 256) (b * 256 + b) b small
        ∙ ap (λ (t : ℕ). t * 256 + bit_and (x / 256 % 256) b) (byte_step (x / 256 / 256) b b small))

-- The low four bits of each byte.
pub nibbles_are : (x : ℕ)
    → bit_and x 252645135 ≡ bytes4 (x % 16) (x / 256 % 16) (x / 256 / 256 % 16) (x / 256 / 256 / 256 % 16)
nibbles_are x =
    let low = bit_and-two-pow-sub-one 4 in
    let kept : (y : ℕ) → bit_and (y % 256) 15 ≡ y % 16 = λ y. low (y % 256) ∙ omega in
    four_steps x 15 omega
    ∙ λ i. bytes4 (kept x i) (kept (x / 256) i) (kept (x / 256 / 256) i) (low (x / 256 / 256 / 256) i)

-- The low two bits of each byte.
pub pairs_are : (x : ℕ)
    → bit_and x 50529027 ≡ bytes4 (x % 4) (x / 256 % 4) (x / 256 / 256 % 4) (x / 256 / 256 / 256 % 4)
pairs_are x =
    let low = bit_and-two-pow-sub-one 2 in
    let kept : (y : ℕ) → bit_and (y % 256) 3 ≡ y % 4 = λ y. low (y % 256) ∙ omega in
    four_steps x 3 omega
    ∙ λ i. bytes4 (kept x i) (kept (x / 256) i) (kept (x / 256 / 256) i) (low (x / 256 / 256 / 256) i)

-- Bits 4 and 5 of each byte.
pub middle_are : (x : ℕ)
    → bit_and x 808464432
      ≡ bytes4 (x / 16 % 4 * 16) (x / 256 / 16 % 4 * 16) (x / 256 / 256 / 16 % 4 * 16) (x / 256 / 256 / 256 / 16 % 4 * 16)
middle_are x =
    let nibble : (y : ℕ) → bit_and y 48 ≡ y / 16 % 4 * 16 = λ y.
      sym (div-add-mod' (bit_and y 48) (2 ^ 4))
      ∙ ap₂ (λ (a b : ℕ). a * 16 + b)
          (bit_and-div-two-pow 4 y 48 ∙ bit_and-two-pow-sub-one 2 (y / 16))
          (bit_and-mod-two-pow 4 y 48 ∙ bit_and-zero (y % 16))
      ∙ omega in
    let kept : (y : ℕ) → bit_and (y % 256) 48 ≡ y / 16 % 4 * 16 = λ y. nibble (y % 256) ∙ omega in
    four_steps x 48 omega
    ∙ λ i. bytes4 (kept x i) (kept (x / 256) i) (kept (x / 256 / 256) i) (nibble (x / 256 / 256 / 256) i)

-- Two words of nibbles in one.
pub low_nibbles : (a b : ℕ)
    → bit_and (bit_and a 252645135 + bit_and b 252645135 * 16) 252645135 % 4294967296 ≡ bit_and a 252645135
low_nibbles a b =
    omega (nibbles_are a, nibbles_are b, nibbles_are (bit_and a 252645135 + bit_and b 252645135 * 16))

pub high_nibbles : (a b : ℕ)
    → bit_and ((bit_and a 252645135 + bit_and b 252645135 * 16) / 16 % 4294967296) 252645135 % 4294967296
      ≡ bit_and b 252645135
high_nibbles a b =
    omega
      (nibbles_are a, nibbles_are b,
        nibbles_are ((bit_and a 252645135 + bit_and b 252645135 * 16) / 16 % 4294967296))

-- Four words of bit pairs in one: `pair_n` is the word whose pairs have the weight 4 ^ n.
abbrev pub pairs4 : (a b c d : ℕ) → ℕ
pairs4 a b c d = bit_and a 50529027 + bit_and b 50529027 * 4 + bit_and c 50529027 * 16 + bit_and d 50529027 * 64

pub pair_0 : (a b c d : ℕ) → bit_and (pairs4 a b c d * 16 % 4294967296) 808464432 ≡ bit_and a 50529027 * 16
pair_0 a b c d =
    omega (pairs_are a, pairs_are b, pairs_are c, pairs_are d, middle_are (pairs4 a b c d * 16 % 4294967296))

pub pair_1 : (a b c d : ℕ)
    → bit_and (pairs4 a b c d / 4 % 4294967296 * 16 % 4294967296) 808464432 ≡ bit_and b 50529027 * 16
pair_1 a b c d =
    omega
      (pairs_are a, pairs_are b, pairs_are c, pairs_are d,
        middle_are (pairs4 a b c d / 4 % 4294967296 * 16 % 4294967296))

pub pair_2 : (a b c d : ℕ)
    → bit_and (pairs4 a b c d / 16 % 4294967296 * 16 % 4294967296) 808464432 ≡ bit_and c 50529027 * 16
pair_2 a b c d =
    omega
      (pairs_are a, pairs_are b, pairs_are c, pairs_are d,
        middle_are (pairs4 a b c d / 16 % 4294967296 * 16 % 4294967296))

pub pair_3 : (a b c d : ℕ)
    → bit_and (pairs4 a b c d / 64 % 4294967296 * 16 % 4294967296) 808464432 ≡ bit_and d 50529027 * 16
pair_3 a b c d =
    omega
      (pairs_are a, pairs_are b, pairs_are c, pairs_are d,
        middle_are (pairs4 a b c d / 64 % 4294967296 * 16 % 4294967296))

-- Nibbles and the two bits above them don't meet.
pub joined : (a y : ℕ)
    → bit_or (bit_and a 252645135) (bit_and y 808464432) ≡ bit_and a 252645135 + bit_and y 808464432
joined a y =
    bit_or-eq-add _ _ (
      bit_and_assoc a 252645135 (bit_and y 808464432)
      ∙ ap (bit_and a) (bit_and_left_comm 252645135 y 808464432 ∙ bit_and-zero y)
      ∙ bit_and-zero a)
"""


SIX_CODES = """-- And so do its two high bits.
pair_held : (block : List ℕ) (g quad word : ℕ) → quad < 8
    → word ≡ file_high block g (quad % 2) + file_high block g (quad % 2 + 2) * 4
        + file_high block g (quad % 2 + 4) * 16 + file_high block g (quad % 2 + 6) * 64
    → bit_and (pair_shifted word quad * 16 % 4294967296) 808464432 ≡ file_high block g quad * 16
pair_held block g quad word small is =
    let x = λ (i : ℕ). high_shifted block g (quad % 2 + i) in
    let wanted = bit_and (pair_shifted word quad * 16 % 4294967296) 808464432 ≡ file_high block g quad * 16 in
    elim (ltb quad 2) as (λ b. ltb quad 2 ≡ b → wanted) [
      | true ↦ λ yes.
          let same : quad % 2 + 0 ≡ quad = grind_qf only (small, yes) in
          grind_qf only (yes, is, same, pair_0 (x 0) (x 2) (x 4) (x 6))
      | false ↦ λ no. elim (ltb quad 4) as (λ b. ltb quad 4 ≡ b → wanted) [
          | true ↦ λ yes.
              let same : quad % 2 + 2 ≡ quad = grind_qf only (small, no, yes) in
              grind_qf only (no, yes, is, same, pair_1 (x 0) (x 2) (x 4) (x 6))
          | false ↦ λ no'. elim (ltb quad 6) as (λ b. ltb quad 6 ≡ b → wanted) [
              | true ↦ λ yes.
                  let same : quad % 2 + 4 ≡ quad = grind_qf only (small, no', yes) in
                  grind_qf only (no, no', yes, is, same, pair_2 (x 0) (x 2) (x 4) (x 6))
              | false ↦ λ no''.
                  let same : quad % 2 + 6 ≡ quad = grind_qf only (small, no'') in
                  grind_qf only (no, no', no'', is, same, pair_3 (x 0) (x 2) (x 4) (x 6))
            ]
            refl
        ]
        refl
    ]
    refl

pub pack-returns-clause-codes {𝓁} : needs.pack-returns-clause-codes-goal {𝓁}
unfolding nibble_line pair_line
pack-returns-clause-codes known g quad g_small quad_small =
    let block = known.args.block.now in
    let lane = known.args.lane in
    let packed = known.args.record.new in
    let (_, _, done, _) = known.loop-line.invariant in
    let at = g * 64 + quad % 4 * 16 + lane in
    let line : at / 16 ≡ g * 4 + quad % 4 = omega known.requires in
    let word : get_or packed at 0 ≡ file_low block g (quad % 4) + file_low block g (quad % 4 + 4) * 16 =
      grind (done at (omega (known.requires, known.loop-line-test, g_small)) (omega known.requires), line, known.end-record) in
    let high_at = 512 + g * 32 + quad % 2 * 16 + lane in
    let high_line : high_at / 16 ≡ 32 + g * 2 + quad % 2 = omega known.requires in
    let high_word :
        get_or packed high_at 0
          ≡ file_high block g (quad % 2) + file_high block g (quad % 2 + 2) * 4
            + file_high block g (quad % 2 + 4) * 16 + file_high block g (quad % 2 + 6) * 64 =
      grind
        (done high_at (omega (known.requires, known.loop-line-test, g_small)) (omega known.requires), high_line,
          known.end-record) in
    let low = code_held block g quad _ quad_small word in
    let moved = pair_shifted (get_or packed high_at 0) quad * 16 % 4294967296 in
    let high : bit_and moved 808464432 ≡ file_high block g quad * 16 = pair_held block g quad _ quad_small high_word in
    let four = nibbles_are (low_shifted block g quad) in
    let two = pairs_are (high_shifted block g quad) in
    let small : file_high block g quad * 16 % 4294967296 ≡ file_high block g quad * 16 = omega two in
    let small_sum : file_code block g quad % 4294967296 ≡ file_code block g quad = omega (four, two) in
    ap₂ (λ (a b : ℕ). bit_or a (b % 4294967296) % 4294967296) low high
    ∙ ap (λ (b : ℕ). bit_or (file_low block g quad) b % 4294967296) (small ∙ sym high)
    ∙ ap (λ (n : ℕ). n % 4294967296) (joined (low_shifted block g quad) moved ∙ ap (λ (b : ℕ). file_low block g quad + b) high)
    ∙ small_sum

"""


def proofs_text(record):
    name, words = ("pack_q6", 848) if record.six else ("pack_q4", 608)
    nibble_end, pair_end, rate_end, lines, size = layout(record)
    low = "file_low" if record.six else "file_code"
    second = "known.args.scale" if record.six else "known.args.second_scale"
    names = (["file_code", "file_high", "high_bits", "high_shifted", "pair_line", "pair_shifted"] if record.six else []) + [
        "byte_of", "byte_shifted", "code", low, "file_rate", "low_bits", "low_shifted", "nibble_line", "packed_word", "rate_line"]
    codes = f"""pub pack-returns-clause-codes {{𝓁}} : needs.pack-returns-clause-codes-goal {{𝓁}}
unfolding nibble_line
pack-returns-clause-codes known g quad g_small quad_small =
    let block = known.args.block.now in
    let lane = known.args.lane in
    let (_, _, done, _) = known.loop-line.invariant in
    let at = g * 64 + quad % 4 * 16 + lane in
    let line : at / 16 ≡ g * 4 + quad % 4 = omega known.requires in
    let word : get_or known.args.record.new at 0 ≡ {low} block g (quad % 4) + {low} block g (quad % 4 + 4) * 16 =
      grind (done at (omega (known.requires, known.loop-line-test, g_small)) (omega known.requires), line, known.end-record) in
    code_held block g quad _ quad_small word

"""
    more_lines = """pub file_rate-returns-then-g-lt4 {𝓁} : needs.file_rate-returns-then-g-lt4-goal {𝓁}
file_rate-returns-then-g-lt4 known = grind (get_elem?-eq-get_or {A = ℕ} _ 0)

"""
    natives, paths = "ℕ", "ap"
    if record.six:
        natives, paths, codes = "bit_and, bit_or, ℕ", "ap, ap₂", SIX_CODES
        more_lines = """pub pair_line-returns {𝓁} : needs.pair_line-returns-goal {𝓁}
unfolding pair_line
pair_line-returns known = grind

"""
    text = f"""from RattleGenerated.Prelude use ThisTarget
mod proofs ⦃this_target : ThisTarget⦄ where
mod Digits
pub from Rattle.core.specs.Lemmas.Auto use auto as default_tactic

from Prim.Native.Nat use {natives}, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌≤◌
use Rattle.{name}.crate.needs as needs
from Rattle.{name}.crate.proofs.Digits use {"high_nibbles, joined, low_nibbles, nibbles_are, pair_0, pair_1, pair_2, pair_3, pairs_are" if record.six else "high_nibbles, low_nibbles"}
from Rattle.{name}.specs use {", ".join(sorted(names))}
from native.Bits use bit_and-two-pow-sub-one
from native.Bool use ltb
from native.List use get_elem?-eq-get_or, get_or, get_or-set-ne, get_or-set_same, length-set
from std.Bool use false, true
from std.List use List
from std.Path use {paths}, refl, sym, ◌∙◌, ◌≡◌

pub file_word-returns {{𝓁}} : needs.file_word-returns-goal {{𝓁}}
file_word-returns known = grind (get_elem?-eq-get_or {{A = ℕ}} _ 0)

pub nibble_line-returns {{𝓁}} : needs.nibble_line-returns-goal {{𝓁}}
unfolding nibble_line
nibble_line-returns known = grind

pub rate_line-returns {{𝓁}} : needs.rate_line-returns-goal {{𝓁}}
unfolding rate_line
rate_line-returns known = grind

{more_lines}pub file_rate-returns {{𝓁}} : needs.file_rate-returns-goal {{𝓁}}
file_rate-returns known = grind (get_elem?-eq-get_or {{A = ℕ}} _ 0)

pub pack-loop-line-preserved {{𝓁}} : needs.pack-loop-line-preserved-goal {{𝓁}}
pack-loop-line-preserved known =
    let (same_end, long, done, others) = known.loop-line.invariant in
    (same_end,
      length-set _ _ _ ∙ long,
      λ i is_done is_lane. grind (get_or-set-ne, get_or-set_same),
      λ i inside is_other. grind get_or-set-ne)

-- A code comes out of the word that it was packed into.
code_held : (block : List ℕ) (g quad word : ℕ) → quad < 8
    → word ≡ {low} block g (quad % 4) + {low} block g (quad % 4 + 4) * 16
    → low_bits word quad ≡ {low} block g quad
code_held block g quad word small is =
    let shifted = low_shifted block g in
    elim (ltb quad 4) as (λ b. ltb quad 4 ≡ b → low_bits word quad ≡ {low} block g quad) [
      | true ↦ λ first.
          let same : quad % 4 ≡ quad = grind_qf only (small, first) in
          grind_qf only (first, is, same, low_nibbles (shifted (quad % 4)) (shifted (quad % 4 + 4)))
      | false ↦ λ last.
          let same : quad % 4 + 4 ≡ quad = grind_qf only (small, last) in
          grind_qf only (last, is, same, high_nibbles (shifted (quad % 4)) (shifted (quad % 4 + 4)))
    ]
    refl

{codes}-- And so does a small integer.
byte_held : (r : ℕ → ℕ) → ((i : ℕ) → r i < 256) → (g : ℕ)
    → byte_of (r 0 + r 1 * 256 + r 2 * 65536 + r 3 * 16777216) g ≡ r (g % 4)
byte_held r bound g =
    let word = r 0 + r 1 * 256 + r 2 * 65536 + r 3 * 16777216 in
    let low : byte_of word g ≡ byte_shifted word g % 256 % 4294967296 =
      ap (λ (n : ℕ). n % 4294967296) (bit_and-two-pow-sub-one 8 (byte_shifted word g)) in
    grind (low, bound 0, bound 1, bound 2, bound 3)

rate_bound : (block : List ℕ) (g kind : ℕ) → file_rate block g kind < 256
rate_bound block g kind = grind

pub pack-returns-clause-rates {{𝓁}} : needs.pack-returns-clause-rates-goal {{𝓁}}
unfolding rate_line
pack-returns-clause-rates known g kind g_small kind_small =
    let block = known.args.block.now in
    let lane = known.args.lane in
    let (_, _, done, _) = known.loop-line.invariant in
    let at = {record.rates_at} + kind * 32 + g / 4 * 16 + lane in
    let line : at / 16 ≡ {pair_end} + kind * 2 + g / 4 = omega known.requires in
    let r = λ (i : ℕ). file_rate block (g / 4 * 4 + i) kind in
    let word : get_or known.args.record.new at 0 ≡ r 0 + r 1 * 256 + r 2 * 65536 + r 3 * 16777216 =
      grind
        (done at (omega (known.requires, known.loop-line-test, g_small, kind_small)) (omega known.requires), line,
          known.end-record) in
    let same : g / 4 * 4 + g % 4 ≡ g = omega in
    ap (λ (n : ℕ). byte_of n g) word
    ∙ byte_held r (λ i. rate_bound block (g / 4 * 4 + i) kind) g
    ∙ ap (λ (n : ℕ). file_rate block n kind) same
"""
    return text


BUILD = """load("//bazel:rules.bzl", "rattle_library")
rattle_library(
    name = "{name}",
    processor = "x86-64-v4+vbmi2+vnni+vpopcntdq",
    visibility = ["{visibility}"],
    deps = ["//library/std"],
)
"""

PACKERS = {"pack_q4": Q4, "pack_q6": Q6}


def files(name, visibility):
    record = PACKERS[name]
    return {"src/lib.rt": source_text(record), "specs/Lib.antt": specification_text(record),
            "proofs/Lib.antt": proofs_text(record), "proofs/Digits.antt": DIGITS,
            "proofs/Invariants.antt": invariants_text(record),
            "BUILD.bazel": BUILD.format(name=name, visibility=visibility)}

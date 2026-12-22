"""The Rattle side of a kernel: its package, specification and reference body."""
import re
from schedule import GROUPS, QUADS, tile_blocks

IMPORTS = """from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌
from RattleAssembly.Floats use first_nan, from_integer, fused, of_float, on_floats, product, roles231, value
from RattleAssembly.Operands use sign_extended, width32
from RattleAssembly.State use size32, size8
from RattleAssembly.Wide use byte_products
from RattleIeee.Bits use to_bits
from RattleIeee.Float use binary32, is_nan
from native.List use get_or, length
from std.Bool use Bool
from std.List use List, [], ◌∷◌
from std.Path use ◌≡◌
"""

# One word of each sum, as x86-64 computes it.
WORDS = """
abbrev pub extended : ℕ → ℕ
extended = sign_extended size8 size32

abbrev pub is_nan_f32 : ℕ → Bool
is_nan_f32 a = is_nan (value width32 a)

abbrev pub quiet_bits : ℕ → ℕ
quiet_bits a = to_bits binary32 (first_nan [ value width32 a ]) % 4294967296

abbrev pub add_word : ℕ → ℕ → ℕ → ℕ
add_word sum a b = (sum + byte_products a b) % 4294967296

unfoldable pub cvt32 : ℕ → ℕ
cvt32 a = of_float from_integer width32 a % 4294967296

unfoldable pub mul32 : ℕ → ℕ → ℕ
mul32 a b = on_floats product width32 0 a b % 4294967296

unfoldable pub fma32 : ℕ → ℕ → ℕ → ℕ
fma32 old a b = on_floats (fused false false roles231) width32 old a b % 4294967296
"""


def sum_term(tile, half, group="g", position="p", row="r", quads=None):
    """The integer sum of one half of a group, in the specification's words."""
    t = tile
    quads = t.quads_per_half if quads is None else quads
    start = "0" if t.halves == 1 else (
        f"(get_or input ({group} * {t.group_input} + {(QUADS + half) * t.positions} + {position}) 0)")
    skipped = half * t.quads_per_half
    return (f"dot weights input ({group} * {t.group_weights} + {skipped * t.rows} + {row}) "
            f"({group} * {t.group_input} + {skipped * t.positions} + {position}) {start} {quads}")


def specification(tile):
    t = tile
    totals = QUADS * t.positions
    scales = (QUADS + t.halves) * t.positions
    lines = [f"-- {t.name}: {t.positions} positions by {t.rows} rows over one section of 256 weights.",
             IMPORTS + "from std.Bool use false", WORDS,
             "-- `quads` 4-byte words of one row's codes against as many of one position's inputs.",
             "unfoldable pub dot : List ℕ → List ℕ → (w x start quads : ℕ) → ℕ",
             "dot weights input w x start zero = start",
             "dot weights input w x start (suc q) =",
             f"    add_word (dot weights input w x start q) (get_or weights (w + q * {t.rows}) 0)"
             f" (get_or input (x + q * {t.positions}) 0)", "",
             "-- s + scale * (sum * multiplier + other * bias), with one rounding for each operation.",
             "unfoldable pub group_value : List ℕ → List ℕ → (g p r s : ℕ) → ℕ",
             "group_value weights input g p r s ="]
    other = (f"get_or input (g * {t.group_input} + {totals} + p) 0" if t.halves == 1
             else f"cvt32 ({sum_term(t, 1)})")
    lines += [f"    let total = {sum_term(t, 0)} in",
              f"    let bias = mul32 ({other}) (get_or weights (g * {t.group_weights} + {t.group_codes + t.rows} + r) 0) in",
              f"    let value = fma32 bias (cvt32 total) (get_or weights (g * {t.group_weights} + {t.group_codes} + r) 0) in",
              f"    fma32 s (get_or input (g * {t.group_input} + {scales} + p) 0) value", "",
              "unfoldable pub sums : List ℕ → List ℕ → List ℕ → (groups p r : ℕ) → ℕ",
              f"sums to weights input zero p r = get_or to (p * {t.rows} + r) 0",
              "sums to weights input (suc g) p r = group_value weights input g p r (sums to weights input g p r)",
              "", "abbrev pub tile_out : List ℕ → List ℕ → List ℕ → ℕ → ℕ",
              f"tile_out to weights input i = sums to weights input {GROUPS} (i / {t.rows}) (i % {t.rows})", "",
              "abbrev pub IsTiled : List ℕ → List ℕ → List ℕ → List ℕ → Type 0",
              "IsTiled to weights input result =",
              "    (i : ℕ) → i < length to → get_or result i 0 ≡ tile_out to weights input i", ""]
    for number, block in enumerate(b for b in tile_blocks(t) if b.label):
        lines += [f"abbrev pub {block.label} : ℕ", f"{block.label} = {number}"]
    return "\n".join(lines) + "\n"


def lengths(tile):
    return tile.output_words, GROUPS * tile.group_weights, GROUPS * tile.group_input


ARITHMETIC = open(__file__.replace("specification.py", "arithmetic.rt")).read()


def source(tile):
    t = tile
    blocks = tile_blocks(t)
    labels = [b.label for b in blocks if b.label]
    used = set()
    code = []
    for block in blocks:
        if block.label:
            code.append(f"label {block.label}")
        code += block.instructions
    for line in code:
        used |= set(re.findall(r"[a-z][a-z0-9_]*", line)) - set(labels)
    used = sorted(used - {"x00010001"}) + ["machine_code"]
    to, weights, inputs = lengths(t)
    totals, scales = QUADS * t.positions, (QUADS + t.halves) * t.positions
    body = []
    for half in range(t.halves):
        name = "total" if half == 0 else "other"
        start = "0u32" if t.halves == 1 else f"input[g * {t.group_input} + {(QUADS + half) * t.positions} + p]"
        skipped = half * t.quads_per_half
        body += [f"    let w_{name} = g * {t.group_weights} + {skipped * t.rows} + r;",
                 f"    let x_{name} = g * {t.group_input} + {skipped * t.positions} + p;",
                 f"    let mut {name} = {start};"]
        body += [f"    {name} = accumulate({name}, weights[w_{name} + {q} * {t.rows}], input[x_{name} + {q} * {t.positions}]);"
                 for q in range(t.quads_per_half)]
    other = f"input[g * {t.group_input} + {totals} + p]" if t.halves == 1 else "x86_cvt32(other)"
    body += [f"    let bias = x86_mul32({other}, weights[g * {t.group_weights} + {t.group_codes + t.rows} + r]);",
             f"    let value = x86_fma32(bias, x86_cvt32(total), weights[g * {t.group_weights} + {t.group_codes} + r]);",
             f"    x86_fma32(s, input[g * {t.group_input} + {scales} + p], value)"]
    nl = "\n"
    return f"""#![never_panics]
#![targets("x86_64-linux")]

// Written by the kernel generator from the schedule `{t.name}`. Edit the schedule, not this file.
use std::num::{{MaybeNan, casts::FloatCast}};

ghost {{ from Rattle.{t.name}.specs use {", ".join(labels)} }};
ghost {{ from RattleAssembly.Mnemonics use {", ".join(used)} }};

// {t.positions} positions by {t.rows} rows, over one section of {GROUPS} groups of 32 weights.
// to       [position][row]: running sums, as the bits of an f32
// weights  [group]{{ [quad][row] codes, [row] multipliers, [row] biases }}
// input    [group]{{ [quad][position] bytes, {"[position] totals" if t.halves == 1 else "[half][position] first values"}, [position] scales }}
#[total]
pub asm fn tile(to: &mut [u32], weights: &[u32], input: &[u32])
    requires {{ (length to.old ≡ {to}) × (length weights.now ≡ {weights}) × (length input.now ≡ {inputs}) }}
    ensures {{ specs.IsTiled to.old weights.now input.now to.new }}
    for "{t.tier.processor}" {{
        machine_code [
{("," + nl).join("            " + line for line in code)}
        ]
    }}
{{
    let mut index = 0usize;
    while index < {to} {{
        let p = index / {t.rows};
        let r = index % {t.rows};
        let mut s = to[index];
{nl.join(f"        s = group_step(weights, input, {g}, p, r, s);" for g in range(GROUPS))}
        to[index] = s;
        index += 1;
    }}
}}

#[total]
fn group_step(weights: &[u32], input: &[u32], g: usize, p: usize, r: usize, s: u32) -> u32
    requires {{ (length weights.now ≡ {weights}) × (length input.now ≡ {inputs}) × (g < {GROUPS}) × (p < {t.positions}) × (r < {t.rows}) }}
    ensures {{ result ≡ specs.group_value weights.now input.now g p r s }}
{{
{nl.join(body)}
}}

{ARITHMETIC}"""


def build_file(tile, visibility):
    return f"""load("//bazel:rules.bzl", "rattle_library")
rattle_library(
    name = "{tile.name}",
    tags = ["manual"],
    processor = "{tile.tier.processor}",
    visibility = ["{visibility}"],
    deps = ["//library/std"],
)
"""

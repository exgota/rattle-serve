"""The resident record: 16 rows by 256 weights in one run of memory, without loss.

    Q4_K, 608 words: [group][quad 0..4][lane] nibbles: the low ones belong to quads 0..4, the high
                     ones to quads 4..8;
                     [multiplier, bias][group / 4][lane], one byte for each group;
                     [lane] scales of the multipliers, [lane] scales of the biases.
    Q6_K, 848 words: [group][quad 0..4][lane] low nibbles as above; [group][2][lane] the two high
                     bits of each code, where quad q has bits 2 * (q / 2) of each byte of part q % 2;
                     [first half, second half][group / 4][lane], one byte plus 128 for each group;
                     [lane] scales.

Every kernel that reads a record takes its layout, its specification and its reference code from here.
"""
from dataclasses import dataclass
import re
from schedule import GROUPS, QUADS
from specification import IMPORTS, WORDS

LANES = 16
MODULUS = 4294967296
NIBBLES, PAIRS = 0x0f0f0f0f, 0x30303030


@dataclass(frozen=True)
class Record:
    six: bool

    @property
    def rates_at(self):
        return 768 if self.six else 512

    @property
    def scales_at(self):
        return self.rates_at + 64

    @property
    def words(self):
        return self.scales_at + (LANES if self.six else 2 * LANES)

    def nibble_word(self, group, quad):
        return group * 64 + quad % 4 * LANES

    def pair_word(self, group, quad):
        return 512 + group * 32 + quad % 2 * LANES

    def rate_word(self, group, kind):
        return self.rates_at + kind * 32 + group // 4 * LANES

    def scale_word(self, kind):
        return self.scales_at + (0 if self.six else kind * LANES)


Q4, Q6 = Record(False), Record(True)


def z(n):
    return f"zmm{n}"


def packed_place(word):
    return f"(at rdx {4 * word})"


def load(register, word):
    return f"vmovdqu32 {z(register)} {packed_place(word)}"


def code_instructions(record, group, quad, to, high, mask, pair_mask):
    """The four codes of `quad` in each lane of `to`. `high` is a temporary, only for Q6_K."""
    out = [load(to, record.nibble_word(group, quad))]
    if quad >= 4:
        out.append(f"vpsrld {z(to)} {z(to)} 4")
    out.append(f"vpandd {z(to)} {z(to)} {z(mask)}")
    if record.six:
        out.append(load(high, record.pair_word(group, quad)))
        if quad >= 2:
            out.append(f"vpsrld {z(high)} {z(high)} {quad // 2 * 2}")
        out += [f"vpslld {z(high)} {z(high)} 4", f"vpandd {z(high)} {z(high)} {z(pair_mask)}",
                f"vpord {z(to)} {z(to)} {z(high)}"]
    return out


def rate_instructions(record, group, kind, to, scale, byte_mask, offset):
    """The multiplier (kind 0) or bias (kind 1) of a group in each lane of `to`, as binary32."""
    out = [load(to, record.rate_word(group, kind))]
    if group % 4:
        out.append(f"vpsrld {z(to)} {z(to)} {8 * (group % 4)}")
    out.append(f"vpandd {z(to)} {z(to)} {z(byte_mask)}")
    if record.six:
        out.append(f"vpsubd {z(to)} {z(to)} {z(offset)}")
    return out + [f"vcvtdq2ps {z(to)} {z(to)}", f"vmulps {z(to)} {z(scale)} {z(to)}"]


def specification_imports(floats):
    text = IMPORTS.replace("use suc, zero, ℕ", "use bit_and, bit_or, suc, zero, ℕ").replace("◌+◌,", "◌+◌, ◌-◌,")
    text = text.replace("from std.Bool use Bool", "from native.Bool use eqb, ltb\nfrom std.Bool use Bool, cond, false")
    return text + WORDS[:WORDS.index("abbrev pub add_word")] + WORDS[
        WORDS.index("unfoldable pub cvt32") if floats == "rates" else WORDS.index("abbrev pub add_word"):
        WORDS.index("unfoldable pub fma32") if floats == "rates" else None]


def specification(record):
    """`code` and `rate`: what a record says about one group of one row."""
    lines = ["-- The low four bits of the four codes in a word.",
             "abbrev pub low_bits : (word quad : ℕ) → ℕ", "low_bits word quad =",
             f"    bit_and (cond (ltb quad 4) word (word / 16 % {MODULUS})) {NIBBLES} % {MODULUS}", ""]
    code = "low_bits (get_or packed (g * 64 + quad % 4 * 16 + lane) 0) quad"
    if record.six:
        lines += ["-- The two high bits of the four codes in a word, in place.",
                  "abbrev pub pair_shifted : (word quad : ℕ) → ℕ", "pair_shifted word quad =",
                  f"    cond (ltb quad 2) word (cond (ltb quad 4) (word / 4 % {MODULUS})",
                  f"      (cond (ltb quad 6) (word / 16 % {MODULUS}) (word / 64 % {MODULUS})))", "",
                  "abbrev pub high_bits : (word quad : ℕ) → ℕ", "high_bits word quad =",
                  f"    bit_and (pair_shifted word quad * 16 % {MODULUS}) {PAIRS} % {MODULUS}", ""]
        code = (f"bit_or ({code})\n      (high_bits (get_or packed (512 + g * 32 + quad % 2 * 16 + lane) 0) quad) % {MODULUS}")
    byte = f"((byte + {MODULUS} - 128) % {MODULUS})" if record.six else "byte"
    lines += ["-- Four codes of row `lane`, one in each byte.",
              "abbrev pub code : List ℕ → (g quad lane : ℕ) → ℕ", "code packed g quad lane =", "    " + code, "",
              "-- One byte of a word: the small integer of group g.",
              "abbrev pub byte_shifted : (word g : ℕ) → ℕ", "byte_shifted word g =",
              f"    cond (eqb (g % 4) 0) word (cond (eqb (g % 4) 1) (word / 256 % {MODULUS})",
              f"      (cond (eqb (g % 4) 2) (word / 65536 % {MODULUS}) (word / 16777216 % {MODULUS})))", "",
              "abbrev pub byte_of : (word g : ℕ) → ℕ", f"byte_of word g = bit_and (byte_shifted word g) 255 % {MODULUS}", "",
              "-- The multiplier (kind 0) or the bias (kind 1) of row `lane` in group g.",
              "abbrev pub rate : List ℕ → (g kind lane : ℕ) → ℕ", "rate packed g kind lane =",
              f"    let byte = byte_of (get_or packed ({record.rates_at} + kind * 32 + g / 4 * 16 + lane) 0) g in",
              f"    mul32 (get_or packed ({record.scales_at} + {'' if record.six else 'kind * 16 + '}lane) 0) (cvt32 {byte})", ""]
    return lines


SPECIFICATION_NAMES = ["byte_of", "byte_shifted", "code", "cvt32", "low_bits", "mul32", "rate"]


def specification_names(record):
    return SPECIFICATION_NAMES + (["high_bits", "pair_shifted"] if record.six else [])


def source(record):
    """The same two functions as Rattle code, for the reference bodies."""
    text = f"""#[total]
fn code(packed: &[u32], g: usize, quad: usize, lane: usize) -> u32
    requires {{ (length packed.now ≡ {record.words}) × (g < {GROUPS}) × (quad < {QUADS}) × (lane < {LANES}) }}
    ensures {{ result ≡ specs.code packed.now g quad lane }}
{{
    let word = packed[g * 64 + quad % 4 * 16 + lane];
    let low = (if quad < 4 {{ word }} else {{ word / 16 }}) & {NIBBLES};
"""
    if record.six:
        text += f"""    let pairs = packed[512 + g * 32 + quad % 2 * 16 + lane];
    let shifted = if quad < 2 {{ pairs }} else if quad < 4 {{ pairs / 4 }} else if quad < 6 {{ pairs / 16 }} else {{ pairs / 64 }};
    let high = shifted.wrapping_mul(16) & {PAIRS};
    let whole = low | high;
    whole
}}
"""
    else:
        text += "    low\n}\n"
    return text + f"""
#[total]
fn rate(packed: &[u32], g: usize, kind: usize, lane: usize) -> u32
    requires {{ (length packed.now ≡ {record.words}) × (g < {GROUPS}) × (kind < 2) × (lane < {LANES}) }}
    ensures {{ result ≡ specs.rate packed.now g kind lane }}
{{
    let word = packed[{record.rates_at} + kind * 32 + g / 4 * 16 + lane];
    let part = g % 4;
    let shifted = if part == 0 {{ word }} else if part == 1 {{ word / 256 }} else if part == 2 {{ word / 65536 }} else {{ word / 16777216 }};
    let byte = shifted & 255;
    x86_mul32(packed[{record.scales_at} + {'' if record.six else 'kind * 16 + '}lane], x86_cvt32({'byte.wrapping_sub(128)' if record.six else 'byte'}))
}}
"""


PROOFS = """pub code-returns {𝓁} : needs.code-returns-goal {𝓁}
code-returns known = grind (get_elem?-eq-get_or {A = ℕ} _ 0)

pub rate-returns {𝓁} : needs.rate-returns-goal {𝓁}
rate-returns known = grind (get_elem?-eq-get_or {A = ℕ} _ 0)
"""


def package_source(name, blocks, documentation, function, rest, imports="use std::num::{MaybeNan, casts::FloatCast};"):
    """A crate with one asm function, given its header with contract and its reference body."""
    labels = [b.label for b in blocks if b.label]
    code = [line for b in blocks for line in ([f"label {b.label}"] if b.label else []) + b.instructions]
    used = sorted({w for line in code for w in re.findall(r"[a-z][a-z0-9_]*", line)} - set(labels)) + ["machine_code"]
    joined = ",\n".join("            " + line for line in code)
    header, body = function
    return f"""#![never_panics]
#![targets("x86_64-linux")]

// Written by the kernel generator from the schedule `{name}`. Edit the schedule, not this file.
{imports}

ghost {{ from Rattle.{name}.specs use {", ".join(labels)} }};
ghost {{ from RattleAssembly.Mnemonics use {", ".join(used)} }};

{documentation}
#[total]
{header} {{
        machine_code [
{joined}
        ]
    }}
{body}
{rest}"""

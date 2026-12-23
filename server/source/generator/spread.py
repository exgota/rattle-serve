"""Kernels that spread one resident record into the columns that the 64-row tiles read.

The output has 16 words in every 64: [group][quad 0..8] codes, then the group's multipliers and
biases as binary32 bits. The words between stay as they were, so that four calls fill one section.
"""
from dataclasses import dataclass
import re
import record as layout
from record import LANES, MODULUS, z
from schedule import GROUPS, QUADS, V4, Block

STRIDE = 64
ROWS = QUADS + 2
GROUP_WORDS = ROWS * STRIDE
OUTPUT_WORDS = GROUPS * GROUP_WORDS - STRIDE + LANES    # up to the last word that is written
MASK, PAIR_MASK, BYTE_MASK, OFFSET, FIRST_SCALE, SECOND_SCALE = 31, 30, 27, 26, 29, 28


@dataclass(frozen=True)
class Spread:
    name: str
    record: layout.Record
    tier = V4


def to_word(group, row):
    return group * GROUP_WORDS + row * STRIDE


def constants(s):
    """Register, value in each lane."""
    six = [(PAIR_MASK, layout.PAIRS), (OFFSET, 128)] if s.record.six else []
    return [(MASK, layout.NIBBLES), (BYTE_MASK, 255)] + six


def scales(s):
    return [(FIRST_SCALE, s.record.scale_word(0))] + ([] if s.record.six else [(SECOND_SCALE, s.record.scale_word(1))])


def entry_instructions(s):
    out = []
    for register, value in constants(s):
        out += [f"mov eax (imm {value})", f"vpbroadcastd {z(register)} eax"]
    return out + [layout.load(register, word) for register, word in scales(s)]


def blocks(s):
    out = [Block("", entry_instructions(s))]
    lines = [s.record.words + LANES * n for n in range(s.record.words // LANES)]
    for g in range(GROUPS):
        b = Block(f"group_{g}")
        # The next record of these rows is in the same run of memory.
        b.instructions += [f"prefetcht0 {layout.packed_place(word)}" for word in lines[g::GROUPS]]
        for row in range(ROWS):
            if row < QUADS:
                b.instructions += layout.code_instructions(s.record, g, row, 8, 9, MASK, PAIR_MASK)
            else:
                scale = SECOND_SCALE if row > QUADS and not s.record.six else FIRST_SCALE
                b.instructions += layout.rate_instructions(s.record, g, row - QUADS, 8, scale, BYTE_MASK, OFFSET)
            b.instructions.append(f"vmovdqu32 (at rdi {4 * to_word(g, row)}) {z(8)}")
        out.append(b)
    return out + [Block("finish", ["vzeroupper", "ret"])]


def specification(s):
    lines = [f"-- {s.name}: one record of 16 rows by 256 weights, spread to {LANES} words in every {STRIDE}.",
             layout.specification_imports("rates").replace("suc, zero, ", "").replace("Bool, cond, false", "Bool, cond"),
             *layout.specification(s.record),
             "abbrev pub item : List ℕ → (g row lane : ℕ) → ℕ", "item packed g row lane =",
             "    cond (ltb row 8) (code packed g row lane) (rate packed g (row - 8) lane)", "",
             "-- Word i of the output, where `old` was before.",
             "unfoldable pub spread_word : List ℕ → (i old : ℕ) → ℕ", "spread_word packed i old =",
             f"    cond (ltb (i % {STRIDE}) {LANES})",
             f"      (item packed (i / {GROUP_WORDS}) (i / {STRIDE} % {ROWS}) (i % {STRIDE})) old", "",
             "abbrev pub IsSpread : List ℕ → List ℕ → List ℕ → Type 0", "IsSpread to packed result =",
             "    (i : ℕ) → i < length to → get_or result i 0 ≡ spread_word packed i (get_or to i 0)", ""]
    for number, block in enumerate(b for b in blocks(s) if b.label):
        lines += [f"abbrev pub {block.label} : ℕ", f"{block.label} = {number}"]
    return "\n".join(lines) + "\n"


ARITHMETIC = open(__file__.replace("spread.py", "arithmetic.rt")).read()


def source(s):
    documentation = f"""// Spreads one resident record of 16 rows by 256 weights: {LANES} words in every {STRIDE} of `to` are
// [group][8 codes, multiplier, bias][lane], and the others keep their values."""
    header = f"""pub asm fn spread(to: &mut [u32], packed: &[u32])
    requires {{ (length to.old ≡ {OUTPUT_WORDS}) × (length packed.now ≡ {s.record.words}) }}
    ensures {{ specs.IsSpread to.old packed.now to.new }}
    for "{s.tier.processor}\""""
    body = f"""{{
    let mut index = 0usize;
    while index < {OUTPUT_WORDS} {{
        to[index] = spread_word(packed, index, to[index]);
        index += 1;
    }}
}}
"""
    rest = f"""#[total]
fn spread_word(packed: &[u32], i: usize, old: u32) -> u32
    requires {{ (length packed.now ≡ {s.record.words}) × (i < {OUTPUT_WORDS}) }}
    ensures {{ result ≡ specs.spread_word packed.now i old }}
{{
    let lane = i % {STRIDE};
    if lane >= {LANES} {{ return old; }}
    let g = i / {GROUP_WORDS};
    let row = i / {STRIDE} % {ROWS};
    if row < {QUADS} {{ code(packed, g, row, lane) }} else {{ rate(packed, g, row - {QUADS}, lane) }}
}}
"""
    arithmetic = ARITHMETIC[:ARITHMETIC.index("#[total]\nfn x86_fma32")].rstrip() + "\n"
    return layout.package_source(s.name, blocks(s), documentation, (header, body), f"{rest}\n{layout.source(s.record)}\n{arithmetic}")


def rate_facts(s, g, kind, word_lemma="record_word"):
    scale = SECOND_SCALE if kind and not s.record.six else FIRST_SCALE
    return ([f"m{BYTE_MASK} k is_in", f"d{scale} k is_in"] + ([f"m{OFFSET} k is_in"] if s.record.six else [])
            + [f"{word_lemma} ({s.record.rate_word(g, kind)} + k) omega"])


def code_facts(s, g, quad, word_lemma="record_word"):
    facts = [f"m{MASK} k is_in", f"{word_lemma} ({s.record.nibble_word(g, quad)} + k) omega"]
    if s.record.six:
        facts += [f"m{PAIR_MASK} k is_in", "mod_again", f"{word_lemma} ({s.record.pair_word(g, quad)} + k) omega"]
    return facts


def register_types(s, state="s"):
    """What the registers hold that no block changes."""
    out = [(f"m{r}", f"Lanes ({state}.vector {r}) (λ _. {v})") for r, v in constants(s)]
    return out + [(f"d{r}", f"Lanes ({state}.vector {r}) (λ k. get_or packed ({word} + k) 0)") for r, word in scales(s)]


def proof(s):
    to, words, pad = OUTPUT_WORDS, s.record.words, " " * 12
    labels = ", ".join(b.label for b in blocks(s) if b.label)
    names = " ".join(n for n, _ in register_types(s))
    types = "".join(f"        → {t}\n" for _, t in register_types(s))
    spec_names = sorted(layout.specification_names(s.record) + ["item", "spread_word"])
    out = [f"""-- {s.name}: written by the kernel generator, one lemma for each label of the schedule.
from RattleGenerated.Prelude use ThisTarget
mod Tile {{𝓁}} ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use bit_and, bit_or, suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use
    AreValid, Argument, Implements, passed, shared_slice, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, rax, rdi, rdx, size32
use Rattle.{s.name}.crate.assembly as assembly
from Rattle.{s.name}.specs use {", ".join(spec_names)}, {labels}
from native.Bool use eqb, ltb
from native.List use get_or, length
from native.Nat use mod-lt
from std.Bool use cond, false, true
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

mod_again : (x : ℕ) → x % {MODULUS} % {MODULUS} ≡ x % {MODULUS}
mod_again x = omega

value-lt : (x : ℕ) → x % {MODULUS} < {MODULUS}
value-lt x = mod-lt x omega

abbrev Lanes : ℕ → (ℕ → ℕ) → Type 0
Lanes vector values = (k : ℕ) → k < {LANES} → lane size32 k vector ≡ values k

skips : {{index next : ℕ}} {{before after elements : ℕ → ℕ}}
    → IsFilled index before after elements
    → index ≤ next
    → ((j : ℕ) → index ≤ j → j < next → after j ≡ before j)
    → IsFilled next before after elements
skips {{index = index}} filled order same = record {{
  below = λ j is_in. grind_qf (filled.below j, filled.above j, same j);
  above = λ j is_past. filled.above j omega;
}}

mod _ (to packed : List ℕ) where
  abbrev old : ℕ → ℕ
  old j = get_or to j 0

  abbrev pub wanted : ℕ → ℕ
  wanted j = spread_word packed j (old j)

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size32) to, shared_slice (unsigned size32) packed ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length to) wanted, tt)

  written_at : (g row k i : ℕ) → i ≡ g * {GROUP_WORDS} + row * {STRIDE} + k → row < {ROWS} → k < {LANES}
      → wanted i ≡ item packed g row k
  unfolding spread_word
  written_at g row k i is_at row_fits lane_fits =
      let at_lane : i % {STRIDE} ≡ k = omega in
      let at_group : i / {GROUP_WORDS} ≡ g = omega in
      let at_row : i / {STRIDE} % {ROWS} ≡ row = omega in
      let lane_in : ltb k {LANES} ≡ true = grind_qf in
      rw (at_lane, at_group, at_row, lane_in) refl

  untouched : (j : ℕ) → {LANES} ≤ j % {STRIDE} → wanted j ≡ old j
  unfolding spread_word
  untouched j is_between =
      let out : ltb (j % {STRIDE}) {LANES} ≡ false = grind_qf in
      rw out refl

  record Held (entry : Entry) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at entry)
    registers : (s.general rdi ≡ entry.general rdi) × (s.general rdx ≡ entry.general rdx)
    has_record : (j : ℕ) → c 1 j ≡ get_or packed j 0

  mod _ (valid : AreValid arguments) (entry : Entry)
      (bounds : ((length to ≡ {to}) × (length packed ≡ {words}))
        × entry.general rdi + 4 * length to < 2 ^ 64
        × entry.general rdx + 4 * length packed < 2 ^ 64) where
    abbrev this : Job
    this = job (assembly.spread-body {{𝓁}}).code call none entry

    record_word : (j : ℕ) → j < {words} → get_or packed j 0 % {MODULUS} ≡ get_or packed j 0
    record_word j is_in = grind_qf only (valid.1.0.1 j omega)

    by_finish : (s : Registers) (c : Contents)
        → Held entry s c
        → IsFilled {to} old wanted (c 0)
        → From this finish s c
    by_finish s c now filled =
        let registers = now.registers in
        run (now.kept, tt,
          ((λ j is_in. filled.below j omega ∙ sym (get_or-tabulated _ wanted j is_in)), tt))
"""]
    every = blocks(s)
    for g in reversed(range(GROUPS)):
        block = next(b for b in every if b.label == f"group_{g}")
        opening = accesses(block.instructions)
        filled = "filled"
        for row in range(ROWS):
            at = to_word(g, row)
            facts = code_facts(s, g, row) if row < QUADS else rate_facts(s, g, row - QUADS)
            step = (f"(λ k is_in. simp (lane-joined, now.has_record) (simp ({', '.join(facts)})\n"
                    f"{pad}    (sym (written_at {g} {row} k ({at} + k) omega omega is_in))))")
            filled = f"(fills {{index = {at}}} {{before = old}} {{after = wanted}} {filled}\n{pad}  {step})"
            following = min(to_word(g, row + 1), to)
            filled = f"(skips {{index = {at + LANES}}} {{next = {following}}} {filled}\n{pad}  omega (λ j low high. untouched j omega))"
        goal = f"group_{g + 1}" if g + 1 < GROUPS else "finish"
        carried = names if goal != "finish" else ""
        inner = (f"{pad}by_{goal} _ _\n{pad}  (record {{ kept = now.kept; registers = omega; has_record = now.has_record; }})\n"
                 f"{pad}  {filled}\n{pad}  {carried}")
        out.append(f"""
    by_group_{g} : (s : Registers) (c : Contents)
        → Held entry s c
        → IsFilled {to_word(g, 0)} old wanted (c 0)
{types}        → From this group_{g} s c
    unfolding cvt32 mul32
    by_group_{g} s c now filled {names} =
        let registers = now.registers in
        run (
{chr(10).join("          " + line for line in opening)}
{inner}{")" * (len(opening) + 1)}
""")
    entry_opening = accesses(entry_instructions(s))
    starts = ["(λ k is_in. simp lane-joined refl)" for _ in constants(s)]
    starts += [f"(λ k is_in. simp lane-joined (loaded_word ({word} + k) omega))" for _, word in scales(s)]
    joined = f"\n{pad}".join(starts)
    out.append(f"""
  wanted-lt : AreValid arguments → length to ≡ {to} → (i : ℕ) → i < length to → wanted i < {MODULUS}
  unfolding spread_word cvt32 mul32
  wanted-lt valid same i is_in =
      grind (value-lt, valid.0.1 i omega)

  pub implements :
      AreValid arguments
      → (length to ≡ {to}) × (length packed ≡ {words})
      → Implements (assembly.spread-body {{𝓁}}) arguments none
          λ _ left. (i : ℕ) → i < length to → get_or left.0 i 0 ≡ wanted i
  implements valid same_length = record {{
    result = tt;
    left = (tabulated (length to) wanted, tt);
    is_valid =
        (tt, ((length-tabulated _ _,
          λ i is_in. rw (get_or-tabulated _ wanted i is_in) (wanted-lt valid same_length.0 i is_in)), tt));
    is_allowed = get_or-tabulated _ wanted;
    is_only = λ _ others fit each.
        let same = is_tabulated _ wanted others.0 fit.1.0.0 each in (refl, λ i. (same i, tt));
    computes = begin omega λ entry known.
        let passes = known.passes in
        let loaded_word : (j : ℕ) → j < {words} → get_or packed j 0 % {MODULUS} ≡ get_or packed j 0 =
          λ j is_in. grind_qf only (valid.1.0.1 j omega) in
        {"".join(line + " " for line in entry_opening)}by_group_0 valid entry omega _ _
            (record {{ kept = refl; registers = omega; has_record = λ _. refl; }})
            unfilled
            {joined}{")" * len(entry_opening)};
  }}
""")
    return "".join(out)


AREAS = {"rdi": 0, "rdx": 1, "r8": 2}


def accesses(instructions):
    """`within area index omega (` for each access at a fixed place, in order."""
    out = []
    for line in instructions:
        if (match := re.search(r"\(at (rdi|rdx|r8) (\d+)\)", line)) and "prefetch" not in line:
            out.append(f"within {AREAS[match[1]]} {int(match[2]) // 4} omega (")
    return out


LIBRARY = open(__file__.replace("spread.py", "arithmetic.antt")).read()


def shared_proofs(name, names, last):
    """The header of a proof module and the proofs of the scalar arithmetic up to `last`."""
    header = LIBRARY[:LIBRARY.index("pub tile-asm-by_hand")].replace("KERNEL", name)
    header = header.replace("use cvt32, dot, fma32, group_value, mul32, sums", "use " + ", ".join(sorted(names)))
    header = header.replace("from native.List use", "from native.Bool use eqb, ltb\nfrom native.List use")
    return header, LIBRARY[LIBRARY.index("pub quiet_nan-returns"):LIBRARY.index(last)].rstrip() + "\n"


def library(s):
    header, arithmetic = shared_proofs(s.name, ["code", "cvt32", "mul32", "rate", "spread_word"], "pub x86_fma32-returns")
    return header.rstrip() + f"""

pub spread-asm-by_hand {{𝓁}} : assembly.spread {{𝓁}}
spread-asm-by_hand _ to packed valid same_length =
    Tile.implements {{𝓁}} to.old packed.now valid same_length

pub spread-loop-index-preserved {{𝓁}} : needs.spread-loop-index-preserved-goal {{𝓁}}
spread-loop-index-preserved known =
    let (same_end, done, left) = known.loop-index.invariant in
    (same_end,
      λ i is_done. grind (get_elem?-eq-get_or {{A = ℕ}} _ 0, get_or-set-ne, get_or-set_same),
      λ i is_left is_in. grind get_or-set-ne)

pub spread-returns {{𝓁}} : needs.spread-returns-goal {{𝓁}}
spread-returns known i is_in =
    grind (known.loop-index.invariant.1, known.loop-index.invariant.2, known.end-to)

pub spread_word-returns-then-lane-ge16 {{𝓁}} : needs.spread_word-returns-then-lane-ge16-goal {{𝓁}}
unfolding spread_word
spread_word-returns-then-lane-ge16 known =
    let out : ltb (known.args.i % {STRIDE}) {LANES} ≡ false = grind_qf in
    rw out refl

pub spread_word-returns {{𝓁}} : needs.spread_word-returns-goal {{𝓁}}
unfolding spread_word
spread_word-returns known =
    let inside : ltb (known.args.i % {STRIDE}) {LANES} ≡ true = grind_qf in
    rw inside grind

{layout.PROOFS}
{arithmetic}"""


def invariants(s):
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use ℕ, ◌-◌, ◌<◌, ◌≤◌
from Rattle.{s.name}.crate.given use spread-given
from Rattle.{s.name}.specs use spread_word
from native.List use get_or, length
from std.Path use ◌≡◌

abbrev pub spread {{𝓁}} : spread-given {{𝓁, _}}
spread = record {{
  loop-index = λ now.
      let to = now.args.to.old in
      (now.to.new ≡ now.args.to.new)
      × ((i : ℕ)
          → i < now.index
          → get_or now.to.old i 0 ≡ spread_word now.args.packed.now i (get_or to i 0))
      × ((i : ℕ) → now.index ≤ i → i < length to → get_or now.to.old i 0 ≡ get_or to i 0);
  loop-index-measure = λ now. {OUTPUT_WORDS} - now.index;
}}
"""


SPREADS = {
    "spread_q4": Spread("spread_q4", layout.Q4),
    "spread_q6": Spread("spread_q6", layout.Q6),
}

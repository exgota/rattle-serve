"""Kernels that multiply a few input columns by one resident record, with no buffer between.

    to      [position][lane]    running sums, as binary32 bits
    packed  one record of 16 rows by 256 weights, see record.py
    input   [group]{ [quad][position] bytes, [half][position] first values or [position] totals,
                     [position] scales }, as for the tiles

Every group is written out, so that all places are fixed and the rate bytes need no variable shift.
"""
from dataclasses import dataclass
import record as layout
from record import LANES, MODULUS, z
from schedule import GROUPS, QUADS, V4, Block
from spread import accesses, shared_proofs


@dataclass(frozen=True)
class Direct:
    name: str
    record: layout.Record
    positions: int
    ahead: int = 1          # how many records ahead the prefetches are
    tier = V4

    @property
    def halves(self):
        return 2 if self.record.six else 1

    @property
    def quads_per_half(self):
        return QUADS // self.halves

    @property
    def group_input(self):
        return (QUADS + self.halves + 1) * self.positions

    @property
    def input_words(self):
        return GROUPS * self.group_input

    @property
    def output_words(self):
        return self.positions * LANES

    # Registers: float sums, integer sums, two or three temporaries, then what never changes.
    def total(self, half, position):
        return self.positions * (1 + half) + position

    @property
    def temporary(self):
        return self.positions * (1 + self.halves)

    MASK, BYTE_MASK, FIRST_SCALE, SECOND_SCALE, PAIR_MASK, OFFSET = 31, 30, 29, 28, 28, 27

    def constants(self):
        """Register, value in each lane."""
        six = [(self.PAIR_MASK, layout.PAIRS), (self.OFFSET, 128)] if self.record.six else []
        return [(self.MASK, layout.NIBBLES), (self.BYTE_MASK, 255)] + six

    def scales(self):
        """Register, first word in the record."""
        second = [] if self.record.six else [(self.SECOND_SCALE, self.record.scale_word(1))]
        return [(self.FIRST_SCALE, self.record.scale_word(0))] + second

    def input_word(self, group, row, position):
        return group * self.group_input + row * self.positions + position


def broadcast(register, word):
    return f"vpbroadcastd {z(register)} (at r8 {4 * word})"


def blocks(d):
    n, record, t = d.positions, d.record, d.temporary
    assert t + 3 <= (d.OFFSET if record.six else d.SECOND_SCALE), "too many positions for the registers"
    entry = Block("")
    for register, value in d.constants():
        entry.instructions += [f"mov eax (imm {value})", f"vpbroadcastd {z(register)} eax"]
    entry.instructions += [layout.load(register, word) for register, word in d.scales()]
    entry.instructions += [f"vmovdqu32 {z(p)} (at rdi {4 * LANES * p})" for p in range(n)]
    out = [entry]
    lines = [d.ahead * record.words + LANES * k for k in range(record.words // LANES)]
    for g in range(GROUPS):
        b = Block(f"group_{g}")
        b.instructions += [f"prefetcht0 {layout.packed_place(word)}" for word in lines[g::GROUPS]]
        for half in range(d.halves):
            for p in range(n):
                total = d.total(half, p)
                b.instructions.append(broadcast(total, d.input_word(g, QUADS + half, p)) if record.six
                                      else f"vpxord {z(total)} {z(total)} {z(total)}")
        for quad in range(QUADS):
            b.instructions += layout.code_instructions(record, g, quad, t, t + 1, d.MASK, d.PAIR_MASK)
            for p in range(n):
                b.instructions += [broadcast(t + 1, d.input_word(g, quad, p)),
                                   f"vpdpbusd {z(d.total(quad // d.quads_per_half, p))} {z(t)} {z(t + 1)}"]
        for kind in range(2):
            scale = d.SECOND_SCALE if kind and not record.six else d.FIRST_SCALE
            b.instructions += layout.rate_instructions(record, g, kind, t + kind, scale, d.BYTE_MASK, d.OFFSET)
        for p in range(n):
            total = z(d.total(0, p))
            b.instructions.append(f"vcvtdq2ps {total} {total}")
            other = z(d.total(1, p)) if record.six else z(t + 2)
            b.instructions.append(f"vcvtdq2ps {other} {other}" if record.six else broadcast(t + 2, d.input_word(g, QUADS, p)))
            # value = other * bias + total * multiplier, then sum += scale * value
            b.instructions += [f"vmulps {other} {other} {z(t + 1)}", f"vfmadd231ps {other} {total} {z(t)}",
                               broadcast(d.total(0, p), d.input_word(g, QUADS + d.halves, p)),
                               f"vfmadd231ps {z(p)} {total} {other}"]
        out.append(b)
    return out + [Block("finish", [f"vmovdqu32 (at rdi {4 * LANES * p}) {z(p)}" for p in range(n)] + ["vzeroupper", "ret"])]


def dot(d, half, group="g", position="p", lane="lane", quads=None):
    """One integer sum of a group, in the specification's words."""
    quads = d.quads_per_half if quads is None else quads
    start = f"(get_or input ({group} * {d.group_input} + {(QUADS + half) * d.positions} + {position}) 0)" if d.record.six else "0"
    return f"dot packed input {group} {half * d.quads_per_half} {position} {lane} {start} {quads}"


def specification(d):
    n = d.positions
    other = f"cvt32 ({dot(d, 1)})" if d.record.six else f"get_or input (g * {d.group_input} + {QUADS * n} + p) 0"
    lines = [f"-- {d.name}: {n} positions by one record of 16 rows by 256 weights.",
             layout.specification_imports("all"), *layout.specification(d.record),
             "-- `quads` 4-byte words of codes from quad `first` on, against as many of one position's inputs.",
             "unfoldable pub dot : List ℕ → List ℕ → (g first p lane start quads : ℕ) → ℕ",
             "dot packed input g first p lane start zero = start",
             "dot packed input g first p lane start (suc q) =",
             "    add_word (dot packed input g first p lane start q) (code packed g (first + q) lane)",
             f"      (get_or input (g * {d.group_input} + (first + q) * {n} + p) 0)", "",
             "-- s + scale * (sum * multiplier + other * bias), with one rounding for each operation.",
             "unfoldable pub group_value : List ℕ → List ℕ → (g p lane s : ℕ) → ℕ",
             "group_value packed input g p lane s =",
             f"    let total = {dot(d, 0)} in",
             f"    let bias = mul32 ({other}) (rate packed g 1 lane) in",
             "    let value = fma32 bias (cvt32 total) (rate packed g 0 lane) in",
             f"    fma32 s (get_or input (g * {d.group_input} + {(QUADS + d.halves) * n} + p) 0) value", "",
             "unfoldable pub sums : List ℕ → List ℕ → List ℕ → (groups p lane : ℕ) → ℕ",
             f"sums to packed input zero p lane = get_or to (p * {LANES} + lane) 0",
             "sums to packed input (suc g) p lane = group_value packed input g p lane (sums to packed input g p lane)", "",
             "abbrev pub direct_out : List ℕ → List ℕ → List ℕ → ℕ → ℕ",
             f"direct_out to packed input i = sums to packed input {GROUPS} (i / {LANES}) (i % {LANES})", "",
             "abbrev pub IsProduct : List ℕ → List ℕ → List ℕ → List ℕ → Type 0",
             "IsProduct to packed input result =",
             "    (i : ℕ) → i < length to → get_or result i 0 ≡ direct_out to packed input i", ""]
    for number, block in enumerate(b for b in blocks(d) if b.label):
        lines += [f"abbrev pub {block.label} : ℕ", f"{block.label} = {number}"]
    return "\n".join(lines) + "\n"


ARITHMETIC = open(__file__.replace("direct.py", "arithmetic.rt")).read()


def source(d):
    n = d.positions
    documentation = f"""// {n} positions by one record of 16 rows by 256 weights.
// to      [position][row]: running sums, as the bits of an f32
// packed  see the kernel generator's record.py
// input   [group]{{ [quad][position] bytes, {"[half][position] first values" if d.record.six else "[position] totals"}, [position] scales }}"""
    header = f"""pub asm fn multiply(to: &mut [u32], packed: &[u32], input: &[u32])
    requires {{ (length to.old ≡ {d.output_words}) × (length packed.now ≡ {d.record.words}) × (length input.now ≡ {d.input_words}) }}
    ensures {{ specs.IsProduct to.old packed.now input.now to.new }}
    for "{d.tier.processor}\""""
    steps = "\n".join(f"        s = group_step(packed, input, {g}, p, lane, s);" for g in range(GROUPS))
    body = f"""{{
    let mut index = 0usize;
    while index < {d.output_words} {{
        let p = index / {LANES};
        let lane = index % {LANES};
        let mut s = to[index];
{steps}
        to[index] = s;
        index += 1;
    }}
}}
"""
    lines = []
    for half in range(d.halves):
        name = ("total", "other")[half]
        start = f"input[g * {d.group_input} + {(QUADS + half) * n} + p]" if d.record.six else "0u32"
        lines.append(f"    let mut {name} = {start};")
        first = half * d.quads_per_half
        lines += [f"    {name} = accumulate({name}, code(packed, g, {q}, lane), input[g * {d.group_input} + {q} * {n} + p]);"
                  for q in range(first, first + d.quads_per_half)]
    other = "x86_cvt32(other)" if d.record.six else f"input[g * {d.group_input} + {QUADS * n} + p]"
    lines += [f"    let bias = x86_mul32({other}, rate(packed, g, 1, lane));",
              "    let value = x86_fma32(bias, x86_cvt32(total), rate(packed, g, 0, lane));",
              f"    x86_fma32(s, input[g * {d.group_input} + {(QUADS + d.halves) * n} + p], value)"]
    rest = f"""#[total]
fn group_step(packed: &[u32], input: &[u32], g: usize, p: usize, lane: usize, s: u32) -> u32
    requires {{ (length packed.now ≡ {d.record.words}) × (length input.now ≡ {d.input_words}) × (g < {GROUPS}) × (p < {n}) × (lane < {LANES}) }}
    ensures {{ result ≡ specs.group_value packed.now input.now g p lane s }}
{{
{chr(10).join(lines)}
}}
"""
    return layout.package_source(d.name, blocks(d), documentation, (header, body), f"{rest}\n{layout.source(d.record)}\n{ARITHMETIC}")


def register_types(d, state="s"):
    """What the registers hold that no group changes."""
    out = [(f"m{r}", f"Lanes ({state}.vector {r}) (λ _. {v})") for r, v in d.constants()]
    return out + [(f"d{r}", f"Lanes ({state}.vector {r}) (λ k. get_or packed ({word} + k) 0)") for r, word in d.scales()]


def proof(d):
    n, to, words, inputs, pad = d.positions, d.output_words, d.record.words, d.input_words, " " * 12
    every = blocks(d)
    labels = ", ".join(b.label for b in every if b.label)
    fixed = register_types(d)
    names = " ".join([f"a{p}" for p in range(n)] + [name for name, _ in fixed])
    fixed_types = "".join(f"        → {t}\n" for _, t in fixed)
    spec_names = sorted(layout.specification_names(d.record)
                        + ["add_word", "direct_out", "dot", "fma32", "group_value", "sums"])
    sum_types = lambda g: "".join(f"        → Lanes (s.vector {p}) (λ k. sums to packed input {g} {p} k)\n" for p in range(n))
    held = "(record { kept = now.kept; registers = omega; has_packed = now.has_packed; has_input = now.has_input; has_to = now.has_to; })"
    out = [f"""-- {d.name}: written by the kernel generator, one lemma for each label of the schedule.
from RattleGenerated.Prelude use ThisTarget
mod Tile {{𝓁}} ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use bit_and, bit_or, bit_xor, suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌-◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use
    AreValid, Argument, Implements, passed, shared_slice, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, r8, rax, rdi, rdx, size32
use Rattle.{d.name}.crate.assembly as assembly
from Rattle.{d.name}.specs use {", ".join(spec_names)}, {labels}
from native.Bits use bit_xor_self
from native.Bool use eqb, ltb
from native.List use get_or, length
from native.Nat use mod-lt
from std.Bool use cond, false, true
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

mod_again : (x : ℕ) → x % {MODULUS} % {MODULUS} ≡ x % {MODULUS}
mod_again x = omega

first_word : (x : ℕ) → lane size32 0 x ≡ x % {MODULUS}
first_word x = lane-first size32 0 x omega

value-lt : (x : ℕ) → x % {MODULUS} < {MODULUS}
value-lt x = mod-lt x omega

abbrev Lanes : ℕ → (ℕ → ℕ) → Type 0
Lanes vector values = (k : ℕ) → k < {LANES} → lane size32 k vector ≡ values k

mod _ (to packed input : List ℕ) where
  abbrev old : ℕ → ℕ
  old j = get_or to j 0

  abbrev pub wanted : ℕ → ℕ
  wanted = direct_out to packed input

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size32) to, shared_slice (unsigned size32) packed,
      shared_slice (unsigned size32) input ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length to) wanted, tt)

  wanted_at : (p k i : ℕ) → i ≡ p * {LANES} + k → k < {LANES} → wanted i ≡ sums to packed input {GROUPS} p k
  wanted_at p k i is_at lane_fits =
      let at_lane : i % {LANES} ≡ k = omega in
      let at_position : i / {LANES} ≡ p = omega in
      rw (at_lane, at_position) refl

  record Held (entry : Entry) (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at entry)
    registers :
        (s.general rdi ≡ entry.general rdi)
        × (s.general rdx ≡ entry.general rdx)
        × (s.general r8 ≡ entry.general r8)
    has_packed : (j : ℕ) → c 1 j ≡ get_or packed j 0
    has_input : (j : ℕ) → c 2 j ≡ get_or input j 0
    has_to : (j : ℕ) → c 0 j ≡ get_or to j 0

  mod _ (valid : AreValid arguments) (entry : Entry)
      (bounds : ((length to ≡ {to}) × (length packed ≡ {words}) × (length input ≡ {inputs}))
        × entry.general rdi + 4 * length to < 2 ^ 64
        × entry.general rdx + 4 * length packed < 2 ^ 64
        × entry.general r8 + 4 * length input < 2 ^ 64) where
    abbrev this : Job
    this = job (assembly.multiply-body {{𝓁}}).code call none entry

    record_word : (j : ℕ) → j < {words} → get_or packed j 0 % {MODULUS} ≡ get_or packed j 0
    record_word j is_in = grind_qf only (valid.1.0.1 j omega)

    input_word : (j : ℕ) → j < {inputs} → get_or input j 0 % {MODULUS} ≡ get_or input j 0
    input_word j is_in = grind_qf only (valid.1.1.0.1 j omega)
"""]
    filled = "unfilled"
    for p in range(n):
        step = (f"(λ k is_in. a{p} k is_in ∙ sym (wanted_at {p} k ({p * LANES} + k) omega is_in))")
        filled = f"(fills {{index = {p * LANES}}} {{before = c 0}} {{after = wanted}} {filled}\n{pad}  {step})"
    opening = accesses(every[-1].instructions)
    out.append(f"""
    by_finish : (s : Registers) (c : Contents)
        → Held entry s c
{sum_types(GROUPS)}        → From this finish s c
    by_finish s c now {" ".join(f"a{p}" for p in range(n))} =
        let registers = now.registers in
        run (
{chr(10).join("          " + line for line in opening)}
{pad}(now.kept, tt,
{pad}  ((λ j is_in. {filled}.below j omega ∙ sym (get_or-tabulated _ wanted j is_in)), tt)){")" * (len(opening) + 1)}
""")
    for g in reversed(range(GROUPS)):
        block = next(b for b in every if b.label == f"group_{g}")
        opening = accesses(block.instructions)
        steps = []
        for p in range(n):
            facts = [f"a{p} k is_in", "mod_again" if d.record.six else "bit_xor_self"] + [f"{name} k is_in" for name, _ in fixed]
            facts += [f"record_word ({w} + k) omega" for w in sorted(
                {d.record.nibble_word(g, q) for q in range(QUADS)}
                | ({d.record.pair_word(g, q) for q in range(QUADS)} if d.record.six else set())
                | {d.record.rate_word(g, kind) for kind in range(2)})]
            facts += [f"input_word {d.input_word(g, row, p)} omega" for row in range(QUADS + d.halves + 1)]
            steps.append(f"(λ k is_in. simp (lane-joined, now.has_packed, now.has_input)\n{pad}    (simp first_word (simp ({', '.join(facts)}) refl)))")
        last = g + 1 == GROUPS
        carried = f"\n{pad}  ".join(steps + ([] if last else [" ".join(name for name, _ in fixed)]))
        out.append(f"""
    by_group_{g} : (s : Registers) (c : Contents)
        → Held entry s c
{sum_types(g)}{fixed_types}        → From this group_{g} s c
    unfolding sums group_value dot cvt32 mul32 fma32
    by_group_{g} s c now {names} =
        let registers = now.registers in
        run (
{chr(10).join("          " + line for line in opening)}
{pad}by_{"finish" if last else f"group_{g + 1}"} _ _
{pad}  {held}
{pad}  {carried}{")" * (len(opening) + 1)}
""")
    opening = accesses(every[0].instructions)
    starts = [f"(λ k is_in. simp lane-joined (loaded_sum ({p * LANES} + k) omega))" for p in range(n)]
    starts += ["(λ k is_in. simp lane-joined refl)" for _ in d.constants()]
    starts += [f"(λ k is_in. simp lane-joined (loaded_word ({word} + k) omega))" for _, word in d.scales()]
    joined = f"\n{pad}".join(starts)
    out.append(f"""
  wanted-lt : (i : ℕ) → wanted i < {MODULUS}
  unfolding sums group_value fma32
  wanted-lt i = value-lt _

  pub implements :
      AreValid arguments
      → (length to ≡ {to}) × (length packed ≡ {words}) × (length input ≡ {inputs})
      → Implements (assembly.multiply-body {{𝓁}}) arguments none
          λ _ left. (i : ℕ) → i < length to → get_or left.0 i 0 ≡ wanted i
  unfolding sums
  implements valid same_length = record {{
    result = tt;
    left = (tabulated (length to) wanted, tt);
    is_valid =
        (tt, ((length-tabulated _ _,
          λ i is_in. rw (get_or-tabulated _ wanted i is_in) (wanted-lt i)), tt));
    is_allowed = get_or-tabulated _ wanted;
    is_only = λ _ others fit each.
        let same = is_tabulated _ wanted others.0 fit.1.0.0 each in (refl, λ i. (same i, tt));
    computes = begin omega λ entry known.
        let passes = known.passes in
        let loaded_word : (j : ℕ) → j < {words} → get_or packed j 0 % {MODULUS} ≡ get_or packed j 0 =
          λ j is_in. grind_qf only (valid.1.0.1 j omega) in
        let loaded_sum : (j : ℕ) → j < {to} → get_or to j 0 % {MODULUS} ≡ get_or to j 0 =
          λ j is_in. grind_qf only (valid.0.1 j omega) in
        {"".join(line + " " for line in opening)}by_group_0 valid entry omega _ _
            (record {{ kept = refl; registers = omega; has_packed = λ _. refl; has_input = λ _. refl; has_to = λ _. refl; }})
            {joined}{")" * len(opening)};
  }}
""")
    return "".join(out)


def library(d):
    names = ["code", "cvt32", "direct_out", "dot", "fma32", "group_value", "mul32", "rate", "sums"]
    header, arithmetic = shared_proofs(d.name, names, "pub accumulate-returns")
    from spread import LIBRARY
    arithmetic += "\n" + LIBRARY[LIBRARY.index("pub accumulate-returns"):]
    return header.rstrip() + f"""

pub multiply-asm-by_hand {{𝓁}} : assembly.multiply {{𝓁}}
multiply-asm-by_hand _ to packed input valid same_length =
    Tile.implements {{𝓁}} to.old packed.now input.now valid same_length

pub multiply-loop-index-preserved {{𝓁}} : needs.multiply-loop-index-preserved-goal {{𝓁}}
unfolding sums
multiply-loop-index-preserved known =
    let (same_end, done, left) = known.loop-index.invariant in
    (same_end,
      λ i is_done. grind (get_elem?-eq-get_or {{A = ℕ}} _ 0, get_or-set-ne, get_or-set_same),
      λ i is_left is_in. grind get_or-set-ne)

pub multiply-returns {{𝓁}} : needs.multiply-returns-goal {{𝓁}}
multiply-returns known i is_in =
    grind (known.loop-index.invariant.1, known.loop-index.invariant.2, known.end-to)

pub group_step-returns {{𝓁}} : needs.group_step-returns-goal {{𝓁}}
unfolding group_value dot
group_step-returns known =
    grind (get_elem?-eq-get_or {{A = ℕ}} _ 0)

{layout.PROOFS}
{arithmetic}"""


def invariants(d):
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use ℕ, ◌-◌, ◌<◌, ◌≤◌
from Rattle.{d.name}.crate.given use multiply-given
from Rattle.{d.name}.specs use direct_out
from native.List use get_or, length
from std.Path use ◌≡◌

abbrev pub multiply {{𝓁}} : multiply-given {{𝓁, _}}
multiply = record {{
  loop-index = λ now.
      let to = now.args.to.old in
      (now.to.new ≡ now.args.to.new)
      × ((i : ℕ)
          → i < now.index
          → get_or now.to.old i 0 ≡ direct_out to now.args.packed.now now.args.input.now i)
      × ((i : ℕ) → now.index ≤ i → i < length to → get_or now.to.old i 0 ≡ get_or to i 0);
  loop-index-measure = λ now. {d.output_words} - now.index;
}}
"""


DIRECTS = {name: Direct(name, record, n) for six, record in (("q4", layout.Q4), ("q6", layout.Q6))
           for n in (1, 2, 4, 8) for name in [f"direct_{six}_{n}"]}

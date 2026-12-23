"""The AnTT side of a kernel: one lemma for each label of the schedule.

The generator walks the same blocks that become machine code. For each access to memory it writes
the area and word index, and for each register that a block changes it writes what the lanes hold.
AnTT then computes the block on terms and checks every one of these claims.
"""
import re
from schedule import GROUPS, QUADS, tile_blocks
from specification import lengths, sum_term

AREAS = {"rdi": 0, "rdx": 1, "r8": 2}
MODULUS = 4294967296


def accesses(block, indices):
    """`within area index omega (` for each access of a block, in order."""
    out = []
    for line in block.instructions:
        if match := re.search(r"\(indexed (\w+) (\w+) 4 (\d+)\)", line):
            base, index, offset = match.groups()
            out.append(f"within {AREAS[base]} ({indices[index]} + {int(offset) // 4}) omega (")
    return out


def run(opening, inner, indent):
    pad = " " * indent
    return "run (\n" + "".join(f"{pad}{line}\n" for line in opening) + inner + ")" * (len(opening) + 1)


class Proof:
    def __init__(self, tile):
        self.tile = t = tile
        self.blocks = {b.label: b for b in tile_blocks(t)}
        self.to, self.weights, self.inputs = lengths(t)
        self.scales = (QUADS + t.halves) * t.positions
        self.sums = [(h, p, b) for h in range(t.halves) for p in range(t.positions) for b in range(t.panels)]
        # Where r9 and r10 are when the cells start.
        self.input_after = f"g * {t.group_input} + {QUADS * t.positions}"
        self.weights_after = f"g * {t.group_weights} + {t.group_codes}"

    def total(self, half, position, panel, quads):
        row = f"({panel * self.tile.lanes} + k)"
        return f"λ k. {sum_term(self.tile, half, 'g', str(position), row, quads)}"

    def lanes_of(self, half, position, panel, quads, state="s"):
        i = self.tile.total(half, position, panel)
        return f"Lanes ({state}.vector {i}) ({self.total(half, position, panel, quads)})"

    def header(self):
        t = self.tile
        labels = ", ".join(l for l in self.blocks if l)
        return f"""-- {t.name}: written by the kernel generator, one lemma for each label of the schedule.
from RattleGenerated.Prelude use ThisTarget
mod Tile {{𝓁}} ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use bit_xor, suc, zero, ℕ, ◌/◌, ◌%◌, ◌*◌, ◌+◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use
    AreValid, Argument, Implements, passed, shared_slice, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, r10, r11, r8, r9, rax, rcx, rdi, rdx, size32
use Rattle.{t.name}.crate.assembly as assembly
from Rattle.{t.name}.specs use
    add_word, cvt32, dot, fma32, group_value, mul32, sums, tile_out,
    {labels}
from native.Bits use bit_xor_self
from native.List use get_or, length
from native.Nat use mod-lt
from std.Bool use false, true
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

first_word : (x : ℕ) → lane size32 0 x ≡ x % {MODULUS}
first_word x = lane-first size32 0 x omega

value-lt : (x : ℕ) → x % {MODULUS} < {MODULUS}
value-lt x = mod-lt x omega

abbrev Lanes : ℕ → (ℕ → ℕ) → Type 0
Lanes vector values = (k : ℕ) → k < {t.lanes} → lane size32 k vector ≡ values k

mod _ (to weights input : List ℕ) where
  abbrev pub wanted : ℕ → ℕ
  wanted = tile_out to weights input

  -- What `to` holds after `g` groups.
  abbrev cell : ℕ → ℕ → ℕ
  cell g j = sums to weights input g (j / {t.rows}) (j % {t.rows})

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size32) to, shared_slice (unsigned size32) weights,
      shared_slice (unsigned size32) input ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length to) wanted, tt)

  record Held (entry : Entry) (g at_input at_weights : ℕ) (s : Registers) (c : Contents)
      : Type 0 where
    kept : saved s ≡ saved (registers_at entry)
    registers :
        (s.general rdi ≡ entry.general rdi)
        × (s.general rdx ≡ entry.general rdx)
        × (s.general r8 ≡ entry.general r8)
        × (s.general rax ≡ g)
        × (s.general rcx ≡ 0)
        × (s.general r9 ≡ at_input)
        × (s.general r10 ≡ at_weights)
    has_weights : (j : ℕ) → c 1 j ≡ get_or weights j 0
    has_input : (j : ℕ) → c 2 j ≡ get_or input j 0

  mod _ (valid : AreValid arguments) (entry : Entry)
      (bounds : ((length to ≡ {self.to}) × (length weights ≡ {self.weights}) × (length input ≡ {self.inputs}))
        × entry.general rdi + 4 * length to < 2 ^ 64
        × entry.general rdx + 4 * length weights < 2 ^ 64
        × entry.general r8 + 4 * length input < 2 ^ 64) where
    abbrev this : Job
    this = job (assembly.tile-body {{𝓁}}).code call none entry

    cell-lt : (g j : ℕ) → j < {self.to} → cell g j % {MODULUS} ≡ cell g j
    unfolding sums group_value fma32
    cell-lt zero j is_in =
        let at : j / {t.rows} * {t.rows} + j % {t.rows} ≡ j = omega in
        rw at (grind_qf only (valid.0.1 j omega))
    cell-lt (suc g) j is_in = omega (value-lt _)

    -- Input and weight words are below 2 ^ 32.
    input_word : (i j : ℕ) → i ≡ j → j < {self.inputs} → get_or input i 0 % {MODULUS} % {MODULUS} ≡ get_or input j 0
    input_word i j same is_in = rw same (grind_qf only (valid.1.1.0.1 j omega))

    weight_word : (i j : ℕ) → i ≡ j → j < {self.weights} → get_or weights i 0 % {MODULUS} ≡ get_or weights j 0
    weight_word i j same is_in = rw same (grind_qf only (valid.1.0.1 j omega))
"""

    HELD = "kept = now.kept; registers = omega; has_weights = now.has_weights; has_input = now.has_input;"

    def group_end(self):
        t = self.tile
        block = self.blocks["group_end"]
        return f"""
    by_group_end : (g : ℕ) (s : Registers) (c : Contents)
        → g < {GROUPS}
        → Held entry g ({self.input_after}) ({self.weights_after}) s c
        → ((j : ℕ) → j < {self.to} → c 0 j ≡ cell (suc g) j)
        → ((s' : Registers) (c' : Contents)
            → suc g < {GROUPS}
            → Held entry (suc g) (suc g * {t.group_input}) (suc g * {t.group_weights}) s' c'
            → ((j : ℕ) → j < {self.to} → c' 0 j ≡ cell (suc g) j)
            → From this group s' c')
        → From this group_end s c
    by_group_end g s c fits now has_to again =
        let registers = now.registers in
        run
          (λ is_more.
              let more : suc g < {GROUPS} = grind_qf in
              again _ c more (record {{ {self.HELD} }}) has_to,
            λ is_done.
              let last : suc g ≡ {GROUPS} = grind_qf in
              (now.kept, tt,
                ((λ j is_in.
                    has_to j omega
                    ∙ ap (λ n. cell n j) last
                    ∙ sym (get_or-tabulated _ wanted j is_in)),
                  tt)))
"""

    def cells(self):
        t, out = self.tile, []
        count = t.cells
        for n in reversed(range(count)):
            p, b = divmod(n, t.panels)
            block = self.blocks[f"cell_{n}"]
            start = n * t.lanes
            left = [(h, q, a) for h, q, a in self.sums if q * t.panels + a >= n]
            names = [f"a{h}_{q}_{a}" for h, q, a in left]
            sums = "".join(f"        → {self.lanes_of(h, q, a, None)}\n" for h, q, a in left)
            scale_word = f"g * {t.group_input} + {self.scales} + {p}"
            total_word = f"g * {t.group_input} + {QUADS * t.positions} + {p}"
            held = b > 0
            loaded = f"{self.input_after} + "
            constants = [(t.scale_register, "scale", scale_word, f"{loaded}{t.halves * t.positions + p}")]
            if t.halves == 1:
                constants.append((t.bias_register, "bias_total", total_word, f"{loaded}{p}"))
            if held:
                sums += "".join(f"        → Lanes (s.vector {r}) (λ _. get_or input ({word}) 0)\n" for r, _, word, _ in constants)
                names += [name for _, name, _, _ in constants]
            opening = accesses(block, {"r9": self.input_after, "r10": self.weights_after, "rcx": "0"})
            goal = "group_end" if n + 1 == count else f"cell_{n + 1}"
            weight = lambda skip: (f"weight_word ({self.weights_after} + {skip + b * t.lanes} + k) "
                                   f"(g * {t.group_weights} + {t.group_codes + skip} + ({b * t.lanes} + k)) omega omega")
            facts = ["multiplier", "bias", "old", f"a0_{p}_{b} k is_in"]
            lets = [f"let multiplier = {weight(0)} in", f"let bias = {weight(t.rows)} in",
                    f"let place : ({start} + k) / {t.rows} ≡ {p} = omega in",
                    f"let row : ({start} + k) % {t.rows} ≡ {b * t.lanes} + k = omega in",
                    f"let old : c 0 (0 + {start} + k) % {MODULUS} ≡ sums to weights input g {p} ({b * t.lanes} + k) =",
                    f"  ap (λ n. n % {MODULUS}) (ap (c 0) omega ∙ filled.above ({start} + k) omega ∙ before_is ({start} + k) omega)",
                    f"    ∙ cell-lt g ({start} + k) omega ∙ grind_qf only (place, row) in"]
            if t.halves == 2:
                facts.append(f"a1_{p}_{b} k is_in")
            if held:
                facts += [f"{name} k is_in" for _, name, _, _ in constants]
            else:
                for _, name, word, at in constants:
                    lets.append(f"let {name} = input_word ({at}) ({word}) omega omega in")
                    facts.append(name)
            lets.append(f"let at : cell (suc g) ({start} + k) ≡ sums to weights input (suc g) {p} ({b * t.lanes} + k) = grind_qf only (place, row) in")
            step = ["(λ k is_in."] + ["    " + l for l in lets] + [
                "    rw at (simp (lane-joined, now.has_weights, now.has_input)",
                f"      (simp ({', '.join(facts)}) refl)))" if held else
                f"      (simp first_word (simp ({', '.join(facts)}) refl))))"]
            pad = " " * 14
            if goal == "group_end":
                call = ["by_group_end g _ _ fits", f"  (record {{ {self.HELD} }})",
                        f"  (λ j is_in. (fills {{index = {start}}} {{before = before}} {{after = cell (suc g)}} filled",
                        *["    " + l for l in step], "    ).below j omega)", "  again"]
            else:
                q, a = divmod(n + 1, t.panels)
                later = [f"a{h}_{x}_{y}" for h, x, y in self.sums if x * t.panels + y >= n + 1]
                if a > 0:
                    later += ([name for _, name, _, _ in constants] if held else
                              [f"(λ k is_in. simp lane-joined (simp first_word (simp now.has_input (input_word ({at}) ({word}) omega omega))))" for _, _, word, at in constants])
                call = [f"by_{goal} g _ _ before fits", f"  (record {{ {self.HELD} }})",
                        f"  (fills {{index = {start}}} {{before = before}} {{after = cell (suc g)}} filled",
                        *["    " + l for l in step], "  )", "  before_is"] + [f"  {x}" for x in later] + ["  again"]
            unfold = "    unfolding sums group_value cvt32 mul32 fma32\n"
            out.append(f"""
    by_cell_{n} : (g : ℕ) (s : Registers) (c : Contents) (before : ℕ → ℕ)
        → g < {GROUPS}
        → Held entry g ({self.input_after}) ({self.weights_after}) s c
        → IsFilled {start} before (cell (suc g)) (c 0)
        → ((j : ℕ) → j < {self.to} → before j ≡ cell g j)
{sums}        → ((s' : Registers) (c' : Contents)
            → suc g < {GROUPS}
            → Held entry (suc g) (suc g * {t.group_input}) (suc g * {t.group_weights}) s' c'
            → ((j : ℕ) → j < {self.to} → c' 0 j ≡ cell (suc g) j)
            → From this group s' c')
        → From this cell_{n} s c
{unfold}    by_cell_{n} g s c before fits now filled before_is {' '.join(names)} again =
        let registers = now.registers in
        {run(opening, chr(10).join(pad + l for l in call), 10)}
""")
        return "".join(out)


    def quads(self):
        """The loop over 4-byte words. It ends with `next`, which gets every sum."""
        t, out = self.tile, []
        n = t.quads_per_half
        for half in reversed(range(t.halves)):
            done = half * n
            at_input = f"g * {t.group_input} + {done * t.positions}"
            at_weights = f"g * {t.group_weights} + {done * t.rows}"
            others = [(h, p, b) for h, p, b in self.sums if h != half]
            mine = [(h, p, b) for h, p, b in self.sums if h == half]
            rest = lambda h: n if h < half else 0
            other_types = "".join(f"        → {self.lanes_of(h, p, b, rest(h))}\n" for h, p, b in others)
            names = lambda cells: " ".join(f"a{h}_{p}_{b}" for h, p, b in cells)
            other_after = "".join(f"            → {self.lanes_of(h, p, b, rest(h), 's_')}\n".replace("s_", "s'") for h, p, b in others)
            # Sums keep the order (half, position, panel) in every argument list.
            before, after = [c for c in others if c[0] < half], [c for c in others if c[0] > half]
            def types(state, quads, pad):
                return "".join(f"{pad}→ {self.lanes_of(h, p, b, quads if h == half else rest(h), state)}\n"
                               for h, p, b in self.sums)
            target = f"quad_{half + 1}" if half + 1 < t.halves else "cell_0"
            onward = f"""((s' : Registers)
            → Held entry g ({at_input} + {n * t.positions}) ({at_weights} + {n * t.rows}) s' c
            → s'.general r11 ≡ {done + n}
{types("s'", str(n), " " * 12)}            → From this {target} s' c)"""
            test = self.blocks[f"quad_test_{half}"]
            out.append(f"""
    by_quad_test_{half} : (g q : ℕ) (s : Registers) (c : Contents)
        → g < {GROUPS}
        → q < {n}
        → Held entry g ({at_input} + suc q * {t.positions}) ({at_weights} + suc q * {t.rows}) s c
        → s.general r11 ≡ {done} + suc q
{types("s", "(suc q)", " " * 8)}        → ((s' : Registers)
            → suc q < {n}
            → Held entry g ({at_input} + suc q * {t.positions}) ({at_weights} + suc q * {t.rows}) s' c
            → s'.general r11 ≡ {done} + suc q
{types("s'", "(suc q)", " " * 12)}            → From this quad_{half} s' c)
        → {onward}
        → From this quad_test_{half} s c
    by_quad_test_{half} g q s c fits is_quad now counted {names(self.sums)} again onward =
        let registers = now.registers in
        run
          (λ is_more.
              let more : suc q < {n} = grind_qf in
              again _ more (record {{ {self.HELD} }}) counted
                {names(self.sums)},
            λ is_done.
              let last : suc q ≡ {n} = grind_qf in
              onward _ (record {{ {self.HELD} }}) omega
                {" ".join(f"(λ k is_in. a{h}_{p}_{b} k is_in ∙ ap (λ n. {self.total(h, p, b, 'n').removeprefix('λ k. ')}) last)" if h == half else f"a{h}_{p}_{b}" for h, p, b in self.sums)})
""")
            block = self.blocks[f"quad_{half}"]
            opening = accesses(block, {"r9": f"{at_input} + q * {t.positions}", "r10": f"{at_weights} + q * {t.rows}"})
            steps = []
            for h, p, b in self.sums:
                if h != half:
                    steps.append(f"a{h}_{p}_{b}")
                    continue
                row = b * t.lanes
                steps.append(f"""(λ k is_in.
                  let code = weight_word ({at_weights} + q * {t.rows} + {row} + k) ({at_weights} + ({row} + k) + q * {t.rows}) omega omega in
                  let byte = input_word ({at_input} + q * {t.positions} + {p}) ({at_input} + {p} + q * {t.positions}) omega omega in
                  simp (lane-joined, now.has_weights, now.has_input)
                    (simp first_word (simp (a{h}_{p}_{b} k is_in, code, byte) refl)))""")
            joined = "\n                ".join(steps)
            inner = f"""              by_quad_test_{half} g q _ _ fits omega
                (record {{ {self.HELD} }})
                omega
                {joined}
                (λ s' more held counts {names(self.sums)}.
                    by_quad_{half} left g (suc q) s' c fits omega held counts {names(self.sums)} omega onward)
                onward"""
            out.append(f"""
    by_quad_{half} : (left g q : ℕ) (s : Registers) (c : Contents)
        → g < {GROUPS}
        → q + left ≡ {n}
        → Held entry g ({at_input} + q * {t.positions}) ({at_weights} + q * {t.rows}) s c
        → s.general r11 ≡ {done} + q
{types("s", "q", " " * 8)}        → (0 < left)
        → {onward}
        → From this quad_{half} s c
    unfolding dot
    by_quad_{half} zero g q s c fits is_left now counted {names(self.sums)} some onward = absurd omega
    by_quad_{half} (suc left) g q s c fits is_left now counted {names(self.sums)} some onward =
        let registers = now.registers in
        {run(opening, inner, 10)}
""")
        return "".join(out)


    def group(self):
        t = self.tile
        n = t.quads_per_half
        names = " ".join(f"a{h}_{p}_{b}" for h, p, b in self.sums)
        opening = accesses(self.blocks["group"], {"r9": f"g * {t.group_input}"})
        starts = []
        for h, p, b in self.sums:
            if t.halves == 1:
                starts.append("(λ k is_in. simp lane-joined (simp bit_xor_self refl))")
            else:
                word = f"g * {t.group_input} + {(QUADS + h) * t.positions + p}"
                spec = f"g * {t.group_input} + {(QUADS + h) * t.positions} + {p}"
                starts.append(f"(λ k is_in. simp lane-joined (simp first_word (simp now.has_input "
                              f"(input_word ({word}) ({spec}) omega omega))))")
        # The calls nest: the first loop's end starts the second loop, whose end starts the cells.
        cells = f"""(λ s{t.halves} now counted {names}.
                    let registers = now.registers in
                    by_cell_0 g s{t.halves} c (c 0) fits (record {{ {self.HELD} }}) unfilled has_to
                      {names}
                      (λ s' c' more held has. by_group left (suc g) s' c' more omega held has))"""
        onward = cells
        for half in reversed(range(1, t.halves)):
            onward = f"""(λ s{half} now counted {names}.
                    let registers = now.registers in
                    by_quad_{half} {n} g 0 s{half} c fits omega (record {{ {self.HELD} }}) omega
                      {names} omega
                  {onward})"""
        inner = f"""              by_quad_0 {n} g 0 _ c fits omega (record {{ {self.HELD} }}) omega
                {(chr(10) + " " * 16).join(starts)}
                omega
                {onward}"""
        return f"""
    by_group : (left g : ℕ) (s : Registers) (c : Contents)
        → g < {GROUPS}
        → g + left ≡ {GROUPS}
        → Held entry g (g * {t.group_input}) (g * {t.group_weights}) s c
        → ((j : ℕ) → j < {self.to} → c 0 j ≡ cell g j)
        → From this group s c
    unfolding dot
    by_group zero g s c fits is_left now has_to = absurd omega
    by_group (suc left) g s c fits is_left now has_to =
        let registers = now.registers in
        {run(opening, inner, 10)}
"""

    def implements(self):
        t = self.tile
        return f"""
  wanted-lt : AreValid arguments → length to ≡ {self.to} → (i : ℕ) → i < length to → wanted i < {MODULUS}
  unfolding sums group_value fma32
  wanted-lt valid same i is_in = value-lt _

  pub implements :
      AreValid arguments
      → (length to ≡ {self.to}) × (length weights ≡ {self.weights}) × (length input ≡ {self.inputs})
      → Implements (assembly.tile-body {{𝓁}}) arguments none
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
        by_group valid entry omega {GROUPS} 0 _ _ omega omega
          (record {{
            kept = refl;
            registers = omega;
            has_weights = λ _. refl;
            has_input = λ _. refl;
          }})
          (first_cells valid entry omega);
  }}
"""

    FIRST = """
    first_cells : (j : ℕ) → j < TO → get_or to j 0 ≡ cell 0 j
    unfolding sums
    first_cells j is_in = ap (λ n. get_or to n 0) omega
"""

    def text(self):
        return (self.header() + self.FIRST.replace("TO", str(self.to)) + self.group_end() + self.cells()
                + self.quads() + self.group() + self.implements())


LIBRARY = open(__file__.replace("proof.py", "arithmetic.antt")).read()


def library(tile):
    return LIBRARY.replace("KERNEL", tile.name)


def invariants(tile):
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use ℕ, ◌-◌, ◌<◌, ◌≤◌
from Rattle.{tile.name}.crate.given use tile-given
from Rattle.{tile.name}.specs use tile_out
from native.List use get_or, length
from std.Path use ◌≡◌

abbrev pub tile {{𝓁}} : tile-given {{𝓁, _}}
tile = record {{
  loop-index = λ now.
      let to = now.args.to.old in
      (now.to.new ≡ now.args.to.new)
      × ((i : ℕ)
          → i < now.index
          → get_or now.to.old i 0 ≡ tile_out to now.args.weights.now now.args.input.now i)
      × ((i : ℕ) → now.index ≤ i → i < length to → get_or now.to.old i 0 ≡ get_or to i 0);
  loop-index-measure = λ now. {lengths(tile)[0]} - now.index;
}}
"""


def package(name, visibility):
    """Every file of one kernel's Rattle package, or of a crate that packs what the kernels read."""
    if name in packing.PACKERS:
        return packing.files(name, visibility)
    if name in TILES:
        family, kernel = SimpleNamespace(source=source, specification=specification, library=library,
                                         invariants=invariants, proof=lambda t: Proof(t).text()), TILES[name]
    else:
        family, kernel = next((f, kernels[name]) for f, kernels in FAMILIES if name in kernels)
    return {"BUILD.bazel": build_file(kernel, visibility), "src/lib.rt": family.source(kernel),
            "specs/Lib.antt": family.specification(kernel), "proofs/Lib.antt": family.library(kernel),
            "proofs/Invariants.antt": family.invariants(kernel), "proofs/Tile.antt": family.proof(kernel)}


if __name__ == "__main__":
    from pathlib import Path
    from types import SimpleNamespace
    import sys
    import attention
    import direct
    import packing
    import spread
    from schedule import TILES
    from specification import build_file, source, specification
    FAMILIES = [(spread, spread.SPREADS), (direct, direct.DIRECTS), (attention, attention.KERNELS)]
    # proof.py folder visibility [kernel...]: writes one Rattle package for each kernel.
    folder, visibility = Path(sys.argv[1]), sys.argv[2]
    for name in sys.argv[3:] or [*TILES, *(name for _, kernels in FAMILIES for name in kernels), *packing.PACKERS]:
        for path, text in package(name, visibility).items():
            to = folder / name / path
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_text(text)

"""Kernels for attention over heads of 128 numbers. Queries are the lanes, keys and values are rows.

`attention_scores`: 16 queries against 6 keys.
    to       [key][lane]            scores before scaling, as binary32 bits
    queries  [dimension][lane]
    keys     [key][dimension]
A score adds its 128 products in the order of `llama2_kernels::dot`: four chains of four fused
products for each of 8 places, joined in pairs, and then the places from first to last.

`attention_values`: what 2 queries of such a panel take from any number of value rows.
    to       [query][dimension]     running sums
    weights  [row][lane], from the lane of the first query on, up to the second query in the last row
    values   [row][dimension]
"""
from dataclasses import dataclass
import re
from record import LANES, MODULUS, package_source, specification_imports, z
from schedule import V4, Block
from spread import LIBRARY, accesses

DIMENSIONS = 128
PLACES = 8              # results of the chains that are added one by one
STEPS = 4               # fused products in one chain
MINUS_ZERO = 0x80000000


@dataclass(frozen=True)
class Scores:
    name: str = "attention_scores"
    keys: int = 6
    tier = V4
    function, areas = "score", ("queries", "keys")

    @property
    def lengths(self):
        return LANES * self.keys, LANES * DIMENSIONS, DIMENSIONS * self.keys

    # Registers: the running sum of each key, then three chains of each key.
    def total(self, key):
        return key

    def chain(self, number, key):
        return self.keys * (1 + number) + key

    @property
    def query(self):
        return 4 * self.keys

    @property
    def key(self):
        return 4 * self.keys + 1

    def blocks(self):
        n = self.keys
        entry = Block("", [f"mov eax (imm {MINUS_ZERO})"] + [f"vpbroadcastd {z(self.total(t))} eax" for t in range(n)])
        out = [entry]

        def pair(first, second, place):
            """Two chains, `first` from dimension `place` on and `second` from 8 further on."""
            lines = [f"vpxord {z(r)} {z(r)} {z(r)}" for c in (first, second) for r in (self.chain(c, t) for t in range(n))]
            for step in range(STEPS):
                for offset, c in ((0, first), (PLACES, second)):
                    dimension = place + offset + 4 * PLACES * step
                    lines.append(f"vmovdqu32 {z(self.query)} (at rdx {4 * LANES * dimension})")
                    for t in range(n):
                        lines += [f"vpbroadcastd {z(self.key)} (at r8 {4 * (DIMENSIONS * t + dimension)})",
                                  f"vfmadd231ps {z(self.chain(c, t))} {z(self.query)} {z(self.key)}"]
            return lines + [f"vaddps {z(self.chain(first, t))} {z(self.chain(first, t))} {z(self.chain(second, t))}" for t in range(n)]

        for place in range(PLACES):
            lines = pair(0, 1, place) + pair(1, 2, place + 2 * PLACES)
            for t in range(n):
                lines += [f"vaddps {z(self.chain(0, t))} {z(self.chain(0, t))} {z(self.chain(1, t))}",
                          f"vaddps {z(self.total(t))} {z(self.total(t))} {z(self.chain(0, t))}"]
            out.append(Block(f"place_{place}", lines))
        return out + [Block("finish", [f"vmovdqu32 (at rdi {4 * LANES * t}) {z(self.total(t))}" for t in range(n)] + ["vzeroupper", "ret"])]


@dataclass(frozen=True)
class Values:
    name: str = "attention_values"
    queries: int = 2
    tier = V4
    function, areas = "mix", ("weights", "values")

    @property
    def parts(self):
        return DIMENSIONS // LANES

    def total(self, query, part):
        return query * self.parts + part

    def weight(self, query):
        return self.queries * self.parts + query

    @property
    def value(self):
        return self.queries * (self.parts + 1)

    def blocks(self):
        cells = [(q, i) for q in range(self.queries) for i in range(self.parts)]
        entry = Block("", [f"vmovdqu32 {z(self.total(q, i))} (at rdi {4 * LANES * self.total(q, i)})" for q, i in cells]
                      + ["mov r10 (imm 0)", "mov r11 (imm 0)"])
        test = Block("test", ["cmp r11 r9", "jae finish"])
        row = Block("row", [f"vpbroadcastd {z(self.weight(q))} (indexed rdx r10 4 {4 * q})" for q in range(self.queries)])
        for i in range(self.parts):
            row.instructions.append(f"vmovdqu32 {z(self.value)} (indexed r8 r11 4 {4 * LANES * i})")
            row.instructions += [f"vfmadd231ps {z(self.total(q, i))} {z(self.weight(q))} {z(self.value)}" for q in range(self.queries)]
        row.instructions += [f"add r10 (imm {LANES})", f"add r11 (imm {DIMENSIONS})", "jmp test"]
        finish = Block("finish", [f"vmovdqu32 (at rdi {4 * LANES * self.total(q, i)}) {z(self.total(q, i))}" for q, i in cells] + ["vzeroupper", "ret"])
        return [entry, test, row, finish]


# ---- What both kernels say about themselves ----

def labels(kernel):
    return [b.label for b in kernel.blocks() if b.label]


def contract(kernel, old=".old", now=".now"):
    to, first, second = (f"length {name}{suffix}" for name, suffix in zip(("to", *kernel.areas), (old, now, now)))
    if isinstance(kernel, Scores):
        return " × ".join(f"({name} ≡ {n})" for name, n in zip((to, first, second), kernel.lengths))
    return (f"({to} ≡ {kernel.queries * DIMENSIONS}) × ({DIMENSIONS // LANES} * ({first} + {LANES - kernel.queries}) ≡ {second}) "
            f"× ({second} % {DIMENSIONS} ≡ 0)")


SPECIFICATION = {"attention_scores": f"""-- `steps` products of one query and one key, {4 * PLACES} dimensions apart from `first` on.
unfoldable pub chain : List ℕ → List ℕ → (t lane first steps : ℕ) → ℕ
chain queries keys t lane first zero = 0
chain queries keys t lane first (suc j) =
    fma32 (chain queries keys t lane first j) (get_or queries ((first + j * {4 * PLACES}) * {LANES} + lane) 0)
      (get_or keys (t * {DIMENSIONS} + (first + j * {4 * PLACES})) 0)

unfoldable pub place_value : List ℕ → List ℕ → (t lane place : ℕ) → ℕ
place_value queries keys t lane place =
    add32
      (add32 (chain queries keys t lane place {STEPS}) (chain queries keys t lane (place + {PLACES}) {STEPS}))
      (add32 (chain queries keys t lane (place + {2 * PLACES}) {STEPS}) (chain queries keys t lane (place + {3 * PLACES}) {STEPS}))

-- The places are added from the first to the last, starting from minus zero.
unfoldable pub sums : List ℕ → List ℕ → (t lane places : ℕ) → ℕ
sums queries keys t lane zero = {MINUS_ZERO}
sums queries keys t lane (suc p) = add32 (sums queries keys t lane p) (place_value queries keys t lane p)

abbrev pub result_at : List ℕ → List ℕ → List ℕ → ℕ → ℕ
result_at to queries keys i = sums queries keys (i / {LANES}) (i % {LANES}) {PLACES}
""", "attention_values": f"""-- One output after `rows` rows: each row adds its value times the query's weight, with one rounding.
unfoldable pub mixed : List ℕ → List ℕ → List ℕ → (q dimension rows : ℕ) → ℕ
mixed to weights values q dimension zero = get_or to (q * {DIMENSIONS} + dimension) 0
mixed to weights values q dimension (suc t) =
    fma32 (mixed to weights values q dimension t) (get_or weights (t * {LANES} + q) 0)
      (get_or values (t * {DIMENSIONS} + dimension) 0)

abbrev pub result_at : List ℕ → List ℕ → List ℕ → ℕ → ℕ
result_at to weights values i = mixed to weights values (i / {DIMENSIONS}) (i % {DIMENSIONS}) (length values / {DIMENSIONS})
"""}


def specification(kernel):
    first, second = kernel.areas
    floats = specification_imports("all")
    words = floats[floats.index("abbrev pub is_nan_f32"):floats.index("abbrev pub add_word")] + floats[floats.index("unfoldable pub fma32"):]
    if isinstance(kernel, Scores):
        words += ADDITION[0]
    lines = [f"-- {kernel.name}: see the kernel generator's attention.py for the layout of the slices.",
             "from Prim.Native.Nat use suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌",
             "from RattleAssembly.Floats use first_nan, fused, on_floats, roles231, sum, value",
             "from RattleAssembly.Operands use width32", "from RattleIeee.Bits use to_bits",
             "from RattleIeee.Float use binary32, is_nan", "from native.List use get_or, length",
             "from std.Bool use Bool, false", "from std.List use List, [], ◌∷◌", "from std.Path use ◌≡◌", "",
             words, SPECIFICATION[kernel.name],
             "abbrev pub IsResult : List ℕ → List ℕ → List ℕ → List ℕ → Type 0",
             f"IsResult to {first} {second} result =",
             f"    (i : ℕ) → i < length to → get_or result i 0 ≡ result_at to {first} {second} i", ""]
    for number, label in enumerate(labels(kernel)):
        lines += [f"abbrev pub {label} : ℕ", f"{label} = {number}"]
    return "\n".join(lines) + "\n"


def without(text, start, end):
    return text[:text.index(start)] + text[text.index(end):]


ARITHMETIC = without(open(__file__.replace("attention.py", "arithmetic.rt")).read(), "#[total]\nfn x86_cvt32", "#[total]\nfn x86_mul32")
ARITHMETIC = ARITHMETIC[:ARITHMETIC.index("#[total]\nfn accumulate")].rstrip() + "\n"
MULTIPLICATION = ARITHMETIC[ARITHMETIC.index("#[total]\nfn x86_mul32"):ARITHMETIC.index("#[total]\nfn x86_fma32")]
MULTIPLICATION_PROOF = LIBRARY[LIBRARY.index("pub x86_mul32-returns"):LIBRARY.index("pub x86_fma32-returns")]
MULTIPLICATION_LEMMA = LIBRARY[LIBRARY.index("mul_canon :"):LIBRARY.index("first_nan_cons_yes :")]


def as_addition(text):
    """Addition has the same shape as multiplication, in the reference code and in its proof."""
    return re.sub(r"\bmul(32|_canon)?\b", lambda m: "add" + (m[1] or ""), text.replace("x86_mul32", "x86_add32")).replace(")) * MaybeNan", ")) + MaybeNan")


ADDITION = ("""
unfoldable pub add32 : ℕ → ℕ → ℕ
add32 a b = on_floats sum width32 0 a b % 4294967296
""", as_addition(MULTIPLICATION), as_addition(MULTIPLICATION_LEMMA), as_addition(MULTIPLICATION_PROOF))

REFERENCE = {"attention_scores": f"""{{
    let mut index = 0usize;
    while index < COUNT {{
        let t = index / {LANES};
        let lane = index % {LANES};
        let mut s = {MINUS_ZERO:#x}u32;
{chr(10).join(f"        s = x86_add32(s, place_value(queries, keys, t, lane, {p}));" for p in range(PLACES))}
        to[index] = s;
        index += 1;
    }}
}}

#[total]
fn place_value(queries: &[u32], keys: &[u32], t: usize, lane: usize, place: usize) -> u32
    requires {{ (length queries.now ≡ QUERIES) × (length keys.now ≡ KEYS) × (t < COUNT_OF_KEYS) × (lane < {LANES}) × (place < {PLACES}) }}
    ensures {{ result ≡ specs.place_value queries.now keys.now t lane place }}
{{
    let left = x86_add32(chain(queries, keys, t, lane, place), chain(queries, keys, t, lane, place + {PLACES}));
    let right = x86_add32(chain(queries, keys, t, lane, place + {2 * PLACES}), chain(queries, keys, t, lane, place + {3 * PLACES}));
    x86_add32(left, right)
}}

#[total]
fn chain(queries: &[u32], keys: &[u32], t: usize, lane: usize, first: usize) -> u32
    requires {{ (length queries.now ≡ QUERIES) × (length keys.now ≡ KEYS) × (t < COUNT_OF_KEYS) × (lane < {LANES}) × (first < {4 * PLACES}) }}
    ensures {{ result ≡ specs.chain queries.now keys.now t lane first {STEPS} }}
{{
    let mut s = 0u32;
{chr(10).join(f"    s = x86_fma32(s, queries[(first + {j * 4 * PLACES}) * {LANES} + lane], keys[t * {DIMENSIONS} + (first + {j * 4 * PLACES})]);" for j in range(STEPS))}
    s
}}
""", "attention_values": f"""{{
    let rows = values.len() / {DIMENSIONS};
    let mut index = 0usize;
    while index < COUNT {{
        let q = index / {DIMENSIONS};
        let dimension = index % {DIMENSIONS};
        let mut s = to[index];
        let mut t = 0usize;
        while t < rows {{
            s = x86_fma32(s, weights[t * {LANES} + q], values[t * {DIMENSIONS} + dimension]);
            t += 1;
        }}
        to[index] = s;
        index += 1;
    }}
}}
"""}


def source(kernel):
    first, second = kernel.areas
    explained = __doc__[__doc__.index(f"`{kernel.name}`"):].split("\n\n")[0].splitlines()
    documentation = "\n".join("// " + line if line else "//" for line in explained)
    header = f"""pub asm fn {kernel.function}(to: &mut [u32], {first}: &[u32], {second}: &[u32])
    requires {{ {contract(kernel)} }}
    ensures {{ specs.IsResult to.old {first}.now {second}.now to.new }}
    for "{kernel.tier.processor}\""""
    body, arithmetic = REFERENCE[kernel.name], without(ARITHMETIC, "#[total]\nfn x86_mul32", "#[total]\nfn x86_fma32")
    if isinstance(kernel, Scores):
        count, queries, keys = kernel.lengths
        body = body.replace("COUNT_OF_KEYS", str(kernel.keys)).replace("COUNT", str(count)).replace("QUERIES", str(queries)).replace("KEYS", str(keys))
        arithmetic += "\n" + ADDITION[1].rstrip() + "\n"
    else:
        body = body.replace("COUNT", str(kernel.queries * DIMENSIONS))
    return package_source(kernel.name, kernel.blocks(), documentation, (header, body), arithmetic, "use std::num::MaybeNan;" if isinstance(kernel, Scores) else "")


# ---- Proofs ----

def proof_head(kernel, registers, names):
    first, second = kernel.areas
    return f"""-- {kernel.name}: written by the kernel generator, one lemma for each label of the schedule.
from RattleGenerated.Prelude use ThisTarget
mod Tile {{𝓁}} ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use bit_xor, suc, zero, ℕ, ◌%◌, ◌*◌, ◌+◌, ◌/◌, ◌<◌, ◌^◌, ◌≤◌
from RattleAssembly.Body use
    AreValid, Argument, Implements, passed, shared_slice, unique_slice, unsigned
from RattleAssembly.Calls use Entry, Passed, registers_at, saved
from RattleAssembly.Proofs.Filling use
    IsFilled, fills, get_or-tabulated, is_tabulated, length-tabulated, tabulated, unfilled
from RattleAssembly.Proofs.Lanes use lane-first, lane-joined
from RattleAssembly.Proofs.Running use Contents, From, Job, begin, job, run, within
from RattleAssembly.State use Registers, lane, {registers}, size32
use Rattle.{kernel.name}.crate.assembly as assembly
from Rattle.{kernel.name}.specs use {names}, {", ".join(labels(kernel))}
from native.Bits use bit_xor_self
from native.List use get_or, length
from native.Nat use mod-lt
from std.List use List, [], ◌∷◌
from std.Option use none
from std.Path use ap, refl, sym, ◌∙◌, ◌≡◌

first_word : (x : ℕ) → lane size32 0 x ≡ x % {MODULUS}
first_word x = lane-first size32 0 x omega

value-lt : (x : ℕ) → x % {MODULUS} < {MODULUS}
value-lt x = mod-lt x omega

abbrev Lanes : ℕ → (ℕ → ℕ) → Type 0
Lanes vector values = (k : ℕ) → k < {LANES} → lane size32 k vector ≡ values k

mod _ (to {first} {second} : List ℕ) where
  abbrev pub wanted : ℕ → ℕ
  wanted = result_at to {first} {second}

  abbrev pub arguments : List Argument
  arguments = [ unique_slice (unsigned size32) to, shared_slice (unsigned size32) {first},
      shared_slice (unsigned size32) {second} ]

  abbrev call : List Passed
  call = passed arguments (tabulated (length to) wanted, tt)
"""


def proof_bounds(kernel):
    first, second = kernel.areas
    return f"""
  mod _ (valid : AreValid arguments) (entry : Entry)
      (bounds : ({contract(kernel, "", "")})
        × entry.general rdi + 4 * length to < 2 ^ 64
        × entry.general rdx + 4 * length {first} < 2 ^ 64
        × entry.general r8 + 4 * length {second} < 2 ^ 64) where
    abbrev this : Job
    this = job (assembly.{kernel.function}-body {{𝓁}}).code call none entry
"""


def proof_end(kernel, unfolded, wanted_lt, computes, before=""):
    return f"""{before}
  wanted-lt : AreValid arguments → {contract(kernel, "", "")} → (i : ℕ) → i < length to → wanted i < {MODULUS}
{wanted_lt}
  pub implements :
      AreValid arguments
      → {contract(kernel, "", "")}
      → Implements (assembly.{kernel.function}-body {{𝓁}}) arguments none
          λ _ left. (i : ℕ) → i < length to → get_or left.0 i 0 ≡ wanted i
  unfolding {unfolded}
  implements valid same_length = record {{
    result = tt;
    left = (tabulated (length to) wanted, tt);
    is_valid =
        (tt, ((length-tabulated _ _,
          λ i is_in. rw (get_or-tabulated _ wanted i is_in) (wanted-lt valid same_length i is_in)), tt));
    is_allowed = get_or-tabulated _ wanted;
    is_only = λ _ others fit each.
        let same = is_tabulated _ wanted others.0 fit.1.0.0 each in (refl, λ i. (same i, tt));
    computes = begin omega λ entry known.
        let passes = known.passes in
        {computes};
  }}
"""


def filled_by(pieces):
    """The output, given one proof term for each run of 16 words from the first on."""
    filled = "unfilled"
    for n, piece in enumerate(pieces):
        filled = f"(fills {{index = {n * LANES}}} {{before = c 0}} {{after = wanted}} {filled}\n              {piece})"
    return filled


def finish(kernel, held, types, names, pieces, pad="        "):
    """The lemma for the last block, which stores every sum."""
    opening = accesses(kernel.blocks()[-1].instructions)
    return f"""
    by_finish : (s : Registers) (c : Contents)
        → {held}
{types}        → From this finish s c
    by_finish s c now {names} =
        let registers = now.registers in
        run (
{chr(10).join("          " + line for line in opening)}
            (now.kept, tt,
              ((λ j is_in. {filled_by(pieces)}.below j omega ∙ sym (get_or-tabulated _ wanted j is_in)), tt)){")" * (len(opening) + 1)}
"""


HELD = """
  record Held (entry : Entry)PARAMETERS (s : Registers) (c : Contents) : Type 0 where
    kept : saved s ≡ saved (registers_at entry)
    registers :
        (s.general rdi ≡ entry.general rdi)
        × (s.general rdx ≡ entry.general rdx)
        × (s.general r8 ≡ entry.general r8)MORE
    has_FIRST : (j : ℕ) → c 1 j ≡ get_or FIRST j 0
    has_SECOND : (j : ℕ) → c 2 j ≡ get_or SECOND j 0
"""


def held_record(kernel, parameters="", more=""):
    text = HELD.replace("PARAMETERS", parameters).replace("MORE", more)
    return text.replace("FIRST", kernel.areas[0]).replace("SECOND", kernel.areas[1])


def proof_scores(kernel):
    n, (count, queries, keys) = kernel.keys, kernel.lengths
    names = " ".join(f"a{t}" for t in range(n))
    held = "(record { kept = now.kept; registers = omega; has_queries = now.has_queries; has_keys = now.has_keys; })"
    types = lambda places: "".join(f"        → Lanes (s.vector {t}) (λ k. sums queries keys {t} k {places})\n" for t in range(n))
    out = [proof_head(kernel, "r8, rax, rdi, rdx", "add32, chain, fma32, place_value, result_at, sums"), f"""
  wanted_at : (t k i : ℕ) → i ≡ t * {LANES} + k → k < {LANES} → wanted i ≡ sums queries keys t k {PLACES}
  wanted_at t k i is_at lane_fits =
      let at_lane : i % {LANES} ≡ k = omega in
      let at_key : i / {LANES} ≡ t = omega in
      rw (at_lane, at_key) refl
""", held_record(kernel), proof_bounds(kernel), f"""
    query_word : (j : ℕ) → j < {queries} → get_or queries j 0 % {MODULUS} ≡ get_or queries j 0
    query_word j is_in = grind_qf only (valid.1.0.1 j omega)

    key_word : (j : ℕ) → j < {keys} → get_or keys j 0 % {MODULUS} ≡ get_or keys j 0
    key_word j is_in = grind_qf only (valid.1.1.0.1 j omega)
""", finish(kernel, "Held entry s c", types(PLACES), names,
            [f"(λ k is_in. a{t} k is_in ∙ sym (wanted_at {t} k ({t * LANES} + k) omega is_in))" for t in range(n)])]
    blocks = {b.label: b for b in kernel.blocks()}
    for place in reversed(range(PLACES)):
        opening = accesses(blocks[f"place_{place}"].instructions)
        used = [place + PLACES * part + 4 * PLACES * step for part in range(4) for step in range(STEPS)]
        steps = []
        for t in range(n):
            facts = [f"a{t} k is_in", "bit_xor_self"] + [f"query_word ({LANES * d} + k) omega" for d in used]
            facts += [f"key_word {DIMENSIONS * t + d} omega" for d in used]
            steps.append(f"(λ k is_in. simp (lane-joined, now.has_queries, now.has_keys)\n"
                         f"                (simp first_word (simp ({', '.join(facts)}) refl)))")
        after = "finish" if place + 1 == PLACES else f"place_{place + 1}"
        joined = "\n              ".join(steps)
        out.append(f"""
    by_place_{place} : (s : Registers) (c : Contents)
        → Held entry s c
{types(place)}        → From this place_{place} s c
    unfolding sums place_value chain add32 fma32
    by_place_{place} s c now {names} =
        let registers = now.registers in
        run (
{chr(10).join("          " + line for line in opening)}
            by_{after} _ _
              {held}
              {joined}{")" * (len(opening) + 1)}
""")
    start = "\n            ".join(["(λ k is_in. simp lane-joined refl)"] * n)
    out.append(proof_end(kernel, "sums", f"""  unfolding sums add32
  wanted-lt valid same i is_in = value-lt _
""", f"""by_place_0 valid entry omega _ _
            (record {{ kept = refl; registers = omega; has_queries = λ _. refl; has_keys = λ _. refl; }})
            {start}"""))
    return "".join(out)


def proof_values(kernel):
    cells = [(q, i) for q in range(kernel.queries) for i in range(kernel.parts)]
    names = " ".join(f"a{q}_{i}" for q, i in cells)
    rows = f"(length values / {DIMENSIONS})"
    term = lambda q, i, t: f"mixed to weights values {q} ({i * LANES} + k) {t}"
    types = lambda t: "".join(f"        → Lanes (s.vector {kernel.total(q, i)}) (λ k. {term(q, i, t)})\n" for q, i in cells)
    held = "(record { kept = now.kept; registers = omega; has_weights = now.has_weights; has_values = now.has_values; })"
    blocks = {b.label: b for b in kernel.blocks()}
    count = kernel.queries * DIMENSIONS
    opening = []
    for line in blocks["row"].instructions:
        if match := re.search(r"\(indexed (rdx|r8) (r10|r11) 4 (\d+)\)", line):
            opening.append(f"within {1 if match[1] == 'rdx' else 2} (t * {LANES if match[2] == 'r10' else DIMENSIONS} + {int(match[3]) // 4}) omega (")
    steps = []
    for q, i in cells:
        steps.append(f"""(λ k is_in.
                  let weight = weight_word (t * {LANES} + {q}) omega in
                  let value = value_word (t * {DIMENSIONS} + {i * LANES} + k) (t * {DIMENSIONS} + ({i * LANES} + k)) omega omega in
                  simp (lane-joined, now.has_weights, now.has_values)
                    (simp first_word (simp (a{q}_{i} k is_in, weight, value) refl)))""")
    joined = "\n                ".join(steps)
    moved = "\n              ".join(f"(λ k is_in. a{q}_{i} k is_in ∙ ap (λ n. {term(q, i, 'n')}) last)" for q, i in cells)
    loads = accesses(blocks[""].instructions)
    starts = "\n            ".join(f"(λ k is_in. simp lane-joined (loaded ({kernel.total(q, i) * LANES} + k) ({q * DIMENSIONS} + ({i * LANES} + k)) omega omega))" for q, i in cells)
    return "".join([proof_head(kernel, "r10, r11, r8, r9, rdi, rdx", "fma32, mixed, result_at"), f"""
  wanted_at : (q part k i : ℕ) → i ≡ q * {DIMENSIONS} + (part * {LANES} + k) → part < {kernel.parts} → k < {LANES}
      → wanted i ≡ mixed to weights values q (part * {LANES} + k) {rows}
  wanted_at q part k i is_at part_fits lane_fits =
      let at_dimension : i % {DIMENSIONS} ≡ part * {LANES} + k = omega in
      let at_query : i / {DIMENSIONS} ≡ q = omega in
      rw (at_dimension, at_query) refl
""", held_record(kernel, " (t : ℕ)", f"""
        × (s.general r9 ≡ length values)
        × (s.general r10 ≡ t * {LANES})
        × (s.general r11 ≡ t * {DIMENSIONS})
        × (t ≤ {rows})"""), proof_bounds(kernel), f"""
    weight_word : (j : ℕ) → j < length weights → get_or weights j 0 % {MODULUS} % {MODULUS} ≡ get_or weights j 0
    weight_word j is_in = grind_qf only (valid.1.0.1 j omega)

    value_word : (i j : ℕ) → i ≡ j → j < length values → get_or values i 0 % {MODULUS} ≡ get_or values j 0
    value_word i j same is_in = rw same (grind_qf only (valid.1.1.0.1 j omega))
""", finish(kernel, f"Held entry {rows} s c", types(rows), names,
            [f"(λ k is_in. a{q}_{i} k is_in ∙ sym (wanted_at {q} {i} k ({kernel.total(q, i) * LANES} + k) omega omega is_in))" for q, i in cells]), f"""
    by_row : (t : ℕ) (s : Registers) (c : Contents)
        → t < {rows}
        → Held entry t s c
{types("t")}        → ((s' : Registers)
            → Held entry (suc t) s' c
{types("(suc t)").replace("(s.vector", "(s'.vector").replace("        →", "            →")}            → From this test s' c)
        → From this row s c
    unfolding mixed fma32
    by_row t s c is_more now {names} again =
        let registers = now.registers in
        run (
{chr(10).join("          " + line for line in opening)}
              again _
                {held}
                {joined}{")" * (len(opening) + 1)}

    by_test : (left t : ℕ) (s : Registers) (c : Contents)
        → {rows} < t + left
        → Held entry t s c
{types("t")}        → From this test s c
    by_test zero t s c is_enough now {names} = absurd (omega now.registers)
    by_test (suc left) t s c is_enough now {names} =
        let registers = now.registers in
        run
          (λ is_done.
              let last : t ≡ {rows} = grind_qf in
              by_finish _ c (record {{ kept = now.kept; registers = omega; has_weights = now.has_weights; has_values = now.has_values; }})
              {moved},
            λ is_more.
              let more : t < {rows} = grind_qf in
              by_row t _ c more {held}
              {names}
              (λ s' next {names}. by_test left (suc t) s' c omega next {names}))
""", proof_end(kernel, "mixed", f"""  wanted-lt valid same i is_in = mixed-lt valid same.0 _ _ _ omega
""", f"""let loaded : (i j : ℕ) → i ≡ j → j < {count} → get_or to i 0 % {MODULUS} ≡ get_or to j 0 =
          λ i j same is_in. rw same (grind_qf only (valid.0.1 j omega)) in
        {"".join(line + " " for line in loads)}by_test valid entry omega (suc {rows}) 0 _ _ omega
            (record {{ kept = refl; registers = omega; has_weights = λ _. refl; has_values = λ _. refl; }})
            {starts}{")" * len(loads)}""", f"""
  mixed-lt : AreValid arguments → length to ≡ {count} → (q d t : ℕ) → q * {DIMENSIONS} + d < {count} → mixed to weights values q d t < {MODULUS}
  unfolding mixed fma32
  mixed-lt valid same q d zero is_in = valid.0.1 (q * {DIMENSIONS} + d) omega
  mixed-lt valid same q d (suc t) is_in = value-lt _
""")])


def proof(kernel):
    return proof_scores(kernel) if isinstance(kernel, Scores) else proof_values(kernel)


LOOPS = {"attention_scores": """
unfolding sums
score-loop-index-preserved known =
    let (same_end, done, left) = known.loop-index.invariant in
    (same_end,
      λ i is_done. grind (get_elem?-eq-get_or {A = ℕ} _ 0, get_or-set-ne, get_or-set_same),
      λ i is_left is_in. grind get_or-set-ne)

pub place_value-returns {𝓁} : needs.place_value-returns-goal {𝓁}
unfolding place_value
place_value-returns known = grind_qf

pub chain-returns {𝓁} : needs.chain-returns-goal {𝓁}
unfolding chain
chain-returns known = grind (get_elem?-eq-get_or {A = ℕ} _ 0)
""", "attention_values": """
mix-loop-index-preserved known =
    let (same_end, done, left) = known.loop-index.invariant in
    (same_end,
      λ i is_done. grind (known.loop-t.invariant, get_or-set-ne, get_or-set_same),
      λ i is_left is_in. grind get_or-set-ne)

pub mix-loop-t-init {𝓁} : needs.mix-loop-t-init-goal {𝓁}
unfolding mixed
mix-loop-t-init known =
    (omega, grind (known.loop-index.invariant.2, get_elem?-eq-get_or {A = ℕ} _ 0))

pub mix-loop-t-preserved {𝓁} : needs.mix-loop-t-preserved-goal {𝓁}
unfolding mixed
mix-loop-t-preserved known =
    (omega, grind (known.loop-t.invariant, get_elem?-eq-get_or {A = ℕ} _ 0))
"""}


def library(kernel):
    first, second = kernel.areas
    scores = isinstance(kernel, Scores)
    header = without(LIBRARY[:LIBRARY.index("pub tile-asm-by_hand")].replace("KERNEL", kernel.name), "mul_canon :", "first_nan_cons_yes :")
    header = header.replace("use cvt32, dot, fma32, group_value, mul32, sums",
                            "use add32, chain, fma32, place_value, sums" if scores else "use fma32, mixed")
    header = header.replace("Arithmetic use mul, mul_add", "Arithmetic use add, mul_add" if scores else "Arithmetic use mul_add")
    name = kernel.function
    quiet = LIBRARY[LIBRARY.index("pub quiet_nan-returns"):LIBRARY.index("pub x86_cvt32-returns")]
    fused = LIBRARY[LIBRARY.index("pub x86_fma32-returns"):LIBRARY.index("pub accumulate-returns")]
    return header + (ADDITION[2] if scores else "") + f"""pub {name}-asm-by_hand {{𝓁}} : assembly.{name} {{𝓁}}
{name}-asm-by_hand _ to {first} {second} valid same_length =
    Tile.implements {{𝓁}} to.old {first}.now {second}.now valid same_length

pub {name}-returns {{𝓁}} : needs.{name}-returns-goal {{𝓁}}
{name}-returns known i is_in =
    grind (known.loop-index.invariant.1, known.loop-index.invariant.2, known.end-to)

pub {name}-loop-index-preserved {{𝓁}} : needs.{name}-loop-index-preserved-goal {{𝓁}}{LOOPS[kernel.name]}
""" + quiet + (ADDITION[3] if scores else "") + fused.rstrip() + "\n"


def invariants(kernel):
    first, second = kernel.areas
    name = kernel.function
    scores = isinstance(kernel, Scores)
    count = kernel.lengths[0] if scores else kernel.queries * DIMENSIONS
    inner = "" if scores else f"""
  loop-t = λ now.
      (now.t ≤ now.rows)
      × (now.s ≡ mixed now.args.to.old now.args.weights.now now.args.values.now (now.index / {DIMENSIONS}) (now.index % {DIMENSIONS}) now.t);
  loop-t-measure = λ now. now.rows - now.t;"""
    return f"""from RattleGenerated.Prelude use ThisTarget
mod invariants ⦃this_target : ThisTarget⦄ where
from Prim.Native.Nat use ℕ, ◌%◌, ◌-◌, ◌/◌, ◌<◌, ◌≤◌
from Rattle.{kernel.name}.crate.given use {name}-given
from Rattle.{kernel.name}.specs use {"result_at" if scores else "mixed, result_at"}
from native.List use get_or, length
from std.Path use ◌≡◌

abbrev pub {name} {{𝓁}} : {name}-given {{𝓁, _}}
{name} = record {{
  loop-index = λ now.
      let to = now.args.to.old in
      (now.to.new ≡ now.args.to.new)
      × ((i : ℕ)
          → i < now.index
          → get_or now.to.old i 0 ≡ result_at to now.args.{first}.now now.args.{second}.now i)
      × ((i : ℕ) → now.index ≤ i → i < length to → get_or now.to.old i 0 ≡ get_or to i 0);
  loop-index-measure = λ now. {count} - now.index;{inner}
}}
"""


KERNELS = {kernel.name: kernel for kernel in (Scores(), Values())}

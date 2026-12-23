#!/usr/bin/env python3
"""Writes the kernels of proved_ptq1: schedules.py. Each one is a plan's name and its numbers.

A plan is by_digits COLUMNS SETS IN_MEMORY AHEAD for AVX-512. The theorem holds for all of them. A plan runs if its
registers exist, of which there are 32. This is the AVX-512 part of ../bet2_ptq1_0/schedules.py, with fewer plans."""
import pathlib

folder = pathlib.Path(__file__).parent / "proved_ptq1"
PROCESSOR = "x86-64-v4+vbmi2+vnni+vpopcntdq"
# Columns, sets, whether the outputs stay in memory, and how many bytes ahead the weights are fetched.
PLANS = [
    (1, 1, False, 0), (1, 1, False, 1920), (1, 1, False, 3840), (1, 2, False, 960), (1, 2, False, 1920), (1, 2, False, 3840),
    (2, 1, False, 1920), (2, 2, False, 1920), (3, 1, False, 1920), (4, 1, False, 1920), (4, 1, False, 3840),
    (4, 1, True, 1920), (4, 2, True, 1920), (5, 1, True, 1920), (6, 1, True, 1920), (7, 1, True, 1920), (8, 1, True, 1920),
    (8, 1, True, 3840),
]


def fits(columns, sets, in_memory):
    return 2 * columns * sets + (0 if in_memory else 2 * columns) <= 17


def name(plan):
    columns, sets, in_memory, ahead = plan
    return f"avx512_c{columns}_s{sets}" + ("_m" if in_memory else "") + (f"_f{ahead}" if ahead else "")


def term(plan):
    columns, sets, in_memory, ahead = plan
    return f"(by_digits {columns} {sets} {str(in_memory).lower()} {ahead})"


# The loops around the kernels, and the way from packed weights to PTQ1_0 ones.
WHOLE = """
/// Whether the packed matrix has the weights and the scales of the PTQ1_0 blocks, for every row.
#[total]
fn are_packed_TIER(blocks: &[u32], packed: &[u32], panels: usize, groups: usize) -> bool
    requires is_packed { length packed.now ≡ panels * (groups * WORDS) }
    requires is_blocks { length blocks.now ≡ panels * (SIZE * (groups * 7)) }
    ensures { result ≡ true → IsPacked TIER panels groups blocks.now packed.now }
{
    let mut panel = 0;
    while panel < panels {
        let mut row = 0;
        while row < SIZE {
            let mut group = 0;
            while group < groups {
                if !is_block(blocks, ((panel * SIZE + row) * groups + group) * 7, packed, panel * (groups * WORDS) + group * WORDS, row, IS_WIDE) {
                    return false;
                }
                group += 1;
            }
            row += 1;
        }
        panel += 1;
    }
    true
}

/// Adds the products of all panels and columns to `to`, by a kernel for most columns and one for those that it leaves.
/// `together` panels take turns, each with `run` records at a time.
#[total]
fn add_panels_TIER(to: &mut [u32], packed: &[u32], input: &[u32], tables: &[u32], panels: usize, columns: usize, groups: usize, input_row: usize, choice: Choice)
    requires are_matrices { AreMatrices TIER panels columns groups input_row to.old packed.now input.now tables.now }
    ensures { IsAt TIER panels columns groups input_row packed.now input.now to.old to.new (λ _ _. groups) }
{
    let main = kernel_columns(choice.main);
    let narrow = kernel_columns(choice.narrow);
    let mut first = 0;
    while first < panels {
        let last = if choice.together > 0 && choice.together < panels - first { first + choice.together } else { panels };
        let mut group = 0;
        while group < groups {
            let count = if choice.run > 0 && choice.run < groups - group { choice.run } else { groups - group };
            let mut panel = first;
            while panel < last {
                let (_, weights) = packed.split_at(panel * (groups * WORDS) + group * WORDS);
                let mut column = 0;
                while column < columns {
                    let rest = columns - column;
                    let (kind, wanted) = if main <= rest { (choice.main, main) } else { (choice.narrow, narrow) };
                    let width = if wanted == 0 || wanted > rest { 1 } else { wanted };
                    let (_, target) = to.split_at_mut(panel * (columns * SIZE) + column * SIZE);
                    let (_, source) = input.split_at(column * input_row + group * 40);
                    run_kernel(kind, target, weights, source, tables, count, input_row, width, IS_WIDE);
                    column += width;
                }
                panel += 1;
            }
            group += count;
        }
        first = last;
    }
}

/// Adds the product of PTQ1_0 weights to `to`, or returns false if a block of the inputs doesn't start from its negated
/// sum. The packed matrix stands for `blocks`, which nothing reads.
#[total]
fn multiply_ptq1_TIER(to: &mut [u32], blocks: &[u32], packed: &[u32], input: &[u32], tables: &[u32], panels: usize, columns: usize, groups: usize, input_row: usize, choice: Choice) -> bool
    requires are_matrices { AreMatrices TIER panels columns groups input_row to.old packed.now input.now tables.now }
    requires are_packed { IsPacked TIER panels groups blocks.now packed.now }
    ensures { result ≡ true → IsPtq1Product TIER panels columns groups input_row blocks.now input.now to.old to.new }
{
    let mut column = 0;
    while column < columns {
        if !are_sums(input, input_row, column, groups) {
            return false;
        }
        column += 1;
    }
    add_panels_TIER(to, packed, input, tables, panels, columns, groups, input_row, choice);
    true
}
"""

WHOLE_PROOFS = """
pub are_packed_TIER-loop-row-preserved {𝓁} : needs.are_packed_TIER-loop-row-preserved-goal {𝓁}
are_packed_TIER-loop-row-preserved known =
    let args = known.args in
    let panel = known.loop-panel.panel in
    let row = known.loop-row.row in
    (omega (known.row.is, known.loop-row-test.is),
      λ r group is_done is_group. extend (λ row. (group : ℕ) → group < args.groups
          → IsBlock TIER args.blocks.now (block_at args.groups (panel * SIZE + row) group) args.packed.now (panel * (args.groups * WORDS) + group * WORDS) row)
        row known.row.result (omega known.row.is) (λ r less group is_group. known.loop-row.invariant.1 r group less is_group)
        (λ group is_group. known.loop-group.invariant.1 group (omega (is_group, known.loop-group-test.is))) r is_done group is_group)

pub are_packed_TIER-loop-panel-preserved {𝓁} : needs.are_packed_TIER-loop-panel-preserved-goal {𝓁}
are_packed_TIER-loop-panel-preserved known =
    let args = known.args in
    let panel = known.loop-panel.panel in
    (omega (known.panel.is, known.loop-panel-test.is),
      λ p row group is_panel is_row is_group.
        extend (λ panel. IsBlock TIER args.blocks.now (block_at args.groups (panel * SIZE + row) group) args.packed.now (panel * (args.groups * WORDS) + group * WORDS) row)
          panel known.panel.result (omega known.panel.is) (λ p less. known.loop-panel.invariant.1 p row group less is_row is_group)
          (known.loop-row.invariant.1 row group (omega (is_row, known.loop-row-test.is)) is_group) p is_panel)

pub add_panels_TIER-run_kernel-requires {𝓁} : needs.add_panels_TIER-run_kernel-requires-goal {𝓁}
add_panels_TIER-run_kernel-requires known =
    let args = known.args in
    let need = known.requires.are_matrices in
    let to = known.loop-column.to in
    let panel = known.loop-panel.panel in
    let column = known.loop-column.column in
    let group = known.loop-group.group in
    let count = known.after-if-run-gt0.count in
    let width = known.after-if-wanted-eq0.width in
    let last : known.after-if-together-gt0.last ≤ args.panels = grind in
    let is_panel : panel < args.panels = omega (last, known.loop-panel-test.is) in
    let in_columns : column + width ≤ args.columns = grind in
    let in_groups : group + count ≤ args.groups = grind in
    let fits = kernel_fits_TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now to args.tables.now
      panel column width group count (known.loop-column.invariant.2.0 ∙ need.0) is_panel in_columns in_groups need.1 need.2 need.3 need.4 in
    subst (λ l. Fits TIER width args.input_row l known.split_at-weights.result.1.now known.split_at-source.result.1.now args.tables.now count)
      (sym known.split_at_mut-target.ensures.rest)
      (subst (λ l. Fits TIER width args.input_row (drop (panel * (args.columns * SIZE) + column * SIZE) to) l known.split_at-source.result.1.now args.tables.now count)
        (sym known.split_at-weights.ensures.rest)
        (subst (λ l. Fits TIER width args.input_row (drop (panel * (args.columns * SIZE) + column * SIZE) to)
            (drop (panel * (args.groups * WORDS) + group * WORDS) args.packed.now) l args.tables.now count)
          (sym known.split_at-source.ensures.rest) fits))

pub add_panels_TIER-loop-column-preserved {𝓁} : needs.add_panels_TIER-loop-column-preserved-goal {𝓁}
add_panels_TIER-loop-column-preserved known =
    let args = known.args in
    let need = known.requires.are_matrices in
    let to = known.loop-column.to in
    let first = known.loop-first.first in
    let last = known.after-if-together-gt0.last in
    let panel = known.loop-panel.panel in
    let column = known.loop-column.column in
    let group = known.loop-group.group in
    let count = known.after-if-run-gt0.count in
    let width = known.after-if-wanted-eq0.width in
    let is_last : last ≤ args.panels = grind in
    let is_panel : panel < args.panels = omega (is_last, known.loop-panel-test.is) in
    let in_columns : column + width ≤ args.columns = grind in
    let in_groups : group + count ≤ args.groups = grind in
    let at = panel * (args.columns * SIZE) + column * SIZE in
    let weights = panel * (args.groups * WORDS) + group * WORDS in
    let from = column * args.input_row + group * 40 in
    let old = known.loop-column.invariant in
    let target = known.split_at_mut-target in
    let new = known.borrow-run_kernel.new in
    let is_product : IsProduct TIER width args.input_row (drop at to) (drop weights args.packed.now) (drop from args.input.now) count new =
      subst (λ l. IsProduct TIER width args.input_row (drop at to) (drop weights args.packed.now) l count new)
        known.split_at-source.ensures.rest
        (subst (λ l. IsProduct TIER width args.input_row (drop at to) l known.split_at-source.result.1.now count new)
          known.split_at-weights.ensures.rest
          (subst (λ l. IsProduct TIER width args.input_row l known.split_at-weights.result.1.now known.split_at-source.result.1.now count new)
            target.ensures.rest known.run_kernel.ensures.value)) in
    let made : known.borrow-split_at_mut.new ≡ take at to ++ new =
      target.ensures.writes_back
      ∙ ap (◌++ target.result.1.new) (known.end-value-field-0 ∙ target.ensures.front)
      ∙ ap (take at to ++◌) known.end-target in
    let done = turns args.groups first last group (group + count) panel in
    let next = adds_next_TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now to args.tables.now
      panel column width group count (old.2.0 ∙ need.0) is_panel in_columns in_groups args.to.old known.borrow-split_at_mut.new new
      (done column) (done (column + width)) old.2
      (known.borrow-run_kernel.length ∙ ap length target.ensures.rest) known.borrow-split_at_mut.length made is_product
      (λ c is_from _. not_yet args.groups first last group (group + count) panel column known.loop-panel.invariant.1 known.loop-panel-test.is c is_from)
      (λ c _ is_to. had_turn args.groups first last group (group + count) panel (column + width) known.loop-panel.invariant.1 known.loop-panel-test.is c is_to)
      (λ p c _ way. no_turn args.groups first last group (group + count) panel column known.loop-panel.invariant.1 known.loop-panel-test.is width p c way) in
    (old.0, omega (known.column.is, in_columns),
      subst (λ n. IsAt TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now args.to.old
          known.borrow-split_at_mut.new (done n))
        (sym known.column.is) next)

pub multiply_ptq1_TIER-returns {𝓁} : needs.multiply_ptq1_TIER-returns-goal {𝓁}
multiply_ptq1_TIER-returns known _ =
    let args = known.args in
    subst (λ l. IsPtq1Product TIER args.panels args.columns args.groups args.input_row args.blocks.now args.input.now args.to.old l) (sym known.end-to)
      (is_ptq1_TIER args.panels args.columns args.groups args.input_row args.blocks.now args.packed.now args.input.now args.to.old _
        known.requires.are_packed (λ column is_column. known.loop-column.invariant.1 column (omega (is_column, known.loop-column-test.is)) is_column) known.add_panels_TIER.ensures.value)
"""

INVARIANTS = """
abbrev pub are_packed_TIER {𝓁} : are_packed_TIER-given {𝓁, _}
are_packed_TIER = record {
  loop-panel = λ now.
      let args = now.args in
      (now.panel ≤ args.panels)
      × ((panel row group : ℕ) → panel < now.panel → row < SIZE → group < args.groups
        → IsBlock TIER args.blocks.now (block_at args.groups (panel * SIZE + row) group) args.packed.now (panel * (args.groups * WORDS) + group * WORDS) row);
  loop-panel-measure = λ now. now.panels - now.panel;
  loop-row = λ now.
      let args = now.args in
      (now.row ≤ SIZE)
      × ((row group : ℕ) → row < now.row → group < args.groups
        → IsBlock TIER args.blocks.now (block_at args.groups (now.panel * SIZE + row) group) args.packed.now (now.panel * (args.groups * WORDS) + group * WORDS) row);
  loop-row-measure = λ now. SIZE - now.row;
  loop-group = λ now.
      let args = now.args in
      (now.group ≤ args.groups)
      × ((group : ℕ) → group < now.group
        → IsBlock TIER args.blocks.now (block_at args.groups (now.panel * SIZE + now.row) group) args.packed.now (now.panel * (args.groups * WORDS) + group * WORDS) now.row);
  loop-group-measure = λ now. now.groups - now.group;
}

abbrev pub add_panels_TIER {𝓁} : add_panels_TIER-given {𝓁, _}
add_panels_TIER = record {
  loop-first = λ now.
      let args = now.args in
      (now.to.new ≡ args.to.new)
      × (now.first ≤ args.panels)
      × IsAt TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now args.to.old now.to.old
          (turns args.groups now.first now.first 0 0 now.first 0);
  loop-first-measure = λ now. now.panels - now.first;
  loop-group = λ now.
      let args = now.args in
      (now.to.new ≡ args.to.new)
      × (now.group ≤ args.groups)
      × IsAt TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now args.to.old now.to.old
          (turns args.groups now.first now.last now.group now.group now.first 0);
  loop-group-measure = λ now. now.groups - now.group;
  loop-panel = λ now.
      let args = now.args in
      (now.to.new ≡ args.to.new)
      × (now.first ≤ now.panel)
      × (now.panel ≤ now.last)
      × IsAt TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now args.to.old now.to.old
          (turns args.groups now.first now.last now.group (now.group + now.count) now.panel 0);
  loop-panel-measure = λ now. now.last - now.panel;
  loop-column = λ now.
      let args = now.args in
      (now.to.new ≡ args.to.new)
      × (now.column ≤ args.columns)
      × IsAt TIER args.panels args.columns args.groups args.input_row args.packed.now args.input.now args.to.old now.to.old
          (turns args.groups now.first now.last now.group (now.group + now.count) now.panel now.column);
  loop-column-measure = λ now. now.columns - now.column;
}

abbrev pub multiply_ptq1_TIER {𝓁} : multiply_ptq1_TIER-given {𝓁, _}
multiply_ptq1_TIER = record {
  loop-column = λ now.
      let args = now.args in
      (now.column ≤ args.columns)
      × ((column : ℕ) → column < now.column → column < args.columns → AreSums args.input.now args.input_row column args.groups);
  loop-column-measure = λ now. now.columns - now.column;
}
"""


def with_numbers(text):
    return text.replace("TIER", "avx512").replace("SIZE", "32").replace("WORDS", "240").replace("IS_WIDE", "true")


def between(path, start, end, text):
    whole = path.read_text()
    head, rest = whole.split(start + "\n", 1)
    _, tail = rest.split(end + "\n", 1)
    path.write_text(head + start + "\n" + text + end + "\n" + tail)


def main():
    assert all(fits(*plan[:3]) for plan in PLANS)
    parameters = "to: &mut [u32], packed: &[u32], input: &[u32], tables: &[u32], groups: usize, input_row: usize"
    given = "to, packed, input, tables, groups, input_row"
    code, proofs = "\n", "\n"
    for plan in PLANS:
        columns = plan[0]
        code += f"""#[total]
asm fn {name(plan)}({parameters})
    requires {{ Fits avx512 {columns} input_row to.old packed.now input.now tables.now groups }}
    ensures {{ IsProduct avx512 {columns} input_row to.old packed.now input.now groups to.new }}
    for "{PROCESSOR}" {{ body {term(plan)} }}
{{ multiply({given}, {columns}, true) }}

"""
        proofs += f"""pub {name(plan)}-asm-by_hand {{𝓁}} : assembly.{name(plan)} {{𝓁}}
{name(plan)}-asm-by_hand _ to packed input tables groups input_row =
    implements {term(plan)} refl to.old packed.now input.now tables.now groups input_row

"""
    arms = lambda f: "".join(f"        {i} => {f(plan)},\n" for i, plan in enumerate(PLANS))
    code += f"""/// How many kernels there are. Any other number means the scalar reference.
pub const KINDS: usize = {len(PLANS)};

/// How many inputs a kernel takes at once.
#[total]
pub fn kernel_columns(kind: usize) -> usize {{
    match kind {{
{arms(lambda plan: plan[0])}        _ => 0,
    }}
}}

pub fn kernel_name(kind: usize) -> &'static str {{
    match kind {{
{arms(lambda plan: f'"{name(plan)}"')}        _ => "scalar",
    }}
}}

"""
    parameters = f"(kind: usize, {parameters}, columns: usize, is_wide: bool)"
    contract = """    requires { Fits (tier_of is_wide) columns input_row to.old packed.now input.now tables.now groups }
    ensures { IsProduct (tier_of is_wide) columns input_row to.old packed.now input.now groups to.new }
"""
    rows = "".join(f"        {i} if columns == {plan[0]} && is_wide => {name(plan)}({given}),\n" for i, plan in enumerate(PLANS))
    code += f"""/// Runs kernel `kind` if it takes this many inputs, and the reference if not.
#[total]
fn run_kernel{parameters}
{contract}{{
    match kind {{
{rows}        _ => multiply({given}, columns, is_wide),
    }}
}}

"""
    between(folder / "src/lib.rt", "// ---- Written by schedules.py", "// ---- End", code)
    between(folder / "proofs/Lib.antt", "-- Written by schedules.py", "-- End", proofs)
    between(folder / "src/lib.rt", "// ---- Whole matrices, written by schedules.py", "// ---- End of whole matrices", with_numbers(WHOLE) + "\n")
    between(folder / "proofs/Lib.antt", "-- Whole matrices, written by schedules.py", "-- End of whole matrices", with_numbers(WHOLE_PROOFS) + "\n")
    between(folder / "proofs/Invariants.antt", "-- Written by schedules.py", "-- End", with_numbers(INVARIANTS))
    print(len(PLANS), "schedules")


main()

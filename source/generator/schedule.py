"""Tiled SIMD schedules for the integer matrix kernels.

A schedule is a list of blocks. Each block starts at a label and holds instructions in Rattle's
`machine_code` notation, so the assembly text, the C benchmark and the proof all read one source.

The tile multiplies `positions` input columns by `panels` groups of `lanes` rows, over one section
of 256 weights: 8 groups of 32, each with its own multiplier, bias and input scale.
Weight bytes are unsigned codes; input bytes are signed.
"""
from dataclasses import dataclass, field

GROUPS = 8          # groups of 32 weights in one section
QUADS = 8           # 4-byte words of weights per row in one group


@dataclass(frozen=True)
class Tier:
    """What a processor offers to a schedule."""
    name: str
    processor: str
    lanes: int              # 32-bit lanes in one register
    registers: int
    register_prefix: str

    def dot(self, total, codes, inputs, temporary=None):
        """total += sum of 4 products of an unsigned and a signed byte, in each lane."""
        r = self.register
        if self.name == "v4":
            return [f"vpdpbusd {r(total)} {r(codes)} {r(inputs)}"]
        # AVX2 has no single instruction. Codes stay below 64, so that a pair of products fits
        # 16 bits and `vpmaddubsw` can't saturate. The register `ones` holds 16-bit ones.
        product, ones = temporary
        return [f"vpmaddubsw {r(product)} {r(codes)} {r(inputs)}",
                f"vpmaddwd {r(product)} {r(product)} {r(ones)}",
                f"vpaddd {r(total)} {r(total)} {r(product)}"]

    def register(self, index):
        assert index < self.registers, f"{self.name} has no register {index}"
        return f"{self.register_prefix}{index}"

    def load(self, to, place):
        return f"{'vmovdqu32' if self.name == 'v4' else 'vmovdqu'} {self.register(to)} {place}"

    def store(self, place, source):
        return f"{'vmovdqu32' if self.name == 'v4' else 'vmovdqu'} {place} {self.register(source)}"

    def clear(self, to):
        r = self.register(to)
        return f"{'vpxord' if self.name == 'v4' else 'vpxor'} {r} {r} {r}"


V4 = Tier("v4", "x86-64-v4+vbmi2+vnni+vpopcntdq", 16, 32, "zmm")
V3 = Tier("v3", "x86-64-v3", 8, 16, "ymm")


@dataclass
class Block:
    label: str
    instructions: list = field(default_factory=list)


@dataclass(frozen=True)
class Tile:
    """The shape of one kernel and the layout of its three slices, counted in 32-bit words.

    to       [position][panel][lane]                        running sums (binary32 bits)
    weights  [group]{ [quad][panel][lane] codes, [panel][lane] multipliers, [panel][lane] biases }
    input    [group]{ [quad][position] bytes, [position] totals, [position] scales }

    With `halves == 2`, quads 4..8 belong to a second sum per group that carries its own bias
    product, and `totals` holds the first value of both integer sums.
    """
    name: str
    tier: Tier
    positions: int
    panels: int
    halves: int = 1

    @property
    def lanes(self):
        return self.tier.lanes

    @property
    def rows(self):
        return self.panels * self.lanes

    @property
    def cells(self):
        return self.positions * self.panels

    @property
    def output_words(self):
        return self.positions * self.rows

    @property
    def group_codes(self):
        return QUADS * self.rows

    @property
    def group_weights(self):
        return self.group_codes + 2 * self.rows

    @property
    def group_input(self):
        return (QUADS + self.halves + 1) * self.positions

    @property
    def quads_per_half(self):
        return QUADS // self.halves

    # Registers: sums first, then one input register per position, then the temporaries.
    def total(self, half, position, panel):
        return (half * self.positions + position) * self.panels + panel

    def input_register(self, position):
        return self.halves * self.cells + position

    @property
    def scale_register(self):
        return self.input_register(0)

    @property
    def bias_register(self):
        return self.input_register(1)

    def start_word(self, half, position):
        """Where a group's input holds the first value of an integer sum, if `halves == 2`."""
        return (QUADS + half) * self.positions + position

    @property
    def temporary(self):
        return self.halves * self.cells + self.positions


def place(base, index, words):
    return f"(indexed {base} {index} 4 {4 * words})"


def tile_blocks(tile):
    """One pass over a section. Every label starts a new lemma of the proof."""
    tier, lanes, r = tile.tier, tile.lanes, tile.tier.register
    spare = (tile.temporary + 1, tile.temporary + 2) if tier.name == "v3" else None
    entry = Block("", ["mov rax (imm 0)", "mov rcx (imm 0)", "mov r9 (imm 0)", "mov r10 (imm 0)"])
    if spare:
        entry.instructions += ["mov r11d (imm 0x00010001)", f"vmovd xmm{spare[1]} r11d",
                               f"vpbroadcastd {r(spare[1])} xmm{spare[1]}"]
    blocks = [entry]

    group = Block("group")
    for half in range(tile.halves):
        for position in range(tile.positions):
            for panel in range(tile.panels):
                total = tile.total(half, position, panel)
                group.instructions.append(tier.clear(total) if tile.halves == 1 else (
                    f"vpbroadcastd {r(total)} " + place("r8", "r9", tile.start_word(half, position))))
    group.instructions.append("mov r11 (imm 0)")
    blocks.append(group)

    for half in range(tile.halves):
        quad = Block(f"quad_{half}")
        for position in range(tile.positions):
            quad.instructions.append(
                f"vpbroadcastd {r(tile.input_register(position))} " + place("r8", "r9", position))
        for panel in range(tile.panels):
            quad.instructions.append(tier.load(tile.temporary, place("rdx", "r10", panel * lanes)))
            for position in range(tile.positions):
                quad.instructions += tier.dot(tile.total(half, position, panel), tile.temporary,
                                              tile.input_register(position), spare)
        quad.instructions += [f"add r9 (imm {tile.positions})", f"add r10 (imm {tile.rows})",
                              "add r11 (imm 1)"]
        blocks += [quad, Block(f"quad_test_{half}", [
            f"cmp r11 (imm {(half + 1) * tile.quads_per_half})", f"jb quad_{half}"])]

    # r9 is now at the group's totals, and r10 at its multipliers. rcx stays 0.
    scale, product, bias_total = tile.scale_register, tile.temporary, tile.bias_register
    for position in range(tile.positions):
        for panel in range(tile.panels):
            cell = Block(f"cell_{position * tile.panels + panel}")
            if panel == 0:
                cell.instructions.append(f"vpbroadcastd {r(scale)} " + place(
                    "r8", "r9", tile.halves * tile.positions + position))
                if tile.halves == 1:
                    cell.instructions.append(
                        f"vpbroadcastd {r(bias_total)} " + place("r8", "r9", position))
            total, sum_place = tile.total(0, position, panel), place("rdi", "rcx", position * tile.rows + panel * lanes)
            multipliers = place("rdx", "r10", panel * lanes)
            biases = place("rdx", "r10", tile.rows + panel * lanes)
            cell.instructions.append(f"vcvtdq2ps {r(total)} {r(total)}")
            if tile.halves == 1:
                cell.instructions.append(f"vmulps {r(product)} {r(bias_total)} {biases}")
            else:
                other = tile.total(1, position, panel)
                cell.instructions += [f"vcvtdq2ps {r(other)} {r(other)}",
                                      f"vmulps {r(product)} {r(other)} {biases}"]
            cell.instructions += [f"vfmadd231ps {r(product)} {r(total)} {multipliers}",
                                  f"vfmadd213ps {r(product)} {r(scale)} {sum_place}",
                                  tier.store(sum_place, product)]
            blocks.append(cell)
    blocks.append(Block("group_end", [
        f"add r9 (imm {(tile.halves + 1) * tile.positions})", f"add r10 (imm {2 * tile.rows})",
        "add rax (imm 1)", f"cmp rax (imm {GROUPS})", "jb group", "vzeroupper", "ret"]))
    return blocks


TILES = {
    "tile_q4": Tile("tile_q4", V4, 6, 4),
    "tile_q6": Tile("tile_q6", V4, 3, 4, halves=2),
}

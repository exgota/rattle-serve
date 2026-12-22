"""Turns `machine_code` lines into GNU assembler text, to time a schedule before proving it."""
import re

NARROW = {"r9": "r9d", "r11": "r11d"}


def operand(text):
    text = text.strip()
    if match := re.fullmatch(r"\(imm (\w+)\)|(\d+)", text):
        return match.group(1) or match.group(2)
    if match := re.fullmatch(r"\(indexed (\w+) (\w+) (\d+) (\d+)\)", text):
        base, index, scale, offset = match.groups()
        return f"[{base} + {index}*{scale} + {offset}]"
    if match := re.fullmatch(r"\(at (\w+) (\d+)\)", text):
        return f"[{match.group(1)} + {match.group(2)}]"
    return text


def instruction(line, prefix):
    name, _, rest = line.partition(" ")
    if name.startswith("j"):
        return f"{name} {prefix}_{rest}"
    if name == "prefetcht0":
        return f"{name} byte ptr {operand(rest)}"
    parts = re.findall(r"\([^)]*\)|\S+", rest)
    return f"{name} " + ", ".join(operand(part) for part in parts)


def function(name, lines):
    """`lines` are the comma-free items of one `machine_code` list."""
    out = [".p2align 6", f".globl {name}", f"{name}:"]
    for line in lines:
        if line.startswith("label "):
            out.append(f"{name}_{line[6:]}:")
        else:
            out.append("  " + instruction(line, name))
    return "\n".join(out) + "\n"


def lines_of(blocks):
    lines = []
    for block in blocks:
        if block.label:
            lines.append(f"label {block.label}")
        lines += block.instructions
    return lines


def lines_in_source(path):
    """The first `machine_code` list of a Rattle source file."""
    text = open(path).read()
    body = text[text.index("machine_code [\n") + len("machine_code ["):]
    body = body[:body.index("\n        ]")]
    return [line.strip().rstrip(",") for line in body.splitlines() if line.strip()]

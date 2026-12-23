#!/usr/bin/env python3
"""Draws assets/benchmarks.png, 4:5, from ternary/results. Needs resvg on the PATH: render_benchmarks.py [--svg FILE]"""
import csv, pathlib, statistics, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE.parent / "ternary/results"
WIDTH, HEIGHT, LEFT, RIGHT = 1080, 1350, 64, 1016
RED, INK, GRAY, MUTED, LINE = "#FF3B0A", "#0B0B0C", "#C9CDD4", "#55595F", "#DADDE2"
BAR, BAR_LEFT, BAR_WIDTH, PITCH = 31, 64, 640, 148
GROUPS = [("9B", "Intel Ice Lake", "ice_lake/9b_8_threads.csv"), ("9B", "Intel Sapphire Rapids", "sapphire_rapids/9b_8_threads.csv"),
          ("9B", "AMD EPYC Zen 4", "zen4/9b_8_threads.csv"),
          ("27B", "Intel Ice Lake", "ice_lake/27b_8_threads.csv"), ("27B", "AMD EPYC Zen 4", "zen4/27b_8_threads.csv")]


def numbers(name):
    arms = {}
    for row in csv.DictReader(open(RESULTS / name)):
        arms.setdefault(row["arm"], {})[int(row["prompt"])] = float(row["decode_tokens_per_s"])
    ours, theirs = arms["rattle"], arms["openset"]
    both = sorted(ours.keys() & theirs.keys())
    middle = statistics.median
    return middle(ours[i] for i in both), middle(theirs[i] for i in both), 100 * middle(ours[i] / theirs[i] for i in both), len(both)


def text(x, y, words, size, color=INK, weight=500, anchor="start", spacing=0):
    return f'<text x="{x}" y="{y}" font-family="Helvetica Neue, Helvetica, Arial" font-size="{size}" font-weight="{weight}" letter-spacing="{spacing}" text-anchor="{anchor}" fill="{color}">{words}</text>'


def box(x, y, width, height, color):
    return f'<rect x="{x}" y="{y}" width="{width:.1f}" height="{height}" fill="{color}"/>'


def draw():
    rows = [(*group[:2], *numbers(group[2])) for group in GROUPS]
    scale = BAR_WIDTH / max(row[2] for row in rows)
    parts = [box(0, 0, WIDTH, HEIGHT, "#FFFFFF"), text(LEFT - 3, 112, "rattle-serve v0.8", 72, INK, 700, spacing=-1.5),
             text(LEFT, 160, "Ternary-Bonsai-2 on 8 CPU threads, against openset-llm 0.3.8", 28, MUTED),
             text(LEFT, 197, "Speculative decoding, median tokens per second", 28, MUTED),
             box(LEFT, 226, RIGHT - LEFT, 4, INK)]
    top = 252
    for index, (model, chip, ours, theirs, percent, count) in enumerate(rows):
        y = top + index * PITCH
        if index:
            parts.append(box(LEFT, y - 9, RIGHT - LEFT, 1.5, LINE))
        parts.append(text(LEFT, y + 26, f'{model} <tspan fill="{MUTED}" font-weight="500">{chip}</tspan>', 28, INK, 700))
        for place, (name, value, color, ink) in enumerate((("rattle-serve", ours, RED, "#FFFFFF"), ("openset-llm", theirs, GRAY, INK))):
            at = y + 42 + place * (BAR + 4)
            length = value * scale
            parts.append(box(BAR_LEFT, at, length, BAR, color))
            if length > 250:
                parts.append(text(BAR_LEFT + 14, at + 23, name, 22, ink, 600))
                parts.append(text(BAR_LEFT + length - 12, at + 23, f"{value:.1f}", 25, ink, 700, "end"))
            else:
                parts.append(text(BAR_LEFT + length + 12, at + 23, f'{value:.1f} <tspan fill="{MUTED}" font-weight="500" font-size="22">{name}</tspan>', 25, INK, 700))
        parts.append(text(RIGHT, y + 82, f"{percent - 100:+.1f}%", 52, RED, 700, "end", -0.5))
        parts.append(text(RIGHT, y + 110, f"{'faster' if percent > 100 else 'slower'}, median of {count} pairs", 21, MUTED, 500, "end"))
    y = top + len(rows) * PITCH - 6
    parts.append(box(LEFT, y, RIGHT - LEFT, 4, INK))
    facts = PILLARS
    for index, (figure, heading, detail) in enumerate(facts):
        at = y + 4 + index * 86
        if index:
            parts.append(box(LEFT, at, RIGHT - LEFT, 1.5, LINE))
        parts += [text(LEFT - 2, at + 58, figure, 46, INK, 700, spacing=-0.5), text(356, at + 38, heading, 27, INK, 700), text(356, at + 69, detail, 23, MUTED)]
    parts += [box(LEFT, y + 262, RIGHT - LEFT, 1.5, LINE), text(LEFT, y + 299, "Virtual machines, 8 vCPUs. Ranges and losses: README", 22, MUTED),
              text(RIGHT, y + 299, "github.com/exgota/rattle-serve", 22, RED, 700, "end")]
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">{"".join(parts)}</svg>'


PILLARS = [("24 of 24", "Replies identical on every processor", "Also with speculation off, wherever that was run"),
           ("18 kernels", "Proved down to x86-64 machine code", "Matrix products only. The rest is tested, not proved"),
           ("7.17 GiB", "Highest peak memory of the 27B", "On Zen 4, where openset-llm took 7.97 GiB")]

if __name__ == "__main__":
    picture = draw()
    with tempfile.TemporaryDirectory() as folder:
        source = pathlib.Path(folder) / "chart.svg"
        source.write_text(picture)
        subprocess.run(["resvg", "--width", "2160", source, HERE / "benchmarks.png"], check=True)

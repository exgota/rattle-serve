#!/usr/bin/env python3
"""Checks and races the ternary engine. Standard library only. reproduce.sh prepares what `equal` and `race` need.

  bench.py equal WORK MODEL [--threads N] [--prompts LIST]     speculative and plain replies, bit for bit
  bench.py race  WORK MODEL [--threads N] [--prompts LIST] [--plain] [--out FILE]     paired against openset-llm
  bench.py table FILE...                                        summarizes CSV files that `race` wrote

MODEL is 9b or 27b. LIST is like 0,3,6 or 0:24. The 24 prompts and the draft layer's token list are openset-llm's own files,
which are read from its pinned checkout in WORK and not copied into this repository."""
import argparse, csv, hashlib, json, os, pathlib, re, signal, statistics, subprocess, sys, time, urllib.request

PROGRAM = pathlib.Path(__file__).resolve().parents[2] / "bin/rattle-serve-ternary-linux-x86_64-v4"
FIELDS = ["model", "threads", "arm", "prompt", "id", "prompt_tokens", "reply_tokens", "prefill_tokens_per_s", "decode_tokens_per_s", "drafted", "accepted", "ready_s", "reply_sha256"]
LONG_PROMPT = 1000


def prompts_of(work):
    return [json.loads(line) for line in open(work / "openset-llm/bench/prompts24.jsonl")]


def one_line(messages):
    """The chat template with thinking off, as one line for the engine's standard input."""
    text = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>\n" for m in messages) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t") + "\n"


def engine(work, model, threads, lines, tokens, *options):
    folder = work / "home/models"
    file = folder / "model.gguf" if model == "27b" else folder / model / "model.gguf"
    command = [PROGRAM, file, folder / f"{model}.cache", "generate", "--threads", threads, "--predict", tokens, *options]
    run = subprocess.run([str(word) for word in command], input="".join(lines).encode(), capture_output=True)
    text = run.stdout.decode()
    if run.returncode:
        sys.exit(f"the engine failed: {text[-500:]}{run.stderr.decode()[-500:]}")
    return text


def equal(work, model, threads, chosen, tokens):
    prompts = prompts_of(work)
    lines = [one_line(prompts[i]["messages"]) for i in chosen]
    keep = lambda text: [line for line in text.splitlines() if line.startswith(("output ", "digest "))]
    speculative = keep(engine(work, model, threads, lines, tokens, "--digest"))
    plain = keep(engine(work, model, threads, lines, tokens, "--digest", "--depth", 0))
    if len(plain) != 2 * len(chosen):
        sys.exit("the engine didn't answer every prompt")
    wrong = 0
    for at, index in enumerate(chosen):
        same = speculative[2 * at:2 * at + 2] == plain[2 * at:2 * at + 2]
        wrong += not same
        print(f"{'equal    ' if same else 'DIFFERENT'} prompt {index:2} {prompts[index]['id']}: {len(plain[2 * at].split()) - 3} tokens, digest of all logits {plain[2 * at + 1].split()[-1]}")
    print(f"{model}, {threads} threads: speculative and plain replies have the same tokens and the same logits, bit for bit, on {len(chosen) - wrong} of {len(chosen)} prompts")
    return wrong


class Reference:
    """openset-llm's server with its own defaults, which speculate. It stays up and idle between its turns."""

    def __init__(self, work, model, threads, port, plain):
        self.port = port
        command = ["./openset-llm/serve", "--model", model, "--port", str(port), "--threads", str(threads), "--no-webui"] + ["--no-spec"] * plain
        self.process = subprocess.Popen(command, cwd=work, env=dict(os.environ, OPENSET_LLM_HOME=str(work / "home")), stdout=open(work / f"server.{port}.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except OSError:
                if self.process.poll() is not None:
                    sys.exit(f"openset-llm ended, see {work}/server.{port}.log")
                time.sleep(0.1)
        self.ask([{"role": "user", "content": "Say hi."}], 8)

    def ask(self, messages, tokens):
        body = {"messages": messages, "max_tokens": tokens, "temperature": 0, "seed": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        reply = json.load(urllib.request.urlopen(request, timeout=900))
        t = reply["timings"]
        return dict(prompt_tokens=t["prompt_n"], reply_tokens=t["predicted_n"], prefill_tokens_per_s=t["prompt_per_second"], decode_tokens_per_s=t["predicted_per_second"],
                    drafted=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0), text=reply["choices"][0]["message"]["content"])


def ask_engine(work, model, threads, messages, tokens, plain):
    text = engine(work, model, threads, [one_line(messages)], tokens, *(["--depth", 0] if plain else []))
    speed = re.search(r"^speed 0 prompt (\d+) tokens (\S+) per s decode (\d+) tokens (\S+) per s", text, re.M)
    drafts = re.search(r"^drafts 0 .* proposed (\d+) accepted (\d+)", text, re.M)
    raw = re.search(r"^text 0 (.*)", text, re.M)[1]
    reply = re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m[1], m[1]), raw).removesuffix("<|im_end|>")
    return dict(prompt_tokens=int(speed[1]), reply_tokens=int(speed[3]) + 1, prefill_tokens_per_s=float(speed[2]), decode_tokens_per_s=float(speed[4]),
                drafted=int(drafts[1]), accepted=int(drafts[2]), ready_s=float(re.search(r"^ready (\S+)", text, re.M)[1]), text=reply)


def race(work, model, threads, chosen, tokens, plain, out):
    prompts, servers = prompts_of(work), {}
    arms = ["rattle", "openset"] + ["rattle_plain", "openset_plain"] * plain
    try:
        for port, arm in enumerate((a for a in arms if a.startswith("openset")), 18090):
            servers[arm] = Reference(work, model, threads, port, arm.endswith("plain"))
        with open(out, "w", newline="") as file:
            rows = csv.DictWriter(file, FIELDS)
            rows.writeheader()
            for index in chosen:
                messages, shown = prompts[index]["messages"], []
                turn = index % len(arms)     # the order turns from prompt to prompt
                for arm in arms[turn:] + arms[:turn]:
                    got = servers[arm].ask(messages, tokens) if arm in servers else ask_engine(work, model, threads, messages, tokens, arm.endswith("plain"))
                    got["reply_sha256"] = hashlib.sha256(got.pop("text").encode()).hexdigest()
                    rows.writerow(dict(model=model, threads=threads, arm=arm, prompt=index, id=prompts[index]["id"], **got))
                    file.flush()
                    shown.append(f"{arm} {got['decode_tokens_per_s']:.1f}")
                print(f"prompt {index:2} {prompts[index]['id']}: {', '.join(sorted(shown))} tokens/s", flush=True)
    finally:
        for server in servers.values():
            os.killpg(server.process.pid, signal.SIGTERM)
    table([out])


def table(paths):
    rows = {}
    for path in paths:
        for row in csv.DictReader(open(path)):
            rows.setdefault((path, row["model"], int(row["threads"])), {}).setdefault(row["arm"], {})[int(row["prompt"])] = row
    middle = statistics.median
    spread = lambda numbers, digits=1: f"{middle(numbers):.{digits}f} [{min(numbers):.{digits}f}-{max(numbers):.{digits}f}]"
    for (path, model, threads), arms in rows.items():
        print(f"\n{path}: {model}, {threads} threads")
        for arm, of in arms.items():
            number = lambda name: [float(row[name]) for row in of.values()]
            drafted, accepted = sum(number("drafted")), sum(number("accepted"))
            print(f"  {arm:13} {len(of):2} prompts, decode {spread(number('decode_tokens_per_s'))} tokens/s, prompt reading median {middle(number('prefill_tokens_per_s')):.1f}"
                  + (f", drafts accepted {100 * accepted / drafted:.1f}%" if drafted else "") + (f", ready in {spread(number('ready_s'), 2)} s" if next(iter(of.values()))["ready_s"] else ""))
        for a, b in (("rattle", "openset"), ("rattle_plain", "openset_plain"), ("rattle", "rattle_plain"), ("openset", "openset_plain")):
            both = sorted(arms.get(a, {}).keys() & arms.get(b, {}).keys())
            if not both:
                continue
            ratio = lambda name, chosen: [100 * float(arms[a][i][name]) / float(arms[b][i][name]) for i in chosen]
            decode, long = ratio("decode_tokens_per_s", both), [i for i in both if int(arms[a][i]["prompt_tokens"]) > LONG_PROMPT]
            same = sum(arms[a][i]["reply_sha256"] == arms[b][i]["reply_sha256"] for i in both)
            print(f"  {a} as % of {b}: decode {spread(decode)}, ahead on {sum(r > 100 for r in decode)} of {len(both)}"
                  + (f"; reading {len(long)} prompts over {LONG_PROMPT} tokens {spread(ratio('prefill_tokens_per_s', long))}" if long and a[:3] != b[:3] else "") + f"; identical replies {same} of {len(both)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["equal", "race", "table"])
    parser.add_argument("places", nargs="+")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prompts", default="0:24")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--out", default="race.csv")
    options = parser.parse_args()
    if options.command == "table":
        return table(options.places)
    work, model = pathlib.Path(options.places[0]).resolve(), options.places[1]
    chosen = list(range(*map(int, options.prompts.split(":")))) if ":" in options.prompts else [int(n) for n in options.prompts.split(",")]
    if options.command == "equal":
        sys.exit(1 if equal(work, model, options.threads, chosen, options.tokens) else 0)
    race(work, model, options.threads, chosen, options.tokens, options.plain, options.out)


if __name__ == "__main__":
    main()

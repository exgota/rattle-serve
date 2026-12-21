# rattle-serve

A formally proved OpenAI-compatible CPU server for GGUF models, written in [Rattle](https://github.com/anthropics/rattle) with zero C dependencies.

[Install](#install) · [What is proved](#what-is-proved) · [Results](#results) · [Limits](#known-v05-limits) · [Verify](#verify)

![rattle-serve v0.5 vs llama.cpp: output tokens/s serving 8 concurrent clients on CPU](assets/benchmarks.png)

## Install

```sh
curl -fsSL https://github.com/exgota/rattle-serve/releases/download/v0.5/install.sh | sh
rattle-serve --model /path/to/model.gguf
```

Full speed needs Linux with AVX-512 VNNI (v4). Other hosts, including Macs, get [a much slower v3 build](#hosts).

## Use it with the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
model = client.models.list().data[0].id
reply = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Name three prime numbers."}],
    max_tokens=256,
)
print(reply.choices[0].message.content)
```

Streaming, JSON-schema output and tool calling work through the same client. [`SKILL.md`](SKILL.md) has a short example of each, written for coding agents.

## What is proved

The entry theorem gives `may_panic = false` for the whole server. Under the Rattle model and imported contracts, `main` cannot panic. It may perform any I/O and may detach work. The postcondition is trivial, and there is no termination or resource bound.

Each of the 19 AVX-512 assembly kernels proves something stronger:

```rust
#[total]
pub asm fn fuse(to: &mut [u32], weights: &[u32], input: &[u32])
    requires { (length to.old ≡ 480) × (length weights.now ≡ 512) × (length input.now ≡ 1120) }
    ensures { specs.Fused to.old weights.now input.now to.new }
    for "x86-64-v4+vbmi2+vnni+vpopcntdq" {
        machine_code [
            mov rax (imm 0),
            vmovdqu32 zmm0 (indexed rdi rax 4 0),
            // ...
```

<sub>Excerpt from [`fused_q4_14/src/lib.rt`](source/v4/llama2_rt/replication/run24/kernels/fused_q4_14/src/lib.rt), the Q4_K kernel. `// ...` marks the cut.</sub>

For every index in the 480-word buffer, the word left by the machine code equals the word the spec computes. The first 224 are the FP32 accumulators, matched bit for bit, including rounding and NaNs. The other 256 must come back unchanged.

All 19 AVX-512 kernels carry a contract of this form: the raw x86 machine code equals its written specification, word for word. That covers the kernels, not the whole model. End-to-end numerical equivalence and output quality are not proved.

The release is built with `o3 = True, whole_program = True` and proving on, and it is byte-identical to the verdict AnTT emitted. There is no separate fast build with proofs off. Each build covers 34 application packages and 204 input files, with 19 assembly contracts and 2 `unsafe` sites, both [listed](RESULTS.md#proof-scope-and-build-provenance). There is no `unproved` declaration, no `proved = False`, no axiom and no C binding. AnTT rejected all [22 deliberate mutations](RESULTS.md#negative-controls--devbox-1), 11 per build.

- Anthropic labels [Rattle](https://github.com/anthropics/rattle) an unmaintained research preview, not security audited, and documents known holes in Rattle and its AnTT proof checker. The proof is only as good as that trusted base.
- “Cannot panic” is qualified by the pinned [threat model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) and its [machine assumptions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL_DETAILS.md). Stack, heap or thread exhaustion can still abort the server. The theorem permits stack overflow at any call, so a program that overflows immediately satisfies any contract.
- The model assumes Linux 6.18 semantics. Both test guests ran Linux 6.1.
- The model assumes Intel NaN propagation. The installer can select v4 on AMD processors with the right CPU flags, but this release tested no AMD host.
- API correctness, cache behavior, isolation, availability, hardware correctness and speed are outside the guarantee.

## Results

Output tokens/s with eight clients and short prompts. Higher is better. rattle-serve led llama.cpp in 11 of 12 individual pairs.

| Model | Threads | rattle-serve | llama.cpp | ik_llama.cpp | vs llama.cpp | vs ik |
|---|---:|---:|---:|---:|---:|---:|
| Llama 3.2 3B | 4 | 45.835 | 26.389 | 45.130 | 1.737x | 1.016x |
| Llama 3.2 3B | 8 | 53.258 | 27.561 | 52.145 | 1.932x | 1.021x |
| Qwen 2.5 3B | 4 | 46.763 | 26.124 | 46.454 | 1.790x | 1.007x |
| Qwen 2.5 3B | 8 | 41.662 | 36.495 | 59.803 | 1.142x | 0.697x |
| Qwen3 4B | 4 | 35.229 | 22.193 | 35.359 | 1.587x | 0.996x |
| Qwen3 4B | 8 | 41.320 | 21.348 | 40.990 | 1.936x | 1.008x |

All 48 cells against llama.cpp and all 21 against ik_llama.cpp:

| Workload | Against | Cells led | Ratio range |
|---|---|---:|---:|
| Prefill, 283 to 4,096 tokens | llama.cpp | 24 / 24 | 1.276x–1.803x |
| Minimal-seed decode | llama.cpp | **3 / 6** | 0.909x–1.029x |
| Decode after a 2,048-token prompt | llama.cpp | 6 / 6 | 1.128x–1.234x |
| Eight clients, 256-token prompts | llama.cpp | 6 / 6 | 1.276x–1.613x |
| Eight clients, short prompts | llama.cpp | 6 / 6 | 1.142x–1.936x |
| Prefill, 283 to 4,096 tokens | ik_llama.cpp | **0 / 12** | 0.565x–0.874x |
| Minimal-seed decode | ik_llama.cpp | 3 / 3 | 1.061x–1.071x |
| Eight clients, short prompts | ik_llama.cpp | 4 / 6 | 0.697x–1.021x |

The three losses to llama.cpp are minimal-seed decodes: Llama 3.2 3B at 8 threads (0.909x), Qwen3 4B at 8 threads (0.958x) and Qwen 2.5 3B at 4 threads (0.973x). Counting clock-rejected runs, Llama 3.2 3B at 4 threads also [drops below parity](RESULTS.md#clock-sensitivity-and-exclusions) (0.952x).

**ik_llama.cpp is faster at prefill.** It won all 12 prefill medians. rattle-serve led 7 of 21 cells, and 4 of those 7 are short-serving leads of 0.7% to 2.1% across two runs, effectively ties. In short serving, rattle-serve won 5 of 12 individual pairs against ik, and Qwen 2.5 3B at 8 threads trailed by about 30%. Seven short-serving runs were rejected for clock disagreement. Counting every completed run, Qwen 2.5 3B at 4 threads and Qwen3 4B at 8 threads flip to [losses against ik](RESULTS.md#short-clock-sensitivity).

- **Repeatability (greedy, measured):** 267/267 repeated prompts matched under eight-client load (`llama.cpp` 67/168, `ik` 176/289), 136/136 matched across 4 and 8 threads (`llama.cpp` 21/88, `ik` 65/136), and 89/89 matched on 256-token prompts (`llama.cpp` 19/73). [Details](RESULTS.md#exact-repeatability)
- **Cached tool sessions, four turns:** faster than llama.cpp in 6/6 first sessions and 6/6 replays. Against ik_llama.cpp it won 1/6 first sessions and lost all 6 replays. [Details](RESULTS.md#four-turn-cached-tool-sessions--devbox-2)
- **Startup:** ready first in every comparison, one accepted launch each. [Details](RESULTS.md#startup-and-resident-memory--devbox-2)
- **Warm memory:** below llama.cpp throughout and below ik at eight slots, but above ik at one slot on all three models.
- **OpenAI SDK:** 5/5 models gave identical signatures at 4 and 8 threads, and 40/40 prefix transitions reused all but the final token. [Details](RESULTS.md#sdk-and-prefix-reuse--devbox-2)

Measured on two KVM Linux guests, each an Intel Xeon 2.60 GHz (family 6 model 106) with four cores and eight threads. The baselines are llama.cpp [`6a72ead8`](https://github.com/ggml-org/llama.cpp/commit/6a72ead8115d17ffe8d37bd32d49cd1135548f96) and ik_llama.cpp `bd8c4cde` with `-rtr`. A cell is one model, thread count and workload, with two accepted opposite-order runs per engine. Devbox 1 uses the median paired ratio and Devbox 2 divides engine medians. Two runs cannot establish a stable ranking, and rates from different guests should not be compared. Every row is in [RESULTS.md](RESULTS.md), including all [36 single-client cells](RESULTS.md#single-client).

## Hosts

| Host | What runs |
|---|---|
| Linux x86-64-v4 with VBMI, VBMI2, VNNI and VPOPCNTDQ | v4, native. Every published throughput number uses this build. |
| Linux x86-64-v3 | v3, native. Unaccelerated, no throughput benchmark. |
| macOS on Intel | v3 in a `FROM scratch` Docker container |
| macOS on Apple Silicon, Linux on ARM | v3 under QEMU in Docker, slower still |

**v3 is for portability, not speed.** It runs Rattle reference bodies in place of all 19 assembly kernels. On a 283-token Llama 3.2 3B prompt at eight threads, first token took 101.789 s on v3 against 1.620 s and 2.168 s on v4, roughly 50x slower.

The installer needs no root. It checks the binary against `SHA256SUMS`, compares it byte for byte with its `.verdict`, and puts a launcher in `~/.local/bin`. It also installs an agent skill for the coding agents it finds (`--no-skill` skips that). Weights are not bundled. On ARM hosts the emulated container pulls `alpine:3` from a registry and installs `qemu-x86_64` from the Alpine repositories. x86-64 Docker hosts pull no base image.

## Known v0.5 limits

**Models**

- Architectures: `llama`, `qwen2` and `qwen3` GGUF only.
- Tensors: `F32`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K` and `Q6_K`. 1D vector tensors must be `F32`. `F16` and `BF16` models are rejected. All benchmarks used Q4_K_M files.
- Chat: `tokenizer.chat_template` must match one of [six exact templates](RESULTS.md#model-and-request-compatibility), two per architecture, along with the tokenizer markers and special token IDs. Otherwise the server starts, but chat returns HTTP 400. `/v1/completions` uses no template.

**API**

- `content` must be a plain string. Content-part arrays are rejected.
- There is no `developer` role, and a `system` message must come first.
- `response_format` supports `json_schema` only, not `json_object` or `text`.
- A request can carry at most 16 tools and 128 messages.
- JSON Schema support is a strict subset. `$ref`, `default`, `minimum`, `format` and `$schema` are among the rejected keywords, so generated schemas may need trimming.
- `max_tokens` defaults to 128 and `temperature` to 0. `seed` defaults to 1, so pass a new `seed` with `temperature > 0` to vary the output.
- Unknown top-level fields are silently ignored. Duplicate keys and unsupported options such as `grammar` are rejected.

**Runtime**

- The server handles `slots + 2` connections at once. When all are busy, everything else waits, including `/health`.
- If a client closes a non-streaming request early, generation still continues, up to `max_tokens`.
- With `temperature > 0` and `top_p >= 1.0` (the default), an FP32 rounding shortfall can select the last vocabulary token. This is fixed for grammar-constrained output only. A `top_p` below 1 avoids that path.
- There is no TLS, tenant isolation or rate limiting. Use a trusted interface or a proxy.
- Flags: `-t` 1 to 8 (default 4), `-np` 1 to 8 (default 8), `-c` 1 to 32768 tokens per slot (default 2048). `--host` takes a numeric IP only, so `localhost` is rejected. See `rattle-serve --help`.

## Verify

```sh
curl -fsSLO https://github.com/exgota/rattle-serve/releases/download/v0.5/rattle-serve-v0.5-linux-x86_64.tar.gz
tar -xzf rattle-serve-v0.5-linux-x86_64.tar.gz
sh rattle-serve-v0.5-linux-x86_64/verify.sh
```

- `rattle-serve --verify` checks that the installed binary and its `.verdict` match the downloaded `SHA256SUMS` and each other.
- `verify.sh` runs offline. It also checks the ELF layout, the packaged source and the 22 mutation logs.
- Neither reruns the proof or authenticates the publisher. Compare the archive digest with a copy you trust. Rebuilding from source reruns the proof.

| Binary | SHA-256 of the executable and of its verdict | Bytes |
|---|---|---:|
| `rattle-serve-linux-x86_64-v4` | `3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660` | 1058560 |
| `rattle-serve-linux-x86_64-v3` | `f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f` | 1053528 |

<details>
<summary>Rebuild the proof and compare the binaries</summary>

Start in the extracted bundle. Set `RATTLE_MODULE` to `<checkout>/rattle`, the directory containing `MODULE.bazel` one level below the Git repository root. Use a clean, bootstrapped checkout of the pinned commit with the original Bazel toolchain on x86-64 Linux. A different toolchain can change bytes. The offline verifier does not rebuild.

```sh
set -eu
bundle=$PWD
label=llama2_rt/replication/run29_v05
overlay=$(mktemp -d)
mkdir -p "$overlay/$label"
cp -R source/v4 source/v3 "$overlay/$label/"
cd "$RATTLE_MODULE"
test -f MODULE.bazel
test "$(git rev-parse HEAD)" = 3237c1496bb7566637d2bacf51c67d8c984d4e56
git diff --quiet HEAD --
for tier in v4 v3; do
    package=$label/$tier/llama2_rt/replication/run24/llama_server
    name=llama_server
    if [ "$tier" = v3 ]; then name=llama_server.v3; fi
    bazel --host_jvm_args=-Xmx1500m build --package_path="%workspace%:$overlay" --jobs=2 "//$package:$name"
    program=$(bazel --host_jvm_args=-Xmx1500m info bazel-bin)/$package/$name
    cmp "$program" "$program.verdict"
    test ! -e "$program.verdict.axioms"
    cmp "$program" "$bundle/rattle-serve-linux-x86_64-$tier"
    cmp "$program.theorem" "$bundle/$name.theorem"
done
```

</details>

## Reproduce

This repo ships all 17 CSV ledgers and both source trees, so you can audit the tables and rebuild the proofs. The raw guest journals and benchmark harness scripts are not published here yet, so you cannot rerun the original benchmarks from this repo alone.

## License

Apache License 2.0. See [LICENSE](LICENSE), [NOTICE](NOTICE) and [NOTICE.rattle](NOTICE.rattle). Model weights are distributed separately under their own terms.

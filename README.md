# rattle-serve

A CPU inference server for GGUF models with an OpenAI-compatible API. One static Linux binary, written in [Rattle](https://github.com/anthropics/rattle), shipped with its proof.

The proved v4 server led fresh llama.cpp in 45 of 48 throughput cells. It lost three minimal-seed decodes. Against ik_llama.cpp with runtime repacking, it led in 7 of 21 throughput cells and lost every prefill.

| Devbox | Throughput vs fresh llama.cpp | Wins | Cells |
|---:|---|---:|---:|
| 1 | Prefill | 24 | 24 |
| 1 | Minimal seed decode | 3 | 6 |
| 1 | 2,048-token decode | 6 | 6 |
| 1 | Eight clients, 256-token prompts | 6 | 6 |
| 2 | Eight clients, short prompts | 6 | 6 |

rattle-serve 0.5 led on the stated throughput measure in 45 of 48 measured cells against llama.cpp at [`6a72ead8115d17ffe8d37bd32d49cd1135548f96`](https://github.com/ggml-org/llama.cpp/commit/6a72ead8115d17ffe8d37bd32d49cd1135548f96). Two KVM Linux guests, each with an Intel Xeon 2.60 GHz, family 6 model 106, four cores and eight hardware threads supplied the measurements. Each cell uses two accepted opposite-order runs per engine. Devbox 1 uses the median paired ratio. Devbox 2 divides engine medians. Each cell counts once. Sessions, startup, RSS and correctness are reported separately. Every cell, including each one rattle-serve lost, is in [Results](#results).

The release binary is the proved binary. It is built with `o3 = True, whole_program = True` and proving on, and it is byte-identical to the verdict the AnTT proof checker emitted for it. There is no separate fast build with proofs off.

## Install

```sh
curl -fsSL https://github.com/exgota/rattle-serve/releases/download/v0.5/install.sh | sh
rattle-serve --model /path/to/model.gguf
```

The installer downloads one binary, checks it against `SHA256SUMS`, compares it byte for byte with its `.verdict`, and installs a `rattle-serve` launcher in `~/.local/bin` plus an agent skill for Claude Code and Codex. Nothing needs root.

| Host | What runs |
|---|---|
| Linux x86-64-v4 with VBMI, VBMI2, VNNI and VPOPCNTDQ | `rattle-serve-linux-x86_64-v4`, natively. All published throughput benchmarks use this tier. |
| Linux x86-64-v3 | `rattle-serve-linux-x86_64-v3`, natively. Unaccelerated reference bodies, no throughput benchmark. |
| macOS on Intel | the v3 binary in a `FROM scratch` Docker container |
| macOS on Apple Silicon, Linux on ARM | the v3 binary under QEMU in a Docker container |

**All published rattle-serve throughput benchmarks use native Linux v4 (AVX-512 VNNI) only.** v3 is an unaccelerated portability build with no throughput benchmark. It runs Rattle reference bodies in place of all 19 assembly kernels. QEMU adds emulation overhead.

On Devbox 1 at eight threads, the Llama 3.2 3B parity run took 101.789 s to reach the first token on a 283-token prompt with v3 (107.085 s on a clock-rejected attempt). The two v4 extended runs on that prompt took 1.620 s and 2.168 s. Across three 16-token smoke checks, decode after the first token ranged from 1.69–2.26 tok/s on v3 and 9.38–18.48 tok/s on v4. These are observations from correctness checks, outside the throughput comparisons.

On x86-64 Docker hosts the launcher selects `direct` (`FROM scratch`), which pulls no base OS image. On other architectures it defaults to `emulated`. That build uses `alpine:3` from a container registry and installs `qemu-x86_64` from Alpine package repositories.

Weights are not bundled. Bring a GGUF file. Only `llama`, `qwen2` and `qwen3` GGUF architectures can load, using F32, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K or Q6_K tensors (1D vector tensors must be F32; F16 and BF16 models are rejected). For `/v1/chat/completions`, `tokenizer.chat_template` must match one of six exact (byte length, FNV-1a) pairs, two per architecture. The tokenizer markers and special token IDs must also match. An otherwise supported model with a missing or unrecognized template starts normally, but chat returns HTTP 400. `/v1/completions` encodes the prompt directly without a chat template. The tested models and their digests are in [Results](#results).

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

Streaming, `response_format` with a JSON schema, and tool calling with `tools` and `tool_choice` work through the same client. [`SKILL.md`](SKILL.md) has a one-screen example of each, written for coding agents.

```sh
rattle-serve --model model.gguf --port 8080 -t 4 -np 8 -c 4096 --api-key "$TOKEN"
```

| Flag | Meaning | Default |
|---|---|---|
| `--model PATH` | GGUF model file | required |
| `--port N` | listening port | 8080 via launcher, 9931 for the raw binary |
| `--host ADDRESS` | numeric IP address only. Hostnames such as `localhost` are rejected | 127.0.0.1 |
| `-t N` | inference threads, 1 to 8 | 4 |
| `-np N` | parallel request slots, 1 to 8 | 8 |
| `-c N` | context tokens per slot, 1 to 32768 | 2048 |
| `--alias NAME` | model ID reported by `/v1/models`, 1 to 128 UTF-8 bytes | local-model |
| `--api-key TOKEN` | require a bearer token on every route | off |

If omitted, `max_tokens` defaults to `128` and `temperature` to `0`. The parser silently ignores unknown top-level JSON request fields. It rejects duplicate keys and explicitly unsupported options such as `grammar`.

The server has no TLS, no tenant isolation and no rate limiting. Bind it to a trusted interface or put a proxy in front of it.

## What is proved

AnTT checked this entry contract at build time. The archive includes the theorem and verdict.

```
its_claim {𝓁} : main-guarantee {𝓁} ≡ λ _. record {
  always = AnyIo;
  ensures = λ _ _. Unit {0};
  may_panic = false;
  total = none;
  detaches = true;
  limit = none;
}
```

Under the Rattle model and imported contracts, main may perform arbitrary I/O and may detach work. It cannot panic. The postcondition is trivial. There is no termination or resource bound.

The pinned Rattle [threat model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) and its [machine assumptions](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL_DETAILS.md) qualify “cannot panic”.

- Stack, heap or thread exhaustion can still abort a verified program. The theorem permits stack overflow at any call, so a program that immediately overflows its stack satisfies any contract.
- The model assumes Linux 6.18 kernel and syscall semantics. Both test guests ran Linux 6.1.
- The model assumes Intel NaN propagation for AVX-512 and FMA. `install.sh` checks CPU flags, so it can select v4 on AMD processors with the required features. This release tested no AMD host.

The proof covers 34 application packages and 204 input files (46 .rt, 123 .antt, 35 BUILD.bazel) per tier. The inputs include contracts for 19 hand-written assembly kernels. Only v4 runs those kernels. The source contains 2 `unsafe` sites, all listed in [RESULTS.md](RESULTS.md). It contains no `unproved` declaration, no `proved = False`, no axiom and no C binding. AnTT rejected each of 22 deliberate mutations of the source, and the logs are in the release.

Numerical equivalence, output quality, API correctness, cache behavior, isolation, availability, hardware correctness and speed remain outside this entry guarantee.

The separate mask probe has its own verdict.

| Binary | SHA-256 of the executable and of its verdict | Bytes |
|---|---|---:|
| `rattle-serve-linux-x86_64-v4` | `3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660` | 1058560 |
| `rattle-serve-linux-x86_64-v3` | `f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f` | 1053528 |

Rattle is pinned at [`3237c1496bb7566637d2bacf51c67d8c984d4e56`](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56). Processor targets are `x86-64-v4+vbmi2+vnni+vpopcntdq` and `x86-64-v3`. Entry theorem digests: v4 `b07fe51e2f0495950ed3b3ecf142750f3f8116243c8239f5c7c7a87ee299f977`, v3 `b07fe51e2f0495950ed3b3ecf142750f3f8116243c8239f5c7c7a87ee299f977`.

## Verify it yourself

Download the archive, then extract and verify it offline without a Rattle toolchain.

```sh
curl -fsSLO https://github.com/exgota/rattle-serve/releases/download/v0.5/rattle-serve-v0.5-linux-x86_64.tar.gz
tar -xzf rattle-serve-v0.5-linux-x86_64.tar.gz
sh rattle-serve-v0.5-linux-x86_64/verify.sh
```

The launcher’s `--verify` checks the installed executable and `.verdict` against the downloaded `SHA256SUMS` manifest and compares their bytes. It neither reruns AnTT nor independently authenticates the publisher.

`verify.sh` checks that every file matches `SHA256SUMS`, that both binaries are static-PIE ELF files with no interpreter and no shared library, that each binary is byte-identical to its verdict, that the packaged source has no `unproved`, `proved = False`, axiom or `extern "C"`, and that the rejection log for each mutation is present.

Check the archive digest against an independently trusted copy. A bundled checksum alone cannot authenticate its publisher.

### Rebuild the proof and compare the binaries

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

## Results

### Short prompts, eight clients · Devbox 2

Output tokens/s, higher is better. Two 45-second passes plus drain. v4 led fresh in 6/6 cells and 11/12 individual pairs. It led ik in 4/6 cells and 5/12 pairs. Qwen 8t trailed ik by about 30%.

| Model | t | v4 | Fresh | ik | v4/fresh | v4/ik |
|---|---:|---:|---:|---:|---:|---:|
| llama | 4 | 45.835 | 26.389 | 45.130 | 1.737x | 1.016x |
| llama | 8 | 53.258 | 27.561 | 52.145 | 1.932x | 1.021x |
| qwen | 4 | 46.763 | 26.124 | 46.454 | 1.790x | 1.007x |
| qwen | 8 | 41.662 | 36.495 | 59.803 | 1.142x | 0.697x |
| qwen3 | 4 | 35.229 | 22.193 | 35.359 | 1.587x | 0.996x |
| qwen3 | 8 | 41.320 | 21.348 | 40.990 | 1.936x | 1.008x |

### Short prompt sensitivity

Seven rejected runs. With all completed runs, Qwen 4t and Qwen3 8t flip from wins to losses against ik on monotonic time. Only the accepted runs count above.

| Model | t | Engine | Completed | Accepted mono | Accepted wall | All mono | All wall |
|---|---:|---|---:|---:|---:|---:|---:|
| llama | 4 | rattle | 3 | 45.835 | 45.835 | 45.345 | 45.345 |
| llama | 4 | fresh | 2 | 26.389 | 26.389 | 26.389 | 26.389 |
| llama | 4 | ik | 2 | 45.130 | 45.130 | 45.130 | 45.130 |
| llama | 8 | rattle | 2 | 53.258 | 53.258 | 53.258 | 53.258 |
| llama | 8 | fresh | 2 | 27.561 | 27.561 | 27.561 | 27.561 |
| llama | 8 | ik | 2 | 52.145 | 52.145 | 52.145 | 52.145 |
| qwen | 4 | rattle | 4 | 46.763 | 46.763 | 46.407 | 44.624 |
| qwen | 4 | fresh | 2 | 26.124 | 26.124 | 26.124 | 26.124 |
| qwen | 4 | ik | 2 | 46.454 | 46.454 | 46.454 | 46.454 |
| qwen | 8 | rattle | 3 | 41.662 | 41.662 | 48.885 | 41.460 |
| qwen | 8 | fresh | 2 | 36.495 | 36.495 | 36.495 | 36.495 |
| qwen | 8 | ik | 2 | 59.803 | 59.802 | 59.803 | 59.802 |
| qwen3 | 4 | rattle | 2 | 35.229 | 35.229 | 35.229 | 35.229 |
| qwen3 | 4 | fresh | 3 | 22.193 | 22.193 | 22.042 | 21.758 |
| qwen3 | 4 | ik | 2 | 35.359 | 35.359 | 35.359 | 35.359 |
| qwen3 | 8 | rattle | 3 | 41.320 | 41.320 | 38.851 | 38.851 |
| qwen3 | 8 | fresh | 3 | 21.348 | 21.348 | 23.276 | 19.421 |
| qwen3 | 8 | ik | 2 | 40.990 | 40.990 | 40.990 | 40.990 |

### Short prompt repeatability

v4 matched 267/267 within-thread pairs and 136/136 cross-thread prompts. Fresh matched 67/168 and 21/88. ik matched 176/289 and 65/136. Within a configuration, compare prompts present in both accepted runs. Across thread counts, require identical IDs and text in every observed response to each shared prompt.

| Engine | Within-thread pairs | Identical | Shared across 4t and 8t | Identical across all observations |
|---|---:|---:|---:|---:|
| rattle | 267 | 267 | 136 | 136 |
| fresh | 168 | 67 | 88 | 21 |
| ik | 289 | 176 | 136 | 65 |

### 256-token prompts, eight clients · Devbox 1

Output tokens/s including drain, higher is better. Two accepted pairs, seven clock rejections. Exact repeatability was 89/89 for v4 and 19/73 for fresh.

| Model | Threads | Input | Monotonic v4 / fresh | Wall v4 / fresh | Repeat v4 | Repeat fresh |
|---|---:|---:|---|---|---:|---:|
| llama | 4 | 256 | 13.92 / 8.63 · 1.613× | 13.92 / 8.63 · 1.613× | 16/16 | 4/11 |
| llama | 8 | 256 | 17.51 / 12.91 · 1.357× | 17.51 / 12.91 · 1.357× | 16/16 | 5/16 |
| qwen | 4 | 256 | 13.93 / 8.88 · 1.569× | 13.93 / 8.88 · 1.569× | 16/16 | 0/11 |
| qwen | 8 | 256 | 18.64 / 13.31 · 1.401× | 18.64 / 13.31 · 1.401× | 17/17 | 5/16 |
| qwen3 | 4 | 256 | 9.06 / 6.65 · 1.362× | 9.06 / 6.65 · 1.362× | 8/8 | 3/8 |
| qwen3 | 8 | 256 | 12.70 / 9.98 · 1.276× | 12.70 / 9.98 · 1.276× | 16/16 | 2/11 |

### Single client against fresh · Devbox 1

Prompt or decode tokens/s, higher is better. Two pairs per cell. v4 lost d0_tg128 on Llama 8t (0.909×), Qwen 4t (0.973×) and Qwen3 8t (0.958×). Thirteen clock rejections. See RESULTS.md for all paired ratios and sensitivities.

| Model | Threads | Case | Monotonic | Wall | Output counts v4 / fresh |
|---|---:|---|---|---|---|
| llama | 4 | pp283 | 112.28 / 65.47 · 1.715× | 112.27 / 65.47 · 1.715× | 1 / 1 |
| llama | 4 | pp512 | 113.41 / 66.15 · 1.726× | 113.41 / 66.15 · 1.726× | 1 / 1 |
| llama | 4 | pp2048 | 93.86 / 60.13 · 1.561× | 93.86 / 60.13 · 1.561× | 1 / 1 |
| llama | 4 | pp4096 | 73.34 / 54.13 · 1.356× | 73.34 / 54.13 · 1.356× | 1 / 1 |
| llama | 4 | d0_tg128 | 11.92 / 11.81 · 1.011× | 11.92 / 11.81 · 1.011× | 128 / 128 |
| llama | 4 | d2048_tg128 | 9.48 / 7.86 · 1.209× | 9.48 / 7.86 · 1.209× | 128 / 128 |
| llama | 8 | pp283 | 152.62 / 112.16 · 1.361× | 152.62 / 112.16 · 1.361× | 1 / 1 |
| llama | 8 | pp512 | 189.92 / 123.50 · 1.538× | 189.92 / 123.49 · 1.538× | 1 / 1 |
| llama | 8 | pp2048 | 150.54 / 109.90 · 1.369× | 150.54 / 109.90 · 1.369× | 1 / 1 |
| llama | 8 | pp4096 | 122.04 / 95.70 · 1.276× | 122.04 / 95.70 · 1.276× | 1 / 1 |
| llama | 8 | d0_tg128 | 14.75 / 16.36 · 0.909× | 14.75 / 16.36 · 0.909× | 128 / 128 |
| llama | 8 | d2048_tg128 | 12.13 / 10.45 · 1.162× | 12.13 / 10.45 · 1.162× | 128 / 128 |
| qwen | 4 | pp283 | 113.80 / 68.82 · 1.654× | 113.80 / 68.82 · 1.654× | 1 / 1 |
| qwen | 4 | pp512 | 114.97 / 69.89 · 1.645× | 114.97 / 69.89 · 1.645× | 1 / 1 |
| qwen | 4 | pp2048 | 95.13 / 63.32 · 1.503× | 95.13 / 63.32 · 1.503× | 1 / 1 |
| qwen | 4 | pp4096 | 79.15 / 56.20 · 1.410× | 79.15 / 56.20 · 1.410× | 1 / 1 |
| qwen | 4 | d0_tg128 | 13.20 / 13.63 · 0.973× | 13.20 / 13.63 · 0.973× | 128 / 128 |
| qwen | 4 | d2048_tg128 | 11.14 / 9.88 · 1.128× | 11.14 / 9.88 · 1.128× | 128 / 128 |
| qwen | 8 | pp283 | 178.60 / 108.17 · 1.650× | 178.60 / 108.17 · 1.650× | 1 / 1 |
| qwen | 8 | pp512 | 171.31 / 117.47 · 1.457× | 171.31 / 117.46 · 1.457× | 1 / 1 |
| qwen | 8 | pp2048 | 159.82 / 107.78 · 1.483× | 159.82 / 107.78 · 1.483× | 1 / 1 |
| qwen | 8 | pp4096 | 132.38 / 94.11 · 1.407× | 132.38 / 94.11 · 1.407× | 1 / 1 |
| qwen | 8 | d0_tg128 | 15.67 / 15.53 · 1.029× | 15.67 / 15.53 · 1.029× | 128 / 128 |
| qwen | 8 | d2048_tg128 | 14.58 / 12.54 · 1.173× | 14.58 / 12.54 · 1.173× | 128 / 128 |
| qwen3 | 4 | pp283 | 83.36 / 51.44 · 1.622× | 83.36 / 51.44 · 1.622× | 1 / 1 |
| qwen3 | 4 | pp512 | 85.16 / 53.30 · 1.598× | 85.16 / 53.30 · 1.598× | 1 / 1 |
| qwen3 | 4 | pp2048 | 65.75 / 42.84 · 1.535× | 65.75 / 42.84 · 1.535× | 1 / 1 |
| qwen3 | 4 | pp4096 | 49.62 / 37.35 · 1.329× | 49.62 / 37.35 · 1.329× | 1 / 1 |
| qwen3 | 4 | d0_tg128 | 9.81 / 9.61 · 1.023× | 9.81 / 9.61 · 1.023× | 128 / 128 |
| qwen3 | 4 | d2048_tg128 | 7.59 / 6.16 · 1.234× | 7.59 / 6.16 · 1.234× | 128 / 128 |
| qwen3 | 8 | pp283 | 146.32 / 81.28 · 1.803× | 146.32 / 81.28 · 1.803× | 1 / 1 |
| qwen3 | 8 | pp512 | 135.50 / 91.09 · 1.487× | 135.50 / 91.09 · 1.487× | 1 / 1 |
| qwen3 | 8 | pp2048 | 110.55 / 74.28 · 1.488× | 110.55 / 74.28 · 1.488× | 1 / 1 |
| qwen3 | 8 | pp4096 | 85.44 / 65.45 · 1.307× | 85.44 / 65.45 · 1.307× | 1 / 1 |
| qwen3 | 8 | d0_tg128 | 12.53 / 13.09 · 0.958× | 12.53 / 13.09 · 0.958× | 128 / 128 |
| qwen3 | 8 | d2048_tg128 | 10.62 / 8.89 · 1.194× | 10.62 / 8.89 · 1.194× | 128 / 128 |

### Single client against ik -rtr · Devbox 2

Eight threads, two pairs. Higher is better. v4 lost all 12 prefills and won three decodes with a longer seed than on Devbox 1. Two clock rejections.

| Model | Case | Input | v4 output | ik output | v4 | ik | v4/ik |
|---|---|---:|---:|---:|---:|---:|---:|
| llama | pp283 | 283 | 1/1 | 1/1 | 242.238 | 292.481 | 0.828x |
| llama | pp512 | 512 | 1/1 | 1/1 | 250.104 | 397.872 | 0.629x |
| llama | pp2048 | 2048 | 1/1 | 1/1 | 207.732 | 248.385 | 0.836x |
| llama | pp4096 | 4096 | 1/1 | 1/1 | 142.141 | 226.323 | 0.628x |
| llama | d0_tg128 | 18 | 128/128 | 128/128 | 17.227 | 16.224 | 1.062x |
| qwen | pp283 | 283 | 1/1 | 1/1 | 228.438 | 284.558 | 0.803x |
| qwen | pp512 | 512 | 1/1 | 1/1 | 238.632 | 301.179 | 0.792x |
| qwen | pp2048 | 2048 | 1/1 | 1/1 | 217.063 | 248.471 | 0.874x |
| qwen | pp4096 | 4096 | 1/1 | 1/1 | 173.008 | 244.069 | 0.709x |
| qwen | d0_tg128 | 17 | 128/128 | 128/128 | 17.876 | 16.694 | 1.071x |
| qwen3 | pp283 | 283 | 1/1 | 1/1 | 165.949 | 261.250 | 0.635x |
| qwen3 | pp512 | 512 | 1/1 | 1/1 | 171.810 | 304.182 | 0.565x |
| qwen3 | pp2048 | 2048 | 1/1 | 1/1 | 139.478 | 213.613 | 0.653x |
| qwen3 | pp4096 | 4096 | 1/1 | 1/1 | 109.249 | 159.241 | 0.686x |
| qwen3 | d0_tg128 | 17 | 128/128 | 128/128 | 13.537 | 12.754 | 1.061x |

### OpenAI SDK and KV reuse · Devbox 2

v4 passed 5/5 models with identical signatures and token IDs at 4t and 8t. All 40/40 prefix transitions reused all but the final token. Fresh lacked the tokens extension and passed 9/15 semantic cases at each thread count.

The semantic prompts used rattle-serve’s tool-call format. Fresh llama.cpp had the same six failures at 4 and 8 threads, leaving 9/15 passes at each thread count. v4 passed the strict gate and did not run this separate semantic script.

- Llama 3.2 3B and Llama 3.1 8B both failed the parallel follow-up. Each model’s own chat template raised “This model only supports single tool-calls at once!”
- In `auto`, Llama 3.1 8B returned HTTP 500 for output outside the expected peg-native format. Llama 3.2 3B omitted the requested prose preamble.
- Qwen 2.5 3B made six Paris calls instead of one in `auto`. In the parallel case it repeated the calls as its final answer instead of reporting the weather.

| Model | t | SDK | v4 signatures | Fresh strict | Fresh semantics /3 | v4 reuse |
|---|---:|---:|---:|---|---:|---:|
| llama | 4 | 3.74.1 | 3 | False | 1 | 199/200 |
| llama | 8 | 3.74.1 | 3 | False | 1 | 199/200 |
| qwen | 4 | 3.74.1 | 3 | False | 1 | 190/191 |
| qwen | 8 | 3.74.1 | 3 | False | 1 | 190/191 |
| qwen3 | 4 | 3.74.1 | 3 | False | 3 | 182/183 |
| qwen3 | 8 | 3.74.1 | 3 | False | 3 | 182/183 |
| qwen7 | 4 | 3.74.1 | 3 | False | 3 | 190/191 |
| qwen7 | 8 | 3.74.1 | 3 | False | 3 | 190/191 |
| llama8 | 4 | 3.74.1 | 3 | False | 1 | 179/180 |
| llama8 | 8 | 3.74.1 | 3 | False | 1 | 179/180 |

### Four-turn cached sessions · Devbox 2

One first session and immediate replay per row. Lower wall time wins. All task and schema checks passed. v4 beat fresh 6/6 twice. It beat ik only on Qwen3 8t at first and lost all six replays. Eight rejected attempts. Native templates differ in length.

| Model | t | Engine | Turn 4 | Replay 4 | Wall s | Replay s | Schema | Task | Repeat |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| llama | 4 | rattle | 2337/3227 | 2337/3227 | 42.281 | 37.801 | 4/4 | 4/4 | True |
| llama | 4 | fresh | 2563/3454 | 2563/3454 | 65.866 | 57.319 | 4/4 | 4/4 | True |
| llama | 4 | ik | 2563/3454 | 2563/3454 | 33.056 | 23.956 | 4/4 | 4/4 | True |
| llama | 8 | rattle | 2337/3227 | 2337/3227 | 26.098 | 24.669 | 4/4 | 4/4 | True |
| llama | 8 | fresh | 2563/3454 | 2563/3454 | 38.875 | 37.653 | 4/4 | 4/4 | True |
| llama | 8 | ik | 2563/3454 | 2563/3454 | 21.563 | 16.464 | 4/4 | 4/4 | True |
| qwen | 4 | rattle | 2428/3372 | 2428/3372 | 38.844 | 34.760 | 4/4 | 4/4 | True |
| qwen | 4 | fresh | 2534/3443 | 2534/3443 | 63.758 | 55.407 | 4/4 | 4/4 | True |
| qwen | 4 | ik | 2534/3443 | 2534/3443 | 32.050 | 22.766 | 4/4 | 4/4 | False |
| qwen | 8 | rattle | 2428/3372 | 2428/3372 | 26.308 | 34.504 | 4/4 | 4/4 | True |
| qwen | 8 | fresh | 2534/3443 | 2534/3443 | 40.837 | 36.381 | 4/4 | 4/4 | False |
| qwen | 8 | ik | 2534/3443 | 2534/3443 | 22.909 | 16.198 | 4/4 | 4/4 | False |
| qwen3 | 4 | rattle | 2422/3365 | 2422/3365 | 63.740 | 57.093 | 4/4 | 4/4 | True |
| qwen3 | 4 | fresh | 2482/3430 | 3429/3430 | 97.572 | 66.089 | 4/4 | 4/4 | False |
| qwen3 | 4 | ik | 2482/3430 | 2482/3430 | 53.936 | 40.370 | 4/4 | 4/4 | True |
| qwen3 | 8 | rattle | 2422/3365 | 2422/3365 | 39.592 | 36.127 | 4/4 | 4/4 | True |
| qwen3 | 8 | fresh | 2482/3430 | 2482/3430 | 61.075 | 54.278 | 4/4 | 4/4 | True |
| qwen3 | 8 | ik | 2482/3430 | 2482/3430 | 45.386 | 28.956 | 4/4 | 4/4 | True |

### Process startup and memory · Devbox 2

One accepted process per row, eight threads. Lower is better. One clock retry. Eviction was advisory. v4 reached readiness first in all comparisons but used more warm RSS than ik at one slot on all models.

| Model | Slots | Engine | Ready s | Ready MiB | Warm MiB |
|---|---:|---|---:|---:|---:|
| llama | 1 | rattle | 4.122 | 2244.820 | 2695.480 |
| llama | 1 | fresh | 13.105 | 3538.105 | 3538.953 |
| llama | 1 | ik | 6.818 | 2251.027 | 2251.195 |
| llama | 8 | rattle | 4.128 | 2244.855 | 2695.551 |
| llama | 8 | fresh | 8.949 | 5106.613 | 5107.547 |
| llama | 8 | ik | 8.358 | 3819.418 | 3819.586 |
| qwen | 1 | rattle | 2.708 | 2314.684 | 2462.059 |
| qwen | 1 | fresh | 4.226 | 3417.988 | 3420.594 |
| qwen | 1 | ik | 5.530 | 2168.449 | 2168.922 |
| qwen | 8 | rattle | 2.684 | 2314.562 | 2461.934 |
| qwen | 8 | fresh | 5.094 | 3926.133 | 3928.773 |
| qwen | 8 | ik | 4.458 | 2673.230 | 2644.215 |
| qwen3 | 1 | rattle | 3.633 | 2743.461 | 3322.246 |
| qwen3 | 1 | fresh | 5.952 | 4413.230 | 4414.125 |
| qwen3 | 1 | ik | 4.669 | 2758.609 | 2758.785 |
| qwen3 | 8 | rattle | 3.198 | 2743.527 | 3322.359 |
| qwen3 | 8 | fresh | 7.101 | 6432.801 | 6435.445 |
| qwen3 | 8 | ik | 7.045 | 4775.375 | 4775.551 |

### JSON grammar mask · Devbox 2

CPU 5, microseconds, lower is better. Each median uses 696 accept or 391 reject observations per phase. These are probe costs, outside the HTTP server.

| Model | Accept first | Accept replay | Reject first | Reject replay |
|---|---:|---:|---:|---:|
| llama | 22.939 | 14.321 | 22.196 | 14.292 |
| qwen | 24.720 | 16.855 | 24.904 | 16.875 |
| qwen3 | 24.652 | 16.829 | 24.001 | 16.807 |
| qwen7 | 25.730 | 16.849 | 24.350 | 16.915 |
| llama8 | 22.803 | 14.334 | 21.510 | 14.286 |

### Exact output comparisons · Devbox 1

IDs and text at eight threads. v4 matched v0.4 in 18/18 comparisons. v3 matched v4 in 3/3 smoke checks capped at 16 tokens. An extra full portable pass was interrupted. No logits or ULP comparisons.

Of the 18 exact v4 vs v0.4 checks, 12 covered one generated token each (`pp283`, `pp512`, `pp2048` and `pp4096`). Six covered 128 generated tokens each (`d0_tg128` and `d2048_tg128`).

| Model | v0.4 vs v4 | v3 vs v4 |
|---|---:|---:|
| llama | 6/6 | 1/1 |
| qwen | 6/6 | 1/1 |
| qwen3 | 6/6 | 1/1 |

### Proof inventory per tier

Counts refer to the application closure. The two tiers share an entry theorem digest. The offline check compares receipts without rerunning the prover.

All 19 assembly contracts target `x86-64-v4+vbmi2+vnni+vpopcntdq` only. Both source trees contain the contracts, but v3 (`x86-64-v3`) compiles and executes the Rattle reference bodies and runs zero of the 19 machine-code kernels. This explains the zero ZMM count and helps explain why the 283-token prompt took roughly 47–63 times as long on v3.

| Tier | Packages | Inputs | Assembly contracts | Unsafe sites | ZMM instructions |
|---|---:|---:|---:|---:|---:|
| v4 | 34 | 204 | 19 | 2 | 3549 |
| v3 | 34 | 204 | 19 | 2 | 0 |

### Proof rejection controls · Devbox 1

Exit 1 for 22 distinct tier and mutation pairs. Both original harness runs stopped on an unrecognized omega diagnostic. Independent clean-build and theorem checks cover all ten assembly edits.

| Tier | Rejections | Cases |
|---|---:|---|
| v4 | 11 | assembly_attn_zmm_rdi, assembly_attn_zmm_rdx, assembly_fused_q4_14_rdi, assembly_fused_q6_7_rdi, assembly_half_1, definitions, index, instructions, response, softmax, vector |
| v3 | 11 | assembly_attn_zmm_rdi, assembly_attn_zmm_rdx, assembly_fused_q4_14_rdi, assembly_fused_q6_7_rdi, assembly_half_1, definitions, index, instructions, response, softmax, vector |

### Rejected exploration: resident Q8 repacking

Earlier isolated C screen, one reference run per point. Higher prefill rates are better. Both long lengths lost against ik. Memory increased, greedy outputs changed and the prototype lacked a Rattle proof. First-pass conversion checks failed. No prototype code ships.

| Checkpoint | Engine | pp283 | pp512 | pp2048 | pp4096 | Ready s | Conversion s | Extra weight MiB | Warm RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| llama | exact | 185.51 | 200.80 | 181.56 | 147.33 | 2.02 | 0.00 | 0.0 | 2911.2 |
| llama | resident | 428.28 | 416.69 | 292.52 | 230.12 | 3.48 | 1.76 | 2656.9 | 5566.0 |
| llama | ik | 300.83 | 401.13 | 311.51 | 250.76 | 2.64 | 0.00 | 0.0 | 2923.1 |
| qwen | exact | 194.84 | 224.97 | 189.59 | 135.63 | 1.53 | 0.00 | 0.0 | 2370.7 |
| qwen | resident | 392.57 | 402.52 | 301.06 | 135.46 | 2.97 | 1.84 | 2621.8 | 4992.7 |
| qwen | ik | 335.84 | 396.60 | 309.50 | 276.96 | 1.59 | 0.00 | 0.0 | 2385.1 |
| llama | resident first pass | 396.47 | 361.92 | 297.66 | 210.32 | 3.89 | 1.95 | 2656.9 | 5565.8 |
| qwen | resident first pass | 390.63 | 405.35 | 295.91 | 225.05 | 3.32 | 2.09 | 2621.8 | 4992.6 |

### Illustrative chat race · Devbox 2

One separate loopback capture per engine, Qwen 2.5 3B Q4_K_M, eight clients and eight threads. The 32-token cap and chat template differ from short serving. Excluded from all win counts.

For the same model and eight threads, the audited short-serving medians put v4 at 1.14× llama.cpp throughput and ik_llama.cpp `-rtr` at 1.44× v4 throughput. First-token times are medians across eight clients. The earliest arrivals were 0.30 s for v4 and 0.51 s for llama.cpp.

| Engine | Tokens | Seconds | Tokens/s | Median first token s |
|---|---:|---:|---:|---:|
| rattle-serve v0.5 | 256 | 6.608176 | 38.7399 | 2.987244 |
| llama.cpp 6a72ead8 | 256 | 8.95367 | 28.5916 | 3.627384 |

### Tested models

| Key | Repository | Revision | GGUF | SHA-256 |
|---|---|---|---|---|
| qwen | Qwen/Qwen2.5-3B-Instruct-GGUF | 7dabda4d13d513e3e842b20f0d435c732f172cbe | qwen2.5-3b-instruct-q4_k_m.gguf | 626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d |
| llama | bartowski/Llama-3.2-3B-Instruct-GGUF | 5ab33fa94d1d04e903623ae72c95d1696f09f9e8 | Llama-3.2-3B-Instruct-Q4_K_M.gguf | 6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff |
| llama8 | bartowski/Meta-Llama-3.1-8B-Instruct-GGUF | bf5b95e96dac0462e2a09145ec66cae9a3f12067 | Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf | 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c |
| qwen7 | bartowski/Qwen2.5-7B-Instruct-GGUF | 8911e8a47f92bac19d6f5c64a2e2095bd2f7d031 | Qwen2.5-7B-Instruct-Q4_K_M.gguf | 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423 |
| qwen3 | bartowski/Qwen_Qwen3-4B-GGUF | cb76885dc66d50759b207c5a48c4e78dfa00c638 | Qwen_Qwen3-4B-Q4_K_M.gguf | fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3 |

### Reference builds

The ik source pin is `bd8c4cde42e7974922c4a43ea3d5232f36090b60` via the Run 23 archive. See RESULTS.md for the runtime banner discrepancy and per-library hashes.

| Guest | Engine | SHA-256 of executable |
|---:|---|---|
| 1 | rattle | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| 1 | fresh | fb84827b8af42a4786947ccd276b2b1855ec458059aecfbf852f134e3f2ee9b7 |
| 1 | old | 19d480abb400014b32c8c90364a877cdad3635da46c69e9a28c9fc75793f65a9 |
| 1 | portable | f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f |
| 2 | rattle | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| 2 | fresh | 7586a06b57dccf2b8554454aa48b55dd5a5b3fabc93b857903c81818a5171272 |
| 2 | ik | 6efc1b002f9d1a8f5006b0b34beb18c0dd146a4ef39631ae31394105c70b368f |

## Reproduce the benchmarks

The release tarball contains 17 full-precision CSV ledgers at its root, `v05_metrics.json`, `RESULTS.md`, both server binaries and their proof receipts, the two source closures and mutation logs. It excludes raw guest journals, replay scripts, model weights, build environments and reference servers.

To recompute the tables, set `AUDIT_COPY` to a writable copy of the separate full `run29_v05` audit archive containing `box1/`, `box2/` and `handoff_bin/`. The commands below rerun the summarizers on recorded journals. A new benchmark also requires the original environment and weights.

```sh
set -eu
cd "$AUDIT_COPY"
for directory in handoff_bin box1 box2; do
    (cd "$directory" && sha256sum -c SHA256SUMS)
done
(cd box1 && python3 -B summarize.py && sha256sum -c SHA256SUMS)
(cd box2 && PYTHONPATH=scripts:harness python3 -B harness/summarize.py && sha256sum -c SHA256SUMS)
```

See [RESULTS.md](RESULTS.md) for the method, retry sensitivity, audit files and limits of the evidence.

## License

Apache License 2.0. See LICENSE, NOTICE and NOTICE.rattle. Model weights are distributed separately under their own terms.

# rattle-serve v0.7 | Qualification results

The unified `v0.7` release combines four formally proved upgrades into one `v4` (AVX-512 VNNI) and one `v3` (portable AVX2) binary:

1. **Proved lossless weight repacking + streamed prefill (`v4`):** generated `Q4_K` and `Q6_K` repacking kernels (`pack_q4`, `pack_q6`) and 1/2/4/8-position direct multiply kernels (`direct_q4_*`, `direct_q6_*`), proved bit-for-bit in AnTT.
2. **Proved native AVX2 (`v3`):** 21 verified `ymm` assembly kernels replacing `v0.5`'s scalar fallback, with zero AVX-512, mask, or VNNI instructions.
3. **Engine & memory upgrades (`v4` and `v3`):** binary16 KV cache with proved SIMD widening (`half_tile` in AVX-512 and AVX2), spin-then-park thread-pool barriers, dynamic decode block-stealing, offloaded SiLU, and SIMD activation quantization + `argmax`.
4. **Production OpenAI API hardening (`v4` and `v3`):** `developer` role, text content-part arrays (`\n`-joined), `response_format` (`json_schema`, `json_object`, `text`), 128 tools / 2,048 messages, OS-entropy default seed at `temperature > 0`, non-blocking `/health` and `/v1/models` under load, abandoned non-streaming request cancellation, and unconstrained `sample_all` rounding fix.

## Headline scorecard (`v0.7 v4`)

| Workload | vs `llama.cpp` | vs `ik_llama.cpp -rtr` | vs `rattle-serve v0.5` |
| --- | ---: | ---: | ---: |
| Short decode (d0, 128 tok) | **6 / 6** (1.77x–1.88x) | **6 / 6** (1.51x–1.72x) | **6 / 6** (1.41x–1.59x) |
| Deep decode (depth 2,048, 128 tok) | **6 / 6** (1.69x–2.12x) | **6 / 6** (1.38x–1.68x) | **6 / 6** (1.40x–1.52x) |
| Prefill (283 to 4,096 tok) | **23 / 23**\* (2.52x–3.15x) | **23 / 24** (0.97x–1.86x) | **24 / 24** (1.36x–1.91x) |
| Eight clients (256-tok prompts) | **6 / 6** (2.00x–2.41x) | **6 / 6** (1.02x–1.38x) | **6 / 6** (1.29x–1.96x) |
| **Total** | **41 / 41** | **41 / 42** | **42 / 42** |

\*In `prefill_all` on `qwen3 4t pp4096`, both `llama.cpp` attempts hit ~71 s KVM clock skew (monotonic 50.2 and 52.4 tok/s vs `v0.7 v4` 126.1 and 122.2 tok/s) and were rejected by the 0.5 s clock-skew filter. The single `v0.7 v4` loss to `ik_llama.cpp -rtr` is `qwen 4t pp512` (282.9 vs 292.4 tok/s, 0.968x).

## Proof scope and build provenance

Built and proved on unmodified upstream Rattle (`3237c1496bb7566637d2bacf51c67d8c984d4e56`, clean `git diff --quiet`) with `o3 = True`, `whole_program = True`, `may_panic = false`, `its_claim = refl`.

| Tier | Binary | Packages | `.rt` / `.antt` | `asm fn` | `unsafe` | SIMD disassembly | Bytes | SHA-256 (`binary == .verdict`) | Theorem SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |
| `v4` | `rattle-serve-linux-x86_64-v4` | 40 | 54 / 148 | 23 | 2 | 13,609 `zmm` | 1,248,712 | `f84a0f6358033f8ae0163e8e6612582ad984d963f2451df8bde3e1244babefb2` | `41b52002282a14b578222a9b73637883f2b0c32133cd4aff66f1eb4bd381d87e` |
| `v3` | `rattle-serve-linux-x86_64-v3` | 36 | 47 / 154 | 21 | 2 | 27,134 `ymm`, 0 `zmm`/mask/AVX-512/VNNI | 1,220,904 | `e8bfd7e563010695924d14aa2043395d449d0eb0ed3e1ba0448b0f635ac6e314` | `b62ba4b8cced13a5807bad3e76fb54c51ce86c95f43104672d9d335cc618d389` |

Both binaries are static-PIE x86-64 ELFs (no `PT_INTERP`, no `DT_NEEDED`), byte-identical to their `.verdict` files, with zero `.verdict.axioms`, zero `unproved`, zero `proved = False`, zero `axiom`, and zero `extern "C"`.

The only 2 `unsafe` sites in each build are the same bounded SIMD slice casts carried from `v0.5`:

1. `llama2_rt/llama2_kernels/src/lib.rt:12` — `unsafe { f32x8::from_slice_unchecked(values.split_at(index).1) }`
2. `llama2_rt/replication/run24/batch_workers/src/lib.rt` (line 33 in `v4`, line 29 in `v3`) — `unsafe { f32x16::from_slice_unchecked(group) }`

### Prover negative controls

All 12 unified deliberate mutations exited with status 1 inside `RattleTheorem` (full logs in `evidence/mutations/` and summarized in `mutations.csv`):

| Mutation | Tier | Target | Outcome |
| --- | --- | --- | --- |
| `api_limit_digit` | `v4` | `json_grammar` (`compare` bounds) | Rejected (exit 1) |
| `api_limit_exponent` | `v4` | `json_grammar` (`impl-Bound-new`) | Rejected (exit 1) |
| `api_request_header` | `v4` | `protocol` (`http-arrival`) | Rejected (exit 1) |
| `api_truncated_json` | `v4` | `protocol` (JSON truncation bounds) | Rejected (exit 1) |
| `api_server_index` | `v4` | `llama_server` (`run` slot indexing) | Rejected (exit 1) |
| `api_sampler_index` | `v4` | `llama_server` (`sampling-sample_all`) | Rejected (exit 1) |
| `v4_half_shift` | `v4` | `half_tile` (AVX-512 shift amount) | Rejected (exit 1) |
| `v4_half_bias` | `v4` | `half_tile` (AVX-512 exponent bias) | Rejected (exit 1) |
| `v4_half_step` | `v4` | `half_tile` (AVX-512 loop stride) | Rejected (exit 1) |
| `v3_half_shift` | `v3` | `half_tile` (AVX2 shift amount) | Rejected (exit 1) |
| `v3_half_bias` | `v3` | `half_tile` (AVX2 exponent bias) | Rejected (exit 1) |
| `v3_half_andn` | `v3` | `half_tile` (AVX2 zero-mask logic) | Rejected (exit 1) |

## Host, models, and methodology

- **Guest:** KVM Linux x86-64 guest, Intel Xeon 2.60 GHz (family 6 model 106), 4 physical cores / 8 hardware threads, 5 MiB L2, 54 MiB L3, AVX2, AVX-512 VNNI. One active server at a time; pinned to CPUs `0,2,4,6` at 4 threads and `0-7` at 8 threads.
- **Baselines:** `llama.cpp` commit `6a72ead8115d17ffe8d37bd32d49cd1135548f96` (`fresh`), `ik_llama.cpp` commit `bd8c4cde42e7974922c4a43ea3d5232f36090b60` with `-rtr` (`ik`), and `rattle-serve v0.5` (`v05`).
- **Models (`Q4_K_M`, weights not bundled):**
  - `llama`: `bartowski/Llama-3.2-3B-Instruct-GGUF` (`5ab33fa9`), `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, SHA-256 `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff`.
  - `qwen`: `Qwen/Qwen2.5-3B-Instruct-GGUF` (`7dabda4d`), `qwen2.5-3b-instruct-q4_k_m.gguf`, SHA-256 `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d`.
  - `qwen3`: `bartowski/Qwen_Qwen3-4B-GGUF` (`cb76885d`), `Qwen_Qwen3-4B-Q4_K_M.gguf`, SHA-256 `fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3`.
- **Pairing & clock rule:** Every workload runs engines in opposite order across two passes. Any attempt where wall time and monotonic time disagree by `>= 0.5 s` (KVM host scheduling pause) is excluded from `summary_rates.csv` and preserved with its exact skew in `trials.csv`. All rates are medians of accepted monotonic measurements. Two runs per cell limit precision on close pairs.

### Model and request compatibility

Supported GGUF architectures are `llama`, `qwen2`, and `qwen3`, with `F32`, `Q4_0`, `Q4_1`, `Q8_0`, `Q4_K`, `Q5_K`, or `Q6_K` tensors (1D tensors must be `F32`; `F16` and `BF16` models are rejected). `/v1/chat/completions` accepts six exact `(byte length, FNV-1a)` chat templates (two per architecture):

| Architecture | Bytes | FNV-1a (64-bit) |
| --- | ---: | --- |
| `llama` | 3827 | `0x0ac29b9538e2befa` |
| `llama` | 4614 | `0x60848a05837ce656` |
| `qwen2` | 2509 | `0xd855c6ee5492206f` |
| `qwen2` | 2507 | `0xc2b27ee60f1b8775` |
| `qwen3` | 4614 | `0x011d95a6ba549e8c` |
| `qwen3` | 4905 | `0xb54ff7c6019392bd` |

## Live OpenAI API, SDK, cancellation, and cross-tier parity

Tested live on Linux against the official Python OpenAI SDK (`openai 3.63.0`) across all 3 models on both `v0.7 v4` and `v0.7 v3`:

- **Exact `v4 == v3` parity:** 54 / 54 live greedy cases matched token for token across `llama`, `qwen`, and `qwen3` (18 cases per model covering chat, `developer` role, content-part arrays, `json_schema`, `json_object`, tool calling, streaming, and prefix reuse).
- **Non-blocking `/health` & `/v1/models` under active load:** median **3.2–3.6 ms** (slowest 4.2–6.3 ms) across all 6 binary×model runs.
- **Abandoned non-streaming cancellation:** when a client disconnects mid-400-token generation (19–27 s full runtime), the next queued request proceeds in **0.19–0.37 s**.
- **OS-entropy default seed:** **10 / 10** distinct replies when `temperature > 0` and `seed` is omitted on every binary×model pair.
- **Prefix cache reuse:** 190/191 (`llama`), 173/174 (`qwen3`) cached tokens reused across consecutive turns.
- **Multi-client repeatability (8 clients, 256-tok prompts):** `v0.7 v4` and `v0.7 v3` both achieved **12/12** `same alone: True` and **1 unique answer** per model/thread across all turns. `ik_llama -rtr` drifted in 6/12 runs; `llama.cpp` produced 2 distinct answers across turns in all 6/6 configurations.
- **Binary16 KV quality note:** Halving KV cache precision from FP32 to binary16 shifts greedy output slightly compared to `v0.5`'s FP32 KV cache, with negligible perplexity change (+0.02% / -0.06% measured during engine validation). Both `v0.7` tiers (`v4` and `v3`) match each other bit for bit.

## Warm 8-slot KV memory (2,048 tokens/slot) and 1-slot startup

From `memory_8slots.csv` (8 warm slots filled to 2,048 tokens each):

| Model | `v0.7 v4` total (KV delta) | `v0.7 v3` total (KV delta) | `v0.5` total (KV delta) | `v0.7 v4` total savings vs `v0.5` |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | 3,939.9 MiB (1,886.2) | 4,165.7 MiB (1,920.9) | 5,953.5 MiB (3,708.6) | **-2,013.6 MiB (-33.8%)** |
| Qwen 2.5 3B | 2,794.4 MiB (655.2) | 3,018.2 MiB (703.7) | 3,595.4 MiB (1,280.9) | **-801.0 MiB (-22.3%)** |
| Qwen3 4B | 4,940.2 MiB (2,410.4) | 5,190.4 MiB (2,446.9) | 7,492.9 MiB (4,749.4) | **-2,552.7 MiB (-34.1%)** |

1-slot startup time to ready & post-request resident RSS (median of 2 opposite-order launches, `startup_1.log`):

| Model | `v0.7 v4` ready / RSS | `v0.7 v3` ready / RSS | `v0.5` ready / RSS | `ik -rtr` ready / RSS | `llama.cpp` ready / RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B | 5.01 s / 2,280 MiB | 3.58 s / 2,472 MiB | 3.37 s / 2,695 MiB | 9.06 s / 2,251 MiB | 11.54 s / 3,538 MiB |
| Qwen 2.5 3B | 3.57 s / 2,215 MiB | 3.27 s / 2,390 MiB | 3.37 s / 2,462 MiB | 10.46 s / 2,169 MiB | 13.18 s / 3,420 MiB |
| Qwen3 4B | 4.76 s / 2,821 MiB | 3.58 s / 3,035 MiB | 3.71 s / 3,322 MiB | 9.21 s / 2,759 MiB\* | 12.73 s / 4,415 MiB |

<sub>\*One `ik` Qwen3 startup measurement read 365 MiB post-request due to a brief memory reclaim; pre-request resident was 2,759 MiB on both launches. `v0.7 v4` takes ~1 s longer on cold launch than `v0.5` because it repacks `Q4_K`/`Q6_K` weights in memory at startup, while remaining 2x–3.5x faster to ready than `ik_llama -rtr` and `llama.cpp`.</sub>

## Short-context decode (d0, 128 tokens, tok/s)

| Model, threads | `v0.7 v4` | `v0.7 v3` (AVX2) | `v0.5` | `ik -rtr` | `llama.cpp` | `v4 / v0.5` | `v4 / ik` | `v4 / llama.cpp` | `v3 / llama.cpp` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B, 8t | **29.81** | 27.08 | 20.14 | 18.98 | 16.82 | 1.48x | 1.57x | 1.77x | 1.61x |
| Llama 3.2 3B, 4t | **20.92** | 18.53 | 14.79 | 13.02 | 11.65 | 1.41x | 1.61x | 1.80x | 1.59x |
| Qwen 2.5 3B, 8t | **31.54** | 28.25 | 20.91 | 20.21 | 17.40 | 1.51x | 1.56x | 1.81x | 1.62x |
| Qwen 2.5 3B, 4t | **20.63** | 18.42 | 14.45 | 13.67 | 11.65 | 1.43x | 1.51x | 1.77x | 1.58x |
| Qwen3 4B, 8t | **24.96** | 21.60 | 15.71 | 14.55 | 13.25 | 1.59x | 1.72x | 1.88x | 1.63x |
| Qwen3 4B, 4t | **16.01** | 14.71 | 10.69 | 10.17 | 9.06 | 1.50x | 1.57x | 1.77x | 1.62x |

## Deep-context decode (depth 2,048, 128 tokens, tok/s)

| Model, threads | `v0.7 v4` | `v0.7 v3` (AVX2) | `v0.5` | `ik -rtr` | `llama.cpp` | `v4 / v0.5` | `v4 / ik` | `v4 / llama.cpp` | `v3 / llama.cpp` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B, 8t | **24.16** | 21.12 | 17.30 | 16.15 | 12.57 | 1.40x | 1.50x | 1.92x | 1.68x |
| Llama 3.2 3B, 4t | **17.20** | 14.80 | 11.98 | 10.25 | 8.11 | 1.44x | 1.68x | 2.12x | 1.83x |
| Qwen 2.5 3B, 8t | **25.70** | 21.70 | 17.41 | 18.59 | 14.84 | 1.48x | 1.38x | 1.73x | 1.46x |
| Qwen 2.5 3B, 4t | **17.66** | 15.95 | 12.17 | 12.82 | 10.46 | 1.45x | 1.38x | 1.69x | 1.52x |
| Qwen3 4B, 8t | **18.04** | 16.45 | 12.59 | 13.05 | 10.49 | 1.43x | 1.38x | 1.72x | 1.57x |
| Qwen3 4B, 4t | **12.88** | 10.96 | 8.48 | 8.61 | 6.24 | 1.52x | 1.50x | 2.06x | 1.76x |

## Prefill vs `ik_llama.cpp -rtr` (tok/s, paired runs)

| Model, threads | pp283 (`v4 / ik`) | pp512 (`v4 / ik`) | pp2048 (`v4 / ik`) | pp4096 (`v4 / ik`) |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.2 3B, 8t | 469.4 / 378.4 (**1.24x**) | 507.7 / 442.2 (**1.15x**) | 418.3 / 385.7 (**1.08x**) | 345.5 / 257.2 (**1.34x**) |
| Llama 3.2 3B, 4t | 236.2 / 221.9 (**1.06x**) | 251.1 / 233.8 (**1.07x**) | 219.9 / 197.7 (**1.11x**) | 188.9 / 170.1 (**1.11x**) |
| Qwen 2.5 3B, 8t | 446.1 / 240.3 (**1.86x**) | 480.8 / 420.3 (**1.14x**) | 435.9 / 361.2 (**1.21x**) | 352.0 / 275.7 (**1.28x**) |
| Qwen 2.5 3B, 4t | 276.3 / 237.4 (**1.16x**) | 282.9 / 292.4 (0.97x) | 239.1 / 236.0 (**1.01x**) | 200.9 / 186.8 (**1.08x**) |
| Qwen3 4B, 8t | 275.8 / 275.0 (**1.00x**) | 326.6 / 308.9 (**1.06x**) | 268.4 / 221.1 (**1.21x**) | 222.0 / 174.3 (**1.27x**) |
| Qwen3 4B, 4t | 203.9 / 163.0 (**1.25x**) | 210.4 / 187.8 (**1.12x**) | 164.8 / 140.4 (**1.17x**) | 131.4 / 113.2 (**1.16x**) |

## Prefill vs `v0.5`, `v0.7 v3`, and `llama.cpp` AVX-512 (tok/s, paired runs)

| Model, threads | pp512 (`v4 / v3 / v0.5 / llama.cpp`) | pp2048 (`v4 / v3 / v0.5 / llama.cpp`) | pp4096 (`v4 / v3 / v0.5 / llama.cpp`) |
| --- | ---: | ---: | ---: |
| Llama 3.2 3B, 8t | 469.5 / 181.8 / 300.4 / 173.7 (**2.70x**) | 428.1 / 146.6 / 248.1 / 145.4 (**2.94x**) | 347.7 / 121.0 / 197.9 / 126.7 (**2.74x**) |
| Llama 3.2 3B, 4t | 258.4 / 102.5 / 180.2 / 92.5 (**2.79x**) | 224.4 / 82.9 / 142.7 / 79.4 (**2.83x**) | 188.3 / 69.5 / 116.8 / 74.4 (**2.53x**) |
| Qwen 2.5 3B, 8t | 486.6 / 182.7 / 321.6 / 162.5 (**2.99x**) | 425.2 / 147.4 / 272.4 / 155.8 (**2.73x**) | 380.1 / 133.9 / 217.5 / 136.9 (**2.78x**) |
| Qwen 2.5 3B, 4t | 259.0 / 95.8 / 169.2 / 88.8 (**2.92x**) | 222.7 / 83.2 / 143.1 / 82.1 (**2.71x**) | 191.8 / 65.8 / 115.1 / 75.1 (**2.55x**) |
| Qwen3 4B, 8t | 366.5 / 125.5 / 203.4 / 116.4 (**3.15x**) | 306.0 / 99.3 / 161.3 / 97.8 (**3.13x**) | 237.1 / 80.4 / 124.1 / 80.8 (**2.93x**) |
| Qwen3 4B, 4t | 210.5 / 71.8 / 128.3 / 72.2 (**2.92x**) | 157.2 / 58.7 / 99.2 / 62.3 (**2.52x**) | 124.2 / 46.6 / 77.1 / —\* |

<sub>\*Both `llama.cpp` attempts on `qwen3 4t pp4096` hit ~71 s KVM clock skew (monotonic 50.2 / 52.4 tok/s). All `pp283` rows are also recorded in `summary_rates.csv` and `trials.csv`.</sub>

## Eight concurrent clients (256-token prompts, output tok/s)

| Model, threads | `v0.7 v4` | `v0.7 v3` (AVX2) | `v0.5` | `ik -rtr` | `llama.cpp` | `v4 / v0.5` | `v4 / ik` | `v4 / llama.cpp` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama 3.2 3B, 8t | **22.84** | 11.12 | 11.64 | 18.82 | 9.95 | 1.96x | 1.21x | 2.30x |
| Llama 3.2 3B, 4t | **15.12** | 7.58 | 11.43 | 14.15 | 7.55 | 1.32x | 1.07x | 2.00x |
| Qwen 2.5 3B, 8t | **25.56** | 12.88 | 19.12 | 24.96 | 10.85 | 1.34x | 1.02x | 2.36x |
| Qwen 2.5 3B, 4t | **18.05** | 8.52 | 14.04 | 16.73 | 8.55 | 1.29x | 1.08x | 2.11x |
| Qwen3 4B, 8t | **20.02** | 10.05 | 11.58 | 16.54 | 8.54 | 1.73x | 1.21x | 2.34x |
| Qwen3 4B, 4t | **14.09** | —\* | 9.44 | 10.22 | 5.84 | 1.49x | 1.38x | 2.41x |

<sub>\*Both `v0.7 v3` attempts on `qwen3 4t` hit 13–14 s KVM clock skew (monotonic 5.75 / 6.42 tok/s). Every individual trial (498 rows) is preserved in [`trials.csv`](trials.csv).</sub>

# rattle-serve v0.5 | Qualification results

The proved v4 server led fresh llama.cpp in 45 of 48 throughput cells. It lost three minimal-seed decodes. Against ik_llama.cpp with runtime repacking, it led in 7 of 21 throughput cells and lost every prefill.

| Devbox | Throughput vs fresh llama.cpp | Wins | Cells |
| --- | --- | --- | --- |
| 1 | Prefill | 24 | 24 |
| 1 | Minimal seed decode | 3 | 6 |
| 1 | 2,048-token decode | 6 | 6 |
| 1 | Eight clients, 256-token prompts | 6 | 6 |
| 2 | Eight clients, short prompts | 6 | 6 |

Each cell uses two accepted opposite-order runs per engine. Devbox 1 uses the median paired ratio. Devbox 2 divides engine medians. Each cell counts once. Sessions, startup, RSS and correctness are reported separately.

**All published rattle-serve throughput benchmarks use native Linux v4 (AVX-512 VNNI) only.** v3 is an unaccelerated portability build with no throughput benchmark. It runs Rattle reference bodies in place of all 19 assembly kernels. QEMU adds emulation overhead.

On Devbox 1 at eight threads, the Llama 3.2 3B parity run took 101.789 s to reach the first token on a 283-token prompt with v3 (107.085 s on a clock-rejected attempt). The two v4 extended runs on that prompt took 1.620 s and 2.168 s. Across three 16-token smoke checks, decode after the first token ranged from 1.69–2.26 tok/s on v3 and 9.38–18.48 tok/s on v4. These are observations from correctness checks, outside the throughput comparisons.

## Methods and limitations

A cell is one model, thread count and workload against one reference. The two guests ran different comparisons. Never divide a rate from one guest by a rate from the other. Higher throughput wins. Lower elapsed time and memory win. There is no weighted overall speedup.

**How to read the evidence.** `rattle` means v0.5 v4, `portable` means v0.5 v3, `old` means v0.4, `fresh` means the pinned llama.cpp build and `ik` means ik_llama.cpp with `-rtr`. The tables retain the audited display precision. All comparisons use unrounded observations. The archive includes the original full-precision CSVs at its root. Their internal paths and the `box1/` and `box2/` evidence paths below refer to the separate `run29_v05` audit archive. Re-running both summarizers against separate copies of the journals reproduced all original reports and CSVs byte for byte.

**Clock rule.** A disagreement of 0.5 seconds or more between monotonic and wall time triggers a retry. The affected intervals differ by workload. Accepted measurements determine the primary comparisons. All-completed medians include the rejected observations without assigning rates to unfinished work. An extra attempt changes the weighting, so these sensitivity checks cannot reconstruct a balanced pair. KVM clock disagreements and guest variability limit precision. Two accepted pairs cannot establish a stable ranking.

## Hosts and inputs

Two KVM Linux guests, each with an Intel Xeon 2.60 GHz, family 6 model 106, four cores and eight hardware threads. Both showed 5 MiB L2 across four instances, 54 MiB L3, AVX2, AVX-512 and VNNI. Inference used one active server at a time, CPUs 0,2,4,6 at four threads and 0–7 at eight threads. The mask microbenchmark uses CPU 5.

- Devbox 1 ran Linux x86-64 6.1.190+. It supplied the fresh single-client and 256-token matrices, output checks and mutation runs. See `box1/machine.log` and `box1/evidence/setup.log`.
- Devbox 2 ran Linux x86-64 6.1.189+. It supplied the proof builds, short and ik extended trials, SDK, cached sessions, startup, mask and race records. See `box2/runs/data/{cpu.txt,platform.txt,topology.txt}`. Devbox 2 recorded `taskset` command arguments without `/proc` affinity snapshots. It did not capture a separate VNNI feature file for its llama.cpp build. Its build wrapper completed three proof targets and seven tests, then exited 2 at the moved mutation runner. Earlier client compatibility probes overlapped builds and contributed no timed result.

| Key | Repository | Revision | GGUF | SHA-256 |
| --- | --- | --- | --- | --- |
| qwen | Qwen/Qwen2.5-3B-Instruct-GGUF | 7dabda4d13d513e3e842b20f0d435c732f172cbe | qwen2.5-3b-instruct-q4_k_m.gguf | 626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d |
| llama | bartowski/Llama-3.2-3B-Instruct-GGUF | 5ab33fa94d1d04e903623ae72c95d1696f09f9e8 | Llama-3.2-3B-Instruct-Q4_K_M.gguf | 6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff |
| llama8 | bartowski/Meta-Llama-3.1-8B-Instruct-GGUF | bf5b95e96dac0462e2a09145ec66cae9a3f12067 | Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf | 7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c |
| qwen7 | bartowski/Qwen2.5-7B-Instruct-GGUF | 8911e8a47f92bac19d6f5c64a2e2095bd2f7d031 | Qwen2.5-7B-Instruct-Q4_K_M.gguf | 65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423 |
| qwen3 | bartowski/Qwen_Qwen3-4B-GGUF | cb76885dc66d50759b207c5a48c4e78dfa00c638 | Qwen_Qwen3-4B-Q4_K_M.gguf | fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3 |

The three smaller models cover the performance matrices. qwen7 and llama8 extend SDK and mask coverage. Model revisions and hashes come from `box2/inputs/models.json` and `runs/data/weights.txt`, cross-checked against Devbox 1's three measured files. No model weights ship.

### Model and request compatibility

Only `llama`, `qwen2` and `qwen3` GGUF architectures can load, using F32, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K or Q6_K tensors (1D vector tensors must be F32; F16 and BF16 models are rejected at load time). For `/v1/chat/completions`, `tokenizer.chat_template` must match one of six exact (byte length, FNV-1a) pairs, two per architecture. The tokenizer markers and special token IDs must also match. An otherwise supported model with a missing or unrecognized template starts normally, but chat returns HTTP 400. `/v1/completions` encodes the prompt directly without a chat template.

The loader checks `general.architecture` in `replication/run19/engine/llama2_gguf/src/lib.rt`. The chat gate is in `replication/run24/llama_server/src/main.rt`. The six allowed fingerprints below come from `replication/run24/llama_server/src/chat.rt` under each tier’s `llama2_rt/` directory. The hash identifies the renderer and does not authenticate the model.

| Architecture | Bytes | FNV-1a (64-bit) |
| --- | --- | --- |
| llama | 3827 | `0x0ac29b9538e2befa` |
| llama | 4614 | `0x60848a05837ce656` |
| qwen2 | 2509 | `0xd855c6ee5492206f` |
| qwen2 | 2507 | `0xc2b27ee60f1b8775` |
| qwen3 | 4614 | `0x011d95a6ba549e8c` |
| qwen3 | 4905 | `0xb54ff7c6019392bd` |

If omitted, `max_tokens` defaults to `128` and `temperature` to `0`. The parser silently ignores unknown top-level JSON request fields. It rejects duplicate keys and explicitly unsupported options such as `grammar`. See `replication/run22/protocol/src/json.rt`.

## Short serving | Devbox 2

Eight lanes issue uncached greedy completions for at least 45 seconds apiece, capped at 48 output tokens per request. The interval includes drain. Inputs were 25–27 tokens on llama and 24–26 on qwen and qwen3 for all engines. Engine order rotates and reverses for the second pass. The ik path uses /completion to obtain IDs. The other engines use /v1/completions. Rates are median output tokens/s. Ratios divide the two engine medians.

| Model | t | v4 | Fresh | ik | v4/fresh | v4/ik |
| --- | --- | --- | --- | --- | --- | --- |
| llama | 4 | 45.835 | 26.389 | 45.130 | 1.737x | 1.016x |
| llama | 8 | 53.258 | 27.561 | 52.145 | 1.932x | 1.021x |
| qwen | 4 | 46.763 | 26.124 | 46.454 | 1.790x | 1.007x |
| qwen | 8 | 41.662 | 36.495 | 59.803 | 1.142x | 0.697x |
| qwen3 | 4 | 35.229 | 22.193 | 35.359 | 1.587x | 0.996x |
| qwen3 | 8 | 41.320 | 21.348 | 40.990 | 1.936x | 1.008x |

Output tokens/s, higher is better. Two 45-second passes plus drain. v4 led fresh in 6/6 cells and 11/12 individual pairs. It led ik in 4/6 cells and 5/12 pairs. Qwen 8t trailed ik by about 30%.

### Individual short pairs

Rep 0 is pass 1. Rep 1 is pass 2. The second qwen 8t pair lost to fresh. Both references are included in serving_pairs.csv.

| model | threads | reference | rep | rattle | other | ratio | wall_ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| llama | 4 | fresh | 0 | 45.345276583372424 | 25.918977677859026 | 1.7495009697897181 | 1.7495026798345161 |
| llama | 4 | fresh | 1 | 46.32436386649017 | 26.858959095274155 | 1.7247266992800536 | 1.7247275132706434 |
| llama | 4 | ik | 0 | 45.345276583372424 | 44.507628807650946 | 1.018820319081512 | 1.0188207357969292 |
| llama | 4 | ik | 1 | 46.32436386649017 | 45.752978372632946 | 1.0124884873986475 | 1.012488461875879 |
| llama | 8 | fresh | 0 | 58.04107184969033 | 22.775978632748572 | 2.548345903619511 | 2.548348263954738 |
| llama | 8 | fresh | 1 | 48.474475213537055 | 32.345729577949164 | 1.4986360130390515 | 1.498635458376977 |
| llama | 8 | ik | 0 | 58.04107184969033 | 53.212841686224586 | 1.0907343041729654 | 1.0907345794185515 |
| llama | 8 | ik | 1 | 48.474475213537055 | 51.077374271674515 | 0.9490400770350302 | 0.9490394264241966 |
| qwen | 4 | fresh | 0 | 46.3766393107961 | 24.679411648049662 | 1.8791630842812699 | 1.879165614933212 |
| qwen | 4 | fresh | 1 | 47.14898178649822 | 27.568841731238233 | 1.7102271559371949 | 1.7102269019607932 |
| qwen | 4 | ik | 0 | 46.3766393107961 | 47.00223340201983 | 0.9866901198955187 | 0.9866924678076943 |
| qwen | 4 | ik | 1 | 47.14898178649822 | 45.90561168737836 | 1.0270853617546223 | 1.0270875873003067 |
| qwen | 8 | fresh | 0 | 48.88508624026295 | 35.59049479504302 | 1.3735433160393031 | 1.3735436476591265 |
| qwen | 8 | fresh | 1 | 34.43895488655651 | 37.40001092106323 | 0.9208274018754607 | 0.9208283267426255 |
| qwen | 8 | ik | 0 | 48.88508624026295 | 63.396087002366336 | 0.7711057346242561 | 0.771106566313618 |
| qwen | 8 | ik | 1 | 34.43895488655651 | 56.20926271360119 | 0.6126918095693714 | 0.6126933520568713 |
| qwen3 | 4 | fresh | 0 | 35.647265828218416 | 22.62827187801469 | 1.575341944819604 | 1.5753435403510556 |
| qwen3 | 4 | fresh | 1 | 34.81165872339845 | 21.75775655538481 | 1.599965448403868 | 1.5999664872768107 |
| qwen3 | 4 | ik | 0 | 35.647265828218416 | 35.758146716913295 | 0.9968991433036871 | 0.9968991837251858 |
| qwen3 | 4 | ik | 1 | 34.81165872339845 | 34.95982302090645 | 0.9957618693487266 | 0.9957620665990827 |
| qwen3 | 8 | fresh | 0 | 43.78907887745654 | 23.27570508884354 | 1.8813212622480522 | 1.881322375711196 |
| qwen3 | 8 | fresh | 1 | 38.85132989610199 | 19.42099426086453 | 2.0004809936220287 | 2.000479733566497 |
| qwen3 | 8 | ik | 0 | 43.78907887745654 | 40.55355200213467 | 1.079784056280731 | 1.0797868890468438 |
| qwen3 | 8 | ik | 1 | 38.85132989610199 | 41.4267546695184 | 0.9378318481869544 | 0.9378316986447073 |

### Short clock sensitivity

Seven rejected runs. With all completed runs, Qwen 4t and Qwen3 8t flip from wins to losses against ik on monotonic time. Only the accepted runs count above. The check covers the full window. Five accepted ik comparisons are within 2.2% of parity.

| Model | t | Engine | Completed | Accepted mono | Accepted wall | All mono | All wall |
| --- | --- | --- | --- | --- | --- | --- | --- |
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

All seven rejected attempts from serving_attempts.csv follow. Times are seconds and rates include drain.

| Model | t | Engine | Pass | Mono s | Wall s | Mono tok/s | Wall tok/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| qwen | 4 | rattle | 1 | 49.615235022996785 | 53.74304485321045 | 46.437349312808664 | 42.87066366062744 |
| qwen3 | 4 | fresh | 1 | 52.265000321989646 | 137.71002459526062 | 22.04151904530487 | 8.365404068337135 |
| qwen3 | 8 | rattle | 1 | 47.26183959998889 | 92.19117999076843 | 32.49979291962138 | 16.66102983120302 |
| llama | 4 | rattle | 2 | 53.27887657500105 | 129.3194351196289 | 36.937715779904494 | 15.218130191950435 |
| qwen | 4 | rattle | 2 | 50.346022393001476 | 107.8645691871643 | 40.99628733107054 | 19.135106324103432 |
| qwen | 8 | rattle | 2 | 49.24597514999914 | 64.8342227935791 | 54.58314089248057 | 41.45958545008128 |
| qwen3 | 8 | fresh | 2 | 59.57657235299121 | 145.75417256355286 | 25.781946482238013 | 10.538291789418663 |

### Exact repeatability

v4 matched 267/267 within-thread pairs and 136/136 cross-thread prompts. Fresh matched 67/168 and 21/88. ik matched 176/289 and 65/136. Within a configuration, compare prompts present in both accepted runs. Across thread counts, require identical IDs and text in every observed response to each shared prompt. Counts within an engine do not measure agreement between engines. Prompts observed only once contribute to the union but cannot count as matched pairs.

| Model | t | Engine | Union | In both | Identical |
| --- | --- | --- | --- | --- | --- |
| llama | 4 | rattle | 48 | 48 | 48 |
| llama | 4 | fresh | 32 | 32 | 19 |
| llama | 4 | ik | 48 | 48 | 40 |
| llama | 8 | rattle | 57 | 50 | 50 |
| llama | 8 | fresh | 32 | 24 | 15 |
| llama | 8 | ik | 56 | 56 | 48 |
| qwen | 4 | rattle | 50 | 48 | 48 |
| qwen | 4 | fresh | 32 | 24 | 5 |
| qwen | 4 | ik | 48 | 48 | 20 |
| qwen | 8 | rattle | 48 | 41 | 41 |
| qwen | 8 | fresh | 40 | 40 | 7 |
| qwen | 8 | ik | 64 | 57 | 7 |
| qwen3 | 4 | rattle | 40 | 40 | 40 |
| qwen3 | 4 | fresh | 24 | 24 | 12 |
| qwen3 | 4 | ik | 40 | 40 | 31 |
| qwen3 | 8 | rattle | 48 | 40 | 40 |
| qwen3 | 8 | fresh | 24 | 24 | 9 |
| qwen3 | 8 | ik | 40 | 40 | 30 |

| Engine | Within-thread pairs | Identical | Shared across 4t and 8t | Identical across all observations |
| --- | --- | --- | --- | --- |
| rattle | 267 | 267 | 136 | 136 |
| fresh | 168 | 67 | 88 | 21 |
| ik | 289 | 176 | 136 | 65 |

## Sustained serving and single-client throughput | Devbox 1

v4 led 24/24 prefills, 6/6 deep decodes, 3/6 minimal-seed decodes and 6/6 sustained cells against fresh.

Four threads ran v4 first in the first pair, eight threads ran llama.cpp first. Each second pair reversed that order.

All 57 launches in the final design completed. 22/22 mutation receipts. 3 of 42 paired medians fell below 1.00×. Two pairs per cell provide limited precision.

### Eight clients, 256 tokens

Each lane ran at least 45 seconds and drained its last request. The rate includes all completions and the drain. The maximum was 48 tokens, greedy. Each request kept the topic and section header, then used prose truncated at a token boundary before timing. Every measured input was 256 tokens. Each slot had 2,048 tokens. The llama.cpp total context was 16,384. Repeatability counts exact token and text matches over common prompt hashes between accepted reps for each model, thread count and engine.

| Model | Threads | Input | Monotonic v4 / fresh | Wall v4 / fresh | Repeat v4 | Repeat fresh |
| --- | --- | --- | --- | --- | --- | --- |
| llama | 4 | 256 | 13.92 / 8.63 · 1.613× | 13.92 / 8.63 · 1.613× | 16/16 | 4/11 |
| llama | 8 | 256 | 17.51 / 12.91 · 1.357× | 17.51 / 12.91 · 1.357× | 16/16 | 5/16 |
| qwen | 4 | 256 | 13.93 / 8.88 · 1.569× | 13.93 / 8.88 · 1.569× | 16/16 | 0/11 |
| qwen | 8 | 256 | 18.64 / 13.31 · 1.401× | 18.64 / 13.31 · 1.401× | 17/17 | 5/16 |
| qwen3 | 4 | 256 | 9.06 / 6.65 · 1.362× | 9.06 / 6.65 · 1.362× | 8/8 | 3/8 |
| qwen3 | 8 | 256 | 12.70 / 9.98 · 1.276× | 12.70 / 9.98 · 1.276× | 16/16 | 2/11 |

v4 reproduced 89/89 shared prompts.

fresh reproduced 19/73 shared prompts.

432 logged requests, 162 accepted cross-run comparisons, 108 identical. Including rejected and partial attempts, 64 prompt groups varied. Unpaired prompts are excluded from match counts.

### Single client

Losses by monotonic paired median include llama 8t d0_tg128 0.909×, qwen 4t d0_tg128 0.973×, qwen3 8t d0_tg128 0.958×.

Within 5% of parity, including narrow losses, the results were llama 4t d0_tg128 1.011×, qwen 4t d0_tg128 0.973×, qwen 8t d0_tg128 1.029×, qwen3 4t d0_tg128 1.023×, qwen3 8t d0_tg128 0.958×.

Individual pairs are in paired_rates.csv. A pair above 1 favors v0.5 v4. The ratio column gives the median of two paired ratios. It can differ from the ratio of the two engine medians.

Each clock column gives median tokens/s for v4 and fresh llama.cpp, followed by the paired ratio. PP uses server prompt count divided by time to first content. TG uses actual generated count minus one over the remaining interval. d0 uses “The”, with one token on Qwen and two including BOS on Llama. d2048 uses the exact pp2048 prefix. Cache reuse was disabled. One slot had 8,192 tokens. The second pair rotated the workload order by two positions.

| Model | Threads | Case | Monotonic | Wall | Output counts v4 / fresh |
| --- | --- | --- | --- | --- | --- |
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

### Paired ratios for all 42 Devbox 1 cells

The two per-pair ratios and their median come from paired_rates.csv. Case 256 is the eight-client workload.

| model | threads | case | monotonic_first | monotonic_second | monotonic | wall_first | wall_second | wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama | 4 | pp283 | 1.6985659957555292 | 1.7317375026698494 | 1.7151517492126893 | 1.6985592188101686 | 1.7317125525079073 | 1.715135885659038 |
| llama | 4 | pp512 | 1.870715517091978 | 1.5810177200510054 | 1.7258666185714917 | 1.8707081822305818 | 1.5810173166839925 | 1.7258627494572871 |
| llama | 4 | pp2048 | 1.553934711327886 | 1.5680525118495159 | 1.5609936115887009 | 1.5539336513830937 | 1.568052488642366 | 1.5609930700127297 |
| llama | 4 | pp4096 | 1.329670746304977 | 1.3817127454694882 | 1.3556917458872326 | 1.3296706197014474 | 1.3817125308360407 | 1.355691575268744 |
| llama | 4 | d0_tg128 | 1.0791763051997825 | 0.9424194584402799 | 1.0107978818200312 | 1.0791756666754269 | 0.9424180901294652 | 1.010796878402446 |
| llama | 4 | d2048_tg128 | 1.282178265958963 | 1.135794828924897 | 1.20898654744193 | 1.2821785536903143 | 1.1357947907264876 | 1.2089866722084008 |
| llama | 8 | pp283 | 1.558358291703067 | 1.1632568350765196 | 1.3608075633897934 | 1.5583545259982896 | 1.163271151140476 | 1.360812838569383 |
| llama | 8 | pp512 | 1.5672292985054834 | 1.5082150830844536 | 1.5377221907949685 | 1.5672272771213875 | 1.508209558582693 | 1.5377184178520402 |
| llama | 8 | pp2048 | 1.4275449598482042 | 1.311312291097799 | 1.3694286254730015 | 1.4275454457512173 | 1.3113119638930906 | 1.369428704822154 |
| llama | 8 | pp4096 | 1.2545044669265588 | 1.2969868399961186 | 1.2757456534613387 | 1.254504434131822 | 1.2969870817734526 | 1.2757457579526372 |
| llama | 8 | d0_tg128 | 0.8094318943982316 | 1.009197763785376 | 0.9093148290918038 | 0.8094307841125942 | 1.0091976232319582 | 0.9093142036722761 |
| llama | 8 | d2048_tg128 | 1.0290950570746498 | 1.2941394488942617 | 1.1616172529844557 | 1.029094326389462 | 1.294140990841635 | 1.1616176586155484 |
| qwen | 4 | pp283 | 1.634820423853326 | 1.6723180756396498 | 1.653569249746488 | 1.634808269718253 | 1.6723101435330276 | 1.6535592066256404 |
| qwen | 4 | pp512 | 1.612955766623535 | 1.6778150951421704 | 1.6453854308828526 | 1.6129444216132482 | 1.6778102194581124 | 1.6453773205356803 |
| qwen | 4 | pp2048 | 1.5133112455957405 | 1.4919072662961712 | 1.5026092559459558 | 1.5133110991827377 | 1.4919123890402806 | 1.5026117441115092 |
| qwen | 4 | pp4096 | 1.360748646273813 | 1.459840895235983 | 1.410294770754898 | 1.3607486925789891 | 1.4598406895768798 | 1.4102946910779344 |
| qwen | 4 | d0_tg128 | 0.9063890350900525 | 1.0393548606374503 | 0.9728719478637514 | 0.906387781674168 | 1.0393543574932833 | 0.9728710695837257 |
| qwen | 4 | d2048_tg128 | 1.1142593869121833 | 1.1426856328626163 | 1.1284725098873998 | 1.1142595557482988 | 1.1426856921214312 | 1.128472623934865 |
| qwen | 8 | pp283 | 1.6214519301766703 | 1.6785095305373887 | 1.6499807303570295 | 1.621444732196342 | 1.678492245475498 | 1.64996848883592 |
| qwen | 8 | pp512 | 1.375064199817987 | 1.5392445328033098 | 1.4571543663106485 | 1.3750642539304967 | 1.5392361708641167 | 1.4571502123973068 |
| qwen | 8 | pp2048 | 1.4806360452325609 | 1.4850486088186754 | 1.4828423270256181 | 1.4806372555367877 | 1.4850484600509293 | 1.4828428577938584 |
| qwen | 8 | pp4096 | 1.3989201574656254 | 1.4145180292896062 | 1.4067190933776157 | 1.3989190319827371 | 1.4145180296666844 | 1.4067185308247108 |
| qwen | 8 | d0_tg128 | 0.8582791397072663 | 1.1991782754956168 | 1.0287287076014415 | 0.8582781588089368 | 1.1991755450679713 | 1.028726851938454 |
| qwen | 8 | d2048_tg128 | 1.0880853776209323 | 1.2575630956506583 | 1.1728242366357953 | 1.0880849128351695 | 1.2575621505701098 | 1.1728235317026396 |
| qwen3 | 4 | pp283 | 1.5769554389168055 | 1.6661476164415085 | 1.621551527679157 | 1.576954957904191 | 1.6661457424421742 | 1.6215503501731825 |
| qwen3 | 4 | pp512 | 1.5874593988744548 | 1.6085525998339232 | 1.5980059993541889 | 1.5874578620580722 | 1.6085507661749798 | 1.598004314116526 |
| qwen3 | 4 | pp2048 | 1.555601491022126 | 1.5143275951910664 | 1.5349645431065961 | 1.5556014380234489 | 1.514327440175233 | 1.5349644390993409 |
| qwen3 | 4 | pp4096 | 1.3027257167887778 | 1.3558442596296727 | 1.3292849882092252 | 1.302725300948977 | 1.355844224773206 | 1.3292847628610915 |
| qwen3 | 4 | d0_tg128 | 1.061818687730789 | 0.9833883731262841 | 1.0226035304285366 | 1.0618164724447827 | 0.9833878249838911 | 1.0226021487143369 |
| qwen3 | 4 | d2048_tg128 | 1.1855876008544681 | 1.2833797930635074 | 1.2344836969589879 | 1.1855870840098917 | 1.283378469986557 | 1.2344827769982243 |
| qwen3 | 8 | pp283 | 1.7349463157241771 | 1.8705975449874077 | 1.8027719303557923 | 1.7349454909123565 | 1.8705948211811025 | 1.8027701560467295 |
| qwen3 | 8 | pp512 | 1.5774907475745263 | 1.3961514719679422 | 1.4868211097712343 | 1.5774889901981595 | 1.3961503563029032 | 1.4868196732505314 |
| qwen3 | 8 | pp2048 | 1.4955560551517653 | 1.480773511755026 | 1.4881647834533958 | 1.4955558005784249 | 1.4807733387132185 | 1.4881645696458217 |
| qwen3 | 8 | pp4096 | 1.3392541598598011 | 1.2745633899528086 | 1.3069087749063049 | 1.3392541834955785 | 1.2745634927102172 | 1.3069088381028977 |
| qwen3 | 8 | d0_tg128 | 0.955831570253602 | 0.9593276403928866 | 0.9575796053232444 | 0.9558314749831147 | 0.9593270242384956 | 0.9575792496108051 |
| qwen3 | 8 | d2048_tg128 | 1.1352374070030913 | 1.2536192753742947 | 1.1944283411886931 | 1.1352373886584115 | 1.2536190337274138 | 1.1944282111929128 |
| llama | 4 | 256 | 1.5946040431951787 | 1.6312710917333373 | 1.6129375674642579 | 1.5946033036658733 | 1.631270863399379 | 1.6129370835326262 |
| llama | 8 | 256 | 1.328928334221829 | 1.3847391650851353 | 1.3568337496534821 | 1.328928933524155 | 1.3847385912904164 | 1.3568337624072857 |
| qwen | 4 | 256 | 1.6064377630563236 | 1.5307442438135288 | 1.5685910034349262 | 1.6064396049465566 | 1.530745500352501 | 1.5685925526495288 |
| qwen | 8 | 256 | 1.5030198504329333 | 1.2996412815805907 | 1.401330566006762 | 1.5030219889674672 | 1.299642678782875 | 1.401332333875171 |
| qwen3 | 4 | 256 | 1.3933949519342876 | 1.3306404446695417 | 1.3620176983019148 | 1.3933935237509008 | 1.3306401433092236 | 1.3620168335300622 |
| qwen3 | 8 | 256 | 1.365785236990545 | 1.186299102449369 | 1.276042169719957 | 1.3657874753874102 | 1.1863005650051675 | 1.2760440201962888 |

### Clock sensitivity and exclusions

16 single-client clock rejections including parity and smoke attempts. 8 rejected or interrupted launches. The extended matrix had 13 clock rejections, five v4 and eight llama.cpp. The longer parity checks had two v0.4 and one v3 clock rejections. Sustained serving had seven clock rejections, one v4 and six llama.cpp. The separate operator interruption was the additional v3 run. Sensitivity medians include rejected completed observations for each benchmark. An unfinished trial has no assigned rate. A discrepancy of 0.5 seconds or more failed the check. Single-client checks cover total, time to first content and the rated interval. Sustained checks include each request and the full window.

- sustained fresh llama 4t block 0 evidence/runs/data/v05/sustained/llama_4_0_fresh/485d2f5c5bdb49f3ac1383889a5c370d skew
- sustained fresh qwen 4t block 0 evidence/runs/data/v05/sustained/qwen_4_0_fresh/b3b0665ef8cf41fe9de163170f0e942c skew
- sustained rattle qwen3 4t block 0 evidence/runs/data/v05/sustained/qwen3_4_0_rattle/7c6a66ef1e194e01ac95d67311c0729f skew
- sustained fresh llama 4t block 1 evidence/runs/data/v05/sustained/llama_4_1_fresh/e4b74d5287314abba4e861435bb7b780 skew
- sustained fresh qwen 4t block 1 evidence/runs/data/v05/sustained/qwen_4_1_fresh/196e590757f3491db854e180d676dcb0 skew
- sustained fresh qwen3 4t block 1 evidence/runs/data/v05/sustained/qwen3_4_1_fresh/206f1731e6e9475eb55e51200d364962 skew
- sustained fresh qwen3 8t block 1 evidence/runs/data/v05/sustained/qwen3_8_1_fresh/2622b3fdc29849438f2bf2a39551074a skew
- parity portable llama 8t block 0 evidence/runs/data/v05/parity/llama_8_0_portable/497ee08ce6be44ca8de919d6cadef430 interrupted
- extended fresh llama 4t block 0 evidence/runs/data/v05/extended/llama_4_0_fresh/d7c65dfcff8b44b38727f85c25eac2e4/pp2048_0.json clock rejection
- extended fresh llama 8t block 0 evidence/runs/data/v05/extended/llama_8_0_fresh/813d9c23ecbb47eebc2a74f02d499bc2/d2048_tg128_0.json clock rejection
- extended fresh qwen 4t block 0 evidence/runs/data/v05/extended/qwen_4_0_fresh/0652f43130304e7584c5dc5e8986cda0/pp2048_0.json clock rejection
- extended rattle qwen 8t block 0 evidence/runs/data/v05/extended/qwen_8_0_rattle/c9800ae1ea314be8b53e0b0e6abf93f9/pp4096_0.json clock rejection
- extended fresh qwen3 4t block 0 evidence/runs/data/v05/extended/qwen3_4_0_fresh/365f621035ee44cbb6e7f23cab9ec533/pp2048_0.json clock rejection
- extended fresh qwen3 8t block 0 evidence/runs/data/v05/extended/qwen3_8_0_fresh/6444206e9c224a528a80a5c48d815c98/pp2048_0.json clock rejection
- extended fresh llama 4t block 1 evidence/runs/data/v05/extended/llama_4_1_fresh/fbdbb70ec153431dbf993c6c7495d932/pp2048_0.json clock rejection
- extended rattle llama 4t block 1 evidence/runs/data/v05/extended/llama_4_1_rattle/267ce72722e04a69902148fdf01f66e1/d0_tg128_0.json clock rejection
- extended fresh qwen 4t block 1 evidence/runs/data/v05/extended/qwen_4_1_fresh/becef7b0ca044ceaa76df7e834b6dfad/pp4096_0.json clock rejection
- extended rattle qwen 4t block 1 evidence/runs/data/v05/extended/qwen_4_1_rattle/b79b38616c3c47458aa8b432e72fa45f/d2048_tg128_0.json clock rejection
- extended fresh qwen3 4t block 1 evidence/runs/data/v05/extended/qwen3_4_1_fresh/d28590e0956045c19106ec3bb7f41e92/pp2048_0.json clock rejection
- extended rattle qwen3 4t block 1 evidence/runs/data/v05/extended/qwen3_4_1_rattle/d946960e529a493daac93a585c32349b/pp2048_0.json clock rejection
- extended rattle qwen3 8t block 1 evidence/runs/data/v05/extended/qwen3_8_1_rattle/b8eaaf545ed147d7a98123d0a88fc3b5/d2048_tg128_0.json clock rejection
- parity portable llama 8t block 0 evidence/runs/data/v05/parity/llama_8_0_portable/497ee08ce6be44ca8de919d6cadef430/pp283_0.json clock rejection
- parity old qwen3 8t block 0 evidence/runs/data/v05/parity/qwen3_8_0_old/4517961eca2947e7849758a7dfedd0ca/pp4096_0.json clock rejection
- parity old qwen3 8t block 0 evidence/runs/data/v05/parity/qwen3_8_0_old/4517961eca2947e7849758a7dfedd0ca/pp4096_1.json clock rejection

The next table includes all 84 engine rows from sensitivity.csv. Values are tokens/s. Dividing all-completed engine medians moves llama 4t minimal-seed decode below parity (0.952× monotonic vs 1.010× by accepted engine medians, 1.011× by accepted paired ratios). All six sustained cells still favor v4.

| model | threads | case | engine | attempts | accepted_monotonic | accepted_wall | all_monotonic | all_wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama | 4 | pp283 | rattle | 2 | 112.27598831174086 | 112.27375804268141 | 112.27598831174086 | 112.27375804268141 |
| llama | 4 | pp283 | fresh | 2 | 65.47115674819784 | 65.47045519031644 | 65.47115674819784 | 65.47045519031644 |
| llama | 4 | pp512 | rattle | 2 | 113.40712832647472 | 113.4062314172846 | 113.40712832647472 | 113.4062314172846 |
| llama | 4 | pp512 | fresh | 2 | 66.15026305937336 | 66.14987379587451 | 66.15026305937336 | 66.14987379587451 |
| llama | 4 | pp2048 | rattle | 2 | 93.86083842564109 | 93.86066323113894 | 93.86083842564109 | 93.86066323113894 |
| llama | 4 | pp2048 | fresh | 4 | 60.13254853277199 | 60.13245739466413 | 56.90759171586848 | 49.06128509032206 |
| llama | 4 | pp4096 | rattle | 2 | 73.33699919833138 | 73.33695016535978 | 73.33699919833138 | 73.33695016535978 |
| llama | 4 | pp4096 | fresh | 2 | 54.12553424350757 | 54.125504820589114 | 54.12553424350757 | 54.125504820589114 |
| llama | 4 | d0_tg128 | rattle | 3 | 11.924873612292513 | 11.924907220739705 | 11.237895692524331 | 11.237925882719088 |
| llama | 4 | d0_tg128 | fresh | 2 | 11.80553459032567 | 11.80557987684891 | 11.80553459032567 | 11.80557987684891 |
| llama | 4 | d2048_tg128 | rattle | 2 | 9.47990161855252 | 9.479924190678176 | 9.47990161855252 | 9.479924190678176 |
| llama | 4 | d2048_tg128 | fresh | 2 | 7.855456113186016 | 7.855474088302051 | 7.855456113186016 | 7.855474088302051 |
| llama | 8 | pp283 | rattle | 2 | 152.6191892101159 | 152.61678823417924 | 152.6191892101159 | 152.61678823417924 |
| llama | 8 | pp283 | fresh | 2 | 112.16337671853844 | 112.1610999739355 | 112.16337671853844 | 112.1610999739355 |
| llama | 8 | pp512 | rattle | 2 | 189.92490810469 | 189.92282261006784 | 189.92490810469 | 189.92282261006784 |
| llama | 8 | pp512 | fresh | 2 | 123.49584210367735 | 123.49479016901856 | 123.49584210367735 | 123.49479016901856 |
| llama | 8 | pp2048 | rattle | 2 | 150.5435337421274 | 150.54321618971017 | 150.5435337421274 | 150.54321618971017 |
| llama | 8 | pp2048 | fresh | 2 | 109.90011644360352 | 109.89987982920724 | 109.90011644360352 | 109.89987982920724 |
| llama | 8 | pp4096 | rattle | 2 | 122.0433440065369 | 122.04324375473593 | 122.0433440065369 | 122.04324375473593 |
| llama | 8 | pp4096 | fresh | 2 | 95.69753805648259 | 95.69745190927298 | 95.69753805648259 | 95.69745190927298 |
| llama | 8 | d0_tg128 | rattle | 2 | 14.752655651694877 | 14.752705428273071 | 14.752655651694877 | 14.752705428273071 |
| llama | 8 | d0_tg128 | fresh | 2 | 16.356571833825093 | 16.356639401130483 | 16.356571833825093 | 16.356639401130483 |
| llama | 8 | d2048_tg128 | rattle | 2 | 12.12650005298046 | 12.126537266625023 | 12.12650005298046 | 12.126537266625023 |
| llama | 8 | d2048_tg128 | fresh | 3 | 10.445745245208034 | 10.44577414253141 | 10.389469056284847 | 10.389493975681782 |
| qwen | 4 | pp283 | rattle | 2 | 113.80059443130928 | 113.79880992608267 | 113.80059443130928 | 113.79880992608267 |
| qwen | 4 | pp283 | fresh | 2 | 68.8176781999146 | 68.81701702708284 | 68.8176781999146 | 68.81701702708284 |
| qwen | 4 | pp512 | rattle | 2 | 114.97114292239857 | 114.9699822148994 | 114.97114292239857 | 114.9699822148994 |
| qwen | 4 | pp512 | fresh | 2 | 69.89264678314129 | 69.89228731463045 | 69.89264678314129 | 69.89228731463045 |
| qwen | 4 | pp2048 | rattle | 2 | 95.12763818030507 | 95.1274825651297 | 95.12763818030507 | 95.1274825651297 |
| qwen | 4 | pp2048 | fresh | 3 | 63.3175465810587 | 63.317335250103724 | 62.01934160819016 | 62.019220790930284 |
| qwen | 4 | pp4096 | rattle | 2 | 79.14809904227991 | 79.14805321500577 | 79.14809904227991 | 79.14805321500577 |
| qwen | 4 | pp4096 | fresh | 3 | 56.19577572520031 | 56.19574602057456 | 54.086436143554295 | 54.086412025081366 |
| qwen | 4 | d0_tg128 | rattle | 2 | 13.204058530913915 | 13.2040976690669 | 13.204058530913915 | 13.2040976690669 |
| qwen | 4 | d0_tg128 | fresh | 2 | 13.633649146314347 | 13.633702724397486 | 13.633649146314347 | 13.633702724397486 |
| qwen | 4 | d2048_tg128 | rattle | 3 | 11.14464205030172 | 11.144675448374487 | 11.125326653463766 | 11.125363498629548 |
| qwen | 4 | d2048_tg128 | fresh | 2 | 9.877216183165228 | 9.877244812388042 | 9.877216183165228 | 9.877244812388042 |
| qwen | 8 | pp283 | rattle | 2 | 178.6027134890008 | 178.59876288799228 | 178.6027134890008 | 178.59876288799228 |
| qwen | 8 | pp283 | fresh | 2 | 108.16676262769369 | 108.16518821158593 | 108.16676262769369 | 108.16518821158593 |
| qwen | 8 | pp512 | rattle | 2 | 171.31308305593902 | 171.3111187610201 | 171.31308305593902 | 171.3111187610201 |
| qwen | 8 | pp512 | fresh | 2 | 117.46510901642763 | 117.46409975494831 | 117.46510901642763 | 117.46409975494831 |
| qwen | 8 | pp2048 | rattle | 2 | 159.81823071402403 | 159.81787689232775 | 159.81823071402403 | 159.81787689232775 |
| qwen | 8 | pp2048 | fresh | 2 | 107.77764094574104 | 107.77736388217266 | 107.77764094574104 | 107.77736388217266 |
| qwen | 8 | pp4096 | rattle | 3 | 132.37698057281878 | 132.37681137149133 | 130.16647732345228 | 130.16635806978428 |
| qwen | 8 | pp4096 | fresh | 2 | 94.11495563058412 | 94.11487383840543 | 94.11495563058412 | 94.11487383840543 |
| qwen | 8 | d0_tg128 | rattle | 2 | 15.665992271134012 | 15.666045116730231 | 15.665992271134012 | 15.666045116730231 |
| qwen | 8 | d0_tg128 | fresh | 2 | 15.531173481371724 | 15.53125198696636 | 15.531173481371724 | 15.53125198696636 |
| qwen | 8 | d2048_tg128 | rattle | 2 | 14.580218268022678 | 14.580263340013751 | 14.580218268022678 | 14.580263340013751 |
| qwen | 8 | d2048_tg128 | fresh | 2 | 12.539816758817278 | 12.5398629786988 | 12.539816758817278 | 12.5398629786988 |
| qwen3 | 4 | pp283 | rattle | 2 | 83.36247714834025 | 83.36177611396349 | 83.36247714834025 | 83.36177611396349 |
| qwen3 | 4 | pp283 | fresh | 2 | 51.442358633773836 | 51.441962326589774 | 51.442358633773836 | 51.441962326589774 |
| qwen3 | 4 | pp512 | rattle | 2 | 85.16496523213571 | 85.16451256519514 | 85.16496523213571 | 85.16451256519514 |
| qwen3 | 4 | pp512 | fresh | 2 | 53.29542535418601 | 53.29519841734802 | 53.29542535418601 | 53.29519841734802 |
| qwen3 | 4 | pp2048 | rattle | 3 | 65.74926642962741 | 65.74920125712686 | 65.53989083172108 | 65.539828223609 |
| qwen3 | 4 | pp2048 | fresh | 4 | 42.843965982564924 | 42.84392644083605 | 41.20660593480941 | 38.192435164893354 |
| qwen3 | 4 | pp4096 | rattle | 2 | 49.61549388512508 | 49.615469259367885 | 49.61549388512508 | 49.615469259367885 |
| qwen3 | 4 | pp4096 | fresh | 2 | 37.345499549121456 | 37.345487493445845 | 37.345499549121456 | 37.345487493445845 |
| qwen3 | 4 | d0_tg128 | rattle | 2 | 9.810873821140461 | 9.81089513683537 | 9.810873821140461 | 9.81089513683537 |
| qwen3 | 4 | d0_tg128 | fresh | 2 | 9.606832555056748 | 9.60686586064067 | 9.606832555056748 | 9.60686586064067 |
| qwen3 | 4 | d2048_tg128 | rattle | 2 | 7.5904094891023455 | 7.590421947846724 | 7.5904094891023455 | 7.590421947846724 |
| qwen3 | 4 | d2048_tg128 | fresh | 2 | 6.163504503601687 | 6.163519019803765 | 6.163504503601687 | 6.163519019803765 |
| qwen3 | 8 | pp283 | rattle | 2 | 146.32289264863186 | 146.3209417167958 | 146.32289264863186 | 146.3209417167958 |
| qwen3 | 8 | pp283 | fresh | 2 | 81.28242301697958 | 81.28141627555473 | 81.28242301697958 | 81.28141627555473 |
| qwen3 | 8 | pp512 | rattle | 2 | 135.49753873823144 | 135.49650524113946 | 135.49753873823144 | 135.49650524113946 |
| qwen3 | 8 | pp512 | fresh | 2 | 91.09289557985896 | 91.09228567636077 | 91.09289557985896 | 91.09228567636077 |
| qwen3 | 8 | pp2048 | rattle | 2 | 110.54665321286977 | 110.54648214246893 | 110.54665321286977 | 110.54648214246893 |
| qwen3 | 8 | pp2048 | fresh | 3 | 74.28338488969874 | 74.28328060658687 | 74.18383174971956 | 74.18372659528785 |
| qwen3 | 8 | pp4096 | rattle | 2 | 85.4374801283098 | 85.43741741547302 | 85.4374801283098 | 85.43741741547302 |
| qwen3 | 8 | pp4096 | fresh | 2 | 65.45072796989972 | 65.45067679641822 | 65.45072796989972 | 65.45067679641822 |
| qwen3 | 8 | d0_tg128 | rattle | 2 | 12.532420463994942 | 12.532456010076164 | 12.532420463994942 | 12.532456010076164 |
| qwen3 | 8 | d0_tg128 | fresh | 2 | 13.087649905304545 | 13.087691879412759 | 13.087649905304545 | 13.087691879412759 |
| qwen3 | 8 | d2048_tg128 | rattle | 3 | 10.618750032376603 | 10.618775194382392 | 11.211712278119194 | 11.211740030279552 |
| qwen3 | 8 | d2048_tg128 | fresh | 2 | 8.887460321096485 | 8.887482264706046 | 8.887460321096485 | 8.887482264706046 |
| llama | 4 | 256 | rattle | 2 | 13.920857914367676 | 13.92082029101249 | 13.920857914367676 | 13.92082029101249 |
| llama | 4 | 256 | fresh | 4 | 8.633418757372421 | 8.633398039586694 | 8.35511804553764 | 7.3808309779100805 |
| llama | 8 | 256 | rattle | 2 | 17.509680564717087 | 17.509628559679285 | 17.509680564717087 | 17.509628559679285 |
| llama | 8 | 256 | fresh | 2 | 12.906421733578785 | 12.906383113147605 | 12.906421733578785 | 12.906383113147605 |
| qwen | 4 | 256 | rattle | 2 | 13.929106148525774 | 13.929079995451868 | 13.929106148525774 | 13.929079995451868 |
| qwen | 4 | 256 | fresh | 4 | 8.880100394339623 | 8.880074978630699 | 8.732986038168107 | 7.935672887905171 |
| qwen | 8 | 256 | rattle | 2 | 18.636073161161185 | 18.63602647244747 | 18.636073161161185 | 18.63602647244747 |
| qwen | 8 | 256 | fresh | 2 | 13.30591991731076 | 13.305869313412668 | 13.30591991731076 | 13.305869313412668 |
| qwen3 | 4 | 256 | rattle | 3 | 9.060379186385157 | 9.060348344385524 | 8.887884016857832 | 8.887856598559305 |
| qwen3 | 4 | 256 | fresh | 3 | 6.652787496604519 | 6.652769050333399 | 6.6261718137384955 | 6.626154013804869 |
| qwen3 | 8 | 256 | rattle | 2 | 12.703829500100754 | 12.703808143977117 | 12.703829500100754 | 12.703808143977117 |
| qwen3 | 8 | 256 | fresh | 3 | 9.977609710637369 | 9.977578921677072 | 9.665371177544023 | 9.665335817087758 |

## Single client against ik -rtr | Devbox 2

Two opposite-order pairs, eight threads, one 8,192-token slot, caching off. Prefill uses server prompt count over time to first streamed content. Decode excludes the first token and its latency. The d0 seed asks for an explanation of processes and threads (18 tokens on llama, 17 on both Qwens). Devbox 1 used “The”. These decode workloads are different. Values are tokens/s and ratios divide medians.

| Model | Case | Input | v4 output | ik output | v4 | ik | v4/ik |
| --- | --- | --- | --- | --- | --- | --- | --- |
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

v4 lost all 12 prefill medians and won all three decode medians. Per-pair ratios below are derived from extended_attempts.csv.

| Model | Case | Rep | v4 tok/s | ik tok/s | Mono ratio | Wall ratio |
| --- | --- | --- | --- | --- | --- | --- |
| llama | pp283 | 0 | 236.85391692489608 | 293.4378635776885 | 0.8071688978276259 | 0.8071713624391413 |
| llama | pp283 | 1 | 247.6221035299126 | 291.52314859842835 | 0.8494080306158149 | 0.849411660155981 |
| llama | pp512 | 0 | 258.79363026472606 | 380.80222786203797 | 0.679601145501925 | 0.6796017501130063 |
| llama | pp512 | 1 | 241.41445878274462 | 414.94222849427973 | 0.5818025792621218 | 0.58180753908901 |
| llama | pp2048 | 0 | 203.74581301024364 | 238.2896109282606 | 0.8550343937217779 | 0.8550348246960218 |
| llama | pp2048 | 1 | 211.71830954703987 | 258.4813656012448 | 0.8190853876625459 | 0.8190867665262221 |
| llama | pp4096 | 0 | 162.8393560587072 | 224.70200014176737 | 0.7246902829345968 | 0.7246906278534987 |
| llama | pp4096 | 1 | 121.44168386969059 | 227.94437565033778 | 0.5327689420860279 | 0.5327695299917481 |
| llama | d0_tg128 | 0 | 18.617566002920142 | 15.111497682737514 | 1.2320132917194404 | 1.232014213356509 |
| llama | d0_tg128 | 1 | 15.836878007715587 | 17.33729163905026 | 0.9134574383028106 | 0.9134643191755595 |
| qwen | pp283 | 0 | 241.27160166712693 | 213.34027038724344 | 1.130923858065728 | 1.1309200942389712 |
| qwen | pp283 | 1 | 215.60426496860208 | 355.77607984450816 | 0.6060111322347244 | 0.606019418710148 |
| qwen | pp512 | 0 | 233.29567058682557 | 209.49707140824069 | 1.113598720109119 | 1.113607071561231 |
| qwen | pp512 | 1 | 243.96850053876778 | 392.8618671475934 | 0.6210032607901642 | 0.6210079691793567 |
| qwen | pp2048 | 0 | 210.06250979577032 | 169.5697489991158 | 1.2387970792883916 | 1.238796938071023 |
| qwen | pp2048 | 1 | 224.06446322037138 | 327.3731035864347 | 0.6844314965576052 | 0.6844323938866472 |
| qwen | pp4096 | 0 | 165.81939215319366 | 215.8091246896902 | 0.7683613581753029 | 0.7683616395054087 |
| qwen | pp4096 | 1 | 180.19625201516797 | 272.32826241774114 | 0.6616876647887313 | 0.6616880925202749 |
| qwen | d0_tg128 | 0 | 16.09815922099527 | 15.881212333220072 | 1.0136605999103352 | 1.0136610869152105 |
| qwen | d0_tg128 | 1 | 19.653273136093816 | 17.50601747472768 | 1.1226581468038628 | 1.1226569449604682 |
| qwen3 | pp283 | 0 | 152.42416654833403 | 273.1860604127906 | 0.5579500151582314 | 0.5579553791022223 |
| qwen3 | pp283 | 1 | 179.47439200604512 | 249.31358837237335 | 0.7198740878013564 | 0.719863814623871 |
| qwen3 | pp512 | 0 | 146.12242285446968 | 296.3228312498537 | 0.49311901562948435 | 0.49312245174713676 |
| qwen3 | pp512 | 1 | 197.49837533234606 | 312.0411524747646 | 0.6329241312115655 | 0.6329273875715522 |
| qwen3 | pp2048 | 0 | 126.65993421500012 | 204.90357080485978 | 0.6181441041631476 | 0.6181447746587108 |
| qwen3 | pp2048 | 1 | 152.2955979616732 | 222.32216812264795 | 0.6850220976509038 | 0.6850227169062039 |
| qwen3 | pp4096 | 0 | 100.61006914609324 | 149.1341759328483 | 0.6746278545260855 | 0.6746279424040571 |
| qwen3 | pp4096 | 1 | 117.8884890144686 | 169.34741043679864 | 0.6961339928989656 | 0.6961342246112014 |
| qwen3 | d0_tg128 | 0 | 12.319513487819231 | 11.81212377061558 | 1.0429549949743888 | 1.0429547549855818 |
| qwen3 | d0_tg128 | 1 | 14.755386138663237 | 13.69537607367279 | 1.0773991206439486 | 1.077399223520811 |

### Clock sensitivity

The two rejected trials failed total or time-to-first-content clock agreement. Other rows have no retries. Including all completed attempts flips qwen pp2048 from an ik win to a v4 win. The large ik wall-time outlier remains in the CSV.

| Model | Engine | Case | Accepted | Total | Accepted mono | Accepted wall | All mono | All wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama | rattle | pp4096 | 2 | 3 | 142.141 | 142.140 | 144.324 | 121.442 |
| qwen | ik | pp2048 | 2 | 3 | 248.471 | 248.471 | 169.570 | 169.569 |

## SDK and prefix reuse | Devbox 2

v4 passed 5/5 models with identical signatures and token IDs at 4t and 8t. All 40/40 prefix transitions reused all but the final token. Fresh lacked the tokens extension and passed 9/15 semantic cases at each thread count.

Each model ran three strict OpenAI SDK 3.74.1 scenarios at both thread counts. The full signature includes tool arguments and generated token IDs. Each model matched its own signatures across 4t and 8t. Fresh stopped with KeyError for the missing top-level tokens field in all ten strict runs. This extension mismatch does not imply failure of every semantic case. The same 9/15 semantic outcomes repeated at both thread counts (18/30 runs). For two declared tools, switching auto → required → none → named → auto reused prompt length minus one at every change. See box2/results/sdk_*/strict.json, semantic.json and prefix.json as applicable.

The semantic prompts used rattle-serve’s tool-call format. Fresh llama.cpp had the same six failures at 4 and 8 threads, leaving 9/15 passes at each thread count. v4 passed the strict gate and did not run this separate semantic script.

- Llama 3.2 3B and Llama 3.1 8B both failed the parallel follow-up. Each model’s own chat template raised “This model only supports single tool-calls at once!”
- In `auto`, Llama 3.1 8B returned HTTP 500 for output outside the expected peg-native format. Llama 3.2 3B omitted the requested prose preamble.
- Qwen 2.5 3B made six Paris calls instead of one in `auto`. In the parallel case it repeated the calls as its final answer instead of reporting the weather.

See `box2/scripts/observe.py`, `box2/harness/evaluate.py` and `box2/results/sdk_fresh_*/semantic.json` in the audit archive.

| Model | t | SDK | v4 signatures | Fresh strict | Fresh semantics /3 | v4 reuse |
| --- | --- | --- | --- | --- | --- | --- |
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

## Four-turn cached tool sessions | Devbox 2

One first session and immediate replay per row. Lower wall time wins. All task and schema checks passed. v4 beat fresh 6/6 twice. It beat ik only on Qwen3 8t at first and lost all six replays. Eight rejected attempts. Native templates differ in length.

Turn 4 shows cached/prompt tokens. Schema and task columns count successes out of four for first/replay. Each engine passed 48/48 turns on each check. Repeat means identical complete session signatures. v4 repeated 6/6, fresh 4/6 and ik 4/6. Client work and model-specific rendered histories affect wall seconds. Comparing token rates across these distinct prompts would conflate work and speed.

| Model | t | Engine | Turn 4 | Replay 4 | Wall s | Replay s | Schema | Task | Repeat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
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

### Retry sensitivity in seconds

Each of eight rejected attempts retained both sessions. Either a bad turn or a bad session clock invalidates the pair. Replay 0 is the first session. With every completed observation, the qwen3 8t first-session win over ik becomes a loss on both clocks. All-wall medians also flip llama 8t first and qwen3 8t replay against ik to wins, and qwen 8t and qwen3 4t replay against fresh to losses. See trajectories.csv and trajectory_attempts.csv.

| Model | Engine | t | Replay | Accepted | Total | Accepted mono | Accepted wall | All mono | All wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama | fresh | 4 | 0 | 1 | 2 | 65.866 | 65.866 | 67.356 | 67.356 |
| llama | fresh | 4 | 1 | 1 | 2 | 57.319 | 57.319 | 61.636 | 111.326 |
| llama | ik | 8 | 0 | 1 | 2 | 21.563 | 21.563 | 23.220 | 62.212 |
| llama | ik | 8 | 1 | 1 | 2 | 16.464 | 16.464 | 22.866 | 22.866 |
| qwen | rattle | 4 | 0 | 1 | 2 | 38.844 | 38.844 | 39.946 | 40.715 |
| qwen | rattle | 4 | 1 | 1 | 2 | 34.760 | 34.760 | 35.125 | 35.125 |
| qwen | rattle | 8 | 0 | 1 | 2 | 26.308 | 26.308 | 25.838 | 25.838 |
| qwen | rattle | 8 | 1 | 1 | 2 | 34.504 | 34.504 | 30.246 | 47.532 |
| qwen3 | fresh | 4 | 0 | 1 | 2 | 97.572 | 97.572 | 98.350 | 98.350 |
| qwen3 | fresh | 4 | 1 | 1 | 2 | 66.089 | 66.089 | 68.518 | 85.528 |
| qwen3 | fresh | 8 | 0 | 1 | 2 | 61.075 | 61.075 | 69.830 | 107.302 |
| qwen3 | fresh | 8 | 1 | 1 | 2 | 54.278 | 54.278 | 54.936 | 54.936 |
| qwen3 | ik | 8 | 0 | 1 | 2 | 45.386 | 45.386 | 39.110 | 39.110 |
| qwen3 | ik | 8 | 1 | 1 | 2 | 28.956 | 28.956 | 28.953 | 38.800 |
| qwen3 | rattle | 4 | 0 | 1 | 2 | 63.740 | 63.740 | 62.490 | 62.490 |
| qwen3 | rattle | 4 | 1 | 1 | 2 | 57.093 | 57.093 | 59.769 | 112.117 |

## Startup and resident memory | Devbox 2

One accepted process per row, eight threads. Lower is better. One clock retry. Eviction was advisory. v4 reached readiness first in all comparisons but used more warm RSS than ik at one slot on all models.

Process launch to health uses monotonic seconds, with 2,048 context tokens per slot and POSIX_FADV_DONTNEED on the model. The OS may retain pages. Warm RSS follows one four-token request. v4 used less warm RSS than fresh throughout and less than ik at eight slots. RSS here is a snapshot, not peak memory.

| Model | Slots | Engine | Ready s | Ready MiB | Warm MiB |
| --- | --- | --- | --- | --- | --- |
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

The single retry in startup_attempts.csv changes qwen3 one-slot readiness. All-completed monotonic time trails ik and still beats fresh. All-completed wall time trails both.

| Model | Engine | Slots | Accepted | Total | Accepted mono | Accepted wall | All mono | All wall |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen3 | rattle | 1 | 1 | 2 | 3.633 | 3.633 | 5.664 | 6.989 |

## JSON grammar mask | Devbox 2

CPU 5, microseconds, lower is better. Each median uses 696 accept or 391 reject observations per phase. These are probe costs, outside the HTTP server. Medians split alternating first and replay observations in box2/runs/data/mask_*.json and convert nanoseconds to microseconds.

| Model | Accept first | Accept replay | Reject first | Reject replay |
| --- | --- | --- | --- | --- |
| llama | 22.939 | 14.321 | 22.196 | 14.292 |
| qwen | 24.720 | 16.855 | 24.904 | 16.875 |
| qwen3 | 24.652 | 16.829 | 24.001 | 16.807 |
| qwen7 | 25.730 | 16.849 | 24.350 | 16.915 |
| llama8 | 22.803 | 14.334 | 21.510 | 14.286 |

## Output parity | Devbox 1

IDs and text at eight threads. v4 matched v0.4 in 18/18 comparisons. v3 matched v4 in 3/3 smoke checks capped at 16 tokens. An extra full portable pass was interrupted. No logits or ULP comparisons.

Of the 18 exact v4 vs v0.4 checks, 12 covered one generated token each (`pp283`, `pp512`, `pp2048` and `pp4096`). Six covered 128 generated tokens each (`d0_tg128` and `d2048_tg128`).

Plain streaming /v1/completions on eight threads. v0.4 compares generated token IDs and decoded text against the first v4 block on all six workloads. The v3 smoke check uses a separate matched pair with the seed “The” and a limit of 16 tokens on each model. The initial longer portable run was interrupted during pp512 after pp283 took over 100 seconds. Its raw records remain in the audit and are excluded from smoke counts. No hidden logits or ULPs were measured.

| Model | v0.4 vs v4 | v3 vs v4 |
| --- | --- | --- |
| llama | 6/6 | 1/1 |
| qwen | 6/6 | 1/1 |
| qwen3 | 6/6 | 1/1 |

The comparison covers observed token sequences and decoded text only. The HTTP records contain no internal logits from which to compute ULP distances. For the extra portable Llama pp283 attempt, the clock-rejected request reached its first token at 107.085 s and finished at 107.086 s. The retry finished in 101.789 s. The timings above come from the parity, extended and smoke records in `box1/evidence/runs/data/v05/`. Smoke decode divides the 15 remaining tokens by the time from first token to completion. The operator interrupted pp512 and switched to the requested smoke scope. Neither pp283 attempt contributes to the matched smoke result. See parity.csv, single_trials.csv, evidence/interruption.log and complete_parity.py.

## Race trace | Devbox 2

One separate loopback capture per engine, Qwen 2.5 3B Q4_K_M, eight clients and eight threads. The 32-token cap and chat template differ from short serving. Excluded from all win counts. Actual prompt lengths were 44, 44, 43, 39, 42, 39, 42 and 42 tokens on both engines. The kit replayed race_trace.json and fresh_race_trace.json at recorded speed. The 1.3549× ratio is illustrative only.

For the same model and eight threads, the audited short-serving medians put v4 at 1.14× llama.cpp throughput and ik_llama.cpp `-rtr` at 1.44× v4 throughput. First-token times are medians across eight clients. The earliest arrivals were 0.30 s for v4 and 0.51 s for llama.cpp.

| Engine | Tokens | Seconds | Tokens/s | Median first token s |
| --- | --- | --- | --- | --- |
| rattle-serve v0.5 | 256 | 6.608176 | 38.7399 | 2.987244 |
| llama.cpp 6a72ead8 | 256 | 8.95367 | 28.5916 | 3.627384 |

## Proof scope and build provenance

Rattle commit `3237c1496bb7566637d2bacf51c67d8c984d4e56`. Both server BUILD.bazel targets specify `o3 = True, whole_program = True` with proving enabled. v4 targets `x86-64-v4+vbmi2+vnni+vpopcntdq` and v3 targets `x86-64-v3`. The v4 and v3 executable bytes differ. Each matches its own verdict byte for byte. Their entry theorem files have the same SHA-256. The package theorem ledgers are separate. Both closures independently matched 34 application packages, 204 input files (46 .rt, 123 .antt, 35 BUILD.bazel), 19 assembly contracts and two unsafe sites. The bundle contains only the two server closures under source, excluding the separate mask_probe and eval_scores targets. The inputs were matched to the per-tier JSON digests. The offline closure traversal matched both original inventories.

| Tier | Packages | Inputs | Assembly contracts | Unsafe sites | ZMM instructions |
| --- | --- | --- | --- | --- | --- |
| v4 | 34 | 204 | 19 | 2 | 3549 |
| v3 | 34 | 204 | 19 | 2 | 0 |

All 19 assembly contracts target `x86-64-v4+vbmi2+vnni+vpopcntdq` only. Both source trees contain the contracts, but v3 (`x86-64-v3`) compiles and executes the Rattle reference bodies and runs zero of the 19 machine-code kernels. This explains the zero ZMM count and helps explain why the 283-token prompt took roughly 47–63 times as long on v3.

Both builds have zero reported axioms and zero C FFI bindings. No unproved declarations or disabled proving appear in the scanned application inputs. Disassembly counted 3,549 instructions with ZMM operands on v4 and zero on v3. Symbol names such as attn_zmm alone do not imply register use. See box1/evidence/register_check.log and box2/runs/logs/*.zmm. The entry claim in replication/run24/llama_server/proofs/Guarantee.antt is closed by `its_claim = refl`.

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

Numerical equivalence, output quality, API correctness, cache behavior, isolation, availability, hardware correctness and speed remain outside this entry guarantee. The checker, compiler, trusted libraries and machine model remain part of the trust assumptions. Offline verification checks receipts and source. It does not rerun AnTT.

| Source relative to each tier | Line | Expression |
| --- | --- | --- |
| `llama2_rt/llama2_kernels/src/lib.rt` | 12 | `unsafe { f32x8::from_slice_unchecked(values.split_at(index).1) }` |
| `llama2_rt/replication/run24/batch_workers/src/lib.rt` | 28 | `let x = unsafe { f32x16::from_slice_unchecked(group) };` |

The raw binary accepts -m/--model (required), --host (127.0.0.1), --port (9931), -t/--threads (4), -np/--parallel (8), -c/--ctx-size (2048 per slot), -a/--alias (local-model) and --api-key (off). The launcher explicitly supplies port 8080 by default. `-t` and `-np` each accept 1 to 8, `-c` accepts 1 to 32768, and `--alias` requires 1 to 128 UTF-8 bytes. `--host` accepts only a numeric IP address. Hostnames such as `localhost` cause the binary to exit with status 1. See `replication/run22/protocol/src/lib.rt`, `replication/run24/llama_server/src/main.rt` and the launcher’s `DEFAULT_PORT`.

Set `RATTLE_MODULE` to `<checkout>/rattle`, the directory containing `MODULE.bazel` one level below the Git repository root. Use a clean, bootstrapped checkout of the pinned commit with the original Bazel toolchain on x86-64 Linux. A different toolchain can change bytes.

### Handoff hashes

| File | Bytes | SHA-256 |
| --- | --- | --- |
| llama_server | 1058560 | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| llama_server.json | 38608 | fc83d8cf0b2deed965c1fa21f77700b73b207ddb0e8dc0a7fe8699e72147cff3 |
| llama_server.proof | 5500 | e06d0a6f44107fe6f68203f3a6682916c73f30c3fe216042841ee50951e11826 |
| llama_server.theorem | 5300925 | b07fe51e2f0495950ed3b3ecf142750f3f8116243c8239f5c7c7a87ee299f977 |
| llama_server.v3 | 1053528 | f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f |
| llama_server.v3.json | 38611 | 3b0aa9972a65e813dedd863d0b0239cd8056e3edbc57858d626d02ca413f696a |
| llama_server.v3.proof | 5503 | bd1ac51bc420ac56a00019a6e6184a9921403169f787dda9927e64030b8c8572 |
| llama_server.v3.theorem | 5300925 | b07fe51e2f0495950ed3b3ecf142750f3f8116243c8239f5c7c7a87ee299f977 |
| llama_server.v3.verdict | 1053528 | f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f |
| llama_server.verdict | 1058560 | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| mask_probe | 334400 | 4e14421a5a84eb97a6c93eb76a895814ececfe70d6ccdef2c7fb9e357309a6ce |
| mask_probe.theorem | 2978517 | bda8767cc18d788de7aad8878709967e195d4152996d5a61a6941be3b560a353 |
| mask_probe.verdict | 334400 | 4e14421a5a84eb97a6c93eb76a895814ececfe70d6ccdef2c7fb9e357309a6ce |
| v05_merged_src.tar.gz | 785641 | 28dd2dca9d4fc21e16999fd26a129eafc580f38c025e26b4659ff2d26d7ba065 |

The 34 per-package theorem digests for each tier are in llama_server.proof and llama_server.v3.proof. The JSON inventories identify all source paths, digests and contracts. The probe and merged archive hashes describe build inputs and evidence outside the shipped server closures.

### Negative controls | Devbox 1

The unchanged runner stopped on the first attention mutation in each tier. Its diagnostic pattern did not recognize the omega counterexample, so the original runs remain failed. The separate assembly check used the exact edits from harness/mutations.py, required a successful clean build, and checked the theorem failure, package, proof location and diagnostic. Original logs and separate clean and rejection logs are under evidence/runs/data/v05/mutations. Counts cover unique compiler rejections, not an unchanged harness pass.

| Tier | Rejections | Cases |
| --- | --- | --- |
| v4 | 11 | assembly_attn_zmm_rdi, assembly_attn_zmm_rdx, assembly_fused_q4_14_rdi, assembly_fused_q6_7_rdi, assembly_half_1, definitions, index, instructions, response, softmax, vector |
| v3 | 11 | assembly_attn_zmm_rdi, assembly_attn_zmm_rdx, assembly_fused_q4_14_rdi, assembly_fused_q6_7_rdi, assembly_half_1, definitions, index, instructions, response, softmax, vector |

The original v4 and v3 harnesses each exited 1 at assembly_attn_zmm_rdi. Their diagnostic allowlist omitted “goal does not follow from what it read”. The checker did emit an error beginning with `error:` and an omega counterexample. Both failures stand. The six nonassembly receipts per tier came from the original runs. assembly_verification.py applied the original five edits per tier one at a time, required clean target success before each edit and checked exit 1, RattleTheorem, package-specific proof position, expected reason and absence of infrastructure errors. Eight assembly rejections were register counterexamples and two were half_1 type errors. Both review scripts exited 0. Clean target success can include cache hits.

The verifier already recognized the error prefix. Step 5 now names 22 .log/.exit pairs and additionally checks the tier, the tactic failure or the assembly proof location and specific diagnostic. The logs are byte copies. The .exit files serialize the actual exit fields from the corresponding JSON receipts because the original evidence did not store separate .exit files. See mutations.csv for edits, source hashes and original log paths. The two early attention failures are not double counted.

## Rejected exploration: resident Q8 repacking

A separate 64×6 C prototype on a fresh llama.cpp host converted transformer projections while leaving single-row decode, embedding and output head on the original backend. Eight threads, one uncached slot, one generated token. These prompt rates use complete loopback time. They cannot be pooled with the release measurements. One reference observation per point. The prototype beat ik on pp283 and pp512 but lost on pp2048 and pp4096 for both models. It added 2,656.9 MiB on llama and 2,621.8 MiB on qwen. An incorrect conversion-count check invalidated the first pass after timing. The rerun checked 193 and 249 projection names, excluding the final three single-row projections. Qwen pp4096 rejected a 58.85-second clock difference. Both the earlier 225.05 and rechecked 135.46 trail ik at 276.96 tokens/s.

| Checkpoint | Engine | pp283 | pp512 | pp2048 | pp4096 | Ready s | Conversion s | Extra weight MiB | Warm RSS MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama | exact | 185.51 | 200.80 | 181.56 | 147.33 | 2.02 | 0.00 | 0.0 | 2911.2 |
| llama | resident | 428.28 | 416.69 | 292.52 | 230.12 | 3.48 | 1.76 | 2656.9 | 5566.0 |
| llama | ik | 300.83 | 401.13 | 311.51 | 250.76 | 2.64 | 0.00 | 0.0 | 2923.1 |
| qwen | exact | 194.84 | 224.97 | 189.59 | 135.63 | 1.53 | 0.00 | 0.0 | 2370.7 |
| qwen | resident | 392.57 | 402.52 | 301.06 | 135.46 | 2.97 | 1.84 | 2621.8 | 4992.7 |
| qwen | ik | 335.84 | 396.60 | 309.50 | 276.96 | 1.59 | 0.00 | 0.0 | 2385.1 |
| llama | resident first pass | 396.47 | 361.92 | 297.66 | 210.32 | 3.89 | 1.95 | 2656.9 | 5565.8 |
| qwen | resident first pass | 390.63 | 405.35 | 295.91 | 225.05 | 3.32 | 2.09 | 2621.8 | 4992.6 |

Greedy outputs changed on Qwen. All three engines passed only one of three semantic scenarios per model in this earlier screen. WikiText-2 perplexity used four 512-token chunks, 255 predictions per chunk. Neither that sample nor first-token agreement establishes equivalence. The prototype had no Rattle proof. v0.5 keeps the existing quantized-weight arithmetic. The lossy Q8 conversion belongs to the prototype. The pinned ik source maps Q4_K and Q6_K to R4 layouts in ggml/src/iqk/iqk_quantize.cpp. The evidence does not show that ik used the prototype's Q8 conversion. See v05_agent_and_ik/REPORT.md and MEASUREMENTS.md.

| Model | Engine | Same 32-token sequences as exact | Same first tokens as exact | Same 32-token sequences as ik | Semantic scenarios passed |
| --- | --- | --- | --- | --- | --- |
| llama | exact | 3/3 | 4/4 | 2/3 | 1/3 |
| llama | resident | 3/3 | 4/4 | 2/3 | 1/3 |
| llama | ik | 2/3 | 4/4 | 3/3 | 1/3 |
| qwen | exact | 3/3 | 4/4 | 1/3 | 1/3 |
| qwen | resident | 1/3 | 4/4 | 2/3 | 1/3 |
| qwen | ik | 1/3 | 4/4 | 3/3 | 1/3 |

| Checkpoint | Exact | Resident | ik with runtime repacking |
| --- | --- | --- | --- |
| llama | 8.9907 | 8.9638 | 8.9568 |
| qwen | 8.6411 | 8.6185 | 8.6286 |

## Reference and evidence inventory

Fresh llama.cpp commit `6a72ead8115d17ffe8d37bd32d49cd1135548f96`, source archive SHA-256 `f0bb988e0bb224aa906e5e6da08833757d25ad67a019f2b34b0029efd8827ccc`. Both guests used CPU-native Release, OpenMP and CPU repacking on, CUDA off. Devbox 1 rebuilt with Make. Devbox 2 reused the pinned Run 28 build. The executable and build-library hashes differ across the two builds. “Fresh” identifies the pinned source comparison, not a shared binary.

The ik executable hash matches Run 23 RESULTS.md. Run 23 scripts/source.sh pins `bd8c4cde42e7974922c4a43ea3d5232f36090b60` and its source/ik.tar.gz SHA-256 is `4dff77db7401392043f2870d593b667bada91c11c839499f3e9de975331f919d`. This is archive-based attribution. The runtime banner reports `3237c1496`, the enclosing Rattle checkout prefix, so it cannot establish the ik revision independently. The actual binary and mapped library hashes below identify the measured build. See box2/results/trajectory_ik_llama_4/server.log and runtime_pins.csv.

### Executable hashes by guest

| Guest | Engine | SHA-256 of executable |
| --- | --- | --- |
| 1 | rattle | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| 1 | fresh | fb84827b8af42a4786947ccd276b2b1855ec458059aecfbf852f134e3f2ee9b7 |
| 1 | old | 19d480abb400014b32c8c90364a877cdad3635da46c69e9a28c9fc75793f65a9 |
| 1 | portable | f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f |
| 2 | rattle | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| 2 | fresh | 7586a06b57dccf2b8554454aa48b55dd5a5b3fabc93b857903c81818a5171272 |
| 2 | ik | 6efc1b002f9d1a8f5006b0b34beb18c0dd146a4ef39631ae31394105c70b368f |

### Devbox 1

Devbox 1, Intel Xeon 2.60 GHz family 6 model 106, four cores with two threads each, KVM Linux 6.1.190+. AVX2, AVX-512 and VNNI available. CPU masks were 0,2,4,6 and 0-7. One active inference process at a time. An orphaned server with no connected client was suspended with SIGSTOP during measurements. See machine.log and evidence/setup.log.

The installed reference reported an unknown commit and older library versions. The measured build used the Run 28 source archive hash for 6a72ead8115d17ffe8d37bd32d49cd1135548f96, native Release with OpenMP and repacking. The build used Make because Ninja was unavailable. The installed Qwen checkpoints differed from the handoff registry. Both measured files came from the pinned revisions. The first Qwen 2.5 download had two writers and failed validation. A separate single-writer download passed. No invalid file was served.

Rattle compiler commit 3237c1496bb7566637d2bacf51c67d8c984d4e56. Binary and verdict hashes matched. The initial disassembly count in environment.log included function symbols. register_check.log counts register operands and supersedes that line.

The parity wrapper expanded the shell status variable too early. Its parity_status file is unreliable. Completion was verified independently through end records, payloads, token counts, output hashes and the final model and runtime checks. Runtime files matched before and after each completed launch. The server arguments, affinity snapshots and process inventories are in the per-attempt directories. The file list is FILES.txt and the local checksums are SHA256SUMS.

| Engine or model | File | SHA-256 |
| --- | --- | --- |
| llama | llama.gguf | 6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff |
| qwen | qwen.gguf | 626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d |
| qwen3 | qwen3.gguf | fbe1d5edd4ce802ae3ae7c7e4ab7d09789d697fdac1fc7929f8df4ca3c41bae3 |
| rattle | llama_server | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| fresh | libggml-base.so.1.3.0 | df11da85b9d299f1f4e2043b8bd782f820283498ef8dde1a12990c465679d7e8 |
| fresh | libggml-cpu.so.1.3.0 | 4d2c1d112885b2f8f707b96d332032a07f8043d18795c634dfae8b759a3f2caa |
| fresh | libggml.so.1.3.0 | 1e3340ab65289c0a255dd5a1d6fe38ce8bf043298740f23fa08a27f78451a223 |
| fresh | libllama-common.so.1.2.0 | 4b32d7fa8a2721e1202a6995e451cb9606a8a86a838b5af375c76467ec0cfd33 |
| fresh | libllama-server-impl.so | 1251dcedac90046020539f25a9ab7eed7234504c5eb0389de1f48ddba52edf11 |
| fresh | libllama.so.1.2.0 | 98baf096cc6bcde89ac5d5c19f89c8c906ec5eb56e9276c45bea1b99803c9d54 |
| fresh | libmtmd.so.1.2.0 | 51f556cc0ed32306466381292c4aa6738ac611ad7047448c10ef5103e613d45f |
| fresh | llama-server | fb84827b8af42a4786947ccd276b2b1855ec458059aecfbf852f134e3f2ee9b7 |
| fresh | ld-linux-x86-64.so.2 | bc3a160bc03c5b3d03f8eefada00cc99cb9dee5b0c1057565551b667e087df64 |
| fresh | libc.so.6 | 097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514 |
| fresh | libgcc_s.so.1 | 96c052980c61f341ed58c5286b8c4f14d798ddfd83bd72a2e80a4a8262b0a76f |
| fresh | libgomp.so.1.0.0 | 9764c1d108d206ca681320d9111fbba20797e85e021198354dbc75a256dd1402 |
| fresh | libm.so.6 | 9f251faba7797b5ff70da47a84169d1d1d3f31516660f55cf301bb5647222416 |
| fresh | libstdc++.so.6.0.33 | a0a19f42e7000e42d63823b037626f771c2ee79be75869aed9bb16b011cc70e1 |
| old | llama_server | 19d480abb400014b32c8c90364a877cdad3635da46c69e9a28c9fc75793f65a9 |
| portable | llama_server.v3 | f254ba042a065cee78c6be8f29bb5c7430b6b85ef83b43c796f2d2c01837922f |

### Devbox 2

| Engine | File | SHA-256 |
| --- | --- | --- |
| rattle | llama_server | 3f5ff7ee95fc0cc1a75d9a43db53f23f10c936e864ed8345b1cfd0e7ed915660 |
| fresh | libggml-base.so.1.3.0 | 7a3ac4928dd9dbaf679eb3df46fdce20a15919c90ef322435c4f37699e41fba4 |
| fresh | libggml-cpu.so.1.3.0 | 009a645139f8484fc56e0ce59b08588f1bca50cd1c79b3a7ff6314fbab43280c |
| fresh | libggml.so.1.3.0 | 0b193df43793712763935b6ce6378aa3192d181f5adfe8198d456ab83e1442b3 |
| fresh | libllama-common.so.1.2.0 | 82167a6f8359279d21669b18565d23a60970badff6c58b6f5c852eeec5a88230 |
| fresh | libllama-server-impl.so | 911af1d2bcee680fce9baf17e7a523eec0c634d150564400841d7db5ad448b4d |
| fresh | libllama.so.1.2.0 | 3919065231387e1a2941567b902c66bb3ced47ff4648d9342442ef9c86b4d53c |
| fresh | libmtmd.so.1.2.0 | 46779e0b46a889bd47b56e4313a27f2ee6d41a5c9819eac2f351327b18008baa |
| fresh | llama-server | 7586a06b57dccf2b8554454aa48b55dd5a5b3fabc93b857903c81818a5171272 |
| fresh | ld-linux-x86-64.so.2 | bc3a160bc03c5b3d03f8eefada00cc99cb9dee5b0c1057565551b667e087df64 |
| fresh | libc.so.6 | 097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514 |
| fresh | libgcc_s.so.1 | 96c052980c61f341ed58c5286b8c4f14d798ddfd83bd72a2e80a4a8262b0a76f |
| fresh | libgomp.so.1.0.0 | 9764c1d108d206ca681320d9111fbba20797e85e021198354dbc75a256dd1402 |
| fresh | libm.so.6 | 9f251faba7797b5ff70da47a84169d1d1d3f31516660f55cf301bb5647222416 |
| fresh | libstdc++.so.6.0.33 | a0a19f42e7000e42d63823b037626f771c2ee79be75869aed9bb16b011cc70e1 |
| ik | llama-server | 6efc1b002f9d1a8f5006b0b34beb18c0dd146a4ef39631ae31394105c70b368f |
| ik | libmtmd.so | 8d67e3d7cc8a020bc234ab0ad8e93682d7a6e629fa58ec740c7e4bc15f3b2069 |
| ik | libggml.so | 51db5f647013ceb15c2d3613254469f0cad4972cb6cbade5d238e6776ccbca0b |
| ik | libllama.so | 9712fb031555ee40a8868a5cc78c9046c605058704972e91f94d7a0601a6270f |
| ik | ld-linux-x86-64.so.2 | bc3a160bc03c5b3d03f8eefada00cc99cb9dee5b0c1057565551b667e087df64 |
| ik | libc.so.6 | 097407f53c91508039447fce0de01efeb60360abaa6508a47ec9023ff1d63514 |
| ik | libgcc_s.so.1 | 96c052980c61f341ed58c5286b8c4f14d798ddfd83bd72a2e80a4a8262b0a76f |
| ik | libgomp.so.1.0.0 | 9764c1d108d206ca681320d9111fbba20797e85e021198354dbc75a256dd1402 |
| ik | libm.so.6 | 9f251faba7797b5ff70da47a84169d1d1d3f31516660f55cf301bb5647222416 |
| ik | libstdc++.so.6.0.33 | a0a19f42e7000e42d63823b037626f771c2ee79be75869aed9bb16b011cc70e1 |

### Local evidence and replay

| Evidence root | Entries | SHA-256 of SHA256SUMS |
| --- | --- | --- |
| handoff_bin | 14 | a5ac61aa21160e2aa6063bfed136879f8afb2e2533e2ddc3911e982053893d26 |
| box1 | 1160 | d6f086cc7132c135a2be5f612c255a995b8728f16ae984f9a80c9c6ce47ed69c |
| box2 | 1333 | 7e182d33f6c6d86ad1a8f3cb702dfad8b18b2a2d356537c805fae39958ea181f |
| v05_agent_and_ik | 428 | c697af3cab0c8fc2d930fb1b19a932917032aadb09f49493f5262ba2816bdbde |

The release tarball contains 17 full-precision CSV ledgers at its root, `v05_metrics.json`, `RESULTS.md`, both server binaries and their proof receipts, the two source closures and mutation logs. It excludes raw guest journals, replay scripts, model weights, build environments and reference servers.

The separate full `run29_v05` audit archive containing raw guest journals (`box1/`, `box2/`, `handoff_bin/`) and benchmark harness scripts is not published in this repository yet, so outsiders cannot rerun the journal summarizers or original benchmarks from this repo alone. A new benchmark also requires the original environment and weights.

The loose assets directory carries the full bundle manifest for installer lookups. Run a complete manifest check from the extracted bundle. The adjacent .tar.gz.sha256 covers the archive.

The original guest archives retain process.json launch arguments and mapped files, raw responses, lane journals, failed attempts and logs. Devbox 1 includes attempts.csv, runtime.csv, requests.csv, single_trials.csv, sustained_trials.csv, sensitivity.csv, paired_rates.csv, repeatability.csv, parity.csv and mutations.csv. Devbox 2 includes serving_attempts.csv, serving_pairs.csv, extended_attempts.csv, trajectories.csv, trajectory_attempts.csv, startup_attempts.csv and runtime_pins.csv. The CSV copies inside the release preserve all recorded precision. Some fields such as rejected or incomplete work have no corresponding accepted rate.

Journal replay requires disposable copies of `box1`, `box2` and `handoff_bin` from the unpublished audit archive. A new measurement requires the original Linux environment, model files, matching linked libraries, SDK, toolchain and prepared application paths. Devbox 1 used verification.py for prepare, extended and sustained, then complete_parity.py for the final parity design. Devbox 2 used harness/run.sh as documented in box2/REPRODUCE.md. Do not include exploratory client probes or the separate prototype in the audited rates. These measurements cover the rows shown, not the earlier proposed 600-cell design. Neither the archive checksums nor offline verification authenticate a publisher.

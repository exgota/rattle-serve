# Results

v0.9 added the HTTP server to the engine of v0.8, and was measured [over HTTP](#v09-the-http-server). The [races of v0.8](#v08-the-engine) were not repeated. Results of the v0.7 server are in [`server/RESULTS.md`](server/RESULTS.md).

## v0.9: the HTTP server

All of it ran on the Ice Lake machine described below, with 8 threads. There were two builds:

- **The released program**, SHA-256 `847d2a867e35d3fbe0edc1a229c4acb5cd3a68c0b09b0d3805f4807a257e702e`. It ran every check of `./reproduce.sh http 9b`, and those with load, random requests and the server's options, on the 9B.
- **The build before it**, SHA-256 `b5105eae346c49828a2e3ac1889b6203b37c336e172a9520eae3738d82b060a5`. It gave the speeds, the memory, the comparisons with v0.8 and the templates, and everything on the 27B. The released program differs from it in two places that read and refuse requests: a head of exactly 16,384 bytes is taken however TCP cuts it, and an answer to `HEAD` has no body. The engine and the kernels have the same source, so the 27B was not run again.

### Speed

One client sent the same request to both servers and read both as streams. `Decode` and `first text` are by the client's clock, so they include HTTP. Up to 256 greedy tokens, thinking off, context of 4,096. The engines and v0.8's command line took turns for each prompt, and the one that went first rotated. The prompts are a subset of the 24, chosen by position before the runs, with all four kinds in it. The time to the last text runs from the request to the last event that has text in it. The events that follow, for the reason to end, the usage and `[DONE]`, aren't in it.

| 8 threads, medians | 9B, 8 prompts | 27B, 6 prompts |
|---|---:|---:|
| Decode, rattle-serve | **46.3** tokens/s | **15.7** |
| Decode, openset-llm's server | 29.3 | 11.0 |
| Decode relative to openset-llm | **164.7%** [126.3–187.3], faster on 8 of 8 | **141.6%** [127.7–219.4], faster on 6 of 6 |
| Time to the first text, relative to openset-llm | 74.9% [66.4–100.8], shorter on 7 of 8 | 99.0% [43.5–109.1], shorter on 4 of 6 |
| Time to the last text, relative to openset-llm | 65.9% [54.2–92.9], shorter on 8 of 8 | 75.7% [48.1–99.6], shorter on 6 of 6 |
| Decode relative to v0.8's command line | 102.3% [78.1–162.2] | 101.7% [93.6–120.3] |
| Prompt reading relative to v0.8's command line | 99.2% [85.7–146.1] | 94.2% [85.8–101.7] |

```sh
python3 ternary/benchmark/http_check.py race work 9b --prompts 0,3,6,9,12,15,18,21 --tokens 256      # --program FILE times an older command line
```

- **HTTP costs no speed that this machine can show.** The 94.2% for reading prompts on the 27B looked like a loss, so one prompt of 422 tokens ran 6 more times on each, in alternating order: 100.2% of v0.8's command line. The machine is noisy, by up to a factor of 1.6 between runs, so a loss of a few percent could hide there.
- **First text on the 27B is a tie.** Nearly all of that time is reading the prompt. On the 9B, openset-llm read these prompts more slowly than in the race of v0.8 (a median of 71.5 tokens/s against 93.7 on the same 8), so the 74.9% may not repeat.
- **The engine is not faster than in v0.8.** On these same prompts the race of v0.8 gave 162.1% for the 9B and 129.7% for the 27B. The difference to 141.6% is the noise of 6 prompts.
- **One 27B server at a time.** The machine's memory guard ended a first 27B race, as it did for v0.8. This one started each server anew for each prompt (`--one-at-a-time`), and every server answered a short request before it was timed.

### Replies

| Check | 9B | 27B |
|---|---|---|
| JSON and streamed replies = speculative and plain command line, text and token counts | 6 of 6 conversations | 6 of 6 |
| Replies over HTTP = v0.8's command line, in the race, and = the replies published with v0.8 | 8 of 8 | 6 of 6 |
| 3,038 prompt tokens: reply = v0.8's command line | same, 566 tokens | same, 114 tokens |
| A short prompt again after long ones, after broken requests and after clients that left | same | same |
| Conversations through the server's template = the same through the model's own Jinja template: prompt token count and up to 4 reply tokens | 28 of 28 | 28 of 28 |
| Conversations that the model's own template refuses, refused with a 400 | 4 of 4 | 4 of 4 |

The 6 conversations are 2 benchmark prompts, one of several turns with and without a system message, one with emoji and Chinese, and a short one. The template check compares what the model makes of both prompts, and how many tokens they have. It doesn't compare the prompts' text, so a difference that changes neither would go unnoticed.

### Broken requests and lost clients

On both models: 33 malformed requests and 30 that ask for something the server can't do got the right 4xx status, 20 clients at once got 16 right replies and 4 times 503, and `/health` answered within 25 ms meanwhile. Clients that left before the reply, in the middle of a stream or by a killed `curl` changed no later reply. Neither did 3,000 requests with random changes. A request that never ends got a 408 after 10 s, the API key was asked for, and `--depth 0` with `--check-sums` gave the same replies. These checks ran in several launches of the server, two or more for each model. In each launch of the main checks the process that had started was still running at the end, but no single process went through all of them. An idle server used no measurable processor time.

Two checks came with the released program and ran on the 9B only. Heads of 16,384 bytes got a 200 and heads of 16,385 a 431, sent in one piece and cut at each place in the empty line that ends them. `HEAD` got its 405, 404 or 431 without a body. The build before it fails 8 of these 15 checks.

### Memory

| Highest resident memory | 9B | 27B |
|---|---:|---:|
| 3,038 prompt tokens and the reply | 2.32 GiB | 6.63 GiB |
| The race | 2.26 GiB | 6.54 GiB |
| openset-llm's server in the race | 3.18 GiB | 7.90 GiB |

## v0.8: the engine

### Method

- **Engines.** rattle-serve is the program of the tag `v0.8`, SHA-256 `4fb1e47f8383c5bc501e0fef0d14b3472c41a625db8dc5d61884ad96d3d9fea3`, on every machine. openset-llm is 0.3.8, commit `e817f14`, with its fork of llama.cpp at `e3de715`, built by its own installer with `-march=native`, in its default speculative mode.
- **Models.** Both engines read the same file. 9B: SHA-256 `aa237572d0384b84c3187a03f8141b685a71e858acf540648656a2f58b8d8d0c`. 27B: `08e7d363c8cc0d56a8632d7f4dd1199f8bc68690fb50522093714cbf9b5235af`.
- **Prompts.** openset-llm's own 24 benchmark prompts: 6 chat questions, 6 edits of Python files, 6 edits of JSON records and 6 maths problems. The 12 edits are the prompts over 1,000 tokens.
- **Trials.** Up to 256 new tokens, greedy, thinking off, context of 4,096. For each prompt the engines ran one after the other in rotating order. Because three arms (`rattle`, `openset`, `rattle_plain`) rotated cyclically in the 8-thread Intel 9B runs (Ice Lake and Sapphire Rapids), `rattle` ran before `openset` on 16 of 24 prompts there; in the 8-thread 27B runs (Ice Lake and Zen 4), `rattle` ran before `openset` on 12 of 24 prompts. Each prompt was timed once on each engine, with one exception: on Ice Lake 27B (8 threads), the initial run hit the machine's memory guard at prompt 2 (`sb-mt_bench-145`, recorded at 13.44 tokens/s) and resumed with one server running at a time (16.03 tokens/s). The CSV retains the resumed 16.03 tokens/s measurement; the 24-prompt paired median is 131.0% either way. Two sets of runs without speculation came later and not in turns: `openset_plain` on Sapphire Rapids and `rattle_plain` on Zen 4. Read the speed ratios that involve these as rough.
- **Numbers.** Each engine's own timer gives its speeds. Every percentage is the median of the paired ratios, so it differs a little from the ratio of the two medians. 131.0% of openset-llm's speed means 31.0% faster.
- **Memory** is resident memory. On Sapphire Rapids and Zen 4 it was sampled while the race ran.

| Processor | Family/model | Machine |
|---|---|---|
| Intel Ice Lake, 2.60 GHz | 6/106 | Virtual machine, 8 vCPUs on 4 cores |
| Intel Sapphire Rapids | 6/143 | Rented container on a shared host, 8 vCPUs, 16 GiB |
| AMD EPYC Zen 4 | 25/17 | Rented container on a shared host, 8 vCPUs, 16 GiB. The 9B and the 27B ran in different containers |

The containers don't show whether 8 vCPUs are 8 cores or 8 hardware threads, nor what else ran on the host. Their absolute speeds are therefore not a measure of the processors.

### Every race

This is the output of `python3 ternary/benchmark/bench.py table FILE`. `plain` is without speculation. Ranges are the lowest and the highest prompt.

```text
ternary/results/ice_lake/9b_8_threads.csv: 9b, 8 threads
  rattle        24 prompts, decode 46.9 [31.0-56.1] tokens/s, prompt reading median 101.2, drafts accepted 89.9%, ready in 0.65 [0.58-3.29] s
  openset       24 prompts, decode 30.1 [17.2-35.3] tokens/s, prompt reading median 93.5, drafts accepted 80.3%
  rattle_plain  24 prompts, decode 23.5 [17.2-27.2] tokens/s, prompt reading median 105.3, ready in 0.65 [0.59-0.93] s
  rattle as % of openset: decode 161.9 [132.7-265.4], ahead on 24 of 24; reading 12 prompts over 1000 tokens 100.1 [83.5-114.8]; identical replies 19 of 24
  rattle as % of rattle_plain: decode 190.1 [134.8-295.9], ahead on 24 of 24; identical replies 24 of 24

ternary/results/ice_lake/9b_4_threads.csv: 9b, 4 threads
  rattle        24 prompts, decode 30.4 [23.7-33.9] tokens/s, prompt reading median 60.5, drafts accepted 89.9%, ready in 1.08 [1.01-1.24] s
  openset       24 prompts, decode 22.7 [14.8-25.8] tokens/s, prompt reading median 60.5, drafts accepted 80.3%
  rattle as % of openset: decode 137.7 [99.6-181.2], ahead on 23 of 24; reading 12 prompts over 1000 tokens 94.8 [86.8-101.7]; identical replies 19 of 24

ternary/results/ice_lake/27b_8_threads.csv: 27b, 8 threads
  rattle        24 prompts, decode 15.5 [10.4-19.2] tokens/s, prompt reading median 30.3, drafts accepted 82.3%, ready in 1.84 [1.71-11.86] s
  openset       24 prompts, decode 11.6 [6.4-14.6] tokens/s, prompt reading median 29.1, drafts accepted 75.5%
  rattle_plain  24 prompts, decode 6.7 [1.4-8.9] tokens/s, prompt reading median 25.4, ready in 2.59 [1.90-11.13] s
  openset_plain 10 prompts, decode 6.1 [4.1-7.0] tokens/s, prompt reading median 26.1
  rattle as % of openset: decode 131.0 [89.2-269.5], ahead on 22 of 24; reading 12 prompts over 1000 tokens 97.8 [84.6-132.4]; identical replies 19 of 24
  rattle_plain as % of openset_plain: decode 124.2 [107.6-185.2], ahead on 10 of 10; reading 4 prompts over 1000 tokens 97.9 [76.8-129.6]; identical replies 9 of 10
  rattle as % of rattle_plain: decode 234.3 [136.6-1379.9], ahead on 24 of 24; identical replies 24 of 24
  openset as % of openset_plain: decode 195.3 [94.7-266.1], ahead on 9 of 10; identical replies 7 of 10

ternary/results/ice_lake/27b_4_threads.csv: 27b, 4 threads
  rattle         8 prompts, decode 10.0 [6.7-11.9] tokens/s, prompt reading median 17.0, drafts accepted 83.2%, ready in 3.71 [3.13-6.98] s
  openset        8 prompts, decode 8.9 [5.8-10.2] tokens/s, prompt reading median 18.5, drafts accepted 75.0%
  rattle as % of openset: decode 112.7 [101.8-135.2], ahead on 8 of 8; reading 4 prompts over 1000 tokens 88.1 [73.5-94.7]; identical replies 6 of 8

ternary/results/sapphire_rapids/9b_8_threads.csv: 9b, 8 threads
  rattle        24 prompts, decode 71.0 [37.4-83.3] tokens/s, prompt reading median 156.8, drafts accepted 89.9%, ready in 0.59 [0.49-1.49] s
  openset       24 prompts, decode 45.5 [32.8-50.7] tokens/s, prompt reading median 147.0, drafts accepted 80.3%
  rattle_plain  24 prompts, decode 29.8 [24.6-34.3] tokens/s, prompt reading median 160.8, ready in 0.57 [0.48-1.35] s
  openset_plain 24 prompts, decode 22.6 [16.9-29.7] tokens/s, prompt reading median 143.0
  rattle as % of openset: decode 154.7 [106.4-183.4], ahead on 24 of 24; reading 12 prompts over 1000 tokens 99.0 [93.9-106.2]; identical replies 19 of 24
  rattle_plain as % of openset_plain: decode 131.6 [83.3-176.8], ahead on 23 of 24; reading 12 prompts over 1000 tokens 103.6 [94.8-112.7]; identical replies 16 of 24
  rattle as % of rattle_plain: decode 230.7 [151.7-279.9], ahead on 24 of 24; identical replies 24 of 24
  openset as % of openset_plain: decode 191.9 [110.2-275.7], ahead on 24 of 24; identical replies 19 of 24

ternary/results/sapphire_rapids/9b_4_threads.csv: 9b, 4 threads
  rattle        24 prompts, decode 42.0 [30.0-46.5] tokens/s, prompt reading median 83.4, drafts accepted 89.9%, ready in 0.92 [0.85-1.22] s
  openset       24 prompts, decode 27.2 [20.0-29.9] tokens/s, prompt reading median 83.8, drafts accepted 80.3%
  rattle as % of openset: decode 157.5 [141.7-177.0], ahead on 24 of 24; reading 12 prompts over 1000 tokens 93.8 [91.8-97.6]; identical replies 19 of 24

ternary/results/zen4/9b_8_threads.csv: 9b, 8 threads
  rattle        24 prompts, decode 82.9 [57.1-90.9] tokens/s, prompt reading median 147.1, drafts accepted 89.9%, ready in 0.34 [0.32-0.40] s
  openset       24 prompts, decode 53.6 [34.7-57.3] tokens/s, prompt reading median 134.1, drafts accepted 80.2%
  rattle as % of openset: decode 158.8 [145.7-179.9], ahead on 24 of 24; reading 12 prompts over 1000 tokens 106.3 [103.1-114.0]; identical replies 19 of 24

ternary/results/zen4/27b_8_threads.csv: 27b, 8 threads
  rattle        24 prompts, decode 26.3 [18.9-30.8] tokens/s, prompt reading median 41.4, drafts accepted 82.3%, ready in 3.57 [3.17-4.99] s
  openset       24 prompts, decode 21.1 [13.2-25.1] tokens/s, prompt reading median 40.0, drafts accepted 75.4%
  rattle_plain  24 prompts, decode 13.5 [12.5-14.7] tokens/s, prompt reading median 42.6, ready in 0.98 [0.91-1.22] s
  rattle as % of openset: decode 126.0 [99.4-148.9], ahead on 23 of 24; reading 12 prompts over 1000 tokens 101.8 [97.4-105.6]; identical replies 15 of 24
  rattle as % of rattle_plain: decode 191.7 [128.3-241.8], ahead on 24 of 24; identical replies 24 of 24
```

The Ice Lake machine was noisy: the same work took up to 1.6 times as long from one run to the next. The highest ratios there come from openset-llm's slow moments, and the lowest from rattle-serve's or real losses, which one timing per prompt can't tell apart. No prompt was left out.

### Identity of replies

- **Whole replies.** The CSV files give the SHA-256 of each reply. Speculative and plain replies of rattle-serve are the same in every pair: 24 of 24 for both models on Ice Lake, for the 9B on Sapphire Rapids and for the 27B on Zen 4. openset-llm's are the same for 19 of 24 (9B, Sapphire Rapids) and 7 of 10 (27B, Ice Lake). `reproduce.sh equal 9b` on Zen 4 also compared all logits of 4 prompts: 0 bits differ. A run of the same check over 24 prompts was cut off by its time limit and gave no result.
- **Batches, prompt batches and undone tokens against one token at a time.** `verify` compares all logits and the whole state. On Sapphire Rapids (9B, 6 prompts) and Zen 4 (27B, 2 prompts) nothing differed, and 4 and 8 threads gave the same digests.
- **Between processors.** All 24 speculative replies of rattle-serve are the same on Ice Lake and on each other processor that ran the model. openset-llm's are the same on Sapphire Rapids (9B, 24 of 24), and differ on Zen 4 for 4 of 24 (9B) and 7 of 24 (27B).

### Kernel choice by processor

All kernels give the same bits, by proof, so this is only about speed. The engine doesn't tune itself. It has a fixed table that was set on Ice Lake. To see whether that table suits other processors, an earlier proved program with a tuner timed every schedule on each of them, for the 9B's 12288x4096 matrix. It isn't part of this release.

| Inputs at once | The engine's table | Best on Ice Lake | On Sapphire Rapids | On Zen 4 |
|---|---|---|---|---|
| 1 | `c1_s2_f1920` | `c1_s2_f960` | `c1_s2_f960` or `c1_s2_f1920` | `c1_s1_f7680` |
| 4 | `c4_s1_m_f1920` | `c4_s1_m_f1920` | `c4_s1_f1920` | `c4_s1_f1920` |
| 8 | `c8_s1_m_f1920` | `c4_s1_m_f1920` | `c8_s1_m_f1920` | `c4_s1_f960` |
| 24 | `c8_s1_m_f1920` or `c6_s1_m_f1920`, in the prompt loop | `c6_s1_m_f3840` | `c8_s1_m_f1920` or `c8_s1_m_f960` | `c4_s1_f1920` |

`c` is the number of inputs that one kernel call takes, `s` the sets of rows it does at once, `m` a variant that keeps its sums in memory instead of registers, and `f` how far ahead it prefetches, in bytes. The best choice does change with the processor, so a tuner in the engine might gain some speed. How much was not measured.

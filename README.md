# rattle-serve

LLM inference on CPUs, written in [Rattle](https://github.com/anthropics/rattle), with matrix kernels that are proved down to their x86-64 machine code.

**v0.9 serves ternary models over HTTP, with an OpenAI-compatible API.** It runs PrismML's Ternary-Bonsai-2 9B and 27B with speculative decoding, 26% to 62% faster than openset-llm 0.3.8 with 8 threads (medians by model and processor). v0.9 adds the server to the engine of v0.8, whose kernels, proofs and replies are unchanged. The [v0.7 server](server/README.md) runs other models.

[Try it](#try-it) · [What is proved](#what-is-proved) · [Results](#results) · [Limits](#limits) · [Repository](#repository)

![Decoding speed of rattle-serve v0.8 and openset-llm 0.3.8 on three processors](assets/benchmarks.png)

## Try it

```sh
git clone https://github.com/exgota/rattle-serve && cd rattle-serve
./reproduce.sh              # any host, offline, a second: checksums, program = verdict, source scan
./reproduce.sh equal 9b     # Linux with AVX-512: gets the model, compares speculative and plain replies bit for bit
./reproduce.sh http 9b      # the HTTP server: same replies, broken requests, clients that leave
./reproduce.sh race 9b      # builds openset-llm 0.3.8 and races it, prompt by prompt
```

The program is one static file of 1.1 MB, [`bin/rattle-serve-ternary-linux-x86_64-v4`](bin). After `equal` or `http` has fetched the model, this serves it:

```sh
M=work/home/models
bin/rattle-serve-ternary-linux-x86_64-v4 $M/9b/model.gguf $M/9b.cache serve --port 8080
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}], "stream": true}'
```

[`ternary/README.md`](ternary/README.md) has the options, what a request may contain, prompts without a server, and how to rebuild the proof.

It needs Linux on x86-64 with AVX-512 VNNI, VBMI, VBMI2 and VPOPCNTDQ: Intel Ice Lake or later server chips, or AMD Zen 4 or later. Zen 3 and older don't have AVX-512.

## What is proved

The shipped program is byte-identical to the `.verdict` file that the proof checker emitted, with no axiom, no `unsafe` and no C code. What that covers differs by part:

| Part | Status | What that means |
|---|---|---|
| 18 AVX-512 kernels, their dispatch, and the loops over whole matrices ([`proved_ptq1`](ternary/source/proved_ptq1)) | **Proved, down to x86-64 bytes** | Every PTQ1_0 product is the one that the [contract](ternary/source/proved_ptq1/specs/Whole.antt) defines, bit for bit, provided the quantized input buffer carries the right block sums (`AreSums`). The engine disables that runtime check by default; pass `--check-sums` to enable the proved check |
| Batches against single tokens, in those products | **Proved** | A row's result doesn't depend on the batch it's computed in, or on whether the prompt or the decoding kernel ran |
| Packed weights | **Proved check** | A proved function compares them with the model file when the cache is made. Later starts check the GGUF header digest and cache content digests rather than re-hashing the original weights file (`reproduce.sh` verifies both `model.gguf` and the cache's recorded source hash) |
| What the server reads and writes: HTTP heads and chunks, JSON, chat templates, stop strings, answers ([`chat_protocol`](ternary/source/chat_protocol)) | **Proved never to panic**, whatever a client sends | No index out of bounds, no overflow, no failed `unwrap`. That it follows HTTP, OpenAI's format and the models' templates is tested, not proved |
| The server's sockets, threads, queue, time limits and cancelling ([`server.rs`](ternary/source/bonsai/src/server.rs)) | **Not proved correct.** Safe Rattle code | Tested with broken requests, lost clients and load. A panic here or in the engine would end the process |
| Everything else: quantizer, attention, norms, draft layer, speculative loop, threads, tokenizer, file reader ([`bonsai`](ternary/source/bonsai)) | **Not proved correct.** Safe Rattle code | The verdict rules out undefined behavior. Whether the numbers are right is tested. It may panic |
| Speculative reply = plain reply = reply over HTTP, whatever was asked before | **Tested, not proved** | Identical in every comparison below. The server also ends a reply at `<\|endoftext\|>`, where the command line only ends it at the model's own end token, so a reply with that token would differ |
| Rattle's checker, its compiler front end, its build and standard-library contracts, and its model of x86 and Linux 6.18 | **Trusted** | If one of these is wrong, a proof here can be too. See Rattle's [threat model](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md) |
| Speed, memory use, termination, side channels, quality of the replies | **Outside the proof** | |

Rattle's authors call it an unmaintained research preview that hasn't had a security audit. As a control, the checker was given [21 deliberately broken copies](ternary/evidence/mutations.csv) of the proved kernels and [9 changed copies of the protocol code](ternary/evidence/mutations_chat_protocol.csv). It refused all of them. Six of those 9 would let a request cause a panic. The other three (04, 08 and 09) wouldn't, because the code around the changed line rules it out. They only show that the automatic proof needs that line.

## Results

24 prompts, up to 256 greedy tokens each, thinking off. Each prompt ran on both engines one after the other, in rotating order (see [RESULTS.md](RESULTS.md) for the exact per-run order). Percentages are medians of the 24 paired ratios, with the range in brackets. 100% is a tie.

### Decoding, 8 threads

| Model | Processor | rattle-serve | openset-llm | Speed relative to openset-llm | Faster on |
|---|---|---:|---:|---:|---:|
| 9B | Intel Ice Lake | **46.9** tokens/s | 30.1 | **161.9%** [132.7–265.4], so +61.9% | 24 of 24 |
| 9B | Intel Sapphire Rapids | **71.0** | 45.5 | **154.7%** [106.4–183.4], so +54.7% | 24 of 24 |
| 9B | AMD EPYC Zen 4 | **82.9** | 53.6 | **158.8%** [145.7–179.9], so +58.8% | 24 of 24 |
| 27B | Intel Ice Lake | **15.5** | 11.6 | **131.0%** [89.2–269.5], so +31.0% | 22 of 24 |
| 27B | AMD EPYC Zen 4 | **26.3** | 21.1 | **126.0%** [99.4–148.9], so +26.0% | 23 of 24 |

### Decoding, 4 threads

| Model | Processor | rattle-serve | openset-llm | Speed relative to openset-llm | Faster on |
|---|---|---:|---:|---:|---:|
| 9B | Intel Ice Lake | **30.4** tokens/s | 22.7 | **137.7%** [99.6–181.2], so +37.7% | 23 of 24 |
| 9B | Intel Sapphire Rapids | **42.0** | 27.2 | **157.5%** [141.7–177.0], so +57.5% | 24 of 24 |
| 27B | Intel Ice Lake | **10.0** | 8.9 | **112.7%** [101.8–135.2], so +12.7% | 8 of 8 prompts run |

### Reading long prompts: a tie with 8 threads, slower with 4

Speed of reading a prompt relative to openset-llm, on the 12 prompts over 1,000 tokens:

| Model | Processor | 8 threads | 4 threads |
|---|---|---:|---:|
| 9B | Intel Ice Lake | 100.1% [83.5–114.8] | **94.8%** [86.8–101.7] |
| 9B | Intel Sapphire Rapids | 99.0% [93.9–106.2] | **93.8%** [91.8–97.6] |
| 9B | AMD EPYC Zen 4 | 106.3% [103.1–114.0] | not run |
| 27B | Intel Ice Lake | 97.8% [84.6–132.4] | **88.1%** [73.5–94.7], 4 prompts |
| 27B | AMD EPYC Zen 4 | 101.8% [97.4–105.6] | not run |

### Same replies

| Comparison of whole replies | 9B | 27B |
|---|---|---|
| rattle-serve, speculative = plain | 24 of 24 on Ice Lake, 24 of 24 on Sapphire Rapids, 4 of 4 on Zen 4 | 24 of 24 on Ice Lake, 24 of 24 on Zen 4 |
| rattle-serve, Ice Lake = the other processors | 24 of 24 on both | 24 of 24 on Zen 4 |
| openset-llm, speculative = plain | 19 of 24 on Sapphire Rapids | 7 of 10 on Ice Lake |
| openset-llm, Ice Lake = the other processors | 24 of 24 on Sapphire Rapids, 20 of 24 on Zen 4 | 17 of 24 on Zen 4 |
| rattle-serve = openset-llm, on one processor | 19 of 24 on each | 19 of 24 on Ice Lake, 15 of 24 on Zen 4 |

openset-llm was built with `-march=native`, as its installer does. A different reply isn't a worse one: the engines round differently, so near ties between two tokens can fall either way. No quality benchmark was run.

### Over HTTP

The server against openset-llm's own, one client, streamed replies, by the client's clock. Ice Lake, 8 threads, a subset of the prompts:

| Model | Decode, rattle-serve | openset-llm | Relative speed | Time to the first text | Time to the last text |
|---|---:|---:|---:|---:|---:|
| 9B, 8 prompts | **46.3** tokens/s | 29.3 | **164.7%** [126.3–187.3] | 74.9% [66.4–100.8] | 65.9% [54.2–92.9] |
| 27B, 6 prompts | **15.7** | 11.0 | **141.6%** [127.7–219.4] | 99.0% [43.5–109.1] | 75.7% [48.1–99.6] |

Times under 100% are shorter than openset-llm's. The time to the last text runs from the request to the last piece of text, without the closing events after it. All 14 replies are the ones of v0.8's command line, and HTTP adds no cost that these runs can show. Peak resident memory was approximately 2.32 GiB for the 9B and 6.63 GiB for the 27B, with prompts of up to 3,038 tokens. These runs used the build before two last fixes to the reading of request heads, which don't touch the engine. [RESULTS.md](RESULTS.md#v09-the-http-server) has the checks with broken requests and lost clients.

### Memory and startup

These are of v0.8's command line.

| | 9B | 27B |
|---|---:|---:|
| Highest resident memory, one prompt to 3,901 tokens of context, Ice Lake | not recorded | 6.75 GiB |
| Highest resident memory, 24 prompts, Sapphire Rapids (9B) and Zen 4 (27B) | 2.54 GiB | 7.17 GiB |
| openset-llm's server in the same runs | 3.22 GiB | 7.97 GiB |
| Start with a warm file cache, 8 threads, Ice Lake | 0.65 s [0.58–3.29] | 1.84 s [1.71–11.86] |
| Same, Sapphire Rapids (9B) and Zen 4 (27B) | 0.59 s [0.49–1.49] | 3.57 s [3.17–4.99] |

The first start packs the weights into a cache file, which took half a minute for the 9B on Zen 4.

All of these machines are virtual, and the last two processors were rented containers on shared hosts, so compare engines within a row and not processors with each other. [RESULTS.md](RESULTS.md) has the method and every table. The rows for each prompt are in [`ternary/results`](ternary/results).

## Limits

- **The server is for you or for a trusted network.** It has no TLS and no limit per client, and 48 connections that send nothing can hold up others for up to 10 seconds. Put a proxy in front of it otherwise.
- **No sampling, tools, JSON mode or thinking over HTTP.** Requests that ask for them get a 400, except that a missing `temperature` means 0.
- Two models only, Ternary-Bonsai-2 9B and 27B with their draft layers, in the exact files that `reproduce.sh` makes and checks.
- Greedy decoding only, one reply at a time. The server lets 15 requests wait.
- AVX-512 only. There is no AVX2 or ARM build of this engine.
- The choice of kernels is a fixed table set on Ice Lake. Other processors may have a faster one.
- The model weights are not in this repository. They are under Apache-2.0.

## Repository

| Path | |
|---|---|
| [`bin/`](bin) | v0.9: the ternary engine with its server, and the verdict |
| [`ternary/`](ternary) | v0.9: source, proofs, benchmark, results |
| [`reproduce.sh`](reproduce.sh), [`SHA256SUMS`](SHA256SUMS) | v0.9: checks and reruns |
| [`server/`](server) | v0.7: the HTTP server for Llama, Qwen2 and Qwen3 GGUF files, with its source, evidence and installer |
| [`RESULTS.md`](RESULTS.md), [`CHANGELOG.md`](CHANGELOG.md) | Measurements of v0.8 and v0.9, and what each version brought |
| [`assets/`](assets) | The chart and the script that draws it |

Apache-2.0, see [LICENSE](LICENSE). Third-party notices are in [NOTICE](NOTICE) and [NOTICE.rattle](NOTICE.rattle).

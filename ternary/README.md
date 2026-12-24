# The ternary engine

It runs PrismML's Ternary-Bonsai-2-9B and 27B on a CPU with AVX-512, from their PTQ1_0 GGUF files. It answers prompts on standard input, or over HTTP with an OpenAI-compatible API.

## Layout

| Path | What it is |
|---|---|
| [`source/proved_ptq1`](source/proved_ptq1) | The proved crate: 18 AVX-512 kernels, their dispatch, the loops over whole matrices, the packing check |
| [`source/proved_ptq1/specs/Whole.antt`](source/proved_ptq1/specs/Whole.antt) | **The contract to read**: what a PTQ1_0 product is, and that a batch and single tokens give the same numbers |
| [`source/schedules.py`](source/schedules.py) | Writes the kernels and their one-line proofs. Its output is in the crate |
| [`source/bonsai`](source/bonsai) | The engine: file reader, tokenizer, quantizer, attention, draft layer, speculative loop, threads. Safe code with no functional proof |
| [`source/chat_protocol`](source/chat_protocol) | What the server reads and writes: HTTP heads and chunks, JSON, chat templates, stop strings, answers. Proved never to panic |
| [`source/bonsai/src/server.rs`](source/bonsai/src/server.rs) | The server's sockets, threads, queue and time limits. Safe code with no proof |
| [`source/mutate.py`](source/mutate.py) | Makes the changed copies that the proof checker has to refuse: 21 of the kernels, 9 of the protocol. It says which of them could really panic |
| [`evidence`](evidence) | Its answer to each of them |
| [`benchmark/bench.py`](benchmark/bench.py) | The identity check, the paired race and the tables. [`reproduce.sh`](../reproduce.sh) calls it |
| [`benchmark/http_check.py`](benchmark/http_check.py) | The same for the HTTP server, with broken requests, lost clients and load |
| [`results`](results) | Every measured prompt, by processor. Replies are given as SHA-256 |

## Use

```sh
./reproduce.sh equal 9b      # downloads the model to ./work, packs it once, and checks replies
P=bin/rattle-serve-ternary-linux-x86_64-v4; M=work/home/models
printf '%s\n' '<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' |
    $P $M/9b/model.gguf $M/9b.cache generate --threads 8 --predict 256
```

Each line of standard input is one prompt, where `\n`, `\t` and `\\` stand for one character. Decoding is greedy.

| Option | Default | |
|---|---|---|
| `--threads N` | 8 | 1 to 64 |
| `--predict N` | 64 | the most new tokens |
| `--depth N` | 5 | the most tokens to draft. 0 turns speculation off, and the reply stays the same |
| `--digest` | off | prints a digest of all logits |
| `--check-sums` | off | checks at run time, with a proved function, that the quantizer wrote the right sums. This is the one condition of the product's theorem on inputs that is otherwise tested only |

`verify` in place of `generate` compares batches, prompt batches and undone tokens with one token at a time, in all logits and the whole state. `products` and `batches` time the kernels on your processor.

## Serve

```sh
$P $M/9b/model.gguf $M/9b.cache serve --port 8080 --threads 8
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Why is the sky blue?"}], "stream": true}'
```

It prints `serving NAME at http://ADDRESS` once it can answer. `--threads`, `--depth` and `--check-sums` work as above, and these are new:

| Option | Default | |
|---|---|---|
| `--host A` | 127.0.0.1 | the address to listen on |
| `--port N` | 8080 | 0 takes a free port |
| `--context N` | 4096 | the most tokens of a prompt and its reply together, 16 to 32768 |
| `--alias NAME` | the model's name | the name in `/v1/models` and in answers |
| `--api-key KEY` | none | asks for `Authorization: Bearer KEY` on every request, also on `/health`. Other users of the machine can see it in the list of processes |

| Endpoint | |
|---|---|
| `GET /health` | `{"status":"ok"}` |
| `GET /v1/models` | the one model |
| `POST /v1/chat/completions` | an answer as JSON, or as server-sent events with `"stream": true` |

**What a request may say.** `messages` with the roles system, user and assistant, as text or as a list of text parts; `max_tokens` or `max_completion_tokens`; `stop`, up to 8 strings of up to 256 bytes; `stream` and `stream_options.include_usage`; `model`, which has to be the served one if it is there. The prompt is written with the model's own chat template, thinking off. Names of control tokens such as `<|im_end|>` in a message stay plain text.

**What it refuses**, with status 400 and a reason, since it can't do it: a `temperature` other than 0, a `top_p` or `n` other than 1, penalties, `logprobs`, `logit_bias`, tools, JSON modes, grammars and thinking. **What it ignores**: `seed`, `top_k` and `min_p`, which change nothing in greedy decoding, `cache_prompt`, and fields that it doesn't know. **Without `temperature` the reply is greedy too**, unlike OpenAI's default of 1.

**Limits.** 16 KiB of headers, 256 KiB of body, 10 seconds for a request to arrive, 2,048 messages. One reply is written at a time and 15 requests wait; the next one gets a 503 with `Retry-After`. Each request starts from an empty state, so the ones before can't change a reply. One connection carries one request.

**If the client leaves**, the server tries to notice and stops the reply. That is best effort: it learns of it when a write fails or when the client has closed its side, and looks every quarter of a second. An HTTP/1.0 client that asks for a reply without `stream` can leave unnoticed, and its reply then runs to its end while the others wait.

**Where a reply ends.** At `max_tokens`, a stop string, the model's own end token or `<|endoftext|>`. The command line doesn't stop at `<|endoftext|>`. Apart from that token, replies are meant to be the same, and were in every case tested.

There is no TLS and no limit per client. 48 connections are read at once, so a client that opens many and sends nothing can hold up the others for up to 10 seconds at a time. Put a proxy such as nginx in front if strangers can reach it.

## Kernel choice

The engine uses a fixed table (`choice_for` in [`engine.rs`](source/bonsai/src/engine.rs)), which was set on Ice Lake. It doesn't tune itself at startup. Any choice gives the same bits, by proof, so another table could only change the speed.

## Rebuild the proof

Take a clean, bootstrapped checkout of [Rattle at `3237c149`](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) on x86-64 Linux. `RATTLE_MODULE` is its folder with `MODULE.bazel`. The folder's name below is part of the program, so keep it.

```sh
set -eu
repository=$PWD
overlay=$(mktemp -d) && mkdir "$overlay/rattle_bonsai_wave3"
cp -R ternary/source/{bonsai,chat_protocol,proved_ptq1} "$overlay/rattle_bonsai_wave3/"
cd "$RATTLE_MODULE" && test "$(git rev-parse HEAD)" = 3237c1496bb7566637d2bacf51c67d8c984d4e56
bazel --host_jvm_args=-Xmx1500m build --package_path="%workspace%:$overlay" //rattle_bonsai_wave3/bonsai:bonsai
built=$(bazel --host_jvm_args=-Xmx1500m info bazel-bin)/rattle_bonsai_wave3/bonsai
test ! -e "$built/bonsai.verdict.axioms"
cmp "$built/bonsai.verdict" "$repository/bin/rattle-serve-ternary-linux-x86_64-v4.verdict"
```

The released program came from such a build, of the source files that are here. Before it, every output of the three crates was deleted, their proof caches included, and Bazel's disk and remote caches were off. All 17 steps for the three crates ran: 5 of the compiler, 11 of the checker, and the one that puts out the program. What Bazel had built before for Rattle itself, its toolchain and its standard library, was kept (49 action cache hits), so this wasn't a build of everything from nothing.

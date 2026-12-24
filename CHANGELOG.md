# Changelog

## v0.9

- `serve`: an OpenAI-compatible HTTP server for the ternary engine, with streaming, stop strings, exact token counts, the models' own chat templates and an optional API key. In every case tested, replies were the same, bit for bit, as on the command line. The server also stops at `<|endoftext|>`, which the command line doesn't.
- The code that reads what clients send (HTTP, JSON, chat template) is a crate of its own, `chat_protocol`, proved never to panic. The sockets, the queue and the time limits aren't proved.
- `reproduce.sh http` checks the server on the real models: replies, limits, broken requests and clients that leave. Stopping the reply of a client that left is best effort.
- The tokenizer no longer takes quadratic time on very long words. The kernels and their proofs are those of v0.8.

## v0.8 (release candidate)

- New engine for PrismML's Ternary-Bonsai-2 9B and 27B (PTQ1_0), with speculative decoding from the models' draft layers. Command line only, AVX-512 only.
- 18 proved AVX-512 kernels for PTQ1_0 products. New theorems: batched and single-token products are equal, and so are prompt and decoding products.
- `reproduce.sh` checks the release offline, compares speculative and plain replies, and repeats the race against openset-llm.
- Measured on Intel Ice Lake, Intel Sapphire Rapids and AMD EPYC Zen 4.
- The v0.7 files moved to `server/`. Apart from a note at the top of its README and three links there, they are unchanged.

## v0.7

- HTTP server with proved repacked AVX-512 kernels, native proved AVX2 kernels, a binary16 KV cache and a hardened OpenAI-compatible API. See [`server/`](server/README.md).

## v0.5

- First release: a proved OpenAI-compatible CPU server for GGUF models. Its files are at the tag `v0.5`.

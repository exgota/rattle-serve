# Changelog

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

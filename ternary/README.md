# The ternary engine

It runs PrismML's Ternary-Bonsai-2-9B and 27B on a CPU with AVX-512, from their PTQ1_0 GGUF files. It is a command-line program and not yet a server.

## Layout

| Path | What it is |
|---|---|
| [`source/proved_ptq1`](source/proved_ptq1) | The proved crate: 18 AVX-512 kernels, their dispatch, the loops over whole matrices, the packing check |
| [`source/proved_ptq1/specs/Whole.antt`](source/proved_ptq1/specs/Whole.antt) | **The contract to read**: what a PTQ1_0 product is, and that a batch and single tokens give the same numbers |
| [`source/schedules.py`](source/schedules.py) | Writes the kernels and their one-line proofs. Its output is in the crate |
| [`source/bonsai`](source/bonsai) | The engine: file reader, tokenizer, quantizer, attention, draft layer, speculative loop, threads. Safe code with no functional proof |
| [`source/mutate.py`](source/mutate.py) | Makes the 21 broken copies that the proof checker has to refuse |
| [`evidence/mutations.csv`](evidence/mutations.csv) | Its answer to each of them |
| [`benchmark/bench.py`](benchmark/bench.py) | The identity check, the paired race and the tables. [`reproduce.sh`](../reproduce.sh) calls it |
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

**Kernel choice.** The engine uses a fixed table (`choice_for` in [`engine.rs`](source/bonsai/src/engine.rs)), which was set on Ice Lake. It doesn't tune itself at startup. Any choice gives the same bits, by proof, so another table could only change the speed.

## Rebuild the proof

Take a clean, bootstrapped checkout of [Rattle at `3237c149`](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) on x86-64 Linux. `RATTLE_MODULE` is its folder with `MODULE.bazel`. The folder's name below is part of the program, so keep it.

```sh
set -eu
repository=$PWD
overlay=$(mktemp -d) && mkdir "$overlay/rattle_bonsai_wave3"
cp -R ternary/source/bonsai ternary/source/proved_ptq1 "$overlay/rattle_bonsai_wave3/"
cd "$RATTLE_MODULE" && test "$(git rev-parse HEAD)" = 3237c1496bb7566637d2bacf51c67d8c984d4e56
bazel --host_jvm_args=-Xmx1500m build --package_path="%workspace%:$overlay" //rattle_bonsai_wave3/bonsai:bonsai
built=$(bazel --host_jvm_args=-Xmx1500m info bazel-bin)/rattle_bonsai_wave3/bonsai
test ! -e "$built/bonsai.verdict.axioms"
cmp "$built/bonsai.verdict" "$repository/bin/rattle-serve-ternary-linux-x86_64-v4.verdict"
```

On the build machine, deleting both crates' outputs and building again gave the same bytes, and the 30 source files here have the hashes of that build.

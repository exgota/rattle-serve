#!/usr/bin/env bash
# Checks the ternary engine of rattle-serve v0.9, and repeats its results.
#
#   ./reproduce.sh                 verify, any host, offline, about a second
#   ./reproduce.sh equal [9b|27b]  speculative replies against plain greedy ones, bit for bit
#   ./reproduce.sh http  [9b|27b]  the HTTP server: its replies against the command line's, broken requests, lost clients
#   ./reproduce.sh race  [9b|27b]  the paired race against openset-llm 0.3.8, which this builds from its source
#   ./reproduce.sh all   [9b|27b]  the four of them
#
# `equal`, `http` and `race` need Linux x86-64 with AVX-512 VNNI, VBMI, VBMI2 and VPOPCNTDQ, plus git, curl and python3 with numpy
# and pyyaml. They download weights from Hugging Face (9b: 4.7 GB, 27b: 7.3 GB) and keep everything in ./work.
# `race` also needs cmake and a C++ compiler. The 27b race needs 16 GB of memory.
#
#   THREADS=8 PROMPTS=0:24 TOKENS=256 PLAIN=1 WORK=./work     PLAIN=1 also races both engines without speculation
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PROGRAM=bin/rattle-serve-ternary-linux-x86_64-v4
OPENSET=e817f14b0a6cf2f8678f19e978cc237fc1e25474        # openset-llm 0.3.8
FORK=e3de715222b2667c54a267441159a5729f11155e           # PrismML's llama.cpp, for its GGUF reader
FACE=https://huggingface.co
failed() { echo "FAIL  $*" >&2; exit 1; }
passed() { echo "ok    $*"; }
sums() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

verify() {
    local bad; bad=$(sums -c SHA256SUMS 2>&1 | grep -v ': OK$' || true)
    [ -z "$bad" ] || failed "SHA256SUMS: $bad"
    local unlisted; unlisted=$(comm -13 <(sed 's/^[0-9a-f]*  //' SHA256SUMS | LC_ALL=C sort) <(find bin ternary -type f ! -name .DS_Store ! -path '*/__pycache__/*' | LC_ALL=C sort))
    [ -z "$unlisted" ] || failed "not listed in SHA256SUMS: $unlisted"
    passed "SHA256SUMS: all $(wc -l < SHA256SUMS | tr -d ' ') files of bin/ and ternary/ match"
    cmp -s $PROGRAM $PROGRAM.verdict || failed "the program differs from its verdict"
    passed "the program is byte-identical to its verdict: $(sums $PROGRAM.verdict | cut -d' ' -f1)"
    python3 - $PROGRAM <<'P' || failed "the program isn't a static x86-64 ELF"
import struct, sys
b = open(sys.argv[1], "rb").read()
at, size, count = struct.unpack_from("<Q", b, 32)[0], *struct.unpack_from("<HH", b, 54)
kinds = [struct.unpack_from("<I", b, at + i * size)[0] for i in range(count)]
if not (b[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<H", b, 18)[0] == 62 and 3 not in kinds):     # 3: PT_INTERP
    sys.exit(1)
P
    passed "it is a static x86-64 ELF: no interpreter, so no shared library"
    [ -z "$(find bin ternary -name '*.axioms')" ] || failed "a list of axioms is there"
    ! grep -rnwE 'axioms?|unproved|admit|sorry|postulate|trust|unsafe' ternary/source/{bonsai,chat_protocol,proved_ptq1} || failed "a forbidden word"
    ! grep -rnE 'proved *= *False|extern *"C"' ternary/source/{bonsai,chat_protocol,proved_ptq1} || failed "a disabled proof or a C binding"
    passed "source: no axiom, no unproved item, no unsafe, no C binding"
    grep -q '^#!\[never_panics\]' ternary/source/chat_protocol/src/lib.rt || failed "chat_protocol doesn't ask for the proof that it never panics"
    [ "$(grep -c ',refused,' ternary/evidence/mutations.csv)" = 21 ] && [ "$(grep -c ',accepted,' ternary/evidence/mutations.csv)" = 1 ] || failed "the record of negative controls"
    [ "$(grep -c ',refused,' ternary/evidence/mutations_chat_protocol.csv)" = 9 ] && [ "$(grep -c ',accepted,' ternary/evidence/mutations_chat_protocol.csv)" = 1 ] || failed "the record of the protocol's negative controls"
    passed "recorded negative controls: 21 broken copies of the kernels and 9 changed ones of the protocol refused, the unchanged ones accepted"
    echo "      This checks files. It doesn't run the proof checker again: see 'Rebuild the proof' in ternary/README.md."
}

prepare() {
    [ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || failed "this step needs Linux on x86-64"
    local flag flags; flags=" $(grep -m1 '^flags' /proc/cpuinfo | cut -d: -f2) "
    for flag in avx512f avx512bw avx512dq avx512vl avx512cd avx512vbmi avx512_vbmi2 avx512_vnni avx512_vpopcntdq; do
        case $flags in *" $flag "*) ;; *) failed "this processor has no $flag" ;; esac
    done
    mkdir -p "$WORK/home/models"
    if [ ! -d "$WORK/openset-llm" ]; then
        git clone -q https://github.com/opensetlabs/openset-llm "$WORK/openset-llm.part" && mv "$WORK/openset-llm.part" "$WORK/openset-llm"
    fi
    git -C "$WORK/openset-llm" checkout -q $OPENSET
    local folder base head sum
    if [ "$MODEL" = 9b ]; then
        folder=$WORK/home/models/9b; sum=aa237572d0384b84c3187a03f8141b685a71e858acf540648656a2f58b8d8d0c
        base=prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/82265ccc78ddaac4700286a35e9badcc32376dd9/Ternary-Bonsai-2-9B-PTQ1_0.gguf
        head=prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/82265ccc78ddaac4700286a35e9badcc32376dd9/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
    else
        folder=$WORK/home/models; sum=08e7d363c8cc0d56a8632d7f4dd1199f8bc68690fb50522093714cbf9b5235af
        base=prism-ml/Ternary-Bonsai-2-27B-gguf/resolve/main/Ternary-Bonsai-2-27B-PTQ1_0.gguf
        head=unsloth/Qwen3.8-27B-GGUF/resolve/main/MTP/mtp-Qwen3.8-27B-Q4_0.gguf
    fi
    if [ ! -f "$folder/model.gguf" ]; then
        python3 -c 'import numpy, yaml' 2> /dev/null || failed "python3 needs numpy and pyyaml, to join the draft layer to the model"
        mkdir -p "$folder"
        echo "      downloading $MODEL"
        curl -fsSL --retry 3 -C - -o "$folder/base.gguf" "$FACE/$base" & local first=$!
        curl -fsSL --retry 3 -C - -o "$folder/head.gguf" "$FACE/$head" & local second=$!
        wait $first && wait $second || failed "a download"
        if [ ! -d "$WORK/fork" ]; then
            git init -q "$WORK/fork" && git -C "$WORK/fork" fetch -q --depth 1 https://github.com/PrismML-Eng/llama.cpp $FORK && git -C "$WORK/fork" checkout -q FETCH_HEAD
        fi
        python3 "$WORK/openset-llm/scripts/graft_mtp.py" --gguf-py "$WORK/fork/gguf-py" "$folder/base.gguf" "$folder/head.gguf" "$folder/model.part"
        mv "$folder/model.part" "$folder/model.gguf"; rm "$folder/base.gguf" "$folder/head.gguf"
    fi
    [ "$(sums "$folder/model.gguf" | cut -d' ' -f1)" = "$sum" ] || failed "$folder/model.gguf doesn't match $sum"
    passed "$MODEL: model.gguf matches $sum"
    local cache=$WORK/home/models/$MODEL.cache
    if [ ! -f "$cache" ]; then
        echo "      packing $MODEL once, with each weight compared with the file's by the proved check"
        $PROGRAM "$folder/model.gguf" "$cache" pack --draft-tokens "$WORK/openset-llm/data/x1-draft-ids.txt" --threads "$THREADS"
    fi
    python3 - "$cache" "$sum" <<'P' || failed "$cache wasn't packed from $sum (remove $cache to repack)"
import struct, sys
with open(sys.argv[1], "rb") as f:
    head = f.read(64)
if len(head) != 64:
    sys.exit("the cache ends within its header")
source = "".join(f"{w:08x}" for w in struct.unpack_from("<8I", head, 32))
if source != sys.argv[2]:
    sys.exit(f"cache source {source} != {sys.argv[2]}")
P
    passed "$MODEL: $cache records source $sum (rattle-serve checks header and cache digests on load)"
}

equal() { prepare; python3 ternary/benchmark/bench.py equal "$WORK" "$MODEL" --threads "$THREADS" --prompts "${PROMPTS:-0,6,12,18}" --tokens "$TOKENS"; }

http() { prepare; python3 ternary/benchmark/http_check.py check "$WORK" "$MODEL" --threads "$THREADS" --prompts "${PROMPTS:-0,6}" --tokens "${TOKENS_HTTP:-48}"; }

race() {
    prepare
    OPENSET_LLM_HOME="$WORK/home" "$WORK/openset-llm/install.sh" --model "$MODEL"
    local plain=(); [ "${PLAIN:-0}" = 0 ] || plain=(--plain)
    python3 ternary/benchmark/bench.py race "$WORK" "$MODEL" --threads "$THREADS" --prompts "${PROMPTS:-0:24}" --tokens "$TOKENS" --out "$WORK/race_${MODEL}_$THREADS.csv" ${plain[@]+"${plain[@]}"}
}

STEP=${1:-verify} MODEL=${2:-9b} THREADS=${THREADS:-8} TOKENS=${TOKENS:-256} WORK=${WORK:-work}
case $WORK in /*) ;; *) WORK=$PWD/$WORK ;; esac
case $MODEL in 9b | 27b) ;; *) failed "the model is 9b or 27b" ;; esac
case $STEP in
    verify | equal | http | race) $STEP ;;
    all) verify; equal; http; race ;;
    *) sed -n '2,15s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac

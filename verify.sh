#!/bin/sh
# rattle-serve offline release verifier.
#
#   sh verify.sh              verify the release directory this script is in
#   sh verify.sh DIRECTORY    verify another extracted release directory
#
# Checks, with no network access and no Rattle toolchain:
#   1. every file matches SHA256SUMS, and no file is missing from it
#   2. each server binary is a static-PIE x86-64 ELF with no interpreter and
#      no shared-library dependency
#   3. each server binary is byte-identical to its AnTT verdict, and no
#      verdict carries an axioms file
#   4. the packaged source has no unproved declaration, no disabled proving,
#      no axiom and no C binding
#   5. the proof checker's rejection log is present for each deliberate mutation
#
# This does not rerun the compiler or AnTT. Rebuilding the binaries from the
# packaged source with the pinned Rattle toolchain does that. See README.md.
set -eu

TIERS='v4 v3'
MUTATIONS='v3_assembly_attn_zmm_rdi v3_assembly_attn_zmm_rdx v3_assembly_fused_q4_14_rdi v3_assembly_fused_q6_7_rdi v3_assembly_half_1 v3_definitions v3_index v3_instructions v3_response v3_softmax v3_vector v4_assembly_attn_zmm_rdi v4_assembly_attn_zmm_rdx v4_assembly_fused_q4_14_rdi v4_assembly_fused_q6_7_rdi v4_assembly_half_1 v4_definitions v4_index v4_instructions v4_response v4_softmax v4_vector'
ASSET_PREFIX=rattle-serve-linux-x86_64

directory=${1:-$(dirname -- "$0")}
cd -- "$directory"

failed() {
    printf 'FAIL  %s\n' "$*" >&2
    exit 1
}

passed() {
    printf 'ok    %s\n' "$*"
}

scratch=$(mktemp -d "${TMPDIR:-/tmp}/rattle-serve-verify.XXXXXXXX")
trap 'rm -rf "$scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# 1. Digests.
[ -s SHA256SUMS ] || failed 'SHA256SUMS is missing or empty'
if grep -Evq '^[0-9a-f]{64}  [^ ].*$' SHA256SUMS; then
    failed 'SHA256SUMS has a line that is not "<64 hex digits>  <path>"'
fi
if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS >"$scratch/digests" 2>&1 || {
        grep -v ': OK$' "$scratch/digests" >&2 || true
        failed 'a file does not match SHA256SUMS'
    }
elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 -c SHA256SUMS >"$scratch/digests" 2>&1 || {
        grep -v ': OK$' "$scratch/digests" >&2 || true
        failed 'a file does not match SHA256SUMS'
    }
else
    failed 'no SHA-256 tool found (need sha256sum or shasum)'
fi
sed 's/^[0-9a-f]*  //' SHA256SUMS | LC_ALL=C sort >"$scratch/listed"
find . -type f ! -path ./SHA256SUMS | sed 's|^\./||' | LC_ALL=C sort >"$scratch/present"
if ! cmp -s "$scratch/listed" "$scratch/present"; then
    LC_ALL=C comm -3 "$scratch/listed" "$scratch/present" >&2
    failed 'the files present differ from the files listed in SHA256SUMS'
fi
passed "SHA256SUMS: $(wc -l <SHA256SUMS | tr -d ' ') files match and none is unlisted"

# 2 and 3. Executables and verdicts.
check_elf() {
    checked=
    if command -v readelf >/dev/null 2>&1; then
        LC_ALL=C readelf -h "$1" >"$scratch/header"
        LC_ALL=C readelf -lW "$1" >"$scratch/segments"
        LC_ALL=C readelf -dW "$1" >"$scratch/dynamic"
        grep -Eq 'Class:[[:space:]]+ELF64' "$scratch/header" || failed "$1 is not a 64-bit ELF"
        grep -Eq 'Machine:.*X86-64' "$scratch/header" || failed "$1 is not x86-64"
        grep -Eq 'Type:[[:space:]]+DYN' "$scratch/header" || failed "$1 is not position independent"
        if grep -q 'INTERP' "$scratch/segments"; then failed "$1 requests a program interpreter"; fi
        if grep -q '(NEEDED)' "$scratch/dynamic"; then failed "$1 depends on a shared library"; fi
        grep -Eq 'FLAGS_1.*PIE' "$scratch/dynamic" || failed "$1 is not marked as a PIE"
        checked='readelf'
    fi
    if command -v file >/dev/null 2>&1; then
        description=$(file -b "$1")
        case "$description" in
            'ELF 64-bit LSB'*x86-64*) ;;
            *) failed "$1 is not a 64-bit x86-64 ELF: $description" ;;
        esac
        case "$description" in
            *'pie executable'* | *'shared object'*) ;;
            *) failed "$1 is not position independent: $description" ;;
        esac
        case "$description" in
            *interpreter*) failed "$1 requests a program interpreter: $description" ;;
        esac
        checked="$checked${checked:+ and }file"
    fi
    [ -n "$checked" ] || failed 'need readelf or file to inspect the ELF headers'
}

for tier in $TIERS; do
    binary=$ASSET_PREFIX-$tier
    [ -f "$binary" ] || failed "$binary is missing"
    [ -f "$binary.verdict" ] || failed "$binary.verdict is missing"
    check_elf "$binary"
    passed "$binary: static-PIE x86-64 ELF, no interpreter, no shared library ($checked)"
    cmp -s "$binary" "$binary.verdict" || failed "$binary differs from $binary.verdict"
    passed "$binary: byte-identical to its AnTT verdict"
done
if [ -n "$(find . -name '*.axioms' | sed -n 1p)" ]; then
    find . -name '*.axioms' >&2
    failed 'an axioms file is present'
fi
passed 'no verdict carries an axioms file'

# 4. Source scan. The patterns match the release gate (closure.py).
[ -d source ] || failed 'the source directory is missing'
find source -type f \( -name '*.rt' -o -name '*.antt' -o -name '*.bazel' -o -name '*.bzl' \) >"$scratch/sources"
programs=$(grep -c '\.rt$' "$scratch/sources" || true)
proofs=$(grep -c '\.antt$' "$scratch/sources" || true)
[ "$programs" -gt 0 ] || failed 'the source directory has no Rattle source files'
[ "$proofs" -gt 0 ] || failed 'the source directory has no AnTT proof files'
forbidden='(^|[^[:alnum:]_])unproved([^[:alnum:]_]|$)|proved[[:space:]]*=[[:space:]]*False|(^|[^[:alnum:]_])axioms?([^[:alnum:]_]|$)|extern[[:space:]]+"C"'
: >"$scratch/violations"
while IFS= read -r path; do
    grep -nE "$forbidden" "$path" /dev/null >>"$scratch/violations" || true
done <"$scratch/sources"
if [ -s "$scratch/violations" ]; then
    cut -c1-200 "$scratch/violations" >&2
    failed 'the packaged source contains an unproved declaration, disabled proving, an axiom or a C binding'
fi
passed "source: $programs Rattle files and $proofs AnTT files, no unproved, no proved = False, no axiom, no extern \"C\""

# 5. Mutation rejection logs.
for mutation in $MUTATIONS; do
    status=evidence/mutations/$mutation.exit
    log=evidence/mutations/$mutation.log
    [ -f "$status" ] || failed "$status is missing"
    [ -s "$log" ] || failed "the rejection log for the $mutation mutation is missing or empty"
    [ "$(tr -d '[:space:]' <"$status")" = 1 ] || failed "the $mutation mutation build did not exit with status 1"
    grep -Eq 'Rattle(Theorem|Typing)|Checking the (theorem|typing) of' "$log" ||
        failed "$log does not show the proof checker running"
    grep -Eq '^error:' "$log" || failed "$log does not show a proof error"
    grep -Fq "run29_v05/${mutation%%_*}/" "$log" || failed "$log has the wrong tier"
    case "$mutation" in
        *_assembly_*)
            package=${mutation#*_assembly_}
            package=${package%_rd[ix]}
            grep -Fq 'RattleTheorem' "$log" || failed "$log lacks a theorem failure"
            grep -Eq "/$package/proofs/[^:]+[.]antt:[0-9]+" "$log" || failed "$log lacks the expected proof location"
            case "$mutation" in
                *_half_1) grep -q '^error: expected type ' "$log" || failed "$log lacks the type error" ;;
                *) grep -Eq '^error: .omega.[:].*goal does not follow from what it read.*entry.general '"${mutation##*_}" "$log" ||
                    failed "$log lacks the register counterexample" ;;
            esac ;;
        *) grep -Eq '^error: .*has goals that its tactic doesn.t prove' "$log" || failed "$log lacks the tactic failure" ;;
    esac
    if grep -Eiq 'out of memory|killed process|segmentation fault|internal compiler error|no space left|timed out' "$log"; then
        failed "$log shows an infrastructure failure, not a proof rejection"
    fi
done
passed "mutations: the proof checker rejected each of: $MUTATIONS"

printf 'rattle-serve release verified offline. The proof itself was not rerun here.\n'

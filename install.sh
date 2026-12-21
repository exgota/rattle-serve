#!/bin/sh
# rattle-serve installer.
#
#   curl -fsSL https://github.com/exgota/rattle-serve/releases/download/v0.5/install.sh | sh
#
# Linux x86-64: installs the proved static-PIE server binary. The v4 build is
#   chosen when every CPU advertises all required AVX-512 flags, otherwise v3 on supported hosts.
# macOS and Linux on other processors: installs the v3 binary and a launcher
#   that runs it in a local Docker container (Docker Desktop, OrbStack, Colima).
#
# Before anything is installed, every downloaded file is checked against the
# release SHA256SUMS and the executable is compared byte for byte with its AnTT
# verdict. The agent skill is installed for Claude Code and Codex.
#
# Options (after "sh -s --" when piping):
#   --prefix DIRECTORY   install root (default $HOME/.local)
#   --tier v3|v4         skip processor detection
#   --no-skill           do not install the agent skill
#
# Environment:
#   RATTLE_SERVE_PREFIX            same as --prefix
#   RATTLE_SERVE_TIER              same as --tier
#   RATTLE_SERVE_RUNNER            native or docker, to override host detection
#   RATTLE_SERVE_SHA256SUMS_DIGEST expected SHA-256 of SHA256SUMS, when you have
#                                  it from a channel other than the release
#   RATTLE_SERVE_REPOSITORY, RATTLE_SERVE_RELEASE_TAG, RATTLE_SERVE_DOWNLOAD_URL
#                                  install another release or a local mirror
set -eu

REPOSITORY='exgota/rattle-serve'
RELEASE_TAG='v0.5'
ASSET_PREFIX=rattle-serve-linux-x86_64

fail() {
    printf 'install.sh: %s\n' "$*" >&2
    exit 1
}

note() {
    printf '%s\n' "$*"
}

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | awk '{print $1}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 -r "$1" | awk '{print $1}'
    else
        fail 'no SHA-256 tool found (need sha256sum, shasum or openssl)'
    fi
}

# fetch NAME: downloads one release asset into the staging directory.
fetch() {
    source_url=$download_url/$1
    case "$source_url" in
        file://*)
            cp "${source_url#file://}" "$staging/$1" ||
                fail "cannot copy $source_url"
            ;;
        https://*)
            if command -v curl >/dev/null 2>&1; then
                curl --fail --silent --show-error --location --proto '=https' \
                    --tlsv1.2 --retry 3 --output "$staging/$1" "$source_url" ||
                    fail "download failed: $source_url"
            elif command -v wget >/dev/null 2>&1; then
                wget --quiet --https-only --tries=3 \
                    --output-document="$staging/$1" "$source_url" ||
                    fail "download failed: $source_url"
            else
                fail 'need curl or wget to download the release'
            fi
            ;;
        *) fail "refusing to download over an insecure URL: $source_url" ;;
    esac
}

# verify_digest NAME: compares a staged file with its SHA256SUMS entry.
verify_digest() {
    expected=$(awk -v name="$1" '$2 == name || $2 == "*" name { print $1 }' "$staging/SHA256SUMS")
    [ -n "$expected" ] || fail "SHA256SUMS has no entry for $1"
    actual=$(sha256_of "$staging/$1")
    [ "$expected" = "$actual" ] ||
        fail "SHA-256 mismatch for $1: expected $expected, found $actual"
}

install_skill() {
    installed=
    for skills in "${CLAUDE_CONFIG_DIR:-$HOME/.claude}" "${CODEX_HOME:-$HOME/.codex}"; do
        if [ -d "$skills" ]; then
            mkdir -p "$skills/skills/rattle-serve"
            cp "$staging/SKILL.md" "$skills/skills/rattle-serve/SKILL.md"
            installed="$installed $skills/skills/rattle-serve/SKILL.md"
        fi
    done
    if [ -n "$installed" ]; then
        note "agent skill:$installed"
    else
        note "agent skill: no Claude Code or Codex directory found. A copy is at $share/SKILL.md"
    fi
}

main() {
    prefix=${RATTLE_SERVE_PREFIX:-$HOME/.local}
    tier=${RATTLE_SERVE_TIER:-}
    skill=yes
    while [ $# -gt 0 ]; do
        case "$1" in
            --prefix)
                [ $# -ge 2 ] || fail '--prefix needs a directory'
                prefix=$2
                shift
                ;;
            --tier)
                [ $# -ge 2 ] || fail '--tier needs v3 or v4'
                tier=$2
                shift
                ;;
            --no-skill) skill=no ;;
            --help | -h)
                sed -n '2,29s/^# \{0,1\}//p' "$0" 2>/dev/null ||
                    note 'See the comment at the top of install.sh.'
                exit 0
                ;;
            *) fail "unknown option $1" ;;
        esac
        shift
    done

    repository=${RATTLE_SERVE_REPOSITORY:-$REPOSITORY}
    release_tag=${RATTLE_SERVE_RELEASE_TAG:-$RELEASE_TAG}
    download_url=${RATTLE_SERVE_DOWNLOAD_URL:-https://github.com/$repository/releases/download/$release_tag}
    case "$download_url" in
        *'{{'*) fail 'this copy of install.sh was not rendered for a release. Use the install.sh attached to a GitHub release.' ;;
    esac
    [ -n "$prefix" ] || fail 'the install prefix is empty'
    case "$prefix" in
        /*) ;;
        *) fail "the install prefix must be an absolute path, not $prefix" ;;
    esac

    runner=${RATTLE_SERVE_RUNNER:-}
    if [ -z "$runner" ]; then
        case "$(uname -s)-$(uname -m)" in
            Linux-x86_64 | Linux-amd64) runner=native ;;
            *) runner=docker ;;
        esac
    fi
    case "$runner" in
        native | docker) ;;
        *) fail "RATTLE_SERVE_RUNNER must be native or docker, not $runner" ;;
    esac

    staging=$(mktemp -d "${TMPDIR:-/tmp}/rattle-serve-install.XXXXXXXX")
    trap 'rm -rf "$staging"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    note "rattle-serve $release_tag from $download_url"
    fetch SHA256SUMS
    if [ -n "${RATTLE_SERVE_SHA256SUMS_DIGEST:-}" ]; then
        actual=$(sha256_of "$staging/SHA256SUMS")
        [ "$actual" = "$RATTLE_SERVE_SHA256SUMS_DIGEST" ] ||
            fail "SHA256SUMS digest mismatch: expected $RATTLE_SERVE_SHA256SUMS_DIGEST, found $actual"
        note 'ok    SHA256SUMS matches the digest you supplied'
    fi
    fetch rattle-serve
    verify_digest rattle-serve

    if [ -z "$tier" ]; then
        if [ "$runner" = native ]; then
            tier=$(sh "$staging/rattle-serve" --detect-tier)
            [ "$tier" != unsupported ] ||
                fail 'this processor does not meet the x86-64-v3 baseline (AVX2, FMA, BMI2). rattle-serve cannot run on it.'
        else
            # Emulators provide AVX2 but not AVX-512.
            tier=v3
        fi
    fi
    case "$tier" in
        v3) note 'Selected v3, the unaccelerated portability build. It runs Rattle reference bodies instead of the 19 assembly kernels (one 283-token prompt took about 50x longer than on v4). Published throughput benchmarks apply only to native Linux v4 (AVX-512 VNNI).' ;;
        v4) ;;
        *) fail "the tier must be v3 or v4, not $tier" ;;
    esac
    asset=$ASSET_PREFIX-$tier

    for name in "$asset" "$asset.verdict" SKILL.md Dockerfile; do
        fetch "$name"
        verify_digest "$name"
    done
    note "ok    SHA-256 of $asset, its verdict, the launcher and the skill match SHA256SUMS"
    magic=$(od -An -tx1 -N4 "$staging/$asset" | tr -d ' \n')
    [ "$magic" = 7f454c46 ] || fail "$asset is not an ELF executable"
    cmp -s "$staging/$asset" "$staging/$asset.verdict" ||
        fail "$asset differs from its AnTT verdict. Nothing was installed."
    note "ok    $asset is byte-identical to $asset.verdict"

    share=$prefix/share/rattle-serve
    mkdir -p "$prefix/bin" "$prefix/share"
    rm -rf "$share.new"
    mkdir "$share.new"
    for name in "$asset" "$asset.verdict" SHA256SUMS SKILL.md Dockerfile; do
        cp "$staging/$name" "$share.new/$name"
    done
    chmod 0755 "$share.new/$asset"
    printf '%s\n' "$tier" >"$share.new/tier"
    printf '%s\n' "$release_tag" >"$share.new/release"
    rm -rf "$share"
    mv "$share.new" "$share"
    cp "$staging/rattle-serve" "$prefix/bin/rattle-serve.new"
    chmod 0755 "$prefix/bin/rattle-serve.new"
    mv -f "$prefix/bin/rattle-serve.new" "$prefix/bin/rattle-serve"

    if [ "$skill" = yes ]; then install_skill; fi

    RATTLE_SERVE_RUNNER=$runner "$prefix/bin/rattle-serve" --verify
    if [ "$runner" = docker ]; then
        if command -v docker >/dev/null 2>&1; then
            note 'runner: Docker. The image is built locally from the verified files on first start.'
        else
            note 'runner: Docker, which is not installed. Install Docker Desktop, OrbStack or Colima before starting the server.'
        fi
        case "$(uname -m)" in
            x86_64 | amd64) ;;
            *) note 'On this architecture the default Docker build uses alpine:3 and installs qemu-x86_64 from Alpine repositories. Emulation adds overhead and is far slower than native Linux v4.' ;;
        esac
    fi
    case ":$PATH:" in
        *":$prefix/bin:"*) ;;
        *) note "Add $prefix/bin to PATH: export PATH=\"$prefix/bin:\$PATH\"" ;;
    esac
    note "Next: rattle-serve --model /path/to/model.gguf   (OpenAI API at http://127.0.0.1:8080/v1)"
}

main "$@"

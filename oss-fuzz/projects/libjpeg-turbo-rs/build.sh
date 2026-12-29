#!/usr/bin/env bash
# OSS-Fuzz build script for libjpeg-turbo-rs.
#
# Invoked by OSS-Fuzz's base-builder-rust image with the standard env vars:
#   $SRC        — source root (populated by Dockerfile)
#   $OUT        — directory where compiled fuzzers must be placed
#   $SANITIZER  — address|coverage (project.yaml lists only address)
#
# cargo-fuzz emits one binary per target under fuzz/target/<triple>/release.
# We copy each binary (and its seed corpus) into $OUT with the canonical name
# expected by OSS-Fuzz (<target_name> and <target_name>_seed_corpus.zip).

set -euo pipefail

cd "${SRC}/libjpeg-turbo-rs"

# Regenerate the corpus so every fuzz target starts from meaningful seeds.
# `--locked`: build only what Cargo.lock pins (supply-chain policy).
cargo test --locked --test generate_fuzz_seeds

# cargo-fuzz is preinstalled in base-builder-rust and in PATH. This used to
# `cargo install` a pinned copy with `|| true`, which fetched a tool at build
# time and hid the failure when it did not work.

TARGETS=(
    fuzz_decompress
    fuzz_decompress_precision
    fuzz_decompress_lenient
    fuzz_roundtrip
    fuzz_read_coefficients
    fuzz_transform
    fuzz_transform_options
    fuzz_progressive_decoder
    fuzz_encode_roundtrip
    fuzz_api_sequence
    fuzz_entropy_runs_diff
)

# `-O` is cargo-fuzz's release build (the flag OSS-Fuzz's Rust guide uses);
# `--release` is the same option, and cargo-fuzz rejects it given twice
# ("the argument '--release' cannot be used multiple times").
FUZZ_FLAGS=(-O)

for target in "${TARGETS[@]}"; do
    echo "==> building ${target}"
    cargo fuzz build "${target}" "${FUZZ_FLAGS[@]}"

    bin_path="$(find fuzz/target -type f -name "${target}" -perm -u+x | head -n1)"
    if [[ -z "${bin_path}" ]]; then
        echo "error: could not locate built binary for ${target}" >&2
        exit 1
    fi
    cp "${bin_path}" "${OUT}/${target}"

    # Package the seed corpus into a zip for OSS-Fuzz's seed-corpus loader.
    corpus_dir="fuzz/corpus/${target}"
    if [[ -d "${corpus_dir}" ]]; then
        (cd "${corpus_dir}" && zip -qr "${OUT}/${target}_seed_corpus.zip" .)
    fi
done

echo "oss-fuzz build finished; emitted ${#TARGETS[@]} fuzzers to ${OUT}"

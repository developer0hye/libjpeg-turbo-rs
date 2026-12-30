# libjpeg-turbo-rs

[![crates.io](https://img.shields.io/crates/v/libjpeg-turbo-rs.svg)](https://crates.io/crates/libjpeg-turbo-rs)
[![docs.rs](https://img.shields.io/docsrs/libjpeg-turbo-rs)](https://docs.rs/libjpeg-turbo-rs)
[![CI](https://github.com/developer0hye/libjpeg-turbo-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/developer0hye/libjpeg-turbo-rs/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/MSRV-1.87-blue)
![license](https://img.shields.io/crates/l/libjpeg-turbo-rs)

Pure-Rust reimplementation of [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) with NEON/AVX2/SSE2/WASM-SIMD128 acceleration. No C dependencies, no FFI to a C codec, `no_std`-capable — and byte-for-byte cross-validated against C libjpeg-turbo in CI.

> **Safety status.** "No C dependencies" is not "no unsafe code" — the SIMD kernels are `unsafe`, and the boundary between them and the safe API has been audited (P4-135..P4-138 closed; P4-139 and the P4-141 verification program are still partial — see [`docs/LAST_MILE.md`](docs/LAST_MILE.md)). No *known* memory-safety defect in the safe API was open at the review of 2026-10-07, and `0.9.0` released the fixes it names ([`docs/security/AFFECTED_VERSIONS.md`](docs/security/AFFECTED_VERSIONS.md)). This project makes **no memory-safety guarantee** and no unqualified drop-in-replacement claim. Every `unsafe` under a workspace crate's `src/` is listed, with its invariant and test coverage, in [`docs/UNSAFE_INVENTORY.md`](docs/UNSAFE_INVENTORY.md) (root crate) and [`docs/UNSAFE_INVENTORY_CAPI.md`](docs/UNSAFE_INVENTORY_CAPI.md) (C ABI); CI fails when the code and those inventories disagree.
>
> **C compatibility tiers.** **TurboJPEG 3 is the primary target.** The classic libjpeg leg targets the **v8 identity only** (`libjpeg.so.8`) and is experimental; **v6b (`libjpeg.so.62`) and v7 are explicit non-goals** — their struct layouts differ, so substituting this library for them corrupts memory rather than merely failing.

```sh
cargo add libjpeg-turbo-rs
```

```rust
use libjpeg_turbo_rs::{compress, decompress_to, PixelFormat, Subsampling};

let image = decompress_to(&jpeg_bytes, PixelFormat::Rgb)?; // decode any JPEG to RGB
let jpeg = compress(&image.data, image.width, image.height,
                    image.pixel_format, 85, Subsampling::S420)?; // re-encode
```

The crate-level doctests mirror these snippets and are compile-checked
(`cargo test --doc`); the doctest decode calls `decompress`, the
format-defaulting sibling of `decompress_to`. Runnable examples live in
[`examples/`](examples/README.md).
Choosing an integration path and evaluating it on your own images:
[`docs/ADOPTION_GUIDE.md`](docs/ADOPTION_GUIDE.md); every other document:
[`docs/README.md`](docs/README.md).

## How it compares

Measured with the in-repo harnesses (methodology: [#361](https://github.com/developer0hye/libjpeg-turbo-rs/issues/361), [#392](https://github.com/developer0hye/libjpeg-turbo-rs/issues/392); `examples/bench_zune_matrix.rs`, `experiments/image_bridge.md`), except for the M2 encoding times, whose method is in [`docs/ENCODING_PERFORMANCE.md`](docs/ENCODING_PERFORMANCE.md):

| vs | Result (decode) |
| --- | --- |
| **zune-jpeg** (the `image` crate's default) | **31 wins / 3 losses** of 34 scored cases (±2% threshold) across subsampling × progressive × 16×16→8K, quiet aarch64, 2026-07-28; e.g. 4K progressive **0.65×**, 4K 4:2:0 **0.74×** of zune's time. Through the `image`-crate bridge: **1.31× faster** at 1080p. Two losses are 16×16 fixed-cost cases (1.20×, 1.08×); the third is a 64×64 non-interleaved 4:4:0 image (1.78×) on the multi-scan path. Full output: [`experiments/zune_matrix_aarch64_2026-07-28.md`](experiments/zune_matrix_aarch64_2026-07-28.md). |
| **C libjpeg-turbo** | **Decode** (stock `cargo build --release`): on x86_64/AVX2 (i5-10400, 2026-12-30) 17 baseline files take 0.34–0.55× the time of C 3.2.0, and 8 progressive ones 0.39–1.07×; the aarch64 table below is older than the current Huffman decoder. **Encode**: on aarch64/NEON (M2) photos take 0.61–0.66× the time of C 3.2.0; the x86_64 *portable* table below is a stock `cargo build --release` (1.05–1.10× C 3.2.0 at 1080p on Zen 3 and Zen 4 runners); the i5-10400 table is a `target-cpu=native` build and supplementary — see [Portable vs native builds](#portable-vs-native-builds) before quoting either. Dated per-platform tables below. |

## Performance

### x86_64 (AVX2)

#### Decoding

Intel Core i5-10400 (AVX2), one pinned thread, governor `powersave`, turbo on,
2026-12-30: this crate built with Rust 1.101.0 (stock `cargo build --release`)
against C libjpeg-turbo 3.2.0 (`tj3Decompress8`), from the bytes of a file to
RGB in a new buffer. The files are in `tests/fixtures`; they have quality 90, the
baseline 640x480 4:2:0 photo 75. Each time is the median over eight processes,
run by turns, of the best time in each. Both decoders gave the same pixels for
all 25 files.

| Image | Subsampling | Content | Rust (µs) | C (µs) | Ratio |
|-------|-------------|---------|-----------|--------|-------|
| 64x64 | 4:2:0 | photo, baseline | 15 | 31 | **0.47x** |
| 320x240 | 4:2:0 | photo, baseline | 222 | 504 | **0.44x** |
| 320x240 | 4:2:0 | photo, baseline, restart markers | 222 | 547 | **0.41x** |
| 320x240 | 4:2:2 | photo, baseline | 282 | 638 | **0.44x** |
| 320x240 | 4:4:4 | photo, baseline | 410 | 959 | **0.43x** |
| 640x480 | 4:2:0 | photo, baseline | 539 | 1,080 | **0.50x** |
| 640x480 | 4:2:2 | photo, baseline | 1,004 | 2,216 | **0.45x** |
| 640x480 | 4:4:4 | photo, baseline | 1,464 | 3,353 | **0.44x** |
| 1280x720 | 4:2:0 | photo, baseline | 2,549 | 5,945 | **0.43x** |
| 1920x1080 | 4:2:0 | photo, baseline | 5,730 | 13,397 | **0.43x** |
| 1920x1080 | 4:2:2 | photo, baseline | 7,320 | 16,992 | **0.43x** |
| 1920x1080 | 4:4:4 | photo, baseline | 10,819 | 25,694 | **0.42x** |
| 2560x1440 | 4:2:0 | photo, baseline | 10,261 | 23,845 | **0.43x** |
| 3840x2160 | 4:2:0 | photo, baseline | 23,460 | 53,865 | **0.44x** |
| 640x480 | 4:2:0 | graphic, baseline | 221 | 498 | **0.44x** |
| 1920x1080 | 4:2:0 | graphic, baseline | 883 | 2,590 | **0.34x** |
| 640x480 | 4:2:0 | checkerboard, baseline | 615 | 1,126 | **0.55x** |
| 64x64 | 4:2:0 | photo, progressive | 85 | 79 | 1.07x |
| 320x240 | 4:2:0 | photo, progressive | 1,375 | 1,404 | **0.98x** |
| 640x480 | 4:2:2 | photo, progressive | 6,140 | 6,125 | 1.00x |
| 1920x1080 | 4:2:0 | photo, progressive | 36,479 | 39,225 | **0.93x** |
| 1920x1080 | 4:4:4 | photo, progressive | 70,217 | 70,613 | **0.99x** |
| 3840x2160 | 4:2:0 | photo, progressive | 149,038 | 159,756 | **0.93x** |
| 640x480 | 4:2:0 | graphic, progressive | 590 | 1,504 | **0.39x** |
| 640x480 | 4:2:0 | checkerboard, progressive | 1,257 | 1,852 | **0.68x** |

The crate is faster in 23 of the 25 files. C is 7 % faster in the progressive
photo of 64x64, and the progressive one of 640x480 4:2:2 is level (0.2 %).
Built with Rust 1.98.0, C is 9 % and 1 % faster in these two, and 0.7 % in the
progressive photo of 1920x1080 4:4:4. A photo of 16x16 pixels takes 2.4 µs
against C's 5.2 with the standard Huffman tables, and 4.9 µs against 4.2 with
tables of its own.

#### Encoding — portable build (stock `cargo build --release`)

The number a packager should judge: no `RUSTFLAGS`, AVX2/SSE2 kernels, the
BMI1/LZCNT/BMI2 Huffman loop and the AVX2 and FMA kernels of the float FDCT all
reached by runtime detection. Measured 2026-09-08 by
[`perf-portable-vs-native.yml`](.github/workflows/perf-portable-vs-native.yml)
on a GitHub-hosted AMD EPYC 7763 (Zen 3) runner against upstream's official
libjpeg-turbo 3.2.0 package, quality 75, on the build as it stood before the
BMI2 tier, the FMA twin and the kernels for rows of blocks (2026-12-30) existed
([`docs/ENCODING_PERFORMANCE.md`](docs/ENCODING_PERFORMANCE.md) has later times);
shared runner, governor not
pinnable, run-to-run noise 0–2.5 % (full tables and the per-feature A/B in
[`experiments/portable_vs_native_x86_64_2026-09-08.md`](experiments/portable_vs_native_x86_64_2026-09-08.md)).

| Image | Subsampling | Rust (µs) | C (µs) | Ratio |
|-------|-------------|-----------|--------|-------|
| 320x240 | 4:2:0 | 303 | 287 | 1.05x |
| 320x240 | 4:2:2 | 382 | 361 | 1.06x |
| 320x240 | 4:4:4 | 566 | 566 | 1.00x |
| 640x480 | 4:2:0 | 1,065 | 1,037 | 1.03x |
| 640x480 | 4:2:2 | 1,343 | 1,275 | 1.05x |
| 640x480 | 4:4:4 | 1,920 | 1,890 | 1.02x |
| 1280x720 | 4:2:0 | 3,619 | 3,501 | 1.03x |
| 1920x1080 | 4:2:0 | 8,171 | 7,643 | 1.07x |
| 1920x1080 | 4:2:2 | 10,471 | 9,685 | 1.08x |
| 1920x1080 | 4:4:4 | 15,496 | 14,806 | 1.05x |

On the same runner `-C target-cpu=native` moved these by 0.7–2.0 % at 1080p
(1.03–1.07× C). A second sample on an AMD EPYC 9V74 (Zen 4) runner put the
portable build at 1.09–1.10× C at 1080p and native 2.2–3.5 % faster than
portable. That was the whole native-only gap for the default integer DCT —
most of it BMI2, which the portable build now reaches by detection.

#### Encoding — native build (`RUSTFLAGS="-C target-cpu=native"`, supplementary)

Intel Core i5-10400, C libjpeg-turbo 3.1.2, 2026-05; valid only for a binary
built on the machine it runs on.

| Image | Subsampling | Rust (µs) | C (µs) | Ratio |
|-------|-------------|-----------|--------|-------|
| 320x240 | 4:2:0 | 381 | 403 | **0.94x** |
| 320x240 | 4:2:2 | 474 | 508 | **0.93x** |
| 320x240 | 4:4:4 | 709 | 764 | **0.93x** |
| 640x480 | 4:2:2 | 1,653 | 1,731 | **0.96x** |
| 640x480 | 4:4:4 | 2,397 | 2,558 | **0.94x** |
| 1920x1080 | 4:2:0 | 10,273 | 10,474 | **0.98x** |
| 1920x1080 | 4:2:2 | 12,783 | 13,082 | **0.98x** |
| 1920x1080 | 4:4:4 | 19,057 | 19,873 | **0.96x** |

### aarch64 (NEON)

#### Decoding (1920x1080)

Apple M1 Pro, C libjpeg-turbo 3.1.0, quality 75. Measured before the Huffman
decoder of the x86_64 table above, which runs on aarch64 too:

| Subsampling | Rust (µs) | C (µs) | Ratio |
|-------------|-----------|--------|-------|
| 4:2:0 | 12,159 | 11,333 | 1.07x |
| 4:2:2 | 15,246 | 15,329 | **0.99x** |
| 4:4:4 | 22,972 | 23,130 | **0.99x** |

#### Encoding (1920x1080)

Apple M2, C libjpeg-turbo 3.2.0, quality 75, 2026-12-29:

| Subsampling | Rust (µs) | C (µs) | Ratio |
|-------------|-----------|--------|-------|
| 4:2:0 | 3,164 | 5,066 | **0.62x** |
| 4:2:2 | 3,789 | 6,248 | **0.61x** |
| 4:4:4 | 5,006 | 8,256 | **0.61x** |

**aarch64**: Decoding matched or beat C for 4:2:2 and 4:4:4 and had a 7% gap for 4:2:0 when the table was measured. Encoding RGB with one Huffman pass beats C in all 30 measured cases, by 34–39% for photos and 13–29% for graphics and a checkerboard, and RGBA, BGR and BGRA photos gain as much; [`docs/ENCODING_PERFORMANCE.md`](docs/ENCODING_PERFORMANCE.md) has the full table and says which settings still use the older block-by-block coder.

**x86_64**: Decoding a baseline file takes less than 0.56 times as long as with C 3.2.0 in the 2026-12-30 table. Progressive photos from 320x240 up take 0.93 to 1.00 times as long; C is ahead at 64x64. Before the kernels of 2026-12-30 the portable encoder was 0–14 % behind C 3.2.0 (5–10 % at 1080p) on Zen 3 and Zen 4 runners; [`docs/ENCODING_PERFORMANCE.md`](docs/ENCODING_PERFORMANCE.md) has the times since. The 2026-05 native i5-10400 build beat C 3.1.2 by 2–7 %. The encoder runs SSE2 Huffman + AVX2 FDCT/quantize/color/downsample, and the Huffman bitmap-iteration hot path dispatches at runtime on `bmi1 && lzcnt` (P4-8, `src/encode/huffman_encode.rs`), so a stock build already lights up TZCNT/BLSR/LZCNT. What `target-cpu=native` still adds was measured feature by feature in 2026-09 (P4-133 / [#464](https://github.com/developer0hye/libjpeg-turbo-rs/issues/464)): on the default integer DCT, BMI2 (`SHLX`-family shifts in the bit packer) is worth 1.3–2.9 % at 1080p and FMA is noise (≤ 1.7 %); on the non-default float DCT, FMA is worth 18–23 % because `f32::mul_add` is a libm call on a baseline build. Nothing in this port uses PEXT/PDEP. Both are now behind `cpu_has!` — a third BMI2 compilation of the Huffman AC loop, chosen once per encode on the operation's bit writer, and an FMA twin of the float FDCT installed once per encode in the kernel set — so a portable build reaches them. Measured on the branch (Zen 4 runner, C 3.2.0): the float-DCT portable build now sits at 1.39–1.41× C at 1080p where it was 1.72–1.94×, with compile-time `+fma` adding only 1–2 % more (before the AVX2 kernel of 2026-12-30, which CPUs with AVX2 and FMA use in place of the twin); on the integer DCT the remaining `+bmi2` margin over portable is 0.4–2.2 % against a 0.4–0.6 % noise bracket, which is inside cross-run variance; the same-run `main` column added to the A/B afterwards settled the float side (`main` 12–27 % slower than the branch on every case) and landed on a host too noisy to settle a 1–3 % BMI2 effect. A later run on a quiet Zen 3 host (2026-09-08, run 7 in the same file, after the tier moved onto the per-encode bit writer) put compile-time `+bmi2` over the dispatched portable build at 0.99–1.01 — noise — on the CPU model where it had been worth 1.3–2.9 % before the tier existed, and put the writer-carried tier 3–4 % ahead of the process-cached one on every 4:2:0 case.

## Quick Start

```toml
[dependencies]
libjpeg-turbo-rs = "0.10"

# Optional: enable PNG support for tj3LoadImage8 / tj3SaveImage8
# libjpeg-turbo-rs = { version = "0.10", features = ["png"] }
```

### Build flags


#### Portable vs native builds

Two numbers exist and they are not interchangeable (P4-133 / [#464](https://github.com/developer0hye/libjpeg-turbo-rs/issues/464)):

- **Portable** — plain `cargo build --release`. This is what a distribution ships and what a packager should judge the project on. AVX2/NEON/SSE2 kernels are still reached, by runtime detection.
- **Native** — `RUSTFLAGS="-C target-cpu=native"`. Faster, but the binary is only valid on CPUs matching the build host.

**Measured, not asserted (2026-09-08, Zen 3 and Zen 4 runners, C 3.2.0):** on the default integer DCT the native build is 0.7–3.5 % faster than portable at 1080p, most of it BMI2 in the Huffman bit packer (1.3–2.9 %); FMA changes nothing there. On the float DCT, FMA alone is worth 18–23 %. `-C target-feature=+bmi1,+lzcnt,+bmi2,+fma` is **not** a portable build — it faults on any CPU without BMI2/FMA — so it is an application-only choice, worth 0.8–4.3 % at 1080p *before* the BMI2 and FMA paths were dispatched at runtime; since 2026-09-08 the portable build reaches both by detection, so what compile-time flags still add is the per-block dispatch overhead and the BMI1/LZCNT compile-time margin P4-8 priced at ≤ 1.5 %. The per-feature tables are in [`experiments/portable_vs_native_x86_64_2026-09-08.md`](experiments/portable_vs_native_x86_64_2026-09-08.md).


#### x86_64

A package should ship the plain build; an application built for the machine
it runs on may add the flags:

```sh
cargo build --release                                  # portable: what a distribution ships
RUSTFLAGS="-C target-cpu=native" cargo build --release  # application only: +0.7–3.5 % at 1080p (integer DCT), measured before the BMI2/FMA dispatch
```

The portable build already reaches the AVX2/SSE2 kernels, the
BMI1/LZCNT/BMI2 Huffman loop and the AVX2 and FMA kernels of the float FDCT by
runtime detection (#464). `-C target-feature=+bmi1,+lzcnt,+bmi2,+fma` is not a portable
baseline — it faults on CPUs without BMI2/FMA — and what it still buys over
the dispatched portable build was 0.4–2.2 % at 1080p on the integer DCT and
1–2 % on the float DCT in the branch A/B (noise 0.4–0.6 %), and 0–1 % on
the integer DCT on a quiet Zen 3 host once the tier rode on the bit writer.
aarch64 / NEON builds are unaffected.

#### 32-bit ARM (`armv7`) — measure before you ship it

The `armv7-unknown-linux-gnueabihf` target carries `-neon` in its baseline,
so LLVM's auto-vectoriser never runs on our kernels there — on `x86_64`,
where SSE2 *is* baseline, the same code vectorises silently. Enabling the
feature turns it back on with no `unsafe` and no intrinsics:

```sh
RUSTFLAGS="-C target-feature=+neon -C target-cpu=cortex-a7" cargo build --release \
  --target armv7-unknown-linux-gnueabihf
```

Measured effect on the generated code (`experiments/armv7_autovec_2026-07-30.md`):
`idct_8x8` goes from 0 to 270 vector instructions, `ycbcr_to_rgb_row` 0 to
140, `fancy_h2v2_row` 0 to 232; 204/204 tests still pass under `qemu-arm`.

**This is not a recommended default, for two reasons.** `target-feature` is
compile-time, so a `+neon` binary **crashes with SIGILL on an ARMv7 core
that has no NEON** (C ships one binary for both by probing `/proc/cpuinfo`;
a compile-time flag cannot). And it is **unmeasured on hardware**: the only
A/B available was under emulation, which models no pipeline, cache, or
NEON↔ARM register transfer cost — the very things that make
auto-vectorised code regress on Cortex-A8 (transfer stalls) and A7/A9
(64-bit NEON datapath). Set `-C target-cpu=` to your actual core, A/B it
per kernel on the real device, and keep it off if you cannot.

## Feature flags, MSRV, platforms

**MSRV: 1.87** for the root and capi crates, CI-enforced (`cargo +1.87
check` job). The `image`-bridge crate is 1.88 (inherited from
`image@0.25`). MSRV bumps are considered minor, never patch, changes and
are called out in `CHANGELOG.md`. The full versioning, MSRV, feature,
deprecation, error and thread-safety policy — and which modules are public
API — is [`docs/STABILITY.md`](docs/STABILITY.md); to report a vulnerability,
see [`SECURITY.md`](SECURITY.md).

| Target | SIMD | Notes |
| --- | --- | --- |
| `aarch64` (Linux/macOS) | NEON | compile-time selection, CI-tested |
| `x86_64` (Linux/macOS/Windows) | AVX2/SSE2 | runtime CPUID dispatch (`std`), CI-tested incl. no-AVX2 emulation |
| `wasm32` (browser/WASI) | SIMD128 | compile-time `target_feature` — see the wasm crate README |
| RISC-V / POWER / s390x | scalar | works, unoptimized. The ~1.1–1.7× C advantage measured in [#359](https://github.com/developer0hye/libjpeg-turbo-rs/issues/359) was **scalar vs scalar**; libjpeg-turbo **3.2.0 added RISC-V Vector (RVV)**, so on RVV hardware the real gap is larger and **unmeasured on hardware** ([#465](https://github.com/developer0hye/libjpeg-turbo-rs/issues/465)): a 2026-09-08 `qemu-riscv64` run showed the emulator cannot stand in (RVV code runs 3–4× *slower* than scalar under TCG), so the gap stays **inferred at roughly 1.5–4× decode / 4–7× encode** — see [`experiments/riscv64_rvv_2026-09-08.md`](experiments/riscv64_rvv_2026-09-08.md). POWER/s390x remain scalar on both sides. |
| `armv7` / 32-bit ARM (Cortex-A) | scalar | CI-tested: 204 tests run under `qemu-arm`. Our widest gap by installed base (the riscv64 row's inferred *encode* gap is larger, and equally unmeasured): C *does* vectorize 32-bit ARM (AArch32 NEON), we do not — **estimated** 2–5× slower, not yet measured on hardware ([#424](https://github.com/developer0hye/libjpeg-turbo-rs/issues/424), [P4-78](docs/last_mile/phase4.md#p4-78-no-32-bit-arm-aarch32-neon-backend--armv7-is-our-widest-gap-vs-c--open)) |
| `thumbv7em` (bare metal) | scalar | `no_std + alloc`, CI-built; no NEON backend is registered for thumb targets |


| flag | default | effect |
|---|---|---|
| `std` | ✅ | `std::io` streaming API (`decompress_from_reader`, `compress_to_writer`, bounded compressed input for eligible JPEGs with `decompress_from_reader_incremental`), file-path helpers, PNG image I/O, runtime CPU-feature detection, and `std::io::Error` interop. |
| `simd` | ✅ | Architecture intrinsics: NEON (aarch64), SSE2/AVX2 (x86_64), SIMD128 (wasm32). |
| `png` | ❌ | PNG support for `tj3LoadImage8` / `tj3SaveImage8` (implies `std`). |

**`no_std` + `alloc`**: build with `--no-default-features` for the core
codec — headers, entropy decode, IDCT, upsample, colour convert, and
encode all work. `alloc` is required (the decoder allocates pixel and
coefficient buffers). Without `std` there is no CPUID probe, so SIMD
dispatches on compile-time `target_feature` only; pass `-C
target-feature=+neon` (or equivalent) to vectorise a bare-metal build.
CI builds the crate for `thumbv7em-none-eabihf` on every PR.

### Decompress

```rust
use libjpeg_turbo_rs::{decompress, decompress_to, PixelFormat};

// Decode to RGB
let img = decompress(&jpeg_bytes)?;
println!("{}x{}", img.width, img.height);

// Decode to specific format
let img = decompress_to(&jpeg_bytes, PixelFormat::Rgba)?;

// Decode into a caller-owned, reusable buffer (no per-frame output allocation)
use libjpeg_turbo_rs::{decompress_into, output_buffer_size};
let size = output_buffer_size(&jpeg_bytes, PixelFormat::Rgb)?;
let mut out = vec![0u8; size];
let info = decompress_into(&jpeg_bytes, PixelFormat::Rgb, &mut out)?;
println!("{}x{} ({} bytes)", info.width, info.height, info.bytes_written);
```

Marker recovery reports discarded bytes in `Image.warnings` (or `ImageInfo.warnings`).
Set `Decoder::set_stop_on_warning(true)` to reject these recoverable inputs.

### Raw YCbCr planes into your own buffers

`Decoder::into_raw_strips` hands out the component planes (no upsampling, no
color conversion) one iMCU row at a time, borrowed from the reader. Copy
the rows into any layout you own. For single-scan Huffman streams (baseline
or extended sequential) the decoder holds only one row of MCUs. Progressive,
arithmetic and multi-scan streams decode the whole frame on the first strip.

```rust
use libjpeg_turbo_rs::Decoder;

let mut reader = Decoder::new(&jpeg_bytes)?.into_raw_strips()?;
let geometry = reader.geometry().clone(); // per-component width, height, sampling
while let Some(strip) = reader.next_strip()? {
    for plane in strip.planes() {
        for (i, row) in plane.rows().enumerate() {
            let y = plane.first_row() + i; // row `y` of component `plane.component()`
            // copy `row` (geometry.components[c].width samples) wherever you like
        }
    }
}
let warnings = reader.finish()?;
```

`yuv::decompress_to_yuv_planes_into(&jpeg, &mut planes)` uses the reader to
fill caller planes (`yuv::YuvPlaneMut`, any stride) with the same samples
as `yuv::decompress_to_yuv_planes`. `Decoder::decode_yuv_planes_into` does
the same with a configured decoder (limits, leniency, and a resync strategy
where `decode_raw` consults it: sequential Huffman scans, not lenient
interleaved ones); `Decoder::decode_yuv_planes_into_with_warnings` also
returns the warnings a lenient decode recovered from.

For color conversion without JPEG compression, `yuv::encode_yuv` and
`yuv::decode_yuv` use a packed buffer. Their `_planes` variants work with
separate planes. The Y stride is `yuv_plane_width(0, width, subsampling)`.
Short planes return `JpegError::BufferTooSmall`. RGB565 output stores the low
byte first on every host, including for a single grayscale plane. CMYK output is
unsupported.

### Compress

```rust
use libjpeg_turbo_rs::{compress, PixelFormat, Subsampling};

let jpeg = compress(&rgb_pixels, width, height, PixelFormat::Rgb, 85, Subsampling::S420)?;
```

### Builder API

```rust
use libjpeg_turbo_rs::Encoder;

let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
    .quality(85)
    .subsampling(Subsampling::S420)
    .progressive(true)
    .optimize_huffman(true)
    .icc_profile(&icc_data)
    .xmp_data(&xmp_packet)   // APP1 XMP
    .iptc_data(&iptc_iim)    // APP13 Photoshop IRB
    .encode()?;
```

Every builder option composes with every other, on every colorspace and in
every mode — including CMYK, and `colorspace(Rgb)` with `progressive`,
`arithmetic` or `lossless`
([#313](https://github.com/developer0hye/libjpeg-turbo-rs/issues/313),
[#322](https://github.com/developer0hye/libjpeg-turbo-rs/issues/322),
[#343](https://github.com/developer0hye/libjpeg-turbo-rs/issues/343),
[#345](https://github.com/developer0hye/libjpeg-turbo-rs/issues/345)).

### Composing baseline options

`Encoder` covers the common cases; `CompressParams` is the baseline core
underneath it, and takes every option at once — on every pixel format, CMYK
included.

```rust
use libjpeg_turbo_rs::{compress_with_params, CompressParams};

let jpeg = compress_with_params(
    &CompressParams::new(&rgb_pixels, width, height, PixelFormat::Rgb, 85, Subsampling::S420)
        .dct_method(DctMethod::IsFast)
        .restart_interval(8)
        .custom_quant(&quant_tables)
        .custom_huffman(&dc_tables, &ac_tables),
)?;
```

### Lossless Transform

```rust
use libjpeg_turbo_rs::{transform, TransformOp};

let rotated = transform(&jpeg_bytes, TransformOp::Rot90)?;
```

`transform` preserves metadata (EXIF/ICC/COM markers) by default, matching
C TurboJPEG's `tjTransform`; use `transform_jpeg_with_options` with
`MarkerCopyMode::None` to strip markers.

Lossless transforms are coefficient-domain: they entropy-decode to DCT
coefficients, permute blocks, and entropy-encode — no pixels are ever
produced, so the pixel-path SIMD (IDCT / color convert / upsample) is not
involved and transform throughput rides on scalar codegen. Build with the
default release profile (`opt-level = 3`); a size-optimized profile
(`opt-level = "z"`) roughly halves transform throughput. `-C
target-cpu=native` buys only a further ~3% (measured on a 24 MP rot90,
Zen 4; issue #308 has the full numbers).

### EXIF Orientation (load a phone photo the right way up)

Nearly every camera JPEG carries an EXIF orientation tag. Read it from
the header alone — no pixel decode — and apply it in whichever domain
fits (issue #391):

```rust
use libjpeg_turbo_rs::{decompress, Decoder, TransformOp};

// Probe without decoding pixels (None when the JPEG carries no EXIF):
let orientation: Option<u8> = Decoder::new(&jpeg_bytes)?.exif_orientation();

// Pixel domain — decode, then reorient in one call:
let upright = decompress(&jpeg_bytes)?.apply_orientation();

// DCT domain — rewrite the JPEG losslessly instead (skip the no-op
// re-encode for upright/untagged images). Strip the markers: transforms
// copy them by default, and a stale orientation tag on already-rotated
// pixels would make EXIF-aware viewers rotate twice. Note lossless
// transforms cannot fully reorient partial edge blocks when dimensions
// are not iMCU-aligned (see TransformOp::from_exif_orientation docs) —
// the pixel-domain path above is exact at any size.
use libjpeg_turbo_rs::{MarkerCopyMode, TransformOptions};
if let Some(op) = orientation.and_then(TransformOp::from_exif_orientation) {
    if op != TransformOp::None {
        let upright_jpeg = libjpeg_turbo_rs::transform_jpeg_with_options(
            &jpeg_bytes,
            &TransformOptions { op, copy_markers: MarkerCopyMode::None, ..Default::default() },
        )?;
    }
}
```

### Scanline-Level I/O

`ScanlineDecoder` returns one decoded row at a time, but its first read
decodes and keeps the full pixel buffer. `decompress_from_reader_incremental`
limits compressed input buffering for eligible interleaved baseline JPEGs,
not the size of the decoded image. For native component samples (not packed RGB) on 8-bit DCT frames at 1/1 scale
without cropping, `Decoder::into_raw_strips` decodes single-scan Huffman JPEGs
one iMCU row at a time; progressive, arithmetic, and multi-scan 8-bit DCT
inputs use full component planes.

For packed RGB without a full decoded buffer, use `for_each_rgb_row` (or
`for_each_rgb_row_with_limits`) with 8-bit single-scan Huffman YCbCr 4:2:0 or
4:4:4. The callback borrows each row until it returns. A late error can follow
earlier rows, so only commit the result after the function succeeds. Other
formats are refused rather than silently falling back to a full-frame
allocation.

```rust
use libjpeg_turbo_rs::ScanlineDecoder;

let mut decoder = ScanlineDecoder::new(&jpeg_bytes)?;
let height = decoder.header().height as usize;
let width = decoder.header().width as usize;
let mut buf = vec![0u8; width * 3]; // RGB row buffer
while decoder.output_scanline() < height {
    decoder.read_scanline(&mut buf)?;
    // process buf...
}
let img = decoder.finish()?;
```

### Resource limits

Decode untrusted input under an explicit budget: `Decoder::new_with_limits`
(or `set_max_pixels`, `set_max_memory`, `set_scan_limit`) for the 8-bit
pipeline, `precision::decompress_12bit_with_limits` /
`decompress_16bit_with_limits` for 12- and 16-bit frames, and
`TJPARAM_MAXPIXELS` / `TJPARAM_MAXMEMORY` / `TJPARAM_SCANLIMIT` on a
`TjHandle`. What each limit bounds, and exactly which allocations the memory
budget counts, is in
[`docs/STABILITY.md`](docs/STABILITY.md#what-the-memory-budget-covers).

The 12-bit DCT decoder accepts single-scan sequential Huffman images.
It converts one row at a time, including when writing 8-bit pixels to
`Decoder::decode_image_into`. `precision::read_scanlines_12` stores only
the requested rows and checks the rest of the scan for errors.
Progressive, multi-scan and arithmetic 12-bit DCT images return
`JpegError::Unsupported`.

### Truncated input

When a stream's entropy-coded data ends before its last MCU, strict decoding
returns `JpegError::UnexpectedEof`, for sequential and progressive Huffman
scans alike. Lenient decoding (`Decoder::set_lenient`,
`precision::decompress_12bit_lenient`,
`raw_data_12::decompress_raw_12_lenient`,
`precision::decompress_lossless_arbitrary_lenient`) returns what djpeg
returns, with a `DecodeWarning::TruncatedData` warning: the rest of a
sequential segment mid-grey, or, in a progressive scan, the rest of the
segment as the earlier scans left it (byte-identical to djpeg with
`Decoder::set_block_smoothing(true)`, libjpeg's default). `read_coefficients`,
`ProgressiveDecoder`, `TjHandle` and the classic C ABI have no lenient form
yet and refuse such a stream, where libjpeg-turbo decodes it with a warning
(P4-258).

## Features

### Codec Support

| Feature | Encode | Decode |
|---------|--------|--------|
| Baseline DCT (Huffman) | yes | yes |
| Progressive DCT | yes | yes |
| Arithmetic coding | yes | yes |
| Lossless JPEG | yes | yes |
| 8/12/16-bit precision | yes | yes |
| Optimized Huffman tables | yes | - |

### Pixel Formats

Grayscale, RGB, BGR, RGBA, BGRA, ARGB, ABGR, RGBX, BGRX, XRGB, XBGR, CMYK, RGB565

### Chroma Subsampling

4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1, 4:4:1, 4:1:0, 2:4

### SIMD

| Platform | Backend | Decode | Encode |
|----------|---------|--------|--------|
| aarch64 | NEON | IDCT, color convert, upsample, dequantize | FDCT (accurate and fast), color convert, quantize+zigzag, downsample, Huffman |
| x86_64 | SSE2 | IDCT, color convert, upsample | Huffman bitmap+sign-correction |
| x86_64 | AVX2 | IDCT, color convert, upsample, fused and merged upsample+color, gray expansion | FDCT (accurate, fast, and with FMA float), color convert, quantize+zigzag, downsample (fused H2V1/H2V2) |

aarch64 has comprehensive SIMD across the full pipeline. x86_64 decode and encode are both fully accelerated; encode pairs SSE2 Huffman bitmap construction with AVX2 fused FDCT/quantize/color/downsample.

All SIMD routines have scalar fallbacks. SIMD is enabled by default via the `simd` feature flag.

### Additional Features

- Scaled IDCT (all 16 libjpeg factors: 2/1, 15/8, 7/4, ..., 1/2, 1/4, 1/8)
- Lossless spatial transforms (rotate, flip, transpose)
- DCT coefficient access (`read_coefficients` / `write_coefficients`)
- Metadata: JFIF, EXIF, ICC profile, XMP (read incl. Extended XMP reassembly; write is single-segment), IPTC (APP13 Photoshop IRB), Adobe APP14, comments
- YUV plane encode/decode (raw component data)
- Scanline-level streaming API
- Crop decoding (MCU-aligned)
- Color quantization with dithering
- Error recovery mode
- Explicit per-component sampling (`Encoder::sampling_factors`), including custom progressive scans, RGB/CMYK, grayscale conversion and C-compatible smoothing
- Custom Huffman/quantization tables
- Restart markers (DRI)
- Progress callbacks

## C ABI replacement tiers

Beyond the Rust crate, the workspace ships C ABI shims: a TurboJPEG 3
cdylib (`libturbojpeg.so.0`, ready for TJ3 consumers) and a classic
libjpeg v8 cdylib (`libjpeg.so.8`, experimental/partial). A pinned OpenCV 4.6
workload and stock-tool gates prove important default paths, but open classic
ABI ownership, lifecycle, option, error, and test-integrity gaps mean it is not
yet a general system-library replacement; GNU ELF symbol versions are also
tracked as P4-81. The
legacy-alias matrix, SONAME opt-ins, threading contract, and the v6b/v7
drop-in non-goal live in
[`docs/ABI_COMPATIBILITY.md`](docs/ABI_COMPATIBILITY.md); the T1–T4
replacement-tier framing and its readiness status live in
[`docs/LAST_MILE.md`](docs/LAST_MILE.md).

Tagged releases attach prebuilt bundles of those shims — libraries, headers,
`.pc` files and CMake config for x86_64/aarch64 Linux and macOS and for
x86_64 Windows (MSVC: `jpeg8.dll` + `jpeg.lib`), with a `SHA256SUMS`
manifest, and each bundle carries Sigstore build provenance and a CycloneDX
SBOM that `gh attestation verify` checks.
[`docs/RELEASE_ARTIFACTS.md`](docs/RELEASE_ARTIFACTS.md) covers what ships,
how to verify and install it, and what is still missing. Downloading a bundle
does not change the tiers above.

## Contributing

Development workflow, the pre-commit gate, and the local sanitizer
recipes live in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

## Acknowledgments

This software is based in part on the work of the Independent JPEG Group.
`libjpeg-turbo-rs` is an independent project; it is not affiliated with or
endorsed by the libjpeg-turbo project or the IJG.

Algorithms and implementation techniques referenced from [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) (IJG License / Modified BSD License) and [zune-jpeg](https://github.com/etemesi254/zune-image).
[`docs/PROVENANCE.md`](docs/PROVENANCE.md) names the source of each newer technique, among them
[lamelle-jpeg](https://github.com/AzAvalon/lamelle-jpeg) and [Bun](https://github.com/oven-sh/bun/pull/49024).

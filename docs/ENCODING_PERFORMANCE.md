# Encoding Performance Report

Rust libjpeg-turbo-rs vs C libjpeg-turbo encoding performance on x86-64 and aarch64.

## 2026-12-30: progressive scans from a list of codes

An AC scan of a progressive file needs a Huffman table made for it, so the
encoder has to know its codes before it can write one. Until now it walked over
the coefficients twice, once to count and once to write. `src/encode/ac_scan.rs`
walks once: it finds the codes with the help of bit masks (which coefficients
are not zero, are one, or are negative), counts them and notes them in a list,
and the scan is written from the list. On x86-64 with BMI2 and POPCNT the loops
are compiled a second time for those instructions.

The list has room for 32 codes a block. The longest scan of the 24 Kodak photos
at 4:2:0 has 29 at most at quality 98. A scan with more codes, or one for whose
list there is no memory, is read twice as before. That takes 14 to 22% more time
than a longer list would for two photos of 1920x1080 at quality 98 and 100, and
still 59 to 66% less than 0.10.2.

These are the times with the memory allocator as it comes, where the many pages
that the old encoder took and gave back count too. Platform and method are those
of the next section.

| Setting | 0.10.2 (µs) | Now (µs) | C (µs) | Change | Change, all six pictures | Now / C |
|---|---|---|---|---|---|---|
| 4:2:0, quality 75, progressive | 52,462 | 11,808 | 44,208 | −77% | −81% to −71% | 0.27× |
| 4:4:4, quality 90, progressive | 92,324 | 26,275 | 93,311 | −72% | −76% to −72% | 0.28× |
| 4:2:2, quality 90, progressive | 77,586 | 19,090 | 77,207 | −75% | −79% to −73% | 0.25× |
| 4:4:0, quality 75, progressive | 65,990 | 15,163 | 68,007 | −77% | −80% to −75% | 0.22× |
| gray, quality 75, progressive | 38,576 | 9,430 | 37,979 | −76% | −79% to −72% | 0.25× |
| 4:2:0, quality 95, progressive | 64,332 | 17,764 | 72,424 | −72% | −78% to −72% | 0.25× |

All 60 cases, ten settings of six pictures, take 68.0 to 82.7% less time than
with 0.10.2 and 64.8 to 80.4% less than with C. With an allocator that keeps its
memory, as in the next section, the progressive encodes take 63 to 80% less than
with 0.10.2 (60 to 78% with rustc 1.98.0). In a process that makes sequential
files in between, the photo takes 14.4 ms at 4:2:0, 0.10.2 52.6 and C 44.0 ms.

The highest heap use of an encode of the photo, without its pixels and on an
Apple M2, fell from 34.9 to 20.8 MB at 4:2:0 and quality 75, and from 41.0 to
30.1 MB at 4:4:4 and quality 90.

## 2026-12-30: kernels for rows of blocks on x86-64, one loop for the sequential modes

Every coding mode of 8-bit samples now takes its transform from one place,
`src/encode/pipeline_impl/block_dct.rs`, and all but the progressive ones walk
the MCUs with one loop, in `mcu.rs`. On 64-bit Arm the batched coder has a
kernel of its own for the accurate transform.

With AVX2 the kernels of `src/simd/x86_64/avx2_encode_blocks.rs` read two
neighbouring blocks from the plane, average chroma, transform, quantize and put
the coefficients in zigzag order without storing anything in between. A register
holds one row of both blocks, so nothing crosses its halves. With the accurate
transform a block without a neighbour has a kernel of its own in
`avx2_encode_single.rs`. Blocks that the picture's edge cuts go through the same
kernels from a small copy. `avx2_encode_float.rs` is for the float transform
where the CPU has FMA as well. The fast transform had scalar code only and now
has kernels on x86-64 and 64-bit Arm.

The tables that a kernel reads begin at a multiple of 64 bytes. The one for the
quantizer of the batched coder first lay 16 bytes behind such a place, so half
of its 32-byte reads touched two cache lines. On an Apple M2 an encode with the
default tables then took up to 3.7% more cycles than the code before, although
it ran fewer instructions.

- **Platform**: Intel i5-10400, Ubuntu 24.04, one core, rustc 1.101.0, stock
  release profile
- **C**: libjpeg-turbo 3.2.0 through the TurboJPEG API, which has no float
  transform
- **Settings**: 25. Two are not in the table, 4:2:0 at quality 50 and 4:4:4 at
  quality 90 with a restart marker per row
- **Method**: five rounds, in each of them every program once in a process of
  its own, by turns; medians. The six pictures are a graphic, a checkerboard and
  four photos from 64x64 to 1920x1080, the times those of the photo
  1920x1080. glibc's allocator was told to keep freed memory, because progressive
  encodes otherwise measure how the system hands out fresh pages.

| Setting | 0.10.2 (µs) | Now (µs) | C (µs) | Change | Change, all six pictures | Now / C |
|---|---|---|---|---|---|---|
| 4:2:0, quality 75 | 6,702 | 5,829 | 6,665 | −13% | −22% to −8% | 0.87× |
| 4:2:0, quality 90 | 9,059 | 8,155 | 8,900 | −10% | −22% to −5% | 0.92× |
| 4:2:2, quality 90 | 10,658 | 9,226 | 10,364 | −13% | −28% to −9% | 0.89× |
| 4:4:4, quality 90 | 13,545 | 11,263 | 13,261 | −17% | −32% to −12% | 0.85× |
| 4:4:0, quality 75 | 24,228 | 7,584 | 25,238 | −69% | −80% to −65% | 0.30× |
| 4:4:1, quality 75 | 19,361 | 6,365 | 18,839 | −67% | −79% to −61% | 0.34× |
| 4:1:1, quality 75 | 17,271 | 7,295 | 15,018 | −58% | −69% to −51% | 0.49× |
| 4:1:0, quality 75 | 14,326 | 6,764 | 10,998 | −53% | −65% to −46% | 0.62× |
| 2:4, quality 75 | 15,302 | 5,677 | 12,328 | −63% | −77% to −56% | 0.46× |
| gray, quality 75 | 4,766 | 4,143 | 4,701 | −13% | −18% to −10% | 0.88× |
| 4:2:0, quality 75, a restart marker per row | 6,952 | 5,840 | 6,701 | −16% | −26% to −10% | 0.87× |
| 4:2:0, quality 75, optimized tables | 14,280 | 8,673 | 17,659 | −39% | −46% to −30% | 0.49× |
| 4:4:4, quality 90, optimized tables | 25,439 | 17,207 | 36,803 | −32% | −48% to −32% | 0.47× |
| 4:2:0, quality 75, progressive | 44,981 | 11,823 | 42,397 | −74% | −76% to −63% | 0.28× |
| 4:4:4, quality 90, progressive | 82,407 | 23,498 | 89,376 | −71% | −73% to −69% | 0.26× |
| 4:2:0, quality 75, arithmetic coding | 73,546 | 53,426 | 57,508 | −27% | −50% to −27% | 0.93× |
| 4:2:0, quality 75, fast transform | 21,847 | 5,690 | 6,703 | −74% | −75% to −58% | 0.85× |
| 4:4:4, quality 90, fast transform | 43,308 | 10,931 | 13,241 | −75% | −79% to −67% | 0.83× |
| 4:2:2, quality 75, fast transform, optimized tables | 41,944 | 9,906 | 20,698 | −76% | −79% to −71% | 0.48× |
| 4:2:0, quality 75, fast transform, progressive | 57,814 | 11,642 | 42,444 | −80% | −80% to −69% | 0.27× |
| 4:2:0, quality 75, fast transform, arithmetic coding | 92,078 | 53,276 | 57,397 | −42% | −71% to −41% | 0.93× |
| 4:2:0, quality 75, float transform | 10,654 | 6,059 | — | −43% | −59% to −36% | — |
| 4:4:4, quality 90, float transform | 20,926 | 11,702 | — | −44% | −64% to −35% | — |

All 150 cases, 25 settings of six pictures, take 5 to 80% less time than with
0.10.2, and 10.6 to 78.6% less when both are built with rustc 1.98.0. Another 104
pictures are 1 to 64 pixels wide or no larger than 256x256, in eight settings.
816 of these 832 cases take less time than with 0.10.2, by up to 81%. The
others take up to 2.9% more, which is 3.3 µs or less.

C is slower in all 138 cases for which it has a time. It is faster in 36 of the
832 with the narrow and tiny pictures, by up to 18%.

## 2026-12-29: many blocks in one Huffman loop

On 64-bit Arm the encoder takes 25 to 46% less time than before for the
pictures below, and 13 to 39% less than C. The files are byte for byte the
same for every valid Huffman table. Three things changed:

- `src/encode/huffman_batch.rs` codes up to 32 blocks in one loop, four codes
  a round. The coder it replaces runs one loop per block, whose last branch is
  hard to predict.
- `src/simd/aarch64/huffman_batch.rs` takes samples to quantized coefficients
  in zigzag order without storing anything in between, and lists where the
  coefficients that are not zero stand.
- `src/simd/aarch64/color_encode.rs` computes Y, Cb and Cr from G, R − G and
  B − G. That leaves Y two 32-bit products instead of three, and Cb and Cr
  need only 16-bit lanes.

This path serves RGB, RGBA, BGR and BGRA input with an integer DCT (the fast
one since 2026-12-30) and the default or caller-supplied Huffman tables, on little-endian aarch64
with the `simd` feature. Other pixel formats, grayscale, RGB stored without
conversion, YUV planes, 12-bit samples, DCT coefficients, optimized Huffman
tables, progressive and arithmetic coding, input smoothing, the floating-point
DCT, sampling factors that no `Subsampling` names, quantization
steps above 2,000 (with `Encoder`, qualities 1 to 3 have some),
`JSIMD_FORCENONE=1` and the other architectures still code block by block.

- **Platform**: Apple M2, macOS 27.2.1, rustc 1.98.0, stock release profile
- **C**: libjpeg-turbo 3.2.0 (Homebrew) through the TurboJPEG API
- **Setting**: quality 75, RGB input, one thread
- **Before**: `main` at `8d020857`
- **Method**: medians of six rounds. In every round each program ran in a
  process of its own and reported its best time, and the order of the three
  programs was turned round after every round. The new encoder won all six
  rounds against both others in all 30 cases.

| Picture | Subsampling | Before (µs) | Now (µs) | C (µs) | Change | Now / C |
|---|---|---|---|---|---|---|
| photo 64×64 | 4:2:0 | 12.4 | 8.6 | 13.0 | −31% | 0.66× |
| photo 64×64 | 4:2:2 | 14.4 | 9.9 | 15.0 | −31% | 0.66× |
| photo 64×64 | 4:4:4 | 18.0 | 12.3 | 19.0 | −32% | 0.65× |
| photo 320×240 | 4:2:0 | 210.3 | 117.8 | 183.0 | −44% | 0.64× |
| photo 320×240 | 4:2:2 | 248.4 | 141.6 | 226.0 | −43% | 0.63× |
| photo 320×240 | 4:4:4 | 339.6 | 186.1 | 302.0 | −45% | 0.62× |
| photo 640×480 | 4:2:0 | 759.5 | 414.6 | 656.5 | −45% | 0.63× |
| photo 640×480 | 4:2:2 | 908.5 | 495.1 | 796.5 | −45% | 0.62× |
| photo 640×480 | 4:4:4 | 1,167 | 650.2 | 1,035 | −44% | 0.63× |
| photo 1280×720 | 4:2:0 | 2,579 | 1,406 | 2,248 | −45% | 0.63× |
| photo 1280×720 | 4:2:2 | 3,116 | 1,685 | 2,782 | −46% | 0.61× |
| photo 1280×720 | 4:4:4 | 4,141 | 2,244 | 3,688 | −46% | 0.61× |
| photo 1920×1080 | 4:2:0 | 5,790 | 3,164 | 5,066 | −45% | 0.62× |
| photo 1920×1080 | 4:2:2 | 6,971 | 3,789 | 6,248 | −46% | 0.61× |
| photo 1920×1080 | 4:4:4 | 9,214 | 5,006 | 8,256 | −46% | 0.61× |
| photo 2560×1440 | 4:2:0 | 10,422 | 5,659 | 9,035 | −46% | 0.63× |
| photo 2560×1440 | 4:2:2 | 12,558 | 6,792 | 11,184 | −46% | 0.61× |
| photo 2560×1440 | 4:4:4 | 16,674 | 9,045 | 14,781 | −46% | 0.61× |
| photo 3840×2160 | 4:2:0 | 23,431 | 12,816 | 20,286 | −45% | 0.63× |
| photo 3840×2160 | 4:2:2 | 28,384 | 15,861 | 25,089 | −44% | 0.63× |
| photo 3840×2160 | 4:4:4 | 37,527 | 20,443 | 33,390 | −46% | 0.61× |
| graphic 640×480 | 4:2:0 | 463.7 | 309.2 | 411.5 | −33% | 0.75× |
| graphic 640×480 | 4:2:2 | 583.9 | 388.1 | 535.0 | −34% | 0.73× |
| graphic 640×480 | 4:4:4 | 767.0 | 535.7 | 757.5 | −30% | 0.71× |
| graphic 1920×1080 | 4:2:0 | 2,853 | 1,990 | 2,614 | −30% | 0.76× |
| graphic 1920×1080 | 4:2:2 | 3,606 | 2,501 | 3,344 | −31% | 0.75× |
| graphic 1920×1080 | 4:4:4 | 4,714 | 3,474 | 4,727 | −26% | 0.73× |
| checker 640×480 | 4:2:0 | 619.0 | 442.9 | 510.0 | −28% | 0.87× |
| checker 640×480 | 4:2:2 | 724.3 | 518.8 | 634.0 | −28% | 0.82× |
| checker 640×480 | 4:4:4 | 894.5 | 674.5 | 878.5 | −25% | 0.77× |

BGR input took the same time as RGB, and RGBA and BGRA at most 2% more (the
photo at 640×480 and 1920×1080, 4:2:0 and 4:4:4), which is 36 to 39% less than C.

Four larger pictures (2.3 to 28 megapixels) at qualities 50, 75, 90 and 98
took 30 to 49% less time than before and 23 to 41% less than C in seven
rounds. Every process of the six rounds began with 4:2:0 at quality 91, mainly
to warm up the core. In those times the checkerboard took 18% less than before
and only 5% less than C (623, 512 and 539 µs), the other nine pictures 28 to
45% and 24 to 38% less.

There are two costs. Every image pays for the batch's buffers: at quality 50 a
photo of 16×16 pixels took 2.3 µs before and takes 2.5 now, one of 32×32 took
3.8 and takes 3.3. And the program grows by about 116 KB, most of it tables.

`experiments/encode.tsv` and `experiments/color.tsv` have the single steps,
also those that did not pay.

## 2026-03-27: block by block

The rest of this file is the report of 2026-03-27. It describes the coder that
the other paths still use and a colour conversion that has since been
replaced. Its times are for that date and C 3.1.0.

- **Platform**: Apple Silicon (aarch64), NEON SIMD
- **Quality**: 75 (default)
- **DCT method**: IsLow (integer slow DCT)
- **Date**: 2026-03-27
- **Branch**: `perf/encode-lto-rawptr-fuse`

### Benchmark Results

#### Full Matrix: Rust vs C

| Resolution | Subsampling | Rust (µs) | C (µs) | Ratio | Status |
|------------|-------------|-----------|--------|-------|--------|
| 320×240 | 4:2:0 | 180.7 | 183.4 | **0.985×** | Rust faster |
| 320×240 | 4:2:2 | 223.6 | 233.4 | **0.958×** | Rust faster |
| 320×240 | 4:4:4 | 338.0 | 355.5 | **0.951×** | Rust faster |
| 640×480 | 4:2:2 | 823.0 | 824.7 | **0.998×** | Parity |
| 640×480 | 4:4:4 | 1200.8 | 1214.9 | **0.988×** | Rust faster |
| 1920×1080 | 4:2:0 | 5274.0 | 5075.7 | **1.039×** | C faster |
| 1920×1080 | 4:2:2 | 6471.9 | 6440.7 | **1.005×** | Parity |
| 1920×1080 | 4:4:4 | 9632.9 | 9714.1 | **0.992×** | Rust faster |

#### Summary by Subsampling

| Subsampling | Avg Ratio | Notes |
|-------------|-----------|-------|
| 4:4:4 | **0.977×** | Rust consistently faster across all resolutions |
| 4:2:2 | **0.987×** | Rust faster or at parity |
| 4:2:0 | ~**1.01×** | Parity at low res, 4% gap at 1080p |

### Key Findings

1. **Rust matches or beats C in 7 out of 8 benchmark configurations.**
2. The only case where C is measurably faster is 1920×1080 4:2:0 (~4% gap).
3. At lower resolutions, Rust is consistently faster than C across all subsampling modes.

### Root Cause of 1080p 4:2:0 Gap

The ~200µs gap on 1080p 4:2:0 is **structural function-call overhead**, not algorithmic:

- `encode_block` saves 8 callee-saved registers (x19–x28) on every call
- 1080p 4:2:0 has 48,960 blocks/frame (120×68 MCUs × 6 blocks/MCU)
- Overhead: ~4ns/call × 48,960 = ~196µs — accounts for the entire gap
- C libjpeg-turbo inlines `encode_block` into the MCU loop; Rust cannot because inlining the 863-instruction function 6× per MCU blows L1 I-cache (confirmed: 3 failed attempts, all regressed)

This gap is proportionally smaller at lower resolutions (fewer blocks) and for 4:4:4/4:2:2 (fewer blocks per MCU relative to total work).

### Optimization History

Starting point: **1.50× slower than C** (19,147µs vs 4,980µs on 1080p 4:2:0).

#### Session 1: NEON Foundation
| Optimization | Savings |
|---|---|
| NEON downsample chroma blocks (vpadalq H2V2/H2V1) | -23.8% |
| Bitmap zero-skip for AC Huffman (u64 leading_zeros) | -20.0% |
| Branchless Huffman + NEON extract_block | -9.6% |
| NEON reciprocal multiply quantize | -9.3% |
| Bulk flush BitWriter (free_bits countdown) | -10.6% |
| Branchless unchecked byte emission | -3.9% |
| **Subtotal** | **19,147 → 7,610µs** |

#### Session 2: NEON Vectorized Huffman
| Optimization | Savings |
|---|---|
| NEON vectorized AC encode (vclzq + veorq + bitmap) | -13.7% |
| NEON TBL zigzag reorder (vqtbl4q_u8) | -8.0% |
| Remove put_bits redundant masking | -3.6% |
| **Subtotal** | **7,610 → 5,829µs** |

#### Session 3: LTO + Fusion
| Optimization | Savings |
|---|---|
| Fat LTO (cross-module devirtualization) | -3.2% |
| Raw-pointer BitWriter (bypass Vec overhead) | -3.7% (at 444) |
| Fused extract_block + FDCT (eliminate intermediate buffer) | -1.8% |
| C-style local variable hoisting in Huffman loop | -0.8% |
| Sparse AC path (skip NEON pre-compute for ≤8 non-zero ACs) | -3.0% |
| Fused chroma downsample + FDCT + quantize | -1.4% (at 422) |
| **Subtotal** | **5,829 → 5,274µs** |

#### Failed Experiments (13+)
See `experiments/encode.tsv` for full details. Notable failures:
- MCU-level hoisting (3 attempts): ABI register pressure negates savings
- `#[inline(always)]` encode_block: I-cache blowup (+7.7%)
- Packed Huffman tables: larger table footprint outweighs saved load
- Unrolled zigzag: register pressure regression

### Profile Breakdown (1080p 4:2:0)

| Component | % of Total | Notes |
|-----------|-----------|-------|
| Huffman encode_block | 62.6% | DC + AC encode + bitmap loop + put_bits |
| FDCT + quantize | 22.5% | fused NEON kernels |
| Color convert | 13.7% | neon_rgb_to_ycbcr_row |
| Other | 1.2% | MCU loop overhead |

Both FDCT and color convert are at **algorithmic parity** with C (identical NEON operations, same fixed-point precision, same loop structure).

### Possible Future Improvements

1. **PGO (Profile-Guided Optimization)**: Compiler may optimize branch prediction and reduce prologue/epilogue with profile data. Not yet attempted.
2. **BOLT**: Binary-level hot function layout optimization for I-cache efficiency.
3. **Rust compiler improvements**: Partial inlining support could allow inlining the hot path of encode_block while keeping the cold flush path out-of-line.

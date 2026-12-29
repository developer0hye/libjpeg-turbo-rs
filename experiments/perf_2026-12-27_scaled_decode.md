# Baseline RGB thumbnail decode on 2026-12-27

[Issue #793](https://github.com/developer0hye/libjpeg-turbo-rs/issues/793)
reported 25.5 → 33.7 ms at 1/8 on a 6000×4000 JPEG. The original file
and Xeon E5-2603 v4 were unavailable. The measurements below use identical
bytes for each version in a given run. Compare times within a run, since
hosted CPUs and clock rates vary.

## Where the source-size cost comes from

`StreamingDecoder::decode` takes the ordinary baseline RGB request through
`decode_image_inner` and `decode_baseline_planes`. Packed RGB rows and raw
strips are separate API paths. There is no staging option to turn off.

With 4:2:0 sampling, 375 × 250 MCUs contain 562,500 blocks at every
scale. At 1/8, the 375,000 luma blocks each produce one sample. The
187,500 chroma blocks each use a 2×2 IDCT. The decoder must still find
the end of every block in the compressed stream.

[Windows revision comparison](https://github.com/developer0hye/libjpeg-turbo-rs/actions/runs/52094472931)
on a Xeon Platinum 8573C. Times are milliseconds, medians of six
best-of-three rounds with the version order reversed every round. Each
revision matched `djpeg` 3.2.0 on all 16 image/scale combinations.

| RGB at 1/8 | v0.9.0 | #701 | #706 | 8a9add09 | 94bfc6bc | 5954bc93 | v0.10.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 24 MP flat 4:2:0 | 7.81 | 9.67 | 8.22 | 8.11 | 9.87 | 9.94 | 9.91 |
| 24 MP gradient 4:2:0 | 15.72 | 17.36 | 15.93 | 15.93 | 16.84 | 16.91 | 16.97 |
| 24 MP gradient 4:4:4 | 23.35 | 26.27 | 23.83 | 23.96 | 26.55 | 27.01 | 27.28 |
| 8K 4:2:0 | 14.16 | 16.45 | 14.62 | 14.81 | 16.58 | 16.62 | 16.56 |
| 4K detail 4:2:0 | 57.91 | 57.96 | 57.69 | 56.92 | 56.58 | 56.02 | 55.98 |

The checked IDCT stores in #701 (`a5fe11a3`) initially cost time. #706
(`e7a9fb5b`) recovered most of it. The largest remaining step on smooth
images was `8a9add09` → `94bfc6bc` (#703). That commit moved the Huffman
block loop out of line with a register-local cursor. At 1/8, the step
cost 21.8% on the flat image, 5.7% on the gradient and 11.9% on the 8K
fixture. The later word-at-a-time refill (`5954bc93`) changed those three
times by less than 1%.

A DC difference followed immediately by end-of-block (EOB) gives the
decoder little work to amortize the call, cursor setup and write-back.
Reading the coefficients with `jpeg_read_coefficients` showed that 64%
of luma blocks on the 24 MP gradient had no AC terms. On the detailed
4K fixture almost every block had AC terms. In a v0.10.2 Apple M2
`samply` profile at 1/8, `decode_block` accounted for 56% of samples on
the gradient and 82% on a detailed photo.

## What changes

* Cache the checked IDCT span for each baseline component. Each store still
  checks its destination, including the independent 8×8 SIMD guard.
  The plane allocation itself now rejects a 32-bit overflow before IDCT.
* For large, sparsely coded scans, build a 9-bit table per component from
  that scan's DC and AC tables. A hit encodes a DC difference from −7 to
  +7 followed by EOB. Prediction uses the same wrapping addition as the
  general decoder. The lookup consumes nothing on a miss or with fewer
  than 24 buffered bits, preserving the normal refill and marker handling.
* Skip the table below 1,024 blocks or above two input bytes per source
  block. This estimate counts the remaining input from the entropy offset,
  so trailing bytes or later scans can conservatively disable it. The
  interleaved path only probes on strict decodes spanning all MCU rows.
  The one-component path builds a table for each eligible scan.

* Handle 1×1 output first. On a table hit, the AC terms are all zero.
  For 2×2 through 8×8 ISLOW, if the dequantized DC is in [−1024, 1023],
  the 1×1 rounding gives the sample for the entire block. Fill its rows
  directly. Other methods, sizes and extreme values keep their original
  kernels, including each kernel's behavior on intermediate overflow.

With counters in a separate build the table handled 286,200 of 562,500
blocks on the 24 MP gradient (50.9%), 437,499 on flat (77.8%) and
552,033 of 777,600 on 8K (71.0%). The 4K detail, 2048×1536 photo and
640×480 gradient made no probes. This last case is the historical
`time_us` control in [pipeline.tsv](pipeline.tsv). For the #793 entries
it uses the median of 20 alternating rounds, taking the best of 17
decodes in each, on a shared Apple M2. Load varied substantially.

Each table has 512 bytes of entries. In the stock release consumer the
interleaved baseline function's stack frame grew by about 3 KiB on both
MSVC x64 and Apple silicon. Replacing the heap layout vector with four
fixed slots removed one allocation. On Apple M2, 1/8 RGB on the 24 MP
gradient went from 15 allocations requesting 2,268,878 bytes to 14
requesting 2,268,782 bytes. The counts measure cumulative allocation requests. They exclude stack and peak RSS.

## Windows x64

[AMD EPYC 7763, MSVC](https://github.com/developer0hye/libjpeg-turbo-rs/actions/runs/52102396822).
Times are milliseconds. The `lookup` column includes the span and table
changes (`ac8f2fda`). The final column of times adds the DC fill and
keeps 1×1 first. Windows compared the experimental builds before the
code was promoted into `cf2cb5c6`. The Linux run below built that commit.
Wins count rounds with a lower time than v0.10.2. Negative changes are
faster. All five builds matched `djpeg` on the 34 combinations below.

The 24 MP gradient was faster at all eight scales. At 1/8, the detailed
4K and 2048×1536 inputs each took 1.3% longer than v0.10.2. The small
gradient took 4.1% longer at 1/8 and 1.0% longer at full size.
Progressive decode, which uses a separate entropy path, took 1.5–1.7%
longer. Both the Windows and Linux runs show small losses on some
progressive inputs. The results support a gain on large, sparse baseline
scans. They do not establish a gain for every JPEG.

| RGB | v0.9.0 | v0.10.2 | lookup | Patch | vs 0.10.2 | vs 0.9.0 | Wins vs 0.10.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient 1/8 | 16.64 | 16.81 | 14.51 | 13.56 | -19.3% | -18.5% | 8/8 |
| Gradient 1/4 | 29.51 | 30.05 | 27.84 | 21.75 | -27.6% | -26.3% | 8/8 |
| Gradient 3/8 | 37.60 | 38.42 | 36.76 | 29.92 | -22.1% | -20.4% | 8/8 |
| Gradient 1/2 | 41.77 | 41.56 | 39.54 | 32.69 | -21.3% | -21.7% | 8/8 |
| Gradient 5/8 | 74.67 | 76.58 | 75.66 | 70.32 | -8.2% | -5.8% | 8/8 |
| Gradient 3/4 | 106.55 | 112.42 | 107.92 | 96.87 | -13.8% | -9.1% | 8/8 |
| Gradient 7/8 | 154.43 | 157.80 | 157.07 | 135.80 | -13.9% | -12.1% | 8/8 |
| Gradient 1/1 | 61.35 | 62.55 | 61.99 | 60.27 | -3.7% | -1.8% | 7/8 |
| Flat 1/8 | 9.95 | 11.22 | 8.69 | 7.48 | -33.4% | -24.8% | 8/8 |
| Flat 1/1 | 47.39 | 50.07 | 49.85 | 43.80 | -12.5% | -7.6% | 8/8 |
| 4:4:4 1/8 | 24.94 | 26.00 | 20.54 | 21.83 | -16.0% | -12.5% | 8/8 |
| 4:4:4 1/1 | 95.52 | 91.41 | 93.50 | 89.43 | -2.2% | -6.4% | 8/8 |
| Optimized tables 1/8 | 16.00 | 16.30 | 14.01 | 12.96 | -20.5% | -19.0% | 8/8 |
| Optimized tables 1/1 | 62.89 | 64.27 | 63.63 | 59.55 | -7.3% | -5.3% | 7/8 |
| Gray 1/8 | 8.15 | 7.76 | 6.62 | 6.63 | -14.5% | -18.6% | 7/8 |
| Gray 1/1 | 52.20 | 43.33 | 41.69 | 41.07 | -5.2% | -21.3% | 7/8 |
| 8K 1/8 | 16.40 | 18.05 | 13.79 | 11.64 | -35.5% | -29.0% | 8/8 |
| 8K 1/1 | 68.66 | 72.65 | 68.05 | 64.92 | -10.6% | -5.4% | 8/8 |
| 4K detail 1/8 | 60.57 | 47.22 | 47.19 | 47.81 | +1.3% | -21.1% | 1/8 |
| 4K detail 1/1 | 72.86 | 59.73 | 58.94 | 58.89 | -1.4% | -19.2% | 7/8 |
| 4K detail gray 1/8 | 47.53 | 33.10 | 33.02 | 33.08 | -0.1% | -30.4% | 6/8 |
| 4K detail gray 1/1 | 63.56 | 46.10 | 45.94 | 46.06 | -0.1% | -27.5% | 3/8 |
| 2048×1536 1/8 | 10.30 | 8.36 | 8.29 | 8.47 | +1.3% | -17.8% | 0/8 |
| 2048×1536 1/1 | 15.74 | 13.94 | 13.76 | 13.70 | -1.7% | -12.9% | 6/8 |
| Progressive 1/8 | 31.11 | 29.28 | 29.71 | 29.71 | +1.5% | -4.5% | 1/8 |
| Progressive 1/1 | 36.32 | 34.44 | 35.03 | 35.01 | +1.7% | -3.6% | 0/8 |
| 640×480 gradient 1/8 | 0.33 | 0.27 | 0.27 | 0.28 | +4.1% | -16.0% | 0/8 |
| 640×480 gradient 1/1 | 0.87 | 0.81 | 0.80 | 0.82 | +1.0% | -6.2% | 4/8 |
| Checker 640×480 1/8 | 1.08 | 0.89 | 0.86 | 0.88 | -0.9% | -18.4% | 6/8 |
| Checker 640×480 1/1 | 1.55 | 1.40 | 1.35 | 1.37 | -2.0% | -11.8% | 7/8 |
| 64×64 photo 1/1 | 0.05 | 0.04 | 0.04 | 0.04 | +0.7% | -17.8% | 0/8 |
| 1920×1080 graphic 1/8 | 1.12 | 1.18 | 0.98 | 0.85 | -27.8% | -24.0% | 8/8 |
| 1920×1080 graphic 1/1 | 4.17 | 4.43 | 4.17 | 3.76 | -15.2% | -10.0% | 8/8 |
| 640×480 photo 1/1 | 1.57 | 1.37 | 1.36 | 1.38 | +0.8% | -12.0% | 5/8 |

A fifth variant checked for a uniform fill before handling 1×1. It took
13.78 ms for the gradient at 1/8 and penalized grayscale. Keeping 1×1
first brought the gradient to 13.56 ms and recovered the grayscale loss.
The lookup alone still won on 4:4:4 at 1/8.

## Linux x64

[AMD EPYC 9V45, GNU](https://github.com/developer0hye/libjpeg-turbo-rs/actions/runs/52105030345).
On the same 24 MP gradient at 1/8, v0.10.2 took 11.33 ms and the patch
took 8.96 ms (−20.9%). C took 8.90 ms. The 4K detail and 2048×1536
photos both took 1.1% less time than v0.10.2 at 1/8 here. All four
builds matched the `djpeg` reference on all 51 combinations.

<details>
<summary>Release consumers, microseconds. Rust/C below 1 means Rust took less time.</summary>

| Input | Scale | v0.9.0 | v0.10.2 | Patch | vs 0.10.2 | C 3.2.0 | Rust/C |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gradient` | 1/8 | 10517.2 | 11327.9 | 8959.0 | -20.9% | 8902.9 | 1.01 |
| `gradient` | 1/4 | 19190.6 | 20404.6 | 15052.5 | -26.2% | 11074.2 | 1.36 |
| `gradient` | 3/8 | 27176.4 | 28649.4 | 23072.0 | -19.5% | 21213.2 | 1.09 |
| `gradient` | 1/2 | 29104.5 | 29884.0 | 24019.5 | -19.6% | 13786.0 | 1.74 |
| `gradient` | 5/8 | 51452.4 | 53314.3 | 48197.3 | -9.6% | 44132.4 | 1.09 |
| `gradient` | 3/4 | 68151.8 | 69937.4 | 61324.1 | -12.3% | 70639.5 | 0.87 |
| `gradient` | 7/8 | 98677.1 | 100179.7 | 85763.8 | -14.4% | 94668.4 | 0.91 |
| `gradient` | 1/1 | 50491.2 | 51098.5 | 49220.6 | -3.7% | 47352.6 | 1.04 |
| `flat` | 1/8 | 5953.4 | 7373.6 | 4560.9 | -38.1% | 4792.6 | 0.95 |
| `flat` | 1/1 | 44562.8 | 45742.9 | 42125.2 | -7.9% | 41546.4 | 1.01 |
| `gradient444` | 1/8 | 15426.7 | 17055.5 | 13760.9 | -19.3% | 16788.0 | 0.82 |
| `gradient444` | 1/1 | 85096.9 | 86725.7 | 81906.1 | -5.6% | 56134.8 | 1.46 |
| `optimized` | 1/8 | 10104.5 | 10724.2 | 8585.1 | -19.9% | 8514.0 | 1.01 |
| `optimized` | 1/1 | 50730.4 | 51875.8 | 49967.6 | -3.7% | 47228.9 | 1.06 |
| `gray` | 1/8 | 4416.2 | 4743.6 | 4108.1 | -13.4% | 6348.7 | 0.65 |
| `gray` | 1/1 | 46101.2 | 42247.0 | 40740.2 | -3.6% | 42877.3 | 0.95 |
| `grayphoto` | 1/8 | 25465.4 | 24216.4 | 24191.5 | -0.1% | 25598.7 | 0.95 |
| `grayphoto` | 1/1 | 32643.3 | 29425.3 | 29438.7 | 0.0% | 31143.9 | 0.95 |
| `checker` | 1/8 | 541.0 | 543.1 | 539.9 | -0.6% | 562.2 | 0.96 |
| `standard` | 1/8 | 163.0 | 164.9 | 164.3 | -0.3% | 147.8 | 1.11 |
| `graphic` | 1/8 | 568.8 | 682.1 | 454.6 | -33.4% | 552.4 | 0.82 |
| `photo` | 1/1 | 869.9 | 815.5 | 821.6 | +0.7% | 826.0 | 0.99 |
| `texture` | 1/8 | 37767.9 | 34915.0 | 34533.9 | -1.1% | 33168.1 | 1.04 |
| `progressive` | 1/8 | 23952.0 | 21942.6 | 22547.7 | +2.8% | 27389.1 | 0.82 |
| `progressive` | 1/1 | 30659.9 | 29004.4 | 29041.7 | +0.1% | 32992.4 | 0.88 |
| `real` | 1/8 | 6528.9 | 6100.4 | 6035.8 | -1.1% | 5349.8 | 1.13 |
| `real` | 1/1 | 8486.8 | 7991.2 | 8057.6 | +0.8% | 7703.9 | 1.05 |
| `big` | 1/8 | 10162.0 | 11529.2 | 7270.6 | -36.9% | 8234.8 | 0.88 |
| `big` | 1/1 | 62476.8 | 63814.5 | 59691.9 | -6.5% | 57169.6 | 1.04 |
| `photo_64x64_420` | 1/1 | 26.1 | 25.1 | 25.2 | +0.6% | 30.1 | 0.84 |
| `photo_320x240_420` | 1/1 | 377.4 | 353.3 | 351.2 | -0.6% | 359.4 | 0.98 |
| `decode_640x480` | 1/1 | 424.0 | 429.6 | 430.6 | +0.2% | 392.5 | 1.10 |
| `photo_1280x720_420` | 1/1 | 4625.4 | 4273.4 | 4276.6 | +0.1% | 4497.6 | 0.95 |
| `photo_1920x1080_420` | 1/1 | 10431.1 | 9577.8 | 9634.8 | +0.6% | 10090.8 | 0.95 |
| `photo_2560x1440_420` | 1/1 | 18623.7 | 17282.9 | 17304.5 | +0.1% | 17915.8 | 0.97 |
| `photo_3840x2160_420` | 1/1 | 42149.0 | 38767.1 | 38704.8 | -0.2% | 40252.2 | 0.96 |
| `photo_320x240_444` | 1/1 | 722.4 | 654.8 | 661.6 | +1.0% | 700.4 | 0.94 |
| `photo_320x240_422` | 1/1 | 483.1 | 444.8 | 437.5 | -1.6% | 460.6 | 0.95 |
| `photo_640x480_444` | 1/1 | 3034.2 | 2817.0 | 2819.2 | +0.1% | 2477.8 | 1.14 |
| `photo_640x480_422` | 1/1 | 1666.6 | 1538.8 | 1540.9 | +0.1% | 1659.6 | 0.93 |
| `photo_1920x1080_444` | 1/1 | 23558.3 | 22035.2 | 22054.0 | +0.1% | 19276.5 | 1.14 |
| `photo_1920x1080_422` | 1/1 | 13191.8 | 12124.9 | 12252.5 | +1.1% | 12816.2 | 0.96 |
| `graphic_640x480_420` | 1/1 | 360.5 | 359.6 | 367.1 | +2.1% | 323.4 | 1.14 |
| `checker_640x480_420` | 1/1 | 757.5 | 753.9 | 750.9 | -0.4% | 784.7 | 0.96 |
| `graphic_1920x1080_420` | 1/1 | 1770.0 | 1826.8 | 1523.5 | -16.6% | 1639.5 | 0.93 |
| `photo_640x480_420_rst` | 1/1 | 377.9 | 352.7 | 351.1 | -0.5% | 411.9 | 0.85 |
| `prog_photo_640x480_444` | 1/1 | 9392.5 | 8609.6 | 8887.1 | +3.2% | 9385.5 | 0.95 |
| `prog_photo_640x480_422` | 1/1 | 6238.6 | 5877.4 | 6038.5 | +2.7% | 6307.4 | 0.96 |
| `prog_photo_1920x1080_420` | 1/1 | 37415.8 | 34305.9 | 34528.8 | +0.7% | 40554.4 | 0.85 |
| `prog_photo_1920x1080_444` | 1/1 | 74480.7 | 68279.6 | 69001.2 | +1.1% | 74306.3 | 0.93 |
| `prog_photo_3840x2160_420` | 1/1 | 151778.2 | 140387.0 | 140939.4 | +0.4% | 162143.5 | 0.87 |

</details>

<details>
<summary>Separate in-repository Criterion and legacy C runs, microseconds</summary>

The repository profile enables LTO. The C harness covers 20 of the 22
full-size fixtures. The other two have matching C results in the
release consumer table. The legacy C harness reuses one row for RGB
output. Criterion materializes the whole image. Use the paired release
consumers above for version comparisons.

| Fixture | Criterion | C | Rust/C |
|---|---:|---:|---:|
| `photo_64x64_420` | 24.3 | 30.5 | 0.80 |
| `photo_320x240_420` | 312.9 | 325.1 | 0.96 |
| `decode_640x480` | 432.1 | 382.0 | 1.13 |
| `photo_1280x720_420` | 4299.4 | 4547.3 | 0.95 |
| `photo_1920x1080_420` | 9756.4 | 10184.8 | 0.96 |
| `photo_2560x1440_420` | 17514.0 | 18334.2 | 0.96 |
| `photo_3840x2160_420` | 39517.0 | 40961.0 | 0.96 |
| `photo_320x240_444` | 645.6 | — | — |
| `photo_320x240_422` | 416.5 | — | — |
| `photo_640x480_444` | 2344.4 | 2533.0 | 0.93 |
| `photo_640x480_422` | 1586.6 | 1675.4 | 0.95 |
| `photo_1920x1080_444` | 18373.0 | 19494.2 | 0.94 |
| `photo_1920x1080_422` | 12291.0 | 12975.0 | 0.95 |
| `graphic_640x480_420` | 345.3 | 298.1 | 1.16 |
| `checker_640x480_420` | 755.6 | 809.8 | 0.93 |
| `graphic_1920x1080_420` | 1466.8 | 1691.1 | 0.87 |
| `photo_640x480_420_rst` | 316.6 | 382.3 | 0.83 |
| `prog_photo_640x480_444` | 8355.2 | 8577.0 | 0.97 |
| `prog_photo_640x480_422` | 5368.3 | 5718.9 | 0.94 |
| `prog_photo_1920x1080_420` | 34297.0 | 37324.3 | 0.92 |
| `prog_photo_1920x1080_444` | 62292.0 | 74162.5 | 0.84 |
| `prog_photo_3840x2160_420` | 138050.0 | 148349.2 | 0.93 |

</details>

## Reproduction and correctness

Use a standalone release binary with the library as a path dependency,
default `std` and `simd` features, default release settings and no
extra `RUSTFLAGS`. The hosted tests used `nightly-2026-12-25`
(`33686a574`) and libjpeg-turbo 3.2.0. The version tags are `v0.9.0`
(`47ff06cb`) and `v0.10.2` (`bf20b835`). Load the JPEG once. Each
measurement includes creating a new `StreamingDecoder`, selecting RGB,
setting the reduced fraction for scales below 1, and decoding into a new
image. The timer stops before dropping the output. After one warmup,
take the best of three timings, reverse the order of the builds each
round and report the median over eight Windows or six Linux rounds.
The runs used shared machines without frequency pinning.

For a local reproduction in the repository run
`cargo bench --locked --bench decode -- scaled_rgb --noplot`. The
benchmark generates the RGB gradient in [decode.rs](../benches/decode.rs)
outside the measured loop. The comparison used the same pixels with
`cjpeg -quality 90 -sample 2x2,1x1,1x1` (592,982 bytes, SHA-256
`065ecd8782b2fb551ef63cbc087bbc4925c7d6450fe80dc9e910e86bfa7a96b8`).
The 4:4:4, optimized table and grayscale cases change just that option.
Flat uses RGB (181, 150, 70). For `grayphoto`, run `djpeg -grayscale` on
`photo_3840x2160_420.jpg`, then `cjpeg -quality 90 -grayscale` on that
PGM. The remaining inputs come from
[tests/fixtures](../tests/fixtures), including the 4K detail photo and
the `real_world` 8K, 2048×1536 and W3C progressive images.

The hosted runs compared dimensions and all RGB samples to
`djpeg -rgb -scale N/8` before timing. The regression tests also cover
optimized Huffman tables, restart intervals, partial MCUs, short
lookahead at markers, every prefix in the combined lookup and the
ordinary IDCT fallback for all 16 block sizes. The scalar tests run
under Miri. Native builds exercise SIMD. The 32-bit overflow and scaled
IDCT tests also run under wasmtime.

## Follow-up on 2026-12-29: eleven images on an i5-10400

The same call sequence on Linux x86-64 (Intel Core i5-10400, Rust 1.98.0,
default release profile, pinned to one core, idle machine). "Merged" is
`b4cc183a`, which holds #794 to #801. Each build ran in eight fresh processes
per image, by turns and with the order reversed in every second round. A process
timed at least three decodes after one warm-up. The figures are medians over the
rounds of each process's best time. All images were written by `cjpeg -quality 90`
(`tree-28mp-progressive` with `-progressive`), and all builds returned the same
pixels.

The 24 MP gradient and the 3840×1200 photo, in milliseconds:

| Scale | Gradient v0.9.0 | v0.10.2 | Merged | Photo v0.9.0 | v0.10.2 | Merged |
|---|---:|---:|---:|---:|---:|---:|
| 1/8 | 13.01 | 14.86 | 11.98 | 10.93 | 11.00 | 10.86 |
| 1/4 | 24.61 | 26.42 | 19.90 | 14.30 | 14.44 | 14.39 |
| 3/8 | 29.62 | 34.14 | 26.29 | 13.86 | 14.44 | 14.39 |
| 1/2 | 35.43 | 37.13 | 29.97 | 16.78 | 16.95 | 16.80 |
| 5/8 | 61.16 | 74.28 | 59.61 | 19.81 | 21.98 | 20.49 |
| 3/4 | 77.52 | 92.12 | 73.29 | 23.11 | 25.64 | 23.62 |
| 7/8 | 116.40 | 131.97 | 105.47 | 30.61 | 33.62 | 31.24 |
| 1/1 | 54.88 | 56.74 | 55.22 | 17.52 | 17.40 | 17.61 |

Change of the time from v0.9.0 to the merged code:

| Image | 1/8 | 1/4 | 3/8 | 1/2 | 5/8 | 3/4 | 7/8 | 1/1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gradient 24 MP 4:2:0 | -7.9% | -19.2% | -11.2% | -15.4% | -2.5% | -5.5% | -9.4% | +0.6% |
| gradient 24 MP 4:4:4 | -3.6% | -21.7% | -5.2% | -31.9% | -21.1% | -25.7% | -33.6% | -1.9% |
| photo 39 MP 4:2:0 | -0.9% | -0.1% | +3.4% | +0.1% | +2.9% | +1.4% | +1.5% | +0.1% |
| photo 28 MP 4:2:0 | -0.9% | -0.1% | +3.8% | -0.0% | +3.4% | +1.8% | +2.1% | -0.0% |
| photo 28 MP 4:4:4 | -0.0% | -0.1% | +5.6% | +0.4% | +6.4% | +2.8% | +1.7% | +1.0% |
| photo 28 MP grayscale | -0.8% | -1.3% | +1.8% | -2.3% | -0.9% | -3.2% | -3.8% | -6.5% |
| photo 28 MP progressive | -1.1% | -1.2% | -0.9% | -1.0% | -0.7% | -0.6% | -0.5% | -0.9% |
| photo 12 MP 4:2:0 | +5.1% | +4.1% | +9.0% | +3.0% | +6.3% | +4.0% | +2.5% | +2.4% |
| photo 3840×1200 4:2:0 | -0.6% | +0.6% | +3.9% | +0.2% | +3.5% | +2.2% | +2.1% | +0.5% |
| photo 1920×1200 4:2:0 | -0.5% | +0.3% | +3.9% | +0.5% | +3.5% | +2.0% | +2.0% | +0.7% |
| photo 640×480 4:2:0 | +0.1% | +0.9% | +4.4% | +0.5% | +3.6% | +3.2% | +2.2% | +0.5% |

The regression of #793 is there on this processor too (v0.10.2 against v0.9.0:
+14% at 1/8 and +21% at 5/8 on the 4:2:0 gradient), and it is gone. On baseline
colour photographs 3/8, 5/8, 3/4 and 7/8 stay slower than in v0.9.0. P4-275
tracks that. The strip decoder of #714 replaces the 1/1 path only, and its
numbers stand under
[P4-218](../docs/last_mile/phase4.md). This run did not cover Windows, the Xeon
of the report or thin LTO.

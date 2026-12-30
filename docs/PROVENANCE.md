# Where the techniques come from

This page names the sources behind the speed-ups made since 0.10.2. It says what
was taken from each one and what was not. Code comments and commit messages
name the same sources where they are used.

Two kinds of use are kept apart:

- **Port.** The code follows the original step by step, in Rust. All ports are
  of [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) 3.2.0 (IJG
  License, Modified BSD License, and zlib License for its SIMD extensions). This
  library is based in part on the work of the Independent JPEG Group.
- **Idea.** The method was read about or read in someone else's source, and
  the code was written anew. No code, table, or memory layout was copied.

"Own" means that the work was done here without a source known to us. It does
not mean that nobody did it before. Patents were not checked.

## Sources

| Name | Link | Licence |
| --- | --- | --- |
| libjpeg-turbo | <https://github.com/libjpeg-turbo/libjpeg-turbo> | IJG, Modified BSD, zlib |
| lamelle-jpeg 0.2.1 | <https://github.com/AzAvalon/lamelle-jpeg> | MIT or Apache-2.0 |
| Bun's JPEG codec | <https://github.com/oven-sh/bun/pull/49024> | MIT |
| zune-jpeg 0.5.17 | <https://github.com/etemesi254/zune-image> | MIT, Apache-2.0, or zlib |
| stb_image | <https://github.com/nothings/stb> | MIT or public domain |
| fastlibjpeg | <https://github.com/wrong-nebula/fastlibjpeg> | MIT |
| jpegli | <https://github.com/google/jpegli> | BSD 3-Clause |
| F. Giesen, "Reading bits in far too many ways (part 2)", 2018 | <https://fgiesen.wordpress.com/2018/02/20/reading-bits-in-far-too-many-ways-part-2/> | article |
| AzHicham, libjpeg-turbo issue 953 | <https://github.com/libjpeg-turbo/libjpeg-turbo/issues/953> | issue text |

## Huffman decoding of sequential scans

`src/decode/pair_tables.rs`, `src/decode/mcu_runs.rs`,
`src/decode/pipeline_impl/run_rows.rs`

| Technique | Source | Use |
| --- | --- | --- |
| One table entry for two symbols and the end of the block | lamelle-jpeg, Bun | idea |
| The value of a coefficient in the table entry | stb_image, zune-jpeg | idea |
| A window of the scan without the zeros behind `0xFF` | lamelle-jpeg | idea |
| Refilling the bit reader without a branch | F. Giesen | idea |
| One subtraction for bits and places, whose borrow finds the end of a block and everything unusual | own | |
| Leaving every unusual MCU to the older decoder | own | |
| Passing MCUs that repeat the DC values all at once | own | |
| The row loop compiled again for BMI1, BMI2, and LZCNT | own; the encoder's bit writer did the same before | |

## Inverse DCT and colours on x86-64

`src/simd/x86_64/avx2_idct_sums.rs`, `avx2_half_chroma.rs`, `avx2_color.rs`,
`avx2_gray.rs`, `avx2_merged.rs`, `ymm.rs`

| Technique | Source | Use |
| --- | --- | --- |
| Butterflies multiplied out, second pass row by row without a transposition | lamelle-jpeg, Bun | idea |
| A form for blocks with coefficients in the first four rows and columns | AzHicham | idea |
| The guard that keeps blocks out whose 16-bit sums could wrap | own | |
| The transform for those blocks, which wraps as C's does | libjpeg-turbo, `jidctint-avx2.asm` | port |
| Fancy upsampling and colour conversion in one pass | lamelle-jpeg | idea |
| Red and blue with one `vpmulhrsw` each | lamelle-jpeg, which names Bun | idea |
| Green from sums of byte products | own | |
| One shuffle per colour in front of blends | zune-jpeg | idea |
| Even and odd pixels in separate registers | libjpeg-turbo, `jdmrgext-avx2.asm` | idea |
| Packs and shuffles as single `asm!` instructions | own | |

## Fast inverse DCT

`src/simd/{aarch64,x86_64}/idct_fast.rs`

| Technique | Source | Use |
| --- | --- | --- |
| The transform in 16-bit words | libjpeg-turbo, `jidctfst-neon.c`, `jidctfst-sse2.asm` | port |
| Multipliers made from the quantization table | libjpeg-turbo, `jddctmgr.c` | port |
| A form for blocks with coefficients in the first four rows and columns | AzHicham | idea |
| Two rows of samples stored from one register | own | |

## Inverse DCT at reduced scales

`src/simd/{aarch64,x86_64,wasm32}/idct_scaled.rs`

| Technique | Source | Use |
| --- | --- | --- |
| 4x4 and 2x2 transforms | libjpeg-turbo, `jidctred-neon.c`, `jidctred-sse2.asm` | port |
| The AVX2 form of the 4x4 transform | own | |

## Forward DCT and quantizer

`src/simd/x86_64/avx2_encode_blocks.rs`, `src/simd/x86_64/avx2_encode_single.rs`,
`src/simd/x86_64/avx2_encode_float.rs`, `src/simd/aarch64/{fdct,mod}.rs`,
`src/simd/wasm32/{fdct,mod}.rs`, `src/encode/pipeline_impl/block_dct.rs`,
`src/encode/pipeline_impl/quant_divisors.rs`

| Technique | Source | Use |
| --- | --- | --- |
| The accurate transform | libjpeg-turbo, `jfdctint-sse2.asm`, `jfdctint-neon.c` | port |
| The same for one block, with two outputs in each register | libjpeg-turbo, `jfdctint-avx2.asm` | port |
| The fast transform, after Arai, Agui and Nakajima | libjpeg-turbo, `jfdctfst.c`, `jfdctfst-sse2.asm`, `jfdctfst-neon.c` | port |
| Its products without the shift that overflows in the SSE2 code | own | |
| The float transform | libjpeg-turbo, `jfdctflt.c` | port |
| Quantizing by a reciprocal and a scale or a shift | libjpeg-turbo, `jcdctmgr.c`, `jquanti-avx2.asm`, `jquanti-neon.c` | port |
| Reciprocals that are right for divisors of 1 and 2 as well | own | |
| Two blocks in each register, from the samples to the zigzag order | own | |
| One byte shuffle for the coefficients of several blended rows | own | |
| Zigzag rows from both ends of one block in one register | own | |

## AC scans of progressive files

`src/encode/ac_scan.rs`, `src/simd/{x86_64,aarch64}/magnitudes.rs`

| Technique | Source | Use |
| --- | --- | --- |
| Writing the codes down while they are counted, so that the second pass does not read coefficients | fastlibjpeg (baseline files with optimized tables), jpegli, Bun | idea |
| Bit masks of the coefficients that are not zero, are one, or are negative | libjpeg-turbo, `jcphuff-sse2.asm`, `jcphuff-neon.c` | idea |
| A later scan that walks over its new coefficients only and counts the correction bits between two of them in the mask | own | |
| The loops compiled again for BMI1, BMI2, LZCNT, and POPCNT | own, as for the decoder above | |

## Encoder on Arm

`src/encode/huffman_batch.rs`, `src/simd/aarch64/huffman_batch.rs`,
`src/simd/aarch64/color_encode.rs`, `src/encode/pipeline_impl/batched.rs`

| Technique | Source | Use |
| --- | --- | --- |
| A bitmap of the coefficients that are not zero | libjpeg-turbo, `jchuff-neon.c` | idea |
| Coding many blocks from one list of places | own | |
| Colour conversion with green taken out of all three sums | own | |
| Quantization by one doubling multiplication | own | |

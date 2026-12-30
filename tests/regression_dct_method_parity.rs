//! Issue #330: `DctMethod::IsFast` produced output both lower quality *and*
//! larger than C's `-dct fast`. Also the measurement behind #319 / P4-44.
//!
//! The fused SIMD extract+FDCT+quantize kernels had the **islow** transform
//! alone. `ifast` and `float` come with divisor tables scaled for their own
//! transforms, so feeding islow coefficients to those divisors mis-scaled every
//! output by the AA&N factor. Several call sites guarded against this
//! (`encode_single_block`, `encode_downsampled_chroma_block`) and several did
//! not — `encode_mcu_{444,422,420}_x86_64`, `encode_mcu_420_half_chroma`,
//! `fdct_quantize_block`, `fdct_quantize_chroma_h2v1`, and the AVX2 4:2:0 row
//! path — so the defect appeared only where a SIMD shortcut existed.
//!
//! That is why the symptom looked selective: grayscale and the 4-factor
//! subsamplings (which take generic paths) matched C, while 4:4:4, 4:2:2 and
//! 4:2:0 did not. Since #603 there is one place that chooses a transform, its
//! vector kernels and its divisors together, `BlockDct::new` in
//! `src/encode/pipeline_impl/block_dct.rs`. Every path for 8-bit samples uses
//! it, or asks for the method by name as `BatchedScan::new` does.
//!
//! # What each DCT method guarantees
//!
//! - `IsLow` — byte-identical to `cjpeg -dct int`.
//! - `IsFast` — byte-identical to `cjpeg -dct fast`, apart from blocks that
//!   overflow in the SSE2 code of libjpeg-turbo (P4-369).
//! - `Float` — *not* byte-identical. It matches C's quality and size but
//!   differs in the low bits from floating-point operation ordering; see
//!   `float_is_pixel_equivalent_to_cjpeg` for the measured bound.

mod helpers;

use libjpeg_turbo_rs::encode::pipeline::{compress_with_params, CompressParams};
use libjpeg_turbo_rs::{
    decompress_to, read_coefficients, DctMethod, Encoder, PixelFormat, Subsampling,
};

fn pixels(width: usize, height: usize, channels: usize) -> Vec<u8> {
    let mut buffer: Vec<u8> = vec![0u8; width * height * channels];
    let mut rng_state: u32 = 0x1234_5678;
    for y in 0..height {
        for x in 0..width {
            rng_state = rng_state
                .wrapping_mul(1_664_525)
                .wrapping_add(1_013_904_223);
            let noise: i32 = ((rng_state >> 24) as i32 & 0x1f) - 16;
            let offset: usize = (y * width + x) * channels;
            for channel in 0..channels {
                let base: i32 = match channel {
                    0 => (x * 255 / width.max(1)) as i32,
                    1 => (y * 255 / height.max(1)) as i32,
                    _ => ((x ^ y) & 0xff) as i32,
                };
                buffer[offset + channel] = (base + noise).clamp(0, 255) as u8;
            }
        }
    }
    buffer
}

const SUBSAMPLINGS: &[(Subsampling, &str)] = &[
    (Subsampling::S444, "1x1"),
    (Subsampling::S422, "2x1"),
    (Subsampling::S420, "2x2"),
    (Subsampling::S440, "1x2"),
    (Subsampling::S441, "1x4"),
    (Subsampling::S411, "4x1"),
    (Subsampling::S410, "4x2"),
    (Subsampling::S24, "2x4"),
];

fn encode(
    raw: &[u8],
    width: usize,
    height: usize,
    format: PixelFormat,
    quality: u8,
    subsampling: Subsampling,
    dct_method: DctMethod,
) -> Vec<u8> {
    compress_with_params(
        &CompressParams::new(raw, width, height, format, quality, subsampling)
            .dct_method(dct_method),
    )
    .unwrap_or_else(|error| panic!("{dct_method:?} encode failed: {error:?}"))
}

/// `int` and `fast` must both be byte-identical to C. The subsampling axis
/// matters because the bug only appeared where a SIMD shortcut existed.
#[test]
fn issue_330_int_and_fast_match_cjpeg_byte_for_byte() {
    let cjpeg = require_c_tool!("cjpeg");

    let geometries: &[(usize, usize)] = &[(64, 48), (17, 17), (32, 2), (48, 48), (16, 16)];
    // q100 and 16x16 are here on purpose: those are the exact cases #319
    // reported diverging between x86_64 and aarch64 for `ifast` and `float`.
    let qualities: &[u8] = &[25, 75, 95, 100];
    let methods: &[(DctMethod, &str)] = &[(DctMethod::IsLow, "int"), (DctMethod::IsFast, "fast")];

    let mut failures: Vec<String> = Vec::new();

    for &(dct_method, dct_name) in methods {
        for &grayscale in &[false, true] {
            let channels: usize = if grayscale { 1 } else { 3 };
            let format: PixelFormat = if grayscale {
                PixelFormat::Grayscale
            } else {
                PixelFormat::Rgb
            };
            for &(subsampling, sample) in SUBSAMPLINGS {
                if grayscale && sample != "1x1" {
                    continue;
                }
                for &(width, height) in geometries {
                    for &quality in qualities {
                        let raw: Vec<u8> = pixels(width, height, channels);
                        let rust: Vec<u8> = encode(
                            &raw,
                            width,
                            height,
                            format,
                            quality,
                            subsampling,
                            dct_method,
                        );

                        let magic: &str = if grayscale { "P5" } else { "P6" };
                        let mut pnm: Vec<u8> =
                            format!("{magic}\n{width} {height}\n255\n").into_bytes();
                        pnm.extend_from_slice(&raw);
                        let quality_arg: String = quality.to_string();
                        let mut args: Vec<&str> =
                            vec!["-quality", &quality_arg, "-dct", dct_name, "-baseline"];
                        if grayscale {
                            args.push("-grayscale");
                        } else {
                            args.push("-sample");
                            args.push(sample);
                        }
                        let c: Vec<u8> = helpers::encode_with_c_cjpeg(
                            &cjpeg,
                            &pnm,
                            &args,
                            &format!("i330_{dct_name}_{width}x{height}_{sample}"),
                        );

                        if rust != c {
                            failures.push(format!(
                                "  -dct {dct_name} {width}x{height} {sample} q{quality} \
                                 gray={grayscale}: rust={} c={}",
                                rust.len(),
                                c.len()
                            ));
                        }
                    }
                }
            }
        }
    }

    assert!(
        failures.is_empty(),
        "{} of the swept cases diverged from cjpeg (issue #330):\n{}",
        failures.len(),
        failures
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// The ways to code a picture and `cjpeg`'s switches for them. Each has a path
/// of its own that turns planes into blocks.
const MODES: [(&str, &[&str]); 4] = [
    ("sequential", &[]),
    ("optimized", &["-optimize"]),
    ("progressive", &["-progressive"]),
    ("arithmetic", &["-arithmetic"]),
];

fn encoder<'a>(raw: &'a [u8], width: usize, height: usize, mode: &str) -> Encoder<'a> {
    in_mode(Encoder::new(raw, width, height, PixelFormat::Rgb), mode)
}

fn in_mode<'a>(encoder: Encoder<'a>, mode: &str) -> Encoder<'a> {
    match mode {
        "sequential" => encoder,
        "optimized" => encoder.optimize_huffman(true),
        "progressive" => encoder.progressive(true),
        "arithmetic" => encoder.arithmetic(true),
        "smoothed" => encoder.smoothing_factor(50),
        _ => panic!("no such mode: {mode}"),
    }
}

/// `djpeg -strict` ends with an error where `djpeg` only warns.
fn assert_strict_djpeg_reads(djpeg: &std::path::Path, jpeg: &[u8], name: &str) {
    let file = helpers::TempFile::new(&format!("{name}.jpg"));
    file.write_bytes(jpeg);
    let output = std::process::Command::new(djpeg)
        .args(["-strict", "-ppm"])
        .arg(file.path())
        .output()
        .expect("djpeg starts");
    assert!(
        output.status.success() && output.stderr.is_empty(),
        "{name}: djpeg: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// #603: the transforms in every coding mode, with pictures whose last blocks
/// and last MCUs are not whole in either direction.
#[test]
fn issue_603_int_and_fast_match_cjpeg_in_every_mode() {
    let cjpeg = require_c_tool!("cjpeg");
    for (width, height) in [(131, 37), (66, 70)] {
        let raw: Vec<u8> = pixels(width, height, 3);
        let ppm: Vec<u8> = helpers::build_ppm(&raw, width, height);
        for (mode, switches) in MODES {
            for &(subsampling, sample) in SUBSAMPLINGS {
                for (dct_method, dct_name) in
                    [(DctMethod::IsLow, "int"), (DctMethod::IsFast, "fast")]
                {
                    let name = format!("i603_{mode}_{dct_name}_{width}x{height}_{sample}");
                    let ours: Vec<u8> = encoder(&raw, width, height, mode)
                        .quality(92)
                        .subsampling(subsampling)
                        .dct_method(dct_method)
                        .encode()
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let mut args: Vec<&str> =
                        vec!["-quality", "92", "-sample", sample, "-dct", dct_name];
                    args.extend(switches);
                    let theirs: Vec<u8> = helpers::encode_with_c_cjpeg(&cjpeg, &ppm, &args, &name);
                    helpers::assert_bytes_identical(&ours, &theirs, &name);
                }
            }
        }
    }
}

/// P4-349: `cjpeg` keeps a step's divisor in 16 bits. With the accurate
/// transform it is eight times the step, so 8,193 becomes 8, as in C, and a
/// multiple of 8,192 becomes 0. C divides by 1 then and writes coefficients
/// that have no Huffman code: `cjpeg` 3.2.0 leaves a broken file, or refuses
/// with `-optimize` and `-progressive`. Here they are 0, what the quotient by
/// such a step is, and every mode writes a sound file.
#[test]
fn p4_349_steps_that_are_multiples_of_8192_leave_no_coefficients() {
    // The coefficients of 0 are for every target, also for those without tools.
    let cjpeg = helpers::optional_c_tool("cjpeg");
    let djpeg = helpers::optional_c_tool("djpeg");
    let (width, height) = (67, 45);
    // Black and white blocks: the largest coefficients there are.
    let raw: Vec<u8> = (0..width * height * 3)
        .map(|i| {
            let (x, y) = (i / 3 % width, i / 3 / width);
            if (x / 8 + y / 8) % 2 == 0 {
                0
            } else {
                255
            }
        })
        .collect();
    let with_step = |step: u16, mode: &str| -> Vec<u8> {
        encoder(&raw, width, height, mode)
            .subsampling(Subsampling::S444)
            .quant_table(0, [step; 64])
            .quant_table(1, [step; 64])
            .encode()
            .unwrap_or_else(|error| panic!("{mode}, step {step}: {error}"))
    };

    for (mode, switches) in MODES {
        for step in [8_192, 16_384, 24_576] {
            let name = format!("p4_349_{mode}_{step}");
            let jpeg: Vec<u8> = with_step(step, mode);
            let coefficients = read_coefficients(&jpeg).expect("our own file");
            for component in &coefficients.components {
                assert!(
                    component.blocks.iter().all(|block| *block == [0; 64]),
                    "{name}: a coefficient is not 0"
                );
            }
            if let Some(djpeg) = &djpeg {
                assert_strict_djpeg_reads(djpeg, &jpeg, &name);
            }
        }

        let Some(cjpeg) = &cjpeg else {
            continue;
        };
        // The neighbours of 8,192 have the divisors 65,528 and, wrapped, 8, and
        // give C's file.
        for step in [8_191, 8_193] {
            let name = format!("p4_349_{mode}_{step}");
            let table = helpers::TempFile::new(&format!("{name}.txt"));
            table.write_bytes(format!("{step} ").repeat(64).as_bytes());
            let table: &str = table.path().to_str().expect("a path in UTF-8");
            let mut args: Vec<&str> = vec!["-qtables", table, "-sample", "1x1"];
            args.extend(switches);
            let ppm: Vec<u8> = helpers::build_ppm(&raw, width, height);
            let theirs: Vec<u8> = helpers::encode_with_c_cjpeg(cjpeg, &ppm, &args, &name);
            // One table for all components is what `cjpeg` makes of one table.
            let ours = read_coefficients(&with_step(step, mode)).expect("our own file");
            let theirs = read_coefficients(&theirs).expect("the file of cjpeg");
            for (ours, theirs) in ours.components.iter().zip(&theirs.components) {
                assert!(ours.blocks == theirs.blocks, "{name}: not C's coefficients");
            }
        }
    }
}

/// A step above 255 takes 16 bits, which a baseline frame (SOF0) must not have.
/// Files with optimized tables and smoothed ones declared one all the same
/// (P4-370), and `djpeg` does not say so, hence the comparison with all of what
/// `cjpeg` writes.
#[test]
fn steps_above_255_give_the_file_of_cjpeg_in_every_mode() {
    let cjpeg = require_c_tool!("cjpeg");
    let (width, height) = (67, 45);
    for (channels, luma, chroma) in [(1, 300, 99), (1, 99, 300), (3, 300, 99), (3, 99, 300)] {
        let table = helpers::TempFile::new("steps_above_255.txt");
        let steps: [String; 2] = [luma, chroma].map(|step| format!("{step} ").repeat(64));
        table.write_bytes(steps.concat().as_bytes());
        let table: &str = table.path().to_str().expect("a path in UTF-8");
        let raw: Vec<u8> = pixels(width, height, channels);
        let (picture, format) = if channels == 1 {
            (
                helpers::build_pgm(&raw, width, height),
                PixelFormat::Grayscale,
            )
        } else {
            (helpers::build_ppm(&raw, width, height), PixelFormat::Rgb)
        };
        let smoothed: (&str, &[&str]) = ("smoothed", &["-smooth", "50"]);
        for (mode, switches) in MODES.into_iter().chain([smoothed]) {
            let name = format!("steps_above_255_{mode}_{channels}_{luma}_{chroma}");
            let mut args: Vec<&str> = vec!["-qtables", table, "-sample", "1x1"];
            args.extend(switches);
            let theirs: Vec<u8> = helpers::encode_with_c_cjpeg(&cjpeg, &picture, &args, &name);
            let ours: Vec<u8> = in_mode(Encoder::new(&raw, width, height, format), mode)
                .subsampling(Subsampling::S444)
                .quant_table(0, [luma; 64])
                .quant_table(1, [chroma; 64])
                .encode()
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            helpers::assert_bytes_identical(&ours, &theirs, &name);
        }
    }
}

/// P4-349: a JPEG file must not have a quantization step of 0, but a caller can
/// ask for one. The reciprocal that follows the float transform was infinite
/// then: a build with overflow checks panicked, and in others the coefficient
/// depended on the machine. It is 0 now, as after the accurate transform, and
/// the coefficients with other steps are not touched.
#[test]
fn p4_349_a_step_of_0_leaves_no_coefficient() {
    let djpeg = helpers::optional_c_tool("djpeg");
    let (width, height) = (67, 45);
    let raw: Vec<u8> = pixels(width, height, 3);
    let blocks_with = |table: [u16; 64], dct_method: DctMethod, mode: &str| {
        let jpeg: Vec<u8> = encoder(&raw, width, height, mode)
            .dct_method(dct_method)
            .quant_table(0, table)
            .quant_table(1, table)
            .encode()
            .unwrap_or_else(|error| panic!("{mode}, {dct_method:?}: {error}"));
        if let Some(djpeg) = &djpeg {
            assert_strict_djpeg_reads(djpeg, &jpeg, &format!("p4_349_{mode}_{dct_method:?}"));
        }
        let components = read_coefficients(&jpeg).expect("our own file").components;
        components
            .into_iter()
            .flat_map(|component| component.blocks)
            .collect::<Vec<[i16; 64]>>()
    };
    // The first and the last place are the same in zigzag order.
    let mut without_ends: [u16; 64] = [3; 64];
    without_ends[0] = 0;
    without_ends[63] = 0;
    for dct_method in [DctMethod::IsLow, DctMethod::Float] {
        for (mode, _) in MODES {
            let name = format!("{mode}, {dct_method:?}");
            for block in blocks_with([0; 64], dct_method, mode) {
                assert_eq!(block, [0; 64], "{name}: all steps 0");
            }
            let whole = blocks_with([3; 64], dct_method, mode);
            let without = blocks_with(without_ends, dct_method, mode);
            assert_eq!(whole.len(), without.len(), "{name}");
            for (whole, without) in whole.iter().zip(&without) {
                assert_eq!((without[0], without[63]), (0, 0), "{name}: step 0");
                assert_eq!(whole[1..63], without[1..63], "{name}: step 3");
            }
        }
    }
}

/// P4-369: libjpeg-turbo's SSE2 code for the fast transform shifts words to the
/// left before it multiplies them, which overflows from 8,192 on. Of the 16,384
/// blocks here it breaks 20, and their samples are off by up to 255. All
/// kernels here give what C's scalar code gives, which `JSIMD_FORCENONE=1`
/// selects.
#[test]
fn p4_369_fast_transform_does_not_overflow_in_black_and_white_blocks() {
    let cjpeg = require_c_tool!("cjpeg");
    let side: usize = 1024;
    // The sign of a sample is the product of its row's and its column's, and
    // every block has signs of its own.
    let is_white = |signs: usize, place: usize| signs >> (place % 8) & 1 == 1;
    let samples: Vec<u8> = (0..side * side)
        .map(|index| {
            let (y, x) = (index / side, index % side);
            if is_white(y / 8, y) == is_white(x / 8, x) {
                255
            } else {
                0
            }
        })
        .collect();
    let picture = helpers::TempFile::new("p4_369.pgm");
    picture.write_bytes(&helpers::build_pgm(&samples, side, side));
    for quality in [75, 100] {
        let output = std::process::Command::new(&cjpeg)
            .args(["-dct", "fast", "-quality", &quality.to_string()])
            .arg(picture.path())
            .env("JSIMD_FORCENONE", "1")
            .output()
            .expect("cjpeg starts");
        assert!(output.status.success(), "cjpeg at quality {quality}");
        let ours = Encoder::new(&samples, side, side, PixelFormat::Grayscale)
            .quality(quality)
            .dct_method(DctMethod::IsFast)
            .encode()
            .expect("our encoder");
        let label = format!("p4_369_q{quality}");
        helpers::assert_bytes_identical(&ours, &output.stdout, &label);
    }
}

/// The defining symptom of #330: `fast` was *simultaneously* worse and bigger.
///
/// Upstream's AA&N transform costs almost nothing in quality, so `fast` should
/// sit within a hair of `int` on both axes. Before the fix ours had 2.5x the
/// error and a 22% larger file — which no tradeoff explains, and which a
/// byte-comparison test alone would report without making the severity clear.
#[test]
fn issue_330_fast_is_not_worse_and_bigger_than_int() {
    let (width, height) = (64usize, 48usize);
    let raw: Vec<u8> = pixels(width, height, 3);

    let mean_error = |encoded: &[u8]| -> f64 {
        let decoded = decompress_to(encoded, PixelFormat::Rgb).expect("decode");
        let total: u64 = decoded
            .data
            .iter()
            .zip(raw.iter())
            .map(|(a, b)| (*a as i32 - *b as i32).unsigned_abs() as u64)
            .sum();
        total as f64 / raw.len() as f64
    };

    let int_jpeg: Vec<u8> = encode(
        &raw,
        width,
        height,
        PixelFormat::Rgb,
        75,
        Subsampling::S420,
        DctMethod::IsLow,
    );
    for dct_method in [DctMethod::IsFast, DctMethod::Float] {
        let jpeg: Vec<u8> = encode(
            &raw,
            width,
            height,
            PixelFormat::Rgb,
            75,
            Subsampling::S420,
            dct_method,
        );
        let (error, int_error) = (mean_error(&jpeg), mean_error(&int_jpeg));
        // Generous bounds: the point is to catch a scaling defect (2.5x error,
        // +22% size), not to pin exact rounding.
        assert!(
            error < int_error * 1.25,
            "{dct_method:?}: mean error {error:.3} is far worse than int's \
             {int_error:.3} — the divisors are mis-scaled"
        );
        assert!(
            jpeg.len() < int_jpeg.len() * 5 / 4,
            "{dct_method:?}: {} bytes vs int's {} — the divisors are mis-scaled",
            jpeg.len(),
            int_jpeg.len()
        );
    }
}

/// #319 asked whether the aarch64 backend matches `cjpeg` the way x86_64 does.
/// Every test in this file is unguarded, so the `Test (linux-aarch64 NEON)` CI
/// leg answers that on each run — but only for the input orders the sweep above
/// uses, and #319's divergences were all **BGR** at 16x16 q100.
///
/// A channel order that reaches a different SIMD colour-conversion kernel is
/// exactly where a backend difference would hide. cjpeg has no BGR input, so
/// the reference is its RGB encode of the same pixels in the order it reads.
#[test]
fn issue_319_bgr_input_matches_cjpeg_on_every_backend() {
    let cjpeg = require_c_tool!("cjpeg");

    let mut failures: Vec<String> = Vec::new();
    let mut compared: usize = 0;
    for &(width, height) in &[(16usize, 16usize), (17, 17), (64, 48)] {
        let rgb: Vec<u8> = pixels(width, height, 3);
        let bgr: Vec<u8> = rgb
            .chunks_exact(3)
            .flat_map(|pixel| [pixel[2], pixel[1], pixel[0]])
            .collect();

        for &(subsampling, sample) in SUBSAMPLINGS {
            for &quality in &[75u8, 100] {
                for &(dct_method, dct_name) in
                    &[(DctMethod::IsLow, "int"), (DctMethod::IsFast, "fast")]
                {
                    let ours: Vec<u8> = encode(
                        &bgr,
                        width,
                        height,
                        PixelFormat::Bgr,
                        quality,
                        subsampling,
                        dct_method,
                    );

                    let mut ppm: Vec<u8> = format!("P6\n{width} {height}\n255\n").into_bytes();
                    ppm.extend_from_slice(&rgb);
                    let quality_arg: String = quality.to_string();
                    let theirs: Vec<u8> = helpers::encode_with_c_cjpeg(
                        &cjpeg,
                        &ppm,
                        &[
                            "-quality",
                            &quality_arg,
                            "-dct",
                            dct_name,
                            "-baseline",
                            "-sample",
                            sample,
                        ],
                        &format!("i319_bgr_{dct_name}_{width}x{height}_{sample}"),
                    );

                    compared += 1;
                    if ours != theirs {
                        failures.push(format!(
                            "  BGR -dct {dct_name} {width}x{height} {sample} q{quality}: \
                             ours={} c={}",
                            ours.len(),
                            theirs.len()
                        ));
                    }
                }
            }
        }
    }

    assert_eq!(
        compared,
        3 * SUBSAMPLINGS.len() * 2 * 2,
        "the sweep must compare every case; a short run reads as a pass"
    );
    assert!(
        failures.is_empty(),
        "{} BGR cases diverged from cjpeg — on aarch64 that is #319's open \
         question, on x86_64 it is a regression:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// `float` is deliberately *not* claimed byte-exact. This pins the guarantee
/// that is actually made, so the claim in the module docs stays honest.
#[test]
fn float_is_pixel_equivalent_to_cjpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    let (width, height) = (64usize, 48usize);
    let raw: Vec<u8> = pixels(width, height, 3);

    let rust: Vec<u8> = encode(
        &raw,
        width,
        height,
        PixelFormat::Rgb,
        75,
        Subsampling::S420,
        DctMethod::Float,
    );
    let mut pnm: Vec<u8> = format!("P6\n{width} {height}\n255\n").into_bytes();
    pnm.extend_from_slice(&raw);
    let c: Vec<u8> = helpers::encode_with_c_cjpeg(
        &cjpeg,
        &pnm,
        &[
            "-quality",
            "75",
            "-dct",
            "float",
            "-baseline",
            "-sample",
            "2x2",
        ],
        "i330_float",
    );

    let rust_decoded = decompress_to(&rust, PixelFormat::Rgb).expect("decode rust");
    let c_decoded = decompress_to(&c, PixelFormat::Rgb).expect("decode c");
    let max_difference: i32 = rust_decoded
        .data
        .iter()
        .zip(c_decoded.data.iter())
        .map(|(a, b)| (*a as i32 - *b as i32).abs())
        .max()
        .unwrap_or(0);

    // Measured 7 on this fixture; the bound is that plus margin. If this ever
    // reaches islow-like divergence it is a real defect, not float ordering.
    assert!(
        max_difference <= 12,
        "float diverged from cjpeg by {max_difference} per sample — that is \
         beyond floating-point ordering and indicates a real defect"
    );
}

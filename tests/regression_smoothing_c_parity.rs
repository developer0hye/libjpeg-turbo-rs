//! P4-372: `Encoder::smoothing_factor` with YCbCr files.
//!
//! As soon as C smooths one component it prepares all of them with
//! `pre_process_context` (`jcprepct.c`), which repeats the last line of the
//! picture down to the end of the last MCU row. The encoder repeated the last
//! group of lines for the chroma planes, which is right without smoothing only.
//! And C smooths every component of full size (`jinit_downsampler`,
//! `jcsample.c`), so the chroma of 4:4:4 too.

mod helpers;

use libjpeg_turbo_rs::{Encoder, PixelFormat, Subsampling};

const SAMPLINGS: [(Subsampling, &str); 8] = [
    (Subsampling::S444, "1x1"),
    (Subsampling::S422, "2x1"),
    (Subsampling::S420, "2x2"),
    (Subsampling::S440, "1x2"),
    (Subsampling::S411, "4x1"),
    (Subsampling::S441, "1x4"),
    (Subsampling::S410, "4x2"),
    (Subsampling::S24, "2x4"),
];

/// Most heights end inside an MCU row, and there behind every number of lines
/// that a group of two or four can have. A height of whole MCU rows and one of
/// a single line need no group.
const SIZES: [(usize, usize); 11] = [
    (1, 1),
    (16, 2),
    (17, 3),
    (8, 8),
    (9, 10),
    (33, 12),
    (45, 22),
    (13, 31),
    (64, 32),
    (31, 33),
    (100, 40),
];

/// Neighbouring samples differ in every component, down to the last line.
fn noise(width: usize, height: usize) -> Vec<u8> {
    let mut state: u32 = 0x1234_5678;
    (0..width * height * 3)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect()
}

#[test]
fn p4_372_smoothed_ycbcr_files_are_those_of_cjpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    // `cjpeg -smooth` with standard and with optimized Huffman tables.
    let settings: [(u8, bool); 2] = [(40, true), (100, false)];
    let mut different: Vec<String> = Vec::new();
    for (width, height) in SIZES {
        let pixels: Vec<u8> = noise(width, height);
        let ppm: Vec<u8> = helpers::build_ppm(&pixels, width, height);
        for (subsampling, sample) in SAMPLINGS {
            for (smoothing, optimize) in settings {
                let name = format!("p4_372_{width}x{height}_{sample}_smooth{smoothing}");
                let factor: String = smoothing.to_string();
                let mut args: Vec<&str> = vec!["-sample", sample, "-smooth", &factor];
                if optimize {
                    args.push("-optimize");
                }
                let theirs: Vec<u8> = helpers::encode_with_c_cjpeg(&cjpeg, &ppm, &args, &name);
                let encoder = || {
                    Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                        .smoothing_factor(smoothing)
                        .optimize_huffman(optimize)
                };
                // Explicit factors take another way through the encoder.
                let factors = vec![subsampling.sampling_factors(), (1, 1), (1, 1)];
                for (form, encoder) in [
                    ("subsampling", encoder().subsampling(subsampling)),
                    ("sampling_factors", encoder().sampling_factors(factors)),
                ] {
                    let ours: Vec<u8> = encoder
                        .encode()
                        .unwrap_or_else(|error| panic!("{name}, {form}: {error}"));
                    if ours != theirs {
                        different.push(format!("{name}, {form}"));
                    }
                }
            }
        }
    }
    assert!(
        different.is_empty(),
        "{} of {} files differ from those of cjpeg:\n{}",
        different.len(),
        2 * SIZES.len() * SAMPLINGS.len() * settings.len(),
        different.join("\n")
    );
}

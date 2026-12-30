//! Cross-validation: encoder output comparison vs C cjpeg.
//!
//! Gaps addressed:
//! - No tests previously compared Rust encoder output against C cjpeg
//! - Tests quality levels, subsamplings, optimize, progressive, and grayscale
//!
//! Methodology: Characterization testing — encode same pixels with both Rust
//! and C cjpeg, compare JPEG bytes. If not byte-identical, decode both and
//! compare pixels. Measured max_diff=0 (byte-identical on all tested combos).
//!
//! All tests gracefully skip if cjpeg/djpeg are not found.

mod helpers;

use libjpeg_turbo_rs::{compress, decompress_to, Encoder, PixelFormat, Subsampling};

// ===========================================================================
// Helpers
// ===========================================================================

/// Encode pixels with C cjpeg via PPM input.
fn encode_with_c_cjpeg_ppm(
    cjpeg: &std::path::Path,
    pixels: &[u8],
    width: usize,
    height: usize,
    args: &[&str],
    label: &str,
) -> Vec<u8> {
    let ppm: Vec<u8> = helpers::build_ppm(pixels, width, height);
    helpers::encode_with_c_cjpeg(cjpeg, &ppm, args, label)
}

/// Compare two JPEGs: byte-identical check first, then pixel-level fallback.
/// Measured max_diff=0 across all quality/subsampling combos (2026-04-16).
fn assert_encoder_output_matches(rust_jpeg: &[u8], c_jpeg: &[u8], label: &str) {
    if rust_jpeg == c_jpeg {
        eprintln!("{}: BYTE-IDENTICAL ({} bytes)", label, rust_jpeg.len());
        return;
    }

    eprintln!(
        "{}: byte diff (rust={} bytes, c={} bytes), checking pixels...",
        label,
        rust_jpeg.len(),
        c_jpeg.len()
    );

    // Decode both with Rust decoder and compare pixels
    let rust_img = decompress_to(rust_jpeg, PixelFormat::Rgb)
        .unwrap_or_else(|e| panic!("{}: decode Rust JPEG failed: {:?}", label, e));
    let c_img = decompress_to(c_jpeg, PixelFormat::Rgb)
        .unwrap_or_else(|e| panic!("{}: decode C JPEG failed: {:?}", label, e));

    assert_eq!(rust_img.width, c_img.width, "{}: width", label);
    assert_eq!(rust_img.height, c_img.height, "{}: height", label);

    let max_diff: u8 = helpers::pixel_max_diff(&rust_img.data, &c_img.data);
    // Measured max_diff=0 across all tested combos. Tolerance 1 for rounding margin.
    assert!(
        max_diff <= 1,
        "{}: encoder pixel max_diff={}, exceeds measured tolerance of 1",
        label,
        max_diff
    );
    eprintln!("{}: pixel max_diff={} (tolerance ≤1)", label, max_diff);
}

// ===========================================================================
// Byte-identical encoder comparison: quality x subsampling
// ===========================================================================

#[test]
fn c_xval_encoder_binary_quality_subsamp() {
    let cjpeg = require_c_tool!("cjpeg");

    let w: usize = 48;
    let h: usize = 48;
    let pixels: Vec<u8> = helpers::generate_gradient(w, h);

    let qualities: &[u8] = &[25, 50, 75, 90, 95, 100];
    let subsamplings: &[(Subsampling, &str, &str)] = &[
        (Subsampling::S444, "444", "1x1"),
        (Subsampling::S422, "422", "2x1"),
        (Subsampling::S420, "420", "2x2"),
    ];

    for &quality in qualities {
        for &(subsamp, sname, cjpeg_samp) in subsamplings {
            let label: String = format!("enc_q{}_{}", quality, sname);

            let rust_jpeg: Vec<u8> = compress(&pixels, w, h, PixelFormat::Rgb, quality, subsamp)
                .unwrap_or_else(|e| panic!("{}: Rust compress failed: {:?}", label, e));

            let q_arg: String = format!("{}", quality);
            let c_jpeg: Vec<u8> = encode_with_c_cjpeg_ppm(
                &cjpeg,
                &pixels,
                w,
                h,
                &["-quality", &q_arg, "-sample", cjpeg_samp, "-baseline"],
                &label,
            );

            assert_encoder_output_matches(&rust_jpeg, &c_jpeg, &label);
        }
    }
}

// ===========================================================================
// Byte-identical encoder comparison: geometry x subsampling x restarts
// ===========================================================================

/// Flat areas, slopes, noise and hard edges side by side, so that blocks have
/// from no to 63 AC coefficients and runs of up to 62 zeros.
fn textured(width: usize, height: usize) -> Vec<u8> {
    let mut state: u32 = 0x2545_F491;
    let mut pixels: Vec<u8> = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise: usize = (state >> 24) as usize;
            let pixel: [usize; 3] = match (x / 11 + y / 9) % 4 {
                0 => [200, 30, 90],
                1 => [5 * x, 7 * y, x + y],
                2 => [noise, noise ^ 0x5A, 255 - noise],
                _ if (x + y) % 2 == 0 => [255, 255, 0],
                _ => [0, 0, 255],
            };
            pixels.extend(pixel.map(|value| value as u8));
        }
    }
    pixels
}

/// Every way in which an image can end inside an MCU, for every subsampling,
/// with restart intervals that end inside a row of MCUs and behind it.
#[test]
fn c_xval_encoder_binary_geometry() {
    let cjpeg = require_c_tool!("cjpeg");

    let subsamplings: [(Subsampling, &str); 8] = [
        (Subsampling::S444, "1x1"),
        (Subsampling::S422, "2x1"),
        (Subsampling::S420, "2x2"),
        (Subsampling::S440, "1x2"),
        (Subsampling::S411, "4x1"),
        (Subsampling::S441, "1x4"),
        (Subsampling::S410, "4x2"),
        (Subsampling::S24, "2x4"),
    ];
    let sizes: [(usize, usize); 9] = [
        (1, 1),
        (8, 8),
        (9, 7),
        (16, 16),
        (17, 15),
        (24, 40),
        (33, 31),
        (41, 57),
        (200, 23),
    ];

    for (width, height) in sizes {
        let pixels: Vec<u8> = textured(width, height);
        for (subsampling, sample) in subsamplings {
            for (quality, restart) in [(90u8, 0u16), (100, 1), (40, 5)] {
                let label: String = format!("{width}x{height}_{sample}_q{quality}_r{restart}");
                let rust_jpeg: Vec<u8> = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                    .quality(quality)
                    .subsampling(subsampling)
                    .restart_blocks(restart)
                    .encode()
                    .unwrap_or_else(|e| panic!("{label}: Rust encode failed: {e:?}"));

                let (quality, interval): (String, String) =
                    (quality.to_string(), format!("{restart}B"));
                let mut args: Vec<&str> =
                    vec!["-baseline", "-quality", &quality, "-sample", sample];
                if restart > 0 {
                    args.extend(["-restart", &interval]);
                }
                let c_jpeg: Vec<u8> =
                    encode_with_c_cjpeg_ppm(&cjpeg, &pixels, width, height, &args, &label);
                helpers::assert_bytes_identical(&rust_jpeg, &c_jpeg, &label);
            }
        }
    }
}

// ===========================================================================
// Encoder with optimize_coding
// ===========================================================================

#[test]
fn c_xval_encoder_binary_optimize() {
    let cjpeg = require_c_tool!("cjpeg");

    let w: usize = 48;
    let h: usize = 48;
    let pixels: Vec<u8> = helpers::generate_gradient(w, h);

    for &(subsamp, sname, cjpeg_samp) in &[
        (Subsampling::S444, "444", "1x1"),
        (Subsampling::S420, "420", "2x2"),
    ] {
        let label: String = format!("enc_opt_{}", sname);

        let rust_jpeg: Vec<u8> =
            libjpeg_turbo_rs::compress_optimized(&pixels, w, h, PixelFormat::Rgb, 90, subsamp)
                .unwrap_or_else(|e| panic!("{}: Rust compress_optimized failed: {:?}", label, e));

        let c_jpeg: Vec<u8> = encode_with_c_cjpeg_ppm(
            &cjpeg,
            &pixels,
            w,
            h,
            &["-quality", "90", "-sample", cjpeg_samp, "-optimize"],
            &label,
        );

        assert_encoder_output_matches(&rust_jpeg, &c_jpeg, &label);
    }
}

// ===========================================================================
// Encoder with progressive
// ===========================================================================

#[test]
fn c_xval_encoder_binary_progressive() {
    let cjpeg = require_c_tool!("cjpeg");

    let w: usize = 48;
    let h: usize = 48;
    let pixels: Vec<u8> = helpers::generate_gradient(w, h);

    for &(subsamp, sname, cjpeg_samp) in &[
        (Subsampling::S444, "444", "1x1"),
        (Subsampling::S420, "420", "2x2"),
    ] {
        let label: String = format!("enc_prog_{}", sname);

        let rust_jpeg: Vec<u8> =
            libjpeg_turbo_rs::compress_progressive(&pixels, w, h, PixelFormat::Rgb, 90, subsamp)
                .unwrap_or_else(|e| panic!("{}: Rust compress_progressive failed: {:?}", label, e));

        let c_jpeg: Vec<u8> = encode_with_c_cjpeg_ppm(
            &cjpeg,
            &pixels,
            w,
            h,
            &["-quality", "90", "-sample", cjpeg_samp, "-progressive"],
            &label,
        );

        assert_encoder_output_matches(&rust_jpeg, &c_jpeg, &label);
    }
}

// ===========================================================================
// Grayscale encoder comparison
// ===========================================================================

#[test]
fn c_xval_encoder_binary_grayscale() {
    let cjpeg = require_c_tool!("cjpeg");

    let w: usize = 48;
    let h: usize = 48;
    let gray_pixels: Vec<u8> = (0..w * h).map(|i| ((i * 255) / (w * h)) as u8).collect();

    for &quality in &[50u8, 90, 100] {
        let label: String = format!("enc_gray_q{}", quality);

        // Rust: encode grayscale
        let rust_jpeg: Vec<u8> =
            libjpeg_turbo_rs::Encoder::new(&gray_pixels, w, h, PixelFormat::Grayscale)
                .quality(quality)
                .encode()
                .unwrap_or_else(|e| panic!("{}: Rust gray encode failed: {:?}", label, e));

        // C: cjpeg with PGM input
        let pgm: Vec<u8> = helpers::build_pgm(&gray_pixels, w, h);
        let q_arg: String = format!("{}", quality);
        let c_jpeg: Vec<u8> =
            helpers::encode_with_c_cjpeg(&cjpeg, &pgm, &["-quality", &q_arg, "-grayscale"], &label);

        assert_encoder_output_matches(&rust_jpeg, &c_jpeg, &label);
    }
}

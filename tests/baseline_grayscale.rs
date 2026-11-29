//! Regression coverage for the single-pass grayscale encoder.
#![cfg(not(target_arch = "wasm32"))]

#[path = "helpers/allocation_bytes.rs"]
mod allocation_bytes;
mod helpers;

use libjpeg_turbo_rs::{Encoder, PixelFormat};

/// Issue #700: the bit writer and JPEG output may allocate, but even one
/// additional full-size sample plane exceeds the budget for this image.
#[test]
fn grayscale_encode_skips_full_image_scratch() {
    let (width, height) = (1025, 1023);
    let pixels = vec![128; width * height];
    let allocated = allocation_bytes::measure_bytes(move || {
        let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Grayscale)
            .encode()
            .expect("encode grayscale");
        std::hint::black_box(jpeg);
    });
    // The bit writer reserves two bytes per pixel. The flat image's encoded
    // output and all fixed overhead together fit well below half a plane.
    let budget = 2 * width * height + width * height / 2;
    assert!(
        allocated <= budget,
        "allocated {allocated} bytes, budget {budget}"
    );
}

/// Issue #700: direct reads must replicate the right and bottom edges, and
/// reset the DC predictor even when a restart falls in the middle of a row.
#[test]
fn grayscale_edges_and_restarts_match_cjpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    for (width, height) in [(1, 1), (17, 8), (8, 17), (17, 17), (32, 24)] {
        let pixels: Vec<u8> = (0..width * height)
            .map(|i| ((i % width) * 13 + (i / width) * 29) as u8)
            .collect();
        let pgm = helpers::build_pgm(&pixels, width, height);
        for interval in [0, 2] {
            let rust = Encoder::new(&pixels, width, height, PixelFormat::Grayscale)
                .quality(85)
                .restart_blocks(interval)
                .encode()
                .expect("encode grayscale");
            let label = format!("gray_{width}x{height}_rst{interval}");
            let reference = helpers::encode_with_c_cjpeg(
                &cjpeg,
                &pgm,
                &["-quality", "85", "-restart", &format!("{interval}B")],
                &label,
            );
            assert_eq!(rust, reference, "{label}");
        }
    }
}

/// Issue #700: preserve DC differences and restart boundaries across runs of
/// identical blocks, including a differing sample in the last row of the first eight-row band.
#[test]
fn grayscale_constant_runs_match_cjpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    let (width, height) = (267, 27);
    let mut pixels: Vec<u8> = (0..width * height)
        .map(|i| match (i / width / 8, i % width / 64) {
            (0, _) => 233,
            (1, 1 | 3) => 17,
            (1, _) => 180,
            _ => 0,
        })
        .collect();
    pixels[7 * width + 102] = 107;
    let pgm = helpers::build_pgm(&pixels, width, height);
    for interval in [0u16, 1, 3, 16, 23] {
        let rust = Encoder::new(&pixels, width, height, PixelFormat::Grayscale)
            .quality(91)
            .restart_blocks(interval)
            .encode()
            .expect("encode grayscale runs");
        let reference = helpers::encode_with_c_cjpeg(
            &cjpeg,
            &pgm,
            &["-quality", "91", "-restart", &format!("{interval}B")],
            &format!("gray_runs_{interval}"),
        );
        assert_eq!(rust, reference, "restart interval {interval}");
    }
}

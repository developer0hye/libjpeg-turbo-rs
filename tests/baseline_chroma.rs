//! Scratch space and edge replication for baseline chroma downsampling.
#![cfg(not(target_arch = "wasm32"))]

#[path = "helpers/allocation_bytes.rs"]
mod allocation_bytes;
mod helpers;

use libjpeg_turbo_rs::{DctMethod, Encoder, PixelFormat, Subsampling};

/// Baseline RGB encoding already reserves two bytes per pixel for the
/// entropy stream. A few padded row groups and the flat image's JPEG fit
/// in half a plane. Repacking both chroma planes block by block would
/// add another two bytes per pixel in cumulative allocation requests.
#[test]
fn chroma_scratch_stays_within_the_row_budget() {
    let (width, height) = (1025, 1023);
    for (sampling, method) in [
        (Subsampling::S420, DctMethod::IsFast),
        (Subsampling::S422, DctMethod::Float),
        (Subsampling::S440, DctMethod::IsLow),
        (Subsampling::S411, DctMethod::IsLow),
        (Subsampling::S441, DctMethod::IsLow),
        (Subsampling::S410, DctMethod::IsLow),
        (Subsampling::S24, DctMethod::IsLow),
    ] {
        let pixels = vec![128; width * height * 3];
        let allocated = allocation_bytes::measure_bytes(move || {
            let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                .subsampling(sampling)
                .dct_method(method)
                .encode()
                .unwrap();
            std::hint::black_box(jpeg);
        });
        let budget = 2 * width * height + width * height / 2;
        assert!(
            allocated <= budget,
            "{sampling:?} {method:?}: allocated {allocated}, budget {budget}"
        );
    }
}

/// Check both a complete and an incomplete last vertical sample group.
/// cjpeg replicates the last downsampled row below the active image.
#[test]
fn chroma_edges_and_restart_boundaries_match_cjpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    for (width, height) in [(1, 1), (49, 18), (63, 35), (65, 36)] {
        let pixels: Vec<u8> = (0..width * height * 3)
            .map(|i| (i * 37 + (i / (width * 3)) * 59 + i / 13) as u8)
            .collect();
        let ppm = helpers::build_ppm(&pixels, width, height);
        for (sampling, sample) in [
            (Subsampling::S420, "2x2"),
            (Subsampling::S422, "2x1"),
            (Subsampling::S440, "1x2"),
            (Subsampling::S411, "4x1"),
            (Subsampling::S441, "1x4"),
            (Subsampling::S410, "4x2"),
            (Subsampling::S24, "2x4"),
        ] {
            for (method, dct) in [(DctMethod::IsLow, "int"), (DctMethod::IsFast, "fast")] {
                let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                    .subsampling(sampling)
                    .quality(85)
                    .restart_blocks(3)
                    .dct_method(method)
                    .encode()
                    .unwrap();
                let label = format!("chroma_{sample}_{dct}_{width}x{height}");
                let reference = helpers::encode_with_c_cjpeg(
                    &cjpeg,
                    &ppm,
                    &[
                        "-quality", "85", "-dct", dct, "-sample", sample, "-restart", "3B",
                    ],
                    &label,
                );
                assert_eq!(jpeg, reference, "{label}");
            }
        }
    }
}

/// Optimized Huffman and arithmetic coding also gather downsampled
/// coefficients. They need full planes, but no heap scratch per block.
#[test]
fn gathering_coefficients_does_not_allocate_per_chroma_block() {
    let (width, height) = (257, 255);
    for (sampling, method, arithmetic) in [
        (Subsampling::S420, DctMethod::IsFast, false),
        (Subsampling::S422, DctMethod::Float, false),
        (Subsampling::S440, DctMethod::IsLow, false),
        (Subsampling::S411, DctMethod::IsLow, true),
        (Subsampling::S410, DctMethod::IsLow, true),
    ] {
        let pixels = vec![141; width * height * 3];
        let (requests, _) = allocation_bytes::measure_totals(move || {
            let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                .subsampling(sampling)
                .dct_method(method)
                .optimize_huffman(!arithmetic)
                .arithmetic(arithmetic)
                .encode()
                .unwrap();
            std::hint::black_box(jpeg);
        });
        // Fewer than 40 requests on the measured host. Even the widest
        // sampling here has 288 chroma blocks, leaving a clear separation.
        assert!(
            requests < 128,
            "{sampling:?} {method:?}, arithmetic={arithmetic}: {requests} requests"
        );
    }
}

#[test]
fn gathered_chroma_matches_cjpeg_at_partial_mcus() {
    let cjpeg = require_c_tool!("cjpeg");
    let (width, height) = (65, 34);
    let pixels: Vec<u8> = (0..width * height * 3)
        .map(|i| (i * 31 + i / 7 + 91 * (i / (width * 3))) as u8)
        .collect();
    let ppm = helpers::build_ppm(&pixels, width, height);
    for (sampling, sample) in [
        (Subsampling::S420, "2x2"),
        (Subsampling::S422, "2x1"),
        (Subsampling::S440, "1x2"),
        (Subsampling::S411, "4x1"),
        (Subsampling::S441, "1x4"),
        (Subsampling::S410, "4x2"),
        (Subsampling::S24, "2x4"),
    ] {
        for (flag, arithmetic, method, dct) in [
            ("-optimize", false, DctMethod::IsLow, "int"),
            ("-optimize", false, DctMethod::IsFast, "fast"),
            ("-arithmetic", true, DctMethod::IsLow, "int"),
        ] {
            let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                .subsampling(sampling)
                .quality(85)
                .dct_method(method)
                .optimize_huffman(!arithmetic)
                .arithmetic(arithmetic)
                .encode()
                .unwrap();
            let label = format!("gather_{sample}_{dct}_{flag}");
            let reference = helpers::encode_with_c_cjpeg(
                &cjpeg,
                &ppm,
                &["-quality", "85", "-dct", dct, "-sample", sample, flag],
                &label,
            );
            assert_eq!(jpeg, reference, "{label}");
        }
    }
}

/// The two-pass encoder holds three padded sample planes and a single
/// set of i16 blocks. One extra plane covers headers, tables and a flat
/// image's entropy data. A two-byte-per-pixel staging buffer exceeds it.
#[test]
fn optimized_huffman_reserves_the_coefficient_grid_once() {
    let (width, height) = (640, 480);
    for (sampling, bytes_per_pixel) in [
        (Subsampling::S420, 7),
        (Subsampling::S444, 10),
        (Subsampling::S440, 8),
        (Subsampling::S410, 7),
    ] {
        let pixels = vec![141; width * height * 3];
        let bytes = allocation_bytes::measure_bytes(move || {
            let jpeg = Encoder::new(&pixels, width, height, PixelFormat::Rgb)
                .subsampling(sampling)
                .optimize_huffman(true)
                .encode()
                .unwrap();
            std::hint::black_box(jpeg);
        });
        let budget = width * height * bytes_per_pixel;
        assert!(
            bytes <= budget,
            "{sampling:?} requested {bytes} bytes, budget {budget}"
        );
    }
}

#[test]
fn tiny_smoothed_image_leaves_room_for_its_first_entropy_block() {
    // Smoothing also uses the two-pass writer. Its standard Huffman
    // tables need more header space than the optimized flat-image ones.
    let jpeg = Encoder::new(&[64, 95, 174], 1, 1, PixelFormat::Rgb)
        .subsampling(Subsampling::S420)
        .smoothing_factor(12)
        .encode()
        .unwrap();
    assert!(jpeg.len() > 512);
    assert!(
        jpeg.capacity() < 2048,
        "unexpected growth to {} bytes",
        jpeg.capacity()
    );
}

//! Cross-validation: all 16 scaling factors vs C djpeg -scale.

mod helpers;

use libjpeg_turbo_rs::api::streaming::StreamingDecoder;
use libjpeg_turbo_rs::{compress, PixelFormat, ScalingFactor, Subsampling};

const QUALITY: u8 = 90;

const ALL_SCALES: &[(u32, u32, &str)] = &[
    (2, 1, "2_1"),
    (15, 8, "15_8"),
    (7, 4, "7_4"),
    (13, 8, "13_8"),
    (3, 2, "3_2"),
    (11, 8, "11_8"),
    (5, 4, "5_4"),
    (9, 8, "9_8"),
    (1, 1, "1_1"),
    (7, 8, "7_8"),
    (3, 4, "3_4"),
    (5, 8, "5_8"),
    (1, 2, "1_2"),
    (3, 8, "3_8"),
    (1, 4, "1_4"),
    (1, 8, "1_8"),
];

fn make_test_jpeg(w: usize, h: usize, subsamp: Subsampling) -> Vec<u8> {
    let pixels: Vec<u8> = helpers::generate_gradient(w, h);
    compress(&pixels, w, h, PixelFormat::Rgb, QUALITY, subsamp).expect("compress")
}

fn decode_scaled_rust(jpeg: &[u8], num: u32, denom: u32) -> (usize, usize, Vec<u8>) {
    let mut decoder = StreamingDecoder::new(jpeg).expect("StreamingDecoder::new");
    decoder.set_scale(ScalingFactor::try_new(num, denom).expect("supported scaling factor"));
    decoder.set_output_format(PixelFormat::Rgb);
    let img = decoder.decode().expect("decode");
    (img.width, img.height, img.data)
}

fn decode_scaled_c(
    djpeg: &std::path::Path,
    jpeg: &[u8],
    num: u32,
    denom: u32,
    label: &str,
) -> (usize, usize, Vec<u8>) {
    let jpeg_file = helpers::TempFile::new(&format!("{label}.jpg"));
    let ppm_file = helpers::TempFile::new(&format!("{label}.ppm"));
    jpeg_file.write_bytes(jpeg);
    let output = std::process::Command::new(djpeg)
        .arg("-scale")
        .arg(format!("{num}/{denom}"))
        .arg("-ppm")
        .arg("-outfile")
        .arg(ppm_file.path())
        .arg(jpeg_file.path())
        .output()
        .unwrap_or_else(|e| panic!("{label}: djpeg failed: {e:?}"));
    assert!(
        output.status.success(),
        "{label}: djpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let ppm_data = std::fs::read(ppm_file.path()).expect("read PPM");
    helpers::parse_ppm(&ppm_data).unwrap_or_else(|| panic!("{label}: parse PPM failed"))
}

#[test]
fn c_xval_extended_scaling_444() {
    let djpeg = require_c_tool!("djpeg");
    let jpeg: Vec<u8> = make_test_jpeg(48, 48, Subsampling::S444);
    for &(num, denom, name) in ALL_SCALES {
        let label = format!("ext_scale_{name}_444_48x48");
        let (rw, rh, rust_rgb) = decode_scaled_rust(&jpeg, num, denom);
        let (cw, ch, c_rgb) = decode_scaled_c(&djpeg, &jpeg, num, denom, &label);
        assert_eq!(rw, cw, "{label}: width");
        assert_eq!(rh, ch, "{label}: height");
        helpers::assert_pixels_identical(&rust_rgb, &c_rgb, rw, rh, 3, &label);
    }
}

#[test]
fn c_xval_extended_scaling_420() {
    let djpeg = require_c_tool!("djpeg");
    let jpeg: Vec<u8> = make_test_jpeg(48, 48, Subsampling::S420);
    for &(num, denom, name) in ALL_SCALES {
        let bs: u32 = (num * 8).div_ceil(denom);
        if !bs.is_multiple_of(2) && bs != 1 {
            continue;
        }
        let label = format!("ext_scale_{name}_420_48x48");
        let (rw, rh, rust_rgb) = decode_scaled_rust(&jpeg, num, denom);
        let (cw, ch, c_rgb) = decode_scaled_c(&djpeg, &jpeg, num, denom, &label);
        assert_eq!(rw, cw, "{label}: width");
        assert_eq!(rh, ch, "{label}: height");
        helpers::assert_pixels_identical(&rust_rgb, &c_rgb, rw, rh, 3, &label);
    }
}

#[test]
fn c_xval_extended_scaling_odd_dimensions() {
    let djpeg = require_c_tool!("djpeg");
    for &(w, h) in &[(35usize, 39usize), (39, 41)] {
        let jpeg: Vec<u8> = make_test_jpeg(w, h, Subsampling::S444);
        for &(num, denom, name) in ALL_SCALES {
            let label = format!("ext_scale_{name}_444_{w}x{h}");
            let (rw, rh, rust_rgb) = decode_scaled_rust(&jpeg, num, denom);
            let (cw, ch, c_rgb) = decode_scaled_c(&djpeg, &jpeg, num, denom, &label);
            assert_eq!(rw, cw, "{label}: width");
            assert_eq!(rh, ch, "{label}: height");
            helpers::assert_pixels_identical(&rust_rgb, &c_rgb, rw, rh, 3, &label);
        }
    }
}

/// Issue #793: sparse and detailed blocks share a scan. Keep the per-component
/// IDCT sizes and DC predictors correct across restarts and partial edge MCUs.
#[test]
fn baseline_rgb_thumbnails_with_restarts_match_djpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    let djpeg = require_c_tool!("djpeg");
    // Large enough to use the scan-local DC + EOB table. The right edge
    // keeps ordinary AC blocks interspersed with the short ones.
    let (width, height) = (641, 513);
    let mut rgb = helpers::generate_gradient(width, height);
    for row in rgb.chunks_exact_mut(width * 3) {
        for pixel in row[..576 * 3].chunks_exact_mut(3) {
            pixel.copy_from_slice(&[31, 123, 204]);
        }
    }
    let ppm = helpers::build_ppm(&rgb, width, height);
    for sampling in ["2x2", "2x1", "1x1"] {
        let label = format!("baseline_thumbnail_{sampling}");
        let jpeg = helpers::encode_with_c_cjpeg(
            &cjpeg,
            &ppm,
            &[
                "-sample",
                sampling,
                "-quality",
                "90",
                "-optimize",
                "-restart",
                "3B",
            ],
            &label,
        );
        for &(num, denom, name) in ALL_SCALES.iter().filter(|&&(n, d, _)| n <= d) {
            let case = format!("{label}_{name}");
            let (rw, rh, rust_rgb) = decode_scaled_rust(&jpeg, num, denom);
            let (cw, ch, c_rgb) = decode_scaled_c(&djpeg, &jpeg, num, denom, &case);
            assert_eq!((rw, rh), (cw, ch), "{case}");
            helpers::assert_pixels_identical(&rust_rgb, &c_rgb, rw, rh, 3, &case);
        }
    }
}

/// Issue #793: a scaled component must fit before a block layout is reused.
/// A 2x decode of 32768² has a 2^32-byte plane, even for grayscale.
#[cfg(target_pointer_width = "32")]
#[test]
fn oversized_baseline_planes_are_rejected_before_idct() {
    use libjpeg_turbo_rs::JpegError;

    for source in [
        &include_bytes!("fixtures/gray_8x8.jpg")[..],
        &include_bytes!("fixtures/red_16x16_444.jpg")[..],
    ] {
        let mut jpeg = source.to_vec();
        let sof = jpeg
            .windows(2)
            .position(|m| m == [0xff, 0xc0])
            .expect("SOF0");
        jpeg[sof + 5..sof + 9].copy_from_slice(&[0x80, 0, 0x80, 0]);
        let mut decoder = StreamingDecoder::new(&jpeg).expect("valid dimensions");
        decoder.set_scale(ScalingFactor::try_new(2, 1).expect("2x"));
        assert!(matches!(
            decoder.decode(),
            Err(JpegError::LimitExceeded {
                what: "baseline component plane",
                ..
            })
        ));
    }
}

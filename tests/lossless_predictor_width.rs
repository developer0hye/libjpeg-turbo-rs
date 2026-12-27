//! P4-66 and P4-266. Lossless predictors must read 16-bit reconstructed
//! neighbours even when the final output uses narrower samples.

mod helpers;

use helpers::{c_oracle::lossless_decode_c_oracle, TempFile};
use libjpeg_turbo_rs::precision::{compress_lossless_arbitrary, decompress_lossless_arbitrary};
use std::{path::Path, process::Command};

const WRAP: &[u8] =
    include_bytes!("../fuzz/corpus/fuzz_lossless_diff_c/p4_66_lossless_wrap_8bit.jpg");
const RGB: &[u8] =
    include_bytes!("../fuzz/corpus/fuzz_lossless_diff_c/p4_266_lossless_rgb_predictor5.jpg");

fn wrapping_gray() -> Vec<u8> {
    // Lowering the precision moves the first prediction down by 2048.
    // Samples 0,4952 are the previous row for predictor 5. Masking 4952
    // to 856 before prediction changes the lower-right pixel.
    let mut jpeg =
        compress_lossless_arbitrary(&[2048, 7000, 2048, 2048], 2, 2, 1, 13, 5, 0).unwrap();
    let sof = jpeg.windows(2).position(|p| p == [0xff, 0xc3]).unwrap();
    assert_eq!(jpeg[sof + 4], 13);
    jpeg[sof + 4] = 12;
    jpeg
}

fn c_samples(executable: &Path, data: &[u8], header: &str) -> Vec<u16> {
    let file = TempFile::new("wrap.jpg");
    file.write_bytes(data);
    let result = Command::new(executable).arg(file.path()).output().unwrap();
    assert!(
        result.status.success() && result.stderr.is_empty(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let (line, bytes) = result.stdout.split_at(header.len());
    assert_eq!(line, header.as_bytes());
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

#[test]
fn wraps_propagate_before_the_first_output_cast() {
    let jpeg = wrapping_gray();
    let expected = [0, 4952, 0, 0];
    if let Some(djpeg) = helpers::optional_c_tool("djpeg") {
        let (w, h, n, _, samples) =
            helpers::decode_with_c_djpeg_i16(&djpeg, &jpeg, "lossless_wrap");
        assert_eq!((w, h, n), (2, 2, 1));
        assert_eq!(samples, [0, 4952, 0, 0]);
    }
    let image = decompress_lossless_arbitrary(&jpeg).unwrap();
    assert_eq!(image.data, expected);
}

#[test]
fn predictor_five_matches_red_at_the_first_diverging_pixel() {
    let image = decompress_lossless_arbitrary(RGB).unwrap();
    assert_eq!(
        (
            image.width,
            image.height,
            image.num_components,
            image.precision
        ),
        (61, 45, 3, 8)
    );
    assert_eq!(image.data[2551 * 3], 4);
}

#[test]
fn stored_samples_match_libjpeg_for_the_entire_frame() {
    let Some(oracle) = lossless_decode_c_oracle() else {
        helpers::skip_missing_c_capability("libjpeg", "lossless scanline oracle");
        return;
    };
    for data in [RGB, WRAP, &wrapping_gray()] {
        let image = decompress_lossless_arbitrary(data).unwrap();
        let header = format!(
            "LL {} {} {} {}\n",
            image.width, image.height, image.num_components, image.precision
        );
        let expected = c_samples(&oracle, data, &header);
        assert_eq!(image.data.len(), expected.len());
        let differences: Vec<_> = image
            .data
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .collect();
        assert_eq!(differences.len(), 0, "first {:?}", differences.first());
    }
}

#[test]
fn output_cast_follows_libjpeg_storage_width_after_point_transform() {
    let Some(oracle) = lossless_decode_c_oracle() else {
        helpers::skip_missing_c_capability("libjpeg", "lossless scanline oracle");
        return;
    };
    for precision in 2..=15 {
        let half = 1u16 << (precision - 1);
        for pt in [0, 1] {
            let pixels = [half, 3 * half + 1, half, half];
            let mut jpeg =
                compress_lossless_arbitrary(&pixels, 2, 2, 1, precision + 1, 5, pt).unwrap();
            let sof = jpeg.windows(2).position(|s| s == [0xff, 0xc3]).unwrap();
            jpeg[sof + 4] = precision;
            let image = decompress_lossless_arbitrary(&jpeg).unwrap();
            let expected = c_samples(&oracle, &jpeg, &format!("LL 2 2 1 {precision}\n"));
            assert_eq!(image.data, expected, "precision {precision} Pt {pt}");
        }
    }
}

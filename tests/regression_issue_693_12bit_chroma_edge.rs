//! Issue #693: 12-bit decode upsampled the last chroma column (row) from MCU
//! padding when the image width (height) was even but not a whole number of
//! MCUs.
//!
//! `decompress_12bit` bounded the fancy upsampler's input at
//! `width / h_factor + 1` columns, which is libjpeg's `downsampled_width`
//! (`ceil(width / h_factor)`) only for an odd width. For an even width it
//! counted one padding column as real, so the last real chroma sample was
//! blended with it instead of being replicated (`jdsample.c`
//! `h2v1_fancy_upsample` / `h2v2_fancy_upsample`), and output column
//! `width - 1` (row `height - 1`) came back wrong with `Ok`.

mod helpers;

use std::path::{Path, PathBuf};
use std::process::Command;

use libjpeg_turbo_rs::precision::{decompress_12bit, Image12};
use libjpeg_turbo_rs::raw_data_12::compress_raw_12;
use libjpeg_turbo_rs::Subsampling;

/// A 12-bit PPM of deterministic noise: every chroma sample differs from its
/// neighbours, so blending in a padding sample changes the edge pixels.
fn ppm_12bit_noise(width: usize, height: usize) -> Vec<u8> {
    let mut ppm: Vec<u8> = format!("P6\n{width} {height}\n4095\n").into_bytes();
    let mut state: u32 = 0x1234_5678;
    for _ in 0..width * height * 3 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sample: u16 = ((state >> 16) % 4096) as u16;
        ppm.extend_from_slice(&sample.to_be_bytes());
    }
    ppm
}

fn cjpeg_supports_precision(cjpeg: &Path) -> bool {
    Command::new(cjpeg)
        .arg("-help")
        .output()
        .is_ok_and(|output| {
            String::from_utf8_lossy(&output.stderr).contains("precision")
                || String::from_utf8_lossy(&output.stdout).contains("precision")
        })
}

/// Samples of `image` that differ from djpeg's decode of `jpeg`.
fn samples_differing_from_djpeg(djpeg: &Path, jpeg: &[u8], image: &Image12, label: &str) -> usize {
    let (width, height, components, maxval, expected): (usize, usize, usize, usize, Vec<i16>) =
        helpers::decode_with_c_djpeg_i16(djpeg, jpeg, label);
    assert_eq!(
        (width, height, components, maxval),
        (image.width, image.height, image.num_components, 4095),
        "{label}: djpeg must decode the same 12-bit frame"
    );
    image
        .data
        .iter()
        .zip(&expected)
        .filter(|(actual, expected)| actual != expected)
        .count()
}

/// Issue #693: cjpeg-encoded noise at every subsampling the 12-bit upsampler
/// handles decodes identically to djpeg — at even, odd and whole-MCU sizes,
/// so both the padded-edge case and its controls are pinned.
#[test]
fn twelve_bit_subsampled_edges_match_djpeg_at_every_size() {
    let cjpeg: PathBuf = require_c_tool!("cjpeg");
    let djpeg: PathBuf = require_c_tool!("djpeg");
    if !cjpeg_supports_precision(&cjpeg) {
        helpers::skip_missing_c_capability("cjpeg", "-precision 12");
        return;
    }
    let samplings: [(&str, &str); 7] = [
        ("420", "2x2,1x1,1x1"),
        ("422", "2x1,1x1,1x1"),
        ("440", "1x2,1x1,1x1"),
        ("411", "4x1,1x1,1x1"),
        ("410", "4x2,1x1,1x1"),
        ("441", "1x4,1x1,1x1"),
        ("24", "2x4,1x1,1x1"),
    ];
    // Even, odd and whole-MCU sizes, the widths where the h2 filters switch
    // to replication (two chroma samples or fewer), and frames one or two
    // samples tall or wide, where the vertical filters run out of rows.
    let sizes: [(usize, usize); 20] = [
        (62, 46),
        (63, 47),
        (64, 48),
        (62, 47),
        (63, 46),
        (2, 2),
        (3, 3),
        (4, 4),
        (5, 5),
        (6, 6),
        (62, 1),
        (62, 2),
        (5, 1),
        (1, 62),
        (2, 62),
        // Wrap the two-row buffer around a group boundary. The taller
        // cases also cross restart markers in the middle of the strip.
        (17, 63),
        (18, 64),
        (33, 65),
        (37, 67),
        (63, 97),
    ];
    let mut failures: Vec<String> = Vec::new();
    for (name, sample) in samplings {
        for (width, height) in sizes {
            let label: String = format!("issue_693_{name}_{width}x{height}");
            let mut options = vec!["-precision", "12", "-quality", "95", "-sample", sample];
            if height > 64 {
                options.extend(["-restart", "2B"]);
            }
            let jpeg: Vec<u8> = helpers::encode_with_c_cjpeg(
                &cjpeg,
                &ppm_12bit_noise(width, height),
                &options,
                &label,
            );
            let image: Image12 = decompress_12bit(&jpeg)
                .unwrap_or_else(|error| panic!("{label}: decompress_12bit: {error}"));
            let differing: usize = samples_differing_from_djpeg(&djpeg, &jpeg, &image, &label);
            if differing != 0 {
                failures.push(format!(
                    "{label}: {differing} of {} samples differ",
                    image.data.len()
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "differ from djpeg:\n{}",
        failures.join("\n")
    );
}

/// Issue #693 (reporter's reproducer): a flat mid-grey 62x46 4:2:0 image whose
/// Cb plane is 4095 only in the padding column and row. No real chroma sample
/// differs from 2048, so djpeg's output is flat; before the fix the padding
/// reached output column 61 and row 45.
#[test]
fn twelve_bit_padding_chroma_does_not_reach_the_output() {
    let djpeg: PathBuf = require_c_tool!("djpeg");
    let (width, height): (usize, usize) = (62, 46);
    let (chroma_width, chroma_height): (usize, usize) = (32, 24);
    let luma: Vec<i16> = vec![2048; width * height];
    let cr: Vec<i16> = vec![2048; chroma_width * chroma_height];
    let mut cb: Vec<i16> = cr.clone();
    for y in 0..chroma_height {
        for x in 0..chroma_width {
            if x == chroma_width - 1 || y == chroma_height - 1 {
                cb[y * chroma_width + x] = 4095;
            }
        }
    }
    let jpeg: Vec<u8> = compress_raw_12(
        &[&luma, &cb, &cr],
        &[width, chroma_width, chroma_width],
        &[height, chroma_height, chroma_height],
        width,
        height,
        100,
        Subsampling::S420,
    )
    .expect("compress_raw_12");
    let image: Image12 = decompress_12bit(&jpeg).expect("decompress_12bit");
    let differing: usize =
        samples_differing_from_djpeg(&djpeg, &jpeg, &image, "issue_693_padding_chroma");
    assert_eq!(
        differing,
        0,
        "{differing} of {} samples differ from djpeg",
        image.data.len()
    );
}

/// In a one-component JPEG a scan MCU is one data unit, even if the SOF
/// sampling factors would group several blocks in an interleaved scan.
#[test]
fn grayscale_nonunit_sampling_uses_the_block_raster() {
    let djpeg = require_c_tool!("djpeg");
    let cjpeg = require_c_tool!("cjpeg");
    if !cjpeg_supports_precision(&cjpeg) {
        helpers::skip_missing_c_capability("cjpeg", "-precision 12");
        return;
    }
    for (width, height) in [(16usize, 16usize), (19, 33)] {
        let pixels: Vec<_> = (0..width * height)
            .map(|i| (200 + 333 * (i % width / 8) + 583 * (i / width / 8)) as i16)
            .collect();
        let mut pgm = format!("P5\n{width} {height}\n4095\n").into_bytes();
        for value in pixels {
            pgm.extend_from_slice(&value.to_be_bytes());
        }
        for restart in ["0", "2B"] {
            let label = format!("gray12_{width}x{height}_{restart}");
            let mut jpeg = helpers::encode_with_c_cjpeg(
                &cjpeg,
                &pgm,
                &["-precision", "12", "-restart", restart, "-quality", "100"],
                &label,
            );
            let sof = jpeg.windows(2).position(|w| w == [0xff, 0xc1]).unwrap();
            assert_eq!(jpeg[sof + 9], 1);
            let expected = decompress_12bit(&jpeg).unwrap();
            for sampling in [0x12, 0x21, 0x22, 0x14, 0x41] {
                jpeg[sof + 11] = sampling;
                let label = format!("{label}_{sampling:02x}");
                let image = decompress_12bit(&jpeg).unwrap();
                assert_eq!(
                    samples_differing_from_djpeg(&djpeg, &jpeg, &image, &label),
                    0,
                    "{label}"
                );
                assert_eq!(image.data, expected.data);
                assert_eq!(
                    libjpeg_turbo_rs::decompress(&jpeg).unwrap().data,
                    expected
                        .data
                        .iter()
                        .map(|&x| (x as u32 * 255 / 4095) as u8)
                        .collect::<Vec<_>>()
                );
                let raw = libjpeg_turbo_rs::raw_data_12::decompress_raw_12(&jpeg).unwrap();
                let padded_width = width.next_multiple_of(usize::from(sampling >> 4) * 8);
                let padded_height = height.next_multiple_of(usize::from(sampling & 15) * 8);
                assert_eq!(raw.plane_widths, [padded_width]);
                assert_eq!(raw.plane_heights, [padded_height]);
                for (y, row) in expected.data.chunks_exact(width).enumerate() {
                    assert_eq!(
                        row,
                        &raw.planes[0][y * padded_width..y * padded_width + width]
                    );
                }
            }
        }
    }
}

/// A single sequential Huffman scan cannot stand in for these coding modes.
/// In particular, filling MJPEG tables in the byte decoder must not turn
/// arithmetic bytes into apparently successful Huffman output (P4-223).
#[test]
fn unsupported_twelve_bit_scans_never_return_the_first_scan_as_pixels() {
    use libjpeg_turbo_rs::precision::decompress_12bit_lenient;
    use libjpeg_turbo_rs::raw_data_12::{decompress_raw_12, decompress_raw_12_lenient};
    use libjpeg_turbo_rs::tj3::TjHandle;
    use libjpeg_turbo_rs::{decompress, JpegError};
    let djpeg = require_c_tool!("djpeg");
    let cjpeg = require_c_tool!("cjpeg");
    if !cjpeg_supports_precision(&cjpeg) {
        helpers::skip_missing_c_capability("cjpeg", "-precision 12");
        return;
    }
    let make = |arg: &str| {
        helpers::encode_with_c_cjpeg(
            &cjpeg,
            &ppm_12bit_noise(16, 16),
            &["-precision", "12", arg],
            &format!("twelve{arg}"),
        )
    };
    for (mode, jpeg) in [
        ("arithmetic", make("-arithmetic")),
        ("progressive", make("-progressive")),
        (
            "multi-scan",
            include_bytes!("inputs/p4199_noninterleaved12_16x16_444.jpg").to_vec(),
        ),
    ] {
        let (w, h, count, peak, pixels) = helpers::decode_with_c_djpeg_i16(&djpeg, &jpeg, mode);
        assert_eq!((w, h, count, peak, pixels.len()), (16, 16, 3, 4095, 768));
        for result in [
            decompress_12bit(&jpeg).map(|_| ()),
            decompress_12bit_lenient(&jpeg).map(|_| ()),
            decompress_raw_12(&jpeg).map(|_| ()),
            decompress_raw_12_lenient(&jpeg).map(|_| ()),
            decompress(&jpeg).map(|_| ()),
            TjHandle::new().decompress_12bit(&jpeg).map(|_| ()),
        ] {
            assert!(
                matches!(&result, Err(JpegError::Unsupported(reason)) if reason.contains(mode)),
                "{mode}: {result:?}"
            );
        }
    }
}

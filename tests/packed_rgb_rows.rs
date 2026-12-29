//! Tests for [`libjpeg_turbo_rs::for_each_rgb_row`] and
//! [`libjpeg_turbo_rs::for_each_rgb_row_with_limits`].

mod helpers;

use std::path::{Path, PathBuf};

use libjpeg_turbo_rs::{
    compress, compress_12bit, compress_progressive, decompress, for_each_rgb_row,
    for_each_rgb_row_with_limits, ColorSpace, DecodeLimits, Decoder, Encoder, JpegError,
    PixelFormat, Subsampling,
};

fn pattern_rgb(width: usize, height: usize) -> Vec<u8> {
    let mut state: u32 = 0x9d15_37bf;
    (0..width * height * 3)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as u8
        })
        .collect()
}

fn decode_rows(jpeg: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(width * height * 3);
    let mut rows: usize = 0;
    for_each_rgb_row(jpeg, |row: &[u8]| {
        assert_eq!(row.len(), width * 3);
        out.extend_from_slice(row);
        rows += 1;
        Ok(())
    })
    .expect("for_each_rgb_row should succeed");
    assert_eq!(rows, height);
    out
}

#[test]
fn pixels_match_decompress_including_chroma_boundaries() {
    for (width, height) in [
        (1, 1),
        (1, 17),
        (2, 2),
        (3, 3),
        (4, 33),
        (5, 15),
        (5, 17),
        (7, 7),
        (8, 8),
        (9, 9),
        (15, 16),
        (16, 15),
        (16, 16),
        (17, 17),
        (17, 18),
        (17, 20),
        (31, 33),
        (32, 32),
        (33, 65),
        (127, 129),
    ] {
        let src: Vec<u8> = pattern_rgb(width, height);
        for subsampling in [Subsampling::S420, Subsampling::S444] {
            let jpeg: Vec<u8> =
                compress(&src, width, height, PixelFormat::Rgb, 90, subsampling).unwrap();
            let expected = decompress(&jpeg).unwrap();
            let mut rows: usize = 0;
            for_each_rgb_row(&jpeg, |row: &[u8]| {
                assert_eq!(
                    row,
                    &expected.data[rows * width * 3..(rows + 1) * width * 3],
                    "{width}x{height} {subsampling:?} row {rows}"
                );
                rows += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(rows, height);
        }
    }
}

#[test]
fn pixels_match_c_djpeg_across_geometries_and_restarts() {
    let djpeg: PathBuf = require_c_tool!("djpeg");

    for (width, height) in [
        (1, 1),
        (1, 17),
        (3, 3),
        (4, 33),
        (5, 17),
        (8, 8),
        (15, 16),
        (16, 15),
        (17, 17),
        (17, 18),
        (17, 20),
        (31, 33),
        (65, 63),
        (127, 129),
    ] {
        let src: Vec<u8> = pattern_rgb(width, height);
        for subsampling in [Subsampling::S420, Subsampling::S444] {
            for (quality, restart_blocks, optimize) in
                [(20u8, 0u16, true), (90u8, 1u16, false), (95u8, 7u16, true)]
            {
                let jpeg: Vec<u8> = Encoder::new(&src, width, height, PixelFormat::Rgb)
                    .quality(quality)
                    .subsampling(subsampling)
                    .restart_blocks(restart_blocks)
                    .optimize_huffman(optimize)
                    .encode()
                    .unwrap();

                let got: Vec<u8> = decode_rows(&jpeg, width, height);
                let label: String = format!(
                    "packed_rgb_{width}x{height}_{subsampling:?}_q{quality}_ri{restart_blocks}"
                );
                let (c_w, c_h, c_pixels): (usize, usize, Vec<u8>) =
                    helpers::decode_with_c_djpeg(&djpeg, &jpeg, &label);
                assert_eq!((c_w, c_h), (width, height));
                helpers::assert_pixels_identical(&got, &c_pixels, width, height, 3, &label);
            }
        }
    }
}

#[test]
fn supported_repository_fixtures_match_decompress_and_c_djpeg() {
    let djpeg: Option<PathBuf> = helpers::optional_c_tool("djpeg");
    let fixtures_root: PathBuf = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures");
    if !fixtures_root.is_dir() {
        assert!(
            !helpers::is_ci(),
            "CI checkout must contain {}",
            fixtures_root.display()
        );
        eprintln!(
            "SKIP: fixture directory not accessible at {}",
            fixtures_root.display()
        );
        return;
    }

    // Representative repository fixtures covering 4:2:0, 4:4:4, odd sizes,
    // narrow strips, and restart markers (`derived_227x149_restart4.jpg`).
    let fixtures: [&str; 13] = [
        "cjpeg_1x1_420.jpg",
        "cjpeg_1x1_444.jpg",
        "cjpeg_1x100_strip_420.jpg",
        "cjpeg_100x1_strip_420.jpg",
        "cjpeg_3x5_portrait_420.jpg",
        "cjpeg_15x16_odd_even_420.jpg",
        "cjpeg_16x15_even_odd_420.jpg",
        "cjpeg_31x33_420.jpg",
        "cjpeg_33x31_444.jpg",
        "cjpeg_127x63_2to1_420.jpg",
        "photo_64x64_420.jpg",
        "photo_640x480_420.jpg",
        "real_world/derived_227x149_restart4.jpg",
    ];

    for rel in fixtures {
        let path: PathBuf = fixtures_root.join(rel);
        assert!(
            path.is_file(),
            "expected fixture {} to exist",
            path.display()
        );
        let jpeg: Vec<u8> = std::fs::read(&path).expect("read fixture");
        let expected = decompress(&jpeg).expect("decompress fixture");
        let got: Vec<u8> = decode_rows(&jpeg, expected.width, expected.height);
        assert_eq!(got, expected.data, "decompress parity for {rel}");

        if let Some(ref djpeg_bin) = djpeg {
            let label: String = format!(
                "fixture_{}",
                Path::new(rel).file_stem().unwrap().to_string_lossy()
            );
            let (c_w, c_h, c_pixels): (usize, usize, Vec<u8>) =
                helpers::decode_with_c_djpeg(djpeg_bin, &jpeg, &label);
            assert_eq!((c_w, c_h), (expected.width, expected.height));
            helpers::assert_pixels_identical(
                &got,
                &c_pixels,
                expected.width,
                expected.height,
                3,
                &label,
            );
        }
    }
}

#[test]
fn unsupported_inputs_never_call_sink() {
    let (width, height): (usize, usize) = (17, 17);
    let rgb: Vec<u8> = pattern_rgb(width, height);
    let gray: Vec<u8> = rgb.iter().step_by(3).copied().collect();
    let cmyk: Vec<u8> = (0..width * height * 4)
        .map(|idx: usize| (idx % 251) as u8)
        .collect();
    let rgb_12bit: Vec<i16> = rgb.iter().map(|&v| i16::from(v) * 16).collect();

    let progressive_420: Vec<u8> =
        compress_progressive(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S420).unwrap();
    let progressive_444: Vec<u8> =
        compress_progressive(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S444).unwrap();
    let s422: Vec<u8> =
        compress(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S422).unwrap();
    let s440: Vec<u8> =
        compress(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S440).unwrap();
    let s411: Vec<u8> =
        compress(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S411).unwrap();
    let non_unit_444: Vec<u8> = Encoder::new(&rgb, width, height, PixelFormat::Rgb)
        .quality(90)
        .sampling_factors(vec![(2, 1), (2, 1), (2, 1)])
        .encode()
        .unwrap();
    let sampling_3x2: Vec<u8> = Encoder::new(&rgb, width, height, PixelFormat::Rgb)
        .quality(90)
        .sampling_factors(vec![(3, 2), (1, 1), (1, 1)])
        .encode()
        .unwrap();
    let asymmetric_chroma: Vec<u8> = Encoder::new(&rgb, width, height, PixelFormat::Rgb)
        .quality(90)
        .sampling_factors(vec![(2, 2), (2, 1), (1, 1)])
        .encode()
        .unwrap();
    let grayscale: Vec<u8> = compress(
        &gray,
        width,
        height,
        PixelFormat::Grayscale,
        90,
        Subsampling::S444,
    )
    .unwrap();
    let direct_rgb: Vec<u8> = Encoder::new(&rgb, width, height, PixelFormat::Rgb)
        .quality(90)
        .colorspace(ColorSpace::Rgb)
        .encode()
        .unwrap();
    let cmyk_jpeg: Vec<u8> = compress(
        &cmyk,
        width,
        height,
        PixelFormat::Cmyk,
        90,
        Subsampling::S444,
    )
    .unwrap();
    let arithmetic: Vec<u8> = Encoder::new(&rgb, width, height, PixelFormat::Rgb)
        .quality(90)
        .subsampling(Subsampling::S420)
        .arithmetic(true)
        .encode()
        .unwrap();
    // Non-interleaved sequential fixture (SOF0 with one component per scan):
    // exercises the multi-scan guard independently of `is_progressive`,
    // including on wasm32.
    let multi_scan_seq: Vec<u8> =
        include_bytes!("fixtures/real_world/zune_non_interleaved_420_64x64.jpg").to_vec();
    let twelve_bit: Vec<u8> =
        compress_12bit(&rgb_12bit, width, height, 3, 90, Subsampling::S420).unwrap();
    let lossless: Vec<u8> = Encoder::new(&rgb, width, height, PixelFormat::Rgb)
        .lossless(true)
        .encode()
        .unwrap();

    // Sanity check that the multi-scan fixture is genuinely sequential (non-progressive)
    // and multi-scan, so it tests the multi-scan gate rather than the progressive gate.
    let multi_scan_decoder: Decoder<'_> = Decoder::new(&multi_scan_seq).unwrap();
    assert!(!multi_scan_decoder.header().is_progressive);
    assert!(multi_scan_decoder.has_multiple_scans());

    for (label, jpeg) in [
        ("progressive 4:2:0", progressive_420),
        ("progressive 4:4:4", progressive_444),
        ("4:2:2", s422),
        ("4:4:0", s440),
        ("4:1:1", s411),
        ("non-unit 4:4:4 (2x1)", non_unit_444),
        ("non-standard 3x2", sampling_3x2),
        ("asymmetric chroma", asymmetric_chroma),
        ("grayscale", grayscale),
        ("direct RGB", direct_rgb),
        ("CMYK", cmyk_jpeg),
        ("arithmetic sequential", arithmetic),
        ("multi-scan sequential", multi_scan_seq),
        ("12-bit", twelve_bit),
        ("lossless", lossless),
    ] {
        let result = for_each_rgb_row(&jpeg, |_| {
            panic!("unsupported stream ({label}) delivered rows")
        });
        assert!(
            matches!(result, Err(JpegError::Unsupported(_))),
            "{label}: expected Unsupported, got {result:?}"
        );
    }

    // Zero-height (DNL) frame fails before emitting any rows.
    let mut zero_height: Vec<u8> =
        compress(&rgb, width, height, PixelFormat::Rgb, 90, Subsampling::S420).unwrap();
    let sof0_pos: usize = zero_height
        .windows(2)
        .position(|w| w == [0xFF, 0xC0])
        .expect("SOF0 marker");
    zero_height[sof0_pos + 5] = 0;
    zero_height[sof0_pos + 6] = 0;
    let zero_height_res = for_each_rgb_row(&zero_height, |_| {
        panic!("zero-height stream delivered rows")
    });
    assert!(
        matches!(zero_height_res, Err(JpegError::CorruptData(_))),
        "zero-height: expected CorruptData, got {zero_height_res:?}"
    );
}

#[test]
fn cjpeg_multiscan_sequential_is_rejected_without_output() {
    let cjpeg: PathBuf = require_c_tool!("cjpeg");
    let (width, height): (usize, usize) = (33, 35);
    let ppm: Vec<u8> = helpers::build_ppm(&pattern_rgb(width, height), width, height);
    let script: helpers::TempFile = helpers::TempFile::new("packed_rgb_multiscan.txt");
    script.write_bytes(b"0;\n1;\n2;\n");
    let script_path: String = script.path().to_string_lossy().into_owned();
    let jpeg: Vec<u8> = helpers::encode_with_c_cjpeg(
        &cjpeg,
        &ppm,
        &["-quality", "90", "-scans", &script_path],
        "packed_rgb_multiscan",
    );
    let probe: Decoder<'_> = Decoder::new(&jpeg).expect("valid multi-scan sequential header");
    assert!(!probe.header().is_progressive);
    assert!(probe.has_multiple_scans());
    let result = for_each_rgb_row(&jpeg, |_| {
        panic!("multi-scan sequential stream delivered rows")
    });
    assert!(
        matches!(result, Err(JpegError::Unsupported(_))),
        "expected Unsupported, got {result:?}"
    );
}

#[test]
fn callback_error_stops_output() {
    for subsampling in [Subsampling::S420, Subsampling::S444] {
        let (width, height): (usize, usize) = (31, 129);
        let jpeg: Vec<u8> = compress(
            &pattern_rgb(width, height),
            width,
            height,
            PixelFormat::Rgb,
            85,
            subsampling,
        )
        .unwrap();

        for stop_at in [1usize, 17usize] {
            let mut rows: usize = 0;
            let result = for_each_rgb_row(&jpeg, |_| {
                rows += 1;
                if rows == stop_at {
                    return Err(JpegError::Unsupported("caller cancelled".into()));
                }
                Ok(())
            });
            assert_eq!(rows, stop_at, "{subsampling:?} stop_at={stop_at}");
            assert!(
                matches!(result, Err(JpegError::Unsupported(ref msg)) if msg == "caller cancelled"),
                "{subsampling:?} stop_at={stop_at}: got {result:?}"
            );
        }
    }
}

#[test]
fn entropy_truncation_errors_even_after_rows_were_emitted() {
    let (width, height): (usize, usize) = (64, 160);
    let src: Vec<u8> = pattern_rgb(width, height);
    for subsampling in [Subsampling::S420, Subsampling::S444] {
        let jpeg: Vec<u8> =
            compress(&src, width, height, PixelFormat::Rgb, 90, subsampling).unwrap();

        // Severe header truncation (strictly before SOS) fails before any row
        // is delivered.
        let sos_pos: usize = jpeg
            .windows(2)
            .position(|w| w == [0xFF, 0xDA])
            .expect("SOS marker");
        let mut header_rows: usize = 0;
        let header_err = for_each_rgb_row(&jpeg[..sos_pos], |_| {
            header_rows += 1;
            Ok(())
        });
        assert!(header_err.is_err(), "{subsampling:?} header truncation");
        assert_eq!(
            header_rows, 0,
            "{subsampling:?} header truncation emitted rows"
        );

        // Mid-scan truncation errors after provisional rows were delivered.
        let mut rows: usize = 0;
        let result = for_each_rgb_row(&jpeg[..jpeg.len() * 3 / 4], |_| {
            rows += 1;
            Ok(())
        });
        assert!(result.is_err(), "{subsampling:?} entropy truncation");
        assert!(
            rows > 0 && rows < height,
            "{subsampling:?}: expected partial rows, got {rows} of {height}"
        );
    }
}

#[test]
fn missing_eoi_marker_is_tolerated_like_decompress() {
    let djpeg: Option<PathBuf> = helpers::optional_c_tool("djpeg");
    let (width, height): (usize, usize) = (33, 35);
    let src: Vec<u8> = pattern_rgb(width, height);
    for subsampling in [Subsampling::S420, Subsampling::S444] {
        let mut jpeg: Vec<u8> =
            compress(&src, width, height, PixelFormat::Rgb, 90, subsampling).unwrap();
        assert_eq!(&jpeg[jpeg.len() - 2..], &[0xFF, 0xD9]);
        jpeg.truncate(jpeg.len() - 2);

        let expected = decompress(&jpeg).expect("decompress tolerates missing EOI");
        let got: Vec<u8> = decode_rows(&jpeg, width, height);
        assert_eq!(got, expected.data, "{subsampling:?} missing EOI");

        if let Some(ref djpeg_bin) = djpeg {
            let label: String = format!("packed_rgb_missing_eoi_{subsampling:?}");
            let jpeg_file: helpers::TempFile = helpers::TempFile::new(&format!("{label}.jpg"));
            let ppm_file: helpers::TempFile = helpers::TempFile::new(&format!("{label}.ppm"));
            jpeg_file.write_bytes(&jpeg);
            let output: std::process::Output = std::process::Command::new(djpeg_bin)
                .arg("-ppm")
                .arg("-outfile")
                .arg(ppm_file.path())
                .arg(jpeg_file.path())
                .output()
                .expect("run djpeg on missing-EOI JPEG");
            // djpeg exits with warning status 2 ("Premature end of JPEG file")
            // while writing all decoded pixels.
            assert!(
                output.status.success() || output.status.code() == Some(2),
                "{label}: unexpected djpeg status {:?}, stderr: {}",
                output.status,
                String::from_utf8_lossy(&output.stderr)
            );
            let (c_w, c_h, c_pixels): (usize, usize, Vec<u8>) =
                helpers::parse_ppm_file(ppm_file.path());
            assert_eq!((c_w, c_h), (width, height));
            helpers::assert_pixels_identical(&got, &c_pixels, width, height, 3, &label);
        }
    }
}

#[test]
fn callback_cancel_before_strip_boundary_does_not_decode_next_strip() {
    let (width, height): (usize, usize) = (64, 48);
    let full: Vec<u8> = compress(
        &pattern_rgb(width, height),
        width,
        height,
        PixelFormat::Rgb,
        90,
        Subsampling::S420,
    )
    .unwrap();
    // Truncate in the middle of the stream so strip 0 is intact while a later
    // strip fails entropy decode; cancelling on row 1 must return the caller's
    // cancellation error rather than decoding strip 1 up front.
    let truncated: &[u8] = &full[..full.len() / 2];
    let mut rows: usize = 0;
    let result = for_each_rgb_row(truncated, |_| {
        rows += 1;
        if rows == 1 {
            return Err(JpegError::Unsupported("early cancel".into()));
        }
        Ok(())
    });
    assert_eq!(rows, 1);
    assert!(
        matches!(result, Err(JpegError::Unsupported(ref msg)) if msg == "early cancel"),
        "expected early cancel, got {result:?}"
    );
}

#[test]
fn configured_limits_apply_before_output() {
    let (width, height): (usize, usize) = (17, 19);
    let jpeg: Vec<u8> = compress(
        &pattern_rgb(width, height),
        width,
        height,
        PixelFormat::Rgb,
        90,
        Subsampling::S420,
    )
    .unwrap();

    for (label, limits) in [
        (
            "max_width",
            DecodeLimits {
                max_width: width - 1,
                ..DecodeLimits::default()
            },
        ),
        (
            "max_height",
            DecodeLimits {
                max_height: height - 1,
                ..DecodeLimits::default()
            },
        ),
        (
            "max_pixels",
            DecodeLimits {
                max_pixels: u64::try_from(width * height - 1).unwrap(),
                ..DecodeLimits::default()
            },
        ),
        (
            "max_memory",
            DecodeLimits {
                max_memory: Some(1),
                ..DecodeLimits::default()
            },
        ),
        (
            "max_scans",
            DecodeLimits {
                max_scans: 0,
                ..DecodeLimits::default()
            },
        ),
    ] {
        let result = for_each_rgb_row_with_limits(&jpeg, limits, |_| {
            panic!("limit ({label}) delivered rows")
        });
        assert!(
            matches!(result, Err(JpegError::LimitExceeded { .. })),
            "{label}: expected LimitExceeded, got {result:?}"
        );
    }

    // Generous limits succeed and produce the same pixels as for_each_rgb_row.
    let expected: Vec<u8> = decode_rows(&jpeg, width, height);
    let mut got: Vec<u8> = Vec::with_capacity(expected.len());
    for_each_rgb_row_with_limits(
        &jpeg,
        DecodeLimits {
            max_width: width,
            max_height: height,
            max_pixels: (width * height) as u64,
            max_memory: Some(1024 * 1024),
            ..DecodeLimits::default()
        },
        |row: &[u8]| {
            got.extend_from_slice(row);
            Ok(())
        },
    )
    .expect("within limits should succeed");
    assert_eq!(got, expected);
}

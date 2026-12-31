//! P4-353: a lossless frame holds no DCT data, whatever tables its file has.
//!
//! `Decoder::decode_raw` and `read_coefficients` chose their entropy decoder
//! by the progressive and the arithmetic flag. A lossless file has neither
//! quantization nor AC tables, so they failed on it; with those tables added
//! they decoded its differences as a sequential DCT image. libjpeg refuses
//! such a frame in both places with `JERR_NOTIMPL` (`jdapistd.c:698-699`,
//! `jdtrans.c:51-52`).

mod helpers;

use helpers::TempFile;
use libjpeg_turbo_rs::{
    compress, compress_lossless, compress_lossless_arithmetic, decompress, decompress_raw,
    read_coefficients, transform_jpeg_with_options, yuv, Decoder, JpegError, PixelFormat,
    Subsampling, TransformOp, TransformOptions,
};

const WIDTH: usize = 23;
const HEIGHT: usize = 11;

fn pixels(format: PixelFormat) -> Vec<u8> {
    let components: usize = format.bytes_per_pixel();
    (0..WIDTH * HEIGHT * components)
        .map(|i: usize| (70 + (i * 7 + i / WIDTH) % 90) as u8)
        .collect()
}

/// The offset of the first segment with one of the marker codes `wanted`.
fn segment(jpeg: &[u8], wanted: &[u8]) -> usize {
    let mut at: usize = 2;
    while !wanted.contains(&jpeg[at + 1]) {
        at += 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
    }
    at
}

/// The DQT and DHT segments of a baseline file.
fn dct_tables() -> Vec<u8> {
    let baseline: Vec<u8> = compress(
        &pixels(PixelFormat::Rgb),
        WIDTH,
        HEIGHT,
        PixelFormat::Rgb,
        90,
        Subsampling::S444,
    )
    .expect("a baseline file");
    let (scan, mut at): (usize, usize) = (segment(&baseline, &[0xDA]), 2);
    let mut tables: Vec<u8> = Vec::new();
    while at < scan {
        let end: usize =
            at + 2 + usize::from(u16::from_be_bytes([baseline[at + 2], baseline[at + 3]]));
        if matches!(baseline[at + 1], 0xC4 | 0xDB) {
            tables.extend_from_slice(&baseline[at..end]);
        }
        at = end;
    }
    tables
}

/// Lossless files, Huffman and arithmetic coded, each plain and with the
/// tables of a DCT file behind its SOI marker.
fn lossless_files() -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let mut files: Vec<(String, Vec<u8>, Vec<u8>)> = Vec::new();
    for format in [PixelFormat::Grayscale, PixelFormat::Rgb] {
        let image: Vec<u8> = pixels(format);
        for (coder, plain) in [
            ("Huffman", compress_lossless(&image, WIDTH, HEIGHT, format)),
            (
                "arithmetic",
                compress_lossless_arithmetic(&image, WIDTH, HEIGHT, format, 1, 0),
            ),
        ] {
            let plain: Vec<u8> = plain.expect("a lossless file");
            let with_tables: Vec<u8> = [&plain[..2], &dct_tables(), &plain[2..]].concat();
            files.push((format!("{coder}, {format:?}"), plain, with_tables));
        }
    }
    files
}

/// `jpeg` with the frame and scan header of a sequential DCT file.
fn labelled_as_dct(jpeg: &[u8]) -> Vec<u8> {
    let mut dct: Vec<u8> = jpeg.to_vec();
    let frame: usize = segment(jpeg, &[0xC3, 0xCB]);
    dct[frame + 1] = if jpeg[frame + 1] == 0xC3 { 0xC0 } else { 0xC9 };
    let scan: usize = segment(jpeg, &[0xDA]);
    let parameters: usize = scan + 5 + 2 * usize::from(jpeg[scan + 4]);
    dct[parameters..parameters + 3].copy_from_slice(&[0, 63, 0]);
    dct
}

fn assert_unsupported<T>(result: Result<T, JpegError>, call: &str, file: &str) {
    match result {
        Ok(_) => panic!("{call} served a lossless frame ({file})"),
        Err(JpegError::Unsupported(_)) => {}
        Err(other) => panic!("{call} ({file}): {other:?} instead of Unsupported"),
    }
}

#[test]
fn no_dct_reader_takes_a_lossless_frame() {
    for (file, plain, with_tables) in lossless_files() {
        // The file is an ordinary lossless one, and its scan also decodes as
        // DCT data: only the frame header tells the two apart.
        assert_eq!(
            decompress(&with_tables).expect("a lossless file").data,
            decompress(&plain).expect("a lossless file").data,
        );
        let as_dct: Vec<u8> = labelled_as_dct(&with_tables);
        decompress_raw(&as_dct).expect("raw data of the DCT file");
        read_coefficients(&as_dct).expect("coefficients of the DCT file");

        for jpeg in [&with_tables, &plain] {
            let decoder = || Decoder::new(jpeg).expect("a header");
            assert_unsupported(decompress_raw(jpeg), "decompress_raw", &file);
            assert_unsupported(decoder().decode_raw(), "decode_raw", &file);
            assert_unsupported(
                decoder().decode_raw_with_warnings(),
                "decode_raw_with_warnings",
                &file,
            );
            assert_unsupported(decoder().into_raw_strips(), "into_raw_strips", &file);
            assert_unsupported(
                yuv::decompress_to_yuv_planes(jpeg),
                "decompress_to_yuv_planes",
                &file,
            );
            assert_unsupported(read_coefficients(jpeg), "read_coefficients", &file);
            assert_unsupported(
                transform_jpeg_with_options(
                    jpeg,
                    &TransformOptions {
                        op: TransformOp::Rot90,
                        ..Default::default()
                    },
                ),
                "transform_jpeg_with_options",
                &file,
            );
        }
    }
}

/// Stock `jpegtran` refuses the same files.
#[test]
fn stock_jpegtran_refuses_a_lossless_frame_with_dct_tables() {
    let jpegtran: std::path::PathBuf = require_c_tool!("jpegtran");
    for (file, _, with_tables) in lossless_files() {
        // An arithmetic-coded lossless frame is refused as unsupported
        // already in the header (`jdmarker.c`).
        let input: TempFile = TempFile::new("lossless_with_dct_tables.jpg");
        let output: TempFile = TempFile::new("transformed.jpg");
        input.write_bytes(&with_tables);
        let run: std::process::Output = std::process::Command::new(&jpegtran)
            .args(["-rotate", "90", "-outfile"])
            .arg(output.path())
            .arg(input.path())
            .output()
            .expect("jpegtran runs");
        let message: String = String::from_utf8_lossy(&run.stderr).into_owned();
        assert!(!run.status.success(), "{file}: {message}");
        if file.starts_with("Huffman") {
            assert!(
                message.contains("Requested features are incompatible"),
                "{file}: {message}"
            );
        }
    }
}

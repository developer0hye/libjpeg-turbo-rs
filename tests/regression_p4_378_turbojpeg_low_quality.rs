//! P4-378: a TurboJPEG handle writes baseline files at every quality.
//!
//! Upstream calls `jpeg_set_quality(.., TRUE)` for it (`turbojpeg.c`,
//! `setCompDefaults`), so no quantization step is larger than 255. The handle
//! took the larger steps that `cjpeg` allows below quality 24, with tables of 16
//! bits and an SOF1 marker, which a baseline decoder refuses.

mod helpers;

use libjpeg_turbo_rs::tj3::{TjHandle, TjParam};
use libjpeg_turbo_rs::PixelFormat;

const WIDTH: usize = 61;
const HEIGHT: usize = 47;

fn compress(rgb: &[u8], quality: i32, subsampling: i32, progressive: i32) -> Vec<u8> {
    let mut handle: TjHandle = TjHandle::new();
    for (parameter, value) in [
        (TjParam::Quality, quality),
        (TjParam::Subsampling, subsampling),
        (TjParam::Progressive, progressive),
    ] {
        handle.set(parameter, value).expect("a valid parameter");
    }
    handle
        .compress(rgb, WIDTH, HEIGHT, PixelFormat::Rgb)
        .expect("compress")
}

/// The code of the frame marker, and whether a quantization table has 16 bits.
fn frame_and_wide_tables(file: &[u8]) -> (u8, bool) {
    let (mut at, mut wide): (usize, bool) = (2, false);
    loop {
        let marker: u8 = file[at + 1];
        if matches!(marker, 0xC0..=0xC2) {
            return (marker, wide);
        }
        wide |= marker == 0xDB && file[at + 4] >> 4 != 0;
        at += 2 + usize::from(u16::from_be_bytes([file[at + 2], file[at + 3]]));
    }
}

#[test]
fn every_quality_gives_a_baseline_file() {
    let rgb: Vec<u8> = helpers::generate_gradient(WIDTH, HEIGHT);
    for quality in 1..=100 {
        let file: Vec<u8> = compress(&rgb, quality, 0, 0);
        assert_eq!(frame_and_wide_tables(&file), (0xC0, false), "{quality}");
    }
}

/// `cjpeg -baseline` keeps the steps in eight bits too.
#[test]
fn the_files_equal_those_of_cjpeg_baseline() {
    let cjpeg: std::path::PathBuf = require_c_tool!("cjpeg");
    let rgb: Vec<u8> = helpers::generate_gradient(WIDTH, HEIGHT);
    let ppm: Vec<u8> = helpers::build_ppm(&rgb, WIDTH, HEIGHT);
    for quality in (1..=26).chain([49, 50, 75, 95, 96, 100]) {
        for (subsampling, sample) in [(0, "1x1"), (1, "2x1"), (2, "2x2")] {
            for progressive in [0, 1] {
                let number: String = quality.to_string();
                let mut args: Vec<&str> = vec!["-baseline", "-quality", &number, "-sample", sample];
                args.extend((progressive == 1).then_some("-progressive"));
                let label: String = args.join(" ");
                let expected: Vec<u8> = helpers::encode_with_c_cjpeg(&cjpeg, &ppm, &args, &label);
                let ours: Vec<u8> = compress(&rgb, quality, subsampling, progressive);
                helpers::assert_bytes_identical(&ours, &expected, &label);
            }
        }
    }
}

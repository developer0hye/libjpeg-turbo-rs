//! Runs of whole MCUs (`src/decode/mcu_runs.rs`) against C. Every file here has
//! rows and scans that are long enough for them; most small pictures of the
//! other tests are decoded one symbol at a time.

mod helpers;

use std::path::Path;

use helpers::{
    build_pgm, build_ppm, decode_gray_with_c_djpeg, decode_with_c_djpeg, encode_with_c_cjpeg,
    TempFile,
};
use libjpeg_turbo_rs::{decompress_to, PixelFormat};

const WIDTH: usize = 475;
const HEIGHT: usize = 285;

/// Pictures that a run reads in different ways: long blocks, blocks that end
/// soon, blocks that only repeat the DC value, and codes of every length.
fn pictures() -> [(&'static str, Vec<u8>); 4] {
    let mut state: u32 = 7;
    let mut noise = |most: u32| -> i32 {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((state >> 16) % (2 * most + 1)) as i32 - most as i32
    };
    let mut picture = |sample: &mut dyn FnMut(i32, i32, i32) -> i32, most: u32| -> Vec<u8> {
        let mut pixels: Vec<u8> = Vec::with_capacity(WIDTH * HEIGHT * 3);
        for y in 0..HEIGHT as i32 {
            for x in 0..WIDTH as i32 {
                for channel in 0..3 {
                    pixels.push((sample(x, y, channel) + noise(most)).clamp(0, 255) as u8);
                }
            }
        }
        pixels
    };
    let mut slope = |x: i32, y: i32, c: i32| 40 + x * (c + 1) / 4 + y / (c + 1);
    let mut page = |x: i32, y: i32, c: i32| {
        let is_ink: bool = (x / 60 + y / 40) % 3 == 0 && (x * 5 + y * 3) % 11 < 4;
        if is_ink {
            20 + 60 * c
        } else {
            245
        }
    };
    let mut squares = |x: i32, y: i32, c: i32| {
        if (x / 4 + y / 4) % 2 == 0 {
            30 * c
        } else {
            220
        }
    };
    [
        ("texture", picture(&mut slope, 24)),
        ("slope", picture(&mut slope, 5)),
        ("page", picture(&mut page, 0)),
        ("squares", picture(&mut squares, 60)),
    ]
}

fn compare(djpeg: &Path, jpeg: &[u8], format: PixelFormat, what: &str) {
    // Runs are for scans of 3 KB, or of 384 bytes with the standard tables. The
    // headers take at most 0.6 KB.
    let size: usize = jpeg.len();
    assert!(size > 3700, "{what}: {size} bytes are too few");
    let label: String = what.replace([' ', ',', '-'], "_");
    let decode_with_c = match format {
        PixelFormat::Grayscale => decode_gray_with_c_djpeg,
        _ => decode_with_c_djpeg,
    };
    let (width, height, expected) = decode_with_c(djpeg, jpeg, &label);
    let image = decompress_to(jpeg, format).expect(what);
    assert_eq!((image.width, image.height), (width, height), "{what}");
    assert!(image.warnings.is_empty(), "{what}: {:?}", image.warnings);
    let first = image.data.iter().zip(&expected).position(|(a, b)| a != b);
    assert_eq!(first, None, "{what}: first sample unlike djpeg's");
    assert_eq!(image.data.len(), expected.len(), "{what}");
}

#[test]
fn runs_of_mcus_match_djpeg() {
    let cjpeg = require_c_tool!("cjpeg");
    let djpeg = require_c_tool!("djpeg");
    // One scan for each component
    let scans = TempFile::new("one_scan_each.txt");
    scans.write_bytes(b"0;\n1;\n2;\n");
    let scans: &str = scans.path().to_str().expect("path");
    let settings: [&[&str]; 4] = [
        &["-quality", "92"],
        &["-quality", "75", "-optimize"],
        &["-quality", "85", "-restart", "7B"],
        &["-quality", "88", "-scans", scans],
    ];
    for (name, pixels) in pictures() {
        let color: Vec<u8> = build_ppm(&pixels, WIDTH, HEIGHT);
        let first_channel: Vec<u8> = pixels.iter().step_by(3).copied().collect();
        let gray: Vec<u8> = build_pgm(&first_channel, WIDTH, HEIGHT);
        for (index, args) in settings.iter().enumerate() {
            for sample in [
                "1x1",
                "2x1",
                "1x2",
                "2x2",
                "4x1",
                "1x4",
                "4x2",
                "2x4",
                "2x2,1x2,2x1",
            ] {
                let what: String = format!("runs {name} {index} {sample}");
                let args: Vec<&str> = [*args, &["-baseline", "-sample", sample]].concat();
                let jpeg: Vec<u8> = encode_with_c_cjpeg(&cjpeg, &color, &args, "runs");
                compare(&djpeg, &jpeg, PixelFormat::Rgb, &what);
            }
            if index < 3 {
                let jpeg: Vec<u8> = encode_with_c_cjpeg(&cjpeg, &gray, args, "runs");
                let what: String = format!("runs {name} {index} gray");
                compare(&djpeg, &jpeg, PixelFormat::Grayscale, &what);
            }
        }
    }
}

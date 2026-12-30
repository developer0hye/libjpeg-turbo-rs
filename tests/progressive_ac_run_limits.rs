//! The limits of progressive AC scans, against C `jpegtran -progressive` byte for
//! byte.
//!
//! One symbol ends at most 32,767 blocks (T.81, G.1.2.2), and `jcphuff.c` ends a
//! run of blocks before it holds more than 1,000 correction bits. This crate
//! writes down the codes of a scan before it knows their Huffman table, but at
//! most 32 for each block. Photographs of the usual sizes and qualities reach
//! none of these limits, so the coefficients are made up here.

mod helpers;

use std::path::PathBuf;

use libjpeg_turbo_rs::{
    read_coefficients, write_coefficients, write_coefficients_progressive, Encoder,
    JpegCoefficients, PixelFormat,
};

/// One component of `side * side` blocks, which are all 0.
fn gray(side: usize) -> JpegCoefficients {
    let size: usize = 8 * side;
    let jpeg: Vec<u8> = Encoder::new(&vec![128; size * size], size, size, PixelFormat::Grayscale)
        .encode()
        .expect("encode a gray picture");
    let coefficients: JpegCoefficients = read_coefficients(&jpeg).expect("read it");
    assert!(coefficients.components[0].blocks == vec![[0; 64]; side * side]);
    coefficients
}

/// Compares the progressive file with that of `jpegtran`, for some restart
/// intervals.
fn assert_jpegtran_writes_the_same(coefficients: &JpegCoefficients, name: &str) {
    let jpegtran: PathBuf = require_c_tool!("jpegtran");
    let source: helpers::TempFile = helpers::TempFile::new(&format!("{name}_source.jpg"));
    source.write_bytes(&write_coefficients(coefficients).expect("write a sequential file"));
    for (arguments, interval) in [
        (&["-progressive"][..], 0),
        (&["-progressive", "-restart", "5000b"][..], 5_000),
        (&["-progressive", "-restart", "1b"][..], 1),
    ] {
        let expected: helpers::TempFile = helpers::TempFile::new(&format!("{name}_c.jpg"));
        helpers::run_c_jpegtran(&jpegtran, arguments, source.path(), expected.path());
        let expected: Vec<u8> = std::fs::read(expected.path()).expect("read jpegtran's file");
        let mut coefficients: JpegCoefficients = coefficients.clone();
        coefficients.restart_interval = interval;
        let ours: Vec<u8> =
            write_coefficients_progressive(&coefficients, None).expect("write a progressive file");
        helpers::assert_bytes_identical(&ours, &expected, &format!("{name}, {arguments:?}"));
    }
}

#[test]
fn long_runs_are_cut_where_jpegtran_cuts_them() {
    let mut coefficients: JpegCoefficients = gray(300);
    let blocks: &mut [[i16; 64]] = &mut coefficients.components[0].blocks;
    // No block of this kind has a new coefficient in the later scans: 4 to 7
    // become 2 and 3 in the first one, which has a bit less.
    let corrections: [i16; 64] = core::array::from_fn(|at| {
        (4 + (at * at / 5 % 4) as i16) * if at % 3 == 0 { -1 } else { 1 }
    });
    for (number, block) in blocks.iter_mut().enumerate() {
        match number {
            // 63 correction bits each: a run holds 15 of these blocks.
            40_000..=40_999 => block[1..].copy_from_slice(&corrections[1..]),
            // Fewer of them, and now and then a new coefficient.
            41_000..=43_999 => {
                block[1..=number % 40].copy_from_slice(&corrections[1..=number % 40]);
                if number % 11 == 0 {
                    block[1 + number % 63] = if number % 2 == 0 { 1 } else { -1 };
                }
            }
            // All the others are empty: runs of 40,000 and 46,000 blocks.
            _ => {}
        }
    }
    assert_jpegtran_writes_the_same(&coefficients, "long_runs");
}

/// Nearly all blocks have a symbol for each coefficient in one of the scans, up
/// to twice as many as there is room for. The others have only correction bits,
/// which wait for the end of their run.
#[test]
fn scans_with_more_codes_than_the_list_holds_are_those_of_jpegtran() {
    // New in the first, the second and the third scan of a band.
    for (name, least) in [("first", 4), ("second", 2), ("third", 1)] {
        let mut coefficients: JpegCoefficients = gray(80);
        for (number, block) in coefficients.components[0].blocks.iter_mut().enumerate() {
            let least: i16 = match number % 100 {
                90.. => 4,
                _ => least,
            };
            let end: usize = match number % 100 {
                90.. => 18,
                _ => 64,
            };
            for (at, coefficient) in block.iter_mut().enumerate().take(end).skip(1) {
                // 64 bits, because the product does not fit 32.
                let mixed: u64 = ((number * 64 + at) as u64 * 0x9E37) >> 7;
                let magnitude: i16 = least + (mixed % 8) as i16 % least;
                *coefficient = if mixed & 32 == 0 {
                    magnitude
                } else {
                    -magnitude
                };
            }
        }
        assert_jpegtran_writes_the_same(&coefficients, name);
    }
}

/// The number of bytes between the header of each scan and the next marker.
fn scan_lengths(file: &[u8]) -> Vec<usize> {
    let mut lengths: Vec<usize> = Vec::new();
    let mut at: usize = 2;
    while file[at..] != [0xFF, 0xD9] {
        let (marker, length): (u8, [u8; 2]) = (file[at + 1], [file[at + 2], file[at + 3]]);
        assert!(file[at] == 0xFF && !(0xD0..=0xD7).contains(&marker));
        at += 2 + usize::from(u16::from_be_bytes(length));
        if marker == 0xDA {
            let start: usize = at;
            while file[at] != 0xFF || file[at + 1] == 0 {
                at += 1;
            }
            lengths.push(at - start);
        }
    }
    lengths
}

/// A picture of width 0 has no column, and this one has no block either. No file
/// is read as such a picture, but a caller can make one. C has no writer for it,
/// and its readers refuse the file.
#[test]
fn a_picture_without_columns_gives_a_file_without_data() {
    let djpeg: Option<PathBuf> = helpers::optional_c_tool("djpeg");
    let mut coefficients: JpegCoefficients = gray(4);
    coefficients.width = 0;
    coefficients.components[0].blocks.clear();
    for restart_interval in [0, 1] {
        coefficients.restart_interval = restart_interval;
        let file: Vec<u8> =
            write_coefficients_progressive(&coefficients, None).expect("write a file");
        assert_eq!(scan_lengths(&file), [0; 6]);
        if let Some(djpeg) = &djpeg {
            let source: helpers::TempFile = helpers::TempFile::new("no_columns.jpg");
            source.write_bytes(&file);
            let result = std::process::Command::new(djpeg)
                .arg(source.path())
                .output()
                .expect("run djpeg");
            assert!(!result.status.success(), "djpeg reads a width of 0");
        }
    }
}

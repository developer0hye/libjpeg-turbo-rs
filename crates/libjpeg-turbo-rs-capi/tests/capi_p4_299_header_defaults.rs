//! P4-299 (#730): `jpeg_read_header` sets every decompression option to its
//! default, so none of them outlives the image it was set for.
//!
//! `libjpeg.txt`: "Note that all default values are set by each call to
//! jpeg_read_header(). If you reuse a decompression object, you cannot expect
//! your parameter settings to be preserved across cycles". So an application
//! may ask for a scale once, and size the rows of the next image for its own
//! width. This crate reset the two colour spaces only. While it ignored the
//! scale of 8-bit files that went unnoticed; since P4-353 it honours the
//! scale, and the next image went past such rows.
//!
//! `examples/header_defaults_oracle.c` holds the calls. It is built against
//! stock libjpeg and against this crate's library, and prints the options, the
//! rows and the bytes written past them.
#![cfg(unix)]

use std::path::PathBuf;

mod helpers;

#[path = "support/cdylib.rs"]
mod cdylib;

use libjpeg_turbo_rs_capi::inner::{Encoder, PixelFormat};

/// A deterministic image with texture, so a scaled row has other samples.
fn samples(width: usize, height: usize, channels: usize) -> Vec<u8> {
    (0..width * height * channels)
        .map(|i: usize| {
            let (x, y, c) = ((i / channels) % width, i / (channels * width), i % channels);
            ((x * 7 + y * 13 + c * 40 + (x * y) % 17) % 256) as u8
        })
        .collect()
}

fn colour_file(width: usize, height: usize, luma: (u8, u8), progressive: bool) -> Vec<u8> {
    Encoder::new(&samples(width, height, 3), width, height, PixelFormat::Rgb)
        .sampling_factors(vec![luma, (1, 1), (1, 1)])
        .progressive(progressive)
        .encode()
        .expect("encode a colour file")
}

/// The DQT and DHT segments of a file between SOI and EOI: an abbreviated
/// datastream that holds tables only.
fn tables_of(jpeg: &[u8]) -> Vec<u8> {
    let mut tables: Vec<u8> = vec![0xFF, 0xD8];
    let mut at: usize = 2;
    while jpeg[at + 1] != 0xDA {
        let end: usize = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        if matches!(jpeg[at + 1], 0xDB | 0xC4) {
            tables.extend_from_slice(&jpeg[at..end]);
        }
        at = end;
    }
    tables.extend_from_slice(&[0xFF, 0xD9]);
    tables
}

/// The oracle's output on stock libjpeg and on this crate's library.
fn traces() -> Option<(String, String)> {
    let Some(stock) = helpers::build_classic_oracle("header_defaults_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle \
             for P4-299 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this \
             a hard failure."
        );
        return None;
    };
    let include_dirs: Vec<PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: PathBuf = helpers::build_against_shim(
        "header_defaults_oracle",
        &cdylib::cdylib_path(),
        &include_dirs,
    );

    let first: Vec<u8> = colour_file(64, 64, (2, 2), false);
    let gray: Vec<u8> = samples(101, 75, 1);
    let workdir: tempfile::TempDir = tempfile::tempdir().expect("create the oracle's directory");
    let mut args: Vec<String> = Vec::new();
    for (name, jpeg) in [
        ("first", first.clone()),
        ("tables", tables_of(&first)),
        ("s422", colour_file(130, 17, (2, 1), false)),
        ("s420", colour_file(64, 64, (2, 2), false)),
        ("progressive", colour_file(75, 40, (2, 2), true)),
        (
            "gray",
            Encoder::new(&gray, 101, 75, PixelFormat::Grayscale)
                .encode()
                .expect("encode a gray file"),
        ),
    ] {
        let path: PathBuf = workdir.path().join(name);
        std::fs::write(&path, jpeg).expect("write a file");
        args.push(path.to_str().expect("a UTF-8 path").to_string());
    }
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    Some((
        helpers::run_oracle(&stock, &args),
        helpers::run_against_shim(&ours, &args),
    ))
}

/// The part of a line that has to be stock's: all of it, or the options alone
/// where an option that this crate does not honour yet is set for the image
/// itself. Its value still has to survive the poll.
fn compared(line: &str) -> &str {
    // P4-99, P4-99, P4-99, P4-96, and the state of buffered-image mode (P4-13).
    const NOT_HONOURED: [&str; 6] = [
        ", dct_method left",
        ", do_fancy_upsampling left",
        ", do_block_smoothing left",
        ", quantize_colors left",
        ", buffered_image left",
        ", everything left",
    ];
    let set_for_this_image: bool = line.contains(", set again:");
    if set_for_this_image && NOT_HONOURED.iter().any(|&name| line.contains(name)) {
        let options: usize = line.find(" enable ").expect("the options") + " enable 000".len();
        return &line[..options];
    }
    line
}

/// Every option is back at its default when the header of the next image has
/// been read, however the last image ended and however the header is read, and
/// one that is set after the header counts.
#[test]
fn no_option_outlives_the_image_it_was_set_for() {
    let Some((stock, ours)) = traces() else {
        return;
    };
    assert_eq!(stock.lines().count(), 4 * 19 * (3 * 4 + 2 + 2));
    assert_eq!(stock.lines().count(), ours.lines().count());
    assert!(!stock.contains("PAST THE ROW"), "the oracle's own rows");
    let different: Vec<String> = stock
        .lines()
        .zip(ours.lines())
        .filter(|(stock, ours)| compared(stock) != compared(ours))
        .map(|(stock, ours)| format!("stock: {stock}\nours:  {ours}"))
        .collect();
    let past: Vec<&str> = ours
        .lines()
        .filter(|line: &&str| line.contains("PAST THE ROW"))
        .collect();
    assert!(
        past.is_empty(),
        "{} images went past rows of their own size, for example\n{}",
        past.len(),
        past[..past.len().min(4)].join("\n")
    );
    assert!(
        different.is_empty(),
        "{} of {} trials differ, for example\n{}",
        different.len(),
        stock.lines().count(),
        different[..different.len().min(8)].join("\n")
    );
}

#![no_main]
//! The Huffman decoder that reads whole runs of MCUs
//! (`src/decode/mcu_runs.rs`) against the one that reads one symbol at a time
//! (`src/decode/entropy.rs`).
//!
//! The runs leave everything unusual to the older decoder, so whatever the
//! input is, a decode with runs and one without have to give the same pixels,
//! the same warnings and the same error. Both are in this library: the
//! comparison is exact and needs no C tool.
//!
//! Every input is decoded strictly and leniently at full size, where the
//! coefficients show best, and once more with an option taken from its length.

use libfuzzer_sys::fuzz_target;
#[cfg(fuzzing)]
use libjpeg_turbo_rs::fuzzing::without_entropy_runs;
use libjpeg_turbo_rs::{Decoder, PixelFormat, ScalingFactor};

/// `cargo fuzz` sets `cfg(fuzzing)`. Without it this file can be checked, as in
/// an editor, but the library cannot switch the runs off: such a program ends
/// at its first input, whatever that is.
#[cfg(not(fuzzing))]
fn without_entropy_runs<T>(_: impl FnOnce() -> T) -> T {
    eprintln!("build this target with `cargo fuzz`, which sets `cfg(fuzzing)`");
    std::process::exit(1)
}

// See fuzz_decompress_lenient.rs for the rationale behind this cap.
const MAX_FUZZ_PIXELS: u64 = 1_048_576;

/// Everything that a decode returns, or its error.
fn decode(data: &[u8], options: impl Fn(&mut Decoder<'_>)) -> Result<(Vec<u8>, String), String> {
    let mut decoder = Decoder::new(data).map_err(|error| format!("{error:?}"))?;
    decoder.set_scan_limit(100);
    options(&mut decoder);
    match decoder.decode_image() {
        Ok(image) => Ok((image.data, format!("{:?}", image.warnings))),
        Err(error) => Err(format!("{error:?}")),
    }
}

fn compare(data: &[u8], what: &str, options: impl Fn(&mut Decoder<'_>)) {
    let with_runs = decode(data, &options);
    let without = without_entropy_runs(|| decode(data, &options));
    match (&with_runs, &without) {
        (Ok((pixels, warnings)), Ok((other_pixels, other_warnings))) => {
            let first = pixels.iter().zip(other_pixels).position(|(a, b)| a != b);
            assert_eq!(first, None, "{what}: first sample that differs");
            assert_eq!(pixels.len(), other_pixels.len(), "{what}: samples");
            assert_eq!(warnings, other_warnings, "{what}: warnings");
        }
        (Err(error), Err(other)) => assert_eq!(error, other, "{what}: errors"),
        (Ok(_), Err(error)) => panic!("{what}: only without runs: {error}"),
        (Err(error), Ok(_)) => panic!("{what}: only with runs: {error}"),
    }
}

fuzz_target!(|data: &[u8]| {
    if cfg!(not(fuzzing)) {
        without_entropy_runs(|| ());
    }
    let Ok(decoder) = Decoder::new(data) else {
        return;
    };
    let header = decoder.header();
    let pixels = u64::from(header.width) * u64::from(header.height);
    if pixels == 0 || pixels > MAX_FUZZ_PIXELS {
        return;
    }
    // Only sequential frames have runs.
    if header.is_progressive || header.is_lossless {
        return;
    }
    compare(data, "strict", |_| {});
    compare(data, "lenient", |decoder| decoder.set_lenient(true));
    // (Not the first bytes: every input begins with the same marker.)
    let option = data.len() % 20;
    compare(data, &format!("option {option}"), |decoder| match option {
        0..=15 => decoder.set_scale(ScalingFactor::SUPPORTED[option]),
        16 => decoder.set_crop_region(3, 5, 40, 17),
        17 => decoder.set_fast_upsample(true),
        18 => decoder.set_output_format(PixelFormat::Grayscale),
        _ => decoder.set_output_format(PixelFormat::Bgra),
    });
});

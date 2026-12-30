//! P4-351: `tjDecompress2` writes no byte outside the `width` x `height` it is
//! given.
//!
//! The two arguments are the size of the caller's buffer, and TurboJPEG scales
//! the image to fit into it or refuses (`turbojpeg.c:2121-2170`). This crate
//! ignored them and always wrote the whole image, past the end of every
//! smaller buffer. It ignored `flags` as well.
//!
//! `examples/legacy_decompress_oracle.c` prints the result of the same calls
//! on stock TurboJPEG, the untouched bytes included.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

mod helpers;

use libjpeg_turbo_rs_capi::inner::precision::compress_12bit;
use libjpeg_turbo_rs_capi::inner::{Encoder, PixelFormat, ScalingFactor, Subsampling};
use libjpeg_turbo_rs_capi::{
    tj3Decompress8, tj3DecompressHeader, tj3Destroy, tj3Get, tj3GetErrorStr, tj3GetScalingFactors,
    tj3Init, tj3SetCroppingRegion, tjDecompress2, TjRegion, TjScalingFactor,
};

#[path = "support/unsigned_long.rs"]
mod unsigned_long;
use unsigned_long::ULong;

const TJINIT_DECOMPRESS: c_int = 1;
const TJPF_RGB: c_int = 0;
const TJPF_GRAY: c_int = 6;
const TJPF_BGRA: c_int = 8;
const TJPF_CMYK: c_int = 11;

const TJFLAG_BOTTOMUP: c_int = 2;
const TJFLAG_FASTUPSAMPLE: c_int = 256;
const TJFLAG_NOREALLOC: c_int = 1024;
const TJFLAG_FASTDCT: c_int = 2048;
const TJFLAG_STOPONWARNING: c_int = 8192;
const TJFLAG_PROGRESSIVE: c_int = 16384;
const TJFLAG_LIMITSCANS: c_int = 32768;

/// BOTTOMUP, NOREALLOC, FASTUPSAMPLE, FASTDCT, STOPONWARNING, PROGRESSIVE and
/// SCANLIMIT: what `processFlags` sets (`turbojpeg.c:539-570`).
const PARAMS: [c_int; 7] = [1, 2, 9, 10, 0, 12, 13];

/// What the block holds before a call.
const UNTOUCHED: u8 = 0xA5;

struct Stream {
    label: &'static str,
    width: usize,
    height: usize,
    /// The two formats the oracle decodes it to.
    formats: [c_int; 2],
    jpeg: Vec<u8>,
}

/// A deterministic image with texture, so every IDCT size has detail.
fn samples(width: usize, height: usize, channels: usize) -> Vec<u8> {
    (0..width * height * channels)
        .map(|i: usize| {
            let (x, y, c) = ((i / channels) % width, i / (channels * width), i % channels);
            ((x * 7 + y * 13 + c * 40 + (x * y) % 17) % 256) as u8
        })
        .collect()
}

fn streams() -> Vec<Stream> {
    let colour: [c_int; 2] = [TJPF_RGB, TJPF_BGRA];
    let mut streams: Vec<Stream> = Vec::new();
    for (label, width, height, luma) in [
        ("s444", 35, 27, (1, 1)),
        ("s422", 17, 9, (2, 1)),
        ("s420", 50, 34, (2, 2)),
        ("s440", 23, 40, (1, 2)),
        ("s411", 41, 13, (4, 1)),
        ("one", 1, 1, (1, 1)),
        ("tall", 3, 70, (2, 2)),
    ] {
        let rgb: Vec<u8> = samples(width, height, 3);
        streams.push(Stream {
            label,
            width,
            height,
            formats: colour,
            jpeg: Encoder::new(&rgb, width, height, PixelFormat::Rgb)
                .sampling_factors(vec![luma, (1, 1), (1, 1)])
                .encode()
                .expect("encode a colour stream"),
        });
    }
    let rgb: Vec<u8> = samples(33, 21, 3);
    let gray: Vec<u8> = samples(33, 21, 1);
    let cmyk: Vec<u8> = samples(33, 21, 4);
    let deep: Vec<i16> = gray.iter().map(|&s: &u8| i16::from(s) * 16).collect();
    let mut add = |label: &'static str, formats: [c_int; 2], jpeg: Vec<u8>| {
        streams.push(Stream {
            label,
            width: 33,
            height: 21,
            formats,
            jpeg,
        });
    };
    let encoder = || Encoder::new(&rgb, 33, 21, PixelFormat::Rgb);
    add(
        "progressive",
        colour,
        encoder().progressive(true).encode().expect("progressive"),
    );
    // Only the factor 1/1 is good for a lossless image, and a factor whose
    // size is another one is refused.
    add(
        "lossless",
        colour,
        encoder().lossless(true).encode().expect("lossless"),
    );
    add(
        "gray",
        [TJPF_RGB, TJPF_GRAY],
        Encoder::new(&gray, 33, 21, PixelFormat::Grayscale)
            .encode()
            .expect("gray"),
    );
    add(
        "cmyk",
        [TJPF_CMYK, TJPF_CMYK],
        Encoder::new(&cmyk, 33, 21, PixelFormat::Cmyk)
            .encode()
            .expect("cmyk"),
    );
    // Its size is accepted first and its precision refused afterwards.
    add(
        "twelve",
        [TJPF_RGB, TJPF_GRAY],
        compress_12bit(&deep, 33, 21, 1, 90, Subsampling::S444).expect("12 bits"),
    );
    streams
}

/// The oracle's `bounds_of`.
fn bounds_of(width: usize, height: usize) -> Vec<(c_int, c_int)> {
    let mut count: c_int = 0;
    // SAFETY: `count` is a live out-parameter.
    let table: *mut TjScalingFactor = unsafe { tj3GetScalingFactors(&mut count) };
    assert_eq!(count, 16);
    // SAFETY: the table holds `count` entries.
    let factors: &[TjScalingFactor] = unsafe { std::slice::from_raw_parts(table, 16) };
    let (width, height): (c_int, c_int) = (width as c_int, height as c_int);
    let mut bounds: Vec<(c_int, c_int)> = Vec::new();
    for factor in factors {
        let scaled = |size: c_int| (size * factor.num + factor.denom - 1) / factor.denom;
        let (w, h): (c_int, c_int) = (scaled(width), scaled(height));
        bounds.extend([(w, h), (w - 1, h), (w, h - 1), (w + 1, h + 1)]);
    }
    bounds.extend([
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (0, height * 3),
        (width * 3, 0),
        (width * 3, height * 3),
        (c_int::MAX, c_int::MAX),
        (-1, height),
        (width, -1),
        (c_int::MIN, c_int::MIN),
        (c_int::MAX, 1),
    ]);
    bounds
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(14_695_981_039_346_656_037, |hash: u64, &byte| {
            (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
        })
}

/// The handle's error text.
///
/// # Safety
///
/// `handle` must be a live handle.
unsafe fn error_text(handle: *mut c_void) -> String {
    // SAFETY: live per the contract; the string is NUL-terminated.
    let text: *const c_char = unsafe { tj3GetErrorStr(handle) };
    // SAFETY: as above, and copied before the next call.
    unsafe { CStr::from_ptr(text) }
        .to_string_lossy()
        .into_owned()
}

/// The bytes a caller has to provide for `width` x `height` pixels.
fn buffer_bytes(width: usize, height: usize, bytes_per_pixel: usize, pitch: usize) -> usize {
    match pitch {
        0 => width * height * bytes_per_pixel,
        _ => pitch * (height - 1) + width * bytes_per_pixel,
    }
}

/// `turbojpeg.h`: "TurboJPEG will use scaling in the JPEG decompressor to
/// generate the largest possible image that will fit within the desired
/// width". No byte lands outside a buffer of the desired size, whatever the
/// size is, and a size that nothing fits into is refused.
#[test]
fn nothing_is_written_outside_the_size_the_caller_gave() {
    let mut decoded: usize = 0;
    let mut refused: usize = 0;
    let mut overruns: Vec<String> = Vec::new();
    for stream in streams() {
        for (width, height) in bounds_of(stream.width, stream.height) {
            for format in stream.formats {
                let bytes_per_pixel: usize = match format {
                    TJPF_RGB => 3,
                    TJPF_GRAY => 1,
                    _ => 4,
                };
                for pitch in [0, stream.width * 8 + 5] {
                    // The buffer's own size: 0 stands for the image's, and a
                    // bound no factor reaches needs no more than the largest
                    // factor gives.
                    let own = |bound: c_int, image: usize| match bound {
                        ..=-1 => None,
                        0 => Some(image),
                        _ => Some((bound as usize).min(image * 2)),
                    };
                    let bytes: usize = match (own(width, stream.width), own(height, stream.height))
                    {
                        (Some(w), Some(h)) => buffer_bytes(w, h, bytes_per_pixel, pitch),
                        _ => 0,
                    };
                    let largest: usize =
                        buffer_bytes(stream.width * 2, stream.height * 2, 4, stream.width * 8 + 5);
                    let mut block: Vec<u8> = vec![UNTOUCHED; bytes + largest];
                    let handle: *mut c_void = tj3Init(TJINIT_DECOMPRESS);
                    // SAFETY: a live handle and stream. The block is `largest`
                    // bytes longer than the buffer the call is told about, so
                    // even the whole image at 2/1 stays inside it.
                    let rc: c_int = unsafe {
                        tjDecompress2(
                            handle,
                            stream.jpeg.as_ptr(),
                            stream.jpeg.len() as ULong,
                            block.as_mut_ptr(),
                            width,
                            pitch as c_int,
                            height,
                            format,
                            0,
                        )
                    };
                    let written: usize = block
                        .iter()
                        .rposition(|&byte: &u8| byte != UNTOUCHED)
                        .map_or(0, |last: usize| last + 1);
                    match rc {
                        0 => decoded += 1,
                        _ => {
                            refused += 1;
                            assert_eq!(written, 0, "{} was refused and written", stream.label);
                            // SAFETY: a live handle.
                            let text: String = unsafe { error_text(handle) };
                            assert_ne!(text, "No error", "{} {width}x{height}", stream.label);
                        }
                    }
                    if written > bytes {
                        overruns.push(format!(
                            "{} into {width}x{height}, format {format}, pitch {pitch}: {} bytes past \
                             a buffer of {bytes}",
                            stream.label,
                            written - bytes
                        ));
                    }
                    // SAFETY: a live handle, not used again.
                    unsafe { tj3Destroy(handle) };
                }
            }
        }
    }
    assert!(
        overruns.is_empty(),
        "{} of {decoded} decodes wrote past the buffer, for example\n{}",
        overruns.len(),
        overruns[..overruns.len().min(8)].join("\n")
    );
    assert!(
        decoded > 1000 && refused > 500,
        "{decoded} decoded, {refused} refused"
    );
}

/// The oracle's `main`, on this crate's exports.
fn our_trace(streams: &[Stream]) -> String {
    let flags: [c_int; 5] = [
        0,
        TJFLAG_BOTTOMUP,
        TJFLAG_FASTUPSAMPLE | TJFLAG_FASTDCT,
        TJFLAG_BOTTOMUP
            | TJFLAG_NOREALLOC
            | TJFLAG_STOPONWARNING
            | TJFLAG_PROGRESSIVE
            | TJFLAG_LIMITSCANS,
        0,
    ];
    let mut trace: String = String::new();
    for stream in streams {
        let (jpeg, size): (*const u8, usize) = (stream.jpeg.as_ptr(), stream.jpeg.len());
        let wide: usize = stream.width * 8 + 5;
        let mut block: Vec<u8> = vec![0; wide * stream.height * 2 + 64];
        for (width, height) in bounds_of(stream.width, stream.height) {
            for format in stream.formats {
                for pitch in [0, wide as c_int] {
                    for (set, &flags) in flags.iter().enumerate() {
                        let handle: *mut c_void = tj3Init(TJINIT_DECOMPRESS);
                        block.fill(UNTOUCHED);
                        // SAFETY: a live handle and stream, and a block that
                        // holds the image at 2/1 with the wider pitch.
                        unsafe {
                            if set == 4 {
                                let corner: TjRegion = TjRegion {
                                    x: 0,
                                    y: 0,
                                    w: 1,
                                    h: 1,
                                };
                                tj3DecompressHeader(handle, jpeg, size);
                                tj3SetCroppingRegion(handle, corner);
                            }
                            let rc: c_int = tjDecompress2(
                                handle,
                                jpeg,
                                size as ULong,
                                block.as_mut_ptr(),
                                width,
                                pitch,
                                height,
                                format,
                                flags,
                            );
                            let text: String = match rc {
                                0 => String::new(),
                                _ => error_text(handle),
                            };
                            trace.push_str(&format!(
                                "{} {width}x{height} format {format} pitch {pitch} set {set}: {rc} \
                                 {:016x} {} |",
                                stream.label,
                                fnv1a(&block),
                                if text.starts_with("tjDecompress2()") { &text } else { "" }
                            ));
                            for param in PARAMS {
                                trace.push_str(&format!(" {}", tj3Get(handle, param)));
                            }
                            if rc == 0 {
                                block.fill(UNTOUCHED);
                                let rc: c_int = tj3Decompress8(
                                    handle,
                                    jpeg,
                                    size,
                                    block.as_mut_ptr(),
                                    0,
                                    format,
                                );
                                trace.push_str(&format!(" | {rc} {:016x}", fnv1a(&block)));
                            }
                            trace.push('\n');
                            tj3Destroy(handle);
                        }
                    }
                }
            }
        }
    }
    trace
}

/// The factor, the pixels, the refusals, the parameters the flags set and
/// what is left on the handle are stock TurboJPEG's.
#[test]
fn every_bound_and_flag_does_what_stock_turbojpeg_does() {
    let Some(oracle) = helpers::build_oracle("legacy_decompress_oracle") else {
        eprintln!(
            "SKIP: no TurboJPEG 3 development install found; the C oracle for \
             P4-351 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a \
             hard failure."
        );
        return;
    };
    let workdir: PathBuf =
        std::env::temp_dir().join(format!("libjpeg_turbo_rs_p4351_{}", std::process::id()));
    std::fs::create_dir_all(&workdir).expect("create the oracle's directory");
    let streams: Vec<Stream> = streams();
    let mut args: Vec<&str> = vec![workdir.to_str().expect("a UTF-8 path")];
    for stream in &streams {
        std::fs::write(workdir.join(format!("{}.jpg", stream.label)), &stream.jpeg)
            .expect("write a stream");
        args.push(stream.label);
    }
    let stock: String = helpers::run_oracle(&oracle, &args);
    let _ = std::fs::remove_dir_all(&workdir);
    let ours: String = our_trace(&streams);

    assert_eq!(ours.lines().count(), streams.len() * 76 * 2 * 2 * 5);
    assert_eq!(stock.lines().count(), ours.lines().count());
    let different: Vec<String> = stock
        .lines()
        .zip(ours.lines())
        .filter(|(stock, ours)| stock != ours)
        .map(|(stock, ours)| format!("stock: {stock}\nours:  {ours}"))
        .collect();
    assert!(
        different.is_empty(),
        "{} of {} calls differ, for example\n{}",
        different.len(),
        stock.lines().count(),
        different[..different.len().min(6)].join("\n")
    );
    for refusal in [
        "Could not scale down to desired image dimensions",
        "Cannot use decompression scaling with lossless JPEG images",
        "Invalid argument",
    ] {
        assert!(
            stock.contains(refusal),
            "no call was refused with {refusal:?}"
        );
    }
}

/// The order of the factors decides which one is used when several fit, so the
/// table is stock's in its order (`turbojpeg.c:199-217`).
#[test]
fn the_table_of_factors_starts_with_the_largest() {
    let sizes: Vec<usize> = ScalingFactor::SUPPORTED
        .iter()
        .map(|factor: &ScalingFactor| factor.scale_dim(8))
        .collect();
    assert_eq!(sizes, (1..=16).rev().collect::<Vec<usize>>());
}

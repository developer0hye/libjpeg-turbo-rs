//! P4-352: `tj3Decompress12` writes no byte outside the size the scaling
//! factor gives, and neither do its 8- and 16-bit siblings.
//!
//! `turbojpeg.h:2079-2098` has the caller provide `dstBuf` for the scaled
//! image, or for the cropping region. The 12-bit decoder has only the
//! full-size inverse DCT, so `tj3Decompress12` wrote the whole image whatever
//! the factor was: past the end of the buffer at every factor below 1/1. It
//! refuses such a factor now (the missing decode is P4-219).
//!
//! `examples/precision_scaling_oracle.c` prints the result of the same calls
//! on stock TurboJPEG, the untouched bytes included.

use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_short, c_void, CStr};
use std::path::PathBuf;

mod helpers;

use libjpeg_turbo_rs_capi::inner::precision::{compress_12bit, compress_lossless_arbitrary};
use libjpeg_turbo_rs_capi::inner::{Encoder, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::{
    tj3Decompress12, tj3Decompress16, tj3Decompress8, tj3DecompressHeader, tj3Destroy, tj3Get,
    tj3GetErrorStr, tj3GetScalingFactors, tj3Init, tj3SetCroppingRegion, tj3SetScalingFactor,
    TjRegion, TjScalingFactor,
};

const TJINIT_DECOMPRESS: c_int = 1;
const TJPF_RGB: c_int = 0;
const TJPF_GRAY: c_int = 6;
const TJPARAM_SUBSAMP: c_int = 4;
const TJPARAM_JPEGWIDTH: c_int = 5;
const TJPARAM_JPEGHEIGHT: c_int = 6;
const TJPARAM_PRECISION: c_int = 7;

/// `tjMCUWidth` (`turbojpeg.h:247`).
const MCU_WIDTH: [c_int; 9] = [8, 16, 16, 8, 8, 32, 8, 32, 16];

/// What the block holds before a call.
const UNTOUCHED: u8 = 0xA5;

struct Stream {
    label: &'static str,
    width: usize,
    height: usize,
    components: usize,
    lossless: bool,
    jpeg: Vec<u8>,
}

/// A deterministic image with texture, below `limit`.
fn samples(width: usize, height: usize, components: usize, limit: usize) -> Vec<u16> {
    (0..width * height * components)
        .map(|i: usize| {
            let (x, y) = ((i / components) % width, i / (components * width));
            ((x * 97 + y * 211 + (i % components) * 640 + (x * y) % 17 * 9) % limit) as u16
        })
        .collect()
}

/// Every precision and coding process that reaches the three entry points.
fn streams() -> Vec<Stream> {
    let mut streams: Vec<Stream> = Vec::new();
    for (label, width, height, components, subsampling) in [
        ("deep_gray", 33, 21, 1, Subsampling::S444),
        ("deep_444", 40, 24, 3, Subsampling::S444),
        ("deep_420", 50, 34, 3, Subsampling::S420),
        ("deep_one", 1, 1, 1, Subsampling::S444),
    ] {
        let deep: Vec<i16> = samples(width, height, components, 4096)
            .into_iter()
            .map(|sample: u16| sample as i16)
            .collect();
        streams.push(Stream {
            label,
            width,
            height,
            components,
            lossless: false,
            jpeg: compress_12bit(&deep, width, height, components, 90, subsampling)
                .expect("encode 12 bits"),
        });
    }
    for (label, components, precision) in [
        ("deep_lossless", 3, 12),
        ("wide_gray", 1, 16),
        ("wide_rgb", 3, 16),
    ] {
        let wide: Vec<u16> = samples(35, 19, components, 1 << precision);
        streams.push(Stream {
            label,
            width: 35,
            height: 19,
            components,
            lossless: true,
            jpeg: compress_lossless_arbitrary(&wide, 35, 19, components, precision, 1, 0)
                .expect("encode a lossless stream"),
        });
    }
    let shallow: Vec<u8> = samples(50, 34, 3, 256)
        .into_iter()
        .map(|sample: u16| sample as u8)
        .collect();
    let encoder = || Encoder::new(&shallow, 50, 34, PixelFormat::Rgb);
    for (label, lossless, encoder) in [
        (
            "eight",
            false,
            encoder().sampling_factors(vec![(2, 2), (1, 1), (1, 1)]),
        ),
        ("eight_lossless", true, encoder().lossless(true)),
    ] {
        streams.push(Stream {
            label,
            width: 50,
            height: 34,
            components: 3,
            lossless,
            jpeg: encoder.encode().expect("encode 8 bits"),
        });
    }
    streams
}

fn factors() -> [TjScalingFactor; 16] {
    let mut count: c_int = 0;
    // SAFETY: `count` is a live out-parameter.
    let table: *mut TjScalingFactor = unsafe { tj3GetScalingFactors(&mut count) };
    assert_eq!(count, 16);
    // SAFETY: the table holds `count` entries.
    unsafe { std::slice::from_raw_parts(table, 16) }
        .try_into()
        .expect("sixteen factors")
}

/// `TJSCALED`.
fn scaled(size: usize, factor: TjScalingFactor) -> usize {
    (size * factor.num as usize).div_ceil(factor.denom as usize)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(14_695_981_039_346_656_037, |hash: u64, &byte: &u8| {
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

/// One call of one of the three entry points.
struct Call {
    /// The oracle's line up to the results.
    name: String,
    /// What the oracle prints: region accepted, return value, digest.
    results: String,
    rc: c_int,
    /// The refusal, or empty.
    text: String,
    /// Bytes written, counted to the last one that changed.
    written: usize,
    /// The bytes the caller has to provide by `turbojpeg.h:2079-2098`.
    provided: usize,
}

/// The oracle's `main`, on this crate's exports.
fn our_calls(streams: &[Stream]) -> Vec<Call> {
    let mut calls: Vec<Call> = Vec::new();
    for stream in streams {
        let (jpeg, size): (*const u8, usize) = (stream.jpeg.as_ptr(), stream.jpeg.len());
        let wide: usize = stream.width * 8 + 5;
        // 16-bit elements, so that the block is aligned for every entry point.
        let mut block: Vec<u16> = vec![0; wide * stream.height * 2 + 32];
        let format: c_int = if stream.components == 1 {
            TJPF_GRAY
        } else {
            TJPF_RGB
        };
        for bits in [8, 12, 16] {
            for factor in factors() {
                for cropped in [false, true] {
                    for pitch in [0, wide] {
                        block.fill(u16::from_ne_bytes([UNTOUCHED; 2]));
                        let handle: *mut c_void = tj3Init(TJINIT_DECOMPRESS);
                        let mut region_rc: c_int = 0;
                        let (mut width, mut height): (usize, usize) = if stream.lossless {
                            (stream.width, stream.height)
                        } else {
                            (scaled(stream.width, factor), scaled(stream.height, factor))
                        };
                        // SAFETY: a live handle and stream, and a block that
                        // holds the image at 2/1 with the wider pitch, two
                        // bytes a sample.
                        let rc: c_int = unsafe {
                            assert_eq!(tj3DecompressHeader(handle, jpeg, size), 0);
                            assert_eq!(tj3SetScalingFactor(handle, factor), 0);
                            if cropped {
                                let mcu: c_int =
                                    MCU_WIDTH[tj3Get(handle, TJPARAM_SUBSAMP) as usize];
                                region_rc = tj3SetCroppingRegion(
                                    handle,
                                    TjRegion {
                                        x: scaled(mcu as usize, factor) as c_int,
                                        y: 1,
                                        w: 2,
                                        h: 3,
                                    },
                                );
                                if region_rc == 0 {
                                    (width, height) = (2, 3);
                                }
                            }
                            let (block, pitch): (*mut u16, c_int) =
                                (block.as_mut_ptr(), pitch as c_int);
                            match bits {
                                8 => {
                                    tj3Decompress8(handle, jpeg, size, block.cast(), pitch, format)
                                }
                                12 => tj3Decompress12(
                                    handle,
                                    jpeg,
                                    size,
                                    block.cast::<c_short>(),
                                    pitch,
                                    format,
                                ),
                                _ => tj3Decompress16(handle, jpeg, size, block, pitch, format),
                            }
                        };
                        // SAFETY: a live handle.
                        let text: String = match rc {
                            0 => String::new(),
                            _ => unsafe { error_text(handle) },
                        };
                        // SAFETY: a live handle, not used again.
                        unsafe { tj3Destroy(handle) };
                        let bytes: Vec<u8> = block
                            .iter()
                            .flat_map(|sample: &u16| sample.to_ne_bytes())
                            .collect();
                        let row: usize = width * stream.components;
                        let extent: usize = match pitch {
                            0 => row * height,
                            _ => pitch * (height - 1) + row,
                        };
                        calls.push(Call {
                            name: format!(
                                "{} tj3Decompress{bits} {}/{} crop {} pitch {pitch}",
                                stream.label,
                                factor.num,
                                factor.denom,
                                c_int::from(cropped)
                            ),
                            results: format!("{region_rc} {rc} {:016x}", fnv1a(&bytes)),
                            rc,
                            text,
                            written: bytes
                                .iter()
                                .rposition(|&byte: &u8| byte != UNTOUCHED)
                                .map_or(0, |last: usize| last + 1),
                            provided: extent * if bits == 8 { 1 } else { 2 },
                        });
                    }
                }
            }
        }
    }
    calls
}

/// No call writes a byte outside the size `turbojpeg.h` documents for it, and
/// a refused one writes none at all.
#[test]
fn nothing_is_written_outside_the_scaled_or_cropped_size() {
    let calls: Vec<Call> = our_calls(&streams());
    let overruns: Vec<String> = calls
        .iter()
        .filter(|call: &&Call| call.written > call.provided)
        .map(|call: &Call| {
            format!(
                "{}: {} bytes past a buffer of {}",
                call.name,
                call.written - call.provided,
                call.provided
            )
        })
        .collect();
    assert!(
        overruns.is_empty(),
        "{} of {} calls wrote past the buffer, for example\n{}",
        overruns.len(),
        calls.len(),
        overruns[..overruns.len().min(8)].join("\n")
    );
    for call in &calls {
        assert!(
            call.rc == 0 || (call.written == 0 && !call.text.is_empty()),
            "{}: refused after {} bytes, with {:?}",
            call.name,
            call.written,
            call.text
        );
    }
}

/// Every call either does what stock TurboJPEG does, byte for byte, or is one
/// of the refusals listed here, each a decode that this crate does not have.
#[test]
fn every_factor_does_what_stock_turbojpeg_does_or_is_a_known_refusal() {
    let Some(oracle) = helpers::build_oracle("precision_scaling_oracle") else {
        eprintln!(
            "SKIP: no TurboJPEG 3 development install found; the C oracle for \
             P4-352 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a \
             hard failure."
        );
        return;
    };
    let workdir: PathBuf =
        std::env::temp_dir().join(format!("libjpeg_turbo_rs_p4352_{}", std::process::id()));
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
    let ours: Vec<Call> = our_calls(&streams);
    assert_eq!(ours.len(), streams.len() * 3 * 16 * 2 * 2);
    assert_eq!(stock.lines().count(), ours.len());

    let mut refusals: BTreeMap<String, usize> = BTreeMap::new();
    let mut different: Vec<String> = Vec::new();
    for (stock, ours) in stock.lines().zip(&ours) {
        let line: String = format!("{}: {}", ours.name, ours.results);
        if stock == line {
            continue;
        }
        // The same call, with the same region: only the decode may differ.
        if ours.rc == 0 || !stock.starts_with(&format!("{}: ", ours.name)) {
            different.push(format!("stock: {stock}\nours:  {line} {}", ours.text));
            continue;
        }
        *refusals.entry(ours.text.clone()).or_default() += 1;
    }
    assert!(
        different.is_empty(),
        "{} of {} calls differ, for example\n{}",
        different.len(),
        ours.len(),
        different[..different.len().min(6)].join("\n")
    );
    // Two pitches for each of the following; a region that stock refuses (it
    // does not fit the image at 1/8, or the frame is lossless or 1x1) leaves
    // the image uncropped.
    let known: BTreeMap<String, usize> = [
        // The four 12-bit streams at the 15 factors other than 1/1, and the
        // 17 cells where their region was refused. The one of a single pixel
        // is served at the 7 factors below 1/1, with a refused region too.
        (
            "scaling is not implemented for 12-bit decompression (P4-219)",
            2 * (4 * 15 + 17 - 2 * 7),
        ),
        // Three 12-bit streams and the 8-bit one at 16 factors, less the two
        // that do not fit.
        (
            "cropping is not implemented for 12-bit decompression (P4-219)",
            2 * (4 * 16 - 2),
        ),
        // P4-171.
        ("decompress_12bit requires precision=12, got 8", 2 * 16),
        (
            "decompress_12bit does not support lossless JPEG",
            2 * 2 * 16,
        ),
    ]
    .into_iter()
    .map(|(reason, count): (&str, usize)| {
        (
            format!("tj3Decompress12: unsupported feature: {reason}"),
            count,
        )
    })
    .collect();
    assert_eq!(refusals, known, "what stock decodes and this crate refuses");
}

/// A refused factor changes nothing else on the handle: the header's
/// parameters are published, and the image decodes once the factor is 1/1.
#[test]
fn the_image_decodes_once_the_factor_is_removed() {
    let streams: Vec<Stream> = streams();
    let stream: &Stream = &streams[1];
    let (jpeg, size): (*const u8, usize) = (stream.jpeg.as_ptr(), stream.jpeg.len());
    let decode = |factors: &[TjScalingFactor]| -> (Vec<c_int>, Vec<i16>) {
        let mut block: Vec<i16> = vec![0; stream.width * stream.height * 3];
        let handle: *mut c_void = tj3Init(TJINIT_DECOMPRESS);
        let mut results: Vec<c_int> = Vec::new();
        for &factor in factors {
            // SAFETY: a live handle and stream, and a block for the whole
            // image, which is the largest these factors give.
            unsafe {
                assert_eq!(tj3SetScalingFactor(handle, factor), 0);
                results.push(tj3Decompress12(
                    handle,
                    jpeg,
                    size,
                    block.as_mut_ptr(),
                    0,
                    TJPF_RGB,
                ));
                for param in [TJPARAM_JPEGWIDTH, TJPARAM_JPEGHEIGHT, TJPARAM_PRECISION] {
                    results.push(tj3Get(handle, param));
                }
            }
        }
        // SAFETY: a live handle, not used again.
        unsafe { tj3Destroy(handle) };
        (results, block)
    };
    let factor = |num: c_int, denom: c_int| TjScalingFactor { num, denom };
    let (plain, whole): (Vec<c_int>, Vec<i16>) = decode(&[factor(1, 1)]);
    assert_eq!(plain, [0, 40, 24, 12]);
    let (results, after): (Vec<c_int>, Vec<i16>) = decode(&[factor(1, 2), factor(1, 1)]);
    assert_eq!(results, [-1, 40, 24, 12, 0, 40, 24, 12]);
    assert_eq!(after, whole);
}

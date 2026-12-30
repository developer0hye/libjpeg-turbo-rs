//! P4-360: the TurboJPEG functions decode a file that leaves out Huffman
//! tables, as Motion-JPEG frames do.
//!
//! `tj3Decompress8` saves the file's markers by default (`TJPARAM_SAVEMARKERS`
//! 2), and saving them lost the standard tables that stand in for the missing
//! ones (`Decoder::save_markers`). `tj3Transform` never had them. The classic
//! calls are in `capi_p4_353_classic_scaled_rows.rs`, beside their stock
//! oracle; `tests/regression_p4_360_missing_huffman_tables.rs` of the root
//! crate has the comparison with stock `djpeg` and `jpegtran`.

use std::ffi::{c_int, c_void, CStr};

use libjpeg_turbo_rs_capi::inner::{Encoder, PixelFormat, Subsampling};
use libjpeg_turbo_rs_capi::transform::TJXOP_HFLIP;
use libjpeg_turbo_rs_capi::{
    tj3Decompress8, tj3DecompressToYUV8, tj3Destroy, tj3Free, tj3GetErrorStr, tj3Init, tj3Set,
    tj3Transform, tj3YUVBufSize, tjDecompress2, TjTransform,
};

#[path = "support/unsigned_long.rs"]
mod unsigned_long;
use unsigned_long::ULong;

const TJINIT_TRANSFORM: c_int = 2;
const TJPARAM_SAVEMARKERS: c_int = 25;
const TJPF_RGB: c_int = 0;

const WIDTH: usize = 101;
const HEIGHT: usize = 75;

/// A file of each sampling, with its `TJSAMP_*`.
fn files() -> Vec<(c_int, Vec<u8>)> {
    let rgb: Vec<u8> = (0..WIDTH * HEIGHT * 3)
        .map(|i: usize| ((i * 7 + i / WIDTH * 13 + i % 17) % 256) as u8)
        .collect();
    [
        (0, Subsampling::S444),
        (1, Subsampling::S422),
        (2, Subsampling::S420),
    ]
    .into_iter()
    .map(|(samp, sampling)| {
        let file: Vec<u8> = Encoder::new(&rgb, WIDTH, HEIGHT, PixelFormat::Rgb)
            .subsampling(sampling)
            .encode()
            .expect("encode a file");
        (samp, file)
    })
    .collect()
}

/// The file without its DHT segments, and without each one of them.
fn stripped(jpeg: &[u8]) -> Vec<(String, Vec<u8>)> {
    let without = |missing: Option<usize>| -> (usize, Vec<u8>) {
        let (mut kept, mut at, mut tables): (Vec<u8>, usize, usize) = (vec![0xFF, 0xD8], 2, 0);
        while jpeg[at + 1] != 0xDA {
            let end: usize = at + 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
            let is_table: bool = jpeg[at + 1] == 0xC4;
            if !is_table || missing.is_some_and(|missing: usize| missing != tables) {
                kept.extend_from_slice(&jpeg[at..end]);
            }
            tables += usize::from(is_table);
            at = end;
        }
        kept.extend_from_slice(&jpeg[at..]);
        (tables, kept)
    };
    let (tables, none) = without(None);
    assert_eq!(tables, 4, "one DHT segment to a table");
    let mut files: Vec<(String, Vec<u8>)> = vec![("no DHT".to_string(), none)];
    files.extend((0..tables).map(|table: usize| {
        let (_, jpeg) = without(Some(table));
        (format!("DHT {table} missing"), jpeg)
    }));
    files
}

/// What a call writes into `size` bytes, or the handle's error text.
fn written(size: usize, call: impl Fn(*mut c_void, *mut u8) -> c_int) -> Result<Vec<u8>, String> {
    let mut block: Vec<u8> = vec![0; size];
    let handle: *mut c_void = tj3Init(TJINIT_TRANSFORM);
    let rc: c_int = call(handle, block.as_mut_ptr());
    // SAFETY: a live handle; its text is copied before it is destroyed.
    let text: String = unsafe {
        let text: String = CStr::from_ptr(tj3GetErrorStr(handle))
            .to_string_lossy()
            .into_owned();
        tj3Destroy(handle);
        text
    };
    match rc {
        0 => Ok(block),
        _ => Err(text),
    }
}

/// Everything the library makes of one file: pixels with each setting of
/// `TJPARAM_SAVEMARKERS`, pixels through the legacy call, planes, and the
/// flipped file.
fn results(samp: c_int, jpeg: &[u8]) -> Vec<(String, Result<Vec<u8>, String>)> {
    let (data, size): (*const u8, usize) = (jpeg.as_ptr(), jpeg.len());
    let (width, height): (c_int, c_int) = (WIDTH as c_int, HEIGHT as c_int);
    let pixels: usize = WIDTH * HEIGHT * 3;
    let mut results: Vec<(String, Result<Vec<u8>, String>)> = Vec::new();
    // SAFETY of the calls below: a live handle and file, and a block of the
    // size that the function documents.
    for save in 0..=4 {
        results.push((
            format!("tj3Decompress8, SAVEMARKERS {save}"),
            written(pixels, |handle, block| unsafe {
                tj3Set(handle, TJPARAM_SAVEMARKERS, save);
                tj3Decompress8(handle, data, size, block, 0, TJPF_RGB)
            }),
        ));
    }
    results.push((
        "tjDecompress2".to_string(),
        written(pixels, |handle, block| unsafe {
            let size: ULong = size as ULong;
            tjDecompress2(handle, data, size, block, width, 0, height, TJPF_RGB, 0)
        }),
    ));
    results.push((
        "tj3DecompressToYUV8".to_string(),
        written(
            tj3YUVBufSize(width, 1, height, samp),
            |handle, block| unsafe { tj3DecompressToYUV8(handle, data, size, block, 1) },
        ),
    ));
    let flipped = std::cell::RefCell::new(Vec::new());
    let transformed: Result<Vec<u8>, String> = written(0, |handle, _| unsafe {
        let mut transform: TjTransform = std::mem::zeroed();
        transform.op = TJXOP_HFLIP;
        let (mut output, mut output_size): (*mut u8, usize) = (std::ptr::null_mut(), 0);
        let rc: c_int = tj3Transform(
            handle,
            data,
            size,
            1,
            &mut output,
            &mut output_size,
            &transform,
        );
        if rc == 0 {
            flipped
                .borrow_mut()
                .extend_from_slice(std::slice::from_raw_parts(output, output_size));
            tj3Free(output.cast());
        }
        rc
    });
    results.push((
        "tj3Transform".to_string(),
        transformed.map(|_| flipped.into_inner()),
    ));
    results
}

#[test]
fn a_file_without_huffman_tables_gives_what_the_whole_file_gives() {
    let mut other: Vec<String> = Vec::new();
    for (samp, whole) in files() {
        let expected = results(samp, &whole);
        assert!(expected.iter().all(|(_, result)| result.is_ok()));
        for (missing, jpeg) in stripped(&whole) {
            for ((call, expected), (_, result)) in expected.iter().zip(results(samp, &jpeg)) {
                if *expected != result {
                    let what: String = result.err().unwrap_or("other bytes".to_string());
                    other.push(format!("TJSAMP {samp}, {missing}, {call}: {what}"));
                }
            }
        }
    }
    assert!(
        other.is_empty(),
        "{} of 120 calls failed, for example\n{}",
        other.len(),
        other[..other.len().min(8)].join("\n")
    );
}

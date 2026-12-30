//! P4-374: a compressor never reports a file that it did not write.
//!
//! Raw data with sampling factors that the encoder does not have, for example
//! 3x1, made `jpeg_finish_compress` panic. The guard at the C boundary caught
//! that and returned, which looks like success to the caller of a function
//! without a return value. What the caller then took for a JPEG file was the
//! block that `jpeg_mem_dest` had allocated: 4,096 bytes that the process had
//! freed before. Factors outside 1 to 4 were accepted too, and for a negative
//! one the library read row pointers that the application had not set.
//!
//! The first test needs no C library. `examples/sampling_factors_oracle.c` asks
//! the same questions of stock libjpeg-turbo and of this crate's library.

use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::os::raw::c_ulong;

use libjpeg_turbo_rs_capi::jpeglib::{
    jpeg_CreateCompress, jpeg_destroy_compress, jpeg_finish_compress, jpeg_mem_dest,
    jpeg_set_defaults, jpeg_start_compress, jpeg_std_error, jpeg_write_raw_data,
    JpegCompressPublic, JpegErrorMgr,
};

#[path = "support/cdylib.rs"]
#[cfg(unix)]
mod cdylib;
#[cfg(unix)]
mod helpers;

const JPEG_LIB_VERSION: c_int = 80;
const JCS_YCBCR: c_int = 3;
const JERR_BAD_SAMPLING: c_int = 19;
const JERR_BAD_STATE: c_int = 21;
const DCTSIZE: usize = 8;
const WIDTH: usize = 100;
const HEIGHT: usize = 40;

extern "C" {
    fn free(ptr: *mut c_void);
}

thread_local! {
    static RAISED: Cell<Option<c_int>> = const { Cell::new(None) };
}

/// Records the first code and returns, which C applications rarely do. The
/// calls after it must do no harm.
unsafe extern "C" fn recording_error_exit(cinfo: *mut c_void) {
    // SAFETY: `err` is the first field of the object.
    unsafe {
        let err: *mut JpegErrorMgr = (cinfo as *const *mut JpegErrorMgr).read();
        let code: c_int = (*err).msg_code;
        RAISED.with(|raised: &Cell<Option<c_int>>| raised.set(raised.get().or(Some(code))));
    }
}

unsafe extern "C" fn quiet_output_message(_cinfo: *mut c_void) {}

/// What an application may do beside choosing the factors.
#[derive(Clone, Copy, PartialEq)]
enum Twist {
    Nothing,
    OtherFactorsBeforeFinish,
    RefusedStartBefore,
}

/// # Safety
///
/// `cinfo` is a compressor of three components after `jpeg_set_defaults`.
unsafe fn set_factors(cinfo: *mut JpegCompressPublic, factors: [(c_int, c_int); 3]) {
    for (index, (h, v)) in factors.into_iter().enumerate() {
        // SAFETY: `jpeg_set_defaults` allocated ten entries.
        unsafe {
            (*(*cinfo).comp_info.add(index)).h_samp_factor = h;
            (*(*cinfo).comp_info.add(index)).v_samp_factor = v;
        }
    }
}

/// The file for raw data with these factors, or the first error.
fn compress_raw(factors: [(c_int, c_int); 3], twist: Twist) -> Result<Vec<u8>, c_int> {
    RAISED.with(|raised: &Cell<Option<c_int>>| raised.set(None));
    // SAFETY: a C caller's sequence. The structs are zeroed C structs, and
    // `samples`, `buffer` and `size` outlive the calls that use them.
    unsafe {
        let mut err: Box<JpegErrorMgr> = Box::new(std::mem::zeroed());
        let mut cinfo: Box<JpegCompressPublic> = Box::new(std::mem::zeroed());
        jpeg_std_error(&mut *err);
        err.error_exit = Some(recording_error_exit);
        err.output_message = Some(quiet_output_message);
        cinfo.err = &mut *err;
        let cinfo: *mut JpegCompressPublic = Box::into_raw(cinfo);
        let cv: *mut c_void = cinfo.cast();
        jpeg_CreateCompress(
            cv,
            JPEG_LIB_VERSION,
            std::mem::size_of::<JpegCompressPublic>(),
        );
        let mut buffer: *mut u8 = std::ptr::null_mut();
        let mut size: c_ulong = 0;
        jpeg_mem_dest(cv, &mut buffer, &mut size);
        (*cinfo).image_width = WIDTH as u32;
        (*cinfo).image_height = HEIGHT as u32;
        (*cinfo).input_components = 3;
        (*cinfo).in_color_space = JCS_YCBCR;
        jpeg_set_defaults(cv);
        (*cinfo).raw_data_in = 1;
        // Room for the largest valid factors, whatever these are.
        let mut samples: Vec<u8> = vec![77; WIDTH + 4 * DCTSIZE];
        let mut rows: [*mut u8; 4 * DCTSIZE] = [samples.as_mut_ptr(); 4 * DCTSIZE];
        let mut planes: [*mut *mut u8; 3] = [rows.as_mut_ptr(); 3];
        if twist == Twist::RefusedStartBefore {
            set_factors(cinfo, [(0, 1), (1, 1), (1, 1)]);
            jpeg_start_compress(cv, 1);
            assert_eq!(RAISED.with(Cell::take), Some(JERR_BAD_SAMPLING));
            // No image has begun, so there is none to take rows for.
            jpeg_write_raw_data(cv, planes.as_mut_ptr(), 4 * DCTSIZE as u32);
            assert_eq!(RAISED.with(Cell::take), Some(JERR_BAD_STATE));
        }
        set_factors(cinfo, factors);
        jpeg_start_compress(cv, 1);
        let max_v: usize = factors.iter().map(|&(_, v)| v).max().unwrap_or(1).max(1) as usize;
        while RAISED.with(Cell::get).is_none() && (*cinfo).next_scanline < HEIGHT as u32 {
            let lines: u32 = (max_v * DCTSIZE) as u32;
            if jpeg_write_raw_data(cv, planes.as_mut_ptr(), lines) == 0 {
                break;
            }
        }
        if twist == Twist::OtherFactorsBeforeFinish {
            set_factors(cinfo, [(1, 1); 3]);
        }
        if RAISED.with(Cell::get).is_none() {
            jpeg_finish_compress(cv);
        }
        let result: Result<Vec<u8>, c_int> = match RAISED.with(Cell::get) {
            Some(code) => Err(code),
            None => Ok(std::slice::from_raw_parts(buffer, size as usize).to_vec()),
        };
        jpeg_destroy_compress(cv);
        drop(Box::from_raw(cinfo));
        free(buffer.cast());
        result
    }
}

fn assert_is_a_file(file: &[u8], label: &str) {
    assert!(
        file.starts_with(&[0xFF, 0xD8]) && file.ends_with(&[0xFF, 0xD9]),
        "{label}: success without a file, {} bytes beginning with {:02x?}",
        file.len(),
        &file[..file.len().min(8)]
    );
}

/// Every pair of factors for each component gives a file or an error.
#[test]
fn raw_data_gives_a_file_or_an_error() {
    let (mut files, mut errors): (usize, usize) = (0, 0);
    for h in 0..=5 {
        for v in 0..=5 {
            for (chroma_h, chroma_v) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
                let factors: [(c_int, c_int); 3] = [(h, v), (chroma_h, chroma_v), (1, 1)];
                match compress_raw(factors, Twist::Nothing) {
                    Ok(file) => {
                        assert_is_a_file(&file, &format!("{factors:?}"));
                        files += 1;
                    }
                    Err(_) => errors += 1,
                }
            }
        }
    }
    // The eight subsamplings of TurboJPEG.
    assert_eq!((files, errors), (8, 136));
}

/// The factors count that the image started with. An application may write
/// those of its next image before it finishes this one.
#[test]
fn factors_written_after_the_start_do_not_change_the_file() {
    let factors: [(c_int, c_int); 3] = [(2, 2), (1, 1), (1, 1)];
    let file: Vec<u8> = compress_raw(factors, Twist::Nothing).expect("4:2:0 raw data");
    assert_is_a_file(&file, "4:2:0");
    let changed: Result<Vec<u8>, c_int> = compress_raw(factors, Twist::OtherFactorsBeforeFinish);
    assert_eq!(changed, Ok(file));
}

/// An application may handle the error, correct the factors and start again.
#[test]
fn a_refused_start_can_be_repeated() {
    let factors: [(c_int, c_int); 3] = [(2, 2), (1, 1), (1, 1)];
    let file: Vec<u8> = compress_raw(factors, Twist::Nothing).expect("4:2:0 raw data");
    let after_refusal: Result<Vec<u8>, c_int> = compress_raw(factors, Twist::RefusedStartBefore);
    assert_eq!(after_refusal, Ok(file));
}

/// One line of the oracle: the image, and what came of it.
#[cfg(unix)]
fn split(line: &str) -> (&str, &str) {
    line.split_once(": ").expect("`image: outcome`")
}

/// Stock libjpeg-turbo writes these images as the application describes them,
/// and this library does not yet. Returns what it does instead.
#[cfg(unix)]
fn known_gap(image: &str) -> Option<&'static str> {
    let (input, rest): (&str, &str) = image.split_once(' ')?;
    let factors: Vec<&str> = rest.split(", ").next()?.split(',').collect();
    let standard: bool = match factors[..] {
        [_, "1x1", "1x1"] => !factors[0].contains('3') && factors[0] != "4x4",
        ["1x1"] => true,
        _ => false,
    };
    match (input, factors.len(), standard) {
        (_, _, true) => None,
        // The factors of a single component mean nothing to a decoder.
        ("rows" | "raw", 1, _) => Some("a file with other factors"),
        ("rows", _, _) => Some("a file with other factors"),
        ("raw" | "raw12", _, _) => Some("error 48"),
        _ => None,
    }
}

/// The files and errors of stock libjpeg-turbo for every pair of factors, for
/// invalid ones, for lossless mode and for a transcode.
#[cfg(unix)]
#[test]
fn a_c_program_gets_the_files_and_errors_of_stock_libjpeg() {
    let Some(stock) = helpers::build_classic_oracle("sampling_factors_oracle") else {
        eprintln!(
            "SKIP: no stock v8 libjpeg development install found; the C oracle for P4-374 \
             cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a hard failure."
        );
        return;
    };
    let include_dirs: Vec<std::path::PathBuf> = helpers::find_libjpeg_dev()
        .expect("the install that built the oracle")
        .include_dirs;
    let ours: std::path::PathBuf = helpers::build_against_shim(
        "sampling_factors_oracle",
        &cdylib::cdylib_path(),
        &include_dirs,
    );
    let stock: String = helpers::run_oracle(&stock, &[]);
    let ours: String = helpers::run_against_shim(&ours, &[]);
    assert_eq!(stock.lines().count(), 274, "{stock}");
    assert_eq!(ours.lines().count(), 274, "{ours}");
    let (mut equal, mut gaps): (usize, usize) = (0, 0);
    for (stock, ours) in stock.lines().zip(ours.lines()) {
        let ((image, expected), (same_image, got)) = (split(stock), split(ours));
        assert_eq!(image, same_image);
        if got == expected {
            equal += 1;
            continue;
        }
        let instead: &str =
            known_gap(image).unwrap_or_else(|| panic!("{image}: stock {expected}, ours {got}"));
        let is_file = |outcome: &str| outcome.contains(" bytes ");
        assert!(
            is_file(expected) && (got == instead || instead.starts_with("a file") && is_file(got)),
            "{image}: stock {expected}, ours {got}, known: {instead}"
        );
        gaps += 1;
    }
    println!("{equal} images as in stock, {gaps} known gaps");
}

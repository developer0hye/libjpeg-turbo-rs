//! P4-361: the `flags` of a TurboJPEG 2.x function set and clear the handle's
//! parameters, so the flags of one call do not act on the next.
//!
//! `tjDecompress2` leaves `TJPARAM_BOTTOMUP` on the handle, as upstream's
//! does. `tjCompress2` and `tjTransform` read `TJFLAG_NOREALLOC` only, so they
//! took what the last call had left: an application that compresses and
//! decompresses on one `tjInitTransform` handle got upside-down files.
#![cfg(unix)]

use std::ffi::{c_int, c_void};
use std::path::PathBuf;

mod helpers;

#[path = "support/cdylib.rs"]
mod cdylib;

use libjpeg_turbo_rs_capi::{
    tj3Free, tj3Get, tjCompress2, tjDecompress2, tjDestroy, tjInitDecompress, tjInitTransform,
};

const TJFLAG_BOTTOMUP: c_int = 2;
const TJFLAG_STOPONWARNING: c_int = 8192;
const TJPARAM_STOPONWARNING: c_int = 0;
const TJPARAM_BOTTOMUP: c_int = 1;
const TJPF_RGB: c_int = 0;
const TJSAMP_444: c_int = 0;

const SIDE: usize = 16;
const ROW: usize = SIDE * 3;

/// `tjCompress2` without flags.
fn compress(handle: *mut c_void, image: &[u8]) -> Vec<u8> {
    let (side, mut jpeg, mut size): (c_int, *mut u8, usize) =
        (SIDE as c_int, std::ptr::null_mut(), 0);
    let source: *const u8 = image.as_ptr();
    // SAFETY: a live handle, a full image, and an output the library allocates
    // and this function frees.
    unsafe {
        let rc: c_int = tjCompress2(
            handle, source, side, 0, side, TJPF_RGB, &mut jpeg, &mut size, TJSAMP_444, 95, 0,
        );
        assert_eq!(rc, 0);
        let copy: Vec<u8> = std::slice::from_raw_parts(jpeg, size).to_vec();
        tj3Free(jpeg.cast());
        copy
    }
}

fn decompress(handle: *mut c_void, jpeg: &[u8], flags: c_int) -> Vec<u8> {
    let (side, mut rows): (c_int, Vec<u8>) = (SIDE as c_int, vec![0; SIDE * ROW]);
    let (data, size): (*const u8, usize) = (jpeg.as_ptr(), jpeg.len());
    // SAFETY: a live handle, a whole file, and a block for the whole image.
    let rc: c_int = unsafe {
        tjDecompress2(
            handle,
            data,
            size,
            rows.as_mut_ptr(),
            side,
            0,
            side,
            TJPF_RGB,
            flags,
        )
    };
    assert_eq!(rc, 0);
    rows
}

/// The review's sequence: decompress with two flags, then compress without any
/// on the same handle. The file has to be the one a fresh handle makes, dark
/// half on top.
#[test]
fn a_decompression_does_not_turn_the_next_file_upside_down() {
    let mut image: Vec<u8> = vec![20; SIDE * ROW];
    image[SIDE / 2 * ROW..].fill(220);
    let handle: *mut c_void = tjInitTransform();
    let before: Vec<u8> = compress(handle, &image);
    decompress(handle, &before, TJFLAG_BOTTOMUP | TJFLAG_STOPONWARNING);
    let after: Vec<u8> = compress(handle, &image);
    // SAFETY: a live handle, read and then destroyed once.
    unsafe {
        assert_eq!(tj3Get(handle, TJPARAM_BOTTOMUP), 0);
        assert_eq!(tj3Get(handle, TJPARAM_STOPONWARNING), 0);
        tjDestroy(handle);
    }
    let reader: *mut c_void = tjInitDecompress();
    let rows: Vec<u8> = decompress(reader, &after, 0);
    // SAFETY: as above.
    unsafe { tjDestroy(reader) };
    assert_eq!((rows[0], rows[rows.len() - 1]), (20, 220), "upside down");
    assert_eq!(before, after);
}

/// `examples/legacy_flags_oracle.c` on stock TurboJPEG and on this crate's
/// library: every function with every flag, on handles with everything off and
/// everything on, and every function after every other one.
#[test]
fn every_flag_does_what_stock_turbojpeg_does() {
    let Some(stock) = helpers::build_oracle("legacy_flags_oracle") else {
        eprintln!(
            "SKIP: no TurboJPEG 3 development install found; the C oracle for \
             P4-361 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a \
             hard failure."
        );
        return;
    };
    let include_dir: PathBuf = helpers::find_turbojpeg_dev()
        .expect("the install that built the oracle")
        .include_dir;
    let ours: PathBuf = helpers::build_against_shim(
        "legacy_flags_oracle",
        &cdylib::cdylib_path(),
        &[include_dir],
    );
    let workdir: tempfile::TempDir = tempfile::tempdir().expect("create the oracle's directory");
    let args: [&str; 1] = [workdir.path().to_str().expect("a UTF-8 path")];
    let stock: String = helpers::run_oracle(&stock, &args);
    let ours: String = helpers::run_against_shim(&ours, &args);
    // 8 calls on 2 handles, 5 functions before 5 others, and the image files,
    // each with 10 sets of flags.
    assert_eq!(stock.lines().count(), 8 * 10 * 2 + 5 * 10 * 5 + 10 * 10);
    assert_eq!(stock.lines().count(), ours.lines().count());
    let different: Vec<String> = stock
        .lines()
        .zip(ours.lines())
        .filter(|(stock, ours)| stock != ours)
        .map(|(stock, ours)| format!("stock: {stock}\nours:  {ours}"))
        .collect();
    assert!(
        different.is_empty(),
        "{} of {} trials differ, for example\n{}",
        different.len(),
        stock.lines().count(),
        different[..different.len().min(8)].join("\n")
    );
}

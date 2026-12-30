//! P4-366: a compressed output that fits goes into the buffer the caller
//! brought, also without `TJPARAM_NOREALLOC`.
//!
//! `turbojpeg.h` has a caller allocate `tj3JPEGBufSize` bytes so that "the
//! buffer never has to be re-allocated". `jpeg_mem_dest_tj` then writes into
//! it. This crate made a new block for every output and freed the caller's, so
//! a program that went on with its own pointer read freed memory, and one
//! whose buffer was not from `malloc` was stopped by `free`.

use std::ffi::{c_int, c_void};

use libjpeg_turbo_rs_capi::{tj3Alloc, tj3Compress8, tj3Destroy, tj3Free, tj3Init, tj3Set};

#[path = "support/cdylib.rs"]
#[cfg(unix)]
mod cdylib;
#[cfg(unix)]
mod helpers;

const TJINIT_COMPRESS: c_int = 0;
const TJPARAM_QUALITY: c_int = 3;
const TJPARAM_SUBSAMP: c_int = 4;
const TJPF_RGB: c_int = 0;
const TJSAMP_444: c_int = 0;

const SIDE: c_int = 32;
const ROOM: usize = 16 * 1024;

/// The caller's block is alive while the library would allocate its own, so
/// the two cannot have the same address: a replaced buffer shows for certain.
#[test]
fn a_buffer_with_room_for_the_worst_case_stays_the_callers() {
    let samples: Vec<u8> = (0..SIDE * SIDE * 3).map(|i: c_int| (i * 7) as u8).collect();
    // SAFETY: a live handle, a whole image, and a block of `ROOM` bytes, which
    // `size` says until the first call and the handle remembers after it.
    unsafe {
        let handle: *mut c_void = tj3Init(TJINIT_COMPRESS);
        assert_eq!(tj3Set(handle, TJPARAM_QUALITY, 90), 0);
        assert_eq!(tj3Set(handle, TJPARAM_SUBSAMP, TJSAMP_444), 0);
        let mine: *mut u8 = tj3Alloc(ROOM).cast();
        let (mut buffer, mut size): (*mut u8, usize) = (mine, ROOM);
        for call in 0..3 {
            let (pixels, out): (*const u8, *mut *mut u8) = (samples.as_ptr(), &mut buffer);
            let result: c_int =
                tj3Compress8(handle, pixels, SIDE, 0, SIDE, TJPF_RGB, out, &mut size);
            assert_eq!(result, 0, "call {call}");
            assert_eq!(buffer, mine, "call {call}: the buffer was replaced");
            assert_eq!(std::slice::from_raw_parts(mine, 2), [0xFF, 0xD8]);
            assert_eq!(
                std::slice::from_raw_parts(mine.add(size - 2), 2),
                [0xFF, 0xD9]
            );
        }
        tj3Free(mine.cast());
        tj3Destroy(handle);
    }
}

/// `examples/output_buffer_oracle.c` on stock TurboJPEG and on this crate's
/// library: all eight functions, with a buffer that is large enough and not
/// from `malloc`, with one that is too small, and with a size of 0.
#[cfg(unix)]
#[test]
fn every_compressing_function_treats_the_buffer_as_stock_turbojpeg_does() {
    let Some(stock) = helpers::build_oracle("output_buffer_oracle") else {
        eprintln!(
            "SKIP: no TurboJPEG 3 development install found; the C oracle for \
             P4-366 cannot be built. Set LIBJPEG_TURBO_PREFIX to make this a \
             hard failure."
        );
        return;
    };
    let include_dir: std::path::PathBuf = helpers::find_turbojpeg_dev()
        .expect("the install that built the oracle")
        .include_dir;
    let ours: std::path::PathBuf = helpers::build_against_shim(
        "output_buffer_oracle",
        &cdylib::cdylib_path(),
        &[include_dir],
    );
    let stock: String = helpers::run_oracle(&stock, &[]);
    let ours: String = helpers::run_against_shim(&ours, &[]);
    assert_eq!(stock.lines().count(), 8 * 7);
    assert_eq!(ours, stock);
}
